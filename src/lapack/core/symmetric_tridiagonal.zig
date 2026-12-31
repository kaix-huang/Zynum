// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Checked real symmetric Householder reduction and tridiagonal QL.
const std = @import("std");
const dense = @import("../../numerics/dense.zig");
const tridiagonal = @import("tridiagonal_eigen.zig");

fn scale(value: f64, exponent: i32) f64 {
    return if (value == 0) value else std.math.ldexp(value, exponent);
}

fn scaleLost(value: f64, scaled: f64, exponent: i32) bool {
    const magnitude = @as(u64, @bitCast(scaled)) & (std.math.maxInt(u64) >> 1);
    // Include the min-normal boundary: inexact scaling can round up to it.
    return magnitude <= @as(u64, @bitCast(std.math.floatMin(f64))) and
        @as(u64, @bitCast(scale(scaled, exponent))) != @as(u64, @bitCast(value));
}

const Block = struct {
    limit: usize,
    largest: f64 = 0,
    requires_reduction: bool = false,
};

fn inspect(matrix: []const f64, n: usize, first: usize) ?Block {
    var block: Block = .{ .limit = first + 1 };
    var j = first;
    while (j < block.limit) : (j += 1) {
        for (j..n) |i| {
            const a = matrix[i + j * n];
            if (!std.math.isFinite(a)) return null;
            block.largest = @max(block.largest, @abs(a));
            if (a != 0) {
                block.limit = @max(block.limit, i + 1);
                block.requires_reduction = block.requires_reduction or i - j > 1;
            }
        }
    }
    return block;
}

/// The existing QL kernel normalizes connected tridiagonal blocks a second
/// time. Require that normalization to preserve their stored coefficients.
fn qlScalePreserves(diagonal: []const f64, off_diagonal: []const f64) bool {
    var first: usize = 0;
    while (first < diagonal.len) {
        var last = first;
        var largest = @abs(diagonal[first]);
        while (last < off_diagonal.len and off_diagonal[last] != 0) : (last += 1) {
            largest = @max(largest, @abs(diagonal[last + 1]), @abs(off_diagonal[last]));
        }
        if (first != last) {
            const exponent = std.math.frexp(largest).exponent;
            for (diagonal[first .. last + 1]) |d| {
                if (scaleLost(d, scale(d, -exponent), exponent)) return false;
            }
            for (off_diagonal[first..last]) |e| {
                if (scaleLost(e, scale(e, -exponent), exponent)) return false;
            }
        }
        first = last + 1;
    }
    return true;
}

/// Use only the lower triangle of a packed n-by-n matrix. Its discarded
/// columns hold the reflectors. The diagonal, work and vector spans are
/// disjoint from the matrix and each other, with work holding 2*n-1 entries
/// for n > 0. All input entries in the lower triangle must be finite.
pub fn solve(matrix: []f64, diagonal: []f64, work: []f64, vectors: dense.Matrix(f64), options: tridiagonal.Options) tridiagonal.Result {
    return solveImpl(matrix, diagonal, work, vectors, options, false);
}

/// Private packet shared only between Zig units in this build.
pub const NativePacket = struct {
    matrix: []f64,
    diagonal: []f64,
    work: []f64,
    vectors: dense.Matrix(f64),
    options: tridiagonal.Options,
    result: tridiagonal.Result = undefined,
};

pub fn solveWithBatchedRotations(matrix: []f64, diagonal: []f64, work: []f64, vectors: dense.Matrix(f64), options: tridiagonal.Options) tridiagonal.Result {
    return solveImpl(matrix, diagonal, work, vectors, options, true);
}

fn solveImpl(matrix: []f64, diagonal: []f64, work: []f64, vectors: dense.Matrix(f64), options: tridiagonal.Options, batch_rotations: bool) tridiagonal.Result {
    const n = diagonal.len;
    if (n == 0) return .{ .status = .converged };
    var block = inspect(matrix, n, 0) orelse return .{ .status = .nonfinite_input };
    if (block.limit == n) return solveBlock(matrix, n, diagonal, work, vectors, options, block, batch_rotations);

    for (0..n) |j| @memset(vectors.values[j * vectors.leading_dimension ..][0..n], 0);
    const budget = options.max_iterations orelse n *| 30;
    var iterations: usize = 0;
    var first: usize = 0;
    while (true) {
        const width = block.limit - first;
        const z: dense.Matrix(f64) = .{
            .values = vectors.values[first + first * vectors.leading_dimension ..],
            .row_count = width,
            .column_count = width,
            .leading_dimension = vectors.leading_dimension,
        };
        var result = solveBlock(matrix[first + first * n ..], n, diagonal[first..block.limit], work, z, .{
            .max_iterations = budget - iterations,
        }, block, batch_rotations);
        iterations += result.iterations;
        if (result.status != .converged) {
            result.iterations = iterations;
            if (result.failed_block) |failed| {
                result.failed_block = .{ .first = first + failed.first, .limit = first + failed.limit };
            }
            return result;
        }
        first = block.limit;
        if (first == n) break;
        block = inspect(matrix, n, first) orelse return .{ .status = .nonfinite_input, .iterations = iterations };
    }
    for (0..n) |j| {
        var smallest = j;
        for (j + 1..n) |i| {
            if (diagonal[i] < diagonal[smallest]) smallest = i;
        }
        if (smallest == j) continue;
        std.mem.swap(f64, &diagonal[j], &diagonal[smallest]);
        const left = vectors.values[j * vectors.leading_dimension ..][0..n];
        const right = vectors.values[smallest * vectors.leading_dimension ..][0..n];
        for (left, right) |*a, *b| std.mem.swap(f64, a, b);
    }
    return .{ .status = .converged, .iterations = iterations };
}

const row_lanes = @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 2));
const dot_lanes = @min(4, row_lanes);
const Rows = @Vector(row_lanes, f64);
const Dots = @Vector(dot_lanes, f64);

const panel_columns = 8;
const use_dot_panel = @import("builtin").target.cpu.arch == .x86_64 and row_lanes == panel_columns;
const dot_tile_rows = 4;
const DotQuad = @Vector(dot_tile_rows, f64);

inline fn transposeDotQuad(columns: [dot_tile_rows]DotQuad) [dot_tile_rows]DotQuad {
    const low01 = @shuffle(f64, columns[0], columns[1], @Vector(4, i32){ 0, -1, 2, -3 });
    const high01 = @shuffle(f64, columns[0], columns[1], @Vector(4, i32){ 1, -2, 3, -4 });
    const low23 = @shuffle(f64, columns[2], columns[3], @Vector(4, i32){ 0, -1, 2, -3 });
    const high23 = @shuffle(f64, columns[2], columns[3], @Vector(4, i32){ 1, -2, 3, -4 });
    const front = @Vector(4, i32){ 0, 1, -1, -2 };
    const back = @Vector(4, i32){ 2, 3, -3, -4 };
    return .{
        @shuffle(f64, low01, low23, front),
        @shuffle(f64, high01, high23, front),
        @shuffle(f64, low01, low23, back),
        @shuffle(f64, high01, high23, back),
    };
}

inline fn orderedDotPanel(columns: [panel_columns][]const f64, multipliers: []const f64, seeds: [2]DotQuad) [2]DotQuad {
    @setFloatMode(.strict);
    var dots = seeds;
    var i: usize = 0;
    // A contiguous micro-tile of each source column replaces the scalar
    // gathers. The two column groups are independent. Each lane
    // accumulates one product per row in increasing order.
    while (i + dot_tile_rows <= multipliers.len) : (i += dot_tile_rows) {
        inline for (0..2) |group| {
            var tile: [dot_tile_rows]DotQuad = undefined;
            inline for (0..dot_tile_rows) |j| {
                tile[j] = columns[group * dot_tile_rows + j][i..][0..dot_tile_rows].*;
            }
            const rows = transposeDotQuad(tile);
            inline for (0..dot_tile_rows) |row| {
                const weight: DotQuad = @splat(multipliers[i + row]);
                dots[group] += rows[row] * weight;
            }
        }
    }
    for (i..multipliers.len) |row| {
        const weight: DotQuad = @splat(multipliers[row]);
        inline for (0..2) |group| {
            var values: DotQuad = undefined;
            inline for (0..dot_tile_rows) |j| {
                values[j] = columns[group * dot_tile_rows + j][row];
            }
            dots[group] += values * weight;
        }
    }
    return dots;
}

// NEON has two FP64 lanes. Two contiguous rows from each column can
// be transposed with two lane shuffles instead of scalar gathers. Two
// independent pairs also expose two ordered accumulation chains.
const neon_columns = 4;
const NeonPair = @Vector(2, f64);
const use_neon_dot_panel = @import("builtin").target.cpu.arch == .aarch64 and
    @import("builtin").target.os.tag == .macos and row_lanes == 2;
const default_controls = @import("../../numerics/floating_point.zig").defaultControls;

inline fn orderedDotNeon(columns: [neon_columns][]const f64, multipliers: []const f64, seeds: [2]NeonPair) [2]NeonPair {
    @setFloatMode(.strict);
    var sources: [neon_columns][*]const f64 = undefined;
    inline for (columns, 0..) |column, j| {
        // Callers bound each complete span before entering the dot loop.
        std.debug.assert(column.len == multipliers.len);
        sources[j] = column.ptr;
    }
    var dots = seeds;
    var i: usize = 0;
    while (multipliers.len - i >= 2) : (i += 2) {
        const weights: NeonPair = multipliers[i..][0..2].*;
        const even_weight: NeonPair = @splat(weights[0]);
        const odd_weight: NeonPair = @splat(weights[1]);
        inline for (0..2) |group| {
            const left: NeonPair = sources[group * 2][i..][0..2].*;
            const right: NeonPair = sources[group * 2 + 1][i..][0..2].*;
            const even = @shuffle(f64, left, right, @Vector(2, i32){ 0, -1 });
            const odd = @shuffle(f64, left, right, @Vector(2, i32){ 1, -2 });
            dots[group] += even * even_weight;
            dots[group] += odd * odd_weight;
        }
    }
    if (i < multipliers.len) {
        const weight: NeonPair = @splat(multipliers[i]);
        inline for (0..2) |group| {
            const values: NeonPair = .{ sources[group * 2][i], sources[group * 2 + 1][i] };
            dots[group] += values * weight;
        }
    }
    return dots;
}

fn addScaled(dst: []f64, src: []const f64, scalar: f64) void {
    @setFloatMode(.strict);
    const weight: Rows = @splat(scalar);
    var i: usize = 0;
    while (i + row_lanes <= dst.len) : (i += row_lanes) {
        const old: Rows = dst[i..][0..row_lanes].*;
        const strided: Rows = src[i..][0..row_lanes].*;
        dst[i..][0..row_lanes].* = old + strided * weight;
    }
    for (dst[i..], src[i..]) |*a, b| a.* += b * scalar;
}

fn project(matrix: []f64, stride: usize, first: usize, u: []const f64, p: []f64) void {
    @setFloatMode(.strict);
    // Accumulate the stored lower triangle including the diagonal. Each
    // output sees column k before column k+1, as in the scalar traversal.
    for (u, 0..) |u_j, j| {
        const lower = matrix[(first + j) * stride + first ..][0..u.len];
        addScaled(p[j..], lower[j..], u_j);
    }
    // The remaining contributions are the strictly upper triangle.
    // Independent output dots run in lanes and each accumulates in row order.
    var j: usize = 0;
    if (comptime use_neon_dot_panel) {
        if (default_controls()) {
            while (u.len - j >= 2 * neon_columns) : (j += neon_columns) {
                const start = j + neon_columns;
                var columns: [neon_columns][]const f64 = undefined;
                var seeds: [2]NeonPair = undefined;
                inline for (0..neon_columns) |lane| {
                    const col = j + lane;
                    const lower = matrix[(first + col) * stride + first ..][0..u.len];
                    var sum = p[col];
                    for (col + 1..start) |i| sum += lower[i] * u[i];
                    seeds[lane / 2][lane % 2] = sum;
                    columns[lane] = lower[start..];
                }
                const dots = orderedDotNeon(columns, u[start..], seeds);
                inline for (0..neon_columns) |lane| {
                    p[j + lane] = dots[lane / 2][lane % 2];
                }
            }
        }
    }
    if (comptime use_dot_panel) {
        while (u.len - j >= 2 * panel_columns) : (j += panel_columns) {
            const start = j + panel_columns;
            var columns: [panel_columns][]const f64 = undefined;
            var seeds: [2]DotQuad = undefined;
            inline for (0..panel_columns) |lane| {
                const col = j + lane;
                const lower = matrix[(first + col) * stride + first ..][0..u.len];
                var sum = p[col];
                for (col + 1..start) |i| sum += lower[i] * u[i];
                seeds[lane / dot_tile_rows][lane % dot_tile_rows] = sum;
                columns[lane] = lower[start..];
            }
            const dots = orderedDotPanel(columns, u[start..], seeds);
            inline for (0..panel_columns) |lane| {
                p[j + lane] = dots[lane / dot_tile_rows][lane % dot_tile_rows];
            }
        }
    }
    while (j + dot_lanes <= u.len) : (j += dot_lanes) {
        const start = j + dot_lanes;
        var dots: Dots = p[j..][0..dot_lanes].*;
        inline for (0..dot_lanes) |lane| {
            const col = j + lane;
            for (col + 1..start) |i| dots[lane] += matrix[first + i + (first + col) * stride] * u[i];
        }
        for (start..u.len) |i| {
            var lower: Dots = undefined;
            inline for (0..dot_lanes) |lane| lower[lane] = matrix[first + i + (first + j + lane) * stride];
            const ui: Dots = @splat(u[i]);
            dots += lower * ui;
        }
        p[j..][0..dot_lanes].* = dots;
    }
    for (j..u.len) |col| {
        const lower = matrix[(first + col) * stride + first ..][0..u.len];
        for (col + 1..u.len) |i| p[col] += lower[i] * u[i];
    }
}

fn updateTriangle(matrix: []f64, stride: usize, first: usize, u: []const f64, p: []const f64) void {
    @setFloatMode(.strict);
    const two: Rows = @splat(2);
    for (u, p, 0..) |u_j, p_j, j| {
        const lower = matrix[(first + j) * stride + first ..][0..u.len];
        const u_weight: Rows = @splat(u_j);
        const p_weight: Rows = @splat(p_j);
        var i = j;
        while (i + row_lanes <= u.len) : (i += row_lanes) {
            const ui: Rows = u[i..][0..row_lanes].*;
            const pi: Rows = p[i..][0..row_lanes].*;
            const old: Rows = lower[i..][0..row_lanes].*;
            lower[i..][0..row_lanes].* = old - two * (ui * p_weight + pi * u_weight);
        }
        for (i..u.len) |row| lower[row] -= 2 * (u[row] * p_j + p[row] * u_j);
    }
}

fn subtractReflector(column: []f64, reflector: []const f64, multiplier: f64) void {
    @setFloatMode(.strict);
    const weight: Rows = @splat(multiplier);
    var i: usize = 0;
    while (i + row_lanes <= column.len) : (i += row_lanes) {
        const u: Rows = reflector[i..][0..row_lanes].*;
        const old: Rows = column[i..][0..row_lanes].*;
        column[i..][0..row_lanes].* = old - weight * u;
    }
    for (column[i..], reflector[i..]) |*a, u| a.* -= multiplier * u;
}

fn replayReflector(vectors: dense.Matrix(f64), first: usize, reflector: []const f64) void {
    @setFloatMode(.strict);
    const ld = vectors.leading_dimension;
    var j: usize = 0;
    if (comptime use_neon_dot_panel) {
        if (default_controls()) {
            while (vectors.column_count - j >= neon_columns) : (j += neon_columns) {
                var columns: [neon_columns][]f64 = undefined;
                var inputs: [neon_columns][]const f64 = undefined;
                inline for (0..neon_columns) |lane| {
                    columns[lane] = vectors.values[(j + lane) * ld + first ..][0..reflector.len];
                    inputs[lane] = columns[lane];
                }
                const dots = orderedDotNeon(inputs, reflector, @splat(@splat(0)));
                inline for (0..neon_columns) |lane| {
                    subtractReflector(columns[lane], reflector, 2 * dots[lane / 2][lane % 2]);
                }
            }
        }
    }
    if (comptime use_dot_panel) {
        while (j + panel_columns <= vectors.column_count) : (j += panel_columns) {
            var columns: [panel_columns][]f64 = undefined;
            var inputs: [panel_columns][]const f64 = undefined;
            inline for (0..panel_columns) |lane| {
                columns[lane] = vectors.values[(j + lane) * ld + first ..][0..reflector.len];
                inputs[lane] = columns[lane];
            }
            const dots = orderedDotPanel(inputs, reflector, @splat(@splat(0)));
            inline for (0..panel_columns) |lane| {
                subtractReflector(columns[lane], reflector, 2 * dots[lane / dot_tile_rows][lane % dot_tile_rows]);
            }
        }
    }
    while (j + dot_lanes <= vectors.column_count) : (j += dot_lanes) {
        var dots: Dots = @splat(0);
        for (reflector, 0..) |u, i| {
            var row: Dots = undefined;
            inline for (0..dot_lanes) |lane| row[lane] = vectors.values[(j + lane) * ld + first + i];
            const factor: Dots = @splat(u);
            dots += row * factor;
        }
        inline for (0..dot_lanes) |lane| {
            const column = vectors.values[(j + lane) * ld + first ..][0..reflector.len];
            subtractReflector(column, reflector, 2 * dots[lane]);
        }
    }
    while (j < vectors.column_count) : (j += 1) {
        const column = vectors.values[j * ld + first ..][0..reflector.len];
        var dot: f64 = 0;
        for (column, reflector) |a, u| dot += a * u;
        subtractReflector(column, reflector, 2 * dot);
    }
}

fn solveBlock(matrix: []f64, stride: usize, diagonal: []f64, work: []f64, vectors: dense.Matrix(f64), options: tridiagonal.Options, block: Block, batch_rotations: bool) tridiagonal.Result {
    const n = diagonal.len;
    const off_diagonal = work[0..n -| 1];
    const projection = work[off_diagonal.len..][0..n];
    const requires_reduction = block.requires_reduction;
    const exponent = if (requires_reduction) std.math.frexp(block.largest).exponent else 0;
    if (exponent != 0) for (0..n) |j| for (j..n) |i| {
        const a = &matrix[i + j * stride];
        const scaled = scale(a.*, -exponent);
        if (scaleLost(a.*, scaled, exponent)) return .{ .status = .range_limit };
        a.* = scaled;
    };

    if (requires_reduction) {
        for (0..n -| 2) |k| {
            const column = matrix[k * stride ..][k + 1 .. n];
            var tail_max: f64 = 0;
            for (column[1..]) |a| tail_max = @max(tail_max, @abs(a));
            if (tail_max == 0) {
                off_diagonal[k] = column[0];
                column[0] = 0;
                continue;
            }

            // Normalize by the largest component before squaring, even if
            // the active column is subnormal in the scaled matrix.
            const largest_component = @max(@abs(column[0]), tail_max);
            var squared: f64 = 0;
            for (column) |*a| {
                a.* /= largest_component;
                squared += a.* * a.*;
            }
            const norm = @sqrt(squared);
            const first = column[0];
            const signed_norm = std.math.copysign(norm, first);
            const reflector_norm = @sqrt(2 * norm * (norm + @abs(first)));
            column[0] += signed_norm;
            for (column) |*a| a.* /= reflector_norm;
            off_diagonal[k] = -signed_norm * largest_component;

            const p = projection[0..column.len];
            @memset(p, 0);
            if (batch_rotations and column.len >= 16) {
                project(matrix, stride, k + 1, column, p);
            } else for (column, 0..) |u_j, j| {
                const lower = matrix[(k + 1 + j) * stride ..][k + 1 .. n];
                p[j] += lower[j] * u_j;
                for (j + 1..column.len) |i| {
                    p[i] += lower[i] * u_j;
                    p[j] += lower[i] * column[i];
                }
            }

            var dot: f64 = 0;
            for (column, p) |u, a| dot += u * a;
            for (column, p) |u, *a| a.* -= u * dot;

            if (batch_rotations and column.len >= 16) {
                updateTriangle(matrix, stride, k + 1, column, p);
            } else for (column, p, 0..) |u_j, p_j, j| {
                const lower = matrix[(k + 1 + j) * stride ..][k + 1 .. n];
                for (j..column.len) |i| lower[i] -= 2 * (column[i] * p_j + p[i] * u_j);
            }
        }
        if (n > 1) off_diagonal[n - 2] = matrix[n - 1 + (n - 2) * stride];
    } else {
        for (off_diagonal, 0..) |*e, k| e.* = matrix[k + 1 + k * stride];
    }
    for (diagonal, 0..) |*d, k| d.* = matrix[k + k * stride];

    if (!qlScalePreserves(diagonal, off_diagonal)) return .{ .status = .range_limit };
    var result = if (batch_rotations and n >= 16)
        tridiagonal.solveRealBatched(diagonal, off_diagonal, vectors, options)
    else
        tridiagonal.solve(f64, diagonal, off_diagonal, vectors, options);
    if (result.status != .converged) return result;
    for (diagonal) |*d| {
        d.* = scale(d.*, exponent);
        if (!std.math.isFinite(d.*)) {
            result.status = .range_limit;
            return result;
        }
    }

    if (requires_reduction) {
        // Each column sees reflectors in exactly the same order. A
        // multiple of all replay widths preserves the original grouping.
        const width: usize = if (batch_rotations) 32 else n;
        var first: usize = 0;
        while (first < n) : (first += width) {
            var panel = vectors;
            panel.column_count = @min(n - first, width);
            panel.values = vectors.values[first * vectors.leading_dimension ..];
            var k = n -| 2;
            while (k > 0) {
                k -= 1;
                const reflector = matrix[k * stride ..][k + 1 .. n];
                if (reflector[0] == 0) continue;
                if (batch_rotations and reflector.len >= 16) {
                    replayReflector(panel, k + 1, reflector);
                } else for (0..panel.column_count) |j| {
                    const column = panel.values[j * panel.leading_dimension ..][k + 1 .. n];
                    var dot: f64 = 0;
                    for (column, reflector) |a, u| dot += a * u;
                    for (column, reflector) |*a, u| a.* -= (2 * dot) * u;
                }
            }
        }
    }
    return result;
}
