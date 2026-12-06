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
    const n = diagonal.len;
    if (n == 0) return .{ .status = .converged };
    var block = inspect(matrix, n, 0) orelse return .{ .status = .nonfinite_input };
    if (block.limit == n) return solveBlock(matrix, n, diagonal, work, vectors, options, block);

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
        }, block);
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

fn solveBlock(matrix: []f64, stride: usize, diagonal: []f64, work: []f64, vectors: dense.Matrix(f64), options: tridiagonal.Options, block: Block) tridiagonal.Result {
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
            for (column, 0..) |u_j, j| {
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

            for (column, p, 0..) |u_j, p_j, j| {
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
    var result = tridiagonal.solve(f64, diagonal, off_diagonal, vectors, options);
    if (result.status != .converged) return result;
    for (diagonal) |*d| {
        d.* = scale(d.*, exponent);
        if (!std.math.isFinite(d.*)) {
            result.status = .range_limit;
            return result;
        }
    }

    if (requires_reduction) {
        var k = n -| 2;
        while (k > 0) {
            k -= 1;
            const reflector = matrix[k * stride ..][k + 1 .. n];
            if (reflector[0] == 0) continue;
            for (0..n) |j| {
                const column = vectors.values[j * vectors.leading_dimension ..][k + 1 .. n];
                var dot: f64 = 0;
                for (column, reflector) |a, u| dot += a * u;
                for (column, reflector) |*a, u| a.* -= (2 * dot) * u;
            }
        }
    }
    return result;
}
