// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! In-place binary64 Hartley axis on already checked, disjoint storage.
const std = @import("std");
const builtin = @import("builtin");
const floating_point = @import("../numerics/floating_point.zig");
const native = @import("native.zig");
const C = @import("../blas/types.zig").ComplexF64;
const column_width = native.columnWidth(C);

// A common bound avoids four separate overflow checks when all components
// are below the half-range. Match the original add-before-half ordering,
// including input normalization for subnormals.
inline fn unpackComparable(comptime T: type, a: T, b: T) [2]T {
    const Part = @FieldType(T, "re");
    const vector = @typeInfo(Part) == .vector;
    const bound = std.math.floatMax(f64) * 0.5;
    const limit: Part = if (vector) @splat(bound) else bound;
    const half: Part = if (vector) @splat(0.5) else 0.5;
    const largest = @max(@max(@abs(a.re), @abs(a.im)), @max(@abs(b.re), @abs(b.im)));
    const wide = if (vector) @reduce(.Or, largest > limit) else largest > limit;
    if (wide) return native.unpackReal(T, a, b);
    return .{
        .{ .re = (a.re + b.re) * half, .im = (a.im + -b.im) * half },
        .{ .re = (a.im + b.im) * half, .im = (b.re + -a.re) * half },
    };
}

// Each complex column carries a pair of real Hartley transforms.
// Never cross the stride boundary when loading adjacent columns.
fn hartleyColumns(comptime width: usize, ptr: [*]f64, stride: usize, lines: []C, table: []const C) void {
    const Columns = native.Columns(C, width);
    const n = table.len + 1;
    const values = Columns.run(.forward, ptr, stride, lines, table);
    Columns.store(ptr, values[0]);
    for (1..(n + 1) / 2) |k| {
        const a, const b = unpackComparable(Columns.Pair, values[k], values[n - k]);
        Columns.store(ptr + k * stride, .{ .re = a.re - a.im, .im = b.re - b.im });
        Columns.store(ptr + (n - k) * stride, .{ .re = a.re + a.im, .im = b.re + b.im });
    }
    if (n % 2 == 0) Columns.store(ptr + (n / 2) * stride, values[n / 2]);
}

const tile_length_limit = 64;
// The wider ARM tile covers two 128-byte lines per row. The x86
// widening case needs its own FFT lines, so keep its staging tile smaller.
const tile_columns = if (builtin.target.cpu.arch.isAarch64()) 32 else 16;
const tile_min_stride = 256;

// Fill a bounded contiguous tile before doing any arithmetic. A caller with
// the narrow workspace can use wider hardware without changing the plan
// or growing caller storage. The integer proof protects the wider group from
// exceptional FFT intermediates, including a nonfinite operand itself.
// For the short power-of-two lines, each layer uses bounded plan roots and
// a radix-two or radix-four butterfly, far from overflow with this bound.
noinline fn tiledColumns(comptime width: usize, comptime widen: bool, ptr: [*]f64, stride: usize, borrowed_lines: []C, roots: []const C) bool {
    const Words = @Vector(tile_columns, u64);
    const limit: Words = @splat(@as(u64, @bitCast(@as(f64, 0x1p500))) << 1);
    const n = roots.len + 1;
    var tile: [tile_length_limit][tile_columns]f64 align(64) = undefined;
    var maximum: Words = @splat(0);
    for (tile[0..n], 0..) |*row, k| {
        row.* = (ptr + k * stride)[0..tile_columns].*;
        if (comptime widen) maximum = @max(maximum, @as(Words, @bitCast(row.*)) << @splat(1));
    }
    if (comptime widen) {
        if (@reduce(.Or, maximum > limit)) return false;
    }
    var local_lines: [tile_length_limit * width]C align(64) = undefined;
    const lines = if (widen) local_lines[0 .. n * width] else borrowed_lines;
    const first: [*]f64 = @ptrCast(&tile);
    for (0..tile_columns / (2 * width)) |group| {
        hartleyColumns(width, first + group * (2 * width), tile_columns, lines, roots);
    }
    for (tile[0..n], 0..) |*row, k| {
        (ptr + k * stride)[0..tile_columns].* = row.*;
    }
    return true;
}

const max_contiguous_batch = 64;

inline fn storeOne(grid: [*]f64, factors: anytype, i: usize, value: f64) void {
    grid[i] = if (comptime @TypeOf(factors) == void) value else value * factors[i];
}

fn packedContiguousFour(grid: [*]f64, n: usize, lines: []C, table: []const C, factors: anytype) void {
    const Columns = native.Columns(C, 2);
    var transposed: [max_contiguous_batch][4]f64 = undefined;
    for (transposed[0..n], 0..) |*row, k| {
        row.* = .{ grid[k], grid[n + k], grid[2 * n + k], grid[3 * n + k] };
    }
    const values = Columns.run(.forward, @ptrCast(&transposed), 4, lines, table);
    inline for (0..2) |i| {
        storeOne(grid, factors, 2 * i * n, values[0].re[i]);
        storeOne(grid, factors, (2 * i + 1) * n, values[0].im[i]);
    }
    for (1..(n + 1) / 2) |k| {
        const a, const b = unpackComparable(Columns.Pair, values[k], values[n - k]);
        inline for (0..2) |i| {
            storeOne(grid, factors, 2 * i * n + k, a.re[i] - a.im[i]);
            storeOne(grid, factors, 2 * i * n + n - k, a.re[i] + a.im[i]);
            storeOne(grid, factors, (2 * i + 1) * n + k, b.re[i] - b.im[i]);
            storeOne(grid, factors, (2 * i + 1) * n + n - k, b.re[i] + b.im[i]);
        }
    }
    if (n % 2 == 0) {
        const k = n / 2;
        inline for (0..2) |i| {
            storeOne(grid, factors, 2 * i * n + k, values[k].re[i]);
            storeOne(grid, factors, (2 * i + 1) * n + k, values[k].im[i]);
        }
    }
}

/// A positive stride divides the number of lines, and roots describe the
/// axis length. The caller's workspace has at least two complete lines.
pub fn run(grid: []f64, lines: []C, table: []const C, stride: usize) void {
    runWithFactors(grid, lines, table, stride, {});
}

/// Multiply each completed contiguous-axis value by its frozen diagonal
/// scale after the Hartley arithmetic has rounded to binary64.
pub fn runContiguousScaled(grid: []f64, lines: []C, table: []const C, factors: []const f64) void {
    runWithFactors(grid, lines, table, 1, factors);
}

fn runWithFactors(grid: []f64, lines: []C, table: []const C, stride: usize, factors: anytype) void {
    const unscaled = @TypeOf(factors) == void;
    const n = table.len + 1;
    const capacity = lines.len / n;
    const input = lines[0..n];
    const output = lines[n..][0..n];
    const line_count = grid.len / n;
    var line: usize = 0;
    var widening_allowed = true;
    const tile_axes = n >= 16 and n <= tile_length_limit and std.math.isPowerOfTwo(n) and stride >= tile_columns and floating_point.defaultControls();
    // Keep long x86 lines on their existing scalar entry, which can
    // dispatch to a different fused tier or select a planar layout.
    const batch_limit = if (@import("builtin").target.cpu.arch == .x86_64) 23 else max_contiguous_batch;
    if (native.Columns(C, 2).fits_lines and stride == 1 and n <= batch_limit) {
        while (line + 4 <= line_count) : (line += 4) {
            const begin = line * n;
            packedContiguousFour(grid.ptr + begin, n, lines, table, if (comptime unscaled) {} else factors[begin..]);
        }
    }
    while (line < line_count) {
        const i = (line / stride) * (n * stride) + (line % stride);
        const remaining = stride - line % stride;
        if (tile_axes and remaining >= tile_columns) {
            if (comptime column_width > 2 and native.Columns(C, column_width).fits_lines) {
                if (capacity >= column_width and tile_columns >= 4 * column_width and stride >= tile_min_stride and
                    tiledColumns(column_width, false, grid.ptr + i, stride, lines, table))
                {
                    line += tile_columns;
                    continue;
                }
                // Large-stride phases already load short packed-real
                // lines. Widen them with bounded storage when the public
                // baseline plan supplied only two complex lines.
                if (builtin.target.cpu.arch == .x86_64 and capacity < column_width and widening_allowed) {
                    if (tiledColumns(column_width, true, grid.ptr + i, stride, lines, table)) {
                        line += tile_columns;
                        continue;
                    }
                    // Leave the rest of this axis on the original route
                    // after encountering an out-of-range tile.
                    widening_allowed = false;
                }
            }
            if (comptime native.Columns(C, 2).fits_lines) {
                if (column_width == 2 and stride >= tile_min_stride and
                    tiledColumns(2, false, grid.ptr + i, stride, lines, table))
                {
                    line += tile_columns;
                    continue;
                }
            }
        }
        if (column_width > 2 and native.Columns(C, column_width).fits_lines and capacity >= column_width and remaining >= 2 * column_width) {
            hartleyColumns(column_width, grid.ptr + i, stride, lines, table);
            line += 2 * column_width;
            continue;
        }
        if (native.Columns(C, 2).fits_lines and remaining >= 4) {
            hartleyColumns(2, grid.ptr + i, stride, lines, table);
            line += 4;
            continue;
        }
        const pair = line + 1 < line_count;
        const j = if (pair) ((line + 1) / stride) * (n * stride) + ((line + 1) % stride) else 0;
        line += 2;
        for (input, 0..) |*v, k| {
            v.* = .{ .re = grid[i + k * stride], .im = if (pair) grid[j + k * stride] else 0 };
        }
        native.run(C, .forward, input, output, table);
        storeOne(grid.ptr, factors, i, output[0].re);
        if (pair) storeOne(grid.ptr, factors, j, output[0].im);
        for (1..(n + 1) / 2) |k| {
            const a, const b = unpackComparable(C, output[k], output[n - k]);
            storeOne(grid.ptr, factors, i + k * stride, a.re - a.im);
            storeOne(grid.ptr, factors, i + (n - k) * stride, a.re + a.im);
            if (pair) {
                storeOne(grid.ptr, factors, j + k * stride, b.re - b.im);
                storeOne(grid.ptr, factors, j + (n - k) * stride, b.re + b.im);
            }
        }
        if (n % 2 == 0) {
            const k = n / 2;
            storeOne(grid.ptr, factors, i + k * stride, output[k].re);
            if (pair) storeOne(grid.ptr, factors, j + k * stride, output[k].im);
        }
    }
}
