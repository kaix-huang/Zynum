// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! In-place binary64 Hartley axis on already checked, disjoint storage.
const std = @import("std");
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

const max_contiguous_batch = 64;

fn packedContiguousFour(grid: [*]f64, n: usize, lines: []C, table: []const C) void {
    const Columns = native.Columns(C, 2);
    var transposed: [max_contiguous_batch][4]f64 = undefined;
    for (transposed[0..n], 0..) |*row, k| {
        row.* = .{ grid[k], grid[n + k], grid[2 * n + k], grid[3 * n + k] };
    }
    const values = Columns.run(.forward, @ptrCast(&transposed), 4, lines, table);
    inline for (0..2) |i| {
        grid[2 * i * n] = values[0].re[i];
        grid[(2 * i + 1) * n] = values[0].im[i];
    }
    for (1..(n + 1) / 2) |k| {
        const a, const b = unpackComparable(Columns.Pair, values[k], values[n - k]);
        inline for (0..2) |i| {
            grid[2 * i * n + k] = a.re[i] - a.im[i];
            grid[2 * i * n + n - k] = a.re[i] + a.im[i];
            grid[(2 * i + 1) * n + k] = b.re[i] - b.im[i];
            grid[(2 * i + 1) * n + n - k] = b.re[i] + b.im[i];
        }
    }
    if (n % 2 == 0) {
        const k = n / 2;
        inline for (0..2) |i| {
            grid[2 * i * n + k] = values[k].re[i];
            grid[(2 * i + 1) * n + k] = values[k].im[i];
        }
    }
}

/// A positive stride divides the number of lines, and roots describe the
/// axis length. The caller's workspace has at least two complete lines.
pub fn run(grid: []f64, lines: []C, table: []const C, stride: usize) void {
    const n = table.len + 1;
    const capacity = lines.len / n;
    const input = lines[0..n];
    const output = lines[n..][0..n];
    const line_count = grid.len / n;
    var line: usize = 0;
    // Keep long x86 lines on their existing scalar entry, which can
    // dispatch to a different fused tier or select a planar layout.
    const batch_limit = if (@import("builtin").target.cpu.arch == .x86_64) 23 else max_contiguous_batch;
    if (native.Columns(C, 2).fits_lines and stride == 1 and n <= batch_limit) {
        while (line + 4 <= line_count) : (line += 4)
            packedContiguousFour(grid.ptr + line * n, n, lines, table);
    }
    while (line < line_count) {
        const i = (line / stride) * (n * stride) + (line % stride);
        const remaining = stride - line % stride;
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
        grid[i] = output[0].re;
        if (pair) grid[j] = output[0].im;
        for (1..(n + 1) / 2) |k| {
            const a, const b = unpackComparable(C, output[k], output[n - k]);
            grid[i + k * stride] = a.re - a.im;
            grid[i + (n - k) * stride] = a.re + a.im;
            if (pair) {
                grid[j + k * stride] = b.re - b.im;
                grid[j + (n - k) * stride] = b.re + b.im;
            }
        }
        if (n % 2 == 0) {
            const k = n / 2;
            grid[i + k * stride] = output[k].re;
            if (pair) grid[j + k * stride] = output[k].im;
        }
    }
}
