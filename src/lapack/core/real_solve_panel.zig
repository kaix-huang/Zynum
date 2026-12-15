// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Checked real substitutions across several right-hand sides. Geometry,
//! diagonal, pivot and disjoint-storage checks belong to the caller.
const std = @import("std");
const dense = @import("../../numerics/dense.zig");
const fp = @import("../../numerics/floating_point.zig");

pub const Form = enum { lu, lower, upper };
const capacity_bytes = 16 * 1024;

/// Return the number of complete columns. A speculative block stays private
/// until both solves finish. On failure the caller replays from the first
/// uncommitted column, preserving its exact failing row and partial stores.
pub fn solvePrefix(comptime T: type, a: dense.ConstMatrix(T), b: dense.Matrix(T), comptime form: Form, pivots: anytype) usize {
    if (a.row_count < 8 or b.column_count < 2 or a.row_count > 512 or !fp.defaultControls()) return 0;
    // A two-f32 division on x86 can lower to DIVPS with zero in both
    // unused denominators. Duplicate the last column in a full register.
    const min_width = if (T == f32 and @import("builtin").cpu.arch == .x86_64) 4 else 2;
    var first: usize = 0;
    inline for (.{ 8, 4, 2 }) |width| {
        if (width >= min_width and a.row_count <= capacity_bytes / (@sizeOf(T) * width)) {
            const threshold = if (width == min_width) 1 else width / 2;
            while (b.column_count - first > threshold) {
                const count = @min(width, b.column_count - first);
                const saved = fp.Status.capture();
                if (!tryPanel(T, width, a, b, form, pivots, first, count)) {
                    saved.restore();
                    return first;
                }
                first += count;
            }
        }
    }
    return first;
}

noinline fn tryPanel(comptime T: type, comptime width: usize, a: dense.ConstMatrix(T), b: dense.Matrix(T), comptime form: Form, pivots: anytype, first: usize, count: usize) bool {
    @setFloatMode(.strict);
    const V = @Vector(width, T);
    const n = a.row_count;
    const ld = a.leading_dimension;
    const stride = b.leading_dimension;
    const base = first * stride;
    const m = a.values;
    const column_step = if (form == .upper) 1 else ld;
    const row_step = if (form == .upper) ld else 1;
    var buffer: [@min(512, capacity_bytes / @sizeOf(V))]V align(64) = undefined;
    const x = buffer[0..n];
    // Duplicate the final active lane for a short group. No padding is read
    // and identical operations cannot introduce new exception flags.
    var offsets: [width]usize = undefined;
    inline for (0..width) |j| offsets[j] = base + @min(j, count - 1) * stride;
    for (0..n) |i| {
        var row: V = undefined;
        inline for (0..width) |j| row[j] = b.values[offsets[j] + i];
        x[i] = row;
    }
    if (comptime form == .lu) {
        for (0..n) |k| {
            const pivot = pivots.readUnchecked(k);
            if (pivot != k) std.mem.swap(V, &x[k], &x[pivot]);
        }
    }

    // Complete several adjacent rows together. For each lane the inner
    // product visits k in the same order as the checked column traversal.
    const rows = 4;
    var i: usize = 0;
    while (i + rows <= n) : (i += rows) {
        var sums = x[i..][0..rows].*;
        for (0..i) |k| {
            const previous = x[k];
            inline for (0..rows) |r|
                sums[r] -= @as(V, @splat(m[(i + r) * row_step + k * column_step])) * previous;
        }
        inline for (0..rows) |r| {
            inline for (0..r) |k|
                sums[r] -= @as(V, @splat(m[(i + r) * row_step + (i + k) * column_step])) * sums[k];
            if (form != .lu) sums[r] /= @as(V, @splat(m[(i + r) * ld + i + r]));
        }
        x[i..][0..rows].* = sums;
    }
    while (i < n) : (i += 1) {
        var v = x[i];
        for (0..i) |k| v -= @as(V, @splat(m[i * row_step + k * column_step])) * x[k];
        if (form != .lu) v /= @as(V, @splat(m[i * ld + i]));
        x[i] = v;
    }

    // Rows descend, but terms within each backward dot run upward. Every
    // nonfinite intermediate propagates to its own row's result.
    while (i > 0) {
        i -= 1;
        var v = x[i];
        var j = i + 1;
        while (j + 4 <= n) : (j += 4) {
            inline for (0..4) |r| {
                const pos = if (form == .lower) j + r + i * ld else i + (j + r) * ld;
                v -= @as(V, @splat(m[pos])) * x[j + r];
            }
        }
        while (j < n) : (j += 1) {
            const pos = if (form == .lower) j + i * ld else i + j * ld;
            v -= @as(V, @splat(m[pos])) * x[j];
        }
        v /= @as(V, @splat(m[i * ld + i]));
        if (!fp.finiteVector(T, width, v)) return false;
        x[i] = v;
    }
    inline for (0..width) |j| {
        if (j < count) {
            const dst = b.values[offsets[j]..][0..n];
            for (x, dst) |row, *value| value.* = row[j];
        }
    }
    return true;
}
