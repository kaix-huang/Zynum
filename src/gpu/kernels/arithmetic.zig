// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

const batch = @import("../plan/batch.zig");
pub const max_order = batch.max_order;
pub const default_max_sweeps = batch.default_max_sweeps;
pub const max_sweeps_allowed = batch.max_sweeps_allowed;
pub const status = batch.status;

pub fn validExtent(comptime T: type, order: u32, leading: u32, stride: u64, batches: u32) bool {
    return validRect(T, order, order, leading, stride, batches);
}

/// Validate the last active element, including byte addressing. The two
/// u32 dimensions fit the first product. Check the u64 batch offset by
/// its high word so the device needs no general integer division.
pub fn validRect(comptime T: type, rows: u32, columns: u32, leading: u32, stride: u64, batches: u32) bool {
    if (rows == 0 or columns == 0 or leading < rows) return false;
    const extent = @as(u64, columns - 1) * leading + rows;
    const capacity = std.math.maxInt(u64) / @sizeOf(T);
    if (extent > capacity) return false;
    if (batches <= 1) return true;
    const offset = @mulWithOverflow(stride, @as(u64, batches - 1));
    return stride >= extent and offset[1] == 0 and offset[0] <= capacity - extent;
}

test "batched views check leading dimension, gaps, high product and last byte" {
    const expect = std.testing.expect;
    inline for (.{ f32, f64 }) |T| {
        const capacity = std.math.maxInt(u64) / @sizeOf(T);
        const extent = 3 * 11 + 9;
        try expect(validRect(T, 9, 4, 11, 0, 1));
        try expect(validRect(T, 9, 4, 11, extent, 3));
        try expect(!validRect(T, 9, 4, 8, extent, 2));
        try expect(!validRect(T, 9, 4, 11, extent - 1, 3));
        try expect(validRect(T, 9, 4, 11, capacity - extent, 2));
        try expect(!validRect(T, 9, 4, 11, capacity - extent + 1, 2));
        try expect(!validRect(T, 9, 4, 11, 1 << 63, 3));
        try expect(!validExtent(T, std.math.maxInt(u32), std.math.maxInt(u32), 0, 1));
    }
}

pub fn finite(comptime T: type, value: T) bool {
    return @abs(value) <= std.math.floatMax(T);
}

pub fn sameBits(comptime T: type, a: T, b: T) bool {
    const U = if (T == f64) u64 else u32;
    return @as(U, @bitCast(a)) == @as(U, @bitCast(b));
}

pub const Pair = struct { p: u32, q: u32 };

pub fn pair(last: u32, round: u32, k: u32) Pair {
    if (k == 0) return .{ .p = round, .q = last };
    const right = round + k;
    const left = round + last - k;
    return .{
        .p = if (right >= last) right - last else right,
        .q = if (left >= last) left - last else left,
    };
}

pub fn Rotation(comptime T: type) type {
    return struct {
        c: T,
        s: T,
        dp: T,
        dq: T,
    };
}

pub fn rotation(comptime T: type, a: T, b: T, d: T) Rotation(T) {
    @setFloatMode(.strict);
    if (@abs(b) <= entryTolerance(T)) return .{ .c = 1, .s = 0, .dp = a, .dq = d };
    // The caller normalizes the matrix by its largest input modulus.
    // That bounds the transformed Frobenius norm near the order, and
    // the threshold above keeps the pivot's square normal.
    // Generate the F32 rotation parameters in binary64 before rounding.
    // This avoids systematic norm loss from two F32 roundings of c.
    const p: f64 = a;
    const q: f64 = d;
    const edge: f64 = b;
    const delta = (q - p) * 0.5;
    const radius = @sqrt(@mulAdd(f64, delta, delta, edge * edge));
    const tangent = if (delta < 0) edge / (delta - radius) else edge / (delta + radius);
    const c = 1 / @sqrt(@mulAdd(f64, tangent, tangent, 1));
    return .{
        .c = @floatCast(c),
        .s = @floatCast(tangent * c),
        .dp = @floatCast(@mulAdd(f64, -tangent, edge, p)),
        .dq = @floatCast(@mulAdd(f64, tangent, edge, q)),
    };
}

pub fn entryTolerance(comptime T: type) T {
    return if (T == f64) 0x1p-49 else 0x1p-24;
}

// Headroom above the internal convergence gate covers roundoff and preserves
// a sharper outer contract than the norms reported by the replay oracle.
pub fn residualThreshold(comptime T: type) f64 {
    return if (T == f64) 2.5e-13 else 1e-5;
}

pub fn gramThreshold(comptime T: type) f64 {
    return if (T == f64) 2.5e-13 else 2e-5;
}

pub const Dimension = struct {
    n: u32,
    reciprocal: u32,

    pub fn init(n: u32) Dimension {
        return .{ .n = n, .reciprocal = (65535 / n) + 1 };
    }

    pub inline fn rowColumn(self: Dimension, i: u32) struct { u32, u32 } {
        // i < 1024 and n <= 32. Rounding 2^16/n upward introduces
        // less than 1/64 at these i, below the 1/n quotient spacing.
        const q = (i * self.reciprocal) >> 16;
        return .{ i - q * self.n, q };
    }
};

test "bounded exact quotient and remainder for all device indices" {
    for (1..33) |n0| {
        const n: u32 = @intCast(n0);
        const dim = Dimension.init(n);
        for (0..1024) |linear| {
            const i: u32 = @intCast(linear);
            const remainder, const quotient = dim.rowColumn(i);
            try std.testing.expectEqual(i % n, remainder);
            try std.testing.expectEqual(i / n, quotient);
        }
    }
}

pub fn Angle(comptime T: type) type {
    return struct { c: T, s: T };
}

pub inline fn rotateValue(comptime T: type, self: T, other: T, angle: Angle(T)) T {
    @setFloatMode(.strict);
    return if (angle.s == 0) self else @mulAdd(T, angle.s, other, angle.c * self);
}

/// Evaluate exactly the selected lower entry of G^T A G, retaining the
/// established column-then-row order. The two pair ranges may interleave.
pub inline fn rotatedEntry(comptime T: type, comptime r: usize, comptime c: usize, source: [2][2]T, row_angles: [2]Angle(T), column_angles: [2]Angle(T), direct: bool) T {
    if (direct) {
        const first = rotateValue(T, source[r][c], source[r][1 - c], column_angles[c]);
        const second = rotateValue(T, source[1 - r][c], source[1 - r][1 - c], column_angles[c]);
        return rotateValue(T, first, second, row_angles[r]);
    }
    const first = rotateValue(T, source[r][c], source[1 - r][c], row_angles[r]);
    const second = rotateValue(T, source[r][1 - c], source[1 - r][1 - c], row_angles[r]);
    return rotateValue(T, first, second, column_angles[c]);
}

/// Column-major lower triangle for the fixed order-32 similarity.
pub const order32_triangle = 528;

pub inline fn packed32(i: u32, j: u32) u32 {
    const column = @min(i, j);
    const row = @max(i, j);
    return (column << 5) - ((column * (column + 1)) >> 1) + row;
}

/// A lower entry of G^T A G. This preserves the two right rotations
/// followed by the left rotation, including each original rounding.
pub inline fn lower32(comptime T: type, input: anytype, row: u32, column: u32, partner_row: u32, partner_column: u32, left: Angle(T), right: Angle(T)) T {
    const own = input[packed32(row, column)];
    const first = if (right.s == 0) own else rotateValue(T, own, input[packed32(row, partner_column)], right);
    if (left.s == 0) return first;
    const other = input[packed32(partner_row, column)];
    const second = if (right.s == 0) other else rotateValue(T, other, input[packed32(partner_row, partner_column)], right);
    return rotateValue(T, first, second, left);
}
