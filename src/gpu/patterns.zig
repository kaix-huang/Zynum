// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Composable matrix-free actions. An action implements
//! apply(device, x, y) !void, reads x and writes all of y on the same
//! stream. Keep the action's private storage disjoint from every live
//! operand, including the scratch of any enclosing action. Operator errors
//! propagate without a write to the final result.
const std = @import("std");
const mem = @import("memory.zig");
const blas = @import("blas.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;

pub fn Diagonal(comptime T: type) type {
    return struct {
        values: Buffer(T),
        pub fn apply(self: @This(), d: *Device, x: Buffer(T), y: Buffer(T)) Error!void {
            try blas.diagonal(T, d, self.values, x, y);
        }
    };
}

pub fn Affine(comptime T: type) type {
    return struct { scale: T = 1, shift: T = 0 };
}

fn validate(comptime T: type, d: *Device, x: Buffer(T), y: Buffer(T), scratch: anytype) Error!void {
    comptime mem.real(T);
    if (x.len != y.len) return error.DimensionMismatch;
    var ranges: [scratch.len + 2]mem.Region = undefined;
    ranges[0] = try d.region(T, x, x.len);
    ranges[1] = try d.region(T, y, y.len);
    for (scratch, 2..) |tmp, i| {
        if (tmp.len != x.len) return error.DimensionMismatch;
        ranges[i] = try d.region(T, tmp, x.len);
    }
    try mem.mutuallyDisjoint(&ranges);
}

fn validatePolynomial(comptime T: type, c: []const T) Error!void {
    if (c.len == 0) return error.EmptyCoefficients;
    for (c) |v| if (!std.math.isFinite(v)) return error.InvalidCoefficient;
}

// Exactly double a finite coefficient without a host FP operation. This
// keeps the recurrence consistent with a device that accepts subnormals
// even if the calling thread has enabled flush-to-zero or DAZ.
fn twice(comptime T: type, value: T) Error!T {
    const U = if (T == f32) u32 else u64;
    const inf: U = @bitCast(std.math.inf(T));
    const step: U = @bitCast(std.math.floatMin(T));
    const sign: U = 1 << (@bitSizeOf(T) - 1);
    const bits: U = @bitCast(value);
    const mag = bits & ~sign;
    if (mag >= inf - step) return error.InvalidCoefficient;
    const doubled = if (mag < step) mag << 1 else mag + step;
    return @bitCast((bits & sign) | doubled);
}

/// Sum c[k] T_k(scale A + shift I) x. c[0] is the full constant term.
/// The recurrence uses three explicit temporary vectors. No initialization
/// of the scratch or y is needed. The final step writes y directly.
pub fn chebyshev(comptime T: type, d: *Device, action: anytype, c: []const T, map: Affine(T), x: Buffer(T), y: Buffer(T), scratch: [3]Buffer(T)) !void {
    try validatePolynomial(T, c);
    if (!std.math.isFinite(map.scale) or !std.math.isFinite(map.shift)) return error.InvalidCoefficient;
    const doubled = if (c.len > 2) Affine(T){ .scale = try twice(T, map.scale), .shift = try twice(T, map.shift) } else map;
    try validate(T, d, x, y, scratch);
    if (x.len == 0) return;
    if (c.len == 1) return blas.axpby(T, d, c[0], x, 0, y);
    const count: u64 = x.len;
    const blocks = try mem.blocks(x.len);
    var current = scratch[0];
    var older = scratch[1];
    var next = scratch[2];
    var i = c.len - 1;
    try blas.axpby(T, d, c[i], x, 0, current);
    var subtract: u32 = 0;
    while (i > 0) {
        i -= 1;
        if (!mem.isZero(map.scale)) try action.apply(d, current, next);
        const recurrence = if (i == 0) map else doubled;
        const result = if (i == 0) y else next;
        // Revalidate tokens after arbitrary user code. A callback can fail
        // or release memory, and a saved raw address is not a capability.
        const a = try d.region(T, next, count);
        const b = try d.region(T, current, count);
        const prev = try d.region(T, older, count);
        const input = try d.region(T, x, count);
        const out = try d.region(T, result, count);
        try mem.launch(d, "zynum_gpu_clenshaw_" ++ @typeName(T), .{ blocks, 1, 1 }, 256, .{
            a.address, b.address, prev.address, input.address, out.address, count, recurrence.scale, recurrence.shift, c[i], subtract,
        });
        const spare = older;
        older = current;
        current = next;
        next = spare;
        subtract = 1;
    }
}

/// A Chebyshev action is itself an action, so different bases, power
/// series or user callbacks can be nested without an operator registry.
pub fn Chebyshev(comptime T: type, comptime Action: type) type {
    return struct {
        action: Action,
        coefficients: []const T,
        map: Affine(T) = .{},
        scratch: [3]Buffer(T),
        pub fn apply(self: @This(), d: *Device, x: Buffer(T), y: Buffer(T)) !void {
            return chebyshev(T, d, self.action, self.coefficients, self.map, x, y, self.scratch);
        }
    };
}

/// Sum c[k] A^k x with increasing powers in coefficient order.
pub fn horner(comptime T: type, d: *Device, action: anytype, c: []const T, x: Buffer(T), y: Buffer(T), scratch: [2]Buffer(T)) !void {
    try validatePolynomial(T, c);
    try validate(T, d, x, y, scratch);
    if (x.len == 0) return;
    if (c.len == 1) return blas.axpby(T, d, c[0], x, 0, y);
    var i = c.len - 1;
    var current: u1 = 0;
    try blas.axpby(T, d, c[i], x, 0, scratch[current]);
    while (i > 0) {
        i -= 1;
        try action.apply(d, scratch[current], scratch[current ^ 1]);
        current ^= 1;
        if (!mem.isZero(c[i])) try blas.axpby(T, d, c[i], x, 1, scratch[current]);
    }
    try blas.axpby(T, d, 1, scratch[current], 0, y);
}

pub fn power(comptime T: type, d: *Device, action: anytype, exponent: usize, x: Buffer(T), y: Buffer(T), scratch: [2]Buffer(T)) !void {
    try validate(T, d, x, y, scratch);
    if (x.len == 0) return;
    var current = x;
    for (0..exponent) |i| {
        const target = scratch[i & 1];
        try action.apply(d, current, target);
        current = target;
    }
    try blas.axpby(T, d, 1, current, 0, y);
}

test "coefficient predicates and doubling preserve tiny nonzero inputs and signed zero" {
    const t = std.testing;
    inline for (.{ f32, f64 }) |T| {
        const U = if (T == f32) u32 else u64;
        const limit: U = @bitCast(std.math.floatMin(T));
        for ([_]U{ 0, 1, limit - 1, limit, limit + 1, @bitCast(@as(T, 1.5)) }) |v| {
            const x: T = @bitCast(v);
            try t.expectEqual(v == 0, mem.isZero(x));
            try t.expectEqual(v == 0, mem.isZero(-x));
            try t.expectEqual(@as(U, @bitCast(2 * x)), @as(U, @bitCast(try twice(T, x))));
            try t.expectEqual(@as(U, @bitCast(-2 * x)), @as(U, @bitCast(try twice(T, -x))));
        }
        try t.expectError(error.InvalidCoefficient, twice(T, std.math.floatMax(T)));
    }
}
