// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Checked, widened arithmetic shared by polynomial recurrences. No owner.
const std = @import("std");
const S = @import("../blas/scalar.zig");
const binary128 = @import("binary128.zig");

pub const defaultWideControls = @import("floating_point.zig").defaultWideControls;
pub const widenF64 = binary128.widenF64;
pub const mulWideF64NearestEven = binary128.mulF64NearestEven;
pub const narrowF64NearestEven = binary128.narrowF64NearestEven;
pub const mulWideNearestEven = binary128.mulNearestEven;

/// Keep special values and both-zero sums on the original operation.
pub inline fn addWideNearestEven(a: f128, b: f128) f128 {
    const ab: u127 = @truncate(@as(u128, @bitCast(a)));
    const bb: u127 = @truncate(@as(u128, @bitCast(b)));
    const nonfinite = @as(u127, 0x7fff) << 112;
    if (bb == 0 and ab != 0 and ab < nonfinite) return a;
    if (ab == 0 and bb != 0 and bb < nonfinite) return b;
    return binary128.addNearestEven(a, b);
}
pub fn Wide(comptime T: type) type {
    return if (S.Real(T) == f32) f64 else f128;
}
pub fn finite(comptime T: type, value: T) bool {
    return if (comptime S.isComplex(T)) std.math.isFinite(value.re) and std.math.isFinite(value.im) else std.math.isFinite(value);
}
pub fn produced(comptime T: type, value: T) !T {
    if (!finite(T, value)) return error.NonFiniteResult;
    return value;
}
pub fn linear(comptime T: type, a: T, x: T, b: T, y: T) !T {
    const W = Wide(T);
    return produced(T, if (comptime S.isComplex(T)) .{
        .re = @floatCast(@as(W, a.re) * x.re - @as(W, a.im) * x.im + @as(W, b.re) * y.re - @as(W, b.im) * y.im),
        .im = @floatCast(@as(W, a.re) * x.im + @as(W, a.im) * x.re + @as(W, b.re) * y.im + @as(W, b.im) * y.re),
    } else @floatCast(@as(W, a) * x + @as(W, b) * y));
}
/// Multiply two binary64 values at binary128 precision. Normal operands have
/// at most 106 product significand bits, within the 113-bit wide precision.
pub inline fn multiplyF64Wide(first: f64, second: f64) f128 {
    const first_bits: u64 = @bitCast(first);
    const second_bits: u64 = @bitCast(second);
    const first_exponent: u11 = @truncate(first_bits >> 52);
    const second_exponent: u11 = @truncate(second_bits >> 52);
    if (first_exponent == 0 or first_exponent == 0x7ff or
        second_exponent == 0 or second_exponent == 0x7ff)
        return @as(f128, first) * second;

    const hidden = @as(u64, 1) << 52;
    const first_significand = hidden | (first_bits & (hidden - 1));
    const second_significand = hidden | (second_bits & (hidden - 1));
    const product = @as(u128, first_significand) * second_significand;
    // The leading bit is at 104 or 105. Shift it into bit 112, then drop it.
    const carry: u7 = @intFromBool(product >= @as(u128, 1) << 105);
    const fraction: u112 = @truncate(product << (8 - carry));
    const exponent = @as(u128, first_exponent) + second_exponent + (16383 - 2 * 1023) + carry;
    const sign = @as(u128, (first_bits ^ second_bits) >> 63) << 127;
    return @bitCast(sign | (exponent << 112) | fraction);
}

/// scale*(product-center*current) - previous_factor*previous. Keep all three
/// terms wide until the final scalar: a representable result must not fail
/// solely because its native-width shifted product/center would overflow.
pub fn shifted(comptime T: type, product: T, current: T, previous: T, scale: Wide(T), center: Wide(T), previous_factor: Wide(T)) !T {
    const W = Wide(T);
    return produced(T, if (comptime S.isComplex(T)) .{
        .re = @floatCast(scale * (@as(W, product.re) - center * current.re) - previous_factor * previous.re),
        .im = @floatCast(scale * (@as(W, product.im) - center * current.im) - previous_factor * previous.im),
    } else @floatCast(scale * (@as(W, product) - center * current) - previous_factor * previous));
}
