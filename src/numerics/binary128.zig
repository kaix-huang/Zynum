// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Bounded binary128 arithmetic with round-to-nearest, ties-to-even.

const exponent_mask = 0x7fff;
const exponent_bias = 16383;
const fraction_bits = 112;
const hidden: u128 = @as(u128, 1) << fraction_bits;
const fraction_mask = hidden - 1;
const sign_mask: u128 = @as(u128, 1) << 127;

const Product = struct { low: u128, high: u128 };

inline fn multiplySignificands(a: u128, b: u128) Product {
    const a_low: u64 = @truncate(a);
    const b_low: u64 = @truncate(b);
    const a_high: u64 = @truncate(a >> 64);
    const b_high: u64 = @truncate(b >> 64);
    const low = @as(u128, a_low) * b_low;
    // The high inputs are 49-bit limbs. Retaining all of middle carries
    // both cross products and the carry from the low part into high.
    const middle = (low >> 64) + @as(u128, a_low) * b_high + @as(u128, a_high) * b_low;
    return .{
        .low = @as(u64, @truncate(low)) | (middle << 64),
        .high = @as(u128, a_high) * b_high + (middle >> 64),
    };
}

inline fn roundEven(value: u128, remainder: u128, halfway: u128, sticky: bool) u128 {
    return value + @intFromBool(remainder > halfway or
        (remainder == halfway and (sticky or value & 1 != 0)));
}

inline fn roundFromLow(product: Product, shift: u7) u128 {
    const value = (product.high << @as(u7, @intCast(128 - @as(u8, shift)))) | (product.low >> shift);
    const remainder = product.low & ((@as(u128, 1) << shift) - 1);
    return roundEven(value, remainder, @as(u128, 1) << (shift - 1), false);
}

noinline fn roundSubnormal(sign: u128, product: Product, shift: i32) f128 {
    @branchHint(.cold);
    // A normalized product fits in 226 bits. A larger shift places even
    // its highest bit below the midpoint between zero and the first subnormal.
    if (shift > 226) return @bitCast(sign);
    const rounded = if (shift < 128)
        roundFromLow(product, @intCast(shift))
    else if (shift == 128)
        roundEven(product.high, product.low, @as(u128, 1) << 127, false)
    else blk: {
        const upper_shift: u7 = @intCast(shift - 128);
        const remainder = product.high & ((@as(u128, 1) << upper_shift) - 1);
        break :blk roundEven(product.high >> upper_shift, remainder, @as(u128, 1) << (upper_shift - 1), product.low != 0);
    };
    // A carry into bit 112 encodes the smallest normal directly.
    return @bitCast(sign | rounded);
}

inline fn roundProduct(sign: u128, product: Product, exponent: i32) f128 {
    const leading: u7 = @intFromBool(product.high & (@as(u128, 1) << 97) != 0);
    const shift: u7 = fraction_bits + leading;
    var biased = exponent + leading;
    if (biased <= 0) return roundSubnormal(sign, product, @as(i32, shift) + 1 - biased);
    if (biased >= exponent_mask) return @bitCast(sign | (@as(u128, exponent_mask) << fraction_bits));
    const rounded = roundFromLow(product, shift);
    if (rounded == hidden << 1) biased += 1;
    return @bitCast(sign | (@as(u128, @intCast(biased)) << fraction_bits) | (rounded & fraction_mask));
}

const Finite = struct { significand: u128, exponent: i32 };

fn normalize(fraction: u128, exponent: u15) Finite {
    if (exponent != 0) return .{ .significand = hidden | fraction, .exponent = exponent };
    // The nonzero subnormal has at most 112 significand bits. Shift its
    // leading bit into position 112 and adjust the effective exponent.
    const shift: u7 = @intCast(@clz(fraction) - 15);
    return .{ .significand = fraction << shift, .exponent = 1 - @as(i32, shift) };
}

noinline fn multiplyWithSubnormal(sign: u128, a_fraction: u128, b_fraction: u128, ea: u15, eb: u15) f128 {
    @branchHint(.cold);
    const a = normalize(a_fraction, ea);
    const b = normalize(b_fraction, eb);
    return roundProduct(sign, multiplySignificands(a.significand, b.significand), a.exponent + b.exponent - exponent_bias);
}

noinline fn stockProduct(a: f128, b: f128) f128 {
    @branchHint(.cold);
    @setFloatMode(.strict);
    return a * b;
}

/// Call under nearest-even rounding with gradual underflow and masked
/// exceptions. Nonfinite operands use the stock operation.
pub noinline fn mulNearestEven(a: f128, b: f128) f128 {
    const a_bits: u128 = @bitCast(a);
    const b_bits: u128 = @bitCast(b);
    const ea: u15 = @truncate(a_bits >> fraction_bits);
    const eb: u15 = @truncate(b_bits >> fraction_bits);
    if (ea == exponent_mask or eb == exponent_mask) return stockProduct(a, b);

    const sign = (a_bits ^ b_bits) & sign_mask;
    const a_fraction = a_bits & fraction_mask;
    const b_fraction = b_bits & fraction_mask;
    if (ea == 0 or eb == 0) {
        if ((ea == 0 and a_fraction == 0) or (eb == 0 and b_fraction == 0)) return @bitCast(sign);
        return multiplyWithSubnormal(sign, a_fraction, b_fraction, ea, eb);
    }
    const product = multiplySignificands(hidden | a_fraction, hidden | b_fraction);
    return roundProduct(sign, product, @as(i32, ea) + @as(i32, eb) - exponent_bias);
}

/// Add two nonnegative finite binary128 normals or +0, with one nearest-even
/// rounding. Each incoming square is at most 2^2048, so even a usize count
/// of squares cannot approach binary128 overflow.
pub inline fn addSquares(a: u128, b: u128) u128 {
    const high = @max(a, b);
    const low = @min(a, b);
    if (low == 0) return high;

    const high_exponent: u15 = @truncate(high >> 112);
    const low_exponent: u15 = @truncate(low >> 112);
    const distance = high_exponent - low_exponent;
    // A gap of 114 exponents places even the largest smaller addend
    // strictly below half an ulp of the accumulator.
    if (distance >= 114) return high;
    const shift: u7 = @intCast(distance);
    const shifted_low = ((low & fraction_mask) | hidden) << 3;
    const aligned = shifted_low >> shift;
    const sticky: u128 = @intFromBool(aligned << shift != shifted_low);
    var sum = (((high & fraction_mask) | hidden) << 3) + (aligned | sticky);
    var exponent = high_exponent;
    if (sum >= hidden << 4) {
        sum = (sum >> 1) | (sum & 1);
        exponent += 1;
    }
    const significand = sum >> 3;
    const remainder = sum & 7;
    const round_up: u128 = @intFromBool(remainder > 4 or (remainder == 4 and significand & 1 != 0));
    return (@as(u128, exponent) << 112) + (significand - hidden) + round_up;
}
