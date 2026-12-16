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
    const biased = exponent + leading;
    if (biased <= 0) return roundSubnormal(sign, product, @as(i32, shift) + 1 - biased);
    if (biased >= exponent_mask) return @bitCast(sign | (@as(u128, exponent_mask) << fraction_bits));
    // A product of two normal significands has its leading bit at 224
    // or 225. Retain the top bits, one guard bit and a jammed low bit.
    // Shifting to normalize must keep any discarded nonzero bit sticky.
    const top = (product.high << 17) | (product.low >> 111);
    const sticky: u128 = @intFromBool(product.low << 17 != 0);
    const extended = ((top << 1) >> leading) | sticky;
    const rounded = (extended + 1 + ((extended >> 2) & 1)) >> 2;
    // Include the implicit leading one. A rounding carry advances the
    // exponent, including the finite-to-infinity boundary.
    return @bitCast(sign | ((@as(u128, @intCast(biased - 1)) << fraction_bits) + rounded));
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

// Align two significands with three extra bits for rounding. The low bit
// also records whether any nonzero bit was lost to the right shift.
inline fn alignedTerm(bits: u128, distance: u7) u128 {
    const term = ((bits & fraction_mask) | hidden) << 3;
    const aligned = term >> distance;
    return aligned | @as(u128, @intFromBool(aligned << distance != term));
}

inline fn packSum(exponent: u15, sum: u128) u128 {
    // Adding three rounds remainders 5...7 up. Add the low retained bit
    // as well so the halfway remainder 4 always rounds to an even value.
    const rounded = (sum + 3 + ((sum >> 3) & 1)) >> 3;
    return (@as(u128, exponent - 1) << fraction_bits) + rounded;
}

/// Add two nonnegative finite binary128 normals or +0, with one nearest-even
/// rounding. Each incoming square is at most 2^2048, so even a usize count
/// of squares cannot approach binary128 overflow.
pub inline fn addSquares(a: u128, b: u128) u128 {
    const high = @max(a, b);
    const low = @min(a, b);
    if (low == 0) return high;

    const high_exponent: u15 = @truncate(high >> fraction_bits);
    const low_exponent: u15 = @truncate(low >> fraction_bits);
    const distance = high_exponent - low_exponent;
    // A gap of 114 exponents places even the largest smaller addend
    // strictly below half an ulp of the accumulator.
    if (distance >= 114) return high;
    var sum = alignedTerm(high, 0) + alignedTerm(low, @intCast(distance));
    var exponent = high_exponent;
    if (sum >= hidden << 4) {
        sum = (sum >> 1) | (sum & 1);
        exponent += 1;
    }
    return packSum(exponent, sum);
}

/// Multiply a coefficient by a binary64 element at binary128 precision.
/// The element's 53 significant bits occupy a single limb. Aligning its
/// product by 60 bits lets us reuse the full-precision rounding path.
pub inline fn mulF64NearestEven(coefficient: f128, element: f64) f128 {
    const a: u128 = @bitCast(coefficient);
    const b: u64 = @bitCast(element);
    const ea: u15 = @truncate(a >> fraction_bits);
    const eb: u11 = @truncate(b >> 52);
    if (ea == 0 or ea == exponent_mask or eb == 0 or eb == 0x7ff) {
        @branchHint(.unlikely);
        return coefficient * element;
    }

    const leading = @as(u64, 1) << 52;
    const b_sig = leading | (b & (leading - 1));
    const a_high: u64 = @intCast(((a & fraction_mask) | hidden) >> 64);
    const a_low: u64 = @truncate(a);
    const low = @as(u128, a_low) * b_sig;
    const high = @as(u128, a_high) * b_sig + (low >> 64);
    const product = Product{
        .low = (@as(u128, @as(u64, @truncate(low))) << 60) | (high << 124),
        .high = high >> 4,
    };
    const sign = (a ^ (@as(u128, b) << 64)) & sign_mask;
    return roundProduct(sign, product, @as(i32, ea) + @as(i32, eb) - 1023);
}

/// Nearest-even addition for software binary128 under default controls.
/// Keep zero, subnormal, nonfinite and extreme exponents on the original
/// path. A difference of two normals can lose up to 113 leading bits.
/// The upper endpoint reserves room for both a carry and final rounding.
pub noinline fn addNearestEven(a: f128, b: f128) f128 {
    const ab: u128 = @bitCast(a);
    const bb: u128 = @bitCast(b);
    const ma = ab & ~sign_mask;
    const mb = bb & ~sign_mask;
    const high = @max(ma, mb);
    const low = @min(ma, mb);
    const sign = (if (ma >= mb) ab else bb) & sign_mask;
    const he: u15 = @truncate(high >> fraction_bits);
    const le: u15 = @truncate(low >> fraction_bits);
    if (le == 0 or he <= 113 or he >= 0x7ffe) {
        @branchHint(.unlikely);
        return a + b;
    }
    // Below a power of two the spacing is half as large. At distance
    // 114 an opposite-signed term can still change the rounded result.
    const distance = he - le;
    if (distance >= 115) return @bitCast(sign | high);
    const x = alignedTerm(high, 0);
    const term = alignedTerm(low, @intCast(distance));
    var sum = if ((ab ^ bb) & sign_mask == 0) x + term else x - term;
    if (sum == 0) return 0;

    var exponent = he;
    if (sum >= hidden << 4) {
        sum = (sum >> 1) | (sum & 1);
        exponent += 1;
    } else if (sum < hidden << 3) {
        // Close subtraction has exact alignment. A jammed low bit can
        // move left by at most one place and stays below the half bit.
        const left: u7 = @intCast(@clz(sum) - @clz(hidden << 3));
        sum <<= left;
        exponent -= left;
    }
    return @bitCast(sign | packSum(exponent, sum));
}

const extra_fraction_bits = fraction_bits - 52;
const bias_offset = exponent_bias - 1023;

/// Rebase normal binary64 values exactly. The compiler handles signed
/// zeros, subnormals and special values.
pub inline fn widenF64(value: f64) f128 {
    const bits: u64 = @bitCast(value);
    const e: u11 = @truncate(bits >> 52);
    if (e == 0 or e == 0x7ff) {
        @branchHint(.unlikely);
        return value;
    }
    const sign = @as(u128, bits) << 64 & sign_mask;
    const magnitude = @as(u128, bits & 0x7fff_ffff_ffff_ffff) << extra_fraction_bits;
    return @bitCast(sign | (magnitude + (@as(u128, bias_offset) << fraction_bits)));
}

/// Round once while converting to binary64. Near the underflow and
/// overflow boundaries keep the compiler's complete conversion path.
pub inline fn narrowF64NearestEven(value: f128) f64 {
    const bits: u128 = @bitCast(value);
    const e: u15 = @truncate(bits >> fraction_bits);
    if (e <= bias_offset or e >= bias_offset + 2046) {
        @branchHint(.unlikely);
        return @floatCast(value);
    }
    const magnitude = (bits & ~sign_mask) - (@as(u128, bias_offset) << fraction_bits);
    const midpoint = @as(u128, 1) << (extra_fraction_bits - 1);
    const rounded = (magnitude + (midpoint - 1) + ((magnitude >> extra_fraction_bits) & 1)) >> extra_fraction_bits;
    const sign: u64 = @truncate((bits & sign_mask) >> 64);
    return @bitCast(sign | @as(u64, @intCast(rounded)));
}
