// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Compensated butterflies shared by real and cosine transforms.
//! The caller owns storage, range checks and the fallback decision.
const std = @import("std");

// Two binary64 terms per component. The product residual uses an FMA when
// available and error-free splitting otherwise. The admitted exponent
// range keeps both the products and their residuals in normal arithmetic.
// Roots are periodically anchored in binary128 to bound recurrence error.
pub const Scalar = extern struct { hi: f64, lo: f64 = 0 };
pub const Complex = extern struct { re: Scalar, im: Scalar };

pub inline fn fromWide(x: f128) Scalar {
    const hi: f64 = @floatCast(x);
    return .{ .hi = hi, .lo = @floatCast(x - @as(f128, hi)) };
}

pub inline fn twoSum(a: f64, b: f64) Scalar {
    @setFloatMode(.strict);
    const sum = a + b;
    const v = sum - a;
    return .{ .hi = sum, .lo = (a - (sum - v)) + (b - v) };
}

pub inline fn scalarAdd(a: Scalar, b: Scalar) Scalar {
    @setFloatMode(.strict);
    const s = twoSum(a.hi, b.hi);
    return twoSum(s.hi, s.lo + (a.lo + b.lo));
}

pub inline fn neg(a: Scalar) Scalar {
    return .{ .hi = -a.hi, .lo = -a.lo };
}

pub inline fn scalarSub(a: Scalar, b: Scalar) Scalar {
    return scalarAdd(a, neg(b));
}

pub inline fn product(a: Scalar, b: Scalar) Scalar {
    @setFloatMode(.strict);
    const rounded = a.hi * b.hi;
    const residual = productTail(a.hi, b.hi, rounded);
    return twoSum(rounded, residual + (a.hi * b.lo + a.lo * b.hi));
}

pub inline fn complexProduct(a: Complex, b: Complex) Complex {
    return .{
        .re = scalarSub(product(a.re, b.re), product(a.im, b.im)),
        .im = scalarAdd(product(a.re, b.im), product(a.im, b.re)),
    };
}

inline fn complexAdd(a: Complex, b: Complex) Complex {
    return .{ .re = scalarAdd(a.re, b.re), .im = scalarAdd(a.im, b.im) };
}

inline fn complexSub(a: Complex, b: Complex) Complex {
    return .{ .re = scalarSub(a.re, b.re), .im = scalarSub(a.im, b.im) };
}

/// Forward radix-2 FFT of packed pairs. Supply a phase anchor with the
/// same sign and exact quarter turns used by the widened transform.
pub fn radix(data: []Complex, comptime root: anytype) void {
    const n = data.len;
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while (j & bit != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) std.mem.swap(Complex, &data[i], &data[j]);
    }
    const block_len = 64;
    var roots: [block_len]Complex = undefined;
    var len: usize = 2;
    while (len <= n) : (len *= 2) {
        const half_len = len / 2;
        const step = root(1, len);
        var first: usize = 0;
        while (first < half_len) : (first += block_len) {
            const span = @min(block_len, half_len - first);
            roots[0] = root(first, len);
            for (1..span) |k| roots[k] = complexProduct(roots[k - 1], step);
            var base: usize = first;
            while (base < n) : (base += len) {
                for (0..span) |k| {
                    const index = base + k;
                    const u = data[index];
                    const high = data[index + half_len];
                    const v = if (first + k == 0)
                        high
                    else if (4 * (first + k) == len)
                        Complex{ .re = high.im, .im = neg(high.re) }
                    else
                        complexProduct(high, roots[k]);
                    data[index] = complexAdd(u, v);
                    data[index + half_len] = complexSub(u, v);
                }
            }
        }
    }
}

inline fn half(a: Scalar) Scalar {
    return .{ .hi = a.hi * 0.5, .lo = a.lo * 0.5 };
}

pub fn projectDct(value: Complex, rotation: Complex) [2]Scalar {
    return .{
        scalarSub(product(value.re, rotation.re), product(value.im, rotation.im)),
        neg(scalarAdd(product(value.re, rotation.im), product(value.im, rotation.re))),
    };
}

// The two Fourier bins of a packed real transform. For an m-point
// FFT of adjacent pairs, X_k = E_k + w*O_k and X_(m-k) = conj(E_k-w*O_k).
pub fn pairedReal(data: []const Complex, k: usize, w: Complex) [2]Complex {
    const a = data[k];
    const b = data[data.len - k];
    const even: Complex = .{ .re = half(scalarAdd(a.re, b.re)), .im = half(scalarSub(a.im, b.im)) };
    const odd: Complex = .{ .re = half(scalarAdd(a.im, b.im)), .im = half(scalarSub(b.re, a.re)) };
    const shifted = complexProduct(w, odd);
    const other = complexSub(even, shifted);
    return .{ complexAdd(even, shifted), .{ .re = other.re, .im = neg(other.im) } };
}

pub inline fn productTail(x: f64, y: f64, rounded: f64) f64 {
    @setFloatMode(.strict);
    const target = @import("builtin").target;
    if (comptime target.cpu.arch.isAarch64() or
        (target.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(target.cpu.features, .fma)))
        return @mulAdd(f64, x, y, -rounded);
    // Both callers bound the exponent range before using Dekker splitting.
    const split = 134217729.0;
    const cx = split * x;
    const xh = cx - (cx - x);
    const xl = x - xh;
    const cy = split * y;
    const yh = cy - (cy - y);
    const yl = y - yh;
    const err1 = rounded - xh * yh;
    const err2 = err1 - xl * yh;
    const err3 = err2 - xh * yl;
    return xl * yl - err3;
}
