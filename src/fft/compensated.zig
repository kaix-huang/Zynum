// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Compensated butterflies shared by Fourier and cosine transforms.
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
    radixImpl(@This(), data, root);
}

fn radixImpl(comptime Expansion: type, data: []Expansion.Complex, comptime root: anytype) void {
    const ComplexType = Expansion.Complex;
    const n = data.len;
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while (j & bit != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) std.mem.swap(ComplexType, &data[i], &data[j]);
    }
    const block_len = 64;
    var roots: [block_len]ComplexType = undefined;
    var len: usize = 2;
    while (len <= n) : (len *= 2) {
        const half_len = len / 2;
        const step = root(1, len);
        var next = ComplexType{ .re = .{ .hi = 1 }, .im = .{ .hi = 0 } };
        var first: usize = 0;
        while (first < half_len) : (first += block_len) {
            const span = @min(block_len, half_len - first);
            roots[0] = if (Expansion == Extended) next else root(first, len);
            for (1..span) |k| roots[k] = Expansion.complexProduct(roots[k - 1], step);
            // Three terms permit a complete half-period recurrence:
            // even n steps at n <= 2^20 amplify the primitive's error
            // by far less than the precision gained by the third term.
            if (Expansion == Extended) next = Expansion.complexProduct(roots[span - 1], step);
            var base: usize = first;
            while (base < n) : (base += len) {
                for (0..span) |k| {
                    const index = base + k;
                    const u = data[index];
                    const high = data[index + half_len];
                    const v = if (first + k == 0)
                        high
                    else if (4 * (first + k) == len)
                        ComplexType{ .re = high.im, .im = Expansion.neg(high.re) }
                    else
                        Expansion.complexProduct(high, roots[k]);
                    data[index] = Expansion.complexAdd(u, v);
                    data[index + half_len] = Expansion.complexSub(u, v);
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

// A third binary64 term carries the residual of the compensated
// butterflies. This leaves enough absolute precision to resolve small
// real coefficients after packing the two Hermitian parity spectra.
pub const Extended = struct {
    const Wide = @This();
    pub const Scalar = extern struct { hi: f64, mid: f64 = 0, lo: f64 = 0 };
    pub const Complex = extern struct { re: Wide.Scalar, im: Wide.Scalar };

    inline fn renormalize(a: f64, b: f64, c: f64) Wide.Scalar {
        const t = twoSum(b, c);
        const s = twoSum(a, t.hi);
        const u = twoSum(s.lo, t.lo);
        const v = twoSum(s.hi, u.hi);
        const w = twoSum(v.lo, u.lo);
        const q = twoSum(v.hi, w.hi);
        const r = twoSum(q.lo, w.lo);
        return if (q.hi == 0) .{ .hi = r.hi, .mid = r.lo } else .{ .hi = q.hi, .mid = r.hi, .lo = r.lo };
    }

    pub inline fn addInput(a: f64, b: f64) Wide.Scalar {
        const s = twoSum(a, b);
        return .{ .hi = s.hi, .mid = s.lo };
    }

    pub inline fn scalarAdd(a: Wide.Scalar, b: Wide.Scalar) Wide.Scalar {
        @setFloatMode(.strict);
        const s = twoSum(a.hi, b.hi);
        const t = twoSum(a.mid, b.mid);
        const v = twoSum(s.lo, t.hi);
        const u = twoSum(s.hi, v.hi);
        return renormalize(u.hi, u.lo, v.lo + t.lo + (a.lo + b.lo));
    }

    pub inline fn neg(a: Wide.Scalar) Wide.Scalar {
        return .{ .hi = -a.hi, .mid = -a.mid, .lo = -a.lo };
    }

    pub inline fn scalarSub(a: Wide.Scalar, b: Wide.Scalar) Wide.Scalar {
        return Wide.scalarAdd(a, Wide.neg(b));
    }

    inline fn product(a: Wide.Scalar, b: Wide.Scalar) Wide.Scalar {
        @setFloatMode(.strict);
        const hh = a.hi * b.hi;
        const hm = a.hi * b.mid;
        const mh = a.mid * b.hi;
        const s = twoSum(productTail(a.hi, b.hi, hh), hm);
        const t = twoSum(s.hi, mh);
        const u = twoSum(hh, t.hi);
        const cross = a.hi * b.lo + a.mid * b.mid + a.lo * b.hi;
        const tail = s.lo + t.lo + productTail(a.hi, b.mid, hm) + productTail(a.mid, b.hi, mh) + cross;
        return renormalize(u.hi, u.lo, tail);
    }

    inline fn divideInt(a: Wide.Scalar, d: f64) Wide.Scalar {
        @setFloatMode(.strict);
        const q = a.hi / d;
        const r = Wide.scalarSub(a, Wide.product(.{ .hi = q }, .{ .hi = d }));
        const m = r.hi / d;
        const t = Wide.scalarSub(r, Wide.product(.{ .hi = m }, .{ .hi = d }));
        return renormalize(q, m, t.hi / d);
    }

    pub inline fn complexProduct(a: Wide.Complex, b: Wide.Complex) Wide.Complex {
        return .{ .re = Wide.scalarSub(Wide.product(a.re, b.re), Wide.product(a.im, b.im)), .im = Wide.scalarAdd(Wide.product(a.re, b.im), Wide.product(a.im, b.re)) };
    }

    inline fn complexAdd(a: Wide.Complex, b: Wide.Complex) Wide.Complex {
        return .{ .re = Wide.scalarAdd(a.re, b.re), .im = Wide.scalarAdd(a.im, b.im) };
    }

    inline fn complexSub(a: Wide.Complex, b: Wide.Complex) Wide.Complex {
        return .{ .re = Wide.scalarSub(a.re, b.re), .im = Wide.scalarSub(a.im, b.im) };
    }

    pub fn radix(data: []Wide.Complex, comptime phase: anytype) void {
        radixImpl(Wide, data, phase);
    }

    // For a power-of-two denominator the reduced angle multiplier is
    // binary-exact. Use all three terms of pi/2 and a Taylor recurrence
    // on [-pi/4, pi/4], including the residual of each division.
    pub fn root(numerator: usize, denominator: usize) Wide.Complex {
        const quarter = (4 * numerator + denominator / 2) / denominator;
        const residue = @as(i64, @intCast(4 * numerator)) - @as(i64, @intCast(quarter * denominator));
        const factor = @as(f64, @floatFromInt(residue)) / @as(f64, @floatFromInt(denominator));
        const pi_over_two: Wide.Scalar = .{ .hi = 0x1.921fb54442d18p+0, .mid = 0x1.1a62633145c07p-54, .lo = -0x1.f1976b7ed8fbcp-110 };
        const angle = Wide.product(pi_over_two, .{ .hi = factor });
        const square = Wide.neg(Wide.product(angle, angle));
        var si = angle;
        var co: Wide.Scalar = .{ .hi = 1 };
        var st = si;
        var ct = co;
        if (residue != 0) for (1..21) |j| {
            st = divideInt(Wide.product(st, square), @floatFromInt((2 * j) * (2 * j + 1)));
            ct = divideInt(Wide.product(ct, square), @floatFromInt((2 * j) * (2 * j - 1)));
            si = Wide.scalarAdd(si, st);
            co = Wide.scalarAdd(co, ct);
        };
        return switch (quarter % 4) {
            0 => .{ .re = co, .im = Wide.neg(si) },
            1 => .{ .re = Wide.neg(si), .im = Wide.neg(co) },
            2 => .{ .re = Wide.neg(co), .im = si },
            3 => .{ .re = si, .im = co },
            else => unreachable,
        };
    }
};
