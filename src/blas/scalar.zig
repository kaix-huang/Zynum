// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Shared CPU scalar arithmetic. Keep this leaf next to the public scalar
//! declarations so independently compiled BLAS objects can import it too.
//! It has no dependency on BLAS operations, dispatch or execution resources.
const std = @import("std");
const types = @import("types.zig");

pub const ComplexF32 = types.ComplexF32;
pub const ComplexF64 = types.ComplexF64;

pub fn isComplex(comptime T: type) bool {
    return T == ComplexF32 or T == ComplexF64;
}

pub fn Real(comptime T: type) type {
    return if (T == ComplexF32) f32 else if (T == ComplexF64) f64 else T;
}

/// Reinterpret native-memory complex pairs while preserving real/imaginary
/// order. Zig 0.17's logical @bitCast would reverse each pair on big-endian
/// targets when changing the vector element width from u64 to f32.
pub inline fn complexF32Lanes(comptime count: comptime_int, bits: @Vector(count, u64)) @Vector(2 * count, f32) {
    const words: [count]u64 = bits;
    return @as(*align(1) const [2 * count]f32, @ptrCast(&words)).*;
}

/// Encode interleaved real/imaginary lanes as native-memory complex pairs.
pub inline fn complexF32Bits(comptime count: comptime_int, lanes: @Vector(2 * count, f32)) @Vector(count, u64) {
    const components: [2 * count]f32 = lanes;
    return @as(*align(1) const [count]u64, @ptrCast(&components)).*;
}

pub fn zero(comptime T: type) T {
    return if (T == ComplexF32)
        .{ .re = 0, .im = 0 }
    else if (T == ComplexF64)
        .{ .re = 0, .im = 0 }
    else
        0;
}

pub fn one(comptime T: type) T {
    return if (T == ComplexF32)
        .{ .re = 1, .im = 0 }
    else if (T == ComplexF64)
        .{ .re = 1, .im = 0 }
    else
        1;
}

pub fn realScalar(comptime T: type, x: Real(T)) T {
    return if (T == ComplexF32)
        .{ .re = x, .im = 0 }
    else if (T == ComplexF64)
        .{ .re = x, .im = 0 }
    else
        x;
}

pub fn add(comptime T: type, a: T, b: T) T {
    return if (T == ComplexF32 or T == ComplexF64)
        .{ .re = a.re + b.re, .im = a.im + b.im }
    else
        a + b;
}

pub fn sub(comptime T: type, a: T, b: T) T {
    return if (T == ComplexF32 or T == ComplexF64)
        .{ .re = a.re - b.re, .im = a.im - b.im }
    else
        a - b;
}

pub fn neg(comptime T: type, a: T) T {
    return if (T == ComplexF32 or T == ComplexF64)
        .{ .re = -a.re, .im = -a.im }
    else
        -a;
}

pub fn mul(comptime T: type, a: T, b: T) T {
    return if (T == ComplexF32 or T == ComplexF64)
        .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re }
    else
        a * b;
}

// Squaring these components and adding up to four products is safe in R.
// Restrict the test to nonzero components so a purely real diagonal stays
// on the same inexpensive path. Extreme finite operands fit exactly in the
// wider product format, including subnormal inputs and cancellation terms.
fn ordinaryProductComponent(comptime R: type, x: R) bool {
    const lo = comptime @sqrt(std.math.floatMin(R));
    const hi = comptime @sqrt(std.math.floatMax(R)) / 4;
    return x == 0 or (@abs(x) >= lo and @abs(x) <= hi);
}

pub fn ordinaryComplexProducts(comptime T: type, a: T, b: T) bool {
    const R = Real(T);
    return ordinaryProductComponent(R, a.re) and ordinaryProductComponent(R, a.im) and
        ordinaryProductComponent(R, b.re) and ordinaryProductComponent(R, b.im);
}

fn divideComponents(comptime T: type, comptime W: type, a: T, b: T) T {
    const ar: W = a.re;
    const ai: W = a.im;
    const br: W = b.re;
    const bi: W = b.im;
    const den = br * br + bi * bi;
    return .{
        .re = @floatCast((ar * br + ai * bi) / den),
        .im = @floatCast((ai * br - ar * bi) / den),
    };
}

pub fn divv(comptime T: type, a: T, b: T) T {
    if (T == ComplexF32 or T == ComplexF64) {
        if (ordinaryComplexProducts(T, a, b))
            return divideComponents(T, Real(T), a, b);
        return divideComponents(T, if (T == ComplexF32) f64 else f128, a, b);
    }
    return a / b;
}

pub fn conj(comptime T: type, a: T) T {
    return if (T == ComplexF32 or T == ComplexF64)
        .{ .re = a.re, .im = -a.im }
    else
        a;
}

pub fn maybeConj(comptime T: type, a: T, do_conj: bool) T {
    return if (do_conj) conj(T, a) else a;
}

pub fn realPart(comptime T: type, a: T) Real(T) {
    return if (T == ComplexF32 or T == ComplexF64) a.re else a;
}

pub fn imagPart(comptime T: type, a: T) Real(T) {
    return if (T == ComplexF32 or T == ComplexF64) a.im else 0;
}

pub fn isZero(comptime T: type, a: T) bool {
    return if (T == ComplexF32 or T == ComplexF64) a.re == 0 and a.im == 0 else a == 0;
}

/// Test the stored representation even when subnormal arithmetic is flushed.
/// Use for shape, addressing and exact data constraints that must agree
/// across callbacks and workers with different floating-point controls.
pub inline fn isZeroEncoding(comptime T: type, a: T) bool {
    if (comptime isComplex(T)) return isZeroEncoding(Real(T), a.re) and isZeroEncoding(Real(T), a.im);
    if (T != f32 and T != f64) @compileError("expected a binary32 or binary64 coefficient");
    // Without a separate integer read LLVM may convert the mask back to
    // a floating compare, which treats a subnormal as zero under FZ/DAZ.
    const U = @Int(.unsigned, @bitSizeOf(T));
    const bits: U = @bitCast(a);
    const raw: *const volatile U = &bits;
    return raw.* << 1 == 0;
}

pub fn isOne(comptime T: type, a: T) bool {
    return if (T == ComplexF32 or T == ComplexF64) a.re == 1 and a.im == 0 else a == 1;
}

pub fn abs1(comptime T: type, a: T) Real(T) {
    return if (T == ComplexF32 or T == ComplexF64) @abs(a.re) + @abs(a.im) else @abs(a);
}

pub fn abs2(comptime T: type, a: T) Real(T) {
    return if (T == ComplexF32 or T == ComplexF64) @sqrt(a.re * a.re + a.im * a.im) else @abs(a);
}

/// Test the encoding without performing any floating-point operations.
/// Comparing an exact subnormal result with floatMax would set the x86
/// denormal-operand flag even if no later arithmetic ever uses that value.
pub inline fn finiteVector(comptime T: type, comptime lanes: usize, values: @Vector(lanes, T)) bool {
    if (T != f32 and T != f64) @compileError("unsupported floating-point component");
    const Bits = @Vector(lanes, if (T == f32) u32 else u64);
    const exponent: Bits = @splat(@bitCast(std.math.inf(T)));
    return !@reduce(.Or, (@as(Bits, @bitCast(values)) & exponent) == exponent);
}

/// Check contiguous real or interleaved complex values by their exponent bits.
pub fn allFinite(comptime T: type, values: []const T) bool {
    const is_real = T == f32 or T == f64;
    const R = if (is_real) T else @FieldType(T, "re");
    if (R != f32 and R != f64) @compileError("unsupported floating-point component");
    if (!is_real and (@FieldType(T, "im") != R or @sizeOf(T) != 2 * @sizeOf(R) or
        @offsetOf(T, "re") != 0 or @offsetOf(T, "im") != @sizeOf(R)))
        @compileError("expected adjacent real and imaginary components");
    const U = if (R == f32) u32 else u64;
    const native_lanes = std.simd.suggestVectorLength(U) orelse 1;
    const lanes = @max(native_lanes, 8);
    const Vector = @Vector(lanes, R);
    // Complex storage has two contiguous components. Test all components
    // with one branch per group and read only complete elements.
    const components = if (is_real) 1 else 2;
    const block = lanes / components;
    var i: usize = 0;
    if (comptime native_lanes >= 2 and lanes % components == 0) {
        while (values.len - i >= block) : (i += block) {
            const group: *align(@alignOf(T)) const Vector = @ptrCast(values.ptr + i);
            if (!finiteVector(R, lanes, group.*)) return false;
        }
    }
    for (values[i..]) |value| {
        const valid = if (is_real) std.math.isFinite(value) else std.math.isFinite(value.re) and std.math.isFinite(value.im);
        if (!valid) return false;
    }
    return true;
}
