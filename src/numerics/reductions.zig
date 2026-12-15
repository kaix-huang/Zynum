// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Shared stable local reductions. No admission, allocation or communication.
const std = @import("std");
const scalar = @import("../blas/scalar.zig");
const execution = @import("zynum-execution");
const binary128 = @import("binary128.zig");
const floating_point = @import("floating_point.zig");
const arithmetic = @import("recurrence_arithmetic.zig");
/// Shared borrowed scalar reductions for native operator algorithms.
pub fn Reduction(comptime T: type) type {
    return struct {
        context: *const anyopaque,
        inner_fn: *const fn (*const anyopaque, *const execution.context.Operation, []const T, []const T) anyerror!T,
        norm_fn: *const fn (*const anyopaque, *const execution.context.Operation, []const T) anyerror!scalar.Real(T),
    };
}
pub fn inner(comptime T: type, operation: *const execution.context.Operation, reduction: ?Reduction(T), x: []const T, y: []const T) !T {
    const value = if (reduction) |r| try r.inner_fn(r.context, operation, x, y) else try localInner(T, x, y);
    if (!finite(T, value)) return error.NonFiniteReduction;
    return value;
}
pub fn norm(comptime T: type, operation: *const execution.context.Operation, reduction: ?Reduction(T), x: []const T) !scalar.Real(T) {
    const value = if (reduction) |r| try r.norm_fn(r.context, operation, x) else try localNorm(T, x);
    if (!std.math.isFinite(value) or value < 0) return error.NonFiniteReduction;
    return value;
}
fn wide(comptime T: type) type {
    return if (scalar.Real(T) == f32) f64 else f128;
}
pub fn finite(comptime T: type, x: T) bool {
    return if (comptime scalar.isComplex(T)) std.math.isFinite(x.re) and std.math.isFinite(x.im) else std.math.isFinite(x);
}
fn checkFinite(comptime T: type, values: []const T) !void {
    for (values) |x| if (!finite(T, x)) return error.NonFiniteInput;
}
/// Stable local reductions are public internal helpers for caller composition.
/// They neither admit execution nor perform communication.
pub fn localInner(comptime T: type, x: []const T, y: []const T) !T {
    if (x.len != y.len) return error.DimensionMismatch;
    try checkFinite(T, x);
    try checkFinite(T, y);
    if (T == f64 and @import("builtin").target.cpu.arch == .aarch64 and floating_point.defaultWideControls()) {
        var sum: f128 = 0;
        for (x, y) |a, b| sum = binary128.addNearestEven(sum, arithmetic.multiplyF64Wide(a, b));
        const value = binary128.narrowF64NearestEven(sum);
        if (!std.math.isFinite(value)) return error.NonFiniteReduction;
        return value;
    }
    const W = wide(T);
    var re: W = 0;
    var im: W = 0;
    for (x, y) |a, b| {
        if (comptime scalar.isComplex(T)) {
            re += @as(W, a.re) * b.re + @as(W, a.im) * b.im;
            im += @as(W, a.re) * b.im - @as(W, a.im) * b.re;
        } else if (comptime T == f64) {
            re += arithmetic.multiplyF64Wide(a, b);
        } else re += @as(W, a) * b;
    }
    const result: T = if (comptime scalar.isComplex(T)) .{ .re = @floatCast(re), .im = @floatCast(im) } else @floatCast(re);
    if (!finite(T, result)) return error.NonFiniteReduction;
    return result;
}

noinline fn sumSquaresF64Nearest(values: []const f64) f128 {
    var sum: u128 = 0;
    for (values) |value| sum = binary128.addSquares(sum, @bitCast(arithmetic.multiplyF64Wide(value, value)));
    return @bitCast(sum);
}

pub fn localNorm(comptime T: type, x: []const T) !scalar.Real(T) {
    try checkFinite(T, x);
    const W = wide(T);
    if (T == f64 and floating_point.defaultWideControls()) {
        const result: f64 = @floatCast(@sqrt(sumSquaresF64Nearest(x)));
        if (!std.math.isFinite(result)) return error.NonFiniteReduction;
        return result;
    }
    var sum: W = 0;
    for (x) |a| {
        if (comptime scalar.isComplex(T)) {
            sum += @as(W, a.re) * a.re + @as(W, a.im) * a.im;
        } else if (comptime T == f64) {
            sum += arithmetic.multiplyF64Wide(a, a);
        } else sum += @as(W, a) * a;
    }
    const result: scalar.Real(T) = @floatCast(@sqrt(sum));
    if (!std.math.isFinite(result)) return error.NonFiniteReduction;
    return result;
}
