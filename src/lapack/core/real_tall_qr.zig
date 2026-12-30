// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Widened compact Householder QR over normalized real matrices. Caller owns
//! checked geometry, scaling, numerical admission and workspace.
const std = @import("std");
const exact = @import("../../numerics/binary128.zig");

pub fn addTerm(comptime W: type, sum: *W, correction: *W, value: W) void {
    const term = value - correction.*;
    const next = sum.* + term;
    correction.* = (next - sum.*) - term;
    sum.* = next;
}

// The accelerated route uses the existing nearest-even binary128
// additions and subtractions in the same compensated recurrence. Products
// and divisions retain the stock arithmetic and original operation order.
inline fn add(comptime W: type, comptime nearest: bool, a: W, b: W) W {
    return if (comptime nearest) exact.addNearestEven(a, b) else a + b;
}
inline fn sub(comptime W: type, comptime nearest: bool, a: W, b: W) W {
    return if (comptime nearest) exact.addNearestEven(a, -b) else a - b;
}

fn addTermWithOps(comptime W: type, comptime nearest: bool, sum: *W, correction: *W, value: W) void {
    if (comptime !nearest) {
        addTerm(W, sum, correction, value);
        return;
    }
    const term = sub(W, nearest, value, correction.*);
    const next = add(W, nearest, sum.*, term);
    correction.* = sub(W, nearest, sub(W, nearest, next, sum.*), term);
    sum.* = next;
}

pub fn applyReflector(comptime W: type, vector: []const W, tau: W, target: []W) void {
    applyReflectorWithOps(W, false, vector, tau, target);
}

/// Call under default wide controls with finite operands.
pub fn applyReflectorNearestEven(vector: []const f128, tau: f128, target: []f128) void {
    applyReflectorWithOps(f128, true, vector, tau, target);
}

fn applyReflectorWithOps(comptime W: type, comptime nearest: bool, vector: []const W, tau: W, target: []W) void {
    var dot = target[0];
    var correction: W = 0;
    for (vector, target[1..]) |v, value| addTermWithOps(W, nearest, &dot, &correction, v * value);
    const multiplier = tau * dot;
    target[0] = sub(W, nearest, target[0], multiplier);
    for (vector, target[1..]) |v, *value| value.* = sub(W, nearest, value.*, multiplier * v);
}

// Upper-triangular QR in widened storage. Store each Householder vector
// below the diagonal and apply it immediately to the remaining columns.
pub fn compressTall(comptime W: type, a: []W, taus: []W, m: usize, n: usize) void {
    compressTallWithOps(W, false, a, taus, m, n);
}

/// Call under default wide controls with a finite normalized panel.
pub fn compressTallNearestEven(a: []f128, taus: []f128, m: usize, n: usize) void {
    compressTallWithOps(f128, true, a, taus, m, n);
}

fn compressTallWithOps(comptime W: type, comptime nearest: bool, a: []W, taus: []W, m: usize, n: usize) void {
    for (0..n) |j| {
        const column = a[j * m ..][0..m];
        const alpha = column[j];
        const tail = column[j + 1 ..];
        var squared: W = 0;
        var correction: W = 0;
        for (tail) |value| addTermWithOps(W, nearest, &squared, &correction, value * value);
        if (squared == 0) {
            taus[j] = 0;
            continue;
        }
        const beta = -std.math.copysign(@sqrt(add(W, nearest, alpha * alpha, squared)), alpha);
        const tau = sub(W, nearest, beta, alpha) / beta;
        const divisor = sub(W, nearest, alpha, beta);
        for (tail) |*value| value.* /= divisor;
        for (j + 1..n) |k| applyReflectorWithOps(W, nearest, tail, tau, a[k * m + j ..][0 .. m - j]);
        taus[j] = tau;
        column[j] = beta;
    }
}

/// Expand a vector in the leading QR coordinates to physical rows.
pub fn expand(comptime W: type, panel: []const W, taus: []const W, coordinates: []const W, target: []W) void {
    expandWithOps(W, false, panel, taus, coordinates, target);
}

/// Call under default wide controls with finite reflectors and coordinates.
pub fn expandNearestEven(panel: []const f128, taus: []const f128, coordinates: []const f128, target: []f128) void {
    expandWithOps(f128, true, panel, taus, coordinates, target);
}

fn expandWithOps(comptime W: type, comptime nearest: bool, panel: []const W, taus: []const W, coordinates: []const W, target: []W) void {
    const m = target.len;
    const n = taus.len;
    @memcpy(target[0..n], coordinates);
    @memset(target[n..], 0);
    var k = n;
    while (k != 0) {
        k -= 1;
        const tau = taus[k];
        if (tau != 0) applyReflectorWithOps(W, nearest, panel[k * m + k + 1 ..][0 .. m - k - 1], tau, target[k..]);
    }
}

/// A structurally zero row (column for a wide input) is orthogonal to the
/// range. The first k entries can pick up roundoff when reversing reflectors.
/// A large RHS in one of those rows could then dominate a projection. Below
/// k, every reflector already preserves a structural zero exactly. A limit
/// lets SVD callers retain genuine components of the numerical null basis.
pub fn restoreStructuralZeros(comptime W: type, a: anytype, column: []W, max_correction: ?W) void {
    const tall = a.row_count >= a.column_count;
    const k = @min(a.row_count, a.column_count);
    for (column[0..k], 0..) |*entry, i| {
        if (max_correction) |limit| {
            if (!(@abs(entry.*) <= limit)) continue;
        }
        for (0..k) |j| {
            const index = if (tall) i + j * a.leading_dimension else j + i * a.leading_dimension;
            if (a.values[index] != 0) break;
        } else entry.* = 0;
    }
}

/// Check the growth of the stored reflectors without assuming that their
/// construction was exact. limit leaves 1/(4n) for the binary64 norm check.
/// With mn <= 2^38 the relative dot error is below 2^-12/n even allowing
/// for narrowing. The leading 1 dominates the absolute subnormal errors.
/// Thus ||v|| < 2 and ||I - tau vv^T|| <= 1 + 1/(2n) for each reflector.
/// Every partial product, in either direction, has norm below two.
pub fn boundedReflectors(panel: []const f128, taus: []const f128) bool {
    const n = taus.len;
    const m = panel.len / n;
    const limit = 2 + 0.25 / @as(f64, @floatFromInt(n));
    for (taus, 0..) |tau, k| {
        if (tau == 0) continue;
        if (!(tau > 0 and tau <= 3)) return false;
        const tail = panel[k * m + k + 1 ..][0 .. m - k - 1];
        const squared = squaredNorm(1, tail);
        if (!(squared <= 3 and @as(f64, @floatCast(tau)) * squared <= limit)) return false;
    }
    return true;
}

/// Only used for conservative growth checks. A squared norm at most three
/// in binary64 leaves margin to bound the exact column norm by two.
pub fn squaredNorm(initial: f64, entries: []const f128) f64 {
    var sum = initial;
    for (entries) |entry| {
        const value: f64 = @floatCast(entry);
        sum += value * value;
    }
    return sum;
}
