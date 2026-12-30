// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Widened compact Householder QR over normalized real matrices. Caller owns
//! checked geometry, scaling, numerical admission and workspace.
const std = @import("std");

pub fn addTerm(comptime W: type, sum: *W, correction: *W, value: W) void {
    const term = value - correction.*;
    const next = sum.* + term;
    correction.* = (next - sum.*) - term;
    sum.* = next;
}

pub fn applyReflector(comptime W: type, vector: []const W, tau: W, target: []W) void {
    var dot = target[0];
    var correction: W = 0;
    for (vector, target[1..]) |v, value| addTerm(W, &dot, &correction, v * value);
    const multiplier = tau * dot;
    target[0] -= multiplier;
    for (vector, target[1..]) |v, *value| value.* -= multiplier * v;
}

// Upper-triangular QR in widened storage. Store each Householder vector
// below the diagonal and apply it immediately to the remaining columns.
pub fn compressTall(comptime W: type, a: []W, taus: []W, m: usize, n: usize) void {
    for (0..n) |j| {
        const column = a[j * m ..][0..m];
        const alpha = column[j];
        const tail = column[j + 1 ..];
        var squared: W = 0;
        var correction: W = 0;
        for (tail) |value| addTerm(W, &squared, &correction, value * value);
        if (squared == 0) {
            taus[j] = 0;
            continue;
        }
        const beta = -std.math.copysign(@sqrt(alpha * alpha + squared), alpha);
        const tau = (beta - alpha) / beta;
        const divisor = alpha - beta;
        for (tail) |*value| value.* /= divisor;
        for (j + 1..n) |k| applyReflector(W, tail, tau, a[k * m + j ..][0 .. m - j]);
        taus[j] = tau;
        column[j] = beta;
    }
}

/// Expand a vector in the leading QR coordinates to physical rows.
pub fn expand(comptime W: type, panel: []const W, taus: []const W, coordinates: []const W, target: []W) void {
    const m = target.len;
    const n = taus.len;
    @memcpy(target[0..n], coordinates);
    @memset(target[n..], 0);
    var k = n;
    while (k != 0) {
        k -= 1;
        const tau = taus[k];
        if (tau != 0) applyReflector(W, panel[k * m + k + 1 ..][0 .. m - k - 1], tau, target[k..]);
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
