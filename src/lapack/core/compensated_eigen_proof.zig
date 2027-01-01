// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Second certificate for real pencils whose ordinary dot bounds are too
//! wide. Inputs have been checked for symmetry, rounding controls and
//! magnitudes in {0} U [2^-128, 2^128], with 65 <= n <= 4096. The caller
//! still runs the binary128 check on any inconclusive result.
const proof = @import("eigen_proof.zig");
const Column = proof.Column;
const u = 0x1p-53;

/// Accumulate rounded products with their exact FMA residuals. In strict
/// arithmetic the TwoSum error is exact without any ordering assumption.
fn Sum(comptime T: type) type {
    return struct {
        const Self = @This();
        high: T,
        low: T,

        inline fn add(self: *Self, term: T, correction: T) void {
            @setFloatMode(.strict);
            const next = self.high + term;
            const right = next - self.high;
            const error_of_sum = (self.high - (next - right)) + (term - right);
            self.high = next;
            self.low += error_of_sum + correction;
        }

        inline fn product(self: *Self, a: T, b: T) T {
            @setFloatMode(.strict);
            const p = a * b;
            self.add(p, @mulAdd(T, a, b, -p));
            return @abs(p);
        }
    };
}

const Estimate = struct { value: f64, bound: f64 };
pub const testingDot = if (@import("builtin").is_test) dot else void;

// Let A = sum |a_i b_i|. Lane sums and their merges need at most 2n
// TwoSums. The absolute mass of all corrections is <= (1+4n)u A.
// At most 4n+4 ordinary additions affect a correction; their total error
// is < 32(n+16)^2 u^2 A. Even after allowing for a rounded A and for
// computing this bound, 128(n+16)^2 u^2 A_hat suffices. Final rounding is
// bounded separately by 4u |value|. A nonzero input is a multiple of
// 2^-180, hence the inner products are multiples of 2^-360, and the Gram
// products of 2^-540. FMA and TwoSum residuals stay in the normal range.
inline fn dot(comptime lanes: usize, comptime gram: bool, a: []const f64, b: []const f64, errors: []const f64, factor: f64) Estimate {
    @setFloatMode(.strict);
    const V = @Vector(lanes, f64);
    var partial = Sum(V){ .high = @splat(0), .low = @splat(0) };
    var mass: V = @splat(0);
    var propagated: V = @splat(0);
    var k: usize = 0;
    while (k + lanes <= a.len) : (k += lanes) {
        const x: V = a[k..][0..lanes].*;
        const y: V = b[k..][0..lanes].*;
        mass += partial.product(x, y);
        if (gram) propagated += @abs(x) * @as(V, errors[k..][0..lanes].*);
    }
    // A horizontal sum of the high parts alone would lose the merge errors.
    var total = Sum(f64){ .high = 0, .low = 0 };
    inline for (0..lanes) |i| total.add(partial.high[i], partial.low[i]);
    var absolute = @reduce(.Add, mass);
    var inherited: f64 = if (gram) @reduce(.Add, propagated) else 0;
    while (k < a.len) : (k += 1) {
        absolute += total.product(a[k], b[k]);
        if (gram) inherited += @abs(a[k]) * errors[k];
    }
    const value = total.high + total.low;
    // Gram also inherits the errors in the stored S*c column. Doubling
    // the nonnegative sum covers rounding in those products and additions.
    return .{ .value = value, .bound = 4 * u * @abs(value) + factor * absolute + 2 * inherited };
}

inline fn square(bound: f64) f64 {
    @setFloatMode(.strict);
    const normal = if (bound == 0) 0 else @max(bound, 0x1p-480);
    return normal * normal;
}

/// Check a panel of eigenvectors while the same rows of H, S and C
/// remain in cache. Scratch holds S*C and entrywise absolute error.
pub fn check(comptime lanes: usize, p: *Column) void {
    @setFloatMode(.strict);
    const batch = p.batch.?;
    const n = p.sy.len / batch.values.len;
    const scale = @as(f64, @floatFromInt(n + 16)) * u;
    const factor = 128 * scale * scale;
    var residual_squared: [proof.Batch.capacity]f64 = @splat(0);
    for (0..n) |i| {
        const hr = p.h[i * p.ldh ..][0..n];
        const sr = p.s[i * p.lds ..][0..n];
        for (batch.values, 0..) |lambda, j| {
            const vector = p.vectors[(p.index + j) * n ..][0..n];
            const h = dot(lanes, false, hr, vector, &.{}, factor);
            const s = dot(lanes, false, sr, vector, &.{}, factor);
            p.sy[j * n + i] = s.value;
            p.sy_abs[j * n + i] = s.bound;
            const residual = @abs(@mulAdd(f64, -lambda, s.value, h.value));
            residual_squared[j] += square((1 + 4 * u) * residual + h.bound + @abs(lambda) * s.bound);
        }
    }
    for (0..batch.values.len) |j| {
        if (!(@sqrt(residual_squared[j]) <= batch.limits[j])) return;
    }
    p.residual_passed = true;
    // S is bit-symmetric, so each off-diagonal interval bounds both
    // entries of the exact metric Gram matrix. The propagated mass
    // |ci|^T |S| |cj| is symmetric too: the factor on that mass alone
    // exceeds 8(n+1) * 2^-113, covering both orders of the two nested
    // binary128 dots, even under severe cancellation.
    for (0..(p.index + batch.values.len)) |i| {
        const row = p.vectors[i * n ..][0..n];
        for ((i -| p.index)..batch.values.len) |j| {
            const entry = dot(lanes, true, row, p.sy[j * n ..][0..n], p.sy_abs[j * n ..][0..n], factor);
            const diagonal = i == p.index + j;
            const target: f64 = if (diagonal) 1 else 0;
            const squared = square((1 + 4 * u) * @abs(entry.value - target) + entry.bound);
            const term = if (diagonal) squared else 2 * squared;
            if (p.gram_terms) |terms| {
                terms[j * n + i] = term;
            } else {
                p.gram_squared += term;
            }
        }
    }
}
