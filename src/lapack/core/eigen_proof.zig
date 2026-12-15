// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Binary64 residual and Gram bounds for one generalized eigenvector.
//! The caller has already admitted the exponent range, rounding mode,
//! symmetric operands and all buffer extents. A false result requests
//! the full widened check. No storage is retained across calls.
const std = @import("std");

pub const Estimate = struct { value: f64, absolute_sum: f64 };
pub const streams = 4;

pub const Column = struct {
    h: []const f64,
    s: []const f64,
    ldh: usize,
    lds: usize,
    vectors: []const f64,
    sy: []f64,
    sy_abs: []f64,
    index: usize,
    lambda: f64,
    residual_error: f64,
    gram_error: f64,
    residual_limit: f64,
    gram_squared: f64,
    residual_passed: bool = false,
};

pub inline fn residualBoundSquared(h: Estimate, s: Estimate, lambda: f64, roundoff: f64) f64 {
    @setFloatMode(.strict);
    const deviation = @abs(h.value - lambda * s.value);
    const envelope = roundoff * (h.absolute_sum + @abs(lambda) * s.absolute_sum);
    const upper_bound = deviation + envelope;
    const floored = if (upper_bound == 0) 0 else @max(upper_bound, 0x1p-480);
    return floored * floored;
}

// Each of the four streams sees precisely the same factors in the same
// order, whether it has its own register or shares one with its neighbors.
// The final reduction tree, the separate scalar tail and therefore the
// proof depth are independent of the number of rows scheduled together.
inline fn combine(comptime lanes: usize, input: anytype) f64 {
    @setFloatMode(.strict);
    const x: [streams]@Vector(lanes, f64) = @bitCast(input);
    return @reduce(.Add, (x[0] + x[1]) + (x[2] + x[3]));
}

inline fn dots(comptime gram: bool, comptime lanes: usize, comptime packed_streams: usize, comptime rows: usize, first: []const f64, pitch: usize, second: []const f64, magnitudes: []const f64) [rows]Estimate {
    @setFloatMode(.strict);
    const width = streams * lanes;
    const operations = streams / packed_streams;
    const batch = lanes * packed_streams;
    const Vector = @Vector(batch, f64);
    var values: [rows][operations]Vector = @splat(@splat(@splat(0)));
    var absolute: [rows][operations]Vector = @splat(@splat(@splat(0)));
    var start: usize = 0;
    while (start + width <= second.len) : (start += width) {
        inline for (0..operations) |block| {
            const pos = start + block * batch;
            const b: Vector = second[pos..][0..batch].*;
            const m: Vector = if (gram) magnitudes[pos..][0..batch].* else undefined;
            inline for (0..rows) |r| {
                const a: Vector = first[r * pitch + pos ..][0..batch].*;
                const p = a * b;
                values[r][block] += p;
                absolute[r][block] += if (gram) @abs(a) * m else @abs(p);
            }
        }
    }
    var estimates: [rows]Estimate = undefined;
    inline for (0..rows) |r| {
        var tail: f64 = 0;
        var tail_abs: f64 = 0;
        for (start..second.len) |i| {
            const a = first[r * pitch + i];
            const p = a * second[i];
            tail += p;
            tail_abs += if (gram) @abs(a) * magnitudes[i] else @abs(p);
        }
        estimates[r] = .{ .value = combine(lanes, values[r]) + tail, .absolute_sum = combine(lanes, absolute[r]) + tail_abs };
    }
    return estimates;
}

inline fn residualRows(comptime lanes: usize, comptime group: usize, comptime rows: usize, p: *const Column, i: usize, vector: []const f64, squared: *f64) void {
    @setFloatMode(.strict);
    const h = dots(false, lanes, group, rows, p.h[i * p.ldh ..], p.ldh, vector, &.{});
    const s = dots(false, lanes, group, rows, p.s[i * p.lds ..], p.lds, vector, &.{});
    inline for (0..rows) |r| {
        p.sy[i + r] = s[r].value;
        p.sy_abs[i + r] = s[r].absolute_sum;
        squared.* += residualBoundSquared(h[r], s[r], p.lambda, p.residual_error);
    }
}

inline fn gramRows(comptime lanes: usize, comptime group: usize, comptime rows: usize, p: *Column, i: usize) void {
    @setFloatMode(.strict);
    const n = p.sy.len;
    const estimates = dots(true, lanes, group, rows, p.vectors[i * n ..], n, p.sy, p.sy_abs);
    inline for (0..rows) |r| {
        const target: f64 = if (i + r == p.index) 1 else 0;
        const gram = estimates[r];
        const deviation = @abs(gram.value - target);
        const envelope = p.gram_error * (gram.absolute_sum + target);
        const bound = deviation + envelope;
        const floored = if (bound == 0) 0 else @max(bound, 0x1p-480);
        p.gram_squared += floored * floored;
    }
}

pub fn check(comptime lanes: usize, comptime group: usize, comptime rows: usize, p: *Column) void {
    @setFloatMode(.strict);
    const n = p.sy.len;
    const vector = p.vectors[p.index * n ..][0..n];
    var residual_squared: f64 = 0;
    var i: usize = 0;
    while (i + rows <= n) : (i += rows) residualRows(lanes, group, rows, p, i, vector, &residual_squared);
    if (rows > 1) while (i < n) : (i += 1) residualRows(lanes, group, 1, p, i, vector, &residual_squared);
    p.residual_passed = @sqrt(residual_squared) <= p.residual_limit;
    if (!p.residual_passed) return;
    i = 0;
    while (i + rows <= n) : (i += rows) gramRows(lanes, group, rows, p, i);
    if (rows > 1) while (i < n) : (i += 1) gramRows(lanes, group, 1, p, i);
}
