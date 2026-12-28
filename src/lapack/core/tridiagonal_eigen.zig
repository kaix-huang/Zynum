// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Allocation-free implicit shifted QL for real symmetric tridiagonal matrices.
//! Frontends own argument/storage/alias checks and operation admission. Dimensions
//! and optional eigenvectors use the common native-width dense descriptor.
const std = @import("std");
const dense = @import("../../numerics/dense.zig");

pub const Contract = enum { checked_finite, stev_ieee_v1 };

pub const Status = enum { converged, iteration_limit, nonfinite_input, range_limit };
/// Native, zero-based half-open interval of the active unresolved block.
/// This is numerical outcome data; signed vendor INFO encoding belongs outside
/// the numerical core.
pub const UnconvergedBlock = struct { first: usize, limit: usize };
pub const Result = struct {
    status: Status,
    iterations: usize = 0,
    unconverged: usize = 0,
    failed_block: ?UnconvergedBlock = null,
};
pub const Options = struct { max_iterations: ?usize = null };

fn remaining(comptime T: type, e: []const T) usize {
    var count: usize = 0;
    for (e) |x| if (x != 0) {
        count += 1;
    };
    return count;
}

fn arithmeticType(comptime T: type) type {
    return if (T == f128) f128 else f64;
}

fn rotateColumns(comptime T: type, z: dense.Matrix(T), i: usize, c: arithmeticType(T), s: arithmeticType(T)) void {
    const W = arithmeticType(T);
    for (0..z.row_count) |k| {
        const first = k + i * z.leading_dimension;
        const second = first + z.leading_dimension;
        const x: W = z.values[first];
        const y: W = z.values[second];
        z.values[first] = @floatCast(c * x - s * y);
        z.values[second] = @floatCast(s * x + c * y);
    }
}

const Rotation = struct { c: f64, s: f64 };
const rotation_capacity = 8;
const rotation_lanes = @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 2));
const RotationVec = @Vector(rotation_lanes, f64);

// Reuse each rotation's two broadcasts across a contiguous row strip.
// The shared column prefix still travels in registers in descending column
// order. Sixteen doubles per strip expose independent FMUL/FADD/FSUB chains
// without making the widest target hold an excessive number of vectors.
const rotation_groups = @max(2, 16 / rotation_lanes);
const rotation_strip = rotation_groups * rotation_lanes;
const default_rotation_controls = @import("../../numerics/floating_point.zig").defaultControls;

fn replayRotationStrip(z: dense.Matrix(f64), highest: usize, rotations: []const Rotation, row: usize) void {
    @setFloatMode(.strict);
    const ld = z.leading_dimension;
    var next: [rotation_groups]RotationVec = undefined;
    const highest_base = (highest + 1) * ld + row;
    inline for (0..rotation_groups) |g| {
        next[g] = z.values[highest_base + g * rotation_lanes ..][0..rotation_lanes].*;
    }
    var base = highest_base;
    for (rotations) |rotation| {
        base -= ld;
        const c: RotationVec = @splat(rotation.c);
        const s: RotationVec = @splat(rotation.s);
        inline for (0..rotation_groups) |g| {
            const first: RotationVec = z.values[base + g * rotation_lanes ..][0..rotation_lanes].*;
            const second = s * first + c * next[g];
            next[g] = c * first - s * next[g];
            z.values[base + ld + g * rotation_lanes ..][0..rotation_lanes].* = second;
        }
    }
    inline for (0..rotation_groups) |g| {
        z.values[base + g * rotation_lanes ..][0..rotation_lanes].* = next[g];
    }
}

fn replayRotations(z: dense.Matrix(f64), highest: usize, rotations: []const Rotation) void {
    @setFloatMode(.strict);
    const ld = z.leading_dimension;
    var row: usize = 0;
    if (comptime @import("builtin").target.cpu.arch == .aarch64) {
        if (rotations.len >= 4 and z.row_count >= 2 * rotation_strip and default_rotation_controls()) {
            while (z.row_count - row >= rotation_strip) : (row += rotation_strip)
                replayRotationStrip(z, highest, rotations, row);
        }
    }
    while (row + rotation_lanes <= z.row_count) : (row += rotation_lanes) {
        var next: RotationVec = z.values[(highest + 1) * ld + row ..][0..rotation_lanes].*;
        for (rotations, 0..) |rotation, index| {
            const column = highest - index;
            const first: RotationVec = z.values[column * ld + row ..][0..rotation_lanes].*;
            const c: RotationVec = @splat(rotation.c);
            const s: RotationVec = @splat(rotation.s);
            const second = s * first + c * next;
            next = c * first - s * next;
            z.values[(column + 1) * ld + row ..][0..rotation_lanes].* = second;
        }
        z.values[(highest + 1 - rotations.len) * ld + row ..][0..rotation_lanes].* = next;
    }
    for (row..z.row_count) |i| {
        var next = z.values[(highest + 1) * ld + i];
        for (rotations, 0..) |rotation, index| {
            const column = highest - index;
            const first = z.values[column * ld + i];
            const second = rotation.s * first + rotation.c * next;
            next = rotation.c * first - rotation.s * next;
            z.values[(column + 1) * ld + i] = second;
        }
        z.values[(highest + 1 - rotations.len) * ld + i] = next;
    }
}

fn powerScale(comptime T: type, value: T, exponent: i32) T {
    // Keep exact zero, including its sign, independent of exponent handling.
    return if (value == 0) value else std.math.ldexp(value, exponent);
}

/// A power-of-two normalization must not erase small matrix entries.
/// A value that rounds up to the first normal also needs a round trip.
pub inline fn scaleExact(value: f64, exponent: i32) ?f64 {
    const out = powerScale(f64, value, exponent);
    if (@abs(out) <= std.math.floatMin(f64) and powerScale(f64, out, -exponent) != value) return null;
    return out;
}

/// A subnormal radius has too few significant bits to form a unit pair.
/// Scaling both components by the same power of two preserves their ratio.
pub inline fn unitPair(x: f64, y: f64, radius: f64) [2]f64 {
    if (radius >= std.math.floatMin(f64)) return .{ x / radius, y / radius };
    const a = x * 0x1p600;
    const b = y * 0x1p600;
    const r = trialHypot(a, b);
    return .{ a / r, b / r };
}

fn restore(comptime T: type, d: []T, e: []T, exponent: i32) bool {
    var finite = true;
    for (d) |*x| {
        x.* = powerScale(T, x.*, exponent);
        finite = finite and std.math.isFinite(x.*);
    }
    for (e) |*x| {
        x.* = powerScale(T, x.*, exponent);
        finite = finite and std.math.isFinite(x.*);
    }
    return finite;
}

/// d and the first max(0,n-1) entries of e are overwritten. On success d ascends,
/// e is zero, and optional z holds matching orthonormal eigenvectors. z is n*n
/// column-major, initialized to identity; its padding is never written. null z
/// requires no vector storage. All used spans must be valid and disjoint.
///
/// Exact disconnected blocks are scaled separately by powers of two. Iterations
/// use f64 intermediates for f32/f64 storage and f128 for f128 storage. Each
/// updated d/e/vector entry rounds to T. This is a
/// normwise solver; it does not promise relative accuracy for tiny eigenvalues.
/// Nonfinite input is rejected before mutation. On iteration_limit, d/e and z
/// retain the unfinished orthogonal iteration in original units; unconverged
/// counts nonzero off-diagonals. range_limit denotes unrepresentable rescaling,
/// distinct from ordinary nonconvergence. No allocation, execution admission,
/// adapter configuration, signed index model or vendor ABI is introduced here.
pub fn solve(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options) Result {
    return solveWithContract(T, d, off_diagonal, vectors, options, .checked_finite);
}

/// The standard driver policy permits IEEE nonfinite operands after its own
/// optional NaN scan. Iterations remain bounded and INFO derives only from
/// unconverged off-diagonals, not the checked API's finite-range status.
pub fn solveWithContract(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options, comptime contract: Contract) Result {
    return solveImpl(T, d, off_diagonal, vectors, options, contract, .scalar);
}

/// Private binary64 trial for a caller that independently certifies results.
pub fn solveNativeTrial(d: []f64, e: []f64, z: dense.Matrix(f64), options: Options) Result {
    return solveImpl(f64, d, e, z, options, .checked_finite, .certified_trial);
}

/// A native standard problem uses the same QL path with or without the
/// basis. The checked generalized trial remains independently certified.
pub fn solveNativeStandard(d: []f64, e: []f64, z: ?dense.Matrix(f64), options: Options) Result {
    return solveImpl(f64, d, e, z, options, .checked_finite, .native_standard);
}

/// Skip compensated hypot within a range where the dominant square is
/// normal and two squares cannot overflow. A small secondary square may
/// underflow, but contributes less than roundoff in this range.
pub inline fn trialHypot(x: f64, y: f64) f64 {
    @setFloatMode(.strict);
    const major = @max(@abs(x), @abs(y));
    if (major >= 0x1p-480 and major <= 0x1p480) return @sqrt(x * x + y * y);
    return std.math.hypot(x, y);
}

/// Private checked F64 path for callers that validated the floating-point
/// environment. Defer a short chain of adjacent rotations and replay each
/// lane in their original order, retaining the shared column in a register.
pub fn solveRealBatched(d: []f64, e: []f64, z: dense.Matrix(f64), options: Options) Result {
    return solveImpl(f64, d, e, z, options, .checked_finite, .batched);
}

const Kernel = enum { scalar, batched, certified_trial, native_standard };

fn solveImpl(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options, comptime contract: Contract, comptime kernel: Kernel) Result {
    if (T != f32 and T != f64 and T != f128)
        @compileError("tridiagonal eigen supports f32/f64 and checked f128");
    if (T == f128 and contract != .checked_finite)
        @compileError("f128 tridiagonal eigen requires the checked contract");
    const W = arithmeticType(T);
    const standard_native = kernel == .native_standard;
    const trial = standard_native or kernel == .certified_trial;
    const batched = standard_native or kernel == .batched;
    const n = d.len;
    const e = off_diagonal[0..n -| 1];
    if (comptime contract == .checked_finite) {
        for (d) |x| if (!std.math.isFinite(x)) return .{ .status = .nonfinite_input };
        for (e) |x| if (!std.math.isFinite(x)) return .{ .status = .nonfinite_input };
    }
    if (vectors) |z| for (0..n) |j| for (0..n) |i| {
        z.values[i + j * z.leading_dimension] = if (i == j) 1 else 0;
    };
    const limit = options.max_iterations orelse n *| 30;
    const eps: W = @as(W, std.math.floatEps(T)) * 0.5;
    var iterations: usize = 0;
    var start: usize = 0;
    while (start < n) {
        var end = start;
        while (end + 1 < n and e[end] != 0) : (end += 1) {}
        if (end == start) {
            start += 1;
            continue;
        }
        var largest: T = 0;
        for (d[start .. end + 1]) |x| largest = @max(largest, @abs(x));
        for (e[start..end]) |x| largest = @max(largest, @abs(x));
        const exponent = std.math.frexp(largest).exponent;
        for ([_][]T{ d[start .. end + 1], e[start..end] }) |part| {
            for (part) |*x| {
                x.* = if (standard_native)
                    scaleExact(x.*, -exponent) orelse return .{ .status = .range_limit, .iterations = iterations }
                else
                    powerScale(T, x.*, -exponent);
            }
        }
        var l = start;
        while (l <= end) {
            var m = l;
            while (m < end) : (m += 1) {
                const threshold = eps * @sqrt(@abs(@as(W, d[m]))) * @sqrt(@abs(@as(W, d[m + 1])));
                // Each connected block is normalized. If the relative
                // criterion vanishes, stop when squaring the coupling
                // would no longer give a normal binary64 number.
                const cutoff = if (standard_native) @max(threshold, @sqrt(std.math.floatMin(f64))) else threshold;
                if (@abs(@as(W, e[m])) <= cutoff) {
                    e[m] = 0;
                    break;
                }
            }
            if (m == l) {
                l += 1;
                continue;
            }
            if (iterations == limit) {
                const finite = restore(T, d[start .. end + 1], e[start..end], exponent);
                return .{
                    .status = if (finite or contract == .stev_ieee_v1) .iteration_limit else .range_limit,
                    .iterations = iterations,
                    .unconverged = remaining(T, e),
                    .failed_block = .{ .first = l, .limit = m + 1 },
                };
            }
            iterations += 1;
            const edge: W = e[l];
            const delta = 0.5 * (@as(W, d[l + 1]) - @as(W, d[l]));
            const radius = if (trial) trialHypot(delta, edge) else std.math.hypot(delta, edge);
            const denominator = delta + (if (delta < 0) -radius else radius);
            const shift_correction = edge * (edge / denominator);
            var g = @as(W, d[m]) - @as(W, d[l]) + shift_correction;
            var s: W = 1;
            var c: W = 1;
            var correction: W = 0;
            var i = m;
            var restart = false;
            var rotations: [rotation_capacity]Rotation = undefined;
            var pending: usize = 0;
            var highest: usize = undefined;
            while (i > l) {
                i -= 1;
                const f = s * @as(W, e[i]);
                const b = c * @as(W, e[i]);
                const radius_step = if (trial) trialHypot(f, g) else std.math.hypot(f, g);
                // The discarded bulge at m is not part of the n-1 input array.
                if (i + 1 < m) e[i + 1] = @floatCast(radius_step);
                if (radius_step == 0) {
                    d[i + 1] = @floatCast(@as(W, d[i + 1]) - correction);
                    if (i + 1 < m) e[i + 1] = 0;
                    restart = true;
                    break;
                }
                if (standard_native) {
                    const pair = unitPair(f, g, radius_step);
                    s = pair[0];
                    c = pair[1];
                } else {
                    s = f / radius_step;
                    c = g / radius_step;
                }
                g = @as(W, d[i + 1]) - correction;
                const step = (@as(W, d[i]) - g) * s + 2 * c * b;
                correction = s * step;
                d[i + 1] = @floatCast(g + correction);
                g = c * step - b;
                if (vectors) |z| {
                    if (batched) {
                        if (pending == 0) highest = i;
                        rotations[pending] = .{ .c = c, .s = s };
                        pending += 1;
                        if (pending == rotations.len) {
                            replayRotations(z, highest, &rotations);
                            pending = 0;
                        }
                    } else rotateColumns(T, z, i, c, s);
                }
            }
            if (batched and pending != 0) replayRotations(vectors.?, highest, rotations[0..pending]);
            if (restart) continue;
            d[l] = @floatCast(@as(W, d[l]) - correction);
            e[l] = @floatCast(g);
        }
        const finite = restore(T, d[start .. end + 1], e[start..end], exponent);
        if (!finite and contract == .checked_finite) return .{ .status = .range_limit, .iterations = iterations, .unconverged = remaining(T, e) };
        start = end + 1;
    }
    for (0..n) |i| {
        var smallest = i;
        for (i + 1..n) |j| if (d[j] < d[smallest]) {
            smallest = j;
        };
        if (smallest != i) {
            std.mem.swap(T, &d[i], &d[smallest]);
            if (vectors) |z| for (0..n) |k| {
                std.mem.swap(T, &z.values[k + i * z.leading_dimension], &z.values[k + smallest * z.leading_dimension]);
            };
        }
    }
    return .{ .status = .converged, .iterations = iterations };
}
