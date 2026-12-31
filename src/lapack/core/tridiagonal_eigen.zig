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

fn rotateColumns(comptime T: type, z: dense.Matrix(T), i: usize, c: anytype, s: @TypeOf(c)) void {
    const W = @TypeOf(c);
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
// order. Four independent vectors hide multiply/add latency on x86 FMA
// tiers. These updates use the original, unfused operation order.
const rotation_groups = if (@import("builtin").target.cpu.arch == .x86_64 and rotation_lanes >= 4) 4 else @max(2, 16 / rotation_lanes);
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
    if (comptime @import("builtin").target.cpu.arch == .aarch64 or
        (@import("builtin").target.cpu.arch == .x86_64 and rotation_lanes >= 4))
    {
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

fn restore(comptime T: type, d: []T, e: []T, exponent: i32, comptime require_nonzero_diagonal: bool) bool {
    var finite = true;
    for (d) |*x| {
        const before = x.*;
        x.* = powerScale(T, before, exponent);
        finite = finite and std.math.isFinite(x.*) and (!require_nonzero_diagonal or before == 0 or x.* != 0);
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
/// normally use f64 intermediates for f32/f64 storage and f128 for f128
/// storage. Finite, highly graded binary64 components use f128 intermediates
/// under default floating-point controls to retain their dynamic range. Each
/// updated d/e/vector entry rounds to T. This is a normwise solver; it does
/// not promise relative accuracy for tiny eigenvalues.
/// Nonfinite input is rejected before mutation. On iteration_limit, d/e and z
/// retain the unfinished orthogonal iteration in original units; unconverged
/// counts unresolved off-diagonals before rescaling, which can round a tiny
/// unresolved coupling to zero. range_limit denotes unrepresentable rescaling,
/// distinct from ordinary nonconvergence. No allocation, execution admission,
/// adapter configuration, signed index model or vendor ABI is introduced here.
pub fn solve(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options) Result {
    return solveWithContract(T, d, off_diagonal, vectors, options, .checked_finite);
}

/// The standard driver policy permits IEEE nonfinite operands after its own
/// optional NaN scan. Iterations remain bounded and INFO derives only from
/// unconverged off-diagonals, not the checked API's finite-range status.
pub fn solveWithContract(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options, comptime contract: Contract) Result {
    if (T == f64 and d.len > 1 and default_rotation_controls()) {
        const e = off_diagonal[0..d.len -| 1];
        switch (classifyGrading(d, e)) {
            .extreme => return solveImpl(T, d, off_diagonal, vectors, options, contract, .wide_graded),
            .ordinary => {
                if (contract == .stev_ieee_v1 and vectors == null and options.max_iterations == null)
                    return solveSquaredValues(d, e);
            },
            .nonfinite => {},
        }
    }
    return solveImpl(T, d, off_diagonal, vectors, options, contract, .scalar);
}

/// Eigenvalues-only implicit shifted QL with squared off-diagonals.
/// Consider QR on the reversed active block of T - shift*I. The next
/// diagonal of R has squared magnitude p+b², where p is the current
/// squared pivot. The Givens coefficients satisfy c²=p/(p+b²) and
/// s²=b²/(p+b²). If gamma is the pivot times the preceding cosine,
/// gamma' = c²*(a-shift) - s²*gamma, and the off-diagonal square is
/// s_previous² * (p+b²). Carry the unshifted diagonal h separately:
/// an orthogonal similarity gives c²*h + s²*a + 2*s²*gamma and
/// s²*h + c²*a - 2*s²*gamma. In particular, this avoids recovering a
/// tiny eigenvalue by subtracting two nearly equal shifted values.
/// The sweep needs neither square roots nor signed Givens coefficients.
fn solveSquaredValues(d: []f64, e: []f64) Result {
    @setFloatMode(.strict);
    const eps2 = (std.math.floatEps(f64) / 2) * (std.math.floatEps(f64) / 2);
    const limit = d.len *| 30;
    var iterations: usize = 0;
    var start: usize = 0;
    while (start < d.len) {
        var end = start;
        var largest = @abs(d[start]);
        while (end < e.len and e[end] != 0) : (end += 1) {
            largest = @max(largest, @abs(e[end]), @abs(d[end + 1]));
        }
        if (end == start) {
            start += 1;
            continue;
        }
        const exponent = std.math.frexp(largest).exponent;
        for (d[start .. end + 1]) |*x| x.* = powerScale(f64, x.*, -exponent);
        for (e[start..end]) |*x| {
            const scaled = powerScale(f64, x.*, -exponent);
            x.* = scaled * scaled;
        }
        var l = start;
        while (l <= end) {
            var m = l;
            while (m < end) : (m += 1) {
                const threshold = @max(std.math.floatMin(f64), eps2 * @abs(d[m]) * @abs(d[m + 1]));
                if (e[m] <= threshold) {
                    e[m] = 0;
                    break;
                }
            }
            if (m == l) {
                l += 1;
                continue;
            }
            if (iterations == limit) {
                // The E storage contains edge squares only in this block.
                // Restore ordinary tridiagonal units even on failure.
                const unconverged = remaining(f64, e);
                for (e[start..end]) |*x| x.* = @sqrt(x.*);
                _ = restore(f64, d[start .. end + 1], e[start..end], exponent, false);
                return .{
                    .status = .iteration_limit,
                    .iterations = iterations,
                    .unconverged = unconverged,
                    .failed_block = .{ .first = l, .limit = m + 1 },
                };
            }
            iterations += 1;
            const center = d[l];
            const delta = 0.5 * (d[l + 1] - center);
            const radius = @sqrt(delta * delta + e[l]);
            const shift_correction = e[l] / (delta + (if (delta < 0) -radius else radius));
            var gamma = (d[m] - center) + shift_correction;
            var carried_diagonal = d[m];
            var pivot2 = gamma * gamma;
            var cosine2: f64 = 1;
            var sine2: f64 = 0;
            var i = m;
            while (i > l) {
                i -= 1;
                const edge2 = e[i];
                const radius2 = pivot2 + edge2;
                if (i + 1 < m) e[i + 1] = sine2 * radius2;
                const previous_cosine2 = cosine2;
                cosine2 = pivot2 / radius2;
                sine2 = edge2 / radius2;
                const next_diag = d[i];
                const shifted_next = (next_diag - center) + shift_correction;
                const next_gamma = cosine2 * shifted_next - sine2 * gamma;
                // The cross term is 2*c*s*c_previous*edge =
                // 2*s²*gamma. Keep the diagonal update unshifted so a
                // large shift cannot erase a tiny diagonal correction.
                const cross = 2 * sine2 * gamma;
                d[i + 1] = cosine2 * carried_diagonal + (sine2 * next_diag + cross);
                carried_diagonal = sine2 * carried_diagonal + (cosine2 * next_diag - cross);
                if (cosine2 >= 0x1p-450 and pivot2 >= 0x1p-900) {
                    // gamma' = x_next*c. Divide before the product
                    // so a small gamma' does not lose its square.
                    pivot2 = (next_gamma / cosine2) * next_gamma;
                } else {
                    // A subnormal squared pivot can have large relative
                    // error; dividing gamma'² by a tiny cosine would
                    // amplify it. Form the underlying Givens step
                    // x_next = c*(a-shift) - s*c_previous*b instead.
                    // The product of cosines has the sign of gamma.
                    const term = @sqrt(sine2) * @sqrt(previous_cosine2) * @sqrt(edge2);
                    const next_pivot = @sqrt(cosine2) * shifted_next - (if (gamma < 0) -term else term);
                    pivot2 = next_pivot * next_pivot;
                }
                gamma = next_gamma;
            }
            d[l] = carried_diagonal;
            e[l] = sine2 * pivot2;
        }
        _ = restore(f64, d[start .. end + 1], e[start..end], exponent, false);
        start = end + 1;
    }
    std.mem.sort(f64, d, {}, comptime std.sort.asc(f64));
    return .{ .status = .converged, .iterations = iterations };
}

const Grading = enum { ordinary, extreme, nonfinite };

/// Classify exact connected components before any mutation. The ordinary
/// range keeps every initially scaled edge square comfortably normal.
/// Extreme finite grading uses wider intermediates, while nonfinite
/// operands retain their original IEEE route.
fn classifyGrading(d: []const f64, e: []const f64) Grading {
    var grading: Grading = .ordinary;
    var first: usize = 0;
    while (first < d.len) {
        var last = first;
        var largest: f64 = 0;
        var smallest: f64 = std.math.inf(f64);
        while (true) {
            const diag = @abs(d[last]);
            if (!std.math.isFinite(diag)) return .nonfinite;
            largest = @max(largest, diag);
            if (diag != 0) smallest = @min(smallest, diag);
            if (last == e.len or e[last] == 0) break;
            const edge = @abs(e[last]);
            if (!std.math.isFinite(edge)) return .nonfinite;
            largest = @max(largest, edge);
            smallest = @min(smallest, edge);
            last += 1;
        }
        if (first != last and smallest / largest < 0x1p-450) grading = .extreme;
        first = last + 1;
    }
    return grading;
}

/// Private binary64 trial for a caller that independently certifies results.
pub fn solveNativeTrial(d: []f64, e: []f64, z: dense.Matrix(f64), options: Options) Result {
    return solveImpl(f64, d, e, z, options, .checked_finite, .certified_trial);
}

/// A native standard problem uses the same QL path with or without the
/// basis. Its already-normalized tridiagonal can still have extreme
/// grading, and must retain the same range-aware scalar treatment.
/// Its owner unscales binary64 eigenvalues later, so a wide diagonal that
/// cannot be stored without underflow is a range failure, not a zero root.
/// The checked generalized trial remains independently certified.
pub fn solveNativeStandard(d: []f64, e: []f64, z: ?dense.Matrix(f64), options: Options) Result {
    if (d.len > 1 and default_rotation_controls() and classifyGrading(d, e[0 .. d.len - 1]) == .extreme)
        return solveImpl(f64, d, e, z, options, .checked_finite, .wide_native);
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

const Kernel = enum { scalar, wide_graded, wide_native, batched, certified_trial, native_standard };

/// The native Hermitian owner later restores the original matrix scale.
/// Reject a lost nonzero diagonal in its normalized, binary64 workspace.
/// The ordinary and IEEE paths keep their existing normwise semantics.
inline fn storeDiagonal(comptime T: type, output: *T, value: anytype, comptime require_nonzero: bool) bool {
    output.* = @floatCast(value);
    return !require_nonzero or (std.math.isFinite(output.*) and (value == 0 or output.* != 0));
}

fn solveImpl(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options, comptime contract: Contract, comptime kernel: Kernel) Result {
    if (T != f32 and T != f64 and T != f128)
        @compileError("tridiagonal eigen supports f32/f64 and checked f128");
    if (T == f128 and contract != .checked_finite)
        @compileError("f128 tridiagonal eigen requires the checked contract");
    const wide_native = kernel == .wide_native;
    const wide_graded = kernel == .wide_graded or wide_native;
    const W = if (wide_graded) f128 else arithmeticType(T);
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
        const exponent = if (wide_graded) wide_exponent: {
            var smallest: f64 = std.math.inf(f64);
            var row_bound: f128 = 0;
            for (start..end + 1) |k| {
                if (d[k] != 0) smallest = @min(smallest, @abs(d[k]));
                if (k < end) smallest = @min(smallest, @abs(e[k]));
                var row: f128 = @abs(d[k]);
                if (k > start) row += @abs(e[k - 1]);
                if (k < end) row += @abs(e[k]);
                row_bound = @max(row_bound, row);
            }
            // Uniformly scaled subblocks benefit from the ordinary exact
            // power-of-two normalization. A graded component retains its
            // units so a tiny entry is not lost to the scale of another
            // row. Binary128 can represent products of binary64 inputs.
            // Only an overflowing row bound requires a minimal scale.
            break :wide_exponent if (smallest / largest < 0x1p-450)
                (if (row_bound > std.math.floatMax(f64)) @as(i32, 2) else 0)
            else
                std.math.frexp(largest).exponent;
        } else std.math.frexp(largest).exponent;
        for ([_][]T{ d[start .. end + 1], e[start..end] }) |part| {
            for (part) |*x| {
                x.* = if (standard_native or wide_native)
                    scaleExact(x.*, -exponent) orelse return .{ .status = .range_limit, .iterations = iterations }
                else
                    powerScale(T, x.*, -exponent);
            }
        }
        var l = start;
        var renormalize = false;
        var range_lost = false;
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
                    // A newly disconnected grading-sensitive component
                    // deserves its own exponent before another sweep.
                    renormalize = wide_graded;
                    break;
                }
            }
            if (renormalize) break;
            if (m == l) {
                l += 1;
                continue;
            }
            if (iterations == limit) {
                const unconverged = remaining(T, e);
                const finite = restore(T, d[start .. end + 1], e[start..end], exponent, wide_native);
                return .{
                    .status = if (finite or contract == .stev_ieee_v1) .iteration_limit else .range_limit,
                    .iterations = iterations,
                    .unconverged = unconverged,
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
                    range_lost = !storeDiagonal(T, &d[i + 1], @as(W, d[i + 1]) - correction, wide_native);
                    if (i + 1 < m) e[i + 1] = 0;
                    restart = true;
                    break;
                }
                // For a subnormal binary64 radius, rounding the norm
                // before division can make s²+c² differ substantially
                // from one. Renormalize the pair before either scalar
                // or vector arithmetic. f32 also uses binary64 here.
                if (W == f64 and (standard_native or radius_step < std.math.floatMin(f64))) {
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
                range_lost = !storeDiagonal(T, &d[i + 1], g + correction, wide_native);
                if (range_lost) break;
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
            if (range_lost) break;
            if (restart) continue;
            range_lost = !storeDiagonal(T, &d[l], @as(W, d[l]) - correction, wide_native);
            if (range_lost) break;
            e[l] = @floatCast(g);
        }
        const finite = restore(T, d[start .. end + 1], e[start..end], exponent, wide_native);
        if ((!finite or range_lost) and contract == .checked_finite) return .{ .status = .range_limit, .iterations = iterations, .unconverged = remaining(T, e) };
        start = if (renormalize) l else end + 1;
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
