// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Allocation-free complex Hermitian eigensystems over common borrowed storage.
//! The default checked contract commits only converged, finite narrowed outputs.
//! The explicit IEEE contract uses real tridiagonal iteration, permits nonfinite
//! outputs and commits unfinished iteration data with actual edge counts.
//! Inputs remain readonly. Scratch is caller-owned, disjoint and may be overwritten.
const std = @import("std");
const exact = @import("../../numerics/binary128.zig");
const tri = @import("tridiagonal_eigen.zig");
const dense = @import("../../numerics/dense.zig");
const storage = @import("../../numerics/storage.zig");
const cx = @import("../../numerics/complex.zig");
const validation = @import("../validation.zig");
pub const LapackTridiagonal = @import("hermitian_tridiagonal.zig");
pub const Contract = enum { checked_finite, heev_ieee_v1 };
pub const Error = validation.Error || dense.Error;
pub const Triangle = enum { upper, lower };
pub const Problem = enum { ax_lambda_bx, abx_lambda_x, bax_lambda_x };
pub const Status = enum { converged, iteration_limit, not_positive_definite, range_limit };
pub const UnconvergedBlock = LapackTridiagonal.UnconvergedBlock;
pub const Result = struct {
    status: Status,
    sweeps: usize = 0,
    failing_pivot: usize = 0,
    unconverged: usize = 0,
    failed_block: ?UnconvergedBlock = null,
};
pub const GeneralizedFailureVectors = enum { backtransform_available, keep_reduced };

pub const WideQlDiagnostics = struct {
    iterations: usize = 0,
    unconverged: usize = 0,
    failed_block: ?UnconvergedBlock = null,
};

const WideQlRequest = struct {
    max_iterations: ?usize,
    diagnostics: *WideQlDiagnostics,
};

const C128 = cx.scalar.ComplexF64;
const WideComplex = cx.WideComplex(C128);
pub const Options = struct {
    max_sweeps: usize = 96,
    relative_tolerance: ?f64 = null,
    // A boundary chooses how unfinished standard-problem vectors are exposed.
    // Preserve the existing partial recovery unless the caller requests them
    // in the reduced basis. This does not change iteration or convergence.
    generalized_failure_vectors: GeneralizedFailureVectors = .backtransform_available,
};
pub fn WorkspaceScalar(comptime C: type) type {
    return cx.WideComplex(C);
}
pub fn workspaceLength(comptime C: type, n: usize) Error!usize {
    const square = std.math.mul(usize, n, n) catch return error.InvalidLength;
    const count = std.math.mul(usize, square, 4) catch return error.InvalidLength;
    _ = storage.byteLength(count, @sizeOf(WorkspaceScalar(C))) catch return error.InvalidLength;
    return count;
}
fn conjugate(z: anytype) @TypeOf(z) {
    return .{ .re = z.re, .im = -z.im };
}
fn product(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
}
fn subtract(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return .{ .re = a.re - b.re, .im = a.im - b.im };
}
fn scaled(z: anytype, x: @TypeOf(z.re)) @TypeOf(z) {
    return .{ .re = z.re * x, .im = z.im * x };
}
fn magnitude(z: anytype) @TypeOf(z.re) {
    return std.math.hypot(z.re, z.im);
}
fn get(comptime C: type, a: dense.ConstMatrix(C), triangle: Triangle, i: usize, j: usize) C {
    if (i == j) return .{ .re = a.values[i + j * a.leading_dimension].re, .im = 0 };
    const stored = if (triangle == .lower) i >= j else i <= j;
    const z = a.values[if (stored) i + j * a.leading_dimension else j + i * a.leading_dimension];
    return if (stored) z else .{ .re = z.re, .im = -z.im };
}
fn scan(comptime C: type, a: dense.ConstMatrix(C), triangle: Triangle, comptime contract: Contract) Error!cx.Wide(C) {
    var largest: cx.Wide(C) = 0;
    for (0..a.column_count) |j| for (0..a.row_count) |i| {
        if ((triangle == .lower and i < j) or (triangle == .upper and i > j)) continue;
        const z = get(C, a, triangle, i, j);
        if (contract == .checked_finite and !cx.finite(C, z)) return error.NonFiniteInput;
        largest = @max(largest, @max(@abs(@as(cx.Wide(C), z.re)), @abs(@as(cx.Wide(C), z.im))));
    };
    return if (largest == 0 or (contract == .heev_ieee_v1 and !std.math.isFinite(largest))) 1 else largest;
}
fn load(comptime C: type, a: dense.ConstMatrix(C), triangle: Triangle, scale: cx.Wide(C), out: []WorkspaceScalar(C)) void {
    const n = a.row_count;
    for (0..n) |j| for (0..n) |i| {
        out[i + j * n] = scaled(cx.widen(C, get(C, a, triangle, i, j)), 1 / scale);
    };
}
fn hermitianize(h: anytype, n: usize) void {
    for (0..n) |j| {
        h[j + j * n].im = 0;
        for (j + 1..n) |i| {
            const a = h[i + j * n];
            const b = conjugate(h[j + i * n]);
            h[i + j * n] = .{ .re = (a.re + b.re) / 2, .im = (a.im + b.im) / 2 };
            h[j + i * n] = conjugate(h[i + j * n]);
        }
    }
}
fn jacobi(comptime C: type, h: []WorkspaceScalar(C), v: []WorkspaceScalar(C), n: usize, options: Options) Result {
    const W = cx.Wide(C);
    for (v, 0..) |*z, k| z.* = .{ .re = if (k % n == k / n) 1 else 0, .im = 0 };
    const tolerance: W = if (options.relative_tolerance) |t| t else std.math.floatEps(W) * @as(W, @floatFromInt(@max(n, 1))) * 8;
    var sweeps: usize = 0;
    while (true) {
        var needs_rotation = false;
        for (0..n) |q| for (0..q) |p| {
            const threshold = tolerance * @sqrt(@abs(h[p + p * n].re)) * @sqrt(@abs(h[q + q * n].re));
            if (magnitude(h[p + q * n]) > threshold) needs_rotation = true;
        };
        if (!needs_rotation) return .{ .status = .converged, .sweeps = sweeps };
        if (sweeps == options.max_sweeps) return .{ .status = .iteration_limit, .sweeps = sweeps };
        sweeps += 1;
        for (0..n) |p| for (p + 1..n) |q| {
            const b = h[p + q * n];
            const r = magnitude(b);
            const threshold = tolerance * @sqrt(@abs(h[p + p * n].re)) * @sqrt(@abs(h[q + q * n].re));
            if (r == 0 or r <= threshold) continue;
            const phase = scaled(b, 1 / r);
            const tau = (h[q + q * n].re - h[p + p * n].re) / (2 * r);
            const t = (if (tau < 0) @as(W, -1) else @as(W, 1)) / (@abs(tau) + std.math.hypot(@as(W, 1), tau));
            const c = 1 / @sqrt(1 + t * t);
            const s = t * c;
            for (0..n) |k| {
                if (k != p and k != q) {
                    const a = h[k + p * n];
                    const d = h[k + q * n];
                    const first = subtract(scaled(a, c), scaled(product(conjugate(phase), d), s));
                    const second = subtract(scaled(d, c), scaled(product(phase, a), -s));
                    h[k + p * n] = first;
                    h[p + k * n] = conjugate(first);
                    h[k + q * n] = second;
                    h[q + k * n] = conjugate(second);
                }
                const a = v[k + p * n];
                const d = v[k + q * n];
                v[k + p * n] = subtract(scaled(a, c), scaled(product(conjugate(phase), d), s));
                v[k + q * n] = subtract(scaled(d, c), scaled(product(phase, a), -s));
            }
            h[p + p * n].re -= t * r;
            h[q + q * n].re += t * r;
            h[p + q * n] = .{ .re = 0, .im = 0 };
            h[q + p * n] = .{ .re = 0, .im = 0 };
        };
    }
}
fn cholesky(l: anytype, n: usize, comptime contract: Contract, comptime nearest_even: bool) usize {
    @setFloatMode(.strict);
    for (0..n) |j| {
        var d = l[j + j * n].re;
        for (0..j) |k| {
            const z = l[j + k * n];
            if (nearest_even) {
                d -= exact.mulNearestEven(z.re, z.re) + exact.mulNearestEven(z.im, z.im);
            } else {
                d -= z.re * z.re + z.im * z.im;
            }
        }
        if (!(d > 0) or (contract == .checked_finite and !std.math.isFinite(d))) return j + 1;
        const root = @sqrt(d);
        l[j + j * n] = .{ .re = root, .im = 0 };
        for (j + 1..n) |i| {
            var z = l[i + j * n];
            for (0..j) |k| {
                const row = l[i + k * n];
                const column = conjugate(l[j + k * n]);
                z = subtract(z, if (nearest_even) productWideDense(row, column) else product(row, column));
            }
            l[i + j * n] = if (nearest_even) scaleWideDense(z, 1 / root) else scaled(z, 1 / root);
        }
        for (0..j) |i| l[i + j * n] = .{ .re = 0, .im = 0 };
    }
    return 0;
}
// Keep the checked specialization outside the stock Core dispatch.
noinline fn choleskyWideNearestEven(l: []WideComplex, n: usize) usize {
    return cholesky(l, n, .checked_finite, true);
}

fn transform(h: anytype, l: @TypeOf(h), tmp: @TypeOf(h), n: usize, problem: Problem) void {
    if (problem == .ax_lambda_bx) {
        for (0..n) |j| for (0..n) |i| {
            var z = h[i + j * n];
            for (0..i) |k| z = subtract(z, product(l[i + k * n], tmp[k + j * n]));
            tmp[i + j * n] = scaled(z, 1 / l[i + i * n].re);
        };
        for (0..n) |i| for (0..n) |j| {
            var z = tmp[i + j * n];
            for (0..j) |k| z = subtract(z, product(h[i + k * n], conjugate(l[j + k * n])));
            h[i + j * n] = scaled(z, 1 / l[j + j * n].re);
        };
    } else {
        for (0..n) |j| for (0..n) |i| {
            var z: @TypeOf(h[0]) = .{ .re = 0, .im = 0 };
            for (j..n) |k| z = subtract(z, scaled(product(h[i + k * n], l[k + j * n]), -1));
            tmp[i + j * n] = z;
        };
        for (0..n) |j| for (0..n) |i| {
            var z: @TypeOf(h[0]) = .{ .re = 0, .im = 0 };
            for (i..n) |k| z = subtract(z, scaled(product(conjugate(l[k + i * n]), tmp[k + j * n]), -1));
            h[i + j * n] = z;
        };
    }
    hermitianize(h, n);
}

inline fn productWideDense(a: WideComplex, b: WideComplex) WideComplex {
    @setFloatMode(.strict);
    return .{
        .re = exact.mulNearestEven(a.re, b.re) - exact.mulNearestEven(a.im, b.im),
        .im = exact.mulNearestEven(a.re, b.im) + exact.mulNearestEven(a.im, b.re),
    };
}

inline fn scaleWideDense(z: WideComplex, x: f128) WideComplex {
    return .{ .re = exact.mulNearestEven(z.re, x), .im = exact.mulNearestEven(z.im, x) };
}

noinline fn normalizeWideDense(h: []WideComplex, reduced_scale: f128) bool {
    @setFloatMode(.strict);
    const inverse = 1 / reduced_scale;
    for (h) |*z| {
        z.* = scaleWideDense(z.*, inverse);
        if (!std.math.isFinite(z.re) or !std.math.isFinite(z.im)) return false;
    }
    return true;
}

noinline fn transformWideDense(h: []WideComplex, l: []const WideComplex, tmp: []WideComplex, n: usize) void {
    @setFloatMode(.strict);
    for (0..n) |j| for (0..n) |i| {
        var z = h[i + j * n];
        for (0..i) |k| z = subtract(z, productWideDense(l[i + k * n], tmp[k + j * n]));
        tmp[i + j * n] = scaleWideDense(z, 1 / l[i + i * n].re);
    };
    for (0..n) |i| for (0..n) |j| {
        var z = tmp[i + j * n];
        for (0..j) |k| z = subtract(z, productWideDense(h[i + k * n], conjugate(l[j + k * n])));
        h[i + j * n] = scaleWideDense(z, 1 / l[j + j * n].re);
    };
    hermitianize(h, n);
}

noinline fn recoverWideDense(v: []WideComplex, l: []const WideComplex, n: usize, neig: usize) void {
    @setFloatMode(.strict);
    for (0..neig) |j| {
        var i = n;
        while (i > 0) {
            i -= 1;
            var z = v[i + j * n];
            for (i + 1..n) |k| z = subtract(z, productWideDense(conjugate(l[k + i * n]), v[k + j * n]));
            v[i + j * n] = scaleWideDense(z, 1 / l[i + i * n].re);
        }
    }
}

fn wideMagnitudeBits(value: f128) u128 {
    return @as(u128, @bitCast(value)) & (std.math.maxInt(u128) >> 1);
}

fn wideNormal(value: f128) bool {
    const exponent: u15 = @truncate(wideMagnitudeBits(value) >> 112);
    return exponent != 0 and exponent != 0x7fff;
}

fn wideNormalOrZero(value: f128) bool {
    return wideNormal(value) or wideMagnitudeBits(value) == 0;
}

fn safeZeroProductOperand(z: WideComplex) bool {
    return wideNormalOrZero(z.re) and wideNormalOrZero(z.im);
}

fn safeZeroSubtractionReceiver(z: WideComplex) bool {
    return wideNormal(z.re) and wideNormal(z.im);
}

fn isDiagonalWideFactor(l: []const WideComplex, n: usize) bool {
    for (0..n) |j| for (j + 1..n) |i| {
        const z = l[i + j * n];
        if ((wideMagnitudeBits(z.re) | wideMagnitudeBits(z.im)) != 0) return false;
    };
    return true;
}

// In a diagonal solve every omitted product uses an exact signed zero
// factor. It produces only signed zeros when the other operand has normal
// or zero components. Subtracting those zeros from normal components is
// exact in all rounding modes. Run the original updates otherwise.
noinline fn transformWideDiagonal(h: []WideComplex, l: []const WideComplex, tmp: []WideComplex, n: usize) void {
    for (0..n) |j| {
        var prior_safe = true;
        for (0..n) |i| {
            var z = h[i + j * n];
            if (!prior_safe or !safeZeroSubtractionReceiver(z)) {
                for (0..i) |k| z = subtract(z, product(l[i + k * n], tmp[k + j * n]));
            }
            const value = scaled(z, 1 / l[i + i * n].re);
            tmp[i + j * n] = value;
            prior_safe = prior_safe and safeZeroProductOperand(value);
        }
    }
    for (0..n) |i| {
        var prior_safe = true;
        for (0..n) |j| {
            var z = tmp[i + j * n];
            if (!prior_safe or !safeZeroSubtractionReceiver(z)) {
                for (0..j) |k| z = subtract(z, product(h[i + k * n], conjugate(l[j + k * n])));
            }
            const value = scaled(z, 1 / l[j + j * n].re);
            h[i + j * n] = value;
            prior_safe = prior_safe and safeZeroProductOperand(value);
        }
    }
    hermitianize(h, n);
}

noinline fn recoverWideDiagonal(v: []WideComplex, l: []const WideComplex, n: usize, neig: usize) void {
    for (0..neig) |j| {
        var prior_safe = true;
        var i = n;
        while (i > 0) {
            i -= 1;
            var z = v[i + j * n];
            if (!prior_safe or !safeZeroSubtractionReceiver(z)) {
                for (i + 1..n) |k| z = subtract(z, product(conjugate(l[k + i * n]), v[k + j * n]));
            }
            const value = scaled(z, 1 / l[i + i * n].re);
            v[i + j * n] = value;
            prior_safe = prior_safe and safeZeroProductOperand(value);
        }
    }
}

pub fn solve(comptime C: type, a: dense.ConstMatrix(C), triangle: Triangle, eigenvalues: []cx.scalar.Real(C), vectors: ?dense.Matrix(C), workspace: []WorkspaceScalar(C), options: Options) Error!Result {
    return solveImpl(C, a, null, .ax_lambda_bx, triangle, eigenvalues, vectors, workspace, options, .checked_finite, false, {});
}
pub fn solveGeneralized(comptime C: type, a: dense.ConstMatrix(C), b: dense.ConstMatrix(C), problem: Problem, triangle: Triangle, eigenvalues: []cx.scalar.Real(C), vectors: ?dense.Matrix(C), workspace: []WorkspaceScalar(C), options: Options) Error!Result {
    return solveImpl(C, a, b, problem, triangle, eigenvalues, vectors, workspace, options, .checked_finite, false, {});
}
pub fn solveWithContract(comptime C: type, a: dense.ConstMatrix(C), triangle: Triangle, eigenvalues: []cx.scalar.Real(C), vectors: ?dense.Matrix(C), workspace: []WorkspaceScalar(C), options: Options, comptime contract: Contract) Error!Result {
    return solveImpl(C, a, null, .ax_lambda_bx, triangle, eigenvalues, vectors, workspace, options, contract, false, {});
}
pub fn solveGeneralizedWithContract(comptime C: type, a: dense.ConstMatrix(C), b: dense.ConstMatrix(C), problem: Problem, triangle: Triangle, eigenvalues: []cx.scalar.Real(C), vectors: ?dense.Matrix(C), workspace: []WorkspaceScalar(C), options: Options, comptime contract: Contract) Error!Result {
    return solveImpl(C, a, b, problem, triangle, eigenvalues, vectors, workspace, options, contract, false, {});
}
/// Experimental checked C128 route. An iteration is one shifted QL step.
/// Result.sweeps stays zero. Only the diagnostics count QL iterations.
pub fn solveGeneralizedWideQl(a: dense.ConstMatrix(C128), b: dense.ConstMatrix(C128), problem: Problem, triangle: Triangle, eigenvalues: []f64, vectors: ?dense.Matrix(C128), workspace: []WorkspaceScalar(C128), max_iterations: ?usize, diagnostics: *WideQlDiagnostics) Error!Result {
    diagnostics.* = .{};
    return solveImpl(C128, a, b, problem, triangle, eigenvalues, vectors, workspace, .{}, .checked_finite, true, .{
        .max_iterations = max_iterations,
        .diagnostics = diagnostics,
    });
}

pub const NativeTrialComplex = cx.WideComplex(cx.scalar.ComplexF32);

pub const NativeStandardError = Error || error{UnsupportedFloatingPointMode};
pub const NativeStandardResult = tri.Result;

/// One checked standard problem. Prepare reads only the chosen triangle and
/// real diagonal, before the caller borrows any temporary memory. All backing
/// slices remain live and the input is immutable through solve.
pub const NativeStandard = struct {
    matrix: dense.ConstMatrix(C128),
    stored: Triangle,
    eigenvalues: []f64,
    eigenvectors: ?dense.Matrix(C128),
    workspace_length: usize,
    scale_exponent: i32,

    pub fn prepare(
        a: dense.ConstMatrix(C128),
        triangle: Triangle,
        eigenvalues: []f64,
        vectors: ?dense.Matrix(C128),
    ) NativeStandardError!NativeStandard {
        @setFloatMode(.strict);
        const n = a.row_count;
        if (a.column_count != n) return error.DimensionMismatch;
        _ = try a.check();
        const count = try nativeStandardWorkspaceLength(n, vectors != null);
        if (eigenvalues.len < n) return error.BufferTooSmall;
        try validation.noOverlap(C128, a.values, f64, eigenvalues);
        if (vectors) |z| {
            if (z.row_count != n or z.column_count != n) return error.DimensionMismatch;
            _ = try z.check();
            try validation.noOverlap(C128, z.values, C128, a.values);
            try validation.noOverlap(C128, z.values, f64, eigenvalues);
        }
        if (n != 0 and !@import("../../numerics/floating_point.zig").defaultControls())
            return error.UnsupportedFloatingPointMode;
        var largest: f64 = 0;
        for (0..n) |j| {
            const first = if (triangle == .lower) j else 0;
            const limit = if (triangle == .lower) n else j + 1;
            for (first..limit) |i| {
                const z = get(C128, a, triangle, i, j);
                if (!cx.finite(C128, z)) return error.NonFiniteInput;
                largest = @max(largest, @max(@abs(z.re), @abs(z.im)));
            }
        }
        const exponent = if (largest == 0) 0 else std.math.frexp(largest).exponent;
        return .{
            .matrix = a,
            .stored = triangle,
            .eigenvalues = eigenvalues,
            .eigenvectors = vectors,
            .workspace_length = count,
            .scale_exponent = exponent,
        };
    }

    pub fn solve(self: NativeStandard, workspace: []NativeTrialComplex, max_iterations: ?usize) Error!NativeStandardResult {
        @setFloatMode(.strict);
        const a = self.matrix;
        const n = a.row_count;
        if (workspace.len < self.workspace_length) return error.BufferTooSmall;
        try validation.noOverlap(C128, a.values, NativeTrialComplex, workspace);
        try validation.noOverlap(f64, self.eigenvalues, NativeTrialComplex, workspace);
        const vectors = self.eigenvectors;
        if (vectors) |z| try validation.noOverlap(C128, z.values, NativeTrialComplex, workspace);
        if (n == 0) return .{ .status = .converged };
        const work = workspace[0..self.workspace_length];
        const values = self.eigenvalues[0..n];
        const triangle = self.stored;
        const exponent = self.scale_exponent;
        const nn = n * n;
        const h = work[0..nn];
        const basis_end = if (vectors != null) 2 * nn else nn;
        const q = work[nn..basis_end];
        const scratch = work[basis_end..];
        for (0..n) |j| {
            const first = if (triangle == .lower) j else 0;
            const limit = if (triangle == .lower) n else j + 1;
            for (first..limit) |i| {
                const z = get(C128, a, triangle, i, j);
                const re = tri.scaleExact(z.re, -exponent) orelse return .{ .status = .range_limit };
                const im = tri.scaleExact(z.im, -exponent) orelse return .{ .status = .range_limit };
                const entry = NativeTrialComplex{ .re = re, .im = im };
                h[i + j * n] = entry;
                if (i != j) h[j + i * n] = conjugate(entry);
            }
        }
        var result = LapackTridiagonal.solveNativeStandard(h, q, scratch, n, max_iterations, vectors != null);
        if (result.status == .nonfinite_input) result.status = .range_limit;
        if (result.status != .converged) return result;
        // Stage the unscaled values in dead workspace before publishing either
        // output. A true eigenvalue outside binary64 fails without a partial write.
        for (scratch[0..n], 0..) |*entry, j| {
            const unscaled = h[j + j * n].re;
            const value = if (unscaled == 0) unscaled else std.math.ldexp(unscaled, exponent);
            if (!std.math.isFinite(value) or (value == 0 and unscaled != 0)) return .{ .status = .range_limit, .iterations = result.iterations };
            entry.re = value;
        }
        for (values, scratch[0..n]) |*out, entry| out.* = entry.re;
        if (vectors) |z| for (0..n) |j| {
            for (0..n) |i| {
                const entry = q[i + j * n];
                z.values[i + j * z.leading_dimension] = .{ .re = entry.re, .im = entry.im };
            }
        };
        return result;
    }
};

pub fn nativeStandardWorkspaceLength(n: usize, vectors: bool) error{InvalidLength}!usize {
    const square = std.math.mul(usize, n, n) catch return error.InvalidLength;
    const count = if (vectors)
        std.math.mul(usize, square, 3) catch return error.InvalidLength
    else blk: {
        const panel = std.math.mul(usize, n, 2) catch return error.InvalidLength;
        break :blk std.math.add(usize, square, panel) catch return error.InvalidLength;
    };
    const bytes = storage.byteLength(count, @sizeOf(NativeTrialComplex)) catch return error.InvalidLength;
    if (bytes > std.math.maxInt(isize)) return error.InvalidLength;
    return count;
}

const trial_complex_lanes = @max(1, @min(4, (std.simd.suggestVectorLength(f64) orelse 2) / 2));
const TrialVector = @Vector(2 * trial_complex_lanes, f64);
const TrialBits = @Vector(2 * trial_complex_lanes, u64);

inline fn subtractTrialProduct(dst: []NativeTrialComplex, src: []const NativeTrialComplex, weight: NativeTrialComplex) void {
    comptime {
        if (@sizeOf(NativeTrialComplex) != 2 * @sizeOf(f64) or
            @offsetOf(NativeTrialComplex, "re") != 0 or @offsetOf(NativeTrialComplex, "im") != @sizeOf(f64))
            @compileError("The vectorized trial requires interleaved real and imaginary fields");
    }
    @setFloatMode(.strict);
    const permutations: [2 * trial_complex_lanes]i32, const signs: [2 * trial_complex_lanes]u64 = comptime masks: {
        var permutation: [2 * trial_complex_lanes]i32 = undefined;
        var sign: [2 * trial_complex_lanes]u64 = undefined;
        for (0..trial_complex_lanes) |lane| {
            permutation[2 * lane] = 2 * lane + 1;
            permutation[2 * lane + 1] = 2 * lane;
            sign[2 * lane] = 1 << 63;
            sign[2 * lane + 1] = 0;
        }
        break :masks .{ permutation, sign };
    };
    const real: TrialVector = @splat(weight.re);
    const imag: TrialVector = @splat(weight.im);
    const sign: TrialBits = signs;
    var i: usize = 0;
    while (i + trial_complex_lanes <= dst.len) : (i += trial_complex_lanes) {
        const source: *align(@alignOf(NativeTrialComplex)) const TrialVector = @ptrCast(src.ptr + i);
        const destination: *align(@alignOf(NativeTrialComplex)) TrialVector = @ptrCast(dst.ptr + i);
        const components = source.*;
        const re = components * real;
        const im = @shuffle(f64, components, undefined, permutations) * imag;
        const signed: TrialVector = @bitCast(@as(TrialBits, @bitCast(im)) ^ sign);
        destination.* = destination.* - (re + signed);
    }
    for (dst[i..], src[i..]) |*a, b| a.* = subtract(a.*, product(b, weight));
}

fn transformNativeTrial(h: []NativeTrialComplex, l: []const NativeTrialComplex, tmp: []NativeTrialComplex, n: usize) void {
    @setFloatMode(.strict);
    // Left and right triangular solves keep each entry's original ascending
    // product and subtraction sequence. Independent rows share contiguous
    // SIMD operations. All three matrices are disjoint trial workspace.
    for (0..n) |j| {
        const panel = tmp[j * n ..][0..n];
        @memcpy(panel, h[j * n ..][0..n]);
        for (0..n) |k| {
            const column = l[k * n ..][0..n];
            panel[k] = scaled(panel[k], 1 / column[k].re);
            subtractTrialProduct(panel[k + 1 ..], column[k + 1 ..], panel[k]);
        }
    }
    for (0..n) |j| {
        const panel = h[j * n ..][0..n];
        @memcpy(panel, tmp[j * n ..][0..n]);
        for (0..j) |k| {
            subtractTrialProduct(panel, h[k * n ..][0..n], conjugate(l[j + k * n]));
        }
        const reciprocal = 1 / l[j + j * n].re;
        for (panel) |*entry| entry.* = scaled(entry.*, reciprocal);
    }
    hermitianize(h, n);
}

fn nativeScale(matrix: dense.ConstMatrix(C128)) f64 {
    var scale: f64 = 0;
    for (0..matrix.column_count) |j| for (matrix.values[j * matrix.leading_dimension ..][0..matrix.row_count]) |value| {
        scale = @max(scale, @max(@abs(value.re), @abs(value.im)));
    };
    return if (scale == 0) 1 else scale;
}

fn nativeLoad(input: dense.ConstMatrix(C128), destination: []NativeTrialComplex, scale_value: f64) void {
    const n = input.row_count;
    for (0..n) |j| for (j..n) |i| {
        const value = input.values[i + j * input.leading_dimension];
        const entry = NativeTrialComplex{ .re = value.re / scale_value, .im = if (i == j) 0 else value.im / scale_value };
        destination[i + j * n] = entry;
        if (i != j) destination[j + i * n] = conjugate(entry);
    };
}

/// Private trial. The checked caller has already admitted bounded Hermitian
/// matrices and disjoint scratch and staging. No trial output is public.
pub fn solveGeneralizedNativeTrial(a: dense.ConstMatrix(C128), b: dense.ConstMatrix(C128), eigenvalues: []f64, vectors: dense.Matrix(C128), workspace: []NativeTrialComplex) ?usize {
    @setFloatMode(.strict);
    const n = a.row_count;
    const nn = n * n;
    const h = workspace[0..nn];
    const v = workspace[nn .. 2 * nn];
    const l = workspace[2 * nn .. 3 * nn];
    const tmp = workspace[3 * nn .. 4 * nn];
    const sa = nativeScale(a);
    const sb = nativeScale(b);
    nativeLoad(a, h, sa);
    nativeLoad(b, l, sb);
    if (cholesky(l, n, .checked_finite, false) != 0) return null;
    const target = @import("builtin").target;
    const tiled = switch (comptime target.cpu.arch) {
        .x86_64 => n >= 24,
        .aarch64 => target.os.tag == .macos and n >= 96,
        else => false,
    };
    if (tiled) transformNativeTrial(h, l, tmp, n) else transform(h, l, tmp, n, .ax_lambda_bx);
    var reduced_scale: f64 = 0;
    for (h) |entry| {
        if (!std.math.isFinite(entry.re) or !std.math.isFinite(entry.im)) return null;
        reduced_scale = @max(reduced_scale, @max(@abs(entry.re), @abs(entry.im)));
    }
    if (reduced_scale == 0) reduced_scale = 1;
    const inverse = 1 / reduced_scale;
    if (!std.math.isFinite(inverse)) return null;
    for (h) |*entry| entry.* = scaled(entry.*, inverse);
    const result = LapackTridiagonal.solveNativeChecked(h, v, tmp, n, null);
    if (result.status != .converged) return null;
    for (0..n) |i| {
        var smallest = i;
        for (i + 1..n) |j| {
            if (h[j + j * n].re < h[smallest + smallest * n].re) smallest = j;
        }
        if (smallest != i) {
            std.mem.swap(NativeTrialComplex, &h[i + i * n], &h[smallest + smallest * n]);
            for (0..n) |k| std.mem.swap(NativeTrialComplex, &v[k + i * n], &v[k + smallest * n]);
        }
    }
    const unscale_vectors = 1 / @sqrt(sb);
    const eigen_scale = sa / sb;
    for (0..n) |j| {
        var i = n;
        while (i != 0) {
            i -= 1;
            var entry = v[i + j * n];
            for (i + 1..n) |k| entry = subtract(entry, product(conjugate(l[k + i * n]), v[k + j * n]));
            v[i + j * n] = scaled(entry, 1 / l[i + i * n].re);
        }
        const value = h[j + j * n].re * reduced_scale * eigen_scale;
        if (!std.math.isFinite(value)) return null;
        eigenvalues[j] = value;
        for (0..n) |row| {
            const entry = scaled(v[row + j * n], unscale_vectors);
            if (!std.math.isFinite(entry.re) or !std.math.isFinite(entry.im)) return null;
            vectors.values[row + j * vectors.leading_dimension] = .{ .re = entry.re, .im = entry.im };
        }
    }
    return result.iterations;
}

fn solveImpl(comptime C: type, a: dense.ConstMatrix(C), b: ?dense.ConstMatrix(C), problem: Problem, triangle: Triangle, eigenvalues: []cx.scalar.Real(C), vectors: ?dense.Matrix(C), workspace: []WorkspaceScalar(C), options: Options, comptime contract: Contract, comptime wide_ql: bool, request: if (wide_ql) WideQlRequest else void) Error!Result {
    const W = cx.Wide(C);
    const R = cx.scalar.Real(C);
    const n = a.row_count;
    if (a.column_count != n) return error.DimensionMismatch;
    const alen = try a.check();
    const count = try workspaceLength(C, n);
    if (eigenvalues.len < n or workspace.len < count) return error.BufferTooSmall;
    if (options.relative_tolerance) |t| {
        if (!(t > 0 and t < 1) or !std.math.isFinite(t)) return error.InvalidTolerance;
    }
    const w = workspace[0..count];
    const values = eigenvalues[0..n];
    try validation.noOverlap(C, a.values[0..alen], R, values);
    try validation.noOverlap(C, a.values[0..alen], WorkspaceScalar(C), w);
    try validation.noOverlap(R, values, WorkspaceScalar(C), w);
    var vlen: usize = 0;
    if (vectors) |z| {
        if (z.row_count != n or z.column_count != n) return error.DimensionMismatch;
        vlen = try z.check();
        try validation.noOverlap(C, z.values[0..vlen], C, a.values[0..alen]);
        try validation.noOverlap(C, z.values[0..vlen], R, values);
        try validation.noOverlap(C, z.values[0..vlen], WorkspaceScalar(C), w);
    }
    if (b) |m| {
        if (m.row_count != n or m.column_count != n) return error.DimensionMismatch;
        const blen = try m.check();
        try validation.noOverlap(C, m.values[0..blen], R, values);
        try validation.noOverlap(C, m.values[0..blen], WorkspaceScalar(C), w);
        if (vectors) |z| try validation.noOverlap(C, m.values[0..blen], C, z.values[0..vlen]);
    }
    const sa = try scan(C, a, triangle, contract);
    const sb: W = if (b) |m| try scan(C, m, triangle, contract) else 1;
    if (n == 0) return .{ .status = .converged };
    const nn = n * n;
    const h = w[0..nn];
    const v = w[nn .. 2 * nn];
    const l = w[2 * nn .. 3 * nn];
    const tmp = w[3 * nn .. 4 * nn];
    load(C, a, triangle, sa, h);
    var diagonal_metric = false;
    var exact_dense_metric = false;
    if (b) |m| {
        load(C, m, triangle, sb, l);
        const pivot = if (wide_ql and LapackTridiagonal.permitsNearestEvenProducts())
            choleskyWideNearestEven(l, n)
        else
            cholesky(l, n, contract, false);
        if (pivot != 0) return .{ .status = .not_positive_definite, .failing_pivot = pivot };
        if (wide_ql and problem == .ax_lambda_bx and isDiagonalWideFactor(l, n)) {
            diagonal_metric = true;
            transformWideDiagonal(h, l, tmp, n);
        } else if (wide_ql and problem == .ax_lambda_bx and LapackTridiagonal.permitsNearestEvenProducts()) {
            exact_dense_metric = true;
            transformWideDense(h, l, tmp, n);
        } else {
            transform(h, l, tmp, n, problem);
        }
    }
    // A second normalization bounds standard eigensolver intermediates after reduction.
    var reduced_scale: W = 0;
    for (h) |z| {
        reduced_scale = @max(reduced_scale, @max(@abs(z.re), @abs(z.im)));
    }
    if (!std.math.isFinite(reduced_scale)) {
        if (contract == .checked_finite) return .{ .status = .range_limit };
        reduced_scale = 1;
    }
    // The transformed Hermitian spectral radius bounds every component.
    // Even the minimum binary64 undo scale (2^-2148) leaves an eigenvalue
    // out of range here. Avoid a subnormal reciprocal on the default route.
    if (comptime wide_ql) {
        if (request.max_iterations == null and reduced_scale > 0x1p16382 and
            LapackTridiagonal.permitsNearestEvenProducts())
        {
            request.diagnostics.* = .{};
            return .{ .status = .range_limit };
        }
    }
    if (reduced_scale == 0) reduced_scale = 1;
    if (wide_ql and LapackTridiagonal.permitsNearestEvenProducts()) {
        if (!normalizeWideDense(h, reduced_scale)) return .{ .status = .range_limit };
    } else {
        for (h) |*z| {
            z.* = scaled(z.*, 1 / reduced_scale);
            if (wide_ql and (!std.math.isFinite(z.re) or !std.math.isFinite(z.im)))
                return .{ .status = .range_limit };
        }
    }
    const result: Result = if (comptime wide_ql) blk: {
        const t = LapackTridiagonal.solveWideChecked(h, v, tmp, n, request.max_iterations);
        request.diagnostics.* = .{
            .iterations = t.iterations,
            .unconverged = t.unconverged,
            .failed_block = t.failed_block,
        };
        break :blk .{ .status = switch (t.status) {
            .converged => .converged,
            .iteration_limit => .iteration_limit,
            .nonfinite_input, .range_limit => .range_limit,
        } };
    } else if (contract == .checked_finite) jacobi(C, h, v, n, options) else blk: {
        const t = LapackTridiagonal.solve(C, h, v, tmp, n, options.max_sweeps *| n);
        break :blk .{ .status = if (t.unconverged == 0) .converged else .iteration_limit, .sweeps = t.iterations, .unconverged = t.unconverged, .failed_block = t.failed_block };
    };
    if (contract == .checked_finite and result.status != .converged) return result;
    if (result.status == .converged) {
        for (0..n) |i| {
            var smallest = i;
            for (i + 1..n) |j| {
                if (h[j + j * n].re < h[smallest + smallest * n].re) smallest = j;
            }
            if (smallest != i) {
                std.mem.swap(WorkspaceScalar(C), &h[i + i * n], &h[smallest + smallest * n]);
                for (0..n) |k| std.mem.swap(WorkspaceScalar(C), &v[k + i * n], &v[k + smallest * n]);
            }
        }
    }
    if (b != null and vectors != null) {
        const neig = if (contract == .heev_ieee_v1 and result.status == .iteration_limit)
            (if (options.generalized_failure_vectors == .keep_reduced) 0 else result.unconverged -| 1)
        else
            n;
        if (problem == .bax_lambda_x) {
            for (0..neig) |j| for (0..n) |i| {
                var z: WorkspaceScalar(C) = .{ .re = 0, .im = 0 };
                for (0..i + 1) |k| z = subtract(z, scaled(product(l[i + k * n], v[k + j * n]), -1));
                tmp[i + j * n] = scaled(z, @sqrt(sb));
            };
            @memcpy(v[0 .. neig * n], tmp[0 .. neig * n]);
        } else {
            if (wide_ql and diagonal_metric) {
                recoverWideDiagonal(v, l, n, neig);
            } else if (wide_ql and exact_dense_metric) {
                recoverWideDense(v, l, n, neig);
            } else {
                for (0..neig) |j| {
                    var i = n;
                    while (i > 0) {
                        i -= 1;
                        var z = v[i + j * n];
                        for (i + 1..n) |k| z = subtract(z, product(conjugate(l[k + i * n]), v[k + j * n]));
                        v[i + j * n] = scaled(z, 1 / l[i + i * n].re);
                    }
                }
            }
            if (wide_ql and exact_dense_metric) {
                for (v[0 .. neig * n]) |*z| z.* = scaleWideDense(z.*, 1 / @sqrt(sb));
            } else {
                for (v[0 .. neig * n]) |*z| z.* = scaled(z.*, 1 / @sqrt(sb));
            }
        }
    }
    const eigen_scale = if (b == null) sa else if (problem == .ax_lambda_bx) sa / sb else sa * sb;
    if (contract == .checked_finite) {
        for (0..n) |j| {
            const value: R = @floatCast(h[j + j * n].re * reduced_scale * eigen_scale);
            if (!std.math.isFinite(value)) return .{ .status = .range_limit, .sweeps = result.sweeps };
            if (vectors != null) for (0..n) |i| {
                if (cx.narrow(C, v[i + j * n]) == null) return .{ .status = .range_limit, .sweeps = result.sweeps };
            };
        }
    }
    for (0..n) |j| {
        values[j] = @floatCast(h[j + j * n].re * reduced_scale * eigen_scale);
        if (vectors) |z| for (0..n) |i| {
            z.values[i + j * z.leading_dimension] = if (contract == .checked_finite) cx.narrow(C, v[i + j * n]).? else .{ .re = @floatCast(v[i + j * n].re), .im = @floatCast(v[i + j * n].im) };
        };
    }
    return result;
}
