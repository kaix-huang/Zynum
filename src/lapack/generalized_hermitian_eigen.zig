// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Native full-spectrum complex Hermitian-definite solve and acceptance checks.
const std = @import("std");
const execution = @import("zynum-execution");
const dense = @import("../numerics/dense.zig");
const storage = @import("../numerics/storage.zig");
const cx = @import("../numerics/complex.zig");
const multiplyF64Wide = @import("../numerics/recurrence_arithmetic.zig").multiplyF64Wide;
const hermitian = @import("core/hermitian_eigen.zig");

const C128 = cx.scalar.ComplexF64;
const Wide = hermitian.WorkspaceScalar(C128);
pub const ScratchExclusion = storage.ByteRange;
pub const scratchExclusion = storage.byteRange;
pub const Arguments = struct {
    h: dense.ConstMatrix(C128),
    s: dense.ConstMatrix(C128),
    eigenvalues: []f64,
    coefficients: dense.Matrix(C128),
    options: hermitian.Options = .{},
    /// Prevalidated control ranges the provider lease must not overlap.
    excluded_scratch: []const ScratchExclusion = &.{},
};
pub const Error = execution.ExecutionError || hermitian.Error || error{ InvalidView, NonHermitianInput };
pub const Status = enum { converged, not_positive_definite, iteration_limit, nonfinite_arithmetic, accuracy_not_met };
pub const Result = struct {
    status: Status,
    failing_pivot: usize = 0,
    sweeps: usize = 0,
};

pub const QlResult = struct {
    status: Status,
    failing_pivot: usize = 0,
    iterations: usize = 0,
};

const residual_tolerance: f128 = 1e-12;
const orthogonality_tolerance: f128 = 1e-10;
const componentwise_certificate_max_order = 64;
const certificate_max_order = 128;

const Algorithm = enum { jacobi, ql };

fn ResultFor(comptime algorithm: Algorithm) type {
    return if (algorithm == .ql) QlResult else Result;
}

fn backing(values: anytype) Error!storage.ByteRange {
    const T = @typeInfo(@TypeOf(values)).pointer.child;
    const bytes = storage.byteLength(values.len, @sizeOf(T)) catch return error.ExtentOverflow;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    const address = @intFromPtr(values.ptr);
    if ((bytes != 0 and address == 0) or address % @alignOf(T) != 0) return error.InvalidView;
    return storage.byteRange(address, bytes) catch error.ExtentOverflow;
}

fn column(matrix: dense.ConstMatrix(C128), j: usize) []const C128 {
    return matrix.values[j * matrix.leading_dimension ..][0..matrix.row_count];
}

fn sameComponent(left: u64, right: u64) bool {
    return left == right or (left << 1 == 0 and right << 1 == 0);
}

fn checkHermitian(matrix: dense.ConstMatrix(C128)) Error!void {
    for (0..matrix.column_count) |j| {
        for (column(matrix, j)) |value| if (!cx.finite(C128, value)) return error.NonFiniteInput;
    }
    const sign_bit: u64 = 1 << 63;
    for (0..matrix.column_count) |j| {
        const entries = column(matrix, j);
        if (!sameComponent(@bitCast(entries[j].im), 0)) return error.NonHermitianInput;
        for (j + 1..matrix.row_count) |i| {
            const upper = column(matrix, i)[j];
            if (!sameComponent(@bitCast(entries[i].re), @bitCast(upper.re)) or
                !sameComponent(@bitCast(entries[i].im), @as(u64, @bitCast(upper.im)) ^ sign_bit))
                return error.NonHermitianInput;
        }
    }
}

fn absSquared(value: Wide) f128 {
    return value.re * value.re + value.im * value.im;
}

fn vectorNormSquared(values: []const C128) f128 {
    var squared: f128 = 0;
    for (values) |value| squared += absSquared(cx.widen(C128, value));
    return squared;
}

const NormBounds = struct {
    frobenius: f128,
    largest_column: f128,
};

fn normBounds(matrix: dense.ConstMatrix(C128)) NormBounds {
    var frobenius_squared: f128 = 0;
    var largest_column_squared: f128 = 0;
    for (0..matrix.column_count) |j| {
        const squared = vectorNormSquared(column(matrix, j));
        frobenius_squared += squared;
        largest_column_squared = @max(largest_column_squared, squared);
    }
    return .{ .frobenius = @sqrt(frobenius_squared), .largest_column = @sqrt(largest_column_squared) };
}

fn addAdjointProduct(total: *Wide, first: Wide, second: Wide) void {
    total.re += first.re * second.re + first.im * second.im;
    total.im += first.re * second.im - first.im * second.re;
}

fn adjointDot(first: []const C128, second: []const C128) Wide {
    var result: Wide = .{ .re = 0, .im = 0 };
    for (first, second) |a, b| {
        result.re += multiplyF64Wide(a.re, b.re) + multiplyF64Wide(a.im, b.im);
        result.im += multiplyF64Wide(a.re, b.im) - multiplyF64Wide(a.im, b.re);
    }
    return result;
}

fn bounded(value: f64) bool {
    const magnitude = @as(u64, @bitCast(value)) & (std.math.maxInt(u64) >> 1);
    const lower: u64 = @bitCast(@as(f64, 0x1p-128));
    const upper: u64 = @bitCast(@as(f64, 0x1p128));
    return magnitude == 0 or (magnitude >= lower and magnitude <= upper);
}

fn boundedSquaredNorm(values: []const C128) ?f64 {
    var squared: f64 = 0;
    for (values) |value| {
        if (!bounded(value.re) or !bounded(value.im)) return null;
        squared += value.re * value.re + value.im * value.im;
    }
    return squared;
}

fn boundedLargestColumn(matrix: dense.ConstMatrix(C128)) ?f64 {
    var largest: f64 = 0;
    for (0..matrix.column_count) |j| {
        largest = @max(largest, boundedSquaredNorm(column(matrix, j)) orelse return null);
    }
    return @sqrt(largest);
}

const DotEstimate = struct {
    value: C128,
    absolute_sum: C128,
};

fn ordinaryAdjointDot(first: []const C128, second: []const C128) DotEstimate {
    var value: C128 = .{ .re = 0, .im = 0 };
    var absolute: C128 = .{ .re = 0, .im = 0 };
    for (first, second) |a, b| {
        const rr = a.re * b.re;
        const ii = a.im * b.im;
        const ri = a.re * b.im;
        const ir = a.im * b.re;
        value.re += rr + ii;
        value.im += ri - ir;
        absolute.re += @abs(rr) + @abs(ii);
        absolute.im += @abs(ri) + @abs(ir);
    }
    return .{ .value = value, .absolute_sum = absolute };
}

const proof_lanes = @min(4, std.simd.suggestVectorLength(f64) orelse 2);
const ProofVector = @Vector(2 * proof_lanes, f64);
const ProofBatch = struct {
    value: ProofVector = @splat(0),
    absolute: ProofVector = @splat(0),
};

fn complexSwap() @Vector(2 * proof_lanes, i32) {
    comptime var result: @Vector(2 * proof_lanes, i32) = undefined;
    for (0..2 * proof_lanes) |lane| result[lane] = lane ^ 1;
    return result;
}

const ProofBits = @Vector(2 * proof_lanes, u64);

fn complexSigns() ProofBits {
    comptime var result: ProofBits = undefined;
    for (0..2 * proof_lanes) |lane| result[lane] = if (lane % 2 == 0) 1 << 63 else 0;
    return result;
}

inline fn proofBatch(matrix: dense.ConstMatrix(C128), vector: []const C128, row: usize) ProofBatch {
    @setFloatMode(.strict);
    var result: ProofBatch = .{};
    for (vector, 0..) |x, k| {
        // Bit-Hermitian admission permits reading the opposite triangle.
        // Each lane follows the original contraction order.
        const input: *align(@alignOf(C128)) const ProofVector = @ptrCast(matrix.values.ptr + k * matrix.leading_dimension + row);
        const components = input.*;
        const xr: ProofVector = @splat(x.re);
        const xi: ProofVector = @splat(x.im);
        const first = components * xr;
        const second = @shuffle(f64, components, undefined, complexSwap()) * xi;
        const signed: ProofVector = @bitCast(@as(ProofBits, @bitCast(second)) ^ comptime complexSigns());
        result.value += first + signed;
        result.absolute += @abs(first) + @abs(second);
    }
    return result;
}

inline fn proofPair(h: dense.ConstMatrix(C128), s: dense.ConstMatrix(C128), vector: []const C128, row: usize) [2]ProofBatch {
    @setFloatMode(.strict);
    var results: [2]ProofBatch = @splat(.{});
    for (vector, 0..) |x, k| {
        const xr: ProofVector = @splat(x.re);
        const xi: ProofVector = @splat(x.im);
        inline for (.{ h, s }, 0..) |matrix, which| {
            // Hermitian admission and the original per-lane contraction
            // order apply to both independent products.
            const input: *align(@alignOf(C128)) const ProofVector = @ptrCast(matrix.values.ptr + k * matrix.leading_dimension + row);
            const components = input.*;
            const first = components * xr;
            const second = @shuffle(f64, components, undefined, complexSwap()) * xi;
            const signed: ProofVector = @bitCast(@as(ProofBits, @bitCast(second)) ^ comptime complexSigns());
            results[which].value += first + signed;
            results[which].absolute += @abs(first) + @abs(second);
        }
    }
    return results;
}

inline fn proofGram(
    packed_vectors: []const C128,
    n: usize,
    s_values: []const C128,
    s_absolute: []const C128,
    start: usize,
    diagonal: bool,
) ProofBatch {
    @setFloatMode(.strict);
    var seed: ProofVector = @splat(0);
    inline for (0..proof_lanes) |lane| seed[2 * lane] = -0.0;
    if (diagonal) seed[0] = -1.0;
    var result: ProofBatch = .{ .value = seed };
    if (diagonal) result.absolute[0] = 1.0;
    const imaginary_signs = comptime complexSigns() ^ @as(ProofBits, @splat(1 << 63));
    for (s_values, s_absolute, 0..) |b, bound, k| {
        const input: *align(@alignOf(C128)) const ProofVector = @ptrCast(packed_vectors.ptr + k * n + start);
        const components = input.*;
        const swapped = @shuffle(f64, components, undefined, complexSwap());
        const multiplied = components * @as(ProofVector, @splat(b.re));
        const signed: ProofVector = @bitCast(@as(ProofBits, @bitCast(multiplied)) ^ imaginary_signs);
        result.value += signed + swapped * @as(ProofVector, @splat(b.im));
        result.absolute += @abs(components) * @as(ProofVector, @splat(bound.re)) +
            @abs(swapped) * @as(ProofVector, @splat(bound.im));
    }
    return result;
}

// For the opt-in trial with small matrix components, use the IEEE
// bound |fl(x) - x| <= u*|x| + 2^-1022 including any
// underflow. All original components, eigenvalues and vector components
// are bounded above by 2^128 and n <= 128. Each complex dot has at most
// four products and four additions per element across its two lanes.
// Its absolute underflow allowance, even after growth by (1+u) at each
// step, is below 2^-1011 per component. The second dot or the lambda
// multiplication can amplify this by at most 2*n*2^128, with allowance
// for the rounded sums and their bounds still below 2^-862. Use a
// larger representable allowance before squaring. The original relative
// terms and all acceptance limits remain in force.
const small_matrix_absolute_error: f64 = 0x1p-800;

inline fn residualEnvelope(h: DotEstimate, s: DotEstimate, lambda: f64, error_factor: f64, comptime small_matrix: bool) f64 {
    @setFloatMode(.strict);
    const weight = @abs(lambda);
    const real = @abs(h.value.re - lambda * s.value.re) +
        error_factor * (h.absolute_sum.re + weight * s.absolute_sum.re);
    const imag = @abs(h.value.im - lambda * s.value.im) +
        error_factor * (h.absolute_sum.im + weight * s.absolute_sum.im);
    return if (small_matrix)
        envelopeSquare(real + small_matrix_absolute_error) + envelopeSquare(imag + small_matrix_absolute_error)
    else
        envelopeSquare(real) + envelopeSquare(imag);
}

fn envelopeSquare(bound: f64) f64 {
    if (bound == 0) return 0;
    const floored = @max(bound, 0x1p-480);
    return floored * floored;
}

const ProofInputNorms = struct { h: f64, s: f64 };

const ProofMode = enum { validate_wide, native_trial, small_components };

/// A one-sided certificate for the same wide check. An insufficient bound
/// leaves the decision to accuracyMet.
noinline fn certifyBounded(
    args: Arguments,
    values: []const f64,
    vectors: dense.ConstMatrix(C128),
    scratch: []Wide,
    comptime mode: ProofMode,
    comptime aggregate_gram: bool,
    input_norms: if (mode == .validate_wide) void else ProofInputNorms,
) bool {
    const trial = mode != .validate_wide;
    const small_matrix = mode == .small_components;
    const packed_trial = trial and @import("builtin").target.cpu.arch == .x86_64 and proof_lanes > 1;
    @setFloatMode(.strict);
    const n = values.len;
    const h_lower = if (trial) input_norms.h else boundedLargestColumn(args.h) orelse return false;
    const s_lower = if (trial) input_norms.s else boundedLargestColumn(args.s) orelse return false;
    const words = std.mem.bytesAsSlice(C128, std.mem.sliceAsBytes(scratch));
    const packed_vectors: []C128 = if (packed_trial) words[2 * n ..][0 .. n * n] else &.{};
    const packed_norms: []C128 = if (packed_trial) words[2 * n + n * n ..][0..n] else &.{};
    const max_vector_norm = if (!packed_trial) boundedLargestColumn(vectors) orelse return false else norm: {
        var largest: f64 = 0;
        for (0..n) |j| {
            var squared: f64 = 0;
            for (column(vectors, j), 0..) |value, row| {
                if (!bounded(value.re) or !bounded(value.im)) return false;
                squared += value.re * value.re + value.im * value.im;
                packed_vectors[row * n + j] = value;
            }
            largest = @max(largest, squared);
            packed_norms[j] = .{ .re = squared, .im = 0 };
        }
        break :norm @sqrt(largest);
    };

    for (values) |lambda| if (!bounded(lambda)) return false;

    // Each dot has at most n+2 roundings along a term's path. The residual
    // adds a multiplication and subtraction; the Gram defect nests two
    // dots. The margins cover rounding of both the estimate and the
    // nonnegative absolute-product sums, and roundoff in the wide check.
    const order: f64 = @floatFromInt(n);
    const roundoff: f64 = 0x1p-53;
    const residual_error = 4 * (order + 5) * roundoff;
    const gram_error = 4 * (2 * order + 8) * roundoff;
    const absolute_allowance: f64 = if (small_matrix) small_matrix_absolute_error else 0;
    const residual_factor: f64 = @floatCast(0.5 * residual_tolerance);
    const gram_limit = @as(f64, @floatCast(0.25 * orthogonality_tolerance)) / order;
    const gram_norm_limit: f64 = @floatCast(0.5 * orthogonality_tolerance);
    const gram_squared_limit = gram_norm_limit * gram_norm_limit;
    var gram_squared: f64 = 0;
    var previous_radius: f64 = 0;
    // If G=C^H S C satisfies ||G-I||_2 <= tau, the spectral theorem
    // gives a true eigenvalue within ||C||_F * ||r_j||_2 / (1-tau)
    // of lambda_j. 4 covers rounding of the computed norms/products,
    // the Gram margin, and the arithmetic of the interval comparisons.
    const radius_factor = 4 * @sqrt(order) * max_vector_norm;
    const s_values = words[0..n];
    const s_absolute = words[n..][0..n];
    for (values, 0..) |lambda, j| {
        const vector = column(vectors, j);
        const vector_squared = if (!packed_trial) boundedSquaredNorm(vector) orelse return false else packed_norms[j].re;
        if (vector_squared == 0) return false;
        var residual_squared: f64 = 0;
        var row: usize = 0;
        if (trial and proof_lanes > 1 and n >= (if (packed_trial) 8 else 16)) {
            while (row + proof_lanes <= n) : (row += proof_lanes) {
                const sh, const ss = if (packed_trial)
                    proofPair(args.h, args.s, vector, row)
                else
                    .{ proofBatch(args.h, vector, row), proofBatch(args.s, vector, row) };
                inline for (0..proof_lanes) |lane| {
                    const h: DotEstimate = .{
                        .value = .{ .re = sh.value[2 * lane], .im = sh.value[2 * lane + 1] },
                        .absolute_sum = .{ .re = sh.absolute[2 * lane], .im = sh.absolute[2 * lane + 1] },
                    };
                    const s: DotEstimate = .{
                        .value = .{ .re = ss.value[2 * lane], .im = ss.value[2 * lane + 1] },
                        .absolute_sum = .{ .re = ss.absolute[2 * lane], .im = ss.absolute[2 * lane + 1] },
                    };
                    s_values[row + lane] = s.value;
                    s_absolute[row + lane] = s.absolute_sum;
                    residual_squared += residualEnvelope(h, s, lambda, residual_error, small_matrix);
                }
            }
        }
        for (s_values[row..], s_absolute[row..], row..) |*sv, *absolute, i| {
            const s = ordinaryAdjointDot(column(args.s, i), vector);
            const h = ordinaryAdjointDot(column(args.h, i), vector);
            sv.* = s.value;
            absolute.* = s.absolute_sum;
            residual_squared += residualEnvelope(h, s, lambda, residual_error, small_matrix);
        }
        // The largest column norms also lower-bound the Frobenius norms.
        // The per-column bounds imply the whole-pencil bound by Minkowski.
        const scale = (h_lower + @abs(lambda) * s_lower) * @sqrt(vector_squared);
        const residual_norm = @sqrt(residual_squared);
        if (!(residual_norm <= residual_factor * scale)) return false;
        if (trial) {
            const radius = radius_factor * residual_norm;
            if (!(@abs(lambda) > radius)) return false;
            if (j != 0 and !(lambda - values[j - 1] > radius + previous_radius)) return false;
            previous_radius = radius;
        }

        // A bit-Hermitian metric makes the exact Gram Hermitian. A
        // one-sided bound on a component applies to its conjugate too.
        var start: usize = if (trial) j else 0;
        if (packed_trial) {
            while (start + proof_lanes <= n) : (start += proof_lanes) {
                const batch = proofGram(packed_vectors, n, s_values, s_absolute, start, start == j);
                inline for (0..proof_lanes) |lane| {
                    const real = @abs(batch.value[2 * lane]) + gram_error * batch.absolute[2 * lane] + absolute_allowance;
                    const imag = @abs(batch.value[2 * lane + 1]) + gram_error * batch.absolute[2 * lane + 1] + absolute_allowance;
                    if (comptime !aggregate_gram) {
                        if (!(real <= gram_limit and imag <= gram_limit)) return false;
                    } else {
                        const squared = envelopeSquare(real) + envelopeSquare(imag);
                        gram_squared += if (start + lane != j) 2 * squared else squared;
                        if (!(gram_squared <= gram_squared_limit)) return false;
                    }
                }
            }
        }
        for (start..n) |i| {
            const target: f64 = if (i == j) 1 else 0;
            var defect: C128 = .{ .re = -target, .im = 0 };
            var absolute: C128 = .{ .re = target, .im = 0 };
            for (column(vectors, i), s_values, s_absolute) |a, b, bound| {
                defect.re += a.re * b.re + a.im * b.im;
                defect.im += a.re * b.im - a.im * b.re;
                const real = @abs(a.re);
                const imag = @abs(a.im);
                absolute.re += real * bound.re + imag * bound.im;
                absolute.im += real * bound.im + imag * bound.re;
            }
            if (comptime !aggregate_gram) {
                // Bounding every component also bounds the Frobenius defect.
                if (!(@abs(defect.re) + gram_error * absolute.re + absolute_allowance <= gram_limit and
                    @abs(defect.im) + gram_error * absolute.im + absolute_allowance <= gram_limit)) return false;
            } else {
                // Accumulate the same component bounds as a Frobenius norm.
                // The half-tolerance margin covers rounding of the sum.
                const real = @abs(defect.re) + gram_error * absolute.re + absolute_allowance;
                const imag = @abs(defect.im) + gram_error * absolute.im + absolute_allowance;
                const squared = envelopeSquare(real) + envelopeSquare(imag);
                gram_squared += if (trial and i != j) 2 * squared else squared;
                if (!(gram_squared <= gram_squared_limit)) return false;
            }
        }
    }
    return true;
}

inline fn certifyWithOrder(args: Arguments, values: []const f64, vectors: dense.ConstMatrix(C128), scratch: []Wide) bool {
    return if (values.len <= componentwise_certificate_max_order)
        certifyBounded(args, values, vectors, scratch, .validate_wide, false, {})
    else
        certifyBounded(args, values, vectors, scratch, .validate_wide, true, {});
}

fn withNearestControls(comptime T: type, comptime call: anytype, call_args: anytype) T {
    return switch (@import("builtin").target.cpu.arch) {
        .x86_64 => controls: {
            var mxcsr: u32 = undefined;
            asm volatile ("stmxcsr %[control]"
                : [control] "=m" (mxcsr),
                :
                : .{ .memory = true });
            if (mxcsr & 0xffc0 != 0x1f80) break :controls if (T == bool) false else null;
            defer {
                // The native x86 assembler takes a memory value. LLVM
                // needs the address and an explicit dereference.
                if (@import("builtin").zig_backend == .stage2_x86_64) {
                    asm volatile ("ldmxcsr %[control]"
                        :
                        : [control] "m" (mxcsr),
                        : .{ .memory = true });
                } else {
                    asm volatile ("ldmxcsr (%[control])"
                        :
                        : [control] "r" (&mxcsr),
                        : .{ .memory = true });
                }
            }
            break :controls @call(.auto, call, call_args);
        },
        .aarch64, .aarch64_be => controls: {
            const fpcr = asm volatile ("mrs %[control], fpcr"
                : [control] "=r" (-> u64),
            );
            if (fpcr != 0) break :controls if (T == bool) false else null;
            const fpsr = asm volatile ("mrs %[status], fpsr"
                : [status] "=r" (-> u64),
                :
                : .{ .memory = true });
            defer asm volatile ("msr fpsr, %[status]"
                :
                : [status] "r" (fpsr),
                : .{ .memory = true });
            break :controls @call(.auto, call, call_args);
        },
        else => if (T == bool) false else null,
    };
}

fn accuracyCertified(args: Arguments, values: []const f64, vectors: dense.ConstMatrix(C128), scratch: []Wide) bool {
    if (values.len > certificate_max_order) return false;
    return withNearestControls(bool, certifyWithOrder, .{ args, values, vectors, scratch });
}

// The magnitude of one entry component lower-bounds the largest
// column norm. For matrices with small components this lower bound
// is exact, requiring neither small squares nor a rounded reduction.
// Keep the same dominant-magnitude range as the original trial.
fn smallMatrixScale(matrix: dense.ConstMatrix(C128)) ?f64 {
    var largest: u64 = 0;
    for (0..matrix.column_count) |j| {
        for (column(matrix, j)) |z| {
            const real = @as(u64, @bitCast(z.re)) & (std.math.maxInt(u64) >> 1);
            const imag = @as(u64, @bitCast(z.im)) & (std.math.maxInt(u64) >> 1);
            largest = @max(largest, real, imag);
        }
    }
    const lower: u64 = @bitCast(@as(f64, 0x1p-128));
    const upper: u64 = @bitCast(@as(f64, 0x1p128));
    if (largest < lower or largest > upper) return null;
    return @bitCast(largest);
}

fn certifyNativeTrial(
    args: Arguments,
    values: []const f64,
    vectors: dense.ConstMatrix(C128),
    scratch: []Wide,
    norms: ProofInputNorms,
    comptime mode: ProofMode,
) bool {
    // The trial no longer needs its private matrices. The certificate
    // fits within that storage, including the transposed basis on x86.
    return if (values.len > componentwise_certificate_max_order)
        certifyBounded(args, values, vectors, scratch, mode, true, norms)
    else
        certifyBounded(args, values, vectors, scratch, mode, false, norms);
}

fn boundedNativeTrial(args: Arguments, values: []f64, vectors: dense.Matrix(C128), scratch: []Wide) ?usize {
    const h_norm = boundedLargestColumn(args.h);
    const s_norm = boundedLargestColumn(args.s);
    const small_matrix = h_norm == null or s_norm == null;
    const norms: ProofInputNorms = .{
        .h = h_norm orelse smallMatrixScale(args.h) orelse return null,
        .s = s_norm orelse smallMatrixScale(args.s) orelse return null,
    };
    const words = std.mem.bytesAsSlice(hermitian.NativeTrialComplex, std.mem.sliceAsBytes(scratch));
    const iterations = hermitian.solveGeneralizedNativeTrial(args.h, args.s, values, vectors, words) orelse return null;
    // Exact ties and zeros cannot pass the interval guard.
    for (values, 0..) |lambda, j| {
        if (lambda == 0 or (j > 0 and lambda == values[j - 1])) return null;
    }
    const accepted = if (small_matrix)
        certifyNativeTrial(args, values, vectors.asConst(), scratch, norms, .small_components)
    else
        certifyNativeTrial(args, values, vectors.asConst(), scratch, norms, .native_trial);
    if (!accepted) return null;
    return iterations;
}

/// The largest column norm lower-bounds the operator spectral norm.
/// The Frobenius metric defect upper-bounds the spectral defect of C^H S C - I.
fn accuracyMet(args: Arguments, values: []const f64, vectors: dense.ConstMatrix(C128), s_times_vector: []Wide) bool {
    const h_norm = normBounds(args.h);
    const s_norm = normBounds(args.s);
    var residual_squared: f128 = 0;
    var vectors_squared: f128 = 0;
    var weighted_vectors_squared: f128 = 0;
    var orthogonality_squared: f128 = 0;
    for (values, 0..) |value, j| {
        const lambda: f128 = value;
        const vector = column(vectors, j);
        const vector_squared = vectorNormSquared(vector);
        if (vector_squared == 0) return false;

        var column_residual_squared: f128 = 0;
        for (s_times_vector, 0..) |*sc, i| {
            // A row of a Hermitian operator is the adjoint of its column.
            sc.* = adjointDot(column(args.s, i), vector);
            const hc = adjointDot(column(args.h, i), vector);
            column_residual_squared += absSquared(.{ .re = hc.re - lambda * sc.re, .im = hc.im - lambda * sc.im });
        }
        const column_scale = (h_norm.largest_column + @abs(lambda) * s_norm.largest_column) * @sqrt(vector_squared);
        if (!(@sqrt(column_residual_squared) <= residual_tolerance * column_scale)) return false;
        residual_squared += column_residual_squared;
        vectors_squared += vector_squared;
        weighted_vectors_squared += lambda * lambda * vector_squared;

        for (0..values.len) |i| {
            var defect: Wide = .{ .re = if (i == j) -1 else 0, .im = 0 };
            for (column(vectors, i), s_times_vector) |coefficient, sc| addAdjointProduct(&defect, cx.widen(C128, coefficient), sc);
            orthogonality_squared += absSquared(defect);
        }
    }
    const residual_scale = h_norm.frobenius * @sqrt(vectors_squared) + s_norm.frobenius * @sqrt(weighted_vectors_squared);
    return @sqrt(residual_squared) <= residual_tolerance * residual_scale and
        @sqrt(orthogonality_squared) <= orthogonality_tolerance;
}

/// Borrow one provider scratch lease for the original solver's work and both
/// staged outputs. Numerical rejection preserves caller outputs and padding.
pub fn solveAdmitted(operation: *const execution.Operation, args: Arguments, report: *execution.CallReport) Error!Result {
    return solveAdmittedImpl(.jacobi, false, operation, args, null, report, {});
}

pub fn solveAdmittedQl(operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport) Error!QlResult {
    return solveAdmittedImpl(.ql, false, operation, args, max_iterations, report, {});
}

pub const CertifiedQlResult = struct {
    result: QlResult,
    path: enum { certified_binary64, binary128 },
};

pub fn solveAdmittedQlCertified(operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport) Error!CertifiedQlResult {
    var used_native = false;
    const result = try solveAdmittedImpl(.ql, true, operation, args, max_iterations, report, &used_native);
    return .{ .result = result, .path = if (used_native) .certified_binary64 else .binary128 };
}

pub const workspace_alignment = @alignOf(Wide);

const WorkspaceLayout = struct {
    work_count: usize,
    vector_bytes: usize,
    value_bytes: usize,
    lease_count: usize,

    fn init(n: usize) error{ExtentOverflow}!WorkspaceLayout {
        const work_count = hermitian.workspaceLength(C128, n) catch return error.ExtentOverflow;
        const square = std.math.mul(usize, n, n) catch return error.ExtentOverflow;
        const vector_bytes = storage.byteLength(square, @sizeOf(C128)) catch return error.ExtentOverflow;
        const value_bytes = storage.byteLength(n, @sizeOf(f64)) catch return error.ExtentOverflow;
        const staged_bytes = std.math.add(usize, vector_bytes, value_bytes) catch return error.ExtentOverflow;
        const staged_count = std.math.divCeil(usize, staged_bytes, @sizeOf(Wide)) catch return error.ExtentOverflow;
        const lease_count = std.math.add(usize, work_count, staged_count) catch return error.ExtentOverflow;
        const lease_bytes = storage.byteLength(lease_count, @sizeOf(Wide)) catch return error.ExtentOverflow;
        if (lease_bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
        return .{ .work_count = work_count, .vector_bytes = vector_bytes, .value_bytes = value_bytes, .lease_count = lease_count };
    }
};

pub fn workspaceBytes(n: usize) error{ ExtentOverflow, InvalidLength }!usize {
    if (n == 0) return error.InvalidLength;
    return (try WorkspaceLayout.init(n)).lease_count * @sizeOf(Wide);
}

fn solveAdmittedImpl(comptime algorithm: Algorithm, comptime try_native: bool, operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport, used_native: if (try_native) *bool else void) Error!ResultFor(algorithm) {
    _ = operation.borrowedContext();
    report.* = .{};
    const n = args.h.row_count;
    if (n == 0) return error.InvalidLength;
    if (args.h.column_count != n or args.s.row_count != n or args.s.column_count != n or
        args.coefficients.row_count != n or args.coefficients.column_count != n) return error.DimensionMismatch;

    for ([_]dense.ConstMatrix(C128){ args.h, args.s, args.coefficients.asConst() }) |matrix| {
        _ = matrix.check() catch |err| switch (err) {
            error.SizeOverflow => return error.ExtentOverflow,
            else => |geometry_error| return geometry_error,
        };
    }
    if (args.eigenvalues.len < n) return error.BufferTooSmall;
    const h = try backing(args.h.values);
    const s = try backing(args.s.values);
    const values = try backing(args.eigenvalues);
    const coefficients = try backing(args.coefficients.values);
    if (storage.overlaps(values, h) or storage.overlaps(values, s) or storage.overlaps(values, coefficients) or
        storage.overlaps(coefficients, h) or storage.overlaps(coefficients, s)) return error.AliasingNotAllowed;

    const layout = try WorkspaceLayout.init(n);

    try checkHermitian(args.h);
    try checkHermitian(args.s);

    var lease = try execution.acquireOperationScratch(operation, Wide, layout.lease_count, report);
    defer lease.release(report);
    const leased = try backing(lease.values);
    for ([_]storage.ByteRange{ h, s, values, coefficients }) |range| {
        if (storage.overlaps(leased, range)) return error.InvalidProvider;
    }
    for (args.excluded_scratch) |range| {
        if (storage.overlaps(leased, range)) return error.InvalidProvider;
    }

    const work = lease.values[0..layout.work_count];
    const staged = std.mem.sliceAsBytes(lease.values[layout.work_count..]);
    const candidate_vectors = std.mem.bytesAsSlice(C128, staged[0..layout.vector_bytes]);
    // Complex staging occupies an integral number of 16-byte elements.
    const candidate_values: []f64 = @alignCast(std.mem.bytesAsSlice(f64, staged[layout.vector_bytes..][0..layout.value_bytes]));
    const vectors: dense.Matrix(C128) = .{
        .values = candidate_vectors,
        .row_count = n,
        .column_count = n,
        .leading_dimension = n,
    };
    var diagnostics: hermitian.WideQlDiagnostics = .{};
    const native_iterations: ?usize = if (try_native and max_iterations == null and n <= certificate_max_order)
        withNearestControls(?usize, boundedNativeTrial, .{ args, candidate_values, vectors, work })
    else
        null;
    const attempt: hermitian.Result = if (native_iterations) |iterations| blk: {
        diagnostics.iterations = iterations;
        break :blk .{ .status = .converged };
    } else switch (algorithm) {
        .jacobi => try hermitian.solveGeneralized(C128, args.h, args.s, .ax_lambda_bx, .lower, candidate_values, vectors, work, args.options),
        .ql => try hermitian.solveGeneralizedWideQl(args.h, args.s, .ax_lambda_bx, .lower, candidate_values, vectors, work, max_iterations, &diagnostics),
    };
    var result: ResultFor(algorithm) = .{
        .status = switch (attempt.status) {
            .converged => .converged,
            .not_positive_definite => .not_positive_definite,
            .iteration_limit => .iteration_limit,
            .range_limit => .nonfinite_arithmetic,
        },
        .failing_pivot = attempt.failing_pivot,
    };
    switch (algorithm) {
        .jacobi => result.sweeps = attempt.sweeps,
        .ql => result.iterations = diagnostics.iterations,
    }
    if (result.status != .converged) return result;

    // The Core work is dead after the solve. Reuse its first column for S*C.
    if (native_iterations == null and !accuracyCertified(args, candidate_values, vectors.asConst(), work[0..n]) and
        !accuracyMet(args, candidate_values, vectors.asConst(), work[0..n]))
    {
        result.status = .accuracy_not_met;
        return result;
    }

    @memcpy(args.eigenvalues[0..n], candidate_values);
    for (0..n) |j| {
        @memcpy(args.coefficients.values[j * args.coefficients.leading_dimension ..][0..n], column(vectors.asConst(), j));
    }
    if (comptime try_native) used_native.* = native_iterations != null;
    report.output = .complete;
    return result;
}
