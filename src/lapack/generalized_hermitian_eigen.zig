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

fn envelopeSquare(bound: f64) f64 {
    if (bound == 0) return 0;
    const floored = @max(bound, 0x1p-480);
    return floored * floored;
}

/// A one-sided certificate for the same wide check. An insufficient bound
/// leaves the decision to accuracyMet.
noinline fn certifyBounded(args: Arguments, values: []const f64, vectors: dense.ConstMatrix(C128), scratch: []Wide, comptime aggregate_gram: bool) bool {
    @setFloatMode(.strict);
    const n = values.len;
    const h_lower = boundedLargestColumn(args.h) orelse return false;
    const s_lower = boundedLargestColumn(args.s) orelse return false;
    _ = boundedLargestColumn(vectors) orelse return false;
    for (values) |lambda| if (!bounded(lambda)) return false;

    // Each dot has at most n+2 roundings along a term's path. The residual
    // adds a multiplication and subtraction; the Gram defect nests two
    // dots. The margins cover rounding of both the estimate and the
    // nonnegative absolute-product sums, and roundoff in the wide check.
    const order: f64 = @floatFromInt(n);
    const roundoff: f64 = 0x1p-53;
    const residual_error = 4 * (order + 5) * roundoff;
    const gram_error = 4 * (2 * order + 8) * roundoff;
    const residual_factor: f64 = @floatCast(0.5 * residual_tolerance);
    const gram_limit = @as(f64, @floatCast(0.25 * orthogonality_tolerance)) / order;
    const gram_norm_limit: f64 = @floatCast(0.5 * orthogonality_tolerance);
    const gram_squared_limit = gram_norm_limit * gram_norm_limit;
    var gram_squared: f64 = 0;
    const words = std.mem.bytesAsSlice(C128, std.mem.sliceAsBytes(scratch));
    const s_values = words[0..n];
    const s_absolute = words[n..][0..n];
    for (values, 0..) |lambda, j| {
        const vector = column(vectors, j);
        const vector_squared = boundedSquaredNorm(vector) orelse return false;
        if (vector_squared == 0) return false;
        var residual_squared: f64 = 0;
        for (s_values, s_absolute, 0..) |*sv, *absolute, i| {
            const s = ordinaryAdjointDot(column(args.s, i), vector);
            const h = ordinaryAdjointDot(column(args.h, i), vector);
            sv.* = s.value;
            absolute.* = s.absolute_sum;
            const weight = @abs(lambda);
            const real = @abs(h.value.re - lambda * sv.re) +
                residual_error * (h.absolute_sum.re + weight * absolute.re);
            const imag = @abs(h.value.im - lambda * sv.im) +
                residual_error * (h.absolute_sum.im + weight * absolute.im);
            residual_squared += envelopeSquare(real) + envelopeSquare(imag);
        }
        // The largest column norms also lower-bound the Frobenius norms.
        // The per-column bounds imply the whole-pencil bound by Minkowski.
        const scale = (h_lower + @abs(lambda) * s_lower) * @sqrt(vector_squared);
        if (!(@sqrt(residual_squared) <= residual_factor * scale)) return false;

        for (0..n) |i| {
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
                if (!(@abs(defect.re) + gram_error * absolute.re <= gram_limit and
                    @abs(defect.im) + gram_error * absolute.im <= gram_limit)) return false;
            } else {
                // Accumulate the same component bounds as a Frobenius norm.
                // The half-tolerance margin covers rounding of the sum.
                const real = @abs(defect.re) + gram_error * absolute.re;
                const imag = @abs(defect.im) + gram_error * absolute.im;
                gram_squared += envelopeSquare(real) + envelopeSquare(imag);
                if (!(gram_squared <= gram_squared_limit)) return false;
            }
        }
    }
    return true;
}

inline fn certifyWithOrder(args: Arguments, values: []const f64, vectors: dense.ConstMatrix(C128), scratch: []Wide) bool {
    return if (values.len <= componentwise_certificate_max_order)
        certifyBounded(args, values, vectors, scratch, false)
    else
        certifyBounded(args, values, vectors, scratch, true);
}

fn accuracyCertified(args: Arguments, values: []const f64, vectors: dense.ConstMatrix(C128), scratch: []Wide) bool {
    if (values.len > certificate_max_order) return false;
    return switch (@import("builtin").target.cpu.arch) {
        .x86_64 => controls: {
            var mxcsr: u32 = undefined;
            asm volatile ("stmxcsr %[control]"
                : [control] "=m" (mxcsr),
                :
                : .{ .memory = true });
            if (mxcsr & 0xffc0 != 0x1f80) break :controls false;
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
            break :controls certifyWithOrder(args, values, vectors, scratch);
        },
        .aarch64, .aarch64_be => controls: {
            const fpcr = asm volatile ("mrs %[control], fpcr"
                : [control] "=r" (-> u64),
            );
            if (fpcr != 0) break :controls false;
            const fpsr = asm volatile ("mrs %[status], fpsr"
                : [status] "=r" (-> u64),
                :
                : .{ .memory = true });
            defer asm volatile ("msr fpsr, %[status]"
                :
                : [status] "r" (fpsr),
                : .{ .memory = true });
            break :controls certifyWithOrder(args, values, vectors, scratch);
        },
        else => false,
    };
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
    return solveAdmittedImpl(.jacobi, operation, args, null, report);
}

pub fn solveAdmittedQl(operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport) Error!QlResult {
    return solveAdmittedImpl(.ql, operation, args, max_iterations, report);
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

fn solveAdmittedImpl(comptime algorithm: Algorithm, operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport) Error!ResultFor(algorithm) {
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
    const attempt = switch (algorithm) {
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
    if (!accuracyCertified(args, candidate_values, vectors.asConst(), work[0..n]) and
        !accuracyMet(args, candidate_values, vectors.asConst(), work[0..n]))
    {
        result.status = .accuracy_not_met;
        return result;
    }

    @memcpy(args.eigenvalues[0..n], candidate_values);
    for (0..n) |j| {
        @memcpy(args.coefficients.values[j * args.coefficients.leading_dimension ..][0..n], column(vectors.asConst(), j));
    }
    report.output = .complete;
    return result;
}
