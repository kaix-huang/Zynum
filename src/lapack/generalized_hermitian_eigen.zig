// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Native full-spectrum complex Hermitian-definite solve and acceptance checks.
const std = @import("std");
const execution = @import("zynum-execution");
const dense = @import("../numerics/dense.zig");
const storage = @import("../numerics/storage.zig");
const cx = @import("../numerics/complex.zig");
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

fn checkHermitian(matrix: dense.ConstMatrix(C128)) Error!void {
    for (0..matrix.column_count) |j| {
        const entries = column(matrix, j);
        for (entries) |value| if (!cx.finite(C128, value)) return error.NonFiniteInput;
        if (entries[j].im != 0) return error.NonHermitianInput;
        for (j + 1..matrix.row_count) |i| {
            const upper = column(matrix, i)[j];
            if (entries[i].re != upper.re or entries[i].im != -upper.im) return error.NonHermitianInput;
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
    for (first, second) |a, b| addAdjointProduct(&result, cx.widen(C128, a), cx.widen(C128, b));
    return result;
}

/// The largest column norm lower-bounds the operator spectral norm.
/// The Frobenius metric defect upper-bounds the spectral defect of C^H S C - I.
fn accuracyMet(args: Arguments, values: []const f64, vectors: dense.ConstMatrix(C128), s_times_vector: []Wide) bool {
    const residual_tolerance: f128 = 1e-12;
    const orthogonality_tolerance: f128 = 1e-10;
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

    const work_count = hermitian.workspaceLength(C128, n) catch return error.ExtentOverflow;
    const square = std.math.mul(usize, n, n) catch return error.ExtentOverflow;
    const vector_bytes = storage.byteLength(square, @sizeOf(C128)) catch return error.ExtentOverflow;
    const value_bytes = storage.byteLength(n, @sizeOf(f64)) catch return error.ExtentOverflow;
    const staged_bytes = std.math.add(usize, vector_bytes, value_bytes) catch return error.ExtentOverflow;
    const staged_count = std.math.divCeil(usize, staged_bytes, @sizeOf(Wide)) catch return error.ExtentOverflow;
    const lease_count = std.math.add(usize, work_count, staged_count) catch return error.ExtentOverflow;
    const lease_bytes = storage.byteLength(lease_count, @sizeOf(Wide)) catch return error.ExtentOverflow;
    if (lease_bytes > std.math.maxInt(isize)) return error.ExtentOverflow;

    try checkHermitian(args.h);
    try checkHermitian(args.s);

    var lease = try execution.acquireOperationScratch(operation, Wide, lease_count, report);
    defer lease.release(report);
    const leased = try backing(lease.values);
    for ([_]storage.ByteRange{ h, s, values, coefficients }) |range| {
        if (storage.overlaps(leased, range)) return error.InvalidProvider;
    }
    for (args.excluded_scratch) |range| {
        if (storage.overlaps(leased, range)) return error.InvalidProvider;
    }

    const work = lease.values[0..work_count];
    const staged = std.mem.sliceAsBytes(lease.values[work_count..]);
    const candidate_vectors = std.mem.bytesAsSlice(C128, staged[0..vector_bytes]);
    // Complex staging occupies an integral number of 16-byte elements.
    const candidate_values: []f64 = @alignCast(std.mem.bytesAsSlice(f64, staged[vector_bytes..][0..value_bytes]));
    const vectors: dense.Matrix(C128) = .{
        .values = candidate_vectors,
        .row_count = n,
        .column_count = n,
        .leading_dimension = n,
    };
    const attempt = try hermitian.solveGeneralized(C128, args.h, args.s, .ax_lambda_bx, .lower, candidate_values, vectors, work, args.options);
    switch (attempt.status) {
        .converged => {},
        .iteration_limit => return .{ .status = .iteration_limit, .sweeps = attempt.sweeps },
        .not_positive_definite => return .{ .status = .not_positive_definite, .failing_pivot = attempt.failing_pivot },
        .range_limit => return .{ .status = .nonfinite_arithmetic, .sweeps = attempt.sweeps },
    }
    // The Core work is dead after the solve. Reuse its first column for S*C.
    if (!accuracyMet(args, candidate_values, vectors.asConst(), work[0..n]))
        return .{ .status = .accuracy_not_met, .sweeps = attempt.sweeps };

    @memcpy(args.eigenvalues[0..n], candidate_values);
    for (0..n) |j| {
        @memcpy(args.coefficients.values[j * args.coefficients.leading_dimension ..][0..n], column(vectors.asConst(), j));
    }
    report.output = .complete;
    return .{ .status = .converged, .sweeps = attempt.sweeps };
}
