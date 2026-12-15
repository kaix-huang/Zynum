// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Checked dense factorizations of real and complex 32- or 64-bit components.
//! The caller keeps the context, call report, and operand slices live for the
//! duration of the call. The context and report must be disjoint from each
//! other and from each entire operand slice. These operations use no provider
//! scratch or submissions. The report stays unchanged if control storage
//! overlaps or its extent overflows, and is reset before admission otherwise.
//! A nonzero numerical result reports `.partial_or_invalid`, including when a
//! solve detects a bad diagonal before writing anything.

const std = @import("std");
const execution = @import("zynum-execution");
const views = @import("../blas/api/views.zig");
const dense = @import("../numerics/dense.zig");
const patterns = @import("../patterns/root.zig");
const storage = @import("../numerics/storage.zig");
const validation = @import("validation.zig");
const checked = @import("factorization.zig");
const cholesky_core = @import("core/cholesky.zig");

pub const Triangle = validation.Triangle;
pub const Pivot = views.BlasInt;
pub const Error = validation.Error || error{ ExtentOverflow, ContextClosing, CounterOverflow };

/// Factor P*A=L*U in place with partial row pivoting. The first min(m,n)
/// pivots are zero-based swap destinations, and the implicit L diagonal is 1.
/// Returns 0 on success or the one-based first singular or failing step.
/// A singular pivot can leave complete factors, and arithmetic range failure
/// can leave partial factors. Use only factors with result 0 for a solve.
pub fn luFactorize(context: *execution.Context, comptime T: type, a: views.Matrix(T), pivots: []Pivot, report: *execution.CallReport) Error!usize {
    var operation = try admit(context, report, .{ a.values, pivots });
    defer operation.end();
    return finish(report, try checked.luFactorizeAdmitted(&operation, T, a, pivots));
}

/// Solve A*X=B in place in rhs from successful square LU factors and their
/// pivots. The factor must be a normal view. Returns 0 or a one-based row
/// where a zero diagonal or nonfinite result prevented a complete solution.
pub fn luSolve(context: *execution.Context, comptime T: type, factor: views.ConstMatrix(T), pivots: []const Pivot, rhs: views.Matrix(T), report: *execution.CallReport) Error!usize {
    var operation = try admit(context, report, .{ factor.values, pivots, rhs.values });
    defer operation.end();
    return finish(report, try checked.luSolveAdmitted(&operation, T, factor, pivots, rhs));
}

/// Overwrite the selected triangle with L or U for a symmetric or Hermitian
/// positive-definite matrix. Complex diagonal entries must be exactly real.
/// Returns 0 on success or the one-based step where factorization stopped.
/// A stopped factorization can leave a partial factor in the selected triangle.
pub fn choleskyFactorize(context: *execution.Context, comptime T: type, a: views.Matrix(T), triangle: Triangle, report: *execution.CallReport) Error!usize {
    var operation = try admit(context, report, .{a.values});
    defer operation.end();
    return finish(report, try checked.choleskyFactorizeAdmitted(&operation, T, a, triangle));
}

/// Solve A*X=B in place in rhs using the selected triangle of a successful
/// Cholesky factor. The factor must be a normal view. Returns 0 or a one-based row.
pub fn choleskySolve(context: *execution.Context, comptime T: type, factor: views.ConstMatrix(T), rhs: views.Matrix(T), triangle: Triangle, report: *execution.CallReport) Error!usize {
    var operation = try admit(context, report, .{ factor.values, rhs.values });
    defer operation.end();
    return finish(report, try checked.choleskySolveAdmitted(&operation, T, factor, rhs, triangle));
}

/// Borrow the successful factor of a real positive-definite matrix as a
/// reusable inverse action. Applications use two checked triangular solves.
/// Keep the descriptor and its factor storage alive and unchanged while using
/// any operator derived from it. Replacing the factor requires a new operator.
pub fn CholeskyInverse(comptime T: type) type {
    comptime validation.expectReal(T);
    return struct {
        const Self = @This();
        pub const FactorError = validation.Error || error{ ExtentOverflow, InvalidFactor };

        factor: views.ConstMatrix(T),
        triangle: Triangle,

        /// The chosen triangle must be finite with a strictly positive
        /// diagonal. The unused triangle and padding are ignored numerically.
        pub fn init(factor: views.ConstMatrix(T), triangle: Triangle) FactorError!Self {
            const inverse: Self = .{ .factor = factor, .triangle = triangle };
            _ = try inverse.validatedFactor(true);
            return inverse;
        }

        /// Construct a vector action borrowing this descriptor and the whole
        /// factor slice. Patterns protect both from output, workspace and
        /// context storage, including when this action is nested. The action
        /// has no private workspace and uses the enclosing pattern's admission.
        pub fn asOperator(self: *const Self) FactorError!patterns.Operator(T) {
            const factor = try self.validatedFactor(true);
            return patterns.Operator(T).fromCallbackWithStorage(
                Self,
                self,
                factor.row_count,
                0,
                std.mem.sliceAsBytes(factor.values),
                apply,
            );
        }

        fn validatedFactor(self: Self, comptime inspect_triangle: bool) FactorError!dense.ConstMatrix(T) {
            _ = try validation.normalFactor(T, self.factor);
            const backing = try range(@intFromPtr(self.factor.values.ptr), self.factor.values.len, @sizeOf(T));
            if (backing.end - backing.start > std.math.maxInt(isize)) return error.ExtentOverflow;
            const n: usize = @intCast(self.factor.row_count);
            const ld: usize = @intCast(self.factor.leading_dimension);
            if (inspect_triangle) try validation.finiteTriangle(T, self.factor, self.triangle);
            for (0..n) |i| {
                const diagonal = self.factor.values[i + i * ld];
                if (!std.math.isFinite(diagonal)) return error.NonFiniteInput;
                if (!(diagonal > 0)) return error.InvalidFactor;
            }
            return .{
                .values = self.factor.values,
                .row_count = n,
                .column_count = n,
                .leading_dimension = ld,
            };
        }

        fn apply(self: *const Self, input: []const T, output: []T, _: []T) (FactorError || error{NonFiniteResult})!void {
            const factor = try self.validatedFactor(false);
            const n = factor.row_count;
            if (input.len != n or output.len != n) return error.DimensionMismatch;
            // The pattern supplies nonoverlapping vectors and owns the final
            // output transaction, so the callback can solve in its result.
            @memcpy(output, input);
            const rhs: dense.Matrix(T) = .{ .values = output, .row_count = n, .column_count = 1, .leading_dimension = n };
            const info = switch (self.triangle) {
                .lower => cholesky_core.solve(T, factor, rhs, .lower),
                .upper => cholesky_core.solve(T, factor, rhs, .upper),
            };
            if (info != 0) return error.NonFiniteResult;
        }
    };
}

fn range(address: usize, count: usize, element_size: usize) error{ExtentOverflow}!storage.ByteRange {
    const bytes = storage.byteLength(count, element_size) catch return error.ExtentOverflow;
    return storage.byteRange(address, bytes) catch error.ExtentOverflow;
}

fn admit(context: *execution.Context, report: *execution.CallReport, operands: anytype) Error!execution.Operation {
    const context_range = try range(@intFromPtr(context), 1, @sizeOf(execution.Context));
    const report_range = try range(@intFromPtr(report), 1, @sizeOf(execution.CallReport));
    if (storage.overlaps(context_range, report_range)) return error.AliasingNotAllowed;
    inline for (operands) |values| {
        const Scalar = @typeInfo(@TypeOf(values)).pointer.child;
        const backing = try range(@intFromPtr(values.ptr), values.len, @sizeOf(Scalar));
        if (storage.overlaps(report_range, backing) or storage.overlaps(context_range, backing)) {
            return error.AliasingNotAllowed;
        }
    }
    report.* = .{};
    return context.begin() catch |err| switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
}

fn finish(report: *execution.CallReport, info: usize) usize {
    report.output = if (info == 0) .complete else .partial_or_invalid;
    return info;
}
