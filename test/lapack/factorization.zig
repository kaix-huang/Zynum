// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const testing = std.testing;
const zynum = @import("zynum");
const dense = zynum.dense;
const factorization = dense.factorization;

fn scalar(comptime T: type, re: comptime_float, im: comptime_float) T {
    return switch (T) {
        f32, f64 => re,
        else => .{ .re = re, .im = im },
    };
}

fn expectClose(comptime T: type, expected: T, actual: T) !void {
    switch (T) {
        f32, f64 => try std.testing.expectApproxEqAbs(expected, actual, 32 * std.math.floatEps(T)),
        else => {
            const R = @FieldType(T, "re");
            try expectClose(R, expected.re, actual.re);
            try expectClose(R, expected.im, actual.im);
        },
    }
}

fn checkLu(comptime T: type, context: *zynum.execution.Context, report: *zynum.execution.CallReport) !void {
    const complex = T != f32 and T != f64;
    const padding = scalar(T, 41, -29);
    var storage = [_]T{ scalar(T, 1, 1), scalar(T, 3, 0), padding, scalar(T, 1, 0), scalar(T, 2, -1), padding };
    const a = try dense.matrix(T, &storage, .{ .row_count = 2, .column_count = 2, .leading_dimension = 3 });
    var pivots = [_]factorization.Pivot{ -1, -1, -7 };
    try std.testing.expectEqual(0, try factorization.luFactorize(context, T, a, &pivots, report));
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqualSlices(factorization.Pivot, &.{ 1, 1, -7 }, &pivots);
    try std.testing.expectEqual(padding, storage[2]);
    try std.testing.expectEqual(padding, storage[5]);

    var values = if (complex)
        [_]T{ scalar(T, 0, 5), scalar(T, 6, 8), padding, scalar(T, 5, 1), scalar(T, 10, -4), padding }
    else
        [_]T{ 1, 4, padding, 4, 9, padding };
    const rhs = try dense.matrix(T, &values, .{ .row_count = 2, .column_count = 2, .leading_dimension = 3 });
    const factors = storage;
    try std.testing.expectEqual(0, try factorization.luSolve(context, T, a.asConst(), &pivots, rhs, report));
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqualSlices(T, &factors, &storage);
    try std.testing.expectEqualSlices(factorization.Pivot, &.{ 1, 1, -7 }, &pivots);
    try expectClose(T, scalar(T, 2, 1), values[0]);
    try expectClose(T, scalar(T, -1, 2), values[1]);
    try expectClose(T, scalar(T, 1, -1), values[3]);
    try expectClose(T, scalar(T, 3, 1), values[4]);
    try std.testing.expectEqual(padding, values[2]);
    try std.testing.expectEqual(padding, values[5]);
}

fn checkCholesky(comptime T: type, context: *zynum.execution.Context, report: *zynum.execution.CallReport, triangle: factorization.Triangle) !void {
    const complex = T != f32 and T != f64;
    const R = if (complex) @FieldType(T, "re") else T;
    const poison: T = if (complex) .{ .re = std.math.nan(R), .im = -1 } else std.math.nan(R);
    const padding = scalar(T, -43, 31);
    const offdiag_index: usize = if (triangle == .lower) 1 else 3;
    const ignored_index: usize = if (triangle == .lower) 3 else 1;
    var storage = [_]T{ scalar(T, 4, 0), poison, padding, poison, scalar(T, if (complex) 14 else 10, 0), padding };
    storage[offdiag_index] = if (triangle == .lower) scalar(T, 2, 4) else scalar(T, 2, -4);
    const a = try dense.matrix(T, &storage, .{ .row_count = 2, .column_count = 2, .leading_dimension = 3 });
    try std.testing.expectEqual(0, try factorization.choleskyFactorize(context, T, a, triangle, report));
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqual(scalar(T, 2, 0), storage[0]);
    try std.testing.expectEqual(if (triangle == .lower) scalar(T, 1, 2) else scalar(T, 1, -2), storage[offdiag_index]);
    try std.testing.expectEqual(scalar(T, 3, 0), storage[4]);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&poison), std.mem.asBytes(&storage[ignored_index]));
    try std.testing.expectEqual(padding, storage[2]);
    try std.testing.expectEqual(padding, storage[5]);

    var values = if (complex) [_]T{ scalar(T, 14, 12), scalar(T, -14, 38), padding } else [_]T{ 6, -6, padding };
    const rhs = try dense.matrix(T, &values, .{ .row_count = 2, .column_count = 1, .leading_dimension = 3 });
    const factors = storage;
    try std.testing.expectEqual(0, try factorization.choleskySolve(context, T, a.asConst(), rhs, triangle, report));
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&factors), std.mem.asBytes(&storage));
    try expectClose(T, scalar(T, 2, 1), values[0]);
    try expectClose(T, scalar(T, -1, 2), values[1]);
    try std.testing.expectEqual(padding, values[2]);
}

test "explicit LU and Cholesky solve padded real and complex systems without provider scratch" {
    try std.testing.expect(factorization == zynum.explicit.factorization);
    var resources = zynum.execution.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    var report: zynum.execution.CallReport = .{};
    defer {
        _ = context.requestClose();
        std.debug.assert(context.tryProgressClose(&report) == .closed);
    }
    inline for (.{ f32, f64, dense.ComplexF32, dense.ComplexF64 }) |T| {
        try checkLu(T, &context, &report);
        try checkCholesky(T, &context, &report, .lower);
        try checkCholesky(T, &context, &report, .upper);
    }
    try std.testing.expectEqual(.none, report.provider.stage);
    try std.testing.expectEqual(0, context.snapshot().active_operations);
}

fn checkSolveColumns(comptime T: type, context: *zynum.execution.Context, triangle: ?factorization.Triangle, columns: usize, fail_at: ?usize) !void {
    const n = 19;
    const lda = n + 2;
    const ldb = n + 3;
    const fault = 7;
    var a: [n * lda]T = @splat(std.math.nan(T));
    var pivots: [n]factorization.Pivot = undefined;
    for (0..n) |j| {
        pivots[j] = @intCast(if (fail_at == null and j % 3 == 0) n - 1 else j);
        for (0..n) |i| {
            if (triangle) |side| {
                if ((side == .lower and i < j) or (side == .upper and i > j)) continue;
            }
            a[i + j * lda] = if (i == j)
                (if (fail_at != null and i == fault) std.math.floatMin(T) else 2)
            else if (fail_at != null)
                0
            else
                @as(T, @floatFromInt((i + 3 * j) % 7)) / 37;
        }
    }
    const original_a = a;
    const original_pivots = pivots;
    const factor = try dense.constMatrix(T, &a, .{ .row_count = n, .column_count = n, .leading_dimension = lda });
    var values: [17 * ldb + 3]T = @splat(std.math.nan(T));
    for (0..columns) |j| {
        for (0..n) |i| {
            values[j * ldb + i] = if (fail_at != null and i == fault)
                (if (j != fail_at.?) 0 else if (triangle != null) 1 else 8)
            else
                @as(T, @floatFromInt(i + j)) - 5;
        }
    }
    // A single RHS follows the original column schedule. A tiny diagonal
    // forces overflow on the backward solve of exactly one selected column.
    var reference = values;
    var report: zynum.execution.CallReport = .{};
    for (0..columns) |j| {
        const one = try dense.matrix(T, reference[j * ldb ..][0..n], .{ .row_count = n, .column_count = 1 });
        const info = if (triangle) |side|
            try factorization.choleskySolve(context, T, factor, one, side, &report)
        else
            try factorization.luSolve(context, T, factor, &pivots, one, &report);
        if (j == fail_at) {
            try testing.expectEqual(fault + 1, info);
            break;
        }
        try testing.expectEqual(0, info);
    }

    const rhs = try dense.matrix(T, &values, .{ .row_count = n, .column_count = @as(i32, @intCast(columns)), .leading_dimension = ldb });
    const info = if (triangle) |side|
        try factorization.choleskySolve(context, T, factor, rhs, side, &report)
    else
        try factorization.luSolve(context, T, factor, &pivots, rhs, &report);
    try testing.expectEqual(@as(usize, if (fail_at != null) fault + 1 else 0), info);
    if (fail_at == null) try testing.expectEqual(.complete, report.output) else try testing.expectEqual(.partial_or_invalid, report.output);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&reference), std.mem.asBytes(&values));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&original_a), std.mem.asBytes(&a));
    try testing.expectEqualSlices(factorization.Pivot, &original_pivots, &pivots);
}

test "LU and both Cholesky solves preserve column order, padding and the exact failure prefix" {
    var resources = zynum.execution.SerialResources.init(testing.allocator, 0);
    var context = resources.initContext();
    defer closeContext(&context);
    inline for (.{ f32, f64 }) |T| {
        for ([_]?factorization.Triangle{ null, .lower, .upper }) |triangle| {
            for ([_]usize{ 2, 3, 4, 7, 8, 9, 13, 17 }) |columns| try checkSolveColumns(T, &context, triangle, columns, null);
            for ([_]usize{ 0, 4, 8, 10, 12 }) |failure| try checkSolveColumns(T, &context, triangle, 13, failure);
        }
    }
    try testing.expectEqual(0, context.snapshot().active_operations);
}

test "explicit factorizations distinguish failed admission, validation, and numerical results" {
    var resources = zynum.execution.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    var report: zynum.execution.CallReport = .{ .output = .complete };
    defer {
        _ = context.requestClose();
        std.debug.assert(context.tryProgressClose(&report) == .closed);
    }

    var values = [_]f64{ 4, 0, 1, 0 };
    const a = try dense.matrix(f64, &values, .{ .row_count = 2, .column_count = 2 });
    const original = values;
    const aliased_pivots = @as([*]factorization.Pivot, @ptrCast(&report))[0..2];
    try std.testing.expectError(error.AliasingNotAllowed, factorization.luFactorize(&context, f64, a, aliased_pivots, &report));
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqualSlices(f64, &original, &values);

    const aliased_matrix = try dense.matrix(f64, @as([*]f64, @ptrCast(&context))[0..1], .{ .row_count = 1, .column_count = 1 });
    try std.testing.expectError(error.AliasingNotAllowed, factorization.choleskyFactorize(&context, f64, aliased_matrix, .lower, &report));
    try std.testing.expectEqual(.complete, report.output);

    var rhs_values = [_]f64{ 4, 1 };
    const rhs = try dense.matrix(f64, &rhs_values, .{ .row_count = 2, .column_count = 1 });
    try std.testing.expectError(error.InvalidPivot, factorization.luSolve(&context, f64, a.asConst(), &.{ 0, 0 }, rhs, &report));
    try std.testing.expectEqual(.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &.{ 4, 1 }, &rhs_values);
    try std.testing.expectEqual(0, context.snapshot().active_operations);

    var pivots = [_]factorization.Pivot{ -1, -1 };
    try std.testing.expectEqual(2, try factorization.luFactorize(&context, f64, a, &pivots, &report));
    try std.testing.expectEqual(.partial_or_invalid, report.output);
    try std.testing.expectEqual(2, try factorization.luSolve(&context, f64, a.asConst(), &pivots, rhs, &report));
    try std.testing.expectEqual(.partial_or_invalid, report.output);
    try std.testing.expectEqualSlices(f64, &.{ 4, 1 }, &rhs_values);

    values = original;
    try std.testing.expectEqual(2, try factorization.choleskyFactorize(&context, f64, a, .lower, &report));
    try std.testing.expectEqual(.partial_or_invalid, report.output);
    try std.testing.expectEqualSlices(f64, &.{ 2, 0, 1, 0 }, &values);
    try std.testing.expectEqual(0, context.snapshot().active_operations);

    try std.testing.expectEqual(.pending, context.requestClose());
    const partial = values;
    try std.testing.expectError(error.ContextClosing, factorization.choleskyFactorize(&context, f64, a, .lower, &report));
    try std.testing.expectEqual(.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &partial, &values);
}

fn multiplier(comptime T: type, row: usize, col: usize) T {
    if (col > row) return 0;
    if (col == row) return 1;
    return if ((row + col) % 3 == 0) -0.25 else 0.125;
}

fn checkPermutations(comptime T: type, context: *zynum.execution.Context, report: *zynum.execution.CallReport) !void {
    // Construct the exact product of a unit lower trapezoid and an upper
    // triangle. Reverse the input rows to force pivots outside each panel.
    const rows = 37;
    const columns = 35;
    const ld = rows + 3;
    var values: [columns * ld]T = @splat(std.math.nan(T));
    var expected = values;
    for (0..columns) |j| {
        for (0..rows) |i| {
            var a = 4 * multiplier(T, i, j);
            for (0..j) |k| a += 0.5 * multiplier(T, i, k);
            values[rows - 1 - i + j * ld] = a;
            expected[i + j * ld] = if (i == j) 4 else if (i < j) 0.5 else multiplier(T, i, j);
        }
    }
    var pivots: [columns + 1]factorization.Pivot = @splat(-7);
    const a = try dense.matrix(T, &values, .{ .row_count = rows, .column_count = columns, .leading_dimension = ld });
    try std.testing.expectEqual(0, try factorization.luFactorize(context, T, a, &pivots, report));
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&values));
    for (0..columns) |i| try std.testing.expectEqual(@as(factorization.Pivot, @intCast(@max(i, rows - 1 - i))), pivots[i]);
    try std.testing.expectEqual(-7, pivots[columns]);
}

fn checkGrowth(comptime T: type, skip_first: bool, context: *zynum.execution.Context, report: *zynum.execution.CallReport) !void {
    // A Wilkinson matrix at the preflight boundary. The first group is safe.
    // Each usable pivot doubles the last column until update 20 overflows.
    const n = 32;
    const ld = n + 3;
    const first: usize = @intFromBool(skip_first);
    const initial: T = if (T == f32) 0x1p108 else 0x1p1004;
    var values: [ld * n]T = @splat(std.math.nan(T));
    for (0..n - 1) |j| {
        @memset(values[j * ld ..][0..n], 0);
        if (j < first) continue;
        values[j * (ld + 1)] = 1;
        @memset(values[j * ld + j + 1 .. j * ld + n], -1);
    }
    @memset(values[(n - 1) * ld ..][0..n], initial);
    var expected = values;
    var current = initial;
    for (0..n) |i| {
        if (i > first and i < 20 + first) current *= 2;
        expected[(n - 1) * ld + i] = current;
    }
    var pivots: [n]factorization.Pivot = @splat(-7);
    const a = try dense.matrix(T, &values, .{ .row_count = n, .column_count = n, .leading_dimension = ld });
    const info = try factorization.luFactorize(context, T, a, &pivots, report);
    try std.testing.expectEqual(@as(usize, if (skip_first) 1 else 20), info);
    try std.testing.expectEqual(.partial_or_invalid, report.output);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&values));
    for (pivots, 0..) |pivot, i| {
        const written: factorization.Pivot = if (i < 20 + first) @intCast(i) else -7;
        try std.testing.expectEqual(written, pivot);
    }
}

test "blocked LU preserves global pivots, first failure and the exact prefix on late overflow" {
    var resources = zynum.execution.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    var report: zynum.execution.CallReport = .{};
    defer {
        _ = context.requestClose();
        std.debug.assert(context.tryProgressClose(&report) == .closed);
    }
    inline for (.{ f32, f64 }) |T| {
        try checkPermutations(T, &context, &report);
        try checkGrowth(T, false, &context, &report);
        try checkGrowth(T, true, &context, &report);
    }
}

fn closeContext(context: *zynum.execution.Context) void {
    var report: zynum.execution.CallReport = .{};
    _ = context.requestClose();
    if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
}

fn checkAction(comptime T: type, triangle: factorization.Triangle) !void {
    const Inverse = factorization.CholeskyInverse(T);
    const Op = zynum.patterns.Operator(T);
    const nan = std.math.nan(T);
    const tolerance = 32 * std.math.floatEps(T);
    var resources = zynum.execution.SerialResources.init(testing.failing_allocator, 0);
    var context = resources.initContext();
    defer closeContext(&context);
    zynum.execution.Context.testing.configure(&context, 1, null);

    // The selected triangle is [[4,2],[2,10]]. Padding, the unselected
    // triangle, and the extra tail belong to the same borrowed slice.
    var values = [_]T{ 4, nan, nan, nan, 10, nan, 101, 102 };
    values[if (triangle == .lower) 1 else 3] = 2;
    const matrix = try dense.matrix(T, &values, .{ .row_count = 2, .column_count = 2, .leading_dimension = 3 });
    var report: zynum.execution.CallReport = .{};
    try testing.expectEqual(0, try factorization.choleskyFactorize(&context, T, matrix, triangle, &report));
    try testing.expectEqual(.complete, report.output);

    var inverse = try Inverse.init(matrix.asConst(), triangle);
    const op = try inverse.asOperator();
    const squared = Op.power(&op, 2);
    try testing.expectEqual(@as(usize, 2), try op.workspaceElements());
    try testing.expectEqual(@as(usize, 4), try squared.workspaceElements());
    var output = [_]T{ 10, 11 };
    var workspace: [7]T = @splat(99);
    try testing.expectError(error.WorkspaceTooSmall, op.apply(&context, &.{ 6, -6 }, &output, workspace[0..1]));
    try testing.expectError(error.DimensionMismatch, op.apply(&context, &.{6}, &output, &workspace));
    try testing.expectEqualSlices(T, &.{ 10, 11 }, &output);

    try op.apply(&context, &.{ 6, -6 }, &output, &workspace);
    try testing.expectApproxEqAbs(@as(T, 2), output[0], tolerance);
    try testing.expectApproxEqAbs(@as(T, -1), output[1], tolerance);
    try testing.expectEqual(@as(T, 99), workspace[2]);
    try squared.apply(&context, &.{ 12, -48 }, &output, &workspace);
    try testing.expectApproxEqAbs(@as(T, 2), output[0], tolerance);
    try testing.expectApproxEqAbs(@as(T, -1), output[1], tolerance);
    try testing.expectEqual(@as(T, 99), workspace[4]);
    try testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);

    const factor_before = values;
    const metadata_output = @as([*]T, @ptrCast(&inverse))[0..2];
    const metadata_before = inverse.factor;
    try testing.expectError(error.AliasingNotAllowed, squared.apply(&context, &.{ 12, -48 }, metadata_output, &workspace));
    try testing.expectEqual(metadata_before.values.ptr, inverse.factor.values.ptr);
    try testing.expectEqual(metadata_before.values.len, inverse.factor.values.len);
    try testing.expectEqual(metadata_before.row_count, inverse.factor.row_count);
    try testing.expectEqual(metadata_before.column_count, inverse.factor.column_count);
    try testing.expectEqual(metadata_before.leading_dimension, inverse.factor.leading_dimension);
    try testing.expectEqual(triangle, inverse.triangle);
    try testing.expectError(error.AliasingNotAllowed, squared.apply(&context, &.{ 12, -48 }, values[6..8], &workspace));
    try testing.expectError(error.AliasingNotAllowed, squared.apply(&context, &.{ 12, -48 }, &output, values[4..8]));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&factor_before), std.mem.asBytes(&values));

    const MatrixAction = struct {
        fn apply(owner: *const *zynum.execution.Context, x: []const T, y: []T, work: []T) !void {
            try testing.expectEqual(@as(usize, 1), owner.*.snapshot().active_operations);
            try testing.expectEqual(@as(usize, 0), work.len);
            y[0] = 4 * x[0] + 2 * x[1];
            y[1] = 2 * x[0] + 10 * x[1];
        }
    };
    const owner = &context;
    const a = Op.fromCallback(*zynum.execution.Context, &owner, 2, 0, MatrixAction.apply);
    const length = try a.bicgstabWorkspace(&op);
    var iterate_workspace: [24]T = @splat(99);
    try testing.expect(length < iterate_workspace.len);
    output = .{ 10, 11 };
    const result = try a.bicgstab(&context, &.{ 6, -6 }, &output, .{
        .relative_tolerance = tolerance,
        .max_iterations = 4,
        .preconditioner = &op,
    }, &iterate_workspace);
    try testing.expectEqual(.converged, result.status);
    try testing.expect(result.preconditioner_count > 0);
    try testing.expectApproxEqAbs(@as(T, 2), output[0], tolerance);
    try testing.expectApproxEqAbs(@as(T, -1), output[1], tolerance);
    try testing.expectEqual(@as(T, 99), iterate_workspace[length]);
    try testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "Cholesky inverse composes and preconditions under one admission" {
    try testing.expectEqual(factorization.CholeskyInverse(f64), zynum.explicit.factorization.CholeskyInverse(f64));
    inline for (.{ f32, f64 }) |T| {
        try checkAction(T, .lower);
        try checkAction(T, .upper);
    }
}

test "Cholesky inverse rejects invalid factors and keeps final output on arithmetic failure" {
    const Inverse = factorization.CholeskyInverse(f64);
    const options = .{ .row_count = 2, .column_count = 2 };
    const nan = std.math.nan(f64);
    const nonpositive = try dense.constMatrix(f64, &.{ 2, 1, nan, -0.0 }, options);
    try testing.expectError(error.InvalidFactor, Inverse.init(nonpositive, .lower));

    const nonfinite = try dense.constMatrix(f64, &.{ 2, std.math.inf(f64), nan, 3 }, options);
    try testing.expectError(error.NonFiniteInput, Inverse.init(nonfinite, .lower));

    var bad_view = try dense.constMatrix(f64, &.{ 2, 1, nan, 3 }, options);
    bad_view.operation = .transposed;
    try testing.expectError(error.InvalidMatrixOperation, Inverse.init(bad_view, .lower));
    bad_view.operation = .normal;
    bad_view.leading_dimension = 1;
    try testing.expectError(error.InvalidLeadingDimension, Inverse.init(bad_view, .lower));
    bad_view.leading_dimension = 2;
    bad_view.column_count = 1;
    try testing.expectError(error.DimensionMismatch, Inverse.init(bad_view, .lower));

    const tiny = try dense.constMatrix(f64, &.{std.math.floatTrueMin(f64)}, .{ .row_count = 1, .column_count = 1 });
    const inverse = try Inverse.init(tiny, .upper);
    const op = try inverse.asOperator();
    var resources = zynum.execution.SerialResources.init(testing.failing_allocator, 0);
    var context = resources.initContext();
    defer closeContext(&context);
    var output = [_]f64{7};
    var work = [_]f64{ 21, 22 };
    try testing.expectError(error.NonFiniteResult, op.apply(&context, &.{1}, &output, &work));
    try testing.expectEqualSlices(f64, &.{7}, &output);
    try testing.expectEqual(@as(f64, 22), work[1]);
    try testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "Cholesky inverse protects enclosing context even for empty operators" {
    const Inverse = factorization.CholeskyInverse(f64);
    var resources = zynum.execution.SerialResources.init(testing.failing_allocator, 0);
    var context = resources.initContext();
    defer closeContext(&context);
    const alias = @as([*]const f64, @ptrCast(&context))[0..1];
    const empty = try dense.constMatrix(f64, alias, .{ .row_count = 0, .column_count = 0 });
    const inverse = try Inverse.init(empty, .lower);
    const op = try inverse.asOperator();
    try testing.expectEqual(@as(usize, 0), try op.workspaceElements());
    try testing.expectError(error.AliasingNotAllowed, op.apply(&context, &.{}, &.{}, &.{}));
    try testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);

    const disjoint = try dense.constMatrix(f64, &.{}, .{ .row_count = 0, .column_count = 0 });
    const empty_inverse = try Inverse.init(disjoint, .lower);
    const empty_op = try empty_inverse.asOperator();
    try empty_op.apply(&context, &.{}, &.{}, &.{});
}
