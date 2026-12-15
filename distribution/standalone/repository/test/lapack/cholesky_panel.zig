// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const z = @import("zynum");
const testing = std.testing;
const Triangle = z.dense.factorization.Triangle;

fn stripe(comptime T: type, row: usize) T {
    return if (row % 3 == 0) -0.125 else 0.0625;
}

fn checkFactor(comptime T: type, n: usize, triangle: Triangle, context: *z.execution.Context, report: *z.execution.CallReport) !void {
    const ld = n + 3;
    const values = try testing.allocator.alloc(T, n * ld);
    defer testing.allocator.free(values);
    const expected = try testing.allocator.alloc(T, values.len);
    defer testing.allocator.free(expected);
    @memset(values, std.math.nan(T));
    @memset(expected, std.math.nan(T));
    // L has a diagonal of two and a constant stripe per row below it.
    // The closed form of L*L^T uses exactly representable dyadic values.
    for (0..n) |j| {
        for (j..n) |i| {
            const prefix = @as(T, @floatFromInt(j)) * stripe(T, i) * stripe(T, j);
            const lij = if (i == j) @as(T, 2) else stripe(T, i);
            const offset = if (triangle == .lower) i + j * ld else j + i * ld;
            values[offset] = prefix + 2 * lij;
            expected[offset] = lij;
        }
    }
    const matrix = try z.dense.matrix(T, values, .{
        .row_count = @as(z.BlasInt, @intCast(n)),
        .column_count = @as(z.BlasInt, @intCast(n)),
        .leading_dimension = @as(z.BlasInt, @intCast(ld)),
    });
    try testing.expectEqual(0, try z.dense.factorization.choleskyFactorize(context, T, matrix, triangle, report));
    try testing.expectEqual(.complete, report.output);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(values));
}

test "both Cholesky triangles preserve padded columns, vector tails and the scalar to panel boundary" {
    var resources = z.execution.SerialResources.init(testing.allocator, 0);
    var context = resources.initContext();
    var report: z.execution.CallReport = .{};
    defer {
        _ = context.requestClose();
        std.debug.assert(context.tryProgressClose(&report) == .closed);
    }
    inline for (.{ f32, f64 }) |T| {
        for ([_]Triangle{ .lower, .upper }) |triangle| {
            for ([_]usize{ 15, 16, 19, 23, 24, 32, 65, 129, 517 }) |n|
                try checkFactor(T, n, triangle, &context, &report);
        }
    }
}

fn checkRejection(comptime T: type, triangle: Triangle, context: *z.execution.Context, report: *z.execution.CallReport) !void {
    const n = 37;
    const ld = n + 5;
    const step_i: usize = if (triangle == .lower) 1 else ld;
    const step_j: usize = if (triangle == .lower) ld else 1;
    var original: [ld * n]T = @splat(std.math.nan(T));
    for (0..n) |j| {
        original[j + j * ld] = 4;
        for (j + 1..n) |i| original[i * step_i + j * step_j] = 0;
    }
    var values = original;
    const a = try z.dense.matrix(T, &values, .{ .row_count = n, .column_count = n, .leading_dimension = ld });
    const factorize = z.dense.factorization.choleskyFactorize;
    // Pivot six has a negative Schur complement. Its diagonal must retain
    // the supplied value, even after the preceding panel has been committed.
    values[5 * step_i + 1 * step_j] = 1;
    values[5 + 5 * ld] = 0.0625;
    values[26 * step_i + 5 * step_j] = 8;
    var expected = values;
    for (0..5) |i| expected[i + i * ld] = 2;
    expected[5 * step_i + 1 * step_j] = 0.5;
    try testing.expectEqual(6, try factorize(context, T, a, triangle, report));
    try testing.expectEqual(.partial_or_invalid, report.output);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&values));

    // An off-diagonal overflow retains the pivot and only divisions
    // preceding the first failing entry in the original traversal.
    values = original;
    values[6 + 6 * ld] = 0.25;
    values[8 * step_i + 6 * step_j] = 0.75;
    values[18 * step_i + 6 * step_j] = std.math.floatMax(T);
    values[20 * step_i + 6 * step_j] = 0.75;
    expected = values;
    for (0..6) |i| expected[i + i * ld] = 2;
    expected[6 + 6 * ld] = 0.5;
    expected[8 * step_i + 6 * step_j] = 1.5;
    try testing.expectEqual(7, try factorize(context, T, a, triangle, report));
    try testing.expectEqual(.partial_or_invalid, report.output);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&values));

    values = original;
    values[(n - 1) * (ld + 1)] = std.math.inf(T);
    expected = values;
    try testing.expectError(error.NonFiniteInput, factorize(context, T, a, triangle, report));
    try testing.expectEqual(.unchanged, report.output);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&values));
}

test "a rejected Cholesky panel reports the first failure with the original partial factor" {
    var resources = z.execution.SerialResources.init(testing.allocator, 0);
    var context = resources.initContext();
    var report: z.execution.CallReport = .{};
    defer {
        _ = context.requestClose();
        std.debug.assert(context.tryProgressClose(&report) == .closed);
    }
    inline for (.{ f32, f64 }) |T| {
        for ([_]Triangle{ .lower, .upper }) |triangle| try checkRejection(T, triangle, &context, &report);
    }
}
