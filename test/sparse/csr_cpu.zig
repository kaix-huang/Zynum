// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const zynum = @import("zynum");
const testing = std.testing;

fn checkTransformed(comptime T: type, comptime I: type) !void {
    @setFloatMode(.strict);
    const U = if (T == f32) u32 else u64;
    const sparse = zynum.sparse;
    const out_len = 37;
    const offsets = [_]u64{ 0, 5, 5, 9, 13, 17, 21 };
    var columns = [_]I{
        // Duplicate across the unrolled group and its scalar tail.
        1,  2,  3, 4,  1,
        // Cancellation is sensitive to the order of duplicate updates.
        3,  3,  3, 2,  1,
        3,  2,  4, 33, 34,
        35, 36, 1, 2,  3,
        4,
    };
    const large: T = 2 / std.math.floatEps(T);
    const smallest: T = @bitCast(@as(U, 1));
    const values = [_]T{
        // Values are grouped by the same row offsets as the columns.
        large, 3,    -0.0,   smallest, -1,

        // Empty row.

        large, 1,    -large, -0.0,

        // Row 3.
            -large,
        -2,    -0.0, 0,

        // Row 4.
             smallest, -smallest,
        -2,    4,

        // Row 5.
           1,      2,        3,
        4,
    };
    const input = [_]T{ 1, std.math.nan(T), 1, 1, 1, 0.5 };
    const matrix = try sparse.constCsrMatrixWithIndexTypes(T, u64, I, &offsets, &columns, &values, .{ .row_count = input.len, .column_count = out_len });
    for ([_][2]T{ .{ 1, -0.0 }, .{ 0.75, -0.5 }, .{ std.math.inf(T), 1 }, .{ 0, 1 } }) |scales| {
        const alpha, const beta = scales;
        var y: [out_len + 2]T = @splat(42);
        for (y[1..][0..out_len], 0..) |*entry, i| {
            entry.* = if (beta == 0) std.math.nan(T) else if (i % 2 == 0) -0.0 else @as(T, @floatFromInt(i)) / 11;
        }
        var want = y;
        for (want[1..][0..out_len]) |*entry| {
            if (beta == 0) entry.* = 0 else if (beta != 1) entry.* *= beta;
        }
        if (alpha != 0) {
            for (input, offsets[0..input.len], offsets[1..]) |x, begin, end| {
                for (@as(usize, @intCast(begin))..@as(usize, @intCast(end))) |entry| {
                    const column: usize = @intCast(columns[entry]);
                    want[column + 1] += alpha * (values[entry] * x);
                }
            }
        }
        for ([_]sparse.MatrixTransform{ .transposed, .adjoint }) |operation| {
            var output = y;
            var transformed = matrix;
            transformed.operation = operation;
            try sparse.matrixVectorMultiply(.{ .matrix = transformed, .input_vector = &input, .result_vector = output[1..][0..out_len], .product_scale = alpha, .result_scale = beta });
            for (want, output) |expected, actual| {
                if (std.math.isNan(expected)) {
                    try testing.expect(std.math.isNan(actual));
                } else {
                    try testing.expectEqual(@as(U, @bitCast(expected)), @as(U, @bitCast(actual)));
                }
            }
        }
    }

    var untouched: [out_len]T = @splat(3);
    columns[columns.len - 1] = out_len;
    try testing.expectError(error.InvalidColumnIndex, sparse.matrixVectorMultiply(.{
        .matrix = matrix.transposed(),
        .input_vector = &input,
        .result_vector = &untouched,
        .product_scale = @as(T, 0),
    }));
    try testing.expectEqualSlices(T, &@as([out_len]T, @splat(3)), &untouched);
}

test "checked CSR transpose and adjoint retain ordered scatter and late validation" {
    if (comptime !@hasDecl(zynum, "sparse")) return error.SkipZigTest;
    try checkTransformed(f32, i32);
    try checkTransformed(f32, u64);
    try checkTransformed(f64, i64);
    try checkTransformed(f64, u32);
}
