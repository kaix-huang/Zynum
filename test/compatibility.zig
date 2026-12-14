// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const zynum = @import("zynum");

test "typed BLAS dot product through both public imports" {
    inline for (.{ zynum.blas, @import("zynum-blas") }) |blas| {
        const x = try blas.constVector(f64, &.{ 2, -3, 5 }, .{ .length = 3 });
        const y = try blas.constVector(f64, &.{ 3, 2, 7 }, .{ .length = 3 });
        try std.testing.expectEqual(@as(f64, 35), try blas.dotProduct(.{ .left_vector = x, .right_vector = y }));
    }
}

test "typed LAPACK Cholesky solve through both public imports" {
    inline for (.{ zynum.lapack, @import("zynum-lapack") }) |lapack| {
        var a = [_]f64{ 4, 1, 1, 3 };
        var b = [_]f64{ 6, 7 };
        const factor = try lapack.matrix(f64, &a, .{ .row_count = 2, .column_count = 2 });
        const rhs = try lapack.matrix(f64, &b, .{ .row_count = 2, .column_count = 1 });
        try std.testing.expectEqual(0, try lapack.choleskyFactorize(f64, factor, .lower));
        try std.testing.expectEqual(0, try lapack.choleskySolve(f64, factor.asConst(), rhs, .lower));
        try std.testing.expectApproxEqAbs(@as(f64, 1), b[0], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 2), b[1], 1e-12);
    }
}

test "typed CSR matrix-vector product through both public imports" {
    inline for (.{ zynum.sparse, @import("zynum-sparse") }) |sparse| {
        const a = try sparse.constCsrMatrix(f64, u32, &.{ 0, 2, 3 }, &.{ 0, 2, 1 }, &.{ 2, 3, 4 }, .{
            .row_count = 2,
            .column_count = 3,
        });
        var y: [2]f64 = undefined;
        try sparse.matrixVectorMultiply(.{ .matrix = a, .input_vector = &.{ 1, 2, 3 }, .result_vector = &y });
        try std.testing.expectEqualSlices(f64, &.{ 11, 8 }, &y);
    }
}

test "BLAS carries K panels across padded matrices and overwrites NaN when beta is zero" {
    const blas = zynum.blas;
    const alloc = std.testing.allocator;
    const m = 129;
    const n = 65;
    const lda = m + 3;
    const ldc = m + 7;
    inline for (.{ f32, f64 }) |T| {
        const k = if (T == f32) 641 else 321;
        const ldb = k + 5;
        const a = try alloc.alloc(T, lda * k);
        defer alloc.free(a);
        const b = try alloc.alloc(T, ldb * n);
        defer alloc.free(b);
        const c = try alloc.alloc(T, ldc * n);
        defer alloc.free(c);
        // The nonzeros straddle successive panel seams and the final
        // partial panel. All products and intermediate sums are exact.
        const seams = [_]usize{ 0, 95, 96, 127, 128, 191, 192, 255, 256, k - 1 };
        @memset(a, std.math.nan(T));
        @memset(b, std.math.nan(T));
        @memset(c, -17);
        for (0..k) |p| @memset(a[p * lda ..][0..m], 0);
        for (0..n) |j| {
            @memset(b[j * ldb ..][0..k], 0);
            @memset(c[j * ldc ..][0..m], std.math.nan(T));
        }
        for (seams, 0..) |p, t| {
            for (0..m) |i| a[p * lda + i] = @floatFromInt((i % 13 + 1) * (t + 1));
            for (0..n) |j| b[j * ldb + p] = @floatFromInt(j % 7 + 1);
        }
        try blas.matrixMultiply(.{
            .left_matrix = try blas.constMatrix(T, a, .{ .row_count = m, .column_count = k, .leading_dimension = lda }),
            .right_matrix = try blas.constMatrix(T, b, .{ .row_count = k, .column_count = n, .leading_dimension = ldb }),
            .result_matrix = try blas.matrix(T, c, .{ .row_count = m, .column_count = n, .leading_dimension = ldc }),
        });
        for (0..n) |j| {
            for (0..m) |i| {
                const expected: T = @floatFromInt(55 * (i % 13 + 1) * (j % 7 + 1));
                try std.testing.expectEqual(expected, c[j * ldc + i]);
            }
            for (c[j * ldc + m ..][0 .. ldc - m]) |sentinel| try std.testing.expectEqual(@as(T, -17), sentinel);
        }
    }
}
