// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const c = @import("zynum-blas-abi").cblas;
const runtime = @import("zynum").blas.runtime;

const Operation = enum { multiply, solve };
const Uplo = enum(c_int) { upper = c.CblasUpper, lower = c.CblasLower };
const Transpose = enum(c_int) { none = c.CblasNoTrans, transpose = c.CblasTrans, adjoint = c.CblasConjTrans };
const Diag = enum(c_int) { explicit = c.CblasNonUnit, implicit = c.CblasUnit };
const Complex = std.math.Complex(f64);

fn realType(comptime T: type) type {
    return if (T == f32 or T == c.ComplexF32) f32 else f64;
}

fn value(comptime T: type, re: f64, im: f64) T {
    return if (T == f32 or T == f64) @floatCast(re) else .{ .re = @floatCast(re), .im = @floatCast(im) };
}

fn widen(comptime T: type, x: T) Complex {
    return if (T == f32 or T == f64) .init(x, 0) else .init(x.re, x.im);
}

fn fill(comptime T: type, m: usize, n: usize, lda: usize, ldb: usize, uplo: Uplo, diag: Diag, a: []T, b: []T) void {
    const nan = std.math.nan(f64);
    @memset(a, value(T, nan, nan));
    for (0..n) |j| {
        for (0..n) |i| {
            if ((uplo == .upper and i > j) or (uplo == .lower and i < j)) continue;
            if (diag == .implicit and i == j) continue;
            const re = @as(f64, @floatFromInt((i * 7 + j * 11 + 3) % 19)) - 9;
            const im = @as(f64, @floatFromInt((i * 13 + j * 5 + 1) % 17)) - 8;
            a[i + j * lda] = value(T, re / 64 + (if (i == j) @as(f64, 2) else 0), im / 96);
        }
        for (0..ldb) |i| {
            const re = @as(f64, @floatFromInt((i * 5 + j * 3 + 2) % 23)) - 11;
            const im = @as(f64, @floatFromInt((i * 3 + j * 7 + 4) % 21)) - 10;
            b[i + j * ldb] = if (i < m) value(T, re / 16, im / 24) else value(T, 157, -349);
        }
    }
}

fn opValue(comptime T: type, uplo: Uplo, trans: Transpose, diag: Diag, a: []const T, lda: usize, row: usize, col: usize) Complex {
    const i = if (trans == .none) row else col;
    const j = if (trans == .none) col else row;
    if ((uplo == .upper and i > j) or (uplo == .lower and i < j)) return .init(0, 0);
    if (diag == .implicit and i == j) return .init(1, 0);
    const at = widen(T, a[i + j * lda]);
    return if (trans == .adjoint) .init(at.re, -at.im) else at;
}

fn call(comptime T: type, comptime operation: Operation, m: usize, n: usize, uplo: c_int, trans: Transpose, diag: Diag, alpha: T, a: []const T, lda: usize, b: []T, ldb: usize) void {
    const prefix = if (T == f32) "s" else if (T == f64) "d" else if (T == c.ComplexF32) "c" else "z";
    const name = "cblas_" ++ prefix ++ (if (operation == .multiply) "trmm" else "trsm");
    const scale = if (T == f32 or T == f64) alpha else &alpha;
    @field(c, name)(c.CblasColMajor, c.CblasRight, uplo, @backingInt(trans), @backingInt(diag), @intCast(m), @intCast(n), scale, a.ptr, @intCast(lda), b.ptr, @intCast(ldb));
}

fn checkRight(comptime T: type, comptime operation: Operation, m: usize, n: usize, uplo: Uplo, trans: Transpose, diag: Diag) !void {
    const allocator = std.testing.allocator;
    const lda = n + 2;
    const ldb = m + 3;
    const a = try allocator.alloc(T, lda * n);
    defer allocator.free(a);
    const b = try allocator.alloc(T, ldb * n);
    defer allocator.free(b);
    const actual = try allocator.alloc(T, ldb * n);
    defer allocator.free(actual);
    const alpha = value(T, -0.625, 0.1875);
    fill(T, m, n, lda, ldb, uplo, diag, a, b);
    const a_initial = try allocator.dupe(T, a);
    defer allocator.free(a_initial);
    const tolerance: f64 = if (realType(T) == f32) 1e-5 else 2e-13;

    for ([_]usize{ 1, 4 }) |threads| {
        runtime.setMaxThreads(threads);
        @memcpy(actual, b);
        call(T, operation, m, n, @backingInt(uplo), trans, diag, alpha, a, lda, actual, ldb);

        for (0..n) |j| {
            for (0..m) |i| {
                const position = i + j * ldb;
                const terms = if (operation == .multiply) b else actual;
                var product: Complex = .init(0, 0);
                var magnitude: f64 = 0;
                for (0..n) |k| {
                    const term = widen(T, terms[i + k * ldb]).mul(opValue(T, uplo, trans, diag, a, lda, k, j));
                    product = product.add(term);
                    magnitude += @abs(term.re) + @abs(term.im);
                }
                const lhs = if (operation == .multiply) widen(T, actual[position]) else product;
                const rhs = if (operation == .multiply) widen(T, alpha).mul(product) else widen(T, alpha).mul(widen(T, b[position]));
                try std.testing.expectApproxEqAbs(rhs.re, lhs.re, tolerance * @max(1, magnitude));
                try std.testing.expectApproxEqAbs(rhs.im, lhs.im, tolerance * @max(1, magnitude));
            }
            try std.testing.expectEqualSlices(T, b[j * ldb + m .. (j + 1) * ldb], actual[j * ldb + m .. (j + 1) * ldb]);
        }
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a_initial), std.mem.sliceAsBytes(a));
    }
}

test "right TRMM and TRSM preserve every type and triangular mode" {
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);
    inline for (.{ f32, f64, c.ComplexF32, c.ComplexF64 }) |T| {
        inline for (.{ Operation.multiply, Operation.solve }) |operation| {
            for (std.enums.values(Uplo)) |uplo| {
                for (std.enums.values(Transpose)) |trans| {
                    for (std.enums.values(Diag)) |diag| try checkRight(T, operation, 17, 13, uplo, trans, diag);
                }
            }
        }
    }
}

test "right triangular products and solves preserve numerical results at row-count boundaries" {
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);
    for ([_]usize{ 128, 511, 512 }) |m| {
        try checkRight(f32, .multiply, m, 128, .upper, .none, .explicit);
        try checkRight(f32, .solve, m, 128, .lower, .transpose, .explicit);
    }
}

test "right triangular ABI rejects invalid metadata without changing output" {
    const m = 512;
    const n = 128;
    const lda = n + 1;
    const ldb = m + 2;
    const allocator = std.testing.allocator;
    const a = try allocator.alloc(f32, lda * n);
    defer allocator.free(a);
    const b = try allocator.alloc(f32, ldb * n);
    defer allocator.free(b);
    fill(f32, m, n, lda, ldb, .lower, .explicit, a, b);
    const before = try allocator.dupe(f32, b);
    defer allocator.free(before);

    call(f32, .solve, m, n, c.CblasLower, .transpose, .explicit, -0.75, a, lda, b, m - 1);
    try std.testing.expectEqualSlices(f32, before, b);
    call(f32, .multiply, m, n, -1, .none, .explicit, 0.75, a, lda, b, ldb);
    try std.testing.expectEqualSlices(f32, before, b);
}
