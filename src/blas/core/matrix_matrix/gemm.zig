// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const builtin = @import("builtin");

const scalar = @import("../shared/scalar.zig");
const indexing = @import("../shared/indexing.zig");
const core_pool = @import("../execution/thread_pool.zig");
const CallResources = core_pool.CallResources;
const Operation = @import("zynum-execution").context.Operation;
const matrix_vector_ops = @import("../matrix_vector.zig");
const gemm_catalog = @import("../../kernels/shared/matrix_matrix/catalog.zig");
const planner = @import("planner.zig");
const real_scale = @import("real_scale.zig");

pub const BlasInt = scalar.BlasInt;
pub const ComplexF32 = scalar.ComplexF32;
pub const ComplexF64 = scalar.ComplexF64;
pub const Order = scalar.Order;

const zero = scalar.zero;
const add = scalar.add;
const mul = scalar.mul;
const isZero = scalar.isZero;
const isOne = scalar.isOne;

const toUsize = indexing.toUsize;
const matIndex = indexing.matIndex;
const matrixValue = matrix_vector_ops.matrixValue;

const F32x4 = @Vector(4, f32);
const F64x2 = @Vector(2, f64);

const C32x4 = struct {
    re: F32x4,
    im: F32x4,
};

const C64x2 = struct {
    re: F64x2,
    im: F64x2,
};

// A 1024-square complex-f64 3M workspace occupies just over 72 MiB.
// Keep it reusable instead of allocating and freeing it on every call.
const max_cached_complex_workspace_bytes = 128 * 1024 * 1024;

const ComplexExecutionPolicy = enum {
    tuned,
    forced,
};

pub const ComplexExecutionOptions = struct {
    /// Lets tests and higher-level planners exercise allocation failure without
    /// installing a process-global failing allocator.  A denied workspace is
    /// observed before any output element is written.
    workspace_available: bool = true,
};

pub const ComplexExecutionResult = struct {
    requested: gemm_catalog.ComplexKernelId,
    executed: ?gemm_catalog.ComplexKernelId,
    fallback_count: usize,

    pub fn usedRequested(self: ComplexExecutionResult) bool {
        return self.executed == self.requested;
    }
};

threadlocal var complex_f32_workspace_ptr: ?[*]f32 = null;
threadlocal var complex_f32_workspace_len: usize = 0;
threadlocal var complex_f64_workspace_ptr: ?[*]f64 = null;
threadlocal var complex_f64_workspace_len: usize = 0;

fn ComplexWorkspace(comptime T: type) type {
    return struct {
        data: []T,
        cached: bool,
        allocator: std.mem.Allocator = std.heap.c_allocator,

        fn deinit(self: @This()) void {
            if (!self.cached) self.allocator.free(self.data);
        }
    };
}

fn acquireComplexWorkspace(comptime T: type, resources: CallResources, len: usize) ?ComplexWorkspace(T) {
    if (resources.scratchAllocator()) |allocator| {
        // Explicit Context storage is call-local and never enters legacy TLS.
        // Failure stays on the existing numerical fallback chain.
        const data = allocator.alloc(T, len) catch return null;
        return .{ .data = data, .cached = false, .allocator = allocator };
    }
    if (len * @sizeOf(T) > max_cached_complex_workspace_bytes) {
        const data = std.heap.c_allocator.alloc(T, len) catch return null;
        return .{ .data = data, .cached = false };
    }

    if (T == f32) {
        if (complex_f32_workspace_len < len) {
            const data = std.heap.c_allocator.alloc(f32, len) catch return null;
            if (complex_f32_workspace_ptr) |old| std.heap.c_allocator.free(old[0..complex_f32_workspace_len]);
            complex_f32_workspace_ptr = data.ptr;
            complex_f32_workspace_len = len;
        }
        return .{ .data = complex_f32_workspace_ptr.?[0..len], .cached = true };
    }
    if (T == f64) {
        if (complex_f64_workspace_len < len) {
            const data = std.heap.c_allocator.alloc(f64, len) catch return null;
            if (complex_f64_workspace_ptr) |old| std.heap.c_allocator.free(old[0..complex_f64_workspace_len]);
            complex_f64_workspace_ptr = data.ptr;
            complex_f64_workspace_len = len;
        }
        return .{ .data = complex_f64_workspace_ptr.?[0..len], .cached = true };
    }
    @compileError("complex GEMM workspace supports f32 and f64");
}

pub fn freeCurrentThreadCaches() void {
    if (complex_f32_workspace_ptr) |ptr| std.heap.c_allocator.free(ptr[0..complex_f32_workspace_len]);
    complex_f32_workspace_ptr = null;
    complex_f32_workspace_len = 0;
    if (complex_f64_workspace_ptr) |ptr| std.heap.c_allocator.free(ptr[0..complex_f64_workspace_len]);
    complex_f64_workspace_ptr = null;
    complex_f64_workspace_len = 0;
}

inline fn takeWorkspace(comptime T: type, workspace: []T, offset: *usize, len: usize) []T {
    const start = offset.*;
    offset.* = start + len;
    return workspace[start..offset.*];
}

inline fn loadF32x4(src: []const f32, index: usize) F32x4 {
    return @as(*align(1) const F32x4, @ptrCast(&src[index])).*;
}

inline fn storeF32x4(dst: []f32, index: usize, value: F32x4) void {
    @as(*align(1) F32x4, @ptrCast(&dst[index])).* = value;
}

inline fn storeF64x2(dst: []f64, index: usize, value: F64x2) void {
    @as(*align(1) F64x2, @ptrCast(&dst[index])).* = value;
}

inline fn loadF64x2(src: []const f64, index: usize) F64x2 {
    return @as(*align(1) const F64x2, @ptrCast(&src[index])).*;
}

/// Legacy internal default-service bridge, without another admission.
pub fn gemmNoTransReal(comptime T: type, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    gemmNoTransRealWithResources(T, .legacy_default, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
}

noinline fn gemmNoTransRealShortWideTailN2048(
    comptime T: type,
    resources: CallResources,
    m_: BlasInt,
    aligned_rows: BlasInt,
    k_: BlasInt,
    alpha: T,
    a: [*]const T,
    lda: BlasInt,
    b: [*]const T,
    ldb: BlasInt,
    beta: T,
    c: [*]T,
    ldc: BlasInt,
) void {
    planner.noTransReal(T, resources, aligned_rows, 2048, k_, alpha, a, lda, b, ldb, beta, c, ldc);

    var x_tail: [1024]T = undefined;
    var y_tail: [2048]T = undefined;
    const m = toUsize(m_);
    const aligned = toUsize(aligned_rows);
    const k = toUsize(k_);
    for (aligned..m) |row| {
        for (0..k) |p| x_tail[p] = a[matIndex(lda, row, p)];
        for (0..y_tail.len) |j| y_tail[j] = c[matIndex(ldc, row, j)];
        matrix_vector_ops.gemvWithResources(T, resources, .trans, k_, 2048, alpha, b, ldb, &x_tail, 1, beta, &y_tail, 1);
        for (0..y_tail.len) |j| c[matIndex(ldc, row, j)] = y_tail[j];
    }
}

fn gemmNoTransRealWithResources(comptime T: type, resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    if (m_ <= 0 or n_ <= 0) return;
    if (k_ <= 0 or isZero(T, alpha)) {
        real_scale.columns(T, toUsize(m_), 0, toUsize(n_), beta, c, ldc);
        return;
    }
    if (m_ == 17 and n_ == 2048 and k_ >= 128 and k_ <= 1024) {
        gemmNoTransRealShortWideTailN2048(T, resources, m_, 16, k_, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    if (m_ == 34 and n_ == 2048 and k_ >= 256 and k_ <= 1024) {
        gemmNoTransRealShortWideTailN2048(T, resources, m_, 32, k_, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    if (n_ == 1 and k_ > 0) {
        matrix_vector_ops.gemvWithResources(T, resources, .no_trans, m_, k_, alpha, a, lda, b, 1, beta, c, 1);
        return;
    }
    if (T == f32 and m_ == 1 and lda == 1 and ldc == 1 and k_ >= 128) {
        matrix_vector_ops.gemvWithResources(T, resources, .trans, k_, n_, alpha, b, ldb, a, 1, beta, c, 1);
        return;
    }
    if (T == f64 and m_ == 1 and lda == 1 and ldc == 1 and k_ >= 128) {
        matrix_vector_ops.gemvWithResources(T, resources, .trans, k_, n_, alpha, b, ldb, a, 1, beta, c, 1);
        return;
    }
    if (T == f32 and n_ == 17 and m_ >= 1024 and k_ >= 128) {
        planner.noTransReal(T, resources, m_, 16, k_, alpha, a, lda, b, ldb, beta, c, ldc);
        matrix_vector_ops.gemvWithResources(T, resources, .no_trans, m_, k_, alpha, a, lda, b + matIndex(ldb, 0, 16), 1, beta, c + matIndex(ldc, 0, 16), 1);
        return;
    }
    if (T == f32 and n_ > 1 and n_ <= 17 and n_ != 16 and m_ >= 1024 and k_ >= 128) {
        const n = toUsize(n_);
        for (0..n) |j| {
            matrix_vector_ops.gemvWithResources(T, resources, .no_trans, m_, k_, alpha, a, lda, b + matIndex(ldb, 0, j), 1, beta, c + matIndex(ldc, 0, j), 1);
        }
        return;
    }
    if (T == f64 and n_ == 17 and m_ >= 1024 and k_ >= 128) {
        planner.noTransReal(T, resources, m_, 16, k_, alpha, a, lda, b, ldb, beta, c, ldc);
        matrix_vector_ops.gemvWithResources(T, resources, .no_trans, m_, k_, alpha, a, lda, b + matIndex(ldb, 0, 16), 1, beta, c + matIndex(ldc, 0, 16), 1);
        return;
    }
    if (T == f64 and n_ > 1 and n_ <= 17 and n_ != 16 and m_ >= 1024 and k_ >= 128) {
        const n = toUsize(n_);
        for (0..n) |j| {
            matrix_vector_ops.gemvWithResources(T, resources, .no_trans, m_, k_, alpha, a, lda, b + matIndex(ldb, 0, j), 1, beta, c + matIndex(ldc, 0, j), 1);
        }
        return;
    }
    planner.noTransReal(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
}

fn tryGemmNoTransTransposedBReal(comptime T: type, resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) bool {
    if (k_ >= 128 and !isZero(T, alpha)) {
        if (n_ == 1 and m_ >= 128) {
            matrix_vector_ops.gemvWithResources(T, resources, .no_trans, m_, k_, alpha, a, lda, b, ldb, beta, c, 1);
            return true;
        }
        if (m_ == 1 and n_ >= 128) {
            matrix_vector_ops.gemvWithResources(T, resources, .no_trans, n_, k_, alpha, b, ldb, a, lda, beta, c, ldc);
            return true;
        }
    }
    return planner.noTransTransposedBReal(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
}

const small_tn_limit = 33;

inline fn smallTnTileF64(comptime rows: usize, comptime cols: usize, packed_a: []const @Vector(rows, f64), alpha: f64, b: [*]const f64, ldb: usize, beta: f64, c: [*]f64, ldc: usize) void {
    const V = @Vector(rows, f64);
    var sums: [cols]V = @splat(@as(V, @splat(0)));
    for (packed_a, 0..) |a_row, p| {
        inline for (0..cols) |j| {
            sums[j] += a_row * @as(V, @splat(b[j * ldb + p]));
        }
    }
    inline for (0..cols) |j| {
        const dst: *align(@alignOf(f64)) V = @ptrCast(c + j * ldc);
        const previous = if (beta == 0) @as(V, @splat(0)) else @as(V, @splat(beta)) * dst.*;
        dst.* = @as(V, @splat(alpha)) * sums[j] + previous;
    }
}

inline fn smallTnRowsF64(comptime rows: usize, n: usize, k: usize, alpha: f64, a: [*]const f64, lda: usize, b: [*]const f64, ldb: usize, beta: f64, c: [*]f64, ldc: usize) void {
    // Each lane accumulates a separate output in the original K order.
    // Pack one row panel on the stack and reuse it across output columns.
    var packed_a: [small_tn_limit]@Vector(rows, f64) = undefined;
    for (packed_a[0..k], 0..) |*a_row, p| {
        var values: @Vector(rows, f64) = undefined;
        inline for (0..rows) |i| values[i] = a[i * lda + p];
        a_row.* = values;
    }

    var j: usize = 0;
    while (j + 4 <= n) : (j += 4) {
        smallTnTileF64(rows, 4, packed_a[0..k], alpha, b + j * ldb, ldb, beta, c + j * ldc, ldc);
    }
    if (j + 2 <= n) {
        smallTnTileF64(rows, 2, packed_a[0..k], alpha, b + j * ldb, ldb, beta, c + j * ldc, ldc);
        j += 2;
    }
    if (j < n) smallTnTileF64(rows, 1, packed_a[0..k], alpha, b + j * ldb, ldb, beta, c + j * ldc, ldc);
}

noinline fn smallTnF64(m: usize, n: usize, k: usize, alpha: f64, a: [*]const f64, lda: usize, b: [*]const f64, ldb: usize, beta: f64, c: [*]f64, ldc: usize) void {
    var i: usize = 0;
    while (i + 4 <= m) : (i += 4) {
        smallTnRowsF64(4, n, k, alpha, a + i * lda, lda, b, ldb, beta, c + i, ldc);
    }
    if (i + 2 <= m) {
        smallTnRowsF64(2, n, k, alpha, a + i * lda, lda, b, ldb, beta, c + i, ldc);
        i += 2;
    }
    if (i < m) smallTnRowsF64(1, n, k, alpha, a + i * lda, lda, b, ldb, beta, c + i, ldc);
}

fn tryGemmTransposedAReal(comptime T: type, resources: CallResources, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) bool {
    if (transb == .trans) {
        return planner.transposedAReal(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, .trans, beta, c, ldc);
    }
    if (T == f64) {
        // As in the planner, singleton axes use the scalar fallback.
        if (m_ == 1 or n_ == 1) return false;
        if (m_ <= small_tn_limit and n_ <= small_tn_limit and k_ >= 1 and k_ <= small_tn_limit and alpha != 0) {
            smallTnF64(toUsize(m_), toUsize(n_), toUsize(k_), alpha, a, toUsize(lda), b, toUsize(ldb), beta, c, toUsize(ldc));
            return true;
        }
    }
    return planner.transposedAReal(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, .no_trans, beta, c, ldc);
}

inline fn loadC32x4(ptr: [*]const ComplexF32, ld: BlasInt, row: usize, col: usize) C32x4 {
    return .{
        .re = .{
            ptr[matIndex(ld, row + 0, col)].re,
            ptr[matIndex(ld, row + 1, col)].re,
            ptr[matIndex(ld, row + 2, col)].re,
            ptr[matIndex(ld, row + 3, col)].re,
        },
        .im = .{
            ptr[matIndex(ld, row + 0, col)].im,
            ptr[matIndex(ld, row + 1, col)].im,
            ptr[matIndex(ld, row + 2, col)].im,
            ptr[matIndex(ld, row + 3, col)].im,
        },
    };
}

inline fn transposeF32x4(v0: F32x4, v1: F32x4, v2: F32x4, v3: F32x4) [4]F32x4 {
    const t0 = @shuffle(f32, v0, v1, @Vector(4, i32){ 0, ~@as(i32, 0), 2, ~@as(i32, 2) });
    const t1 = @shuffle(f32, v0, v1, @Vector(4, i32){ 1, ~@as(i32, 1), 3, ~@as(i32, 3) });
    const t2 = @shuffle(f32, v2, v3, @Vector(4, i32){ 0, ~@as(i32, 0), 2, ~@as(i32, 2) });
    const t3 = @shuffle(f32, v2, v3, @Vector(4, i32){ 1, ~@as(i32, 1), 3, ~@as(i32, 3) });
    return .{
        @shuffle(f32, t0, t2, @Vector(4, i32){ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }),
        @shuffle(f32, t1, t3, @Vector(4, i32){ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }),
        @shuffle(f32, t0, t2, @Vector(4, i32){ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }),
        @shuffle(f32, t1, t3, @Vector(4, i32){ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }),
    };
}

inline fn storeC32x4(ptr: [*]ComplexF32, ld: BlasInt, row: usize, col: usize, value: C32x4) void {
    inline for (0..4) |r| {
        ptr[matIndex(ld, row + r, col)] = .{ .re = value.re[r], .im = value.im[r] };
    }
}

inline fn finishC32x4(alpha: ComplexF32, beta: ComplexF32, c: [*]const ComplexF32, ldc: BlasInt, row: usize, col: usize, acc: C32x4) C32x4 {
    var out = acc;
    if (!isOne(ComplexF32, alpha)) {
        out = .{
            .re = acc.re * @as(F32x4, @splat(alpha.re)) - acc.im * @as(F32x4, @splat(alpha.im)),
            .im = acc.re * @as(F32x4, @splat(alpha.im)) + acc.im * @as(F32x4, @splat(alpha.re)),
        };
    }
    if (!isZero(ComplexF32, beta)) {
        const old = loadC32x4(c, ldc, row, col);
        out.re += old.re * @as(F32x4, @splat(beta.re)) - old.im * @as(F32x4, @splat(beta.im));
        out.im += old.re * @as(F32x4, @splat(beta.im)) + old.im * @as(F32x4, @splat(beta.re));
    }
    return out;
}

fn kernelC32x4xN(comptime tile_n: usize, k: usize, alpha: ComplexF32, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, beta: ComplexF32, c: [*]ComplexF32, ldc: BlasInt, i: usize, j: usize) void {
    const zero_v: F32x4 = @splat(0);
    var acc: [tile_n]C32x4 = @splat(.{ .re = zero_v, .im = zero_v });

    var p: usize = 0;
    while (p < k) : (p += 1) {
        const av = loadC32x4(a, lda, i, p);
        inline for (0..tile_n) |col| {
            const bv = b[matIndex(ldb, p, j + col)];
            acc[col].re = @mulAdd(F32x4, av.re, @as(F32x4, @splat(bv.re)), acc[col].re);
            acc[col].re = @mulAdd(F32x4, -av.im, @as(F32x4, @splat(bv.im)), acc[col].re);
            acc[col].im = @mulAdd(F32x4, av.re, @as(F32x4, @splat(bv.im)), acc[col].im);
            acc[col].im = @mulAdd(F32x4, av.im, @as(F32x4, @splat(bv.re)), acc[col].im);
        }
    }

    inline for (0..tile_n) |col| {
        const out = if (isOne(ComplexF32, alpha) and isZero(ComplexF32, beta)) acc[col] else finishC32x4(alpha, beta, c, ldc, i, j + col, acc[col]);
        storeC32x4(c, ldc, i, j + col, out);
    }
}

fn tailRowsC32(comptime tile_n: usize, m: usize, k: usize, alpha: ComplexF32, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, beta: ComplexF32, c: [*]ComplexF32, ldc: BlasInt, row_start: usize, j: usize) void {
    var tail_i = row_start;
    while (tail_i < m) : (tail_i += 1) {
        inline for (0..tile_n) |col| {
            var sum = zero(ComplexF32);
            for (0..k) |pp| {
                sum = add(ComplexF32, sum, mul(ComplexF32, a[matIndex(lda, tail_i, pp)], b[matIndex(ldb, pp, j + col)]));
            }
            const idxc = matIndex(ldc, tail_i, j + col);
            c[idxc] = add(ComplexF32, mul(ComplexF32, alpha, sum), if (isZero(ComplexF32, beta)) zero(ComplexF32) else mul(ComplexF32, beta, c[idxc]));
        }
    }
}

fn gemmNoTransComplexF32(resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF32, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, beta: ComplexF32, c: [*]ComplexF32, ldc: BlasInt) void {
    if (n_ == 1 and k_ > 0) {
        matrix_vector_ops.gemvWithResources(ComplexF32, resources, .no_trans, m_, k_, alpha, a, lda, b, 1, beta, c, 1);
        return;
    }
    if (m_ == 1 and lda == 1 and ldc == 1 and k_ >= 128) {
        matrix_vector_ops.gemvWithResources(ComplexF32, resources, .trans, k_, n_, alpha, b, ldb, a, 1, beta, c, 1);
        return;
    }
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    var j: usize = 0;
    while (j + 4 <= n) : (j += 4) {
        var i: usize = 0;
        while (i + 4 <= m) : (i += 4) kernelC32x4xN(4, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
        if (i < m) tailRowsC32(4, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
    }
    if (j < n) {
        switch (n - j) {
            1 => {
                var i: usize = 0;
                while (i + 4 <= m) : (i += 4) kernelC32x4xN(1, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
                if (i < m) tailRowsC32(1, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
            },
            2 => {
                var i: usize = 0;
                while (i + 4 <= m) : (i += 4) kernelC32x4xN(2, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
                if (i < m) tailRowsC32(2, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
            },
            3 => {
                var i: usize = 0;
                while (i + 4 <= m) : (i += 4) kernelC32x4xN(3, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
                if (i < m) tailRowsC32(3, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
            },
            else => unreachable,
        }
    }
}

inline fn useExpandedComplexF32Real(m: usize, n: usize, k: usize) bool {
    // Default square CGEMM up to 384 is faster on the compact 3M path: it
    // avoids expanded-real's larger materialization/scatter cost.
    if ((m > 1 and m <= 64 and n >= 1024 and k >= 256 and k <= 1024)) return true;
    if (m == n and m == 128 and k >= 2048) return true;
    // Expanded-real maps one CGEMM to one larger SGEMM.  It avoids the
    // 3M path's three real GEMM planner calls and three B-pack passes, but
    // pays for bigger A/B/C workspaces and a final AoS scatter.  Keep the
    // extra gate within the intended private-cache working-set budget and
    // only for shapes that beat 3M in complete sweeps.
    const min_work = 128 * 1024;
    if (m *| n *| k < min_work) return false;
    const expanded_real_elems = 4 *| m *| k + 2 *| k *| n + 2 *| m *| n;
    if (expanded_real_elems > 16 * 1024 * 1024 / @sizeOf(f32)) return false;
    if (m == n and m >= 512 and k <= 64) return true;
    if (m != n and m <= 512 and n <= 512 and k >= 512 and (m >= 128 or k <= 1024)) return true;
    return n >= 4 *| m and k < 256;
}

inline fn useExpandedComplexF64Real(m: usize, n: usize, k: usize) bool {
    // Keep expanded-real only for the smallest default square ZGEMM cases;
    // sq128/sq192 are faster on the compact 3M path.
    return (m == n and n == k and m < 128) or (m > 1 and m <= 32 and n >= 2048 and k <= 512);
}

inline fn complex3mRowCompute(m: usize, n: usize, k: usize) usize {
    // The compact 3M path otherwise gives all three real products an odd
    // 127-row stride.  One zero row makes the representative 127x129 family
    // a regular 128-row problem while adding less than one percent work.
    // Keep the experiment exact until its surrounding shape boundaries have
    // been swept; all other 3M calls retain their original layout.
    return if (m == 127 and n == 129 and k >= 31 and k <= 129) 128 else m;
}

fn expandedComplexF32Feasible(policy: ComplexExecutionPolicy, transa: Order, transb: Order, m: usize, n: usize, k: usize, alpha: ComplexF32, beta: ComplexF32) bool {
    if (!isOne(ComplexF32, alpha) or !isZero(ComplexF32, beta)) return false;
    if (policy == .forced) return true;
    if (transa == .no_trans and transb == .no_trans) return useExpandedComplexF32Real(m, n, k);

    // The padded 128x64 expanded-real leaf was tuned for AMX. On x86 a
    // 32x32 output would compute four times its useful real output area.
    // Let compact 3M handle these transposed fringe tiles instead.
    if (builtin.target.cpu.arch == .x86_64 and (m < 64 or n < 64)) return false;

    const work = m *| n *| k;
    return m <= 64 and n <= 64 and k >= 128 and k <= 256 and work >= 128 * 1024;
}

fn expandedComplexF64Feasible(policy: ComplexExecutionPolicy, transa: Order, transb: Order, m: usize, n: usize, k: usize, alpha: ComplexF64, beta: ComplexF64) bool {
    if (transa != .no_trans or transb != .no_trans) return false;
    if (!isOne(ComplexF64, alpha) or !isZero(ComplexF64, beta)) return false;
    return policy == .forced or useExpandedComplexF64Real(m, n, k);
}

fn threeMComplexF32Feasible(policy: ComplexExecutionPolicy, transa: Order, transb: Order, m: usize, n: usize, k: usize, _: ComplexF32, _: ComplexF32) bool {
    if (policy == .forced) return true;
    if (m == 1 or n == 1) {
        const row_edge = m == 1 and transa != .no_trans and transb == .no_trans;
        const column_edge = n == 1 and transa == .no_trans and transb != .no_trans;
        if (!row_edge and !column_edge) return false;
    }
    return m *| n *| k >= 128 * 1024;
}

fn threeMComplexF64Feasible(policy: ComplexExecutionPolicy, transa: Order, transb: Order, m: usize, n: usize, k: usize, _: ComplexF64, _: ComplexF64) bool {
    if (policy == .forced) return true;
    if ((m == 1 or n == 1) and !(n == 1 and transa == .no_trans and transb != .no_trans)) return false;
    return m *| n *| k >= 128 * 1024;
}

noinline fn gemmComplexF32ViaExpandedRealWorkspacePaddedSmall(resources: CallResources, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, c: [*]ComplexF32, ldc: BlasInt, workspace: []f32) void {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);

    // The real planner's regular 128x64 AMX tile is much faster than its
    // 2*m by n fringe path for the small non-NN complex shapes routed here.
    // Keep the logical real/imaginary rows contiguous and initialize only
    // the discarded padding rows/columns.
    const m_valid = 2 * m;
    const m_compute = 128;
    const n_compute = 64;
    const k2 = 2 * k;
    const a2_len = m_compute * k2;
    const b2_len = k2 * n_compute;
    const c2_len = m_compute * n_compute;
    var workspace_offset: usize = 0;
    const a2 = takeWorkspace(f32, workspace, &workspace_offset, a2_len);
    const b2 = takeWorkspace(f32, workspace, &workspace_offset, b2_len);
    const c2 = takeWorkspace(f32, workspace, &workspace_offset, c2_len);
    for (0..k2) |p| @memset(a2[p * m_compute + m_valid .. (p + 1) * m_compute], 0);
    @memset(b2[n * k2 .. n_compute * k2], 0);

    for (0..k) |p| {
        const p_lo = p * m_compute;
        const p_hi = (k + p) * m_compute;
        var i: usize = 0;
        if (transa == .no_trans) {
            while (i + 4 <= m) : (i += 4) {
                const value = loadC32x4(a, lda, i, p);
                storeF32x4(a2, p_lo + i, value.re);
                storeF32x4(a2, p_lo + m + i, value.im);
                storeF32x4(a2, p_hi + i, -value.im);
                storeF32x4(a2, p_hi + m + i, value.re);
            }
        }
        while (i < m) : (i += 1) {
            const value = complexOperandValue(ComplexF32, transa, a, lda, i, p);
            a2[p_lo + i] = value.re;
            a2[p_lo + m + i] = value.im;
            a2[p_hi + i] = -value.im;
            a2[p_hi + m + i] = value.re;
        }
    }
    for (0..n) |j| {
        const j_base = j * k2;
        var p: usize = 0;
        if (transb == .no_trans) {
            while (p + 4 <= k) : (p += 4) {
                const value = loadC32x4(b, ldb, p, j);
                storeF32x4(b2, j_base + p, value.re);
                storeF32x4(b2, j_base + k + p, value.im);
            }
        }
        while (p < k) : (p += 1) {
            const value = complexOperandValue(ComplexF32, transb, b, ldb, p, j);
            b2[j_base + p] = value.re;
            b2[j_base + k + p] = value.im;
        }
    }

    const m_compute_i: BlasInt = @intCast(m_compute);
    const n_compute_i: BlasInt = @intCast(n_compute);
    const k2_i: BlasInt = @intCast(k2);
    const m_compute_ld: BlasInt = @intCast(m_compute);
    const k2_ld: BlasInt = @intCast(k2);
    gemmNoTransRealWithResources(f32, resources, m_compute_i, n_compute_i, k2_i, 1, a2.ptr, m_compute_ld, b2.ptr, k2_ld, 0, c2.ptr, m_compute_ld);

    for (0..n) |j| {
        const base = j * m_compute;
        var i: usize = 0;
        while (i + 4 <= m) : (i += 4) {
            storeC32x4(c, ldc, i, j, .{ .re = loadF32x4(c2, base + i), .im = loadF32x4(c2, base + m + i) });
        }
        while (i < m) : (i += 1) {
            c[matIndex(ldc, i, j)] = .{ .re = c2[base + i], .im = c2[base + m + i] };
        }
    }
}

fn gemmComplexF32ViaExpandedRealWorkspace(resources: CallResources, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, c: [*]ComplexF32, ldc: BlasInt, workspace: []f32) void {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);

    const m2 = 2 * m;
    const k2 = 2 * k;
    const a2_len = m2 * k2;
    const b2_len = k2 * n;
    const c2_len = m2 * n;
    var workspace_offset: usize = 0;
    const a2 = takeWorkspace(f32, workspace, &workspace_offset, a2_len);
    const b2 = takeWorkspace(f32, workspace, &workspace_offset, b2_len);
    const c2 = takeWorkspace(f32, workspace, &workspace_offset, c2_len);

    for (0..k) |p| {
        const p_lo = p * m2;
        const p_hi = (k + p) * m2;
        var i: usize = 0;
        if (transa == .no_trans) {
            while (i + 4 <= m) : (i += 4) {
                const value = loadC32x4(a, lda, i, p);
                storeF32x4(a2, p_lo + i, value.re);
                storeF32x4(a2, p_lo + m + i, value.im);
                storeF32x4(a2, p_hi + i, -value.im);
                storeF32x4(a2, p_hi + m + i, value.re);
            }
        }
        while (i < m) : (i += 1) {
            const value = complexOperandValue(ComplexF32, transa, a, lda, i, p);
            a2[p_lo + i] = value.re;
            a2[p_lo + m + i] = value.im;
            a2[p_hi + i] = -value.im;
            a2[p_hi + m + i] = value.re;
        }
    }
    for (0..n) |j| {
        const j_base = j * k2;
        var p: usize = 0;
        if (transb == .no_trans) {
            while (p + 4 <= k) : (p += 4) {
                const value = loadC32x4(b, ldb, p, j);
                storeF32x4(b2, j_base + p, value.re);
                storeF32x4(b2, j_base + k + p, value.im);
            }
        }
        while (p < k) : (p += 1) {
            const value = complexOperandValue(ComplexF32, transb, b, ldb, p, j);
            b2[j_base + p] = value.re;
            b2[j_base + k + p] = value.im;
        }
    }

    const m2_i: BlasInt = @intCast(m2);
    const k2_i: BlasInt = @intCast(k2);
    const m2_ld: BlasInt = @intCast(m2);
    const k2_ld: BlasInt = @intCast(k2);
    gemmNoTransRealWithResources(f32, resources, m2_i, n_, k2_i, 1, a2.ptr, m2_ld, b2.ptr, k2_ld, 0, c2.ptr, m2_ld);

    for (0..n) |j| {
        const base = j * m2;
        var i: usize = 0;
        while (i + 4 <= m) : (i += 4) {
            storeC32x4(c, ldc, i, j, .{ .re = loadF32x4(c2, base + i), .im = loadF32x4(c2, base + m + i) });
        }
        while (i < m) : (i += 1) {
            c[matIndex(ldc, i, j)] = .{ .re = c2[base + i], .im = c2[base + m + i] };
        }
    }
}

fn tryGemmComplexF32ViaExpandedReal(resources: CallResources, policy: ComplexExecutionPolicy, workspace_available: bool, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF32, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, beta: ComplexF32, c: [*]ComplexF32, ldc: BlasInt) bool {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    if (!expandedComplexF32Feasible(policy, transa, transb, m, n, k, alpha, beta)) return false;
    if (!workspace_available) return false;

    const pad_small_non_nn = (transa != .no_trans or transb != .no_trans) and m <= 64 and n <= 64 and (m < 64 or n < 64);
    const m2 = if (pad_small_non_nn) @as(usize, 128) else 2 * m;
    const n_compute = if (pad_small_non_nn) @as(usize, 64) else n;
    const workspace_len = m2 * (2 * k) + (2 * k) * n_compute + m2 * n_compute;
    const workspace = acquireComplexWorkspace(f32, resources, workspace_len) orelse return false;
    defer workspace.deinit();
    if (pad_small_non_nn) {
        gemmComplexF32ViaExpandedRealWorkspacePaddedSmall(resources, transa, transb, m_, n_, k_, a, lda, b, ldb, c, ldc, workspace.data);
    } else {
        gemmComplexF32ViaExpandedRealWorkspace(resources, transa, transb, m_, n_, k_, a, lda, b, ldb, c, ldc, workspace.data);
    }
    return true;
}

inline fn complexOperandValue(comptime T: type, trans: Order, matrix: [*]const T, ld: BlasInt, row: usize, col: usize) T {
    const value = switch (trans) {
        .no_trans => matrix[matIndex(ld, row, col)],
        .trans, .conj_trans => matrix[matIndex(ld, col, row)],
    };
    return if (trans == .conj_trans) .{ .re = value.re, .im = -value.im } else value;
}

inline fn materializeComplexF32TransposedB4x4(transb: Order, n: usize, k: usize, b: [*]const ComplexF32, ldb: BlasInt, br: []f32, bi: []f32, bp: []f32) void {
    var j: usize = 0;
    while (j + 4 <= n) : (j += 4) {
        var p: usize = 0;
        while (p + 4 <= k) : (p += 4) {
            const v0 = loadC32x4(b, ldb, j, p + 0);
            const v1 = loadC32x4(b, ldb, j, p + 1);
            const v2 = loadC32x4(b, ldb, j, p + 2);
            const v3 = loadC32x4(b, ldb, j, p + 3);
            const re = transposeF32x4(v0.re, v1.re, v2.re, v3.re);
            var im = transposeF32x4(v0.im, v1.im, v2.im, v3.im);
            if (transb == .conj_trans) {
                inline for (0..4) |lane| im[lane] = -im[lane];
            }
            inline for (0..4) |lane| {
                const idx = p + (j + lane) * k;
                storeF32x4(br, idx, re[lane]);
                storeF32x4(bi, idx, im[lane]);
                storeF32x4(bp, idx, re[lane] + im[lane]);
            }
        }
        while (p < k) : (p += 1) {
            inline for (0..4) |lane| {
                const jj = j + lane;
                const value = complexOperandValue(ComplexF32, transb, b, ldb, p, jj);
                const idx = p + jj * k;
                br[idx] = value.re;
                bi[idx] = value.im;
                bp[idx] = value.re + value.im;
            }
        }
    }
    while (j < n) : (j += 1) {
        for (0..k) |p| {
            const value = complexOperandValue(ComplexF32, transb, b, ldb, p, j);
            const idx = p + j * k;
            br[idx] = value.re;
            bi[idx] = value.im;
            bp[idx] = value.re + value.im;
        }
    }
}

fn packThreeA32(transa: Order, m: usize, k: usize, a: [*]const ComplexF32, lda: BlasInt, m_compute: usize, ar: []f32, ai: []f32, am: []f32) void {
    if (m_compute > m) {
        for (0..k) |p| {
            const pad_start = p * m_compute + m;
            const pad_end = (p + 1) * m_compute;
            @memset(ar[pad_start..pad_end], 0);
            @memset(ai[pad_start..pad_end], 0);
            @memset(am[pad_start..pad_end], 0);
        }
    }

    if (transa != .no_trans and (m_compute > m or m >= 256 or k >= 512)) {
        var p: usize = 0;
        while (p + 4 <= k) : (p += 4) {
            var i: usize = 0;
            while (i + 4 <= m) : (i += 4) {
                const v0 = loadC32x4(a, lda, p, i + 0);
                const v1 = loadC32x4(a, lda, p, i + 1);
                const v2 = loadC32x4(a, lda, p, i + 2);
                const v3 = loadC32x4(a, lda, p, i + 3);
                const re = transposeF32x4(v0.re, v1.re, v2.re, v3.re);
                var im = transposeF32x4(v0.im, v1.im, v2.im, v3.im);
                if (transa == .conj_trans) {
                    inline for (0..4) |lane| im[lane] = -im[lane];
                }
                inline for (0..4) |lane| {
                    const idx = i + (p + lane) * m_compute;
                    storeF32x4(ar, idx, re[lane]);
                    storeF32x4(ai, idx, re[lane] + im[lane]);
                    storeF32x4(am, idx, im[lane] - re[lane]);
                }
            }
            while (i < m) : (i += 1) {
                inline for (0..4) |lane| {
                    const pp = p + lane;
                    const value = complexOperandValue(ComplexF32, transa, a, lda, i, pp);
                    const idx = i + pp * m_compute;
                    ar[idx] = value.re;
                    ai[idx] = value.re + value.im;
                    am[idx] = value.im - value.re;
                }
            }
        }
        while (p < k) : (p += 1) {
            for (0..m) |i| {
                const value = complexOperandValue(ComplexF32, transa, a, lda, i, p);
                const idx = i + p * m_compute;
                ar[idx] = value.re;
                ai[idx] = value.re + value.im;
                am[idx] = value.im - value.re;
            }
        }
    } else {
        for (0..k) |p| {
            var i: usize = 0;
            if (transa == .no_trans) {
                while (i + 4 <= m) : (i += 4) {
                    const value = loadC32x4(a, lda, i, p);
                    const idx = i + p * m_compute;
                    storeF32x4(ar, idx, value.re);
                    storeF32x4(ai, idx, value.re + value.im);
                    storeF32x4(am, idx, value.im - value.re);
                }
            }
            while (i < m) : (i += 1) {
                const value = complexOperandValue(ComplexF32, transa, a, lda, i, p);
                const idx = i + p * m_compute;
                ar[idx] = value.re;
                ai[idx] = value.re + value.im;
                am[idx] = value.im - value.re;
            }
        }
    }
}

fn packThreeB32(transb: Order, n: usize, k: usize, b: [*]const ComplexF32, ldb: BlasInt, br: []f32, bi: []f32, bp: []f32, tiled: bool) void {
    if (transb != .no_trans and tiled) {
        materializeComplexF32TransposedB4x4(transb, n, k, b, ldb, br, bi, bp);
    } else {
        for (0..n) |j| {
            var p: usize = 0;
            if (transb == .no_trans) {
                while (p + 4 <= k) : (p += 4) {
                    const value = loadC32x4(b, ldb, p, j);
                    const idx = p + j * k;
                    storeF32x4(br, idx, value.re);
                    storeF32x4(bi, idx, value.im);
                    storeF32x4(bp, idx, value.re + value.im);
                }
            }
            while (p < k) : (p += 1) {
                const value = complexOperandValue(ComplexF32, transb, b, ldb, p, j);
                const idx = p + j * k;
                br[idx] = value.re;
                bi[idx] = value.im;
                bp[idx] = value.re + value.im;
            }
        }
    }
}

fn packThreeA64(transa: Order, m: usize, k: usize, a: [*]const ComplexF64, lda: BlasInt, m_compute: usize, ar: []f64, ai: []f64, am: []f64) void {
    if (m_compute > m) {
        for (0..k) |p| {
            const pad_start = p * m_compute + m;
            const pad_end = (p + 1) * m_compute;
            @memset(ar[pad_start..pad_end], 0);
            @memset(ai[pad_start..pad_end], 0);
            @memset(am[pad_start..pad_end], 0);
        }
    }

    if (transa == .no_trans) {
        for (0..k) |p| {
            var i: usize = 0;
            while (i + 2 <= m) : (i += 2) {
                const value = loadC64x2(a, lda, i, p);
                const idx = i + p * m_compute;
                storeF64x2(ar, idx, value.re);
                storeF64x2(ai, idx, value.re + value.im);
                storeF64x2(am, idx, value.im - value.re);
            }
            while (i < m) : (i += 1) {
                const value = a[matIndex(lda, i, p)];
                const idx = i + p * m_compute;
                ar[idx] = value.re;
                ai[idx] = value.re + value.im;
                am[idx] = value.im - value.re;
            }
        }
    } else {
        var p: usize = 0;
        while (p + 2 <= k) : (p += 2) {
            var i: usize = 0;
            while (i + 2 <= m) : (i += 2) {
                const v0 = loadC64x2(a, lda, p, i + 0);
                const v1 = loadC64x2(a, lda, p, i + 1);
                const re = transposeF64x2(v0.re, v1.re);
                var im = transposeF64x2(v0.im, v1.im);
                if (transa == .conj_trans) {
                    im[0] = -im[0];
                    im[1] = -im[1];
                }
                inline for (0..2) |lane| {
                    const idx = i + (p + lane) * m_compute;
                    storeF64x2(ar, idx, re[lane]);
                    storeF64x2(ai, idx, re[lane] + im[lane]);
                    storeF64x2(am, idx, im[lane] - re[lane]);
                }
            }
            while (i < m) : (i += 1) {
                inline for (0..2) |lane| {
                    const pp = p + lane;
                    const value = complexOperandValue(ComplexF64, transa, a, lda, i, pp);
                    const idx = i + pp * m_compute;
                    ar[idx] = value.re;
                    ai[idx] = value.re + value.im;
                    am[idx] = value.im - value.re;
                }
            }
        }
        while (p < k) : (p += 1) {
            for (0..m) |i| {
                const value = complexOperandValue(ComplexF64, transa, a, lda, i, p);
                const idx = i + p * m_compute;
                ar[idx] = value.re;
                ai[idx] = value.re + value.im;
                am[idx] = value.im - value.re;
            }
        }
    }
}

fn packThreeB64(transb: Order, n: usize, k: usize, b: [*]const ComplexF64, ldb: BlasInt, br: []f64, bi: []f64, bp: []f64) void {
    if (transb == .no_trans) {
        for (0..n) |j| {
            var p: usize = 0;
            while (p + 2 <= k) : (p += 2) {
                const value = loadC64x2(b, ldb, p, j);
                const idx = p + j * k;
                storeF64x2(br, idx, value.re);
                storeF64x2(bi, idx, value.im);
                storeF64x2(bp, idx, value.re + value.im);
            }
            while (p < k) : (p += 1) {
                const value = b[matIndex(ldb, p, j)];
                const idx = p + j * k;
                br[idx] = value.re;
                bi[idx] = value.im;
                bp[idx] = value.re + value.im;
            }
        }
    } else {
        var j: usize = 0;
        while (j + 2 <= n) : (j += 2) {
            var p: usize = 0;
            while (p + 2 <= k) : (p += 2) {
                const v0 = loadC64x2(b, ldb, j, p + 0);
                const v1 = loadC64x2(b, ldb, j, p + 1);
                const re = transposeF64x2(v0.re, v1.re);
                var im = transposeF64x2(v0.im, v1.im);
                if (transb == .conj_trans) {
                    im[0] = -im[0];
                    im[1] = -im[1];
                }
                inline for (0..2) |lane| {
                    const idx = p + (j + lane) * k;
                    storeF64x2(br, idx, re[lane]);
                    storeF64x2(bi, idx, im[lane]);
                    storeF64x2(bp, idx, re[lane] + im[lane]);
                }
            }
            while (p < k) : (p += 1) {
                inline for (0..2) |lane| {
                    const jj = j + lane;
                    const value = complexOperandValue(ComplexF64, transb, b, ldb, p, jj);
                    const idx = p + jj * k;
                    br[idx] = value.re;
                    bi[idx] = value.im;
                    bp[idx] = value.re + value.im;
                }
            }
        }
        while (j < n) : (j += 1) {
            for (0..k) |p| {
                const value = complexOperandValue(ComplexF64, transb, b, ldb, p, j);
                const idx = p + j * k;
                br[idx] = value.re;
                bi[idx] = value.im;
                bp[idx] = value.re + value.im;
            }
        }
    }
}

fn ThreePackTask(comptime T: type) type {
    const R = if (T == ComplexF32) f32 else f64;
    return struct {
        is_a: bool,
        trans: Order,
        m: usize,
        n: usize,
        k: usize,
        stride: usize,
        input: [*]const T,
        ld: BlasInt,
        first: usize,
        end: usize,
        p0: []R,
        p1: []R,
        p2: []R,
    };
}

fn runThreePack(comptime T: type, raw: *const anyopaque, index: usize) void {
    const tasks: [*]const ThreePackTask(T) = @ptrCast(@alignCast(raw));
    const task = tasks[index];
    const count = task.end - task.first;
    const input = task.input + if (task.trans == .no_trans) task.first * toUsize(task.ld) else task.first;
    if (task.is_a) {
        if (T == ComplexF32) packThreeA32(task.trans, task.m, count, input, task.ld, task.stride, task.p0, task.p1, task.p2) else packThreeA64(task.trans, task.m, count, input, task.ld, task.stride, task.p0, task.p1, task.p2);
    } else {
        if (T == ComplexF32) packThreeB32(task.trans, count, task.k, input, task.ld, task.p0, task.p1, task.p2, true) else packThreeB64(task.trans, count, task.k, input, task.ld, task.p0, task.p1, task.p2);
    }
}
fn runThreePack32(raw: *const anyopaque, index: usize) void {
    runThreePack(ComplexF32, raw, index);
}
fn runThreePack64(raw: *const anyopaque, index: usize) void {
    runThreePack(ComplexF64, raw, index);
}

fn parallelThreePack(comptime T: type, resources: CallResources, ta: Order, tb: Order, m: usize, n: usize, k: usize, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, stride: usize, ar: anytype, ai: @TypeOf(ar), am: @TypeOf(ar), br: @TypeOf(ar), bi: @TypeOf(ar), bp: @TypeOf(ar)) bool {
    if (comptime builtin.target.cpu.arch != .x86_64) return false;
    if (m < 256 or n < 256 or k < 256 or resources.maxThreads() <= 1) return false;
    const count = @min(resources.maxThreads(), 16);
    const acount = count / 2;
    const bcount = count - acount;
    var tasks: [16]ThreePackTask(T) = undefined;
    for (0..acount) |i| {
        const first = i * k / acount;
        const end = (i + 1) * k / acount;
        tasks[i] = .{ .is_a = true, .trans = ta, .m = m, .n = n, .k = k, .stride = stride, .input = a, .ld = lda, .first = first, .end = end, .p0 = ar[first * stride .. end * stride], .p1 = ai[first * stride .. end * stride], .p2 = am[first * stride .. end * stride] };
    }
    for (0..bcount) |i| {
        const first = i * n / bcount;
        const end = (i + 1) * n / bcount;
        tasks[acount + i] = .{ .is_a = false, .trans = tb, .m = m, .n = n, .k = k, .stride = stride, .input = b, .ld = ldb, .first = first, .end = end, .p0 = br[first * k .. end * k], .p1 = bi[first * k .. end * k], .p2 = bp[first * k .. end * k] };
    }
    return resources.runLowLatency(if (T == ComplexF32) runThreePack32 else runThreePack64, @ptrCast(&tasks), count);
}

fn mergeThree32(alpha: ComplexF32, beta: ComplexF32, m: usize, n: usize, m_compute: usize, c: [*]ComplexF32, ldc: BlasInt, cr: []f32, ci: []f32, tmp: []f32) void {
    for (0..n) |j| {
        var i: usize = 0;
        while (i + 4 <= m) : (i += 4) {
            const src = i + j * m_compute;
            const crv = loadF32x4(cr, src);
            const acc = C32x4{ .re = crv - loadF32x4(tmp, src), .im = crv + loadF32x4(ci, src) };
            storeC32x4(c, ldc, i, j, finishC32x4(alpha, beta, c, ldc, i, j, acc));
        }
        while (i < m) : (i += 1) {
            const src = i + j * m_compute;
            const idx = matIndex(ldc, i, j);
            const acc = ComplexF32{ .re = cr[src] - tmp[src], .im = cr[src] + ci[src] };
            c[idx] = add(ComplexF32, mul(ComplexF32, alpha, acc), if (isZero(ComplexF32, beta)) zero(ComplexF32) else mul(ComplexF32, beta, c[idx]));
        }
    }
}

fn mergeThree64(alpha: ComplexF64, beta: ComplexF64, m: usize, n: usize, m_compute: usize, c: [*]ComplexF64, ldc: BlasInt, cr: []f64, ci: []f64, tmp: []f64) void {
    for (0..n) |j| {
        var i: usize = 0;
        while (i + 2 <= m) : (i += 2) {
            const src = i + j * m_compute;
            const crv = loadF64x2(cr, src);
            const acc = C64x2{ .re = crv - loadF64x2(tmp, src), .im = crv + loadF64x2(ci, src) };
            storeC64x2(c, ldc, i, j, finishC64x2(alpha, beta, c, ldc, i, j, acc));
        }
        while (i < m) : (i += 1) {
            const src = i + j * m_compute;
            const idx = matIndex(ldc, i, j);
            const acc = ComplexF64{ .re = cr[src] - tmp[src], .im = cr[src] + ci[src] };
            c[idx] = add(ComplexF64, mul(ComplexF64, alpha, acc), if (isZero(ComplexF64, beta)) zero(ComplexF64) else mul(ComplexF64, beta, c[idx]));
        }
    }
}

fn ThreeMergeTask(comptime T: type) type {
    const R = if (T == ComplexF32) f32 else f64;
    return struct { alpha: T, beta: T, m: usize, n: usize, stride: usize, c: [*]T, ldc: BlasInt, cr: []R, ci: []R, tmp: []R };
}
fn runThreeMerge(comptime T: type, raw: *const anyopaque, index: usize) void {
    const tasks: [*]const ThreeMergeTask(T) = @ptrCast(@alignCast(raw));
    const t = tasks[index];
    if (T == ComplexF32) mergeThree32(t.alpha, t.beta, t.m, t.n, t.stride, t.c, t.ldc, t.cr, t.ci, t.tmp) else mergeThree64(t.alpha, t.beta, t.m, t.n, t.stride, t.c, t.ldc, t.cr, t.ci, t.tmp);
}
fn runThreeMerge32(raw: *const anyopaque, index: usize) void {
    runThreeMerge(ComplexF32, raw, index);
}
fn runThreeMerge64(raw: *const anyopaque, index: usize) void {
    runThreeMerge(ComplexF64, raw, index);
}
fn parallelThreeMerge(comptime T: type, resources: CallResources, alpha: T, beta: T, m: usize, n: usize, stride: usize, c: [*]T, ldc: BlasInt, cr: anytype, ci: @TypeOf(cr), tmp: @TypeOf(cr)) bool {
    if (comptime builtin.target.cpu.arch != .x86_64) return false;
    if (m < 256 or n < 256 or resources.maxThreads() <= 1) return false;
    const count = @min(resources.maxThreads(), 16);
    var tasks: [16]ThreeMergeTask(T) = undefined;
    for (0..count) |i| {
        const first = i * n / count;
        const end = (i + 1) * n / count;
        tasks[i] = .{ .alpha = alpha, .beta = beta, .m = m, .n = end - first, .stride = stride, .c = c + first * toUsize(ldc), .ldc = ldc, .cr = cr[first * stride .. end * stride], .ci = ci[first * stride .. end * stride], .tmp = tmp[first * stride .. end * stride] };
    }
    return resources.runLowLatency(if (T == ComplexF32) runThreeMerge32 else runThreeMerge64, @ptrCast(&tasks), count);
}

fn gemmComplexF32ViaRealBuffers(resources: CallResources, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF32, beta: ComplexF32, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, c: [*]ComplexF32, ldc: BlasInt, m_compute: usize, ar: []f32, ai: []f32, am: []f32, br: []f32, bi: []f32, bp: []f32, cr: []f32, ci: []f32, tmp: []f32) void {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);

    if (!parallelThreePack(ComplexF32, resources, transa, transb, m, n, k, a, lda, b, ldb, m_compute, ar, ai, am, br, bi, bp)) {
        packThreeA32(transa, m, k, a, lda, m_compute, ar, ai, am);
        packThreeB32(transb, n, k, b, ldb, br, bi, bp, m_compute > m or n >= 256 or k >= 512);
    }

    const m_compute_i: BlasInt = @intCast(m_compute);
    const lda_r: BlasInt = @intCast(m_compute);
    const ldb_r: BlasInt = @intCast(k);
    const ldc_r: BlasInt = @intCast(m_compute);
    var parallel_real_products = false;
    if (builtin.target.cpu.arch == .x86_64 and resources.maxThreads() >= 3 and m >= 96 and m <= 192 and n >= 96 and n <= 192 and k >= 96 and k <= 192) {
        const real_tasks = [_]ComplexF32RealGemmTask{
            .{ .resources = resources, .m = m_compute_i, .n = n_, .k = k_, .a = ar.ptr, .lda = lda_r, .b = bp.ptr, .ldb = ldb_r, .c = cr.ptr, .ldc = ldc_r },
            .{ .resources = resources, .m = m_compute_i, .n = n_, .k = k_, .a = ai.ptr, .lda = lda_r, .b = bi.ptr, .ldb = ldb_r, .c = tmp.ptr, .ldc = ldc_r },
            .{ .resources = resources, .m = m_compute_i, .n = n_, .k = k_, .a = am.ptr, .lda = lda_r, .b = br.ptr, .ldb = ldb_r, .c = ci.ptr, .ldc = ldc_r },
        };
        parallel_real_products = resources.runLowLatency(runComplexF32RealGemmTask, @ptrCast(&real_tasks), real_tasks.len);
    }
    if (!parallel_real_products) {
        gemmNoTransRealWithResources(f32, resources, m_compute_i, n_, k_, 1, ar.ptr, lda_r, bp.ptr, ldb_r, 0, cr.ptr, ldc_r);
        gemmNoTransRealWithResources(f32, resources, m_compute_i, n_, k_, 1, ai.ptr, lda_r, bi.ptr, ldb_r, 0, tmp.ptr, ldc_r);
        gemmNoTransRealWithResources(f32, resources, m_compute_i, n_, k_, 1, am.ptr, lda_r, br.ptr, ldb_r, 0, ci.ptr, ldc_r);
    }

    if (!parallelThreeMerge(ComplexF32, resources, alpha, beta, m, n, m_compute, c, ldc, cr, ci, tmp)) {
        mergeThree32(alpha, beta, m, n, m_compute, c, ldc, cr, ci, tmp);
    }
}

fn tryGemmComplexF32ViaReal(resources: CallResources, policy: ComplexExecutionPolicy, workspace_available: bool, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF32, a: [*]const ComplexF32, lda: BlasInt, b: [*]const ComplexF32, ldb: BlasInt, beta: ComplexF32, c: [*]ComplexF32, ldc: BlasInt) bool {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    if (!threeMComplexF32Feasible(policy, transa, transb, m, n, k, alpha, beta)) return false;
    if (!workspace_available) return false;

    const m_compute = complex3mRowCompute(m, n, k);
    const a_len = m_compute * k;
    const b_len = k * n;
    const c_len = m_compute * n;
    const plane_padding = 64;

    const workspace = acquireComplexWorkspace(f32, resources, 3 * a_len + 3 * b_len + 3 * c_len + 8 * plane_padding) orelse return false;
    defer workspace.deinit();
    var workspace_offset: usize = 0;
    const ar = takeWorkspace(f32, workspace.data, &workspace_offset, a_len);
    workspace_offset += plane_padding;
    const ai = takeWorkspace(f32, workspace.data, &workspace_offset, a_len);
    workspace_offset += plane_padding;
    const am = takeWorkspace(f32, workspace.data, &workspace_offset, a_len);
    workspace_offset += plane_padding;
    const br = takeWorkspace(f32, workspace.data, &workspace_offset, b_len);
    workspace_offset += plane_padding;
    const bi = takeWorkspace(f32, workspace.data, &workspace_offset, b_len);
    workspace_offset += plane_padding;
    const bp = takeWorkspace(f32, workspace.data, &workspace_offset, b_len);
    workspace_offset += plane_padding;
    const cr = takeWorkspace(f32, workspace.data, &workspace_offset, c_len);
    workspace_offset += plane_padding;
    const ci = takeWorkspace(f32, workspace.data, &workspace_offset, c_len);
    workspace_offset += plane_padding;
    const tmp = takeWorkspace(f32, workspace.data, &workspace_offset, c_len);
    gemmComplexF32ViaRealBuffers(resources, transa, transb, m_, n_, k_, alpha, beta, a, lda, b, ldb, c, ldc, m_compute, ar, ai, am, br, bi, bp, cr, ci, tmp);
    return true;
}

inline fn loadC64x2(ptr: [*]const ComplexF64, ld: BlasInt, row: usize, col: usize) C64x2 {
    return .{
        .re = .{
            ptr[matIndex(ld, row + 0, col)].re,
            ptr[matIndex(ld, row + 1, col)].re,
        },
        .im = .{
            ptr[matIndex(ld, row + 0, col)].im,
            ptr[matIndex(ld, row + 1, col)].im,
        },
    };
}

inline fn transposeF64x2(v0: F64x2, v1: F64x2) [2]F64x2 {
    return .{
        @shuffle(f64, v0, v1, @Vector(2, i32){ 0, ~@as(i32, 0) }),
        @shuffle(f64, v0, v1, @Vector(2, i32){ 1, ~@as(i32, 1) }),
    };
}

inline fn storeC64x2(ptr: [*]ComplexF64, ld: BlasInt, row: usize, col: usize, value: C64x2) void {
    inline for (0..2) |r| {
        ptr[matIndex(ld, row + r, col)] = .{ .re = value.re[r], .im = value.im[r] };
    }
}

inline fn finishC64x2(alpha: ComplexF64, beta: ComplexF64, c: [*]const ComplexF64, ldc: BlasInt, row: usize, col: usize, acc: C64x2) C64x2 {
    var out = acc;
    if (!isOne(ComplexF64, alpha)) {
        out = .{
            .re = acc.re * @as(F64x2, @splat(alpha.re)) - acc.im * @as(F64x2, @splat(alpha.im)),
            .im = acc.re * @as(F64x2, @splat(alpha.im)) + acc.im * @as(F64x2, @splat(alpha.re)),
        };
    }
    if (!isZero(ComplexF64, beta)) {
        const old = loadC64x2(c, ldc, row, col);
        out.re += old.re * @as(F64x2, @splat(beta.re)) - old.im * @as(F64x2, @splat(beta.im));
        out.im += old.re * @as(F64x2, @splat(beta.im)) + old.im * @as(F64x2, @splat(beta.re));
    }
    return out;
}

fn kernelC64x2xN(comptime tile_n: usize, k: usize, alpha: ComplexF64, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, beta: ComplexF64, c: [*]ComplexF64, ldc: BlasInt, i: usize, j: usize) void {
    const zero_v: F64x2 = @splat(0);
    var acc: [tile_n]C64x2 = @splat(.{ .re = zero_v, .im = zero_v });

    var p: usize = 0;
    while (p < k) : (p += 1) {
        const av = loadC64x2(a, lda, i, p);
        inline for (0..tile_n) |col| {
            const bv = b[matIndex(ldb, p, j + col)];
            acc[col].re = @mulAdd(F64x2, av.re, @as(F64x2, @splat(bv.re)), acc[col].re);
            acc[col].re = @mulAdd(F64x2, -av.im, @as(F64x2, @splat(bv.im)), acc[col].re);
            acc[col].im = @mulAdd(F64x2, av.re, @as(F64x2, @splat(bv.im)), acc[col].im);
            acc[col].im = @mulAdd(F64x2, av.im, @as(F64x2, @splat(bv.re)), acc[col].im);
        }
    }

    inline for (0..tile_n) |col| {
        const out = if (isOne(ComplexF64, alpha) and isZero(ComplexF64, beta)) acc[col] else finishC64x2(alpha, beta, c, ldc, i, j + col, acc[col]);
        storeC64x2(c, ldc, i, j + col, out);
    }
}

fn tailRowsC64(comptime tile_n: usize, m: usize, k: usize, alpha: ComplexF64, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, beta: ComplexF64, c: [*]ComplexF64, ldc: BlasInt, row_start: usize, j: usize) void {
    var tail_i = row_start;
    while (tail_i < m) : (tail_i += 1) {
        inline for (0..tile_n) |col| {
            var sum = zero(ComplexF64);
            for (0..k) |pp| {
                sum = add(ComplexF64, sum, mul(ComplexF64, a[matIndex(lda, tail_i, pp)], b[matIndex(ldb, pp, j + col)]));
            }
            const idxc = matIndex(ldc, tail_i, j + col);
            c[idxc] = add(ComplexF64, mul(ComplexF64, alpha, sum), if (isZero(ComplexF64, beta)) zero(ComplexF64) else mul(ComplexF64, beta, c[idxc]));
        }
    }
}

fn gemmNoTransComplexF64(resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF64, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, beta: ComplexF64, c: [*]ComplexF64, ldc: BlasInt) void {
    if (n_ == 1 and k_ > 0) {
        matrix_vector_ops.gemvWithResources(ComplexF64, resources, .no_trans, m_, k_, alpha, a, lda, b, 1, beta, c, 1);
        return;
    }
    if (m_ == 1 and lda == 1 and ldc == 1 and k_ >= 128) {
        matrix_vector_ops.gemvWithResources(ComplexF64, resources, .trans, k_, n_, alpha, b, ldb, a, 1, beta, c, 1);
        return;
    }
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    var j: usize = 0;
    while (j + 4 <= n) : (j += 4) {
        var i: usize = 0;
        while (i + 2 <= m) : (i += 2) kernelC64x2xN(4, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
        if (i < m) tailRowsC64(4, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
    }
    if (j < n) {
        switch (n - j) {
            1 => {
                var i: usize = 0;
                while (i + 2 <= m) : (i += 2) kernelC64x2xN(1, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
                if (i < m) tailRowsC64(1, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
            },
            2 => {
                var i: usize = 0;
                while (i + 2 <= m) : (i += 2) kernelC64x2xN(2, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
                if (i < m) tailRowsC64(2, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
            },
            3 => {
                var i: usize = 0;
                while (i + 2 <= m) : (i += 2) kernelC64x2xN(3, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
                if (i < m) tailRowsC64(3, m, k, alpha, a, lda, b, ldb, beta, c, ldc, i, j);
            },
            else => unreachable,
        }
    }
}

fn gemmNoTransComplexF64ViaExpandedRealWorkspace(resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, c: [*]ComplexF64, ldc: BlasInt, workspace: []f64) void {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);

    const m2 = 2 * m;
    const k2 = 2 * k;
    const a2_len = m2 * k2;
    const b2_len = k2 * n;
    const c2_len = m2 * n;
    var workspace_offset: usize = 0;
    const a2 = takeWorkspace(f64, workspace, &workspace_offset, a2_len);
    const b2 = takeWorkspace(f64, workspace, &workspace_offset, b2_len);
    const c2 = takeWorkspace(f64, workspace, &workspace_offset, c2_len);

    for (0..k) |p| {
        const p_lo = p * m2;
        const p_hi = (k + p) * m2;
        var i: usize = 0;
        while (i + 2 <= m) : (i += 2) {
            const value = loadC64x2(a, lda, i, p);
            storeF64x2(a2, p_lo + i, value.re);
            storeF64x2(a2, p_lo + m + i, value.im);
            storeF64x2(a2, p_hi + i, -value.im);
            storeF64x2(a2, p_hi + m + i, value.re);
        }
        while (i < m) : (i += 1) {
            const value = a[matIndex(lda, i, p)];
            a2[p_lo + i] = value.re;
            a2[p_lo + m + i] = value.im;
            a2[p_hi + i] = -value.im;
            a2[p_hi + m + i] = value.re;
        }
    }
    for (0..n) |j| {
        const j_base = j * k2;
        var p: usize = 0;
        while (p + 2 <= k) : (p += 2) {
            const value = loadC64x2(b, ldb, p, j);
            storeF64x2(b2, j_base + p, value.re);
            storeF64x2(b2, j_base + k + p, value.im);
        }
        while (p < k) : (p += 1) {
            const value = b[matIndex(ldb, p, j)];
            b2[j_base + p] = value.re;
            b2[j_base + k + p] = value.im;
        }
    }

    const m2_i: BlasInt = @intCast(m2);
    const k2_i: BlasInt = @intCast(k2);
    const m2_ld: BlasInt = @intCast(m2);
    const k2_ld: BlasInt = @intCast(k2);
    gemmNoTransRealWithResources(f64, resources, m2_i, n_, k2_i, 1, a2.ptr, m2_ld, b2.ptr, k2_ld, 0, c2.ptr, m2_ld);

    for (0..n) |j| {
        for (0..m) |i| {
            c[matIndex(ldc, i, j)] = .{ .re = c2[i + j * m2], .im = c2[m + i + j * m2] };
        }
    }
}

fn tryGemmNoTransComplexF64ViaExpandedReal(resources: CallResources, policy: ComplexExecutionPolicy, workspace_available: bool, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF64, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, beta: ComplexF64, c: [*]ComplexF64, ldc: BlasInt) bool {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    if (!expandedComplexF64Feasible(policy, .no_trans, .no_trans, m, n, k, alpha, beta)) return false;
    if (!workspace_available) return false;

    const workspace_len = (2 * m) * (2 * k) + (2 * k) * n + (2 * m) * n;
    const workspace = acquireComplexWorkspace(f64, resources, workspace_len) orelse return false;
    defer workspace.deinit();
    gemmNoTransComplexF64ViaExpandedRealWorkspace(resources, m_, n_, k_, a, lda, b, ldb, c, ldc, workspace.data);
    return true;
}

const ComplexF32RealGemmTask = struct {
    resources: CallResources,
    m: BlasInt,
    n: BlasInt,
    k: BlasInt,
    a: [*]const f32,
    lda: BlasInt,
    b: [*]const f32,
    ldb: BlasInt,
    c: [*]f32,
    ldc: BlasInt,
};

fn runComplexF32RealGemmTask(raw_tasks: *const anyopaque, index: usize) void {
    const tasks: [*]const ComplexF32RealGemmTask = @ptrCast(@alignCast(raw_tasks));
    const task = tasks[index];
    gemmNoTransRealWithResources(f32, task.resources, task.m, task.n, task.k, 1, task.a, task.lda, task.b, task.ldb, 0, task.c, task.ldc);
}

const ComplexF64RealGemmTask = struct {
    resources: CallResources,
    m: BlasInt,
    n: BlasInt,
    k: BlasInt,
    a: [*]const f64,
    lda: BlasInt,
    b: [*]const f64,
    ldb: BlasInt,
    c: [*]f64,
    ldc: BlasInt,
};

fn runComplexF64RealGemmTask(raw_tasks: *const anyopaque, index: usize) void {
    const tasks: [*]const ComplexF64RealGemmTask = @ptrCast(@alignCast(raw_tasks));
    const task = tasks[index];
    gemmNoTransRealWithResources(f64, task.resources, task.m, task.n, task.k, 1, task.a, task.lda, task.b, task.ldb, 0, task.c, task.ldc);
}

fn gemmComplexF64ViaRealBuffers(resources: CallResources, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF64, beta: ComplexF64, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, c: [*]ComplexF64, ldc: BlasInt, m_compute: usize, ar: []f64, ai: []f64, am: []f64, br: []f64, bi: []f64, bp: []f64, cr: []f64, ci: []f64, tmp: []f64) void {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);

    if (!parallelThreePack(ComplexF64, resources, transa, transb, m, n, k, a, lda, b, ldb, m_compute, ar, ai, am, br, bi, bp)) {
        packThreeA64(transa, m, k, a, lda, m_compute, ar, ai, am);
        packThreeB64(transb, n, k, b, ldb, br, bi, bp);
    }

    const m_compute_i: BlasInt = @intCast(m_compute);
    const lda_r: BlasInt = @intCast(m_compute);
    const ldb_r: BlasInt = @intCast(k);
    const ldc_r: BlasInt = @intCast(m_compute);
    var parallel_real_products = false;
    // Keep each real product below the planner's lowest non-vector parallel
    // threshold, including padded rows, so task scheduling cannot change its
    // reduction topology. This experimental range excludes square and skinny GEMM.
    const small_k_min_work: usize = 256 * 1024;
    const single_real_parallel_floor: usize = 96 * 96 * 96;
    const mac_small_k_products = builtin.target.cpu.arch == .aarch64 and builtin.target.os.tag == .macos and
        m >= 96 and m <= 192 and n >= 96 and n <= 192 and k >= 24 and k <= 64 and
        m *| n *| k >= small_k_min_work and m_compute *| n *| k < single_real_parallel_floor and
        resources.maxThreads() >= 3;
    if (mac_small_k_products or (m == 127 and n == 129 and k == 32) or (builtin.target.cpu.arch == .x86_64 and resources.maxThreads() >= 3 and m >= 96 and m <= 192 and n >= 96 and n <= 192 and k >= 96 and k <= 192)) {
        const real_tasks = [_]ComplexF64RealGemmTask{
            .{ .resources = resources, .m = m_compute_i, .n = n_, .k = k_, .a = ar.ptr, .lda = lda_r, .b = bp.ptr, .ldb = ldb_r, .c = cr.ptr, .ldc = ldc_r },
            .{ .resources = resources, .m = m_compute_i, .n = n_, .k = k_, .a = ai.ptr, .lda = lda_r, .b = bi.ptr, .ldb = ldb_r, .c = tmp.ptr, .ldc = ldc_r },
            .{ .resources = resources, .m = m_compute_i, .n = n_, .k = k_, .a = am.ptr, .lda = lda_r, .b = br.ptr, .ldb = ldb_r, .c = ci.ptr, .ldc = ldc_r },
        };
        parallel_real_products = resources.runLowLatency(runComplexF64RealGemmTask, @ptrCast(&real_tasks), real_tasks.len);
    }
    if (!parallel_real_products) {
        gemmNoTransRealWithResources(f64, resources, m_compute_i, n_, k_, 1, ar.ptr, lda_r, bp.ptr, ldb_r, 0, cr.ptr, ldc_r);
        gemmNoTransRealWithResources(f64, resources, m_compute_i, n_, k_, 1, ai.ptr, lda_r, bi.ptr, ldb_r, 0, tmp.ptr, ldc_r);
        gemmNoTransRealWithResources(f64, resources, m_compute_i, n_, k_, 1, am.ptr, lda_r, br.ptr, ldb_r, 0, ci.ptr, ldc_r);
    }

    if (!parallelThreeMerge(ComplexF64, resources, alpha, beta, m, n, m_compute, c, ldc, cr, ci, tmp)) {
        mergeThree64(alpha, beta, m, n, m_compute, c, ldc, cr, ci, tmp);
    }
}

fn tryGemmComplexF64ViaReal(resources: CallResources, policy: ComplexExecutionPolicy, workspace_available: bool, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF64, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, beta: ComplexF64, c: [*]ComplexF64, ldc: BlasInt) bool {
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    if (!threeMComplexF64Feasible(policy, transa, transb, m, n, k, alpha, beta)) return false;
    if (!workspace_available) return false;

    const m_compute = complex3mRowCompute(m, n, k);
    const a_len = m_compute * k;
    const b_len = k * n;
    const c_len = m_compute * n;

    const workspace = acquireComplexWorkspace(f64, resources, 3 * a_len + 3 * b_len + 3 * c_len) orelse return false;
    defer workspace.deinit();
    var workspace_offset: usize = 0;
    const ar = takeWorkspace(f64, workspace.data, &workspace_offset, a_len);
    const ai = takeWorkspace(f64, workspace.data, &workspace_offset, a_len);
    const am = takeWorkspace(f64, workspace.data, &workspace_offset, a_len);
    const br = takeWorkspace(f64, workspace.data, &workspace_offset, b_len);
    const bi = takeWorkspace(f64, workspace.data, &workspace_offset, b_len);
    const bp = takeWorkspace(f64, workspace.data, &workspace_offset, b_len);
    const cr = takeWorkspace(f64, workspace.data, &workspace_offset, c_len);
    const ci = takeWorkspace(f64, workspace.data, &workspace_offset, c_len);
    const tmp = takeWorkspace(f64, workspace.data, &workspace_offset, c_len);
    gemmComplexF64ViaRealBuffers(resources, transa, transb, m_, n_, k_, alpha, beta, a, lda, b, ldb, c, ldc, m_compute, ar, ai, am, br, bi, bp, cr, ci, tmp);
    return true;
}

noinline fn gemmComplexF64PortableMode(comptime transa: Order, comptime transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: ComplexF64, a: [*]const ComplexF64, lda: BlasInt, b: [*]const ComplexF64, ldb: BlasInt, beta: ComplexF64, c: [*]ComplexF64, ldc: BlasInt) void {
    const T = ComplexF64;
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    // Share A loads and adjacent physical B rows without changing each dot product's order.
    if (transb != .no_trans and m == 1) {
        var j: usize = 0;
        while (n - j >= 4) : (j += 4) {
            var sums: [4]T = @splat(zero(T));
            for (0..k) |p| {
                const av = matrixValue(T, transa, a, lda, 0, p);
                inline for (0..4) |lane| {
                    sums[lane] = add(T, sums[lane], mul(T, av, matrixValue(T, transb, b, ldb, p, j + lane)));
                }
            }
            inline for (0..4) |lane| {
                const idxc = matIndex(ldc, 0, j + lane);
                c[idxc] = add(T, mul(T, alpha, sums[lane]), if (isZero(T, beta)) zero(T) else mul(T, beta, c[idxc]));
            }
        }
        while (j < n) : (j += 1) {
            var sum = zero(T);
            for (0..k) |p| sum = add(T, sum, mul(T, matrixValue(T, transa, a, lda, 0, p), matrixValue(T, transb, b, ldb, p, j)));
            const idxc = matIndex(ldc, 0, j);
            c[idxc] = add(T, mul(T, alpha, sum), if (isZero(T, beta)) zero(T) else mul(T, beta, c[idxc]));
        }
        return;
    }
    for (0..n) |j| {
        for (0..m) |i| {
            var sum = zero(T);
            for (0..k) |p| sum = add(T, sum, mul(T, matrixValue(T, transa, a, lda, i, p), matrixValue(T, transb, b, ldb, p, j)));
            const idxc = matIndex(ldc, i, j);
            c[idxc] = add(T, mul(T, alpha, sum), if (isZero(T, beta)) zero(T) else mul(T, beta, c[idxc]));
        }
    }
}

fn gemmComplexPortable(comptime T: type, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    if (T == ComplexF64) {
        switch (transa) {
            .no_trans => switch (transb) {
                .no_trans => return gemmComplexF64PortableMode(.no_trans, .no_trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
                .trans => return gemmComplexF64PortableMode(.no_trans, .trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
                .conj_trans => return gemmComplexF64PortableMode(.no_trans, .conj_trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
            },
            .trans => switch (transb) {
                .no_trans => return gemmComplexF64PortableMode(.trans, .no_trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
                .trans => return gemmComplexF64PortableMode(.trans, .trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
                .conj_trans => return gemmComplexF64PortableMode(.trans, .conj_trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
            },
            .conj_trans => switch (transb) {
                .no_trans => return gemmComplexF64PortableMode(.conj_trans, .no_trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
                .trans => return gemmComplexF64PortableMode(.conj_trans, .trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
                .conj_trans => return gemmComplexF64PortableMode(.conj_trans, .conj_trans, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
            },
        }
    }
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    for (0..n) |j| {
        for (0..m) |i| {
            var sum = zero(T);
            for (0..k) |p| sum = add(T, sum, mul(T, matrixValue(T, transa, a, lda, i, p), matrixValue(T, transb, b, ldb, p, j)));
            const idxc = matIndex(ldc, i, j);
            c[idxc] = add(T, mul(T, alpha, sum), if (isZero(T, beta)) zero(T) else mul(T, beta, c[idxc]));
        }
    }
}

fn gemmComplexVectorEdge(comptime T: type, resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) bool {
    if (n_ == 1) {
        matrix_vector_ops.gemvWithResources(T, resources, .no_trans, m_, k_, alpha, a, lda, b, 1, beta, c, 1);
        return true;
    }
    if (m_ == 1) {
        matrix_vector_ops.gemvWithResources(T, resources, .trans, k_, n_, alpha, b, ldb, a, lda, beta, c, ldc);
        return true;
    }
    return false;
}

fn preferredComplexKernel(comptime T: type, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, beta: T) gemm_catalog.ComplexKernelId {
    if (T != ComplexF32 and T != ComplexF64) @compileError("complex GEMM selection requires a complex scalar type");
    const portable: gemm_catalog.ComplexKernelId = if (T == ComplexF32) .portable_c32 else .portable_c64;
    if (m_ <= 0 or n_ <= 0 or k_ <= 0 or isZero(T, alpha)) return portable;

    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    const no_trans = transa == .no_trans and transb == .no_trans;
    if (no_trans and (m == 1 or n == 1) and k >= 128) {
        return if (T == ComplexF32) .vector_edge_c32 else .vector_edge_c64;
    }
    if (T == ComplexF32) {
        if (expandedComplexF32Feasible(.tuned, transa, transb, m, n, k, alpha, beta)) return .expanded_real_c32;
        if (threeMComplexF32Feasible(.tuned, transa, transb, m, n, k, alpha, beta)) return .three_m_c32;
        return if (no_trans) .compact_c32 else .portable_c32;
    }
    if (expandedComplexF64Feasible(.tuned, transa, transb, m, n, k, alpha, beta)) return .expanded_real_c64;
    if (threeMComplexF64Feasible(.tuned, transa, transb, m, n, k, alpha, beta)) return .three_m_c64;
    return if (no_trans) .compact_c64 else .portable_c64;
}

/// Returns the allocation-free, deterministic default complex GEMM choice.
/// Runtime workspace acquisition can still cause a whole-operation fallback.
pub fn selectComplexKernel(comptime T: type, transa: Order, transb: Order, m: BlasInt, n: BlasInt, k: BlasInt, alpha: T, beta: T) gemm_catalog.ComplexKernelId {
    return preferredComplexKernel(T, transa, transb, m, n, k, alpha, beta);
}

pub const ComplexExecutorRoute = enum {
    portable,
    compact,
    vector_edge,
    three_m,
    expanded_real,
};

/// Single typed authority used by both production execution and the registry
/// completeness snapshot. Adding a stable complex kernel ID without an actual
/// route makes this exhaustive switch fail to compile.
pub fn complexExecutorRoute(kernel: gemm_catalog.ComplexKernelId) ComplexExecutorRoute {
    return switch (kernel) {
        .portable_c32, .portable_c64 => .portable,
        .compact_c32, .compact_c64 => .compact,
        .vector_edge_c32, .vector_edge_c64 => .vector_edge,
        .three_m_c32, .three_m_c64 => .three_m,
        .expanded_real_c32, .expanded_real_c64 => .expanded_real,
    };
}

pub fn complexExecutorRouteMatchesDescriptor(kernel: gemm_catalog.ComplexKernelId, route: ComplexExecutorRoute) bool {
    const descriptor = gemm_catalog.complexDescriptorForKernel(kernel) orelse return false;
    const expected_scalar: gemm_catalog.ScalarKind = switch (kernel) {
        .portable_c32, .compact_c32, .vector_edge_c32, .three_m_c32, .expanded_real_c32 => .complex_f32,
        .portable_c64, .compact_c64, .vector_edge_c64, .three_m_c64, .expanded_real_c64 => .complex_f64,
    };
    const expected_route: ComplexExecutorRoute = switch (descriptor.family) {
        .portable => .portable,
        .compact => .compact,
        .vector_edge => .vector_edge,
        .three_m => .three_m,
        .expanded_real => .expanded_real,
    };
    return descriptor.scalar == expected_scalar and route == expected_route;
}

pub fn hasComplexExecutorMapping(kernel: gemm_catalog.ComplexKernelId) bool {
    return complexExecutorRouteMatchesDescriptor(kernel, complexExecutorRoute(kernel));
}

fn tryExecuteComplexKernel(comptime T: type, resources: CallResources, kernel: gemm_catalog.ComplexKernelId, policy: ComplexExecutionPolicy, options: ComplexExecutionOptions, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) bool {
    const descriptor = gemm_catalog.complexDescriptorForKernel(kernel) orelse return false;
    if (descriptor.scalar != gemm_catalog.contractScalarKind(T)) return false;

    return switch (complexExecutorRoute(kernel)) {
        .portable => portable: {
            gemmComplexPortable(T, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
            break :portable true;
        },
        .compact => compact: {
            if (transa != .no_trans or transb != .no_trans) break :compact false;
            if (T == ComplexF32) {
                gemmNoTransComplexF32(resources, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
            } else {
                gemmNoTransComplexF64(resources, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
            }
            break :compact true;
        },
        .vector_edge => vector_edge: {
            if (transa != .no_trans or transb != .no_trans) break :vector_edge false;
            break :vector_edge gemmComplexVectorEdge(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
        },
        .three_m => if (T == ComplexF32)
            tryGemmComplexF32ViaReal(resources, policy, options.workspace_available, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc)
        else
            tryGemmComplexF64ViaReal(resources, policy, options.workspace_available, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc),
        .expanded_real => if (T == ComplexF32)
            tryGemmComplexF32ViaExpandedReal(resources, policy, options.workspace_available, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc)
        else if (transa == .no_trans and transb == .no_trans)
            tryGemmNoTransComplexF64ViaExpandedReal(resources, policy, options.workspace_available, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc)
        else
            false,
    };
}

fn executeComplexKernelWithFallback(comptime T: type, resources: CallResources, requested: gemm_catalog.ComplexKernelId, policy: ComplexExecutionPolicy, options: ComplexExecutionOptions, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) ComplexExecutionResult {
    if (T != ComplexF32 and T != ComplexF64) @compileError("complex GEMM execution requires a complex scalar type");
    if (m_ <= 0 or n_ <= 0 or k_ < 0) return .{ .requested = requested, .executed = null, .fallback_count = 0 };
    const requested_descriptor = gemm_catalog.complexDescriptorForKernel(requested) orelse
        return .{ .requested = requested, .executed = null, .fallback_count = 0 };
    if (requested_descriptor.scalar != gemm_catalog.contractScalarKind(T)) {
        return .{ .requested = requested, .executed = null, .fallback_count = 0 };
    }

    var current = requested;
    var fallback_count: usize = 0;
    while (fallback_count <= gemm_catalog.complex_registry.len) : (fallback_count += 1) {
        if (tryExecuteComplexKernel(T, resources, current, policy, options, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc)) {
            return .{ .requested = requested, .executed = current, .fallback_count = fallback_count };
        }
        const descriptor = gemm_catalog.complexDescriptorForKernel(current) orelse break;
        current = descriptor.fallback orelse break;
    }
    return .{ .requested = requested, .executed = null, .fallback_count = fallback_count };
}

/// Executes a stable complex GEMM kernel ID.  Forced execution bypasses tuning
/// cutoffs but retains hard layout/epilogue requirements and follows the
/// descriptor chain when the requested implementation is infeasible.
pub fn executeForcedComplexKernel(comptime T: type, requested: gemm_catalog.ComplexKernelId, options: ComplexExecutionOptions, transa: Order, transb: Order, m: BlasInt, n: BlasInt, k: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) ComplexExecutionResult {
    return executeComplexKernelWithFallback(T, .legacy_default, requested, .forced, options, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// Internal admitted real GEMM. All synchronous task and scratch use remains
/// borrowed from this Operation until the caller finishes output/copyback.
pub fn gemmRealAdmitted(comptime T: type, operation: *const Operation, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    if (T != f32 and T != f64) @compileError("admitted real GEMM supports f32 and f64");
    _ = operation.borrowedContext();
    gemmWithResources(T, .{ .admitted = operation }, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// Internal admitted complex GEMM. The outer token owns all decomposition,
/// GEMV and Level-1 helper resources until final output/copyback is complete.
pub fn gemmComplexAdmitted(comptime T: type, operation: *const Operation, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    if (T != ComplexF32 and T != ComplexF64) @compileError("admitted complex GEMM requires a complex scalar type");
    _ = operation.borrowedContext();
    gemmWithResources(T, .{ .admitted = operation }, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// Legacy internal bridge without another admission. Only explicit no-token
/// callers retain the default executor and existing TLS allocation policy.
pub fn gemm(comptime T: type, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    gemmWithResources(T, .legacy_default, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
}

pub fn gemmWithResources(comptime T: type, resources: CallResources, transa: Order, transb: Order, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    if (m_ <= 0 or n_ <= 0) return;
    if ((T == f32 or T == f64) and transa == .no_trans and transb == .no_trans) {
        gemmNoTransRealWithResources(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    if ((T == f32 or T == f64) and transa == .no_trans and transb == .trans) {
        if (tryGemmNoTransTransposedBReal(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc)) return;
    }
    if ((T == f32 or T == f64) and transa == .trans and (transb == .no_trans or transb == .trans)) {
        if (tryGemmTransposedAReal(T, resources, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc)) return;
    }
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    if (k == 0 or isZero(T, alpha)) {
        scaleMatrixColumns(T, m, n, beta, c, ldc);
        return;
    }
    if (T == ComplexF32 or T == ComplexF64) {
        const requested = preferredComplexKernel(T, transa, transb, m_, n_, k_, alpha, beta);
        const result = executeComplexKernelWithFallback(T, resources, requested, .tuned, .{}, transa, transb, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc);
        std.debug.assert(result.executed != null);
        return;
    }
    for (0..n) |j| {
        for (0..m) |i| {
            var sum = zero(T);
            for (0..k) |p| sum = add(T, sum, mul(T, matrixValue(T, transa, a, lda, i, p), matrixValue(T, transb, b, ldb, p, j)));
            const idxc = matIndex(ldc, i, j);
            c[idxc] = add(T, mul(T, alpha, sum), if (isZero(T, beta)) zero(T) else mul(T, beta, c[idxc]));
        }
    }
}

/// Explicit portable-generic policy: even one-task and scaling-only writes use
/// the injected provider. It never enters the legacy GEMV/packed fallbacks.
pub fn gemmF64NNExplicit(operation: *const @import("zynum-execution").Operation, args: @import("../structured/operands.zig").MatrixProduct(f64), report: *@import("zynum-execution").CallReport) @import("zynum-execution").ExecutionError!void {
    try planner.noTransF64Explicit(operation, args.output.row_count, args.output.column_count, args.left.column_count, args.product_scale, args.left.values, args.left.leading_dimension, args.right.values, args.right.leading_dimension, args.output_scale, args.output.values, args.output.leading_dimension, report);
}

/// Shared original Core scale semantics: beta zero never reads output.
fn scaleMatrixColumns(comptime T: type, m: usize, n: usize, beta: T, c: [*]T, ldc: BlasInt) void {
    for (0..n) |j| {
        for (0..m) |i| {
            const idxc = matIndex(ldc, i, j);
            c[idxc] = if (isZero(T, beta)) zero(T) else mul(T, beta, c[idxc]);
        }
    }
}

const ExplicitC128Task = struct {
    m: BlasInt,
    n: BlasInt,
    k: BlasInt,
    alpha: ComplexF64,
    a: [*]const ComplexF64,
    lda: BlasInt,
    b: [*]const ComplexF64,
    ldb: BlasInt,
    beta: ComplexF64,
    c: [*]ComplexF64,
    ldc: BlasInt,
};

inline fn explicitC128NcNegateImaginary(comptime T: type, value: T) T {
    const negated = -value;
    // Keep the conjugated operand separate from the rounded multiplication.
    // Moving this sign into the later subtraction changes directed rounding.
    if (comptime builtin.target.cpu.arch == .x86_64) {
        return asm volatile (""
            : [out] "=x" (-> T),
            : [in] "0" (negated),
        );
    }
    const ordered: *const volatile T = &negated;
    return ordered.*;
}

inline fn explicitC128NcConjugate(value: ComplexF64) ComplexF64 {
    return .{ .re = value.re, .im = explicitC128NcNegateImaginary(f64, value.im) };
}

const explicit_c128_zero_pair: C64x2 = .{ .re = @splat(0), .im = @splat(0) };

inline fn explicitC128Splat(value: ComplexF64) C64x2 {
    return .{ .re = @splat(value.re), .im = @splat(value.im) };
}

inline fn explicitC128MultiplyPair(a: C64x2, b: C64x2) C64x2 {
    // Both lanes use the same expression on separate output elements.
    return .{
        .re = a.re * b.re - a.im * b.im,
        .im = a.re * b.im + a.im * b.re,
    };
}

inline fn explicitC128AddPair(a: C64x2, b: C64x2) C64x2 {
    return .{ .re = a.re + b.re, .im = a.im + b.im };
}

inline fn explicitC128FinishRows(task: ExplicitC128Task, row: usize, col: usize, sum: C64x2) void {
    const previous = if (isZero(ComplexF64, task.beta))
        explicit_c128_zero_pair
    else
        explicitC128MultiplyPair(explicitC128Splat(task.beta), loadC64x2(task.c, task.ldc, row, col));
    const product = explicitC128MultiplyPair(explicitC128Splat(task.alpha), sum);
    storeC64x2(task.c, task.ldc, row, col, explicitC128AddPair(product, previous));
}

inline fn explicitC128MultiplyComponent(comptime imaginary: bool, a: ComplexF64, b: ComplexF64) f64 {
    return if (imaginary) a.re * b.im + a.im * b.re else a.re * b.re - a.im * b.im;
}

noinline fn explicitC128OddDot(comptime is_tn: bool, comptime imaginary: bool, task: ExplicitC128Task, k: usize, i: usize, j: usize) f64 {
    // Keep addition and subtraction in separate functions when only one output
    // remains. Combining them into two unlike SIMD lanes can raise an exception
    // from a discarded result.
    var sum: f64 = 0;
    for (0..k) |p| {
        const a = if (comptime is_tn) task.a[matIndex(task.lda, p, i)] else task.a[matIndex(task.lda, i, p)];
        const b = if (comptime is_tn)
            task.b[matIndex(task.ldb, p, j)]
        else
            explicitC128NcConjugate(task.b[matIndex(task.ldb, j, p)]);
        sum += explicitC128MultiplyComponent(imaginary, a, b);
    }
    return sum;
}

noinline fn explicitC128OddFinish(comptime imaginary: bool, alpha: ComplexF64, beta: ComplexF64, sum: ComplexF64, old: ?ComplexF64) f64 {
    const previous = if (old) |value| explicitC128MultiplyComponent(imaginary, beta, value) else 0;
    return explicitC128MultiplyComponent(imaginary, alpha, sum) + previous;
}

inline fn explicitC128LoadInputPair(comptime is_tn: bool, input: [*]const ComplexF64, stride: BlasInt, index: usize, p: usize) C64x2 {
    if (comptime !is_tn) return loadC64x2(input, stride, index, p);
    const first = input[matIndex(stride, p, index)];
    const second = input[matIndex(stride, p, index + 1)];
    return .{ .re = .{ first.re, second.re }, .im = .{ first.im, second.im } };
}

inline fn explicitC128OddColumns(comptime is_tn: bool, comptime cols: usize, task: ExplicitC128Task, k: usize, i: usize, j: usize) void {
    if (comptime cols == 1) {
        const sum: ComplexF64 = .{
            .re = explicitC128OddDot(is_tn, false, task, k, i, j),
            .im = explicitC128OddDot(is_tn, true, task, k, i, j),
        };
        const index = matIndex(task.ldc, i, j);
        const old = if (isZero(ComplexF64, task.beta)) null else task.c[index];
        task.c[index] = .{
            .re = explicitC128OddFinish(false, task.alpha, task.beta, sum, old),
            .im = explicitC128OddFinish(true, task.alpha, task.beta, sum, old),
        };
        return;
    }

    var sums: [cols / 2]C64x2 = @splat(explicit_c128_zero_pair);
    for (0..k) |p| {
        const a = explicitC128Splat(if (comptime is_tn) task.a[matIndex(task.lda, p, i)] else task.a[matIndex(task.lda, i, p)]);
        inline for (0..cols / 2) |pair| {
            const b = explicitC128LoadInputPair(is_tn, task.b, task.ldb, j + 2 * pair, p);
            const right = if (comptime is_tn) b else C64x2{ .re = b.re, .im = explicitC128NcNegateImaginary(F64x2, b.im) };
            const product = explicitC128MultiplyPair(a, right);
            sums[pair] = explicitC128AddPair(sums[pair], product);
        }
    }
    for (sums, 0..) |sum, pair| {
        const first = matIndex(task.ldc, i, j + 2 * pair);
        const second = matIndex(task.ldc, i, j + 2 * pair + 1);
        const previous = if (isZero(ComplexF64, task.beta))
            explicit_c128_zero_pair
        else
            explicitC128MultiplyPair(explicitC128Splat(task.beta), .{
                .re = .{ task.c[first].re, task.c[second].re },
                .im = .{ task.c[first].im, task.c[second].im },
            });
        const product = explicitC128MultiplyPair(explicitC128Splat(task.alpha), sum);
        const out = explicitC128AddPair(product, previous);
        task.c[first] = .{ .re = out.re[0], .im = out.im[0] };
        task.c[second] = .{ .re = out.re[1], .im = out.im[1] };
    }
}

inline fn explicitC128Tile(comptime is_tn: bool, comptime cols: usize, task: ExplicitC128Task, k: usize, i: usize, j: usize) void {
    var sums: [cols]C64x2 = @splat(explicit_c128_zero_pair);
    for (0..k) |p| {
        const a = explicitC128LoadInputPair(is_tn, task.a, task.lda, i, p);
        const right = if (comptime is_tn) task.b else task.b + matIndex(task.ldb, j, p);
        inline for (0..cols) |col| {
            const b = explicitC128Splat(if (comptime is_tn)
                right[matIndex(task.ldb, p, j + col)]
            else
                explicitC128NcConjugate(right[col]));
            sums[col] = explicitC128AddPair(sums[col], explicitC128MultiplyPair(a, b));
        }
    }
    for (sums, 0..) |sum, col| explicitC128FinishRows(task, i, j + col, sum);
}

inline fn explicitC128Columns(comptime is_tn: bool, comptime cols: usize, task: ExplicitC128Task, m: usize, k: usize, j: usize) void {
    var i: usize = 0;
    while (m - i >= 2) : (i += 2) {
        explicitC128Tile(is_tn, cols, task, k, i, j);
    }
    if (i < m) explicitC128OddColumns(is_tn, cols, task, k, i, j);
}

noinline fn explicitC128Nc(task: ExplicitC128Task) void {
    // A rows and physical B rows are contiguous at each K step.
    // Keep their products and sums in the original order for every output.
    const m = toUsize(task.m);
    const n = toUsize(task.n);
    const k = toUsize(task.k);
    var j: usize = 0;
    while (n - j >= 4) : (j += 4) {
        explicitC128Columns(false, 4, task, m, k, j);
    }
    if (n - j >= 2) {
        explicitC128Columns(false, 2, task, m, k, j);
        j += 2;
    }
    if (j < n) explicitC128Columns(false, 1, task, m, k, j);
}

noinline fn explicitC128Tn(task: ExplicitC128Task) void {
    // Both inputs are contiguous in K. Pair distinct outputs without
    // reordering the four products or the sum for any output element.
    const m = toUsize(task.m);
    const n = toUsize(task.n);
    const k = toUsize(task.k);
    var j: usize = 0;
    while (n - j >= 2) : (j += 2) {
        explicitC128Columns(true, 2, task, m, k, j);
    }
    if (j < n) explicitC128Columns(true, 1, task, m, k, j);
}

const ExplicitC128NcSums = [4][32]C64x2;

inline fn explicitC128NcLongColumns(comptime cols: usize, task: ExplicitC128Task, m: usize, k: usize, j: usize, sums: *ExplicitC128NcSums) void {
    const pairs = m / 2;
    inline for (0..cols) |col| @memset(sums[col][0..pairs], explicit_c128_zero_pair);

    for (0..k) |p| {
        const right = task.b + matIndex(task.ldb, j, p);
        inline for (0..cols) |col| {
            const b = explicitC128Splat(explicitC128NcConjugate(right[col]));
            for (sums[col][0..pairs], 0..) |*sum, pair| {
                const a = loadC64x2(task.a, task.lda, 2 * pair, p);
                sum.* = explicitC128AddPair(sum.*, explicitC128MultiplyPair(a, b));
            }
        }
    }

    inline for (0..cols) |col| {
        for (sums[col][0..pairs], 0..) |sum, pair| explicitC128FinishRows(task, 2 * pair, j + col, sum);
    }
    if (m % 2 != 0) explicitC128OddColumns(false, cols, task, k, m - 1, j);
}

noinline fn explicitC128NcLong(task: ExplicitC128Task) void {
    const m = toUsize(task.m);
    const n = toUsize(task.n);
    const k = toUsize(task.k);
    var sums: ExplicitC128NcSums = undefined;
    var j: usize = 0;
    while (n - j >= 4) : (j += 4) {
        explicitC128NcLongColumns(4, task, m, k, j, &sums);
    }
    if (n - j >= 2) {
        explicitC128NcLongColumns(2, task, m, k, j, &sums);
        j += 2;
    }
    if (j < n) explicitC128NcLongColumns(1, task, m, k, j, &sums);
}

noinline fn explicitC128ScaleComponent(comptime imaginary: bool, beta: ComplexF64, value: ComplexF64) f64 {
    // Keep the final scalar components separate, just as in the odd dot.
    return explicitC128MultiplyComponent(imaginary, beta, value);
}

noinline fn explicitC128Scale(task: ExplicitC128Task) void {
    const m = toUsize(task.m);
    const n = toUsize(task.n);
    if (isZero(ComplexF64, task.beta)) {
        scaleMatrixColumns(ComplexF64, m, n, zero(ComplexF64), task.c, task.ldc);
        return;
    }

    const beta = explicitC128Splat(task.beta);
    for (0..n) |j| {
        var i: usize = 0;
        while (m - i >= 2) : (i += 2) {
            const previous = loadC64x2(task.c, task.ldc, i, j);
            storeC64x2(task.c, task.ldc, i, j, explicitC128MultiplyPair(beta, previous));
        }
        if (i < m) {
            const index = matIndex(task.ldc, i, j);
            const previous = task.c[index];
            task.c[index] = .{
                .re = explicitC128ScaleComponent(false, task.beta, previous),
                .im = explicitC128ScaleComponent(true, task.beta, previous),
            };
        }
    }
}

fn runExplicitC128Task(comptime transa: Order, comptime transb: Order, raw: *const anyopaque, index: usize) void {
    const tasks: [*]const ExplicitC128Task = @ptrCast(@alignCast(raw));
    const task = tasks[index];
    const is_nc = transa == .no_trans and transb == .conj_trans;
    const is_tn = transa == .trans and transb == .no_trans;
    if (task.k == 0 or isZero(ComplexF64, task.alpha)) {
        if (comptime is_nc or is_tn) {
            explicitC128Scale(task);
        } else {
            scaleMatrixColumns(ComplexF64, @intCast(task.m), @intCast(task.n), task.beta, task.c, task.ldc);
        }
    } else if (comptime is_nc) {
        if (task.m >= 4 and task.m <= 64 and task.n >= 4 and task.n <= 64 and task.k >= 4096) {
            explicitC128NcLong(task);
        } else {
            explicitC128Nc(task);
        }
    } else if (comptime is_tn) {
        explicitC128Tn(task);
    } else {
        gemmComplexF64PortableMode(transa, transb, task.m, task.n, task.k, task.alpha, task.a, task.lda, task.b, task.ldb, task.beta, task.c, task.ldc);
    }
}

/// Integrated portable policy only. Each provider task owns disjoint output
/// columns and invokes a portable leaf, without planner selection,
/// implicit scratch allocators, serial replay, packing or fallback.
pub fn gemmC128Explicit(comptime transa: Order, comptime transb: Order, operation: *const @import("zynum-execution").Operation, args: @import("../structured/operands.zig").MatrixProduct(ComplexF64), report: *@import("zynum-execution").CallReport) @import("zynum-execution").ExecutionError!void {
    const execution = @import("zynum-execution");
    const resources = execution.admittedResources(operation);
    const limit = @min(resources.maxThreads(), execution.max_tasks);
    if (limit == 0) return error.Unsupported;
    const m = args.output.row_count;
    const n = args.output.column_count;
    const k = args.left.effectiveColumnCount();
    if (m < 0 or n < 0 or k < 0) return error.ExtentOverflow;
    if (m == 0 or n == 0) return;
    const columns: usize = @intCast(n);
    const task_count = @min(columns, limit);
    var tasks = try resources.acquireScratch(ExplicitC128Task, task_count, report);
    defer tasks.release(report);
    const scale_only = k == 0 or isZero(ComplexF64, args.product_scale);
    var first: usize = 0;
    for (tasks.values, 0..) |*task, index| {
        const count = columns / task_count + @intFromBool(index < columns % task_count);
        // Scale-only calls can use empty inputs. In other calls, each task
        // starts from the matching physical column (N) or row (C) of B.
        const b = if (scale_only)
            args.right.values
        else if (transb == .no_trans)
            args.right.values + matIndex(args.right.leading_dimension, 0, first)
        else
            args.right.values + first;
        task.* = .{
            .m = m,
            .n = @intCast(count),
            .k = k,
            .alpha = args.product_scale,
            .a = args.left.values,
            .lda = args.left.leading_dimension,
            .b = b,
            .ldb = args.right.leading_dimension,
            .beta = args.output_scale,
            .c = args.output.values + first * @as(usize, @intCast(args.output.leading_dimension)),
            .ldc = args.output.leading_dimension,
        };
        first += count;
    }
    const callback = struct {
        fn run(raw: *const anyopaque, index: usize) void {
            runExplicitC128Task(transa, transb, raw, index);
        }
    }.run;
    try resources.runChecked(callback, @ptrCast(tasks.values.ptr), tasks.values.len, report);
}
