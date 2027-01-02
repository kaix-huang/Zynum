// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const builtin = @import("builtin");

const aarch64_features = @import("kernels/arch/aarch64/features.zig");
const apple_amx = @import("kernels/arch/aarch64/matrix_matrix/amx.zig");
const apple_amx_ops = @import("kernels/arch/aarch64/matrix_matrix/amx_ops.zig");
const aarch64_matrix_vector = @import("kernels/arch/aarch64/matrix_vector.zig");
const complex_gemm = @import("core/matrix_matrix/gemm.zig");
const scalar = @import("core/shared/scalar.zig");
const catalog = @import("kernels/shared/matrix_matrix/catalog.zig");
const coverage = @import("kernels/shared/matrix_matrix/coverage.zig");
const executor = @import("kernels/shared/matrix_matrix/executor.zig");
const gemm_task = @import("kernels/shared/matrix_matrix/task.zig");
const tuning = @import("kernels/shared/matrix_matrix/tuning.zig");

const Layout = enum {
    no_trans,
    transposed_b,
};

const ComplexLayout = struct {
    transa: scalar.Order,
    transb: scalar.Order,
};

fn streamingVectorBytes() usize {
    return aarch64_features.streamingVectorBytes();
}

fn sample(comptime T: type, index: usize, salt: usize) T {
    const centered: i32 = @as(i32, @intCast((index * 17 + salt * 11) % 29)) - 14;
    return @as(T, @floatFromInt(centered)) / 16;
}

fn complexValue(comptime T: type, re: scalar.Real(T), im: scalar.Real(T)) T {
    return .{ .re = re, .im = im };
}

fn complexSample(comptime T: type, index: usize, salt: usize) T {
    const Real = scalar.Real(T);
    return complexValue(T, sample(Real, index, salt), sample(Real, index * 7 + 3, salt + 5));
}

fn complexOperand(comptime T: type, trans: scalar.Order, matrix: []const T, ld: gemm_task.BlasInt, row: usize, col: usize) T {
    const value = switch (trans) {
        .no_trans => matrix[gemm_task.matIndex(ld, row, col)],
        .trans, .conj_trans => matrix[gemm_task.matIndex(ld, col, row)],
    };
    return if (trans == .conj_trans) scalar.conj(T, value) else value;
}

fn complexReference(
    comptime T: type,
    layout: ComplexLayout,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: []const T,
    lda: gemm_task.BlasInt,
    b: []const T,
    ldb: gemm_task.BlasInt,
    beta: T,
    c_initial: []const T,
    expected: []T,
    ldc: gemm_task.BlasInt,
) void {
    for (0..n) |j| {
        for (0..m) |i| {
            var acc = scalar.zero(T);
            for (0..k) |p| {
                acc = scalar.add(T, acc, scalar.mul(T, complexOperand(T, layout.transa, a, lda, i, p), complexOperand(T, layout.transb, b, ldb, p, j)));
            }
            const c_index = gemm_task.matIndex(ldc, i, j);
            expected[c_index] = scalar.add(T, scalar.mul(T, alpha, acc), scalar.mul(T, beta, c_initial[c_index]));
        }
    }
}

fn expectComplexClose(comptime T: type, expected: T, actual: T) !void {
    const Real = scalar.Real(T);
    const absolute_tolerance: Real = if (T == complex_gemm.ComplexF32) 3e-3 else 2e-11;
    const relative_tolerance: Real = if (T == complex_gemm.ComplexF32) 3e-3 else 2e-11;
    const scale = @max(@abs(expected.re), @abs(expected.im));
    const tolerance = absolute_tolerance + relative_tolerance * scale;
    try std.testing.expect(@abs(expected.re - actual.re) <= tolerance);
    try std.testing.expect(@abs(expected.im - actual.im) <= tolerance);
}

fn runForcedComplexCase(
    comptime T: type,
    kernel: catalog.ComplexKernelId,
    options: complex_gemm.ComplexExecutionOptions,
    layout: ComplexLayout,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    beta: T,
) !complex_gemm.ComplexExecutionResult {
    const a_rows = if (layout.transa == .no_trans) m else k;
    const a_cols = if (layout.transa == .no_trans) k else m;
    const b_rows = if (layout.transb == .no_trans) k else n;
    const b_cols = if (layout.transb == .no_trans) n else k;
    const lda: gemm_task.BlasInt = @intCast(a_rows + 2);
    const ldb: gemm_task.BlasInt = @intCast(b_rows + 3);
    const ldc: gemm_task.BlasInt = @intCast(m + 4);
    const a_len = @as(usize, @intCast(lda)) * a_cols;
    const b_len = @as(usize, @intCast(ldb)) * b_cols;
    const c_len = @as(usize, @intCast(ldc)) * n;

    const allocator = std.testing.allocator;
    const a = try allocator.alloc(T, a_len);
    defer allocator.free(a);
    const b = try allocator.alloc(T, b_len);
    defer allocator.free(b);
    const c = try allocator.alloc(T, c_len);
    defer allocator.free(c);
    const c_initial = try allocator.alloc(T, c_len);
    defer allocator.free(c_initial);
    const expected = try allocator.alloc(T, c_len);
    defer allocator.free(expected);

    for (a, 0..) |*value, index| value.* = complexSample(T, index, 1);
    for (b, 0..) |*value, index| value.* = complexSample(T, index, 2);
    for (c, 0..) |*value, index| value.* = complexSample(T, index, 3);
    @memcpy(c_initial, c);
    @memcpy(expected, c);
    complexReference(T, layout, m, n, k, alpha, a, lda, b, ldb, beta, c_initial, expected, ldc);

    const result = complex_gemm.executeForcedComplexKernel(
        T,
        kernel,
        options,
        layout.transa,
        layout.transb,
        @intCast(m),
        @intCast(n),
        @intCast(k),
        alpha,
        a.ptr,
        lda,
        b.ptr,
        ldb,
        beta,
        c.ptr,
        ldc,
    );
    try std.testing.expect(result.executed != null);
    for (0..n) |j| {
        for (0..m) |i| {
            const index = gemm_task.matIndex(ldc, i, j);
            try expectComplexClose(T, expected[index], c[index]);
        }
        for (m..@as(usize, @intCast(ldc))) |i| {
            const index = gemm_task.matIndex(ldc, i, j);
            try std.testing.expectEqual(c_initial[index], c[index]);
        }
    }
    return result;
}

fn reference(
    comptime T: type,
    layout: Layout,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: []const T,
    lda: gemm_task.BlasInt,
    b: []const T,
    ldb: gemm_task.BlasInt,
    beta: T,
    c_initial: []const T,
    expected: []T,
    ldc: gemm_task.BlasInt,
) void {
    for (0..n) |j| {
        for (0..m) |i| {
            var acc: T = 0;
            for (0..k) |p| {
                const b_index = switch (layout) {
                    .no_trans => gemm_task.matIndex(ldb, p, j),
                    .transposed_b => gemm_task.matIndex(ldb, j, p),
                };
                acc = @mulAdd(T, a[gemm_task.matIndex(lda, i, p)], b[b_index], acc);
            }
            const c_index = gemm_task.matIndex(ldc, i, j);
            expected[c_index] = alpha * acc + beta * c_initial[c_index];
        }
    }
}

fn expectClose(comptime T: type, expected: T, actual: T) !void {
    const absolute_tolerance: T = if (T == f32) 4e-4 else 2e-12;
    const relative_tolerance: T = if (T == f32) 4e-4 else 2e-12;
    const tolerance = absolute_tolerance + relative_tolerance * @abs(expected);
    try std.testing.expect(@abs(expected - actual) <= tolerance);
}

fn runCase(comptime T: type, desc: catalog.Descriptor, layout: Layout, alpha: T, beta: T) !void {
    const m = @max(desc.bounds.min_m_block, desc.tile.register_m) + 3;
    const n = @max(desc.bounds.min_n_block, desc.tile.n_panel) + 3;
    const k = @max(desc.bounds.min_k_block, desc.tile.k_unroll * 2) + 1;
    try runCaseShape(T, desc, layout, alpha, beta, m, n, k, 0);
}

fn runCaseShape(comptime T: type, desc: catalog.Descriptor, layout: Layout, alpha: T, beta: T, m: usize, n: usize, k: usize, n0: usize) !void {
    const lda: gemm_task.BlasInt = @intCast(m + 3);
    const ldb: gemm_task.BlasInt = @intCast(switch (layout) {
        .no_trans => k + 2,
        .transposed_b => n + 2,
    });
    const ldc: gemm_task.BlasInt = @intCast(m + 5);
    const a_len = @as(usize, @intCast(lda)) * k;
    const b_len = @as(usize, @intCast(ldb)) * switch (layout) {
        .no_trans => n,
        .transposed_b => k,
    };
    const c_len = @as(usize, @intCast(ldc)) * n;

    const allocator = std.testing.allocator;
    const a = try allocator.alloc(T, a_len);
    defer allocator.free(a);
    const b = try allocator.alloc(T, b_len);
    defer allocator.free(b);
    const c = try allocator.alloc(T, c_len);
    defer allocator.free(c);
    const c_initial = try allocator.alloc(T, c_len);
    defer allocator.free(c_initial);
    const expected = try allocator.alloc(T, c_len);
    defer allocator.free(expected);

    for (a, 0..) |*value, index| value.* = sample(T, index, 1);
    for (b, 0..) |*value, index| value.* = sample(T, index, 2);
    for (c, 0..) |*value, index| value.* = sample(T, index, 3);
    @memcpy(c_initial, c);
    @memcpy(expected, c);

    reference(T, layout, m, n, k, alpha, a, lda, b, ldb, beta, c_initial, expected, ldc);
    const prefix_len = @as(usize, @intCast(ldc)) * n0;
    @memcpy(expected[0..prefix_len], c_initial[0..prefix_len]);

    const task: gemm_task.Task(T) = .{
        .m = m,
        .n0 = n0,
        .n1 = n,
        .k = k,
        .alpha = alpha,
        .a = a.ptr,
        .lda = lda,
        .b = b.ptr,
        .ldb = ldb,
        .b_layout = if (layout == .transposed_b) .trans else .no_trans,
        .beta = beta,
        .c = c.ptr,
        .ldc = ldc,
        .allow_sme = desc.family == .streaming_matrix,
        .kernel = desc.kernel,
        .execution = .{
            .selected_kernel = desc.kernel,
            .fallback_kernel = desc.fallback,
            .pack = .{
                .stack_bytes = desc.pack.stack_bytes,
                .cache_bytes = desc.pack.cache_bytes,
            },
        },
    };
    executor.run(T, task);
    try std.testing.expectEqualSlices(T, c_initial[0..prefix_len], c[0..prefix_len]);
    try std.testing.expectEqual(aarch64_features.TestStreamingDepths{ .sm = 0, .za = 0 }, aarch64_features.testStreamingDepths());
    try std.testing.expectEqual(@as(usize, 0), apple_amx_ops.testStateDepth());
    if (comptime aarch64_features.has_sme) try std.testing.expectEqual(@as(u2, 0), aarch64_features.streamingModeBits());

    for (0..n) |j| {
        for (0..m) |i| {
            const index = gemm_task.matIndex(ldc, i, j);
            try expectClose(T, expected[index], c[index]);
        }
        for (m..@as(usize, @intCast(ldc))) |i| {
            const index = gemm_task.matIndex(ldc, i, j);
            try std.testing.expectEqual(c_initial[index], c[index]);
        }
    }
}

fn testForcedPaths(comptime T: type) !void {
    const descriptors = catalog.registeredDescriptors(streamingVectorBytes());
    for (descriptors) |desc| {
        if (desc.scalar != catalog.contractScalarKind(T)) continue;
        if (!executor.availableFor(T, desc.kernel)) continue;

        try runCase(T, desc, .no_trans, 1, 0);
        if (desc.epilogue.arbitrary_alpha and desc.epilogue.arbitrary_beta) {
            try runCase(T, desc, .no_trans, @as(T, 0.75), @as(T, -0.25));
        }
        if (desc.epilogue.alpha_zero) {
            try runCase(T, desc, .no_trans, 0, @as(T, 0.5));
        }
        if (desc.layouts.transposed_b) {
            const trans_alpha: T = if (desc.epilogue.arbitrary_alpha) 0.75 else 1;
            const trans_beta: T = if (desc.epilogue.arbitrary_beta) -0.25 else 0;
            try runCase(T, desc, .transposed_b, trans_alpha, trans_beta);
        }
    }
}

test "forced f32 real GEMM paths match a scalar reference on tails and epilogues" {
    try testForcedPaths(f32);
}

test "forced f64 real GEMM paths match a scalar reference on tails and epilogues" {
    try testForcedPaths(f64);
    try checkOrderedNtCacheTiles();
    try checkBorrowedOrderedNt();
    try checkOrderedRotationCacheTiles();
    const desc = catalog.aarch64AsimdDescriptor(f64);
    if (executor.availableFor(f64, desc.kernel)) {
        // Cover every K remainder in the low-K path with row/column tails,
        // padded leading dimensions, and an untouched column prefix.
        for ([_]usize{ 28, 29, 30, 31, 32, 33 }) |k| {
            for ([_]Layout{ .no_trans, .transposed_b }) |layout| {
                try runCaseShape(f64, desc, layout, 1, 0, 49, 55, k, 3);
                try runCaseShape(f64, desc, layout, 0.75, -0.25, 49, 55, k, 3);
            }
        }
    }
}

test "descriptor packing and workspace contracts flow unchanged into execution plans" {
    const descriptors = catalog.registeredDescriptors(64);
    for (descriptors) |desc| {
        const plan = switch (desc.scalar) {
            .f32 => tuning.executionPlan(f32, desc, .{ .m = 257, .n = 259, .k = 263 }, 4, 4 * 1024 * 1024),
            .f64 => tuning.executionPlan(f64, desc, .{ .m = 257, .n = 259, .k = 263 }, 4, 4 * 1024 * 1024),
            else => unreachable,
        };
        try std.testing.expectEqual(desc.kernel, plan.selected_kernel);
        try std.testing.expectEqual(desc.fallback, plan.fallback_kernel);
        try std.testing.expectEqual(desc.pack.stack_bytes, plan.pack.stack_bytes);
        try std.testing.expectEqual(desc.pack.cache_bytes, plan.pack.cache_bytes);
        if (desc.pack.kind == .none) {
            try std.testing.expectEqual(@as(usize, 0), plan.pack.stack_bytes);
            try std.testing.expectEqual(@as(usize, 0), plan.pack.cache_bytes);
        } else {
            try std.testing.expect(plan.pack.stack_bytes != 0);
        }
    }
}

test "Apple AMX benchmark shapes have explicit selected subkernel ids" {
    const shape: tuning.Shape = .{ .m = 256, .n = 256, .k = 256 };
    const requested_threads: usize = 10;
    const performance_l2_bytes: usize = 16 * 1024 * 1024;

    const f32_candidates = catalog.candidateList(.{
        catalog.aarch64SmeDescriptor(f32, 64),
        catalog.aarch64AsimdDescriptor(f32),
        catalog.genericDescriptor(f32),
    });
    const f32_desc = tuning.select(f32, f32_candidates, shape, 1, 0, requested_threads);
    try std.testing.expectEqual(catalog.KernelId.aarch64_sme_f32_2mx2n, f32_desc.kernel);
    const f32_plan = tuning.executionPlan(f32, f32_desc, shape, requested_threads, performance_l2_bytes);
    try std.testing.expectEqual(gemm_task.AppleAmxKernelId.apple_amx_f32_n32, f32_plan.amx);

    // Preserve the K cap, panel exclusions, and fringe boundaries when
    // simplifying preference rules. These inspect policy without executing AMX.
    const f32_cases = [_]struct {
        shape: tuning.Shape,
        amx: gemm_task.AppleAmxKernelId,
        partial_n16: bool = false,
    }{
        .{ .shape = .{ .m = 128, .n = 32, .k = 0 }, .amx = .none },
        .{ .shape = .{ .m = 128, .n = 32, .k = 255 }, .amx = .none },
        .{ .shape = .{ .m = 128, .n = 32, .k = 256 }, .amx = .apple_amx_f32_n32 },
        .{ .shape = .{ .m = 128, .n = 32, .k = 512 }, .amx = .apple_amx_f32_n32 },
        .{ .shape = .{ .m = 128, .n = 32, .k = 513 }, .amx = .none },
        .{ .shape = .{ .m = 128, .n = 32, .k = 4096 }, .amx = .none },
        .{ .shape = .{ .m = 512, .n = 32, .k = 511 }, .amx = .apple_amx_f32_n32 },
        .{ .shape = .{ .m = 512, .n = 32, .k = 512 }, .amx = .none },
        .{ .shape = .{ .m = 512, .n = 32, .k = 2048 }, .amx = .none },
        .{ .shape = .{ .m = 1024, .n = 32, .k = 512 }, .amx = .apple_amx_f32_n32 },
        .{ .shape = .{ .m = 1024, .n = 32, .k = 1024 }, .amx = .none },
        .{ .shape = .{ .m = 512, .n = 512, .k = 512 }, .amx = .apple_amx_f32_n32 },
        .{ .shape = .{ .m = 768, .n = 768, .k = 768 }, .amx = .none },
        .{ .shape = .{ .m = 512, .n = 16, .k = 512 }, .amx = .apple_amx_f32_n16 },
        .{ .shape = .{ .m = 512, .n = 16, .k = 513 }, .amx = .none },
        .{ .shape = .{ .m = 127, .n = 129, .k = 64 }, .amx = .none },
        .{ .shape = .{ .m = 127, .n = 129, .k = 65 }, .amx = .apple_amx_f32_n16 },
        .{ .shape = .{ .m = 127, .n = 129, .k = 256 }, .amx = .apple_amx_f32_n16 },
        .{ .shape = .{ .m = 127, .n = 129, .k = 257 }, .amx = .none },
        .{ .shape = .{ .m = 128, .n = 33, .k = 512 }, .amx = .none, .partial_n16 = true },
        .{ .shape = .{ .m = 128, .n = 33, .k = 513 }, .amx = .none },
    };
    for (f32_cases) |case| {
        const plan = tuning.executionPlan(f32, f32_desc, case.shape, requested_threads, performance_l2_bytes);
        try std.testing.expectEqual(case.amx, plan.amx);
        try std.testing.expectEqual(case.partial_n16, plan.amx_partial_n16);
        if (case.shape.k > 512) {
            try std.testing.expect(!tuning.amxKernelCompatible(f32, .apple_amx_f32_n16, case.shape));
            try std.testing.expect(!tuning.amxKernelCompatible(f32, .apple_amx_f32_n32, case.shape));
        }
    }

    const f64_candidates = catalog.candidateList(.{
        catalog.aarch64SmeDescriptor(f64, 64),
        catalog.aarch64AsimdDescriptor(f64),
        catalog.genericDescriptor(f64),
    });
    const f64_desc = tuning.select(f64, f64_candidates, shape, 1, 0, requested_threads);
    try std.testing.expectEqual(catalog.KernelId.aarch64_sme_f64_4mx2n, f64_desc.kernel);
    const f64_plan = tuning.executionPlan(f64, f64_desc, shape, requested_threads, performance_l2_bytes);
    try std.testing.expectEqual(gemm_task.AppleAmxKernelId.apple_amx_f64_n16, f64_plan.amx);
    const f64_high_k_shape: tuning.Shape = .{ .m = 128, .n = 32, .k = 4096 };
    const f64_high_k_plan = tuning.executionPlan(f64, f64_desc, f64_high_k_shape, requested_threads, performance_l2_bytes);
    try std.testing.expectEqual(gemm_task.AppleAmxKernelId.apple_amx_f64_n32, f64_high_k_plan.amx);
    try std.testing.expect(tuning.amxKernelCompatible(f64, f64_high_k_plan.amx, f64_high_k_shape));
}

test "SME epilogue rejection falls back without entering streaming state" {
    if (comptime !aarch64_features.has_sme) return;
    const before = aarch64_features.testStreamingEntries();
    try runCase(f32, catalog.aarch64SmeDescriptor(f32, streamingVectorBytes()), .no_trans, 0.75, -0.25);
    try std.testing.expectEqual(before, aarch64_features.testStreamingEntries());
    try std.testing.expectEqual(aarch64_features.TestStreamingDepths{ .sm = 0, .za = 0 }, aarch64_features.testStreamingDepths());
    try std.testing.expectEqual(@as(u2, 0), aarch64_features.streamingModeBits());
}

test "Apple AMX success and rejection exits balance state before return" {
    if (comptime builtin.target.cpu.arch != .aarch64 or builtin.target.os.tag != .macos) return;

    const a: [16]f32 = @splat(1);
    const b: [16]f32 = @splat(1);
    var c: [16 * 16]f32 = @splat(0);
    const workspace: gemm_task.PackWorkspacePlan = .{
        .stack_bytes = 128 * 1024,
        .cache_bytes = 8 * 1024 * 1024,
    };
    defer apple_amx.freeCurrentThreadCaches();

    if (comptime !apple_amx.enabled) {
        const before_disabled = c;
        const entries_before_disabled = apple_amx_ops.testStateEntries();
        try std.testing.expectEqual(@as(c_int, 0), apple_amx.sgemmN16(16, 16, 1, &a, 16, &b, 1, &c, 16, workspace));
        try std.testing.expectEqualSlices(f32, &before_disabled, &c);
        try std.testing.expectEqual(entries_before_disabled, apple_amx_ops.testStateEntries());
        try std.testing.expectEqual(@as(usize, 0), apple_amx_ops.testStateDepth());

        const x = [_]f64{2};
        var pack: [8]f64 = @splat(17);
        const pack_before_disabled = pack;
        try std.testing.expect(!aarch64_matrix_vector.gemvNoTransPackUnitReal(f64, 1, 1, &x, &pack));
        try std.testing.expectEqualSlices(f64, &pack_before_disabled, &pack);
        return;
    }

    const before_success = apple_amx_ops.testStateEntries();
    try std.testing.expectEqual(@as(c_int, 1), apple_amx.sgemmN16(16, 16, 1, &a, 16, &b, 1, &c, 16, workspace));
    try std.testing.expectEqual(before_success + 1, apple_amx_ops.testStateEntries());
    try std.testing.expectEqual(@as(usize, 0), apple_amx_ops.testStateDepth());
    for (c) |value| try std.testing.expectEqual(@as(f32, 1), value);

    const before_rejection = c;
    const entries_before_rejection = apple_amx_ops.testStateEntries();
    try std.testing.expectEqual(@as(c_int, 0), apple_amx.sgemmN16(15, 16, 1, &a, 16, &b, 1, &c, 16, workspace));
    try std.testing.expectEqualSlices(f32, &before_rejection, &c);
    try std.testing.expectEqual(entries_before_rejection, apple_amx_ops.testStateEntries());
    try std.testing.expectEqual(@as(usize, 0), apple_amx_ops.testStateDepth());
}

test "coverage contracts expose every descriptor without executor inspection" {
    const report = coverage.entries(64);
    for (report) |entry| {
        const kernel = entry.kernel orelse continue;
        const desc = catalog.descriptorForKernel(kernel, 64) orelse return error.MissingDescriptor;
        const declared = entry.contract orelse return error.MissingCoverageContract;
        try std.testing.expectEqual(desc.state, entry.state);
        try std.testing.expectEqual(desc.layouts, declared.layouts);
        try std.testing.expectEqual(desc.tails, declared.tails);
        try std.testing.expectEqual(desc.epilogue, declared.epilogue);
        try std.testing.expectEqual(desc.pack.kind, declared.pack_kind);
        try std.testing.expectEqual(desc.pack.stack_bytes, declared.stack_workspace_bytes);
        try std.testing.expectEqual(desc.pack.cache_bytes, declared.cache_workspace_bytes);
        try std.testing.expectEqual(desc.tile, declared.tile);
    }
}

test "structured Level 3 registry is reachable from the matrix-matrix catalog" {
    try std.testing.expectEqual(@as(usize, 138), catalog.structured.registry.len);
    try std.testing.expectEqual(
        catalog.structured.StructuredOperation.trsm,
        catalog.structured.descriptorForKernel(.ztrsm_left_column_parallel).?.operation,
    );
}

fn testForcedComplexPaths(comptime T: type) !void {
    const portable: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .portable_c32 else .portable_c64;
    const compact: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .compact_c32 else .compact_c64;
    const three_m: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .three_m_c32 else .three_m_c64;
    const expanded: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .expanded_real_c32 else .expanded_real_c64;
    const vector_edge: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .vector_edge_c32 else .vector_edge_c64;
    const arbitrary_alpha = complexValue(T, 0.75, -0.25);
    const arbitrary_beta = complexValue(T, -0.375, 0.125);
    const one = scalar.one(T);
    const zero = scalar.zero(T);
    const layouts = [_]ComplexLayout{
        .{ .transa = .no_trans, .transb = .no_trans },
        .{ .transa = .no_trans, .transb = .trans },
        .{ .transa = .trans, .transb = .no_trans },
        .{ .transa = .trans, .transb = .trans },
        .{ .transa = .conj_trans, .transb = .no_trans },
        .{ .transa = .no_trans, .transb = .conj_trans },
        .{ .transa = .conj_trans, .transb = .conj_trans },
    };

    for (layouts) |layout| {
        const result = try runForcedComplexCase(T, portable, .{}, layout, 7, 5, 9, arbitrary_alpha, arbitrary_beta);
        try std.testing.expect(result.usedRequested());
        if (T == complex_gemm.ComplexF64) {
            for ([_]usize{ 3, 4, 5, 7 }) |wide_n| {
                const wide = try runForcedComplexCase(T, portable, .{}, layout, 1, wide_n, 9, arbitrary_alpha, arbitrary_beta);
                try std.testing.expect(wide.usedRequested());
                const wide_zero_beta = try runForcedComplexCase(T, portable, .{}, layout, 1, wide_n, 9, one, zero);
                try std.testing.expect(wide_zero_beta.usedRequested());
                const wide_zero_alpha = try runForcedComplexCase(T, portable, .{}, layout, 1, wide_n, 9, zero, arbitrary_beta);
                try std.testing.expect(wide_zero_alpha.usedRequested());
            }
        }
    }

    const compact_result = try runForcedComplexCase(T, compact, .{}, layouts[0], 7, 5, 9, arbitrary_alpha, arbitrary_beta);
    try std.testing.expect(compact_result.usedRequested());

    for (layouts) |layout| {
        const result = try runForcedComplexCase(T, three_m, .{}, layout, 7, 5, 9, one, zero);
        try std.testing.expect(result.usedRequested());
    }

    const expanded_layout_count: usize = if (T == complex_gemm.ComplexF32) layouts.len else 1;
    for (layouts[0..expanded_layout_count]) |layout| {
        const result = try runForcedComplexCase(T, expanded, .{}, layout, 7, 5, 9, one, zero);
        try std.testing.expect(result.usedRequested());
    }
    const expanded_epilogue_fallback = try runForcedComplexCase(T, expanded, .{}, layouts[0], 7, 5, 9, arbitrary_alpha, arbitrary_beta);
    try std.testing.expectEqual(three_m, expanded_epilogue_fallback.executed.?);
    const three_m_epilogue = try runForcedComplexCase(T, three_m, .{}, layouts[1], 7, 5, 9, one, arbitrary_beta);
    try std.testing.expect(three_m_epilogue.usedRequested());
    if (T == complex_gemm.ComplexF64) {
        const rejected_layout = try runForcedComplexCase(T, expanded, .{}, layouts[2], 7, 5, 9, one, zero);
        try std.testing.expect(!rejected_layout.usedRequested());
        try std.testing.expectEqual(catalog.ComplexKernelId.three_m_c64, rejected_layout.executed.?);
    }

    const row_edge = try runForcedComplexCase(T, vector_edge, .{}, layouts[0], 1, 7, 129, arbitrary_alpha, arbitrary_beta);
    try std.testing.expect(row_edge.usedRequested());
    const column_edge = try runForcedComplexCase(T, vector_edge, .{}, layouts[0], 7, 1, 129, arbitrary_alpha, arbitrary_beta);
    try std.testing.expect(column_edge.usedRequested());
}

fn testCompactComplexFusedRounding(comptime T: type, comptime rows: usize, comptime cols: usize, comptime depth: usize) !void {
    const double = T == complex_gemm.ComplexF64;
    const vector_rows = if (double) 2 else 4;
    const fused_rows = rows - rows % vector_rows;
    const kernel: catalog.ComplexKernelId = if (double) .compact_c64 else .compact_c32;
    const lda = rows + 2;
    const ldb = depth + 3;
    const ldc = rows + 4;
    const padding = complexValue(T, 73, -19);
    const nan = complexValue(T, std.math.nan(scalar.Real(T)), std.math.nan(scalar.Real(T)));
    const one = scalar.one(T);
    const zero = scalar.zero(T);
    var a: [lda * depth]T = @splat(nan);
    var b: [ldb * cols]T = @splat(nan);
    var c: [ldc * cols]T = @splat(padding);

    const perturbation: scalar.Real(T) = if (double) 0x1p-27 else 0x1p-13;
    for (0..rows) |row| {
        for (0..depth) |p| a[lda * p + row] = zero;
        a[row] = one;
        a[lda + row] = complexValue(T, 1 + perturbation, 0);
    }
    for (0..cols) |col| {
        for (0..depth) |p| b[ldb * col + p] = zero;
        b[ldb * col] = complexValue(T, -1, 0);
        b[ldb * col + 1] = complexValue(T, 1 - perturbation, 0);
        for (0..rows) |row| c[ldc * col + row] = nan;
    }

    const result = complex_gemm.executeForcedComplexKernel(T, kernel, .{}, .no_trans, .no_trans, rows, cols, depth, one, &a, lda, &b, ldb, zero, &c, ldc);
    try std.testing.expect(result.usedRequested());
    for (0..cols) |col| {
        // Full blocks accumulate the products with fused operations.
        // The scalar tail keeps its original rounded multiplication.
        for (0..fused_rows) |row|
            try std.testing.expectEqual(complexValue(T, -(perturbation * perturbation), 0), c[ldc * col + row]);
        for (fused_rows..rows) |row|
            try std.testing.expectEqual(zero, c[ldc * col + row]);
        for (rows..ldc) |row| try std.testing.expectEqual(padding, c[ldc * col + row]);
    }
}

test "forced complex GEMM stable IDs cover layouts epilogues vector edges and odd tails" {
    defer complex_gemm.freeCurrentThreadCaches();
    try testForcedComplexPaths(complex_gemm.ComplexF32);
    try testForcedComplexPaths(complex_gemm.ComplexF64);
    inline for (.{ complex_gemm.ComplexF32, complex_gemm.ComplexF64 }) |C| {
        const rows_per_vector = if (C == complex_gemm.ComplexF64) 2 else 4;
        try testCompactComplexFusedRounding(C, rows_per_vector + 1, 6, 8);
        try testCompactComplexFusedRounding(C, rows_per_vector + 1, 2, 2);
        // Cover a wide vector and a paired wide block, then the narrow
        // vector and scalar remainders on the AVX512 dynamic tier.
        try testCompactComplexFusedRounding(C, 6 * rows_per_vector + 1, 7, 7);
        try testCompactComplexFusedRounding(C, 9 * rows_per_vector + 1, 6, 8);
    }
    const T = complex_gemm.ComplexF64;
    // Three independent real products share the original 3M reduction and
    // epilogue; cover padded and unpadded small-K panels in every layout.
    for ([_]scalar.Order{ .no_trans, .trans, .conj_trans }) |ta| {
        for ([_]scalar.Order{ .no_trans, .trans, .conj_trans }) |tb| {
            for ([_][3]usize{ .{ 96, 96, 32 }, .{ 127, 129, 31 }, .{ 127, 129, 33 } }) |shape| {
                const result = try runForcedComplexCase(T, .three_m_c64, .{}, .{ .transa = ta, .transb = tb }, shape[0], shape[1], shape[2], complexValue(T, 0.75, -0.25), complexValue(T, -0.375, 0.125));
                try std.testing.expect(result.usedRequested());
            }
        }
    }
    const nan = complexValue(T, std.math.nan(f64), std.math.nan(f64));
    const guard = complexValue(T, 73, -19);
    const one = scalar.one(T);
    const zero = scalar.zero(T);
    for ([_]scalar.Order{ .trans, .conj_trans }) |ta| {
        for ([_]scalar.Order{ .trans, .conj_trans }) |tb| {
            for (0..3) |special_case| {
                var a: [4]T = @splat(nan);
                var b: [14]T = @splat(nan);
                var c: [15]T = @splat(guard);
                a[0] = if (special_case == 0) complexValue(T, std.math.inf(f64), 0) else complexValue(T, 2, 0);
                a[1] = complexValue(T, 3, 0);
                for (0..2) |p_index| {
                    for (0..5) |j| b[p_index * 7 + j] = if (special_case == 0) zero else one;
                }
                for (0..5) |j| c[j * 3] = if (special_case == 1) nan else complexValue(T, 4, 0);
                const beta = if (special_case == 2) complexValue(T, 2, 0) else zero;
                const result = complex_gemm.executeForcedComplexKernel(T, .portable_c64, .{}, ta, tb, 1, 5, 2, one, &a, 4, &b, 7, beta, &c, 3);
                try std.testing.expect(result.usedRequested());
                for (0..5) |j| {
                    if (special_case == 0) {
                        try std.testing.expect(std.math.isNan(c[j * 3].re));
                        try std.testing.expect(std.math.isNan(c[j * 3].im));
                    } else {
                        try expectComplexClose(T, complexValue(T, if (special_case == 2) 13 else 5, 0), c[j * 3]);
                    }
                    try std.testing.expectEqual(guard, c[j * 3 + 1]);
                    try std.testing.expectEqual(guard, c[j * 3 + 2]);
                }
            }
        }
    }
}

fn testComplexWorkspaceFallback(comptime T: type) !void {
    const expanded: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .expanded_real_c32 else .expanded_real_c64;
    const three_m: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .three_m_c32 else .three_m_c64;
    const compact: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .compact_c32 else .compact_c64;
    const portable: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .portable_c32 else .portable_c64;
    const unavailable = complex_gemm.ComplexExecutionOptions{ .workspace_available = false };
    const nn = ComplexLayout{ .transa = .no_trans, .transb = .no_trans };
    const nt = ComplexLayout{ .transa = .no_trans, .transb = .trans };

    const expanded_nn = try runForcedComplexCase(T, expanded, unavailable, nn, 7, 5, 9, scalar.one(T), scalar.zero(T));
    try std.testing.expectEqual(compact, expanded_nn.executed.?);
    try std.testing.expect(expanded_nn.fallback_count >= 2);

    const three_m_nt = try runForcedComplexCase(T, three_m, unavailable, nt, 7, 5, 9, scalar.one(T), scalar.zero(T));
    try std.testing.expectEqual(portable, three_m_nt.executed.?);
    try std.testing.expect(three_m_nt.fallback_count >= 2);
}

test "complex workspace denial falls back before output mutation" {
    defer complex_gemm.freeCurrentThreadCaches();
    try testComplexWorkspaceFallback(complex_gemm.ComplexF32);
    try testComplexWorkspaceFallback(complex_gemm.ComplexF64);
}

fn expectComplexSelection(comptime T: type, expected: catalog.ComplexKernelId, layout: ComplexLayout, m: usize, n: usize, k: usize, alpha: T, beta: T) !void {
    const selected = complex_gemm.selectComplexKernel(T, layout.transa, layout.transb, @intCast(m), @intCast(n), @intCast(k), alpha, beta);
    try std.testing.expectEqual(expected, selected);
}

test "complex GEMM selection is deterministic across layouts and scalar classes" {
    const nn = ComplexLayout{ .transa = .no_trans, .transb = .no_trans };
    const nt = ComplexLayout{ .transa = .no_trans, .transb = .trans };
    const ct = ComplexLayout{ .transa = .conj_trans, .transb = .trans };

    inline for (.{ complex_gemm.ComplexF32, complex_gemm.ComplexF64 }) |T| {
        const portable: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .portable_c32 else .portable_c64;
        const compact: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .compact_c32 else .compact_c64;
        const vector_edge: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .vector_edge_c32 else .vector_edge_c64;
        const three_m: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32) .three_m_c32 else .three_m_c64;
        const materialized_non_nn: catalog.ComplexKernelId = if (T == complex_gemm.ComplexF32 and builtin.target.cpu.arch != .x86_64) .expanded_real_c32 else three_m;
        const arbitrary_alpha = complexValue(T, 0.75, -0.25);
        const arbitrary_beta = complexValue(T, -0.375, 0.125);

        try expectComplexSelection(T, compact, nn, 7, 5, 9, arbitrary_alpha, arbitrary_beta);
        try expectComplexSelection(T, vector_edge, nn, 1, 7, 129, arbitrary_alpha, arbitrary_beta);
        try expectComplexSelection(T, portable, nt, 7, 5, 9, scalar.one(T), scalar.zero(T));
        try expectComplexSelection(T, materialized_non_nn, nt, 32, 32, 128, scalar.one(T), scalar.zero(T));
        try expectComplexSelection(T, materialized_non_nn, ct, 32, 32, 128, scalar.one(T), scalar.zero(T));
        try expectComplexSelection(T, three_m, nt, 32, 32, 128, arbitrary_alpha, scalar.zero(T));
        try expectComplexSelection(T, three_m, nt, 32, 32, 128, scalar.one(T), arbitrary_beta);
        try expectComplexSelection(T, portable, nn, 32, 32, 128, scalar.zero(T), arbitrary_beta);
    }

    try expectComplexSelection(complex_gemm.ComplexF32, .three_m_c32, nn, 64, 64, 64, scalar.one(complex_gemm.ComplexF32), scalar.zero(complex_gemm.ComplexF32));
    try expectComplexSelection(complex_gemm.ComplexF64, .expanded_real_c64, nn, 64, 64, 64, scalar.one(complex_gemm.ComplexF64), scalar.zero(complex_gemm.ComplexF64));
}

fn checkBorrowedOrderedNt() !void {
    @setFloatMode(.strict);
    const pack = @import("kernels/shared/matrix_matrix/ordered_nt.zig").testing;
    const Status = @import("fp_environment.zig").Status;
    const flags = Status.capture();
    defer flags.restore();
    const alloc = std.testing.allocator;
    const lda = 487;
    const ldb = 397;
    const ldc = 489;
    const n0 = 3;
    const sentinel: f64 = -731;
    const a = try alloc.alloc(f64, lda * 129);
    defer alloc.free(a);
    const b = try alloc.alloc(f64, ldb * 129);
    defer alloc.free(b);
    const c = try alloc.alloc(f64, ldc * (385 + n0 + 1));
    defer alloc.free(c);
    const scratch = try alloc.alloc(f64, 128 * (480 + 384) + 2);
    defer alloc.free(scratch);
    for (a, 0..) |*v, i| v.* = (@as(f64, @floatFromInt((i * 7) % 113)) - 56) / 19;
    for (b, 0..) |*v, i| v.* = (@as(f64, @floatFromInt((i * 11) % 127)) - 63) / 29;

    var tile: gemm_task.NTPanel = .{
        .a = a.ptr,
        .lda = lda,
        .b = b.ptr + n0,
        .ldb = ldb,
        .c = c.ptr + n0 * ldc,
        .ldc = ldc,
        .m = 481,
        .n = 385,
        .depth = 4096,
        .first = true,
        .lookahead = 0,
    };
    // The sum of two extents bounded by 480 and 384 must not be
    // truncated to the nine-bit type that suffices for either alone.
    const maximum = 128 * (480 + 384);
    try std.testing.expectEqual(@as(usize, maximum), pack.packedElements(tile));
    try std.testing.expect(pack.canPack(tile, maximum));
    try std.testing.expect(!pack.canPack(tile, maximum - 1));

    const Shape = struct { m: usize, n: usize, k: usize, first: bool };
    for ([_]Shape{
        .{ .m = 23, .n = 7, .k = 127, .first = true },
        .{ .m = 24, .n = 8, .k = 128, .first = false },
        .{ .m = 25, .n = 9, .k = 129, .first = true },
        .{ .m = 143, .n = 103, .k = 129, .first = false },
        .{ .m = 481, .n = 385, .k = 129, .first = true },
    }) |shape| {
        tile.m = shape.m;
        tile.n = shape.n;
        tile.depth = shape.k;
        tile.first = shape.first;
        @memset(c, sentinel);
        @memset(scratch, sentinel);
        const length = pack.packedElements(tile);
        pack.runPacked(tile, scratch[1..][0..length]);
        try std.testing.expectEqual(sentinel, scratch[0]);
        for (scratch[length + 1 ..]) |value| try std.testing.expectEqual(sentinel, value);
        for (0..c.len / ldc) |j| for (0..ldc) |i| {
            var want = sentinel;
            if (j >= n0 and j < n0 + shape.n and i < shape.m) {
                if (shape.first) want = 0;
                for (0..shape.k) |p| want = @mulAdd(f64, a[p * lda + i], b[p * ldb + j], want);
            }
            try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(c[j * ldc + i])));
        };
    }
}

fn checkOrderedNtCacheTiles() !void {
    @setFloatMode(.strict);
    const ordered = @import("kernels/shared/matrix_matrix/ordered_nt.zig");
    const Task = gemm_task.Task(f64);
    const Tile = gemm_task.NTPanel;
    const Status = @import("fp_environment.zig").Status;
    // Cross both outer tile boundaries and the K64 slab boundary without
    // allocating the large shape required by the production selector.
    const m = 389;
    const n = 197;
    const k = 137;
    const n0 = 3;
    const lda = m + 3;
    const ldb = n + n0 + 4;
    const ldc = m + 5;
    const alloc = std.testing.allocator;
    const a = try alloc.alloc(f64, k * lda);
    defer alloc.free(a);
    const b = try alloc.alloc(f64, k * ldb);
    defer alloc.free(b);
    const unblocked = try alloc.alloc(f64, (n + n0 + 2) * ldc);
    defer alloc.free(unblocked);
    const result = try alloc.alloc(f64, unblocked.len);
    defer alloc.free(result);
    const guard = -731.0;
    @memset(a, guard);
    @memset(b, guard);
    @memset(unblocked, guard);
    @memset(result, guard);
    for (0..k) |p| {
        for (0..m) |i| a[p * lda + i] = (@as(f64, @floatFromInt((17 * p + 11 * i) % 127)) - 63) / 19;
        for (0..n) |j| b[p * ldb + n0 + j] = (@as(f64, @floatFromInt((13 * p + 7 * j) % 113)) - 56) / 29;
        a[p * lda] = -0.0;
        b[p * ldb + n0 + 1] = 0;
    }
    a[1] = @bitCast(@as(u64, 1));

    var task: Task = .{
        .m = m,
        .n0 = n0,
        .n1 = n0 + n,
        .k = k,
        .alpha = 1,
        .beta = -0.0,
        .a = a.ptr,
        .lda = lda,
        .b = b.ptr,
        .ldb = ldb,
        .b_layout = .trans,
        .c = unblocked.ptr,
        .ldc = ldc,
    };
    const status = Status.capture();
    defer status.restore();
    var start: usize = 0;
    for ([_]usize{ 67, 70 }) |depth| {
        var panel = Tile.init(task);
        panel.a += start * lda;
        panel.b += start * ldb;
        panel.depth = depth;
        panel.first = start == 0;
        status.restore();
        ordered.accumulateSlab(panel);
        const flags = Status.capture().bits;
        status.restore();
        panel.c = result.ptr + n0 * ldc;
        ordered.testing.cacheTiles(panel);
        try std.testing.expectEqual(flags, Status.capture().bits);
        start += depth;
        for (unblocked, result) |x, y| try std.testing.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
        for (0..n + n0 + 2) |j| for (0..ldc) |i| {
            if (j < n0 or j >= n0 + n or i >= m) {
                try std.testing.expectEqual(@as(f64, guard), result[j * ldc + i]);
            } else {
                var want: f64 = 0;
                for (0..start) |p| want = @mulAdd(f64, a[p * lda + i], b[p * ldb + j], want);
                try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(result[j * ldc + i])));
            }
        };
    }
    // Only the very last output cell is invalid. All other elements of
    // that final A row become infinity rather than NaN.
    for (0..n) |j| b[(k - 1) * ldb + n0 + j] = if (j == n - 1) 0 else 1;
    a[(k - 1) * lda + m - 1] = std.math.inf(f64);
    status.restore();
    ordered.accumulateSlab(Tile.init(task));
    const flags = Status.capture().bits;
    status.restore();
    task.c = result.ptr;
    const panel = Tile.init(task);
    ordered.testing.cacheTiles(panel);
    try std.testing.expectEqual(flags, Status.capture().bits);
    try std.testing.expect(std.math.isNan(result[(n0 + n - 1) * ldc + m - 1]));
    try std.testing.expect(ordered.hasNaN(panel));
    try std.testing.expect(std.math.isInf(result[n0 * ldc + m - 1]));
    // The caller's unchanged NaN retry restores the initial FP status and
    // writes every destination through the scalar operand order.
    status.restore();
    ordered.testing.scalarReference(task);
    const scalar_flags = Status.capture().bits;
    task.c = unblocked.ptr;
    status.restore();
    ordered.run(task);
    try std.testing.expectEqual(scalar_flags, Status.capture().bits);
    for (unblocked, result) |x, y| try std.testing.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
}

fn checkOrderedRotationCacheTiles() !void {
    @setFloatMode(.strict);
    const packed_kernel = @import("kernels/shared/matrix_matrix/packed_simd.zig");
    const cfg: packed_kernel.Config = .{
        .lane_count = 8,
        .tile_n = 8,
        .row_groups = 3,
        .k_unroll = 2,
        .tail_vector_lanes = 4,
        .max_stack_pack_bytes = 64 * 1024,
        .pack_tail_columns = true,
        .large_direct_k = 96,
    };
    // More than two M384 blocks is unnecessary for catching a bad row
    // shift: the second block contains the deliberately merged M tail.
    const m = 769;
    const n0 = 3;
    const n = 197;
    const k = 385;
    const lda = m + 5;
    const ldb = k + 7;
    const ldc = m + 9;
    const alloc = std.testing.allocator;
    const a = try alloc.alloc(f64, lda * k);
    defer alloc.free(a);
    const b = try alloc.alloc(f64, ldb * (n0 + n + 2));
    defer alloc.free(b);
    const unblocked = try alloc.alloc(f64, ldc * (n0 + n + 2));
    defer alloc.free(unblocked);
    const result = try alloc.alloc(f64, unblocked.len);
    defer alloc.free(result);
    const guard = -731.0;
    @memset(a, guard);
    @memset(b, guard);
    @memset(unblocked, guard);
    @memset(result, guard);
    for (0..k) |p| for (0..m) |i| {
        a[p * lda + i] = (@as(f64, @floatFromInt((p * 11 + i * 7) % 97)) - 48) / 31;
    };
    for (n0..n0 + n) |j| for (0..k) |p| {
        b[j * ldb + p] = (@as(f64, @floatFromInt((j * 13 + p * 17) % 113)) - 56) / 29;
    };
    for (0..k) |p| {
        a[p * lda] = -0.0;
        b[(n0 + 2) * ldb + p] = 0;
    }
    a[31] = @bitCast(@as(u64, 0x7ff8_0000_1234_5678));
    b[(n0 + 3) * ldb] = @bitCast(@as(u64, 0x7ff8_0000_8765_4321));
    a[7 * lda + 384] = std.math.inf(f64);
    a[17 * lda + 391] = -std.math.inf(f64);
    a[22 * lda + 392] = @bitCast(@as(u64, 1));
    var task: gemm_task.Task(f64) = .{
        .m = m,
        .n0 = n0,
        .n1 = n0 + n,
        .k = k,
        .a = a.ptr,
        .lda = lda,
        .b = b.ptr,
        .ldb = ldb,
        .alpha = 1,
        .beta = -0.0,
        .c = unblocked.ptr,
        .ldc = ldc,
    };
    const Status = @import("fp_environment.zig").Status;
    const status = Status.capture();
    defer status.restore();
    packed_kernel.testing.direct(f64, cfg, task);
    const flags = Status.capture().bits;
    status.restore();
    task.c = result.ptr;
    packed_kernel.testing.rotationBlocked(cfg, task);
    try std.testing.expectEqual(flags, Status.capture().bits);
    for (unblocked, result) |x, y| try std.testing.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
    for (0..n + n0 + 2) |j| for (0..ldc) |i| {
        if (j < n0 or j >= n0 + n or i >= m) try std.testing.expectEqual(@as(f64, guard), result[j * ldc + i]);
    };
    // Independent full-K dots on both sides of the tile boundaries and
    // at the final odd tail. The exceptional payloads above compare
    // against the original microkernel's actual encodings.
    for ([_]usize{ 2, 383, 385, m - 1 }) |i| for ([_]usize{ n0, n0 + 191, n0 + 192, n0 + n - 1 }) |j| {
        var want: f64 = 0;
        for (0..k) |p| want = @mulAdd(f64, a[p * lda + i], b[j * ldb + p], want);
        try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(result[j * ldc + i])));
    };
}
