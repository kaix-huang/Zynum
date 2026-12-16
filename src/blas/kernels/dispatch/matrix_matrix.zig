// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const types = @import("../../types.zig");
const gemm_task = @import("../shared/matrix_matrix/task.zig");
const basic_gemm = @import("../shared/matrix_matrix/generic/basic.zig");
const x86_features = @import("../arch/x86_64/features.zig");

const BlasInt = gemm_task.BlasInt;
const aarch64_asimd = @import("../arch/aarch64/matrix_matrix/asimd.zig");
const aarch64_sme = @import("../arch/aarch64/matrix_matrix/sme.zig");
const aarch64_sve2 = @import("../arch/aarch64/matrix_matrix/sve2.zig");
pub const catalog = @import("../shared/matrix_matrix/catalog.zig");
const executor = @import("../shared/matrix_matrix/executor.zig");
const x86_64_simd = @import("../arch/x86_64/matrix_matrix/simd.zig");

pub const Task = gemm_task.Task;
pub const BLayout = gemm_task.BLayout;
pub const ExecutionPlan = gemm_task.ExecutionPlan;

pub const active_capability: catalog.IsaCapability = if (aarch64_sme.enabled)
    .aarch64_sme
else if (aarch64_sve2.enabled)
    .aarch64_sve2
else if (aarch64_asimd.enabled)
    .aarch64_asimd_fma
else if (x86_64_simd.supports_avx512f and x86_64_simd.supports_fma)
    .x86_64_avx512f_fma
else if (x86_64_simd.supports_avx2 and x86_64_simd.supports_fma)
    .x86_64_avx2_fma
else if (x86_64_simd.supports_avx2)
    .x86_64_avx2
else if (x86_64_simd.supports_avx)
    .x86_64_avx
else if (x86_64_simd.enabled)
    .x86_64_sse2
else
    .generic;

pub fn workerAllowsOrderedFma() bool {
    switch (activeCapability()) {
        .x86_64_avx2_fma, .x86_64_avx512f_fma => {},
        else => return false,
    }

    return @import("../../fp_environment.zig").defaultControls();
}

pub fn activeCapability() catalog.IsaCapability {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").activeCapability();
    return active_capability;
}

pub fn candidates(comptime T: type) catalog.CandidateList {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_candidates, T, .{});
    return switch (active_capability) {
        .aarch64_sme => if (T == f64 and !aarch64_sme.supports_f64_accumulate)
            if (comptime aarch64_sve2.enabled)
                catalog.candidateList(.{ catalog.aarch64Sve2Descriptor(T), catalog.genericDescriptor(T) })
            else
                catalog.candidateList(.{ catalog.aarch64AsimdDescriptor(T), catalog.genericDescriptor(T) })
        else
            catalog.candidateList(.{
                catalog.aarch64SmeDescriptor(T, aarch64_sme.preferredColumnBlock(f32) / 2 * @sizeOf(f32)),
                if (comptime aarch64_sve2.enabled) catalog.aarch64Sve2Descriptor(T) else catalog.aarch64AsimdDescriptor(T),
                catalog.genericDescriptor(T),
            }),
        .aarch64_sve2 => catalog.candidateList(.{ catalog.aarch64Sve2Descriptor(T), catalog.aarch64AsimdDescriptor(T), catalog.genericDescriptor(T) }),
        .aarch64_asimd_fma => catalog.candidateList(.{ catalog.aarch64AsimdDescriptor(T), catalog.genericDescriptor(T) }),
        .x86_64_sse2 => catalog.candidateList(.{ catalog.x86Descriptor(T, .x86_64_sse2), catalog.genericDescriptor(T) }),
        .x86_64_avx => catalog.candidateList(.{ catalog.x86Descriptor(T, .x86_64_avx), catalog.genericDescriptor(T) }),
        .x86_64_avx2 => catalog.candidateList(.{ catalog.x86Descriptor(T, .x86_64_avx), catalog.genericDescriptor(T) }),
        .x86_64_avx2_fma => catalog.candidateList(.{ catalog.x86Descriptor(T, .x86_64_avx2_fma), catalog.genericDescriptor(T) }),
        .x86_64_avx512f_fma => catalog.candidateList(.{ catalog.x86Descriptor(T, .x86_64_avx512f_fma), catalog.genericDescriptor(T) }),
        .generic => catalog.candidateList(.{catalog.genericDescriptor(T)}),
        else => unreachable,
    };
}

pub fn noTransReal(comptime T: type, task: Task(T)) void {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_noTransReal, T, .{task});
    if (T == f32) {
        noTransRealF32(task);
    } else if (T == f64) {
        noTransRealF64(task);
    } else {
        @compileError("GEMM kernels support f32 and f64");
    }
}

pub fn tryNoTransRealF32Fast(m: gemm_task.BlasInt, n: gemm_task.BlasInt, k: gemm_task.BlasInt, alpha: f32, a: [*]const f32, lda: gemm_task.BlasInt, b: [*]const f32, ldb: gemm_task.BlasInt, beta: f32, c: [*]f32, ldc: gemm_task.BlasInt, scratch_allocator: ?std.mem.Allocator) bool {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_tryNoTransRealF32Fast, void, .{ m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, scratch_allocator });
    return switch (active_capability) {
        .aarch64_sme => aarch64_sme.tryNoTransRealF32Fast(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, scratch_allocator),
        else => false,
    };
}

pub fn freeCurrentThreadCaches() void {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_freeCurrentThreadCaches, void, .{});
    if (comptime aarch64_sme.enabled) aarch64_sme.freeCurrentThreadCaches();
}

pub fn noTransRealF32(task: Task(f32)) void {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_noTransRealF32, void, .{task});
    executor.runF32(task);
}

pub fn noTransRealF64(task: Task(f64)) void {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_noTransRealF64, void, .{task});
    executor.runF64(task);
}

// Dynamic tiers carry ordered_f64 on the existing F64 packet. Static
// builds can bind the bounded executor without pulling in packing caches.
pub const orderedF64 = if (@import("zynum-build-options").dynamic_dispatch)
    noTransRealF64
else
    executor.runOrderedF64;

fn compactWidth(comptime lanes: comptime_int) comptime_int {
    if (x86_features.has_avx512f and x86_features.has_fma) return 4 * lanes;
    if (x86_features.has_avx2 and x86_features.has_fma) return 2 * lanes;
    return lanes;
}

/// Runs the compact complex-f64 kernel inside the CPU/OS-admitted ISA object.
pub fn compactC64(m: usize, n: usize, k: usize, alpha: types.ComplexF64, a: [*]const types.ComplexF64, lda: BlasInt, b: [*]const types.ComplexF64, ldb: BlasInt, beta: types.ComplexF64, c: [*]types.ComplexF64, ldc: BlasInt) void {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_compactC64, void, .{ m, n, k, alpha, a, lda, b, ldb, beta, c, ldc });
    basic_gemm.CompactC64.productWithWidth(compactWidth(2), m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// Runs the compact complex-f32 kernel inside the CPU/OS-admitted ISA object.
pub fn compactC32(m: usize, n: usize, k: usize, alpha: types.ComplexF32, a: [*]const types.ComplexF32, lda: BlasInt, b: [*]const types.ComplexF32, ldb: BlasInt, beta: types.ComplexF32, c: [*]types.ComplexF32, ldc: BlasInt) void {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_compactC32, void, .{ m, n, k, alpha, a, lda, b, ldb, beta, c, ldc });
    basic_gemm.CompactC32.productWithWidth(compactWidth(4), m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// The checked TN packing phase keeps identical lease size and storage.
pub fn packCheckedTransposedAF64(m: usize, k: usize, a: [*]const f64, lda: BlasInt, destination: []f64) void {
    if (comptime @import("zynum-build-options").dynamic_dispatch) return @import("../multiversion/client.zig").call(.matrix_matrix_packCheckedTransposedAF64, void, .{ m, k, a, lda, destination });
    const packing = @import("../shared/matrix_matrix/packing.zig");
    if (comptime x86_64_simd.supports_avx)
        return packing.packTransposedAF64Vec4(m, k, a, lda, destination);
    return packing.packTransposedA(f64, m, k, a, lda, destination);
}
