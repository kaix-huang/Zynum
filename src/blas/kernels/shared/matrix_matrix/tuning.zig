// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Descriptor matching for no-transpose real GEMM.
//!
//! Kernel executable code lives in architecture modules. This file owns the
//! tunable scoring rules that combine shape, scalar epilogue requirements, pack
//! cost, and available descriptor metadata into a selected kernel.

const std = @import("std");

const catalog = @import("catalog.zig");
const gemm_task = @import("task.zig");

pub const Shape = struct {
    m: usize,
    n: usize,
    k: usize,
};

pub const RequestLayout = enum {
    no_trans,
    transposed_b,
};

pub fn min3(a: usize, b: usize, c: usize) usize {
    return @min(a, @min(b, c));
}

pub fn max3(a: usize, b: usize, c: usize) usize {
    return @max(a, @max(b, c));
}

pub fn isSquareish(shape: Shape) bool {
    const min_dim = min3(shape.m, shape.n, shape.k);
    if (min_dim == 0) return false;
    return max3(shape.m, shape.n, shape.k) <= min_dim * 2;
}

pub fn isNarrowN(desc: catalog.Descriptor, n: usize) bool {
    return n <= desc.tile.n_panel * 4;
}

pub fn directKernelFeasible(comptime T: type, desc: catalog.Descriptor, shape: Shape, alpha: T, beta: T) bool {
    if (desc.family != .streaming_matrix) return false;
    if ((!desc.epilogue.arbitrary_alpha and alpha != 1) or (!desc.epilogue.arbitrary_beta and beta != 0)) return false;
    if (shape.m < desc.bounds.min_m_block or shape.n < desc.bounds.min_n_block or shape.k < desc.bounds.min_k_block) return false;
    return true;
}

pub fn directKernelAllowed(comptime T: type, desc: catalog.Descriptor, shape: Shape, alpha: T, beta: T) bool {
    if (!directKernelFeasible(T, desc, shape, alpha, beta)) return false;
    return shape.m *| shape.n *| shape.k >= desc.bounds.min_work;
}

pub fn isFeasible(comptime T: type, desc: catalog.Descriptor, shape: Shape, alpha: T, beta: T, layout: RequestLayout) bool {
    if (desc.scalar != catalog.contractScalarKind(T)) return false;
    if (!desc.lifecycle.defaultEligible()) return false;
    if (shape.m == 0 or shape.n == 0 or shape.k == 0) return false;
    switch (layout) {
        .no_trans => if (!desc.layouts.no_trans) return false,
        .transposed_b => if (!desc.layouts.transposed_b) return false,
    }
    if (desc.family == .streaming_matrix) return directKernelFeasible(T, desc, shape, alpha, beta);
    return true;
}

pub fn scoreFeasible(comptime T: type, desc: catalog.Descriptor, shape: Shape, alpha: T, beta: T, requested_threads: usize) i64 {
    const work = shape.m *| shape.n *| shape.k;
    const min_dim = min3(shape.m, shape.n, shape.k);
    const squareish = isSquareish(shape);
    var result: i64 = 0;

    switch (desc.family) {
        .generic => {
            result += 100;
            if (shape.m == 1 and shape.k >= 16) result += 900;
            if (shape.n == 1 and shape.k >= 16) result += 900;
            if (work <= 64 * 1024) result += 650;
            if (min_dim <= desc.tile.n_panel) result += 160;
            if (shape.m % desc.bounds.min_m_block != 0 or shape.n % desc.tile.n_panel != 0) result += 90;
        },
        .packed_simd => {
            if (shape.m == 1 and shape.k >= 16) result -= 700;
            if (shape.n == 1 and shape.k >= 16) result -= 700;
            if (shape.m >= 24 and shape.m <= 48 and shape.n >= 24 and shape.n <= 48 and shape.k >= 24 and shape.k <= 48) result += 1000;
            if (work < desc.bounds.min_work / 2) result -= 180;
            result += 250 + @as(i64, @intCast(desc.tile.vector_lanes * desc.tile.register_n));
            if (shape.k >= desc.bounds.min_k_block) result += 120;
            if (shape.n >= desc.tile.n_panel) result += 100;
            if (shape.m >= desc.bounds.min_m_block) result += 80;
            if (work >= 1024 * 1024) result += 180;
            if (shape.m % desc.bounds.min_m_block == 0 and shape.n % desc.tile.n_panel == 0) result += 50;
        },
        .streaming_matrix => {
            if (!directKernelAllowed(T, desc, shape, alpha, beta)) return std.math.minInt(i64) / 2;
            result += 500;
            if (selectAmx(T, shape) != .none) result += 420;
            if (shape.m == 16 and shape.n >= 1024 and shape.k >= 128 and shape.k <= 1024) result += 600;
            if (shape.m == 32 and shape.n >= 1024 and shape.k >= 128 and shape.k <= 1024) result += 400;
            if (T == f32 and shape.m >= 32 and shape.m <= 256 and shape.n >= 512 and shape.k >= 512) result += 500;
            if (T == f32 and shape.m == 128 and shape.n == 128 and shape.k >= 768) result += 500;
            if (T == f32 and shape.m >= 512 and shape.n <= desc.tile.n_panel * 4 and shape.k >= 256) result += 380;
            if (T == f32 and shape.m >= 256 and shape.n >= 256 and shape.k >= 512) result += 420;
            if (squareish) result += 180;
            if (work >= 128 * 1024 * 1024) result += 260;
            if (requested_threads <= 1 and work <= 512 * 512 * 512) result += 120;
            if (shape.m < desc.tile.register_m or shape.n < desc.tile.register_n) result -= 200;
        },
    }

    const pack_elems = shape.k *| desc.tile.n_panel;
    if (desc.pack.kind != .none and desc.pack.stack_bytes != 0 and pack_elems * @sizeOf(T) <= desc.pack.stack_bytes) {
        result += 40;
    }
    if (T == f64 and desc.family == .streaming_matrix) result += 40;
    return result;
}

pub fn score(comptime T: type, desc: catalog.Descriptor, shape: Shape, alpha: T, beta: T, requested_threads: usize) i64 {
    if (!isFeasible(T, desc, shape, alpha, beta, .no_trans)) return std.math.minInt(i64) / 2;
    return scoreFeasible(T, desc, shape, alpha, beta, requested_threads);
}

fn rejectNoTransStreamingLowK(comptime T: type, desc: catalog.Descriptor, shape: Shape) bool {
    if (desc.family != .streaming_matrix) return false;
    if (shape.k < desc.bounds.min_k_block or shape.k > 128) return false;
    if (shape.m < 32 or shape.n < 48 or shape.m >= 256 or shape.n >= 256) return false;
    // f64 SME's efficient row tails are 4M/2M groups.  A lone 1M (8-row)
    // remainder falls through to the scalar tail even though it is one
    // streaming-vector multiple, so only preserve 16-row alignment here.
    const efficient_m_block = if (T == f64) desc.tile.vector_lanes * 2 else desc.tile.vector_lanes;
    if (shape.m % efficient_m_block == 0) return false;

    const amx = selectAmx(T, shape);
    if (amx != .none) return false;
    if (T == f32 and selectF32AmxPartialN16(shape, amx)) return false;
    return true;
}

pub fn select(comptime T: type, candidates: catalog.CandidateList, shape: Shape, alpha: T, beta: T, requested_threads: usize) catalog.Descriptor {
    var best: ?catalog.Descriptor = null;
    var best_score: i64 = std.math.minInt(i64);
    var index: usize = 0;
    while (index < candidates.len) : (index += 1) {
        const item = candidates.at(index);
        if (!isFeasible(T, item, shape, alpha, beta, .no_trans)) continue;
        const item_score = if (rejectNoTransStreamingLowK(T, item, shape)) std.math.minInt(i64) / 2 else scoreFeasible(T, item, shape, alpha, beta, requested_threads);
        if (best == null or item_score > best_score) {
            best = item;
            best_score = item_score;
        }
    }
    return best orelse candidates.at(0);
}

/// Native macOS measurements favor an SME interior and the existing fringe
/// kernels over an entirely packed-SIMD product in this small-K range. Keep
/// the measured choice tied to the 64-byte streaming geometry. The ordinary
/// descriptor retains its bounds for other platforms and layouts.
pub fn appleSmallKStreaming(comptime T: type, candidates: catalog.CandidateList, shape: Shape, alpha: T, beta: T) ?catalog.Descriptor {
    if (alpha != 1 or beta != 0) return null;
    if (shape.m < 48 or shape.m > 192 or shape.n < 48 or shape.n > 192) return null;
    if (shape.k < 16 or shape.k > 64) return null;
    for (0..candidates.len) |index| {
        var desc = candidates.at(index);
        if (desc.family != .streaming_matrix or desc.capability != .aarch64_sme or
            desc.tile.vector_lanes * @sizeOf(T) != 64) continue;
        desc.bounds.min_k_block = 16;
        desc.bounds.min_work = 96 * 1024;
        if (isFeasible(T, desc, shape, alpha, beta, .no_trans) and directKernelAllowed(T, desc, shape, alpha, beta)) return desc;
    }
    return null;
}

fn selectAmx(comptime T: type, shape: Shape) gemm_task.AppleAmxKernelId {
    if (shape.k == 0) return .none;
    if (T == f32) {
        // A medium irregular panel still has a large regular 16x16 AMX
        // interior.  The architecture wrapper computes that interior with
        // AMX and sends only the last rows/columns through packed ASIMD.
        // Keep this deliberately narrow until the fringe split has broader
        // shape coverage.  K31/K32 retain their faster packed specializations;
        // this targets the ordinary-K 127x129 family and its K129 cliff.
        const medium_fringe = shape.m >= 96 and shape.m <= 160 and
            shape.n >= 96 and shape.n <= 160 and
            shape.k >= 65 and shape.k <= 256 and
            ((shape.m & 15) != 0 or (shape.n & 15) != 0);
        if (medium_fringe) return .apple_amx_f32_n16;
        if ((shape.m & 15) != 0 or (shape.n & 15) != 0) return .none;
        // The f32 AMX compatibility contract caps K at 512. Keep the
        // preference rules below inside that range; high-K uses SME/ASIMD.
        if (shape.k > 512) return .none;

        const short_wide = shape.m <= 64 and shape.n >= 512 and shape.k >= 128;
        const square = shape.m == shape.n and shape.k == shape.n and shape.m >= 64;
        const square512_chunk = shape.m == 512 and shape.k == 512 and shape.n <= 128;
        const narrow_n64_chunk = shape.m >= 1024 and shape.n == 32;
        const tall_panel = shape.m >= 128 and shape.n >= 32 and shape.n <= 128 and shape.k >= 256 and !square512_chunk;
        const low_k_large_n32 = shape.m >= 256 and shape.n >= 256 and shape.k <= 256;
        const tall_n16 = shape.m >= 512 and shape.n == 16 and shape.k >= 128;
        if (!short_wide and !square and !tall_panel and !low_k_large_n32 and !tall_n16) return .none;

        const square_n32 = square and (shape.m == 96 or shape.m == 128 or shape.m == 192 or shape.m == 256 or shape.m == 384 or shape.m == 512);
        const short_wide_n32 = shape.m <= 64 and shape.n >= 512 and shape.k >= 128;
        const tall_panel_n32 = shape.m >= 128 and shape.n >= 32 and shape.n <= 128 and shape.k >= 128 and !square512_chunk and !narrow_n64_chunk;
        if ((shape.m & 31) == 0 and (shape.n & 31) == 0 and (low_k_large_n32 or square_n32 or short_wide_n32 or tall_panel_n32 or narrow_n64_chunk)) {
            return .apple_amx_f32_n32;
        }
        return .apple_amx_f32_n16;
    }
    if (T == f64) {
        // The f64 N8 kernel has the least restrictive AMX tile and is the
        // safe interior primitive for the same medium irregular family.
        const medium_fringe = shape.m >= 96 and shape.m <= 160 and
            shape.n >= 96 and shape.n <= 160 and
            shape.k >= 65 and shape.k <= 256 and
            ((shape.m & 7) != 0 or (shape.n & 7) != 0);
        if (medium_fringe) return .apple_amx_f64_n8;
        if ((shape.m & 7) != 0 or (shape.n & 7) != 0) return .none;
        const short_wide = shape.m <= 64 and shape.n >= 512 and shape.k >= 128;
        const square = shape.m == shape.n and shape.k == shape.n and shape.m >= 64 and shape.m <= 384;
        const high_k_panel = shape.m >= 128 and shape.m <= 512 and shape.n >= 32 and shape.n <= 128 and shape.k >= 2048;
        const tall_narrow_panel = shape.m >= 512 and shape.n >= 32 and shape.n <= 64 and shape.k >= 512 and shape.k <= 1024;
        const tall_n16 = shape.m >= 512 and shape.n == 16 and shape.k >= 128 and shape.k <= 1024;
        const low_k_skinny_n32 = shape.m >= 2048 and shape.n >= 32 and shape.n <= 64 and shape.k >= 256 and shape.k <= 512;
        const low_k_large = shape.m >= 256 and shape.n >= 256 and shape.k <= 256;
        const mid_k_large = shape.m >= 256 and shape.n >= 256 and shape.k <= 1024;
        if (!short_wide and !square and !high_k_panel and !tall_narrow_panel and !tall_n16 and !low_k_skinny_n32 and !low_k_large and !mid_k_large) return .none;
        const square_large_n32 = square and shape.m >= 256;
        if (mid_k_large and shape.n <= 256 and (shape.m & 31) == 0 and (shape.n & 15) == 0) return .apple_amx_f64_n16;
        if ((short_wide or (shape.m == 64 or shape.m == 96) or square_large_n32 or high_k_panel or tall_narrow_panel or low_k_skinny_n32 or low_k_large or mid_k_large) and (shape.m & 15) == 0 and (shape.n & 31) == 0) return .apple_amx_f64_n32;
        if ((shape.m & 31) == 0 and (shape.n & 15) == 0) return .apple_amx_f64_n16;
        return .apple_amx_f64_n8;
    }
    return .none;
}

pub fn amxMBlock(amx: gemm_task.AppleAmxKernelId) usize {
    return switch (amx) {
        .apple_amx_f32_n16 => 16,
        .apple_amx_f32_n32 => 32,
        .apple_amx_f64_n8 => 8,
        .apple_amx_f64_n16 => 32,
        .apple_amx_f64_n32 => 16,
        .none => 0,
    };
}

pub fn amxNPanel(amx: gemm_task.AppleAmxKernelId) usize {
    return switch (amx) {
        .apple_amx_f32_n16 => 16,
        .apple_amx_f32_n32 => 32,
        .apple_amx_f64_n8 => 8,
        .apple_amx_f64_n16 => 16,
        .apple_amx_f64_n32 => 32,
        .none => 0,
    };
}

pub fn amxKernelCompatible(comptime T: type, amx: gemm_task.AppleAmxKernelId, shape: Shape) bool {
    if (shape.k == 0 or amx == .none) return false;
    const m_block = amxMBlock(amx);
    const n_panel = amxNPanel(amx);
    if (m_block == 0 or n_panel == 0) return false;
    if (shape.m % m_block != 0 or shape.n % n_panel != 0) return false;
    return switch (T) {
        f32 => shape.k <= 512 and (amx == .apple_amx_f32_n16 or amx == .apple_amx_f32_n32),
        f64 => amx == .apple_amx_f64_n8 or amx == .apple_amx_f64_n16 or amx == .apple_amx_f64_n32,
        else => false,
    };
}

fn selectF32AmxPartialN16(shape: Shape, amx: gemm_task.AppleAmxKernelId) bool {
    if (amx != .none) return false;
    if (shape.m % 16 != 0 or shape.k == 0 or shape.k > 512) return false;
    const n_full = shape.n - shape.n % 16;
    return n_full != 0 and n_full != shape.n;
}

fn selectBPack(comptime T: type, shape: Shape) gemm_task.BPackPath {
    if (T == f32) {
        if (shape.k % 4 != 0 or shape.n < 32) return .natural;
        const short_wide = shape.m <= 64 and shape.n >= 64 and shape.k >= 256;
        const tall_narrow = shape.n <= 64 and shape.m >= 512 and shape.k >= 256;
        const high_k_panel = shape.n <= 128 and shape.k >= 2048 and shape.m <= 512;
        const mid_k_wide = shape.m >= 128 and shape.n >= 256 and shape.k >= 512;
        const small_matrix = shape.m >= 32 and shape.m <= 128 and shape.n <= 128 and shape.k >= 16 and shape.k <= 128;
        return if (small_matrix or short_wide or tall_narrow or high_k_panel or mid_k_wide) .transpose4 else .natural;
    }
    if (T == f64) {
        return if (shape.m <= 64 and shape.n >= 64 and shape.k >= 256) .dynamic else .natural;
    }
    return .natural;
}

fn selectF32SmePanel(shape: Shape, tile: usize) gemm_task.SmeF32Panel {
    if (tile != 16) return .panels2x2;
    if (shape.k % 4 != 0) return .panels2x2;
    const panel2_cols = tile * 2;
    if (shape.n < panel2_cols or shape.n % panel2_cols != 0) return .panels2x2;

    const min_mn = @min(shape.m, shape.n);
    const max_mn = @max(shape.m, shape.n);
    const squareish = min_mn >= 96 and max_mn <= min_mn * 2 and shape.k >= 96 and shape.k <= 512;
    const high_k_squareish = min_mn >= 128 and max_mn <= min_mn * 2 and shape.k >= 768;
    const high_k_single_panel = shape.n == panel2_cols and shape.m >= 96 and shape.m <= 1024 and shape.k >= 1024;
    if (squareish or high_k_squareish or high_k_single_panel) return .panels2x2_u4;
    return .panels2x2;
}

fn selectSmePanelBatch(comptime T: type, desc: catalog.Descriptor, shape: Shape, requested_threads: usize, performance_l2_bytes: usize) usize {
    if (desc.family != .streaming_matrix) return 1;
    if (T != f32 and T != f64) return 1;
    const tile = desc.tile.vector_lanes;
    const panel_cols = tile * 2;
    if (panel_cols == 0) return 1;
    const panels = shape.n / panel_cols;
    if (panels <= 1) return 1;

    const max_batch: usize = 8;
    const per_panel_bytes = shape.k *| panel_cols *| @sizeOf(T);
    if (per_panel_bytes == 0) return 1;
    const threads = @max(@as(usize, 1), requested_threads);
    const l2_bytes = if (performance_l2_bytes != 0) performance_l2_bytes else 16 * 1024 * 1024;
    const l2_budget = l2_bytes / (threads * 2);
    const pack_budget = @max(@as(usize, 256 * 1024), l2_budget);
    const cache_batch = @max(@as(usize, 1), pack_budget / per_panel_bytes);
    return @min(panels, @min(max_batch, cache_batch));
}

fn selectPackWorkspace(desc: catalog.Descriptor) gemm_task.PackWorkspacePlan {
    return .{
        .stack_bytes = desc.pack.stack_bytes,
        .cache_bytes = desc.pack.cache_bytes,
    };
}

fn selectAmxPackWorkspace(comptime T: type, amx: gemm_task.AppleAmxKernelId) gemm_task.PackWorkspacePlan {
    if (amx == .none) return .{};
    return .{
        .stack_bytes = if (T == f32) 128 * 1024 else if (T == f64) 256 * 1024 else 0,
        .cache_bytes = 8 * 1024 * 1024,
    };
}

pub fn executionPlan(comptime T: type, desc: catalog.Descriptor, shape: Shape, requested_threads: usize, performance_l2_bytes: usize) gemm_task.ExecutionPlan {
    var result: gemm_task.ExecutionPlan = .{
        .selected_kernel = desc.kernel,
        .fallback_kernel = desc.fallback,
    };
    result.pack = selectPackWorkspace(desc);
    if (desc.family != .streaming_matrix) return result;

    result.amx = selectAmx(T, shape);
    result.amx_partial_n16 = T == f32 and selectF32AmxPartialN16(shape, result.amx);
    result.amx_pack = selectAmxPackWorkspace(T, result.amx);
    if (result.amx_partial_n16) result.amx_pack = selectAmxPackWorkspace(T, .apple_amx_f32_n16);
    result.b_pack = selectBPack(T, shape);
    if (T == f32) result.f32_panel = selectF32SmePanel(shape, desc.tile.vector_lanes);
    result.sme_panel_batch = selectSmePanelBatch(T, desc, shape, requested_threads, performance_l2_bytes);
    return result;
}

test "GEMM feasibility is independent from useful-work policy" {
    const desc = catalog.aarch64SmeDescriptor(f32, 64);
    const shape: Shape = .{ .m = 16, .n = 16, .k = 32 };
    try std.testing.expect(directKernelFeasible(f32, desc, shape, 1, 0));
    try std.testing.expect(!directKernelAllowed(f32, desc, shape, 1, 0));
    try std.testing.expect(!isFeasible(f32, desc, shape, 2, 0, .no_trans));
}

test "GEMM selector preserves tiny and packed shape families" {
    const candidates = catalog.candidateList(.{ catalog.aarch64AsimdDescriptor(f32), catalog.genericDescriptor(f32) });
    try std.testing.expectEqual(catalog.KernelId.generic_f32_4x4, select(f32, candidates, .{ .m = 4, .n = 4, .k = 4 }, 1, 0, 1).kernel);
    try std.testing.expectEqual(catalog.KernelId.aarch64_asimd_f32_12x8, select(f32, candidates, .{ .m = 512, .n = 512, .k = 512 }, 1, 0, 1).kernel);
}

test "GEMM selection regression corpus preserves shape scalar and thread policy" {
    const asimd_f32 = catalog.candidateList(.{ catalog.aarch64AsimdDescriptor(f32), catalog.genericDescriptor(f32) });
    const sme_f32 = catalog.candidateList(.{ catalog.aarch64SmeDescriptor(f32, 64), catalog.aarch64AsimdDescriptor(f32), catalog.genericDescriptor(f32) });
    const sme_f64 = catalog.candidateList(.{ catalog.aarch64SmeDescriptor(f64, 64), catalog.aarch64AsimdDescriptor(f64), catalog.genericDescriptor(f64) });

    const cases = .{
        .{ asimd_f32, Shape{ .m = 1, .n = 256, .k = 1024 }, @as(f32, 1), @as(f32, 0), @as(usize, 1), catalog.KernelId.generic_f32_4x4 },
        .{ asimd_f32, Shape{ .m = 32, .n = 32, .k = 32 }, @as(f32, 1), @as(f32, 0), @as(usize, 8), catalog.KernelId.aarch64_asimd_f32_12x8 },
        .{ sme_f32, Shape{ .m = 128, .n = 128, .k = 1024 }, @as(f32, 1), @as(f32, 0), @as(usize, 1), catalog.KernelId.aarch64_sme_f32_2mx2n },
        .{ sme_f32, Shape{ .m = 128, .n = 128, .k = 1024 }, @as(f32, 2), @as(f32, 0), @as(usize, 8), catalog.KernelId.aarch64_asimd_f32_12x8 },
    };
    inline for (cases) |case| {
        try std.testing.expectEqual(case[5], select(f32, case[0], case[1], case[2], case[3], case[4]).kernel);
    }

    try std.testing.expectEqual(
        catalog.KernelId.aarch64_sme_f64_4mx2n,
        select(f64, sme_f64, .{ .m = 512, .n = 512, .k = 512 }, 1, 0, 4).kernel,
    );
    try std.testing.expect(!isFeasible(f64, sme_f64.at(0), .{ .m = 512, .n = 512, .k = 512 }, 1, 0, .transposed_b));

    const low_k: Shape = .{ .m = 127, .n = 129, .k = 31 };
    inline for (.{ f32, f64 }, .{ sme_f32, sme_f64 }) |T, available| {
        const selected = appleSmallKStreaming(T, available, low_k, 1, 0).?;
        try std.testing.expectEqual(catalog.IsaCapability.aarch64_sme, selected.capability);
        try std.testing.expect(directKernelAllowed(T, selected, low_k, 1, 0));
        try std.testing.expect(!directKernelAllowed(T, available.at(0), low_k, 1, 0));
        try std.testing.expect(appleSmallKStreaming(T, available, low_k, 0.5, 0) == null);
        try std.testing.expect(appleSmallKStreaming(T, available, low_k, 1, 1) == null);
        try std.testing.expect(appleSmallKStreaming(T, available, .{ .m = 63, .n = 65, .k = 17 }, 1, 0) == null);
        try std.testing.expect(appleSmallKStreaming(T, available, .{ .m = 127, .n = 129, .k = 65 }, 1, 0) == null);
        const different_svl = catalog.candidateList(.{ catalog.aarch64SmeDescriptor(T, 32), catalog.aarch64AsimdDescriptor(T) });
        try std.testing.expect(appleSmallKStreaming(T, different_svl, low_k, 1, 0) == null);
        var disallowed = available;
        disallowed.items[0].lifecycle = .rejected;
        try std.testing.expect(appleSmallKStreaming(T, disallowed, low_k, 1, 0) == null);
        disallowed = available;
        disallowed.items[0].layouts.no_trans = false;
        try std.testing.expect(appleSmallKStreaming(T, disallowed, low_k, 1, 0) == null);
    }
}

test "GEMM execution plan records selected and whole-operation fallback ids" {
    const desc = catalog.aarch64AsimdDescriptor(f64);
    const plan = executionPlan(f64, desc, .{ .m = 256, .n = 256, .k = 256 }, 4, 4 * 1024 * 1024);
    try std.testing.expectEqual(desc.kernel, plan.selected_kernel);
    try std.testing.expectEqual(desc.fallback, plan.fallback_kernel);
}
