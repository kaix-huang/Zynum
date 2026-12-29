// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const features = @import("../features.zig");
const packed_params = @import("../../../shared/matrix_matrix/packed_params.zig");
const packed_simd = @import("../../../shared/matrix_matrix/packed_simd.zig");
const gemm_task = @import("../../../shared/matrix_matrix/task.zig");
const basic = @import("../../../shared/matrix_matrix/generic/basic.zig");
const floating_point = @import("../../../../fp_environment.zig");

pub const enabled: bool = features.has_sse2;
pub const supports_avx: bool = features.has_avx;
pub const supports_avx2: bool = features.has_avx2;
pub const supports_avx512f: bool = features.has_avx512f;
pub const supports_fma: bool = features.has_fma;

pub const Tier = enum {
    sse2,
    avx,
    avx2_fma,
    avx512f_fma,
};

pub fn tierAvailable(comptime tier: Tier) bool {
    return switch (tier) {
        .sse2 => enabled,
        .avx => supports_avx,
        .avx2_fma => supports_avx2 and supports_fma,
        .avx512f_fma => supports_avx512f and supports_fma,
    };
}

fn shape(comptime T: type, comptime tier: Tier) packed_params.PackedSimdShape {
    if (tier == .avx2_fma) return packed_params.x86Avx2FmaShape(T);
    return packed_params.x86Shape(T, tier != .sse2, tier == .avx512f_fma);
}

fn config(comptime T: type, comptime tier: Tier) packed_simd.Config {
    const s = shape(T, tier);
    return .{
        .lane_count = s.lane_count,
        .tile_n = s.tile_n,
        .row_groups = s.row_groups,
        .k_unroll = s.k_unroll,
        .tail_vector_lanes = s.tail_vector_lanes,
        .max_stack_pack_bytes = s.max_stack_pack_bytes,
        .pack_tail_columns = true,
        .pack_a = tier == .avx2_fma,
        .k_block = if (tier == .avx2_fma) 256 else 0,
        .large_direct_k = if (tier == .avx512f_fma) 128 else 0,
    };
}

pub fn noTransRealF32For(comptime tier: Tier, task: gemm_task.Task(f32)) void {
    packed_simd.noTransReal(f32, config(f32, tier), task);
}

pub fn noTransRealF64For(comptime tier: Tier, task: gemm_task.Task(f64)) void {
    if (comptime tier == .avx2_fma or tier == .avx512f_fma) {
        // Reuse the wave rows across a short coefficient panel. Each
        // output retains its own ascending-K sequence of fused updates
        // and the original alpha/beta writeback.
        const columns = task.n1 - task.n0;
        if (task.m >= 1024 and columns >= 2 and columns <= 16 and
            task.k >= 12 and task.k <= 16 and task.b_layout == .no_trans and
            task.alpha == 1 and floating_point.defaultControls())
        {
            if (comptime tier == .avx2_fma) {
                // Keep the packed kernel for the short overwrite
                // contraction when its final K group is incomplete.
                if (task.beta == 1 or (task.beta == 0 and task.k % 4 == 0))
                    return basic.f64TallNNBalanced(4, 6, task);
            } else {
                // Packing already performs well for a single narrow
                // overwrite tile. Reuse the A rows when it spans tiles.
                if (task.beta == 1 or (task.beta == 0 and columns > 8))
                    return basic.f64TallNN(8, task);
            }
        }
    }
    packed_simd.noTransReal(f64, config(f64, tier), task);
}

/// Checked transpose has already normalized the view. Use only the bounded
/// packing route, independent of the legacy allocator and K-block policies.
pub fn noTransRealF64CheckedPacked(comptime tier: Tier, task: gemm_task.Task(f64)) void {
    packed_simd.checkedF64PackedB(config(f64, tier), task);
}
