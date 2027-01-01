// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const types = @import("../../../types.zig");
const catalog = @import("catalog.zig");

pub const BlasInt = types.BlasInt;

pub const AppleAmxKernelId = enum {
    none,
    apple_amx_f32_n16,
    apple_amx_f32_n32,
    apple_amx_f64_n8,
    apple_amx_f64_n16,
    apple_amx_f64_n32,
};

pub const BPackPath = enum {
    natural,
    dynamic,
    transpose4,
};

pub const BLayout = enum {
    no_trans,
    trans,
};

pub const SmeF32Panel = enum {
    panels2x2,
    panels2x2_u4,
};

pub const PackWorkspacePlan = struct {
    stack_bytes: usize = 0,
    cache_bytes: usize = 0,
};

pub const ExecutionPlan = struct {
    selected_kernel: catalog.KernelId = .auto,
    fallback_kernel: catalog.KernelId = .auto,
    amx: AppleAmxKernelId = .none,
    amx_partial_n16: bool = false,
    b_pack: BPackPath = .natural,
    f32_panel: SmeF32Panel = .panels2x2,
    sme_panel_batch: usize = 1,
    pack: PackWorkspacePlan = .{},
    amx_pack: PackWorkspacePlan = .{},
};

pub const OrderedF64 = enum(u8) { disabled, skinny, transposed, wide_packed, sme_checked, checked_panel, direct_nt, sme_rotate, tall_nn, accumulate_nn_fused, accumulate_nn_separate, rotation_packed };

pub fn Task(comptime T: type) type {
    return struct {
        m: usize,
        n0: usize,
        n1: usize,
        k: usize,
        alpha: T,
        a: [*]const T,
        lda: BlasInt,
        b: [*]const T,
        ldb: BlasInt,
        b_layout: BLayout = .no_trans,
        beta: T,
        c: [*]T,
        ldc: BlasInt,
        allow_sme: bool = false,
        kernel: catalog.KernelId = .auto,
        execution: ExecutionPlan = .{},
        /// Borrowed for this synchronous call; null retains legacy pack ownership.
        scratch_allocator: ?std.mem.Allocator = null,
        /// Admitted F64 workers may select the ordered native arithmetic path.
        ordered_f64: OrderedF64 = .disabled,
    };
}

/// Task-local, column-major A(m,k), B(n,k) and C(m,n).
/// Both B and C start at the first column assigned to this worker.
pub const NTPanel = struct {
    m: usize,
    n: usize,
    a: [*]const f64,
    b: [*]const f64,
    c: [*]f64,
    lda: usize,
    ldb: usize,
    ldc: usize,
    depth: usize,
    first: bool,
    lookahead: usize,

    pub fn init(task: Task(f64)) NTPanel {
        return .{
            .m = task.m,
            .n = task.n1 - task.n0,
            .a = task.a,
            .b = task.b + task.n0,
            .c = task.c + matIndex(task.ldc, 0, task.n0),
            .lda = toUsize(task.lda),
            .ldb = toUsize(task.ldb),
            .ldc = toUsize(task.ldc),
            .depth = task.k,
            .first = true,
            .lookahead = 0,
        };
    }

    pub inline fn sub(self: NTPanel, row: usize, column: usize) NTPanel {
        var tile = self;
        tile.m -= row;
        tile.n -= column;
        tile.a += row;
        tile.b += column;
        tile.c += row +% column *% self.ldc;
        return tile;
    }
};

pub inline fn toUsize(x: BlasInt) usize {
    return @intCast(x);
}

pub inline fn matIndex(lda: BlasInt, row: usize, col: usize) usize {
    return row + col * toUsize(lda);
}
