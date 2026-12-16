// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered FP64 Gram products. All 32 lanes prefetch both operands.
//! Four lanes each own one complete, ascending-K accumulator. The small
//! output tile exposes independent warps even for a small number of bands.
const nvvm = @import("../nvvm.zig");
const plan = @import("../../plan/gemm.zig");
const kernel = plan.Variant.nt.kernel();
const depth = kernel.tile.depth;
const stages = 4;
const mask = 0xffff_ffff;
const Panel = [depth][2]f64;
var left: [stages]Panel align(32) addrspace(.shared) = undefined;
var right: [stages]Panel align(32) addrspace(.shared) = undefined;

const Input = struct {
    data: [*]const f64,
    rows: usize,
    stride: usize,
    first_row: usize,

    inline fn paired(self: Input) bool {
        return self.first_row + 2 <= self.rows and self.stride % 2 == 0 and @intFromPtr(self.data) % 16 == 0;
    }

    inline fn stage(self: Input, dst: *addrspace(.shared) Panel, lane: u32, first: usize, k: usize, pairs: bool) void {
        if (pairs) {
            inline for (0..depth / 32) |i| {
                const p = lane + i * 32;
                const at = self.first_row + (first + p) * self.stride;
                const src: *addrspace(.global) const f64 = @addrSpaceCast(&self.data[at]);
                nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&dst[p], src);
            }
        } else {
            const row = self.first_row + lane % 2;
            inline for (0..depth / 16) |i| {
                const p = lane / 2 + i * 16;
                const valid = row < self.rows and first + p < k;
                const at = if (valid) row + (first + p) * self.stride else 0;
                const src: *addrspace(.global) const f64 = @addrSpaceCast(&self.data[at]);
                nvvm.@"llvm.nvvm.cp.async.ca.shared.global.8.s"(&dst[p][lane % 2], src, if (valid) 8 else 0);
            }
        }
    }
};

inline fn prefetch(a: Input, b: Input, slot: u32, lane: u32, first: usize, k: usize, aligned: bool) void {
    const pairs = aligned and first + depth <= k;
    a.stage(&left[slot], lane, first, k, pairs);
    b.stage(&right[slot], lane, first, k, pairs);
    nvvm.@"llvm.nvvm.cp.async.commit.group"();
}

inline fn consume(slot: u32, i: u32, j: u32, count: usize, initial: f64) f64 {
    @setFloatMode(.strict);
    var sum = initial;
    if (count == depth) {
        inline for (0..depth) |p| sum = @mulAdd(f64, left[slot][p][i], right[slot][p][j], sum);
    } else {
        for (0..count) |p| sum = @mulAdd(f64, left[slot][p][i], right[slot][p][j], sum);
    }
    return sum;
}

fn zynum_gemm_nt_f64(a: [*]allowzero const f64, b: [*]allowzero const f64, c: [*]f64, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f64, beta: f64) callconv(.nvptx_kernel) void {
    @setEvalBranchQuota(10000);
    @setFloatMode(.strict);
    const lane = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const row0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * 2;
    const col0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"()) * 2;
    if (row0 >= m or col0 >= n) return;
    const i = lane % 2;
    const j = lane / 2 % 2;
    const row = row0 + i;
    const col = col0 + j;
    const owner = lane < 4 and row < m and col < n;
    if (alpha == 0 or k == 0) {
        if (owner and beta != 1) {
            const at = row + col * ldc;
            c[at] = if (beta == 0) 0 else beta * c[at];
        }
        return;
    }
    const lhs: Input = .{ .data = @ptrCast(a), .rows = m, .stride = lda, .first_row = row0 };
    const rhs: Input = .{ .data = @ptrCast(b), .rows = n, .stride = ldb, .first_row = col0 };
    const aligned = lhs.paired() and rhs.paired();
    var queued: u32 = 0;
    var next: usize = 0;
    while (queued < stages and next < k) : (queued += 1) {
        prefetch(lhs, rhs, queued, lane, next, k, aligned);
        next += depth;
    }
    var slot: u32 = 0;
    var first: usize = 0;
    var sum: f64 = 0;
    while (next < k) : (next += depth) {
        // wait.group completes this lane's copies. The warp barriers
        // publish them to other lanes and protect the slot before reuse.
        nvvm.@"llvm.nvvm.cp.async.wait.group"(stages - 1);
        nvvm.@"llvm.nvvm.bar.warp.sync"(mask);
        if (owner) sum = consume(slot, i, j, depth, sum);
        nvvm.@"llvm.nvvm.bar.warp.sync"(mask);
        prefetch(lhs, rhs, slot, lane, next, k, aligned);
        first += depth;
        slot = (slot + 1) % stages;
    }
    nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
    nvvm.@"llvm.nvvm.bar.warp.sync"(mask);
    if (!owner) return;
    while (first + depth <= k) : (first += depth) {
        sum = consume(slot, i, j, depth, sum);
        slot = (slot + 1) % stages;
    }
    if (first < k) sum = consume(slot, i, j, k - first, sum);
    const dst = &c[row + col * ldc];
    dst.* = if (beta == 0) (if (alpha == 1) sum else @mulAdd(f64, alpha, sum, 0)) else @mulAdd(f64, alpha, sum, if (beta == 1) dst.* else beta * dst.*);
}

comptime {
    if (kernel.tile.rows != 2 or kernel.tile.columns != 2 or kernel.tile.threads != 32 or depth % 32 != 0)
        @compileError("ordered NT requires a 2×2 warp tile with complete copy stripes");
    if (@import("builtin").target.cpu.arch == .nvptx64) {
        @export(&zynum_gemm_nt_f64, .{ .name = "zynum_gemm_nt_f64" });
    }
}
