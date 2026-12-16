// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered rotations: A is stored K×M, B is K×N. Both operands
//! have contiguous K. Each block stages the next pair while consuming
//! the current one. The odd shared pitch separates row broadcasts.
const nvvm = @import("../nvvm.zig");
const plan = @import("../../plan/gemm.zig");
const T = f64;

fn Kernel(comptime variant: plan.Variant) type {
    const shape = variant.kernel().tile;
    const rows = shape.rows;
    const lanes = if (rows == 16 or rows == 24 or rows == 40) 8 else 16;
    const interleave = rows == 24 or rows == 40 or rows == 48;
    const unroll = if (interleave) 8 else if (rows == 16) 2 else 4;
    const tile: plan.Simt = .{
        .rows = rows,
        .columns = shape.columns,
        .depth = shape.depth,
        .threads = shape.threads,
        .thread_rows = lanes,
        .row_groups = rows / lanes,
        .columns_per_thread = shape.columns / (shape.threads / lanes),
    };
    const column_step = if (interleave) tile.threads / lanes else 1;
    const Output = @import("gemm_output.zig").Output(T, tile, column_step);
    const Sums = Output.Sums;
    comptime {
        if (variant.layout() != .tn or tile.rows % lanes != 0 or tile.columns % (tile.threads / lanes) != 0 or tile.depth % unroll != 0)
            @compileError("TN lane layout does not cover the output tile");
        if (tile.rows * tile.depth % tile.threads != 0 or tile.columns * tile.depth % tile.threads != 0)
            @compileError("TN copies must cover both operand panels");
    }

    return struct {
        var left: [2][tile.rows][tile.depth + 1]T align(16) addrspace(.shared) = undefined;
        // A warp spans two column groups. Adding one slot per column keeps
        // those two simultaneous broadcasts in distinct shared banks.
        var right: [2][tile.columns][tile.depth + 1]T align(16) addrspace(.shared) = undefined;

        inline fn step(stage: u32, sums: *Sums, qi: usize, qj: usize, p: usize) void {
            var av: [tile.row_groups]T = undefined;
            inline for (0..tile.row_groups) |group| av[group] = left[stage][qi + group * tile.thread_rows][p];
            inline for (0..tile.columns_per_thread) |j| {
                const bv = right[stage][qj + j * column_step][p];
                inline for (0..tile.row_groups) |group| {
                    sums[j][group] = @mulAdd(T, av[group], bv, sums[j][group]);
                }
            }
        }

        inline fn copy(dest: *addrspace(.shared) T, src: [*]const T, index: usize, live: bool) void {
            const source: *addrspace(.global) const T = @addrSpaceCast(&src[if (live) index else 0]);
            nvvm.@"llvm.nvvm.cp.async.ca.shared.global.8.s"(dest, source, if (live) 8 else 0);
        }

        inline fn start(stage: u32, thread: u32, a: [*]const T, b: [*]const T, lda: usize, ldb: usize, first: usize, row0: usize, col0: usize, m: usize, n: usize, k: usize) void {
            inline for (0..tile.rows * tile.depth / tile.threads) |load| {
                const index = thread + load * tile.threads;
                const i = index / tile.depth;
                const p = index % tile.depth;
                copy(&left[stage][i][p], a, (row0 + i) * lda + first + p, row0 + i < m and first + p < k);
            }
            inline for (0..tile.columns * tile.depth / tile.threads) |load| {
                const index = thread + load * tile.threads;
                const j = index / tile.depth;
                const p = index % tile.depth;
                copy(&right[stage][j][p], b, (col0 + j) * ldb + first + p, col0 + j < n and first + p < k);
            }
            nvvm.@"llvm.nvvm.cp.async.commit.group"();
        }

        inline fn accumulate(stage: u32, sums: *Sums, qi: usize, qj: usize, depth: usize) void {
            var p: usize = 0;
            while (p + unroll <= depth) : (p += unroll) inline for (0..unroll) |q| step(stage, sums, qi, qj, p + q);
            while (p < depth) : (p += 1) step(stage, sums, qi, qj, p);
        }

        fn entry(a: [*]allowzero const f64, b: [*]allowzero const f64, c: [*]f64, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f64, beta: f64) callconv(.nvptx_kernel) void {
            run(a, b, c, m, n, k, lda, ldb, ldc, alpha, beta);
        }

        fn run(
            left_arg: [*]allowzero const T,
            right_arg: [*]allowzero const T,
            c: [*]T,
            m: usize,
            n: usize,
            k: usize,
            lda: usize,
            ldb: usize,
            ldc: usize,
            alpha: T,
            beta: T,
        ) void {
            @setEvalBranchQuota(30000);
            @setFloatMode(.strict);
            const thread: u32 = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block_row = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * tile.rows;
            const block_column = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"()) * tile.columns;
            const qi = thread % tile.thread_rows;
            const qj = thread / tile.thread_rows * (if (interleave) 1 else tile.columns_per_thread);
            const row_base = block_row + qi;
            const column_base = block_column + qj;

            // This exit is uniform over the block. No lanes skip a barrier.
            if (m == 0 or n == 0) return;
            if (alpha == 0 or k == 0)
                return Output.scale(c, m, n, ldc, beta, row_base, column_base);

            // Inactive products may omit both read bindings. Establish
            // non-null input pointers only after the uniform scale exit.
            const a: [*]const T = @ptrCast(left_arg);
            const b: [*]const T = @ptrCast(right_arg);
            var sums: Sums = @splat(@as([tile.row_groups]T, @splat(0)));
            var first: usize = 0;
            const interior = block_row + tile.rows <= m and block_column + tile.columns <= n;

            var stage: u32 = 0;
            start(stage, thread, a, b, lda, ldb, 0, block_row, block_column, m, n, k);
            // Waiting is per lane. The CTA barrier publishes those copies
            // and protects the old stage before a subsequent refill.
            while (true) {
                nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                nvvm.@"llvm.nvvm.barrier0"();
                const next = first + tile.depth;
                if (next < k) {
                    start(stage ^ 1, thread, a, b, lda, ldb, next, block_row, block_column, m, n, k);
                    accumulate(stage, &sums, qi, qj, tile.depth);
                    first = next;
                    stage ^= 1;
                } else {
                    // Never execute padded FMAs past K, even for zero-filled tails.
                    if (interleave and k - first == tile.depth) accumulate(stage, &sums, qi, qj, tile.depth) else accumulate(stage, &sums, qi, qj, k - first);
                    break;
                }
            }
            Output.finish(c, m, n, ldc, alpha, beta, row_base, column_base, interior, sums);
        }
    };
}

comptime {
    if (@import("builtin").target.cpu.arch == .nvptx64) {
        for (.{ plan.Variant.tn16, plan.Variant.tn24, plan.Variant.tn32, plan.Variant.tn40, plan.Variant.tn48, plan.Variant.tn64 }) |variant| {
            @export(&Kernel(variant).entry, .{ .name = variant.kernel().name });
        }
    }
}
