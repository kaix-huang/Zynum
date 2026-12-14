// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Pure Zig CUDA-device NN GEMM for column-major binary32 and binary64.
//! The host validates buffer extents, leading dimensions and C disjointness,
//! skips empty outputs, and launches tile.threads×1×1 with gridFor's tiling.
//! A and B may overlap as read-only operands. All pointers are device addresses.

const nvvm = @import("nvvm.zig");
const builtin = @import("builtin");
const on_nvptx = builtin.target.cpu.arch == .nvptx64;

pub const Tile = struct {
    rows: usize,
    columns: usize,
    depth: usize,
    row_groups: usize,
    columns_per_thread: usize,
    threads: usize,
    thread_rows: usize,
};

pub const f32_tile: Tile = .{
    .rows = 128,
    .columns = 64,
    .depth = 16,
    .row_groups = 8,
    .columns_per_thread = 4,
    .threads = 256,
    .thread_rows = 16,
};
pub const f64_tile: Tile = .{
    .rows = 64,
    .columns = 64,
    .depth = 16,
    .row_groups = 4,
    .columns_per_thread = 4,
    .threads = 256,
    .thread_rows = 16,
};

pub fn gridFor(tile: Tile, rows: u32, columns: u32) [3]usize {
    return .{
        (@as(usize, rows) + tile.rows - 1) / tile.rows,
        (@as(usize, columns) + tile.columns - 1) / tile.columns,
        1,
    };
}

inline fn matrixIndex(ld: usize, row: usize, column: usize) usize {
    return column * ld + row;
}

fn DeviceGemm(comptime T: type, comptime tile: Tile) type {
    comptime {
        if (tile.rows != tile.thread_rows * tile.row_groups)
            @compileError("row tile must match the warp and register group sizes");
        if (tile.columns != tile.threads / tile.thread_rows * tile.columns_per_thread)
            @compileError("column tile must match the block and register group sizes");
        if (tile.rows * tile.depth % tile.threads != 0 or tile.columns * tile.depth % tile.threads != 0)
            @compileError("the cooperative loads must cover complete shared tiles");
    }

    return struct {
        const Sums = [tile.columns_per_thread][tile.row_groups]T;
        var left: [tile.depth][tile.rows]T align(16) addrspace(.shared) = undefined;
        // A warp spans two column groups. Adding one slot per column keeps
        // those two simultaneous broadcasts in distinct shared banks.
        var right: [tile.columns][tile.depth + 1]T align(16) addrspace(.shared) = undefined;

        inline fn step(sums: *Sums, qi: usize, qj: usize, p: usize) void {
            var av: [tile.row_groups]T = undefined;
            inline for (0..tile.row_groups) |group| av[group] = left[p][qi + group * tile.thread_rows];
            inline for (0..tile.columns_per_thread) |j| {
                const bv = right[qj + j][p];
                inline for (0..tile.row_groups) |group| {
                    sums[j][group] = @mulAdd(T, av[group], bv, sums[j][group]);
                }
            }
        }

        inline fn scaleOutput(
            c: [*]T,
            m: usize,
            n: usize,
            ldc: usize,
            beta: T,
            row_base: usize,
            column_base: usize,
        ) void {
            if (beta == 1) return;
            inline for (0..tile.columns_per_thread) |j| {
                const column = column_base + j;
                if (column < n) {
                    inline for (0..tile.row_groups) |group| {
                        const row = row_base + group * tile.thread_rows;
                        if (row < m) {
                            const at = matrixIndex(ldc, row, column);
                            c[at] = if (beta == 0) @as(T, 0) else beta * c[at];
                        }
                    }
                }
            }
        }

        const Epilogue = enum { direct, product, accumulate_old, scale_old };

        inline fn storeOutput(
            comptime epilogue: Epilogue,
            comptime full_tile: bool,
            c: [*]T,
            m: usize,
            n: usize,
            ldc: usize,
            alpha: T,
            beta: T,
            row_base: usize,
            column_base: usize,
            sums: Sums,
        ) void {
            inline for (0..tile.columns_per_thread) |j| {
                const column = column_base + j;
                if (full_tile or column < n) {
                    inline for (0..tile.row_groups) |group| {
                        const row = row_base + group * tile.thread_rows;
                        if (full_tile or row < m) {
                            const dst = c + matrixIndex(ldc, row, column);
                            dst[0] = switch (epilogue) {
                                .direct => sums[j][group],
                                .product => @mulAdd(T, alpha, sums[j][group], 0),
                                .accumulate_old => @mulAdd(T, alpha, sums[j][group], dst[0]),
                                .scale_old => @mulAdd(T, alpha, sums[j][group], beta * dst[0]),
                            };
                        }
                    }
                }
            }
        }

        inline fn fillShared(
            comptime complete: bool,
            a: [*]const T,
            b: [*]const T,
            m: usize,
            n: usize,
            lda: usize,
            ldb: usize,
            thread: usize,
            block_row: usize,
            block_column: usize,
            first: usize,
            depth: usize,
        ) void {
            inline for (0..tile.rows * tile.depth / tile.threads) |load| {
                const index = thread + load * tile.threads;
                const i = index % tile.rows;
                const p = index / tile.rows;
                const row = block_row + i;
                const bounded = if (comptime complete) true else p < depth and row < m;
                left[p][i] = if (bounded) a[matrixIndex(lda, row, first + p)] else 0;
            }
            inline for (0..tile.columns * tile.depth / tile.threads) |load| {
                const index = thread + load * tile.threads;
                const j = index / tile.depth;
                const p = index % tile.depth;
                const column = block_column + j;
                const bounded = if (comptime complete) true else p < depth and column < n;
                right[j][p] = if (bounded) b[matrixIndex(ldb, first + p, column)] else 0;
            }
        }

        inline fn accumulate(sums: *Sums, qi: usize, qj: usize, depth: usize) void {
            for (0..depth) |p| step(sums, qi, qj, p);
        }

        fn run(
            a: [*]const T,
            b: [*]const T,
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
            @setFloatMode(.strict);
            const thread: usize = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block_row = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * tile.rows;
            const block_column = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"()) * tile.columns;
            const qi = thread % tile.thread_rows;
            const qj = thread / tile.thread_rows * tile.columns_per_thread;
            const row_base = block_row + qi;
            const column_base = block_column + qj;

            // This exit is uniform over the block. No lanes skip a barrier.
            if (m == 0 or n == 0) return;
            if (alpha == 0 or k == 0)
                return scaleOutput(c, m, n, ldc, beta, row_base, column_base);

            var sums: Sums = @splat(@as([tile.row_groups]T, @splat(0)));
            var first: usize = 0;
            const interior = block_row + tile.rows <= m and block_column + tile.columns <= n;
            if (interior) {
                while (first + tile.depth <= k) : (first += tile.depth) {
                    fillShared(true, a, b, m, n, lda, ldb, thread, block_row, block_column, first, tile.depth);
                    nvvm.@"llvm.nvvm.barrier0"();
                    accumulate(&sums, qi, qj, tile.depth);
                    nvvm.@"llvm.nvvm.barrier0"();
                }
            }
            while (first < k) {
                const depth = @min(tile.depth, k - first);
                fillShared(false, a, b, m, n, lda, ldb, thread, block_row, block_column, first, depth);
                nvvm.@"llvm.nvvm.barrier0"();
                accumulate(&sums, qi, qj, depth);
                nvvm.@"llvm.nvvm.barrier0"();
                first += depth;
            }
            if (beta == 0) {
                if (alpha == 1) {
                    if (interior)
                        return storeOutput(.direct, true, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
                    return storeOutput(.direct, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
                }
                return storeOutput(.product, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
            }
            if (beta == 1)
                return storeOutput(.accumulate_old, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
            storeOutput(.scale_old, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
        }
    };
}

fn zynum_gemm_nn_f32(a: [*]const f32, b: [*]const f32, c: [*]f32, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.nvptx_kernel) void {
    DeviceGemm(f32, f32_tile).run(a, b, c, m, n, k, lda, ldb, ldc, alpha, beta);
}

fn zynum_gemm_nn_f64(a: [*]const f64, b: [*]const f64, c: [*]f64, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f64, beta: f64) callconv(.nvptx_kernel) void {
    DeviceGemm(f64, f64_tile).run(a, b, c, m, n, k, lda, ldb, ldc, alpha, beta);
}

comptime {
    if (on_nvptx) {
        @export(&zynum_gemm_nn_f32, .{ .name = "zynum_gemm_nn_f32" });
        @export(&zynum_gemm_nn_f64, .{ .name = "zynum_gemm_nn_f64" });
    }
}
