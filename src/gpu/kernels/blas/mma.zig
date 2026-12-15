// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Explicit binary64 tensor-core NN GEMM for NVIDIA targets with FP64 MMA.
//! The host validates spans, strides, and C disjointness, skips empty output,
//! and launches exactly 128x1x1 threads with a 64x64 column-major output tile.
//! This entry point permits hardware ordering within each four-term FP64 MMA.
//! The regular SIMT entry point retains the contract for strict ascending FMA.

const plan = @import("../../plan/gemm.zig");
const nvvm = @import("../nvvm.zig");
const builtin = @import("builtin");
const on_nvptx = builtin.target.cpu.arch == .nvptx64;

const launch_tile = plan.Variant.tensor.kernel().tile;
const rows: usize = launch_tile.rows;
const columns: usize = launch_tile.columns;
const threads: usize = launch_tile.threads;
const warp_rows = 32;
const warp_columns = 32;
const depth: usize = launch_tile.depth;
const mma_depth = 4;
const fragment = 8;

comptime {
    launch_tile.checkMmaCoverage(warp_rows, warp_columns);
}

const Pair = nvvm.Pair;
const Sums = [warp_columns / fragment][warp_rows / fragment]Pair;

pub fn gridFor(m: u32, n: u32) [3]usize {
    return .{ (@as(usize, m) + rows - 1) / rows, (@as(usize, n) + columns - 1) / columns, 1 };
}

const Lane = struct {
    row: usize,
    b_column: usize,
    c_column: usize,
    p: usize,
};

fn laneFor(thread: usize) Lane {
    const warp = thread / 32;
    const group = thread % 32 / 4;
    const p = thread % 4;
    const warp_col = (warp / 2) * warp_columns;
    return .{
        .row = (warp % 2) * warp_rows + group,
        .b_column = warp_col + group,
        .c_column = warp_col + 2 * p,
        .p = p,
    };
}

inline fn matrixIndex(ld: usize, row: usize, column: usize) usize {
    return column * ld + row;
}

inline fn leftIndex(p: usize, row: usize) usize {
    return p * rows + (row ^ (p % mma_depth * fragment));
}

inline fn rightIndex(p: usize, column: usize) usize {
    return (p / mma_depth * columns + column) * mma_depth + p % mma_depth;
}

const Device = struct {
    var left: [depth * rows]f64 align(16) addrspace(.shared) = undefined;
    var right: [depth * columns]f64 align(16) addrspace(.shared) = undefined;

    inline fn fill(
        comptime full: bool,
        a: [*]const f64,
        b: [*]const f64,
        thread: usize,
        m: usize,
        n: usize,
        lda: usize,
        ldb: usize,
        row0: usize,
        col0: usize,
        first: usize,
        length: usize,
    ) void {
        inline for (0..depth * rows / threads) |i| {
            const slot = i * threads + thread;
            const p = slot / rows;
            const row = slot % rows;
            left[leftIndex(p, row)] = if (full or (p < length and row0 + row < m))
                a[matrixIndex(lda, row0 + row, first + p)]
            else
                0;
        }
        inline for (0..depth * columns / threads) |i| {
            const slot = i * threads + thread;
            const p = slot % depth;
            const col = slot / depth;
            right[rightIndex(p, col)] = if (full or (p < length and col0 + col < n))
                b[matrixIndex(ldb, first + p, col0 + col)]
            else
                0;
        }
    }

    inline fn step(sums: *Sums, q: Lane, p: usize) void {
        var av: [warp_rows / fragment]f64 = undefined;
        inline for (0..av.len) |i| av[i] = left[leftIndex(p + q.p, q.row + i * fragment)];
        inline for (0..warp_columns / fragment) |j| {
            const bv = right[rightIndex(p + q.p, q.b_column + j * fragment)];
            inline for (0..av.len) |i| {
                const old = sums[j][i];
                sums[j][i] = nvvm.@"llvm.nvvm.mma.m8n8k4.row.col.f64"(av[i], bv, old.x, old.y);
            }
        }
    }

    inline fn scale(
        c: [*]f64,
        thread: usize,
        m: usize,
        n: usize,
        ldc: usize,
        row0: usize,
        col0: usize,
        beta: f64,
    ) void {
        if (beta == 1) return;
        inline for (0..rows * columns / threads) |i| {
            const slot = i * threads + thread;
            const row = row0 + slot % rows;
            const col = col0 + slot / rows;
            if (row < m and col < n) {
                const at = matrixIndex(ldc, row, col);
                c[at] = if (beta == 0) 0 else beta * c[at];
            }
        }
    }

    inline fn store(
        comptime full_tile: bool,
        comptime direct: bool,
        a: [*]const f64,
        b: [*]const f64,
        c: [*]f64,
        q: Lane,
        m: usize,
        n: usize,
        k: usize,
        tail: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        row0: usize,
        col0: usize,
        alpha: f64,
        beta: f64,
        sums: Sums,
    ) void {
        inline for (0..warp_columns / fragment) |j| {
            inline for (0..warp_rows / fragment) |i| {
                const row = row0 + q.row + i * fragment;
                inline for (0..2) |element| {
                    const col = col0 + q.c_column + j * fragment + element;
                    if (full_tile or (row < m and col < n)) {
                        const at = matrixIndex(ldc, row, col);
                        var sum = if (element == 0) sums[j][i].x else sums[j][i].y;
                        if (direct) {
                            c[at] = sum;
                        } else {
                            // Process only real K terms. Adding padded zeros
                            // could alter a signed zero or an exceptional value.
                            for (tail..k) |p| {
                                sum = @mulAdd(f64, a[matrixIndex(lda, row, p)], b[matrixIndex(ldb, p, col)], sum);
                            }
                            const previous = if (beta == 0) 0 else if (beta == 1) c[at] else beta * c[at];
                            c[at] = if (beta == 0 and alpha == 1) sum else @mulAdd(f64, alpha, sum, previous);
                        }
                    }
                }
            }
        }
    }

    fn run(a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, alpha: f64, beta: f64) void {
        const thread: usize = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
        const row0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * rows;
        const col0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"()) * columns;
        if (alpha == 0 or k == 0) {
            scale(c, thread, m, n, ldc, row0, col0, beta);
            return;
        }

        const q = laneFor(thread);
        const full_tile = row0 + rows <= m and col0 + columns <= n;
        const tail = k - k % mma_depth;
        var sums: Sums = @splat(@splat(.{ .x = 0, .y = 0 }));
        var first: usize = 0;
        while (first < tail) {
            const length = @min(tail - first, depth);
            if (full_tile and length == depth) {
                fill(true, a, b, thread, m, n, lda, ldb, row0, col0, first, length);
            } else {
                fill(false, a, b, thread, m, n, lda, ldb, row0, col0, first, length);
            }
            nvvm.@"llvm.nvvm.barrier0"();
            var p: usize = 0;
            while (p < length) : (p += mma_depth) step(&sums, q, p);
            nvvm.@"llvm.nvvm.barrier0"();
            first += length;
        }
        if (full_tile and tail == k and alpha == 1 and beta == 0) {
            store(true, true, a, b, c, q, m, n, k, tail, lda, ldb, ldc, row0, col0, alpha, beta, sums);
        } else {
            store(false, false, a, b, c, q, m, n, k, tail, lda, ldb, ldc, row0, col0, alpha, beta, sums);
        }
    }
};

fn zynum_gemm_nn_f64_tensor(a: [*]const f64, b: [*]const f64, c: [*]f64, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f64, beta: f64) callconv(.nvptx_kernel) void {
    Device.run(a, b, c, m, n, k, lda, ldb, ldc, alpha, beta);
}

comptime {
    if (on_nvptx) @export(&zynum_gemm_nn_f64_tensor, .{ .name = "zynum_gemm_nn_f64_tensor" });
}
