// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Explicit aligned SIMT FP32 NN GEMM with two shared staging buffers.
//! Launch only on complete tiles, with K divisible by 16.
//! The host requires A/B addresses and column strides to be 16-byte aligned
//! for each active product, along with the standard valid spans and C disjointness.

const plan = @import("../../plan/gemm.zig");
const nvvm = @import("../nvvm.zig");
const builtin = @import("builtin");
const on_nvptx = builtin.target.cpu.arch == .nvptx64;

const Async = Aligned(.f32_aligned);

fn Aligned(comptime variant: plan.Variant) type {
    return struct {
        const tile = variant.kernel().tile;
        const rows: usize = tile.rows;
        const cols: usize = tile.columns;
        const depth: usize = tile.depth;
        const threads: usize = tile.threads;
        const lane_rows = 16;
        const lane_cols = 4;
        const row_groups = rows / lane_rows;
        const vector_width = 4;
        const Sums = [lane_cols][row_groups]f32;

        comptime {
            if (rows % lane_rows != 0 or threads % lane_rows != 0 or cols != threads / lane_rows * lane_cols)
                @compileError("GEMM lane groups must cover the block output exactly");
            const width = threads * vector_width;
            if (depth * rows % width != 0 or depth * cols % width != 0)
                @compileError("GEMM vector copies must cover both shared tiles exactly");
        }

        inline fn at(ld: usize, row: usize, col: usize) usize {
            return col * ld + row;
        }

        const Device = struct {
            var left: [2][depth][rows]f32 align(16) addrspace(.shared) = undefined;
            // Four extra floats retain 16-byte alignment while separating the two
            // half-warp broadcast columns into distinct banks.
            var right: [2][cols][depth + vector_width]f32 align(16) addrspace(.shared) = undefined;

            inline fn copy(stage: usize, a: [*]const f32, b: [*]const f32, lda: usize, ldb: usize, thread: usize, row0: usize, col0: usize, first: usize) void {
                inline for (0..depth * rows / threads / vector_width) |i| {
                    const slot = (i * threads + thread) * vector_width;
                    const p = slot / rows;
                    const row = slot % rows;
                    const src: *addrspace(.global) const f32 = @addrSpaceCast(&a[at(lda, row0 + row, first + p)]);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&left[stage][p][row], src);
                }
                inline for (0..depth * cols / threads / vector_width) |i| {
                    const slot = (i * threads + thread) * vector_width;
                    const p = slot % depth;
                    const col = slot / depth;
                    const src: *addrspace(.global) const f32 = @addrSpaceCast(&b[at(ldb, first + p, col0 + col)]);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&right[stage][col][p], src);
                }
                nvvm.@"llvm.nvvm.cp.async.commit.group"();
            }

            inline fn step(sums: *Sums, stage: usize, qi: usize, qj: usize, p: usize) void {
                var av: [row_groups]f32 = undefined;
                inline for (0..row_groups) |i| av[i] = left[stage][p][qi + i * lane_rows];
                inline for (0..lane_cols) |j| {
                    const bv = right[stage][qj + j][p];
                    inline for (0..row_groups) |i| sums[j][i] = @mulAdd(f32, av[i], bv, sums[j][i]);
                }
            }

            fn run(a: [*]const f32, b: [*]const f32, c: [*]f32, k: usize, lda: usize, ldb: usize, ldc: usize, alpha: f32, beta: f32) void {
                @setFloatMode(.strict);
                const thread: usize = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
                const row0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * rows;
                const col0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"()) * cols;
                const qi = thread % lane_rows;
                const qj = thread / lane_rows * lane_cols;

                if (alpha == 0 or k == 0) {
                    if (beta == 1) return;
                    inline for (0..lane_cols) |j| {
                        inline for (0..row_groups) |i| {
                            const idx = at(ldc, row0 + qi + i * lane_rows, col0 + qj + j);
                            c[idx] = if (beta == 0) 0 else beta * c[idx];
                        }
                    }
                    return;
                }

                var sums: Sums = @splat(@splat(0));
                var stage: usize = 0;
                copy(stage, a, b, lda, ldb, thread, row0, col0, 0);
                nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                var first: usize = 0;
                while (true) {
                    // No lane may refill a prior stage until all readers of that
                    // stage and all asynchronous writes from the current stage finish.
                    nvvm.@"llvm.nvvm.barrier0"();
                    const next = first + depth;
                    if (next < k) copy(stage ^ 1, a, b, lda, ldb, thread, row0, col0, next);
                    for (0..depth) |p| step(&sums, stage, qi, qj, p);
                    if (next == k) break;
                    nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                    first = next;
                    stage ^= 1;
                }

                inline for (0..lane_cols) |j| {
                    inline for (0..row_groups) |i| {
                        const idx = at(ldc, row0 + qi + i * lane_rows, col0 + qj + j);
                        if (beta == 0 and alpha == 1) {
                            c[idx] = sums[j][i];
                        } else {
                            const old = if (beta == 0) 0 else if (beta == 1) c[idx] else beta * c[idx];
                            c[idx] = @mulAdd(f32, alpha, sums[j][i], old);
                        }
                    }
                }
            }
        };

        fn entry(a: [*]const f32, b: [*]const f32, c: [*]f32, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f32, beta: f32) callconv(.nvptx_kernel) void {
            _ = m;
            _ = n;
            Device.run(a, b, c, k, lda, ldb, ldc, alpha, beta);
        }
    };
}
comptime {
    if (on_nvptx) {
        @export(&Async.entry, .{ .name = "zynum_gemm_nn_f32_async_64_32" });
    }
}
