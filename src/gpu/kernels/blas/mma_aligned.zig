// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Explicit binary64 tensor-core NN GEMM for NVIDIA targets with FP64 MMA.
//! Full tiles, K divisible by 16, both A and B 16-byte aligned at
//! each column. Four-term MMA grouping is explicitly requested by the caller.
const plan = @import("../../plan/gemm.zig");
const nvvm = @import("../nvvm.zig");
const builtin = @import("builtin");
const on_nvptx = builtin.target.cpu.arch == .nvptx64;

const Pair = nvvm.Pair;

const Small = Aligned(.small, 16, 8);
const Medium = Aligned(.medium, 16, 16);
const Large = Aligned(.large, 32, 16);

fn Aligned(comptime variant: plan.Variant, comptime warp_rows: usize, comptime warp_columns: usize) type {
    return struct {
        const launch_tile = variant.kernel().tile;
        const rows: usize = launch_tile.rows;
        const columns: usize = launch_tile.columns;
        const depth: usize = launch_tile.depth;
        const threads: usize = launch_tile.threads;
        const mma_depth = 4;
        const fragment = 8;

        comptime {
            launch_tile.checkMmaCoverage(warp_rows, warp_columns);
            const width = threads * 2;
            if (depth * rows % width != 0 or depth * columns % width != 0)
                @compileError("GEMM vector copies must cover both shared tiles exactly");
        }
        const compact = rows == 64 and columns == 64;
        const SharedIndex = if (compact) u32 else usize;

        const Sums = [warp_columns / fragment][warp_rows / fragment]Pair;

        const Lane = struct {
            row: SharedIndex,
            b_column: SharedIndex,
            c_column: SharedIndex,
            p: SharedIndex,
        };

        fn laneFor(thread: SharedIndex) Lane {
            const warp = thread / 32;
            const group = thread % 32 / 4;
            const p = thread % 4;
            const warp_col = (warp / 2) * @as(SharedIndex, warp_columns);
            return .{
                .row = (warp % 2) * @as(SharedIndex, warp_rows) + group,
                .b_column = warp_col + group,
                .c_column = warp_col + 2 * p,
                .p = p,
            };
        }

        inline fn matrixIndex(ld: usize, row: usize, column: usize) usize {
            return column * ld + row;
        }

        inline fn leftIndex(p: SharedIndex, row: SharedIndex) SharedIndex {
            return p * @as(SharedIndex, rows) + (row ^ (p % mma_depth * fragment));
        }

        inline fn rightIndex(p: SharedIndex, column: SharedIndex) SharedIndex {
            return (p / mma_depth * @as(SharedIndex, columns) + column) * mma_depth + p % mma_depth;
        }

        const Device = struct {
            var left: [2][depth * rows]f64 align(16) addrspace(.shared) = undefined;
            var right: [2][depth * columns]f64 align(16) addrspace(.shared) = undefined;

            inline fn copy(
                buf: SharedIndex,
                a: [*]const f64,
                b: [*]const f64,
                thread: SharedIndex,
                lda: usize,
                ldb: usize,
                row0: usize,
                col0: usize,
                first: usize,
            ) void {
                inline for (0..depth * rows / threads / 2) |i| {
                    const slot = 2 * (@as(SharedIndex, i * threads) + thread);
                    const p = slot / @as(SharedIndex, rows);
                    const row = slot % @as(SharedIndex, rows);
                    const source: *addrspace(.global) const f64 = @addrSpaceCast(&a[matrixIndex(lda, row0 + row, first + p)]);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&left[buf][leftIndex(p, row)], source);
                }
                inline for (0..depth * columns / threads / 2) |i| {
                    const slot = 2 * (@as(SharedIndex, i * threads) + thread);
                    // Enumerate the large tile's packed B destination in
                    // four-K groups, one contiguous pair per lane.
                    const p = if (compact) slot / @as(SharedIndex, columns * mma_depth) * mma_depth + slot % mma_depth else slot % depth;
                    const col = if (compact) slot / mma_depth % @as(SharedIndex, columns) else slot / depth;
                    const source: *addrspace(.global) const f64 = @addrSpaceCast(&b[matrixIndex(ldb, first + p, col0 + col)]);
                    const destination = if (compact) slot else rightIndex(p, col);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&right[buf][destination], source);
                }
                nvvm.@"llvm.nvvm.cp.async.commit.group"();
            }

            inline fn step(sums: *Sums, stage: SharedIndex, q: Lane, p: SharedIndex) void {
                var av: [warp_rows / fragment]f64 = undefined;
                inline for (0..av.len) |i| av[i] = left[stage][leftIndex(p + q.p, q.row + @as(SharedIndex, i * fragment))];
                inline for (0..warp_columns / fragment) |j| {
                    const bv = right[stage][rightIndex(p + q.p, q.b_column + @as(SharedIndex, j * fragment))];
                    inline for (0..av.len) |i| {
                        const old = sums[j][i];
                        sums[j][i] = nvvm.@"llvm.nvvm.mma.m8n8k4.row.col.f64"(av[i], bv, old.x, old.y);
                    }
                }
            }

            inline fn compactUpdate(sums: *Sums, stage: u32, a_offsets: [warp_rows / fragment]u32, b_offset: u32) void {
                const a_panel = &left[stage];
                const b_panel = &right[stage];
                inline for (0..depth / mma_depth) |step_index| {
                    var av: [warp_rows / fragment]f64 = undefined;
                    inline for (0..av.len) |i| av[i] = a_panel[a_offsets[i] + step_index * mma_depth * rows];
                    inline for (0..warp_columns / fragment) |j| {
                        const bv = b_panel[b_offset + j * fragment * mma_depth + step_index * columns * mma_depth];
                        inline for (0..av.len) |i| {
                            const old = sums[j][i];
                            sums[j][i] = nvvm.@"llvm.nvvm.mma.m8n8k4.row.col.f64"(av[i], bv, old.x, old.y);
                        }
                    }
                }
            }

            fn run(a: [*]const f64, b: [*]const f64, c: [*]f64, k: usize, lda: usize, ldb: usize, ldc: usize, alpha: f64, beta: f64) void {
                @setFloatMode(.strict);
                const thread: SharedIndex = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
                const row0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * rows;
                const col0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"()) * columns;
                if (alpha == 0 or k == 0) {
                    if (beta == 1) return;
                    inline for (0..rows * columns / threads) |i| {
                        const slot = i * threads + thread;
                        const at = matrixIndex(ldc, row0 + slot % rows, col0 + slot / rows);
                        c[at] = if (beta == 0) 0 else beta * c[at];
                    }
                    return;
                }

                const q = laneFor(thread);
                var sums: Sums = @splat(@splat(.{ .x = 0, .y = 0 }));
                if (compact) {
                    // Each lane retains its swizzle for all four MMA groups.
                    // Keep those groups in ascending K order.
                    var a_offsets: [warp_rows / fragment]u32 = undefined;
                    inline for (&a_offsets, 0..) |*index, i|
                        index.* = leftIndex(q.p, q.row + @as(u32, i * fragment));
                    const b_offset = rightIndex(q.p, q.b_column);
                    var stage: u32 = 0;
                    var first: usize = 0;
                    copy(stage, a, b, thread, lda, ldb, row0, col0, first);
                    while (true) {
                        nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                        nvvm.@"llvm.nvvm.barrier0"();
                        const next = first + depth;
                        if (next < k) copy(stage ^ 1, a, b, thread, lda, ldb, row0, col0, next);
                        compactUpdate(&sums, stage, a_offsets, b_offset);
                        if (next >= k) break;
                        first = next;
                        stage ^= 1;
                    }
                } else {
                    var stage: usize = 0;
                    copy(stage, a, b, thread, lda, ldb, row0, col0, 0);
                    nvvm.@"llvm.nvvm.cp.async.wait.group"(0);

                    var first: usize = 0;
                    while (true) {
                        // Wait for all writes to this stage and all reads of the previous
                        // stage before any lane can issue copies into that previous stage.
                        nvvm.@"llvm.nvvm.barrier0"();
                        const next = first + depth;
                        if (next < k) copy(stage ^ 1, a, b, thread, lda, ldb, row0, col0, next);
                        for (0..depth / mma_depth) |i| step(&sums, stage, q, i * mma_depth);
                        if (next == k) break;
                        nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                        first = next;
                        stage ^= 1;
                    }
                }

                inline for (0..warp_columns / fragment) |j| {
                    inline for (0..warp_rows / fragment) |i| {
                        const row = row0 + q.row + i * fragment;
                        inline for (0..2) |e| {
                            const col = col0 + q.c_column + j * fragment + e;
                            const at = matrixIndex(ldc, row, col);
                            const sum = if (e == 0) sums[j][i].x else sums[j][i].y;
                            if (compact) {
                                const old = if (beta == 0) 0 else if (beta == 1) c[at] else beta * c[at];
                                c[at] = if (beta == 0 and alpha == 1) sum else @mulAdd(f64, alpha, sum, old);
                            } else if (beta == 0 and alpha == 1) {
                                c[at] = sum;
                            } else {
                                const old = if (beta == 0) 0 else if (beta == 1) c[at] else beta * c[at];
                                c[at] = @mulAdd(f64, alpha, sum, old);
                            }
                        }
                    }
                }
            }
        };

        fn entry(a: [*]const f64, b: [*]const f64, c: [*]f64, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f64, beta: f64) callconv(.nvptx_kernel) void {
            _ = m;
            _ = n;
            Device.run(a, b, c, k, lda, ldb, ldc, alpha, beta);
        }
    };
}
comptime {
    if (on_nvptx) {
        @export(&Small.entry, .{ .name = "zynum_gemm_nn_f64_mma_32_16" });
        @export(&Medium.entry, .{ .name = "zynum_gemm_nn_f64_mma_32_32" });
        @export(&Large.entry, .{ .name = "zynum_gemm_nn_f64_mma_64_64" });
    }
}
