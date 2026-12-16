// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Aligned ordered SIMT NN GEMM for SM80 and newer.
//! Each block computes one complete output tile with an ascending K FMA chain.
//! Active products require 16-byte-aligned A/B addresses and column strides,
//! valid spans, and C disjoint from A and B. C needs only scalar alignment.

const plan = @import("../../plan/gemm.zig");
const nvvm = @import("../nvvm.zig");
const on_nvptx = @import("builtin").target.cpu.arch == .nvptx64;

const Float = Aligned(.f32_aligned, 1);
const Double = Aligned(.f64_aligned, 2);

fn Aligned(comptime variant: plan.Variant, comptime k_unroll: u32) type {
    const kernel = variant.kernel();
    const T = kernel.scalar;
    const tile = kernel.tile;
    const rows: usize = tile.rows;
    const cols: usize = tile.columns;
    const depth: usize = tile.depth;
    const threads: usize = tile.threads;
    const copy_bytes = plan.aligned_copy_bytes;
    // Keep FP32's existing addressing codegen. FP64 shared offsets fit in 32 bits.
    const SharedIndex = if (T == f32) usize else u32;
    return struct {
        const lane_rows = 16;
        const lane_cols = 4;
        const row_groups = rows / lane_rows;
        const vector_width = copy_bytes / @sizeOf(T);
        const Sums = [lane_cols][row_groups]T;

        comptime {
            if (rows % lane_rows != 0 or threads % lane_rows != 0 or cols != threads / lane_rows * lane_cols)
                @compileError("GEMM lane groups must cover the block output exactly");
            if (depth % k_unroll != 0)
                @compileError("GEMM update must unroll a divisor of the K tile");
            const width = threads * vector_width;
            if (depth * rows % width != 0 or depth * cols % width != 0)
                @compileError("GEMM vector copies must cover both shared tiles exactly");
        }

        inline fn at(ld: usize, row: usize, col: usize) usize {
            return col * ld + row;
        }

        const Device = struct {
            var left: [2][depth][rows]T align(copy_bytes) addrspace(.shared) = undefined;
            // An extra copy width keeps each column aligned and separates
            // the two simultaneous half-warp broadcasts into different banks.
            var right: [2][cols][depth + vector_width]T align(copy_bytes) addrspace(.shared) = undefined;

            inline fn copy(stage: SharedIndex, a: [*]const T, b: [*]const T, lda: usize, ldb: usize, thread: SharedIndex, row0: usize, col0: usize, first: usize) void {
                inline for (0..depth * rows / threads / vector_width) |i| {
                    const slot = (@as(SharedIndex, @intCast(i * threads)) + thread) * vector_width;
                    const p = slot / rows;
                    const row = slot % rows;
                    const src: *addrspace(.global) const T = @addrSpaceCast(&a[at(lda, row0 + row, first + p)]);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&left[stage][p][row], src);
                }
                inline for (0..depth * cols / threads / vector_width) |i| {
                    const slot = (@as(SharedIndex, @intCast(i * threads)) + thread) * vector_width;
                    const p = slot % depth;
                    const col = slot / depth;
                    const src: *addrspace(.global) const T = @addrSpaceCast(&b[at(ldb, first + p, col0 + col)]);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&right[stage][col][p], src);
                }
                nvvm.@"llvm.nvvm.cp.async.commit.group"();
            }

            // Factor the per-thread offsets inside each tile. The base
            // pointers advance together along K, keeping these strides invariant.
            inline fn copyFromTile(stage: SharedIndex, a: [*]const T, b: [*]const T, lda: usize, ldb: usize, thread: SharedIndex, row0: usize, col0: usize) void {
                const slot = thread * vector_width;
                const row = slot % rows;
                const col = slot / depth;
                const left_p = slot / rows;
                const right_p = slot % depth;
                const left_k_stride = threads * vector_width / rows;
                const right_column_stride = threads * vector_width / depth;
                const left_src = a + at(lda, row0 + row, left_p);
                const right_src = b + at(ldb, right_p, col0 + col);
                inline for (0..depth * rows / threads / vector_width) |i| {
                    const src: *addrspace(.global) const T = @addrSpaceCast(&left_src[i * left_k_stride * lda]);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&left[stage][left_p + i * left_k_stride][row], src);
                }
                inline for (0..depth * cols / threads / vector_width) |i| {
                    const src: *addrspace(.global) const T = @addrSpaceCast(&right_src[i * right_column_stride * ldb]);
                    nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16"(&right[stage][col + i * right_column_stride][right_p], src);
                }
                nvvm.@"llvm.nvvm.cp.async.commit.group"();
            }

            inline fn step(sums: *Sums, stage: SharedIndex, qi: SharedIndex, qj: SharedIndex, p: SharedIndex) void {
                var av: [row_groups]T = undefined;
                inline for (0..row_groups) |i| av[i] = left[stage][p][qi + i * lane_rows];
                inline for (0..lane_cols) |j| {
                    const bv = right[stage][qj + j][p];
                    inline for (0..row_groups) |i| sums[j][i] = @mulAdd(T, av[i], bv, sums[j][i]);
                }
            }

            const Epilogue = enum { direct, product, accumulate, scale };

            inline fn write(comptime policy: Epilogue, c: [*]T, ldc: usize, row: usize, col: usize, alpha: T, beta: T, sums: Sums) void {
                inline for (0..lane_cols) |j| {
                    inline for (0..row_groups) |i| {
                        const idx = at(ldc, row + i * lane_rows, col + j);
                        const total = sums[j][i];
                        c[idx] = switch (policy) {
                            .direct => total,
                            .product => @mulAdd(T, alpha, total, 0),
                            .accumulate => @mulAdd(T, alpha, total, c[idx]),
                            .scale => @mulAdd(T, alpha, total, beta * c[idx]),
                        };
                    }
                }
            }

            fn run(a: [*]allowzero const T, b: [*]allowzero const T, c: [*]T, k: usize, lda: usize, ldb: usize, ldc: usize, alpha: T, beta: T) void {
                @setFloatMode(.strict);
                const thread: SharedIndex = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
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

                // The input addresses only have to be valid for an active product.
                const left_input: [*]const T = @ptrCast(a);
                const right_input: [*]const T = @ptrCast(b);
                var sums: Sums = @splat(@splat(0));
                var stage: SharedIndex = 0;
                var left_tile = left_input;
                var right_tile = right_input;
                if (T == f64) {
                    copyFromTile(stage, left_tile, right_tile, lda, ldb, thread, row0, col0);
                } else {
                    copy(stage, left_input, right_input, lda, ldb, thread, row0, col0, 0);
                }
                nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                var first: usize = 0;
                while (true) {
                    // Each thread has completed its current stage copies.
                    // The block barrier makes all copies visible and prevents
                    // refilling the prior stage before all readers finish.
                    nvvm.@"llvm.nvvm.barrier0"();
                    const next = first + depth;
                    if (next < k) {
                        if (T == f64) {
                            left_tile += depth * lda;
                            right_tile += depth;
                            copyFromTile(stage ^ 1, left_tile, right_tile, lda, ldb, thread, row0, col0);
                        } else {
                            copy(stage ^ 1, left_input, right_input, lda, ldb, thread, row0, col0, next);
                        }
                    }
                    var p: SharedIndex = 0;
                    while (p < depth) : (p += k_unroll) {
                        inline for (0..k_unroll) |i| step(&sums, stage, qi, qj, p + @as(SharedIndex, @intCast(i)));
                    }
                    if (next == k) break;
                    nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                    first = next;
                    stage ^= 1;
                }

                if (T == f64) {
                    // Select the C read and scalar policy once for the tile.
                    if (beta == 0) {
                        if (alpha == 1)
                            return write(.direct, c, ldc, row0 + qi, col0 + qj, alpha, beta, sums);
                        return write(.product, c, ldc, row0 + qi, col0 + qj, alpha, beta, sums);
                    }
                    if (beta == 1)
                        return write(.accumulate, c, ldc, row0 + qi, col0 + qj, alpha, beta, sums);
                    return write(.scale, c, ldc, row0 + qi, col0 + qj, alpha, beta, sums);
                }

                inline for (0..lane_cols) |j| {
                    inline for (0..row_groups) |i| {
                        const idx = at(ldc, row0 + qi + i * lane_rows, col0 + qj + j);
                        if (beta == 0 and alpha == 1) {
                            c[idx] = sums[j][i];
                        } else {
                            const old = if (beta == 0) 0 else if (beta == 1) c[idx] else beta * c[idx];
                            c[idx] = @mulAdd(T, alpha, sums[j][i], old);
                        }
                    }
                }
            }
        };

        fn entry(a: [*]allowzero const T, b: [*]allowzero const T, c: [*]T, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: T, beta: T) callconv(.nvptx_kernel) void {
            _ = m;
            _ = n;
            Device.run(a, b, c, k, lda, ldb, ldc, alpha, beta);
        }
    };
}
comptime {
    if (on_nvptx) {
        @export(&Float.entry, .{ .name = plan.Variant.f32_aligned.kernel().name });
        @export(&Double.entry, .{ .name = plan.Variant.f64_aligned.kernel().name });
    }
}
