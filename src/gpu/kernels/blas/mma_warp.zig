// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Single-warp FP64 NN GEMM for partial tiles and arbitrary valid strides.
//! Each output accumulates ascending groups of four in binary64 MMA, followed
//! by at most three scalar FMA steps.

const builtin = @import("builtin");
const plan = @import("../../plan/gemm.zig");
const nvvm = @import("../nvvm.zig");

const depth = 4;
const fragment = 8;
const stages = 8;
const threads = 32;
const columns = 16;

const Panel = struct {
    a: [*]const f64,
    b: [*]const f64,
    c: [*]f64,
    lda: usize,
    ldb: usize,
    ldc: usize,
    height: usize,
    width: usize,
};

const Lane = struct {
    warp_col: usize,
    row: usize,
    b_col: usize,
    c_col: usize,
    p: usize,

    inline fn fromThread(thread: usize) Lane {
        const group = thread % threads / depth;
        const p = thread % depth;
        const warp_col = thread / threads * columns;
        return .{
            .warp_col = warp_col,
            .row = group,
            .b_col = warp_col + group,
            .c_col = warp_col + 2 * p,
            .p = p,
        };
    }
};

fn Kernel(comptime rows: usize) type {
    const row_groups = rows / fragment;
    const column_groups = columns / fragment;
    const Sums = [column_groups][row_groups]nvvm.Pair;

    return struct {
        inline fn contract(panel: Panel, q: Lane, tail: usize) Sums {
            var sums: Sums = @splat(@splat(.{ .x = 0, .y = 0 }));
            const group = depth * stages;
            var first: usize = 0;
            while (tail - first >= group) : (first += group) {
                stripe(stages, panel, q, first, &sums);
            }
            while (first < tail) : (first += depth) {
                stripe(1, panel, q, first, &sums);
            }
            return sums;
        }

        // Stage the loads ahead of MMA. Clamp operand coordinates for a
        // partial tile so every lane can participate with valid addresses.
        // Clamped rows and columns contribute only to discarded outputs.
        inline fn stripe(comptime count: usize, panel: Panel, q: Lane, first: usize, sums: *Sums) void {
            var lhs: [count][row_groups]f64 = undefined;
            var rhs: [count][column_groups]f64 = undefined;
            inline for (0..count) |t| {
                const p = first + t * depth + q.p;
                inline for (0..row_groups) |i| {
                    const row = q.row + i * fragment;
                    lhs[t][i] = panel.a[p * panel.lda + @min(row, panel.height - 1)];
                }
                inline for (0..column_groups) |j| {
                    const col = q.b_col + j * fragment;
                    rhs[t][j] = panel.b[@min(col, panel.width - 1) * panel.ldb + p];
                }
            }
            inline for (0..count) |t| {
                inline for (0..column_groups) |j| {
                    inline for (0..row_groups) |i| {
                        const old = sums[j][i];
                        sums[j][i] = nvvm.@"llvm.nvvm.mma.m8n8k4.row.col.f64"(lhs[t][i], rhs[t][j], old.x, old.y);
                    }
                }
            }
        }

        inline fn finishTail(sums: *Sums, panel: Panel, q: Lane, tail: usize, k: usize) void {
            // Only actual K terms participate, with the same scalar FMA order.
            for (tail..k) |p| {
                var lhs: [row_groups]f64 = undefined;
                inline for (0..row_groups) |i| {
                    const row = q.row + i * fragment;
                    lhs[i] = if (row < panel.height) panel.a[p * panel.lda + row] else 0;
                }
                inline for (0..column_groups) |j| {
                    const col = q.c_col + j * fragment;
                    if (col < panel.width) {
                        const rhs = panel.b[col * panel.ldb + p];
                        inline for (0..row_groups) |i| {
                            sums[j][i].x = @mulAdd(f64, lhs[i], rhs, sums[j][i].x);
                        }
                    }
                    if (col + 1 < panel.width) {
                        const rhs = panel.b[(col + 1) * panel.ldb + p];
                        inline for (0..row_groups) |i| {
                            sums[j][i].y = @mulAdd(f64, lhs[i], rhs, sums[j][i].y);
                        }
                    }
                }
            }
        }

        inline fn store(comptime complete: bool, panel: Panel, q: Lane, sums: Sums, alpha: f64, beta: f64) void {
            inline for (0..column_groups) |j| {
                inline for (0..row_groups) |i| {
                    const row = q.row + i * fragment;
                    inline for (0..2) |e| {
                        const col = q.c_col + j * fragment + e;
                        if (complete or (row < panel.height and col < panel.width)) {
                            const at = col * panel.ldc + row;
                            const sum = if (e == 0) sums[j][i].x else sums[j][i].y;
                            if (alpha == 1 and beta == 0) {
                                panel.c[at] = sum;
                            } else {
                                const old = if (beta == 0) 0 else if (beta == 1) panel.c[at] else beta * panel.c[at];
                                panel.c[at] = @mulAdd(f64, alpha, sum, old);
                            }
                        }
                    }
                }
            }
        }

        inline fn scale(c: [*]f64, ldc: usize, height: usize, width: usize, thread: usize, beta: f64) void {
            inline for (0..rows * columns / threads) |i| {
                const slot = i * threads + thread;
                const row = slot % rows;
                const col = slot / rows;
                if (row < height and col < width) {
                    const at = col * ldc + row;
                    c[at] = if (beta == 0) 0 else beta * c[at];
                }
            }
        }

        fn entry(a: [*]const f64, b: [*]const f64, c: [*]f64, m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: f64, beta: f64) callconv(.nvptx_kernel) void {
            const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const row0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * rows;
            const col0 = @as(usize, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"()) * columns;
            const height = @min(m -| row0, rows);
            const width = @min(n -| col0, columns);
            if (height == 0 or width == 0) return;
            if (alpha == 0 or k == 0) {
                if (beta == 1) return;
                return scale(c + col0 * ldc + row0, ldc, height, width, thread, beta);
            }
            const q = Lane.fromThread(thread);
            if (q.warp_col >= width) return;
            const panel: Panel = .{
                .a = a + row0,
                .b = b + col0 * ldb,
                .c = c + col0 * ldc + row0,
                .lda = lda,
                .ldb = ldb,
                .ldc = ldc,
                .height = height,
                .width = width,
            };
            const complete = rows <= height and q.warp_col + columns <= width;
            const tail = k - k % depth;
            var sums: Sums = @splat(@splat(.{ .x = 0, .y = 0 }));
            if (tail != 0) {
                sums = contract(panel, q, tail);
            }
            if (tail != k) finishTail(&sums, panel, q, tail, k);
            if (complete) {
                store(true, panel, q, sums, alpha, beta);
            } else {
                store(false, panel, q, sums, alpha, beta);
            }
        }
    };
}

comptime {
    if (builtin.target.cpu.arch == .nvptx64) {
        for (.{ plan.Variant.warp_8, plan.Variant.warp_16 }) |variant| {
            const kernel = variant.kernel();
            const tile = kernel.tile;
            if (tile.columns != columns or tile.threads != threads or tile.depth != depth or tile.rows % fragment != 0)
                @compileError("single-warp GEMM launch does not match the MMA layout");
            @export(&Kernel(tile.rows).entry, .{ .name = kernel.name });
        }
    }
}
