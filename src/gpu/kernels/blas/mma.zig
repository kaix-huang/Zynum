// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! FP64 MMA for arbitrary column-major strides. A CTA owns four warp
//! tiles. Each warp accumulates a grid of m8n8k4 fragments in registers.
//! The old image entry retains its 64 × 64 launch contract.

const builtin = @import("builtin");
const plan = @import("../../plan/gemm.zig");
const nvvm = @import("../nvvm.zig");
const mma_depth = 4;
const fragment = 8;

inline fn offset(comptime index: usize, comptime stride: usize) u32 {
    return index * stride;
}

inline fn matrixIndex(ld: u32, row: u32, column: u32) usize {
    return @as(usize, column) * ld + row;
}

const Block = struct {
    m: u32,
    n: u32,
    row0: u32,
    col0: u32,
};

const Inputs = struct {
    a: [*]const f64,
    b: [*]const f64,
    lda: u32,
    ldb: u32,
};

const Lane = struct {
    row: u32,
    b_column: u32,
    c_column: u32,
    p: u32,
};

inline fn copyElement(
    dest: *addrspace(.shared) f64,
    base: [*]const f64,
    index: usize,
    live: bool,
) void {
    // A masked lane issues the same copy with zero valid bytes.
    const source: *addrspace(.global) const f64 = @addrSpaceCast(&base[if (live) index else 0]);
    nvvm.@"llvm.nvvm.cp.async.ca.shared.global.8.s"(dest, source, if (live) 8 else 0);
}

fn Kernel(comptime variant: plan.Variant) type {
    const tile = variant.kernel().tile;
    const rows = tile.rows;
    const columns = tile.columns;
    const threads = tile.threads;
    const depth = tile.depth;
    const warp_rows = rows / 2;
    const warp_columns = columns / 2;
    tile.checkMmaCoverage(warp_rows, warp_columns);
    if (rows & (rows - 1) != 0 or columns & (columns - 1) != 0 or
        depth & (depth - 1) != 0 or depth % mma_depth != 0 or
        depth * rows % threads != 0 or depth * columns % threads != 0 or
        warp_rows % fragment != 0 or warp_columns % fragment != 0)
        @compileError("MMA panel geometry must tile copies, fragments and u32 axes exactly");

    const Sums = [warp_columns / fragment][warp_rows / fragment]nvvm.Pair;
    const Panel = struct {
        left: [depth * rows]f64,
        right: [depth * (columns + 1)]f64,
    };
    return struct {
        var panels: [2]Panel align(16) addrspace(.shared) = undefined;

        fn laneFor(thread: u32) Lane {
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

        // Spread each warp's four K lanes across shared-memory banks.
        // A permutes rows within a column. B pads each four-row group.
        inline fn leftIndex(p: u32, row: u32) u32 {
            return p * rows + (row ^ (p % mma_depth * mma_depth));
        }

        inline fn rightIndex(p: u32, column: u32) u32 {
            return (p / mma_depth * (columns + 1) + column) * mma_depth + p % mma_depth;
        }

        inline fn prefetch(
            panel: *addrspace(.shared) Panel,
            block: Block,
            ab: Inputs,
            thread: u32,
            first: u32,
            length: u32,
        ) void {
            inline for (0..depth * rows / threads) |i| {
                const slot: u32 = offset(i, threads) + thread;
                const p = slot / rows;
                const row = block.row0 + slot % rows;
                copyElement(&panel.left[leftIndex(p, slot % rows)], ab.a, matrixIndex(ab.lda, row, first + p), p < length and row < block.m);
            }
            inline for (0..depth * columns / threads) |i| {
                const slot: u32 = offset(i, threads) + thread;
                const p = slot % depth;
                const col = slot / depth;
                copyElement(&panel.right[rightIndex(p, col)], ab.b, matrixIndex(ab.ldb, first + p, block.col0 + col), p < length and block.col0 + col < block.n);
            }
            nvvm.@"llvm.nvvm.cp.async.commit.group"();
        }

        inline fn step(sums: *Sums, panel: *addrspace(.shared) const Panel, q: Lane, p: u32) void {
            var av: [warp_rows / fragment]f64 = undefined;
            inline for (0..av.len) |i| av[i] = panel.left[leftIndex(p + q.p, q.row + offset(i, fragment))];
            inline for (0..warp_columns / fragment) |j| {
                const bv = panel.right[rightIndex(p + q.p, q.b_column + offset(j, fragment))];
                inline for (0..av.len) |i| {
                    const old = sums[j][i];
                    sums[j][i] = nvvm.@"llvm.nvvm.mma.m8n8k4.row.col.f64"(av[i], bv, old.x, old.y);
                }
            }
        }

        inline fn scale(c: [*]f64, ldc: u32, block: Block, thread: u32, beta: f64) void {
            if (beta == 1) return;
            inline for (0..rows * columns / threads) |i| {
                const slot: u32 = offset(i, threads) + thread;
                const row = block.row0 + slot % rows;
                const col = block.col0 + slot / rows;
                if (row < block.m and col < block.n) {
                    const at = matrixIndex(ldc, row, col);
                    c[at] = if (beta == 0) 0 else beta * c[at];
                }
            }
        }

        // Apply only the real K remainder. Each lane reuses its A rows
        // across every B pair, with one ordered FMA per remaining term.
        inline fn finish(sums: *Sums, q: Lane, block: Block, ab: Inputs, tail: u32, k: u32) void {
            var p = tail;
            while (p < k) : (p += 1) {
                var av: [warp_rows / fragment]f64 = undefined;
                inline for (0..av.len) |i| {
                    const row: u32 = block.row0 + q.row + offset(i, fragment);
                    av[i] = if (row < block.m) ab.a[matrixIndex(ab.lda, row, p)] else 0;
                }
                inline for (0..warp_columns / fragment) |j| {
                    const col: u32 = block.col0 + q.c_column + offset(j, fragment);
                    const x = if (col < block.n) ab.b[matrixIndex(ab.ldb, p, col)] else 0;
                    const y = if (col + 1 < block.n) ab.b[matrixIndex(ab.ldb, p, col + 1)] else 0;
                    inline for (0..av.len) |i| {
                        const old = sums[j][i];
                        sums[j][i] = .{ .x = @mulAdd(f64, av[i], x, old.x), .y = @mulAdd(f64, av[i], y, old.y) };
                    }
                }
            }
        }

        inline fn store(
            comptime full_tile: bool,
            c: [*]f64,
            ldc: u32,
            block: Block,
            q: Lane,
            sums: Sums,
            alpha: f64,
            beta: f64,
        ) void {
            inline for (0..warp_columns / fragment) |j| {
                inline for (0..warp_rows / fragment) |i| {
                    const row: u32 = block.row0 + q.row + offset(i, fragment);
                    inline for (0..2) |element| {
                        const col: u32 = block.col0 + q.c_column + offset(j, fragment) + @as(u32, element);
                        if (full_tile or (row < block.m and col < block.n)) {
                            const at = matrixIndex(ldc, row, col);
                            const sum = if (element == 0) sums[j][i].x else sums[j][i].y;
                            const previous = if (beta == 0) 0 else if (beta == 1) c[at] else beta * c[at];
                            c[at] = if (beta == 0 and alpha == 1) sum else @mulAdd(f64, alpha, sum, previous);
                        }
                    }
                }
            }
        }

        fn entry(
            a: [*]const f64,
            b: [*]const f64,
            c: [*]f64,
            m: u32,
            n: u32,
            k: u32,
            lda: u32,
            ldb: u32,
            ldc: u32,
            alpha: f64,
            beta: f64,
        ) callconv(.nvptx_kernel) void {
            const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const bx = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const by = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"();
            if (variant == .tensor) {
                // Raw callers of the legacy entry may overlaunch. Check the
                // entire block before forming its 32-bit origin or waiting.
                if (m == 0 or n == 0 or bx > (m - 1) / rows or by > (n - 1) / columns or
                    nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.z"() != 0) return;
            }
            const block = Block{ .m = m, .n = n, .row0 = bx * rows, .col0 = by * columns };
            if (alpha == 0 or k == 0) {
                scale(c, ldc, block, thread, beta);
                return;
            }
            const ab = Inputs{ .a = a, .b = b, .lda = lda, .ldb = ldb };
            const q = laneFor(thread);
            const full_tile = m - block.row0 >= rows and n - block.col0 >= columns;
            const tail = k - k % mma_depth;
            var sums: Sums = @splat(@splat(.{ .x = 0, .y = 0 }));
            if (tail != 0) {
                var stage: u32 = 0;
                var first: u32 = 0;
                var length = @min(tail, depth);
                prefetch(&panels[stage], block, ab, thread, first, length);
                while (true) {
                    // This thread's copies are complete. The CTA then publishes
                    // this panel and retires every reader of the other panel.
                    nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
                    nvvm.@"llvm.nvvm.barrier0"();
                    const next = first + length;
                    const next_length = @min(tail - next, depth);
                    if (next_length != 0) {
                        prefetch(&panels[stage ^ 1], block, ab, thread, next, next_length);
                    }
                    var p: u32 = 0;
                    while (p < length) : (p += mma_depth) step(&sums, &panels[stage], q, p);
                    if (next_length == 0) break;
                    first = next;
                    length = next_length;
                    stage ^= 1;
                }
            }
            if (tail != k) finish(&sums, q, block, ab, tail, k);
            if (full_tile and alpha == 1 and beta == 0) {
                store(true, c, ldc, block, q, sums, 1, 0);
            } else {
                store(false, c, ldc, block, q, sums, alpha, beta);
            }
        }
    };
}

comptime {
    if (builtin.target.cpu.arch == .nvptx64) {
        for (.{ plan.Variant.tensor, plan.Variant.streamed }) |variant| {
            @export(&Kernel(variant).entry, .{ .name = variant.kernel().name });
        }
    }
}
