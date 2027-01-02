// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered A B^T over borrowed column-major panels. A lane owns one
//! output, so neither a horizontal sum nor a K reduction is needed.
//! With alpha = 1 and beta = 0, C itself holds each slab's exact prefix.

const std = @import("std");
const builtin = @import("builtin");
const Status = @import("../../../fp_environment.zig").Status;
const matrix = @import("task.zig");
const epilogue = @import("epilogue.zig");
const x86 = @import("../../arch/x86_64/matrix_matrix/simd.zig");
const arm = @import("../../arch/aarch64/features.zig");
const sme = @import("../../arch/aarch64/matrix_matrix/sme_nt.zig");
const Tile = matrix.NTPanel;
const Task = matrix.Task(f64);

pub fn run(task: Task) void {
    return runWithWork(task, &.{});
}

pub fn runWithWork(task: Task, work: []f64) void {
    if (comptime builtin.zig_backend == .stage2_llvm and (x86.tierAvailable(.avx2_fma) or arm.has_asimd)) {
        if (task.alpha == 1 and task.beta == 0 and task.k >= 8) {
            const flags = Status.capture();
            if (flags.allowsOrdered()) {
                const panel = Tile.init(task);
                if (comptime sme.enabled) {
                    if (sme.tryContract(panel, flags.bits)) return;
                }
                if (comptime x86.tierAvailable(.avx512f_fma)) {
                    if (Packed.eligible(panel, work.len)) {
                        Packed.run(panel, work);
                    } else if (panel.m >= 512 and panel.n >= 64 and panel.depth >= 4096) {
                        accumulateTiles(panel);
                    } else accumulateSlab(panel);
                } else accumulateSlab(panel);
                if (!hasNaN(panel)) return;

                // Some vector FMA encodings exchange the NaN operands.
                // Restore the worker's flags and reproduce scalar operand
                // precedence. The overwritten destination is never read.
                flags.restore();
            }
        }
    }
    scalar(task);
}

// Ordered FP64 NT, AVX512F + FMA, default controls. The task owns C and
// a disjoint range of caller memory until the synchronous batch completes.
// Each packed strip holds complete micro-panels. The remainder uses the
// direct kernel with the original leading dimension, without padded reads.
const Packed = struct {
    const rows = 480;
    const columns = 384;
    const depth = 128;
    const mr = 24;
    const nr = 8;

    fn required(panel: Tile) usize {
        const m: usize = @min(rows, panel.m) / mr * mr;
        const n: usize = @min(columns, panel.n) / nr * nr;
        return depth * (m + n);
    }

    fn eligible(panel: Tile, available: usize) bool {
        return panel.m >= 128 and panel.n >= 96 and panel.depth >= 4096 and
            available >= required(panel);
    }

    fn run(panel: Tile, work: []f64) void {
        var j: usize = 0;
        while (j < panel.n) {
            const width = @min(columns, panel.n - j);
            var i: usize = 0;
            while (i < panel.m) {
                var tile = panel.sub(i, j);
                tile.m = @min(rows, tile.m);
                tile.n = width;
                accumulate(tile, work);
                i += tile.m;
            }
            j += width;
        }
    }

    fn copy(comptime width: usize, dst: []f64, src: [*]const f64, ld: usize, count: usize) void {
        // Visit adjacent strips while the same short source window is
        // still hot. Preserve the micro-panel layout and depth order.
        const strips = dst.len / (width * count);
        var start: usize = 0;
        while (start < count) {
            const end = @min(start + 16, count);
            for (0..strips) |strip| {
                const out = dst[strip * width * count ..];
                for (start..end) |p| {
                    @memcpy(out[p * width ..][0..width], src[p * ld + strip * width ..][0..width]);
                }
            }
            start = end;
        }
    }

    fn accumulate(panel: Tile, work: []f64) void {
        const m = panel.m / mr * mr;
        const n = panel.n / nr * nr;
        var start: usize = 0;
        while (start < panel.depth) {
            const count: usize = @min(depth, panel.depth - start);
            var base = panel;
            base.a += start * panel.lda;
            base.b += start * panel.ldb;
            base.first = panel.first and start == 0;
            base.depth = count;
            base.lookahead = 0;
            const left = work[0 .. count * m];
            const right = work[left.len..][0 .. count * n];
            copy(mr, left, base.a, base.lda, count);
            copy(nr, right, base.b, base.ldb, count);
            var i: usize = 0;
            while (i < m) : (i += mr) {
                var row = base.sub(i, 0);
                row.a = left.ptr + i * count;
                row.lda = mr;
                var j: usize = 0;
                while (j < n) : (j += nr) {
                    var cell = row.sub(0, j);
                    cell.b = right.ptr + j * count;
                    cell.ldb = nr;
                    Microkernel(8, mr / 8, nr).runPacked(cell);
                }
                if (n < panel.n) slab512(row.sub(0, n), mr, panel.n - n);
            }
            if (m < panel.m) slab512(base.sub(m, 0), panel.m - m, panel.n);
            start += count;
        }
    }
};

// Keep the output tile hot across K slabs. Each entry still sees every
// FMA in input order. A tile owns disjoint C elements, so the enclosing
// status check and NaN replay still cover the original panel.
fn accumulateTiles(panel: Tile) void {
    var j: usize = 0;
    while (j < panel.n) {
        const cols = @min(panel.n - j, 192);
        var i: usize = 0;
        while (i < panel.m) {
            var tile = panel.sub(i, j);
            tile.m = @min(tile.m, 384);
            tile.n = cols;
            accumulateSlab(tile);
            i += tile.m;
        }
        j += cols;
    }
}

fn scalar(task: Task) void {
    @setFloatMode(.strict);
    for (task.n0..task.n1) |j| {
        for (0..task.m) |i| {
            var sum: f64 = 0;
            for (0..task.k) |k| {
                const a = task.a[matrix.matIndex(task.lda, i, k)];
                const b = task.b[matrix.matIndex(task.ldb, j, k)];
                sum = @mulAdd(f64, a, b, sum);
            }
            task.c[matrix.matIndex(task.ldc, i, j)] = epilogue.applyTaskScalar(f64, task, sum, i, j);
        }
    }
}

pub fn hasNaN(tile: Tile) bool {
    for (0..tile.n) |j| for (tile.c[j * tile.ldc ..][0..tile.m]) |value| {
        const bits: u64 = @bitCast(value);
        if (bits & 0x7fff_ffff_ffff_ffff > 0x7ff0_0000_0000_0000) return true;
    };
    return false;
}

fn Microkernel(comptime lanes: usize, comptime vectors: usize, comptime columns: usize) type {
    const Vec = @Vector(lanes, f64);
    const Acc = [columns][vectors]Vec;
    comptime std.debug.assert(vectors * columns <= 24);
    return struct {
        inline fn offset(comptime i: usize, last: usize) usize {
            return if (i + 1 == vectors) last else i * lanes;
        }

        inline fn step(acc: *Acc, a: [*]const f64, b: [*]const f64, last: usize) void {
            @setFloatMode(.strict);
            var av: [vectors]Vec = undefined;
            inline for (0..vectors) |i| av[i] = @as(*align(8) const Vec, @ptrCast(a + offset(i, last))).*;
            inline for (0..columns) |j| {
                const broadcast: Vec = @splat(b[j]);
                inline for (0..vectors) |i| acc[j][i] = @mulAdd(Vec, av[i], broadcast, acc[j][i]);
            }
        }

        inline fn run(comptime unroll: usize, tile: Tile, last: usize) void {
            evaluate(unroll, false, tile, last);
        }

        inline fn runPacked(tile: Tile) void {
            evaluate(4, true, tile, lanes * (vectors - 1));
        }

        noinline fn evaluate(comptime unroll: usize, comptime contiguous: bool, tile: Tile, offset_last: usize) void {
            const last = if (contiguous) lanes * (vectors - 1) else offset_last;
            const lda = if (contiguous) lanes * vectors else tile.lda;
            const ldb = if (contiguous) columns else tile.ldb;
            // The final vector may share rows with its predecessor. Fetch all
            // prior partial sums before writing either vector back.
            var acc: Acc = undefined;
            inline for (0..columns) |j| inline for (0..vectors) |i| {
                const p: *align(8) const Vec = @ptrCast(tile.c + j *% tile.ldc + offset(i, last));
                acc[j][i] = if (tile.first) @splat(0) else p.*;
            };
            var a = tile.a;
            var b = tile.b;
            var p: usize = 0;
            while (p < tile.depth - tile.depth % unroll) : (p += unroll) {
                if (unroll > 1 and !contiguous) {
                    @prefetch(a + tile.lda *% tile.lookahead, .{ .locality = 3 });
                    @prefetch(b + tile.ldb *% tile.lookahead, .{ .locality = 3 });
                }
                inline for (0..unroll) |_| {
                    step(&acc, a, b, last);
                    a += lda;
                    b += ldb;
                }
            }
            if (unroll > 1) while (p < tile.depth) : (p += 1) {
                step(&acc, a, b, last);
                a += lda;
                b += ldb;
            };
            inline for (0..columns) |j| inline for (0..vectors) |i| {
                const p_out: *align(8) Vec = @ptrCast(tile.c + j *% tile.ldc + offset(i, last));
                p_out.* = acc[j][i];
            };
        }
    };
}

fn sweep(comptime lanes: usize, comptime vectors: usize, comptime width: usize, comptime unroll: usize, t: Tile, height: usize, columns: usize) void {
    var col: usize = 0;
    while (columns - col >= width) : (col += width) {
        Microkernel(lanes, vectors, width).run(unroll, t.sub(0, col), height - lanes);
    }
    inline for (.{ 8, 6, 4, 2, 1 }) |w| {
        if (w < width and columns - col >= w) {
            Microkernel(lanes, vectors, w).run(if (w >= 6) unroll else 1, t.sub(0, col), height - lanes);
            col += w;
        }
    }
}

/// A single remaining output row can share its left operand across columns.
fn oneRow(comptime width: usize, t: Tile) void {
    @setFloatMode(.strict);
    const Vec = @Vector(width, f64);
    var value: Vec = @splat(0);
    if (!t.first) {
        inline for (0..width) |j| value[j] = t.c[j *% t.ldc];
    }
    for (0..t.depth) |p| {
        const av: Vec = @splat(t.a[p *% t.lda]);
        const bv = @as(*align(8) const Vec, @ptrCast(t.b + p *% t.ldb)).*;
        value = @mulAdd(Vec, av, bv, value);
    }
    inline for (0..width) |j| t.c[j *% t.ldc] = value[j];
}

fn rowTail(t: Tile, n: usize) void {
    var j: usize = 0;
    while (n - j >= 8) : (j += 8) oneRow(8, t.sub(0, j));
    inline for (.{ 4, 2, 1 }) |width| {
        if (n - j >= width) {
            oneRow(width, t.sub(0, j));
            j += width;
        }
    }
}

/// Accumulate one packed slab, preserving the preceding K prefix unless
/// panel.first is true. Only call with validated disjoint output storage and
/// default FP controls. The caller owns any NaN or speculative-status retry.
pub fn accumulateSlab(panel: Tile) void {
    const m, const n, const k = .{ panel.m, panel.n, panel.depth };
    const wide = comptime x86.tierAvailable(.avx512f_fma);
    // Favor a longer K block when only a few tiles have to reuse inputs.
    const block: usize = if (m <= 16 or n <= 8) 128 else if (m >= 48 and n >= 32) 64 else 32;
    var p: usize = 0;
    while (p < k) {
        var tile = panel;
        tile.a += p * panel.lda;
        tile.b += p * panel.ldb;
        tile.depth = @min(k - p, block);
        tile.first = panel.first and p == 0;
        // The last prefetch of a slab must still point at an input row.
        tile.lookahead = @min(k - p - tile.depth, 40);
        if (wide) {
            slab512(tile, m, n);
        } else if (comptime arm.has_asimd) {
            slab(2, 4, 6, tile, m, n);
        } else {
            slab(4, 2, 5, tile, m, n);
        }
        p += tile.depth;
    }
}

fn slab(comptime lanes: usize, comptime vectors: usize, comptime width: usize, t: Tile, m: usize, n: usize) void {
    const height = lanes * vectors;
    var i: usize = 0;
    while (m - i >= height) : (i += height) {
        sweep(lanes, vectors, width, 2, t.sub(i, 0), height, n);
    }
    while (m - i >= lanes) : (i += lanes) {
        sweep(lanes, 1, 8, 1, t.sub(i, 0), lanes, n);
    }
    while (i < m) : (i += 1) rowTail(t.sub(i, 0), n);
}

fn slab512(t: Tile, full_m: usize, n: usize) void {
    const w1 = 8;
    const w2 = 12;
    const w3 = 8;
    const unroll = 2;
    // For 25, 33, 41, ... avoid recomputing seven rows in the last
    // 512-bit vector. Traverse one row across the other matrix instead.
    const m = if (full_m % 8 == 1) full_m - 1 else full_m;
    if (m < full_m) rowTail(t.sub(m, 0), n);
    var i: usize = 0;
    while (m - i > 32) : (i += 24) {
        sweep(8, 3, w3, unroll, t.sub(i, 0), 24, n);
    }
    switch (m - i) {
        8 => sweep(8, 1, w1, unroll, t.sub(i, 0), 8, n),
        9...16 => sweep(8, 2, w2, unroll, t.sub(i, 0), m - i, n),
        17...24 => sweep(8, 3, w3, unroll, t.sub(i, 0), m - i, n),
        25...32 => {
            if (m - i == 32 and n % 8 == 0) {
                sweep(8, 3, w3, unroll, t.sub(i, 0), 24, n);
                sweep(8, 1, w1, unroll, t.sub(m - 8, 0), 8, n);
            } else {
                sweep(8, 4, 6, unroll, t.sub(i, 0), m - i, n);
            }
        },
        else => {
            inline for (.{ 4, 2, 1 }) |lanes| {
                if (m - i >= lanes) {
                    sweep(lanes, 1, 8, 1, t.sub(i, 0), lanes, n);
                    i += lanes;
                }
            }
        },
    }
}

/// Exercise the private cache traversal independently of the production
/// size threshold, without exposing an unchecked numerical API.
pub const testing = if (builtin.is_test) struct {
    pub const cacheTiles = accumulateTiles;
    pub const runPacked = Packed.run;
    pub const packedElements = Packed.required;
    pub const canPack = Packed.eligible;
    pub const scalarReference = scalar;
} else struct {};
