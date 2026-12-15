// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Real column-major GEMV. The host validates spans and launches on the
//! session stream. Each output has a single writer in every kernel.
const std = @import("std");
const nvvm = @import("../nvvm.zig");
const warp_ops = @import("../warp.zig");

const warp_size = warp_ops.width;
const shape = @import("../../plan/gemv.zig");
const Tile = shape.Tile;
const name = shape.name;
const transpose_warp_columns = shape.transpose_warp_columns;
const transpose_warp_threads = shape.transpose_warp_threads;
const transpose_grid_width = shape.transpose_grid_width;
const transpose_block_threads = shape.transpose_block_threads;

inline fn globalThread() u64 {
    const lane = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    const threads = nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.x"();
    return @as(u64, block) * threads + lane;
}

fn Module(comptime T: type) type {
    return struct {
        inline fn store(y: *T, sum: T, alpha: T, beta: T) void {
            @setFloatMode(.strict);
            if (beta == 0) {
                y.* = alpha * sum;
            } else {
                y.* = @mulAdd(T, alpha, sum, beta * y.*);
            }
        }

        fn scale(y: [*]T, len: u32, incy: u32, beta: T) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const index = globalThread();
            if (index >= len) return;
            const at = index * incy;
            y[at] = if (beta == 0) 0 else beta * y[at];
        }

        fn ordered(comptime transposed: bool) type {
            return struct {
                fn entry(a: [*]const T, x: [*]const T, y: [*]T, len: u32, depth: u32, lda: u32, incx: u32, incy: u32, alpha: T, beta: T) callconv(.nvptx_kernel) void {
                    @setFloatMode(.strict);
                    const index = globalThread();
                    if (index >= len) return;
                    // In N, warp lanes load consecutive rows and broadcast x.
                    // In T, each thread walks one contiguous matrix column.
                    const start = if (transposed) index * lda else index;
                    const step = if (transposed) 1 else lda;
                    var sum: T = 0;
                    var q: u64 = 0;
                    // Expose independent loads while keeping one ordered FMA chain.
                    while (q + 4 <= depth) : (q += 4) {
                        inline for (0..4) |j| {
                            sum = @mulAdd(T, a[start + (q + j) * step], x[(q + j) * incx], sum);
                        }
                    }
                    while (q < depth) : (q += 1) {
                        sum = @mulAdd(T, a[start + q * step], x[q * incx], sum);
                    }
                    store(&y[index * incy], sum, alpha, beta);
                }
            };
        }

        fn warpTranspose(a: [*]const T, x: [*]const T, y: [*]T, len: u32, depth: u32, lda: u32, incx: u32, incy: u32, alpha: T, beta: T) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const thread = globalThread();
            const column = thread / warp_size;
            const lane = thread % warp_size;
            // Block size is a multiple of 32, so whole warps exit together.
            if (column >= len) return;
            const start = column * lda;
            var sum: T = 0;
            var q = lane;
            while (q < depth) : (q += warp_size) {
                sum = @mulAdd(T, a[start + q], x[q * incx], sum);
            }
            // In the reduction tail, lanes with no terms still participate.
            inline for (.{ 16, 8, 4, 2, 1 }) |distance| sum += warp_ops.readXor(T, sum, distance);
            if (lane == 0) store(&y[column * incy], sum, alpha, beta);
        }
    };
}

fn TileN(comptime T: type, comptime tile: Tile, comptime split: u32) type {
    if (split != 1 and (tile.Index != u64 or tile.width != 1))
        @compileError("split GEMV requires scalar rows and wide partition offsets");
    const Index = tile.Index;
    const Pack = @Vector(tile.width, T);
    const lane_rows = tile.lane_rows;
    const threads = tile.threads;
    const unroll = tile.unroll;
    const lanes_per_column_group = warp_size / lane_rows;
    const warps = threads / warp_size;
    const columns_per_block = threads / lane_rows;
    return struct {
        var partials: [warps][lane_rows]Pack align(16) addrspace(.shared) = undefined;

        inline fn accumulate(a: [*]const T, x: [*]const T, row: Index, col: anytype, lda: u32, incx: u32, sum: Pack) Pack {
            @setFloatMode(.strict);
            const p: *align(@sizeOf(Pack)) const Pack = @ptrCast(@alignCast(a + (col * lda + row)));
            return @mulAdd(Pack, p.*, @as(Pack, @splat(x[col * incx])), sum);
        }

        inline fn reduceLanes(sum: Pack) Pack {
            @setFloatMode(.strict);
            var total = sum;
            inline for (0..@ctz(lanes_per_column_group)) |i| {
                const distance = @as(u32, warp_size / 2) >> @as(u5, @intCast(i));
                var peer: Pack = undefined;
                inline for (0..tile.width) |j| peer[j] = warp_ops.readXor(T, total[j], distance);
                total += peer;
            }
            return total;
        }

        fn entry(a: [*]const T, x: [*]const T, y: [*]T, len: u32, depth: u32, lda: u32, incx: u32, incy: u32, alpha: T, beta: T) callconv(.nvptx_kernel) void {
            run(a, x, y, len, depth, lda, incx, incy, alpha, beta);
        }

        fn partial(a: [*]const T, x: [*]const T, workspace: [*]T, len: u32, depth: u32, lda: u32, incx: u32) callconv(.nvptx_kernel) void {
            run(a, x, workspace, len, depth, lda, incx, 1, 1, 0);
        }

        inline fn run(a: [*]const T, x: [*]const T, y: [*]T, len: u32, depth: u32, lda: u32, incx: u32, incy: u32, alpha: T, beta: T) void {
            @setFloatMode(.strict);
            const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const part = if (split == 1) 0 else nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"();
            const row_lane = thread % lane_rows;
            const row = (@as(u64, block) * lane_rows + row_lane) * tile.width;
            const warp = thread / warp_size;
            const lane_group = thread % warp_size / lane_rows;
            const begin: Index = if (split == 1) 0 else @as(u64, depth) * part / split;
            const end = if (split == 1) depth else @as(u64, depth) * (part + 1) / split;
            // Adjacent lanes read adjacent rows from each column, down to
            // one or more full 32-byte sectors for the aligned shapes.
            var sum: Pack = @splat(0);
            var q = begin + thread / lane_rows;
            if (row < len) {
                const input_row: Index = @intCast(row);
                while (q + (unroll - 1) * columns_per_block < end) : (q += unroll * columns_per_block) {
                    inline for (0..unroll) |i| {
                        // For single-row loads the backend can hoist a wide
                        // column base and reuse it for the whole group.
                        const Offset = if (tile.width == 1) usize else Index;
                        const col = q + @as(Offset, @intCast(i)) * columns_per_block;
                        sum = accumulate(a, x, input_row, col, lda, incx, sum);
                    }
                }
                while (q < end) : (q += columns_per_block) {
                    sum = accumulate(a, x, input_row, q, lda, incx, sum);
                }
            }
            // Padded rows and short reductions enter every collective.
            sum = reduceLanes(sum);
            if (lane_group == 0) partials[warp][row_lane] = sum;
            nvvm.@"llvm.nvvm.barrier0"();
            if (warp != 0) return;

            sum = @splat(0);
            var i = lane_group;
            while (i < warps) : (i += lanes_per_column_group) {
                sum += partials[i][row_lane];
            }
            sum = reduceLanes(sum);
            if (lane_group != 0 or row >= len) return;
            if (split == 1) {
                inline for (0..tile.width) |j| Module(T).store(&y[(row + j) * incy], sum[j], alpha, beta);
            } else {
                y[@as(u64, part) * len + row] = sum[0];
            }
        }
    };
}

fn FinishSplitN(comptime T: type, comptime parts: u32) type {
    return struct {
        fn entry(partials: [*]const T, y: [*]T, len: u32, incy: u32, alpha: T, beta: T) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const row = globalThread();
            if (row >= len) return;
            var sum: T = 0;
            inline for (0..parts) |p| sum += partials[@as(u64, p) * len + row];
            Module(T).store(&y[row * incy], sum, alpha, beta);
        }
    };
}

fn BlockTranspose(comptime T: type) type {
    const warps = transpose_block_threads / warp_size;
    return struct {
        var partials: [warps]T addrspace(.shared) = undefined;

        fn entry(a: [*]const T, x: [*]const T, y: [*]T, len: u32, depth: u32, lda: u32, incx: u32, incy: u32, alpha: T, beta: T) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block_x = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const block_y = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"();
            const column = @as(u64, block_y) * transpose_grid_width + block_x;
            if (column >= len) return; // The entire CTA agrees.
            const base = column * lda;
            var sum: T = 0;
            var q: u64 = thread;
            while (q < depth) : (q += transpose_block_threads) {
                sum = @mulAdd(T, a[base + q], x[q * incx], sum);
            }
            inline for (.{ 16, 8, 4, 2, 1 }) |distance| sum += warp_ops.readXor(T, sum, distance);
            if (thread % warp_size == 0) partials[thread / warp_size] = sum;
            nvvm.@"llvm.nvvm.barrier0"();
            if (thread == 0) {
                var total = partials[0];
                inline for (1..warps) |w| total += partials[w];
                Module(T).store(&y[column * incy], total, alpha, beta);
            }
        }
    };
}

comptime {
    if (@import("builtin").target.cpu.arch == .nvptx64) for (.{ f32, f64 }) |T| {
        const tiled = TileN(T, shape.normalTile(T), 1);
        @export(&tiled.entry, .{ .name = name(T, .n_tile) });
        if (T == f32) {
            const narrow = TileN(T, shape.shortTile(), 1);
            @export(&narrow.entry, .{ .name = name(T, .n_tile32) });
        }
        const vectorized = TileN(T, shape.packedTile(T), 1);
        @export(&vectorized.entry, .{ .name = name(T, .n_packed) });
        for (std.enums.values(shape.SplitParts)) |split| {
            const parts = @backingInt(split);
            const plan = shape.splitPlan(T, split);
            const partials = TileN(T, plan.tile, parts);
            @export(&partials.partial, .{ .name = plan.partial });
            @export(&FinishSplitN(T, parts).entry, .{ .name = plan.finish });
        }
        @export(&BlockTranspose(T).entry, .{ .name = name(T, .t_block) });
        const kernels = Module(T);
        @export(&kernels.scale, .{ .name = name(T, .scale) });
        @export(&kernels.ordered(false).entry, .{ .name = name(T, .n) });
        @export(&kernels.ordered(true).entry, .{ .name = name(T, .t) });
        @export(&kernels.warpTranspose, .{ .name = name(T, .t_warp) });
    };
}
