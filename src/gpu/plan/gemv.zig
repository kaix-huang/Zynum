// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One source of launch geometry and bounds for GEMV selection and device specialization.
const std = @import("std");
const limits = @import("limits.zig");
const warp_size = limits.width;

pub const transpose_block_threads = 128;
pub const transpose_grid_width = 1 << 20;
pub const transpose_warp_threads = 128;
pub const transpose_warp_columns = transpose_warp_threads / warp_size;

pub fn name(comptime T: type, comptime kind: enum { scale, n, t, n_tile, n_tile32, n_packed, t_warp, t_block }) [:0]const u8 {
    return "zynum_gpu_gemv_" ++ @tagName(kind) ++ "_" ++ @typeName(T);
}

pub const Tile = struct {
    lane_rows: u32,
    threads: u32,
    unroll: u32,
    width: u32 = 1,
    Index: type = u64,

    fn init(comptime rows: u32, comptime threads: u32, comptime unroll: u32) Tile {
        // XOR partners must stay on one row. Every warp contributes a
        // complete set of row partials to the final reduction.
        if (@popCount(rows) != 1 or rows > warp_size)
            @compileError("GEMV lane rows must partition a warp into equal power-of-two groups");
        if (threads == 0 or threads % warp_size != 0 or threads > limits.max_threads or unroll == 0)
            @compileError("GEMV tiles require whole warps and a positive unroll count");
        return .{ .lane_rows = rows, .threads = threads, .unroll = unroll };
    }

    pub fn blockRows(comptime self: Tile) u32 {
        return self.lane_rows * self.width;
    }

    /// Both input spans count elements, including any gaps between columns
    /// or vector entries. The output always uses a 64-bit address calculation.
    pub fn fits(comptime self: Tile, depth: u32, matrix_span: u64, x_span: u64) bool {
        if (self.Index == u64) return true;
        const limit = std.math.maxInt(u32);
        // After the last unrolled step, q can reach depth + columns - 1.
        // Even the next (failing) unroll guard must be representable.
        const columns = self.threads / self.lane_rows;
        const lookahead = self.unroll * columns - 1;
        return depth > 0 and depth <= limit - lookahead and
            matrix_span > 0 and matrix_span - 1 <= limit and
            x_span > 0 and x_span - 1 <= limit;
    }
};

pub fn normalTile(comptime T: type) Tile {
    return if (T == f32) Tile.init(8, 256, 8) else Tile.init(4, 256, 4);
}

pub fn shortTile() Tile {
    var tile = normalTile(f32);
    tile.Index = u32;
    return tile;
}

/// Carry adjacent rows in each lane. Only the load width and the number
/// of independent loads in flight change. Every component keeps its
/// original column stride, XOR partners and final warp reduction.
pub fn packedTile(comptime T: type) Tile {
    var tile = if (T == f32) shortTile() else normalTile(T);
    tile.width = 16 / @sizeOf(T);
    tile.unroll = if (T == f32) 4 else 8;
    return tile;
}

/// A short, unsplit tile tree keeps one row in one, two or four lanes.
/// The variant determines both the image symbol and the launch geometry.
pub const RegisterTree = enum(u32) {
    row = 1,
    pair = 2,
    quad = 4,

    pub fn variants(comptime T: type) []const RegisterTree {
        return if (T == f32) &.{ .row, .pair, .quad } else &.{ .row, .quad };
    }

    pub fn symbol(comptime self: RegisterTree, comptime T: type) [:0]const u8 {
        return "zynum_gpu_gemv_n_" ++ @tagName(self) ++ "_" ++ @typeName(T);
    }

    pub fn threads(self: RegisterTree) u32 {
        return if (self == .pair) 256 else 128;
    }

    pub fn blockRows(self: RegisterTree) u32 {
        return self.threads() / @backingInt(self);
    }

    fn wide(self: RegisterTree, comptime T: type) bool {
        return T == f64 and self == .row;
    }

    pub fn indexType(comptime self: RegisterTree, comptime T: type) type {
        return if (self.wide(T)) u64 else u32;
    }

    fn fits(self: RegisterTree, comptime T: type, depth: u32, matrix_span: u64, x_span: u64) bool {
        const max_depth: u32 = if (self == .row) 16 else 32;
        if (depth == 0 or depth > max_depth or matrix_span == 0 or x_span == 0) return false;
        const limit = std.math.maxInt(u32);
        return self.wide(T) or (matrix_span - 1 <= limit and x_span - 1 <= limit);
    }

    /// A raw launch can select a kernel directly without calling choose.
    /// Check the same depth, grid and index bounds before submitting it.
    pub fn validLaunch(comptime self: RegisterTree, comptime T: type, grid: [3]u32, args: anytype) bool {
        const rows, const depth, const lda, const incx, const incy = .{ args[3], args[4], args[5], args[6], args[7] };
        if (rows == 0 or depth == 0 or lda < rows or incx == 0 or incy == 0) return false;
        if (grid[0] != 1 + (rows - 1) / self.blockRows() or grid[1] != 1 or grid[2] != 1) return false;
        const last: u64 = depth - 1;
        const y_span = @as(u64, rows - 1) * incy + 1;
        if (y_span > std.math.maxInt(u64) / @sizeOf(T)) return false;
        return self.fits(T, depth, last * lda + rows, last * incx + 1);
    }

    pub fn choose(comptime T: type, rows: u32, depth: u32, matrix_span: u64, x_span: u64) ?RegisterTree {
        if (rows == 0) return null;
        // Each product occupies one original lane. The short kernels
        // test the column before forming either element offset.
        const kind: RegisterTree = if (T == f32)
            (if (depth <= 16) .row else if (rows >= 32768) .pair else .quad)
        else if (depth <= 8 or (depth <= 16 and rows >= 16384))
            .row
        else
            .quad;
        return if (kind.fits(T, depth, matrix_span, x_span)) kind else null;
    }
};

/// The enum drives workspace sizing, the launch switch and both exports.
/// Each value is the exact number of partial vectors in device memory.
pub const SplitParts = enum(u32) { four = 4, eight = 8, sixteen = 16 };

pub fn splitPlan(comptime T: type, comptime split: SplitParts) struct {
    tile: Tile,
    partial: [:0]const u8,
    finish: [:0]const u8,
} {
    const suffix = @tagName(split) ++ "_" ++ @typeName(T);
    return .{
        .tile = Tile.init(8, if (T == f64 and @backingInt(split) <= 8) 256 else 128, 4),
        .partial = "zynum_gpu_gemv_n_partial_" ++ suffix,
        .finish = "zynum_gpu_gemv_n_finish_" ++ suffix,
    };
}
