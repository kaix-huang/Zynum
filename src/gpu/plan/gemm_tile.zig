// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Tile extents used by GEMM dispatch and launches. The kernels retain
//! their own register and lane ownership.
const warp = @import("limits.zig");

pub const Tile = struct {
    rows: u32,
    columns: u32,
    depth: u32,
    threads: u32,

    pub fn init(comptime rows: usize, comptime columns: usize, comptime depth: usize, comptime threads: usize) Tile {
        if (rows == 0 or columns == 0 or depth == 0 or threads == 0 or threads % warp.width != 0)
            @compileError("GEMM tiles need positive extents and complete warps");
        return .{ .rows = rows, .columns = columns, .depth = depth, .threads = threads };
    }

    pub fn complete(self: Tile, rows: u32, columns: u32, depth: u32) bool {
        return depth % self.depth == 0 and rows % self.rows == 0 and columns % self.columns == 0;
    }

    /// The FP64 MMA kernels assign two warps along the row dimension.
    pub fn checkMmaCoverage(comptime self: Tile, comptime warp_rows: usize, comptime warp_columns: usize) void {
        const lanes_per_pair = 2 * warp.width;
        if (self.threads % lanes_per_pair != 0 or self.rows != 2 * warp_rows or
            self.columns != self.threads / lanes_per_pair * warp_columns)
            @compileError("GEMM warp tiles must cover the block output exactly");
    }
};
