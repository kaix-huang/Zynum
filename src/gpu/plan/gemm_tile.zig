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

    /// Partial tiles round up without overflowing at the u32 dimension limit.
    pub fn grid(self: Tile, rows: u32, columns: u32) [3]u32 {
        return .{ blocks(rows, self.rows), blocks(columns, self.columns), 1 };
    }

    // Keep a single Y decomposition for raw launches and managed bindings.
    // Whole slices end on tile boundaries so both reuse the same kernel.
    pub fn sliceCount(self: Tile, columns: u32) u32 {
        return blocks(columns, 65535 * self.columns);
    }

    pub const Slice = struct {
        first: u32,
        columns: u32,
        grid: [3]u32,

        /// The caller has checked the full extent of the active matrix.
        pub fn byteOffset(self: Slice, comptime T: type, ld: u32) u64 {
            return @as(u64, self.first) * ld * @sizeOf(T);
        }
    };

    /// The index must be less than sliceCount(columns).
    pub fn slice(self: Tile, rows: u32, columns: u32, index: u32) Slice {
        const capacity = 65535 * self.columns;
        const first = index * capacity;
        const n = @min(columns - first, capacity);
        return .{ .first = first, .columns = n, .grid = self.grid(rows, n) };
    }

    fn blocks(n: u32, width: u32) u32 {
        return n / width + @as(u32, @intFromBool(n % width != 0));
    }

    pub fn count(self: Tile, rows: u32, columns: u32) u64 {
        const dims = self.grid(rows, columns);
        return @as(u64, dims[0]) * dims[1];
    }

    /// The aligned FP64 MMA kernels assign two warps along the row dimension.
    pub fn checkMmaCoverage(comptime self: Tile, comptime warp_rows: usize, comptime warp_columns: usize) void {
        const lanes_per_pair = 2 * warp.width;
        if (self.threads % lanes_per_pair != 0 or self.rows != 2 * warp_rows or
            self.columns != self.threads / lanes_per_pair * warp_columns)
            @compileError("GEMM warp tiles must cover the block output exactly");
    }
};

// For a nonempty matrix, each extent is u32, so the element count fits u64. Check the byte
// length and end address together without forming a wrapping product.
pub fn addressable(comptime T: type, base: u64, rows: u32, columns: u32, ld: u32) bool {
    if (ld < rows) return false;
    const elements = @as(u64, columns - 1) * ld + rows;
    return elements <= (@import("std").math.maxInt(u64) - base) / @sizeOf(T);
}
