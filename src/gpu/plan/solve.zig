// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host launch geometry and register ownership for a batched triangular solve.
//! A group of lanes owns one system. Each column gets a contiguous set of
//! lanes. Rows wrap within that set, so all columns solve one pivot together.
const std = @import("std");

const batch = @import("batch.zig");
pub const max_rhs = 8;

pub const Tile = struct {
    lanes: u32,
    columns: u32,

    pub fn name(comptime self: Tile, comptime T: type) [:0]const u8 {
        return std.fmt.comptimePrint("zynum_gpu_potrs_{d}x{d}_{s}", .{ self.lanes, self.columns, @typeName(T) });
    }

    pub fn fits(self: Tile, order: u32, rhs: u32) bool {
        return order <= self.lanes and rhs <= self.columns;
    }

    pub fn systemsPerBlock(self: Tile) u32 {
        return batch.systemsPerBlock(self.lanes);
    }

    pub fn rowsPerStep(self: Tile) u32 {
        return self.lanes / self.columns;
    }

    pub fn column(self: Tile, lane: u32) u32 {
        return lane / self.rowsPerStep();
    }

    pub fn row(self: Tile, lane: u32, step: u32) u32 {
        const span = self.rowsPerStep();
        return step * span + lane % span;
    }

    pub fn source(self: Tile, lane: u32, offset: u32) u32 {
        return self.column(lane) * self.rowsPerStep() + offset;
    }
};

/// The first matching tile is the tightest fit in both dimensions.
/// The same list instantiates the kernels and selects the host launch.
pub const tiles = blk: {
    const widths = batch.order_groups;
    const columns = [_]u32{ 1, 2, 4, max_rhs };
    var result: [widths.len * columns.len]Tile = undefined;
    var i: usize = 0;
    for (widths) |lanes| for (columns) |count| {
        result[i] = .{ .lanes = lanes, .columns = count };
        i += 1;
    };
    break :blk result;
};

test "every solve tile assigns each element once and broadcasts within a column" {
    const t = std.testing;
    for (tiles) |tile| {
        try t.expectEqual(batch.threads, tile.lanes * tile.systemsPerBlock());
        var owners: [32 * max_rhs]u32 = @splat(0);
        for (0..tile.lanes) |i| {
            const lane: u32 = @intCast(i);
            const col = tile.column(lane);
            try t.expect(col < tile.columns);
            for (0..tile.columns) |step| {
                const row = tile.row(lane, @intCast(step));
                try t.expect(row < tile.lanes);
                owners[col * tile.lanes + row] += 1;
            }
            for (0..tile.rowsPerStep()) |offset| {
                const source = tile.source(lane, @intCast(offset));
                try t.expectEqual(col, tile.column(source));
                try t.expectEqual(offset, tile.row(source, 0));
            }
        }
        for (owners[0 .. tile.columns * tile.lanes]) |count| try t.expectEqual(1, count);
    }
}

test "launches choose the smallest group covering every legal system" {
    const t = std.testing;
    for (1..33) |i| for (1..max_rhs + 1) |j| {
        const n: u32 = @intCast(i);
        const nrhs: u32 = @intCast(j);
        for (tiles) |tile| {
            if (!tile.fits(n, nrhs)) continue;
            try t.expect(tile.lanes == 8 or tile.lanes / 2 < n);
            try t.expect(tile.columns / 2 < nrhs);
            break;
        } else return error.MissingSolveTile;
    };
}
