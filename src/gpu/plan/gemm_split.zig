// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! NT with binary64 MMA and a fixed reduction tree. Four warps write
//! each tile of a packed m×n plane. A second kernel reduces planes.
const std = @import("std");
const gemm_tile = @import("gemm_tile.zig");
const scalar = @import("scalar.zig");
const Split = @This();

pub const Width = enum(u32) {
    w16 = 16,
    w32 = 32,
    w48 = 48,
    w64 = 64,

    pub fn name(width: Width) [:0]const u8 {
        return switch (width) {
            .w16 => "zynum_nt_partials_f64",
            .w32 => "zynum_nt_partials_f64_32",
            .w48 => "zynum_nt_partials_f64_48",
            .w64 => "zynum_nt_partials_f64_64",
        };
    }

    pub fn tile(width: Width) gemm_tile.Tile {
        return switch (width) {
            .w16 => .init(16, 16, 32, threads),
            .w32 => .init(32, 32, 16, threads),
            .w48 => .init(48, 48, 16, threads),
            .w64 => .init(64, 32, 16, threads),
        };
    }
};

pub const threads = 4 * @import("limits.zig").width;
pub const merge = "zynum_nt_merge_f64";
pub const merge_threads = 128;
pub const outputs = 8;
pub const max_parts = 192;

width: Width,
parts: u32,
workspace_len: u32,
partial_grid: [3]u32,
merge_grid: [3]u32,

// Short reductions benefit from independent output tiles. As K grows,
// increase the panel size to reuse more of each operand per transfer.
const short_k = 2304;
const tile_budget = 108;

fn selectWidth(m: u32, n: u32, k: u32) Width {
    if (k <= short_k or @min(m, n) <= 16) return .w16;
    if (@min(m, n) <= 32) return .w32;
    if (@max(m, n) <= 48) return .w48;
    return if (k <= 32768) .w32 else .w64;
}

fn planes(width: Width, area: u32, k: u32, tiles: u32) u32 {
    // A plane costs one dense copy of the result in scratch. Share the
    // parallelism budget across output tiles and keep every plane live.
    const target: u32 = switch (width) {
        .w16 => if (k <= short_k and area >= 128)
            @max(@min(32, 96 / tiles, k / 8), @min(64, 2 * tile_budget / tiles, k / 48))
        else
            @min(k / 64, if (tiles > 1) @as(u32, tile_budget) else 128),
        .w32 => if (tiles > 1)
            std.math.clamp(k / 56, tile_budget / tiles, 2 * tile_budget / tiles)
        else if (k <= 16384)
            @min(96, k / 32)
        else
            max_parts,
        .w48, .w64 => @min(tile_budget, k / 32),
    };
    return @max(2, target);
}

pub fn init(m: u32, n: u32, k: u32) ?Split {
    if (m == 0 or n == 0 or m > 64 or n > 64 or k < 8) return null;
    const width = selectWidth(m, n, k);
    var grid = width.tile().grid(m, n);
    const area = m * n;
    const parts = planes(width, area, k, grid[0] * grid[1]);
    grid[2] = parts;
    return .{
        .width = width,
        .parts = parts,
        .workspace_len = area * parts,
        .partial_grid = grid,
        .merge_grid = .{ (area + outputs - 1) / outputs, 1, 1 },
    };
}

fn matrix(base: u64, m: u32, n: u32, ld: u32) bool {
    return base != 0 and base % 8 == 0 and gemm_tile.addressable(f64, base, m, n, ld);
}

pub fn validPartials(comptime width: Width, grid: [3]u32, args: anytype) bool {
    const config = init(args[3], args[4], args[5]) orelse return false;
    return width == config.width and args[8] == config.parts and std.mem.eql(u32, &grid, &config.partial_grid) and
        matrix(args[0], args[3], args[5], args[6]) and matrix(args[1], args[4], args[5], args[7]) and
        matrix(args[2], config.workspace_len, 1, config.workspace_len);
}

pub fn validMerge(grid: [3]u32, args: anytype) bool {
    const m = args[2];
    const n = args[3];
    const parts = args[5];
    if (m == 0 or n == 0 or m > 64 or n > 64 or parts < 2 or parts > max_parts) return false;
    const area = m * n;
    const len = area * parts;
    return grid[0] == (area + outputs - 1) / outputs and grid[1] == 1 and grid[2] == 1 and
        matrix(args[0], len, 1, len) and matrix(args[1], m, n, args[4]) and !scalar.isZero(args[6]);
}
