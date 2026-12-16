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

pub fn init(m: u32, n: u32, k: u32) ?Split {
    if (m == 0 or n == 0 or m > 64 or n > 64 or k < 8) return null;
    // Tile the long side separately on thin products. A wide square
    // would issue mostly zero-padded MMA instructions on those edges.
    const width: Width = switch (@min(m, n)) {
        0...16 => .w16,
        17...32 => .w32,
        else => if (@max(m, n) <= 48) .w48 else .w64,
    };
    var grid = width.tile().grid(m, n);
    // Extra tiles already expose independent work. Fewer planes then
    // reduce workspace traffic and keep the order independent of the GPU.
    const limit: u32 = if (grid[0] * grid[1] > 1) 108 else if (width == .w16) 128 else max_parts;
    const parts = std.math.clamp(k / 64, 2, limit);
    grid[2] = parts;
    const area = m * n;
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
