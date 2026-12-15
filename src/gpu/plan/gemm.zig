// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! GEMM symbols, precision and CTA geometry shared by selection and argument checks.
const gemm_tile = @import("gemm_tile.zig");
pub const Simt = struct {
    rows: usize,
    columns: usize,
    depth: usize,
    row_groups: usize,
    columns_per_thread: usize,
    threads: usize,
    thread_rows: usize,
};

pub const f32_tile: Simt = .{
    .rows = 128,
    .columns = 64,
    .depth = 16,
    .row_groups = 8,
    .columns_per_thread = 4,
    .threads = 256,
    .thread_rows = 16,
};
pub const f64_tile: Simt = .{
    .rows = 64,
    .columns = 64,
    .depth = 16,
    .row_groups = 4,
    .columns_per_thread = 4,
    .threads = 256,
    .thread_rows = 16,
};

const Kernel = struct {
    scalar: type,
    name: [:0]const u8,
    tile: gemm_tile.Tile,
};
fn simtLaunch(comptime tile: Simt) gemm_tile.Tile {
    return .init(tile.rows, tile.columns, tile.depth, tile.threads);
}

pub const Variant = enum {
    simt32,
    simt64,
    f32_aligned,
    tensor,
    small,
    medium,
    large,
    pub fn kernel(comptime k: Variant) Kernel {
        return switch (k) {
            .simt32 => .{ .scalar = f32, .name = "zynum_gemm_nn_f32", .tile = simtLaunch(f32_tile) },
            .simt64 => .{ .scalar = f64, .name = "zynum_gemm_nn_f64", .tile = simtLaunch(f64_tile) },
            .f32_aligned => .{ .scalar = f32, .name = "zynum_gemm_nn_f32_async_64_32", .tile = .init(64, 32, 16, 128) },
            .tensor => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_tensor", .tile = .init(64, 64, 16, 128) },
            .small => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_32_16", .tile = .init(32, 16, 16, 128) },
            .medium => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_32_32", .tile = .init(32, 32, 16, 128) },
            .large => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_64_64", .tile = .init(64, 64, 16, 256) },
        };
    }
};
