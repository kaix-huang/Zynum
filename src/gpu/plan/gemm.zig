// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! GEMM symbols, precision and CTA geometry shared by selection and argument checks.
const gemm_tile = @import("gemm_tile.zig");
pub const scalar = @import("scalar.zig");

pub const Accumulation = enum {
    /// Ascending K, scalar FMA in the operand precision.
    ordered_fma,
    /// Binary64 matrix instructions with a hardware-defined four-term order.
    /// This never enables TF32 or substitutes a lower-precision operand.
    fp64_mma,
    /// Explicit workspace and two launches. Only the NT split API accepts it.
    fp64_split,
};
/// The transpose is logical. No operand is materialized or repacked.
pub const Layout = enum {
    nn,
    tn,
    nt,

    pub const Extent = struct { rows: u32, columns: u32 };

    pub fn left(layout: Layout, m: u32, k: u32) Extent {
        return if (layout == .tn) .{ .rows = k, .columns = m } else .{ .rows = m, .columns = k };
    }

    pub fn right(layout: Layout, n: u32, k: u32) Extent {
        return if (layout == .nt) .{ .rows = n, .columns = k } else .{ .rows = k, .columns = n };
    }

    /// Slicing the result along N advances through rows of a stored Bᵀ.
    pub fn rightStep(layout: Layout, ldb: u32) u32 {
        return if (layout == .nt) 1 else ldb;
    }
};

pub const Gemm = struct {
    layout: Layout = .nn,
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    accumulation: Accumulation = .ordered_fma,
};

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
    /// Optional v1 entries can use a pre-existing implementation with the
    /// same arithmetic if that exact symbol was absent when opening the image.
    legacy: ?Variant = null,
};
fn simtLaunch(comptime tile: Simt) gemm_tile.Tile {
    return .init(tile.rows, tile.columns, tile.depth, tile.threads);
}

pub const aligned_copy_bytes = 16;
pub const aligned_tile = gemm_tile.Tile.init(64, 32, 16, 128);

/// Alignment required by every active asynchronous input copy.
pub fn alignedInputs(comptime T: type, a: u64, b: u64, lda: u32, ldb: u32) bool {
    const stride = aligned_copy_bytes / @sizeOf(T);
    return (a | b) % aligned_copy_bytes == 0 and lda % stride == 0 and ldb % stride == 0;
}

const addressable = gemm_tile.addressable;

/// Reject invalid raw argument layouts before enqueue. Device allocation,
/// buffer extents and disjointness remain the raw caller's responsibility.
pub fn validLaunch(comptime variant: Variant, grid: [3]u32, args: anytype) bool {
    const kernel = variant.kernel();
    const T = kernel.scalar;
    const tile = kernel.tile;
    const m = args[3];
    const n = args[4];
    const k = args[5];
    const full_tile = variant.needsAlignedInputs();
    const layout = variant.layout();
    const active = k != 0 and !scalar.isZero(args[9]);

    // The asynchronous and SIMT entries leave both input pointers
    // unobserved on the scale-only path. C always remains addressable.
    const permits_null = layout != .nn or variant == .simt32 or variant == .simt64 or
        variant == .f32_aligned or variant == .f64_aligned;
    if (args[2] == 0 or args[2] % @sizeOf(T) != 0) return false;
    if ((active or !permits_null) and
        (args[0] == 0 or args[1] == 0 or (args[0] | args[1]) % @sizeOf(T) != 0))
        return false;
    if (grid[2] != 1) return false;
    const exact_grid = layout != .nn or full_tile or variant == .warp_8 or variant == .warp_16 or variant == .streamed;
    if (m == 0 or n == 0) return !exact_grid;
    if (full_tile and !tile.complete(m, n, k)) return false;
    if (exact_grid) {
        const expected = tile.grid(m, n);
        if (grid[0] != expected[0] or grid[1] != expected[1]) return false;
    }
    if (!active and scalar.isOne(args[10])) return true;
    if (!addressable(T, args[2], m, n, args[8])) return false;
    if (!active) return true;
    const a = layout.left(m, k);
    const b = layout.right(n, k);
    if (!addressable(T, args[0], a.rows, a.columns, args[6]) or
        !addressable(T, args[1], b.rows, b.columns, args[7])) return false;
    return !full_tile or alignedInputs(T, args[0], args[1], args[6], args[7]);
}

/// Separate from single-launch variants. Split-K uses a different
/// summation order and requires caller-owned scratch.
pub const Split = @import("gemm_split.zig");

pub const Variant = enum {
    simt32,
    simt64,
    f32_aligned,
    f64_aligned,
    tensor,
    warp_8,
    warp_16,
    small,
    medium,
    large,
    streamed,
    tn16,
    tn24,
    tn32,
    tn40,
    tn48,
    tn64,
    nt,

    pub fn layout(v: Variant) Layout {
        return switch (v) {
            .tn16, .tn24, .tn32, .tn40, .tn48, .tn64 => .tn,
            .nt => .nt,
            else => .nn,
        };
    }

    pub fn needsAlignedInputs(k: Variant) bool {
        return switch (k) {
            .f32_aligned, .f64_aligned, .small, .medium, .large => true,
            else => false,
        };
    }

    pub fn kernel(comptime k: Variant) Kernel {
        return switch (k) {
            .simt32 => .{ .scalar = f32, .name = "zynum_gemm_nn_f32", .tile = simtLaunch(f32_tile) },
            .simt64 => .{ .scalar = f64, .name = "zynum_gemm_nn_f64", .tile = simtLaunch(f64_tile) },
            .f32_aligned => .{ .scalar = f32, .name = "zynum_gemm_nn_f32_async_64_32", .tile = aligned_tile },
            .f64_aligned => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_async_64_32", .tile = aligned_tile, .legacy = .simt64 },
            .tn16 => .{ .scalar = f64, .name = "zynum_gemm_tn_f64_16", .tile = .init(16, 32, 8, 64) },
            .tn24 => .{ .scalar = f64, .name = "zynum_gemm_tn_f64_24", .tile = .init(24, 32, 8, 64) },
            .tn32 => .{ .scalar = f64, .name = "zynum_gemm_tn_f64_32", .tile = .init(32, 32, 16, 128) },
            .tn40 => .{ .scalar = f64, .name = "zynum_gemm_tn_f64_40", .tile = .init(40, 32, 8, 64) },
            .tn48 => .{ .scalar = f64, .name = "zynum_gemm_tn_f64_48", .tile = .init(48, 32, 8, 64) },
            .tn64 => .{ .scalar = f64, .name = "zynum_gemm_tn_f64_64", .tile = .init(64, 32, 16, 128) },
            .nt => .{ .scalar = f64, .name = "zynum_gemm_nt_f64", .tile = .init(2, 2, 64, 32) },
            .tensor => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_tensor", .tile = .init(64, 64, 16, 128) },
            .streamed => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_stream_32_32", .tile = .init(32, 32, 16, 128), .legacy = .tensor },
            .warp_8 => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_8_16", .tile = .init(8, 16, 4, 32), .legacy = .tensor },
            .warp_16 => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_16_16", .tile = .init(16, 16, 4, 32), .legacy = .tensor },
            .small => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_32_16", .tile = .init(32, 16, 16, 128) },
            .medium => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_32_32", .tile = .init(32, 32, 16, 128) },
            .large => .{ .scalar = f64, .name = "zynum_gemm_nn_f64_mma_64_64", .tile = .init(64, 64, 16, 256) },
        };
    }
};

/// Preserve the caller's arithmetic policy. Full aligned MMA tiles reuse
/// shared panels. On the remaining shapes, single-warp blocks expose more
/// parallel work when the result would occupy only a few blocks per SM.
pub fn select(comptime T: type, g: Gemm, a: u64, b: u64, multiprocessors: u32) error{UnsupportedPrecision}!Variant {
    if (g.accumulation == .fp64_split) return error.UnsupportedPrecision;
    if (g.layout != .nn) {
        if (T != f64 or g.accumulation != .ordered_fma) return error.UnsupportedPrecision;
        if (g.layout == .nt) return .nt;
        // For a block rotation the short axis counts bands. Avoid empty
        // rows of accumulators while keeping each specialization static.
        return switch (g.m) {
            0...16 => .tn16,
            17...24 => .tn24,
            25...32 => .tn32,
            33...40 => .tn40,
            41...48 => .tn48,
            else => .tn64,
        };
    }
    const aligned = alignedInputs(T, a, b, g.lda, g.ldb);
    if (g.accumulation == .ordered_fma) {
        if (aligned and aligned_tile.complete(g.m, g.n, g.k))
            return if (T == f64) .f64_aligned else .f32_aligned;
        return if (T == f64) .simt64 else .simt32;
    }
    if (T != f64) return error.UnsupportedPrecision;
    if (aligned) {
        const area = @as(u64, g.m) * g.n;
        if (area >= 2048 * 1024 and Variant.large.kernel().tile.complete(g.m, g.n, g.k)) return .large;
        if (area > 256 * 256 and Variant.medium.kernel().tile.complete(g.m, g.n, g.k)) return .medium;
        if (Variant.small.kernel().tile.complete(g.m, g.n, g.k)) return .small;
    }
    // Warp kernels avoid shared-memory staging on narrow and small
    // grids. Group 64 × 64 output regions to retain the original
    // threshold for complete, scalar-aligned panels.
    const narrow = @min(g.m, g.n) <= 32;
    const complete = Variant.tensor.kernel().tile.complete(g.m, g.n, g.k);
    const blocks_per_sm: u64 = if (complete) 12 else 16;
    const budget = blocks_per_sm * multiprocessors;
    if (g.m <= 8 or Variant.warp_8.kernel().tile.count(g.m, g.n) <= budget) return .warp_8;
    if (narrow or Variant.warp_16.kernel().tile.count(g.m, g.n) <= budget) return .warp_16;
    return .streamed;
}

test "GEMM aligned dispatch requires complete tiles" {
    const t = @import("std").testing;
    const a = 16;
    const b = 32;
    var g: Gemm = .{ .m = 64, .n = 32, .k = 16, .lda = 2048, .ldb = 16, .ldc = 2048 };
    try t.expectEqual(Variant.f32_aligned, try select(f32, g, a, b, 64));
    try t.expectEqual(Variant.f64_aligned, try select(f64, g, a, b, 64));
    try t.expectEqual(Variant.simt32, try select(f32, g, a + 4, b, 64));
    try t.expectEqual(Variant.simt64, try select(f64, g, a, b + 8, 64));
    g.lda += 1;
    try t.expectEqual(Variant.simt64, try select(f64, g, a, b, 64));
    g.lda += 1;
    try t.expectEqual(Variant.f64_aligned, try select(f64, g, a, b, 64));
    g.ldb += 1;
    try t.expectEqual(Variant.simt64, try select(f64, g, a, b, 64));
    g.ldb += 1;
    g.m = 63;
    try t.expectEqual(Variant.simt64, try select(f64, g, a, b, 64));
    g.m = 64;
    g.k = 15;
    try t.expectEqual(Variant.simt64, try select(f64, g, a, b, 64));
    g.k = 16;
    g.n = 31;
    try t.expectEqual(Variant.simt32, try select(f32, g, a, b, 64));
    try t.expectEqual(Variant.simt64, try select(f64, g, a, b, 64));

    g.lda = 2048;
    g.ldb = 16;
    g.accumulation = .fp64_mma;
    g.m = 2048;
    g.n = 1024;
    try t.expectError(error.UnsupportedPrecision, select(f32, g, a, b, 64));
    try t.expectEqual(Variant.large, try select(f64, g, a, b, 64));
    g.n = 992;
    try t.expectEqual(Variant.medium, try select(f64, g, a, b, 64));
    g.n = 1008;
    try t.expectEqual(Variant.small, try select(f64, g, a, b, 64));
    g.k = 15;
    try t.expectEqual(Variant.streamed, try select(f64, g, a, b, 64));
}

test "FP64 MMA edges track the number of blocks per SM without changing the policy" {
    const t = @import("std").testing;
    var g = Gemm{ .m = 127, .n = 128, .k = 31, .lda = 129, .ldb = 31, .ldc = 256, .accumulation = .fp64_mma };
    try t.expectEqual(Variant.warp_8, try select(f64, g, 8, 24, 8));
    try t.expectEqual(Variant.warp_16, try select(f64, g, 8, 24, 7));
    try t.expectEqual(Variant.streamed, try select(f64, g, 8, 24, 3));
    g.m = 129;
    try t.expectEqual(Variant.warp_16, try select(f64, g, 16, 32, 8));
    g.m = 256;
    try t.expectEqual(Variant.warp_16, try select(f64, g, 16, 32, 8));
    g.n = 129;
    try t.expectEqual(Variant.streamed, try select(f64, g, 16, 32, 8));
    // Complete 64 × 64 blocks with a scalar-aligned input.
    g.m = 192;
    g.n = 128;
    g.k = 32;
    try t.expectEqual(Variant.warp_16, try select(f64, g, 8, 24, 8));
    try t.expectEqual(Variant.streamed, try select(f64, g, 8, 24, 7));
    // Narrow edges still need a warp when the long dimension grows
    // beyond both the occupancy budget and a full launch slice.
    g.m = 8;
    g.n = 65535 * 16 + 3;
    try t.expectEqual(Variant.warp_8, try select(f64, g, 8, 24, 1));
    g.m += 1;
    try t.expectEqual(Variant.warp_16, try select(f64, g, 8, 24, 1));
    g.n = 32;
    g.m = 321;
    try t.expectEqual(Variant.warp_16, try select(f64, g, 8, 24, 1));
    g.n += 1;
    try t.expectEqual(Variant.streamed, try select(f64, g, 8, 24, 1));
    g.m = 0xffffffff;
    g.n = 0xffffffff;
    try t.expectEqual(Variant.streamed, try select(f64, g, 8, 24, 0xffffffff));
}

test "ragged MMA launches validate geometry and live strides" {
    const t = @import("std").testing;
    inline for (.{ Variant.warp_8, Variant.warp_16, Variant.streamed }) |v| {
        const grid = v.kernel().tile.grid(17, 23);
        const Args = struct { u64, u64, u64, u32, u32, u32, u32, u32, u32, f64, f64 };
        const good: Args = .{ 8, 24, 40, 17, 23, 35, 17, 35, 19, 1, 0 };
        try t.expect(validLaunch(v, grid, good));
        try t.expect(!validLaunch(v, .{ grid[0] - 1, grid[1], 1 }, good));
        try t.expect(!validLaunch(v, .{ grid[0], grid[1] + 1, 1 }, good));
        try t.expect(!validLaunch(v, .{ grid[0], grid[1], 2 }, good));
        inline for (.{ 3, 4, 6, 7, 8 }) |i| {
            var invalid = good;
            invalid[i] = 0;
            try t.expect(!validLaunch(v, grid, invalid));
        }
        var overflow = good;
        overflow[5] = 0xffffffff;
        overflow[6] = 0xffffffff;
        overflow[7] = 0xffffffff;
        try t.expect(!validLaunch(v, grid, overflow));
        overflow[9] = 0.0;
        try t.expect(validLaunch(v, grid, overflow));
        var scale = good;
        scale[9] = -0.0;
        scale[6] = 0;
        scale[7] = 0;
        try t.expect(validLaunch(v, grid, scale));
        scale[8] = 0;
        try t.expect(!validLaunch(v, grid, scale));
    }
}
