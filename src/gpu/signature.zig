// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host-side ABI for the CUDA image. Reuse each kernel family's own variants
//! and tile geometry. The image test checks every entry and argument in PTX.
const std = @import("std");
const gemm = @import("plan/gemm.zig");
const gemv = @import("plan/gemv.zig");
const fft = @import("plan/fft.zig");
const csr = @import("plan/csr.zig");
const batch = @import("plan/batch.zig");
const solve = @import("plan/solve.zig");

pub const module_marker = "zynum_gpu_module_v1";

pub const Entry = struct {
    name: [:0]const u8,
    threads: u32,
    parameters: []const type,
};

const Catalog = struct {
    output: ?[]Entry = null,
    count: usize = 0,

    fn add(self: *Catalog, name: [:0]const u8, threads: u32, parameters: []const type) void {
        if (self.output) |out|
            out[self.count] = .{ .name = name, .threads = threads, .parameters = parameters };
        self.count += 1;
    }

    fn matrixVector(self: *Catalog, T: type) void {
        const args = &.{ u64, u64, u64, u32, u32, u32, u32, u32, T, T };
        self.add(gemv.name(T, .scale), 256, &.{ u64, u32, u32, T });
        self.add(gemv.name(T, .n), 64, args);
        self.add(gemv.name(T, .t), 64, args);
        self.add(gemv.name(T, .t_warp), gemv.transpose_warp_threads, args);
        self.add(gemv.name(T, .t_block), gemv.transpose_block_threads, args);
        self.add(gemv.name(T, .n_tile), gemv.normalTile(T).threads, args);
        self.add(gemv.name(T, .n_packed), gemv.packedTile(T).threads, args);
        if (T == f32) self.add(gemv.name(T, .n_tile32), gemv.shortTile().threads, args);
        for (gemv.RegisterTree.variants(T)) |tree| self.add(tree.symbol(T), tree.threads(), args);
        for (std.enums.values(gemv.SplitParts)) |part| {
            const plan = gemv.splitPlan(T, part);
            self.add(plan.partial, plan.tile.threads, &.{ u64, u64, u64, u32, u32, u32, u32 });
            self.add(plan.finish, 256, &.{ u64, u64, u32, u32, T, T });
        }
    }

    fn transform(self: *Catalog, kernel: fft.Kernel) void {
        self.add(kernel.name, kernel.threads, &.{ u64, u64, u64, u32, u32, u64, u64, u64, u64 });
    }

    fn precision(self: *Catalog, T: type) void {
        const suffix = "_" ++ @typeName(T);
        self.matrixVector(T);
        self.add("zynum_gpu_axpby" ++ suffix, 256, &.{ u64, u64, u64, T, T });
        self.add("zynum_gpu_diagonal" ++ suffix, 256, &.{ u64, u64, u64, u64 });
        self.add("zynum_gpu_clenshaw" ++ suffix, 256, &.{ u64, u64, u64, u64, u64, u64, T, T, T, u32 });
        self.add("zynum_gpu_pack" ++ suffix, 256, &.{ u64, u64, u64 });
        self.add("zynum_gpu_unpack" ++ suffix, 256, &.{ u64, u64, u64, T });
        self.add("zynum_gpu_poisson" ++ suffix, 256, &.{ u64, u64, u32, u32, u32 });
        for (std.enums.values(csr.Variant)) |v|
            self.add(v.name(T), csr.threads, &.{ u64, u64, u64, u64, u64, u32, u32, u32, u32, T, T });
        for (batch.order_groups) |lanes|
            self.add(batch.factorName(T, lanes), batch.threads, &.{ u64, u64, u64, u32, u32, u32, u64, u64, u32 });
        for (solve.tiles) |tile|
            self.add(tile.name(T), batch.threads, &.{ u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, u64, u64, u64, u32 });
        for (.{ "zynum_gpu_syev", "zynum_gpu_syev_small" }) |prefix|
            self.add(prefix ++ suffix, batch.threads, &.{ u64, u64, u64, u64, u32, u32, u32, u64, u64, u64, u32, u32 });
        for (fft.lengths) |n| self.transform(fft.kernel(T, n, .base));
        for (fft.register_lengths) |n| self.transform(fft.kernel(T, n, .registers));
        for (fft.block_lengths) |n| self.transform(fft.kernel(T, n, .block));
        for (fft.radix4_lengths) |n| self.transform(fft.kernel(T, n, .radix4));
        if (T == f32) self.transform(fft.kernel(T, 512, .narrow));
    }

    fn populate(self: *Catalog) void {
        for (.{ f32, f64 }) |T| self.precision(T);
        for (std.enums.values(gemm.Variant)) |variant| {
            const k = variant.kernel();
            self.add(k.name, k.tile.threads, &.{ u64, u64, u64, u32, u32, u32, u32, u32, u32, k.scalar, k.scalar });
        }
    }
};

/// Count and fill from the same plans at compile time. The resulting order is
/// local to this build and is never part of the device ABI.
pub const entries = blk: {
    @setEvalBranchQuota(200_000);
    var sizing: Catalog = .{};
    sizing.populate();
    var result: [sizing.count]Entry = undefined;
    var catalog: Catalog = .{ .output = &result };
    catalog.populate();
    break :blk result;
};

pub fn indexOf(comptime name: [:0]const u8) ?usize {
    @setEvalBranchQuota(30_000);
    for (entries, 0..) |entry, i| if (std.mem.eql(u8, entry.name, name)) return i;
    return null;
}

pub fn lookup(comptime name: [:0]const u8) ?Entry {
    return entries[indexOf(name) orelse return null];
}

fn matches(comptime entry: Entry, comptime Args: type) bool {
    if (@typeInfo(Args) != .@"struct") return false;
    const tuple = @typeInfo(Args).@"struct";
    if (!tuple.is_tuple or tuple.field_types.len != entry.parameters.len) return false;
    for (entry.parameters, tuple.field_types) |expected, actual| if (expected != actual) return false;
    return true;
}

pub fn validate(comptime name: [:0]const u8, comptime Args: type) void {
    comptime {
        const entry = lookup(name) orelse @compileError("unknown Zynum CUDA kernel " ++ name);
        if (!matches(entry, Args))
            @compileError("invalid argument tuple for " ++ name ++ ", received " ++ @typeName(Args));
    }
}

pub fn validateThreads(comptime name: [:0]const u8, threads: u32) bool {
    const entry = comptime lookup(name) orelse return false;
    return threads == entry.threads;
}

/// Dispatch only shape checks that are specific to an image specialization.
pub fn validShape(comptime name: [:0]const u8, grid: [3]u32, args: anytype) bool {
    inline for (.{ f32, f64 }) |T| {
        inline for (comptime gemv.RegisterTree.variants(T)) |tree| {
            if (comptime std.mem.eql(u8, name, tree.symbol(T)))
                return tree.validLaunch(T, grid, args);
        }
    }
    return true;
}

test "raw CUDA launches require exact entry, widths, order and block size" {
    comptime {
        @setEvalBranchQuota(2_000_000);
        for (entries, 0..) |item, i| {
            if (indexOf(item.name).? != i) @compileError("duplicate CUDA entry " ++ item.name);
        }
    }
    const expect = std.testing.expect;
    const name = "zynum_gpu_axpby_f32";
    const entry = comptime lookup(name).?;
    try expect(comptime lookup(name ++ "_unknown") == null);
    try expect(comptime lookup("zynum_gpu_module_v1") == null);
    try expect(comptime matches(entry, struct { u64, u64, u64, f32, f32 }));
    try expect(!comptime matches(entry, struct { u64, u64, u64, f32 }));
    try expect(!comptime matches(entry, struct { u64, u64, f32, u64, f32 }));
    try expect(!comptime matches(entry, struct { u64, u64, u64, f64, f64 }));
    try expect(!comptime matches(entry, struct { [*]f32, u64, u64, f32, f32 }));
    try expect(validateThreads(name, 256));
    try expect(!validateThreads(name, 128));

    const row = "zynum_gpu_gemv_n_row_f64";
    const quad = "zynum_gpu_gemv_n_quad_f64";
    const args: struct { u64, u64, u64, u32, u32, u32, u32, u32, f64, f64 } = .{ 8, 16, 24, 129, 16, 130, 1, 2, 1, 0 };
    try expect(validShape(row, .{ 2, 1, 1 }, args));
    try expect(!validShape(row, .{ 1, 1, 1 }, args));
    try expect(!validShape(row, .{ 2, 2, 1 }, args));
    var invalid = args;
    invalid[4] = 17;
    try expect(!validShape(row, .{ 2, 1, 1 }, invalid));
    invalid[4] = 65;
    try expect(!validShape(row, .{ 2, 1, 1 }, invalid));
    invalid = args;
    invalid[5] = std.math.maxInt(u32);
    try expect(validShape(row, .{ 2, 1, 1 }, invalid));
    try expect(!validShape(quad, .{ 5, 1, 1 }, invalid));
    invalid = args;
    invalid[7] = 0;
    try expect(!validShape(row, .{ 2, 1, 1 }, invalid));
}
