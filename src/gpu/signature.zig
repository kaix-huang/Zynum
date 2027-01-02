// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host-side ABI for the CUDA image. Reuse each kernel family's own variants
//! and tile geometry. The image test checks every entry and argument in PTX.
const std = @import("std");
pub const gemm = @import("plan/gemm.zig");
const gemv = @import("plan/gemv.zig");
const fft = @import("plan/fft.zig");
pub const panel = @import("plan/panel.zig");
pub const products = @import("plan/column_products.zig");
pub const vector = @import("plan/device_vector.zig");
pub const csr = @import("plan/csr.zig");
pub const stencil = @import("plan/periodic_stencil.zig");
const batch = @import("plan/batch.zig");
const solve = @import("plan/solve.zig");

pub const module_marker = "zynum_gpu_module_v1";

pub const Entry = struct {
    name: [:0]const u8,
    threads: u32,
    parameters: []const type,
    optional: bool = false,
};

const Catalog = struct {
    output: ?[]Entry = null,
    count: usize = 0,

    fn add(self: *Catalog, name: [:0]const u8, threads: u32, parameters: []const type) void {
        self.append(.{ .name = name, .threads = threads, .parameters = parameters });
    }

    fn append(self: *Catalog, item: Entry) void {
        if (self.output) |out| out[self.count] = item;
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
        for (std.enums.values(panel.Operation)) |operation| {
            self.add(operation.name(), panel.threads, &.{ u64, u64, u32, u32, f64, f64 });
            if (operation.supportsFused())
                self.add(operation.fusedName(), panel.threads, &.{ u64, u64, u32, u32, f64, f64 });
        }
        inline for (.{ 2, 3 }) |count| self.add(panel.orderedName(count), panel.threads, panel.orderedParameters(count));
        self.add(panel.rademacher_name, panel.threads, &.{ u64, u64, u32, u32, u64, u64, u64, u64, u64, u64 });
        for (std.enums.values(panel.MixVariant)) |variant| {
            self.add(variant.name(), panel.threads, variant.parameters());
            if (variant.supportsFused())
                self.add(variant.fusedName(), panel.threads, variant.parameters());
        }
        for (std.enums.values(vector.Operation)) |operation| self.add(operation.name(), vector.threads, operation.parameters());
        self.add(products.partial, products.threads, &.{ u64, u64, u64, u64, u32, u32, u32, u32, f64 });
        self.add(products.finish, products.threads, &.{ u64, u64, u32, u32 });
        self.add(products.contiguous, products.threads, &.{ u64, u64, u64, u64, u32, u32, u32, u32, f64 });
        self.add(products.hermitian, products.threads, &.{ u64, u64, u64, u64, u32, u32, u32, u32, f64 });
        for (std.enums.values(csr.PanelKernel)) |k| {
            switch (k.operation().buffers()) {
                5 => self.add(k.name(), csr.threads, &.{ u64, u64, u64, u64, u64, u32, u32 }),
                6 => self.add(k.name(), csr.threads, &.{ u64, u64, u64, u64, u64, u64, u32, u32 }),
                7 => self.add(k.name(), csr.threads, &.{ u64, u64, u64, u64, u64, u64, u64, u32, u32 }),
                else => unreachable,
            }
        }
        for (.{ f32, f64 }) |T| self.precision(T);
        for (std.enums.values(stencil.Kernel)) |kernel|
            self.add(kernel.name(), stencil.threads, &.{ u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 });
        for (std.enums.values(stencil.Block8Kernel)) |kernel|
            self.add(kernel.name(), stencil.block8_threads, &.{ u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 });
        const split = gemm.Split;
        for (std.enums.values(split.Width)) |width|
            self.add(width.name(), split.threads, &.{ u64, u64, u64, u32, u32, u32, u32, u32, u32 });
        self.add(split.merge, split.merge_threads, &.{ u64, u64, u32, u32, u32, u32, f64, f64 });
        for (std.enums.values(gemm.Variant)) |variant| {
            const k = variant.kernel();
            self.append(.{
                .name = k.name,
                .threads = k.tile.threads,
                .parameters = &.{ u64, u64, u64, u32, u32, u32, u32, u32, u32, k.scalar, k.scalar },
                .optional = k.legacy != null,
            });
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

/// Validate launch geometry and scalar-dependent buffer access.
pub fn validShape(comptime name: [:0]const u8, grid: [3]u32, args: anytype) bool {
    inline for (comptime std.enums.values(panel.Operation)) |operation| {
        if (comptime std.mem.eql(u8, name, operation.name())) return panel.validLaunch(operation, grid, args);
        if (comptime operation.supportsFused() and std.mem.eql(u8, name, operation.fusedName())) return panel.validLaunch(operation, grid, args);
    }
    inline for (.{ 2, 3 }) |count| {
        if (comptime std.mem.eql(u8, name, panel.orderedName(count))) return panel.validOrderedLaunch(count, grid, args);
    }
    if (comptime std.mem.eql(u8, name, panel.rademacher_name)) return panel.validRademacherLaunch(grid, args);
    inline for (comptime std.enums.values(panel.MixVariant)) |variant| {
        if (comptime std.mem.eql(u8, name, variant.name())) return panel.validMixLaunch(variant, grid, args);
        if (comptime variant.supportsFused() and std.mem.eql(u8, name, variant.fusedName())) return panel.validMixLaunch(variant, grid, args);
    }
    inline for (comptime std.enums.values(vector.Operation)) |operation| {
        if (comptime std.mem.eql(u8, name, operation.name())) return vector.validLaunch(operation, grid, args);
    }
    if (comptime std.mem.eql(u8, name, products.contiguous)) return products.validContiguousLaunch(grid, args);
    if (comptime std.mem.eql(u8, name, products.hermitian)) return products.validHermitianLaunch(grid, args);
    if (comptime std.mem.eql(u8, name, products.partial)) return products.validPartialLaunch(grid, args);
    if (comptime std.mem.eql(u8, name, products.finish)) return products.validFinishLaunch(grid, args);
    inline for (comptime std.enums.values(csr.PanelKernel)) |kernel| {
        if (comptime std.mem.eql(u8, name, kernel.name())) return csr.validPanelLaunch(kernel, grid, args);
    }
    inline for (comptime std.enums.values(stencil.Kernel)) |kernel| {
        if (comptime std.mem.eql(u8, name, kernel.name())) return stencil.validLaunch(kernel, grid, args);
    }
    inline for (comptime std.enums.values(stencil.Block8Kernel)) |kernel| {
        if (comptime std.mem.eql(u8, name, kernel.name())) return stencil.validBlock8KernelLaunch(kernel, grid, args);
    }
    inline for (comptime std.enums.values(gemm.Split.Width)) |width| {
        if (comptime std.mem.eql(u8, name, width.name())) return gemm.Split.validPartials(width, grid, args);
    }
    if (comptime std.mem.eql(u8, name, gemm.Split.merge)) return gemm.Split.validMerge(grid, args);
    inline for (comptime std.enums.values(gemm.Variant)) |variant| {
        const kernel = comptime variant.kernel();
        if (comptime std.mem.eql(u8, name, kernel.name))
            return gemm.validLaunch(variant, grid, args);
    }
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
    const aligned = comptime gemm.Variant.f64_aligned.kernel().name;
    const gemm_args: struct { u64, u64, u64, u32, u32, u32, u32, u32, u32, f64, f64 } =
        .{ 16, 32, 24, 128, 96, 16, 130, 18, 129, 1, 0 };
    const gemm_grid = .{ 2, 3, 1 };
    try expect(validateThreads(aligned, 128));
    try expect(!validateThreads(aligned, 256));
    try expect(validShape(aligned, gemm_grid, gemm_args));
    try expect(!validShape(aligned, .{ 2, 3, 2 }, gemm_args));
    try expect(!validShape(aligned, .{ 2, 2, 1 }, gemm_args));
    var rejected = gemm_args;
    rejected[0] = 8;
    try expect(!validShape(aligned, gemm_grid, rejected));
    rejected = gemm_args;
    rejected[6] = 129;
    try expect(!validShape(aligned, gemm_grid, rejected));
    rejected = gemm_args;
    rejected[7] = 14;
    try expect(!validShape(aligned, gemm_grid, rejected));
    rejected = gemm_args;
    rejected[8] = 127;
    try expect(!validShape(aligned, gemm_grid, rejected));
    rejected = gemm_args;
    rejected[5] = 17;
    try expect(!validShape(aligned, gemm_grid, rejected));
    rejected = gemm_args;
    rejected[4] = 95;
    try expect(!validShape(aligned, gemm_grid, rejected));
    rejected = gemm_args;
    rejected[0] = 0;
    rejected[1] = 0;
    rejected[6] = 0;
    rejected[7] = 0;
    try expect(!validShape(aligned, gemm_grid, rejected));
    rejected[9] = -0.0;
    try expect(validShape(aligned, gemm_grid, rejected));
    rejected[9] = 1;
    rejected[5] = 0;
    try expect(validShape(aligned, gemm_grid, rejected));
}

test "raw GEMM keeps pointer and scalar contracts across active and inactive paths" {
    const expect = std.testing.expect;
    inline for (comptime std.enums.values(gemm.Variant)) |variant| {
        const kernel = comptime variant.kernel();
        const T = kernel.scalar;
        const U = @Int(.unsigned, @bitSizeOf(T));
        // Smallest positive subnormal and a signaling NaN must both select
        // the product path, even when the host is configured to flush.
        const tiny: T = @bitCast(@as(U, 1));
        const signaling: T = @bitCast(@as(U, @bitCast(std.math.inf(T))) | 1);
        const rows = kernel.tile.rows;
        const cols = kernel.tile.columns;
        const depth = kernel.tile.depth;
        const grid = .{ 1, 1, 1 };
        const valid: struct { u64, u64, u64, u32, u32, u32, u32, u32, u32, T, T } =
            .{ 16, 32, 16 + @sizeOf(T), rows, cols, depth, rows + 4, depth + 4, rows + 1, 1, 0 };
        try expect(validShape(kernel.name, grid, valid));
        try expect(!validShape(kernel.name, .{ 1, 1, 2 }, valid));
        for ([_]T{ tiny, -tiny, signaling }) |alpha| {
            var args = valid;
            args[9] = alpha;
            args[10] = 1;
            try expect(validShape(kernel.name, grid, args));
            args[0] = 0;
            try expect(!validShape(kernel.name, grid, args));
            args[0] = valid[0];
            args[1] = 0;
            try expect(!validShape(kernel.name, grid, args));
            args[1] = valid[1];
            args[2] = 0;
            try expect(!validShape(kernel.name, grid, args));
            args[2] = valid[2] + 1;
            try expect(!validShape(kernel.name, grid, args));
        }

        // Even an aligned first element must leave room for the last
        // active element, including the leading dimension between columns.
        inline for (0..3) |operand| {
            var offset = valid;
            offset[operand] = std.math.maxInt(u64) - 15;
            try expect(!validShape(kernel.name, grid, offset));
            offset[9] = -0.0;
            try expect(validShape(kernel.name, grid, offset) == (operand != 2));
            offset[10] = 1;
            try expect(validShape(kernel.name, grid, offset));
            var short = valid;
            short[6 + operand] = 1;
            try expect(!validShape(kernel.name, grid, short));
        }

        const allow_empty_inputs = switch (variant) {
            .simt32, .simt64, .f32_aligned, .f64_aligned, .tn16, .tn24, .tn32, .tn40, .tn48, .tn64, .nt => true,
            else => false,
        };
        var inactive = valid;
        inactive[0] = 0;
        inactive[1] = 0;
        inactive[6] = 0;
        inactive[7] = 0;
        inactive[8] = 0;
        inactive[9] = -0.0;
        inactive[10] = 1;
        try expect(allow_empty_inputs == validShape(kernel.name, grid, inactive));
        if (!allow_empty_inputs) {
            inactive[0] = valid[0];
            inactive[1] = valid[1];
        }
        try expect(validShape(kernel.name, grid, inactive));
        inactive[2] = 0;
        try expect(!validShape(kernel.name, grid, inactive));
        inactive[2] = valid[2];
        inactive[8] = valid[8];
        inactive[10] = 0;
        try expect(validShape(kernel.name, grid, inactive));
        inactive[10] = signaling;
        try expect(validShape(kernel.name, grid, inactive));
        inactive[2] = valid[2] + 1;
        try expect(!validShape(kernel.name, grid, inactive));

        inactive[2] = valid[2];
        inactive[5] = 0;
        inactive[9] = signaling;
        inactive[10] = 1;
        try expect(validShape(kernel.name, grid, inactive));
    }
}

test "raw NT split validates the selected panel, planes and merge before submission" {
    const expect = std.testing.expect;
    const Split = gemm.Split;
    inline for (comptime std.enums.values(Split.Width)) |width| {
        const m = @backingInt(width);
        const config = Split.init(m, m, 32769).?;
        const symbol = comptime width.name();
        const grid = config.partial_grid;
        const args: struct { u64, u64, u64, u32, u32, u32, u32, u32, u32 } = .{ 8, 16, 24, m, m, 32769, m, m, config.parts };
        try expect(validShape(symbol, grid, args));
        try expect(!validShape(symbol, .{ 2, 1, config.parts }, args));
        try expect(!validShape(symbol, .{ 1, 1, config.parts - 1 }, args));
        var bad = args;
        bad[3] = if (m == 16) 17 else 16;
        bad[4] = bad[3];
        bad[6] = bad[3];
        bad[7] = bad[3];
        try expect(!validShape(symbol, grid, bad));
        bad = args;
        bad[6] -= 1;
        try expect(!validShape(symbol, grid, bad));
        bad = args;
        bad[8] -= 1;
        try expect(!validShape(symbol, grid, bad));
        bad = args;
        bad[2] = std.math.maxInt(u64) - 7;
        try expect(!validShape(symbol, grid, bad));

        const reduce: struct { u64, u64, u32, u32, u32, u32, f64, f64 } = .{ 24, 32, m, m, m, config.parts, 1, 0 };
        try expect(validShape(Split.merge, config.merge_grid, reduce));
        try expect(!validShape(Split.merge, grid, reduce));
        var invalid = reduce;
        invalid[4] -= 1;
        try expect(!validShape(Split.merge, config.merge_grid, invalid));
        invalid = reduce;
        invalid[5] = std.math.maxInt(u32);
        try expect(!validShape(Split.merge, config.merge_grid, invalid));
        invalid = reduce;
        invalid[6] = -0.0;
        try expect(!validShape(Split.merge, config.merge_grid, invalid));
    }
    try expect(Split.init(1, 65, 1024) == null);
    try expect(Split.init(64, 1, 7) == null);
    const tiny = Split.init(1, 1, 1088).?;
    try expect(tiny.parts == 17);
    const short = Split.init(64, 64, 2048).?;
    try expect(short.width == .w16 and short.parts == 13);
    try expect(short.partial_grid[0] == 4 and short.partial_grid[1] == 4);
    const medium = Split.init(64, 64, 8192).?;
    try expect(medium.width == .w32 and medium.parts == 54);
    const lengths = [_]u32{ 8, 9, 127, 128, 257, 2304, 2305, 4096, 16384, 16385, 32768, 32769, std.math.maxInt(u32) };
    for (lengths) |k| {
        for (1..65) |m| {
            for (1..65) |n| {
                const p = Split.init(@intCast(m), @intCast(n), k).?;
                try expect(p.parts >= 2 and p.parts <= Split.max_parts);
                try expect((p.parts - 1) * 4 < k);
                try expect(p.partial_grid[2] == p.parts and p.workspace_len == m * n * p.parts);
                try expect(p.merge_grid[0] == (m * n + Split.outputs - 1) / Split.outputs);
            }
        }
    }
    const largest = Split.init(64, 64, std.math.maxInt(u32)).?;
    try expect(largest.workspace_len == 64 * 64 * largest.parts);
}

test "stencil launch checks arithmetic, geometry and every f64 range" {
    const expect = std.testing.expect;
    const Args = struct { u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 };
    const good: Args = .{ 0x1000, 0x2000000, 0x4000000, 0x4000000, 0x5000000, 40, 40, 40, 33, 6, 0.81 };
    const grid = [3]u32{ 6, 40, 40 };
    const max = std.math.maxInt(u32);
    const policies = [_]struct { stencil.Arithmetic, stencil.Kernel, stencil.Kernel }{
        .{ .separate, .separate, .separate6 },
        .{ .fused_neighbors, .fused_neighbors, .fused_neighbors6 },
        .{ .fused, .fused, .fused6 },
    };
    // Shape, width, order and the exact grid. A 1-D grid must use the
    // general kernel even if only one axis is too short for the sixth tap.
    const cases = [_]struct { [3]u32, u32, u32, [3]u32 }{
        .{ .{ 6, 6, 6 }, 1, 6, .{ 1, 6, 6 } },
        .{ .{ 8, 6, 9 }, 32, 6, .{ 1, 6, 9 } },
        .{ .{ 9, 7, 6 }, 33, 6, .{ 2, 7, 6 } },
        .{ .{ 9, 7, 6 }, 33, 5, .{ 49, 1, 1 } },
        .{ .{ 5, 7, 6 }, 33, 6, .{ 28, 1, 1 } },
        .{ .{ 9, 5, 6 }, 33, 6, .{ 35, 1, 1 } },
        .{ .{ 9, 7, 5 }, 33, 6, .{ 41, 1, 1 } },
        .{ .{ 1, 2, 3 }, 33, 9, .{ 1, 1, 1 } },
        .{ .{ 6, 65535, 6 }, 2, 6, .{ 1, 65535, 6 } },
        .{ .{ 6, 65536, 6 }, 2, 6, .{ 18432, 1, 1 } },
        .{ .{ 6, 6, 65535 }, 2, 6, .{ 1, 6, 65535 } },
        .{ .{ 6, 6, 65536 }, 2, 6, .{ 18432, 1, 1 } },
        .{ .{ 65536, 8, 8 }, 1023, 6, .{ 261888, 8, 8 } },
        // Exactly 2^32 - 1 elements, then 2^32 elements.
        .{ .{ 65537, 257, 17 }, 15, 6, .{ 3841, 257, 17 } },
        .{ .{ 65536, 8, 8 }, 1024, 6, .{ 16777216, 1, 1 } },
        .{ .{ max, 1, 1 }, 512, 6, .{ stencil.max_blocks, 1, 1 } },
    };

    inline for (policies) |policy| {
        const mode, const flat, const line = policy;
        const fast = comptime line.name();
        const general = comptime flat.name();
        try expect(line.arithmetic() == mode and flat.arithmetic() == mode);
        inline for (.{ fast, general }) |symbol| {
            validate(symbol, Args);
            try expect(validateThreads(symbol, 256));
            try expect(!validateThreads(symbol, 128));
        }
        for (cases) |case| {
            const shape, const width, const order, const expected = case;
            const nx, const ny, const nz = shape;
            const spec: stencil.Spec = .{ .shape = shape, .width = width, .order = order, .arithmetic = mode, .divisor = 1 };
            // Disjoint virtual ranges even for the capped grid. The read-only
            // operands may legally alias one another.
            const raw: Args = .{ 0x1000, 1 << 45, 1 << 46, 1 << 46, 1 << 46, nx, ny, nz, width, order, 1 };
            if (@as(u64, nx) * ny * nz * width > std.math.maxInt(usize) / @sizeOf(f64)) {
                try std.testing.expectError(error.SizeOverflow, stencil.plan(spec));
                try expect(!validShape(fast, expected, raw) and !validShape(general, expected, raw));
                continue;
            }
            const planned = try stencil.plan(spec);
            const by_line = expected[1] > 1;
            try expect(planned.kernel == (if (by_line) line else flat));
            try std.testing.expectEqual(expected, planned.grid);
            try expect(validShape(fast, expected, raw) == by_line);
            try expect(validShape(general, expected, raw) != by_line);
        }
        try std.testing.expectError(error.SizeOverflow, stencil.plan(.{
            .shape = .{ max, max, max },
            .width = 1,
            .order = 6,
            .arithmetic = mode,
            .divisor = 1,
        }));
        try expect(validShape(fast, grid, good));
        try expect(!validShape(general, .{ 8250, 1, 1 }, good));
        try expect(!validShape(fast, .{ 8250, 1, 1 }, good));
        try expect(!validShape(fast, .{ 5, 40, 40 }, good));
        try expect(!validShape(fast, .{ 6, 39, 40 }, good));
        try expect(!validShape(fast, .{ 6, 40, 41 }, good));
        inline for (0..5) |i| {
            var bad = good;
            bad[i] = 0;
            try expect(!validShape(fast, grid, bad));
            bad[i] = good[i] + 1;
            try expect(!validShape(fast, grid, bad));
            bad[i] = std.math.maxInt(u64) - 7;
            try expect(!validShape(fast, grid, bad));
            bad[i] = if (i == 1) good[0] + 8 else good[1] + 8;
            try expect(!validShape(fast, grid, bad));
        }
        inline for (5..10) |i| {
            var bad = good;
            bad[i] = 0;
            try expect(!validShape(fast, grid, bad));
        }
        var args = good;
        args[10] = std.math.floatTrueMin(f64);
        try expect(validShape(fast, grid, args));
        for ([_]f64{ 0, -0.0, -1, std.math.inf(f64), std.math.nan(f64) }) |bad| {
            args[10] = bad;
            try expect(!validShape(fast, grid, args));
        }
        args = good;
        args[5] = 9;
        args[6] = 5;
        args[7] = 6;
        try expect(!validShape(fast, .{ 2, 5, 6 }, args));
        try expect(!validShape(general, .{ 34, 1, 1 }, args));
        args[9] = 10;
        try expect(!validShape(general, .{ 35, 1, 1 }, args));
    }
}

test "raw CSR panel launches check each kernel shape and known spans" {
    const expect = std.testing.expect;
    inline for (comptime std.enums.values(csr.PanelKernel)) |kind| {
        const name = comptime kind.name();
        const rows: u32 = 17 * kind.group();
        const width: u32 = kind.smallCooperativeWidth() orelse 32;
        const blocks = kind.blocks(rows, width).?;
        const geometry = .{ blocks, 1, 1 };
        // Read intervals may share addresses; Y must be disjoint from them.
        const args = switch (comptime kind.operation().buffers()) {
            5 => @as(struct { u64, u64, u64, u64, u64, u32, u32 }, .{ 8, 8, 16, 16, 0x10000, rows, width }),
            6 => @as(struct { u64, u64, u64, u64, u64, u64, u32, u32 }, .{ 8, 8, 16, 16, 0x10000, 16, rows, width }),
            7 => @as(struct { u64, u64, u64, u64, u64, u64, u64, u32, u32 }, .{ 8, 8, 16, 16, 0x10000, 16, 16, rows, width }),
            else => unreachable,
        };
        const n = comptime kind.operation().buffers();
        try expect(validShape(name, geometry, args));
        try expect(!validShape(name, .{ blocks - 1, 1, 1 }, args));
        try expect(!validShape(name, .{ blocks, 1, 2 }, args));
        var bad = args;
        bad[n] = 0;
        try expect(!validShape(name, geometry, bad));
        bad = args;
        bad[n + 1] = 33;
        try expect(!validShape(name, geometry, bad));
        if (kind.group() > 1) {
            bad = args;
            bad[n] -= 1;
            try expect(!validShape(name, geometry, bad));
        }
        inline for (0..n) |i| {
            bad = args;
            bad[i] = 0;
            try expect(!validShape(name, geometry, bad));
            bad = args;
            if (kind.blockColumns() == 8 and i >= 2) {
                bad[i] += 8;
                try expect(!validShape(name, geometry, bad));
                bad = args;
            }
            bad[i] += 1;
            try expect(!validShape(name, geometry, bad));
            bad = args;
            if (i != 4) {
                bad[i] = bad[4];
                try expect(!validShape(name, geometry, bad));
            }
        }
        bad = args;
        bad[0] = bad[4] - 4;
        try expect(!validShape(name, geometry, bad));
        bad = args;
        bad[4] = std.math.maxInt(u64) - 7;
        try expect(!validShape(name, geometry, bad));
        if (n >= 6) {
            bad = args;
            bad[5] = bad[4] - 8;
            try expect(!validShape(name, geometry, bad));
        }
        if (n == 7) {
            bad = args;
            bad[6] = bad[4] - 8;
            try expect(!validShape(name, geometry, bad));
        }
    }
    // A maximal legal shape must not wrap geometry or the output extent.
    const max = std.math.maxInt(u32);
    const huge: struct { u64, u64, u64, u64, u64, u32, u32 } = .{ 8, 8, 8, 8, 1 << 40, max, 32 };
    try expect(validShape("zynum_csr_panel_f64_product", .{ csr.PanelKernel.product.blocks(max, 32).?, 1, 1 }, huge));
}

test "raw CSR row and cooperative grids accept exactly the supported dimensions" {
    const expect = std.testing.expect;
    const max_grouped = std.math.maxInt(u32) - 7;
    inline for (comptime std.enums.values(csr.PanelKernel)) |kind| {
        const name = comptime kind.name();
        const n = comptime kind.operation().buffers();
        for ([_]u32{ 8, 128, 136, 520, max_grouped }) |rows| {
            for (1..33) |width_value| {
                const width: u32 = @intCast(width_value);
                const args = switch (n) {
                    5 => @as(struct { u64, u64, u64, u64, u64, u32, u32 }, .{ 8, 8, 16, 16, 1 << 44, rows, width }),
                    6 => @as(struct { u64, u64, u64, u64, u64, u64, u32, u32 }, .{ 8, 8, 16, 16, 1 << 44, 16, rows, width }),
                    7 => @as(struct { u64, u64, u64, u64, u64, u64, u64, u32, u32 }, .{ 8, 8, 16, 16, 1 << 44, 16, 16, rows, width }),
                    else => unreachable,
                };
                const old: u32 = @intCast((@as(u64, rows / kind.group()) * width + 127) / 128);
                const expanded: u32 = @intCast((@as(u64, rows) * width + 127) / 128);
                if (kind.smallCooperativeWidth()) |w| {
                    const allowed = width == w;
                    try std.testing.expectEqual(if (allowed) @as(?u32, expanded) else null, kind.blocks(rows, width));
                    for ([_]u32{ 0, old, expanded - 1, expanded, expanded + 1 }) |x| {
                        try expect(validShape(name, .{ x, 1, 1 }, args) == (allowed and x == expanded));
                    }
                    if (allowed) {
                        var unaligned = args;
                        inline for (2..n) |i| {
                            unaligned = args;
                            unaligned[i] += 8;
                            try expect(validShape(name, .{ expanded, 1, 1 }, unaligned));
                        }
                    }
                    continue;
                }
                if (kind.blockColumns() == 8) {
                    const allowed = switch (width) {
                        1, 2, 4, 8, 16, 32 => true,
                        else => false,
                    };
                    const pairs: u32 = @intCast((@as(u64, rows) * ((width + 1) / 2) + 127) / 128);
                    try std.testing.expectEqual(if (allowed) @as(?u32, pairs) else null, kind.blocks(rows, width));
                    for ([_]u32{ 0, pairs - 1, pairs, pairs + 1, old }) |x| {
                        try expect(validShape(name, .{ x, 1, 1 }, args) == (allowed and x == pairs));
                    }
                    continue;
                }
                const narrow = kind.group() == 8 and (width == 1 or width == 2 or width == 4);
                const preferred = if (narrow) expanded else old;
                try std.testing.expectEqual(preferred, kind.blocks(rows, width).?);
                try expect(validShape(name, .{ old, 1, 1 }, args));
                try expect(validShape(name, .{ preferred, 1, 1 }, args));
                try expect(validShape(name, .{ expanded, 1, 1 }, args) == (narrow or expanded == old));
                const cooperative = kind.group() == 8 and width == 32;
                const groups = rows / kind.group();
                for ([_]u32{ 0, old - 1, old + 1, preferred - 1, preferred + 1, expanded + 1, groups - 1, groups, groups + 1 }) |x| {
                    try expect(validShape(name, .{ x, 1, 1 }, args) == (x == old or x == preferred or (cooperative and x == groups)));
                }
                if (cooperative) {
                    var unaligned = args;
                    inline for (2..n) |i| {
                        unaligned = args;
                        unaligned[i] += 8;
                        try expect(validShape(name, .{ old, 1, 1 }, unaligned));
                        try expect(validShape(name, .{ groups, 1, 1 }, unaligned));
                    }
                    try expect(!validShape(name, .{ groups, 2, 1 }, args));
                    try expect(!validShape(name, .{ groups, 1, 2 }, args));
                }
                try expect(!validShape(name, .{ preferred, 2, 1 }, args));
                try expect(!validShape(name, .{ preferred, 1, 2 }, args));
                var bad = args;
                bad[n] = 0;
                try expect(!validShape(name, .{ preferred, 1, 1 }, bad));
                bad = args;
                bad[n + 1] = 0;
                try expect(!validShape(name, .{ preferred, 1, 1 }, bad));
                bad[n + 1] = 33;
                try expect(!validShape(name, .{ preferred, 1, 1 }, bad));
                if (kind.group() == 8) {
                    bad = args;
                    bad[n] = rows - 1;
                    try expect(!validShape(name, .{ preferred, 1, 1 }, bad));
                }
                // Both exact geometries still enforce known span and device-address guards.
                bad = args;
                bad[4] = std.math.maxInt(u64) - 7;
                try expect(!validShape(name, .{ old, 1, 1 }, bad));
                try expect(!validShape(name, .{ preferred, 1, 1 }, bad));
            }
        }
    }
}

test "raw products validate partial and finish spans, preserving read aliases" {
    const expect = std.testing.expect;
    const Partial = struct { u64, u64, u64, u64, u32, u32, u32, u32, f64 };
    const Finish = struct { u64, u64, u32, u32 };
    const part: Partial = .{ 8, 8, 8, 0x10000, 257, 3, 3, 129, -0.75 };
    const p = try products.plan(part[4], part[5], part[6], part[7], part[8]);
    const partial_grid = .{ p.partial_blocks, 1, 1 };
    try expect(validShape(products.partial, partial_grid, part));
    try expect(!validShape(products.partial, .{ p.partial_blocks + 1, 1, 1 }, part));
    try expect(!validShape(products.partial, .{ p.partial_blocks, 2, 1 }, part));
    for (0..12) |index| {
        var bad = part;
        switch (index) {
            0 => bad[4] = 0,
            1 => bad[5] = 0,
            2 => bad[5] = 33,
            3 => bad[6] = 2,
            4 => bad[7] = 0,
            5 => bad[7] = bad[4] + 1,
            6 => bad[8] = std.math.inf(f64),
            7 => bad[0] = 0,
            8 => bad[2] += 1,
            9 => bad[3] = 16,
            10 => bad[3] = bad[0] + p.panel_bytes - 8,
            else => bad[3] = std.math.maxInt(u64) - 7,
        }
        try expect(!validShape(products.partial, partial_grid, bad));
    }
    var direct = part;
    direct[6] = 1;
    direct[2] = 0; // C is inactive but its typed pointer cannot be null.
    try expect(!validShape(products.partial, partial_grid, direct));
    direct[2] = direct[0];
    try expect(validShape(products.partial, partial_grid, direct));
    direct[2] = direct[3]; // The inactive C may even alias scratch.
    try expect(validShape(products.partial, partial_grid, direct));

    const finish: Finish = .{ 8, 8 + p.scratch_bytes, 3, 129 };
    try expect(validShape(products.finish, .{ 9, 1, 1 }, finish));
    for ([_][3]u32{ .{ 0, 1, 1 }, .{ 1, 1, 1 }, .{ 6, 1, 1 }, .{ 9, 2, 1 }, .{ 9, 1, 2 } }) |grid| {
        try expect(!validShape(products.finish, grid, finish));
    }
    var bad_finish = finish;
    bad_finish[2] = 0;
    try expect(!validShape(products.finish, .{ 9, 1, 1 }, bad_finish));
    bad_finish = finish;
    bad_finish[3] = products.max_parts + 1;
    try expect(!validShape(products.finish, .{ 9, 1, 1 }, bad_finish));
    bad_finish = finish;
    bad_finish[1] -= 8;
    try expect(!validShape(products.finish, .{ 9, 1, 1 }, bad_finish));
    bad_finish = finish;
    bad_finish[0] = std.math.maxInt(u64) - 7;
    try expect(!validShape(products.finish, .{ 9, 1, 1 }, bad_finish));
}

test "raw contiguous products require equal intervals and one or three fields" {
    const expect = std.testing.expect;
    const Partial = struct { u64, u64, u64, u64, u32, u32, u32, u32, f64 };
    const part: Partial = .{ 8, 8, 8, 0x10000, 260, 4, 3, 130, -0.75 };
    const p = try products.planContiguous(part[4], part[5], part[6], part[7], part[8]);
    const grid = .{ p.partial_blocks, @as(u32, 1), @as(u32, 1) };
    try expect(validShape(products.contiguous, grid, part));
    try expect(!validShape(products.contiguous, .{ p.partial_blocks + 1, 1, 1 }, part));
    try expect(!validShape(products.contiguous, .{ p.partial_blocks, 1, 2 }, part));
    for (0..14) |index| {
        var bad = part;
        switch (index) {
            0 => bad[4] = 0,
            1 => bad[5] = 0,
            2 => bad[5] = 33,
            3 => bad[6] = 2,
            4 => bad[7] = 0,
            5 => bad[7] = bad[4] + 1,
            6 => bad[8] = std.math.inf(f64),
            7 => bad[0] = 0,
            8 => bad[2] += 1,
            9 => bad[3] = 16,
            10 => bad[3] = bad[0] + p.panel_bytes - 8,
            11 => bad[3] = std.math.maxInt(u64) - 7,
            12 => bad[4] += 1,
            else => bad[7] -= 1,
        }
        try expect(!validShape(products.contiguous, grid, bad));
    }
    var direct = part;
    direct[6] = 1;
    try expect(validShape(products.contiguous, grid, direct));
    direct[2] = 0;
    try expect(!validShape(products.contiguous, grid, direct));
    direct[2] = direct[3];
    try expect(validShape(products.contiguous, grid, direct));

    // Only one part, maximal legal part count, and a row count larger
    // than INT32_MAX must retain full-width address arithmetic.
    const max = std.math.maxInt(u32);
    const large: Partial = .{ 8, 8, 8, 1 << 44, max - 65535, 32, 3, 65536, 1.0 };
    const geometry = try products.planContiguous(large[4], large[5], large[6], large[7], large[8]);
    try expect(validShape(products.contiguous, .{ geometry.partial_blocks, 1, 1 }, large));
    var single = large;
    single[7] = 1;
    try expect(validShape(products.contiguous, .{ 1, 1, 1 }, single));
    var too_many = large;
    too_many[4] = 65537;
    too_many[7] = 65537;
    try expect(!validShape(products.contiguous, .{ 8193, 1, 1 }, too_many));
}

test "explicit fused panel and mix entries retain the checked launch geometry" {
    const expect = std.testing.expect;
    inline for (comptime std.enums.values(panel.Operation)) |operation| {
        const name = comptime operation.fusedName();
        if (comptime operation.supportsFused()) {
            const entry = comptime lookup(name).?;
            const separate = comptime lookup(operation.name()).?;
            try std.testing.expectEqual(separate.parameters.len, entry.parameters.len);
            inline for (separate.parameters, entry.parameters) |a, b| try expect(a == b);
            const good: struct { u64, u64, u32, u32, f64, f64 } = .{ 8, 0x10000, 257, 3, -1.0, 0.25 };
            try expect(validShape(name, .{ 4, 1, 1 }, good));
            try expect(!validShape(name, .{ 5, 1, 1 }, good));
            var bad = good;
            bad[1] = bad[0] + 257 * 3 * 8 - 8;
            try expect(!validShape(name, .{ 4, 1, 1 }, bad));
            bad = good;
            bad[4] = std.math.inf(f64);
            try expect(!validShape(name, .{ 4, 1, 1 }, bad));
        } else {
            try expect(lookup(name) == null);
        }
    }
    inline for (comptime std.enums.values(panel.MixVariant)) |variant| {
        const name = comptime variant.fusedName();
        if (comptime variant.supportsFused()) {
            const entry = comptime lookup(name).?;
            const count = comptime variant.buffers();
            const separate = comptime lookup(variant.name()).?;
            try std.testing.expectEqual(separate.parameters.len, entry.parameters.len);
            inline for (separate.parameters, entry.parameters) |a, b| try expect(a == b);
            // Every span is at a different aligned address.
            var args: @Tuple(entry.parameters) = undefined;
            inline for (0..count) |i| args[i] = 8 + 0x10000 * i;
            args[count] = 257;
            args[count + 1] = 3;
            try expect(validShape(name, .{ 4, 1, 1 }, args));
            try expect(!validShape(name, .{ 4, 2, 1 }, args));
            var bad = args;
            bad[0] = bad[count - 1];
            try expect(!validShape(name, .{ 4, 1, 1 }, bad));
            bad = args;
            bad[comptime variant.coefficientBinding().?] = std.math.maxInt(u64) - 7;
            try expect(!validShape(name, .{ 4, 1, 1 }, bad));
        } else {
            try expect(lookup(name) == null);
        }
    }
}

test "resident scalar vector raw launches reject invalid grids and overlapping buffers" {
    const t = std.testing;
    const subtract = comptime vector.Operation.subtract_scaled.name();
    const divide = comptime vector.Operation.divide.name();
    const args: struct { u64, u64, u64, u64 } = .{ 8, 8 + 257 * 8, 8 + 2 * 257 * 8, 257 };
    try t.expect(validateThreads(subtract, 256));
    try t.expect(validateThreads(divide, 256));
    try t.expect(validShape(subtract, .{ 2, 1, 1 }, args));
    try t.expect(!validShape(subtract, .{ 1, 1, 1 }, args));
    try t.expect(!validShape(subtract, .{ 2, 1, 2 }, args));
    var bad = args;
    bad[1] -= 8;
    try t.expect(!validShape(subtract, .{ 2, 1, 1 }, bad));
    bad = args;
    bad[2] -= 8;
    try t.expect(!validShape(subtract, .{ 2, 1, 1 }, bad));
    bad = args;
    bad[1] += 1;
    try t.expect(!validShape(subtract, .{ 2, 1, 1 }, bad));
    bad = args;
    bad[2] = 0;
    try t.expect(!validShape(subtract, .{ 2, 1, 1 }, bad));
    bad = args;
    bad[1] = std.math.maxInt(u64) - 7;
    try t.expect(!validShape(subtract, .{ 2, 1, 1 }, bad));
    const d: struct { u64, u64, u64 } = .{ 8, 8 + 257 * 8, 257 };
    try t.expect(validShape(divide, .{ 2, 1, 1 }, d));
    var wrong = d;
    wrong[1] -= 8;
    try t.expect(!validShape(divide, .{ 2, 1, 1 }, wrong));
    wrong = d;
    wrong[2] = std.math.maxInt(u64);
    try t.expect(!validShape(divide, .{ 2, 1, 1 }, wrong));
}

test "fused block8 stencil checks every known span and the exact geometry" {
    const t = std.testing;
    const symbol = stencil.block8_name;
    const Args = struct { u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 };
    validate(symbol, Args);
    try t.expect(validateThreads(symbol, 128));
    try t.expect(!validateThreads(symbol, 256));
    const good: Args = .{
        1 << 20, 1 << 30, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20,
        9,       6,       7,       16,      3,       0.75,
    };
    const grid: [3]u32 = .{ 2, 6, 7 };
    try t.expect(validShape(symbol, grid, good));
    inline for (.{ .{ stencil.Block8Kernel.quad8, 2 }, .{ stencil.Block8Kernel.quad16, 3 }, .{ stencil.Block8Kernel.quad32, 5 } }) |case| {
        const quad = comptime case[0].name();
        validate(quad, Args);
        var launch_args = good;
        launch_args[10] = 65;
        try t.expect(validShape(quad, .{ case[1], 6, 7 }, launch_args));
        try t.expect(!validShape(quad, .{ case[1] - 1, 6, 7 }, launch_args));
        try t.expect(!validShape(quad, .{ case[1] + 1, 6, 7 }, launch_args));
        launch_args[8] = launch_args[1] - 16 * case[0].width() * 8 + 16;
        try t.expect(!validShape(quad, .{ case[1], 6, 7 }, launch_args));
        launch_args[8] -= 16;
        try t.expect(validShape(quad, .{ case[1], 6, 7 }, launch_args));
    }
    for ([_][3]u32{ .{ 1, 6, 7 }, .{ 3, 6, 7 }, .{ 2, 5, 7 }, .{ 2, 6, 8 }, .{ 2, 6, 0 } }) |g|
        try t.expect(!validShape(symbol, g, good));
    const plan = try stencil.planBlock8(.{
        .shape = .{ 9, 6, 7 },
        .width = 32,
        .order = 6,
        .columns = 16,
        .entries = 3,
        .divisor = good[15],
    }, &(blk: {
        var offsets: [9 * 6 * 7 + 1]u32 = @splat(3);
        offsets[0] = 0;
        break :blk offsets;
    }), &.{ 0, 1, 0 });
    const required = [_]u32{ 16, 16, 8, 8, 8, 4, 4, 16, 16, 16 };
    try t.expectEqual(required, stencil.block8_alignments);
    inline for (required, 0..) |alignment, i| {
        var bad = good;
        bad[i] = 0;
        try t.expect(!validShape(symbol, grid, bad));
        bad = good;
        bad[i] += alignment / 2;
        try t.expect(!validShape(symbol, grid, bad));
        bad = good;
        bad[i] = std.math.maxInt(u64) & ~@as(u64, alignment - 1);
        try t.expect(!validShape(symbol, grid, bad));
        if (i != 1) {
            bad = good;
            bad[i] = bad[1] - plan.bytes[i] + alignment;
            try t.expect(!validShape(symbol, grid, bad));
            bad[i] = bad[1] - plan.bytes[i];
            try t.expect(validShape(symbol, grid, bad));
            bad[i] = bad[1] + plan.bytes[1] - alignment;
            try t.expect(!validShape(symbol, grid, bad));
            bad[i] = bad[1] + plan.bytes[1];
            try t.expect(validShape(symbol, grid, bad));
        }
    }
    inline for (10..15) |i| {
        var bad = good;
        bad[i] = 0;
        try t.expect(!validShape(symbol, grid, bad));
    }
    var bad = good;
    bad[13] = 7;
    try t.expect(!validShape(symbol, grid, bad));
    for ([_]f64{ 0, -0.0, -1, std.math.inf(f64), std.math.nan(f64) }) |divisor| {
        bad = good;
        bad[15] = divisor;
        try t.expect(!validShape(symbol, grid, bad));
    }
    const huge: Args = .{ 0x1000, 1 << 42, 1 << 43, 1 << 43, 1 << 43, 1 << 43, 1 << 43, 1 << 43, 1 << 43, 1 << 43, 65535, 8, 256, 16, 3, 1 };
    try t.expect(validShape(symbol, .{ 8192, 8, 256 }, huge));
    bad = huge;
    bad[10] = 65536;
    try t.expect(!validShape(symbol, .{ 8192, 8, 256 }, bad)); // 2^32 panel elements
    bad = huge;
    bad[10] = 6;
    bad[11] = 65536;
    bad[12] = 6;
    try t.expect(!validShape(symbol, .{ 1, 65536, 6 }, bad));
    try checkBlock8W4Launch();
}

fn checkBlock8W4Launch() !void {
    const t = std.testing;
    const Args = struct { u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 };
    const good: Args = .{
        1 << 20, 1 << 30, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20,
        129,     6,       7,       17,      3,       0.75,
    };
    const kernel = stencil.Block8Kernel.quad4;
    const name = comptime kernel.name();
    const grid: [3]u32 = .{ 2, 6, 7 };
    validate(name, Args);
    try t.expectEqualStrings("zynum_stencil_f64_chebyshev_block8_w4", name);
    try t.expect(validateThreads(name, 128));
    try t.expect(!validateThreads(name, 256));
    try t.expect(validShape(name, grid, good));
    for ([_][3]u32{ .{ 1, 6, 7 }, .{ 3, 6, 7 }, .{ 2, 6, 6 }, .{ 2, 5, 7 } }) |wrong|
        try t.expect(!validShape(name, wrong, good));
    const spec: stencil.Block8Spec = .{
        .shape = .{ 129, 6, 7 },
        .width = 4,
        .order = 6,
        .columns = 17,
        .entries = 3,
        .divisor = 0.75,
    };
    var offsets: [129 * 6 * 7 + 1]u32 = @splat(3);
    offsets[0..3].* = .{ 0, 2, 2 };
    const indices = [_]u32{ 1, 0, 1 };
    const layout = try stencil.planBlock8(spec, &offsets, &indices);
    try t.expectEqual(kernel, layout.kernel);
    try t.expectEqual(grid, layout.grid);
    try t.expectEqual(@as(u64, 129 * 6 * 7 * 4 * 8), layout.bytes[1]);
    inline for (layout.bytes, stencil.block8_alignments, 0..) |bytes, alignment, i| {
        var bad = good;
        bad[i] = 0;
        try t.expect(!validShape(name, grid, bad));
        bad = good;
        bad[i] += alignment / 2;
        try t.expect(!validShape(name, grid, bad));
        bad = good;
        bad[i] = std.math.maxInt(u64) & ~@as(u64, alignment - 1);
        try t.expect(!validShape(name, grid, bad));
        if (i != 1) {
            bad = good;
            bad[i] = bad[1] - bytes;
            try t.expect(validShape(name, grid, bad));
            bad[i] += alignment;
            try t.expect(!validShape(name, grid, bad));
            bad[i] = bad[1] + layout.bytes[1];
            try t.expect(validShape(name, grid, bad));
            bad[i] -= alignment;
            try t.expect(!validShape(name, grid, bad));
        }
    }
    inline for (10..15) |i| {
        var bad = good;
        bad[i] = 0;
        try t.expect(!validShape(name, grid, bad));
    }
    var bad = good;
    bad[10] = std.math.maxInt(u32);
    bad[11] = std.math.maxInt(u32);
    try t.expect(!validShape(name, grid, bad));
    // The original unsuffixed symbol retains its 32-column geometry.
    try t.expectEqualStrings(stencil.block8_name, stencil.Block8Kernel.pair32.name());
    try t.expectEqual(@as(u32, 32), stencil.Block8Kernel.pair32.width());
    try t.expectEqual(@as(u32, 2), stencil.Block8Kernel.pair32.lanes());
    try t.expect(!validShape(stencil.block8_name, grid, good));
    var narrow = spec;
    narrow.width = 2;
    try t.expectError(error.Unsupported, stencil.planBlock8(narrow, &offsets, &indices));
    try t.expect(lookup("zynum_stencil_f64_chebyshev_block8_w2") == null);
}

test "raw Hermitian products require adjacent pairs and C bound to A" {
    const expect = std.testing.expect;
    const Args = struct { u64, u64, u64, u64, u32, u32, u32, u32, f64 };
    validate(products.hermitian, Args);
    // All pointers need only eight-byte alignment; A and B may alias.
    const valid: Args = .{ 8, 8, 8, 0x10008, 259, 6, 1, 129, -0.75 };
    const grid: [3]u32 = .{ 2, 1, 1 };
    try expect(validateThreads(products.hermitian, 256));
    try expect(validShape(products.hermitian, grid, valid));
    try expect(!validShape(products.hermitian, .{ 4, 1, 1 }, valid));
    try expect(!validShape(products.hermitian, .{ 2, 2, 1 }, valid));
    const planned = try products.planHermitian(valid[4], valid[5], valid[6], valid[7], valid[8]);
    try std.testing.expectEqual(@as(u64, 129 * 6 * 8), planned.scratch_bytes);
    try std.testing.expectEqual(@as(u64, 6 * 8), planned.output_bytes);
    for (0..14) |i| {
        var bad = valid;
        switch (i) {
            0 => bad[4] = 0,
            1 => bad[5] = 0,
            2 => bad[5] = 5,
            3 => bad[5] = 34,
            4 => bad[6] = 2,
            5 => bad[6] = 3,
            6 => bad[7] = 0,
            7 => bad[7] = bad[4] + 1,
            8 => bad[8] = std.math.nan(f64),
            9 => bad[2] = valid[0] + 8,
            10 => bad[1] = 4,
            11 => bad[3] = valid[0] + planned.panel_bytes - 8,
            12 => bad[3] = std.math.maxInt(u64) - 7,
            else => bad[1] = std.math.maxInt(u64) - 7,
        }
        try expect(!validShape(products.hermitian, grid, bad));
    }
    const large: Args = .{ 8, 8, 8, 1 << 44, std.math.maxInt(u32), 32, 1, 65536, 1 };
    try expect(validShape(products.hermitian, .{ 4096, 1, 1 }, large));
}

test "ordered AXPY signatures impose exact shape and disjoint spans" {
    const expect = std.testing.expect;
    const Args2 = struct { u64, u64, u64, u32, u32, f64, f64, f64, f64 };
    const Args3 = struct { u64, u64, u64, u64, u32, u32, f64, f64, f64, f64, f64, f64 };
    validate(panel.orderedName(2), Args2);
    validate(panel.orderedName(3), Args3);
    try expect(validateThreads(panel.orderedName(2), 256));
    try expect(validateThreads(panel.orderedName(3), 256));
    try expect(!validateThreads(panel.orderedName(3), 128));
    const bytes = 257 * 3 * 8;
    const a: Args2 = .{ 8, 8 + bytes, 8 + 2 * bytes, 257, 3, 1.0, -0.0, -1.0, 0.0 };
    const b: Args3 = .{ 8, 8 + bytes, 8 + 2 * bytes, 8 + 3 * bytes, 257, 3, 1.0, -0.0, -1.0, 0.0, 0x1p-1074, 0.5 };
    const grid: [3]u32 = .{ 4, 1, 1 };
    try expect(validShape(panel.orderedName(2), grid, a));
    try expect(validShape(panel.orderedName(3), grid, b));
    try expect(!validShape(panel.orderedName(2), .{ 3, 1, 1 }, a));
    try expect(!validShape(panel.orderedName(3), .{ 4, 2, 1 }, b));
    inline for (0..4) |i| {
        var bad = b;
        bad[i] = 0;
        try expect(!validShape(panel.orderedName(3), grid, bad));
        bad = b;
        bad[i] += 1;
        try expect(!validShape(panel.orderedName(3), grid, bad));
        bad = b;
        bad[i] = std.math.maxInt(u64) - 7;
        try expect(!validShape(panel.orderedName(3), grid, bad));
        inline for (0..i) |j| {
            bad = b;
            bad[i] = bad[j];
            try expect(!validShape(panel.orderedName(3), grid, bad));
            bad[i] = bad[j] + bytes - 8;
            try expect(!validShape(panel.orderedName(3), grid, bad));
        }
    }
    inline for (6..12) |i| {
        var bad = b;
        bad[i] = std.math.inf(f64);
        try expect(!validShape(panel.orderedName(3), grid, bad));
        bad[i] = std.math.nan(f64);
        try expect(!validShape(panel.orderedName(3), grid, bad));
    }
    var bad = b;
    bad[4] = 0;
    try expect(!validShape(panel.orderedName(3), grid, bad));
    bad = b;
    bad[5] = 33;
    try expect(!validShape(panel.orderedName(3), grid, bad));
}
