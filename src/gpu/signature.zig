// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host-side ABI for the CUDA image. Reuse each kernel family's own variants
//! and tile geometry. The image test checks every entry and argument in PTX.
const std = @import("std");
pub const gemm = @import("plan/gemm.zig");
const gemv = @import("plan/gemv.zig");
const fft = @import("plan/fft.zig");
const csr = @import("plan/csr.zig");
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
        for (.{ f32, f64 }) |T| self.precision(T);
        for (std.enums.values(stencil.Kernel)) |kernel|
            self.add(kernel.name(), stencil.threads, &.{ u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 });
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
    inline for (comptime std.enums.values(stencil.Kernel)) |kernel| {
        if (comptime std.mem.eql(u8, name, kernel.name())) return stencil.validLaunch(kernel, grid, args);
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
