// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One launch contract for preparation, host dispatch and device exports.
//! An explicit serial reduction preserves increasing column order per row.
const std = @import("std");

pub const threads = 128;
pub const Variant = enum {
    scalar,
    subwarp4,
    subwarp8,
    warp,
    tile4,
    subwarp8_tile4,
    warp_tile4,
    scalar_tile8,
    subwarp4_tile4,
    subwarp4_tile8,
    subwarp4_tile9,
    subwarp8_tile8,
    subwarp8_tile9,

    pub fn lanes(v: Variant) u32 {
        return switch (v) {
            .scalar, .tile4, .scalar_tile8 => 1,
            .subwarp4, .subwarp4_tile4, .subwarp4_tile8, .subwarp4_tile9 => 4,
            .subwarp8, .subwarp8_tile4, .subwarp8_tile8, .subwarp8_tile9 => 8,
            .warp, .warp_tile4 => 32,
        };
    }
    pub fn tile(v: Variant) u32 {
        return switch (v) {
            .scalar, .subwarp4, .subwarp8, .warp => 1,
            .tile4, .subwarp4_tile4, .subwarp8_tile4, .warp_tile4 => 4,
            .scalar_tile8, .subwarp4_tile8, .subwarp8_tile8 => 8,
            .subwarp4_tile9, .subwarp8_tile9 => 9,
        };
    }
    pub fn specializedTail(v: Variant) bool {
        return v.tile() >= 8 or v == .subwarp4_tile4;
    }
    pub fn name(comptime v: Variant, comptime T: type) [:0]const u8 {
        return "zynum_gpu_csr_" ++ @tagName(v) ++ "_" ++ @typeName(T);
    }
};

pub fn isIrregular(rows: u32, nonzeros: u32, longest: u32) bool {
    return @as(u64, longest) * rows > @as(u64, nonzeros) * 3;
}

/// Deterministic heuristics. No per-call probing, sorting or allocations.
pub fn select(comptime T: type, average: u32, irregular: bool, rhs: u32) Variant {
    if (rhs == 1) {
        if (irregular) {
            if (average <= 3) return .subwarp4;
            return if (average <= 24) .subwarp8 else .warp;
        }
        if (average <= 7) return .scalar;
        if (T == f32 and average <= 21) return .subwarp4;
        return if (average <= 96) .subwarp8 else .warp;
    }
    if (rhs <= 4) {
        if (irregular) {
            if (average <= 3 and T == f32) return .subwarp4_tile4;
            if (average <= 24) return .subwarp8_tile4;
            return if (T == f64 or average > 96) .warp else .warp_tile4;
        }
        if (average <= 7) return .tile4;
        if (average <= 24) return .subwarp4_tile4;
        return if (average <= 96 or T == f32) .subwarp8_tile4 else .warp_tile4;
    }
    if (!irregular and average <= 7) return .scalar_tile8;
    if (irregular and average > 24) return if (T == f64 and rhs <= 9) .warp else .warp_tile4;
    const narrow = if (irregular) average <= 3 else average <= 32;
    const eight = rhs % 8 == 0;
    if (narrow) return if (eight) .subwarp4_tile8 else .subwarp4_tile9;
    return if (eight) .subwarp8_tile8 else .subwarp8_tile9;
}

pub const PanelOperation = enum(u32) {
    product = 1,
    scaled = 2,
    add = 3,
    chebyshev = 4,

    pub fn buffers(self: PanelOperation) usize {
        return switch (self) {
            .product => 5,
            .scaled, .add => 6,
            .chebyshev => 7,
        };
    }
};

/// A shared index stream is legal only for adjacent rows with identical
/// indices in the same order. Weights stay in uncompressed CSR row order.
pub const PanelKernel = enum {
    product,
    scaled,
    add,
    chebyshev,
    product8,
    scaled8,
    add_block8,
    chebyshev_block8,
    product8_cta32_w8,
    product8_cta32_w16,
    scaled8_cta32_w8,
    scaled8_cta32_w16,

    pub fn smallCooperativeWidth(self: PanelKernel) ?u32 {
        return switch (self) {
            .product8_cta32_w8, .scaled8_cta32_w8 => 8,
            .product8_cta32_w16, .scaled8_cta32_w16 => 16,
            else => null,
        };
    }

    pub fn group(self: PanelKernel) u32 {
        return switch (self) {
            .product8, .scaled8 => 8,
            .product8_cta32_w8, .product8_cta32_w16, .scaled8_cta32_w8, .scaled8_cta32_w16 => 8,
            else => 1,
        };
    }

    pub fn operation(self: PanelKernel) PanelOperation {
        return switch (self) {
            .product, .product8 => .product,
            .product8_cta32_w8, .product8_cta32_w16 => .product,
            .scaled, .scaled8 => .scaled,
            .scaled8_cta32_w8, .scaled8_cta32_w16 => .scaled,
            .add, .add_block8 => .add,
            .chebyshev, .chebyshev_block8 => .chebyshev,
        };
    }

    /// A column block compresses indices only. The payload still contains
    /// one coefficient for each scalar column in the block.
    pub fn blockColumns(self: PanelKernel) u32 {
        return switch (self) {
            .add_block8, .chebyshev_block8 => 8,
            else => 1,
        };
    }

    pub fn alignment(self: PanelKernel, slot: usize) u32 {
        if (slot < 2) return 4;
        return if (self.blockColumns() == 8) 16 else 8;
    }

    fn usesRowGrid(self: PanelKernel, width: u32) bool {
        return self.group() == 8 and (width == 1 or width == 2 or width == 4);
    }

    fn usesCooperativeGrid(self: PanelKernel, width: u32) bool {
        return self.group() == 8 and width == 32;
    }

    fn blockCount(rows: u32, width: u32) u32 {
        const work = @as(u64, rows) * width;
        // Valid extents are nonzero, rows fit u32 and width <= 32.
        return @intCast(1 + (work - 1) / threads);
    }

    /// Narrow shared-index products provision a lane per output row/RHS.
    /// Block CSR uses one thread per pair of RHS when possible.
    /// Other panels retain a lane per group/RHS.
    pub fn blocks(self: PanelKernel, rows: u32, width: u32) ?u32 {
        if (rows == 0 or width == 0 or width > 32 or rows % self.group() != 0) return null;
        if (self.smallCooperativeWidth()) |w| {
            if (width != w) return null;
            return blockCount(rows, width);
        }
        if (self.blockColumns() == 8) {
            if (!std.math.isPowerOfTwo(width)) return null;
            return blockCount(rows, @max(1, width / 2));
        }
        return blockCount(if (self.usesRowGrid(width)) rows else rows / self.group(), width);
    }

    /// Accept the original exact group grid, the narrow row grid,
    /// and the cooperative W32 grid. No arbitrary padding is valid.
    fn validGrid(self: PanelKernel, rows: u32, width: u32, grid: [3]u32) bool {
        const preferred = self.blocks(rows, width) orelse return false;
        if (grid[1] != 1 or grid[2] != 1) return false;
        return grid[0] == preferred or
            (self.usesRowGrid(width) and grid[0] == blockCount(rows / self.group(), width)) or
            (self.usesCooperativeGrid(width) and grid[0] == rows / self.group());
    }

    pub fn name(self: PanelKernel) [:0]const u8 {
        return switch (self) {
            inline else => |k| "zynum_csr_panel_f64_" ++ @tagName(k),
        };
    }
};

pub const PanelShape = struct {
    rows: u32,
    columns: u32,
    entries: u32,
    width: u32,
    group_rows: u32,
    operation: PanelOperation,
    block_columns: u32 = 1,

    pub fn kernel(self: PanelShape) error{ InvalidShape, Unsupported }!PanelKernel {
        if (self.rows == 0 or self.columns == 0 or self.entries == 0 or self.width == 0)
            return error.InvalidShape;
        if (self.width > 32) return error.Unsupported;
        inline for (@import("std").enums.values(PanelKernel)) |k| {
            if (self.group_rows == k.group() and self.operation == k.operation() and self.block_columns == k.blockColumns()) {
                if (self.rows % k.group() != 0) return error.InvalidShape;
                if (k.blocks(self.rows, self.width) == null) return error.Unsupported;
                return self.selectSmallCooperative(k);
            }
        }
        return error.Unsupported;
    }

    // One complete 32-term tile amortizes cooperation even for small
    // shared-index projections. Preserve the previous path below the
    // measured average support crossover.
    fn selectSmallCooperative(self: PanelShape, k: PanelKernel) PanelKernel {
        const minimum_terms = 32;
        if (k != .product8 and k != .scaled8) return k;
        const groups = self.rows / k.group();
        if (self.entries / groups < minimum_terms) return k;
        return switch (self.width) {
            8 => if (k == .product8) .product8_cta32_w8 else .scaled8_cta32_w8,
            16 => if (k == .product8) .product8_cta32_w16 else .scaled8_cta32_w16,
            else => k,
        };
    }

    // Sharing dense-panel reads and coefficients amortizes the CTA barriers
    // over long rows. Measurements favor the cooperative schedule from
    // an average of at least 16 terms per group.
    fn preferCooperativeGrid(self: PanelShape, k: PanelKernel) bool {
        const groups = self.rows / k.group();
        return k.usesCooperativeGrid(self.width) and self.entries / groups >= 16;
    }

    /// Validate the host snapshot once, outside the recurrence. Empty
    /// rows are valid. Do not reorder entries or merge duplicate columns.
    pub fn plan(self: PanelShape, offsets: []const u32, columns: []const u32) error{ InvalidShape, InvalidCsr, Unsupported }!PanelLaunch {
        const k = try self.kernel();
        const groups = self.rows / k.group();
        if (offsets.len != @as(u64, groups) + 1 or columns.len != self.entries or
            offsets[0] != 0 or offsets[groups] != self.entries) return error.InvalidCsr;
        if (!nondecreasingOffsets(offsets)) return error.InvalidCsr;
        // Divide the bound so even UINT32_MAX as a block ID cannot wrap.
        const complete_columns = self.columns / k.blockColumns();
        try validateColumns(columns, complete_columns);
        const elements = @as(u64, self.rows) * self.width;
        const blocks = if (self.preferCooperativeGrid(k)) groups else k.blocks(self.rows, self.width) orelse return error.InvalidShape;
        // Each dimension is bounded by u32. Width <= 32 and group <= 8
        // keep all byte counts within u64 and the grid below INT32_MAX.
        return .{
            .kernel = k,
            .blocks = blocks,
            .bytes = .{
                (@as(u64, groups) + 1) * 4,
                @as(u64, self.entries) * 4,
                @as(u64, self.entries) * k.group() * k.blockColumns() * 8,
                @as(u64, self.columns) * self.width * 8,
                elements * 8,
                switch (self.operation) {
                    .product => 0,
                    .scaled => @as(u64, self.rows) * 8,
                    .add, .chebyshev => elements * 8,
                },
                if (self.operation == .chebyshev) elements * 8 else 0,
            },
        };
    }
};

// Bounded native vectors amortize the rejection branch and the reduction.
// Slices carry only their natural u32 alignment, and every vector load
// below is contained in the original slice.
const validation_lanes = @min(16, std.simd.suggestVectorLength(u32) orelse 1);
const ValidationVector = @Vector(validation_lanes, u32);

fn nondecreasingOffsets(offsets: []const u32) bool {
    const count = offsets.len - 1;
    const block = validation_lanes * 4;
    var i: usize = 0;
    if (validation_lanes > 1) {
        while (count - i >= block) : (i += block) {
            var invalid: @Vector(validation_lanes, bool) = @splat(false);
            inline for (0..4) |part| {
                const j = i + part * validation_lanes;
                const start: ValidationVector = offsets[j..][0..validation_lanes].*;
                const end: ValidationVector = offsets[j + 1 ..][0..validation_lanes].*;
                invalid |= end < start;
            }
            if (@reduce(.Or, invalid)) return false;
        }
    }
    for (offsets[i + 1 ..], offsets[i..count]) |end, start| {
        if (end < start) return false;
    }
    return true;
}

fn validateColumns(columns: []const u32, complete_columns: u32) error{InvalidCsr}!void {
    const block = validation_lanes * 4;
    var i: usize = 0;
    if (validation_lanes > 1) {
        const bound: ValidationVector = @splat(complete_columns);
        while (columns.len - i >= block) : (i += block) {
            var invalid: @Vector(validation_lanes, bool) = @splat(false);
            inline for (0..4) |part| {
                const v: ValidationVector = columns[i + part * validation_lanes ..][0..validation_lanes].*;
                invalid |= v >= bound;
            }
            if (@reduce(.Or, invalid)) return error.InvalidCsr;
        }
    }
    for (columns[i..]) |column| {
        if (column >= complete_columns) return error.InvalidCsr;
    }
}

pub const PanelLaunch = struct {
    kernel: PanelKernel,
    blocks: u32,
    bytes: [7]u64,
};

/// Raw device addresses carry no allocation or CSR metadata. The caller must
/// supply a validated immutable CSR stream and its backing allocation extents
/// (including columns, entries, and any disjoint ranges we cannot infer).
/// Reject invalid geometry, known spans, alignment and detectable Y aliases
/// without ever inspecting device addresses on the host.
pub fn validPanelLaunch(comptime kind: PanelKernel, grid: [3]u32, args: anytype) bool {
    const n = comptime kind.operation().buffers();
    const rows: u32 = args[n];
    const width: u32 = args[n + 1];
    if (!kind.validGrid(rows, width, grid)) return false;

    const panel_bytes = @as(u64, rows) * width * @sizeOf(f64);
    const offset_bytes = (@as(u64, rows / kind.group()) + 1) * @sizeOf(u32);
    const out: u64 = args[4];
    if (!validSpan(out, panel_bytes, kind.alignment(4))) return false;
    inline for (0..n) |i| {
        if (i != 4) {
            // Indices, values and X have only lower-bound spans here: their
            // complete extents depend on caller-owned, device-resident data.
            const alignment = kind.alignment(i);
            const bytes: u64 = switch (i) {
                0 => offset_bytes,
                1 => @sizeOf(u32),
                2 => kind.blockColumns() * @sizeOf(f64),
                3 => @as(u64, kind.blockColumns()) * width * @sizeOf(f64),
                5 => if (kind.operation() == .scaled) @as(u64, rows) * @sizeOf(f64) else panel_bytes,
                6 => panel_bytes,
                else => unreachable,
            };
            const base: u64 = args[i];
            if (!validSpan(base, bytes, alignment)) return false;
            if (if (base <= out) out - base < bytes else base - out < panel_bytes) return false;
        }
    }
    return true;
}

fn validSpan(base: u64, bytes: u64, alignment: u64) bool {
    return base != 0 and base % alignment == 0 and base <= std.math.maxInt(u64) - bytes;
}

test "long shared-index W32 products select the cooperative grid" {
    const t = std.testing;
    var shape: PanelShape = .{
        .rows = 16,
        .columns = 1,
        .entries = 32,
        .width = 32,
        .group_rows = 8,
        .operation = .product,
    };
    const columns: [32]u32 = @splat(0);
    for ([_]PanelOperation{ .product, .scaled }) |op| {
        shape.operation = op;
        // One empty group, one long group: validation retains all terms.
        try t.expectEqual(@as(u32, 2), (try shape.plan(&.{ 0, 0, 32 }, &columns)).blocks);
        try t.expectEqual(@as(?u32, 1), (try shape.kernel()).blocks(shape.rows, shape.width));
        shape.entries = 31;
        try t.expectEqual(@as(u32, 1), (try shape.plan(&.{ 0, 15, 31 }, columns[0..31])).blocks);
        shape.entries = 32;
        shape.width = 31;
        try t.expectEqual(@as(u32, 1), (try shape.plan(&.{ 0, 15, 32 }, &columns)).blocks);
        shape.width = 32;
        shape.rows = 8;
        try t.expect(shape.preferCooperativeGrid(try shape.kernel()));
        try t.expectEqual(@as(u32, 1), (try shape.plan(&.{ 0, 32 }, &columns)).blocks);
        shape.rows = 16;
    }
    shape.rows = std.math.maxInt(u32) - 7;
    shape.entries = std.math.maxInt(u32);
    try t.expect(!shape.preferCooperativeGrid(try shape.kernel()));
    try checkLargeCooperativeSelection();
    try checkLargeCooperativePlan();
    try checkCooperativeTileMapping();
}

fn checkLargeCooperativeSelection() !void {
    const t = std.testing;
    var shape: PanelShape = .{
        .rows = 8,
        .columns = 1,
        .entries = 32,
        .width = 8,
        .group_rows = 8,
        .operation = .product,
    };
    for ([_]PanelOperation{ .product, .scaled }) |op| {
        shape.operation = op;
        for ([_]u32{ 1, 7, 33, 8000 }) |groups| {
            shape.rows = 8 * groups;
            shape.entries = 32 * groups;
            for ([_]u32{ 8, 16 }) |width| {
                shape.width = width;
                const specialized = try shape.kernel();
                try t.expectEqual(@as(?u32, width), specialized.smallCooperativeWidth());
                try t.expectEqual(op, specialized.operation());
                try t.expectEqual(@as(?u32, (shape.rows * width + threads - 1) / threads), specialized.blocks(shape.rows, width));
                try t.expectEqual(@as(?u32, null), specialized.blocks(shape.rows, 32));
                shape.entries -= 1;
                try t.expectEqual(@as(?u32, null), (try shape.kernel()).smallCooperativeWidth());
                shape.entries += 1;
            }
        }
        shape.width = 32;
        try t.expectEqual(@as(?u32, null), (try shape.kernel()).smallCooperativeWidth());
        try t.expect(shape.preferCooperativeGrid(try shape.kernel()));
        shape.width = 7;
        try t.expectEqual(@as(?u32, null), (try shape.kernel()).smallCooperativeWidth());
    }
    shape.group_rows = 1;
    shape.operation = .product;
    try t.expectEqual(PanelKernel.product, try shape.kernel());
}

fn checkLargeCooperativePlan() !void {
    const t = std.testing;
    const groups = 33;
    const count = groups * 32;
    var offsets: [groups + 1]u32 = undefined;
    for (&offsets, 0..) |*v, i| v.* = @intCast(i * 32);
    const columns = try t.allocator.alloc(u32, count);
    defer t.allocator.free(columns);
    @memset(columns, 0);
    var shape: PanelShape = .{ .rows = groups * 8, .columns = 1, .entries = count, .width = 8, .group_rows = 8, .operation = .scaled };
    const launch = try shape.plan(&offsets, columns);
    try t.expectEqual(PanelKernel.scaled8_cta32_w8, launch.kernel);
    try t.expectEqual(@as(u32, (groups + 1) / 2), launch.blocks);
    try t.expectEqual(@as(u64, count * 8 * 8), launch.bytes[2]);
    shape.width = 16;
    const wide = try shape.plan(&offsets, columns);
    try t.expectEqual(PanelKernel.scaled8_cta32_w16, wide.kernel);
    try t.expectEqual(@as(u32, groups), wide.blocks);
    columns[count - 1] = 1;
    try t.expectError(error.InvalidCsr, shape.plan(&offsets, columns));
}

fn checkCooperativeTileMapping() !void {
    const t = std.testing;
    for ([_]usize{ 8, 16 }) |width| {
        const lanes = 8 * width;
        const units = threads / lanes;
        const groups = 17;
        var outputs: [groups * 8 * 16]u8 = @splat(0);
        const blocks = (groups + units - 1) / units;
        for (0..blocks * threads) |thread| {
            const group = (thread / threads) * units + (thread % threads) / lanes;
            if (group >= groups) continue;
            outputs[group * lanes + thread % lanes] += 1;
        }
        for (outputs[0 .. groups * lanes]) |count| try t.expectEqual(@as(u8, 1), count);
        for (0..33) |remaining| {
            var input: [32][16]u8 = @splat(@splat(0));
            var weight: [8][33]u8 = @splat(@splat(0));
            for (0..lanes) |lane| {
                for (0..(32 * width / lanes)) |d| {
                    const i = lane + d * lanes;
                    if (i / width < remaining) input[i / width][i % width] += 1;
                }
                for (0..(32 * 8 / lanes)) |d| {
                    const i = lane + d * lanes;
                    if (i % 32 < remaining) weight[i / 32][i % 32] += 1;
                }
            }
            for (0..32) |term| {
                const expected: u8 = @intFromBool(term < remaining);
                for (input[term][0..width]) |count| try t.expectEqual(expected, count);
                for (0..8) |row| try t.expectEqual(expected, weight[row][term]);
            }
            for (0..8) |row| try t.expectEqual(@as(u8, 0), weight[row][32]);
        }
    }
    for (0..67) |a| for (0..67) |b| {
        const limit = @max(a, b);
        var consumed: [2]usize = .{ 0, 0 };
        var k: usize = 0;
        while (k < limit) {
            for ([_]usize{ a, b }, 0..) |count, group| {
                const remaining = if (k < count) @min(32, count - k) else 0;
                for (0..remaining) |term| {
                    try t.expectEqual(consumed[group], k + term);
                    consumed[group] += 1;
                }
            }
            k += @min(32, limit - k);
        }
        try t.expectEqual([2]usize{ a, b }, consumed);
    };
    // Loop increments remain bounded even when the final valid entry lies
    // immediately before the greatest representable CSR offset.
    const first: u32 = 17;
    const count: u32 = std.math.maxInt(u32) - first;
    var k = count & ~@as(u32, 31);
    while (k < count) {
        const remaining = @min(32, count - k);
        for (0..remaining) |term| {
            try t.expect(first + k + @as(u32, @intCast(term)) < std.math.maxInt(u32));
        }
        k += remaining;
    }
    try t.expectEqual(count, k);
}
