// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Packed row-major FP64 panel transformations with explicit column weights.
const std = @import("std");
const scalar = @import("scalar.zig");

pub const threads = 256;
pub const max_width = 32;

pub const Operation = enum {
    scale,
    axpy,
    swap_axpy,

    pub fn name(self: Operation) [:0]const u8 {
        return switch (self) {
            inline else => |operation| "zynum_panel_f64_" ++ @tagName(operation),
        };
    }

    pub fn supportsFused(self: Operation) bool {
        return self == .scale or self == .axpy;
    }

    pub fn fusedName(self: Operation) [:0]const u8 {
        return switch (self) {
            inline else => |operation| "zynum_panel_f64_" ++ @tagName(operation) ++ "_fused",
        };
    }
};

pub const Plan = struct {
    blocks: u32,
    bytes: u64,
};

pub fn plan(rows: u32, width: u32, even: f64, odd: f64) error{ InvalidShape, Unsupported, SizeOverflow }!Plan {
    if (rows == 0 or width == 0 or !std.math.isFinite(even) or !std.math.isFinite(odd))
        return error.InvalidShape;
    if (width > max_width) return error.Unsupported;
    const elements = std.math.mul(u64, rows, width) catch return error.SizeOverflow;
    const bytes = std.math.mul(u64, elements, @sizeOf(f64)) catch return error.SizeOverflow;
    return .{
        // The maximum panel has fewer than 2^37 elements, so the grid fits
        // the CUDA x-dimension limit after dividing by the block size.
        .blocks = @intCast(1 + (elements - 1) / threads),
        .bytes = bytes,
    };
}

pub inline fn columnWeight(index: u64, width: u32, even: f64, odd: f64) f64 {
    // Alternation in the linear panel already matches each row for even
    // widths. Odd widths need the actual column index to reset parity.
    const parity = if (width % 2 == 0) index % 2 else (index % width) % 2;
    return if (parity == 0) even else odd;
}

pub inline fn update(comptime operation: Operation, x: f64, y: f64, weight: f64) f64 {
    @setFloatMode(.strict);
    const product = weight * x;
    return switch (operation) {
        .scale => product,
        .axpy, .swap_axpy => y + product,
    };
}

pub inline fn fusedUpdate(comptime operation: Operation, x: f64, y: f64, weight: f64) f64 {
    @setFloatMode(.strict);
    return switch (operation) {
        .scale => @mulAdd(f64, weight, x, 0.0),
        .axpy => @mulAdd(f64, weight, x, y),
        .swap_axpy => unreachable,
    };
}

/// Standalone CUDA launches have no allocation metadata. Validate
/// exact geometry, scalar policy, address arithmetic and disjoint byte spans.
pub fn validLaunch(comptime operation: Operation, grid: [3]u32, args: anytype) bool {
    if (operation == .swap_axpy and args[3] % 2 != 0) return false;
    const p = plan(args[2], args[3], args[4], args[5]) catch return false;
    if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
    const x = args[0];
    const y = args[1];
    for ([_]u64{ x, y }) |base| {
        if (base == 0 or base % @alignOf(f64) != 0 or base > std.math.maxInt(u64) - p.bytes) return false;
    }
    return (if (x < y) y - x else x - y) >= p.bytes;
}

pub const rademacher_name = "zynum_rademacher_f64";

pub fn rademacherPlan(rows: u32, width: u32, first_index: u64, magnitude: f64) error{ InvalidShape, Unsupported, SizeOverflow }!Plan {
    if (!scalar.isPositiveFinite(magnitude)) return error.InvalidShape;
    const p = try plan(rows, width, magnitude, magnitude);
    if (first_index > std.math.maxInt(u64) - @as(u64, rows - 1)) return error.SizeOverflow;
    return p;
}

inline fn splitMix64(value: u64) u64 {
    var z = value +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Divide a valid packed linear index by the validated panel width. The
/// power-of-two path covers the usual full random panels without division.
pub inline fn rademacherRow(at: u64, width: u32) u64 {
    if (width & (width - 1) == 0) return at >> @as(u6, @intCast(@ctz(width)));
    return if (at <= std.math.maxInt(u32)) @as(u32, @intCast(at)) / width else at / width;
}

pub inline fn rademacherBits(prefix: u64, index: u64, rounds: [4]u64, magnitude_bits: u64) u64 {
    var x = splitMix64(prefix ^ index);
    inline for (rounds) |round| x = splitMix64(x ^ round);
    return magnitude_bits ^ ((1 - (x & 1)) << 63);
}

pub fn validRademacherLaunch(grid: [3]u32, args: anytype) bool {
    const p = rademacherPlan(args[2], args[3], args[4], @bitCast(args[9])) catch return false;
    if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
    const output = args[0];
    const prefix = args[1];
    const prefix_bytes = @as(u64, args[3]) * @sizeOf(u64);
    if (output == 0 or output % 8 != 0 or output > std.math.maxInt(u64) - p.bytes) return false;
    if (prefix == 0 or prefix % 8 != 0 or prefix > std.math.maxInt(u64) - prefix_bytes) return false;
    return if (output < prefix) prefix - output >= p.bytes else output - prefix >= prefix_bytes;
}

test "panel parity restarts at every row for all supported widths" {
    for (1..max_width + 1) |width| {
        for (0..7) |row| {
            for (0..width) |column| {
                try std.testing.expectEqual(
                    if (column % 2 == 0) @as(f64, -2.0) else 3.0,
                    columnWeight(row * width + column, @intCast(width), -2.0, 3.0),
                );
            }
        }
    }
    // Exercise u64 addressing beyond the 32-bit panel-element boundary.
    const row: u64 = 0x1_0000_0001;
    try std.testing.expectEqual(@as(f64, -2.0), columnWeight(row * 3, 3, -2.0, 3.0));
    try std.testing.expectEqual(@as(f64, 3.0), columnWeight(row * 3 + 1, 3, -2.0, 3.0));
}

test "panel AXPY preserves separately rounded FP64 arithmetic" {
    const x = 1.0 + 0x1p-27;
    const w = 1.0 - 0x1p-27;
    try std.testing.expectEqual(@as(f64, 1.0), update(.scale, x, std.math.nan(f64), w));
    try std.testing.expectEqual(@as(f64, 0.0), update(.axpy, x, -1.0, w));
    try std.testing.expect(@mulAdd(f64, x, w, -1.0) != 0.0);
    try std.testing.expectEqual(@as(u64, @bitCast(@as(f64, -0.0))), @as(u64, @bitCast(update(.scale, 1.0, 0.0, -0.0))));
}

test "panel launch dimensions and byte ranges are checked" {
    const p = try plan(std.math.maxInt(u32), max_width, 1.0, -1.0);
    try std.testing.expectEqual(@as(u32, 536870912), p.blocks);
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u32)) * max_width * 8, p.bytes);
    try std.testing.expectError(error.InvalidShape, plan(0, 1, 1.0, 1.0));
    try std.testing.expectError(error.Unsupported, plan(1, max_width + 1, 1.0, 1.0));
    try std.testing.expectError(error.InvalidShape, plan(1, 1, std.math.inf(f64), 1.0));
    const args: struct { u64, u64, u32, u32, f64, f64 } = .{ 8, 8 + 257 * 3 * 8, 257, 3, 1.0, -0.0 };
    try std.testing.expect(validLaunch(.axpy, .{ 4, 1, 1 }, args));
    try std.testing.expect(!validLaunch(.axpy, .{ 3, 1, 1 }, args));
    var invalid = args;
    invalid[1] -= 8;
    try std.testing.expect(!validLaunch(.axpy, .{ 4, 1, 1 }, invalid));
    invalid = args;
    invalid[0] = std.math.maxInt(u64) - 7;
    try std.testing.expect(!validLaunch(.axpy, .{ 4, 1, 1 }, invalid));
}

test "paired imaginary update uses the partner component and rejects incomplete pairs" {
    const args = .{ @as(u64, 8), @as(u64, 128), @as(u32, 2), @as(u32, 6), @as(f64, -3), @as(f64, 3) };
    try std.testing.expect(validLaunch(.swap_axpy, .{ 1, 1, 1 }, args));
    const odd = .{ args[0], args[1], args[2], @as(u32, 5), args[4], args[5] };
    try std.testing.expect(!validLaunch(.swap_axpy, .{ 1, 1, 1 }, odd));
    try std.testing.expect(validLaunch(.axpy, .{ 1, 1, 1 }, odd));
    const input = [_]f64{ 7, -5, 4, 6 };
    for ([_]f64{ 16, 22, -17, 13 }, 0..) |expected, i| {
        const w = columnWeight(i, 4, -3, 3);
        try std.testing.expectEqual(expected, update(.swap_axpy, input[i ^ 1], 1, w));
    }
}

/// Mixes exactly four or eight full panels into one to four full outputs. The
/// compile-time variants let a device lane reuse each input load for every
/// output while retaining the specified accumulation order.
pub const MixOperation = enum { assign, add, square, add_normsq, assign4, add4 };
pub const mix_inputs = 8;
pub const mix_max_outputs = 4;

pub const MixVariant = enum {
    assign1,
    assign2,
    assign3,
    assign4,
    add1,
    add2,
    add3,
    add4,
    square,
    add_normsq,
    assign4x1,
    assign4x2,
    assign4x3,
    assign4x4,
    add4x1,
    add4x2,
    add4x3,
    add4x4,

    pub fn name(self: MixVariant) [:0]const u8 {
        return switch (self) {
            inline else => |variant| "zynum_mix_f64_" ++ @tagName(variant),
        };
    }

    pub fn supportsFused(self: MixVariant) bool {
        return self.mixInputs() != 0;
    }

    pub fn fusedName(self: MixVariant) [:0]const u8 {
        return switch (self) {
            inline else => |variant| "zynum_mix_f64_" ++ @tagName(variant) ++ "_fused",
        };
    }

    pub fn operation(self: MixVariant) MixOperation {
        return switch (self) {
            .assign1, .assign2, .assign3, .assign4 => .assign,
            .add1, .add2, .add3, .add4 => .add,
            .assign4x1, .assign4x2, .assign4x3, .assign4x4 => .assign4,
            .add4x1, .add4x2, .add4x3, .add4x4 => .add4,
            .square => .square,
            .add_normsq => .add_normsq,
        };
    }

    pub fn outputs(self: MixVariant) u32 {
        return switch (self) {
            .assign1, .add1, .assign4x1, .add4x1, .square, .add_normsq => 1,
            .assign2, .add2, .assign4x2, .add4x2 => 2,
            .assign3, .add3, .assign4x3, .add4x3 => 3,
            .assign4, .add4, .assign4x4, .add4x4 => 4,
        };
    }

    pub fn mixInputs(self: MixVariant) u32 {
        return switch (self.operation()) {
            .assign, .add => mix_inputs,
            .assign4, .add4 => 4,
            .square, .add_normsq => 0,
        };
    }

    pub fn coefficientBinding(self: MixVariant) ?u32 {
        const inputs = self.mixInputs();
        return if (inputs == 0) null else inputs;
    }

    pub fn overwrites(self: MixVariant) bool {
        return switch (self.operation()) {
            .assign, .assign4, .square => true,
            else => false,
        };
    }

    pub fn readBuffers(self: MixVariant) u32 {
        return switch (self.operation()) {
            .assign, .add, .assign4, .add4 => self.mixInputs() + 1,
            .square => 1,
            .add_normsq => 2,
        };
    }

    pub fn buffers(self: MixVariant) u32 {
        return self.readBuffers() + self.outputs();
    }

    pub fn parameters(comptime self: MixVariant) []const type {
        const count = comptime self.buffers();
        const weighted = comptime self.operation() == .add_normsq;
        const types = comptime blk: {
            var result: [count + 2 + @intFromBool(weighted)]type = undefined;
            for (0..count) |i| result[i] = u64;
            result[count] = u32;
            result[count + 1] = u32;
            if (weighted) result[count + 2] = f64;
            break :blk result;
        };
        return &types;
    }
};

pub fn mixVariant(operation: MixOperation, outputs: u32) ?MixVariant {
    for (std.enums.values(MixVariant)) |variant| {
        if (variant.operation() == operation and variant.outputs() == outputs) return variant;
    }
    return null;
}

pub fn mixPlan(variant: MixVariant, rows: u32, width: u32, weight: f64) error{ InvalidShape, Unsupported, SizeOverflow }!Plan {
    if (variant.operation() != .add_normsq and weight != 0.0) return error.InvalidShape;
    return plan(rows, width, weight, 0.0);
}

pub inline fn mixTerm(sum: f64, coefficient: f64, value: f64) f64 {
    @setFloatMode(.strict);
    const product = coefficient * value;
    return sum + product;
}

pub inline fn fusedMixTerm(sum: f64, coefficient: f64, value: f64) f64 {
    @setFloatMode(.strict);
    return @mulAdd(f64, coefficient, value, sum);
}

pub inline fn square(value: f64) f64 {
    @setFloatMode(.strict);
    return value * value;
}

pub inline fn addNormsq(x: f64, z: f64, prior: f64, weight: f64) f64 {
    @setFloatMode(.strict);
    const norm_sq = square(x) + square(z);
    const scaled = weight * norm_sq;
    return prior + scaled;
}

/// All buffers have full panel extents except the compact coefficient table.
/// Return the byte size of the effective span, including the table when used.
pub fn mixBufferBytes(variant: MixVariant, panel_bytes: u64, binding: u32) u64 {
    return if (variant.coefficientBinding() == binding)
        @as(u64, variant.outputs()) * variant.mixInputs() * @sizeOf(f64)
    else
        panel_bytes;
}

/// Raw launches supply effective device addresses, not allocation metadata.
/// Check every span, including the coefficient table, for overlap, overflow
/// and alignment before submission. The resource owner separately validates ownership.
pub fn validMixLaunch(comptime variant: MixVariant, grid: [3]u32, args: anytype) bool {
    const count = comptime variant.buffers();
    const weight = if (comptime variant.operation() == .add_normsq) args[count + 2] else 0.0;
    const p = mixPlan(variant, args[count], args[count + 1], weight) catch return false;
    if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
    var spans: [count]struct { begin: u64, end: u64 } = undefined;
    inline for (0..count) |i| {
        const begin = args[i];
        const bytes = mixBufferBytes(variant, p.bytes, i);
        if (begin == 0 or begin % @alignOf(f64) != 0 or begin > std.math.maxInt(u64) - bytes) return false;
        spans[i] = .{ .begin = begin, .end = begin + bytes };
        for (spans[0..i]) |previous| {
            if (begin < previous.end and previous.begin < spans[i].end) return false;
        }
    }
    return true;
}

test "mix variants have fixed binding counts and checked panel geometry" {
    for (std.enums.values(MixVariant)) |variant| {
        try std.testing.expectEqual(variant, mixVariant(variant.operation(), variant.outputs()).?);
        const p = try mixPlan(variant, 257, 3, if (variant.operation() == .add_normsq) -2.0 else 0.0);
        try std.testing.expectEqual(@as(u32, 4), p.blocks);
        try std.testing.expectEqual(@as(u64, 257 * 3 * 8), p.bytes);
    }
    try std.testing.expect(mixVariant(.assign, 0) == null);
    try std.testing.expect(mixVariant(.add, 5) == null);
    try std.testing.expect(mixVariant(.assign4, 0) == null);
    try std.testing.expect(mixVariant(.add4, 5) == null);
    try std.testing.expectEqual(@as(u32, 9), MixVariant.assign4x4.buffers());
    try std.testing.expectEqual(@as(u64, 128), mixBufferBytes(.assign4x4, 72, 4));
    try std.testing.expectEqual(@as(u64, 72), mixBufferBytes(.assign4x4, 72, 5));
    try std.testing.expect(mixVariant(.square, 2) == null);
    try std.testing.expect(mixVariant(.add_normsq, 2) == null);
    try std.testing.expectError(error.InvalidShape, mixPlan(.assign1, 1, 1, 0.25));
    try std.testing.expectError(error.InvalidShape, mixPlan(.assign4x1, 1, 1, 0.25));
    try std.testing.expectError(error.InvalidShape, mixPlan(.add4x4, 1, 1, std.math.nan(f64)));
    try std.testing.expectError(error.InvalidShape, mixPlan(.square, 1, 1, std.math.nan(f64)));
    try std.testing.expectError(error.InvalidShape, mixPlan(.add_normsq, 1, 1, std.math.inf(f64)));
    try std.testing.expectError(error.Unsupported, mixPlan(.add4, 1, 33, 0));
    const large = try mixPlan(.assign4, std.math.maxInt(u32), 32, 0.0);
    try std.testing.expectEqual(@as(u32, 536870912), large.blocks);
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u32)) * 32 * 8, large.bytes);
}

test "mix arithmetic retains the exact term order and separate FP64 rounding" {
    const x: f64 = 1.0 + 0x1p-27;
    const c: f64 = 1.0 - 0x1p-27;
    try std.testing.expectEqual(@as(f64, 0.0), mixTerm(-1.0, c, x));
    try std.testing.expect(@mulAdd(f64, c, x, -1.0) != 0.0);
    var sum: f64 = 0.0;
    for ([_]f64{ 0x1p53, 1.0, -0x1p53, 3.0, -2.0, 0.0, 0.0, 0.0 }) |term| sum = mixTerm(sum, 1.0, term);
    try std.testing.expectEqual(@as(f64, 1.0), sum);
    // A coefficient equal to zero still participates, including IEEE NaN
    // propagation. No coefficient table inspection occurs on the host.
    try std.testing.expect(std.math.isNan(mixTerm(0.0, 0.0, std.math.inf(f64))));
    try std.testing.expectEqual(@as(f64, 25.0), square(-5.0));
    try std.testing.expectEqual(@as(f64, -23.0), addNormsq(3.0, -4.0, 2.0, -1.0));
    try std.testing.expectEqual(@as(f64, 0.0), addNormsq(x, 0.0, -square(x) * c, c));
}

test "raw mix launches reject overlap, bad addresses, weights and grids" {
    const args: struct { u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u32, u32 } = .{ @as(u64, 8), @as(u64, 80), @as(u64, 152), @as(u64, 224), @as(u64, 296), @as(u64, 368), @as(u64, 440), @as(u64, 512), @as(u64, 584), @as(u64, 712), @as(u64, 784), @as(u32, 3), @as(u32, 3) };
    try std.testing.expect(validMixLaunch(.assign2, .{ 1, 1, 1 }, args));
    try std.testing.expect(validMixLaunch(.add2, .{ 1, 1, 1 }, args));
    try std.testing.expect(!validMixLaunch(.assign2, .{ 2, 1, 1 }, args));
    var bad = args;
    bad[8] -= 8;
    try std.testing.expect(!validMixLaunch(.add2, .{ 1, 1, 1 }, bad));
    bad = args;
    bad[10] -= 8;
    try std.testing.expect(!validMixLaunch(.assign2, .{ 1, 1, 1 }, bad));
    bad = args;
    bad[8] = std.math.maxInt(u64) - 7;
    try std.testing.expect(!validMixLaunch(.assign2, .{ 1, 1, 1 }, bad));
    bad = args;
    bad[0] = 0;
    try std.testing.expect(!validMixLaunch(.assign2, .{ 1, 1, 1 }, bad));
    // Four inputs, a compact two-row coefficient table and two outputs.
    const four: struct { u64, u64, u64, u64, u64, u64, u64, u32, u32 } = .{
        @as(u64, 8),   @as(u64, 80),  @as(u64, 152), @as(u64, 224),
        @as(u64, 296), @as(u64, 360), @as(u64, 432), @as(u32, 3),
        @as(u32, 3),
    };
    try std.testing.expect(validMixLaunch(.assign4x2, .{ 1, 1, 1 }, four));
    try std.testing.expect(validMixLaunch(.add4x2, .{ 1, 1, 1 }, four));
    try std.testing.expect(!validMixLaunch(.assign4x2, .{ 2, 1, 1 }, four));
    var bad_four = four;
    bad_four[4] -= 8;
    try std.testing.expect(!validMixLaunch(.add4x2, .{ 1, 1, 1 }, bad_four));
    bad_four = four;
    bad_four[5] -= 8;
    try std.testing.expect(!validMixLaunch(.assign4x2, .{ 1, 1, 1 }, bad_four));
    bad_four = four;
    bad_four[6] = four[1];
    try std.testing.expect(!validMixLaunch(.assign4x2, .{ 1, 1, 1 }, bad_four));
    bad_four = four;
    bad_four[4] = std.math.maxInt(u64) - 7;
    try std.testing.expect(!validMixLaunch(.assign4x2, .{ 1, 1, 1 }, bad_four));
    bad_four = four;
    bad_four[3] += 1;
    try std.testing.expect(!validMixLaunch(.add4x2, .{ 1, 1, 1 }, bad_four));
    const norm: struct { u64, u64, u64, u32, u32, f64 } = .{ @as(u64, 8), @as(u64, 80), @as(u64, 152), @as(u32, 3), @as(u32, 3), @as(f64, -2.0) };
    try std.testing.expect(validMixLaunch(.add_normsq, .{ 1, 1, 1 }, norm));
    var bad_norm = norm;
    bad_norm[2] = 80;
    try std.testing.expect(!validMixLaunch(.add_normsq, .{ 1, 1, 1 }, bad_norm));
    bad_norm = norm;
    bad_norm[5] = std.math.nan(f64);
    try std.testing.expect(!validMixLaunch(.add_normsq, .{ 1, 1, 1 }, bad_norm));
    const squares = .{ @as(u64, 8), @as(u64, 80), @as(u32, 3), @as(u32, 3) };
    try std.testing.expect(validMixLaunch(.square, .{ 1, 1, 1 }, squares));
}

test "explicit FMA retains ordered terms and positive-zero assignment" {
    const x: f64 = 1.0 + 0x1p-27;
    const coefficient: f64 = 1.0 - 0x1p-27;
    try std.testing.expectEqual(@as(f64, 0), mixTerm(-1.0, coefficient, x));
    try std.testing.expectEqual(@as(f64, -0x1p-54), fusedMixTerm(-1.0, coefficient, x));
    try std.testing.expectEqual(@as(f64, -0x1p-54), fusedUpdate(.axpy, x, -1.0, coefficient));
    // SCALE must never read the previous destination, and the accumulator
    // is +0 even when the term is a negative zero.
    try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(fusedUpdate(.scale, 1.0, std.math.nan(f64), -0.0))));
    try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(fusedMixTerm(0.0, -0.0, 1.0))));
    try std.testing.expect(std.math.isNan(fusedMixTerm(0.0, 0.0, std.math.inf(f64))));
    var sum: f64 = 0;
    for ([_]f64{ 0x1p53, 1.0, -0x1p53, 3.0, -2.0, 0.0, 0.0, 0.0 }) |term| {
        sum = fusedMixTerm(sum, 1.0, term);
    }
    try std.testing.expectEqual(@as(f64, 1), sum);
}

test "Rademacher panel bit signs agree with independently generated answer masks" {
    const prefixes = [_]u64{ 0, 0x0123456789abcdef, std.math.maxInt(u64) };
    const rounds = [4]u64{ 0x1234567890abcdef, 9, 0x5555555555555555, 0xfedcba9876543210 };
    const first_indices = [_]u64{ 0, 0x100000000, std.math.maxInt(u64) - 3 };
    const sign_masks = [_][4]u3{ .{ 0, 5, 3, 7 }, .{ 0, 5, 7, 0 }, .{ 7, 6, 7, 0 } };
    for (first_indices, sign_masks) |first, masks| {
        for (masks, 0..) |mask, row| {
            for (prefixes, 0..) |prefix, col| {
                for ([_]u64{ 1, 0x3ff0000000000000, 0x7fefffffffffffff }) |bits| {
                    const expected = bits | (if (mask & (@as(u3, 1) << @as(u2, @intCast(col))) == 0) @as(u64, 1) << 63 else 0);
                    try std.testing.expectEqual(expected, rademacherBits(prefix, first + row, rounds, bits));
                }
            }
        }
    }
}

test "Rademacher launch handles every width and checks exact addresses" {
    const expect = std.testing.expect;
    const expectError = std.testing.expectError;
    for (1..max_width + 1) |w| {
        const width: u32 = @intCast(w);
        const end = @as(u64, std.math.maxInt(u32)) * width;
        for ([_]u64{ 0, width - 1, width, std.math.maxInt(u32) - 1, std.math.maxInt(u32), end - 1 }) |at| {
            if (at < end) try std.testing.expectEqual(at / width, rademacherRow(at, width));
        }
        if (end > @as(u64, std.math.maxInt(u32)) + 1) {
            const at = @as(u64, std.math.maxInt(u32)) + 1;
            try std.testing.expectEqual(at / width, rademacherRow(at, width));
        }
        const p = try rademacherPlan(257, width, 0xfffffffffffffeff, @bitCast(@as(u64, 1)));
        const grid: [3]u32 = .{ p.blocks, 1, 1 };
        const Args = struct { u64, u64, u32, u32, u64, u64, u64, u64, u64, u64 };
        const args: Args = .{ 8, 8 + p.bytes, 257, width, 0xfffffffffffffeff, 1, 2, 3, 4, 1 };
        try expect(validRademacherLaunch(grid, args));
        try expect(!validRademacherLaunch(.{ p.blocks + 1, 1, 1 }, args));
        var different = args;
        different[0] = args[1] + @as(u64, width) * 8;
        try expect(validRademacherLaunch(grid, different));
        different[0] -= 8;
        try expect(!validRademacherLaunch(grid, different));
        different = args;
        different[1] -= 8;
        try expect(!validRademacherLaunch(grid, different));
        different = args;
        different[4] += 1;
        try expect(!validRademacherLaunch(grid, different));
        different = args;
        different[1] = std.math.maxInt(u64) - 7;
        try expect(!validRademacherLaunch(grid, different));
    }
    const large = try rademacherPlan(std.math.maxInt(u32), max_width, 0xffffffff, 1.0);
    try std.testing.expectEqual(@as(u32, 536870912), large.blocks);
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u32)) * max_width * 8, large.bytes);
    try expectError(error.InvalidShape, rademacherPlan(0, 1, 0, 1));
    try expectError(error.InvalidShape, rademacherPlan(1, 0, 0, 1));
    try expectError(error.Unsupported, rademacherPlan(1, 33, 0, 1));
    for ([_]f64{ 0, -0.0, -1, std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64) }) |x|
        try expectError(error.InvalidShape, rademacherPlan(1, 1, 0, x));
    for ([_]u64{ 1, 0x000fffffffffffff, 0x0010000000000000, 0x7fefffffffffffff }) |bits| {
        _ = try rademacherPlan(1, 1, 0, @bitCast(bits));
        try expectError(error.InvalidShape, rademacherPlan(1, 1, 0, @bitCast(bits | (1 << 63))));
    }
    _ = try rademacherPlan(1, 1, std.math.maxInt(u64), 1);
    try expectError(error.SizeOverflow, rademacherPlan(2, 1, std.math.maxInt(u64), 1));
}

pub fn orderedName(comptime count: usize) [:0]const u8 {
    return switch (count) {
        2 => "zynum_panel_f64_ordered_axpy2",
        3 => "zynum_panel_f64_ordered_axpy3",
        else => unreachable,
    };
}

pub fn orderedParameters(comptime count: usize) []const type {
    return switch (count) {
        2 => &.{ u64, u64, u64, u32, u32, f64, f64, f64, f64 },
        3 => &.{ u64, u64, u64, u64, u32, u32, f64, f64, f64, f64, f64, f64 },
        else => unreachable,
    };
}

pub fn validOrderedLaunch(comptime count: usize, grid: [3]u32, args: anytype) bool {
    const p = plan(args[count + 1], args[count + 2], 0, 0) catch return false;
    if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
    inline for (0..count + 1) |i| {
        const base = args[i];
        if (base == 0 or base % @alignOf(f64) != 0 or base > std.math.maxInt(u64) - p.bytes) return false;
        inline for (0..i) |j| {
            const other = args[j];
            if ((if (base < other) other - base else base - other) < p.bytes) return false;
        }
    }
    inline for (0..2 * count) |i| {
        if (!std.math.isFinite(args[count + 3 + i])) return false;
    }
    return true;
}
