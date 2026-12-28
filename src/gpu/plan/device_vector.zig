// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Packed FP64 vector updates with a device-resident scalar.
const std = @import("std");

pub const threads = 256;
pub const Operation = enum(u32) {
    subtract_scaled = 1,
    divide = 2,

    pub fn name(self: Operation) [:0]const u8 {
        return switch (self) {
            .subtract_scaled => "zynum_device_vector_subtract_scaled_f64",
            .divide => "zynum_device_vector_divide_f64",
        };
    }

    pub fn buffers(self: Operation) u32 {
        return switch (self) {
            .subtract_scaled => 3,
            .divide => 2,
        };
    }

    pub fn parameters(self: Operation) []const type {
        return switch (self) {
            .subtract_scaled => &.{ u64, u64, u64, u64 },
            .divide => &.{ u64, u64, u64 },
        };
    }
};

pub const Plan = struct {
    blocks: u32,
    bytes: u64,
};

pub fn plan(count: u64) error{ InvalidShape, Overflow }!Plan {
    if (count == 0) return error.InvalidShape;
    const bytes = std.math.mul(u64, count, @sizeOf(f64)) catch return error.Overflow;
    const blocks = (count - 1) / threads + 1;
    // CUDA's maximum one-dimensional grid is INT_MAX.
    if (blocks > std.math.maxInt(i32)) return error.Overflow;
    return .{ .blocks = @intCast(blocks), .bytes = bytes };
}

fn span(base: u64, bytes: u64) bool {
    return base != 0 and base % @alignOf(f64) == 0 and base <= std.math.maxInt(u64) - bytes;
}

fn disjoint(a: u64, a_bytes: u64, b: u64, b_bytes: u64) bool {
    return if (a <= b) b - a >= a_bytes else a - b >= b_bytes;
}

pub fn validLaunch(comptime operation: Operation, grid: [3]u32, args: anytype) bool {
    const scalar_arg = comptime operation.buffers() - 1;
    const p = plan(args[scalar_arg + 1]) catch return false;
    if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
    const y = args[0];
    const scalar = args[scalar_arg];
    if (!span(y, p.bytes) or !span(scalar, @sizeOf(f64)) or
        !disjoint(y, p.bytes, scalar, @sizeOf(f64))) return false;
    if (comptime operation == .subtract_scaled) {
        const x = args[1];
        // The packed API admits distinct physical slots for every operand.
        if (!span(x, p.bytes) or !disjoint(y, p.bytes, x, p.bytes) or
            !disjoint(x, p.bytes, scalar, @sizeOf(f64))) return false;
    }
    return true;
}
