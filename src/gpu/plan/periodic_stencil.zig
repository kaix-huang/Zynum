// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Launch and storage contract for the real periodic stencil. The kernel
//! derives offsets from the regular grid, so no neighbor tables are uploaded.
const std = @import("std");
const scalar = @import("scalar.zig");

pub const threads = 256;
pub const fast_order = 6;
pub const max_order = 9;
pub const max_blocks = std.math.maxInt(i32);
pub const Arithmetic = enum { separate, fused_neighbors, fused };

pub const Spec = struct {
    shape: [3]u32,
    width: u32,
    order: u32,
    divisor: f64,
    arithmetic: Arithmetic,
};

pub const Kernel = enum {
    separate,
    fused_neighbors,
    fused,
    separate6,
    fused_neighbors6,
    fused6,

    pub fn byLine(self: Kernel) bool {
        return switch (self) {
            .separate6, .fused_neighbors6, .fused6 => true,
            .separate, .fused_neighbors, .fused => false,
        };
    }

    pub fn name(self: Kernel) [:0]const u8 {
        return switch (self) {
            inline else => |k| "zynum_stencil_f64_" ++ @tagName(k),
        };
    }

    pub fn arithmetic(self: Kernel) Arithmetic {
        return switch (self) {
            .separate, .separate6 => .separate,
            .fused_neighbors, .fused_neighbors6 => .fused_neighbors,
            .fused, .fused6 => .fused,
        };
    }
};

pub const Launch = struct {
    kernel: Kernel,
    grid: [3]u32,
    // Kernel argument order: input, output, diagonal, coefficients, correction.
    elements: [5]usize,
};

const Error = error{ InvalidShape, InvalidCoefficient, SizeOverflow };
fn product(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.SizeOverflow;
}

pub fn plan(s: Spec) Error!Launch {
    const nx, const ny, const nz = s.shape;
    if (@min(nx, ny, nz, s.width, s.order) == 0 or s.order > max_order) return error.InvalidShape;
    const raw = scalar.bitsOf(s.divisor);
    if (raw == 0 or raw >= @as(u64, @bitCast(std.math.inf(f64)))) return error.InvalidCoefficient;
    const rows = try product(try product(nx, ny), nz);
    const values = try product(rows, s.width);
    _ = try product(values, @sizeOf(f64));

    // A 3-D launch avoids repeated quotient/remainder calculations on
    // short x lines. Only this specialization uses 32-bit device offsets.
    const fast = s.order == fast_order and
        @min(nx, ny, nz) >= fast_order and values <= std.math.maxInt(u32) and
        @max(ny, nz) <= std.math.maxInt(u16);
    const kernel: Kernel = switch (s.arithmetic) {
        .separate => if (fast) .separate6 else .separate,
        .fused_neighbors => if (fast) .fused_neighbors6 else .fused_neighbors,
        .fused => if (fast) .fused6 else .fused,
    };
    const blocks = 1 + (values - 1) / threads;
    return .{
        .kernel = kernel,
        .grid = if (fast)
            .{ 1 + (nx * s.width - 1) / threads, ny, nz }
        else
            .{ @intCast(@min(blocks, max_blocks)), 1, 1 },
        .elements = .{ values, values, rows, 3 * (s.order + 1), rows },
    };
}

/// Raw launches have no allocation records. Check all address arithmetic
/// and the disjoint destination before passing the tuple to the driver.
pub fn validLaunch(comptime kernel: Kernel, grid: [3]u32, args: anytype) bool {
    const spec: Spec = .{
        .shape = .{ args[5], args[6], args[7] },
        .width = args[8],
        .order = args[9],
        .divisor = args[10],
        .arithmetic = kernel.arithmetic(),
    };
    const p = plan(spec) catch return false;
    if (p.kernel != kernel or !std.mem.eql(u32, &grid, &p.grid)) return false;
    const output = args[1];
    const out_bytes = p.elements[1] * @sizeOf(f64);
    inline for (0..p.elements.len) |i| {
        const base = args[i];
        const bytes = p.elements[i] * @sizeOf(f64);
        if (base == 0 or base % @alignOf(f64) != 0 or base > std.math.maxInt(u64) - bytes) return false;
        if (i != 1 and (if (base <= output) output - base < bytes else base - output < out_bytes)) return false;
    }
    return true;
}
