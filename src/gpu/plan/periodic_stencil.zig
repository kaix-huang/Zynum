// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Launch and storage contract for the real periodic stencil. The kernel
//! derives offsets from the regular grid, so no neighbor tables are uploaded.
const std = @import("std");
const scalar = @import("scalar.zig");
const csr = @import("csr.zig");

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
    if (!scalar.isPositiveFinite(s.divisor)) return error.InvalidCoefficient;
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

/// Adjacent double pairs share one 16-byte load. Quad kernels assign
/// one pair in each half of the panel to the same thread. The original
/// two-value symbol keeps its exact launch geometry for raw clients.
/// Width four owns a complete row in one thread.
pub const block8_name = "zynum_stencil_f64_chebyshev_block8";
pub const block8_threads = 128;
pub const block8_width = 32;

pub const Block8Kernel = enum {
    pair32,
    quad8,
    quad16,
    quad32,
    quad4,

    pub fn name(self: Block8Kernel) [:0]const u8 {
        return switch (self) {
            .pair32 => block8_name,
            .quad8 => block8_name ++ "_w8",
            .quad16 => block8_name ++ "_w16",
            .quad32 => block8_name ++ "_w32",
            .quad4 => block8_name ++ "_w4",
        };
    }

    pub fn width(self: Block8Kernel) u32 {
        return switch (self) {
            .quad4 => 4,
            .quad8 => 8,
            .quad16 => 16,
            .pair32, .quad32 => block8_width,
        };
    }

    pub fn lanes(self: Block8Kernel) u32 {
        return if (self == .pair32) 2 else 4;
    }
};

pub const block8_alignments: [10]u32 = .{ 16, 16, 8, 8, 8, 4, 4, 16, 16, 16 };

pub const Block8Spec = struct {
    shape: [3]u32,
    width: u32,
    order: u32,
    columns: u32,
    entries: u32,
    divisor: f64,
};

pub const Block8Launch = struct {
    kernel: Block8Kernel,
    grid: [3]u32,
    bytes: [10]u64,
};

const Block8Error = Error || error{ Unsupported, InvalidCsr };

fn block8Layout(s: Block8Spec, kernel: Block8Kernel) Block8Error!Block8Launch {
    if (s.width != kernel.width() or s.order != fast_order) return error.Unsupported;
    if (s.columns < 8 or s.entries == 0) return error.InvalidShape;
    const base = try plan(.{
        .shape = s.shape,
        .width = s.width,
        .order = s.order,
        .divisor = s.divisor,
        .arithmetic = .fused,
    });
    if (base.kernel != .fused6) return error.Unsupported;
    const panel_bytes: u64 = @as(u64, base.elements[0]) * @sizeOf(f64);
    const rows: u64 = base.elements[2];
    return .{
        .kernel = kernel,
        .grid = .{ 1 + (s.shape[0] * s.width - 1) / (block8_threads * kernel.lanes()), s.shape[1], s.shape[2] },
        .bytes = .{
            panel_bytes,    panel_bytes,             rows * 8,                    3 * (fast_order + 1) * 8,          rows * 8,
            (rows + 1) * 4, @as(u64, s.entries) * 4, @as(u64, s.entries) * 8 * 8, @as(u64, s.columns) * s.width * 8, panel_bytes,
        },
    };
}

pub fn planBlock8(s: Block8Spec, offsets: []const u32, indices: []const u32) Block8Error!Block8Launch {
    const kernel: Block8Kernel = switch (s.width) {
        4 => .quad4,
        8 => .quad8,
        16 => .quad16,
        32 => .quad32,
        else => return error.Unsupported,
    };
    const layout = try block8Layout(s, kernel);
    const sparse = try (csr.PanelShape{
        .rows = @intCast(layout.bytes[2] / 8),
        .columns = s.columns,
        .entries = s.entries,
        .width = s.width,
        .group_rows = 1,
        .operation = .chebyshev,
        .block_columns = 8,
    }).plan(offsets, indices);
    std.debug.assert(sparse.kernel == .chebyshev_block8);
    return layout;
}

/// Validate the original, unsuffixed 32-column entry (two columns per
/// thread). Use validBlock8KernelLaunch for the kernel chosen by planBlock8.
pub fn validBlock8Launch(grid: [3]u32, args: anytype) bool {
    return validBlock8KernelLaunch(.pair32, grid, args);
}

/// Raw launch validation checks addresses and extents only. Upload the
/// exact offsets and indices accepted by planBlock8, and keep this CSR
/// snapshot immutable until all uses of the launch have completed.
pub fn validBlock8KernelLaunch(kernel: Block8Kernel, grid: [3]u32, args: anytype) bool {
    const p = block8Layout(.{
        .shape = .{ args[10], args[11], args[12] },
        .width = kernel.width(),
        .order = fast_order,
        .columns = args[13],
        .entries = args[14],
        .divisor = args[15],
    }, kernel) catch return false;
    if (!std.mem.eql(u32, &grid, &p.grid)) return false;
    const output: u64 = args[1];
    inline for (0..10) |i| {
        const base: u64 = args[i];
        const bytes = p.bytes[i];
        if (base == 0 or base % block8_alignments[i] != 0 or base > std.math.maxInt(u64) - bytes) return false;
        if (i != 1 and (if (base <= output) output - base < bytes else base - output < p.bytes[1])) return false;
    }
    return true;
}
