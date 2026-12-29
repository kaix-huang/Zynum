// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Reproducible weighted column products over row-major FP64 panels.
//! The stripe count is part of the caller's explicit numerical policy.
const std = @import("std");

pub const partial = "zynum_column_products_f64";
pub const contiguous = "zynum_column_products_contiguous_f64";
pub const hermitian = "zynum_column_products_hermitian_f64";
pub const finish = "zynum_column_products_reduce_f64";
pub const threads = 256;
pub const max_parts = 65536;

pub const Plan = struct {
    partial_blocks: u32,
    result_blocks: u32,
    panel_bytes: u64,
    scratch_bytes: u64,
    output_bytes: u64,
};

pub fn plan(rows: u32, width: u32, fields: u32, parts: u32, weight: f64) error{ InvalidShape, Unsupported }!Plan {
    if (rows == 0 or width == 0 or parts == 0 or parts > rows or !std.math.isFinite(weight))
        return error.InvalidShape;
    if (fields == 2 and width % 4 != 0) return error.InvalidShape;
    if (width > 32 or parts > max_parts or (fields != 1 and fields != 2 and fields != 3))
        return error.Unsupported;
    return .{
        .partial_blocks = (parts * width + threads - 1) / threads,
        .result_blocks = fields * width,
        .panel_bytes = @as(u64, rows) * width * 8,
        .scratch_bytes = @as(u64, parts) * width * fields * 8,
        .output_bytes = width * fields * 8,
    };
}

/// Each part has an equal-sized interval in physical row order.
pub fn planContiguous(rows: u32, width: u32, fields: u32, parts: u32, weight: f64) error{ InvalidShape, Unsupported }!Plan {
    if (fields == 2) return error.Unsupported;
    const p = try plan(rows, width, fields, parts, weight);
    if (rows % parts != 0) return error.InvalidShape;
    return p;
}

/// Each thread accumulates both components of one adjacent complex pair.
pub fn planHermitian(rows: u32, width: u32, fields: u32, parts: u32, weight: f64) error{ InvalidShape, Unsupported }!Plan {
    if (fields != 1) return error.Unsupported;
    if (width % 2 != 0) return error.InvalidShape;
    var p = try plan(rows, width, fields, parts, weight);
    p.partial_blocks = (parts * (width / 2) + threads - 1) / threads;
    return p;
}

fn validSpan(base: u64, bytes: u64) bool {
    return base != 0 and base % @alignOf(f64) == 0 and base <= std.math.maxInt(u64) - bytes;
}

fn disjoint(a: u64, a_bytes: u64, b: u64, b_bytes: u64) bool {
    return if (a <= b) b - a >= a_bytes else a - b >= b_bytes;
}

/// Raw launches lack allocation records. Check every active byte span and
/// reject overlapping scratch writes. Read inputs may share any region.
pub fn validPartialLaunch(grid: [3]u32, args: anytype) bool {
    const p = plan(args[4], args[5], args[6], args[7], args[8]) catch return false;
    return validPartialSpans(p, grid, args);
}

pub fn validContiguousLaunch(grid: [3]u32, args: anytype) bool {
    const p = planContiguous(args[4], args[5], args[6], args[7], args[8]) catch return false;
    return validPartialSpans(p, grid, args);
}

pub fn validHermitianLaunch(grid: [3]u32, args: anytype) bool {
    const p = planHermitian(args[4], args[5], args[6], args[7], args[8]) catch return false;
    return args[2] == args[0] and validPartialSpans(p, grid, args);
}

fn validPartialSpans(p: Plan, grid: [3]u32, args: anytype) bool {
    if (!std.mem.eql(u32, &grid, &.{ p.partial_blocks, 1, 1 })) return false;
    const scratch: u64 = args[3];
    if (!validSpan(scratch, p.scratch_bytes)) return false;
    inline for (0..3) |i| {
        const base: u64 = args[i];
        // C is only read for the triple operation, but the kernel still
        // declares a non-null, naturally aligned pointer parameter.
        if (i == 2 and args[6] != 3) {
            if (!validSpan(base, @sizeOf(f64))) return false;
        } else if (!validSpan(base, p.panel_bytes) or
            !disjoint(base, p.panel_bytes, scratch, p.scratch_bytes)) return false;
    }
    return true;
}

/// The reduction's field count is encoded by the grid; rows and weight have
/// already been used by the partial stage. Check the same policy limits by
/// planning the smallest valid source with exactly the specified part count.
pub fn validFinishLaunch(grid: [3]u32, args: anytype) bool {
    const width: u32 = args[2];
    const parts: u32 = args[3];
    if (grid[1] != 1 or grid[2] != 1 or width == 0 or grid[0] % width != 0) return false;
    const p = plan(parts, width, grid[0] / width, parts, 1.0) catch return false;
    const scratch: u64 = args[0];
    const output: u64 = args[1];
    return grid[0] == p.result_blocks and
        validSpan(scratch, p.scratch_bytes) and validSpan(output, p.output_bytes) and
        disjoint(scratch, p.scratch_bytes, output, p.output_bytes);
}
