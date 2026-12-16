// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Immutable CSR panel rows in caller-provided storage. Consecutive rows
//! with identical index sequences share one copy of those indices.
const std = @import("std");
const blocks = @import("../numerics/row_block.zig");
const storage_math = @import("../numerics/storage.zig");
const indexed = @import("indexed_rows.zig");

pub const Error = indexed.Error;

// Fixed eight-byte region alignment, including on 32-bit targets.
const Group = struct {
    row_end: usize align(8),
    index_end: usize align(8),
    weight_end: usize align(8),
};

pub const Layout = struct {
    bytes: usize,
    group_bytes: usize,
    index_end_bytes: usize,
    input_rows: usize,
    output_rows: usize,
};

fn layoutFor(input_rows: usize, output_rows: usize, groups: usize, indices: usize, weights: usize) Error!Layout {
    const group_bytes = storage_math.byteLength(groups, @sizeOf(Group)) catch return error.ExtentOverflow;
    const index_bytes = storage_math.byteLength(indices, @sizeOf(u64)) catch return error.ExtentOverflow;
    const weight_bytes = storage_math.byteLength(weights, @sizeOf(f64)) catch return error.ExtentOverflow;
    const index_end_bytes = std.math.add(usize, group_bytes, index_bytes) catch return error.ExtentOverflow;
    const bytes = std.math.add(usize, index_end_bytes, weight_bytes) catch return error.ExtentOverflow;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    return .{
        .bytes = bytes,
        .group_bytes = group_bytes,
        .index_end_bytes = index_end_bytes,
        .input_rows = input_rows,
        .output_rows = output_rows,
    };
}

/// Validate all CSR descriptors and indices before measuring storage.
/// Hold the same CSR arrays immutable through pack.
pub fn measure(csr: indexed.Compressed, input_rows: usize, output_rows: usize) Error!Layout {
    try indexed.validateCompressed(csr, input_rows, output_rows);
    if (csr.entries.len == 0) return layoutFor(input_rows, output_rows, 0, 0, 0);
    var groups: usize = 0;
    var indices: usize = 0;
    var row: usize = 0;
    while (row < output_rows) {
        indices += rowEntries(csr, row).len;
        row = groupEnd(csr, row, output_rows);
        groups += 1;
    }
    return layoutFor(input_rows, output_rows, groups, indices, csr.entries.len);
}

fn rowEntries(csr: indexed.Compressed, row: usize) []const indexed.Entry {
    return csr.entries[@intCast(csr.offsets[row])..@intCast(csr.offsets[row + 1])];
}

fn groupEnd(csr: indexed.Compressed, first: usize, row_count: usize) usize {
    const head = rowEntries(csr, first);
    var end = first + 1;
    while (end < row_count and indexed.sameIndices(head, rowEntries(csr, end))) : (end += 1) {}
    return end;
}

fn region(comptime T: type, bytes: []u8) []T {
    const aligned: []align(@alignOf(T)) u8 = @alignCast(bytes);
    return std.mem.bytesAsSlice(T, aligned);
}

/// Pack the same CSR used to obtain layout. The exact-sized, eight-byte
/// aligned storage must be disjoint from the CSR. The result borrows only
/// that storage, which the caller keeps immutable during execution.
pub fn pack(layout: Layout, csr: indexed.Compressed, storage: []align(8) u8) Error!Snapshot {
    if (storage.len != layout.bytes or csr.offsets.len == 0 or
        csr.offsets.len - 1 != layout.output_rows or
        csr.entries.len != (layout.bytes - layout.index_end_bytes) / @sizeOf(f64))
        return error.InvalidArgument;

    const groups = region(Group, storage[0..layout.group_bytes]);
    const indices = region(u64, storage[layout.group_bytes..layout.index_end_bytes]);
    const weights = region(f64, storage[layout.index_end_bytes..]);
    var row: usize = 0;
    var index_position: usize = 0;
    for (groups) |*group| {
        const head = rowEntries(csr, row);
        const next = groupEnd(csr, row, layout.output_rows);
        for (indices[index_position..][0..head.len], head) |*index, entry| index.* = entry.index;
        index_position += head.len;
        group.* = .{
            .row_end = next,
            .index_end = index_position,
            .weight_end = @intCast(csr.offsets[next]),
        };
        row = next;
    }
    for (weights, csr.entries) |*weight, entry| weight.* = entry.weight;
    return .{
        .input_rows = layout.input_rows,
        .output_rows = layout.output_rows,
        .groups = groups,
        .indices = indices,
        .weights = weights,
    };
}

const Terms = struct {
    indices: [*]const u64,
    weights: [*]const f64,

    pub inline fn term(self: Terms, i: usize) indexed.Entry {
        return .{ .index = self.indices[i], .weight = self.weights[i] };
    }
};

pub const Snapshot = struct {
    input_rows: usize,
    output_rows: usize,
    groups: []const Group,
    indices: []const u64,
    weights: []const f64,

    fn locate(self: *const Snapshot, row: usize) usize {
        var lo: usize = 0;
        var hi = self.groups.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.groups[mid].row_end <= row) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    /// Apply only after validating the packed panels and their storage.
    /// Each caller may write only its disjoint half-open range.
    pub fn applyValidated(self: *const Snapshot, comptime fused: bool, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
        std.debug.assert(width > 0 and input.len % width == 0 and output.len % width == 0);
        std.debug.assert(input.len / width == self.input_rows and output.len / width == self.output_rows);
        std.debug.assert(begin <= end and end <= self.output_rows);
        if (begin == end or self.groups.len == 0) return;

        var group_index = self.locate(begin);
        var head: Group = if (group_index == 0)
            .{ .row_end = 0, .index_end = 0, .weight_end = 0 }
        else
            self.groups[group_index - 1];
        var row = begin;
        while (row < end) : (group_index += 1) {
            const group = self.groups[group_index];
            const count = group.index_end - head.index_end;
            const stop = @min(end, group.row_end);
            if (count == 0) {
                row = stop;
            } else {
                const indices = self.indices.ptr + head.index_end;
                var weights = self.weights.ptr + head.weight_end + (row - head.row_end) * count;
                if (fused and blocks.pair_updates and width >= 8 and count >= 4) {
                    while (stop - row >= 4) : (row += 4) {
                        var sources: [4]Terms = undefined;
                        inline for (&sources, 0..) |*source, i|
                            source.* = .{ .indices = indices, .weights = weights + i * count };
                        indexed.reduce(fused, sources, count, width, input.ptr, output.ptr + row * width);
                        weights += 4 * count;
                    }
                    if (stop - row >= 2) {
                        const a: Terms = .{ .indices = indices, .weights = weights };
                        const b: Terms = .{ .indices = indices, .weights = weights + count };
                        indexed.reduce(fused, [_]Terms{ a, b }, count, width, input.ptr, output.ptr + row * width);
                        row += 2;
                        weights += 2 * count;
                    }
                }
                while (row < stop) : (row += 1) {
                    indexed.reduce(fused, [_]Terms{.{ .indices = indices, .weights = weights }}, count, width, input.ptr, output.ptr + row * width);
                    weights += count;
                }
            }
            head = group;
        }
    }
};

test "packed regions have checked sizes" {
    const max = std.math.maxInt(usize);
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, max, 0, 0));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, max, 0));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, 0, max));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, max / 8, 1));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, 0, std.math.maxInt(isize) / 8 + 1));
}
