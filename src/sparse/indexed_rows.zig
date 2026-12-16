// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered weighted sums of indexed dense rows. Vector lanes run across
//! independent right-hand sides. Duplicate indices and zero weights are terms.
const std = @import("std");

pub const Error = error{ InvalidArgument, ExtentOverflow, Aliasing };

/// A prefix of a shared index list with its own coefficients. Both arrays
/// remain borrowed, stable and readable for count elements through return.
pub const Row = extern struct {
    indices: ?[*]align(1) const i64,
    weights: ?[*]align(1) const f64,
    count: u64,

    pub fn init(indices: []const i64, weights: []const f64) Error!Row {
        if (indices.len < weights.len) return error.InvalidArgument;
        return .{ .indices = indices.ptr, .weights = weights.ptr, .count = weights.len };
    }
};

/// One contribution in a compressed row, with zero-based input row number.
pub const Entry = extern struct { index: u64, weight: f64 };
pub const Compressed = struct { offsets: []const u64, entries: []const Entry };

/// In gather mode each sum starts at +0. In accumulate mode each sum starts
/// with the value already in the destination, including for an empty row.
pub const Rows = union(enum) {
    gather: []const Row,
    accumulate: Compressed,
};

const Split = struct {
    indices: [*]const i64,
    weights: [*]const f64,

    fn from(row: Row) Split {
        return .{ .indices = @alignCast(row.indices.?), .weights = @alignCast(row.weights.?) };
    }

    inline fn term(self: Split, i: usize) Entry {
        return .{ .index = @intCast(self.indices[i]), .weight = self.weights[i] };
    }
};
const Interleaved = struct {
    records: [*]const Entry,
    inline fn term(self: Interleaved, i: usize) Entry {
        return self.records[i];
    }
};

/// After panel storage checks, validate every offset and index. The
/// input may be empty if and only if there are no referenced input rows.
pub fn validate(rows: Rows, width: usize, input: []const f64, output: []f64) Error!void {
    if (width == 0 or input.len % width != 0 or output.len % width != 0) return error.InvalidArgument;
    const available = input.len / width;
    const n = output.len / width;
    switch (rows) {
        .gather => |list| {
            if (list.len != n) return error.InvalidArgument;
            for (list) |row| {
                if (row.count == 0) continue;
                const count = std.math.cast(usize, row.count) orelse return error.ExtentOverflow;
                // Negative signed indices sort after every valid row.
                const indices: [*]const i64 = @alignCast(row.indices.?);
                var largest: u64 = 0;
                for (indices[0..count]) |i| largest = @max(largest, @as(u64, @bitCast(i)));
                if (largest >= available) return error.InvalidArgument;
            }
        },
        .accumulate => |csr| {
            if (csr.offsets.len != n + 1) return error.InvalidArgument;
            if (csr.offsets[0] != 0 or csr.offsets[n] != csr.entries.len) return error.InvalidArgument;
            for (csr.offsets[0..n], csr.offsets[1..]) |a, b| if (b < a) return error.InvalidArgument;
            var largest: u64 = 0;
            for (csr.entries) |entry| largest = @max(largest, entry.index);
            if (csr.entries.len != 0 and largest >= available) return error.InvalidArgument;
        },
    }
}

const blocks = @import("../numerics/row_block.zig");

fn reduce(comptime fused: bool, terms: anytype, count: usize, input: []const f64, out: []f64) void {
    const RowSum = struct {
        source: @TypeOf(terms),
        n: usize,
        x: [*]const f64,
        y: [*]f64,
        width: usize,

        pub fn block(self: @This(), comptime Fragment: type, first: usize, size: usize) void {
            const result = self.y + first;
            var sum = if (@TypeOf(terms) == Split) Fragment.zero(size) else Fragment.load(result, size);
            for (0..self.n) |i| {
                const entry = self.source.term(i);
                const offset = @as(usize, @intCast(entry.index)) * self.width;
                sum.add(fused, entry.weight, self.x + first + offset);
            }
            sum.store(result);
        }
    };
    blocks.visit(if (@TypeOf(terms) == Split) .gather else .accumulate, out.len, RowSum{ .source = terms, .n = count, .x = input.ptr, .y = out.ptr, .width = out.len });
}

/// Call only after validate, keeping all input and metadata immutable.
/// Concurrent ranges must be disjoint in the output.
pub fn applyValidated(comptime fused: bool, rows: Rows, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
    switch (rows) {
        .gather => |list| {
            for (begin..end) |i| {
                const row = list[i];
                const out = output[i * width ..][0..width];
                if (row.count == 0) {
                    @memset(out, 0);
                    continue;
                }
                reduce(fused, Split.from(row), @intCast(row.count), input, out);
            }
        },
        .accumulate => |csr| {
            for (begin..end) |i| {
                const entries = csr.entries[@intCast(csr.offsets[i])..@intCast(csr.offsets[i + 1])];
                if (entries.len == 0) continue;
                reduce(fused, Interleaved{ .records = entries.ptr }, entries.len, input, output[i * width ..][0..width]);
            }
        },
    }
}
