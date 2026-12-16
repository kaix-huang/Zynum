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
            var previous: ?[*]align(1) const i64 = null;
            var checked: usize = 0;
            for (list) |row| {
                if (row.count == 0) continue;
                const count = std.math.cast(usize, row.count) orelse return error.ExtentOverflow;
                // A second channel may extend or shorten a validated prefix.
                if (row.indices != previous) checked = 0;
                previous = row.indices;
                if (count <= checked) continue;
                // Negative signed indices sort after every valid row.
                const indices: [*]const i64 = @alignCast(row.indices.?);
                var largest: u64 = 0;
                for (indices[checked..count]) |i| largest = @max(largest, @as(u64, @bitCast(i)));
                if (largest >= available) return error.InvalidArgument;
                checked = count;
            }
        },
        .accumulate => |csr| try validateCompressed(csr, available, n),
    }
}

/// Validate CSR metadata against logical panel row counts.
pub fn validateCompressed(csr: Compressed, available: usize, n: usize) Error!void {
    const offset_count = std.math.add(usize, n, 1) catch return error.ExtentOverflow;
    if (csr.offsets.len != offset_count) return error.InvalidArgument;
    if (csr.offsets[0] != 0 or csr.offsets[n] != csr.entries.len) return error.InvalidArgument;
    for (csr.offsets[0..n], csr.offsets[1..]) |a, b| if (b < a) return error.InvalidArgument;
    if (blocks.many_registers) {
        if (!validIndexVectors(csr.entries, available)) return error.InvalidArgument;
    } else {
        var largest: u64 = 0;
        for (csr.entries) |entry| largest = @max(largest, entry.index);
        if (csr.entries.len != 0 and largest >= available) return error.InvalidArgument;
    }
}

fn validIndexVectors(entries: []const Entry, available: usize) bool {
    // Four independent comparisons remove the serial maximum reduction.
    // Only read indices. Weights may contain arbitrary floating-point bits.
    const V = @Vector(4, u64);
    const tiled = entries.len - entries.len % 4;
    var invalid: @Vector(4, bool) = @splat(false);
    var start: usize = 0;
    while (start < tiled) : (start += 4) {
        var indices: V = undefined;
        inline for (0..4) |i| indices[i] = entries[start + i].index;
        invalid |= indices >= @as(V, @splat(available));
    }
    if (@reduce(.Or, invalid)) return false;
    for (entries[tiled..]) |entry| if (entry.index >= available) return false;
    return true;
}

const blocks = @import("../numerics/row_block.zig");

/// Every channel visits the same row indices in the same order, with
/// its own weights and accumulator. Vector lanes follow contiguous RHSs.
pub fn reduce(comptime fused: bool, sources: anytype, count: usize, width: usize, input: [*]const f64, output: [*]f64) void {
    const channels = sources.len;
    const overwrite = @TypeOf(sources[0]) == Split;
    const RowSum = struct {
        terms: @TypeOf(sources),
        count: usize,
        x: [*]const f64,
        y: [*]f64,
        width: usize,

        pub fn block(self: @This(), comptime Fragment: type, first: usize, size: usize) void {
            var sums: [channels]Fragment = undefined;
            inline for (&sums, 0..) |*sum, j| {
                sum.* = if (overwrite) Fragment.zero(size) else Fragment.load(self.y + j * self.width + first, size);
            }
            const distance = blocks.prefetch_distance;
            for (0..self.count) |i| {
                if (overwrite and channels > 1 and self.count - i > distance) {
                    const ahead: usize = @intCast(self.terms[0].indices[i + distance]);
                    @prefetch(self.x + ahead * self.width + first, .{});
                }
                const index: usize = @intCast(self.terms[0].term(i).index);
                var factors: [channels]f64 = undefined;
                inline for (&factors, self.terms) |*factor, terms| factor.* = terms.term(i).weight;
                Fragment.addShared(&sums, fused, factors, self.x + index * self.width + first);
            }
            inline for (&sums, 0..) |*sum, j| sum.store(self.y + j * self.width + first);
        }
    };
    const sum = RowSum{ .terms = sources, .count = count, .x = input, .y = output, .width = width };
    if (channels > 1) return blocks.visitShared(channels, width, sum);
    blocks.visit(if (overwrite) .gather else .accumulate, width, sum);
}

/// Consecutive rows with the same index span share source loads. Call
/// only on the part of the list owned by one task.
fn commonPrefix(list: []const Row) usize {
    const head = list[0];
    var count: usize = 1;
    while (count < list.len) : (count += 1) {
        const next = list[count];
        if (next.indices != head.indices or next.count != head.count) break;
    }
    return count;
}

fn groupSize(comptime primary: usize, run: usize) usize {
    // A group of six uses the same register budget and can avoid
    // several single-row tails on both the four- and eight-row paths.
    if (run >= 6 and (run < primary or run % 6 < run % primary)) return 6;
    return if (run >= primary) primary else 1;
}

/// Split whole rows, trying to keep groups that share source loads together.
/// Only replace the ordinary partition if peak work drops. Ties can split a shared run.
/// The caller provides one end index per task. No indices or weights are read.
pub fn balanceGather(list: []const Row, ends: []usize) bool {
    const parts = ends.len;
    std.debug.assert(parts > 0 and parts <= list.len);
    if (parts == 1 or parts == list.len) return false;

    // An empty row still writes its output. The sum of one u64 per row
    // fits in u128 for any addressable slice, even with shared storage.
    var remaining: u128 = 0;
    var peak: u128 = 0;
    var begin: usize = 0;
    for (0..parts) |i| {
        const end = begin + list.len / parts + @intFromBool(i < list.len % parts);
        var work: u128 = 0;
        for (list[begin..end]) |row| work += @max(1, row.count);
        remaining += work;
        peak = @max(peak, work);
        begin = end;
    }
    if (peak == 1 + (remaining - 1) / parts) return false;

    begin = 0;
    var run_end: usize = 0;
    for (ends[0 .. parts - 1], 0..) |*cut, i| {
        const target = 1 + (remaining - 1) / (parts - i);
        const limit = list.len - (parts - i - 1);
        var end = begin;
        var work: u128 = 0;
        while (end < limit and work < target) {
            if (end == run_end) run_end += commonPrefix(list[end..]);
            const cost = @max(list[end].count, 1);
            const group = groupSize(blocks.wide_group, run_end - end);
            const size = if (list[end].count == 0 or @as(u128, group) * cost > target) 1 else @min(group, limit - end);
            const next = work + @as(u128, size) * cost;
            if (end != begin and next >= target and next - target >= target - work) break;
            work = next;
            end += size;
        }
        if (work >= peak) return false;
        cut.* = end;
        remaining -= work;
        begin = end;
    }
    ends[parts - 1] = list.len;
    return remaining < peak;
}

/// The dispatching module can itself be built for baseline x86. Match
/// the group width of the AVX-512 target before selecting its task.
pub fn canUseWideGather(list: []const Row) bool {
    var i: usize = 0;
    while (i < list.len) {
        const count = commonPrefix(list[i..]);
        if (list[i].count != 0 and groupSize(blocks.wide_group, count) > 1) return true;
        i += count;
    }
    return false;
}

fn gather(comptime fused: bool, list: []const Row, width: usize, input: []const f64, output: []f64) void {
    var i: usize = 0;
    while (i < list.len) {
        const row = list[i];
        if (row.count == 0) {
            @memset(output[i * width ..][0..width], 0);
            i += 1;
            continue;
        }
        const stop = i + commonPrefix(list[i..]);
        while (i < stop) {
            switch (groupSize(blocks.group_rows, stop - i)) {
                inline 1, 6, blocks.group_rows => |group| {
                    var sources: [group]Split = undefined;
                    inline for (&sources, 0..) |*src, j| src.* = Split.from(list[i + j]);
                    reduce(fused, sources, @intCast(row.count), width, input.ptr, output.ptr + i * width);
                    i += group;
                },
                else => unreachable,
            }
        }
    }
}

pub fn sameIndices(a: []const Entry, b: []const Entry) bool {
    if (a.len != b.len) return false;
    // Equal runs are common. Check four complete entries per branch,
    // then handle the remaining terms without reading a neighboring row.
    const full = a.len - a.len % 4;
    var start: usize = 0;
    while (start < full) : (start += 4) {
        var difference: u64 = 0;
        inline for (0..4) |j| difference |= a[start + j].index ^ b[start + j].index;
        if (difference != 0) return false;
    }
    for (a[full..], b[full..]) |x, y| if (x.index != y.index) return false;
    return true;
}

fn accumulate(comptime fused: bool, csr: Compressed, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
    var i = begin;
    while (i < end) : (i += 1) {
        const middle: usize = @intCast(csr.offsets[i + 1]);
        const row = csr.entries[@intCast(csr.offsets[i])..middle];
        if (row.len == 0) continue;
        const out = output.ptr + i * width;
        if (fused and blocks.pair_updates and width >= 8 and row.len >= 4 and i + 1 < end) {
            const next = csr.entries[middle..@intCast(csr.offsets[i + 2])];
            if (sameIndices(row, next)) {
                reduce(fused, [_]Interleaved{ .{ .records = row.ptr }, .{ .records = next.ptr } }, row.len, width, input.ptr, out);
                i += 1;
                continue;
            }
        }
        reduce(fused, [_]Interleaved{.{ .records = row.ptr }}, row.len, width, input.ptr, out);
    }
}

/// Call only after validate, keeping all input and metadata immutable.
/// Concurrent ranges must be disjoint in the output.
pub fn applyValidated(comptime fused: bool, rows: Rows, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
    switch (rows) {
        .gather => |list| gather(fused, list[begin..end], width, input, output[begin * width .. end * width]),
        .accumulate => |csr| accumulate(fused, csr, width, input, output, begin, end),
    }
}
