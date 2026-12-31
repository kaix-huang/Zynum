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
    reduceWithStore(fused, sources, count, width, input, output, StoreOnly{}, 0);
}

// An unmodified scatter publishes its accumulated fragment directly.
pub const StoreOnly = struct {
    pub inline fn store(_: @This(), sum: anytype, target: [*]f64, _: usize) void {
        sum.store(target);
    }

    pub inline fn empty(_: @This(), _: []f64, _: usize) void {}
};

pub fn reduceWithStore(comptime fused: bool, sources: anytype, count: usize, width: usize, input: [*]const f64, output: [*]f64, finish: anytype, position: usize) void {
    const channels = sources.len;
    const overwrite = @TypeOf(sources[0]) == Split;
    const continued = @TypeOf(finish) != StoreOnly;
    const RowSum = struct {
        terms: @TypeOf(sources),
        count: usize,
        x: [*]const f64,
        y: [*]f64,
        width: usize,
        finish: @TypeOf(finish),
        position: if (continued) usize else void,

        pub fn block(self: @This(), comptime Fragment: type, first: usize, size: usize) void {
            var sums: [channels]Fragment = undefined;
            inline for (&sums, 0..) |*sum, j| {
                sum.* = if (overwrite) Fragment.zero(size) else Fragment.load(self.y + j * self.width + first, size);
            }
            const distance: usize = if (@import("builtin").target.cpu.arch == .aarch64 and
                (self.width == 8 or self.width == 16)) 32 else blocks.prefetch_distance;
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
            inline for (&sums, 0..) |*sum, j| {
                if (comptime continued) {
                    const offset = j * self.width + first;
                    self.finish.store(sum, self.y + offset, self.position + offset);
                } else {
                    sum.store(self.y + j * self.width + first);
                }
            }
        }
    };
    const sum = RowSum{ .terms = sources, .count = count, .x = input, .y = output, .width = width, .finish = finish, .position = if (continued) position else {} };
    // The continued path is admitted only for complete NEON or ZMM W8 rows.
    // No overlapping tail vector can update a destination twice.
    if (comptime continued) {
        std.debug.assert(width == 8 and !overwrite and channels <= 4);
        if (comptime blocks.group_rows == blocks.wide_group)
            return sum.block(blocks.Fragment(8, 1), 0, 8);
        return sum.block(blocks.Fragment(2, 4), 0, 8);
    }
    // A four-column panel fits one 256-bit vector on wide x86 CPUs.
    if (comptime blocks.group_rows == blocks.wide_group)
        if (width == 4) return sum.block(blocks.Fragment(4, 1), 0, 4);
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

fn gatherFor(comptime fused: bool, comptime eight_channels: bool, list: []const Row, actual_width: usize, input: []const f64, output: []f64) void {
    const width = if (eight_channels) 4 else actual_width;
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
            // Eight channels with four RHSs fit in sixteen Neon
            // accumulators and share the indirect row load once.
            if (eight_channels and stop - i >= 8) {
                var sources: [8]Split = undefined;
                inline for (&sources, 0..) |*src, j| src.* = Split.from(list[i + j]);
                reduce(fused, sources, @intCast(row.count), width, input.ptr, output.ptr + i * width);
                i += 8;
                continue;
            }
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

fn gather(comptime fused: bool, list: []const Row, width: usize, input: []const f64, output: []f64) void {
    if (comptime blocks.many_registers and blocks.group_rows == 4)
        if (width == 4) return gatherFor(fused, true, list, width, input, output);
    gatherFor(fused, false, list, width, input, output);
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

fn accumulate(comptime fused: bool, csr: Compressed, width: usize, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
    var i = begin;
    while (i < end) : (i += 1) {
        const middle: usize = @intCast(csr.offsets[i + 1]);
        const row = csr.entries[@intCast(csr.offsets[i])..middle];
        if (row.len == 0) {
            finish.empty(output[i * width ..][0..width], i * width);
            continue;
        }
        const out = output.ptr + i * width;
        if (fused and blocks.pair_updates and width >= 8 and row.len >= 4 and i + 1 < end) {
            const next = csr.entries[middle..@intCast(csr.offsets[i + 2])];
            if (sameIndices(row, next)) {
                reduceWithStore(fused, [_]Interleaved{ .{ .records = row.ptr }, .{ .records = next.ptr } }, row.len, width, input.ptr, out, finish, i * width);
                i += 1;
                continue;
            }
        }
        reduceWithStore(fused, [_]Interleaved{.{ .records = row.ptr }}, row.len, width, input.ptr, out, finish, i * width);
    }
}

/// Call only after validate, keeping all input and metadata immutable.
/// Concurrent ranges must be disjoint in the output.
pub fn applyValidated(comptime fused: bool, rows: Rows, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
    switch (rows) {
        .gather => |list| gather(fused, list[begin..end], width, input, output[begin * width .. end * width]),
        .accumulate => |csr| accumulate(fused, csr, width, input, output, begin, end, StoreOnly{}),
    }
}

/// A separately validated CSR may retain the completed W8 accumulation
/// in registers until its continuation consumes it, including empty rows.
pub fn accumulateContinuedW8(comptime fused: bool, csr: Compressed, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
    accumulate(fused, csr, 8, input, output, begin, end, finish);
}

test "fixed-width gather shares loads and respects a split group" {
    @setFloatMode(.strict);
    const input_rows = 7;
    const output_rows = 23;
    const max_width = 16;
    const indices = [_]i64{ 0, 1, 0, 3, 4, 6 };
    const other = [_]i64{ 2, 1 };
    var coefficients: [output_rows][indices.len]f64 = undefined;
    var list: [output_rows]Row = undefined;
    for (&list, &coefficients, 0..) |*row, *weights, i| {
        for (weights, 0..) |*weight, j|
            weight.* = (@as(f64, @floatFromInt((i * 5 + j * 3) % 17)) - 8) / 7;
        row.* = switch (i) {
            8 => .{ .indices = null, .weights = null, .count = 0 },
            9...16 => try Row.init(&indices, weights[0..5]),
            17 => try Row.init(&other, weights[0..2]),
            else => try Row.init(&indices, weights),
        };
    }
    // This cancellation distinguishes fused and separate evaluation.
    @memset(&coefficients[0], 0);
    coefficients[0][0..2].* = .{ -1, 1 - 0x1p-27 };
    var in: [input_rows * max_width]f64 = undefined;
    var storage: [output_rows * max_width + 2]f64 = undefined;
    for ([_]usize{ 4, 8, 16, 5 }) |width| {
        const input = in[0 .. input_rows * width];
        const output = storage[1..][0 .. output_rows * width];
        for (input, 0..) |*value, i|
            value.* = (@as(f64, @floatFromInt((i * 7) % 29)) - 14) / 11;
        input[0] = 1;
        input[width] = 1 + 0x1p-27;
        input[6 * width + 2] = std.math.inf(f64);
        try validate(.{ .gather = &list }, width, input, output);
        inline for (.{ false, true }) |fused| {
            @memset(&storage, -999);
            applyValidated(fused, .{ .gather = &list }, width, input, output, 12, output_rows);
            applyValidated(fused, .{ .gather = &list }, width, input, output, 0, 12);
            for (&list, 0..) |row, i| {
                for (0..width) |lane| {
                    var expected: f64 = 0;
                    if (row.count != 0) {
                        const terms = Split.from(row);
                        for (0..@as(usize, @intCast(row.count))) |j| {
                            const value = input[@as(usize, @intCast(terms.indices[j])) * width + lane];
                            const weight = terms.weights[j];
                            expected = if (fused) @mulAdd(f64, weight, value, expected) else expected + weight * value;
                        }
                    }
                    const actual = output[i * width + lane];
                    if (std.math.isNan(expected)) {
                        try std.testing.expect(std.math.isNan(actual));
                    } else {
                        try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                    }
                }
            }
            try std.testing.expectEqual(@as(f64, -999), storage[0]);
            try std.testing.expectEqual(@as(f64, -999), storage[output.len + 1]);
        }
    }
}

test "four-column unshared accumulation consumes the entire row" {
    @setFloatMode(.strict);
    const width = 4;
    const input = [_]f64{
        1,           2,  -3,   4,
        1 + 0x1p-27, -2, 0.25, -7,
        -0.5,        9,  3,    -5,
    };
    const terms = [_]Entry{
        .{ .index = 0, .weight = -1 },
        .{ .index = 1, .weight = 1 - 0x1p-27 },
        .{ .index = 0, .weight = 0 },
        .{ .index = 2, .weight = 0.125 },
        .{ .index = 1, .weight = 0.75 },
    };
    const csr: Compressed = .{ .offsets = &.{ 0, 3, 3, 5 }, .entries = &terms };
    var output: [12]f64 = undefined;
    try validate(.{ .accumulate = csr }, width, &input, &output);
    inline for (.{ false, true }) |fused| {
        @memset(&output, 0);
        applyValidated(fused, .{ .accumulate = csr }, width, &input, &output, 0, 3);
        for (0..3) |row| for (0..width) |lane| {
            var expected: f64 = 0;
            for (terms[@intCast(csr.offsets[row])..@intCast(csr.offsets[row + 1])]) |term| {
                const value = input[@as(usize, @intCast(term.index)) * width + lane];
                expected = if (fused) @mulAdd(f64, term.weight, value, expected) else expected + term.weight * value;
            }
            try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(output[row * width + lane])));
        };
    }
}
