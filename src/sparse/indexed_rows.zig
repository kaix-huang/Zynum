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

/// Compact CSR with independent zero-based columns and FP64 coefficients.
/// The offset array includes a terminal entry equal to the number of terms.
pub const CompactCompressed = struct {
    offsets: []const u64,
    indices: []const u32,
    weights: []const f64,
};

/// A zero-copy CSR whose weight and index spans have independent offsets.
/// A nonempty row with eight weights per token expands each token to its
/// consecutive eight columns. Equal counts use one column per weight.
pub const RunCompressed = struct {
    offsets: []const u64,
    index_offsets: []const u64,
    indices: []const u32,
    weights: []const f64,
};

pub const RunRow = struct {
    indices: []const u32,
    weights: []const f64,

    pub inline fn blocked(self: RunRow) bool {
        return self.weights.len != self.indices.len;
    }
};

pub inline fn runRow(csr: RunCompressed, row: usize) RunRow {
    return .{
        .indices = csr.indices[@intCast(csr.index_offsets[row])..@intCast(csr.index_offsets[row + 1])],
        .weights = csr.weights[@intCast(csr.offsets[row])..@intCast(csr.offsets[row + 1])],
    };
}

const RunTerms = struct {
    indices: [*]const u32,
    weights: [*]const f64,
    blocked: bool,

    pub inline fn term(self: RunTerms, i: usize) Entry {
        const index = if (self.blocked) @as(u64, self.indices[i / 8]) + i % 8 else self.indices[i];
        return .{ .index = index, .weight = self.weights[i] };
    }
};

const RunReduction = struct {
    terms: RunTerms,
    len: usize,
};

const CompactTerms = struct {
    indices: [*]const u32,
    weights: [*]const f64,

    pub inline fn term(self: CompactTerms, i: usize) Entry {
        return .{ .index = self.indices[i], .weight = self.weights[i] };
    }
};

const CompactRow = struct {
    terms: CompactTerms,
    len: usize,
};

fn rowSlice(csr: anytype, row: usize) if (@TypeOf(csr) == Compressed) []const Entry else if (@TypeOf(csr) == RunCompressed) RunReduction else CompactRow {
    const begin: usize = @intCast(csr.offsets[row]);
    const end: usize = @intCast(csr.offsets[row + 1]);
    return if (@TypeOf(csr) == Compressed)
        csr.entries[begin..end]
    else if (@TypeOf(csr) == RunCompressed) blk: {
        const entry = runRow(csr, row);
        break :blk .{
            .terms = .{ .indices = entry.indices.ptr, .weights = entry.weights.ptr, .blocked = entry.blocked() },
            .len = entry.weights.len,
        };
    } else .{
        .terms = .{ .indices = csr.indices.ptr + begin, .weights = csr.weights.ptr + begin },
        .len = end - begin,
    };
}

inline fn rowTerm(row: anytype, i: usize) Entry {
    return if (@TypeOf(row) == CompactRow or @TypeOf(row) == RunReduction) row.terms.term(i) else row[i];
}

fn rowSource(row: anytype) if (@TypeOf(row) == CompactRow) CompactTerms else if (@TypeOf(row) == RunReduction) RunTerms else Interleaved {
    return if (@TypeOf(row) == CompactRow or @TypeOf(row) == RunReduction) row.terms else .{ .records = row.ptr };
}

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

/// Validate borrowed compact metadata once, before any plan is published.
pub fn validateCompact(csr: CompactCompressed, available: usize, n: usize) Error!void {
    if (available > 0 and available - 1 > std.math.maxInt(u32)) return error.InvalidArgument;
    const offset_count = std.math.add(usize, n, 1) catch return error.ExtentOverflow;
    if (csr.offsets.len != offset_count or csr.indices.len != csr.weights.len) return error.InvalidArgument;
    if (csr.offsets[0] != 0 or csr.offsets[n] != csr.indices.len) return error.InvalidArgument;
    for (csr.offsets[0..n], csr.offsets[1..]) |a, b| if (b < a) return error.InvalidArgument;
    for (csr.indices) |index| if (index >= available) return error.InvalidArgument;
}

/// Validate the full zero-copy run representation before publishing it.
pub fn validateRun(csr: RunCompressed, available: usize, n: usize) Error!void {
    if (available > 0 and available - 1 > std.math.maxInt(u32)) return error.InvalidArgument;
    const count = std.math.add(usize, n, 1) catch return error.ExtentOverflow;
    if (csr.offsets.len != count or csr.index_offsets.len != count) return error.InvalidArgument;
    if (csr.offsets[0] != 0 or csr.offsets[n] != csr.weights.len or
        csr.index_offsets[0] != 0 or csr.index_offsets[n] != csr.indices.len) return error.InvalidArgument;
    // Validate both complete offset tables before forming any row slice.
    for (csr.offsets[0..n], csr.offsets[1..], csr.index_offsets[0..n], csr.index_offsets[1..]) |a, b, c, d| {
        if (b < a or d < c) return error.InvalidArgument;
    }
    for (0..n) |row| {
        const entry = runRow(csr, row);
        if (!entry.blocked()) {
            for (entry.indices) |index| if (index >= available) return error.InvalidArgument;
        } else {
            // Division avoids overflow on untrusted token counts.
            if (entry.weights.len == 0 or entry.weights.len % 8 != 0 or
                entry.weights.len / 8 != entry.indices.len) return error.InvalidArgument;
            for (entry.indices) |base| {
                if (@as(u64, base) + 7 >= available) return error.InvalidArgument;
            }
        }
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
    // Two columns fit one XMM register, even when the native vector is
    // wider. Visit the index and weight streams only once for both RHSs.
    if (comptime @import("builtin").target.cpu.arch == .x86_64)
        if (width == 2) return sum.block(blocks.Fragment(2, 1), 0, 2);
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
    if (run >= primary) return primary;
    return @min(run, 3);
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

// Offsets have already been validated. Each nonempty row visits its terms
// in order, and every row incurs traversal cost even when it has no terms.
// Use a wide prefix so subtraction and addition are exact for all CSR sizes.
fn scatterWorkMasked(comptime mask: u64, offsets: []const u64, row: usize) u128 {
    return @as(u128, offsets[row] & mask) + row;
}

fn scatterWork(offsets: []const u64, row: usize) u128 {
    return scatterWorkMasked(std.math.maxInt(u64), offsets, row);
}

/// Look for a contiguous whole-row partition with a meaningfully lower
/// peak in the rows + terms work model. Return false for small batches,
/// nearly uniform work or an irreducible expensive row.
pub fn balanceScatter(offsets: []const u64, ends: []usize) bool {
    return balanceScatterMasked(std.math.maxInt(u64), offsets, ends);
}

/// Identical work partition for a CSR whose offset words carry row metadata.
/// Only the contiguous low offset bits contribute to the prefix model.
pub fn balanceScatterMasked(comptime mask: u64, offsets: []const u64, ends: []usize) bool {
    if (offsets.len < 2) return false;
    const n = offsets.len - 1;
    const parts = ends.len;
    if (parts < 2 or n / parts < 32) return false;

    const total = scatterWorkMasked(mask, offsets, n);
    const ideal = 1 + (total - 1) / parts;
    var equal_peak: u128 = 0;
    var begin: usize = 0;
    for (0..parts) |i| {
        const end = begin + n / parts + @intFromBool(i < n % parts);
        equal_peak = @max(equal_peak, scatterWorkMasked(mask, offsets, end) - scatterWorkMasked(mask, offsets, begin));
        begin = end;
    }
    // Require at least a 12.5% reduction in the modeled peak. If even the
    // ideal divisible workload cannot meet it, skip the boundary searches.
    const required_gain = 1 + (equal_peak - 1) / 8;
    const target_peak = equal_peak - required_gain;
    if (ideal > target_peak) return false;

    begin = 0;
    for (ends[0 .. parts - 1], 0..) |*cut, i| {
        const base = scatterWorkMasked(mask, offsets, begin);
        const target = base + 1 + (total - base - 1) / (parts - i);
        const limit = n - (parts - i - 1);
        var lo = begin + 1;
        var hi = limit;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (scatterWorkMasked(mask, offsets, mid) < target) lo = mid + 1 else hi = mid;
        }
        // Compare the two nearest boundaries when both leave nonempty
        // ranges. Prefer the earlier one on ties.
        if (lo > begin + 1 and scatterWorkMasked(mask, offsets, lo) >= target) {
            if (scatterWorkMasked(mask, offsets, lo) - target >= target - scatterWorkMasked(mask, offsets, lo - 1)) lo -= 1;
        }
        if (scatterWorkMasked(mask, offsets, lo) - base > target_peak) return false;
        cut.* = lo;
        begin = lo;
    }
    if (total - scatterWorkMasked(mask, offsets, begin) > target_peak) return false;
    ends[parts - 1] = n;
    return true;
}

test "scatter task balancing retains complete rows and rejects marginal gains" {
    var offsets: [8193]u64 = undefined;
    offsets[0] = 0;
    for (0..8192) |row| offsets[row + 1] = offsets[row] + @as(u64, if (row < 1024) 32 else 0);
    var ends: [8]usize = undefined;
    try std.testing.expect(balanceScatter(&offsets, &ends));
    var begin: usize = 0;
    var peak: u128 = 0;
    for (ends) |end| {
        try std.testing.expect(end > begin and end < offsets.len);
        peak = @max(peak, scatterWork(&offsets, end) - scatterWork(&offsets, begin));
        begin = end;
    }
    try std.testing.expectEqual(offsets.len - 1, begin);
    try std.testing.expect(peak <= 5120 + 32);

    // Uniform and tiny batches should retain ordinary equal-row ranges.
    for (&offsets, 0..) |*offset, i| offset.* = @as(u64, @intCast(i)) * 3;
    try std.testing.expect(!balanceScatter(&offsets, &ends));
    try std.testing.expect(!balanceScatter(offsets[0..65], &ends));
    try std.testing.expect(!balanceScatter(&offsets, ends[0..1]));
    try std.testing.expect(!balanceScatter(&.{}, &ends));

    // A single extremely expensive row cannot be split. The prefix model
    // must remain exact even when the last prefix would exceed u64.
    offsets[0] = 0;
    @memset(offsets[1..], std.math.maxInt(u64));
    try std.testing.expect(!balanceScatter(&offsets, &ends));
    try std.testing.expect(scatterWork(&offsets, offsets.len - 1) > std.math.maxInt(u64));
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

// A pair can share a prefix even when the two channel lengths differ.
// Pointer equality certifies the common index sequence. Each channel
// consumes only its own validated coefficients and remaining indices.
fn gatherNarrowPrefixPair(comptime fused: bool, comptime width: usize, a: Row, b: Row, input: [*]const f64, output: [*]f64) void {
    const Fragment = blocks.Fragment(width, 1);
    const left = Split.from(a);
    const right = Split.from(b);
    const left_count: usize = @intCast(a.count);
    const right_count: usize = @intCast(b.count);
    const common = @min(left_count, right_count);
    var sums = [2]Fragment{ Fragment.zero(width), Fragment.zero(width) };
    for (0..common) |i| {
        const index: usize = @intCast(left.indices[i]);
        Fragment.addShared(&sums, fused, .{ left.weights[i], right.weights[i] }, input + index * width);
    }
    inline for (.{ left, right }, .{ left_count, right_count }, 0..) |terms, count, j| {
        for (common..count) |i| {
            const index: usize = @intCast(terms.indices[i]);
            sums[j].add(fused, terms.weights[i], input + index * width);
        }
        sums[j].store(output + j * width);
    }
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
        if (stop == i + 1 and stop < list.len) {
            const next = list[stop];
            if (next.count != 0 and row.indices == next.indices) {
                switch (width) {
                    inline 1, 2, 4 => |fixed| {
                        gatherNarrowPrefixPair(fused, fixed, row, next, input.ptr, output.ptr + i * width);
                        i += 2;
                        continue;
                    },
                    else => {},
                }
            }
        }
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
            var group_count = groupSize(blocks.group_rows, stop - i);
            // A narrow panel needs only one vector per channel on AVX-512.
            // Four, five and seven channels can share the entire index
            // traversal without exceeding the register budget.
            if (comptime blocks.group_rows == blocks.wide_group) {
                if (width == 1 or width == 2 or width == 4 or width == 8) {
                    group_count = @min(stop - i, blocks.wide_group);
                    switch (group_count) {
                        inline 4, 5, 7 => |group| {
                            var sources: [group]Split = undefined;
                            inline for (&sources, 0..) |*src, j| src.* = Split.from(list[i + j]);
                            switch (width) {
                                inline 1, 2, 4, 8 => |fixed| reduce(fused, sources, @intCast(row.count), fixed, input.ptr, output.ptr + i * fixed),
                                else => unreachable,
                            }
                            i += group;
                            continue;
                        },
                        else => {},
                    }
                }
            }
            switch (group_count) {
                inline 1, 2, 3, 6, blocks.group_rows => |group| {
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

// Interleave independent CSR rows to expose two accumulation chains. The
// order of contributions within each row is unchanged, including duplicates
// and zero weights. Empty rows are left entirely untouched.
fn sameRowIndices(a: anytype, b: @TypeOf(a)) bool {
    if (@TypeOf(a) == CompactRow) {
        return a.len == b.len and std.mem.eql(u32, a.terms.indices[0..a.len], b.terms.indices[0..b.len]);
    }
    if (@TypeOf(a) == RunReduction) {
        if (a.len != b.len or a.terms.blocked != b.terms.blocked) return false;
        const count = if (a.terms.blocked) a.len / 8 else a.len;
        return std.mem.eql(u32, a.terms.indices[0..count], b.terms.indices[0..count]);
    }
    return sameIndices(a, b);
}

fn accumulateNarrow(comptime fused: bool, comptime width: usize, csr: anytype, input: [*]const f64, output: [*]f64, begin: usize, end: usize) void {
    const Fragment = blocks.Fragment(width, 1);
    var i = begin;
    while (i < end) {
        const row = rowSlice(csr, i);
        const out = output + i * width;
        if (row.len == 0) {
            i += 1;
            continue;
        }
        var left = Fragment.load(out, width);
        if (i + 1 < end) {
            const next = rowSlice(csr, i + 1);
            if (next.len != 0) {
                var right = Fragment.load(out + width, width);
                const common = @min(row.len, next.len);
                for (0..common) |j| {
                    const a = rowTerm(row, j);
                    const b = rowTerm(next, j);
                    left.add(fused, a.weight, input + @as(usize, @intCast(a.index)) * width);
                    right.add(fused, b.weight, input + @as(usize, @intCast(b.index)) * width);
                }
                for (common..row.len) |j| {
                    const a = rowTerm(row, j);
                    left.add(fused, a.weight, input + @as(usize, @intCast(a.index)) * width);
                }
                for (common..next.len) |j| {
                    const b = rowTerm(next, j);
                    right.add(fused, b.weight, input + @as(usize, @intCast(b.index)) * width);
                }
                left.store(out);
                right.store(out + width);
                i += 2;
                continue;
            }
        }
        for (0..row.len) |j| {
            const a = rowTerm(row, j);
            left.add(fused, a.weight, input + @as(usize, @intCast(a.index)) * width);
        }
        left.store(out);
        i += 1;
    }
}

fn accumulate(comptime fused: bool, csr: anytype, width: usize, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
    if (comptime @TypeOf(finish) == StoreOnly) {
        switch (width) {
            inline 1, 2, 4 => |fixed| return accumulateNarrow(fused, fixed, csr, input.ptr, output.ptr, begin, end),
            else => {},
        }
    }
    var i = begin;
    while (i < end) : (i += 1) {
        const row = rowSlice(csr, i);
        if (row.len == 0) {
            finish.empty(output[i * width ..][0..width], i * width);
            continue;
        }
        const out = output.ptr + i * width;
        if (fused and blocks.pair_updates and width >= 8 and row.len >= 4 and i + 1 < end) {
            const next = rowSlice(csr, i + 1);
            if (sameRowIndices(row, next)) {
                reduceWithStore(fused, .{ rowSource(row), rowSource(next) }, row.len, width, input.ptr, out, finish, i * width);
                i += 1;
                continue;
            }
        }
        reduceWithStore(fused, .{rowSource(row)}, row.len, width, input.ptr, out, finish, i * width);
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

/// Apply validated compact CSR to disjoint row intervals. The source arrays
/// must stay immutable through the call. Each output starts at its old value.
pub fn accumulateCompact(comptime fused: bool, csr: CompactCompressed, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
    accumulate(fused, csr, width, input, output, begin, end, StoreOnly{});
}

/// Same W8 continuation contract as accumulateContinuedW8.
pub fn accumulateCompactContinuedW8(comptime fused: bool, csr: CompactCompressed, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
    accumulate(fused, csr, 8, input, output, begin, end, finish);
}

/// General run CSR fallback for arbitrary widths, including W8 continuation.
pub fn accumulateRun(comptime fused: bool, csr: RunCompressed, width: usize, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
    accumulate(fused, csr, width, input, output, begin, end, finish);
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
    var in: [input_rows * max_width + 2]f64 align(16) = undefined;
    var storage: [output_rows * max_width + 2]f64 align(16) = undefined;
    for ([_]usize{ 2, 4, 8, 16, 5 }) |width| {
        @memset(&in, -777);
        const input = in[1..][0 .. input_rows * width];
        const output = storage[1..][0 .. output_rows * width];
        for (input, 0..) |*value, i|
            value.* = (@as(f64, @floatFromInt((i * 7) % 29)) - 14) / 11;
        input[0] = 1;
        input[width] = 1 + 0x1p-27;
        input[6 * width + @min(width - 1, 2)] = std.math.inf(f64);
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
            try std.testing.expectEqual(@as(f64, -777), in[0]);
            try std.testing.expectEqual(@as(f64, -777), in[input.len + 1]);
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
    var storage: [14]f64 align(16) = undefined;
    const output = storage[1..][0..12];
    try validate(.{ .accumulate = csr }, width, &input, output);
    inline for (.{ false, true }) |fused| {
        @memset(&storage, 0);
        applyValidated(fused, .{ .accumulate = csr }, width, &input, output, 0, 3);
        for (0..3) |row| for (0..width) |lane| {
            var expected: f64 = 0;
            for (terms[@intCast(csr.offsets[row])..@intCast(csr.offsets[row + 1])]) |term| {
                const value = input[@as(usize, @intCast(term.index)) * width + lane];
                expected = if (fused) @mulAdd(f64, term.weight, value, expected) else expected + term.weight * value;
            }
            try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(output[row * width + lane])));
        };
    }

    // The narrow path loads exactly two lanes even on AVX-512. Use
    // independent nonzero output values and retain negative zero in the
    // empty row. Both panels start eight bytes past a 16-byte boundary.
    const narrow = 2;
    const narrow_input_storage: [8]f64 align(16) = .{ -777, 1, 2, 1 + 0x1p-27, -2, -0.5, 9, -777 };
    const narrow_input = narrow_input_storage[1..7];
    const initial = [_]f64{ 0, 7, -0.0, 4, 5, 6 };
    const narrow_output = storage[1..7];
    try validate(.{ .accumulate = csr }, narrow, narrow_input, narrow_output);
    inline for (.{ false, true }) |fused| {
        @memset(&storage, -999);
        @memcpy(narrow_output, &initial);
        applyValidated(fused, .{ .accumulate = csr }, narrow, narrow_input, narrow_output, 1, 3);
        try std.testing.expectEqualSlices(f64, initial[0..2], narrow_output[0..2]);
        applyValidated(fused, .{ .accumulate = csr }, narrow, narrow_input, narrow_output, 0, 1);
        for (0..3) |row| for (0..narrow) |lane| {
            var expected = initial[row * narrow + lane];
            for (terms[@intCast(csr.offsets[row])..@intCast(csr.offsets[row + 1])]) |term| {
                const value = narrow_input[@as(usize, @intCast(term.index)) * narrow + lane];
                expected = if (fused) @mulAdd(f64, term.weight, value, expected) else expected + term.weight * value;
            }
            try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(narrow_output[row * narrow + lane])));
        };
        try std.testing.expectEqual(@as(f64, -999), storage[0]);
        try std.testing.expectEqual(@as(f64, -999), storage[narrow_output.len + 1]);
        try std.testing.expectEqual(@as(f64, -777), narrow_input_storage[0]);
        try std.testing.expectEqual(@as(f64, -777), narrow_input_storage[narrow_input.len + 1]);
    }
}

test "interleaved narrow CSR rows preserve each independent accumulation" {
    @setFloatMode(.strict);
    const offsets = [_]u64{ 0, 4, 6, 6, 7, 12, 12, 14, 18, 19 };
    const terms = [_]Entry{
        .{ .index = 0, .weight = -1 },
        .{ .index = 1, .weight = 1 - 0x1p-27 },
        .{ .index = 4, .weight = 0 },
        .{ .index = 1, .weight = 0.75 },
        .{ .index = 3, .weight = -0.125 },
        .{ .index = 2, .weight = 2 },
        .{ .index = 3, .weight = -0.0 },
        .{ .index = 3, .weight = 1 },
        .{ .index = 2, .weight = 0.25 },
        .{ .index = 0, .weight = -2 },
        .{ .index = 3, .weight = -1 },
        .{ .index = 0, .weight = 1.5 },
        .{ .index = 4, .weight = 0.5 },
        .{ .index = 4, .weight = 0 },
        .{ .index = 2, .weight = -2 },
        .{ .index = 0, .weight = 0.5 },
        .{ .index = 2, .weight = 2 },
        .{ .index = 1, .weight = -1 },
        .{ .index = 1, .weight = 0 },
    };
    const csr: Compressed = .{ .offsets = &offsets, .entries = &terms };
    const rows = offsets.len - 1;
    var in: [5 * 4 + 2]f64 align(16) = undefined;
    var storage: [rows * 4 + 2]f64 align(16) = undefined;
    var initial: [rows * 4]f64 = undefined;
    for ([_]usize{ 1, 2, 4 }) |width| {
        @memset(&in, -777);
        const input = in[1..][0 .. 5 * width];
        for (input, 0..) |*value, i|
            value.* = (@as(f64, @floatFromInt(i % 7)) - 3) / 5;
        input[0] = 1;
        input[width] = 1 + 0x1p-27;
        input[4 * width] = std.math.inf(f64);
        const output = storage[1..][0 .. rows * width];
        for (initial[0..output.len], 0..) |*value, i|
            value.* = if (i % 2 == 0) -0.0 else @as(f64, @floatFromInt(i)) / 9;
        try validate(.{ .accumulate = csr }, width, input, output);
        inline for (.{ false, true }) |fused| {
            // Every split point is legal. In particular, an odd task boundary
            // must not pair a row with a row owned by the next task.
            for (0..rows + 1) |cut| {
                @memset(&storage, -999);
                @memcpy(output, initial[0..output.len]);
                applyValidated(fused, .{ .accumulate = csr }, width, input, output, cut, rows);
                for (output[0 .. cut * width], initial[0 .. cut * width]) |actual, expected|
                    try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                applyValidated(fused, .{ .accumulate = csr }, width, input, output, 0, cut);
                for (0..rows) |row| for (0..width) |lane| {
                    var expected = initial[row * width + lane];
                    for (terms[@intCast(offsets[row])..@intCast(offsets[row + 1])]) |term| {
                        const value = input[@as(usize, @intCast(term.index)) * width + lane];
                        expected = if (fused) @mulAdd(f64, term.weight, value, expected) else expected + term.weight * value;
                    }
                    const actual = output[row * width + lane];
                    if (std.math.isNan(expected)) {
                        try std.testing.expect(std.math.isNan(actual));
                    } else {
                        try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                    }
                };
                try std.testing.expectEqual(@as(f64, -999), storage[0]);
                try std.testing.expectEqual(@as(f64, -999), storage[output.len + 1]);
                try std.testing.expectEqual(@as(f64, -777), in[0]);
                try std.testing.expectEqual(@as(f64, -777), in[input.len + 1]);
            }
        }
    }
}

test "compact CSR validates column and offset bounds" {
    const csr: CompactCompressed = .{ .offsets = &.{ 0, 2, 2, 3 }, .indices = &.{ 1, 0, 1 }, .weights = &.{ 1, -1, 2 } };
    try validateCompact(csr, 2, 3);
    try std.testing.expectError(error.InvalidArgument, validateCompact(csr, 1, 3));
    try std.testing.expectError(error.InvalidArgument, validateCompact(csr, 2, 2));
    var bad = csr;
    bad.offsets = &.{ 0, 3, 2, 3 };
    try std.testing.expectError(error.InvalidArgument, validateCompact(bad, 2, 3));
    bad.offsets = &.{ 0, 2, 2, 4 };
    try std.testing.expectError(error.InvalidArgument, validateCompact(bad, 2, 3));
    bad = csr;
    bad.weights = &.{ 1, -1 };
    try std.testing.expectError(error.InvalidArgument, validateCompact(bad, 2, 3));
    if (@bitSizeOf(usize) > 32) {
        bad = csr;
        bad.indices = &.{ 0, std.math.maxInt(u32), 1 };
        const limit: usize = @as(usize, std.math.maxInt(u32)) + 1;
        try validateCompact(bad, limit, 3);
        try std.testing.expectError(error.InvalidArgument, validateCompact(bad, limit - 1, 3));
        try std.testing.expectError(error.InvalidArgument, validateCompact(csr, limit + 1, 3));
    }
    const empty: CompactCompressed = .{ .offsets = &.{ 0, 0, 0 }, .indices = &.{}, .weights = &.{} };
    try validateCompact(empty, 0, 2);
    var output = [_]f64{ -0.0, 1, -1, 0.0 };
    const initial = output;
    accumulateCompact(false, empty, 2, &.{}, &output, 0, 2);
    for (initial, output) |a, b| try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
}

test "compact CSR preserves ordered terms and split ranges" {
    @setFloatMode(.strict);
    const offsets = [_]u64{ 0, 2, 2, 7, 11, 13, 17, 17, 18 };
    const indices = [_]u32{ 0, 1, 2, 0, 1, 2, 4, 0, 1, 2, 4, 3, 1, 0, 1, 2, 4, 4 };
    const weights = [_]f64{ -1, 1 - 0x1p-27, 0, -0.25, 0.75, -1, -0.0, 1, 2, -0.25, 0.25, -7, 0.75, -1, 1.25, 2, 3, 0 };
    const csr: CompactCompressed = .{ .offsets = &offsets, .indices = &indices, .weights = &weights };
    const nr = offsets.len - 1;
    const max_width = 32;
    var in: [5 * max_width]f64 = undefined;
    var initial: [nr * max_width]f64 = undefined;
    var guarded: [nr * max_width + 2]f64 = undefined;
    try validateCompact(csr, 5, nr);
    for ([_]usize{ 1, 2, 3, 4, 5, 8, 16, 19, 32 }) |width| {
        const x = in[0 .. 5 * width];
        const y = guarded[1..][0 .. nr * width];
        for (x, 0..) |*v, i| v.* = (@as(f64, @floatFromInt((i * 11) % 17)) - 8) / 11;
        x[0] = 1;
        x[width] = 1 + 0x1p-27;
        x[4 * width] = std.math.inf(f64);
        for (initial[0..y.len], 0..) |*v, i| {
            v.* = if (i % 2 == 0) -0.0 else @as(f64, @floatFromInt(i)) / 7;
        }
        inline for (.{ false, true }) |fused| {
            for (0..nr + 1) |cut| {
                @memset(&guarded, -999);
                @memcpy(y, initial[0..y.len]);
                accumulateCompact(fused, csr, width, x, y, cut, nr);
                for (0..cut * width) |i| try std.testing.expectEqual(@as(u64, @bitCast(initial[i])), @as(u64, @bitCast(y[i])));
                accumulateCompact(fused, csr, width, x, y, 0, cut);
                for (0..nr) |row| for (0..width) |lane| {
                    var expected = initial[row * width + lane];
                    for (@as(usize, @intCast(offsets[row]))..@as(usize, @intCast(offsets[row + 1]))) |term| {
                        const value = x[@as(usize, indices[term]) * width + lane];
                        const weight = weights[term];
                        expected = if (fused) @mulAdd(f64, weight, value, expected) else expected + weight * value;
                    }
                    const actual = y[row * width + lane];
                    if (std.math.isNan(expected)) {
                        try std.testing.expect(std.math.isNan(actual));
                    } else {
                        try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                    }
                };
                try std.testing.expectEqual(@as(f64, -999), guarded[0]);
                try std.testing.expectEqual(@as(f64, -999), guarded[y.len + 1]);
            }
        }
    }
}

test "two and three gather channels share exactly the common index span" {
    @setFloatMode(.strict);
    const indices = [_]i64{ 0, 1, 4, 2, 0, 3 };
    const independent = [_]i64{ 0, 1, 4, 3, 1, 2 };
    // The sequence exercises two/three equal-length groups, shorter and
    // longer shared prefixes, distinct storage, and explicit empty rows.
    const rows = 15;
    var weights: [rows][indices.len]f64 = undefined;
    var list: [rows]Row = undefined;
    for (&list, &weights, 0..) |*row, *terms, i| {
        for (terms, 0..) |*weight, j|
            weight.* = (@as(f64, @floatFromInt((i * 17 + j * 7) % 23)) - 11) / 9;
        row.* = switch (i) {
            0, 1 => try Row.init(&indices, terms[0..6]),
            2, 3, 4 => try Row.init(&indices, terms[0..4]),
            5, 9, 11 => try Row.init(&indices, terms[0..2]),
            6, 8, 10 => try Row.init(&indices, terms[0..5]),
            7, 13 => try Row.init(&independent, terms[0..5]),
            12 => .{ .indices = null, .weights = null, .count = 0 },
            else => try Row.init(&indices, terms[0..6]),
        };
    }
    weights[0][0..2].* = .{ -1, 1 - 0x1p-27 };
    var in: [5 * 4 + 2]f64 align(16) = undefined;
    var storage: [rows * 4 + 2]f64 align(16) = undefined;
    for ([_]usize{ 1, 2, 4 }) |width| {
        @memset(&in, -777);
        const input = in[1..][0 .. 5 * width];
        for (input, 0..) |*value, i|
            value.* = (@as(f64, @floatFromInt(i % 7)) - 3) / 5;
        input[0] = 1;
        input[width] = 1 + 0x1p-27;
        input[4 * width] = std.math.inf(f64);
        const output = storage[1..][0 .. rows * width];
        try validate(.{ .gather = &list }, width, input, output);
        inline for (.{ false, true }) |fused| {
            for (0..rows + 1) |cut| {
                @memset(&storage, -999);
                applyValidated(fused, .{ .gather = &list }, width, input, output, cut, rows);
                for (output[0 .. cut * width]) |actual| try std.testing.expectEqual(@as(f64, -999), actual);
                applyValidated(fused, .{ .gather = &list }, width, input, output, 0, cut);
                for (&list, 0..) |row, i| for (0..width) |lane| {
                    var expected: f64 = 0;
                    if (row.count != 0) {
                        const terms = Split.from(row);
                        for (0..@as(usize, @intCast(row.count))) |j| {
                            const value = input[@as(usize, @intCast(terms.indices[j])) * width + lane];
                            expected = if (fused) @mulAdd(f64, terms.weights[j], value, expected) else expected + terms.weights[j] * value;
                        }
                    }
                    const actual = output[i * width + lane];
                    if (std.math.isNan(expected)) {
                        try std.testing.expect(std.math.isNan(actual));
                    } else {
                        try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                    }
                };
                try std.testing.expectEqual(@as(f64, -999), storage[0]);
                try std.testing.expectEqual(@as(f64, -999), storage[output.len + 1]);
                try std.testing.expectEqual(@as(f64, -777), in[0]);
                try std.testing.expectEqual(@as(f64, -777), in[input.len + 1]);
            }
        }
    }
}

test "narrow gather preserves shared groups and arbitrary range cuts" {
    @setFloatMode(.strict);
    const inputs = 37;
    const rows = 23;
    const terms = 29;
    const max_width = 8;
    var shared: [terms]i64 = undefined;
    var separate: [terms]i64 = undefined;
    for (&shared, &separate, 0..) |*a, *b, j| {
        a.* = @intCast((j * 11) % inputs);
        b.* = @intCast((j * 7 + 3) % inputs);
    }
    shared[0..4].* = .{ 0, 1, 0, inputs - 1 };
    var weights: [rows][terms]f64 = undefined;
    var list: [rows]Row = undefined;
    for (&list, &weights, 0..) |*row, *beta, i| {
        for (beta, 0..) |*w, j|
            w.* = (@as(f64, @floatFromInt((i * 5 + j * 13) % 17)) - 8) / 11;
        beta[0..4].* = .{ -1, 1 - 0x1p-27, -0.0, 0.0 };
        row.* = switch (i) {
            0...6 => try Row.init(&shared, beta), // seven equal channels
            7...11 => try Row.init(&shared, beta[0 .. terms - 1]), // five
            12...15 => try Row.init(&separate, beta), // four
            16 => try Row.init(&shared, beta[0..3]),
            17 => try Row.init(&shared, beta[0..5]), // unequal shared prefix
            18 => .{ .indices = null, .weights = null, .count = 0 },
            else => try Row.init(&shared, beta), // another four
        };
    }
    var in: [inputs * max_width + 2]f64 align(64) = undefined;
    var storage: [rows * max_width + 2]f64 align(64) = undefined;
    for ([_]usize{ 1, 2, 4, 8, 5 }) |width| {
        @memset(&in, -777);
        const input = in[1..][0 .. inputs * width];
        const output = storage[1..][0 .. rows * width];
        for (input, 0..) |*value, i|
            value.* = (@as(f64, @floatFromInt((i * 7) % 43)) - 21) / 19;
        input[0] = 1;
        input[width] = 1 + 0x1p-27;
        try validate(.{ .gather = &list }, width, input, output);
        for ([_]bool{ false, true }) |nonfinite| {
            if (nonfinite) input[(inputs - 1) * width] = std.math.inf(f64);
            inline for (.{ false, true }) |fused| {
                // Include intact groups, and every possible boundary inside
                // one as a separate invocation in reverse output order.
                for (0..rows + 1) |cut| {
                    @memset(&storage, -999);
                    applyValidated(fused, .{ .gather = &list }, width, input, output, cut, rows);
                    applyValidated(fused, .{ .gather = &list }, width, input, output, 0, cut);
                    for (&list, 0..) |row, i| for (0..width) |lane| {
                        var expected: f64 = 0;
                        if (row.count != 0) {
                            const source = Split.from(row);
                            for (0..@as(usize, @intCast(row.count))) |j| {
                                const x = input[@as(usize, @intCast(source.indices[j])) * width + lane];
                                const w = source.weights[j];
                                expected = if (fused) @mulAdd(f64, w, x, expected) else expected + w * x;
                            }
                        }
                        const actual = output[i * width + lane];
                        if (std.math.isNan(expected))
                            try std.testing.expect(std.math.isNan(actual))
                        else
                            try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                    };
                    try std.testing.expectEqual(@as(f64, -999), storage[0]);
                    try std.testing.expectEqual(@as(f64, -999), storage[output.len + 1]);
                    try std.testing.expectEqual(@as(f64, -777), in[0]);
                    try std.testing.expectEqual(@as(f64, -777), in[input.len + 1]);
                }
            }
        }
    }
}

test "run CSR rejects malformed token counts and overflowing final base" {
    const valid: RunCompressed = .{ .offsets = &.{ 0, 8, 8, 9 }, .index_offsets = &.{ 0, 1, 1, 2 }, .indices = &.{ 1, 8 }, .weights = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 } };
    try validateRun(valid, 9, 3);
    const empty: RunCompressed = .{ .offsets = &.{ 0, 0 }, .index_offsets = &.{ 0, 0 }, .indices = &.{}, .weights = &.{} };
    try validateRun(empty, 0, 1);
    var bad = valid;
    bad.index_offsets = &.{ 0, 2, 1, 2 };
    try std.testing.expectError(error.InvalidArgument, validateRun(bad, 9, 3));
    bad = valid;
    bad.offsets = &.{ 0, 7, 8, 9 };
    try std.testing.expectError(error.InvalidArgument, validateRun(bad, 9, 3));
    bad = valid;
    bad.indices = &.{ 2, 8 };
    try std.testing.expectError(error.InvalidArgument, validateRun(bad, 9, 3));
    if (@sizeOf(usize) > 4) {
        const cap: usize = @as(usize, std.math.maxInt(u32)) + 1;
        bad.indices = &.{ std.math.maxInt(u32) - 7, std.math.maxInt(u32) };
        try validateRun(bad, cap, 3);
        bad.indices = &.{ std.math.maxInt(u32) - 6, 0 };
        try std.testing.expectError(error.InvalidArgument, validateRun(bad, cap, 3));
    }
}
