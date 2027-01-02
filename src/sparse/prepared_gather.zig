// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Immutable, ordered gather panels in caller-owned storage. Adjacent rows
//! with a shared index span are packed point-major: one index followed by
//! the weights for each output row, stored in separate contiguous arrays.
//! Groups with identical weight bits can share storage even when they
//! reference different input rows. Exactly translated index sequences
//! share a normalized span plus their individual nonnegative origin.
const std = @import("std");
const indexed = @import("indexed_rows.zig");
const storage_math = @import("../numerics/storage.zig");

pub const Error = indexed.Error;

const Group = struct {
    row_end: usize align(8),
    index_start: usize align(8),
    index_count: usize align(8),
    origin: usize align(8),
    weight_start: usize align(8),
};

// A deterministic spatial order is built once, in the same retained lease
// as the packed rows. Ties retain the original group order.
const ScheduleEntry = struct {
    key: usize align(8),
    group: usize align(8),

    fn lessThan(_: void, a: ScheduleEntry, b: ScheduleEntry) bool {
        return a.key < b.key or (a.key == b.key and a.group < b.group);
    }
};

const spatial_min_groups = 128;

fn spatialKey(indices: []const i64, input_rows: usize) usize {
    // The measured input extent bounds every intermediate below i64's
    // limit. Unwrap relative to one support point, then bisect its span.
    const period: i64 = @intCast(input_rows);
    const half = @divTrunc(period, 2);
    const origin = indices[0];
    var lo: i64 = 0;
    var hi: i64 = 0;
    for (indices[1..]) |index| {
        var offset = index - origin;
        if (offset > half) offset -= period;
        if (offset < -half) offset += period;
        lo = @min(lo, offset);
        hi = @max(hi, offset);
    }
    return @intCast(@mod(origin + lo + @divTrunc(hi - lo, 2), period));
}

const IndexKind = enum {
    compact,
    full,

    fn choose(input_rows: usize) IndexKind {
        return if (input_rows == 0 or input_rows - 1 <= std.math.maxInt(u32)) .compact else .full;
    }

    fn Element(comptime self: IndexKind) type {
        return switch (self) {
            .compact => u32,
            .full => u64,
        };
    }

    fn byteSize(self: IndexKind) usize {
        return switch (self) {
            .compact => @sizeOf(u32),
            .full => @sizeOf(u64),
        };
    }
};

const Indices = union(IndexKind) {
    compact: []const u32,
    full: []const u64,
};

pub const Layout = struct {
    bytes: usize,
    input_rows: usize,
    output_rows: usize,
    groups: usize,
    group_bytes: usize,
    index_count: usize,
    index_end_bytes: usize,
    weights_end_bytes: usize,
    index_kind: IndexKind,
};

fn add(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch error.ExtentOverflow;
}

fn byteLength(n: usize, size: usize) Error!usize {
    return storage_math.byteLength(n, size) catch error.ExtentOverflow;
}

fn layoutFor(input_rows: usize, output_rows: usize, groups: usize, indices: usize, weights: usize, spatial: bool) Error!Layout {
    const kind = IndexKind.choose(input_rows);
    const group_bytes = try byteLength(groups, @sizeOf(Group));
    const index_bytes = try byteLength(indices, kind.byteSize());
    const index_end = try add(group_bytes, index_bytes);
    const index_end_bytes = (try add(index_end, 7)) & ~@as(usize, 7);
    const weights_end_bytes = try add(index_end_bytes, try byteLength(weights, @sizeOf(f64)));
    const bytes = if (spatial) try add(weights_end_bytes, try byteLength(groups, @sizeOf(ScheduleEntry))) else weights_end_bytes;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    return .{
        .bytes = bytes,
        .input_rows = input_rows,
        .output_rows = output_rows,
        .groups = groups,
        .group_bytes = group_bytes,
        .index_count = indices,
        .index_end_bytes = index_end_bytes,
        .weights_end_bytes = weights_end_bytes,
        .index_kind = kind,
    };
}

fn sourceRange(comptime T: type, pointer: ?[*]align(1) const T, count: usize) Error!storage_math.ByteRange {
    const bytes = try byteLength(count, @sizeOf(T));
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    if (count == 0) return .{ .start = 0, .end = 0 };
    const addr = @intFromPtr(pointer orelse return error.InvalidArgument);
    if (addr % @alignOf(T) != 0) return error.InvalidArgument;
    return storage_math.byteRange(addr, bytes) catch error.ExtentOverflow;
}

/// Only share exact index spans. Unequal prefixes, nonadjacent rows, and
/// independently stored index arrays can still use singleton groups.
fn groupSize(list: []const indexed.Row) usize {
    const head = list[0];
    var n: usize = 1;
    while (n < @min(8, list.len)) : (n += 1) {
        const row = list[n];
        if (head.count != row.count or (head.count != 0 and head.indices != row.indices)) break;
    }
    return if (n >= 8) 8 else if (n >= 4) 4 else 1;
}

// Six candidates per set in a fixed 12 KiB table. Measurement stores row
// ordinals. Packing stores group ordinals so that weight offsets stay usize.
// Both passes probe identical keys and compare the full original bit patterns.
const WeightCache = struct {
    const ways = 6;
    const Set = [ways]u32;
    sets: [512]Set = @splat(@splat(0)),

    fn lookup(self: *WeightCache, list: []const indexed.Row, first: usize, channels: usize, count: usize, packed_groups: ?[]const Group) ?usize {
        if (count < 8 or first >= std.math.maxInt(u32)) return null;
        var samples: [42]u64 = undefined;
        samples[0] = count;
        samples[1] = channels;
        const at = [_]usize{ 0, count / 4, count / 2, count - 1 - count / 4, count - 1 };
        for (0..channels) |j| {
            const values: [*]const f64 = @alignCast(list[first + j].weights.?);
            inline for (at, 0..) |k, s| samples[2 + j * at.len + s] = @bitCast(values[k]);
        }
        const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(samples[0 .. 2 + channels * at.len]));
        const set = &self.sets[hash % self.sets.len];
        for (set) |token| {
            if (token == 0) break;
            const index: usize = token - 1;
            const old = if (packed_groups) |groups|
                (if (index == 0) 0 else groups[index - 1].row_end)
            else
                index;
            if (list[old].count != count or groupSize(list[old..]) != channels) continue;
            for (0..channels) |j| {
                const a: [*]const f64 = @alignCast(list[first + j].weights.?);
                const b: [*]const f64 = @alignCast(list[old + j].weights.?);
                if (a != b and !std.mem.eql(u8, std.mem.sliceAsBytes(a[0..count]), std.mem.sliceAsBytes(b[0..count]))) break;
            } else return if (packed_groups) |groups| groups[index].weight_start else 0;
        }
        std.mem.copyBackwards(u32, set[1..], set[0 .. ways - 1]);
        set[0] = @intCast(1 + if (packed_groups) |groups| groups.len else first);
        return null;
    }
};

// Keep a bounded cache of normalized sequences. Sampled differences only
// select a candidate: compare every ordered index before reusing storage.
const IndexCache = struct {
    const Entry = struct {
        hash: u64,
        first: usize,
        count: usize,
        head_offset: i64,
        packed_start: usize,
    };

    const Match = struct {
        origin: usize,
        offset: ?usize,
    };

    entries: [256]?Entry = @splat(null),

    fn lookup(self: *IndexCache, list: []const indexed.Row, first: usize, count: usize, packed_start: usize) Match {
        if (count < 16) return .{ .origin = 0, .offset = null };
        const values: [*]const i64 = @alignCast(list[first].indices.?);
        const head = values[0];
        const samples = [_]u64{ count, @bitCast(values[count / 4] - head), @bitCast(values[count / 2] - head), @bitCast(values[count - 1] - head) };
        const hash = std.hash.Wyhash.hash(0, std.mem.asBytes(&samples));
        const slot = &self.entries[hash % self.entries.len];
        if (slot.*) |entry| {
            if (entry.hash == hash and entry.count == count) {
                const old: [*]const i64 = @alignCast(list[entry.first].indices.?);
                for (values[0..count], old[0..count]) |a, b| {
                    if (a - head != b - old[0]) break;
                } else return .{ .origin = @intCast(head - entry.head_offset), .offset = entry.packed_start };
            }
        }
        var minimum = head;
        for (values[1..count]) |value| minimum = @min(minimum, value);
        slot.* = .{
            .hash = hash,
            .first = first,
            .count = count,
            .head_offset = head - minimum,
            .packed_start = packed_start,
        };
        return .{ .origin = @intCast(minimum), .offset = null };
    }
};

/// Check all index spans and output counts before measuring storage. A
/// nonempty source pointer must refer to count readable elements, which
/// remain immutable until pack returns. No source value is rounded or sorted.
// The snapshot may be prepared by a different ISA tier from execution.
// Skip spatial storage entirely on other architectures and on inputs too
// small to use it even for the widest supported group.
const min_spatial_bytes = 16 * 1024 * 1024;
fn allowSpatialPacking(input_rows: usize) bool {
    return cpu.arch == .x86_64 and input_rows >= min_spatial_bytes / (32 * @sizeOf(f64));
}

pub fn measure(list: []const indexed.Row, input_rows: usize) Error!Layout {
    return measureLayout(list, input_rows, allowSpatialPacking(input_rows));
}

fn measureLayout(list: []const indexed.Row, input_rows: usize, allow_spatial: bool) Error!Layout {
    const max_rows = std.math.maxInt(isize) / @sizeOf(f64);
    if (input_rows > max_rows or list.len > max_rows) return error.ExtentOverflow;
    try validateSource(list, input_rows);

    var groups: usize = 0;
    var indices: usize = 0;
    var weights: usize = 0;
    var cache: WeightCache = .{};
    var index_cache: IndexCache = .{};
    var first: usize = 0;
    var spatial = allow_spatial;
    while (first < list.len) {
        const n = groupSize(list[first..]);
        const count: usize = @intCast(list[first].count);
        groups = try add(groups, 1);
        spatial = spatial and n == 8 and count >= 8;
        if (index_cache.lookup(list, first, count, indices).offset == null)
            indices = try add(indices, count);
        if (cache.lookup(list, first, n, count, null) == null)
            weights = try add(weights, try byteLength(count, n));
        first += n;
    }
    return layoutFor(input_rows, list.len, groups, indices, weights, spatial and groups >= spatial_min_groups);
}

fn validateSource(list: []const indexed.Row, input_rows: usize) Error!void {
    var previous: ?[*]align(1) const i64 = null;
    var checked: usize = 0;
    for (list) |row| {
        const count = std.math.cast(usize, row.count) orelse return error.ExtentOverflow;
        if (count == 0) continue;
        _ = try sourceRange(i64, row.indices, count);
        _ = try sourceRange(f64, row.weights, count);
        if (row.indices != previous) checked = 0;
        previous = row.indices;
        if (count <= checked) continue;
        const indices: [*]const i64 = @alignCast(row.indices.?);
        for (indices[checked..count]) |index| {
            if (index < 0 or @as(u64, @intCast(index)) >= input_rows) return error.InvalidArgument;
        }
        checked = count;
    }
}

/// A borrowed plan retains no index or weight copies. Two ranges per row
/// plus the descriptor table suffice, regardless of shared source storage.
pub fn measureBorrowed(list: []const indexed.Row, input_rows: usize) Error!usize {
    try validateSource(list, input_rows);
    return byteLength(try add(try byteLength(list.len, 2), 1), @sizeOf(storage_math.ByteRange));
}

const Borrowed = struct {
    list: []const indexed.Row,
    // Nonempty disjoint half-open intervals sorted by increasing address.
    ranges: []const storage_math.ByteRange,
    task_ends: []const usize,

    fn lessThan(_: void, a: storage_math.ByteRange, b: storage_math.ByteRange) bool {
        return a.start < b.start;
    }

    fn build(list: []const indexed.Row, storage: []storage_math.ByteRange, ends: []usize) Borrowed {
        var n: usize = 0;
        if (list.len != 0) {
            storage[n] = storage_math.byteRange(@intFromPtr(list.ptr), @sizeOf(indexed.Row) * list.len) catch unreachable;
            n += 1;
        }
        for (list) |row| {
            const count: usize = @intCast(row.count);
            if (count == 0) continue;
            storage[n] = sourceRange(i64, row.indices, count) catch unreachable;
            storage[n + 1] = sourceRange(f64, row.weights, count) catch unreachable;
            n += 2;
        }
        std.mem.sortUnstable(storage_math.ByteRange, storage[0..n], {}, lessThan);
        var merged: usize = 0;
        for (storage[0..n]) |range| {
            if (merged != 0 and range.start <= storage[merged - 1].end) {
                storage[merged - 1].end = @max(storage[merged - 1].end, range.end);
            } else {
                storage[merged] = range;
                merged += 1;
            }
        }
        fillTaskEnds(list, ends);
        return .{ .list = list, .ranges = storage[0..merged], .task_ends = ends };
    }

    fn fillTaskEnds(list: []const indexed.Row, ends: []usize) void {
        if (ends.len == 0 or indexed.balanceGather(list, ends)) return;
        var begin: usize = 0;
        for (ends, 0..) |*end, i| {
            begin += list.len / ends.len + @intFromBool(i < list.len % ends.len);
            end.* = begin;
        }
    }

    /// Search exact intervals, allowing writable storage in gaps between
    /// independent source allocations. This visits no row descriptors.
    fn overlaps(self: Borrowed, writer: storage_math.ByteRange) bool {
        if (writer.start == writer.end) return false;
        var lo: usize = 0;
        var hi = self.ranges.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.ranges[mid].end <= writer.start) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo < self.ranges.len and storage_math.overlaps(self.ranges[lo], writer);
    }
};

/// The source and storage ranges must already have been validated and
/// excluded from one another. Both remain live until release of the plan.
pub fn fromValidatedBorrowed(input_rows: usize, list: []const indexed.Row, storage: []align(8) u8, parts: usize) Snapshot {
    const ranges_bytes = storage.len - parts * @sizeOf(usize);
    return .{
        .input_rows = input_rows,
        .output_rows = list.len,
        .groups = &.{},
        .indices = .{ .full = &.{} },
        .weights = &.{},
        .borrowed = Borrowed.build(list, region(storage_math.ByteRange, storage[0..ranges_bytes]), region(usize, storage[ranges_bytes..])),
    };
}

fn region(comptime T: type, bytes: []u8) []T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(bytes)));
}

/// The immutable result borrows only caller-provided storage. Validate the
/// same source that was measured, its metadata, and all storage ranges before
/// writing any byte. Source spans may share each other.
pub fn pack(layout: Layout, list: []const indexed.Row, storage: []align(8) u8) Error!Snapshot {
    return packLayout(layout, list, storage, allowSpatialPacking(layout.input_rows));
}

fn packLayout(layout: Layout, list: []const indexed.Row, storage: []align(8) u8, allow_spatial: bool) Error!Snapshot {
    if (storage.len != layout.bytes) return error.InvalidArgument;
    const actual = try measureLayout(list, layout.input_rows, allow_spatial);
    if (!std.meta.eql(actual, layout)) return error.InvalidArgument;

    const dest = storage_math.byteRange(@intFromPtr(storage.ptr), storage.len) catch return error.ExtentOverflow;
    const descriptors = storage_math.byteRange(@intFromPtr(list.ptr), try byteLength(list.len, @sizeOf(indexed.Row))) catch return error.ExtentOverflow;
    if (storage_math.overlaps(dest, descriptors)) return error.Aliasing;
    for (list) |row| {
        const count: usize = @intCast(row.count);
        if (storage_math.overlaps(dest, try sourceRange(i64, row.indices, count)) or
            storage_math.overlaps(dest, try sourceRange(f64, row.weights, count)))
            return error.Aliasing;
    }
    return switch (layout.index_kind) {
        inline else => |kind| packIndices(kind, layout, list, storage),
    };
}

fn packIndices(comptime kind: IndexKind, layout: Layout, list: []const indexed.Row, storage: []align(8) u8) Snapshot {
    const groups = region(Group, storage[0..layout.group_bytes]);
    const index_end = layout.group_bytes + layout.index_count * @sizeOf(kind.Element());
    const indices = region(kind.Element(), storage[layout.group_bytes..index_end]);
    @memset(storage[index_end..layout.index_end_bytes], 0);
    const weights = region(f64, storage[layout.index_end_bytes..layout.weights_end_bytes]);
    const schedule = region(ScheduleEntry, storage[layout.weights_end_bytes..]);

    var row: usize = 0;
    var index_position: usize = 0;
    var weight_position: usize = 0;
    var cache: WeightCache = .{};
    var index_cache: IndexCache = .{};
    if (groups.len != 0) @memset(storage[0..layout.group_bytes], 0);
    for (groups, 0..) |*group, g| {
        const n = groupSize(list[row..]);
        const count: usize = @intCast(list[row].count);
        const reused = cache.lookup(list, row, n, count, groups[0..g]);
        const weight_start = reused orelse weight_position;
        const pattern = index_cache.lookup(list, row, count, index_position);
        const index_start = pattern.offset orelse index_position;
        if (count != 0) {
            if (pattern.offset == null) {
                const source: [*]const i64 = @alignCast(list[row].indices.?);
                const origin: i64 = @intCast(pattern.origin);
                for (indices[index_position..][0..count], source[0..count]) |*index, value| index.* = @intCast(value - origin);
            }
            if (reused == null) for (0..count) |term| {
                for (0..n) |j| {
                    const row_weights: [*]const f64 = @alignCast(list[row + j].weights.?);
                    weights[weight_start + term * n + j] = row_weights[term];
                }
            };
        }
        if (schedule.len != 0) {
            const source: [*]const i64 = @alignCast(list[row].indices.?);
            schedule[g] = .{ .key = spatialKey(source[0..count], layout.input_rows), .group = g };
        }
        row += n;
        if (pattern.offset == null) index_position += count;
        if (reused == null) weight_position += count * n;
        group.* = .{
            .row_end = row,
            .index_start = index_start,
            .index_count = count,
            .origin = pattern.origin,
            .weight_start = weight_start,
        };
    }
    std.mem.sortUnstable(ScheduleEntry, schedule, {}, ScheduleEntry.lessThan);
    return .{
        .input_rows = layout.input_rows,
        .output_rows = layout.output_rows,
        .groups = groups,
        .indices = @unionInit(Indices, @tagName(kind), indices),
        .weights = weights,
        .schedule = schedule,
    };
}

const cpu = @import("builtin").target.cpu;
const wide = cpu.arch == .x86_64 and std.Target.x86.featureSetHas(cpu.features, .avx512f);
const lanes = @min(8, std.simd.suggestVectorLength(f64) orelse 1);
const prefetch_distance = if (wide) 24 else 16;

fn madd(comptime fused: bool, comptime V: type, weight: V, value: V, sum: V) V {
    @setFloatMode(.strict);
    return if (fused) @mulAdd(V, weight, value, sum) else weight * value + sum;
}

inline fn forward(comptime fixed_width: ?usize, comptime fused: bool, comptime channels: usize, comptime vector_lanes: usize, comptime vectors: usize, indices: anytype, weights: [*]const f64, stride: usize, first: usize, input: [*]const f64, output: [*]f64) void {
    forwardRange(fixed_width, fused, channels, vector_lanes, vectors, indices, weights, stride, first, 0, indices.len, input, output);
}

// Only the wide, two-pass kernel resumes partial sums. Keep the other
// instantiations identical to full reductions from positive zero.
fn forwardRange(comptime fixed_width: ?usize, comptime fused: bool, comptime channels: usize, comptime vector_lanes: usize, comptime vectors: usize, indices: anytype, weights: [*]const f64, stride: usize, first: usize, begin: usize, end: usize, input: [*]const f64, output: [*]f64) void {
    @setFloatMode(.strict);
    const width = fixed_width orelse stride;
    const distance = if (fixed_width != null) 8 else prefetch_distance;
    const V = @Vector(vector_lanes, f64);
    var sums: [channels][vectors]V = @splat(@splat(@splat(0)));
    if (fixed_width == 32 and begin != 0) {
        inline for (0..channels) |j| {
            inline for (0..vectors) |v| sums[j][v] = output[j * width + first + v * vector_lanes ..][0..vector_lanes].*;
        }
    }
    for (indices[begin..end], begin..) |index, k| {
        if (indices.len - k > distance) {
            const ahead = input + @as(usize, @intCast(indices[k + distance])) * width + first;
            @prefetch(ahead, .{});
            if (fixed_width != null and vector_lanes * vectors > 8) @prefetch(ahead + 8, .{});
        }
        const values = input + @as(usize, @intCast(index)) * width + first;
        const beta = weights + k * channels;
        inline for (0..vectors) |v| {
            const value: V = values[v * vector_lanes ..][0..vector_lanes].*;
            inline for (0..channels) |j| sums[j][v] = madd(fused, V, @splat(beta[j]), value, sums[j][v]);
        }
    }
    inline for (0..channels) |j| {
        inline for (0..vectors) |v| output[j * width + first + v * vector_lanes ..][0..vector_lanes].* = sums[j][v];
    }
}

// Consume both halves while the same input rows and coefficients are
// still in L1. Each half keeps the original per-lane accumulation order.
fn forwardWide(comptime fused: bool, indices: anytype, weights: [*]const f64, input: [*]const f64, output: [*]f64) void {
    const chunk = 64;
    if (indices.len < 2 * chunk) {
        inline for (.{ 0, 16 }) |first|
            forward(32, fused, 8, 8, 2, indices, weights, 32, first, input, output);
        return;
    }
    var begin: usize = 0;
    while (begin < indices.len) {
        const end = begin + @min(chunk, indices.len - begin);
        inline for (.{ 0, 16 }) |first|
            forwardRange(32, fused, 8, 8, 2, indices, weights, 32, first, begin, end, input, output);
        begin = end;
    }
}

/// SIMD lanes run across the shared weights when there are few RHSs.
/// Every lane still accumulates the original row's terms in original order.
fn reverse(comptime fused: bool, comptime channels: usize, comptime width: usize, indices: anytype, weights: [*]const f64, input: [*]const f64, output: [*]f64) void {
    @setFloatMode(.strict);
    const vector_lanes = @min(lanes, channels);
    const vectors = channels / vector_lanes;
    const V = @Vector(vector_lanes, f64);
    var sums: [width][vectors]V = @splat(@splat(@splat(0)));
    for (indices, 0..) |index, k| {
        if (indices.len - k > prefetch_distance)
            @prefetch(input + @as(usize, @intCast(indices[k + prefetch_distance])) * width, .{});
        const values = input + @as(usize, @intCast(index)) * width;
        const beta = weights + k * channels;
        inline for (0..vectors) |v| {
            const w: V = beta[v * vector_lanes ..][0..vector_lanes].*;
            inline for (0..width) |j| sums[j][v] = madd(fused, V, w, @splat(values[j]), sums[j][v]);
        }
    }
    inline for (0..vectors) |v| {
        inline for (0..vector_lanes) |i| {
            inline for (0..width) |j| output[(v * vector_lanes + i) * width + j] = sums[j][v][i];
        }
    }
}

// Adjacent groups with the exact same packed eight-channel weights can
// share their loads across multiple independent input spans. Each register
// still accumulates one original row's terms in its original order.
fn forwardShared(comptime fused: bool, comptime width: usize, comptime groups: usize, comptime same_indices: bool, spans: anytype, weights: [*]const f64, count: usize, first: usize, bases: [groups][*]const f64, output: anytype) void {
    const V = @Vector(8, f64);
    const Sums = [groups][8]V;
    const Inner = struct {
        inline fn update(sums: *Sums, all: @TypeOf(spans), beta: [*]const f64, k: usize, col: usize, x: [groups][*]const f64) void {
            @setFloatMode(.strict);
            var values: [groups]V = undefined;
            inline for (0..groups) |g| {
                const span = if (same_indices) all[0] else all[g];
                const i = @as(usize, @intCast(span[k])) * width + col;
                values[g] = x[g][i..][0..8].*;
            }
            inline for (0..8) |j| {
                const w: V = @splat(beta[k * 8 + j]);
                inline for (0..groups) |g| sums[g][j] = madd(fused, V, w, values[g], sums[g][j]);
            }
        }
    };
    const distance = 12;
    const limit = count -| distance;
    var sums: Sums = @splat(@splat(@splat(0)));
    var k: usize = 0;
    while (k < limit) : (k += 1) {
        inline for (0..groups) |g| {
            const span = if (same_indices) spans[0] else spans[g];
            @prefetch(bases[g] + @as(usize, @intCast(span[k + distance])) * width + first, .{});
        }
        Inner.update(&sums, spans, weights, k, first, bases);
    }
    while (k < count) : (k += 1)
        Inner.update(&sums, spans, weights, k, first, bases);
    inline for (0..groups) |g| {
        const dest = if (@TypeOf(output) == [*]f64) output + g * 8 * width else output[g];
        inline for (0..8) |j| dest[j * width + first ..][0..8].* = sums[g][j];
    }
}

// At sixteen columns, sharing weights across two groups traverses
// each index span twice. Restrict that tradeoff to input panels large
// enough for reduced weight and address traffic to matter. The eight
// column kernel shares weights in a single traversal.
const large_panel_rows = (32 * 1024 * 1024) / (16 * @sizeOf(f64));

fn sharedGroupLimit(width: usize, input_rows: usize) usize {
    return switch (width) {
        8 => 3,
        16 => if (input_rows >= large_panel_rows) 2 else 1,
        else => 1,
    };
}

/// A shared streaming engine can slow down the following stencil when
/// several workers use it. Keep it for single-task, memory-sized panels.
/// Check again in the worker to cover explicitly specialized builds.
pub fn prefersStreaming(width: usize, input_rows: usize, single_task: bool) bool {
    return single_task and (width == 8 or width == 16) and
        input_rows >= min_spatial_bytes / (width * @sizeOf(f64));
}

fn executeGroup(comptime fused: bool, comptime channels: usize, single_stream: bool, indices: anytype, weights: [*]const f64, width: usize, input: [*]const f64, output: [*]f64) void {
    if (indices.len == 0) {
        @memset(output[0 .. channels * width], 0);
        return;
    }
    const sme_gather = @import("sme_gather.zig");
    if (comptime sme_gather.enabled and fused and channels == 8 and @TypeOf(indices) == []const u32) {
        if (single_stream and sme_gather.tryGather(width, indices, weights, input, output)) return;
    }
    if (comptime channels >= 4 and lanes > 1) {
        switch (width) {
            inline 1...4 => |w| return reverse(fused, channels, w, indices, weights, input, output),
            else => {},
        }
    }
    // Eight shared rows fill a vector. For wider panels, specialize
    // the stride and bring both cache lines of each RHS tile into L1.
    // The same eight weights are used by both halves of a 16-column tile.
    if (comptime wide and channels == 8) {
        if (width == 8) return reverse(fused, channels, 8, indices, weights, input, output);
        if (width == 16) return forward(16, fused, channels, 8, 2, indices, weights, width, 0, input, output);
        if (width == 32) return forwardWide(fused, indices, weights, input, output);
    }
    // Keep room for broadcasts and loaded vectors alongside accumulators.
    // Larger widths reuse the packed weights in successive column blocks.
    const vectors = if (wide or cpu.arch == .aarch64 or channels <= 4) 2 else 1;
    const block_width = lanes * vectors;
    var first: usize = 0;
    while (width - first >= block_width) : (first += block_width)
        forward(null, fused, channels, lanes, vectors, indices, weights, width, first, input, output);
    if (vectors > 1 and width - first >= lanes) {
        forward(null, fused, channels, lanes, 1, indices, weights, width, first, input, output);
        first += lanes;
    }
    // Exact tails: a full last vector may overlap the preceding overwrite,
    // but each output lane independently starts from positive zero.
    if (first < width and width >= lanes) {
        forward(null, fused, channels, lanes, 1, indices, weights, width, width - lanes, input, output);
    } else {
        while (first < width) : (first += 1)
            forward(null, fused, channels, 1, 1, indices, weights, width, first, input, output);
    }
}

pub const Snapshot = struct {
    input_rows: usize,
    output_rows: usize,
    groups: []const Group,
    indices: Indices,
    weights: []const f64,
    schedule: []const ScheduleEntry = &.{},
    borrowed: ?Borrowed = null,

    pub fn borrowedRows(self: *const Snapshot) ?[]const indexed.Row {
        return if (self.borrowed) |borrowed| borrowed.list else null;
    }

    /// Reuse the immutable partition for the original task count; otherwise
    /// compute the same partition in the application's task workspace.
    pub fn borrowedTaskEnds(self: *const Snapshot, ends: []usize) ?[]const usize {
        const borrowed = self.borrowed orelse return null;
        if (ends.len == borrowed.task_ends.len) return borrowed.task_ends;
        Borrowed.fillTaskEnds(borrowed.list, ends);
        return ends;
    }

    pub fn excludeBorrowed(self: *const Snapshot, writers: []const storage_math.ByteRange) Error!void {
        if (self.borrowed) |borrowed| {
            for (writers) |writer| if (borrowed.overlaps(writer)) return error.Aliasing;
        }
    }

    pub fn rowBoundary(self: *const Snapshot, task: usize) usize {
        if (self.borrowed != null) return task;
        return if (task == 0) 0 else self.groups[task - 1].row_end;
    }

    pub fn taskCount(self: *const Snapshot) usize {
        return if (self.borrowed != null) self.output_rows else self.groups.len;
    }

    /// Apply a disjoint half-open range of task groups. Width and complete
    /// panel extents must have been checked by the calling execution layer.
    pub fn applyValidated(self: *const Snapshot, comptime fused: bool, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
        std.debug.assert(width != 0 and input.len % width == 0 and output.len % width == 0);
        std.debug.assert(input.len / width == self.input_rows and output.len / width == self.output_rows);
        std.debug.assert(begin <= end and end <= self.taskCount());
        if (begin == end) return;
        if (self.borrowedRows()) |list| {
            indexed.applyValidated(fused, .{ .gather = list }, width, input, output, begin, end);
            return;
        }
        switch (self.indices) {
            inline else => |indices| self.applyIndices(fused, false, indices, width, input, output, &.{}, begin, end),
        }
    }

    // Keep the original traversal when the panel is cache-resident.
    // The tier can be selected after the snapshot has been prepared.
    pub fn useSpatialOrder(self: *const Snapshot, width: usize) bool {
        return wide and self.schedule.len != 0 and
            (width == 8 or width == 16 or width == 32) and
            self.input_rows >= min_spatial_bytes / (width * @sizeOf(f64));
    }

    /// Reordered tasks still own disjoint original output rows. Limit this
    /// path to scaled, uniform eight-channel groups; other callers retain
    /// their existing ranges and arithmetic. Return false before any write
    /// when the prepared snapshot or width does not admit spatial ordering.
    pub fn tryApplySpatialScaled(self: *const Snapshot, comptime fused: bool, width: usize, input: []const f64, output: []f64, scale: []const f64, begin: usize, end: usize) bool {
        if (self.schedule.len == 0 or (width != 8 and width != 16 and width != 32)) return false;
        std.debug.assert(input.len / width == self.input_rows and output.len / width == self.output_rows);
        std.debug.assert(scale.len == self.output_rows and begin <= end and end <= self.schedule.len);
        switch (self.indices) {
            inline else => |indices| self.applyIndices(fused, true, indices, width, input, output, scale, begin, end),
        }
        return true;
    }

    inline fn groupAt(self: *const Snapshot, comptime spatial: bool, index: usize) usize {
        return if (spatial) self.schedule[index].group else index;
    }

    fn scaleGroup(output: []f64, scale: []const f64, width: usize, row: usize) void {
        @setFloatMode(.strict);
        for (scale[row..][0..8], 0..) |alpha, j| {
            for (output[(row + j) * width ..][0..width]) |*value|
                value.* = (0.0 + value.*) * alpha;
        }
    }

    fn applyIndices(self: *const Snapshot, comptime fused: bool, comptime spatial: bool, indices: anytype, width: usize, input: []const f64, output: []f64, scale: []const f64, begin: usize, end: usize) void {
        var linear_row: usize = if (!spatial and begin != 0) self.groups[begin - 1].row_end else 0;
        const shared_limit = if (wide) sharedGroupLimit(width, self.input_rows) else 1;
        const single_stream = prefersStreaming(width, self.input_rows, begin == 0 and end == self.groups.len);
        var g = begin;
        while (g < end) : (g += 1) {
            const original = self.groupAt(spatial, g);
            const group = self.groups[original];
            const previous_row = if (spatial) original * 8 else linear_row;
            const span = indices[group.index_start..][0..group.index_count];
            const base = input.ptr + group.origin * width;
            const beta = self.weights.ptr + group.weight_start;
            const dest = output.ptr + previous_row * width;
            if (comptime wide) {
                if (shared_limit > 1 and group.row_end - previous_row == 8 and span.len >= 8) {
                    const count = span.len;
                    var n: usize = 1;
                    var tail = group;
                    while (n < shared_limit and g + n < end) : (n += 1) {
                        const next_original = self.groupAt(spatial, g + n);
                        const next = self.groups[next_original];
                        const next_row = if (spatial) next_original * 8 else tail.row_end;
                        if (next.row_end - next_row != 8 or next.index_count != count or next.weight_start != group.weight_start) break;
                        tail = next;
                    }
                    switch (n) {
                        inline 2...3 => |ng| {
                            var spans: [ng]@TypeOf(indices.ptr) = undefined;
                            var bases: [ng][*]const f64 = undefined;
                            var destinations: [ng][*]f64 = undefined;
                            var same_indices = true;
                            inline for (0..ng) |k| {
                                const item_original = self.groupAt(spatial, g + k);
                                const item = self.groups[item_original];
                                if (spatial) destinations[k] = output.ptr + item_original * 8 * width;
                                spans[k] = indices.ptr + item.index_start;
                                bases[k] = input.ptr + item.origin * width;
                                same_indices = same_indices and item.index_start == group.index_start;
                            }
                            const targets = if (spatial) destinations else dest;
                            if (width == 8) {
                                if (same_indices)
                                    forwardShared(fused, 8, ng, true, spans, beta, count, 0, bases, targets)
                                else
                                    forwardShared(fused, 8, ng, false, spans, beta, count, 0, bases, targets);
                            } else if (ng == 2) {
                                // Keep both cache lines contiguous in each
                                // individual group for wider panels.
                                inline for (.{ 0, 8 }) |first| {
                                    if (same_indices)
                                        forwardShared(fused, 16, ng, true, spans, beta, count, first, bases, targets)
                                    else
                                        forwardShared(fused, 16, ng, false, spans, beta, count, first, bases, targets);
                                }
                            } else unreachable;
                            if (spatial) {
                                inline for (0..ng) |k|
                                    scaleGroup(output, scale, width, self.groupAt(true, g + k) * 8);
                            } else linear_row = tail.row_end;
                            g += ng - 1;
                            continue;
                        },
                        else => {},
                    }
                }
            }
            switch (group.row_end - previous_row) {
                inline 1, 4, 8 => |n| executeGroup(fused, n, single_stream, span, beta, width, base, dest),
                else => unreachable,
            }
            if (spatial) scaleGroup(output, scale, width, previous_row) else linear_row = group.row_end;
        }
    }
};

fn expectedOutput(comptime fused: bool, list: []const indexed.Row, width: usize, input: []const f64, output: []f64) void {
    @setFloatMode(.strict);
    for (list, 0..) |row, j| {
        for (0..width) |col| {
            var result: f64 = 0;
            if (row.count != 0) {
                const indices: [*]const i64 = @alignCast(row.indices.?);
                const weights: [*]const f64 = @alignCast(row.weights.?);
                for (0..@as(usize, @intCast(row.count))) |k| {
                    const value = input[@as(usize, @intCast(indices[k])) * width + col];
                    result = if (fused) @mulAdd(f64, weights[k], value, result) else weights[k] * value + result;
                }
            }
            output[j * width + col] = result;
        }
    }
}

fn checkPanels(snapshot: Snapshot, list: []const indexed.Row) !void {
    const max_width = 33;
    const count = snapshot.output_rows;
    var x: [5 * max_width]f64 = undefined;
    var y: [25 * max_width + 2]f64 = undefined;
    var reference: [25 * max_width]f64 = undefined;
    for ([_]usize{ 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 32, 33 }) |width| {
        const input = x[0 .. 5 * width];
        const output = y[1..][0 .. count * width];
        const expected = reference[0..output.len];
        for (input, 0..) |*value, i|
            value.* = (@as(f64, @floatFromInt((i * 7) % 31)) - 15) / 13;
        // Distinguish a fused operation from two individually rounded ones.
        input[0] = 1;
        input[width] = 1 + 0x1p-27;
        inline for (.{ false, true }) |fused| {
            expectedOutput(fused, list, width, input, expected);
            @memset(&y, 7);
            const midpoint = snapshot.taskCount() / 2;
            snapshot.applyValidated(fused, width, input, output, midpoint, snapshot.taskCount());
            // A partition must leave all previous rows untouched.
            const prefix = if (midpoint == 0) 0 else snapshot.groups[midpoint - 1].row_end * width;
            for (output[0..prefix]) |value| try std.testing.expectEqual(@as(f64, 7), value);
            snapshot.applyValidated(fused, width, input, output, 0, midpoint);
            for (expected, output) |a, b| try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
            try std.testing.expectEqual(@as(f64, 7), y[0]);
            try std.testing.expectEqual(@as(f64, 7), y[output.len + 1]);
        }
    }
}

test "ordered and fused gather on shared spans, unequal prefixes, empty and singleton rows" {
    const keys = [_]i64{ 0, 1, 0, 4, 2 };
    const other = [_]i64{ 4, 1, 2, 1 };
    var weights: [25][5]f64 = undefined;
    var list: [25]indexed.Row = undefined;
    for (&list, &weights, 0..) |*row, *values, i| {
        for (values, 0..) |*value, j|
            value.* = (@as(f64, @floatFromInt((i * 13 + j * 5) % 19)) - 9) / 7;
        values[0] = -1;
        values[1] = 1 - 0x1p-27;
        row.* = switch (i) {
            0...10 => try indexed.Row.init(&keys, values[0..5]),
            11...14 => try indexed.Row.init(&keys, values[0..3]),
            15...18 => .{ .indices = null, .weights = null, .count = 0 },
            19...23 => try indexed.Row.init(&other, values[0..4]),
            24 => try indexed.Row.init(&keys, values[0..1]),
            else => unreachable,
        };
    }

    const layout = try measure(&list, 5);
    try std.testing.expectEqual(@as(usize, 9), layout.groups);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, &list, storage);
    try checkPanels(snapshot, &list);

    var expanded: [125]u64 = undefined;
    for (snapshot.indices.compact, expanded[0..snapshot.indices.compact.len]) |value, *dst| dst.* = value;
    var full = snapshot;
    full.indices = .{ .full = expanded[0..snapshot.indices.compact.len] };
    try checkPanels(full, &list);
}

test "borrowed gather caches exactly the indexed partition and recomputes different task counts" {
    const indices: [32]i64 = @splat(0);
    const weights: [32]f64 = @splat(1);
    const full = try indexed.Row.init(&indices, &weights);
    const singleton = try indexed.Row.init(&indices, weights[0..1]);
    const uniform: [12]indexed.Row = @splat(full);
    var uneven: [12]indexed.Row = @splat(singleton);
    @memset(uneven[0..4], full);
    var trial_ends: [2]usize = undefined;
    try std.testing.expect(indexed.balanceGather(&uneven, &trial_ends));
    try std.testing.expect(!indexed.balanceGather(&uniform, &trial_ends));

    for ([_][]const indexed.Row{ &uniform, &uneven }) |list| {
        const prepared_parts = 2;
        const bytes = try measureBorrowed(list, 1);
        const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", bytes + prepared_parts * @sizeOf(usize));
        defer std.testing.allocator.free(storage);
        const snapshot = fromValidatedBorrowed(1, list, storage, prepared_parts);
        for (1..list.len + 1) |parts| {
            var expected: [12]usize = undefined;
            if (!indexed.balanceGather(list, expected[0..parts])) {
                var begin: usize = 0;
                for (expected[0..parts], 0..) |*end, i| {
                    begin += list.len / parts + @intFromBool(i < list.len % parts);
                    end.* = begin;
                }
            }
            var workspace: [12]usize = @splat(123);
            const ends = snapshot.borrowedTaskEnds(workspace[0..parts]).?;
            try std.testing.expectEqualSlices(usize, expected[0..parts], ends);
            if (parts == prepared_parts) {
                try std.testing.expect(ends.ptr != workspace[0..].ptr);
                try std.testing.expectEqualSlices(usize, &@as([12]usize, @splat(123)), &workspace);
            } else try std.testing.expect(ends.ptr == workspace[0..].ptr);
        }
    }
}

test "gather snapshot owns all shared indices and weights" {
    var indices = [_]i64{ 1, 0, 1 };
    var weights = [_]f64{ 5, 2, 3 };
    var list: [8]indexed.Row = @splat(try indexed.Row.init(&indices, &weights));
    const layout = try measure(&list, 2);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, &list, storage);
    @memset(&indices, -1);
    @memset(&weights, 0);
    @memset(&list, .{ .indices = null, .weights = null, .count = 0 });
    var output: [8]f64 = undefined;
    snapshot.applyValidated(false, 1, &.{ 10, 20 }, &output, 0, snapshot.taskCount());
    try std.testing.expectEqualSlices(f64, &@as([8]f64, @splat(180)), &output);
}

test "empty gather supports empty panels and zero terms with no input" {
    const empty_layout = try measure(&.{}, 0);
    var empty_buf: [0]u8 align(8) = .{};
    const empty = try pack(empty_layout, &.{}, &empty_buf);
    empty.applyValidated(true, 8, &.{}, &.{}, 0, empty.taskCount());

    const rows: [8]indexed.Row = @splat(.{ .indices = null, .weights = null, .count = 0 });
    const layout = try measure(&rows, 0);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, &rows, storage);
    var y: [32]f64 = @splat(-1);
    snapshot.applyValidated(true, 4, &.{}, &y, 0, snapshot.taskCount());
    try std.testing.expectEqualSlices(f64, &@as([32]f64, @splat(0)), &y);
}

test "gather validates indices, metadata, sizes and aliasing before publication" {
    try std.testing.expectError(error.InvalidArgument, measure(&.{.{
        .indices = &.{-1},
        .weights = &.{1},
        .count = 1,
    }}, 8));
    try std.testing.expectError(error.InvalidArgument, measure(&.{.{
        .indices = &.{8},
        .weights = &.{1},
        .count = 1,
    }}, 8));
    try std.testing.expectError(error.InvalidArgument, measure(&.{.{
        .indices = &.{1},
        .weights = null,
        .count = 1,
    }}, 8));
    try std.testing.expectError(error.ExtentOverflow, measure(&.{.{
        .indices = &.{1},
        .weights = &.{1},
        .count = std.math.maxInt(u64),
    }}, 8));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, std.math.maxInt(usize), 0, 0, false));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, std.math.maxInt(usize), 0, false));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, 0, std.math.maxInt(usize), false));

    const rows = [_]indexed.Row{try indexed.Row.init(&.{0}, &.{1})};
    const layout = try measure(&rows, 1);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    var forged = layout;
    forged.groups += 1;
    @memset(storage, 0xcc);
    try std.testing.expectError(error.InvalidArgument, pack(forged, &rows, storage));
    for (storage) |value| try std.testing.expectEqual(@as(u8, 0xcc), value);

    const slot: *align(8) i64 = @ptrCast(storage.ptr);
    slot.* = 0;
    const alias = [_]indexed.Row{try indexed.Row.init(@as(*const [1]i64, @ptrCast(slot)), &.{1})};
    try std.testing.expectError(error.Aliasing, pack(layout, &alias, storage));

    if (comptime @bitSizeOf(usize) > 32) {
        const large = @as(usize, std.math.maxInt(u32)) + 2;
        const high = [_]indexed.Row{try indexed.Row.init(&.{@intCast(large - 1)}, &.{3})};
        const extended = try measure(&high, large);
        const extended_storage = try std.testing.allocator.alignedAlloc(u8, .@"8", extended.bytes);
        defer std.testing.allocator.free(extended_storage);
        const snapshot = try pack(extended, &high, extended_storage);
        try std.testing.expectEqual(@as(u64, @intCast(large - 1)), snapshot.indices.full[0]);
    }
}

test "exact weight reuse shares storage across different support and preserves bits" {
    const indices_a = [_]i64{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const indices_b = [_]i64{ 7, 6, 5, 4, 3, 2, 1, 0 };
    var weights_a: [8]f64 = .{ 1, -0.0, 2, 3, 4, 5, 6, 7 };
    var weights_b = weights_a;
    var weights_c = weights_a;
    weights_c[1] = 0.0; // Same sampled values, different bytes.
    const list = [_]indexed.Row{
        try indexed.Row.init(&indices_a, &weights_a),
        try indexed.Row.init(&indices_b, &weights_b),
        try indexed.Row.init(&indices_b, &weights_c),
    };
    const layout = try measure(&list, 8);
    const buf = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(buf);
    const snapshot = try pack(layout, &list, buf);
    try std.testing.expectEqual(@as(usize, 16), snapshot.weights.len);
    try std.testing.expectEqual(snapshot.groups[0].weight_start, snapshot.groups[1].weight_start);
    try std.testing.expect(snapshot.groups[2].weight_start != snapshot.groups[1].weight_start);
    try std.testing.expectEqual(@as(u64, 0x8000000000000000), @as(u64, @bitCast(snapshot.weights[1])));
    try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(snapshot.weights[9])));
    const input = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var actual: [3]f64 = undefined;
    var expected: [3]f64 = undefined;
    snapshot.applyValidated(true, 1, &input, &actual, 0, snapshot.taskCount());
    expectedOutput(true, &list, 1, &input, &expected);
    try std.testing.expectEqualSlices(f64, &expected, &actual);
}

test "gather set collisions and eviction preserve published groups" {
    // All eight-channel groups have the same samples. Reuse an early
    // tuple, evict it, and see it again at a different group ordinal.
    const ids = [_]u8{ 1, 2, 3, 4, 5, 6, 1, 7, 1, 7, 8, 2 };
    const n = 8;
    var keys: [ids.len][n]i64 = undefined;
    var values: [ids.len][n][n]f64 = undefined;
    var rows: [n * ids.len]indexed.Row = undefined;
    for (ids, 0..) |id, i| {
        for (0..n) |k| keys[i][k] = @intCast((k + i) % n);
        for (0..n) |j| {
            var value = &values[i][j];
            value.* = @splat(@floatFromInt(j + 1));
            if (j == n - 1) value[1] = @floatFromInt(id);
            rows[i * n + j] = try indexed.Row.init(&keys[i], value);
        }
    }
    const layout = try measure(&rows, n);
    const buf = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(buf);
    const snapshot = try pack(layout, &rows, buf);
    try std.testing.expectEqual(@as(usize, ids.len), snapshot.groups.len);
    const g = snapshot.groups;
    try std.testing.expectEqual(g[0].weight_start, g[6].weight_start);
    try std.testing.expectEqual(g[7].weight_start, g[9].weight_start);
    try std.testing.expect(g[0].weight_start != g[8].weight_start);
    try std.testing.expectEqual(@as(usize, 10 * n * n), snapshot.weights.len);
    var input: [n * 2]f64 = undefined;
    for (&input, 0..) |*x, i| x.* = @floatFromInt(i + 1);
    var actual: [rows.len * 2]f64 = undefined;
    var expected: [rows.len * 2]f64 = undefined;
    inline for (.{ true, false }) |fused| {
        snapshot.applyValidated(fused, 2, &input, &actual, 0, snapshot.taskCount());
        expectedOutput(fused, &rows, 2, &input, &expected);
        try std.testing.expectEqualSlices(f64, &expected, &actual);
    }
}

test "shared weight spans apply ordered accumulations to independent gather groups" {
    const count = 19;
    const input_rows = 67;
    const groups = 8;
    const output_rows = groups * 8;
    var keys: [groups][count]i64 = undefined;
    var weights: [groups][8][count]f64 = undefined;
    var rows: [output_rows]indexed.Row = undefined;
    for (0..groups) |g| {
        for (0..count) |k| keys[g][k] = @intCast((g * 7) % 29 + (k * 11 + (k % 3) * 5) % 31);
        // Match every sampled relative difference but change an unsampled
        // term, which must prevent sharing the normalized span.
        if (g == 3) keys[g][1] += 1;
        // Long equal-weight runs, despite independently stored bitwise
        // arrays with different, nonmonotone, duplicate index sequences.
        const pattern: usize = if (g < 4 or g > 5) 1 else 7;
        const n: usize = if (g == 7) count - 1 else count;
        for (0..8) |j| {
            for (0..count) |k| weights[g][j][k] = (@as(f64, @floatFromInt((pattern * 9 + j * 13 + k * 17) % 29)) - 14) / 11;
            weights[g][j][0] = -1;
            weights[g][j][1] = 1 - 0x1p-27;
            rows[g * 8 + j] = try indexed.Row.init(keys[g][0..n], weights[g][j][0..n]);
        }
    }
    const layout = try measure(&rows, input_rows);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, &rows, storage);
    try std.testing.expectEqual(@as(usize, groups), snapshot.taskCount());
    try std.testing.expectEqual(snapshot.groups[0].weight_start, snapshot.groups[3].weight_start);
    try std.testing.expect(snapshot.groups[3].weight_start != snapshot.groups[4].weight_start);
    try std.testing.expect(snapshot.groups[6].weight_start != snapshot.groups[7].weight_start);
    try std.testing.expectEqual(snapshot.groups[0].index_start, snapshot.groups[2].index_start);
    try std.testing.expect(snapshot.groups[2].index_start != snapshot.groups[3].index_start);
    try std.testing.expectEqual(snapshot.groups[0].origin + 14, snapshot.groups[2].origin);
    try std.testing.expectEqual(snapshot.groups[4].index_start, snapshot.groups[5].index_start);
    try std.testing.expect(layout.index_count < groups * count);

    var indices: [groups * count]u64 = undefined;
    for (snapshot.indices.compact, indices[0..snapshot.indices.compact.len]) |value, *dest| dest.* = value;
    var expanded = snapshot;
    expanded.indices = .{ .full = indices[0..snapshot.indices.compact.len] };
    var x: [input_rows * 16 + 2]f64 = undefined;
    var y: [output_rows * 16 + 2]f64 = undefined;
    var expect: [output_rows * 16]f64 = undefined;
    for ([_]usize{ 8, 16 }) |width| {
        const input = x[1..][0 .. input_rows * width];
        const output = y[1..][0 .. output_rows * width];
        const expected = expect[0..output.len];
        for (input, 0..) |*value, j| value.* = (@as(f64, @floatFromInt((j * 17) % 31)) - 15) / 13;
        input[0] = 1;
        input[11 * width] = 1 + 0x1p-27;
        inline for (.{ false, true }) |fused| {
            expectedOutput(fused, &rows, width, input, expected);
            for ([_]Snapshot{ snapshot, expanded }) |view| {
                for (0..groups + 1) |begin| for (begin..groups + 1) |end| {
                    @memset(&y, -2);
                    view.applyValidated(fused, width, input, output, begin, end);
                    for (output, 0..) |actual, i| {
                        const value: f64 = if (i >= begin * 8 * width and i < end * 8 * width) expected[i] else -2;
                        try std.testing.expectEqual(@as(u64, @bitCast(value)), @as(u64, @bitCast(actual)));
                    }
                    try std.testing.expectEqual(@as(f64, -2), y[0]);
                    try std.testing.expectEqual(@as(f64, -2), y[output.len + 1]);
                };
            }
        }
        if (comptime wide) {
            if (width == 16) {
                try std.testing.expectEqual(@as(usize, 1), sharedGroupLimit(16, large_panel_rows - 1));
                try std.testing.expectEqual(@as(usize, 2), sharedGroupLimit(16, large_panel_rows));
                const large_input = try std.testing.allocator.alloc(f64, large_panel_rows * width);
                defer std.testing.allocator.free(large_input);
                @memcpy(large_input[0..input.len], input);
                var large = snapshot;
                large.input_rows = large_panel_rows;
                inline for (.{ false, true }) |fused| {
                    expectedOutput(fused, &rows, width, input, expected);
                    large.applyValidated(fused, width, large_input, output, 0, groups);
                    for (output, expected) |actual, value|
                        try std.testing.expectEqual(@as(u64, @bitCast(value)), @as(u64, @bitCast(actual)));
                }
            }
        }
    }
}

test "prepared spatial scaling owns each original row and preserves all accumulation bits" {
    @setFloatMode(.strict);
    const input_rows = 521;
    const groups = 144;
    const channels = 8;
    const output_rows = groups * channels;
    const points = 24;
    var keys: [groups][points]i64 = undefined;
    var weights: [channels][points]f64 = undefined;
    var descriptors: [output_rows]indexed.Row = undefined;
    var scales: [output_rows]f64 = undefined;
    for (&weights, 0..) |*beta, j| {
        for (beta, 0..) |*a, k| a.* = (@as(f64, @floatFromInt((j * 19 + k * 5) % 31)) - 15) / 7.0;
        beta[0] = -1;
        beta[1] = 1 - 0x1p-27;
    }
    for (&keys, 0..) |*span, i| {
        // Include repeated centers, repeated support points, periodic seams,
        // and shared translated index spans.
        const center = (((groups - i) * 39) % 93 * 6) % input_rows;
        for (span, 0..) |*index, k|
            index.* = @intCast((center + (k * 503) % 33) % input_rows);
        for (0..channels) |j| {
            descriptors[i * channels + j] = try indexed.Row.init(span, &weights[j]);
            scales[i * channels + j] = if (j == 0) -0.0 else (@as(f64, @floatFromInt(j)) - 4) / 3;
        }
    }

    const resident = try measure(&descriptors, input_rows);
    try std.testing.expectEqual(resident.weights_end_bytes, resident.bytes);
    const layout = try measureLayout(&descriptors, input_rows, true);
    const allocator = std.testing.allocator;
    const buf = try allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer allocator.free(buf);
    // A public caller cannot substitute a different layout. Force the
    // scheduling policy privately to exercise both kernels on every host.
    @memset(buf, 0x5a);
    try std.testing.expectError(error.InvalidArgument, pack(layout, &descriptors, buf));
    for (buf) |byte| try std.testing.expectEqual(@as(u8, 0x5a), byte);
    const snapshot = try packLayout(layout, &descriptors, buf, true);
    try std.testing.expectEqual(@as(usize, groups), snapshot.schedule.len);
    try std.testing.expect(snapshot.schedule[0].group != 0);
    var visited: [groups]bool = @splat(false);
    for (snapshot.schedule, 0..) |entry, i| {
        try std.testing.expect(entry.group < groups and !visited[entry.group]);
        visited[entry.group] = true;
        try std.testing.expectEqual(spatialKey(&keys[entry.group], input_rows), entry.key);
        if (i > 0) try std.testing.expect(ScheduleEntry.lessThan({}, snapshot.schedule[i - 1], entry));
    }

    const wide_indices = try allocator.alloc(u64, snapshot.indices.compact.len);
    defer allocator.free(wide_indices);
    for (snapshot.indices.compact, wide_indices) |a, *b| b.* = a;
    var expanded = snapshot;
    expanded.indices = .{ .full = wide_indices };

    const x = try allocator.alloc(f64, input_rows * 32);
    defer allocator.free(x);
    const y = try allocator.alloc(f64, output_rows * 32 + 2);
    defer allocator.free(y);
    const expect = try allocator.alloc(f64, output_rows * 32);
    defer allocator.free(expect);
    for ([_]usize{ 8, 16, 32 }) |width| {
        const input = x[0 .. input_rows * width];
        const output = y[1..][0 .. output_rows * width];
        const expected = expect[0..output.len];
        for (input, 0..) |*value, i| value.* = (@as(f64, @floatFromInt((i * 13) % 31)) - 15) / 11.0;
        inline for (.{ false, true }) |fused| {
            expectedOutput(fused, &descriptors, width, input, expected);
            for (&scales, 0..) |alpha, row| {
                for (expected[row * width ..][0..width]) |*value| value.* = (0.0 + value.*) * alpha;
            }
            for ([_]Snapshot{ snapshot, expanded }) |view| {
                // The unscaled public path remains in original group order.
                view.applyValidated(fused, width, input, output, 0, groups);
                for (&scales, 0..) |alpha, row| {
                    for (output[row * width ..][0..width]) |*value| value.* = (0.0 + value.*) * alpha;
                }
                for (output, expected) |actual, reference|
                    try std.testing.expectEqual(@as(u64, @bitCast(reference)), @as(u64, @bitCast(actual)));
                if (comptime wide) {
                    if (width == 16) {
                        const large_input = try allocator.alloc(f64, large_panel_rows * width);
                        defer allocator.free(large_input);
                        @memcpy(large_input[0..input.len], input);
                        var large = view;
                        large.input_rows = large_panel_rows;
                        try std.testing.expect(large.tryApplySpatialScaled(fused, width, large_input, output, &scales, 0, groups));
                        for (output, expected) |actual, reference|
                            try std.testing.expectEqual(@as(u64, @bitCast(reference)), @as(u64, @bitCast(actual)));
                    }
                }
                // Partition one range per logical task. Include more requested
                // tasks than groups, empty ranges, and uneven partitions.
                for ([_]usize{ 1, 3, 8, 129, 289 }) |workers| {
                    @memset(y, -17);
                    try std.testing.expect(view.tryApplySpatialScaled(fused, width, input, output, &scales, 0, 0));
                    var end: usize = groups;
                    var task = workers;
                    while (task > 0) {
                        task -= 1;
                        const begin = end - groups / workers - @intFromBool(task < groups % workers);
                        try std.testing.expect(view.tryApplySpatialScaled(fused, width, input, output, &scales, begin, end));
                        end = begin;
                    }
                    try std.testing.expectEqual(@as(usize, 0), end);
                    for (output, expected) |actual, reference|
                        try std.testing.expectEqual(@as(u64, @bitCast(reference)), @as(u64, @bitCast(actual)));
                    try std.testing.expectEqual(@as(f64, -17), y[0]);
                    try std.testing.expectEqual(@as(f64, -17), y[output.len + 1]);
                }
                @memset(y, -17);
                try std.testing.expect(view.tryApplySpatialScaled(fused, width, input, output, &scales, 2, 5));
                const selected = view.schedule[2..5];
                for (0..groups) |g| {
                    const wanted = for (selected) |entry| {
                        if (entry.group == g) break true;
                    } else false;
                    for (output[g * channels * width ..][0 .. channels * width], 0..) |actual, k| {
                        const reference = if (wanted) expected[g * channels * width + k] else -17;
                        try std.testing.expectEqual(@as(u64, @bitCast(reference)), @as(u64, @bitCast(actual)));
                    }
                }
            }
        }
    }
    // Small or mixed-channel cases never allocate a schedule or consume
    // spatial task ranges. A narrow panel likewise declines without writes.
    @memset(y, -17);
    try std.testing.expect(!snapshot.tryApplySpatialScaled(false, 4, x[0 .. input_rows * 4], y[0 .. output_rows * 4], &scales, 0, groups));
    for (y) |value| try std.testing.expectEqual(@as(f64, -17), value);
    const small_layout = try measureLayout(descriptors[0 .. 127 * channels], input_rows, true);
    try std.testing.expectEqual(small_layout.weights_end_bytes, small_layout.bytes);
    descriptors[0].count = points - 1;
    const mixed_layout = try measureLayout(&descriptors, input_rows, true);
    try std.testing.expectEqual(mixed_layout.weights_end_bytes, mixed_layout.bytes);
    descriptors[0].count = 0;
    const empty_layout = try measureLayout(&descriptors, input_rows, true);
    try std.testing.expectEqual(empty_layout.weights_end_bytes, empty_layout.bytes);
}

test "width-32 chunked gather retains each original fused and strict term sequence" {
    var input: [43 * 32]f64 = undefined;
    var weights: [259 * 8]f64 = undefined;
    var indices: [259]u32 = undefined;
    for (&input, 0..) |*x, i| x.* = (@as(f64, @floatFromInt((i * 17) % 67)) - 33) / 17;
    for (&weights, 0..) |*x, i| x.* = (@as(f64, @floatFromInt((i * 31) % 127)) - 63) / 29;
    for (&indices, 0..) |*x, i| x.* = @intCast((i * 17 + i / 7) % 43);
    for ([_]usize{ 7, 64, 127, 128, 129, 192, 193, 259 }) |count| {
        inline for (.{ false, true }) |fused| {
            var original: [8 * 32]f64 = undefined;
            var trial: [8 * 32]f64 = undefined;
            inline for (.{ 0, 16 }) |first|
                forward(32, fused, 8, 8, 2, indices[0..count], &weights, 32, first, &input, &original);
            forwardWide(fused, indices[0..count], &weights, &input, &trial);
            for (original, trial) |a, b| try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
        }
    }
}

test "streaming gather is limited to one task and large W8 or W16 input" {
    for ([_]usize{ 8, 16 }) |width| {
        const rows = 16 * 1024 * 1024 / (@sizeOf(f64) * width);
        try std.testing.expect(!prefersStreaming(width, rows - 1, true));
        try std.testing.expect(prefersStreaming(width, rows, true));
        try std.testing.expect(prefersStreaming(width, rows + 1, true));
        try std.testing.expect(!prefersStreaming(width, rows, false));
    }
    for ([_]usize{ 0, 1, 2, 4, 7, 9, 15, 17, 32, 64, std.math.maxInt(usize) }) |width|
        try std.testing.expect(!prefersStreaming(width, std.math.maxInt(usize), true));
}

test "prepared spatial traversal needs a wide kernel and a large panel" {
    var snapshot: Snapshot = undefined;
    const schedule = [_]ScheduleEntry{.{ .key = 0, .group = 0 }};
    snapshot.schedule = &schedule;
    for ([_]usize{ 8, 16, 32 }) |width| {
        snapshot.input_rows = 16 * 1024 * 1024 / (@sizeOf(f64) * width);
        try std.testing.expectEqual(wide, snapshot.useSpatialOrder(width));
        snapshot.input_rows -= 1;
        try std.testing.expect(!snapshot.useSpatialOrder(width));
    }
    snapshot.input_rows = std.math.maxInt(usize);
    for ([_]usize{ 0, 1, 2, 3, 4, 6, 12, 24, 64, std.math.maxInt(usize) }) |w|
        try std.testing.expect(!snapshot.useSpatialOrder(w));
    snapshot.schedule = &.{};
    try std.testing.expect(!snapshot.useSpatialOrder(32));
}
