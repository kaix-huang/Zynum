// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Borrowed, output-tiled scatter with contiguous input groups. A tile
//! contains its original ordered contributions, grouped by consecutive
//! input rows. A group's weights are point-major, then input-channel order.
//! The caller owns immutable metadata, weights and the execution ranges.
const std = @import("std");
const indexed = @import("indexed_rows.zig");
const storage = @import("../numerics/storage.zig");

pub const Boundary = extern struct {
    group_offset: u64,
    point_offset: u64,
    weight_offset: u64,
};
pub const Group = extern struct {
    first_input: u32,
    input_count: u32,
    point_count: u32,
};
pub const Compressed = struct {
    tile_rows: usize,
    boundaries: []const Boundary,
    groups: []const Group,
    row_offsets: []const u16,
    group_weight_offsets: []const u64 = &.{},
    weights: []const f64,
};

fn tileCount(rows: usize, tile_rows: usize) usize {
    return rows / tile_rows + @intFromBool(rows % tile_rows != 0);
}

fn byteRange(values: anytype) indexed.Error!storage.ByteRange {
    if (values.len == 0) return .{ .start = 0, .end = 0 };
    const T = @TypeOf(values[0]);
    const bytes = storage.byteLength(values.len, @sizeOf(T)) catch return error.ExtentOverflow;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    const start = @intFromPtr(values.ptr);
    if (start == 0 or start % @alignOf(T) != 0) return error.InvalidArgument;
    return storage.byteRange(start, bytes) catch error.ExtentOverflow;
}

/// Validate all borrowed arrays before forming any group slices. Their
/// storage is pairwise disjoint, and each point belongs to its actual tile.
/// Input and output panel extents and their aliasing are checked by admission.
pub fn validate(csr: Compressed, input_rows: usize, output_rows: usize) indexed.Error!void {
    if (csr.tile_rows == 0 or csr.tile_rows > 65536 or
        (input_rows != 0 and input_rows - 1 > std.math.maxInt(u32))) return error.InvalidArgument;
    const max_rows = std.math.maxInt(isize) / @sizeOf(f64);
    if (input_rows > max_rows or output_rows > max_rows) return error.ExtentOverflow;
    const tiles = tileCount(output_rows, csr.tile_rows);
    const boundary_count = std.math.add(usize, tiles, 1) catch return error.ExtentOverflow;
    if (csr.boundaries.len != boundary_count) return error.InvalidArgument;
    const pooled = csr.group_weight_offsets.len != 0;
    if (pooled and csr.group_weight_offsets.len != csr.groups.len) return error.InvalidArgument;
    const ranges = [_]storage.ByteRange{ try byteRange(csr.boundaries), try byteRange(csr.groups), try byteRange(csr.row_offsets), try byteRange(csr.group_weight_offsets), try byteRange(csr.weights) };
    for (ranges, 0..) |a, i| for (ranges[i + 1 ..]) |b| {
        if (storage.overlaps(a, b)) return error.Aliasing;
    };
    const first = csr.boundaries[0];
    const last = csr.boundaries[tiles];
    if (first.group_offset != 0 or first.point_offset != 0 or first.weight_offset != 0 or
        last.group_offset != csr.groups.len or last.point_offset != csr.row_offsets.len or (!pooled and last.weight_offset != csr.weights.len)) return error.InvalidArgument;
    for (csr.boundaries[0..tiles], csr.boundaries[1..], 0..) |a, b, tile| {
        if (a.group_offset > b.group_offset or b.group_offset > csr.groups.len or
            a.point_offset > b.point_offset or b.point_offset > csr.row_offsets.len or
            a.weight_offset > b.weight_offset or (!pooled and b.weight_offset > csr.weights.len)) return error.InvalidArgument;
        const rows = @min(csr.tile_rows, output_rows - tile * csr.tile_rows);
        var point: usize = @intCast(a.point_offset);
        var weight: u64 = a.weight_offset;
        const point_end: usize = @intCast(b.point_offset);
        const weight_end = b.weight_offset;
        for (csr.groups[@intCast(a.group_offset)..@intCast(b.group_offset)], @as(usize, @intCast(a.group_offset))..) |g, group_index| {
            if (g.input_count == 0 or g.input_count > 8 or g.point_count == 0 or
                @as(u64, g.first_input) + g.input_count > input_rows) return error.InvalidArgument;
            const points: usize = @intCast(g.point_count);
            const terms = std.math.mul(usize, points, g.input_count) catch return error.ExtentOverflow;
            if (points > point_end - point or terms > weight_end - weight) return error.InvalidArgument;
            if (pooled) {
                const offset = std.math.cast(usize, csr.group_weight_offsets[group_index]) orelse return error.ExtentOverflow;
                if (offset > csr.weights.len or terms > csr.weights.len - offset) return error.InvalidArgument;
            }
            for (csr.row_offsets[point..][0..points]) |row| if (row >= rows) return error.InvalidArgument;
            point += points;
            weight += terms;
        }
        if (point != point_end or weight != weight_end) return error.InvalidArgument;
    }
    for (csr.weights) |weight| if (!std.math.isFinite(weight)) return error.InvalidArgument;
}

fn rowBoundary(csr: Compressed, output_rows: usize, tiles: usize, tile: usize) usize {
    return if (tile == tiles) output_rows else tile * csr.tile_rows;
}

fn prefix(csr: Compressed, output_rows: usize, tiles: usize, tile: usize) u128 {
    return @as(u128, csr.boundaries[tile].weight_offset) + rowBoundary(csr, output_rows, tiles, tile);
}

/// Partition validated metadata into nonempty contiguous whole-tile ranges,
/// balancing ordered terms plus row traversal. With fewer tiles than tasks,
/// the caller may use its ordinary row partition instead.
pub fn balance(csr: Compressed, output_rows: usize, ends: []usize) bool {
    if (csr.tile_rows == 0 or ends.len == 0) return false;
    const tiles = tileCount(output_rows, csr.tile_rows);
    const parts = ends.len;
    const boundary_count = std.math.add(usize, tiles, 1) catch return false;
    if (tiles < parts or csr.boundaries.len != boundary_count) return false;
    const total = prefix(csr, output_rows, tiles, tiles);
    var begin: usize = 0;
    for (ends[0 .. parts - 1], 0..) |*cut, i| {
        const base = prefix(csr, output_rows, tiles, begin);
        const target = base + 1 + (total - base - 1) / (parts - i);
        var lo = begin + 1;
        var hi = tiles - (parts - i - 1);
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (prefix(csr, output_rows, tiles, mid) < target) lo = mid + 1 else hi = mid;
        }
        const work = prefix(csr, output_rows, tiles, lo);
        if (lo > begin + 1 and work >= target and
            work - target >= target - prefix(csr, output_rows, tiles, lo - 1)) lo -= 1;
        cut.* = rowBoundary(csr, output_rows, tiles, lo);
        begin = lo;
    }
    ends[parts - 1] = output_rows;
    return true;
}

const Window = struct { first: usize, end: usize };

// The input vectors are independent of the point and stay live through the
// complete group. A destination is loaded once per point, even if channels
// contribute to the same row; repeated point offsets preserve their order.
inline fn groupFragment(comptime fused: bool, comptime complete: bool, comptime lanes: usize, comptime channels: usize, width: usize, points: []const u16, weights: []const f64, input: [*]const f64, output: [*]f64, window: Window) void {
    @setFloatMode(.strict);
    const V = @Vector(lanes, f64);
    var source: [channels]V = undefined;
    inline for (&source, 0..) |*v, j| v.* = input[j * width ..][0..lanes].*;
    for (points, 0..) |position, p| {
        const row: usize = position;
        if (!complete and (row < window.first or row >= window.end)) continue;
        const dst = output + row * width;
        var sum: V = dst[0..lanes].*;
        inline for (source, 0..) |v, j| {
            const alpha: V = @splat(weights[p * channels + j]);
            sum = if (fused) @mulAdd(V, alpha, v, sum) else alpha * v + sum;
        }
        dst[0..lanes].* = sum;
    }
}

fn applyGroup(comptime fused: bool, comptime complete: bool, comptime fixed_width: ?usize, comptime channels: usize, width: usize, points: []const u16, weights: []const f64, input: [*]const f64, output: [*]f64, window: Window) void {
    if (fixed_width) |w| return groupFragment(fused, complete, w, channels, w, points, weights, input, output, window);
    // Wider or odd panels traverse disjoint vector fragments. An overlapping
    // tail would add terms twice because this is an in-place update.
    const lanes = @min(8, std.simd.suggestVectorLength(f64) orelse 1);
    var lane: usize = 0;
    while (width - lane >= lanes) : (lane += lanes) {
        groupFragment(fused, complete, lanes, channels, width, points, weights, input + lane, output + lane, window);
    }
    while (lane < width) : (lane += 1) {
        groupFragment(fused, complete, 1, channels, width, points, weights, input + lane, output + lane, window);
    }
}

fn applyTile(comptime fused: bool, comptime complete: bool, comptime pooled: bool, comptime fixed_width: ?usize, csr: Compressed, tile: usize, width: usize, input: [*]const f64, output: [*]f64, window: Window) void {
    const a = csr.boundaries[tile];
    const b = csr.boundaries[tile + 1];
    var point: usize = @intCast(a.point_offset);
    var weight: usize = if (pooled) 0 else @intCast(a.weight_offset);
    for (csr.groups[@intCast(a.group_offset)..@intCast(b.group_offset)], @as(usize, @intCast(a.group_offset))..) |group, group_index| {
        const count: usize = group.point_count;
        const terms = count * group.input_count;
        const points = csr.row_offsets[point..][0..count];
        const offset = if (pooled) @as(usize, @intCast(csr.group_weight_offsets[group_index])) else weight;
        const weights = csr.weights[offset..][0..terms];
        const source = input + @as(usize, group.first_input) * width;
        switch (group.input_count) {
            inline 1...8 => |channels| applyGroup(fused, complete, fixed_width, channels, width, points, weights, source, output, window),
            else => unreachable,
        }
        point += count;
        if (!pooled) weight += terms;
    }
}

fn applyRange(comptime fused: bool, comptime pooled: bool, comptime fixed_width: ?usize, csr: Compressed, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
    const output_rows = output.len / width;
    var tile = begin / csr.tile_rows;
    while (true) : (tile += 1) {
        const base = tile * csr.tile_rows;
        const rows = @min(csr.tile_rows, output_rows - base);
        const window: Window = .{ .first = @max(begin, base) - base, .end = @min(end - base, rows) };
        const target = output.ptr + base * width;
        if (window.first == 0 and window.end == rows)
            applyTile(fused, true, pooled, fixed_width, csr, tile, width, input.ptr, target, window)
        else
            applyTile(fused, false, pooled, fixed_width, csr, tile, width, input.ptr, target, window);
        if (window.end == end - base) break;
    }
}

/// Apply only after metadata and panel admission. Ranges may cut a tile;
/// no read or write of a destination outside [begin,end) is permitted.
/// Complete the optional W8 post-operation exactly once for every output
/// lane after all its ordered contributions (including empty rows).
pub fn applyValidated(comptime fused: bool, csr: Compressed, width: usize, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
    std.debug.assert(width != 0 and output.len % width == 0 and input.len % width == 0);
    const output_rows = output.len / width;
    std.debug.assert(begin <= end and end <= output_rows);
    if (begin == end) return;
    if (@TypeOf(finish) != indexed.StoreOnly) std.debug.assert(width == 8);
    switch (csr.group_weight_offsets.len != 0) {
        inline else => |pooled| switch (width) {
            inline 1, 2, 4, 8 => |w| applyRange(fused, pooled, w, csr, w, input, output, begin, end),
            else => applyRange(fused, pooled, null, csr, width, input, output, begin, end),
        },
    }
    if (@TypeOf(finish) != indexed.StoreOnly) {
        finish.empty(output[begin * width .. end * width], begin * width);
    }
}

const test_boundaries = [_]Boundary{
    .{ .group_offset = 0, .point_offset = 0, .weight_offset = 0 },
    .{ .group_offset = 2, .point_offset = 5, .weight_offset = 11 },
    .{ .group_offset = 4, .point_offset = 9, .weight_offset = 31 },
    .{ .group_offset = 5, .point_offset = 11, .weight_offset = 33 },
};
const test_groups = [_]Group{
    .{ .first_input = 1, .input_count = 3, .point_count = 3 },
    .{ .first_input = 0, .input_count = 1, .point_count = 2 },
    .{ .first_input = 2, .input_count = 2, .point_count = 2 },
    .{ .first_input = 0, .input_count = 8, .point_count = 2 },
    .{ .first_input = 7, .input_count = 1, .point_count = 2 },
};
const test_points = [_]u16{ 0, 2, 0, 1, 2, 3, 0, 0, 3, 1, 0 };
const test_weights = [_]f64{ 1, -2, 0.5, -0.0, 0.75, 2, 4, -1, -0.25, 2, -3, 0.125, 1, -0.5, 3, 1, 2, -1, -2, 3, 4, -5, 6, -0.0, 0.25, 1, -0.5, 2, -3, 4, 0.75, -1, 0.125 };
const test_csr: Compressed = .{ .tile_rows = 4, .boundaries = &test_boundaries, .groups = &test_groups, .row_offsets = &test_points, .weights = &test_weights };
// Independent ordered term list, not reconstructed by the implementation.
const test_rows = [_]usize{ 0, 0, 0, 2, 2, 2, 0, 0, 0, 1, 2, 7, 7, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 7, 7, 7, 7, 7, 7, 7, 7, 9, 8 };
const test_inputs = [_]usize{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 0, 0, 2, 3, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7 };

fn oracle(comptime fused: bool, width: usize, input: []const f64, output: []f64, begin: usize, end: usize) void {
    @setFloatMode(.strict);
    for (test_rows, test_inputs, test_weights) |row, col, weight| {
        if (row < begin or row >= end) continue;
        for (0..width) |lane| {
            const at = row * width + lane;
            const x = input[col * width + lane];
            output[at] = if (fused) @mulAdd(f64, weight, x, output[at]) else weight * x + output[at];
        }
    }
}
fn equalBits(a: []const f64, b: []const f64) !void {
    for (a, b) |x, y| try std.testing.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
}

test "tiled scatter ordered duplicate contributions and arbitrary cuts" {
    try validate(test_csr, 8, 10);
    for ([_]usize{ 1, 2, 3, 4, 6, 8, 9, 17, 81 }) |width| {
        var x_data: [8 * 81]f64 = undefined;
        var y_data: [10 * 81]f64 = undefined;
        var ref_data: [10 * 81]f64 = undefined;
        const x = x_data[0 .. 8 * width];
        const y = y_data[0 .. 10 * width];
        const ref = ref_data[0 .. 10 * width];
        inline for (.{ false, true }) |fused| {
            for (0..11) |begin| for (begin..11) |end| {
                for (y, 0..) |*v, i| v.* = if (i % 5 == 0) -0.0 else @as(f64, @floatFromInt(i % 13)) * 0x1.0000000000001p-4;
                @memcpy(ref, y);
                // Different input on the second application, same borrowed plan.
                for (0..2) |pass| {
                    for (x, 0..) |*v, i| v.* = @as(f64, @floatFromInt(@as(i32, @intCast((i + pass * 3) % 23)) - 11)) * 0x1.0000000000001p-5;
                    oracle(fused, width, x, ref, begin, end);
                    applyValidated(fused, test_csr, width, x, y, begin, end, indexed.StoreOnly{});
                    try equalBits(ref, y);
                }
            };
        }
    }
}

test "tiled scatter continuation consumes assigned lanes exactly once" {
    const width = 8;
    var x: [8 * width]f64 = undefined;
    var actual: [10 * width]f64 = undefined;
    var expected: [10 * width]f64 = undefined;
    var prior: [10 * width]f64 = undefined;
    var series: [10 * width]f64 = @splat(0.25);
    var expected_series = series;
    var visits: [10 * width]u32 = @splat(0);
    for (&x, 0..) |*v, j| v.* = @as(f64, @floatFromInt(@as(i32, @intCast(j % 17)) - 8)) * 0.125;
    for (&actual, &prior, 0..) |*y, *p, j| {
        y.* = if (j % 7 == 0) -0.0 else @as(f64, @floatFromInt(j % 13)) * 0.125;
        p.* = @as(f64, @floatFromInt(j % 11)) * 0.0625;
    }
    expected = actual;
    const Finish = struct {
        previous: []const f64,
        series: []f64,
        visits: []u32,
        pub fn empty(self: @This(), output: []f64, start: usize) void {
            @setFloatMode(.strict);
            for (output, 0..) |*v, j| {
                const i = start + j;
                v.* = 2 * v.* - self.previous[i];
                self.series[i] += 0.375 * v.*;
                self.visits[i] += 1;
            }
        }
    };
    const finish: Finish = .{ .previous = &prior, .series = &series, .visits = &visits };
    for ([_]usize{ 0, 3, 7 }, [_]usize{ 3, 7, 10 }) |begin, end| {
        oracle(true, width, &x, &expected, begin, end);
        for (begin * width..end * width) |i| {
            @setFloatMode(.strict);
            expected[i] = 2 * expected[i] - prior[i];
            expected_series[i] += 0.375 * expected[i];
        }
        applyValidated(true, test_csr, width, &x, &actual, begin, end, finish);
        try equalBits(&expected, &actual);
        try equalBits(&expected_series, &series);
    }
    for (visits) |v| try std.testing.expectEqual(@as(u32, 1), v);
}

test "tiled scatter validates all boundaries, extents and borrowed aliases" {
    try validate(test_csr, 8, 10);
    const invalid = error.InvalidArgument;
    var csr = test_csr;
    csr.tile_rows = 0;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    csr.tile_rows = 65537;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    try std.testing.expectError(error.ExtentOverflow, validate(test_csr, 8, std.math.maxInt(usize)));
    csr = test_csr;
    csr.boundaries = test_boundaries[0..3];
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    var boundaries = test_boundaries;
    csr.boundaries = &boundaries;
    boundaries[0].point_offset = 1;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    boundaries = test_boundaries;
    boundaries[1].group_offset = std.math.maxInt(u64);
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    boundaries = test_boundaries;
    boundaries[2].point_offset = 2;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    boundaries = test_boundaries;
    boundaries[2].weight_offset = 32;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    boundaries = test_boundaries;
    boundaries[3].weight_offset = 32;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    var groups = test_groups;
    csr = test_csr;
    csr.groups = &groups;
    groups[0].input_count = 0;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    groups[0].input_count = 9;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    groups = test_groups;
    groups[0].point_count = 0;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    groups[0].point_count = std.math.maxInt(u32);
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    groups = test_groups;
    groups[4].first_input = std.math.maxInt(u32);
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    var points = test_points;
    csr = test_csr;
    csr.row_offsets = &points;
    points[10] = 2; // The final tile has only two rows.
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    var weights = test_weights;
    csr = test_csr;
    csr.weights = &weights;
    weights[0] = std.math.nan(f64);
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    weights[0] = std.math.inf(f64);
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    // Every pair of shared metadata ranges is rejected before reading them.
    var alias_data: [512]u8 align(8) = undefined;
    const b: [*]const Boundary = @ptrCast(&alias_data);
    const g: [*]const Group = @ptrCast(&alias_data);
    const p: [*]const u16 = @ptrCast(&alias_data);
    const w: [*]const f64 = @ptrCast(&alias_data);
    for (0..4) |i| for (i + 1..4) |j| {
        csr = test_csr;
        if (i == 0 or j == 0) csr.boundaries = b[0..test_boundaries.len];
        if (i == 1 or j == 1) csr.groups = g[0..test_groups.len];
        if (i == 2 or j == 2) csr.row_offsets = p[0..test_points.len];
        if (i == 3 or j == 3) csr.weights = w[0..test_weights.len];
        try std.testing.expectError(error.Aliasing, validate(csr, 8, 10));
    };
    const edge_boundaries = [_]Boundary{ .{ .group_offset = 0, .point_offset = 0, .weight_offset = 0 }, .{ .group_offset = 1, .point_offset = 1, .weight_offset = 1 } };
    var edge_group = [_]Group{.{ .first_input = 0, .input_count = 1, .point_count = 1 }};
    const edge: Compressed = .{ .tile_rows = 65536, .boundaries = &edge_boundaries, .groups = &edge_group, .row_offsets = &.{65535}, .weights = &.{1.0} };
    try validate(edge, 1, 65536);
    try std.testing.expectError(invalid, validate(edge, 1, 65535));
    if (@bitSizeOf(usize) >= 64) {
        const max_inputs: usize = @as(usize, std.math.maxInt(u32)) + 1;
        edge_group[0].first_input = std.math.maxInt(u32);
        try validate(edge, max_inputs, 65536);
        try std.testing.expectError(invalid, validate(edge, max_inputs + 1, 65536));
    }
    const empty: Compressed = .{ .tile_rows = 1, .boundaries = test_boundaries[0..1], .groups = &.{}, .row_offsets = &.{}, .weights = &.{} };
    try validate(empty, 0, 0);
}

test "tiled scatter balances weighted work with whole tile boundaries" {
    try validate(test_csr, 8, 10);
    var two: [2]usize = undefined;
    try std.testing.expect(balance(test_csr, 10, &two));
    try std.testing.expectEqualSlices(usize, &.{ 4, 10 }, &two);
    var three: [3]usize = undefined;
    try std.testing.expect(balance(test_csr, 10, &three));
    try std.testing.expectEqualSlices(usize, &.{ 4, 8, 10 }, &three);
    var one: [1]usize = undefined;
    try std.testing.expect(balance(test_csr, 10, &one));
    try std.testing.expectEqualSlices(usize, &.{10}, &one);
    var four: [4]usize = undefined;
    try std.testing.expect(!balance(test_csr, 10, &four));
}

test "pooled tiled scatter retains logical order and weight-balanced cuts" {
    const offsets = [_]u64{ 0, 9, 11, 15, 10 };
    // The last group partially overlaps the second and third groups' spans,
    // in another tile, without requiring contiguous or monotone pool writes.
    var csr = test_csr;
    csr.group_weight_offsets = &offsets;
    csr.weights = test_weights[0..31];
    try validate(csr, 8, 10);
    var linear = test_weights;
    linear[31] = test_weights[10];
    linear[32] = test_weights[11];
    var reference = test_csr;
    reference.weights = &linear;
    try validate(reference, 8, 10);
    var a: [2]usize = undefined;
    var b: [2]usize = undefined;
    try std.testing.expect(balance(csr, 10, &a));
    try std.testing.expect(balance(reference, 10, &b));
    try std.testing.expectEqualSlices(usize, &a, &b);
    for ([_]usize{ 1, 2, 4, 8, 17 }) |width| {
        var input: [8 * 17]f64 = undefined;
        var actual: [10 * 17]f64 = undefined;
        var expected: [10 * 17]f64 = undefined;
        const x = input[0 .. width * 8];
        const y = actual[0 .. width * 10];
        const ref = expected[0 .. width * 10];
        for (x, 0..) |*v, j| v.* = @as(f64, @floatFromInt(@as(i32, @intCast(j % 19)) - 9)) * 0x1.0000000000001p-5;
        inline for (.{ false, true }) |fused| {
            for (0..11) |begin| for (begin..11) |end| {
                for (y, 0..) |*v, j| {
                    v.* = if (j % 7 == 0) -0.0 else @as(f64, @floatFromInt(j % 11)) * 0.125;
                }
                @memcpy(ref, y);
                applyValidated(fused, reference, width, x, ref, begin, end, indexed.StoreOnly{});
                for (0..2) |_| {
                    applyValidated(fused, csr, width, x, y, begin, end, indexed.StoreOnly{});
                    try equalBits(y, ref);
                    applyValidated(fused, reference, width, x, ref, begin, end, indexed.StoreOnly{});
                }
            };
        }
    }
}

test "pooled tiled scatter rejects bad logical and physical extents" {
    const invalid = error.InvalidArgument;
    var csr = test_csr;
    var offsets = [_]u64{ 0, 9, 11, 15, 9 };
    csr.weights = test_weights[0..31];
    csr.group_weight_offsets = &offsets;
    try validate(csr, 8, 10);
    csr.group_weight_offsets = offsets[0..4];
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    csr.group_weight_offsets = &offsets;
    offsets[4] = 30;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    offsets[4] = std.math.maxInt(u64);
    if (@bitSizeOf(usize) == 64) {
        try std.testing.expectError(invalid, validate(csr, 8, 10));
    } else {
        try std.testing.expectError(error.ExtentOverflow, validate(csr, 8, 10));
    }
    offsets[4] = 9;
    var boundaries = test_boundaries;
    csr.boundaries = &boundaries;
    boundaries[3].weight_offset = 31;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    boundaries[3].weight_offset = std.math.maxInt(u64);
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    boundaries = test_boundaries;
    boundaries[2].weight_offset = 34;
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    boundaries = test_boundaries;
    var weights = test_weights;
    csr.weights = &weights;
    weights[32] = std.math.nan(f64); // Unreferenced physical pool entries are still validated.
    try std.testing.expectError(invalid, validate(csr, 8, 10));
    weights[32] = 1;
    var alias_bytes: [512]u8 align(8) = undefined;
    const group_offsets: [*]const u64 = @ptrCast(&alias_bytes);
    csr.group_weight_offsets = group_offsets[0..5];
    const originals = csr;
    for (0..4) |i| {
        csr = originals;
        switch (i) {
            0 => csr.boundaries = @as([*]const Boundary, @ptrCast(&alias_bytes))[0..4],
            1 => csr.groups = @as([*]const Group, @ptrCast(&alias_bytes))[0..5],
            2 => csr.row_offsets = @as([*]const u16, @ptrCast(&alias_bytes))[0..11],
            3 => csr.weights = @as([*]const f64, @ptrCast(&alias_bytes))[0..31],
            else => unreachable,
        }
        try std.testing.expectError(error.Aliasing, validate(csr, 8, 10));
    }
}
