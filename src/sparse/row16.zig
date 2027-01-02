// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered borrowed CSR with two-byte indices. Each row header has a
//! 31-bit term offset, a split-page tag, and a 32-bit base or low-page count.
//! The terminal header is the untagged term count. Weight order is unchanged.
const std = @import("std");
const indexed = @import("indexed_rows.zig");
const blocks = @import("../numerics/row_block.zig");

pub const offset_mask: u64 = 0x7fff_ffff;
const split_tag: u64 = 0x8000_0000;
const page: usize = 65536;

pub const Compressed = struct {
    offsets: []const u64,
    indices: []const u16,
    weights: []const f64,
};

fn overlaps(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const p = @intFromPtr(a.ptr);
    const q = @intFromPtr(b.ptr);
    return if (p <= q) q - p < a.len else p - q < b.len;
}

fn offset(header: u64) usize {
    return @intCast(header & offset_mask);
}

const Row = struct {
    indices: []const u16,
    weights: []const f64,
    base: usize,
    split: usize,

    inline fn sourceBase(self: Row, term: usize) usize {
        return if (term < self.split) self.base else page;
    }

    inline fn boundary(self: Row, term: usize) usize {
        return if (term < self.split) self.split else self.indices.len;
    }
};

fn rowAt(csr: Compressed, row: usize) Row {
    const header = csr.offsets[row];
    const begin = offset(header);
    const end = offset(csr.offsets[row + 1]);
    const meta: usize = @intCast(header >> 32);
    const split = (header & split_tag) != 0;
    return .{
        .indices = csr.indices[begin..end],
        .weights = csr.weights[begin..end],
        .base = if (split) 0 else meta,
        .split = if (split) meta else end - begin,
    };
}

/// Validate the complete header stream before forming row slices. Recheck
/// every decoded column, including tails and the maximum uint32 endpoint.
pub fn validate(csr: Compressed, input_rows: usize, output_rows: usize) indexed.Error!void {
    const n = std.math.add(usize, output_rows, 1) catch return error.ExtentOverflow;
    if (csr.offsets.len != n or csr.indices.len != csr.weights.len or csr.weights.len > offset_mask or
        (input_rows != 0 and input_rows - 1 > std.math.maxInt(u32))) return error.InvalidArgument;
    if (csr.offsets.len > std.math.maxInt(isize) / @sizeOf(u64) or
        csr.weights.len > std.math.maxInt(isize) / @sizeOf(f64)) return error.ExtentOverflow;
    const headers = std.mem.sliceAsBytes(csr.offsets);
    const columns = std.mem.sliceAsBytes(csr.indices);
    const weights = std.mem.sliceAsBytes(csr.weights);
    if (overlaps(headers, columns) or overlaps(headers, weights) or overlaps(columns, weights)) return error.Aliasing;
    if (offset(csr.offsets[0]) != 0 or csr.offsets[output_rows] != csr.weights.len) return error.InvalidArgument;
    for (csr.offsets[0..output_rows], csr.offsets[1..]) |a, b| {
        const begin = offset(a);
        const end = offset(b);
        if (begin > end or end > csr.weights.len) return error.InvalidArgument;
        if (begin == end and a != begin) return error.InvalidArgument;
        if ((a & split_tag) != 0) {
            const count = a >> 32;
            if (count == 0 or count >= end - begin) return error.InvalidArgument;
        }
    }
    // Check finite weights separately from the hot path. The handle borrows
    // immutable arrays until release, so a second scan is unnecessary.
    for (csr.weights) |weight| if (!std.math.isFinite(weight)) return error.InvalidArgument;
    for (0..output_rows) |row| {
        const v = rowAt(csr, row);
        for (v.indices, 0..) |i, j| {
            const slot: u64 = @as(u64, v.sourceBase(j)) + i;
            if (slot >= input_rows) return error.InvalidArgument;
        }
    }
}

// Fixed source pointer per segment. In the common base-mode row there is
// only one segment. No running delta dependency or per-term high-page test.
fn addRange(comptime fused: bool, sum: anytype, row: Row, width: usize, input: [*]const f64, first: usize, end: usize) void {
    var begin = first;
    while (begin < end) {
        const stop = @min(end, row.boundary(begin));
        const src = input + row.sourceBase(begin) * width;
        for (begin..stop) |j| sum.add(fused, row.weights[j], src + @as(usize, row.indices[j]) * width);
        begin = stop;
    }
}

// Retain two independent accumulation chains, just as accumulateNarrow in
// indexed_rows.zig. Split only at one of the two rows' page boundaries.
fn addCommon(comptime fused: bool, left: anytype, right: @TypeOf(left), a: Row, b: Row, width: usize, input: [*]const f64, common: usize) void {
    var begin: usize = 0;
    while (begin < common) {
        const end = @min(common, a.boundary(begin), b.boundary(begin));
        const input_a = input + a.sourceBase(begin) * width;
        const input_b = input + b.sourceBase(begin) * width;
        for (begin..end) |j| {
            left.add(fused, a.weights[j], input_a + @as(usize, a.indices[j]) * width);
            right.add(fused, b.weights[j], input_b + @as(usize, b.indices[j]) * width);
        }
        begin = end;
    }
}

fn narrow(comptime fused: bool, comptime width: usize, csr: Compressed, input: [*]const f64, output: [*]f64, begin: usize, end: usize) void {
    const Fragment = blocks.Fragment(width, 1);
    var i = begin;
    while (i < end) {
        const a = rowAt(csr, i);
        if (a.indices.len == 0) {
            i += 1;
            continue;
        }
        const out = output + i * width;
        var left = Fragment.load(out, width);
        if (i + 1 < end) {
            const b = rowAt(csr, i + 1);
            if (b.indices.len != 0) {
                var right = Fragment.load(out + width, width);
                const common = @min(a.indices.len, b.indices.len);
                addCommon(fused, &left, &right, a, b, width, input, common);
                addRange(fused, &left, a, width, input, common, a.indices.len);
                addRange(fused, &right, b, width, input, common, b.indices.len);
                left.store(out);
                right.store(out + width);
                i += 2;
                continue;
            }
        }
        addRange(fused, &left, a, width, input, 0, a.indices.len);
        left.store(out);
        i += 1;
    }
}

// Ordinary wider panels and the W8 continuation use the existing fragment
// selection. No uncompressed index copy is required.
fn General(comptime fused: bool, comptime Finish: type) type {
    return struct {
        row: Row,
        input: [*]const f64,
        output: [*]f64,
        width: usize,
        finish: Finish,
        position: if (Finish == indexed.StoreOnly) void else usize,

        pub inline fn block(self: @This(), comptime Fragment: type, first: usize, size: usize) void {
            var sum = Fragment.load(self.output + first, size);
            addRange(fused, &sum, self.row, self.width, self.input + first, 0, self.row.indices.len);
            if (comptime Finish == indexed.StoreOnly)
                sum.store(self.output + first)
            else
                self.finish.store(sum, self.output + first, self.position + first);
        }
    };
}

/// Caller has validated metadata, panel shape and disjoint output ranges.
/// No allocation or arithmetic-order change during application.
pub fn applyValidated(comptime fused: bool, csr: Compressed, width: usize, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
    const Finish = @TypeOf(finish);
    if (comptime Finish == indexed.StoreOnly) {
        switch (width) {
            inline 1, 2, 4 => |w| return narrow(fused, w, csr, input.ptr, output.ptr, begin, end),
            else => {},
        }
    }
    for (begin..end) |i| {
        const a = rowAt(csr, i);
        if (a.indices.len == 0) {
            finish.empty(output[i * width ..][0..width], i * width);
            continue;
        }
        const row = General(fused, Finish){
            .row = a,
            .input = input.ptr,
            .output = output.ptr + i * width,
            .width = width,
            .finish = finish,
            .position = if (Finish == indexed.StoreOnly) {} else i * width,
        };
        // Continuations consume each output lane exactly once. Only complete W8
        // fragments are admitted by the shared panel continuation contract.
        if (comptime Finish != indexed.StoreOnly) {
            std.debug.assert(width == 8);
            if (comptime blocks.group_rows == blocks.wide_group)
                row.block(blocks.Fragment(8, 1), 0, 8)
            else
                row.block(blocks.Fragment(2, 4), 0, 8);
        } else blocks.visit(.accumulate, width, row);
    }
}

const test_offsets = [_]u64{
    @as(u64, 89999) << 32,
    (@as(u64, 3) << 32) | split_tag | 4,
    10,
    (@as(u64, 3) << 32) | 10,
    (@as(u64, 65536) << 32) | 14,
    (@as(u64, 65535) << 32) | 17,
    19,
};
const test_lows = [_]u16{ 1, 4, 0, 2, 0, 1, 1, 0, 4464, 24464, 0, 1, 0, 4, 1, 2, 0, 0, 1 };
const test_columns = [_]u32{ 90000, 90003, 89999, 90001, 0, 1, 1, 65536, 70000, 90000, 3, 4, 3, 7, 65537, 65538, 65536, 65535, 65536 };
const test_weights = [_]f64{ 1.0, -1.0, 0.25, -0.0, 1.0, -1.0, 0.0, 0.25, 2.0, -3.0, 1.0, 2.0, -4.0, 0.5, 0.5, -0.75, 2.0, 1.0, -1.0 };
const test_csr: Compressed = .{ .offsets = &test_offsets, .indices = &test_lows, .weights = &test_weights };

fn bits(x: f64) u64 {
    return @bitCast(x);
}

test "row16 ordered scatter preserves base, two-page, empty and partial ranges" {
    try validate(test_csr, 90004, 6);
    for ([_]usize{ 1, 2, 3, 4, 6, 8, 17 }) |width| {
        const input = try std.testing.allocator.alloc(f64, 90004 * width + 2);
        defer std.testing.allocator.free(input);
        const x = input[1..][0 .. 90004 * width];
        for (x, 0..) |*v, j| v.* = @as(f64, @floatFromInt(@as(i64, @intCast(j % 173)) - 86)) * 0x1.0000000000001p-7;
        const out = try std.testing.allocator.alloc(f64, 6 * width + 2);
        defer std.testing.allocator.free(out);
        const ref = try std.testing.allocator.alloc(f64, 6 * width);
        defer std.testing.allocator.free(ref);
        const y = out[1..][0 .. 6 * width];
        inline for (.{ false, true }) |fused| {
            for (0..7) |start| for (start..7) |end| {
                @memset(out, -0.0);
                @memset(ref, -0.0);
                for (start..end) |row| {
                    for (0..width) |lane| {
                        var acc: f64 = -0.0;
                        for (offset(test_offsets[row])..offset(test_offsets[row + 1])) |j| {
                            const value = x[@as(usize, test_columns[j]) * width + lane];
                            @setFloatMode(.strict);
                            acc = if (fused) @mulAdd(f64, test_weights[j], value, acc) else test_weights[j] * value + acc;
                        }
                        ref[row * width + lane] = acc;
                    }
                }
                applyValidated(fused, test_csr, width, x, y, start, end, indexed.StoreOnly{});
                for (ref, y) |a, b| try std.testing.expectEqual(bits(a), bits(b));
                try std.testing.expectEqual(bits(-0.0), bits(out[0]));
                try std.testing.expectEqual(bits(-0.0), bits(out[out.len - 1]));
            };
        }
    }
}

test "row16 rejects malformed headers, alias, nonfinite weights and decoded overflow" {
    var offsets = test_offsets;
    var lows = test_lows;
    var weights = test_weights;
    const csr: Compressed = .{ .offsets = &offsets, .indices = &lows, .weights = &weights };
    offsets[2] = 3;
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    offsets[2] = test_offsets[2] | (@as(u64, 1) << 32);
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    offsets = test_offsets;
    offsets[2] |= split_tag;
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    offsets = test_offsets;
    offsets[1] = split_tag | 4;
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    offsets[1] = (@as(u64, 6) << 32) | split_tag | 4;
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    offsets = test_offsets;
    offsets[6] |= split_tag;
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    offsets = test_offsets;
    lows[0] = std.math.maxInt(u16);
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    lows = test_lows;
    weights[0] = std.math.nan(f64);
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    weights[0] = std.math.inf(f64);
    try std.testing.expectError(error.InvalidArgument, validate(csr, 90004, 6));
    weights = test_weights;
    try validate(csr, 90004, 6);
    const aligned = [_]u64{ 0, 1 };
    const aliased: Compressed = .{ .offsets = &aligned, .indices = &.{0}, .weights = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(aligned[0..1])) };
    try std.testing.expectError(error.Aliasing, validate(aliased, 1, 1));
    if (@bitSizeOf(usize) >= 64) {
        const columns: usize = @as(usize, std.math.maxInt(u32)) + 1;
        const max_offsets = [_]u64{ @as(u64, std.math.maxInt(u32)) << 32, 1 };
        try validate(.{ .offsets = &max_offsets, .indices = &.{0}, .weights = &.{1.0} }, columns, 1);
        try std.testing.expectError(error.InvalidArgument, validate(.{ .offsets = &max_offsets, .indices = &.{1}, .weights = &.{1.0} }, columns, 1));
        try std.testing.expectError(error.InvalidArgument, validate(.{ .offsets = &max_offsets, .indices = &.{0}, .weights = &.{1.0} }, columns + 1, 1));
    }
}

test "row16 W8 continuation consumes every lane once including empty rows" {
    const width = 8;
    const x = try std.testing.allocator.alloc(f64, 90004 * width);
    defer std.testing.allocator.free(x);
    @memset(x, 1.0);
    var y: [6 * width]f64 = @splat(1.0);
    var visits: [6 * width]u32 = @splat(0);
    const Finish = struct {
        visits: []u32,
        pub fn store(self: @This(), sum: anytype, out: [*]f64, position: usize) void {
            sum.store(out);
            const size = sum.values.len * @typeInfo(@TypeOf(sum.values[0])).vector.len;
            self.empty(out[0..size], position);
        }
        pub fn empty(self: @This(), out: []f64, position: usize) void {
            for (out, self.visits[position..][0..out.len]) |*v, *count| {
                v.* += 2.0;
                count.* += 1;
            }
        }
    };
    applyValidated(true, test_csr, width, x, &y, 1, 4, Finish{ .visits = &visits });
    for (0..6) |row| {
        var expected: f64 = 1.0;
        if (row >= 1 and row < 4) {
            for (test_weights[offset(test_offsets[row])..offset(test_offsets[row + 1])]) |w| expected = @mulAdd(f64, w, 1.0, expected);
            expected += 2.0;
        }
        for (y[row * width ..][0..width], visits[row * width ..][0..width]) |v, count| {
            try std.testing.expectEqual(expected, v);
            try std.testing.expectEqual(@as(u32, @intFromBool(row >= 1 and row < 4)), count);
        }
    }
}

test "row16 offsets retain exactly the ordinary weighted task balance" {
    var offsets: [257]u64 = @splat(0);
    var headers: [257]u64 = @splat(0);
    for (0..256) |row| {
        const count: u64 = if (row < 32) 19 else @intFromBool(row % 3 == 0);
        offsets[row + 1] = offsets[row] + count;
        // Vary upper bits independently of the number of terms. Include
        // tagged and base rows; no metadata contributes to partition work.
        headers[row] = offsets[row] | (if (count > 1 and row % 2 == 0)
            (@as(u64, 2) << 32) | split_tag
        else if (count != 0)
            @as(u64, @intCast(row)) << 32
        else
            0);
    }
    headers[256] = offsets[256];
    inline for (.{ 1, 2, 4, 7, 16 }) |parts| {
        var reference: [parts]usize = undefined;
        var actual: [parts]usize = undefined;
        const expected = indexed.balanceScatter(&offsets, &reference);
        try std.testing.expectEqual(expected, indexed.balanceScatterMasked(offset_mask, &headers, &actual));
        if (expected) try std.testing.expectEqualSlices(usize, &reference, &actual);
    }
}
