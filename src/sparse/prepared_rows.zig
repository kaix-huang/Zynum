// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Immutable CSR panel rows in caller-provided storage. Consecutive rows
//! with identical index sequences share one copy of those indices. Keep
//! each index in the smallest exact representation for the input row count.
//! Eight consecutive indices need only one base. Repeated weight sequences
//! can share storage independently of the input index sequence.
const std = @import("std");
const blocks = @import("../numerics/row_block.zig");
const storage_math = @import("../numerics/storage.zig");
const indexed = @import("indexed_rows.zig");
const row16 = @import("row16.zig");
const tiled = @import("tiled_scatter.zig");

pub const Error = indexed.Error;

// Fixed eight-byte region alignment, including on 32-bit targets.
const Group = struct {
    row_end: usize align(8),
    index_end: usize align(8),
    weight_start: usize align(8),
    term_count: usize align(8) = 0,
};

const IndexKind = enum {
    compact,
    medium,
    full,

    fn choose(input_rows: usize) IndexKind {
        if (input_rows == 0 or input_rows - 1 <= std.math.maxInt(u16)) return .compact;
        if (input_rows - 1 <= std.math.maxInt(u32)) return .medium;
        return .full;
    }

    fn size(self: IndexKind) usize {
        return switch (self) {
            .compact => @sizeOf(u16),
            .medium => @sizeOf(u32),
            .full => @sizeOf(u64),
        };
    }

    fn Element(comptime self: IndexKind) type {
        return switch (self) {
            .compact => u16,
            .medium => u32,
            .full => u64,
        };
    }
};

const Indices = union(IndexKind) {
    compact: []const u16,
    medium: []const u32,
    full: []const u64,
};

pub const Layout = struct {
    bytes: usize,
    group_bytes: usize,
    index_end_bytes: usize,
    index_count: usize,
    index_kind: IndexKind,
    input_rows: usize,
    output_rows: usize,
};

fn layoutFor(input_rows: usize, output_rows: usize, groups: usize, indices: usize, weights: usize) Error!Layout {
    const group_bytes = storage_math.byteLength(groups, @sizeOf(Group)) catch return error.ExtentOverflow;
    const index_kind = IndexKind.choose(input_rows);
    const index_bytes = storage_math.byteLength(indices, index_kind.size()) catch return error.ExtentOverflow;
    const weight_bytes = storage_math.byteLength(weights, @sizeOf(f64)) catch return error.ExtentOverflow;
    const index_end = std.math.add(usize, group_bytes, index_bytes) catch return error.ExtentOverflow;
    const padded = std.math.add(usize, index_end, 7) catch return error.ExtentOverflow;
    const index_end_bytes = padded & ~@as(usize, 7);
    const bytes = std.math.add(usize, index_end_bytes, weight_bytes) catch return error.ExtentOverflow;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    return .{
        .bytes = bytes,
        .group_bytes = group_bytes,
        .index_end_bytes = index_end_bytes,
        .index_count = indices,
        .index_kind = index_kind,
        .input_rows = input_rows,
        .output_rows = output_rows,
    };
}

// Keep a bounded dictionary of earlier spans, keyed by weight samples.
// An exact bitwise comparison is authoritative. A collision merely copies
// the span again. The output order, indices and accumulation never change.
// The bounded lookup is local to preparation. Only exact matches can
// share an offset, including the sign of zero and the payload of a NaN.
// Large inputs can skip the table without changing execution order.
const WeightCache = struct {
    const Slot = struct { source: u32, count: u32, packed_start: u32 };
    slots: [4096]Slot = @splat(.{ .source = 0, .count = 0, .packed_start = 0 }),

    fn lookup(self: *WeightCache, source: []const indexed.Entry, first: usize, end: usize, weight_position: usize) ?usize {
        const n = end - first;
        if (n < 8 or source.len > std.math.maxInt(u32)) return null;
        const terms = source[first..end];
        const sample = [_]u64{ n, @bitCast(terms[0].weight), @bitCast(terms[n / 4].weight), @bitCast(terms[n / 2].weight), @bitCast(terms[n - 1].weight) };
        const slot = &self.slots[std.hash.Wyhash.hash(0, std.mem.asBytes(&sample)) % self.slots.len];
        if (slot.count == n) {
            for (source[slot.source..][0..n], terms) |a, b| {
                if (@as(u64, @bitCast(a.weight)) != @as(u64, @bitCast(b.weight))) break;
            } else return slot.packed_start;
        }
        slot.* = .{ .source = @intCast(first), .count = @intCast(n), .packed_start = @intCast(weight_position) };
        return null;
    }
};

/// Validate all CSR descriptors and indices before measuring storage.
/// Hold the same CSR arrays immutable through pack.
pub fn measure(csr: indexed.Compressed, input_rows: usize, output_rows: usize) Error!Layout {
    try indexed.validateCompressed(csr, input_rows, output_rows);
    if (csr.entries.len == 0) return layoutFor(input_rows, output_rows, 0, 0, 0);
    var cache: WeightCache = .{};
    var weight_count: usize = 0;
    var groups: usize = 0;
    var indices: usize = 0;
    var row: usize = 0;
    while (row < output_rows) {
        indices += indexLength(rowEntries(csr, row));
        const begin: usize = @intCast(csr.offsets[row]);
        row = groupEnd(csr, row, output_rows);
        const end: usize = @intCast(csr.offsets[row]);
        if (cache.lookup(csr.entries, begin, end, weight_count) == null) weight_count += end - begin;
        groups += 1;
    }
    return layoutFor(input_rows, output_rows, groups, indices, weight_count);
}

fn rowEntries(csr: indexed.Compressed, row: usize) []const indexed.Entry {
    return csr.entries[@intCast(csr.offsets[row])..@intCast(csr.offsets[row + 1])];
}

// A run describes eight consecutive source rows, in their original
// order. All other sequences use ordinary exact indices.
fn blocked8(entries: []const indexed.Entry) bool {
    if (entries.len == 0 or entries.len % 8 != 0) return false;
    var start: usize = 0;
    while (start < entries.len) : (start += 8) {
        const base = entries[start].index;
        for (1..8) |i| {
            if (entries[start + i].index < base or entries[start + i].index - base != i) return false;
        }
    }
    return true;
}

fn indexLength(entries: []const indexed.Entry) usize {
    return if (blocked8(entries)) entries.len / 8 else entries.len;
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
        !std.meta.eql(layout, try measure(csr, layout.input_rows, layout.output_rows)))
        return error.InvalidArgument;

    return switch (layout.index_kind) {
        inline else => |kind| packIndices(kind, layout, csr, storage),
    };
}

fn packIndices(comptime kind: IndexKind, layout: Layout, csr: indexed.Compressed, storage: []align(8) u8) Error!Snapshot {
    const groups = region(Group, storage[0..layout.group_bytes]);
    const index_end = layout.group_bytes + layout.index_count * @sizeOf(kind.Element());
    const indices = region(kind.Element(), storage[layout.group_bytes..index_end]);
    @memset(storage[index_end..layout.index_end_bytes], 0);
    const weights = region(f64, storage[layout.index_end_bytes..]);
    var row: usize = 0;
    var weight_position: usize = 0;
    var cache: WeightCache = .{};
    var index_position: usize = 0;
    for (groups) |*group| {
        const head = rowEntries(csr, row);
        const next = groupEnd(csr, row, layout.output_rows);
        const len = indexLength(head);
        if (len != head.len) {
            for (indices[index_position..][0..len], 0..) |*index, i| index.* = @intCast(head[i * 8].index);
        } else {
            for (indices[index_position..][0..len], head) |*index, entry| index.* = @intCast(entry.index);
        }
        index_position += len;
        const begin: usize = @intCast(csr.offsets[row]);
        const end: usize = @intCast(csr.offsets[next]);
        const previous = cache.lookup(csr.entries, begin, end, weight_position);
        const start = previous orelse weight_position;
        if (previous == null) {
            for (weights[start..][0 .. end - begin], csr.entries[begin..end]) |*weight, entry| weight.* = entry.weight;
            weight_position += end - begin;
        }
        group.* = .{
            .row_end = next,
            .index_end = index_position,
            .weight_start = start,
            .term_count = head.len,
        };
        row = next;
    }
    std.debug.assert(weight_position == weights.len);
    return .{
        .input_rows = layout.input_rows,
        .output_rows = layout.output_rows,
        .groups = groups,
        .indices = @unionInit(Indices, @tagName(kind), indices),
        .weights = weights,
    };
}

// Fixed-width kernel. Every vector lane retains the original term order.
fn fixedRows(comptime fused: bool, comptime width: usize, comptime rows: usize, comptime blocked: bool, indices: anytype, weights: [*]const f64, count: usize, input: [*]const f64, output: [*]f64, finish: anytype, position: if (@TypeOf(finish) == indexed.StoreOnly) void else usize) void {
    const lanes = @min(width, 8);
    const Vec = @Vector(lanes, f64);
    const vectors = width / lanes;
    const Sums = [rows][vectors]Vec;
    const Inner = struct {
        inline fn update(sums: *Sums, weight: [*]const f64, terms: usize, t: usize, src: [*]const f64) void {
            @setFloatMode(.strict);
            inline for (0..vectors) |j| {
                const value: Vec = src[j * lanes ..][0..lanes].*;
                inline for (0..rows) |r| {
                    const factor: Vec = @splat(weight[r * terms + t]);
                    sums[r][j] = if (fused) @mulAdd(Vec, factor, value, sums[r][j]) else sums[r][j] + factor * value;
                }
            }
        }
    };
    var sums: Sums = undefined;
    inline for (0..rows) |r| {
        inline for (0..vectors) |j| sums[r][j] = output[r * width + j * lanes ..][0..lanes].*;
    }
    if (blocked) {
        for (0..count / 8) |block| {
            const i = @as(usize, @intCast(indices[block])) * width;
            inline for (0..8) |t| Inner.update(&sums, weights, count, block * 8 + t, input + i + t * width);
        }
    } else {
        for (0..count) |t| {
            const i = @as(usize, @intCast(indices[t])) * width;
            Inner.update(&sums, weights, count, t, input + i);
        }
    }
    inline for (0..rows) |r| {
        inline for (0..vectors) |j| {
            if (comptime @TypeOf(finish) == indexed.StoreOnly)
                output[r * width + j * lanes ..][0..lanes].* = sums[r][j]
            else
                finish.storeVector(sums[r][j], output + r * width + j * lanes, position + r * width + j * lanes);
        }
    }
}

// Merge two independent, blocked-eight index streams. Equal block
// heads share input loads. Either nonmatching stream advances alone.
// This retains the original order for each output row even when the
// streams contain duplicate or nonmonotone blocks.
fn mergeBlocked(comptime fused: bool, comptime width: usize, comptime left_rows: usize, comptime right_rows: usize, left: anytype, right: @TypeOf(left), left_weights: [*]const f64, right_weights: [*]const f64, nl: usize, nr: usize, input: [*]const f64, output: [*]f64, finish: anytype, position: if (@TypeOf(finish) == indexed.StoreOnly) void else usize) void {
    const lanes = @min(width, 8);
    const Vec = @Vector(lanes, f64);
    const vectors = width / lanes;
    const rows = left_rows + right_rows;
    const Sums = [rows][vectors]Vec;
    const Inner = struct {
        inline fn update(comptime use_left: bool, comptime use_right: bool, sums: *Sums, lw: [*]const f64, rw: [*]const f64, lcount: usize, rcount: usize, li: usize, ri: usize, src: [*]const f64) void {
            @setFloatMode(.strict);
            inline for (0..8) |term| {
                inline for (0..vectors) |v| {
                    const value: Vec = src[term * width + v * lanes ..][0..lanes].*;
                    if (use_left) inline for (0..left_rows) |r| {
                        const weight: Vec = @splat(lw[r * lcount + li * 8 + term]);
                        sums[r][v] = if (fused) @mulAdd(Vec, weight, value, sums[r][v]) else sums[r][v] + weight * value;
                    };
                    if (use_right) inline for (0..right_rows) |r| {
                        const weight: Vec = @splat(rw[r * rcount + ri * 8 + term]);
                        sums[left_rows + r][v] = if (fused) @mulAdd(Vec, weight, value, sums[left_rows + r][v]) else sums[left_rows + r][v] + weight * value;
                    };
                }
            }
        }
    };
    var sums: Sums = undefined;
    inline for (0..rows) |r| {
        inline for (0..vectors) |v| sums[r][v] = output[r * width + v * lanes ..][0..lanes].*;
    }
    var i: usize = 0;
    var j: usize = 0;
    while (i < nl / 8 and j < nr / 8) {
        const a: usize = @intCast(left[i]);
        const b: usize = @intCast(right[j]);
        if (a == b) {
            Inner.update(true, true, &sums, left_weights, right_weights, nl, nr, i, j, input + a * width);
            i += 1;
            j += 1;
        } else if (a < b) {
            Inner.update(true, false, &sums, left_weights, right_weights, nl, nr, i, j, input + a * width);
            i += 1;
        } else {
            Inner.update(false, true, &sums, left_weights, right_weights, nl, nr, i, j, input + b * width);
            j += 1;
        }
    }
    while (i < nl / 8) : (i += 1) {
        Inner.update(true, false, &sums, left_weights, right_weights, nl, nr, i, j, input + @as(usize, @intCast(left[i])) * width);
    }
    while (j < nr / 8) : (j += 1) {
        Inner.update(false, true, &sums, left_weights, right_weights, nl, nr, i, j, input + @as(usize, @intCast(right[j])) * width);
    }
    inline for (0..rows) |r| {
        inline for (0..vectors) |v| {
            if (comptime @TypeOf(finish) == indexed.StoreOnly)
                output[r * width + v * lanes ..][0..lanes].* = sums[r][v]
            else
                finish.storeVector(sums[r][v], output + r * width + v * lanes, position + r * width + v * lanes);
        }
    }
}

fn PackedTerms(comptime T: type) type {
    return struct {
        indices: [*]const T,
        weights: [*]const f64,
        blocked: bool,

        pub inline fn term(self: @This(), i: usize) indexed.Entry {
            const index = if (self.blocked) @as(u64, self.indices[i / 8]) + i % 8 else self.indices[i];
            return .{ .index = index, .weight = self.weights[i] };
        }
    };
}

const Borrowed = union(enum) {
    classic: indexed.Compressed,
    compact: indexed.CompactCompressed,
    run: indexed.RunCompressed,
    row16: row16.Compressed,
    tiled: tiled.Compressed,
};

pub const Snapshot = struct {
    input_rows: usize,
    output_rows: usize,
    groups: []const Group,
    indices: Indices,
    weights: []const f64,
    borrowed: ?Borrowed = null,
    // Skip boundary searches on every application of a uniform CSR.
    balance_scatter: bool = false,

    /// The caller has validated the entire CSR and protects its lifetime
    /// and immutability independently of the provider-owned handle.
    pub fn fromValidatedBorrowed(csr: indexed.Compressed, input_rows: usize, output_rows: usize) Snapshot {
        return .{
            .input_rows = input_rows,
            .output_rows = output_rows,
            .groups = &.{},
            .indices = .{ .compact = &.{} },
            .weights = &.{},
            .borrowed = .{ .classic = csr },
        };
    }

    /// As above, with separate caller-owned u32 columns and FP64 weights.
    pub fn fromValidatedBorrowedCompact(csr: indexed.CompactCompressed, input_rows: usize, output_rows: usize) Snapshot {
        return .{
            .input_rows = input_rows,
            .output_rows = output_rows,
            .groups = &.{},
            .indices = .{ .compact = &.{} },
            .weights = &.{},
            .borrowed = .{ .compact = csr },
        };
    }

    pub fn fromValidatedBorrowedRun(csr: indexed.RunCompressed, input_rows: usize, output_rows: usize) Snapshot {
        return .{
            .input_rows = input_rows,
            .output_rows = output_rows,
            .groups = &.{},
            .indices = .{ .compact = &.{} },
            .weights = &.{},
            .borrowed = .{ .run = csr },
        };
    }

    pub fn fromValidatedBorrowedRow16(csr: row16.Compressed, input_rows: usize, output_rows: usize) Snapshot {
        return .{
            .input_rows = input_rows,
            .output_rows = output_rows,
            .groups = &.{},
            .indices = .{ .compact = &.{} },
            .weights = &.{},
            .borrowed = .{ .row16 = csr },
        };
    }

    pub fn fromValidatedBorrowedTiled(csr: tiled.Compressed, input_rows: usize, output_rows: usize) Snapshot {
        return .{
            .input_rows = input_rows,
            .output_rows = output_rows,
            .groups = &.{},
            .indices = .{ .compact = &.{} },
            .weights = &.{},
            .borrowed = .{ .tiled = csr },
        };
    }

    pub fn borrowedTaskEnds(self: *const Snapshot, ends: []usize) ?[]const usize {
        if (!self.balance_scatter) return null;
        const borrowed = self.borrowed orelse return null;
        const balanced = switch (borrowed) {
            .classic => |csr| indexed.balanceScatter(csr.offsets, ends),
            .compact => |csr| indexed.balanceScatter(csr.offsets, ends),
            .run => |csr| indexed.balanceScatter(csr.offsets, ends),
            .row16 => |csr| indexed.balanceScatterMasked(row16.offset_mask, csr.offsets, ends),
            .tiled => |csr| tiled.balance(csr, self.output_rows, ends),
        };
        return if (balanced) ends else null;
    }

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
        if (begin == end) return;
        if (self.borrowed) |borrowed| switch (borrowed) {
            .classic => |csr| return indexed.applyValidated(fused, .{ .accumulate = csr }, width, input, output, begin, end),
            .compact => |csr| return indexed.accumulateCompact(fused, csr, width, input, output, begin, end),
            .row16 => |csr| return row16.applyValidated(fused, csr, width, input, output, begin, end, indexed.StoreOnly{}),
            .tiled => |csr| return tiled.applyValidated(fused, csr, width, input, output, begin, end, indexed.StoreOnly{}),
            .run => |csr| switch (width) {
                inline 2, 4, 8 => |w| return applyRunFixed(fused, w, csr, input, output, begin, end, indexed.StoreOnly{}),
                else => return indexed.accumulateRun(fused, csr, width, input, output, begin, end, indexed.StoreOnly{}),
            },
        };
        if (self.groups.len == 0) return;
        switch (self.indices) {
            inline else => |indices| self.applyIndices(fused, indices, width, input, output, begin, end, indexed.StoreOnly{}),
        }
    }

    /// The caller admits continuation for complete W8 NEON or ZMM rows.
    /// It supplies the post-operation for each finished output fragment
    /// and for ranges with no sparse contributions.
    pub fn applyContinuedW8(self: *const Snapshot, comptime fused: bool, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
        const width = 8;
        std.debug.assert(input.len == self.input_rows * width and output.len == self.output_rows * width);
        std.debug.assert(begin <= end and end <= self.output_rows);
        if (begin == end) return;
        if (self.borrowed) |borrowed| switch (borrowed) {
            .classic => |csr| return indexed.accumulateContinuedW8(fused, csr, input, output, begin, end, finish),
            .compact => |csr| return indexed.accumulateCompactContinuedW8(fused, csr, input, output, begin, end, finish),
            .row16 => |csr| return row16.applyValidated(fused, csr, width, input, output, begin, end, finish),
            .tiled => |csr| return tiled.applyValidated(fused, csr, width, input, output, begin, end, finish),
            .run => |csr| {
                if (comptime blocks.group_rows == blocks.wide_group)
                    return applyRunFixed(fused, 8, csr, input, output, begin, end, finish);
                return indexed.accumulateRun(fused, csr, 8, input, output, begin, end, finish);
            },
        };
        if (self.groups.len == 0) {
            finish.empty(output[begin * width .. end * width], begin * width);
            return;
        }
        switch (self.indices) {
            inline else => |indices| {
                if (comptime blocks.group_rows == blocks.wide_group)
                    self.applyFixed(fused, width, indices, input, output, begin, end, finish)
                else
                    self.applyIndices(fused, indices, width, input, output, begin, end, finish);
            },
        }
    }

    // The source owns both offset tables. Keep ordinary ranges in the
    // existing CSR fragment kernel, and reuse the blocked-eight kernel for
    // complete compressed rows without copying tokens or weights.
    fn applyRunFixed(comptime fused: bool, comptime width: usize, csr: indexed.RunCompressed, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
        var row = begin;
        while (row < end) {
            const current = indexed.runRow(csr, row);
            if (!current.blocked()) {
                var stop = row + 1;
                while (stop < end and !indexed.runRow(csr, stop).blocked()) : (stop += 1) {}
                indexed.accumulateRun(fused, csr, width, input, output, row, stop, finish);
                row = stop;
                continue;
            }
            const position = if (@TypeOf(finish) == indexed.StoreOnly) {} else row * width;
            if (row + 1 < end) {
                const next = indexed.runRow(csr, row + 1);
                if (next.blocked()) {
                    mergeBlocked(fused, width, 1, 1, current.indices.ptr, next.indices.ptr, current.weights.ptr, next.weights.ptr, current.weights.len, next.weights.len, input.ptr, output.ptr + row * width, finish, position);
                    row += 2;
                    continue;
                }
            }
            fixedRows(fused, width, 1, true, current.indices.ptr, current.weights.ptr, current.weights.len, input.ptr, output.ptr + row * width, finish, position);
            row += 1;
        }
    }

    fn applyFixed(self: *const Snapshot, comptime fused: bool, comptime width: usize, all_indices: anytype, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
        var group_index = self.locate(begin);
        var head: Group = if (group_index == 0)
            .{ .row_end = 0, .index_end = 0, .weight_start = 0 }
        else
            self.groups[group_index - 1];
        var row = begin;
        while (row < end) : (group_index += 1) {
            const group = self.groups[group_index];
            const count = group.term_count;
            const blocked = group.index_end - head.index_end != count;
            const stop = @min(end, group.row_end);
            if (blocked and count > 0 and stop < end) {
                const next = self.groups[group_index + 1];
                const next_stop = @min(end, next.row_end);
                const left_rows = stop - row;
                const right_rows = next_stop - stop;
                if (left_rows + right_rows <= 4 and next.term_count > 0 and next.index_end - group.index_end != next.term_count) {
                    const left = all_indices.ptr + head.index_end;
                    const right = all_indices.ptr + group.index_end;
                    const lw = self.weights.ptr + group.weight_start + (row - head.row_end) * count;
                    const rw = self.weights.ptr + next.weight_start;
                    switch (left_rows) {
                        inline 1...3 => |l| switch (right_rows) {
                            inline 1...4 - l => |r| mergeBlocked(fused, width, l, r, left, right, lw, rw, count, next.term_count, input.ptr, output.ptr + row * width, finish, if (@TypeOf(finish) == indexed.StoreOnly) {} else row * width),
                            else => unreachable,
                        },
                        else => unreachable,
                    }
                    row = next_stop;
                    head = next;
                    group_index += 1;
                    continue;
                }
            }
            if (count == 0) {
                if (comptime @TypeOf(finish) != indexed.StoreOnly)
                    finish.empty(output[row * width .. stop * width], row * width);
                row = stop;
            } else {
                const indices = all_indices.ptr + head.index_end;
                var weights = self.weights.ptr + group.weight_start + (row - head.row_end) * count;
                while (stop - row >= 4) : (row += 4) {
                    if (blocked) fixedRows(fused, width, 4, true, indices, weights, count, input.ptr, output.ptr + row * width, finish, if (@TypeOf(finish) == indexed.StoreOnly) {} else row * width) else fixedRows(fused, width, 4, false, indices, weights, count, input.ptr, output.ptr + row * width, finish, if (@TypeOf(finish) == indexed.StoreOnly) {} else row * width);
                    weights += 4 * count;
                }
                switch (stop - row) {
                    inline 1...3 => |n| {
                        if (blocked) fixedRows(fused, width, n, true, indices, weights, count, input.ptr, output.ptr + row * width, finish, if (@TypeOf(finish) == indexed.StoreOnly) {} else row * width) else fixedRows(fused, width, n, false, indices, weights, count, input.ptr, output.ptr + row * width, finish, if (@TypeOf(finish) == indexed.StoreOnly) {} else row * width);
                    },
                    0 => {},
                    else => unreachable,
                }
                row = stop;
            }
            head = group;
        }
    }

    fn applyIndices(self: *const Snapshot, comptime fused: bool, all_indices: anytype, width: usize, input: []const f64, output: []f64, begin: usize, end: usize, finish: anytype) void {
        if (comptime @TypeOf(finish) == indexed.StoreOnly and blocks.group_rows == blocks.wide_group) {
            switch (width) {
                inline 1, 2, 4, 8, 16, 32 => |w| return self.applyFixed(fused, w, all_indices, input, output, begin, end, finish),
                else => {},
            }
        }
        const Terms = PackedTerms(@TypeOf(all_indices[0]));
        // Full contiguous panels fit a register-sized group. Preserve the
        // original fused pairing policy for other widths.
        const regular = width == 4 or width == 8 or width == 16;
        const lanes = @min(8, std.simd.suggestVectorLength(f64) orelse 1);
        const budget: usize = if (blocks.many_registers) 16 else 8;
        const limit: usize = if (regular)
            @min(4, budget / (1 + (width - 1) / lanes))
        else if (fused and width >= 8) 4 else 1;

        var group_index = self.locate(begin);
        var head: Group = if (group_index == 0)
            .{ .row_end = 0, .index_end = 0, .weight_start = 0 }
        else
            self.groups[group_index - 1];
        var row = begin;
        while (row < end) : (group_index += 1) {
            const group = self.groups[group_index];
            const count = group.term_count;
            const blocked = group.index_end - head.index_end != count;
            const stop = @min(end, group.row_end);
            if (count == 0) {
                if (comptime @TypeOf(finish) != indexed.StoreOnly)
                    finish.empty(output[row * width .. stop * width], row * width);
                row = stop;
            } else {
                const indices = all_indices.ptr + head.index_end;
                var weights = self.weights.ptr + group.weight_start + (row - head.row_end) * count;
                if (blocks.pair_updates and limit >= 2 and count >= 4) {
                    while (stop - row >= 2) {
                        const group_rows = if (regular) @min(stop - row, limit) else if (stop - row >= 4) @as(usize, 4) else 2;
                        switch (group_rows) {
                            inline 2...4 => |n| {
                                var sources: [n]Terms = undefined;
                                inline for (&sources, 0..) |*source, i|
                                    source.* = .{ .indices = indices, .weights = weights + i * count, .blocked = blocked };
                                if (comptime @TypeOf(finish) == indexed.StoreOnly)
                                    indexed.reduce(fused, sources, count, width, input.ptr, output.ptr + row * width)
                                else
                                    indexed.reduceWithStore(fused, sources, count, width, input.ptr, output.ptr + row * width, finish, row * width);
                            },
                            else => unreachable,
                        }
                        row += group_rows;
                        weights += group_rows * count;
                    }
                }

                while (row < stop) : (row += 1) {
                    const sources = [_]Terms{.{ .indices = indices, .weights = weights, .blocked = blocked }};
                    if (comptime @TypeOf(finish) == indexed.StoreOnly)
                        indexed.reduce(fused, sources, count, width, input.ptr, output.ptr + row * width)
                    else
                        indexed.reduceWithStore(fused, sources, count, width, input.ptr, output.ptr + row * width, finish, row * width);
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
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, max / 2, 1));
    try std.testing.expectError(error.ExtentOverflow, layoutFor(0, 0, 0, 0, std.math.maxInt(isize) / 8 + 1));
}

fn checkPacking(input_rows: usize, expected_kind: IndexKind) !void {
    const entries = [_]indexed.Entry{
        .{ .index = 0, .weight = 1 },
        .{ .index = input_rows - 1, .weight = 2 },
        .{ .index = 0, .weight = 3 },
    };
    const csr: indexed.Compressed = .{ .offsets = &.{ 0, 3 }, .entries = &entries };
    const layout = try measure(csr, input_rows, 1);
    try std.testing.expectEqual(expected_kind, layout.index_kind);
    try std.testing.expectEqual(@as(usize, 3), layout.index_count);
    try std.testing.expectEqual(@as(usize, 0), layout.index_end_bytes % 8);
    try std.testing.expectEqual(@sizeOf(Group) + std.mem.alignForward(usize, 3 * expected_kind.size(), 8) + 3 * @sizeOf(f64), layout.bytes);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, csr, storage);
    try std.testing.expectEqual(expected_kind, std.meta.activeTag(snapshot.indices));
    switch (snapshot.indices) {
        inline else => |idx| for (idx, entries) |i, entry| {
            try std.testing.expectEqual(entry.index, @as(u64, i));
        },
    }
    try std.testing.expectEqualSlices(f64, &.{ 1, 2, 3 }, snapshot.weights);
}

test "packing narrows indices only at exact logical row limits" {
    try checkPacking(1, .compact);
    try checkPacking(@as(usize, std.math.maxInt(u16)) + 1, .compact);
    try checkPacking(@as(usize, std.math.maxInt(u16)) + 2, .medium);
    if (comptime @bitSizeOf(usize) > 32) {
        try checkPacking(@as(usize, std.math.maxInt(u32)) + 1, .medium);
        try checkPacking(@as(usize, std.math.maxInt(u32)) + 2, .full);
    }
}

fn checkPreparedPanels(snapshot: Snapshot, csr: indexed.Compressed) !void {
    @setFloatMode(.strict);
    const max_width = 16;
    var x: [4 * max_width]f64 = undefined;
    var y: [15 * max_width + 2]f64 = undefined;
    for ([_]usize{ 1, 2, 4, 8, 16, 5 }) |width| {
        const input = x[0 .. snapshot.input_rows * width];
        const output = y[1..][0 .. snapshot.output_rows * width];
        for (input, 0..) |*value, i|
            value.* = (@as(f64, @floatFromInt((i * 7) % 29)) - 14) / 11;
        input[0] = 1;
        input[width] = 1 + 0x1p-27;
        inline for (.{ false, true }) |fused| {
            @memset(&y, 7);
            // The middle task begins within a shared group, and an
            // entire four-row group is processed by another task.
            snapshot.applyValidated(fused, width, input, output, 6, snapshot.output_rows);
            snapshot.applyValidated(fused, width, input, output, 0, 6);
            for (0..snapshot.output_rows) |row| for (0..width) |lane| {
                var expected: f64 = 7;
                for (rowEntries(csr, row)) |entry| {
                    const value = input[@as(usize, @intCast(entry.index)) * width + lane];
                    expected = if (fused) @mulAdd(f64, entry.weight, value, expected) else expected + entry.weight * value;
                }
                try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(output[row * width + lane])));
            };
            try std.testing.expectEqual(@as(f64, 7), y[0]);
            try std.testing.expectEqual(@as(f64, 7), y[output.len + 1]);
        }
    }
}

test "prepared panel shares fixed-width sums in every index representation" {
    var entries: [56]indexed.Entry = undefined;
    var offsets: [16]u64 = undefined;
    var count: usize = 0;
    for (offsets[0..15], 0..) |*offset, row| {
        offset.* = count;
        if (row == 8) continue;
        const indices: [4]u64 = if (row < 4 or row >= 9 and row < 12) .{ 0, 1, 0, 2 } else .{ 2, 1, 2, 3 };
        for (indices, 0..) |index, term| {
            entries[count] = .{ .index = index, .weight = (@as(f64, @floatFromInt((row * 3 + term * 7) % 19)) - 9) / 7 };
            count += 1;
        }
    }
    offsets[15] = count;
    const csr: indexed.Compressed = .{ .offsets = &offsets, .entries = &entries };
    const layout = try measure(csr, 4, 15);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, csr, storage);
    const compact = snapshot.indices.compact;
    try checkPreparedPanels(snapshot, csr);
    // Use small panels to exercise the wider index kernels without
    // requiring billions of input rows in the test process.
    var medium: [entries.len]u32 = undefined;
    var full: [entries.len]u64 = undefined;
    for (compact, medium[0..compact.len], full[0..compact.len]) |index, *m, *f| {
        m.* = index;
        f.* = index;
    }
    var variant = snapshot;
    variant.indices = .{ .medium = medium[0..compact.len] };
    try checkPreparedPanels(variant, csr);
    variant.indices = .{ .full = full[0..compact.len] };
    try checkPreparedPanels(variant, csr);
}

test "scatter weight dictionary compares complete bit patterns across different index spans" {
    // All seven rows collide on the sampled fingerprint. Unsampled term
    // one distinguishes signed zero and two quiet NaN payloads.
    const patterns: [7]u64 = .{
        0x8000000000000000,
        0x8000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x7ff8000000000001,
        0x7ff8000000000002,
        0x7ff8000000000002,
    };
    var entries: [patterns.len * 8]indexed.Entry = undefined;
    var offsets: [patterns.len + 1]u64 = undefined;
    for (patterns, 0..) |bits, row| {
        offsets[row] = row * 8;
        for (0..8) |term| {
            // Alternate compressed runs and irregular sequences, always
            // with different indices across rows.
            const index = if (row % 2 == 0) row * 8 + term else row * 8 + (7 - term);
            entries[row * 8 + term] = .{
                .index = index,
                .weight = if (term == 1) @bitCast(bits) else @floatFromInt(term + 1),
            };
        }
    }
    offsets[patterns.len] = entries.len;
    const csr: indexed.Compressed = .{ .offsets = &offsets, .entries = &entries };
    const layout = try measure(csr, 56, patterns.len);
    try std.testing.expectEqual(@as(usize, 28), layout.index_count);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, csr, storage);
    try std.testing.expectEqual(@as(usize, 32), snapshot.weights.len);
    try std.testing.expectEqual(@as(usize, patterns.len), snapshot.groups.len);
    const dictionary_starts = [_]usize{ 0, 0, 8, 8, 16, 24, 24 };
    for (snapshot.groups, dictionary_starts, patterns) |group, expected_start, bits| {
        try std.testing.expectEqual(expected_start, group.weight_start);
        try std.testing.expectEqual(bits, @as(u64, @bitCast(snapshot.weights[group.weight_start + 1])));
        try std.testing.expectEqual(@as(usize, 8), group.term_count);
    }
}

fn checkBlockedDictionaryRanges(snapshot: Snapshot, csr: indexed.Compressed) !void {
    @setFloatMode(.strict);
    const max_width = 19;
    var x: [40 * max_width]f64 = undefined;
    var initial: [33 * max_width]f64 = undefined;
    var expected: [33 * max_width]f64 = undefined;
    var guarded: [33 * max_width + 2]f64 = undefined;
    const cuts = [_]usize{ 0, 1, 4, 7, 10, 13, 15, 17, 20, 23, 26, 29, 33 };
    for ([_]usize{ 1, 2, 4, 8, 16, 5, 19 }) |width| {
        const input = x[0 .. snapshot.input_rows * width];
        const original = initial[0 .. snapshot.output_rows * width];
        const reference = expected[0..original.len];
        const output = guarded[1..][0..original.len];
        for (input, 0..) |*v, i|
            v.* = (@as(f64, @floatFromInt((i * 7 + 13) % 31)) - 15) / 11;
        input[16 * width] = 1 + 0x1p-27;
        for (original, 0..) |*v, i|
            v.* = (@as(f64, @floatFromInt((i * 5) % 17)) - 8) / 7;
        original[2 * width] = -1;
        inline for (.{ false, true }) |fused| {
            // Independent scalar oracle visits source CSR in exact order.
            for (0..snapshot.output_rows) |row| for (0..width) |lane| {
                var sum = original[row * width + lane];
                for (rowEntries(csr, row)) |entry| {
                    const value = input[@as(usize, @intCast(entry.index)) * width + lane];
                    sum = if (fused) @mulAdd(f64, entry.weight, value, sum) else sum + entry.weight * value;
                }
                reference[row * width + lane] = sum;
            };
            @memset(&guarded, 123);
            @memcpy(output, original);
            snapshot.applyValidated(fused, width, input, output, 0, snapshot.output_rows);
            for (reference, output) |a, b| try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));

            // Verify every interval independently, including the start of
            // a later row inside a dictionary-backed group.
            for (cuts[0 .. cuts.len - 1], cuts[1..]) |begin, end| {
                @memcpy(output, original);
                snapshot.applyValidated(fused, width, input, output, begin, end);
                for (0..snapshot.output_rows) |row| {
                    for (0..width) |lane| {
                        const index = row * width + lane;
                        const target = if (row >= begin and row < end) reference[index] else original[index];
                        try std.testing.expectEqual(@as(u64, @bitCast(target)), @as(u64, @bitCast(output[index])));
                    }
                }
            }
            // Running the empty range must preserve the entire panel.
            @memcpy(output, original);
            snapshot.applyValidated(fused, width, input, output, 10, 10);
            try std.testing.expectEqualSlices(f64, original, output);
            try std.testing.expectEqual(@as(f64, 123), guarded[0]);
            try std.testing.expectEqual(@as(f64, 123), guarded[output.len + 1]);
        }
    }
}

test "scatter blocked and irregular dictionary groups support arbitrary split ranges" {
    const run_a = [_]u64{ 16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7 };
    const run_b = [_]u64{ 24, 25, 26, 27, 28, 29, 30, 31, 8, 9, 10, 11, 12, 13, 14, 15 };
    // One broken eight-term run prevents compression of the whole span.
    const irregular_a = [_]u64{ 24, 25, 26, 27, 28, 29, 30, 30, 8, 9, 10, 11, 12, 13, 14, 15 };
    const irregular_b = [_]u64{ 32, 33, 34, 35, 36, 37, 38, 39, 3, 3, 2, 1, 0, 7, 6, 5 };
    // First eight terms form a run but the ninth prevents compression.
    const remainder = [_]u64{ 32, 33, 34, 35, 36, 37, 38, 39, 32 };
    var entries: [33 * 16]indexed.Entry = undefined;
    var offsets: [34]u64 = undefined;
    var cursor: usize = 0;
    for (0..33) |row| {
        offsets[row] = cursor;
        const indices: []const u64, const local, const family = switch (row) {
            2...7 => .{ &run_a, row - 2, @as(usize, 0) },
            8...13 => .{ &irregular_a, row - 8, @as(usize, 0) },
            16...21 => .{ &irregular_b, row - 16, @as(usize, 1) },
            22...27 => .{ &run_b, row - 22, @as(usize, 1) },
            29...32 => .{ &remainder, row - 29, @as(usize, 2) },
            else => continue,
        };
        for (indices, 0..) |index, term| {
            entries[cursor] = .{
                .index = index,
                .weight = if (family == 0 and local == 0 and term == 0)
                    1 - 0x1p-27
                else
                    (@as(f64, @floatFromInt((local * 3 + term * 7 + family * 11) % 29)) - 14) / 13,
            };
            cursor += 1;
        }
    }
    offsets[33] = cursor;
    const csr: indexed.Compressed = .{ .offsets = &offsets, .entries = entries[0..cursor] };
    const layout = try measure(csr, 40, 33);
    // Two compressed groups contribute two base indices apiece, two
    // irregular groups contribute sixteen each, and the remainder nine.
    try std.testing.expectEqual(@as(usize, 45), layout.index_count);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, csr, storage);
    try std.testing.expectEqual(@as(usize, 228), snapshot.weights.len);
    try std.testing.expectEqual(@as(usize, 8), snapshot.groups.len);
    try std.testing.expectEqual(snapshot.groups[1].weight_start, snapshot.groups[2].weight_start);
    try std.testing.expectEqual(snapshot.groups[4].weight_start, snapshot.groups[5].weight_start);
    try checkBlockedDictionaryRanges(snapshot, csr);

    var columns: [entries.len]u32 = undefined;
    var values: [entries.len]f64 = undefined;
    for (csr.entries, columns[0..cursor], values[0..cursor]) |term, *column, *value| {
        column.* = @intCast(term.index);
        value.* = term.weight;
    }
    const compact_csr: indexed.CompactCompressed = .{
        .offsets = &offsets,
        .indices = columns[0..cursor],
        .weights = values[0..cursor],
    };
    try indexed.validateCompact(compact_csr, 40, 33);
    const borrowed = Snapshot.fromValidatedBorrowedCompact(compact_csr, 40, 33);
    try checkBlockedDictionaryRanges(borrowed, csr);

    // Exercise both packed wider index readers without giant test panels.
    var medium: [45]u32 = undefined;
    var full: [45]u64 = undefined;
    for (snapshot.indices.compact, &medium, &full) |index, *m, *f| {
        m.* = index;
        f.* = index;
    }
    var variant = snapshot;
    variant.indices = .{ .medium = &medium };
    try checkBlockedDictionaryRanges(variant, csr);
    variant.indices = .{ .full = &full };
    try checkBlockedDictionaryRanges(variant, csr);
}

test "scatter accepts all-empty CSR and leaves every output lane alone" {
    const csr: indexed.Compressed = .{ .offsets = &.{ 0, 0, 0, 0 }, .entries = &.{} };
    const layout = try measure(csr, 0, 3);
    try std.testing.expectEqual(@as(usize, 0), layout.bytes);
    var storage: [0]u8 align(8) = .{};
    const snapshot = try pack(layout, csr, &storage);
    const values: [15]f64 = @splat(-7.25);
    var output = values;
    snapshot.applyValidated(false, 5, &.{}, &output, 0, 3);
    snapshot.applyValidated(true, 5, &.{}, &output, 1, 2);
    try std.testing.expectEqualSlices(f64, &values, &output);
}

test "merging distinct blocked groups preserves duplicate and nonmonotone term order" {
    // All adjacent groups have different index lists and some shared
    // block heads. Groups vary in length to exercise every merged
    // one-to-three row combination, including partial task boundaries.
    const block_lists = [_][]const u64{
        &.{ 2, 0, 2 },
        &.{ 0, 2 },
        &.{ 1, 1, 3 },
        &.{ 1, 3 },
        &.{ 2, 0 },
        &.{ 2, 1, 0 },
        &.{ 0, 3 },
        &.{ 0, 2, 3 },
    };
    const group_rows = [_]usize{ 1, 3, 2, 2, 3, 1, 1, 1 };
    var entries: [14 * 24]indexed.Entry = undefined;
    var offsets: [15]u64 = undefined;
    var r: usize = 0;
    var p: usize = 0;
    for (block_lists, group_rows) |list, n| {
        for (0..n) |_| {
            offsets[r] = p;
            for (list) |base| for (0..8) |i| {
                entries[p] = .{
                    .index = base * 8 + i,
                    .weight = (@as(f64, @floatFromInt((p * 17 + r * 7) % 53)) - 26) / 19,
                };
                p += 1;
            };
            r += 1;
        }
    }
    offsets[r] = p;
    const csr: indexed.Compressed = .{ .offsets = &offsets, .entries = entries[0..p] };
    const layout = try measure(csr, 32, r);
    const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
    defer std.testing.allocator.free(storage);
    const snapshot = try pack(layout, csr, storage);
    var input: [32 * 32]f64 = undefined;
    var output: [14 * 32]f64 = undefined;
    for ([_]usize{ 4, 8, 16, 32 }) |width| {
        const x = input[0 .. 32 * width];
        const y = output[0 .. r * width];
        for (x, 0..) |*v, i| v.* = (@as(f64, @floatFromInt((i * 13) % 61)) - 30) / 31;
        inline for (.{ false, true }) |fused| {
            for (0..r) |begin| {
                for (begin + 1..r + 1) |end| {
                    @memset(y, -0.625);
                    snapshot.applyValidated(fused, width, x, y, begin, end);
                    for (0..r) |row| for (0..width) |lane| {
                        var sum: f64 = -0.625;
                        if (row >= begin and row < end) {
                            @setFloatMode(.strict);
                            for (rowEntries(csr, row)) |entry| {
                                const value = x[@as(usize, @intCast(entry.index)) * width + lane];
                                sum = if (fused) @mulAdd(f64, entry.weight, value, sum) else sum + entry.weight * value;
                            }
                        }
                        try std.testing.expectEqual(@as(u64, @bitCast(sum)), @as(u64, @bitCast(y[row * width + lane])));
                    };
                }
            }
        }
    }
}
