// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Warp collectives for a full warp or an aligned group of lanes.
//! Every lane named by the mask must participate in the
//! same collective. Callers keep source lanes and XOR partners active.
const nvvm = @import("nvvm.zig");

pub const width = @import("../plan/limits.zig").width;
pub const full: Group = .{ .first = 0, .mask = 0xffffffff };

pub const Group = struct {
    first: u32,
    mask: u32,

    /// thread is the block-local thread index. The mask names physical
    /// lanes in this warp, independent of how many rows are valid.
    pub inline fn aligned(comptime count: u32, thread: u32) Group {
        if (@popCount(count) != 1 or count > width)
            @compileError("group size must be a power of two within a warp");
        if (count == width) return full;
        const first = (thread % width) & ~(count - 1);
        const bits: u32 = (1 << count) - 1;
        return .{ .first = first, .mask = bits << @intCast(first) };
    }

    inline fn absolute(self: Group, lane: u32) u32 {
        return self.first + lane;
    }

    inline fn relativeBallot(self: Group, bits: u32) u32 {
        return (bits & self.mask) >> @as(u5, @intCast(self.first));
    }

    /// Read a real scalar from a source lane relative to this group's start.
    pub inline fn read(self: Group, comptime T: type, value: T, source: u32) T {
        return shuffle(.index, T, self.mask, value, self.absolute(source));
    }

    /// Bit zero of the result corresponds to the first lane in this group.
    pub inline fn ballot(self: Group, predicate: bool) u32 {
        return self.relativeBallot(nvvm.@"llvm.nvvm.vote.ballot.sync"(self.mask, predicate));
    }

    pub inline fn any(self: Group, predicate: bool) bool {
        return self.ballot(predicate) != 0;
    }

    pub inline fn sync(self: Group) void {
        nvvm.@"llvm.nvvm.bar.warp.sync"(self.mask);
    }
};

/// Read the lane at physical index lane XOR distance. All 32 lanes must
/// participate, including when smaller logical tiles share the warp.
pub inline fn readXor(comptime T: type, value: T, distance: u32) T {
    return shuffle(.butterfly, T, full.mask, value, distance);
}

const Shuffle = enum { index, butterfly };

inline fn shuffle(comptime mode: Shuffle, comptime T: type, mask: u32, value: T, argument: u32) T {
    const move = switch (mode) {
        .index => nvvm.@"llvm.nvvm.shfl.sync.idx.i32",
        .butterfly => nvvm.@"llvm.nvvm.shfl.sync.bfly.i32",
    };
    if (T == f32) return @bitCast(move(mask, @bitCast(value), argument, width - 1));
    if (T != f64) @compileError("warp shuffles require f32 or f64");
    const bits: u64 = @bitCast(value);
    const lo = move(mask, @truncate(bits), argument, width - 1);
    const hi = move(mask, @truncate(bits >> 32), argument, width - 1);
    return @bitCast((@as(u64, hi) << 32) | lo);
}

test "aligned warp masks and source lanes use the same relative numbering" {
    const t = @import("std").testing;
    for (0..4 * width) |i| {
        const thread: u32 = @intCast(i);
        inline for (.{ 1, 2, 4, 8, 16, 32 }) |count| {
            const group = Group.aligned(count, thread);
            const expected_first = (thread % width) / count * count;
            try t.expectEqual(expected_first, group.first);
            try t.expectEqual(count, @popCount(group.mask));
            try t.expectEqual(@as(u32, (1 << count) - 1), group.relativeBallot(0xffffffff));
            try t.expectEqual(@as(u32, 0), group.relativeBallot(~group.mask));
            for (0..count) |relative| {
                const absolute = group.absolute(@intCast(relative));
                const bit = @as(u32, 1) << @as(u5, @intCast(absolute));
                try t.expectEqual(expected_first + relative, absolute);
                try t.expectEqual(@as(u32, 1) << @as(u5, @intCast(relative)), group.relativeBallot(bit));
            }
        }
        const whole = Group.aligned(width, thread);
        try t.expectEqual(full, whole);
        try t.expectEqual(thread % width, whole.absolute(thread % width));
        try t.expectEqual(@as(u32, 0x832816ab), whole.relativeBallot(0x832816ab));
    }
}
