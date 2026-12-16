// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Representation checks for borrowed foreign buffers.
//! The caller owns the allocation, access rights, and lifetime of the storage.

const std = @import("std");

pub fn count(value: i64) !usize {
    if (value < 0) return error.InvalidLength;
    return std.math.cast(usize, value) orelse error.SizeOverflow;
}

fn checkedLength(comptime T: type, data: ?*const anyopaque, elements: i64) !usize {
    const len = try count(elements);
    const bytes = std.math.mul(usize, len, @sizeOf(T)) catch return error.SizeOverflow;
    if (bytes > std.math.maxInt(isize)) return error.SizeOverflow;
    if (len == 0) return 0;
    const pointer = data orelse return error.NullPointer;
    const start = @intFromPtr(pointer);
    if (start % @alignOf(T) != 0) return error.MisalignedPointer;
    _ = std.math.add(usize, start, bytes) catch return error.SizeOverflow;
    return len;
}

pub fn readElements(comptime T: type, data: ?*const anyopaque, elements: i64) ![]const T {
    const len = try checkedLength(T, data, elements);
    if (len == 0) return &.{};
    const pointer: [*]const T = @ptrCast(@alignCast(data.?));
    return pointer[0..len];
}

pub fn writeElements(comptime T: type, data: ?*anyopaque, elements: i64) ![]T {
    const len = try checkedLength(T, data, elements);
    if (len == 0) return &.{};
    const pointer: [*]T = @ptrCast(@alignCast(data.?));
    return pointer[0..len];
}
