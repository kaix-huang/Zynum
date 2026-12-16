// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Control ranges shared by direct and prepared panel operations.
const std = @import("std");
const storage = @import("storage.zig");
const execution = @import("zynum-execution");

pub const Bounds = storage.ByteRange;
pub const Error = error{ InvalidArgument, ExtentOverflow, Aliasing };

pub fn range(comptime T: type, ptr: anytype, count: usize) Error!Bounds {
    if (count == 0) return .{ .start = 0, .end = 0 };
    const base = @intFromPtr(ptr);
    if (base == 0 or base % @alignOf(T) != 0) return error.InvalidArgument;
    const len = storage.byteLength(count, @sizeOf(T)) catch return error.ExtentOverflow;
    if (len > std.math.maxInt(isize)) return error.ExtentOverflow;
    return storage.byteRange(base, len) catch error.ExtentOverflow;
}

pub fn span(values: anytype) Error!Bounds {
    return range(@TypeOf(values[0]), values.ptr, values.len);
}

pub fn exclude(writers: []const Bounds, view: Bounds) Error!void {
    for (writers) |writer| if (storage.overlaps(writer, view)) return error.Aliasing;
}

pub const Controls = struct {
    owner: []const u8 = &.{},
    result: []const u8 = &.{},

    /// The adapter's enclosing context may cover the core, never just a
    /// portion of it. The other writers must all be mutually disjoint.
    pub fn protected(self: Controls, context: *execution.Context, report: *execution.CallReport, destination: Bounds) Error![4]Bounds {
        const core = try span(std.mem.asBytes(context));
        const owner = if (self.owner.len == 0) core else try span(self.owner);
        if (core.start < owner.start or core.end > owner.end) return error.InvalidArgument;
        const writers = [4]Bounds{ owner, try span(std.mem.asBytes(report)), destination, try span(self.result) };
        for (writers, 0..) |writer, i| try exclude(writers[i + 1 ..], writer);
        return writers;
    }
};

pub fn admit(context: *execution.Context) execution.ExecutionError!execution.Operation {
    return context.begin() catch |err| switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
}
