// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Launch geometry and scalar arguments for the raw CUDA ABI. No resource owner.

pub const Launch = struct {
    grid: [3]u32,
    threads: u32,

    pub fn validate(self: Launch, grid_limit: [3]u32, thread_limit: u32) error{InvalidLaunch}!void {
        if (self.threads == 0 or self.threads > thread_limit) return error.InvalidLaunch;
        for (self.grid, grid_limit) |size, limit| {
            if (size == 0 or size > limit) return error.InvalidLaunch;
        }
    }
};

/// Materialize literals and comptime fields into the caller's stack so
/// every CUDA argument has a real, naturally aligned address.
pub fn materialize(args: anytype) @Tuple(@typeInfo(@TypeOf(args)).@"struct".field_types) {
    const fields = @typeInfo(@TypeOf(args)).@"struct";
    if (!fields.is_tuple) @compileError("kernel arguments must be a tuple");
    var values: @Tuple(fields.field_types) = undefined;
    inline for (fields.field_types, 0..) |T, index| {
        if (T != u64 and T != u32 and T != f32 and T != f64)
            @compileError("kernel arguments must be u64, u32, f32 or f64, found " ++ @typeName(T));
        values[index] = args[index];
    }
    return values;
}

/// Keep the materialized tuple live through the backend launch.
pub fn pointers(comptime Args: type, args: *Args) [@typeInfo(Args).@"struct".field_types.len]?*anyopaque {
    const count = @typeInfo(Args).@"struct".field_types.len;
    var result: [count]?*anyopaque = undefined;
    inline for (0..count) |index| result[index] = @ptrCast(&args.*[index]);
    return result;
}

test "launch geometry requires nonempty grids within the device limit" {
    const t = @import("std").testing;
    const limits = [3]u32{ 65535, 128, 1 };
    try (Launch{ .grid = limits, .threads = 128 }).validate(limits, 128);
    try t.expectError(error.InvalidLaunch, (Launch{ .grid = .{ 0, 1, 1 }, .threads = 32 }).validate(limits, 128));
    try t.expectError(error.InvalidLaunch, (Launch{ .grid = .{ 1, 129, 1 }, .threads = 32 }).validate(limits, 128));
    try t.expectError(error.InvalidLaunch, (Launch{ .grid = .{ 1, 1, 1 }, .threads = 129 }).validate(limits, 128));
}

test "argument pointers preserve natural alignment, order and scalar bits" {
    const t = @import("std").testing;
    const args = .{ @as(u64, 0x123456789abcdef0), @as(u32, 73), @as(f32, -0.0), @as(f64, 0.625) };
    var values = materialize(args);
    const arguments = pointers(@TypeOf(values), &values);
    try t.expectEqual(args[0], @as(*const u64, @ptrCast(@alignCast(arguments[0].?))).*);
    try t.expectEqual(args[1], @as(*const u32, @ptrCast(@alignCast(arguments[1].?))).*);
    try t.expectEqual(@as(u32, @bitCast(args[2])), @as(*const u32, @ptrCast(@alignCast(arguments[2].?))).*);
    try t.expectEqual(args[3], @as(*const f64, @ptrCast(@alignCast(arguments[3].?))).*);
}
