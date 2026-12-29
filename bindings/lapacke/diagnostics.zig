// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

/// LP64 cannot describe an arbitrarily large workspace. Keep WORK, IWORK
/// and caller results untouched if the size query itself cannot succeed.
pub fn workspaceInfo(err: anyerror) ?i32 {
    return switch (err) {
        error.SizeOverflow, error.IntegerNotRepresentable, error.OutOfMemory => -1010,
        else => null,
    };
}

/// The C layer reports negative INFO. The underlying Fortran diagnostic
/// receives a positive argument number. Neither handler owns resources.
pub const Handlers = struct {
    pub fn lapacke(_: @This(), name: [:0]const u8, info: i32) void {
        switch (info) {
            -1010 => std.debug.print("{s}: workspace allocation failed\n", .{name}),
            -1011 => std.debug.print("{s}: transpose buffer allocation failed\n", .{name}),
            else => if (info < 0) std.debug.print("{s}: invalid parameter {d}\n", .{ name, @abs(info) }),
        }
    }

    pub fn fortran(_: @This(), name: [:0]const u8, info: i32) void {
        std.debug.print("{s}: invalid parameter {d}\n", .{ name, info });
    }
};
