// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! FFT image variants, transform layout and host-side twiddle generation.
const std = @import("std");
const warp = @import("limits.zig");

pub const register_lengths = [_]u32{ 64, 128, 256 };
pub const block_lengths = [_]u32{ 512, 1024 };
pub const radix4_lengths = register_lengths ++ block_lengths;
pub const lengths = [_]u32{ 1, 2, 4, 8, 16, 32 } ++ register_lengths ++ block_lengths;
pub const standard_threads = 4 * warp.width;
pub const narrow_threads = 2 * warp.width;
pub const register_transforms = standard_threads / warp.width;

pub fn supported(n: u32) bool {
    return n != 0 and n <= lengths[lengths.len - 1] and std.math.isPowerOfTwo(n);
}

/// A specialization has one symbol and one geometry on both sides of
/// the launch. The host chooses among them using the batch and strides.
pub const Variant = enum { base, registers, block, narrow, radix4 };
pub const Kernel = struct {
    name: [:0]const u8,
    threads: u32,
    transforms: u32 = 1,

    pub fn blocks(self: Kernel, batch: u32) u32 {
        return batch / self.transforms + @intFromBool(batch % self.transforms != 0);
    }
};

pub fn kernel(comptime T: type, comptime n: u32, comptime variant: Variant) Kernel {
    return comptime blk: {
        if (!supported(n)) @compileError("unsupported FFT length");
        const family = switch (T) {
            f32 => "c2c",
            f64 => "z2z",
            else => @compileError("FFT components must be f32 or f64"),
        };
        const name = std.fmt.comptimePrint("zynum_gpu_{s}_n{d}", .{ family, n });
        break :blk switch (variant) {
            .base => if (n <= warp.width)
                .{ .name = name, .threads = standard_threads, .transforms = standard_threads / n }
            else
                .{ .name = name, .threads = @min(n / 2, 256) },
            .registers => if (std.mem.indexOfScalar(u32, &register_lengths, n) != null)
                .{ .name = name ++ "_reg", .threads = standard_threads, .transforms = register_transforms }
            else
                @compileError("register FFT requires 64, 128 or 256 points"),
            .block => if (std.mem.indexOfScalar(u32, &block_lengths, n) != null)
                .{ .name = name ++ "_block", .threads = standard_threads }
            else
                @compileError("block FFT requires 512 or 1024 points"),
            .narrow => if (T == f32 and n == 512)
                .{ .name = name ++ "_block_narrow", .threads = narrow_threads }
            else
                @compileError("narrow FFT requires 512 points and f32 components"),
            .radix4 => if (n > warp.width)
                .{ .name = name ++ "_r4", .threads = n / 4 }
            else
                @compileError("radix-four FFT requires 64 or more points"),
        };
    };
}

pub fn Complex(comptime T: type) type {
    if (T != f32 and T != f64) @compileError("FFT components must be f32 or f64");
    return extern struct {
        re: T,
        im: T,
    };
}

pub fn initializeForwardRoots(comptime T: type, n: u32, roots: []Complex(T)) error{ UnsupportedLength, BufferTooSmall }!void {
    if (!supported(n)) return error.UnsupportedLength;
    if (roots.len < n / 2) return error.BufferTooSmall;
    for (roots[0 .. n / 2], 0..) |*root, j| {
        if (j == 0) {
            root.* = .{ .re = 1, .im = 0 };
        } else if (4 * j == n) {
            root.* = .{ .re = 0, .im = -1 };
        } else {
            const phase = -std.math.tau * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(n));
            root.* = .{ .re = @floatCast(@cos(phase)), .im = @floatCast(@sin(phase)) };
        }
    }
}
