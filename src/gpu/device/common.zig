// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

pub const lengths = [_]u32{ 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 };

pub fn Complex(comptime T: type) type {
    if (T != f32 and T != f64) @compileError("FFT components must be f32 or f64");
    return extern struct {
        re: T,
        im: T,
    };
}

pub fn initializeForwardRoots(comptime T: type, n: u32, roots: []Complex(T)) error{ UnsupportedLength, BufferTooSmall }!void {
    if (n == 0 or n > 1024 or !std.math.isPowerOfTwo(n)) return error.UnsupportedLength;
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

pub inline fn add(comptime T: type, a: Complex(T), b: Complex(T)) Complex(T) {
    return .{ .re = a.re + b.re, .im = a.im + b.im };
}

pub inline fn sub(comptime T: type, a: Complex(T), b: Complex(T)) Complex(T) {
    return .{ .re = a.re - b.re, .im = a.im - b.im };
}

pub inline fn mul(comptime T: type, a: Complex(T), b: Complex(T)) Complex(T) {
    @setFloatMode(.strict);
    return .{
        .re = @mulAdd(T, a.re, b.re, -(a.im * b.im)),
        .im = @mulAdd(T, a.re, b.im, a.im * b.re),
    };
}

pub inline fn rootAt(comptime T: type, comptime n: u32, roots: [*]const Complex(T), index: u32, inverse: bool) Complex(T) {
    // Identity and quarter-turn stages avoid a global root-table load.
    if (index == 0) return .{ .re = 1, .im = 0 };
    if (n >= 4 and index == n / 4) return .{ .re = 0, .im = if (inverse) 1 else -1 };
    const w = roots[index];
    return .{ .re = w.re, .im = if (inverse) -w.im else w.im };
}

pub inline fn rotate(comptime T: type, comptime n: u32, roots: [*]const Complex(T), index: u32, inverse: bool, z: Complex(T)) Complex(T) {
    if (index == 0) return z;
    if (n >= 4 and index == n / 4) {
        return if (inverse) .{ .re = -z.im, .im = z.re } else .{ .re = z.im, .im = -z.re };
    }
    return mul(T, z, rootAt(T, n, roots, index, inverse));
}

pub inline fn bitReversed(comptime n: u32, lane: u32) u32 {
    if (n == 1) return 0;
    return @bitReverse(lane) >> @as(u5, @intCast(32 - @ctz(n)));
}

pub const StageIndex = struct { output: u32, root: u32 };

/// Stockham autosort. Consecutive k read the two halves of the source.
/// Each stage partitions destinations into disjoint 2*half groups.
pub inline fn stockhamIndex(comptime n: u32, comptime half: u32, k: u32) StageIndex {
    const lane = k & (half - 1);
    return .{ .output = 2 * (k - lane) + lane, .root = lane * (n / (2 * half)) };
}
