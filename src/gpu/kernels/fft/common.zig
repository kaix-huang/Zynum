// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const warp = @import("../warp.zig");

const plan = @import("../../plan/fft.zig");
pub const Complex = plan.Complex;
pub const register_lengths = plan.register_lengths;
pub const block_lengths = plan.block_lengths;
pub const radix4_lengths = plan.radix4_lengths;
pub const lengths = plan.lengths;
pub const standard_threads = plan.standard_threads;
pub const narrow_threads = plan.narrow_threads;
pub const register_transforms = plan.register_transforms;
pub const kernel = plan.kernel;
pub const initializeForwardRoots = plan.initializeForwardRoots;

/// All lanes participate, including absent transforms in a partial block.
/// Each radix-two step keeps the XOR partner in the same logical group.
pub inline fn warpPeer(comptime T: type, value: Complex(T), distance: u32) Complex(T) {
    return .{ .re = warp.readXor(T, value.re, distance), .im = warp.readXor(T, value.im, distance) };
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
