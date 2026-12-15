// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const fft = @import("common.zig");

pub inline fn indices(comptime n: u32, comptime span: u32, k: u32) fft.StageIndex {
    const lane = k & (span - 1);
    return .{ .output = 4 * (k - lane) + lane, .root = lane * (n / (4 * span)) };
}

pub inline fn rotate(comptime T: type, comptime n: u32, roots: [*]const fft.Complex(T), index: u32, inverse: bool, z: fft.Complex(T)) fft.Complex(T) {
    // w_{j+n/2} = -w_j in either direction. This retains the ABI's
    // n/2 table size for radix-four stages whose third phase exceeds it.
    const rotated = fft.rotate(T, n, roots, index & (n / 2 - 1), inverse, z);
    if (index >= n / 2) return .{ .re = -rotated.re, .im = -rotated.im };
    return rotated;
}

pub inline fn butterfly(comptime T: type, a: fft.Complex(T), b: fft.Complex(T), c: fft.Complex(T), d: fft.Complex(T), inverse: bool) [4]fft.Complex(T) {
    const e0 = fft.add(T, a, c);
    const e1 = fft.sub(T, a, c);
    const o0 = fft.add(T, b, d);
    const o1 = fft.sub(T, b, d);
    const q: fft.Complex(T) = if (inverse) .{ .re = -o1.im, .im = o1.re } else .{ .re = o1.im, .im = -o1.re };
    return .{
        fft.add(T, e0, o0), fft.add(T, e1, q),
        fft.sub(T, e0, o0), fft.sub(T, e1, q),
    };
}
