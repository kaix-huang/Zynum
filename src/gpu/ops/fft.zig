// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Unnormalized complex transforms. Signs follow exp(−2πikj/n) for
//! forward and exp(+2πikj/n) for inverse. Both layouts count complex values.
const std = @import("std");
const mem = @import("../standalone/device.zig");
const math = @import("../plan/fft.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;
pub const Complex = math.Complex;
pub const lengths = math.lengths;
pub const Direction = enum { forward, inverse };
pub const Layout = struct {
    stride: usize = 1,
    /// Distance between consecutive transforms. Defaults to n * stride.
    distance: ?usize = null,
    fn checked(l: Layout, n: u32, batch: u32) Error!Grid {
        if (n == 0 or batch == 0) return error.InvalidShape;
        const s = l.stride;
        const d = l.distance orelse try mem.mul(n, s);
        if (s == 0 or d == 0) return error.InvalidStride;
        // Two coordinates collide if ds*stride == db*distance. The
        // smallest positive solution decides injectivity for all batches.
        const gcd = std.math.gcd(s, d);
        if (s / gcd < batch and d / gcd < n) return error.InvalidStride;
        const last = try mem.add(try mem.mul(batch - 1, d), try mem.mul(n - 1, s));
        return .{ .stride = s, .distance = d, .span = try mem.add(last, 1) };
    }
};
const Grid = struct { stride: u64, distance: u64, span: usize };
pub const Transform = struct {
    direction: Direction,
    batch: u32 = 1,
    input: Layout = .{},
    output: Layout = .{},
};

pub fn Plan(comptime T: type) type {
    comptime mem.real(T);
    const C = Complex(T);
    return struct {
        token: mem.Token,
        const Self = @This();
        pub fn init(d: *Device, n: u32) Error!Self {
            var roots: [lengths[lengths.len - 1] / 2]C = undefined;
            try math.initializeForwardRoots(T, n, &roots);
            const bytes = std.mem.sliceAsBytes(roots[0 .. n / 2]);
            const token = try mem.uploadPlan(d, T, .roots, .{ .sizes = .{ n, 0, 0 } }, &.{bytes});
            return .{ .token = token };
        }
        pub fn deinit(p: Self, d: *Device) Error!void {
            try mem.releasePlan(d, T, .roots, p.token);
        }
        pub fn length(p: Self, d: *const Device) Error!u32 {
            return (try mem.plan(d, T, .roots, p.token)).geometry.sizes[0];
        }

        /// The result does not alias the input, including intervening padding.
        /// Normalize by 1/n after an inverse if a round trip is desired.
        pub fn execute(p: Self, d: *Device, op: Transform, input: Buffer(C), output: Buffer(C)) Error!void {
            const slot = try mem.plan(d, T, .roots, p.token);
            return executeAt(T, d, slot.geometry.sizes[0], slot.address, op, input, output);
        }
    };
}

// Internal entry for a validated table in either an FFT or Poisson plan.
pub fn executeAt(comptime T: type, d: *Device, n: u32, roots: u64, op: Transform, input: Buffer(Complex(T)), output: Buffer(Complex(T))) Error!void {
    const C = Complex(T);
    const from = try op.input.checked(n, op.batch);
    const to = try op.output.checked(n, op.batch);
    const a = try d.region(C, input, from.span);
    const b = try d.region(C, output, to.span);
    try a.disjoint(b);
    const args = .{ a.address, b.address, roots, op.batch, @as(u32, @intFromBool(op.direction == .inverse)), from.stride, to.stride, from.distance, to.distance };
    inline for (lengths) |size| {
        if (n == size) {
            if (size >= math.block_lengths[0]) {
                // The smaller CTA improves throughput for long batches
                // of contiguous single-precision 512-point transforms.
                if (T == f32 and size == 512 and op.batch >= 1024 and from.stride == 1 and to.stride == 1)
                    return launch(d, math.kernel(T, size, .narrow), op.batch, args);
                return launch(d, math.kernel(T, size, .block), op.batch, args);
            }
            if (size >= math.register_lengths[0] and op.batch >= 128)
                return launch(d, math.kernel(T, size, .registers), op.batch, args);
            return launch(d, math.kernel(T, size, .base), op.batch, args);
        }
    }
    return error.UnsupportedLength;
}

inline fn launch(d: *Device, comptime k: math.Kernel, batch: u32, args: anytype) Error!void {
    return mem.launch(d, k.name, .{ k.blocks(batch), 1, 1 }, k.threads, args);
}

test "FFT launch geometry covers each transform and never rounds a full grid up twice" {
    const t = std.testing;
    inline for (.{ f32, f64 }) |T| {
        inline for (lengths) |n| {
            const base = math.kernel(T, n, .base);
            try t.expectEqual(if (n <= 32) 128 else @min(n / 2, 256), base.threads);
            try t.expectEqual(if (n <= 32) 128 / n else 1, base.transforms);
            if (n > 32) try t.expectEqual(n / 4, math.kernel(T, n, .radix4).threads);
            const selected = if (n >= 512) math.kernel(T, n, .block) else if (n >= 64) math.kernel(T, n, .registers) else base;
            try t.expectEqual(128, selected.threads);
            try t.expectEqual(if (n <= 32) 128 / n else if (n < 512) 4 else 1, selected.transforms);
            for ([_]u32{ 1, 3, 4, 5, 127, 128, 129, 1024, std.math.maxInt(u32) }) |batch| {
                const covered = @as(u64, selected.blocks(batch)) * selected.transforms;
                try t.expect(covered >= batch and covered - batch < selected.transforms);
            }
        }
    }
    const narrow = math.kernel(f32, 512, .narrow);
    try t.expectEqualStrings("zynum_gpu_c2c_n512_block_narrow", narrow.name);
    try t.expectEqual(64, narrow.threads);
    try t.expectEqual(1025, narrow.blocks(1025));
    try t.expectEqualStrings("zynum_gpu_z2z_n128_reg", math.kernel(f64, 128, .registers).name);
}

test "strided transform overlaps and extents agree with exhaustive enumeration" {
    const t = std.testing;
    for (1..12) |stride| for (1..12) |distance| for (1..7) |n| for (1..7) |count| {
        var seen: [121]bool = @splat(false);
        var overlap = false;
        var last: usize = 0;
        for (0..n) |i| for (0..count) |j| {
            last = i * stride + j * distance;
            overlap = overlap or seen[last];
            seen[last] = true;
        };
        const layout = Layout{ .stride = stride, .distance = distance };
        const result = layout.checked(@intCast(n), @intCast(count));
        if (overlap) try t.expectError(error.InvalidStride, result) else try t.expectEqual(last + 1, (try result).span);
    };
    try t.expectError(error.SizeOverflow, (Layout{ .stride = std.math.maxInt(usize) }).checked(4, 1));
}
