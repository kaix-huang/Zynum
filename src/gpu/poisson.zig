// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Periodic finite-difference Poisson solver on a Cartesian grid.
//! Index x + nx*(y + ny*z). Each axis has length 1, 2, 4, …, 1024.
//! Solves −Δ_h u = f − mean(f) with zero mean gauge. This is an IEEE
//! spectral solve. It does not certify a residual or reject nonfinite RHS.
const std = @import("std");
const mem = @import("memory.zig");
const fft = @import("fft.zig");
const common = @import("device/common.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;
const max_axis = common.lengths[common.lengths.len - 1];

pub const Grid = struct {
    lengths: [3]u32,
    /// Physical distance between adjacent grid points, in axis order.
    spacing: [3]f64 = .{ 1, 1, 1 },
    pub fn points(g: Grid) Error!usize {
        for (g.lengths, g.spacing) |n, h| {
            if (n == 0 or n > max_axis or !std.math.isPowerOfTwo(n)) return error.UnsupportedLength;
            if (!(h > 0) or !std.math.isFinite(h)) return error.InvalidCoefficient;
        }
        return @as(usize, g.lengths[0]) * g.lengths[1] * g.lengths[2];
    }
};

fn spectrum(comptime T: type, g: Grid, weights: []T) Error!void {
    _ = try g.points();
    var pos: usize = 0;
    var max_lambda: T = 0;
    for (g.lengths, g.spacing) |n, h| {
        if (n > weights.len - pos) return error.BufferTooSmall;
        weights[pos] = 0;
        for (1..n / 2 + 1) |k| {
            const phase = std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
            const frequency = 2 * @sin(phase) / h;
            const lambda: T = @floatCast(frequency * frequency);
            if (!(lambda > 0) or !std.math.isFinite(lambda)) return error.InvalidCoefficient;
            weights[pos + k] = lambda;
            weights[pos + n - k] = lambda;
        }
        max_lambda += weights[pos + n / 2];
        if (!std.math.isFinite(max_lambda)) return error.InvalidCoefficient;
        pos += n;
    }
}

pub fn Plan(comptime T: type) type {
    comptime mem.real(T);
    const C = mem.Complex(T);
    return struct {
        token: mem.Token,
        const Self = @This();
        pub fn init(d: *Device, g: Grid) Error!Self {
            var weights: [3 * max_axis]T = undefined;
            var roots: [3 * max_axis / 2]C = undefined;
            try spectrum(T, g, &weights);
            var nr: usize = 0;
            var nw: usize = 0;
            for (g.lengths) |n| {
                try common.initializeForwardRoots(T, n, roots[nr..]);
                nr += n / 2;
                nw += n;
            }
            // A single allocation makes cleanup atomic and keeps all
            // geometry and coefficients bound to the same plan token.
            const table = std.mem.sliceAsBytes(roots[0..nr]);
            const geometry = mem.Geometry{ .sizes = g.lengths, .offsets = .{ table.len, 0 } };
            return .{ .token = try mem.uploadPlan(d, T, .weights, geometry, &.{ table, std.mem.sliceAsBytes(weights[0..nw]) }) };
        }
        pub fn deinit(p: Self, d: *Device) Error!void {
            try mem.releasePlan(d, T, .weights, p.token);
        }
        pub fn points(p: Self, d: *const Device) Error!usize {
            const slot = try mem.plan(d, T, .weights, p.token);
            return (Grid{ .lengths = slot.geometry.sizes }).points();
        }

        fn transform(d: *Device, work: [2]Buffer(C), current: *u1, slot: *const mem.Slot, count: usize, dir: fft.Direction) Error!void {
            var root = slot.address;
            for (slot.geometry.sizes) |n| {
                if (n == 1) continue;
                const batch: u32 = @intCast(count / n);
                const next = current.* ^ 1;
                // Each pass rotates the fastest axis to the slow end.
                // Three rotations restore the physical layout with no
                // separate transpose or extra full-grid allocation.
                try fft.executeAt(T, d, n, root, .{
                    .direction = dir,
                    .batch = batch,
                    .output = .{ .stride = batch, .distance = 1 },
                }, work[current.*], work[next]);
                current.* = next;
                root += @as(u64, n / 2) * @sizeOf(C);
            }
        }

        /// Supply two separate complex grids. No host round trip, temporary
        /// device allocation, implicit padding, or change of precision.
        pub fn solveIeee(p: Self, d: *Device, rhs: Buffer(T), solution: Buffer(T), work: [2]Buffer(C)) Error!void {
            const slot = try mem.plan(d, T, .weights, p.token);
            const dims = slot.geometry.sizes;
            const count = try (Grid{ .lengths = dims }).points();
            if (rhs.len != count or solution.len != count) return error.DimensionMismatch;
            const input = try d.region(T, rhs, count);
            const output = try d.region(T, solution, count);
            const a = try d.region(C, work[0], count);
            const b = try d.region(C, work[1], count);
            try mem.mutuallyDisjoint(&.{ input, output, a, b });
            const grid = [3]u32{ try mem.blocks(count), 1, 1 };
            const weights: u64 = try mem.add(slot.address, slot.geometry.offsets[0]);
            try mem.launch(d, "zynum_gpu_pack_" ++ @typeName(T), grid, 256, .{ input.address, a.address, @as(u64, count) });
            var current: u1 = 0;
            try transform(d, work, &current, slot, count, .forward);
            const data = if (current == 0) a.address else b.address;
            try mem.launch(d, "zynum_gpu_poisson_" ++ @typeName(T), grid, 256, .{ data, weights, dims[0], dims[1], dims[2] });
            try transform(d, work, &current, slot, count, .inverse);
            const factor: T = 1 / @as(T, @floatFromInt(count));
            try mem.launch(d, "zynum_gpu_unpack_" ++ @typeName(T), grid, 256, .{ a.address, output.address, @as(u64, count), factor });
        }
    };
}

test "periodic spectrum includes the zero mode, symmetric pairs and physical spacing" {
    const t = std.testing;
    var w: [13]f64 = undefined;
    try spectrum(f64, .{ .lengths = .{ 8, 4, 1 }, .spacing = .{ 1, 2, 1 } }, &w);
    try t.expectEqual(0, w[0]);
    try t.expectEqual(4, w[4]);
    try t.expectEqual(w[7], w[1]);
    try t.expectEqual(1, w[10]);
    try t.expectEqual(0, w[12]);
    try t.expectError(error.InvalidCoefficient, spectrum(f64, .{ .lengths = .{ 1, 2, 1 }, .spacing = .{ 1, 1e280, 1 } }, &w));
    try t.expectError(error.UnsupportedLength, (Grid{ .lengths = .{ 1, 48, 1 } }).points());
}
