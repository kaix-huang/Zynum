// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Run with zig build example-gpu on Linux with an SM 80+ device.
const std = @import("std");
const gpu = @import("zynum-gpu");

pub fn main() !void {
    var device: gpu.Device = .{};
    var slots: [6]gpu.Slot = undefined;
    try device.open(.{
        .ordinal = 0,
        .slots = &slots,
        .byte_limit = 4096,
        .ptx = @embedFile("zynum-gpu-ptx"),
    });
    errdefer device.close() catch {};

    // The adjacency matrix of a three-site chain scaled by 1/2.
    // Its eigenvalues lie in [-1, 1], so no affine map is needed.
    const a = try gpu.sparse.Plan(f64).init(&device, .{
        .columns = 3,
        .row_offsets = &.{ 0, 1, 3, 4 },
        .column_indices = &.{ 1, 0, 2, 1 },
        .values = &.{ 0.5, 0.5, 0.5, 0.5 },
    });
    const x = try device.alloc(f64, 3);
    const y = try device.alloc(f64, 3);
    var scratch: [3]gpu.Buffer(f64) = undefined;
    for (&scratch) |*tmp| tmp.* = try device.alloc(f64, 3);

    // p(A) = I + 2 T₁(A) + T₂(A) = 2 A + 2 A².
    // Any action with apply(device, x, y) can replace the CSR plan.
    try device.write(x, &.{ 1, 2, 3 });
    try gpu.patterns.chebyshev(f64, &device, a, &.{ 1, 2, 1 }, .{}, x, y, scratch);
    var result: [3]f64 = undefined;
    try device.read(y, &result);
    try std.testing.expectEqualSlices(f64, &.{ 4, 6, 4 }, &result);
    std.debug.print("p(A) x = [{d}, {d}, {d}]\n", .{ result[0], result[1], result[2] });

    // A session owns its outstanding plans and buffers. For a long-lived
    // session use a.deinit and device.free to recycle slots between calls.
    try device.close();
}
