// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const abi = @import("abi.zig");
const vector = @import("zynum-device-plan").vector;
const c = @import("zynum-device-c");
const Desc = c.zynum_device_vector_desc_v1;
const Manifest = c.heteris_kernel_manifest_v1;
const Invocation = c.heteris_kernel_invocation_v1;
const Status = c.zynum_device_vector_status;
const invalid = c.ZYNUM_DEVICE_VECTOR_INVALID_ARGUMENT;

export fn zynum_device_vector_f64_v1(
    desc: ?*align(1) const Desc,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const a = abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid;
    const b = abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid;
    const v = abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid;
    if (a.overlaps(b) or a.overlaps(v) or b.overlaps(v)) return invalid;
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_VECTOR_ABI_VERSION or d.struct_size != @sizeOf(Desc) or d.reserved != 0) return invalid;
    const p = vector.plan(d.count) catch |err| return switch (err) {
        error.InvalidShape => invalid,
        error.Overflow => c.ZYNUM_DEVICE_VECTOR_OVERFLOW,
    };
    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    inline for (comptime std.enums.values(vector.Operation)) |operation| {
        if (d.operation == @backingInt(operation)) {
            const n = comptime operation.buffers();
            abi.initManifest(m, operation.name(), vector.threads, @backingInt(operation), n + 1);
            abi.initInvocation(call, .{ p.blocks, 1, 1 });
            for (0..n) |i| {
                m.params[i] = abi.param(if (i == 0) c.HETERIS_KERNEL_READ_WRITE else c.HETERIS_KERNEL_READ, 8);
                call.args[i] = abi.buffer(@intCast(i), 0, if (i == n - 1) @sizeOf(f64) else p.bytes);
            }
            m.params[n] = abi.param(c.HETERIS_KERNEL_U64, 8);
            call.args[n] = abi.value(d.count);
            return c.ZYNUM_DEVICE_VECTOR_OK;
        }
    }
    return c.ZYNUM_DEVICE_VECTOR_UNSUPPORTED;
}

fn example(operation: u32) Desc {
    return .{ .abi_version = c.ZYNUM_DEVICE_VECTOR_ABI_VERSION, .struct_size = @sizeOf(Desc), .operation = operation, .reserved = 0, .count = 8998912 };
}

test "resident scalar vectors encode exact packed buffers and access modes" {
    inline for (comptime std.enums.values(vector.Operation)) |operation| {
        const d = example(@backingInt(operation));
        var m: Manifest = undefined;
        var call: Invocation = undefined;
        try std.testing.expectEqual(@as(Status, 0), zynum_device_vector_f64_v1(&d, &m, &call));
        const n = operation.buffers();
        try std.testing.expectEqualStrings(operation.name(), std.mem.sliceTo(&m.symbol, 0));
        try std.testing.expectEqualDeep([3]u32{ 256, 1, 1 }, m.block);
        try std.testing.expectEqualDeep([3]u32{ 35152, 1, 1 }, call.grid);
        try std.testing.expectEqual(n + 1, m.param_count);
        try std.testing.expectEqualDeep(abi.buffer(0, 0, d.count * 8), call.args[0]);
        try std.testing.expectEqualDeep(abi.param(c.HETERIS_KERNEL_READ_WRITE, 8), m.params[0]);
        for (1..n) |i| {
            try std.testing.expectEqualDeep(abi.buffer(@intCast(i), 0, if (i == n - 1) 8 else d.count * 8), call.args[i]);
            try std.testing.expectEqualDeep(abi.param(c.HETERIS_KERNEL_READ, 8), m.params[i]);
        }
        try std.testing.expectEqualDeep(abi.value(d.count), call.args[n]);
        try std.testing.expectEqualDeep(abi.param(c.HETERIS_KERNEL_U64, 8), m.params[n]);
    }
}

test "resident scalar vector planner rejects invalid pointers and descriptors without writes" {
    var d = example(c.ZYNUM_DEVICE_VECTOR_SUBTRACT_SCALED);
    var m: Manifest = undefined;
    var invocation: Invocation = undefined;
    @memset(std.mem.asBytes(&m), 0x5a);
    @memset(std.mem.asBytes(&invocation), 0xa5);
    const old_m = m;
    const old_i = invocation;
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(null, &m, &invocation));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, null, &invocation));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, &m, null));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(@ptrFromInt(@intFromPtr(&d) + 1), &m, &invocation));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, @ptrFromInt(@intFromPtr(&m) + 1), &invocation));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, &m, @ptrFromInt(@intFromPtr(&invocation) + 1)));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, @ptrCast(&d), &invocation));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, &m, @ptrFromInt(@intFromPtr(&m))));
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, @ptrFromInt(std.math.maxInt(usize) & ~@as(usize, @alignOf(Manifest) - 1)), &invocation));
    d.abi_version += 1;
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, &m, &invocation));
    d.abi_version -= 1;
    d.struct_size -= 1;
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, &m, &invocation));
    d.struct_size += 1;
    d.reserved = 1;
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, &m, &invocation));
    d.reserved = 0;
    d.count = 0;
    try std.testing.expectEqual(@as(Status, invalid), zynum_device_vector_f64_v1(&d, &m, &invocation));
    d.count = @as(u64, std.math.maxInt(i32)) * vector.threads + 1;
    try std.testing.expectEqual(@as(Status, c.ZYNUM_DEVICE_VECTOR_OVERFLOW), zynum_device_vector_f64_v1(&d, &m, &invocation));
    d.count = std.math.maxInt(u64);
    try std.testing.expectEqual(@as(Status, c.ZYNUM_DEVICE_VECTOR_OVERFLOW), zynum_device_vector_f64_v1(&d, &m, &invocation));
    d.count = 256;
    d.operation = 3;
    try std.testing.expectEqual(@as(Status, c.ZYNUM_DEVICE_VECTOR_UNSUPPORTED), zynum_device_vector_f64_v1(&d, &m, &invocation));
    try std.testing.expectEqualDeep(old_m, m);
    try std.testing.expectEqualDeep(old_i, invocation);
    d.operation = c.ZYNUM_DEVICE_VECTOR_DIVIDE;
    d.count = @as(u64, std.math.maxInt(i32)) * vector.threads;
    try std.testing.expectEqual(@as(Status, 0), zynum_device_vector_f64_v1(&d, &m, &invocation));
    try std.testing.expectEqual(@as(u32, std.math.maxInt(i32)), invocation.grid[0]);
}
