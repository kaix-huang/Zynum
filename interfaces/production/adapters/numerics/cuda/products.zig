// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Build a two-stage weighted column projection without allocating storage.
const std = @import("std");
const abi = @import("abi.zig");
const products = @import("zynum-device-plan").products;
const c = @import("zynum-device-c");
const Desc = c.zynum_device_products_desc_v1;
const Manifest = c.heteris_kernel_manifest_v1;
const Invocation = c.heteris_kernel_invocation_v1;
const Status = c.zynum_device_products_status;
const invalid = c.ZYNUM_DEVICE_PRODUCTS_INVALID_ARGUMENT;
const view = c.ZYNUM_DEVICE_PRODUCTS_VIEW_INVALID;
const unsupported = c.ZYNUM_DEVICE_PRODUCTS_UNSUPPORTED;
const overflow = c.ZYNUM_DEVICE_PRODUCTS_OVERFLOW;

fn bindingsValid(d: Desc) bool {
    if ((d.fields == c.ZYNUM_DEVICE_PRODUCTS_DIRECT or d.fields == c.ZYNUM_DEVICE_PRODUCTS_PAIRED) and d.bindings[2] != d.bindings[0]) return false;
    var used: u32 = 0;
    for (d.bindings, 0..) |binding, i| {
        if (binding >= d.bindings.len) return false;
        if (i < 4 and binding == d.bindings[4]) return false;
        if (i < 3 and binding == d.bindings[3]) return false;
        used |= @as(u32, 1) << @intCast(binding);
    }
    return used & (used + 1) == 0;
}

export fn zynum_device_products_f64_v1(
    desc: ?*align(1) const Desc,
    manifests: ?[*]align(1) Manifest,
    calls: ?[*]align(1) Invocation,
) Status {
    const a = abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid;
    const b = abi.Range.init(@intFromPtr(manifests), Manifest, 2) orelse return invalid;
    const v = abi.Range.init(@intFromPtr(calls), Invocation, 2) orelse return invalid;
    if (a.overlaps(b) or a.overlaps(v) or b.overlaps(v)) return invalid;
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_PRODUCTS_ABI_VERSION or d.struct_size != @sizeOf(Desc) or
        d.reserved != 0 or d.reserved_tail != 0 or !bindingsValid(d)) return invalid;
    const planned = switch (d.policy) {
        c.ZYNUM_DEVICE_PRODUCTS_STRIPED => products.plan(d.rows, d.width, d.fields, d.parts, d.weight),
        c.ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS => products.planContiguous(d.rows, d.width, d.fields, d.parts, d.weight),
        c.ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED => products.planHermitian(d.rows, d.width, d.fields, d.parts, d.weight),
        else => return unsupported,
    };
    const plan = planned catch |err| return switch (err) {
        error.InvalidShape => invalid,
        error.Unsupported => unsupported,
    };
    if (d.output_offset % 8 != 0) return view;
    if (d.output_offset > std.math.maxInt(u64) - plan.output_bytes) return overflow;
    if (d.output_offset + plan.output_bytes > d.output_bytes) return view;
    const grant: u32 = if (plan.output_bytes == d.output_bytes) c.HETERIS_KERNEL_OVERWRITE else c.HETERIS_KERNEL_READ_WRITE;
    const m: [*]Manifest = @alignCast(manifests.?);
    const call: [*]Invocation = @alignCast(calls.?);
    switch (d.policy) {
        c.ZYNUM_DEVICE_PRODUCTS_STRIPED => abi.initManifest(&m[0], products.partial, products.threads, d.policy, 9),
        c.ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS => abi.initManifest(&m[0], products.contiguous, products.threads, d.policy, 9),
        c.ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED => abi.initManifest(&m[0], products.hermitian, products.threads, d.policy, 9),
        else => unreachable,
    }
    abi.initInvocation(&call[0], .{ plan.partial_blocks, 1, 1 });
    for (0..3) |i| {
        m[0].params[i] = abi.param(c.HETERIS_KERNEL_READ, 8);
        call[0].args[i] = abi.buffer(d.bindings[i], 0, plan.panel_bytes);
    }
    m[0].params[3] = abi.param(c.HETERIS_KERNEL_OVERWRITE, 8);
    call[0].args[3] = abi.buffer(d.bindings[3], 0, plan.scratch_bytes);
    for ([_]u32{ d.rows, d.width, d.fields, d.parts }, 4..) |value, i| {
        m[0].params[i] = abi.param(c.HETERIS_KERNEL_U32, 4);
        call[0].args[i] = abi.value(value);
    }
    m[0].params[8] = abi.param(c.HETERIS_KERNEL_F64, 8);
    call[0].args[8] = abi.value(@bitCast(d.weight));
    abi.initManifest(&m[1], products.finish, products.threads, d.policy, 4);
    abi.initInvocation(&call[1], .{ plan.result_blocks, 1, 1 });
    m[1].params[0] = abi.param(c.HETERIS_KERNEL_READ, 8);
    m[1].params[1] = abi.param(grant, 8);
    m[1].params[2] = abi.param(c.HETERIS_KERNEL_U32, 4);
    m[1].params[3] = m[1].params[2];
    call[1].args[0] = call[0].args[3];
    call[1].args[1] = abi.buffer(d.bindings[4], d.output_offset, plan.output_bytes);
    call[1].args[2] = abi.value(d.width);
    call[1].args[3] = abi.value(d.parts);
    return c.ZYNUM_DEVICE_PRODUCTS_OK;
}

fn example() Desc {
    var d = std.mem.zeroes(Desc);
    d.abi_version = c.ZYNUM_DEVICE_PRODUCTS_ABI_VERSION;
    d.struct_size = @sizeOf(Desc);
    d.rows = 1031;
    d.width = 17;
    d.fields = 3;
    d.parts = 513;
    d.weight = -0.75;
    d.policy = c.ZYNUM_DEVICE_PRODUCTS_STRIPED;
    d.bindings = .{ 0, 1, 2, 3, 4 };
    d.output_bytes = d.fields * d.width * 8;
    return d;
}

test "weighted column products declare exact scratch and output coverage" {
    var d = example();
    var m: [2]Manifest = undefined;
    var calls: [2]Invocation = undefined;
    try std.testing.expectEqual(@as(Status, 0), zynum_device_products_f64_v1(&d, &m, &calls));
    try std.testing.expectEqual(@as(u32, 35), calls[0].grid[0]);
    try std.testing.expectEqual(@as(u32, 51), calls[1].grid[0]);
    try std.testing.expectEqual(@as(u64, 513 * 17 * 3 * 8), calls[0].args[3].bytes);
    try std.testing.expectEqualDeep(calls[0].args[3], calls[1].args[0]);
    try std.testing.expectEqual(@as(u32, c.HETERIS_KERNEL_OVERWRITE), m[1].params[1].kind);
    d.fields = 1;
    d.bindings = .{ 0, 1, 0, 2, 3 };
    d.output_offset = d.width * 8;
    try std.testing.expectEqual(@as(Status, 0), zynum_device_products_f64_v1(&d, &m, &calls));
    try std.testing.expectEqual(@as(u32, c.HETERIS_KERNEL_READ_WRITE), m[1].params[1].kind);
    try std.testing.expectEqual(d.output_offset, calls[1].args[1].value);
    try std.testing.expectEqual(@as(u64, 17 * 8), calls[1].args[1].bytes);
    try std.testing.expectEqual(@as(u64, 513 * 17 * 8), calls[0].args[3].bytes);

    d.width = 12;
    d.fields = c.ZYNUM_DEVICE_PRODUCTS_PAIRED;
    d.output_offset = 0;
    d.output_bytes = d.fields * d.width * 8;
    try std.testing.expectEqual(@as(Status, 0), zynum_device_products_f64_v1(&d, &m, &calls));
    try std.testing.expectEqual(@as(u32, 24), calls[1].grid[0]);
    try std.testing.expectEqual(@as(u64, 513 * 24 * 8), calls[0].args[3].bytes);
    d.width = 14;
    d.output_bytes = d.fields * d.width * 8;
    try std.testing.expectEqual(@as(Status, c.ZYNUM_DEVICE_PRODUCTS_INVALID_ARGUMENT), zynum_device_products_f64_v1(&d, &m, &calls));
}

test "invalid weighted column products never publish partial plans" {
    var m: [2]Manifest = std.mem.zeroes([2]Manifest);
    var calls: [2]Invocation = std.mem.zeroes([2]Invocation);
    const before_m = m;
    const before_calls = calls;
    for (0..14) |i| {
        var d = example();
        switch (i) {
            0 => d.parts = 0,
            1 => d.parts = d.rows + 1,
            2 => d.width = 33,
            3 => d.weight = std.math.inf(f64),
            4 => d.policy = 0,
            5 => d.output_offset = 1,
            6 => d.output_offset = std.math.maxInt(u64) - 7,
            7 => d.output_bytes -= 1,
            8 => d.bindings[4] = 3,
            9 => d.bindings[3] = 1,
            10 => d.bindings[0] = 99,
            11 => d.fields = 2,
            12 => d.reserved_tail = 1,
            else => d.fields = 1,
        }
        try std.testing.expect(zynum_device_products_f64_v1(&d, &m, &calls) != 0);
    }
    try std.testing.expectEqualDeep(before_m, m);
    try std.testing.expectEqualDeep(before_calls, calls);
}

test "contiguous column products preserve coverage and reject invalid plans atomically" {
    var d = example();
    d.rows = 256;
    d.width = 16;
    d.parts = 64;
    d.output_bytes = 3 * 16 * 8;
    d.policy = c.ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS;
    var m: [2]Manifest = undefined;
    var calls: [2]Invocation = undefined;
    try std.testing.expectEqual(@as(Status, 0), zynum_device_products_f64_v1(&d, &m, &calls));
    try std.testing.expectEqualStrings(products.contiguous, std.mem.sliceTo(&m[0].symbol, 0));
    try std.testing.expectEqualStrings(products.finish, std.mem.sliceTo(&m[1].symbol, 0));
    try std.testing.expectEqual(d.policy, m[0].policy);
    try std.testing.expectEqual(d.policy, m[1].policy);
    try std.testing.expectEqual(@as(u32, 4), calls[0].grid[0]);
    try std.testing.expectEqual(@as(u32, 48), calls[1].grid[0]);
    try std.testing.expectEqual(@as(u64, 64 * 16 * 3 * 8), calls[0].args[3].bytes);
    try std.testing.expectEqualDeep(calls[0].args[3], calls[1].args[0]);
    try std.testing.expectEqual(@as(u32, c.HETERIS_KERNEL_OVERWRITE), m[1].params[1].kind);

    const triple = d;
    d.fields = 1;
    d.bindings = .{ 0, 1, 0, 2, 3 };
    d.output_offset = 16 * 8;
    try std.testing.expectEqual(@as(Status, 0), zynum_device_products_f64_v1(&d, &m, &calls));
    try std.testing.expectEqual(@as(u32, 16), calls[1].grid[0]);
    try std.testing.expectEqual(@as(u64, 64 * 16 * 8), calls[0].args[3].bytes);
    try std.testing.expectEqual(@as(u64, 16 * 8), calls[1].args[1].bytes);
    try std.testing.expectEqual(d.output_offset, calls[1].args[1].value);
    try std.testing.expectEqual(@as(u32, c.HETERIS_KERNEL_READ_WRITE), m[1].params[1].kind);

    const before_m = m;
    const before_calls = calls;
    d.fields = 2;
    try std.testing.expectEqual(@as(Status, unsupported), zynum_device_products_f64_v1(&d, &m, &calls));
    d = triple;
    for (0..6) |index| {
        var bad = d;
        switch (index) {
            0 => bad.rows += 1,
            1 => bad.parts -= 1,
            2 => bad.parts = 0,
            3 => bad.parts = bad.rows + 1,
            4 => bad.output_bytes -= 1,
            else => bad.policy = std.math.maxInt(u32),
        }
        try std.testing.expect(zynum_device_products_f64_v1(&bad, &m, &calls) != 0);
    }
    try std.testing.expectEqualDeep(before_m, m);
    try std.testing.expectEqualDeep(before_calls, calls);
}

test "Hermitian stripe plans preserve direct byte spans and publish atomically" {
    var d = example();
    d.width = 6;
    d.fields = c.ZYNUM_DEVICE_PRODUCTS_DIRECT;
    d.policy = c.ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED;
    d.bindings = .{ 0, 1, 0, 2, 3 };
    d.output_bytes = d.width * 8 * 2;
    d.output_offset = d.width * 8;
    var m: [2]Manifest = undefined;
    var calls: [2]Invocation = undefined;
    try std.testing.expectEqual(@as(Status, 0), zynum_device_products_f64_v1(&d, &m, &calls));
    try std.testing.expectEqualStrings(products.hermitian, std.mem.sliceTo(&m[0].symbol, 0));
    try std.testing.expectEqualStrings(products.finish, std.mem.sliceTo(&m[1].symbol, 0));
    try std.testing.expectEqual(d.policy, m[0].policy);
    try std.testing.expectEqual(d.policy, m[1].policy);
    try std.testing.expectEqual(@as(u32, 7), calls[0].grid[0]);
    try std.testing.expectEqual(@as(u32, 6), calls[1].grid[0]);
    try std.testing.expectEqual(@as(u64, 1031 * 6 * 8), calls[0].args[0].bytes);
    try std.testing.expectEqualDeep(calls[0].args[0], calls[0].args[2]);
    try std.testing.expectEqual(@as(u64, 513 * 6 * 8), calls[0].args[3].bytes);
    try std.testing.expectEqualDeep(calls[0].args[3], calls[1].args[0]);
    try std.testing.expectEqual(@as(u64, 48), calls[1].args[1].bytes);
    try std.testing.expectEqual(d.output_offset, calls[1].args[1].value);
    try std.testing.expectEqual(@as(u32, c.HETERIS_KERNEL_READ_WRITE), m[1].params[1].kind);
    const before_m = m;
    const before_calls = calls;
    for (0..11) |i| {
        var bad = d;
        switch (i) {
            0 => bad.width = 5,
            1 => bad.width = 34,
            2 => bad.fields = c.ZYNUM_DEVICE_PRODUCTS_PAIRED,
            3 => bad.fields = c.ZYNUM_DEVICE_PRODUCTS_TRIPLE,
            4 => bad.bindings[2] = 1,
            5 => bad.bindings[3] = 0,
            6 => bad.bindings[4] = 2,
            7 => bad.output_bytes -= 1,
            8 => bad.output_offset = 1,
            9 => bad.output_offset = std.math.maxInt(u64) - 7,
            else => bad.parts = bad.rows + 1,
        }
        try std.testing.expect(zynum_device_products_f64_v1(&bad, &m, &calls) != 0);
        try std.testing.expectEqualDeep(before_m, m);
        try std.testing.expectEqualDeep(before_calls, calls);
    }
    d.bindings = .{ 0, 0, 0, 1, 2 };
    try std.testing.expectEqual(@as(Status, 0), zynum_device_products_f64_v1(&d, &m, &calls));
}
