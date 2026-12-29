// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! A host snapshot defines both the sparse address set and the launch.
//! No driver or allocation is needed to validate the caller's layout.
const std = @import("std");
const abi = @import("abi.zig");
const csr = @import("zynum-device-plan").csr;
const c = @import("zynum-device-c");
const Desc = c.zynum_device_csr_desc_v1;
const Manifest = c.heteris_kernel_manifest_v1;
const Invocation = c.heteris_kernel_invocation_v1;
const Status = c.zynum_device_csr_status;
const invalid = c.ZYNUM_DEVICE_CSR_INVALID_ARGUMENT;
const view = c.ZYNUM_DEVICE_CSR_VIEW_INVALID;
const unsupported = c.ZYNUM_DEVICE_CSR_UNSUPPORTED;
const overflow = c.ZYNUM_DEVICE_CSR_OVERFLOW;

fn bindingsValid(d: Desc, n: usize) bool {
    var used: u32 = 0;
    for (d.bindings, 0..) |binding, i| {
        if (i >= n) {
            if (binding != c.HETERIS_KERNEL_NO_BINDING or d.offsets[i] != 0) return false;
            continue;
        }
        if (binding >= n or (i != 4 and binding == d.bindings[4])) return false;
        used |= @as(u32, 1) << @intCast(binding);
    }
    return used & (used + 1) == 0;
}

export fn zynum_device_csr_f64_v1(
    desc: ?*align(1) const Desc,
    row_offsets: ?[*]align(1) const u32,
    offset_count: usize,
    indices: ?[*]align(1) const u32,
    index_count: usize,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const ranges = [_]abi.Range{
        abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(row_offsets), u32, offset_count) orelse return invalid,
        abi.Range.init(@intFromPtr(indices), u32, index_count) orelse return invalid,
        abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
    };
    for (ranges, 0..) |a, i| {
        for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
    }
    if (offset_count == 0 or index_count == 0) return invalid;
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_CSR_ABI_VERSION or d.struct_size != @sizeOf(Desc) or d.reserved != 0) return invalid;
    const op: csr.PanelOperation = switch (d.operation) {
        c.ZYNUM_DEVICE_CSR_PRODUCT => .product,
        c.ZYNUM_DEVICE_CSR_SCALED => .scaled,
        c.ZYNUM_DEVICE_CSR_ADD, c.ZYNUM_DEVICE_CSR_ADD_BLOCK8 => .add,
        c.ZYNUM_DEVICE_CSR_CHEBYSHEV, c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => .chebyshev,
        else => return unsupported,
    };
    const n = op.buffers();
    if (!bindingsValid(d, n)) return invalid;
    const shape = csr.PanelShape{
        .rows = d.rows,
        .columns = d.columns,
        .entries = d.entries,
        .width = d.width,
        .group_rows = d.group_rows,
        .operation = op,
        .block_columns = switch (d.operation) {
            c.ZYNUM_DEVICE_CSR_ADD_BLOCK8, c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => 8,
            else => 1,
        },
    };
    const p = shape.plan(@alignCast(row_offsets.?[0..offset_count]), @alignCast(indices.?[0..index_count])) catch |err| return switch (err) {
        error.InvalidCsr, error.InvalidShape => invalid,
        error.Unsupported => unsupported,
    };
    for (d.offsets[0..n], p.bytes[0..n], 0..) |start, bytes, i| {
        const alignment = p.kernel.alignment(i);
        if (start % alignment != 0) return view;
        if (start > std.math.maxInt(u64) - bytes) return overflow;
    }
    if (d.offsets[4] + p.bytes[4] > d.output_bytes) return view;

    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    switch (p.kernel) {
        inline else => |k| abi.initManifest(m, k.name(), csr.threads, d.operation, @intCast(n + 2)),
    }
    // The validated plan selects the row grid for narrow shared-index products.
    abi.initInvocation(call, .{ p.blocks, 1, 1 });
    const grant: u32 = if (p.bytes[4] == d.output_bytes) c.HETERIS_KERNEL_OVERWRITE else c.HETERIS_KERNEL_READ_WRITE;
    for (0..n) |i| {
        m.params[i] = abi.param(if (i == 4) grant else c.HETERIS_KERNEL_READ, p.kernel.alignment(i));
        call.args[i] = abi.buffer(d.bindings[i], d.offsets[i], p.bytes[i]);
    }
    m.params[n] = abi.param(c.HETERIS_KERNEL_U32, 4);
    m.params[n + 1] = m.params[n];
    call.args[n] = abi.value(d.rows);
    call.args[n + 1] = abi.value(d.width);
    return c.ZYNUM_DEVICE_CSR_OK;
}

const offsets = [_]u32{ 0, 2, 2, 5 };
const cols = [_]u32{ 2, 1, 1, 1, 0 };

fn example() Desc {
    var d = std.mem.zeroes(Desc);
    d.abi_version = c.ZYNUM_DEVICE_CSR_ABI_VERSION;
    d.struct_size = @sizeOf(Desc);
    d.rows = 3;
    d.columns = 4;
    d.entries = 5;
    d.width = 16;
    d.group_rows = 1;
    d.operation = c.ZYNUM_DEVICE_CSR_CHEBYSHEV;
    d.bindings = .{ 0, 1, 2, 3, 4, 5, 6 };
    d.output_bytes = 3 * 16 * 8;
    return d;
}

fn prepare(d: *const Desc, m: *Manifest, v: *Invocation) Status {
    return zynum_device_csr_f64_v1(d, &offsets, offsets.len, &cols, cols.len, m, v);
}

test "CSR panel grants preserve all lanes, shared streams and optional arguments" {
    const expect = std.testing.expect;
    for (std.enums.values(csr.PanelKernel)) |k| {
        if (k.smallCooperativeWidth() != null) continue; // Dedicated large-plan regression below.
        var d = example();
        d.operation = switch (k) {
            .add_block8 => c.ZYNUM_DEVICE_CSR_ADD_BLOCK8,
            .chebyshev_block8 => c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8,
            else => @backingInt(k.operation()),
        };
        d.columns *= k.blockColumns();
        d.group_rows = k.group();
        d.rows *= d.group_rows;
        d.output_bytes *= d.group_rows;
        const n = k.operation().buffers();
        @memset(d.bindings[n..], c.HETERIS_KERNEL_NO_BINDING);
        var m: Manifest = undefined;
        var v: Invocation = undefined;
        try expect(prepare(&d, &m, &v) == c.ZYNUM_DEVICE_CSR_OK);
        try expect(std.mem.eql(u8, std.mem.sliceTo(&m.symbol, 0), k.name()));
        try expect(m.param_count == n + 2 and m.policy == d.operation and m.block[0] == csr.threads);
        try expect(v.grid[0] == 1 and v.args[n].value == d.rows and v.args[n + 1].value == 16);
        try expect(v.args[0].bytes == 16 and v.args[1].bytes == 20);
        try expect(v.args[2].bytes == 40 * d.group_rows * k.blockColumns() and v.args[3].bytes == d.columns * 16 * 8);
        for (m.params[0..n], 0..) |param, i| try expect(param.alignment == k.alignment(i));
        try expect(v.args[4].bytes == d.output_bytes and m.params[4].kind == c.HETERIS_KERNEL_OVERWRITE);
        if (k.operation() == .scaled) try expect(v.args[5].bytes == 8 * d.rows);
        if (k.operation() == .chebyshev) try expect(v.args[6].bytes == d.output_bytes);
        d.offsets[4] = 16;
        d.output_bytes += 16;
        try expect(prepare(&d, &m, &v) == c.ZYNUM_DEVICE_CSR_OK);
        try expect(v.args[4].value == 16 and m.params[4].kind == c.HETERIS_KERNEL_READ_WRITE);
    }
    try checkLargeCooperativeGrant();
}

test "block CSR validates complete columns and aligned FP64 ranges before publication" {
    const expect = std.testing.expect;
    var d = example();
    d.operation = c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8;
    d.columns = 24;
    var m: Manifest = undefined;
    var v: Invocation = undefined;
    try expect(prepare(&d, &m, &v) == c.ZYNUM_DEVICE_CSR_OK);
    const saved_m = m;
    const saved_v = v;
    for ([_]u32{ 0, 7, 8, 23 }) |columns| {
        var bad = d;
        bad.columns = columns;
        try expect(prepare(&bad, &m, &v) == invalid);
    }
    var ids = cols;
    var large = d;
    large.columns = std.math.maxInt(u32);
    for ([_]u32{ large.columns / 8, large.columns }) |id| {
        ids[0] = id;
        try expect(zynum_device_csr_f64_v1(&large, &offsets, 4, &ids, 5, &m, &v) == invalid);
    }
    for (2..7) |i| {
        var bad = d;
        bad.offsets[i] = 8;
        bad.output_bytes += 8;
        try expect(prepare(&bad, &m, &v) == view);
        bad.offsets[i] = std.math.maxInt(u64) - 15;
        try expect(prepare(&bad, &m, &v) == overflow);
    }
    var bad = d;
    bad.group_rows = 8;
    try expect(prepare(&bad, &m, &v) == unsupported);
    bad = d;
    bad.width = 3;
    try expect(prepare(&bad, &m, &v) == unsupported);
    try expect(std.mem.eql(u8, std.mem.asBytes(&m), std.mem.asBytes(&saved_m)));
    try expect(std.mem.eql(u8, std.mem.asBytes(&v), std.mem.asBytes(&saved_v)));
    // An unused scalar tail is legal. All accessed blocks remain complete.
    ids[0] = large.columns / 8 - 1;
    try expect(zynum_device_csr_f64_v1(&large, &offsets, 4, &ids, 5, &m, &v) == c.ZYNUM_DEVICE_CSR_OK);
    try expect(v.args[3].bytes == @as(u64, large.columns) * 16 * 8);
}

test "CSR panel rejects corrupt structure, bounds and aliases before publishing" {
    const expect = std.testing.expect;
    var m: Manifest = undefined;
    var v: Invocation = undefined;
    @memset(std.mem.asBytes(&m), 0x32);
    @memset(std.mem.asBytes(&v), 0x71);
    const initial_m = m;
    const initial_v = v;
    const d = example();
    for ([_][4]u32{ .{ 0, 3, 2, 5 }, .{ 1, 2, 2, 5 }, .{ 0, 2, 2, 4 } }) |bad| {
        try expect(zynum_device_csr_f64_v1(&d, &bad, 4, &cols, 5, &m, &v) == invalid);
    }
    var indices = cols;
    indices[3] = d.columns;
    try expect(zynum_device_csr_f64_v1(&d, &offsets, 4, &indices, 5, &m, &v) == invalid);
    try expect(zynum_device_csr_f64_v1(&d, &offsets, 3, &cols, 5, &m, &v) == invalid);
    try expect(zynum_device_csr_f64_v1(&d, null, 0, &cols, 5, &m, &v) == invalid);
    try expect(zynum_device_csr_f64_v1(&d, &offsets, 4, &cols, 5, @ptrCast(&v), &v) == invalid);
    var bad = d;
    bad.bindings[3] = bad.bindings[4];
    try expect(prepare(&bad, &m, &v) == invalid);
    bad = d;
    bad.offsets[0] = 2;
    try expect(prepare(&bad, &m, &v) == view);
    bad = d;
    bad.offsets[6] = std.math.maxInt(u64) - 7;
    try expect(prepare(&bad, &m, &v) == overflow);
    bad = d;
    bad.output_bytes -= 1;
    try expect(prepare(&bad, &m, &v) == view);
    bad = d;
    bad.width = 33;
    try expect(prepare(&bad, &m, &v) == unsupported);
    bad = d;
    bad.group_rows = 8;
    try expect(prepare(&bad, &m, &v) == unsupported);
    bad = d;
    bad.operation = c.ZYNUM_DEVICE_CSR_PRODUCT;
    try expect(prepare(&bad, &m, &v) == invalid);
    try expect(std.mem.eql(u8, std.mem.asBytes(&m), std.mem.asBytes(&initial_m)));
    try expect(std.mem.eql(u8, std.mem.asBytes(&v), std.mem.asBytes(&initial_v)));
}

test "CSR panel plans publish exact narrow grouped row geometry and original spans" {
    const expect = std.testing.expect;
    const groups: u32 = 65;
    const rows = groups * 8;
    var ro: [groups + 1]u32 = @splat(5);
    ro[0] = 0;
    for ([_]c_uint{ c.ZYNUM_DEVICE_CSR_PRODUCT, c.ZYNUM_DEVICE_CSR_SCALED }) |operation| {
        for (1..33) |width_value| {
            const width: u32 = @intCast(width_value);
            var d = example();
            d.operation = operation;
            d.group_rows = 8;
            d.rows = rows;
            d.width = width;
            d.output_bytes = @as(u64, rows) * width * 8;
            const n: usize = if (operation == c.ZYNUM_DEVICE_CSR_PRODUCT) 5 else 6;
            @memset(d.bindings[n..], c.HETERIS_KERNEL_NO_BINDING);
            var m: Manifest = undefined;
            var v: Invocation = undefined;
            try expect(zynum_device_csr_f64_v1(&d, &ro, ro.len, &cols, cols.len, &m, &v) == c.ZYNUM_DEVICE_CSR_OK);
            const narrow = width == 1 or width == 2 or width == 4;
            const expected = ((if (narrow) rows else groups) * width + 127) / 128;
            try std.testing.expectEqual([3]u32{ expected, 1, 1 }, v.grid);
            try expect(m.block[0] == csr.threads and m.param_count == n + 2);
            try expect(v.args[0].bytes == @sizeOf(@TypeOf(ro)) and v.args[1].bytes == @sizeOf(@TypeOf(cols)));
            try expect(v.args[2].bytes == cols.len * 8 * 8 and v.args[3].bytes == 4 * width * 8);
            try expect(v.args[4].bytes == d.output_bytes and v.args[n].value == rows and v.args[n + 1].value == width);
            if (n == 6) try expect(v.args[5].bytes == @as(u64, rows) * 8);
            d.offsets[4] = 8;
            d.output_bytes += 8;
            try expect(zynum_device_csr_f64_v1(&d, &ro, ro.len, &cols, cols.len, &m, &v) == c.ZYNUM_DEVICE_CSR_OK);
            try expect(v.grid[0] == expected and v.args[4].value == 8 and m.params[4].kind == c.HETERIS_KERNEL_READ_WRITE);
        }
    }
}

fn checkLargeCooperativeGrant() !void {
    const t = std.testing;
    const groups = 33;
    const count = groups * 32;
    const rows = groups * 8;
    var ro: [groups + 1]u32 = undefined;
    for (&ro, 0..) |*item, i| item.* = @intCast(i * 32);
    const columns = try t.allocator.alloc(u32, count);
    defer t.allocator.free(columns);
    @memset(columns, 0);
    for ([_]c_uint{ c.ZYNUM_DEVICE_CSR_PRODUCT, c.ZYNUM_DEVICE_CSR_SCALED }) |op| {
        for ([_]u32{ 8, 16 }) |width| {
            var d = example();
            d.operation = op;
            d.group_rows = 8;
            d.rows = rows;
            d.columns = 1;
            d.entries = count;
            d.width = width;
            d.offsets[4] = 8;
            d.output_bytes = @as(u64, rows) * width * 8 + 8;
            const n: usize = if (op == c.ZYNUM_DEVICE_CSR_PRODUCT) 5 else 6;
            @memset(d.bindings[n..], c.HETERIS_KERNEL_NO_BINDING);
            var m: Manifest = undefined;
            var v: Invocation = undefined;
            try t.expectEqual(c.ZYNUM_DEVICE_CSR_OK, zynum_device_csr_f64_v1(&d, &ro, ro.len, columns.ptr, columns.len, &m, &v));
            const expected = if (n == 5)
                (if (width == 8) "zynum_csr_panel_f64_product8_cta32_w8" else "zynum_csr_panel_f64_product8_cta32_w16")
            else
                (if (width == 8) "zynum_csr_panel_f64_scaled8_cta32_w8" else "zynum_csr_panel_f64_scaled8_cta32_w16");
            try t.expectEqualStrings(expected, std.mem.sliceTo(&m.symbol, 0));
            try t.expectEqual([3]u32{ (rows * width + csr.threads - 1) / csr.threads, 1, 1 }, v.grid);
            try t.expect(m.block[0] == csr.threads and m.param_count == n + 2);
            try t.expect(m.params[4].kind == c.HETERIS_KERNEL_READ_WRITE and v.args[4].value == 8);
            try t.expect(v.args[4].bytes == d.output_bytes - 8 and v.args[n + 1].value == width);
            try t.expect(v.args[2].bytes == count * 8 * 8);
            // Keep exactly the same group count but cross the mean term threshold.
            d.entries -= 1;
            ro[groups] -= 1;
            try t.expectEqual(c.ZYNUM_DEVICE_CSR_OK, zynum_device_csr_f64_v1(&d, &ro, ro.len, columns.ptr, columns.len - 1, &m, &v));
            try t.expectEqualStrings(if (n == 5) "zynum_csr_panel_f64_product8" else "zynum_csr_panel_f64_scaled8", std.mem.sliceTo(&m.symbol, 0));
            try t.expectEqual([3]u32{ (groups * width + csr.threads - 1) / csr.threads, 1, 1 }, v.grid);
            ro[groups] += 1;
        }
    }
}
