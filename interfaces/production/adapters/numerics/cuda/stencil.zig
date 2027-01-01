// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One stencil, one device invocation. All storage belongs to the caller.
const std = @import("std");
const abi = @import("abi.zig");
const plan = @import("zynum-device-plan").stencil;
const c = @import("zynum-device-c");
const Desc = c.zynum_device_stencil_desc_v1;
const Manifest = c.heteris_kernel_manifest_v1;
const Invocation = c.heteris_kernel_invocation_v1;
const Status = c.zynum_device_stencil_status;

fn validBindings(bindings: [5]u32) bool {
    var used: u32 = 0;
    for (bindings, 0..) |binding, i| {
        if (binding >= bindings.len or (i != 1 and binding == bindings[1])) return false;
        used |= @as(u32, 1) << @intCast(binding);
    }
    // The low bits must be consecutive. Read-only subviews may repeat.
    return used & (used + 1) == 0;
}

export fn zynum_device_stencil_f64_v1(
    desc: ?*align(1) const Desc,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const invalid = c.ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT;
    const a = abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid;
    const b = abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid;
    const v = abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid;
    if (a.overlaps(b) or a.overlaps(v) or b.overlaps(v)) return invalid;
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_STENCIL_ABI_VERSION or d.struct_size != @sizeOf(Desc) or
        d.reserved != 0 or !validBindings(d.bindings)) return invalid;

    const p = plan.plan(.{
        .shape = .{ d.nx, d.ny, d.nz },
        .order = d.order,
        .width = d.width,
        .divisor = d.divisor,
        .arithmetic = switch (d.arithmetic) {
            c.ZYNUM_DEVICE_STENCIL_SEPARATE => .separate,
            c.ZYNUM_DEVICE_STENCIL_FUSED_NEIGHBORS => .fused_neighbors,
            c.ZYNUM_DEVICE_STENCIL_FUSED => .fused,
            else => return c.ZYNUM_DEVICE_STENCIL_UNSUPPORTED,
        },
    }) catch |err| return switch (err) {
        error.SizeOverflow => c.ZYNUM_DEVICE_STENCIL_OVERFLOW,
        error.InvalidShape, error.InvalidCoefficient => invalid,
    };

    var bytes: [5]u64 = undefined;
    for (d.offsets, p.elements, &bytes) |offset, count, *len| {
        len.* = count * @sizeOf(f64);
        if (offset % @sizeOf(f64) != 0) return c.ZYNUM_DEVICE_STENCIL_VIEW_INVALID;
        if (offset > std.math.maxInt(u64) - len.*) return c.ZYNUM_DEVICE_STENCIL_OVERFLOW;
    }
    if (d.offsets[1] + bytes[1] > d.output_bytes) return c.ZYNUM_DEVICE_STENCIL_VIEW_INVALID;
    const output_kind: u32 = if (bytes[1] == d.output_bytes) c.HETERIS_KERNEL_OVERWRITE else c.HETERIS_KERNEL_READ_WRITE;

    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    switch (p.kernel) {
        inline else => |k| abi.initManifest(m, k.name(), plan.threads, d.arithmetic, 11),
    }
    abi.initInvocation(call, p.grid);
    for (0..5) |i| {
        m.params[i] = abi.param(if (i == 1) output_kind else c.HETERIS_KERNEL_READ, 8);
        call.args[i] = abi.buffer(d.bindings[i], d.offsets[i], bytes[i]);
    }
    for (m.params[5..10]) |*param| param.* = abi.param(c.HETERIS_KERNEL_U32, 4);
    m.params[10] = abi.param(c.HETERIS_KERNEL_F64, 8);
    call.args[5..11].* = .{
        abi.value(d.nx), abi.value(d.ny), abi.value(d.nz), abi.value(d.width), abi.value(d.order), abi.value(@bitCast(d.divisor)),
    };
    return c.ZYNUM_DEVICE_STENCIL_OK;
}

fn example() Desc {
    var d = std.mem.zeroes(Desc);
    d.abi_version = c.ZYNUM_DEVICE_STENCIL_ABI_VERSION;
    d.struct_size = @sizeOf(Desc);
    d.nx = 40;
    d.ny = 40;
    d.nz = 40;
    d.width = 33;
    d.order = 6;
    d.arithmetic = c.ZYNUM_DEVICE_STENCIL_FUSED;
    d.divisor = 0.75;
    d.bindings = .{ 0, 1, 2, 2, 2 };
    d.offsets = .{ 0, 0, 0, 64000 * 8, (64000 + 21) * 8 };
    d.output_bytes = 64000 * 33 * 8;
    return d;
}

test "stencil shares readers and overwrites only a complete output" {
    const t = std.testing;
    var d = example();
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_OK, zynum_device_stencil_f64_v1(&d, &m, &call));
    try t.expectEqualStrings("zynum_stencil_f64_fused6", std.mem.sliceTo(&m.symbol, 0));
    try t.expectEqual([3]u32{ 6, 40, 40 }, call.grid);
    try t.expectEqual(c.HETERIS_KERNEL_OVERWRITE, m.params[1].kind);
    try t.expectEqual(21 * 8, call.args[3].bytes);
    try t.expectEqual(d.offsets[4], call.args[4].value);
    try t.expectEqual(@as(u64, @bitCast(d.divisor)), call.args[10].value);

    inline for (.{
        .{ c.ZYNUM_DEVICE_STENCIL_SEPARATE, "zynum_stencil_f64_separate6" },
        .{ c.ZYNUM_DEVICE_STENCIL_FUSED_NEIGHBORS, "zynum_stencil_f64_fused_neighbors6" },
    }) |case| {
        d.arithmetic = case[0];
        try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_OK, zynum_device_stencil_f64_v1(&d, &m, &call));
        try t.expectEqualStrings(case[1], std.mem.sliceTo(&m.symbol, 0));
        try t.expectEqual(d.arithmetic, m.policy);
        try t.expectEqual([3]u32{ 6, 40, 40 }, call.grid);
    }

    d.ny = 1;
    d.offsets[1] = 8;
    d.arithmetic = c.ZYNUM_DEVICE_STENCIL_FUSED_NEIGHBORS;
    d.divisor = std.math.floatTrueMin(f64);
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_OK, zynum_device_stencil_f64_v1(&d, &m, &call));
    try t.expectEqualStrings("zynum_stencil_f64_fused_neighbors", std.mem.sliceTo(&m.symbol, 0));
    try t.expectEqual(c.HETERIS_KERNEL_READ_WRITE, m.params[1].kind);
    try t.expectEqual(1, call.args[10].value);
    try t.expectEqual([3]u32{ 207, 1, 1 }, call.grid);
}

test "stencil validation leaves both host outputs untouched" {
    const t = std.testing;
    const good = example();
    const blank = std.mem.zeroes(Manifest);
    const empty = std.mem.zeroes(Invocation);
    var m = blank;
    var call = empty;
    const invalid = c.ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT;
    try t.expectEqual(invalid, zynum_device_stencil_f64_v1(null, &m, &call));
    try t.expectEqual(invalid, zynum_device_stencil_f64_v1(&good, &m, @ptrCast(&m)));
    for ([_][5]u32{ .{ 0, 1, 1, 2, 3 }, .{ 0, 1, 3, 3, 4 }, .{ 0, 1, 2, 3, 5 } }) |bindings| {
        var d = good;
        d.bindings = bindings;
        try t.expectEqual(invalid, zynum_device_stencil_f64_v1(&d, &m, &call));
    }
    var d = good;
    d.offsets[1] = 8;
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_VIEW_INVALID, zynum_device_stencil_f64_v1(&d, &m, &call));
    d = good;
    d.offsets[4] = std.math.maxInt(u64) - 7;
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_OVERFLOW, zynum_device_stencil_f64_v1(&d, &m, &call));
    d = good;
    d.divisor = -0.0;
    try t.expectEqual(invalid, zynum_device_stencil_f64_v1(&d, &m, &call));
    d = good;
    d.arithmetic = 0;
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_UNSUPPORTED, zynum_device_stencil_f64_v1(&d, &m, &call));
    try t.expectEqualDeep(blank, m);
    try t.expectEqualDeep(empty, call);
}

const Block8Desc = c.zynum_device_stencil_block8_desc_v1;

export fn zynum_device_stencil_block8_f64_v1(
    desc: ?*align(1) const Block8Desc,
    row_offsets: ?[*]align(1) const u32,
    offset_count: usize,
    indices: ?[*]align(1) const u32,
    index_count: usize,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const invalid = c.ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT;
    const ranges = [_]abi.Range{
        abi.Range.init(@intFromPtr(desc), Block8Desc, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(row_offsets), u32, offset_count) orelse return invalid,
        abi.Range.init(@intFromPtr(indices), u32, index_count) orelse return invalid,
        abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
    };
    for (ranges, 0..) |range, i| {
        for (ranges[0..i]) |other| if (range.overlaps(other)) return invalid;
    }
    if (offset_count == 0 or index_count == 0) return invalid;
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_STENCIL_ABI_VERSION or d.struct_size != @sizeOf(Block8Desc) or d.reserved != 0) return invalid;

    const p = plan.planBlock8(.{
        .shape = .{ d.nx, d.ny, d.nz },
        .width = d.width,
        .order = d.order,
        .columns = d.columns,
        .entries = d.entries,
        .divisor = d.divisor,
    }, @alignCast(row_offsets.?[0..offset_count]), @alignCast(indices.?[0..index_count])) catch |err| return switch (err) {
        error.SizeOverflow => c.ZYNUM_DEVICE_STENCIL_OVERFLOW,
        error.InvalidShape, error.InvalidCoefficient, error.InvalidCsr => invalid,
        error.Unsupported => c.ZYNUM_DEVICE_STENCIL_UNSUPPORTED,
    };

    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    switch (p.kernel) {
        inline else => |kernel| abi.initManifest(m, kernel.name(), plan.block8_threads, c.ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8, 16),
    }
    abi.initInvocation(call, p.grid);
    for (p.bytes, plan.block8_alignments, 0..) |bytes, alignment, i| {
        m.params[i] = abi.param(if (i == 1) c.HETERIS_KERNEL_OVERWRITE else c.HETERIS_KERNEL_READ, alignment);
        call.args[i] = abi.buffer(@intCast(i), 0, bytes);
    }
    for (m.params[10..15]) |*param| param.* = abi.param(c.HETERIS_KERNEL_U32, 4);
    m.params[15] = abi.param(c.HETERIS_KERNEL_F64, 8);
    call.args[10..16].* = .{
        abi.value(d.nx), abi.value(d.ny), abi.value(d.nz), abi.value(d.columns), abi.value(d.entries), abi.value(@bitCast(d.divisor)),
    };
    return c.ZYNUM_DEVICE_STENCIL_OK;
}

fn block8Example() Block8Desc {
    var d = std.mem.zeroes(Block8Desc);
    d.abi_version = c.ZYNUM_DEVICE_STENCIL_ABI_VERSION;
    d.struct_size = @sizeOf(Block8Desc);
    d.nx = 9;
    d.ny = 6;
    d.nz = 7;
    d.width = 32;
    d.order = 6;
    d.columns = 17;
    d.entries = 3;
    d.divisor = 0.75;
    return d;
}

test "fused block8 stencil validates snapshot and emits exact bindings" {
    const t = std.testing;
    for ([_]u32{ 4, 8, 16, 32 }, [_][]const u8{ "zynum_stencil_f64_chebyshev_block8_w4", "zynum_stencil_f64_chebyshev_block8_w8", "zynum_stencil_f64_chebyshev_block8_w16", "zynum_stencil_f64_chebyshev_block8_w32" }) |width, name| {
        var d = block8Example();
        d.width = width;
        const rows = 9 * 6 * 7;
        var offsets: [rows + 1]u32 = @splat(3);
        offsets[0..3].* = .{ 0, 2, 2 };
        const indices = [_]u32{ 1, 0, 1 };
        var m: Manifest = undefined;
        var call: Invocation = undefined;
        try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_OK, zynum_device_stencil_block8_f64_v1(&d, &offsets, offsets.len, &indices, indices.len, &m, &call));
        try t.expectEqualStrings(name, std.mem.sliceTo(&m.symbol, 0));
        try t.expectEqual(@as(u32, 16), m.param_count);
        try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8, m.policy);
        try t.expectEqual([3]u32{ 128, 1, 1 }, m.block);
        try t.expectEqual([3]u32{ 1, 6, 7 }, call.grid);
        const panel_bytes = rows * width * 8;
        const bytes = [_]u64{ panel_bytes, panel_bytes, rows * 8, 21 * 8, rows * 8, (rows + 1) * 4, 3 * 4, 3 * 8 * 8, 17 * width * 8, panel_bytes };
        for (bytes, 0..) |len, i| {
            try t.expectEqual(if (i == 1) c.HETERIS_KERNEL_OVERWRITE else c.HETERIS_KERNEL_READ, m.params[i].kind);
            try t.expectEqual(plan.block8_alignments[i], m.params[i].alignment);
            try t.expectEqual(abi.buffer(@intCast(i), 0, len), call.args[i]);
        }
        for ([_]u64{ 9, 6, 7, 17, 3, @bitCast(d.divisor) }, 10..) |value, i| {
            try t.expectEqual(if (i == 15) c.HETERIS_KERNEL_F64 else c.HETERIS_KERNEL_U32, m.params[i].kind);
            try t.expectEqual(abi.value(value), call.args[i]);
        }
    }
    try checkBlock8W4Tail();
}

fn checkBlock8W4Tail() !void {
    const t = std.testing;
    const rows = 129 * 6 * 7;
    var offsets: [rows + 1]u32 = @splat(3);
    offsets[0..3].* = .{ 0, 2, 2 };
    var indices = [_]u32{ 1, 0, 1 };
    var d = block8Example();
    d.nx = 129;
    d.width = 4;
    var m = std.mem.zeroes(Manifest);
    var call = std.mem.zeroes(Invocation);
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_OK, zynum_device_stencil_block8_f64_v1(&d, &offsets, offsets.len, &indices, indices.len, &m, &call));
    try t.expectEqualStrings("zynum_stencil_f64_chebyshev_block8_w4", std.mem.sliceTo(&m.symbol, 0));
    try t.expectEqual([3]u32{ 2, 6, 7 }, call.grid);
    try t.expectEqual(abi.buffer(1, 0, rows * 4 * 8), call.args[1]);
    const saved_manifest = m;
    const saved_call = call;
    indices[2] = 2; // The final eight-column block would be incomplete.
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT, zynum_device_stencil_block8_f64_v1(&d, &offsets, offsets.len, &indices, indices.len, &m, &call));
    indices[2] = 1;
    offsets[2] = 1; // Decreasing offset after a nonempty row.
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT, zynum_device_stencil_block8_f64_v1(&d, &offsets, offsets.len, &indices, indices.len, &m, &call));
    offsets[2] = 2;
    d.width = 2;
    try t.expectEqual(c.ZYNUM_DEVICE_STENCIL_UNSUPPORTED, zynum_device_stencil_block8_f64_v1(&d, &offsets, offsets.len, &indices, indices.len, &m, &call));
    try t.expectEqualDeep(saved_manifest, m);
    try t.expectEqualDeep(saved_call, call);
}

test "fused block8 stencil rejects malformed inputs without changing outputs" {
    const t = std.testing;
    const good = block8Example();
    const rows = 9 * 6 * 7;
    const invalid = c.ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT;
    const unsupported = c.ZYNUM_DEVICE_STENCIL_UNSUPPORTED;
    var offsets: [rows + 1]u32 = @splat(3);
    offsets[0] = 0;
    var indices = [_]u32{ 1, 0, 1 };
    const blank = std.mem.zeroes(Manifest);
    const empty = std.mem.zeroes(Invocation);
    var m = blank;
    var call = empty;
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(null, &offsets, offsets.len, &indices, indices.len, &m, &call));
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(&good, &offsets, offsets.len, &indices, indices.len, &m, @ptrCast(&m)));
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(&good, &offsets, offsets.len - 1, &indices, indices.len, &m, &call));
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(&good, &offsets, offsets.len, &indices, indices.len - 1, &m, &call));
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(&good, &offsets, offsets.len, &offsets, indices.len, &m, &call));
    const misaligned: [*]align(1) const u32 = @ptrFromInt(@intFromPtr(&offsets) + 1);
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(&good, misaligned, offsets.len, &indices, indices.len, &m, &call));
    indices[1] = 2;
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(&good, &offsets, offsets.len, &indices, indices.len, &m, &call));
    indices[1] = 0;
    offsets[2] = 2;
    try t.expectEqual(invalid, zynum_device_stencil_block8_f64_v1(&good, &offsets, offsets.len, &indices, indices.len, &m, &call));
    offsets[2] = 3;
    for (0..12) |i| {
        var d = good;
        const status = switch (i) {
            0 => blk: {
                d.reserved = 1;
                break :blk invalid;
            },
            1 => blk: {
                d.abi_version = 0;
                break :blk invalid;
            },
            2 => blk: {
                d.struct_size -= 1;
                break :blk invalid;
            },
            3 => blk: {
                d.width = 24;
                break :blk unsupported;
            },
            4 => blk: {
                d.order = 5;
                break :blk unsupported;
            },
            5 => blk: {
                d.nx = 5;
                break :blk unsupported;
            },
            6 => blk: {
                d.ny = 65536;
                break :blk unsupported;
            },
            7 => blk: {
                d.nz = 0;
                break :blk invalid;
            },
            8 => blk: {
                d.columns = 7;
                break :blk invalid;
            },
            9 => blk: {
                d.entries = 0;
                break :blk invalid;
            },
            10 => blk: {
                d.divisor = -0.0;
                break :blk invalid;
            },
            else => blk: {
                d.nx = std.math.maxInt(u32);
                d.ny = d.nx;
                d.nz = d.nx;
                break :blk c.ZYNUM_DEVICE_STENCIL_OVERFLOW;
            },
        };
        try t.expectEqual(status, zynum_device_stencil_block8_f64_v1(&d, &offsets, offsets.len, &indices, indices.len, &m, &call));
    }
    try t.expectEqualDeep(blank, m);
    try t.expectEqualDeep(empty, call);
}
