// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host-only plans for packed FP64 panels. Allocate nothing and publish
//! nothing until all caller-supplied metadata has passed validation.
const std = @import("std");
const abi = @import("abi.zig");
const panel = @import("zynum-device-plan").panel;
const c = @import("zynum-device-c");
const Desc = c.zynum_device_panel_desc_v1;
const Manifest = c.heteris_kernel_manifest_v1;
const Invocation = c.heteris_kernel_invocation_v1;
const Status = c.zynum_device_panel_status;
const invalid = c.ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT;
const unsupported = c.ZYNUM_DEVICE_PANEL_UNSUPPORTED;
const view = c.ZYNUM_DEVICE_PANEL_VIEW_INVALID;
const overflow = c.ZYNUM_DEVICE_PANEL_OVERFLOW;

export fn zynum_device_panel_f64_v1(
    desc: ?*align(1) const Desc,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const ranges = [_]abi.Range{
        abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
    };
    for (ranges, 0..) |a, i| {
        for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
    }
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_PANEL_ABI_VERSION or d.struct_size != @sizeOf(Desc)) return invalid;
    if (d.bindings[0] > 1 or d.bindings[1] > 1 or d.bindings[0] == d.bindings[1]) return invalid;
    if (d.policy != c.ZYNUM_DEVICE_PANEL_SEPARATE and d.policy != c.ZYNUM_DEVICE_PANEL_FUSED) return unsupported;
    const fused = d.policy == c.ZYNUM_DEVICE_PANEL_FUSED;
    const operation: panel.Operation = switch (d.operation) {
        c.ZYNUM_DEVICE_PANEL_SCALE => .scale,
        c.ZYNUM_DEVICE_PANEL_AXPY => .axpy,
        c.ZYNUM_DEVICE_PANEL_SWAP_AXPY => .swap_axpy,
        else => return unsupported,
    };
    if (fused and !operation.supportsFused()) return unsupported;
    if (operation == .swap_axpy and d.width % 2 != 0) return invalid;
    const p = panel.plan(d.rows, d.width, d.even, d.odd) catch |err| return switch (err) {
        error.InvalidShape => invalid,
        error.Unsupported => unsupported,
        error.SizeOverflow => overflow,
    };
    for (d.offsets) |offset| {
        if (offset % 8 != 0) return view;
        if (offset > std.math.maxInt(u64) - p.bytes) return overflow;
    }
    if (d.offsets[1] + p.bytes > d.output_bytes) return view;
    if (operation == .scale and (d.offsets[1] != 0 or p.bytes != d.output_bytes)) return view;

    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    switch (operation) {
        inline else => |op| {
            if (fused) abi.initManifest(m, op.fusedName(), panel.threads, d.policy, 6) else abi.initManifest(m, op.name(), panel.threads, d.policy, 6);
        },
    }
    abi.initInvocation(call, .{ p.blocks, 1, 1 });
    m.params[0] = abi.param(c.HETERIS_KERNEL_READ, 8);
    m.params[1] = abi.param(if (operation == .scale) c.HETERIS_KERNEL_OVERWRITE else c.HETERIS_KERNEL_READ_WRITE, 8);
    for (0..2) |i| call.args[i] = abi.buffer(d.bindings[i], d.offsets[i], p.bytes);
    m.params[2] = abi.param(c.HETERIS_KERNEL_U32, 4);
    m.params[3] = m.params[2];
    call.args[2] = abi.value(d.rows);
    call.args[3] = abi.value(d.width);
    m.params[4] = abi.param(c.HETERIS_KERNEL_F64, 8);
    m.params[5] = m.params[4];
    call.args[4] = abi.value(@bitCast(d.even));
    call.args[5] = abi.value(@bitCast(d.odd));
    return c.ZYNUM_DEVICE_PANEL_OK;
}

const RademacherDesc = c.zynum_device_rademacher_desc_v1;

export fn zynum_device_rademacher_f64_v1(
    desc: ?*align(1) const RademacherDesc,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const ranges = [_]abi.Range{
        abi.Range.init(@intFromPtr(desc), RademacherDesc, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
    };
    for (ranges, 0..) |a, i| {
        for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
    }
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_RADEMACHER_ABI_VERSION or d.struct_size != @sizeOf(RademacherDesc)) return invalid;
    const p = panel.rademacherPlan(d.rows, d.width, d.first_index, d.magnitude) catch |err| return switch (err) {
        error.InvalidShape => invalid,
        error.Unsupported => unsupported,
        error.SizeOverflow => overflow,
    };
    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    abi.initManifest(m, panel.rademacher_name, panel.threads, c.ZYNUM_DEVICE_RADEMACHER_ABI_VERSION, 10);
    abi.initInvocation(call, .{ p.blocks, 1, 1 });
    m.params[0] = abi.param(c.HETERIS_KERNEL_OVERWRITE, 8);
    m.params[1] = abi.param(c.HETERIS_KERNEL_READ, 8);
    call.args[0] = abi.buffer(0, 0, p.bytes);
    call.args[1] = abi.buffer(1, 0, @as(u64, d.width) * @sizeOf(u64));
    m.params[2] = abi.param(c.HETERIS_KERNEL_U32, 4);
    m.params[3] = m.params[2];
    call.args[2] = abi.value(d.rows);
    call.args[3] = abi.value(d.width);
    m.params[4] = abi.param(c.HETERIS_KERNEL_U64, 8);
    call.args[4] = abi.value(d.first_index);
    for (0..4) |i| {
        m.params[5 + i] = m.params[4];
        call.args[5 + i] = abi.value(d.round_xor[i]);
    }
    m.params[9] = m.params[4];
    call.args[9] = abi.value(@bitCast(d.magnitude));
    return c.ZYNUM_DEVICE_PANEL_OK;
}

fn example() Desc {
    return .{
        .abi_version = c.ZYNUM_DEVICE_PANEL_ABI_VERSION,
        .struct_size = @sizeOf(Desc),
        .rows = 257,
        .width = 3,
        .operation = c.ZYNUM_DEVICE_PANEL_SCALE,
        .policy = c.ZYNUM_DEVICE_PANEL_SEPARATE,
        .bindings = .{ 0, 1 },
        .even = -0.0,
        .odd = 2.5,
        .offsets = .{ 16, 0 },
        .output_bytes = 257 * 3 * 8,
    };
}

test "panel scale and AXPY preserve exact grants, parity weights and geometry" {
    const expect = std.testing.expect;
    var d = example();
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    try expect(zynum_device_panel_f64_v1(&d, &m, &call) == c.ZYNUM_DEVICE_PANEL_OK);
    try expect(std.mem.eql(u8, std.mem.sliceTo(&m.symbol, 0), "zynum_panel_f64_scale"));
    try expect(m.policy == d.policy and m.param_count == 6 and m.block[0] == panel.threads);
    try expect(call.grid[0] == 4 and call.grid[1] == 1 and call.grid[2] == 1);
    try expect(m.params[0].kind == c.HETERIS_KERNEL_READ and m.params[1].kind == c.HETERIS_KERNEL_OVERWRITE);
    try expect(call.args[0].binding == 0 and call.args[0].value == 16 and call.args[0].bytes == d.output_bytes);
    try expect(call.args[1].binding == 1 and call.args[1].value == 0 and call.args[1].bytes == d.output_bytes);
    try expect(call.args[2].value == d.rows and call.args[3].value == d.width);
    try expect(call.args[4].value == @as(u64, @bitCast(d.even)) and call.args[5].value == @as(u64, @bitCast(d.odd)));
    d.operation = c.ZYNUM_DEVICE_PANEL_SWAP_AXPY;
    const before = call;
    const before_manifest = m;
    try expect(zynum_device_panel_f64_v1(&d, &m, &call) == c.ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT);
    try std.testing.expectEqualDeep(before, call);
    try std.testing.expectEqualDeep(before_manifest, m);
    d.width = 6;
    d.output_bytes *= 2;
    try expect(zynum_device_panel_f64_v1(&d, &m, &call) == c.ZYNUM_DEVICE_PANEL_OK);
    try expect(std.mem.eql(u8, std.mem.sliceTo(&m.symbol, 0), "zynum_panel_f64_swap_axpy"));
    try expect(m.params[1].kind == c.HETERIS_KERNEL_READ_WRITE and call.grid[0] == 7);
    d.width = 3;
    d.output_bytes /= 2;
    d.operation = c.ZYNUM_DEVICE_PANEL_AXPY;
    d.bindings = .{ 1, 0 };
    d.offsets[1] = 8;
    d.output_bytes += 16;
    try expect(zynum_device_panel_f64_v1(&d, &m, &call) == c.ZYNUM_DEVICE_PANEL_OK);
    try expect(std.mem.eql(u8, std.mem.sliceTo(&m.symbol, 0), "zynum_panel_f64_axpy"));
    try expect(m.params[1].kind == c.HETERIS_KERNEL_READ_WRITE);
    try expect(call.args[0].binding == 1 and call.args[1].binding == 0 and call.args[1].value == 8 and call.args[1].bytes == 257 * 3 * 8);
}

test "invalid panel descriptors never publish partial results" {
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    @memset(std.mem.asBytes(&m), 0x4a);
    @memset(std.mem.asBytes(&call), 0xa4);
    const initial_m = m;
    const initial_call = call;
    for (0..15) |i| {
        var d = example();
        switch (i) {
            0 => d.abi_version += 1,
            1 => d.struct_size -= 1,
            2 => d.rows = 0,
            3 => d.width = 0,
            4 => d.width = 33,
            5 => d.operation = 0,
            6 => d.policy = 0,
            7 => d.bindings = .{ 1, 1 },
            8 => d.bindings[1] = 2,
            9 => d.even = std.math.inf(f64),
            10 => d.odd = std.math.nan(f64),
            11 => d.offsets[0] = 1,
            12 => d.offsets[0] = std.math.maxInt(u64) - 7,
            13 => d.output_bytes += 8,
            else => d.output_bytes -= 1,
        }
        try std.testing.expect(zynum_device_panel_f64_v1(&d, &m, &call) != c.ZYNUM_DEVICE_PANEL_OK);
    }
    const d = example();
    try std.testing.expectEqual(invalid, zynum_device_panel_f64_v1(null, &m, &call));
    try std.testing.expectEqual(invalid, zynum_device_panel_f64_v1(&d, null, &call));
    try std.testing.expectEqual(invalid, zynum_device_panel_f64_v1(&d, &m, null));
    try std.testing.expectEqual(invalid, zynum_device_panel_f64_v1(&d, @ptrCast(&call), &call));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&initial_m), std.mem.asBytes(&m));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&initial_call), std.mem.asBytes(&call));
}

const MixDesc = c.zynum_device_mix_desc_v1;

export fn zynum_device_mix_f64_v1(
    desc: ?*align(1) const MixDesc,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const ranges = [_]abi.Range{
        abi.Range.init(@intFromPtr(desc), MixDesc, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
    };
    for (ranges, 0..) |a, i| {
        for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
    }
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_MIX_ABI_VERSION or d.struct_size != @sizeOf(MixDesc) or d.reserved != 0) return invalid;
    if (d.policy != c.ZYNUM_DEVICE_PANEL_SEPARATE and d.policy != c.ZYNUM_DEVICE_PANEL_FUSED) return unsupported;
    const fused = d.policy == c.ZYNUM_DEVICE_PANEL_FUSED;
    const operation: panel.MixOperation = switch (d.operation) {
        c.ZYNUM_DEVICE_MIX_ASSIGN => .assign,
        c.ZYNUM_DEVICE_MIX_ADD => .add,
        c.ZYNUM_DEVICE_MIX_SQUARE => .square,
        c.ZYNUM_DEVICE_MIX_ADD_NORMSQ => .add_normsq,
        c.ZYNUM_DEVICE_MIX_ASSIGN4 => .assign4,
        c.ZYNUM_DEVICE_MIX_ADD4 => .add4,
        else => return unsupported,
    };
    const variant = panel.mixVariant(operation, d.outputs) orelse return invalid;
    if (fused and !variant.supportsFused()) return unsupported;
    const p = panel.mixPlan(variant, d.rows, d.width, d.weight) catch |err| return switch (err) {
        error.InvalidShape => invalid,
        error.Unsupported => unsupported,
        error.SizeOverflow => overflow,
    };
    const reads = variant.readBuffers();
    const buffers = variant.buffers();
    if (variant.coefficientBinding()) |binding| {
        if (d.coefficient_offset % @sizeOf(f64) != 0) return view;
        const bytes = panel.mixBufferBytes(variant, p.bytes, binding);
        if (d.coefficient_offset > std.math.maxInt(u64) - bytes) return overflow;
    } else if (d.coefficient_offset != 0) {
        return invalid;
    }

    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    switch (variant) {
        inline else => |v| {
            if (fused) abi.initManifest(m, v.fusedName(), panel.threads, d.policy, @intCast(v.parameters().len)) else abi.initManifest(m, v.name(), panel.threads, d.policy, @intCast(v.parameters().len));
        },
    }
    abi.initInvocation(call, .{ p.blocks, 1, 1 });
    const output_mode = if (variant.overwrites())
        c.HETERIS_KERNEL_OVERWRITE
    else
        c.HETERIS_KERNEL_READ_WRITE;
    for (0..buffers) |i| {
        m.params[i] = abi.param(if (i < reads) c.HETERIS_KERNEL_READ else output_mode, @alignOf(f64));
        const offset = if (variant.coefficientBinding() == @as(u32, @intCast(i))) d.coefficient_offset else 0;
        call.args[i] = abi.buffer(@intCast(i), offset, panel.mixBufferBytes(variant, p.bytes, @intCast(i)));
    }
    m.params[buffers] = abi.param(c.HETERIS_KERNEL_U32, 4);
    m.params[buffers + 1] = m.params[buffers];
    call.args[buffers] = abi.value(d.rows);
    call.args[buffers + 1] = abi.value(d.width);
    if (operation == .add_normsq) {
        m.params[buffers + 2] = abi.param(c.HETERIS_KERNEL_F64, 8);
        call.args[buffers + 2] = abi.value(@bitCast(d.weight));
    }
    return c.ZYNUM_DEVICE_PANEL_OK;
}

fn mixExample() MixDesc {
    return .{
        .abi_version = c.ZYNUM_DEVICE_MIX_ABI_VERSION,
        .struct_size = @sizeOf(MixDesc),
        .rows = 257,
        .width = 3,
        .operation = c.ZYNUM_DEVICE_MIX_ASSIGN,
        .outputs = 4,
        .policy = c.ZYNUM_DEVICE_PANEL_SEPARATE,
        .reserved = 0,
        .coefficient_offset = 16,
        .weight = 0,
    };
}

test "mix C planner emits exact manifest for every specialized variant" {
    const expect = std.testing.expect;
    const expectEqual = std.testing.expectEqual;
    // Shared signature catalog is the independent image ABI authority.
    const signature = @import("zynum-device-plan");
    inline for (comptime std.enums.values(panel.MixVariant)) |variant| {
        var d = mixExample();
        d.operation = switch (variant.operation()) {
            .assign => c.ZYNUM_DEVICE_MIX_ASSIGN,
            .add => c.ZYNUM_DEVICE_MIX_ADD,
            .square => c.ZYNUM_DEVICE_MIX_SQUARE,
            .add_normsq => c.ZYNUM_DEVICE_MIX_ADD_NORMSQ,
            .assign4 => c.ZYNUM_DEVICE_MIX_ASSIGN4,
            .add4 => c.ZYNUM_DEVICE_MIX_ADD4,
        };
        d.outputs = variant.outputs();
        const weighted = variant.operation() == .add_normsq;
        d.weight = if (weighted) -3.25 else 0;
        const read = variant.readBuffers();
        const buffers = variant.buffers();
        d.coefficient_offset = if (variant.coefficientBinding() != null) 16 else 0;
        var m: Manifest = undefined;
        var call: Invocation = undefined;
        try expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_mix_f64_v1(&d, &m, &call));
        try expect(std.mem.eql(u8, std.mem.sliceTo(&m.symbol, 0), variant.name()));
        const entry = comptime signature.lookup(variant.name()).?;
        try expectEqual(@as(u32, @intCast(entry.parameters.len)), m.param_count);
        try expectEqual(entry.threads, m.block[0]);
        try expectEqual(@as(u32, 4), call.grid[0]);
        try expectEqual(@as(u32, 1), call.grid[1]);
        try expectEqual(@as(u32, 1), call.grid[2]);
        try expectEqual(d.policy, m.policy);
        for (0..buffers) |i| {
            const table = variant.coefficientBinding() == @as(u32, @intCast(i));
            const kind = if (i < read)
                c.HETERIS_KERNEL_READ
            else if (variant.overwrites())
                c.HETERIS_KERNEL_OVERWRITE
            else
                c.HETERIS_KERNEL_READ_WRITE;
            try expectEqual(kind, m.params[i].kind);
            try expectEqual(@as(u32, 8), m.params[i].alignment);
            try expectEqual(@as(u32, @intCast(i)), call.args[i].binding);
            try expectEqual(if (table) d.coefficient_offset else 0, call.args[i].value);
            try expectEqual(if (table) @as(u64, d.outputs) * variant.mixInputs() * @sizeOf(f64) else 257 * 3 * 8, call.args[i].bytes);
        }
        try expectEqual(c.HETERIS_KERNEL_U32, m.params[buffers].kind);
        try expectEqual(c.HETERIS_KERNEL_U32, m.params[buffers + 1].kind);
        try expectEqual(@as(u64, d.rows), call.args[buffers].value);
        try expectEqual(@as(u64, d.width), call.args[buffers + 1].value);
        try expectEqual(c.HETERIS_KERNEL_NO_BINDING, call.args[buffers].binding);
        try expectEqual(c.HETERIS_KERNEL_NO_BINDING, call.args[buffers + 1].binding);
        if (weighted) {
            try expectEqual(c.HETERIS_KERNEL_F64, m.params[buffers + 2].kind);
            try expectEqual(@as(u64, @bitCast(d.weight)), call.args[buffers + 2].value);
            try expectEqual(c.HETERIS_KERNEL_NO_BINDING, call.args[buffers + 2].binding);
        }
        const count = m.param_count;
        for (count..c.HETERIS_KERNEL_MAX_ARGS) |i| {
            try expectEqual(@as(u32, 0), m.params[i].kind);
            try expectEqual(@as(u64, 0), call.args[i].bytes);
            try expectEqual(@as(u64, 0), call.args[i].value);
        }

        const separate_m = m;
        const separate_call = call;
        d.policy = c.ZYNUM_DEVICE_PANEL_FUSED;
        if (comptime variant.supportsFused()) {
            try expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_mix_f64_v1(&d, &m, &call));
            try std.testing.expectEqualStrings(variant.fusedName(), std.mem.sliceTo(&m.symbol, 0));
            try expectEqual(d.policy, m.policy);
            try expectEqual(separate_m.param_count, m.param_count);
            try std.testing.expectEqualDeep(separate_m.params, m.params);
            try std.testing.expectEqualDeep(separate_m.block, m.block);
            try std.testing.expectEqualDeep(separate_call, call);
            const fused_entry = comptime signature.lookup(variant.fusedName()).?;
            try expectEqual(entry.parameters.len, fused_entry.parameters.len);
            try expectEqual(entry.threads, fused_entry.threads);
        } else {
            try expectEqual(unsupported, zynum_device_mix_f64_v1(&d, &m, &call));
            try std.testing.expectEqualDeep(separate_m, m);
            try std.testing.expectEqualDeep(separate_call, call);
        }
    }
}

test "invalid mix descriptors preserve outputs and reject aliasing storage" {
    const expectEqual = std.testing.expectEqual;
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    @memset(std.mem.asBytes(&m), 0x4a);
    @memset(std.mem.asBytes(&call), 0xa4);
    const initial_m = m;
    const initial_call = call;
    for (0..20) |i| {
        var d = mixExample();
        const want = switch (i) {
            0 => blk: {
                d.abi_version += 1;
                break :blk invalid;
            },
            1 => blk: {
                d.struct_size -= 1;
                break :blk invalid;
            },
            2 => blk: {
                d.rows = 0;
                break :blk invalid;
            },
            3 => blk: {
                d.width = 0;
                break :blk invalid;
            },
            4 => blk: {
                d.width = 33;
                break :blk unsupported;
            },
            5 => blk: {
                d.operation = 0;
                break :blk unsupported;
            },
            6 => blk: {
                d.policy = 0;
                break :blk unsupported;
            },
            7 => blk: {
                d.reserved = 1;
                break :blk invalid;
            },
            8 => blk: {
                d.outputs = 0;
                break :blk invalid;
            },
            9 => blk: {
                d.outputs = 5;
                break :blk invalid;
            },
            10 => blk: {
                d.weight = 1.0;
                break :blk invalid;
            },
            11 => blk: {
                d.coefficient_offset = 1;
                break :blk view;
            },
            12 => blk: {
                d.coefficient_offset = std.math.maxInt(u64) - 7;
                break :blk overflow;
            },
            else => blk: {
                d.operation = if (i % 2 == 0) c.ZYNUM_DEVICE_MIX_SQUARE else c.ZYNUM_DEVICE_MIX_ADD_NORMSQ;
                d.outputs = 1;
                d.coefficient_offset = 0;
                switch (i) {
                    13, 14 => d.outputs = 2,
                    15, 16 => d.coefficient_offset = 8,
                    17 => d.weight = std.math.nan(f64),
                    18 => d.weight = 1.0,
                    else => d.weight = std.math.inf(f64),
                }
                break :blk invalid;
            },
        };
        try expectEqual(want, zynum_device_mix_f64_v1(&d, &m, &call));
    }
    for ([_]u32{ c.ZYNUM_DEVICE_MIX_ASSIGN4, c.ZYNUM_DEVICE_MIX_ADD4 }) |operation| {
        var bad = mixExample();
        bad.operation = operation;
        bad.outputs = 5;
        try expectEqual(invalid, zynum_device_mix_f64_v1(&bad, &m, &call));
        bad.outputs = 4;
        bad.coefficient_offset = 1;
        try expectEqual(view, zynum_device_mix_f64_v1(&bad, &m, &call));
        bad.coefficient_offset = std.math.maxInt(u64) - 7;
        try expectEqual(overflow, zynum_device_mix_f64_v1(&bad, &m, &call));
        bad.coefficient_offset = 0;
        bad.weight = std.math.nan(f64);
        try expectEqual(invalid, zynum_device_mix_f64_v1(&bad, &m, &call));
    }
    const d = mixExample();
    try expectEqual(invalid, zynum_device_mix_f64_v1(null, &m, &call));
    try expectEqual(invalid, zynum_device_mix_f64_v1(&d, null, &call));
    try expectEqual(invalid, zynum_device_mix_f64_v1(&d, &m, null));
    try expectEqual(invalid, zynum_device_mix_f64_v1(&d, @ptrCast(&call), &call));
    try expectEqual(invalid, zynum_device_mix_f64_v1(@ptrCast(&m), &m, &call));
    try expectEqual(invalid, zynum_device_mix_f64_v1(@ptrFromInt(@intFromPtr(&d) + 1), &m, &call));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&initial_m), std.mem.asBytes(&m));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&initial_call), std.mem.asBytes(&call));
}

test "mix planner preserves 64-bit panel spans and coefficient offsets" {
    var d = mixExample();
    d.rows = std.math.maxInt(u32);
    d.width = 32;
    d.coefficient_offset = std.math.maxInt(u64) - 263;
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    try std.testing.expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_mix_f64_v1(&d, &m, &call));
    try std.testing.expectEqual(@as(u32, 536870912), call.grid[0]);
    try std.testing.expectEqual(@as(u64, d.rows) * d.width * 8, call.args[12].bytes);
    try std.testing.expectEqual(d.coefficient_offset, call.args[8].value);
    d.coefficient_offset += 8;
    try std.testing.expectEqual(overflow, zynum_device_mix_f64_v1(&d, &m, &call));
    d.operation = c.ZYNUM_DEVICE_MIX_ASSIGN4;
    d.coefficient_offset = std.math.maxInt(u64) - 135;
    try std.testing.expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_mix_f64_v1(&d, &m, &call));
    try std.testing.expectEqual(@as(u64, d.rows) * d.width * 8, call.args[8].bytes);
    try std.testing.expectEqual(@as(u64, 128), call.args[4].bytes);
    try std.testing.expectEqual(d.coefficient_offset, call.args[4].value);
    d.coefficient_offset += 8;
    try std.testing.expectEqual(overflow, zynum_device_mix_f64_v1(&d, &m, &call));
}

test "fused scalar panel operations keep grants and reject unsupported swap" {
    var d = example();
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    for ([_]u32{ c.ZYNUM_DEVICE_PANEL_SCALE, c.ZYNUM_DEVICE_PANEL_AXPY }) |operation| {
        d.operation = operation;
        d.policy = c.ZYNUM_DEVICE_PANEL_SEPARATE;
        try std.testing.expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_panel_f64_v1(&d, &m, &call));
        const separate_m = m;
        const separate_call = call;
        d.policy = c.ZYNUM_DEVICE_PANEL_FUSED;
        try std.testing.expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_panel_f64_v1(&d, &m, &call));
        const name = if (operation == c.ZYNUM_DEVICE_PANEL_SCALE) "zynum_panel_f64_scale_fused" else "zynum_panel_f64_axpy_fused";
        try std.testing.expectEqualStrings(name, std.mem.sliceTo(&m.symbol, 0));
        try std.testing.expectEqual(d.policy, m.policy);
        try std.testing.expectEqualDeep(separate_m.params, m.params);
        try std.testing.expectEqualDeep(separate_call, call);
    }
    const before_m = m;
    const before_call = call;
    d.operation = c.ZYNUM_DEVICE_PANEL_SWAP_AXPY;
    d.width = 4;
    d.output_bytes = @as(u64, d.rows) * d.width * 8;
    try std.testing.expectEqual(unsupported, zynum_device_panel_f64_v1(&d, &m, &call));
    try std.testing.expectEqualDeep(before_m, m);
    try std.testing.expectEqualDeep(before_call, call);
}

test "Rademacher planner binds whole output and caller-owned prefix, without altering scalar bits" {
    const expect = std.testing.expect;
    var d: RademacherDesc = .{
        .abi_version = c.ZYNUM_DEVICE_RADEMACHER_ABI_VERSION,
        .struct_size = @sizeOf(RademacherDesc),
        .rows = 257,
        .width = 1,
        .first_index = std.math.maxInt(u64) - 256,
        .round_xor = .{ 0, 1, 0x0123456789abcdef, std.math.maxInt(u64) },
        .magnitude = @bitCast(@as(u64, 1)),
    };
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    for (1..panel.max_width + 1) |width| {
        d.width = @intCast(width);
        try expect(zynum_device_rademacher_f64_v1(&d, &m, &call) == c.ZYNUM_DEVICE_PANEL_OK);
        try expect(std.mem.eql(u8, std.mem.sliceTo(&m.symbol, 0), panel.rademacher_name));
        try expect(m.param_count == 10 and m.min_sm == 80 and m.block[0] == panel.threads and m.block[1] == 1 and m.block[2] == 1);
        try expect(call.grid[0] == (257 * width + 255) / 256 and call.grid[1] == 1 and call.grid[2] == 1);
        try expect(m.params[0].kind == c.HETERIS_KERNEL_OVERWRITE and m.params[1].kind == c.HETERIS_KERNEL_READ);
        try expect(call.args[0].binding == 0 and call.args[0].value == 0 and call.args[0].bytes == 257 * width * 8);
        try expect(call.args[1].binding == 1 and call.args[1].value == 0 and call.args[1].bytes == width * 8);
        for (2..10) |i| {
            try expect(call.args[i].binding == c.HETERIS_KERNEL_NO_BINDING and call.args[i].bytes == 0);
            try expect(m.params[i].kind == if (i < 4) c.HETERIS_KERNEL_U32 else c.HETERIS_KERNEL_U64);
        }
        try expect(call.args[2].value == 257 and call.args[3].value == width and call.args[4].value == d.first_index);
        for (0..4) |i| try expect(call.args[5 + i].value == d.round_xor[i]);
        try expect(call.args[9].value == 1);
    }

    const before_m = m;
    const before_call = call;
    for (0..9) |i| {
        var bad = d;
        const status: Status = switch (i) {
            0 => blk: {
                bad.abi_version += 1;
                break :blk invalid;
            },
            1 => blk: {
                bad.struct_size -= 1;
                break :blk invalid;
            },
            2 => blk: {
                bad.rows = 0;
                break :blk invalid;
            },
            3 => blk: {
                bad.width = 0;
                break :blk invalid;
            },
            4 => blk: {
                bad.width += 1;
                break :blk unsupported;
            },
            5 => blk: {
                bad.first_index += 1;
                break :blk overflow;
            },
            6 => blk: {
                bad.magnitude = 0;
                break :blk invalid;
            },
            7 => blk: {
                bad.magnitude = std.math.inf(f64);
                break :blk invalid;
            },
            else => blk: {
                bad.magnitude = std.math.nan(f64);
                break :blk invalid;
            },
        };
        try expect(zynum_device_rademacher_f64_v1(&bad, &m, &call) == status);
        try std.testing.expectEqualDeep(before_m, m);
        try std.testing.expectEqualDeep(before_call, call);
    }
    try expect(zynum_device_rademacher_f64_v1(null, &m, &call) == invalid);
    try expect(zynum_device_rademacher_f64_v1(&d, null, &call) == invalid);
    try expect(zynum_device_rademacher_f64_v1(&d, &m, null) == invalid);
    try expect(zynum_device_rademacher_f64_v1(&d, @ptrCast(&call), &call) == invalid);
    try expect(zynum_device_rademacher_f64_v1(@ptrCast(&m), &m, &call) == invalid);
    try expect(zynum_device_rademacher_f64_v1(@ptrFromInt(@intFromPtr(&d) + 1), &m, &call) == invalid);
    try std.testing.expectEqualDeep(before_m, m);
    try std.testing.expectEqualDeep(before_call, call);
}

const OrderedDesc = c.zynum_device_ordered_axpy_desc_v1;
export fn zynum_device_ordered_axpy_f64_v1(
    desc: ?*align(1) const OrderedDesc,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const ranges = [_]abi.Range{
        abi.Range.init(@intFromPtr(desc), OrderedDesc, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
    };
    for (ranges, 0..) |a, i| {
        for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
    }
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_ORDERED_AXPY_V1 or d.struct_size != @sizeOf(OrderedDesc) or d.reserved != 0 or d.count < 2 or d.count > 3) return invalid;
    for (0..d.count) |i| if (!std.math.isFinite(d.even[i]) or !std.math.isFinite(d.odd[i])) return invalid;
    const p = panel.plan(d.rows, d.width, 0, 0) catch |err| return switch (err) {
        error.InvalidShape => invalid,
        error.Unsupported => unsupported,
        error.SizeOverflow => overflow,
    };
    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    const start = d.count + 1;
    if (d.count == 2) {
        abi.initManifest(m, panel.orderedName(2), panel.threads, c.ZYNUM_DEVICE_PANEL_SEPARATE, 9);
    } else {
        abi.initManifest(m, panel.orderedName(3), panel.threads, c.ZYNUM_DEVICE_PANEL_SEPARATE, 12);
    }
    abi.initInvocation(call, .{ p.blocks, 1, 1 });
    for (0..start) |i| {
        m.params[i] = abi.param(if (i == d.count) c.HETERIS_KERNEL_READ_WRITE else c.HETERIS_KERNEL_READ, 8);
        call.args[i] = abi.buffer(@intCast(i), 0, p.bytes);
    }
    m.params[start] = abi.param(c.HETERIS_KERNEL_U32, 4);
    m.params[start + 1] = m.params[start];
    call.args[start] = abi.value(d.rows);
    call.args[start + 1] = abi.value(d.width);
    for (0..d.count) |i| {
        m.params[start + 2 + 2 * i] = abi.param(c.HETERIS_KERNEL_F64, 8);
        m.params[start + 3 + 2 * i] = m.params[start + 2 + 2 * i];
        call.args[start + 2 + 2 * i] = abi.value(@bitCast(d.even[i]));
        call.args[start + 3 + 2 * i] = abi.value(@bitCast(d.odd[i]));
    }
    return c.ZYNUM_DEVICE_PANEL_OK;
}

test "ordered AXPY host plans validate full disjoint storage transactionally" {
    const t = std.testing;
    var d: OrderedDesc = .{
        .abi_version = c.ZYNUM_DEVICE_ORDERED_AXPY_V1,
        .struct_size = @sizeOf(OrderedDesc),
        .rows = 257,
        .width = 3,
        .count = 2,
        .reserved = 0,
        .even = .{ 1, -2, 0x1p-1074 },
        .odd = .{ -0.0, 0, 0.5 },
    };
    var m: Manifest = undefined;
    var call: Invocation = undefined;
    const bytes = 257 * 3 * 8;
    for (2..4) |n| {
        d.count = @intCast(n);
        try t.expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_ordered_axpy_f64_v1(&d, &m, &call));
        try t.expectEqual(@as(u32, if (n == 2) 9 else 12), m.param_count);
        try t.expectEqual(@as(u32, c.ZYNUM_DEVICE_PANEL_SEPARATE), m.policy);
        try t.expectEqualStrings(if (n == 2) "zynum_panel_f64_ordered_axpy2" else "zynum_panel_f64_ordered_axpy3", std.mem.sliceTo(&m.symbol, 0));
        try t.expectEqualDeep([3]u32{ 4, 1, 1 }, call.grid);
        try t.expectEqualDeep([3]u32{ 256, 1, 1 }, m.block);
        for (0..n + 1) |i| {
            try t.expectEqualDeep(abi.param(if (i == n) c.HETERIS_KERNEL_READ_WRITE else c.HETERIS_KERNEL_READ, 8), m.params[i]);
            try t.expectEqualDeep(abi.buffer(@intCast(i), 0, bytes), call.args[i]);
        }
        for (0..2) |j| {
            try t.expectEqualDeep(abi.param(c.HETERIS_KERNEL_U32, 4), m.params[n + 1 + j]);
        }
        try t.expectEqualDeep(abi.value(d.rows), call.args[n + 1]);
        try t.expectEqualDeep(abi.value(d.width), call.args[n + 2]);
        for (0..n) |i| {
            try t.expectEqualDeep(abi.param(c.HETERIS_KERNEL_F64, 8), m.params[n + 3 + 2 * i]);
            try t.expectEqualDeep(abi.param(c.HETERIS_KERNEL_F64, 8), m.params[n + 4 + 2 * i]);
            try t.expectEqualDeep(abi.value(@bitCast(d.even[i])), call.args[n + 3 + 2 * i]);
            try t.expectEqualDeep(abi.value(@bitCast(d.odd[i])), call.args[n + 4 + 2 * i]);
        }
    }
    const before_m = m;
    const before_call = call;
    const good = d;
    for (0..8) |i| {
        d = good;
        switch (i) {
            0 => d.abi_version += 1,
            1 => d.struct_size -= 1,
            2 => d.rows = 0,
            3 => d.width = 0,
            4 => d.reserved = 1,
            5 => d.count = 1,
            6 => d.count = 4,
            7 => d.odd[2] = std.math.nan(f64),
            else => unreachable,
        }
        try t.expectEqual(invalid, zynum_device_ordered_axpy_f64_v1(&d, &m, &call));
    }
    d = good;
    d.width = 33;
    try t.expectEqual(unsupported, zynum_device_ordered_axpy_f64_v1(&d, &m, &call));
    d = good;
    try t.expectEqual(invalid, zynum_device_ordered_axpy_f64_v1(null, &m, &call));
    try t.expectEqual(invalid, zynum_device_ordered_axpy_f64_v1(&d, &m, @ptrCast(&m)));
    try t.expectEqual(invalid, zynum_device_ordered_axpy_f64_v1(@ptrCast(&m), &m, &call));
    try t.expectEqual(invalid, zynum_device_ordered_axpy_f64_v1(@ptrCast(&call), &m, &call));
    try t.expectEqualDeep(before_m, m);
    try t.expectEqualDeep(before_call, call);
    // Inactive coefficient words belong to no kernel argument.
    d.count = 2;
    d.even[2] = std.math.inf(f64);
    d.odd[2] = std.math.nan(f64);
    try t.expectEqual(c.ZYNUM_DEVICE_PANEL_OK, zynum_device_ordered_axpy_f64_v1(&d, &m, &call));
}
