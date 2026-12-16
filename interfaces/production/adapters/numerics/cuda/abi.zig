// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Encoding and checked host spans shared by the device planners.
const std = @import("std");
const math = std.math;
const c = @import("zynum-device-c");
const Manifest = c.heteris_kernel_manifest_v1;
const Invocation = c.heteris_kernel_invocation_v1;
const Arg = c.heteris_kernel_arg_v1;
const no_binding = c.HETERIS_KERNEL_NO_BINDING;

pub const Range = struct {
    lo: usize,
    hi: usize,

    pub fn init(address: usize, comptime T: type, count: usize) ?Range {
        if (count == 0) return .{ .lo = 0, .hi = 0 };
        if (address == 0 or address % @alignOf(T) != 0) return null;
        const len = math.mul(usize, count, @sizeOf(T)) catch return null;
        const end = math.add(usize, address, len) catch return null;
        return .{ .lo = address, .hi = end };
    }

    pub fn overlaps(a: Range, b: Range) bool {
        return a.lo < b.hi and b.lo < a.hi;
    }
};

pub fn param(kind: u32, alignment: u32) c.heteris_kernel_param_v1 {
    return .{ .kind = kind, .alignment = alignment };
}
pub fn value(raw: u64) Arg {
    return .{ .binding = no_binding, .reserved = 0, .value = raw, .bytes = 0 };
}
pub fn buffer(binding: u32, offset: u64, len: u64) Arg {
    return .{ .binding = binding, .reserved = 0, .value = offset, .bytes = len };
}

pub fn initManifest(descriptor: *Manifest, comptime name: []const u8, threads: u32, policy: u32, count: u32) void {
    @memset(std.mem.asBytes(descriptor), 0);
    descriptor.abi_version = c.HETERIS_KERNEL_ABI_VERSION;
    descriptor.struct_size = @sizeOf(Manifest);
    descriptor.param_count = count;
    descriptor.policy = policy;
    descriptor.min_sm = 80;
    descriptor.block = .{ threads, 1, 1 };
    @memcpy(descriptor.symbol[0..name.len], name);
}

pub fn initInvocation(invocation: *Invocation, grid: [3]u32) void {
    @memset(std.mem.asBytes(invocation), 0);
    invocation.abi_version = c.HETERIS_KERNEL_ABI_VERSION;
    invocation.struct_size = @sizeOf(Invocation);
    invocation.grid = grid;
}
