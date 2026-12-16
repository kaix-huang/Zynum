// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! BLAS packet dispatch. CPU capability selection is shared with other domains.
const cpu = @import("../../cpu/dispatch.zig");
const builtin = @import("builtin");
const protocol = @import("protocol.zig");
const catalog = @import("../shared/matrix_matrix/catalog.zig");

pub const Tier = cpu.Tier;
pub const select = cpu.select;
pub const selectedTier = cpu.selectedTier;

const Entry = *const fn (u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_baseline(u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_aarch64_sve2(u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_aarch64_sme(u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_aarch64_sme2(u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_aarch64_sme2p1(u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_x86_avx(u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_x86_avx2_fma(u32, u32, *anyopaque) callconv(.c) void;
extern fn zynum_internal_kernel_x86_avx512(u32, u32, *anyopaque) callconv(.c) void;

fn entry(tier: Tier) Entry {
    if (comptime builtin.target.cpu.arch == .aarch64) return switch (tier) {
        .aarch64_sve2 => &zynum_internal_kernel_aarch64_sve2,
        .aarch64_sme => &zynum_internal_kernel_aarch64_sme,
        .aarch64_sme2 => &zynum_internal_kernel_aarch64_sme2,
        .aarch64_sme2p1 => &zynum_internal_kernel_aarch64_sme2p1,
        else => &zynum_internal_kernel_baseline,
    };
    if (comptime builtin.target.cpu.arch == .x86_64) return switch (tier) {
        .x86_avx => &zynum_internal_kernel_x86_avx,
        .x86_avx2_fma => &zynum_internal_kernel_x86_avx2_fma,
        .x86_avx512 => &zynum_internal_kernel_x86_avx512,
        else => &zynum_internal_kernel_baseline,
    };
    return &zynum_internal_kernel_baseline;
}

fn callTier(tier: Tier, comptime operation: protocol.Operation, comptime T: type, args: anytype) protocol.Result(operation, T) {
    var packet: protocol.Packet(operation, T) = .{ .args = args, .result = undefined };
    entry(tier)(@backingInt(operation), @backingInt(protocol.scalarId(T)), &packet);
    return packet.result;
}

pub fn call(comptime operation: protocol.Operation, comptime T: type, args: anytype) protocol.Result(operation, T) {
    return callTier(selectedTier(), operation, T, args);
}

/// Try a void packet only when the existing CPU and OS resolver admits native
/// x86 FMA. A false return means the packet and its buffers were untouched.
pub fn callX86Fma(comptime operation: protocol.Operation, comptime T: type, args: anytype) bool {
    if (comptime builtin.target.cpu.arch != .x86_64) return false;
    const tier = selectedTier();
    if (tier != .x86_avx2_fma and tier != .x86_avx512) return false;
    if (comptime protocol.Result(operation, T) != void) @compileError("expected a void x86 FMA operation");
    callTier(tier, operation, T, args);
    return true;
}

pub fn activeCapability() catalog.IsaCapability {
    return switch (selectedTier()) {
        .aarch64_sme, .aarch64_sme2, .aarch64_sme2p1 => .aarch64_sme,
        .aarch64_sve2 => .aarch64_sve2,
        .x86_avx => .x86_64_avx,
        .x86_avx2_fma => .x86_64_avx2_fma,
        .x86_avx512 => .x86_64_avx512f_fma,
        .baseline => switch (builtin.target.cpu.arch) {
            .aarch64 => .aarch64_asimd_fma,
            .x86_64 => .x86_64_sse2,
            else => .generic,
        },
    };
}
