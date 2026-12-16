// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Baseline CPU and OS admission shared by every numerical domain.
//! Environment ceilings may remove capabilities, never grant them.
const std = @import("std");
const builtin = @import("builtin");
const hardware = @import("features.zig");

pub const Tier = enum(u8) { baseline, aarch64_sve2, aarch64_sme, aarch64_sme2, aarch64_sme2p1, x86_avx, x86_avx2_fma, x86_avx512 };

var cached_tier = std.atomic.Value(u8).init(255);

pub fn select(cap: hardware.Capabilities, ceiling: Tier) Tier {
    if (ceiling == .baseline) return .baseline;
    if (comptime builtin.target.cpu.arch == .aarch64) {
        if (@backingInt(ceiling) > 4) return .baseline;
        if (@backingInt(ceiling) >= @backingInt(Tier.aarch64_sme2p1) and cap.supportsSme2p1() and cap.sme_f64f64) return .aarch64_sme2p1;
        if (@backingInt(ceiling) >= @backingInt(Tier.aarch64_sme2) and cap.supportsSme2() and cap.sme_f64f64) return .aarch64_sme2;
        if (@backingInt(ceiling) >= @backingInt(Tier.aarch64_sme) and cap.supportsSme()) return .aarch64_sme;
        if (cap.supportsSve2()) return .aarch64_sve2;
    } else if (comptime builtin.target.cpu.arch == .x86_64) {
        if (@backingInt(ceiling) < 5) return .baseline;
        if (@backingInt(ceiling) >= @backingInt(Tier.x86_avx512) and cap.supportsAvx512()) return .x86_avx512;
        if (@backingInt(ceiling) >= @backingInt(Tier.x86_avx2_fma) and cap.supportsAvx2Fma()) return .x86_avx2_fma;
        if (cap.avx and cap.sse and cap.sse2 and cap.sse3 and cap.ssse3 and cap.sse4_1 and cap.sse4_2) return .x86_avx;
    }
    return .baseline;
}

fn ceilingFromEnvironment() Tier {
    const maximum: Tier = switch (builtin.target.cpu.arch) {
        .aarch64 => .aarch64_sme2p1,
        .x86_64 => .x86_avx512,
        else => .baseline,
    };
    const raw = std.c.getenv("ZYNUM_MAX_ISA") orelse return maximum;
    const name = std.mem.span(raw);
    const value = std.meta.stringToEnum(Tier, name) orelse return .baseline;
    // An override only removes capabilities, never grants them. Wrong-arch
    // names and unknown values conservatively select the baseline object.
    if (value == .baseline) return .baseline;
    if (builtin.target.cpu.arch == .aarch64 and @backingInt(value) <= 4) return value;
    if (builtin.target.cpu.arch == .x86_64 and @backingInt(value) >= 5) return value;
    return .baseline;
}

pub fn selectedTier() Tier {
    const cached = cached_tier.load(.acquire);
    if (cached != 255) return @fromBackingInt(@intCast(cached));
    const detected = select(hardware.detected(), ceilingFromEnvironment());
    // Racing initial callers may compute identical immutable evidence. The
    // first publication wins; changes to the environment after init do not
    // switch live TLS workspaces between ISA objects.
    const previous = cached_tier.cmpxchgStrong(255, @backingInt(detected), .acq_rel, .acquire);
    return if (previous) |value| @fromBackingInt(@intCast(value)) else detected;
}
