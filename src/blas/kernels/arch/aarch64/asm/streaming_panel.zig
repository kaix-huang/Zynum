// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Calling convention for leaf panels with private ZA on Darwin.

const std = @import("std");
const builtin = @import("builtin");
const features = @import("../features.zig");

pub const enabled = builtin.target.os.tag == .macos and features.has_sme_f64f64;

pub fn freeSmeState(svcr: u64, tpidr2: u64) bool {
    return (svcr | tpidr2) == 0;
}

/// Reject live ZA, streaming mode and an outstanding ABI lazy save.
/// The caller can then check the available binary64 lane count.
pub fn availableWidth() ?usize {
    if (comptime !enabled) return null;
    const mode = asm volatile ("mrs %[mode], svcr"
        : [mode] "=r" (-> u64),
    );
    const lazy_save = asm volatile ("mrs %[block], tpidr2_el0"
        : [block] "=r" (-> u64),
    );
    if (!freeSmeState(mode, lazy_save)) return null;
    return features.streamingVectorBytes() / @sizeOf(f64);
}

// The ordinary caller owns this save record. Only base AAPCS64 low D8-D15
// words and the complete FPSR need preservation. The panel ends streaming
// before any normal Zig code, ABI call, or test instrumentation can run.
pub const SaveWords = [9]u64;

fn preservedPanelAsm(comptime body: []const u8) []const u8 {
    @setEvalBranchQuota(300_000);
    const terminal = std.mem.indexOf(u8, body, "\nret") orelse @compileError("SME panel needs a terminal return");
    if (std.mem.trim(u8, body[terminal + 4 ..], "\n\t ").len != 0 or
        std.mem.indexOf(u8, body, "\nbl") != null or std.mem.indexOf(u8, body, "sp") != null)
        @compileError("SME panel must have a single final return and no calls or stack edits");
    for (17..31) |register| {
        if (std.mem.indexOf(u8, body, std.fmt.comptimePrint("x{d}", .{register})) != null or
            std.mem.indexOf(u8, body, std.fmt.comptimePrint("w{d}", .{register})) != null)
            @compileError("SME panel touches a register reserved by the private envelope");
    }
    // x7 receives the save-record pointer and is used by the panel body.
    // Internal branches stay in this leaf. x17 survives until restoration.
    return
    \\mov x17, x7
    \\stp d8, d9, [x17, #0]
    \\stp d10, d11, [x17, #16]
    \\stp d12, d13, [x17, #32]
    \\stp d14, d15, [x17, #48]
    \\mrs x9, fpsr
    \\str x9, [x17, #64]
    \\smstart sm
    \\smstart za
    \\
    ++ body[0..terminal] ++
        \\
        \\smstop za
        \\smstop sm
        \\ldr x9, [x17, #64]
        \\msr fpsr, x9
        \\ldp d8, d9, [x17, #0]
        \\ldp d10, d11, [x17, #16]
        \\ldp d12, d13, [x17, #32]
        \\ldp d14, d15, [x17, #48]
        \\ret
    ;
}

/// One leaf convention for binary64 panels. x0–x2 address A, B and C,
/// x3–x4 hold live extents, x5–x6 are panel-specific words and x7 is
/// the caller's save area. Keep the typed entry and naked implementation
/// together so all eight argument registers agree at every call site.
pub fn Leaf(comptime Fifth: type, comptime Sixth: type) type {
    return struct {
        pub const Fn = *const fn ([*]const f64, [*]const f64, [*]f64, usize, usize, Fifth, Sixth, *align(16) SaveWords) callconv(.c) void;

        pub fn bind(comptime body: []const u8) Fn {
            return @ptrCast(&struct {
                noinline fn entry(
                    _: [*]const f64,
                    _: [*]const f64,
                    _: [*]f64,
                    _: usize,
                    _: usize,
                    _: Fifth,
                    _: Sixth,
                    _: *align(16) SaveWords,
                ) callconv(.naked) void {
                    @setEvalBranchQuota(1_000_000);
                    asm volatile (preservedPanelAsm(body) ::: .{ .memory = true });
                }
            }.entry);
        }
    };
}
