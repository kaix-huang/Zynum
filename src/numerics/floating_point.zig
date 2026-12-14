// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// A flushed residual could make a solver report false convergence.
// Never change thread-local controls. Callbacks must preserve the environment.
pub fn requireGradualUnderflow() error{UnsupportedFloatingPointMode}!void {
    switch (@import("builtin").target.cpu.arch) {
        .x86_64 => {
            var control: u32 = undefined;
            asm volatile ("stmxcsr %[value]"
                : [value] "=m" (control),
                :
                : .{ .memory = true });
            if (control & 0x8040 != 0) return error.UnsupportedFloatingPointMode;
        },
        .aarch64, .aarch64_be => {
            const control = asm volatile ("mrs %[value], fpcr"
                : [value] "=r" (-> u64),
                :
                : .{ .memory = true });
            if (control & (1 << 24 | 1) != 0) return error.UnsupportedFloatingPointMode;
        },
        else => {},
    }
}

/// Strictly rounded lanes can run concurrently only with default controls.
pub fn defaultControls() bool {
    // A vector lane accumulates one complete row. Only interleave on
    // verified default controls so row-completion order remains scalar
    // when a caller can observe an unmasked floating-point exception.
    switch (@import("builtin").target.cpu.arch) {
        .x86_64 => {
            var control: u32 = undefined;
            asm volatile ("stmxcsr %[value]"
                : [value] "=m" (control),
                :
                : .{ .memory = true });
            return control & 0xffc0 == 0x1f80;
        },
        .aarch64, .aarch64_be => {
            const control = asm volatile ("mrs %[value], fpcr"
                : [value] "=r" (-> u64),
                :
                : .{ .memory = true });
            return control == 0;
        },
        else => return false,
    }
}

/// The software binary128 shortcuts rely on nearest-even arithmetic,
/// masked traps, and gradual underflow. Read both x86 control words.
pub inline fn defaultWideControls() bool {
    const builtin = @import("builtin");
    if (builtin.target.cpu.arch != .x86_64 or builtin.zig_backend != .stage2_llvm or
        (builtin.target.os.tag != .linux and
            !(builtin.target.os.tag == .windows and builtin.target.abi == .gnu))) return false;

    if (!defaultControls()) return false;
    var x87: u16 = undefined;
    asm volatile ("fnstcw %[control]"
        : [control] "=m" (x87),
        :
        : .{ .memory = true });
    return x87 & 0x0c3f == 0x003f;
}
