// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const environment = @import("../blas/fp_environment.zig");
pub const Status = environment.Status;
pub const defaultControls = environment.defaultControls;
pub const requireGradualUnderflow = environment.requireGradualUnderflow;

/// The software binary128 shortcuts rely on nearest-even arithmetic,
/// masked traps, and gradual underflow. Read both x86 control words.
pub inline fn defaultWideControls() bool {
    const builtin = @import("builtin");
    if (builtin.zig_backend != .stage2_llvm) return false;
    if (builtin.target.cpu.arch == .aarch64 and builtin.target.os.tag == .macos)
        return defaultControls();
    if (builtin.target.cpu.arch != .x86_64 or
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

const scalar = @import("../blas/scalar.zig");
pub const allFinite = scalar.allFinite;
pub const finiteVector = scalar.finiteVector;
