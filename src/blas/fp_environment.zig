// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! CPU floating-point controls and exception state for independent BLAS
//! objects and numerical routines. No execution or dispatch dependencies.

const arch = @import("builtin").target.cpu.arch;

/// Preserve the caller's sticky exception flags across speculative arithmetic.
/// Use only under defaultControls(), on the same thread, with no callbacks
/// or intervening changes to the control word.
pub const Status = struct {
    bits: if (arch == .x86_64) u32 else u64,

    pub fn capture() Status {
        return switch (arch) {
            .x86_64 => blk: {
                var word: u32 = undefined;
                asm volatile ("stmxcsr %[word]"
                    : [word] "=m" (word),
                    :
                    : .{ .memory = true });
                break :blk .{ .bits = word };
            },
            .aarch64, .aarch64_be => .{ .bits = asm volatile ("mrs %[word], fpsr"
                : [word] "=r" (-> u64),
                :
                : .{ .memory = true }) },
            else => .{ .bits = 0 },
        };
    }

    /// On x86 capture reads both the controls and the sticky flags. On Arm
    /// FPCR is independent of the saved FPSR, so inspect it separately.
    pub fn allowsOrdered(self: Status) bool {
        if (arch == .x86_64) return self.bits & 0xffc0 == 0x1f80;
        return defaultControls();
    }

    pub fn restore(self: Status) void {
        switch (arch) {
            .x86_64 => {
                // The native assembler takes a memory operand directly.
                if (@import("builtin").zig_backend == .stage2_x86_64) {
                    asm volatile ("ldmxcsr %[word]"
                        :
                        : [word] "m" (self.bits),
                        : .{ .memory = true });
                } else {
                    asm volatile ("ldmxcsr (%[word])"
                        :
                        : [word] "r" (&self.bits),
                        : .{ .memory = true });
                }
            },
            .aarch64, .aarch64_be => asm volatile ("msr fpsr, %[word]"
                :
                : [word] "r" (self.bits),
                : .{ .memory = true }),
            else => {},
        }
    }
};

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
        .x86_64 => return Status.capture().allowsOrdered(),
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
