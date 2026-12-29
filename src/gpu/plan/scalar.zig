// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host-side scalar checks for GPU operations and raw launch validation.

const std = @import("std");

pub fn real(comptime T: type) void {
    if (T != f32 and T != f64) @compileError("expected f32 or f64");
}

/// The host may flush tiny operands even when the device consumes the
/// original bits. A plain bitCast-and-mask is folded back into a float
/// comparison by LLVM, so keep the scalar load in the integer domain.
pub fn bitsOf(x: anytype) @Int(.unsigned, @bitSizeOf(@TypeOf(x))) {
    const U = @Int(.unsigned, @bitSizeOf(@TypeOf(x)));
    const word: U = @bitCast(x);
    const integer: *const volatile U = &word;
    return integer.*;
}

/// All positive finite binary64 encodings lie strictly between +0 and +inf.
/// Test the bits so the host's denormal mode does not change the device plan.
pub inline fn isPositiveFinite(x: f64) bool {
    const raw = bitsOf(x);
    return raw != 0 and raw < @as(u64, @bitCast(std.math.inf(f64)));
}

pub inline fn isZero(x: anytype) bool {
    const T = @TypeOf(x);
    comptime real(T);
    return bitsOf(x) << 1 == 0;
}

pub inline fn isOne(x: anytype) bool {
    const T = @TypeOf(x);
    comptime real(T);
    const U = if (T == f32) u32 else u64;
    return bitsOf(x) == @as(U, @bitCast(@as(T, 1)));
}
