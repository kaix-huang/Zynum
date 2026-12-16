// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Conditions under which an SME panel is equivalent to ordered binary64
//! FMA on a worker with default FPCR. ZA need not set cumulative exception
//! flags. Either prove that only inexact can occur and will be sticky, or
//! bound every partial sum on a common fixed-point grid before accepting it.
const std = @import("std");

pub const inexact: u64 = 1 << 4;

pub fn writeFpsr(flags: u64) void {
    asm volatile ("msr fpsr, %[flags]"
        :
        : [flags] "r" (flags),
        : .{ .memory = true });
}

fn inRange(x: f64) bool {
    const bits: u64 = @bitCast(x);
    const doubled = bits << 1;
    return doubled == 0 or doubled -% 0x6000_0000_0000_0000 < 0x4000_0000_0000_0000;
}

pub const Proof = enum { invalid, inexact_set, need_grid };

pub fn readFpsr() u64 {
    return asm volatile ("mrs %[value], fpsr"
        : [value] "=r" (-> u64),
        :
        : .{ .memory = true });
}

pub fn prefixProof(a: [*]const f64, lda: usize, b: [*]const f64, ldb: usize, depth: usize, incoming: u64) Proof {
    if (incoming & inexact != 0) return .inexact_set;
    @setFloatMode(.strict);
    const count = @min(depth, 8);
    for (0..count) |p| {
        if (!inRange(a[p * lda]) or !inRange(b[p * ldb])) return .invalid;
    }
    var sum: f64 = 0;
    for (0..count) |p| sum = @mulAdd(f64, a[p * lda], b[p * ldb], sum);
    // The register input keeps the entire prefix ahead of the status read
    // even when the result is unused by the rest of this function.
    const observed = asm volatile ("mrs %[out], fpsr"
        : [out] "=r" (-> u64),
        : [result] "w" (sum),
        : .{ .memory = true });
    writeFpsr(incoming);
    return if (observed & inexact != 0) .inexact_set else .need_grid;
}

// Encodings are shifted left once to discard the sign. If t is the number
// of common low zero bits (including that shift), every nonzero value is an
// integer times 2^(lo - 1023 - 53 + t). The implied leading one limits t to 53.
pub const Grid = extern struct {
    low: u64 = ~@as(u64, 0),
    high: u64 = 0,
    bits: u64 = 0,

    // Read four entries at a time. A final overlapping load remains inside
    // the strip and cannot change any of the three idempotent reductions.
    pub fn observe(self: *Grid, values: [*]const f64, count: usize) void {
        std.debug.assert(count >= 4);
        const Words = @Vector(4, u64);
        const Exponents = @Vector(4, u32);
        var min_exp: Exponents = @splat(@intCast(self.low >> 53));
        var max_exp: Exponents = @splat(@intCast(self.high >> 53));
        var combined: Words = @splat(self.bits);
        const last = count - 4;
        var i: usize = 0;
        while (true) {
            const words = @as(*align(8) const Words, @ptrCast(values + i)).*;
            const magnitude = words << @splat(1);
            const exponent: Exponents = @truncate(magnitude >> @splat(53));
            min_exp = @min(min_exp, @select(u32, magnitude == @as(Words, @splat(0)), @as(Exponents, @splat(2047)), exponent));
            max_exp = @max(max_exp, exponent);
            combined |= magnitude;
            if (i == last) break;
            i = @min(i + 4, last);
        }
        self.low = @as(u64, @reduce(.Min, min_exp)) << 53;
        self.high = @as(u64, @reduce(.Max, max_exp)) << 53;
        self.bits = @reduce(.Or, combined);
    }

    fn widthBits(self: Grid) ?u64 {
        if (self.bits == 0) return 0;
        const lo = self.low >> 53;
        const hi = self.high >> 53;
        if (lo < 768 or hi >= 1280) return null;
        return hi - lo + 54 - @min(53, @ctz(self.bits));
    }
};

pub fn provesExact(grids: *const [2]Grid, count: usize) bool {
    // Validate both ranges even if one input is identically zero.
    const a = grids[0].widthBits() orelse return false;
    const b = grids[1].widthBits() orelse return false;
    return a == 0 or b == 0 or a + b + std.math.log2_int_ceil(usize, count) <= 53;
}

const magnitude_mask: u64 = 0x7fff_ffff_ffff_ffff;
const magnitude_low: u64 = (1023 - 112) << 52;
const magnitude_high: u64 = (1023 + 113) << 52;

pub fn normalRange(values: [*]const f64, count: usize) bool {
    const Bits = @Vector(8, u64);
    const zero: Bits = @splat(0);
    const yes: @Vector(8, bool) = @splat(true);
    const low: Bits = @splat(magnitude_low);
    const interval: Bits = @splat(magnitude_high - magnitude_low);
    const mask: Bits = @splat(magnitude_mask);
    var i: usize = 0;
    while (i + 8 <= count) : (i += 8) {
        const words = @as(*align(@alignOf(f64)) const Bits, @ptrCast(values + i)).*;
        const magnitude = words & mask;
        if (!@reduce(.And, @select(bool, magnitude == zero, yes, magnitude -% low < interval))) return false;
    }
    for (values[i..count]) |value| {
        const magnitude = @as(u64, @bitCast(value)) & magnitude_mask;
        if (magnitude != 0 and magnitude -% magnitude_low >= magnitude_high - magnitude_low) return false;
    }
    return true;
}

// The high halfword contains the complete binary64 exponent. This checks
// a compact block of normal values without loading them as FP operands.
// A failed fast check, including either zero, requires a full-width check.
noinline fn f64RangeHighWords(data: [*]const f64, len: usize, low: u16, span: u16) bool {
    std.debug.assert(len % 8 == 0);
    const count = len / 8;
    var ptr = data;
    var blocks = count;
    if (blocks != 0) {
        const bad = asm volatile (
            \\mov x9, %[low]
            \\dup v6.8h, w9
            \\mov x9, %[span]
            \\dup v7.8h, w9
            \\movi v5.8h, #0
            \\1:
            \\ld4 {v0.8h, v1.8h, v2.8h, v3.8h}, [%[ptr]], #64
            \\shl v3.8h, v3.8h, #1
            \\sub v3.8h, v3.8h, v6.8h
            \\umax v5.8h, v5.8h, v3.8h
            \\subs %[blocks], %[blocks], #1
            \\b.ne 1b
            \\cmhs v5.8h, v5.8h, v7.8h
            \\umaxv h5, v5.8h
            \\umov w9, v5.h[0]
            \\mov %[bad], x9
            : [ptr] "+r" (ptr),
              [blocks] "+r" (blocks),
              [bad] "=r" (-> u64),
            : [low] "r" (@as(u64, low)),
              [span] "r" (@as(u64, span)),
            : .{ .x9 = true, .v0 = true, .v1 = true, .v2 = true, .v3 = true, .v5 = true, .v6 = true, .v7 = true, .memory = true, .nzcv = true });
        if (bad != 0) return false;
    }
    return true;
}

pub fn contiguousRange(b: [*]const f64, len: usize) bool {
    const full = len / 8 * 8;
    const low = magnitude_low >> 47;
    const span = (magnitude_high - magnitude_low) >> 47;
    if (!f64RangeHighWords(b, full, low, span)) return normalRange(b, len);
    return normalRange(b + full, len - full);
}
