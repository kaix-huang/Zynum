// Copyright (C) 2026 Scientific Platform contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Ownerless interval-scaled FP64 series and raw moments recurrence.
//! Extracted from integrations/heteris/src/spectral.zig at Zynum
//! 98b3a671ceea1c5c9c5d282d16c0dd98bb2e73b0. Its series was adapted from
//! c5cb123e55eaae683de09b0c8030837f5600f140 src/numerics/chebyshev.zig;
//! the moments reduction is Scientific Platform bridge code.
//!
//! The facade validates live, disjoint storage and input finiteness and owns
//! admission, mapping and callback metadata. A trusted panel provides cell(i,j)
//! and panel(start,columns); a synchronous callback provides apply(source,next).
//! Arithmetic is the original recurrence_arithmetic type from the configured
//! Core. No allocation, ownership, Context, provider or C view types live here.
const std = @import("std");

// Private Zig interface: deliberately no cross-language layout promise.
pub const Phase = enum { initialize, apply, recurrence, moment, commit, complete };
pub const Progress = struct {
    phase: Phase = .initialize,
    order_valid: bool = false,
    order: u64 = 0,
    callback_returned: bool = false,
    callback_status: i32 = 0,
    callback_order: u64 = 0,
    callbacks_returned: u64 = 0,

    fn at(self: *Progress, phase: Phase, order: u64) void {
        self.phase = phase;
        self.order_valid = true;
        self.order = order;
    }
    fn returned(self: *Progress, order: u64, status: i32) void {
        self.callback_returned = true;
        self.callback_status = status;
        self.callback_order = order;
        self.callbacks_returned += 1;
    }
};
pub const Result = union(enum) { ok, callback_failure: i32, numerical_failure };

/// A binary64 midpoint permits an exact binary128 product with each input.
fn normalBinary64Center(center: f128) ?f64 {
    const value: f64 = @floatCast(center);
    const bits: u64 = @bitCast(value);
    const exponent: u11 = @truncate(bits >> 52);
    if (exponent == 0 or exponent == 0x7ff or @as(f128, value) != center) return null;
    return value;
}

fn isZeroCenter(center: f128) bool {
    // Ignore the sign bit: either signed zero gives the same shortcut.
    return @as(u128, @bitCast(center)) & std.math.maxInt(u127) == 0;
}

inline fn shiftedCell(comptime A: type, product: f64, current: f64, previous: f64, scale: f128, center: f128, zero_center: bool, normal_center: ?f64, negative_center: ?CoefficientFactor, permit: bool) !f64 {
    // Multiplying a normal state by signed zero and subtracting the result
    // from a normal product are exact in every rounding mode.
    const difference = if (zero_center and isNormalF64(product) and isNormalF64(current))
        @as(f128, product)
    else
        exactDifference(product, current, negative_center) orelse fallback: {
            const center_product = if (normal_center) |value|
                A.multiplyF64Wide(value, current)
            else
                center * @as(f128, current);
            break :fallback @as(f128, product) - center_product;
        };
    // The seeded predecessor is +0; later steps subtract the widened sample.
    const scaled = (if (permit) narrowFactorProduct(scale, difference) else null) orelse scale * difference;
    const updated = (if (permit) subtractNearby(scaled, previous) else null) orelse scaled - @as(f128, previous);
    return A.produced(f64, @floatCast(updated));
}

// The admitted operations match the binary128 compiler runtime on this target.
fn permitsWideShift() bool {
    const builtin = @import("builtin");
    if (comptime builtin.target.cpu.arch != .x86_64 or builtin.target.os.tag != .linux or
        builtin.target.abi != .gnu or builtin.zig_backend != .stage2_llvm)
        return false;
    if (nativeSubtractionAllowed() == null) return false;
    var control: u16 = undefined;
    asm volatile ("fnstcw %[control]"
        : [control] "=m" (control),
    );
    return control & 0x0c3f == 0x003f;
}

// Multiplication by a 64-bit normalized significand. Only the two
// nonzero integer limbs participate. The rounded exponent is normal.
inline fn narrowFactorProduct(scale: f128, value: f128) ?f128 {
    const scale_bits: u128 = @bitCast(scale);
    const value_bits: u128 = @bitCast(value);
    const implicit: u128 = @as(u128, 1) << 112;
    if (value_bits & ((@as(u128, 1) << 49) - 1) != 0) return null;
    const a_exp: u15 = @truncate(scale_bits >> 112);
    const b_exp: u15 = @truncate(value_bits >> 112);
    if (a_exp == 0 or a_exp == 0x7fff or b_exp == 0 or b_exp == 0x7fff) return null;
    const exponent = @as(i32, a_exp) + b_exp - 16383;
    if (exponent <= 0 or exponent >= 0x7ffd) return null;

    const a = (scale_bits & (implicit - 1)) | implicit;
    const b: u64 = @truncate(((value_bits & (implicit - 1)) | implicit) >> 49);
    const lo = @as(u128, @as(u64, @truncate(a))) * b;
    const hi = @as(u128, @as(u64, @truncate(a >> 64))) * b + (lo >> 64);
    const large = hi >= implicit;
    const last: u64 = @truncate(lo);
    const significand = if (large) hi else (hi << 1) | (last >> 63);
    const remainder = if (large) last else last << 1;
    const increment = remainder > @as(u64, 1) << 63 or
        (remainder == @as(u64, 1) << 63 and significand & 1 != 0);
    const sign = (scale_bits ^ value_bits) & (@as(u128, 1) << 127);
    const biased: u128 = @intCast(exponent + @intFromBool(large));
    const encoding = (biased << 112) + significand - implicit + @intFromBool(increment);
    return @bitCast(sign | encoding);
}

// Subtract a normal binary64 value from a nearby normal binary128 value.
// The aligned exact sum fits in a signed 128-bit integer before rounding.
inline fn subtractNearby(value: f128, previous: f64) ?f128 {
    const value_bits: u128 = @bitCast(value);
    const previous_bits: u64 = @bitCast(previous);
    const a_exp: u15 = @truncate(value_bits >> 112);
    const raw_b_exp: u11 = @truncate(previous_bits >> 52);
    if (raw_b_exp == 0 or raw_b_exp == 0x7ff) return null;
    const b_exp = @as(i32, raw_b_exp) + (16383 - 1023);
    const delta = @as(i32, a_exp) - b_exp;
    if (delta < -12 or delta > 12) return null;

    const implicit: u128 = @as(u128, 1) << 112;
    const a = (value_bits & (implicit - 1)) | implicit;
    const b = (@as(u128, previous_bits & ((@as(u64, 1) << 52) - 1)) << 60) | implicit;
    const a_aligned: i128 = @intCast(a << @as(u7, @intCast(@max(delta, 0))));
    const b_aligned: i128 = @intCast(b << @as(u7, @intCast(@max(-delta, 0))));
    const a_signed = if (value_bits >> 127 == 0) a_aligned else -a_aligned;
    const b_signed = if (previous_bits >> 63 == 0) b_aligned else -b_aligned;
    const difference = a_signed - b_signed;
    if (difference == 0) return null;

    const magnitude = @abs(difference);
    const extra = @as(i32, 127) - @clz(magnitude) - 112;
    var significand: u128 = undefined;
    if (extra > 0) {
        const shift: u7 = @intCast(extra);
        const retained = magnitude >> shift;
        const remainder = magnitude & ((@as(u128, 1) << shift) - 1);
        const halfway = @as(u128, 1) << (shift - 1);
        significand = retained + @intFromBool(remainder > halfway or (remainder == halfway and retained & 1 != 0));
    } else {
        significand = magnitude << @as(u7, @intCast(-extra));
    }

    const exponent: u128 = @intCast(@min(a_exp, b_exp) + extra);
    const sign = @as(u128, @intFromBool(difference < 0)) << 127;
    return @bitCast(sign | ((exponent << 112) + significand - implicit));
}

inline fn exactDifference(product: f64, current: f64, negative_center: ?CoefficientFactor) ?f128 {
    // The normal binary64 midpoint and a normal binary64 state have an exact
    // binary128 product. The same alignment proof applies to their difference.
    const factor = negative_center orelse return null;
    return exactProductSum(product, factor, current);
}

const exponent_mask: u64 = 0x7ff0_0000_0000_0000;
const magnitude_mask: u64 = 0x7fff_ffff_ffff_ffff;

inline fn isNormalF64(value: f64) bool {
    const exponent = @as(u64, @bitCast(value)) & exponent_mask;
    return exponent != 0 and exponent != exponent_mask;
}

fn symmetricShift(lower: f64, upper: f64) ?i32 {
    const bits: u64 = @bitCast(upper);
    const exponent: i32 = @intCast((bits & exponent_mask) >> 52);
    if (exponent == 0 or exponent == 0x7ff or bits != bits & exponent_mask) return null;
    if (@as(u64, @bitCast(lower)) != bits | (~magnitude_mask)) return null;
    return 1023 - exponent;
}

const NativeShift = struct {
    amount: i32,
    initial: bool,
    allow_subtraction: bool,
};

fn nativeSubtractionAllowed() ?bool {
    return switch (@import("builtin").target.cpu.arch) {
        .x86_64 => controls: {
            var mxcsr: u32 = undefined;
            asm volatile ("stmxcsr %[control]"
                : [control] "=m" (mxcsr),
            );
            if (mxcsr & 0xffc0 != 0x1f80) break :controls null;
            break :controls mxcsr & 0x20 != 0;
        },
        .aarch64, .aarch64_be => controls: {
            const fpcr = asm volatile ("mrs %[control], fpcr"
                : [control] "=r" (-> u64),
            );
            if (fpcr != 0) break :controls null;
            const fpsr = asm volatile ("mrs %[status], fpsr"
                : [status] "=r" (-> u64),
            );
            break :controls fpsr & 0x10 != 0;
        },
        else => null,
    };
}

fn nativeShift(first_shift: ?i32, order: usize, has_cells: bool) ?NativeShift {
    const shift = first_shift orelse return null;
    // A synchronous operator may change the executing thread's environment.
    if (!has_cells) return null;
    const allow_subtraction = nativeSubtractionAllowed() orelse return null;
    const initial = order == 1;
    return .{
        .amount = shift + @as(i32, @intFromBool(!initial)),
        .initial = initial,
        .allow_subtraction = allow_subtraction,
    };
}

inline fn nativeState(shift: ?NativeShift, product: f64, current: f64, previous: f64) ?f64 {
    @setFloatMode(.strict);
    const native = shift orelse return null;
    const product_bits: u64 = @bitCast(product);
    const exponent: i32 = @intCast((product_bits & exponent_mask) >> 52);
    const shifted_exponent = exponent + native.amount;
    // Keep product zero and nonfinite current on the original signed-zero
    // and numerical-rejection path.
    if (exponent == 0 or exponent == 0x7ff or shifted_exponent <= 0 or shifted_exponent >= 0x7ff or
        !std.math.isFinite(current)) return null;
    const scaled: f64 = @bitCast((product_bits & ~exponent_mask) | (@as(u64, @intCast(shifted_exponent)) << 52));
    // The initial state has a seeded zero predecessor. Later predecessors
    // need an integer exponent check before any floating-point operation.
    if (native.initial) return scaled;
    // Inexact is the only flag the bounded subtraction can set. Leave the
    // status visible to subsequent callbacks as the widened path found it.
    if (!native.allow_subtraction) return null;

    // The lower bound keeps even a one-ulp difference normal. The upper
    // bound keeps the sum of both magnitudes representable.
    const previous_bits: u64 = @bitCast(previous);
    const previous_exponent = (previous_bits & exponent_mask) >> 52;
    if (shifted_exponent < 53 or shifted_exponent > 2045 or previous_exponent < 53 or previous_exponent > 2045) return null;
    // With exponent gap <= 59 the exact difference uses at most 113 bits,
    // so the widened subtraction is exact. At a larger gap the smaller
    // operand and wide roundoff together stay below the nearest f64
    // midpoint, including at a binade boundary.
    return scaled - previous;
}

const fraction_mask: u64 = 0x000f_ffff_ffff_ffff;

const CoefficientFactor = struct {
    significand: u64,
    lsb_exponent: i32,
    trailing_zeros: i32,
    negative: bool,

    fn init(value: f64) ?CoefficientFactor {
        const bits: u64 = @bitCast(value);
        const biased: u11 = @truncate(bits >> 52);
        if (biased == 0 or biased == 0x7ff) return null;
        const significand = (bits & fraction_mask) | (@as(u64, 1) << 52);
        const trailing = @ctz(significand);
        return .{
            .significand = significand >> @intCast(trailing),
            .lsb_exponent = @as(i32, biased) - 1023 - 52 + trailing,
            .trailing_zeros = trailing,
            .negative = bits >> 63 != 0,
        };
    }
};

/// Construct the original binary128 sum when alignment proves it exact.
inline fn exactProductSum(addend: f64, coeff: CoefficientFactor, state: f64) ?f128 {
    const addend_bits: u64 = @bitCast(addend);
    const state_bits: u64 = @bitCast(state);
    const a_exp: u11 = @truncate(addend_bits >> 52);
    const s_exp: u11 = @truncate(state_bits >> 52);
    if (a_exp == 0 or a_exp == 0x7ff or s_exp == 0 or s_exp == 0x7ff) return null;

    const addend_lsb = @as(i32, a_exp) - 1023 - 52;
    const product_lsb = coeff.lsb_exponent + @as(i32, s_exp) - 1023 - 52;
    const offset = addend_lsb - product_lsb;
    // Limit either aligned significand to 112 bits. Their sum then fits in
    // binary128's 113-bit precision, including a carry.
    if (offset > 59 or offset < -6 - coeff.trailing_zeros) return null;

    const hidden: u64 = 1 << 52;
    const addend_significand = (addend_bits & fraction_mask) | hidden;
    const state_significand = (state_bits & fraction_mask) | hidden;
    const shared_lsb = @min(addend_lsb, product_lsb);
    const a: i128 = @intCast(@as(u128, addend_significand) << @intCast(addend_lsb - shared_lsb));
    const p: i128 = @intCast((@as(u128, coeff.significand) * state_significand) << @intCast(product_lsb - shared_lsb));
    const subtract_product = (state_bits >> 63 != 0) != coeff.negative;
    const sum = (if (addend_bits >> 63 != 0) -a else a) + (if (subtract_product) -p else p);
    // Let the original arithmetic choose the sign of exact cancellation.
    if (sum == 0) return null;

    const magnitude = @abs(sum);
    const width = @as(i32, 128) - @clz(magnitude);
    const exponent: u128 = @intCast(shared_lsb + width - 1 + 16383);
    const fraction: u112 = @truncate(magnitude << @intCast(113 - width));
    const sign = @as(u128, @intFromBool(sum < 0)) << 127;
    return @bitCast(sign | (exponent << 112) | fraction);
}

inline fn accumulateSeries(comptime A: type, addend: f64, coefficient: f64, factor: ?CoefficientFactor, state: f64) !f64 {
    if (factor) |coeff| {
        if (exactProductSum(addend, coeff, state)) |wide|
            return A.produced(f64, @floatCast(wide));
    }
    return A.linear(f64, 1, addend, coefficient, state);
}

/// Trusted dimensions, count>=1, interval and panels have already been checked.
/// Preserves the legacy W=0 schedule: count-1 synchronous callbacks still run.
pub fn series(comptime A: type, callback: anytype, x: anytype, coeff: anytype, y: anytype, work: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    progress.* = .{};
    progress.at(.initialize, 0);
    // Widen before adding/subtracting: even extreme finite intervals are valid.
    const center = (@as(f128, lower) + upper) / 2;
    const half = (@as(f128, upper) - lower) / 2;
    const zero_center = isZeroCenter(center);
    const normal_center = if (zero_center) null else normalBinary64Center(center);
    const negative_center = if (normal_center) |value| CoefficientFactor.init(-value) else null;
    const active = rows != 0 and columns != 0;
    const initial_scale = if (active and count > 1) @as(f128, 1) / half else 0;
    const recurrence_scale = if (active and count > 2) @as(f128, 2) / half else 0;
    const first_shift = symmetricShift(lower, upper);
    var previous = work.panel(0, columns);
    var current = work.panel(columns, columns);
    var next = work.panel(2 * columns, columns);
    const sum = work.panel(3 * columns, columns);
    const initial_coefficient = if (active) coeff.cell(0, 0).* else 0;
    const normal_initial_coefficient = isNormalF64(initial_coefficient);
    for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
        const value = x.cell(i, j).*;
        previous.cell(i, j).* = value;
        // Two normal f64 operands give an exact, nonzero f128 product.
        const initial_sum = if (normal_initial_coefficient and isNormalF64(value))
            A.produced(f64, @floatCast(A.multiplyF64Wide(initial_coefficient, value)))
        else
            A.linear(f64, initial_coefficient, value, 0, 0);
        sum.cell(i, j).* = initial_sum catch return .numerical_failure;
    };
    for (1..@intCast(count)) |order| {
        const source = if (order == 1) previous else current;
        progress.at(.apply, order);
        const status = callback.apply(source, next);
        progress.returned(order, status);
        if (status != 0) return .{ .callback_failure = status };
        progress.at(.recurrence, order);
        const scale = if (order == 1) initial_scale else recurrence_scale;
        const shift = nativeShift(first_shift, order, active);
        const permit_wide_shift = active and shift == null and permitsWideShift();
        const coefficient = if (active) coeff.cell(order, 0).* else 0;
        const zero_coefficient = @as(u64, @bitCast(coefficient)) & magnitude_mask == 0;
        const factor = CoefficientFactor.init(coefficient);
        for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
            const product = next.cell(i, j).*;
            if (!std.math.isFinite(product)) return .numerical_failure;
            const current_value = source.cell(i, j).*;
            const previous_value = if (order == 1) 0 else previous.cell(i, j).*;
            const state = nativeState(shift, product, current_value, previous_value) orelse
                (shiftedCell(A, product, current_value, previous_value, scale, center, zero_center, normal_center, negative_center, permit_wide_shift) catch return .numerical_failure);
            next.cell(i, j).* = state;
            const accum = sum.cell(i, j);
            const addend = accum.*;
            // Adding a signed zero to a normal accumulator is exact.
            if (zero_coefficient and isNormalF64(addend) and isNormalF64(state)) continue;
            accum.* = accumulateSeries(A, addend, coefficient, factor, state) catch return .numerical_failure;
        };
        if (order > 1) std.mem.swap(@TypeOf(work), &previous, &current);
        std.mem.swap(@TypeOf(work), &current, &next);
    }
    progress.phase = .commit;
    for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
        y.cell(i, j).* = sum.cell(i, j).*;
    };
    progress.phase = .complete;
    return .ok;
}

/// Trusted dimensions, count>=1, interval and panels have already been checked.
/// W=0 skips callbacks; N=0,W>0 retains callbacks and writes zero raw moments.
pub fn rawMoments(comptime A: type, callback: anytype, x: anytype, moments: anytype, work: anytype, stage: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    progress.* = .{};
    if (columns == 0) {
        progress.phase = .complete;
        return .ok;
    }
    progress.at(.initialize, 0);
    const center = (@as(f128, lower) + upper) / 2;
    const half = (@as(f128, upper) - lower) / 2;
    const zero_center = isZeroCenter(center);
    const normal_center = if (zero_center) null else normalBinary64Center(center);
    const negative_center = if (normal_center) |value| CoefficientFactor.init(-value) else null;
    const active = rows != 0 and columns != 0;
    const initial_scale = if (active and count > 1) @as(f128, 1) / half else 0;
    const recurrence_scale = if (active and count > 2) @as(f128, 2) / half else 0;
    const first_shift = symmetricShift(lower, upper);
    var previous = work.panel(0, columns);
    var current = work.panel(columns, columns);
    var next = work.panel(2 * columns, columns);
    if (rows != 0) for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
        previous.cell(i, j).* = x.cell(i, j).*;
    };
    progress.at(.moment, 0);
    if (!momentOrder(A, x, x, stage, rows, columns, 0)) return .numerical_failure;
    for (1..@intCast(count)) |order| {
        const source = if (order == 1) previous else current;
        progress.at(.apply, order);
        const status = callback.apply(source, next);
        progress.returned(order, status);
        if (status != 0) return .{ .callback_failure = status };
        progress.at(.recurrence, order);
        const scale = if (order == 1) initial_scale else recurrence_scale;
        const shift = nativeShift(first_shift, order, active);
        const permit_wide_shift = active and shift == null and permitsWideShift();
        if (rows != 0) for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
            const product = next.cell(i, j).*;
            if (!std.math.isFinite(product)) return .numerical_failure;
            const current_value = source.cell(i, j).*;
            const previous_value = if (order == 1) 0 else previous.cell(i, j).*;
            next.cell(i, j).* = nativeState(shift, product, current_value, previous_value) orelse
                (shiftedCell(A, product, current_value, previous_value, scale, center, zero_center, normal_center, negative_center, permit_wide_shift) catch return .numerical_failure);
        };
        progress.at(.moment, order);
        if (!momentOrder(A, x, next, stage, rows, columns, order)) return .numerical_failure;
        if (order > 1) std.mem.swap(@TypeOf(work), &previous, &current);
        std.mem.swap(@TypeOf(work), &current, &next);
    }
    progress.phase = .commit;
    for (0..@intCast(columns)) |j| for (0..@intCast(count)) |k| {
        moments.cell(k, j).* = stage.cell(k, j).*;
    };
    progress.phase = .complete;
    return .ok;
}

fn momentOrder(comptime A: type, x: anytype, state: anytype, stage: anytype, rows: u64, columns: u64, order: u64) bool {
    for (0..@intCast(columns)) |j| {
        // Keep products and the entire sum wide, including cancellation.
        var sum: f128 = 0;
        for (0..@intCast(rows)) |i| sum += A.multiplyF64Wide(x.cell(i, j).*, state.cell(i, j).*);
        stage.cell(order, j).* = A.produced(f64, @floatCast(sum)) catch return false;
    }
    return true;
}
