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
const builtin = @import("builtin");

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
        (if (permit) A.widenF64(product) else @as(f128, product))
    else
        exactDifference(product, current, negative_center) orelse fallback: {
            const center_product = if (normal_center) |value|
                A.multiplyF64Wide(value, current)
            else if (permit)
                A.mulWideF64NearestEven(center, current)
            else
                center * @as(f128, current);
            break :fallback if (permit)
                A.addWideNearestEven(A.widenF64(product), -center_product)
            else
                @as(f128, product) - center_product;
        };
    // Preserve each binary128 rounding before narrowing the final result.
    if (permit) {
        const scaled = narrowFactorProduct(scale, difference) orelse A.mulWideNearestEven(scale, difference);
        const updated = subtractNearby(scaled, previous) orelse A.addWideNearestEven(scaled, -A.widenF64(previous));
        return A.produced(f64, A.narrowF64NearestEven(updated));
    }
    return A.produced(f64, @floatCast(scale * difference - @as(f128, previous)));
}

// Read the controls after each callback. These SDK targets use integer
// compiler-runtime arithmetic for binary128 operations and conversions.
fn permitsWideArithmetic(comptime A: type) bool {
    return softwareBinary128() and A.defaultWideControls();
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

// Pass the encoding through an integer-only function. LLVM can otherwise
// lower a masked float bit cast to a floating zero comparison that flushes
// a nonzero subnormal coefficient under DAZ or FTZ.
noinline fn signedZeroEncoding(bits: u64) bool {
    return bits & magnitude_mask == 0;
}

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

inline fn accumulateSeries(comptime A: type, addend: f64, coefficient: f64, factor: ?CoefficientFactor, state: f64, permit: bool) !f64 {
    if (factor) |coeff| {
        if (exactProductSum(addend, coeff, state)) |wide|
            return A.produced(f64, if (permit) A.narrowF64NearestEven(wide) else @floatCast(wide));
    }
    if (permit and isNormalF64(coefficient) and isNormalF64(state))
        return A.produced(f64, A.narrowF64NearestEven(
            A.addWideNearestEven(A.widenF64(addend), A.multiplyF64Wide(coefficient, state)),
        ));
    return A.linear(f64, 1, addend, coefficient, state);
}

/// Trusted dimensions, count>=1, interval and panels have already been checked.
/// Preserves the legacy W=0 schedule: count-1 synchronous callbacks still run.
const native_lanes = @max(2, @min(4, std.simd.suggestVectorLength(f64) orelse 2));
const NativeVector = @Vector(native_lanes, f64);
const NativeBits = @Vector(native_lanes, u64);

inline fn nativeLoad(value: *const f64) NativeVector {
    const pointer: *align(@alignOf(f64)) const NativeVector = @ptrCast(value);
    return pointer.*;
}

inline fn nativeStore(value: *f64, lanes: NativeVector) void {
    const pointer: *align(@alignOf(f64)) NativeVector = @ptrCast(value);
    pointer.* = lanes;
}

inline fn nativeFinite(lanes: NativeVector) bool {
    const mask: NativeBits = @splat(exponent_mask);
    return @reduce(.And, (@as(NativeBits, @bitCast(lanes)) & mask) != mask);
}

const NativeScale = struct {
    center: f64,
    first: f64,
    later: f64,

    fn init(center: f128, first: f128, later: f128, active: bool, count: u64) ?NativeScale {
        @setFloatMode(.strict);
        const unused: NativeScale = .{ .center = 0, .first = 0, .later = 0 };
        if (!active) return unused;
        if (nativeSubtractionAllowed() == null) return null;
        if (count == 1) return unused;
        const result: NativeScale = .{ .center = @floatCast(center), .first = @floatCast(first), .later = @floatCast(later) };
        if (!std.math.isFinite(result.first) or result.first == 0) return null;
        if (count > 2 and (!std.math.isFinite(result.later) or result.later == 0)) return null;
        return result;
    }
};

fn nativeInitial(comptime with_series: bool, x: anytype, previous: anytype, sum: anytype, rows: usize, columns: usize, coefficient: f64) bool {
    @setFloatMode(.strict);
    if (rows == 0 or columns == 0) return true;
    const factor: NativeVector = @splat(coefficient);
    for (0..columns) |j| {
        var i: usize = 0;
        while (i + native_lanes <= rows) : (i += native_lanes) {
            const initial = nativeLoad(x.cell(i, j));
            nativeStore(previous.cell(i, j), initial);
            if (with_series) {
                const value = factor * initial;
                if (!nativeFinite(value)) return false;
                nativeStore(sum.cell(i, j), value);
            }
        }
        for (i..rows) |row| {
            const initial = x.cell(row, j).*;
            previous.cell(row, j).* = initial;
            if (with_series) {
                const value = coefficient * initial;
                if (!std.math.isFinite(value)) return false;
                sum.cell(row, j).* = value;
            }
        }
    }
    return true;
}

fn nativeAdvance(comptime with_series: bool, comptime initial: bool, source: anytype, previous: anytype, next: anytype, sum: anytype, rows: usize, columns: usize, scale: NativeScale, coefficient: f64) bool {
    if (rows == 0 or columns == 0) return true;
    // Callback code must preserve the executing thread's controls.
    if (nativeSubtractionAllowed() == null) return false;
    const cells = rows * columns;
    const factor = if (initial) scale.first else scale.later;
    return if (scale.center == 0)
        nativeUpdatePacked(with_series, initial, false, source, previous, next, sum, cells, 0, factor, coefficient)
    else
        nativeUpdatePacked(with_series, initial, true, source, previous, next, sum, cells, scale.center, factor, coefficient);
}

fn nativeUpdatePacked(comptime with_series: bool, comptime initial: bool, comptime shift_center: bool, source: anytype, previous: anytype, next: anytype, sum: anytype, cells: usize, center_value: f64, scale: f64, coefficient: f64) bool {
    @setFloatMode(.strict);
    // These panels are the compact partitions of the validated workspace.
    // The typed input and destination can have padding and stay column-wise.
    const source_data = source.data.?;
    const previous_data = previous.data.?;
    const next_data = next.data.?;
    const sum_data = if (with_series) sum.data.? else {};
    const widths = if (native_lanes == 2) .{ 4, 2 } else .{native_lanes};
    var i: usize = 0;
    var has_invalid = false;
    inline for (widths) |lanes| {
        const Vector = @Vector(lanes, f64);
        const Bits = @Vector(lanes, u64);
        const Mask = @Vector(lanes, bool);
        const center: Vector = @splat(center_value);
        const factor: Vector = @splat(scale);
        const weight: Vector = @splat(coefficient);
        const exponent: Bits = @splat(exponent_mask);
        var invalid: Mask = @splat(false);
        while (i + lanes <= cells) : (i += lanes) {
            const product: Vector = next_data[i..][0..lanes].*;
            const shifted = if (shift_center) product - center * @as(Vector, source_data[i..][0..lanes].*) else product;
            const scaled = factor * shifted;
            const result = if (initial) scaled else scaled - @as(Vector, previous_data[i..][0..lanes].*);
            next_data[i..][0..lanes].* = result;
            const checked = if (with_series) total: {
                // Even a zero coefficient cannot make a nonfinite state finite.
                const value = @as(Vector, sum_data[i..][0..lanes].*) + weight * result;
                sum_data[i..][0..lanes].* = value;
                break :total value;
            } else result;
            const nonfinite = (@as(Bits, @bitCast(checked)) & exponent) == exponent;
            invalid = @select(bool, nonfinite, @as(Mask, @splat(true)), invalid);
        }
        has_invalid = @reduce(.Or, invalid) or has_invalid;
    }
    // Every complete native pack is written before rejecting a bad lane.
    if (has_invalid) return false;
    for (i..cells) |cell| {
        const product = next_data[cell];
        const shifted = if (shift_center) product - center_value * source_data[cell] else product;
        const result = if (initial) scale * shifted else scale * shifted - previous_data[cell];
        if (!std.math.isFinite(result)) return false;
        next_data[cell] = result;
        if (with_series) {
            const total = sum_data[cell] + coefficient * result;
            if (!std.math.isFinite(total)) return false;
            sum_data[cell] = total;
        }
    }
    return true;
}

const NativeSum = struct {
    sum: f64 = 0,
    correction: f64 = 0,

    inline fn add(self: *NativeSum, value: f64) void {
        const next = self.sum + value;
        self.correction += if (@abs(self.sum) >= @abs(value))
            (self.sum - next) + value
        else
            (value - next) + self.sum;
        self.sum = next;
    }
};

fn nativeMoment(x: anytype, state: anytype, rows: usize, column: usize) f64 {
    @setFloatMode(.strict);
    const stripes = 4;
    var sums: [stripes]NativeVector = @splat(@splat(0));
    var corrections: [stripes]NativeVector = @splat(@splat(0));
    var i: usize = 0;
    while (i + stripes * native_lanes <= rows) : (i += stripes * native_lanes) {
        inline for (0..stripes) |stripe| {
            const start = i + stripe * native_lanes;
            const product = nativeLoad(x.cell(start, column)) * nativeLoad(state.cell(start, column));
            const sum = sums[stripe];
            const next = sum + product;
            corrections[stripe] += @select(f64, @abs(sum) >= @abs(product), (sum - next) + product, (product - next) + sum);
            sums[stripe] = next;
        }
    }
    var tail: NativeSum = .{};
    inline for (0..stripes) |stripe| {
        inline for (0..native_lanes) |lane| {
            tail.add(sums[stripe][lane]);
            tail.add(corrections[stripe][lane]);
        }
    }
    for (i..rows) |row| tail.add(x.cell(row, column).* * state.cell(row, column).*);
    return tail.sum + tail.correction;
}

fn nativeMomentOrder(x: anytype, state: anytype, stage: anytype, rows: u64, columns: u64, order: u64) bool {
    for (0..@intCast(columns)) |j| {
        const sum = nativeMoment(x, state, @intCast(rows), j);
        if (!std.math.isFinite(sum)) return false;
        stage.cell(order, j).* = sum;
    }
    return true;
}

// These SDK targets lower binary128 extension, arithmetic and truncation
// to integer-only compiler runtime operations.
fn softwareBinary128() bool {
    const target = builtin.target;
    return builtin.zig_backend == .stage2_llvm and
        ((target.cpu.arch == .x86_64 and target.os.tag == .linux and target.abi == .gnu) or
            (target.cpu.arch == .aarch64 and target.os.tag == .macos));
}

// With no recurrence step, the discarded interval results are unused and
// the software binary128 operations cannot alter the hardware FP environment.
fn initialOrderOnly(count: u64) bool {
    return softwareBinary128() and count == 1;
}

const RecurrenceInterval = struct {
    center: f128,
    first: f128,
    later: f128,
    shift: ?i32,

    fn init(lower: f64, upper: f64, active: bool, count: u64) RecurrenceInterval {
        const shift = symmetricShift(lower, upper);
        if (softwareBinary128()) {
            const upper_bits: u64 = @bitCast(upper);
            const lower_bits: u64 = @bitCast(lower);
            if (upper_bits != 0 and upper_bits < exponent_mask and lower_bits == upper_bits | ~magnitude_mask) {
                if (shift) |amount| return .{
                    .center = 0,
                    .first = if (active and count > 1) widePowerOfTwo(amount) else 0,
                    .later = if (active and count > 2) widePowerOfTwo(amount + 1) else 0,
                    .shift = shift,
                };
                // The exact midpoint of matching opposite f64 bounds is +0
                // and their widened half-width is exactly the upper bound.
                const half: f128 = upper;
                return .{
                    .center = 0,
                    .first = if (active and count > 1) @as(f128, 1) / half else 0,
                    .later = if (active and count > 2) @as(f128, 2) / half else 0,
                    .shift = null,
                };
            }
        }
        // Widen before adding/subtracting: even extreme finite intervals are valid.
        const center = (@as(f128, lower) + upper) / 2;
        const half = (@as(f128, upper) - lower) / 2;
        return .{
            .center = center,
            .first = if (active and count > 1) @as(f128, 1) / half else 0,
            .later = if (active and count > 2) @as(f128, 2) / half else 0,
            .shift = shift,
        };
    }
};

inline fn widePowerOfTwo(exponent: i32) f128 {
    // A symmetric interval with a normal power-of-two endpoint permits
    // both reciprocal scales to be encoded exactly as normal binary128.
    const biased: u128 = @intCast(16383 + exponent);
    return @bitCast(biased << 112);
}

fn seedSeries(comptime native_f64: bool, comptime A: type, x: anytype, coeff: anytype, previous: anytype, sum: anytype, rows: u64, columns: u64) bool {
    const active = rows != 0 and columns != 0;
    const initial_coefficient = if (active) coeff.cell(0, 0).* else 0;
    if (native_f64) return nativeInitial(true, x, previous, sum, @intCast(rows), @intCast(columns), initial_coefficient);
    const normal_initial_coefficient = isNormalF64(initial_coefficient);
    const permit = active and permitsWideArithmetic(A);
    for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
        const value = x.cell(i, j).*;
        previous.cell(i, j).* = value;
        // Two normal f64 operands give an exact, nonzero f128 product.
        const initial_sum = if (normal_initial_coefficient and isNormalF64(value)) result: {
            const wide = A.multiplyF64Wide(initial_coefficient, value);
            break :result A.produced(f64, if (permit) A.narrowF64NearestEven(wide) else @floatCast(wide));
        } else A.linear(f64, initial_coefficient, value, 0, 0);
        sum.cell(i, j).* = initial_sum catch return false;
    };
    return true;
}

fn publish(source: anytype, output: anytype, rows: u64, columns: u64, progress: *Progress) Result {
    progress.phase = .commit;
    for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
        output.cell(i, j).* = source.cell(i, j).*;
    };
    progress.phase = .complete;
    return .ok;
}

fn singleOrderSeries(comptime native_f64: bool, comptime A: type, x: anytype, coeff: anytype, y: anytype, work: anytype, rows: u64, columns: u64, progress: *Progress) Result {
    progress.* = .{};
    progress.at(.initialize, 0);
    if (native_f64 and NativeScale.init(0, 0, 0, rows != 0 and columns != 0, 1) == null)
        return .numerical_failure;
    const previous = work.panel(0, columns);
    const sum = work.panel(3 * columns, columns);
    if (!seedSeries(native_f64, A, x, coeff, previous, sum, rows, columns))
        return .numerical_failure;
    return publish(sum, y, rows, columns, progress);
}

pub fn series(comptime A: type, callback: anytype, x: anytype, coeff: anytype, y: anytype, work: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    if (initialOrderOnly(count)) return singleOrderSeries(false, A, x, coeff, y, work, rows, columns, progress);
    return seriesImpl(false, A, callback, x, coeff, y, work, rows, columns, count, lower, upper, progress);
}

pub fn seriesNativeF64(comptime A: type, callback: anytype, x: anytype, coeff: anytype, y: anytype, work: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    if (initialOrderOnly(count)) return singleOrderSeries(true, A, x, coeff, y, work, rows, columns, progress);
    return seriesImpl(true, A, callback, x, coeff, y, work, rows, columns, count, lower, upper, progress);
}

fn seriesImpl(comptime native_f64: bool, comptime A: type, callback: anytype, x: anytype, coeff: anytype, y: anytype, work: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    progress.* = .{};
    progress.at(.initialize, 0);
    const active = rows != 0 and columns != 0;
    const interval = RecurrenceInterval.init(lower, upper, active, count);
    const center = interval.center;
    const zero_center = isZeroCenter(center);
    const normal_center = if (zero_center) null else normalBinary64Center(center);
    const negative_center = if (normal_center) |value| CoefficientFactor.init(-value) else null;
    const native_scale = if (native_f64) NativeScale.init(center, interval.first, interval.later, active, count) orelse
        return .numerical_failure else {};
    var previous = work.panel(0, columns);
    var current = work.panel(columns, columns);
    var next = work.panel(2 * columns, columns);
    const sum = work.panel(3 * columns, columns);
    if (!seedSeries(native_f64, A, x, coeff, previous, sum, rows, columns))
        return .numerical_failure;
    for (1..@intCast(count)) |order| {
        const source = if (order == 1) previous else current;
        progress.at(.apply, order);
        const status = callback.apply(source, next);
        progress.returned(order, status);
        if (status != 0) return .{ .callback_failure = status };
        progress.at(.recurrence, order);
        const scale = if (order == 1) interval.first else interval.later;
        const shift = if (native_f64) null else nativeShift(interval.shift, order, active);
        const permit_wide = !native_f64 and active and permitsWideArithmetic(A);
        const coefficient = if (active) coeff.cell(order, 0).* else 0;
        if (native_f64) {
            const advanced = if (order == 1)
                nativeAdvance(true, true, source, previous, next, sum, @intCast(rows), @intCast(columns), native_scale, coefficient)
            else
                nativeAdvance(true, false, source, previous, next, sum, @intCast(rows), @intCast(columns), native_scale, coefficient);
            if (!advanced) return .numerical_failure;
        } else {
            const zero_coefficient = signedZeroEncoding(@bitCast(coefficient));
            const factor = CoefficientFactor.init(coefficient);
            for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
                const product = next.cell(i, j).*;
                if (!std.math.isFinite(product)) return .numerical_failure;
                const current_value = source.cell(i, j).*;
                const previous_value = if (order == 1) 0 else previous.cell(i, j).*;
                const state = nativeState(shift, product, current_value, previous_value) orelse
                    (shiftedCell(A, product, current_value, previous_value, scale, center, zero_center, normal_center, negative_center, permit_wide) catch return .numerical_failure);
                next.cell(i, j).* = state;
                const accum = sum.cell(i, j);
                const addend = accum.*;
                // Adding a signed zero to a normal accumulator is exact.
                if (zero_coefficient and isNormalF64(addend) and isNormalF64(state)) continue;
                accum.* = accumulateSeries(A, addend, coefficient, factor, state, permit_wide) catch return .numerical_failure;
            };
        }
        if (order > 1) std.mem.swap(@TypeOf(work), &previous, &current);
        std.mem.swap(@TypeOf(work), &current, &next);
    }
    return publish(sum, y, rows, columns, progress);
}

fn seedMoments(comptime native_f64: bool, comptime A: type, x: anytype, previous: anytype, stage: anytype, rows: u64, columns: u64, progress: *Progress) bool {
    if (native_f64) {
        if (!nativeInitial(false, x, previous, {}, @intCast(rows), @intCast(columns), 0)) return false;
    } else if (rows != 0) for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
        previous.cell(i, j).* = x.cell(i, j).*;
    };
    progress.at(.moment, 0);
    return if (native_f64) nativeMomentOrder(x, x, stage, rows, columns, 0) else momentOrder(A, x, x, stage, rows, columns, 0, rows != 0 and columns != 0 and permitsWideArithmetic(A));
}

fn singleOrderMoments(comptime native_f64: bool, comptime A: type, x: anytype, moments: anytype, work: anytype, stage: anytype, rows: u64, columns: u64, progress: *Progress) Result {
    progress.* = .{};
    if (columns == 0) {
        progress.phase = .complete;
        return .ok;
    }
    progress.at(.initialize, 0);
    if (native_f64 and NativeScale.init(0, 0, 0, rows != 0, 1) == null)
        return .numerical_failure;
    const previous = work.panel(0, columns);
    if (!seedMoments(native_f64, A, x, previous, stage, rows, columns, progress))
        return .numerical_failure;
    return publish(stage, moments, 1, columns, progress);
}

/// Trusted dimensions, count>=1, interval and panels have already been checked.
/// W=0 skips callbacks; N=0,W>0 retains callbacks and writes zero raw moments.
pub fn rawMoments(comptime A: type, callback: anytype, x: anytype, moments: anytype, work: anytype, stage: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    if (initialOrderOnly(count)) return singleOrderMoments(false, A, x, moments, work, stage, rows, columns, progress);
    return rawMomentsImpl(false, false, A, callback, x, moments, work, stage, rows, columns, count, lower, upper, progress);
}

pub fn rawMomentsNativeF64(comptime A: type, callback: anytype, x: anytype, moments: anytype, work: anytype, stage: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    if (initialOrderOnly(count)) return singleOrderMoments(true, A, x, moments, work, stage, rows, columns, progress);
    return rawMomentsImpl(true, false, A, callback, x, moments, work, stage, rows, columns, count, lower, upper, progress);
}

pub fn rawMomentsSelfAdjointNativeF64(comptime A: type, callback: anytype, x: anytype, moments: anytype, work: anytype, stage: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    if (initialOrderOnly(count)) return singleOrderMoments(true, A, x, moments, work, stage, rows, columns, progress);
    return rawMomentsImpl(true, true, A, callback, x, moments, work, stage, rows, columns, count, lower, upper, progress);
}

fn selfAdjointMomentOrder(previous: anytype, current: anytype, stage: anytype, rows: u64, columns: u64, order: u64, reference: ?u64) bool {
    @setFloatMode(.strict);
    for (0..@intCast(columns)) |j| {
        const dot = nativeMoment(previous, current, @intCast(rows), j);
        if (!std.math.isFinite(dot)) return false;
        // A representable difference need not have a representable 2*dot.
        const value = if (reference) |degree| @mulAdd(f64, 2, dot, -stage.cell(degree, j).*) else dot;
        if (!std.math.isFinite(value)) return false;
        stage.cell(order, j).* = value;
    }
    return true;
}

fn rawMomentsImpl(comptime native_f64: bool, comptime self_adjoint: bool, comptime A: type, callback: anytype, x: anytype, moments: anytype, work: anytype, stage: anytype, rows: u64, columns: u64, count: u64, lower: f64, upper: f64, progress: *Progress) Result {
    progress.* = .{};
    if (columns == 0) {
        progress.phase = .complete;
        return .ok;
    }
    progress.at(.initialize, 0);
    const active = rows != 0 and columns != 0;
    const recurrence_count = if (self_adjoint) count / 2 + 1 else count;
    const interval = RecurrenceInterval.init(lower, upper, active, recurrence_count);
    const center = interval.center;
    const zero_center = isZeroCenter(center);
    const normal_center = if (zero_center) null else normalBinary64Center(center);
    const negative_center = if (normal_center) |value| CoefficientFactor.init(-value) else null;
    const native_scale = if (native_f64) NativeScale.init(center, interval.first, interval.later, active, recurrence_count) orelse
        return .numerical_failure else {};
    var previous = work.panel(0, columns);
    var current = work.panel(columns, columns);
    var next = work.panel(2 * columns, columns);
    if (!seedMoments(native_f64, A, x, previous, stage, rows, columns, progress))
        return .numerical_failure;
    for (1..@intCast(recurrence_count)) |order| {
        const source = if (order == 1) previous else current;
        progress.at(.apply, order);
        const status = callback.apply(source, next);
        progress.returned(order, status);
        if (status != 0) return .{ .callback_failure = status };
        progress.at(.recurrence, order);
        const scale = if (order == 1) interval.first else interval.later;
        const shift = if (native_f64) null else nativeShift(interval.shift, order, active);
        const permit_wide = !native_f64 and active and permitsWideArithmetic(A);
        if (native_f64) {
            const advanced = if (order == 1)
                nativeAdvance(false, true, source, previous, next, {}, @intCast(rows), @intCast(columns), native_scale, 0)
            else
                nativeAdvance(false, false, source, previous, next, {}, @intCast(rows), @intCast(columns), native_scale, 0);
            if (!advanced) return .numerical_failure;
        } else if (rows != 0) for (0..@intCast(columns)) |j| for (0..@intCast(rows)) |i| {
            const product = next.cell(i, j).*;
            if (!std.math.isFinite(product)) return .numerical_failure;
            const current_value = source.cell(i, j).*;
            const previous_value = if (order == 1) 0 else previous.cell(i, j).*;
            next.cell(i, j).* = nativeState(shift, product, current_value, previous_value) orelse
                (shiftedCell(A, product, current_value, previous_value, scale, center, zero_center, normal_center, negative_center, permit_wide) catch return .numerical_failure);
        };
        if (self_adjoint) {
            const odd = 2 * order - 1;
            const even = 2 * order;
            progress.at(.moment, odd);
            if (!selfAdjointMomentOrder(source, next, stage, rows, columns, odd, if (order == 1) null else 1))
                return .numerical_failure;
            if (even < count) {
                progress.at(.moment, even);
                if (!selfAdjointMomentOrder(next, next, stage, rows, columns, even, 0))
                    return .numerical_failure;
            }
        } else {
            progress.at(.moment, order);
            if (!(if (native_f64) nativeMomentOrder(x, next, stage, rows, columns, order) else momentOrder(A, x, next, stage, rows, columns, order, permit_wide)))
                return .numerical_failure;
        }
        if (order > 1) std.mem.swap(@TypeOf(work), &previous, &current);
        std.mem.swap(@TypeOf(work), &current, &next);
    }
    return publish(stage, moments, count, columns, progress);
}

/// Binary128 represents an integer times a power of two exactly when the
/// integer fits in 113 bits. Stay in that representation while each partial
/// sum fits. Use the original wide arithmetic at the first unproved step.
const MomentSum = struct {
    value: i128 = 0,
    exponent: i32 = 0,

    fn bits(self: MomentSum) f128 {
        const magnitude = @abs(self.value);
        if (magnitude == 0) return 0;
        const width = @as(i32, 128) - @clz(magnitude);
        // A nonzero sum of finite f64 products has magnitude at least
        // 2^-2148, and fewer than 2^64 terms give magnitude below 2^2112.
        const exponent: u128 = @intCast(16383 + self.exponent + width - 1);
        const fraction: u112 = @truncate(magnitude << @intCast(113 - width));
        const sign = @as(u128, @intFromBool(self.value < 0)) << 127;
        return @bitCast(sign | (exponent << 112) | fraction);
    }

    fn load(self: *MomentSum, value: f128) bool {
        const encoded: u128 = @bitCast(value);
        const exp: u15 = @truncate(encoded >> 112);
        if (exp == 0x7fff) return false;
        if (exp == 0) {
            // Let the original arithmetic preserve negative zeros and
            // subnormal binary128 values during this fallback.
            if (encoded != 0) return false;
            self.* = .{};
            return true;
        }
        const implicit: u128 = 1 << 112;
        const magnitude: i128 = @intCast((encoded & (implicit - 1)) | implicit);
        self.exponent = @as(i32, exp) - 16383 - 112;
        self.value = if (encoded >> 127 != 0) -magnitude else magnitude;
        return true;
    }

    inline fn add(self: *MomentSum, x: f64, y: f64) bool {
        const lhs: u64 = @bitCast(x);
        const rhs: u64 = @bitCast(y);
        const x_exp: u11 = @truncate(lhs >> 52);
        const y_exp: u11 = @truncate(rhs >> 52);
        if (x_exp == 0 or x_exp == 0x7ff or y_exp == 0 or y_exp == 0x7ff) return false;

        const implicit: u64 = 1 << 52;
        const x_significand = (lhs & fraction_mask) | implicit;
        const y_significand = (rhs & fraction_mask) | implicit;
        var product = @as(u128, x_significand) * y_significand;
        // Each encoded f64 exponent carries bias 1023 and 52 fraction bits.
        const product_exponent = @as(i32, x_exp) + y_exp - 2 * (1023 + 52);
        const negative = (lhs ^ rhs) >> 63 != 0;
        var sum = self.value;
        var exponent = self.exponent;
        if (sum == 0) {
            // Leave room for nearby terms with lower or higher exponents.
            self.exponent = product_exponent - 4;
            self.value = if (negative) -@as(i128, @intCast(product << 4)) else @intCast(product << 4);
            return true;
        }

        const gap = product_exponent - exponent;
        if (gap > 7 or gap < -126) return false;
        if (gap >= 0) {
            product <<= @intCast(gap);
        } else {
            const shift: u7 = @intCast(-gap);
            const mask = (@as(u128, 1) << shift) - 1;
            if (product & mask == 0) {
                product >>= shift;
            } else {
                const magnitude = @abs(sum);
                if (magnitude > (@as(u128, std.math.maxInt(u113)) >> shift)) return false;
                const aligned: i128 = @intCast(magnitude << shift);
                sum = if (sum < 0) -aligned else aligned;
                exponent -= shift;
            }
        }

        const term: i128 = @intCast(product);
        sum += if (negative) -term else term;
        const magnitude = @abs(sum);
        if (magnitude > std.math.maxInt(u113)) {
            // A carry can be absorbed exactly only when its lost bit is zero.
            if (magnitude & 1 != 0) return false;
            sum >>= 1;
            exponent += 1;
        }
        // Leave the sign of exact cancellation to the wide runtime.
        if (sum == 0) return false;
        self.* = .{ .value = sum, .exponent = exponent };
        return true;
    }
};

fn momentColumn(comptime A: type, x: anytype, state: anytype, rows: usize, column: usize, permit: bool) f128 {
    var sum: MomentSum = .{};
    var consecutive_misses: u8 = 0;
    for (0..rows) |i| {
        const first = x.cell(i, column).*;
        const second = state.cell(i, column).*;
        if (sum.add(first, second)) {
            consecutive_misses = 0;
            continue;
        }
        const product = A.multiplyF64Wide(first, second);
        var wide = if (permit) A.addWideNearestEven(sum.bits(), product) else sum.bits() + product;
        consecutive_misses += 1;
        // Columns with repeated losses of exact alignment use the original
        // reduction directly for the rest of the column.
        if (consecutive_misses == 4 or !sum.load(wide)) {
            for (i + 1..rows) |row| {
                const term = A.multiplyF64Wide(x.cell(row, column).*, state.cell(row, column).*);
                wide = if (permit) A.addWideNearestEven(wide, term) else wide + term;
            }
            return wide;
        }
    }
    return sum.bits();
}

fn momentOrder(comptime A: type, x: anytype, state: anytype, stage: anytype, rows: u64, columns: u64, order: u64, permit: bool) bool {
    for (0..@intCast(columns)) |j| {
        const sum = momentColumn(A, x, state, @intCast(rows), j, permit);
        stage.cell(order, j).* = A.produced(f64, if (permit) A.narrowF64NearestEven(sum) else @floatCast(sum)) catch return false;
    }
    return true;
}
