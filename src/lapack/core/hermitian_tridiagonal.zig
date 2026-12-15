// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Pure complex Householder reduction, real phase conversion and the existing
//! real tridiagonal iteration. Borrowed widened dense workspace only.
const builtin = @import("builtin");
const std = @import("std");
const exact = @import("../../numerics/binary128.zig");
const cx = @import("../../numerics/complex.zig");
const tri = @import("tridiagonal_eigen.zig");
pub const UnconvergedBlock = tri.UnconvergedBlock;
fn conjugate(z: anytype) @TypeOf(z) {
    return .{ .re = z.re, .im = -z.im };
}
fn product(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
}
fn subtract(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return .{ .re = a.re - b.re, .im = a.im - b.im };
}
fn add(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return .{ .re = a.re + b.re, .im = a.im + b.im };
}
fn scaled(z: anytype, x: @TypeOf(z.re)) @TypeOf(z) {
    return .{ .re = z.re * x, .im = z.im * x };
}
fn magnitude(z: anytype) @TypeOf(z.re) {
    return std.math.hypot(z.re, z.im);
}
/// h, q, scratch each contain n*n widened complex entries and are disjoint.
/// h is Hermitian with real diagonal. On exit its diagonal/subdiagonal contain
/// the real iteration outputs and q the accumulated complex basis. A positive
/// unconverged result counts actual nonzero tridiagonal off-diagonals.
/// scratch is temporarily reused as native real storage after reduction.
pub fn solve(comptime C: type, h: []cx.WideComplex(C), q: []cx.WideComplex(C), scratch: []cx.WideComplex(C), n: usize, max_iterations: usize) tri.Result {
    return solveImpl(C, h, q, scratch, n, max_iterations, .ieee);
}

const C128 = cx.scalar.ComplexF64;
const WideComplex = cx.WideComplex(C128);
const C64 = cx.scalar.ComplexF32;
const NativeComplex = cx.WideComplex(C64);

/// Binary64 trial with the same checked Householder and QL conventions.
pub fn solveNativeChecked(h: []NativeComplex, q: []NativeComplex, scratch: []NativeComplex, n: usize, max_iterations: ?usize) tri.Result {
    return solveImpl(C64, h, q, scratch, n, max_iterations, .checked);
}

/// Reduce a normalized standard problem. Without a basis, scratch
/// contains only the two work vectors, and q is empty.
pub fn solveNativeStandard(h: []NativeComplex, q: []NativeComplex, scratch: []NativeComplex, n: usize, max_iterations: ?usize, vectors: bool) tri.Result {
    return if (vectors)
        solveImpl(C64, h, q, scratch, n, max_iterations, .native_basis)
    else
        solveImpl(C64, h, q, scratch, n, max_iterations, .native_values);
}

/// Same borrowed squares as solve. On failure h, q and scratch are private
/// unfinished work. Keep the real tridiagonal and its basis in f128.
pub fn solveWideChecked(h: []WideComplex, q: []WideComplex, scratch: []WideComplex, n: usize, max_iterations: ?usize) tri.Result {
    return solveImpl(C128, h, q, scratch, n, max_iterations, .checked);
}

fn normalize(comptime checked_wide: bool, z: anytype, denominator: @TypeOf(z.re), inverse: @TypeOf(z.re)) @TypeOf(z) {
    if (checked_wide and !std.math.isFinite(inverse))
        return .{ .re = z.re / denominator, .im = z.im / denominator };
    return scaled(z, inverse);
}

fn supportsNearestEvenProducts() bool {
    return builtin.target.cpu.arch == .x86_64 and builtin.zig_backend == .stage2_llvm and
        (builtin.target.os.tag == .linux or
            (builtin.target.os.tag == .windows and builtin.target.abi == .gnu));
}

pub inline fn permitsNearestEvenProducts() bool {
    return supportsNearestEvenProducts() and permitsMirroredCorrection();
}

fn permitsMirroredCorrection() bool {
    return switch (builtin.target.cpu.arch) {
        .x86_64 => controls: {
            var mxcsr: u32 = undefined;
            var x87_control: u16 = undefined;
            asm volatile ("stmxcsr %[mxcsr]"
                : [mxcsr] "=m" (mxcsr),
            );
            asm volatile ("fnstcw %[x87]"
                : [x87] "=m" (x87_control),
            );
            // Nearest-even, gradual underflow and masked exceptions.
            break :controls mxcsr & 0xffc0 == 0x1f80 and x87_control & 0x0c3f == 0x003f;
        },
        .aarch64, .aarch64_be => controls: {
            const fpcr = asm volatile ("mrs %[control], fpcr"
                : [control] "=r" (-> u64),
            );
            break :controls fpcr == 0;
        },
        else => false,
    };
}

noinline fn updateTrailingOriginal(value: WideComplex, u_row: WideComplex, y_row: WideComplex, u_column: WideComplex, y_column: WideComplex) WideComplex {
    const correction = scaled(add(product(u_row, conjugate(y_column)), product(y_row, conjugate(u_column))), 2);
    return subtract(value, correction);
}

fn updateTrailingPair(lower: *WideComplex, upper: *WideComplex, u_i: WideComplex, y_i: WideComplex, u_j: WideComplex, y_j: WideComplex) void {
    @setFloatMode(.strict);
    const correction = scaled(add(product(u_i, conjugate(y_j)), product(y_i, conjugate(u_j))), 2);
    if (std.math.isFinite(correction.re)) {
        if (std.math.isNormal(correction.im)) {
            // The mirrored real terms exchange order. The mirrored imaginary
            // terms also negate in a sign-symmetric rounding mode. Intermediate
            // zero signs cannot affect a nonzero final imaginary component.
            lower.* = subtract(lower.*, correction);
            upper.* = subtract(upper.*, conjugate(correction));
            return;
        }
        if (std.math.isFinite(correction.im)) {
            // The upper calculation supplies the original zero sign or
            // subnormal value. The lower correction is already available.
            lower.* = subtract(lower.*, correction);
            upper.* = updateTrailingOriginal(upper.*, u_j, y_j, u_i, y_i);
            return;
        }
    }
    // Keep two independent evaluations for nonfinite payloads. Outlining
    // prevents commoning across the two cells.
    lower.* = updateTrailingOriginal(lower.*, u_i, y_i, u_j, y_j);
    upper.* = updateTrailingOriginal(upper.*, u_j, y_j, u_i, y_i);
}

inline fn replayProduct(a: anytype, b: @TypeOf(a), comptime nearest_even: bool) @TypeOf(a) {
    if (!nearest_even) return product(a, b);
    return .{
        .re = exact.mulNearestEven(a.re, b.re) - exact.mulNearestEven(a.im, b.im),
        .im = exact.mulNearestEven(a.re, b.im) + exact.mulNearestEven(a.im, b.re),
    };
}

const replay_lanes = @max(1, @min(4, (std.simd.suggestVectorLength(f64) orelse 2) / 2));
const ReplayVector = @Vector(2 * replay_lanes, f64);
const ReplayBits = @Vector(2 * replay_lanes, u64);

inline fn applyPackedTrialReflector(vector: []NativeComplex, reflector: []const NativeComplex) void {
    comptime {
        if (@sizeOf(NativeComplex) != 2 * @sizeOf(f64) or
            @offsetOf(NativeComplex, "re") != 0 or @offsetOf(NativeComplex, "im") != @sizeOf(f64))
            @compileError("The vectorized trial requires interleaved real and imaginary fields");
    }
    @setFloatMode(.strict);
    var projection: NativeComplex = .{ .re = 0, .im = 0 };
    for (reflector, vector) |r, entry| {
        projection = add(projection, product(conjugate(r), entry));
    }
    const real: ReplayVector = @splat(projection.re);
    const imag: ReplayVector = @splat(projection.im);
    const two: ReplayVector = @splat(2);
    const permutation, const signs = comptime masks: {
        var permutation: [2 * replay_lanes]i32 = undefined;
        var signs: ReplayBits = undefined;
        for (0..2 * replay_lanes) |lane| {
            permutation[lane] = lane ^ 1;
            signs[lane] = if (lane % 2 == 0) 1 << 63 else 0;
        }
        break :masks .{ permutation, signs };
    };
    var i: usize = 0;
    while (i + replay_lanes <= vector.len) : (i += replay_lanes) {
        const input: *align(@alignOf(NativeComplex)) const ReplayVector = @ptrCast(reflector.ptr + i);
        const output: *align(@alignOf(NativeComplex)) ReplayVector = @ptrCast(vector.ptr + i);
        const components = input.*;
        const straight = components * real;
        const crossed = @shuffle(f64, components, undefined, permutation) * imag;
        const signed: ReplayVector = @bitCast(@as(ReplayBits, @bitCast(crossed)) ^ signs);
        output.* = output.* - (straight + signed) * two;
    }
    for (vector[i..], reflector[i..]) |*entry, r| entry.* = subtract(entry.*, scaled(product(r, projection), 2));
}

inline fn initializeReplayBasis(q: anytype, z: anytype, n: usize, comptime nearest_even: bool) void {
    // Each entry of q's first column initially holds the phase for its row.
    // Save that phase before replacing the row with the corresponding D*Z.
    for (0..n) |row| {
        const phase = q[row];
        for (0..n) |column| {
            const at = row + column * n;
            q[at] = if (nearest_even) .{
                .re = exact.mulNearestEven(phase.re, z[at]),
                .im = exact.mulNearestEven(phase.im, z[at]),
            } else scaled(phase, z[at]);
        }
    }
}
fn replayReflectors(h: anytype, q: anytype, z: anytype, present: anytype, n: usize, comptime nearest_even: bool, comptime packed_trial: bool) bool {
    initializeReplayBasis(q, z, n, nearest_even);

    // The reduction accumulated Q = P_0 P_1 ... P_(n-2).
    // Acting on a column from the left applies those reflectors in reverse.
    for (0..n) |column| {
        const vector = q[column * n ..][0..n];
        var k = present.len;
        while (k != 0) {
            k -= 1;
            if (present[k] == 0) continue;
            const tail = vector[k + 1 ..];
            if (packed_trial) {
                applyPackedTrialReflector(tail, h[k * n + k + 1 ..][0..tail.len]);
                continue;
            }
            var projection: @TypeOf(vector[0]) = .{ .re = 0, .im = 0 };
            for (tail, k + 1..) |entry, row| {
                projection = add(projection, replayProduct(conjugate(h[k + row * n]), entry, nearest_even));
            }
            for (tail, k + 1..) |*entry, row| {
                entry.* = subtract(entry.*, scaled(replayProduct(h[k + row * n], projection, nearest_even), 2));
            }
        }
        for (vector) |entry| {
            if (!std.math.isFinite(entry.re) or !std.math.isFinite(entry.im)) return false;
        }
    }
    return true;
}

// Each output lane keeps the original ascending column contraction.
// Adjacent rows now share contiguous loads from column-major storage.
fn nativeMatvec(h: []const NativeComplex, u: []const NativeComplex, y: []NativeComplex, n: usize, first: usize) void {
    @setFloatMode(.strict);
    const lanes = @max(2, replay_lanes);
    const V = @Vector(2 * lanes, f64);
    const U = @Vector(2 * lanes, u64);
    comptime {
        if (@sizeOf(NativeComplex) != 2 * @sizeOf(f64) or
            @offsetOf(NativeComplex, "re") != 0 or @offsetOf(NativeComplex, "im") != @sizeOf(f64) or
            @sizeOf(V) != lanes * @sizeOf(NativeComplex))
            @compileError("Native matvec requires contiguous real and imaginary components");
    }
    const map, const sign = comptime masks: {
        var permutation: [2 * lanes]i32 = undefined;
        var signs: [2 * lanes]u64 = undefined;
        for (0..2 * lanes) |i| {
            permutation[i] = @intCast(i ^ 1);
            signs[i] = if (i % 2 == 0) 1 << 63 else 0;
        }
        break :masks .{ permutation, signs };
    };
    var row: usize = 0;
    while (row + lanes <= y.len) : (row += lanes) {
        var sum: V = @splat(0);
        for (u, first..) |x, j| {
            const ptr: *align(@alignOf(NativeComplex)) const V = @ptrCast(h.ptr + j * n + first + row);
            const col = ptr.*;
            const straightforward = col * @as(V, @splat(x.re));
            const multiplied = @shuffle(f64, col, undefined, map) * @as(V, @splat(x.im));
            const crossed: V = @bitCast(@as(U, @bitCast(multiplied)) ^ @as(U, sign));
            sum += straightforward + crossed;
        }
        const out: *align(@alignOf(NativeComplex)) V = @ptrCast(y.ptr + row);
        out.* = sum;
    }
    for (row..y.len) |i| {
        var total: NativeComplex = .{ .re = 0, .im = 0 };
        for (u, first..) |x, j| total = add(total, product(h[first + i + j * n], x));
        y[i] = total;
    }
}

fn NativePack(comptime lanes: usize) type {
    const V = @Vector(2 * lanes, f64);
    const U = @Vector(2 * lanes, u64);
    comptime {
        if (@sizeOf(NativeComplex) != 2 * @sizeOf(f64) or
            @offsetOf(NativeComplex, "re") != 0 or @offsetOf(NativeComplex, "im") != @sizeOf(f64) or
            @sizeOf(V) != lanes * @sizeOf(NativeComplex))
            @compileError("Native SIMD requires contiguous complex components");
    }
    return struct {
        inline fn load(ptr: [*]const NativeComplex) V {
            return @as(*align(@alignOf(NativeComplex)) const V, @ptrCast(ptr)).*;
        }

        inline fn store(ptr: [*]NativeComplex, value: V) void {
            @as(*align(@alignOf(NativeComplex)) V, @ptrCast(ptr)).* = value;
        }

        inline fn multiply(value: V, weight: NativeComplex) V {
            const swap, const sign = comptime masks: {
                var swap: [2 * lanes]i32 = undefined;
                var sign: [2 * lanes]u64 = undefined;
                for (0..2 * lanes) |i| {
                    swap[i] = @intCast(i ^ 1);
                    sign[i] = if (i % 2 == 0) 1 << 63 else 0;
                }
                break :masks .{ swap, sign };
            };
            const direct = value * @as(V, @splat(weight.re));
            const other = @shuffle(f64, value, undefined, swap) * @as(V, @splat(weight.im));
            const signed: V = @bitCast(@as(U, @bitCast(other)) ^ @as(U, sign));
            return direct + signed;
        }
    };
}

const native_tile = @max(4, replay_lanes);

fn lowerAt(h: []const NativeComplex, n: usize, row: usize, column: usize) NativeComplex {
    return if (row >= column) h[row + column * n] else conjugate(h[column + row * n]);
}

// The large standard-native route keeps only the lower trailing matrix.
// Above-diagonal gathers recover the same conjugate entries already supplied
// by the mirrored update. The summands in each lane remain in column order.
fn nativeLowerMatvec(h: []const NativeComplex, u: []const NativeComplex, y: []NativeComplex, n: usize, first: usize) void {
    @setFloatMode(.strict);
    const Pack = NativePack(native_tile);
    const V = @Vector(2 * native_tile, f64);
    var row: usize = 0;
    while (row + native_tile <= y.len) : (row += native_tile) {
        const base = first + row;
        var total: V = @splat(0);
        for (u[0..row], first..) |x, j| {
            total += Pack.multiply(Pack.load(h.ptr + j * n + base), x);
        }
        for (u[row .. row + native_tile], base..) |x, j| {
            var tile: V = undefined;
            inline for (0..native_tile) |k| {
                const value = lowerAt(h, n, base + k, j);
                tile[2 * k] = value.re;
                tile[2 * k + 1] = value.im;
            }
            total += Pack.multiply(tile, x);
        }
        for (u[row + native_tile ..], base + native_tile..) |x, j| {
            var tile: V = undefined;
            inline for (0..native_tile) |k| {
                const value = h[j + (base + k) * n];
                tile[2 * k] = value.re;
                tile[2 * k + 1] = -value.im;
            }
            total += Pack.multiply(tile, x);
        }
        Pack.store(y.ptr + row, total);
    }
    for (row..y.len) |i| {
        var total: NativeComplex = .{ .re = 0, .im = 0 };
        for (u, first..) |x, j| total = add(total, product(lowerAt(h, n, first + i, j), x));
        y[i] = total;
    }
}

fn nativeLowerUpdate(h: []NativeComplex, u: []const NativeComplex, y: []const NativeComplex, n: usize, first: usize) void {
    @setFloatMode(.strict);
    const Pack = NativePack(native_tile);
    const V = @Vector(2 * native_tile, f64);
    const two: V = @splat(2);
    for (0..u.len) |j| {
        const column = h.ptr + (first + j) * n + first;
        const uy = conjugate(y[j]);
        const uu = conjugate(u[j]);
        const diagonal = subtract(column[j], scaled(add(product(u[j], uy), product(y[j], uu)), 2));
        column[j] = .{ .re = diagonal.re, .im = 0 };
        var i = j + 1;
        while (i + native_tile <= u.len) : (i += native_tile) {
            const first_product = Pack.multiply(Pack.load(u.ptr + i), uy);
            const second_product = Pack.multiply(Pack.load(y.ptr + i), uu);
            const out = Pack.load(column + i) - (first_product + second_product) * two;
            Pack.store(column + i, out);
        }
        for (i..u.len) |tail| {
            column[tail] = subtract(column[tail], scaled(add(product(u[tail], uy), product(y[tail], uu)), 2));
        }
    }
}

fn replayNativeBlock(comptime columns: usize, h: []const NativeComplex, q: []NativeComplex, present: []const f64, n: usize, first: usize) void {
    @setFloatMode(.strict);
    const Pack = NativePack(native_tile);
    const V = @Vector(2 * native_tile, f64);
    const two: V = @splat(2);
    var k = present.len;
    while (k != 0) {
        k -= 1;
        if (present[k] == 0) continue;
        const start = k + 1;
        const reflector = h[k * n + start ..][0 .. n - start];
        var projection: [columns]NativeComplex = @splat(.{ .re = 0, .im = 0 });
        for (reflector, start..) |r, row| {
            const v = conjugate(r);
            inline for (0..columns) |j| {
                projection[j] = add(projection[j], product(v, q[(first + j) * n + row]));
            }
        }
        var i: usize = 0;
        while (i + native_tile <= reflector.len) : (i += native_tile) {
            const r = Pack.load(reflector.ptr + i);
            inline for (0..columns) |j| {
                const dst = q.ptr + (first + j) * n + start + i;
                Pack.store(dst, Pack.load(dst) - Pack.multiply(r, projection[j]) * two);
            }
        }
        for (reflector[i..], start + i..) |r, row| {
            inline for (0..columns) |j| {
                const dst = &q[(first + j) * n + row];
                dst.* = subtract(dst.*, scaled(product(r, projection[j]), 2));
            }
        }
    }
}

// The real QL stage has consumed the tridiagonal. Pack the stored
// reflectors into the dead lower triangle for contiguous reuse.
fn replayNativeStandard(h: []NativeComplex, q: []NativeComplex, z: []const f64, present: []const f64, n: usize) bool {
    initializeReplayBasis(q, z, n, false);
    for (present, 0..) |marker, k| {
        if (marker == 0) continue;
        for (k + 1..n) |i| h[k * n + i] = h[i * n + k];
    }

    const width = 4;
    var column: usize = 0;
    while (column + width <= n) : (column += width) {
        replayNativeBlock(width, h, q, present, n, column);
    }
    while (column < n) : (column += 1) {
        replayNativeBlock(1, h, q, present, n, column);
    }
    for (q) |entry| {
        if (!std.math.isFinite(entry.re) or !std.math.isFinite(entry.im)) return false;
    }
    return true;
}

inline fn nativePhase(z: NativeComplex, radius: f64) NativeComplex {
    const unit = tri.unitPair(z.re, z.im, radius);
    return .{ .re = unit[0], .im = unit[1] };
}

const Mode = enum { ieee, checked, native_values, native_basis };

fn solveImpl(comptime C: type, h: []cx.WideComplex(C), q: []cx.WideComplex(C), scratch: []cx.WideComplex(C), n: usize, max_iterations: ?usize, comptime mode: Mode) tri.Result {
    const checked_wide = mode != .ieee;
    const vectors = mode != .native_values;
    const standard_native = mode == .native_values or mode == .native_basis;
    const use_lower = standard_native and n >= 64;
    const Z = cx.WideComplex(C);
    const W = cx.Wide(C);
    const R = if (checked_wide) W else cx.scalar.Real(C);
    const trial = checked_wide and W == f64;
    if (n == 0) return .{ .status = .converged };
    if (n == 1) {
        if (vectors) q[0] = .{ .re = 1, .im = 0 };
        return .{ .status = .converged };
    }
    if (!checked_wide) for (0..n) |j| for (0..n) |i| {
        q[i + j * n] = .{ .re = if (i == j) 1 else 0, .im = 0 };
    };

    // During reduction u and y use at most 4*n - 2 real words. The
    // (n - 1)^2 words after d, e and z hold the n - 1 reflector markers
    // and start beyond both u and y for n >= 2.
    const pointer: [*]R = @ptrCast(@alignCast(scratch.ptr));
    const real = pointer[0 .. scratch.len * @sizeOf(Z) / @sizeOf(R)];
    const basis_start = 2 * n - 1;
    const basis_end = basis_start + n * n;
    const present: []R = if (checked_wide and vectors) real[basis_end..][0 .. n - 1] else &.{};
    if (checked_wide) @memset(present, 0);
    const paired_updates = checked_wide and W == f128 and permitsMirroredCorrection();
    for (0..n - 1) |k| {
        const m = n - k - 1;
        const u = scratch[0..m];
        const y = scratch[n .. n + m];
        var norm: W = 0;
        for (0..m) |i| {
            u[i] = h[k + 1 + i + k * n];
            const z = u[i];
            norm = if (trial) tri.trialHypot(norm, tri.trialHypot(z.re, z.im)) else std.math.hypot(norm, magnitude(z));
        }
        if (norm == 0) continue;
        if (checked_wide and !std.math.isFinite(norm)) return .{ .status = .range_limit };
        // Rescale the whole Householder column before forming alpha.
        // Its leading entry can also be tiny on an otherwise large column.
        const lifted = standard_native and norm < std.math.floatMin(f64);
        if (lifted) {
            norm = 0;
            for (u) |*z| {
                z.* = scaled(z.*, 0x1p600);
                norm = tri.trialHypot(norm, tri.trialHypot(z.re, z.im));
            }
        }
        const first = if (trial) tri.trialHypot(u[0].re, u[0].im) else magnitude(u[0]);
        const phase: Z = if (first == 0) .{ .re = 1, .im = 0 } else if (standard_native)
            nativePhase(u[0], first)
        else
            normalize(checked_wide, u[0], first, 1 / first);
        const alpha = scaled(phase, -norm);
        u[0] = subtract(u[0], alpha);
        var unorm: W = 0;
        for (u) |z| {
            unorm = if (trial) tri.trialHypot(unorm, tri.trialHypot(z.re, z.im)) else std.math.hypot(unorm, magnitude(z));
        }
        if (checked_wide and (!(unorm > 0) or !std.math.isFinite(unorm))) return .{ .status = .range_limit };
        const inverse = 1 / unorm;
        for (u) |*z| z.* = normalize(checked_wide, z.*, unorm, inverse);
        if (use_lower) {
            nativeLowerMatvec(h, u, y, n, k + 1);
        } else if (standard_native) {
            nativeMatvec(h, u, y, n, k + 1);
        } else {
            for (0..m) |i| {
                var value: Z = .{ .re = 0, .im = 0 };
                for (0..m) |j| {
                    value = add(value, product(h[k + 1 + i + (k + 1 + j) * n], u[j]));
                }
                y[i] = value;
            }
        }
        var dot: W = 0;
        for (0..m) |i| {
            dot += product(conjugate(u[i]), y[i]).re;
        }
        for (0..m) |i| {
            y[i] = subtract(y[i], scaled(u[i], dot));
        }
        if (use_lower) {
            nativeLowerUpdate(h, u, y, n, k + 1);
        } else if (trial) {
            // One Hermitian rank-two update determines both triangles.
            for (0..m) |j| {
                const column = k + 1 + j;
                const uy = conjugate(y[j]);
                const uu = conjugate(u[j]);
                for (j..m) |i| {
                    const row = k + 1 + i;
                    const at = row + column * n;
                    const lower = subtract(h[at], scaled(add(product(u[i], uy), product(y[i], uu)), 2));
                    if (i == j) {
                        h[at] = .{ .re = lower.re, .im = 0 };
                    } else {
                        h[at] = lower;
                        h[column + row * n] = conjugate(lower);
                    }
                }
            }
        } else if (W == f128 and paired_updates) {
            for (0..m) |j| {
                const column = k + 1 + j;
                const diagonal = column + column * n;
                h[diagonal] = subtract(h[diagonal], scaled(add(product(u[j], conjugate(y[j])), product(y[j], conjugate(u[j]))), 2));
                h[diagonal].im = 0;
                for (j + 1..m) |i| {
                    const row = k + 1 + i;
                    updateTrailingPair(&h[row + column * n], &h[column + row * n], u[i], y[i], u[j], y[j]);
                }
            }
        } else for (0..m) |j| for (0..m) |i| {
            const at = k + 1 + i + (k + 1 + j) * n;
            h[at] = subtract(h[at], scaled(add(product(u[i], conjugate(y[j])), product(y[i], conjugate(u[j]))), 2));
            if (i == j) h[at].im = 0;
        };
        if (checked_wide) {
            // Later steps only touch the trailing submatrix, so the
            // eliminated upper row can retain the normalized reflector.
            if (vectors) {
                for (u, k + 1..) |entry, j| h[k + j * n] = entry;
                present[k] = 1;
            }
        } else {
            for (0..n) |i| {
                var projection: Z = .{ .re = 0, .im = 0 };
                for (0..m) |j| {
                    projection = add(projection, product(q[i + (k + 1 + j) * n], u[j]));
                }
                for (0..m) |j| {
                    q[i + (k + 1 + j) * n] = subtract(q[i + (k + 1 + j) * n], scaled(product(projection, conjugate(u[j])), 2));
                }
            }
        }
        h[k + 1 + k * n] = if (lifted) scaled(alpha, 0x1p-600) else alpha;
        if (!checked_wide) h[k + (k + 1) * n] = conjugate(alpha);
        for (k + 2..n) |i| {
            h[i + k * n] = .{ .re = 0, .im = 0 };
            if (!checked_wide) h[k + i * n] = .{ .re = 0, .im = 0 };
        }
    }
    const d = real[0..n];
    const e = real[n..basis_start];
    const z = if (vectors) real[basis_start..basis_end] else &.{};
    var phase: Z = .{ .re = 1, .im = 0 };
    for (0..n) |j| {
        d[j] = @floatCast(h[j + j * n].re);
        if (j > 0) {
            const lower = h[j + (j - 1) * n];
            const mag = if (trial) tri.trialHypot(lower.re, lower.im) else magnitude(lower);
            if (checked_wide and !std.math.isFinite(mag)) return .{ .status = .range_limit };
            e[j - 1] = @floatCast(mag);
            if (vectors and mag != 0) {
                const unit = if (standard_native) nativePhase(lower, mag) else normalize(checked_wide, lower, mag, 1 / mag);
                phase = product(unit, phase);
            }
        }
        if (checked_wide) {
            if (vectors) q[j] = phase;
        } else for (0..n) |i| {
            q[i + j * n] = product(q[i + j * n], phase);
        }
    }
    const contract: tri.Contract = if (checked_wide) .checked_finite else .stev_ieee_v1;
    const view: @import("../../numerics/dense.zig").Matrix(R) = .{ .values = z, .row_count = n, .column_count = n, .leading_dimension = n };
    const result = if (standard_native)
        tri.solveNativeStandard(d, e, if (vectors) view else null, .{ .max_iterations = max_iterations })
    else if (trial)
        tri.solveNativeTrial(d, e, view, .{ .max_iterations = max_iterations })
    else
        tri.solveWithContract(R, d, e, view, .{ .max_iterations = max_iterations }, contract);
    if (checked_wide and vectors) {
        if (result.status != .converged) return result;
        const nearest_even = paired_updates and supportsNearestEvenProducts();
        const replayed = if (use_lower)
            replayNativeStandard(h, q, z, present, n)
        else if (trial and builtin.target.cpu.arch == .x86_64 and replay_lanes > 1 and n >= 96) done: {
            // Real QL has consumed the diagonal and subdiagonal. Reuse
            // the dead lower triangle so each reflector is contiguous.
            // The published problem diagonal/subdiagonal are restored below.
            for (present, 0..) |marker, k| {
                if (marker == 0) continue;
                for (k + 1..n) |row| h[row + k * n] = h[k + row * n];
            }
            break :done replayReflectors(h, q, z, present, n, false, true);
        } else if (W == f128 and nearest_even)
            replayReflectors(h, q, z, present, n, true, false)
        else
            replayReflectors(h, q, z, present, n, false, false);
        if (!replayed) {
            return .{ .status = .range_limit, .iterations = result.iterations };
        }
    } else if (!checked_wide) {
        for (0..n) |j| for (0..n) |i| {
            var value: Z = .{ .re = 0, .im = 0 };
            for (0..n) |k| {
                value = add(value, scaled(q[i + k * n], @as(W, z[k + j * n])));
            }
            h[i + j * n] = value;
        };
        @memcpy(q, h);
    }
    for (0..n) |j| {
        h[j + j * n] = .{ .re = d[j], .im = 0 };
        if (j + 1 < n) h[j + 1 + j * n] = .{ .re = e[j], .im = 0 };
    }
    return result;
}
