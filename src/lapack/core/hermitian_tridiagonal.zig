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
    return solveImpl(C, h, q, scratch, n, max_iterations, false);
}

const C128 = cx.scalar.ComplexF64;
const WideComplex = cx.WideComplex(C128);
const C64 = cx.scalar.ComplexF32;
const NativeComplex = cx.WideComplex(C64);

/// Binary64 trial with the same checked Householder and QL conventions.
pub fn solveNativeChecked(h: []NativeComplex, q: []NativeComplex, scratch: []NativeComplex, n: usize, max_iterations: ?usize) tri.Result {
    return solveImpl(C64, h, q, scratch, n, max_iterations, true);
}

/// Same borrowed squares as solve. On failure h, q and scratch are private
/// unfinished work. Keep the real tridiagonal and its basis in f128.
pub fn solveWideChecked(h: []WideComplex, q: []WideComplex, scratch: []WideComplex, n: usize, max_iterations: ?usize) tri.Result {
    return solveImpl(C128, h, q, scratch, n, max_iterations, true);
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

fn replayReflectors(h: anytype, q: anytype, z: anytype, present: anytype, n: usize, comptime nearest_even: bool, comptime packed_trial: bool) bool {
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

fn solveImpl(comptime C: type, h: []cx.WideComplex(C), q: []cx.WideComplex(C), scratch: []cx.WideComplex(C), n: usize, max_iterations: ?usize, comptime checked_wide: bool) tri.Result {
    const Z = cx.WideComplex(C);
    const W = cx.Wide(C);
    const R = if (checked_wide) W else cx.scalar.Real(C);
    const trial = checked_wide and W == f64;
    if (n == 0) return .{ .status = .converged };
    if (n == 1) {
        q[0] = .{ .re = 1, .im = 0 };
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
    const present: []R = if (checked_wide) real[basis_end..][0 .. n - 1] else &.{};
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
        const first = if (trial) tri.trialHypot(u[0].re, u[0].im) else magnitude(u[0]);
        const phase: Z = if (first == 0) .{ .re = 1, .im = 0 } else normalize(checked_wide, u[0], first, 1 / first);
        const alpha = scaled(phase, -norm);
        u[0] = subtract(u[0], alpha);
        var unorm: W = 0;
        for (u) |z| {
            unorm = if (trial) tri.trialHypot(unorm, tri.trialHypot(z.re, z.im)) else std.math.hypot(unorm, magnitude(z));
        }
        if (checked_wide and (!(unorm > 0) or !std.math.isFinite(unorm))) return .{ .status = .range_limit };
        const inverse = 1 / unorm;
        for (u) |*z| z.* = normalize(checked_wide, z.*, unorm, inverse);
        for (0..m) |i| {
            var value: Z = .{ .re = 0, .im = 0 };
            for (0..m) |j| {
                value = add(value, product(h[k + 1 + i + (k + 1 + j) * n], u[j]));
            }
            y[i] = value;
        }
        var dot: W = 0;
        for (0..m) |i| {
            dot += product(conjugate(u[i]), y[i]).re;
        }
        for (0..m) |i| {
            y[i] = subtract(y[i], scaled(u[i], dot));
        }
        if (trial) {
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
            for (u, k + 1..) |entry, j| h[k + j * n] = entry;
            present[k] = 1;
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
        h[k + 1 + k * n] = alpha;
        if (!checked_wide) h[k + (k + 1) * n] = conjugate(alpha);
        for (k + 2..n) |i| {
            h[i + k * n] = .{ .re = 0, .im = 0 };
            if (!checked_wide) h[k + i * n] = .{ .re = 0, .im = 0 };
        }
    }
    const d = real[0..n];
    const e = real[n..basis_start];
    const z = real[basis_start..basis_end];
    var phase: Z = .{ .re = 1, .im = 0 };
    for (0..n) |j| {
        d[j] = @floatCast(h[j + j * n].re);
        if (j > 0) {
            const lower = h[j + (j - 1) * n];
            const mag = if (trial) tri.trialHypot(lower.re, lower.im) else magnitude(lower);
            if (checked_wide and !std.math.isFinite(mag)) return .{ .status = .range_limit };
            e[j - 1] = @floatCast(mag);
            if (mag != 0) phase = product(normalize(checked_wide, lower, mag, 1 / mag), phase);
        }
        if (checked_wide) {
            q[j] = phase;
        } else for (0..n) |i| {
            q[i + j * n] = product(q[i + j * n], phase);
        }
    }
    const contract: tri.Contract = if (checked_wide) .checked_finite else .stev_ieee_v1;
    const view: @import("../../numerics/dense.zig").Matrix(R) = .{ .values = z, .row_count = n, .column_count = n, .leading_dimension = n };
    const result = if (trial)
        tri.solveNativeTrial(d, e, view, .{ .max_iterations = max_iterations })
    else
        tri.solveWithContract(R, d, e, view, .{ .max_iterations = max_iterations }, contract);
    if (checked_wide) {
        if (result.status != .converged) return result;
        const nearest_even = paired_updates and supportsNearestEvenProducts();
        const replayed = if (trial and builtin.target.cpu.arch == .x86_64 and replay_lanes > 1 and n >= 96) done: {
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
    } else {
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
