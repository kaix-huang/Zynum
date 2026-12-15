// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Bounded strict-complex leaf. Every lane is an independent output row.
const builtin = @import("builtin");
const scalar = @import("../shared/scalar.zig");
const indexing = @import("../shared/indexing.zig");
const basic = @import("../../kernels/shared/matrix_matrix/generic/basic.zig");
const BlasInt = scalar.BlasInt;
const ComplexF64 = scalar.ComplexF64;
const matIndex = indexing.matIndex;

pub const Task = struct {
    m: BlasInt,
    n: BlasInt,
    k: BlasInt,
    alpha: ComplexF64,
    a: [*]const ComplexF64,
    lda: BlasInt,
    b: [*]const ComplexF64,
    ldb: BlasInt,
    beta: ComplexF64,
    c: [*]ComplexF64,
    ldc: BlasInt,
};

pub inline fn negateImaginary(comptime T: type, value: T) T {
    const negated = -value;
    // Keep the conjugated operand separate from the rounded multiplication.
    // Moving this sign into the later subtraction changes directed rounding.
    if (comptime builtin.target.cpu.arch == .x86_64) {
        return asm volatile (""
            : [out] "=x" (-> T),
            : [in] "0" (negated),
        );
    }
    const ordered: *const volatile T = &negated;
    return ordered.*;
}

pub const Packet = struct {
    task: *const Task,
    is_tn: bool,
    rows: BlasInt = 0,
};

fn Kernel(comptime lanes: comptime_int) type {
    return struct {
        const Packed = basic.CompactComplex(ComplexF64, lanes, true);
        const Block = Packed.Block;

        inline fn splat(x: ComplexF64) Block {
            return .{ .re = @splat(x.re), .im = @splat(x.im) };
        }

        inline fn multiply(a: Block, b: Block) Block {
            return .{
                .re = a.re * b.re - a.im * b.im,
                .im = a.re * b.im + a.im * b.re,
            };
        }

        inline fn add(a: Block, b: Block) Block {
            return .{ .re = a.re + b.re, .im = a.im + b.im };
        }

        inline fn left(comptime is_tn: bool, task: Task, i: usize, p: usize) Block {
            if (comptime !is_tn) return Packed.load(task.a, task.lda, i, p);
            var values: Block = undefined;
            inline for (0..lanes) |lane| {
                const value = task.a[matIndex(task.lda, p, i + lane)];
                values.re[lane] = value.re;
                values.im[lane] = value.im;
            }
            return values;
        }

        inline fn right(comptime is_tn: bool, task: Task, j: usize, p: usize) Block {
            if (comptime is_tn) return splat(task.b[matIndex(task.ldb, p, j)]);
            const value = task.b[matIndex(task.ldb, j, p)];
            return splat(.{ .re = value.re, .im = negateImaginary(f64, value.im) });
        }

        noinline fn columns(comptime is_tn: bool, comptime count: usize, task: Task, rows: usize, j: usize) void {
            const alpha = splat(task.alpha);
            const beta = splat(task.beta);
            const read_c = !scalar.isZero(ComplexF64, task.beta);
            const zero: Block = .{ .re = @splat(0), .im = @splat(0) };
            const k = indexing.toUsize(task.k);
            var i: usize = 0;
            while (i < rows) : (i += lanes) {
                var sums: [count]Block = @splat(zero);
                for (0..k) |p| {
                    const a = left(is_tn, task, i, p);
                    inline for (0..count) |col| {
                        sums[col] = add(sums[col], multiply(a, right(is_tn, task, j + col, p)));
                    }
                }
                inline for (0..count) |col| {
                    const product = multiply(alpha, sums[col]);
                    const previous = if (read_c) multiply(beta, Packed.load(task.c, task.ldc, i, j + col)) else zero;
                    Packed.store(task.c, task.ldc, i, j + col, add(product, previous));
                }
            }
        }
    };
}

// Bound every component before issuing arithmetic in a wider lane layout.
// Without this proof, instruction selection may propagate a different NaN
// payload when both operands are NaNs. With magnitudes below 2^320, each
// complex component product is bounded by 2^641. Even at i32-max K the
// ordered sum is below 2^673, including rounding. Complex alpha scaling
// and the beta contribution then stay below 2^996.
const magnitude_mask: u64 = 0x7fff_ffff_ffff_ffff;
const component_limit: u64 = @bitCast(@as(f64, 0x1p320));

inline fn bounded(value: ComplexF64) bool {
    return @as(u64, @bitCast(value.re)) & magnitude_mask < component_limit and
        @as(u64, @bitCast(value.im)) & magnitude_mask < component_limit;
}

fn rowsBounded(comptime lanes: comptime_int, pointer: [*]const ComplexF64, length: usize) bool {
    const V = @Vector(lanes, u64);
    const components_per_cell = @sizeOf(ComplexF64) / @sizeOf(u64);
    const cells = lanes / components_per_cell;
    const magnitude: V = @splat(magnitude_mask);
    const limit: V = @splat(component_limit);
    var row: usize = 0;
    while (length - row >= cells) : (row += cells) {
        const words: *align(@alignOf(ComplexF64)) const V = @ptrCast(pointer + row);
        if (@reduce(.Or, words.* & magnitude >= limit)) return false;
    }
    while (row < length) : (row += 1) {
        if (!bounded(pointer[row])) return false;
    }
    return true;
}

fn matrixBounded(comptime lanes: comptime_int, values: [*]const ComplexF64, rows: usize, cols: usize, ld: BlasInt) bool {
    if (rows == indexing.toUsize(ld)) return rowsBounded(lanes, values, rows * cols);
    for (0..cols) |col| {
        if (!rowsBounded(lanes, values + matIndex(ld, 0, col), rows)) return false;
    }
    return true;
}

pub fn canUseWide(comptime lanes: comptime_int, comptime is_tn: bool, task: Task, rows: usize) bool {
    if (!bounded(task.alpha) or !bounded(task.beta)) return false;
    const k = indexing.toUsize(task.k);
    const n = indexing.toUsize(task.n);
    if (comptime is_tn) {
        if (!matrixBounded(lanes, task.a, k, rows, task.lda) or !matrixBounded(lanes, task.b, k, n, task.ldb)) return false;
    } else {
        if (!matrixBounded(lanes, task.a, rows, k, task.lda) or !matrixBounded(lanes, task.b, n, k, task.ldb)) return false;
    }
    return scalar.isZero(ComplexF64, task.beta) or matrixBounded(lanes, task.c, rows, n, task.ldc);
}

pub fn run(comptime lanes: comptime_int, comptime is_tn: bool, packet: *Packet) void {
    const task = packet.task.*;
    const m = indexing.toUsize(task.m);
    const n = indexing.toUsize(task.n);
    const rows = m - m % lanes;
    if (rows == 0 or !canUseWide(lanes, is_tn, task, rows)) return;
    const Vector = Kernel(lanes);
    var j: usize = 0;
    while (n - j >= 4) : (j += 4) Vector.columns(is_tn, 4, task, rows, j);
    if (n - j >= 2) {
        Vector.columns(is_tn, 2, task, rows, j);
        j += 2;
    }
    if (j < n) Vector.columns(is_tn, 1, task, rows, j);
    packet.rows = @intCast(rows);
}
