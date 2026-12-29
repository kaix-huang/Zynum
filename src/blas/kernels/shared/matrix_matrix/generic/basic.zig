// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Parameterized portable GEMM micro-kernels.
//!
//! These are the base no-pack kernels used for tiny, odd, and fallback shapes.
//! Architecture-specific modules provide stronger packed or matrix-extension
//! candidates, but they share the same task contract and planner descriptors.

const epilogue = @import("../epilogue.zig");
const gemm_task = @import("../task.zig");
const scalar = @import("../../../../core/shared/scalar.zig");

const matIndex = gemm_task.matIndex;
const BlasInt = gemm_task.BlasInt;
pub const CompactC32 = CompactComplex(scalar.ComplexF32, 4, false);
pub const CompactC64 = CompactComplex(scalar.ComplexF64, 2, false);

pub const Config = struct {
    vector_lanes: comptime_int,
    tile_n: comptime_int,
    k_unroll: comptime_int = 1,
};

fn WideLanes(comptime T: type) comptime_int {
    if (T == f32) return 8;
    if (T == f64) return 4;
    @compileError("wide GEMM vector lanes support f32 and f64");
}

inline fn loadVec(comptime T: type, comptime lanes: comptime_int, ptr: [*]const T, ld: gemm_task.BlasInt, row: usize, col: usize) @Vector(lanes, T) {
    var out: @Vector(lanes, T) = undefined;
    inline for (0..lanes) |lane| {
        out[lane] = ptr[matIndex(ld, row + lane, col)];
    }
    return out;
}

inline fn storeVec(comptime T: type, comptime lanes: comptime_int, ptr: [*]T, ld: gemm_task.BlasInt, row: usize, col: usize, value: @Vector(lanes, T)) void {
    inline for (0..lanes) |lane| {
        ptr[matIndex(ld, row + lane, col)] = value[lane];
    }
}

inline fn oldVec(comptime T: type, comptime lanes: comptime_int, task: gemm_task.Task(T), row: usize, col: usize) @Vector(lanes, T) {
    if (task.beta == 0) return @splat(0);
    return loadVec(T, lanes, task.c, task.ldc, row, col);
}

inline fn applyScalar(comptime T: type, task: gemm_task.Task(T), acc: T, row: usize, col: usize) T {
    return epilogue.applyTaskScalar(T, task, acc, row, col);
}

inline fn writeScalarEpilogue(comptime T: type, task: gemm_task.Task(T), comptime direct_store: bool, row: usize, col: usize, acc: T) void {
    task.c[matIndex(task.ldc, row, col)] = if (comptime direct_store) acc else applyScalar(T, task, acc, row, col);
}

fn kernelVec(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), row: usize, col: usize) void {
    const V = @Vector(cfg.vector_lanes, T);
    const zero: V = @splat(0);
    var acc: [cfg.tile_n]V = @splat(zero);

    var p: usize = 0;
    while (p + cfg.k_unroll <= task.k) : (p += cfg.k_unroll) {
        inline for (0..cfg.k_unroll) |u| {
            const av = loadVec(T, cfg.vector_lanes, task.a, task.lda, row, p + u);
            inline for (0..cfg.tile_n) |n_lane| {
                const bv: V = @splat(task.b[matIndex(task.ldb, p + u, col + n_lane)]);
                acc[n_lane] = @mulAdd(V, av, bv, acc[n_lane]);
            }
        }
    }
    while (p < task.k) : (p += 1) {
        const av = loadVec(T, cfg.vector_lanes, task.a, task.lda, row, p);
        inline for (0..cfg.tile_n) |n_lane| {
            const bv: V = @splat(task.b[matIndex(task.ldb, p, col + n_lane)]);
            acc[n_lane] = @mulAdd(V, av, bv, acc[n_lane]);
        }
    }

    inline for (0..cfg.tile_n) |n_lane| {
        const out = if (comptime direct_store)
            acc[n_lane]
        else
            epilogue.applyVector(T, cfg.vector_lanes, task.alpha, task.beta, acc[n_lane], oldVec(T, cfg.vector_lanes, task, row, col + n_lane));
        storeVec(T, cfg.vector_lanes, task.c, task.ldc, row, col + n_lane, out);
    }
}

fn kernelScalarRows(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), row_start: usize, col: usize) void {
    var row = row_start;
    while (row < task.m) : (row += 1) {
        var acc: [cfg.tile_n]T = @splat(0);
        var p: usize = 0;
        while (p + cfg.k_unroll <= task.k) : (p += cfg.k_unroll) {
            inline for (0..cfg.k_unroll) |u| {
                const av = task.a[matIndex(task.lda, row, p + u)];
                inline for (0..cfg.tile_n) |n_lane| {
                    acc[n_lane] = @mulAdd(T, av, task.b[matIndex(task.ldb, p + u, col + n_lane)], acc[n_lane]);
                }
            }
        }
        while (p < task.k) : (p += 1) {
            const av = task.a[matIndex(task.lda, row, p)];
            inline for (0..cfg.tile_n) |n_lane| {
                acc[n_lane] = @mulAdd(T, av, task.b[matIndex(task.ldb, p, col + n_lane)], acc[n_lane]);
            }
        }
        inline for (0..cfg.tile_n) |n_lane| {
            writeScalarEpilogue(T, task, direct_store, row, col + n_lane, acc[n_lane]);
        }
    }
}

fn kernelScalarTailColumns(comptime T: type, comptime direct_store: bool, task: gemm_task.Task(T), col: usize) void {
    var j = col;
    while (j < task.n1) : (j += 1) {
        var row: usize = 0;
        while (row < task.m) : (row += 1) {
            var acc: T = 0;
            for (0..task.k) |p| {
                acc = @mulAdd(T, task.a[matIndex(task.lda, row, p)], task.b[matIndex(task.ldb, p, j)], acc);
            }
            writeScalarEpilogue(T, task, direct_store, row, j, acc);
        }
    }
}

fn dotContiguous(comptime T: type, comptime lanes: comptime_int, a: [*]const T, b: [*]const T, len: usize) T {
    const V = @Vector(lanes, T);
    var acc: V = @splat(0);
    var p: usize = 0;
    while (p + lanes <= len) : (p += lanes) {
        const av = @as(*align(1) const V, @ptrCast(a + p)).*;
        const bv = @as(*align(1) const V, @ptrCast(b + p)).*;
        acc = @mulAdd(V, av, bv, acc);
    }

    var sum: T = @reduce(.Add, acc);
    while (p < len) : (p += 1) {
        sum = @mulAdd(T, a[p], b[p], sum);
    }
    return sum;
}

fn dotStridedA(comptime T: type, a: [*]const T, lda: gemm_task.BlasInt, b: [*]const T, len: usize) T {
    var acc: T = 0;
    var p: usize = 0;
    while (p < len) : (p += 1) {
        acc = @mulAdd(T, a[matIndex(lda, 0, p)], b[p], acc);
    }
    return acc;
}

fn rowVectorColumnsImpl(comptime T: type, comptime direct_store: bool, task: gemm_task.Task(T)) void {
    const lanes = WideLanes(T);
    const a_contiguous = gemm_task.toUsize(task.lda) == 1;
    var j = task.n0;
    while (j < task.n1) : (j += 1) {
        const b_col = task.b + matIndex(task.ldb, 0, j);
        const acc = if (a_contiguous)
            dotContiguous(T, lanes, task.a, b_col, task.k)
        else
            dotStridedA(T, task.a, task.lda, b_col, task.k);
        writeScalarEpilogue(T, task, direct_store, 0, j, acc);
    }
}

pub fn rowVectorColumns(comptime T: type, task: gemm_task.Task(T)) void {
    if (task.alpha == 1 and task.beta == 0) return rowVectorColumnsImpl(T, true, task);
    return rowVectorColumnsImpl(T, false, task);
}

fn noTransRealImpl(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T)) void {
    var col = task.n0;
    while (col + cfg.tile_n <= task.n1) : (col += cfg.tile_n) {
        var row: usize = 0;
        while (row + cfg.vector_lanes <= task.m) : (row += cfg.vector_lanes) {
            kernelVec(T, cfg, direct_store, task, row, col);
        }
        kernelScalarRows(T, cfg, direct_store, task, row, col);
    }
    kernelScalarTailColumns(T, direct_store, task, col);
}

pub fn noTransReal(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T)) void {
    if (task.alpha == 1 and task.beta == 0) return noTransRealImpl(T, cfg, true, task);
    return noTransRealImpl(T, cfg, false, task);
}

pub fn f32x4x1(task: gemm_task.Task(f32)) void {
    noTransReal(f32, .{ .vector_lanes = 4, .tile_n = 1, .k_unroll = 4 }, task);
}

pub fn f32x8x1(task: gemm_task.Task(f32)) void {
    noTransReal(f32, .{ .vector_lanes = 8, .tile_n = 1, .k_unroll = 4 }, task);
}

pub fn f32x4x4(task: gemm_task.Task(f32)) void {
    noTransReal(f32, .{ .vector_lanes = 4, .tile_n = 4, .k_unroll = 4 }, task);
}

pub fn f32x4x8(task: gemm_task.Task(f32)) void {
    noTransReal(f32, .{ .vector_lanes = 4, .tile_n = 8, .k_unroll = 4 }, task);
}

pub fn f64x2x1(task: gemm_task.Task(f64)) void {
    noTransReal(f64, .{ .vector_lanes = 2, .tile_n = 1, .k_unroll = 4 }, task);
}

pub fn f64x4x1(task: gemm_task.Task(f64)) void {
    noTransReal(f64, .{ .vector_lanes = 4, .tile_n = 1, .k_unroll = 4 }, task);
}

pub fn f64x2x4(task: gemm_task.Task(f64)) void {
    noTransReal(f64, .{ .vector_lanes = 2, .tile_n = 4, .k_unroll = 4 }, task);
}

pub fn f64x2x6(task: gemm_task.Task(f64)) void {
    noTransReal(f64, .{ .vector_lanes = 2, .tile_n = 6, .k_unroll = 4 }, task);
}

const F64Pair = @Vector(2, f64);
const F64Block = [4][4]F64Pair;

inline fn accumulateF64Block(task: gemm_task.Task(f64), row: usize, column: usize, k: usize, accumulators: *F64Block) void {
    var a: [4]F64Pair = undefined;
    inline for (0..4) |group| a[group] = loadVec(f64, 2, task.a, task.lda, row + 2 * group, k);
    inline for (0..4) |j| {
        const b: F64Pair = @splat(task.b[matIndex(task.ldb, k, column + j)]);
        inline for (0..4) |group| accumulators[j][group] = @mulAdd(F64Pair, a[group], b, accumulators[j][group]);
    }
}

fn f64x8x4Impl(comptime direct_store: bool, task: gemm_task.Task(f64)) void {
    const tail_cfg: Config = .{ .vector_lanes = 2, .tile_n = 4, .k_unroll = 2 };
    var column = task.n0;
    while (column + 4 <= task.n1) : (column += 4) {
        var row: usize = 0;
        while (row + 8 <= task.m) : (row += 8) {
            var sums: F64Block = @splat(@splat(@splat(0)));
            var k: usize = 0;
            while (k + 2 <= task.k) : (k += 2) {
                accumulateF64Block(task, row, column, k, &sums);
                accumulateF64Block(task, row, column, k + 1, &sums);
            }
            if (k < task.k) accumulateF64Block(task, row, column, k, &sums);
            inline for (0..4) |j| {
                inline for (0..4) |group| {
                    const i = row + 2 * group;
                    const out = if (comptime direct_store)
                        sums[j][group]
                    else
                        epilogue.applyVector(f64, 2, task.alpha, task.beta, sums[j][group], oldVec(f64, 2, task, i, column + j));
                    storeVec(f64, 2, task.c, task.ldc, i, column + j, out);
                }
            }
        }
        while (row + 2 <= task.m) : (row += 2) kernelVec(f64, tail_cfg, direct_store, task, row, column);
        kernelScalarRows(f64, tail_cfg, direct_store, task, row, column);
    }
    kernelScalarTailColumns(f64, direct_store, task, column);
}

/// Eight rows by four columns, with ascending-K fused accumulation for each
/// binary64 result. The task retains its original buffers and needs no pack.
pub fn f64x8x4(task: gemm_task.Task(f64)) void {
    if (task.alpha == 1 and task.beta == 0) return f64x8x4Impl(true, task);
    return f64x8x4Impl(false, task);
}

const SkinnyArithmetic = enum { gemm, accumulate_fused, accumulate_separate };

inline fn skinnyUpdate(comptime mode: SkinnyArithmetic, comptime V: type, a: V, b: V, sum: V) V {
    @setFloatMode(.strict);
    if (mode == .accumulate_separate) return sum + a * b;
    return @mulAdd(V, a, b, sum);
}

// A narrow output keeps all B columns in a single register tile. Each
// vector lane belongs to a separate output, never to a separate K term.
inline fn f64SkinnyStep(comptime mode: SkinnyArithmetic, comptime lanes: usize, comptime groups: usize, comptime columns: usize, task: gemm_task.Task(f64), row: usize, k: usize, sums: *[columns][groups]@Vector(lanes, f64)) void {
    const V = @Vector(lanes, f64);
    var left: [groups]V = undefined;
    inline for (0..groups) |g| {
        const ptr: *align(@alignOf(f64)) const V = @ptrCast(task.a + matIndex(task.lda, row + g * lanes, k));
        left[g] = ptr.*;
    }
    inline for (0..columns) |j| {
        const right: V = @splat(task.b[matIndex(task.ldb, k, task.n0 + j)]);
        inline for (0..groups) |g| sums[j][g] = skinnyUpdate(mode, V, left[g], right, sums[j][g]);
    }
}

// Adjacent K values share one contiguous coefficient pair. Keeping both
// wave vectors live lets the Arm lane FMA consume each pair without
// two separate broadcasts, while each output retains its original order.
inline fn f64SkinnyPair(comptime mode: SkinnyArithmetic, comptime groups: usize, comptime columns: usize, task: gemm_task.Task(f64), row: usize, k: usize, sums: *[columns][groups]@Vector(2, f64)) void {
    const V = @Vector(2, f64);
    var first: [groups]V = undefined;
    var second: [groups]V = undefined;
    inline for (0..groups) |g| {
        const a: *align(@alignOf(f64)) const V = @ptrCast(task.a + matIndex(task.lda, row + g * 2, k));
        const b: *align(@alignOf(f64)) const V = @ptrCast(task.a + matIndex(task.lda, row + g * 2, k + 1));
        first[g] = a.*;
        second[g] = b.*;
    }
    inline for (0..columns) |j| {
        const ptr: *align(@alignOf(f64)) const V = @ptrCast(task.b + matIndex(task.ldb, k, task.n0 + j));
        const pair = ptr.*;
        inline for (0..groups) |g| {
            sums[j][g] = skinnyUpdate(mode, V, first[g], @splat(pair[0]), sums[j][g]);
            sums[j][g] = skinnyUpdate(mode, V, second[g], @splat(pair[1]), sums[j][g]);
        }
    }
}

fn f64SkinnyRows(comptime mode: SkinnyArithmetic, comptime lanes: usize, comptime groups: usize, comptime columns: usize, comptime direct_store: bool, task: gemm_task.Task(f64), start: usize) usize {
    var row = start;
    while (row + lanes * groups <= task.m) : (row += lanes * groups) {
        const V = @Vector(lanes, f64);
        var sums: [columns][groups]V = @splat(@splat(@splat(0)));
        if (mode != .gemm and task.beta == 1) {
            inline for (0..columns) |j| inline for (0..groups) |g| {
                const ptr: *align(@alignOf(f64)) const V = @ptrCast(task.c + matIndex(task.ldc, row + g * lanes, task.n0 + j));
                sums[j][g] = ptr.*;
            };
        }
        var k: usize = 0;
        while (k + 2 <= task.k) : (k += 2) {
            if (comptime lanes == 2 and @import("builtin").target.cpu.arch == .aarch64) {
                f64SkinnyPair(mode, groups, columns, task, row, k, &sums);
            } else {
                f64SkinnyStep(mode, lanes, groups, columns, task, row, k, &sums);
                f64SkinnyStep(mode, lanes, groups, columns, task, row, k + 1, &sums);
            }
        }
        if (k < task.k) f64SkinnyStep(mode, lanes, groups, columns, task, row, k, &sums);
        inline for (0..columns) |j| {
            inline for (0..groups) |g| {
                const i = row + g * lanes;
                const c = task.n0 + j;
                const ptr: *align(@alignOf(f64)) V = @ptrCast(task.c + matIndex(task.ldc, i, c));
                if (comptime direct_store) {
                    ptr.* = sums[j][g];
                } else {
                    const old = if (task.beta == 0) @as(V, @splat(0)) else ptr.*;
                    ptr.* = epilogue.applyVector(f64, lanes, task.alpha, task.beta, sums[j][g], old);
                }
            }
        }
    }
    return row;
}

fn f64SkinnyImpl(comptime mode: SkinnyArithmetic, comptime lanes: usize, comptime columns: usize, comptime direct_store: bool, comptime vector_tails: bool, task: gemm_task.Task(f64)) void {
    // With all eight output columns, a third AVX-512 row group spills
    // accumulators across the unrolled K loop.
    const groups = if (lanes == 4 or columns == 8) 2 else if (columns <= 6) 4 else 3;
    var row = f64SkinnyRows(mode, lanes, groups, columns, direct_store, task, 0);
    row = f64SkinnyRows(mode, lanes, 1, columns, direct_store, task, row);
    if (comptime vector_tails) {
        if (comptime lanes == 8) row = f64SkinnyRows(mode, 4, 1, columns, direct_store, task, row);
        row = f64SkinnyRows(mode, 2, 1, columns, direct_store, task, row);
    }
    if (mode == .gemm) {
        kernelScalarRows(f64, .{ .vector_lanes = lanes, .tile_n = columns, .k_unroll = 2 }, direct_store, task, row, task.n0);
    } else {
        _ = f64SkinnyRows(mode, 1, 1, columns, true, task, row);
    }
}

fn f64SkinnyTile(comptime mode: SkinnyArithmetic, comptime lanes: usize, comptime vector_tails: bool, task: gemm_task.Task(f64)) void {
    switch (task.n1 - task.n0) {
        inline 1...8 => |columns| {
            if (mode != .gemm or (task.alpha == 1 and task.beta == 0))
                return f64SkinnyImpl(mode, lanes, columns, true, vector_tails, task);
            return f64SkinnyImpl(mode, lanes, columns, false, vector_tails, task);
        },
        else => unreachable,
    }
}

// Visit every narrow register tile on the same row panel. At K=16 a
// 192-row wave panel is 24 KiB and can be reused from the private cache.
// The panel height is a multiple of the existing 16/24/32-row tiles.
// Only borrowed A and C pointers advance; B, leading dimensions and
// ascending-K arithmetic retain their original meanings.
pub fn f64TallNN(comptime lanes: usize, task: gemm_task.Task(f64)) void {
    f64TallNNImpl(.gemm, lanes, 16, task);
}

pub fn f64TallNNAccumulate(comptime lanes: usize, task: gemm_task.Task(f64)) void {
    switch (task.ordered_f64) {
        .accumulate_nn_fused => f64TallNNImpl(.accumulate_fused, lanes, 16, task),
        .accumulate_nn_separate => f64TallNNImpl(.accumulate_separate, lanes, 16, task),
        else => unreachable,
    }
}

/// Short contractions on register-constrained CPUs can split the assigned
/// columns evenly to keep all accumulators and input vectors in registers.
pub fn f64TallNNBalanced(comptime lanes: usize, comptime max_columns: usize, task: gemm_task.Task(f64)) void {
    f64TallNNImpl(.gemm, lanes, max_columns, task);
}

fn f64TallNNImpl(comptime mode: SkinnyArithmetic, comptime lanes: usize, comptime max_columns: usize, task: gemm_task.Task(f64)) void {
    const rows_per_panel = 192;
    const panel_width = if (comptime max_columns == 16) 16 else blk: {
        const columns = task.n1 - task.n0;
        if (columns == 0) return;
        break :blk @divCeil(columns, @divCeil(columns, max_columns));
    };
    var row: usize = 0;
    while (row < task.m) {
        var panel = task;
        panel.m = @min(rows_per_panel, task.m - row);
        panel.a = task.a + row;
        panel.c = task.c + row;
        while (panel.n0 < task.n1) {
            panel.n1 = panel.n0 + @min(panel_width, task.n1 - panel.n0);
            f64SkinnyMode(mode, lanes, panel);
            panel.n0 = panel.n1;
        }
        row += panel.m;
    }
}

/// Ordered F64 contraction for an admitted task with at most 16 columns.
/// Split wider tasks into two balanced register tiles. The original
/// storage, epilogue and one provider submission are retained.
pub fn f64Skinny(comptime lanes: usize, task: gemm_task.Task(f64)) void {
    f64SkinnyMode(.gemm, lanes, task);
}

fn f64SkinnyMode(comptime mode: SkinnyArithmetic, comptime lanes: usize, task: gemm_task.Task(f64)) void {
    const width = task.n1 - task.n0;
    if (width <= 8) return f64SkinnyTile(mode, lanes, false, task);
    var first = task;
    first.n1 = task.n0 + @divCeil(width, 2);
    var second = task;
    second.n0 = first.n1;
    f64SkinnyTile(mode, lanes, false, first);
    f64SkinnyTile(mode, lanes, false, second);
}

// Different vector widths can select a different NaN payload for the
// same FMA. Inspect only the logical entries, never the leading-dimension
// padding or an output whose previous value is not an operand.
fn finitePanel(data: [*]const f64, ld: BlasInt, rows: usize, columns: usize) bool {
    const allFinite = scalar.allFinite;
    if (ld == rows) return allFinite(f64, data[0 .. rows * columns]);
    for (0..columns) |j| {
        const column = data + matIndex(ld, 0, j);
        if (!allFinite(f64, column[0..rows])) return false;
    }
    return true;
}

pub fn finiteRegisterPanel(task: gemm_task.Task(f64)) bool {
    const columns = task.n1 - task.n0;
    const std = @import("std");
    if (!std.math.isFinite(task.alpha) or !std.math.isFinite(task.beta)) return false;
    return finitePanel(task.a, task.lda, task.m, task.k) and
        finitePanel(task.b + matIndex(task.ldb, 0, task.n0), task.ldb, task.k, columns) and
        (task.beta == 0 or finitePanel(task.c + matIndex(task.ldc, 0, task.n0), task.ldc, task.m, columns));
}

/// Run register tiles directly on NN storage, including compact inputs
/// already materialized by a checked transpose.
pub fn f64WidePanel(comptime lanes: usize, comptime width: usize, task: gemm_task.Task(f64)) void {
    var sub = task;
    while (sub.n0 < task.n1) : (sub.n0 = sub.n1) {
        sub.n1 = sub.n0 + @min(width, task.n1 - sub.n0);
        f64SkinnyTile(.gemm, lanes, true, sub);
    }
}

/// A checked TN or NT task has compact NN storage after its packing phase.
pub fn f64SkinnyTransposed(comptime lanes: usize, task: gemm_task.Task(f64)) void {
    return f64SkinnyTile(.gemm, lanes, true, task);
}

/// No-pack column-major complex GEMM. A full block accumulates each
/// component in ascending contraction order with two fused updates per step.
/// Preserve scalar multiplication and addition for the remaining rows.
pub fn CompactComplex(comptime T: type, comptime lanes: comptime_int, comptime packed_io: bool) type {
    const Real = scalar.Real(T);
    const V = @Vector(lanes, Real);
    if (packed_io and (@sizeOf(T) != 2 * @sizeOf(Real) or @offsetOf(T, "re") != 0 or @offsetOf(T, "im") != @sizeOf(Real)))
        @compileError("packed complex access requires consecutive real and imaginary components");
    return struct {
        pub const Block = struct {
            re: V,
            im: V,
        };

        fn unpackMask(comptime plane: comptime_int) @Vector(lanes, i32) {
            comptime var mask: @Vector(lanes, i32) = undefined;
            inline for (0..lanes) |lane| {
                const index = 2 * lane + plane;
                mask[lane] = if (index < lanes) @as(i32, index) else ~@as(i32, index - lanes);
            }
            return mask;
        }

        fn packMask(comptime half: comptime_int) @Vector(lanes, i32) {
            comptime var mask: @Vector(lanes, i32) = undefined;
            inline for (0..lanes) |lane| {
                const row: i32 = half * (lanes / 2) + lane / 2;
                mask[lane] = if (lane % 2 == 0) row else ~row;
            }
            return mask;
        }

        pub inline fn load(ptr: [*]const T, ld: BlasInt, row: usize, col: usize) Block {
            if (comptime packed_io) {
                const index = matIndex(ld, row, col);
                const first: *align(@alignOf(T)) const V = @ptrCast(ptr + index);
                const second: *align(@alignOf(T)) const V = @ptrCast(ptr + index + lanes / 2);
                const lo = first.*;
                const hi = second.*;
                return .{
                    .re = @shuffle(Real, lo, hi, unpackMask(0)),
                    .im = @shuffle(Real, lo, hi, unpackMask(1)),
                };
            }
            var block: Block = undefined;
            inline for (0..lanes) |lane| {
                const value = ptr[matIndex(ld, row + lane, col)];
                block.re[lane] = value.re;
                block.im[lane] = value.im;
            }
            return block;
        }

        pub inline fn store(ptr: [*]T, ld: BlasInt, row: usize, col: usize, block: Block) void {
            if (comptime packed_io) {
                const index = matIndex(ld, row, col);
                const first: *align(@alignOf(T)) V = @ptrCast(ptr + index);
                const second: *align(@alignOf(T)) V = @ptrCast(ptr + index + lanes / 2);
                first.* = @shuffle(Real, block.re, block.im, packMask(0));
                second.* = @shuffle(Real, block.re, block.im, packMask(1));
                return;
            }
            inline for (0..lanes) |lane| {
                ptr[matIndex(ld, row + lane, col)] = .{ .re = block.re[lane], .im = block.im[lane] };
            }
        }

        pub inline fn finish(alpha: T, beta: T, c: [*]const T, ldc: BlasInt, row: usize, col: usize, sum: Block) Block {
            var out = sum;
            if (!scalar.isOne(T, alpha)) {
                out = .{
                    .re = sum.re * @as(V, @splat(alpha.re)) - sum.im * @as(V, @splat(alpha.im)),
                    .im = sum.re * @as(V, @splat(alpha.im)) + sum.im * @as(V, @splat(alpha.re)),
                };
            }
            if (!scalar.isZero(T, beta)) {
                const old = load(c, ldc, row, col);
                out.re += old.re * @as(V, @splat(beta.re)) - old.im * @as(V, @splat(beta.im));
                out.im += old.re * @as(V, @splat(beta.im)) + old.im * @as(V, @splat(beta.re));
            }
            return out;
        }

        fn vectorRows(comptime blocks: comptime_int, comptime tile_n: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt, row: usize, col: usize) void {
            const zero_vec: V = @splat(0);
            const empty: [tile_n]Block = @splat(.{ .re = zero_vec, .im = zero_vec });
            var sums: [blocks][tile_n]Block = @splat(empty);

            for (0..k) |p| {
                var a_block: [blocks]Block = undefined;
                inline for (0..blocks) |block| {
                    a_block[block] = load(a, lda, row + block * lanes, p);
                }
                inline for (0..tile_n) |local_col| {
                    const bv = b[matIndex(ldb, p, col + local_col)];
                    const br: V = @splat(bv.re);
                    const bi: V = @splat(bv.im);
                    inline for (0..blocks) |block| {
                        const av = a_block[block];
                        const sum = &sums[block][local_col];
                        sum.re = @mulAdd(V, av.re, br, sum.re);
                        sum.re = @mulAdd(V, -av.im, bi, sum.re);
                        sum.im = @mulAdd(V, av.re, bi, sum.im);
                        sum.im = @mulAdd(V, av.im, br, sum.im);
                    }
                }
            }

            inline for (0..blocks) |block| {
                const next_row = row + block * lanes;
                inline for (0..tile_n) |local_col| {
                    const sum = sums[block][local_col];
                    const out = if (scalar.isOne(T, alpha) and scalar.isZero(T, beta)) sum else finish(alpha, beta, c, ldc, next_row, col + local_col, sum);
                    store(c, ldc, next_row, col + local_col, out);
                }
            }
        }

        fn tailRows(comptime tile_n: usize, m: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt, first_row: usize, col: usize) void {
            for (first_row..m) |row| {
                inline for (0..tile_n) |local_col| {
                    var sum = scalar.zero(T);
                    for (0..k) |p| {
                        sum = scalar.add(T, sum, scalar.mul(T, a[matIndex(lda, row, p)], b[matIndex(ldb, p, col + local_col)]));
                    }
                    const destination = matIndex(ldc, row, col + local_col);
                    const old = if (scalar.isZero(T, beta)) scalar.zero(T) else scalar.mul(T, beta, c[destination]);
                    c[destination] = scalar.add(T, scalar.mul(T, alpha, sum), old);
                }
            }
        }

        inline fn columns(comptime width: comptime_int, comptime tile_n: usize, m: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt, col: usize) void {
            var row: usize = 0;
            if (comptime width > lanes) {
                const Wide = CompactComplex(T, width, true);
                if (comptime width * @sizeOf(Real) == 64 and tile_n == 4) {
                    while (row + 2 * width <= m) : (row += 2 * width)
                        Wide.vectorRows(2, tile_n, k, alpha, a, lda, b, ldb, beta, c, ldc, row, col);
                }
                while (row + width <= m) : (row += width)
                    Wide.vectorRows(1, tile_n, k, alpha, a, lda, b, ldb, beta, c, ldc, row, col);
            }
            while (row + lanes <= m) : (row += lanes)
                vectorRows(1, tile_n, k, alpha, a, lda, b, ldb, beta, c, ldc, row, col);
            if (row < m) tailRows(tile_n, m, k, alpha, a, lda, b, ldb, beta, c, ldc, row, col);
        }

        pub fn product(m: usize, n: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
            productWithWidth(lanes, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }

        pub fn productWithWidth(comptime width: comptime_int, m: usize, n: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
            if (width < lanes or width % lanes != 0) @compileError("wide block must contain whole narrow blocks");
            var col: usize = 0;
            while (col + 4 <= n) : (col += 4)
                columns(width, 4, m, k, alpha, a, lda, b, ldb, beta, c, ldc, col);
            switch (n - col) {
                0 => {},
                inline 1...3 => |remaining| columns(width, remaining, m, k, alpha, a, lda, b, ldb, beta, c, ldc, col),
                else => unreachable,
            }
        }
    };
}
