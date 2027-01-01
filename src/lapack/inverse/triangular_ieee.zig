// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Native-width triangular substitution over the existing borrowed dense views.
//! Frontends validate geometry, capacities, addresses, aliasing and scalar
//! arguments. This module owns no Context, allocator, thread, scratch or handle.
//! Stored-precision arithmetic and zero skips retain the existing LU IEEE
//! traversal. Unit diagonals are never read. No vendor bit-equivalence is claimed.
const std = @import("std");
const dense = @import("../../numerics/dense.zig");
const arithmetic = @import("../../numerics/complex.zig");
const scalar = arithmetic.scalar;
const modes = @import("../../blas/core/shared/scalar.zig");
pub const Triangle = modes.Triangle;
pub const Diagonal = modes.Diagonal;
pub const Operation = enum { normal, transposed, adjoint };

fn quotient(comptime T: type, numerator: T, denominator: T) T {
    if (comptime scalar.isComplex(T)) return arithmetic.divideIeee(T, numerator, denominator);
    return numerator / denominator;
}

fn transformed(comptime T: type, value: T, operation: Operation) T {
    return if (operation == .adjoint) scalar.conj(T, value) else value;
}

fn lower(comptime T: type, factor: dense.ConstMatrix(T), rhs: dense.Matrix(T), operation: Operation, comptime diagonal: Diagonal) void {
    const n = factor.row_count;
    const lda = factor.leading_dimension;
    for (0..rhs.column_count) |column| {
        const x = rhs.values[column * rhs.leading_dimension ..][0..n];
        if (operation == .normal) {
            for (0..n) |i| {
                if (scalar.isZero(T, x[i])) continue;
                if (diagonal == .non_unit) x[i] = quotient(T, x[i], factor.values[i + i * lda]);
                for (i + 1..n) |k| x[k] = scalar.sub(T, x[k], scalar.mul(T, x[i], factor.values[k + i * lda]));
            }
        } else {
            var remaining = n;
            while (remaining != 0) {
                remaining -= 1;
                const i = remaining;
                var value = scalar.mul(T, scalar.one(T), x[i]);
                for (i + 1..n) |k| value = scalar.sub(T, value, scalar.mul(T, transformed(T, factor.values[k + i * lda], operation), x[k]));
                x[i] = if (diagonal == .unit) value else quotient(T, value, transformed(T, factor.values[i + i * lda], operation));
            }
        }
    }
}

pub const lower_f64_rhs_lanes = 4;
const rhs_lanes = lower_f64_rhs_lanes;
const panel_lanes = @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 2));
const Rhs = @Vector(rhs_lanes, f64);
const Panel = @Vector(panel_lanes, f64);

fn scatterPanel(factor: dense.ConstMatrix(f64), columns: [rhs_lanes][]f64) void {
    @setFloatMode(.strict);
    const n = factor.row_count;
    const lda = factor.leading_dimension;
    for (0..n) |i| {
        const factor_column = factor.values[i * lda ..][0..n];
        const diagonal = factor_column[i];
        var all_active = true;
        inline for (columns) |x| all_active = all_active and x[i] != 0;
        if (!all_active) {
            // Preserve the original zero skip, including its sign and the
            // behavior when a nonzero quotient subsequently rounds to zero.
            for (columns) |x| {
                if (x[i] == 0) continue;
                x[i] /= diagonal;
                for (i + 1..n) |k| x[k] -= x[i] * factor_column[k];
            }
            continue;
        }
        var weights: [rhs_lanes]Panel = undefined;
        inline for (columns, 0..) |x, lane| {
            x[i] /= diagonal;
            weights[lane] = @splat(x[i]);
        }
        var k = i + 1;
        while (k + panel_lanes <= n) : (k += panel_lanes) {
            const l: Panel = factor_column[k..][0..panel_lanes].*;
            inline for (columns, weights) |x, weight| {
                const before: Panel = x[k..][0..panel_lanes].*;
                x[k..][0..panel_lanes].* = before - weight * l;
            }
        }
        for (k..n) |tail| {
            inline for (columns) |x| x[tail] -= x[i] * factor_column[tail];
        }
    }
}

fn dotPanel(factor: dense.ConstMatrix(f64), columns: [rhs_lanes][]f64) void {
    @setFloatMode(.strict);
    const n = factor.row_count;
    const lda = factor.leading_dimension;
    var remaining = n;
    while (remaining != 0) {
        remaining -= 1;
        const i = remaining;
        const factor_column = factor.values[i * lda ..][0..n];
        var accumulator: Rhs = undefined;
        inline for (columns, 0..) |x, lane| accumulator[lane] = 1 * x[i];
        for (i + 1..n) |k| {
            const coefficient: Rhs = @splat(factor_column[k]);
            var rhs: Rhs = undefined;
            inline for (columns, 0..) |x, lane| rhs[lane] = x[k];
            accumulator -= coefficient * rhs;
        }
        const diagonal: Rhs = @splat(factor_column[i]);
        const result = accumulator / diagonal;
        inline for (columns, 0..) |x, lane| x[i] = result[lane];
    }
}

/// Simultaneous independent right-hand sides in the checked symmetric QL
/// driver. The caller validates disjoint views and default floating controls.
pub fn solveLowerF64Panels(factor: dense.ConstMatrix(f64), rhs: dense.Matrix(f64), comptime operation: Operation) void {
    const n = factor.row_count;
    const ld = rhs.leading_dimension;
    var j: usize = 0;
    while (j + rhs_lanes <= rhs.column_count) : (j += rhs_lanes) {
        var columns: [rhs_lanes][]f64 = undefined;
        inline for (0..rhs_lanes) |lane| columns[lane] = rhs.values[(j + lane) * ld ..][0..n];
        switch (operation) {
            .normal => scatterPanel(factor, columns),
            .transposed => dotPanel(factor, columns),
            .adjoint => unreachable,
        }
    }
    if (j != rhs.column_count) {
        var tail = rhs;
        tail.column_count -= j;
        tail.values = rhs.values[j * ld ..];
        lower(f64, factor, tail, operation, .non_unit);
    }
}

fn upper(comptime T: type, factor: dense.ConstMatrix(T), rhs: dense.Matrix(T), operation: Operation, comptime diagonal: Diagonal) void {
    const n = factor.row_count;
    const lda = factor.leading_dimension;
    for (0..rhs.column_count) |column| {
        const x = rhs.values[column * rhs.leading_dimension ..][0..n];
        if (operation == .normal) {
            var remaining = n;
            while (remaining != 0) {
                remaining -= 1;
                const i = remaining;
                if (scalar.isZero(T, x[i])) continue;
                if (diagonal == .non_unit) x[i] = quotient(T, x[i], factor.values[i + i * lda]);
                for (0..i) |k| x[k] = scalar.sub(T, x[k], scalar.mul(T, x[i], factor.values[k + i * lda]));
            }
        } else {
            for (0..n) |i| {
                var value = scalar.mul(T, scalar.one(T), x[i]);
                for (0..i) |k| value = scalar.sub(T, value, scalar.mul(T, transformed(T, factor.values[k + i * lda], operation), x[k]));
                x[i] = if (diagonal == .unit) value else quotient(T, value, transformed(T, factor.values[i + i * lda], operation));
            }
        }
    }
}

/// Unchecked numerical solve, including explicit IEEE exceptional arithmetic.
/// No singularity/finite scan is performed. LU uses unit L and non-unit U over
/// its one combined factor; those legs must not read the other triangle.
pub fn solve(comptime T: type, factor: dense.ConstMatrix(T), rhs: dense.Matrix(T), triangle: Triangle, operation: Operation, diagonal: Diagonal) void {
    if (comptime T != f32 and T != f64 and !scalar.isComplex(T)) @compileError("triangular solve requires a supported real or complex scalar");
    if (factor.row_count == 0 or rhs.column_count == 0) return;
    switch (triangle) {
        .lower => switch (diagonal) {
            .unit => lower(T, factor, rhs, operation, .unit),
            .non_unit => lower(T, factor, rhs, operation, .non_unit),
        },
        .upper => switch (diagonal) {
            .unit => upper(T, factor, rhs, operation, .unit),
            .non_unit => upper(T, factor, rhs, operation, .non_unit),
        },
    }
}

/// Exact-zero preflight for a triangular driver. This reads only a non-unit
/// diagonal, including when nrhs is zero; unit or n=0 does not read storage.
/// Positive result is the first one-based zero diagonal. NaN/Inf are not zero.
pub fn firstZeroDiagonal(comptime T: type, factor: dense.ConstMatrix(T), diagonal: Diagonal) usize {
    if (diagonal == .unit) return 0;
    for (0..factor.row_count) |i| {
        if (scalar.isZero(T, factor.values[i + i * factor.leading_dimension])) return i + 1;
    }
    return 0;
}

/// Frontends own argument checks; exact singularity rejects before any RHS
/// store. No positive INFO is introduced into the unchecked LU solve above.
pub fn solveNonsingular(comptime T: type, factor: dense.ConstMatrix(T), rhs: dense.Matrix(T), triangle: Triangle, operation: Operation, diagonal: Diagonal) usize {
    const info = firstZeroDiagonal(T, factor, diagonal);
    if (info != 0) return info;
    solve(T, factor, rhs, triangle, operation, diagonal);
    return 0;
}
