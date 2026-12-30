// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Internal real Cholesky computation over normalized usize descriptors.
//! Preconditions: f32/f64, valid square factor geometry/capacity, matching RHS
//! rows, valid borrowed addresses, disjoint active factor/RHS regions, and selected
//! triangle interpretation supplied by the frontend. No API adapter is imported.
//! No full-input finite scans run here. The default preserves the checked
//! algorithm; an explicit internal policy permits POTRF-style IEEE propagation.
//! These routines alone do not establish a standard API or vendor ABI profile.

const std = @import("std");
const dense = @import("../../numerics/dense.zig");
const floating_point = @import("../../numerics/floating_point.zig");
const update = @import("../column_update.zig");
pub const Triangle = enum { upper, lower };
pub const FactorContract = @import("cholesky_contract.zig").FactorContract;
pub const SolveContract = @import("cholesky_contract.zig").SolveContract;
pub const Factorization = struct {
    status: enum { complete, not_positive_definite, nonfinite_arithmetic } = .complete,
    failing_pivot: usize = 0,
};
const SolveResult = @import("cholesky_contract.zig").SolveResult;
const substitute = @import("triangular_substitute.zig");

fn triangleIndex(row: usize, column: usize, ld: usize, triangle: Triangle) usize {
    return if (triangle == .lower) row + column * ld else column + row * ld;
}

/// Zero on success; otherwise the existing one-based numerical failure step.
/// Only the selected triangle is used; opposite triangle and padding survive.
pub fn factorize(comptime T: type, a: dense.Matrix(T), comptime triangle: Triangle) usize {
    return factorizeWithContract(T, a, triangle, .checked_v1);
}

/// The standard numerical policy rejects nonpositive/NaN pivots, permits
/// positive infinity, and stores off-diagonal IEEE results before continuing.
/// Neither policy adds a rejected-pivot store. The own unblocked update order
/// determines partial results; no recursive/blocked reference tail is promised.
/// Geometry and borrowed storage preconditions are identical to factorize.
pub fn factorizeWithContract(comptime T: type, a: dense.Matrix(T), comptime triangle: Triangle, comptime contract: FactorContract) usize {
    return factorizeDetailedWithContract(T, a, triangle, contract).failing_pivot;
}

/// Keep the checked arithmetic failure distinct from a finite nonpositive
/// pivot while preserving the same traversal and partial-factor semantics.
pub fn factorizeDetailed(comptime T: type, a: dense.Matrix(T), comptime triangle: Triangle) Factorization {
    return factorizeDetailedWithContract(T, a, triangle, .checked_v1);
}

const panel_width = 4;
const upper_panel_columns = 4;
// A bounded working set even for large orders. Larger matrices enter this
// path only once their trailing triangle fits. No allocation or global cache.
const panel_capacity = 512;

fn panelLanes(comptime T: type) comptime_int {
    return if (T == f32) 8 else 4;
}

// Both storage layouts use the same triangular solve. Store the small
// diagonal block as consecutive columns of the logical lower factor.
inline fn diagonalPanel(comptime T: type, a: dense.Matrix(T), start: usize, comptime triangle: Triangle, diag: *[panel_width][panel_width]T) bool {
    @setFloatMode(.strict);
    const width = panel_width;
    const ld = a.leading_dimension;
    const m = a.values;
    inline for (0..width) |c| {
        inline for (c..width) |r| diag[c][r] = m[triangleIndex(start + r, start + c, ld, triangle)];
        for (0..start) |k| {
            const x = m[triangleIndex(start + c, k, ld, triangle)];
            inline for (c..width) |r| diag[c][r] -= m[triangleIndex(start + r, k, ld, triangle)] * x;
        }
        inline for (0..c) |k| {
            inline for (c..width) |r| diag[c][r] -= diag[k][r] * diag[k][c];
        }
        if (!(diag[c][c] > 0) or !std.math.isFinite(diag[c][c])) return false;
        diag[c][c] = @sqrt(diag[c][c]);
        inline for (c + 1..width) |r| {
            diag[c][r] /= diag[c][c];
            if (!std.math.isFinite(diag[c][r])) return false;
        }
    }
    return true;
}

/// A four-column left-looking update shares source vectors across four
/// independent dots. Each input is still consumed in increasing k order.
/// Hold the entire panel until all its divisions are finite. A rejected
/// panel leaves A intact so the original column loop can reproduce the
/// first failing pivot and the exact partial factor, including unwritten
/// values in the rejected column.
noinline fn factorLowerPanel(comptime T: type, a: dense.Matrix(T), start: usize) bool {
    @setFloatMode(.strict);
    const width = panel_width;
    const n = a.row_count;
    const ld = a.leading_dimension;
    const end = start + width;
    const rows = n - end;
    const m = a.values;
    const lanes = panelLanes(T);
    std.debug.assert(rows >= lanes and rows <= panel_capacity);
    const Vec = @Vector(lanes, T);
    var diag: [width][width]T = undefined;
    var panel: [width][panel_capacity]T align(64) = undefined;

    if (!diagonalPanel(T, a, start, .lower, &diag)) return false;
    var i: usize = 0;
    while (i < rows) {
        // The last vector can overlap the preceding one. All reads are
        // still from the untouched source and every lane is a valid row.
        const offset = @min(i, rows - lanes);
        const first = end + offset;
        var sums: [width]Vec = undefined;
        inline for (0..width) |c| sums[c] = m[first + (start + c) * ld ..][0..lanes].*;
        for (0..start) |k| {
            const source: Vec = m[first + k * ld ..][0..lanes].*;
            inline for (0..width) |c| sums[c] -= source * @as(Vec, @splat(m[start + c + k * ld]));
        }
        inline for (0..width) |c| {
            inline for (0..c) |k| sums[c] -= sums[k] * @as(Vec, @splat(diag[k][c]));
            sums[c] /= @as(Vec, @splat(diag[c][c]));
            if (!floating_point.finiteVector(T, lanes, sums[c])) return false;
            panel[c][offset..][0..lanes].* = sums[c];
        }
        i += lanes;
    }
    inline for (0..width) |c| {
        const base = start + (start + c) * ld;
        @memcpy(m[base + c ..][0 .. width - c], diag[c][c..]);
        @memcpy(m[base + width ..][0..rows], panel[c][0..rows]);
    }
    return true;
}

/// Factor four rows of an upper-triangle matrix using contiguous slices
/// down the trailing columns. Keep each dot ordered and commit only a
/// finite panel so the original traversal can replay any failing prefix.
noinline fn factorUpperPanel(comptime T: type, a: dense.Matrix(T), start: usize) bool {
    @setFloatMode(.strict);
    const width = panel_width;
    const columns = upper_panel_columns;
    const n = a.row_count;
    const ld = a.leading_dimension;
    const end = start + width;
    const m = a.values;
    const Vec = @Vector(width, T);
    var diag: [width][width]T = undefined;
    var panel: [panel_capacity][width]T align(64) = undefined;

    std.debug.assert(n - end >= columns and n - end <= panel_capacity);
    if (!diagonalPanel(T, a, start, .upper, &diag)) return false;
    var i: usize = end;
    while (i < n) : (i += columns) {
        // Overlap the last load with the preceding group when needed.
        const first = @min(i, n - columns);
        var sums: [columns]Vec = undefined;
        inline for (0..columns) |j| sums[j] = m[start + (first + j) * ld ..][0..width].*;
        for (0..start) |k| {
            var coeff: Vec = undefined;
            inline for (0..width) |r| coeff[r] = m[k + (start + r) * ld];
            inline for (0..columns) |j| sums[j] -= @as(Vec, @splat(m[k + (first + j) * ld])) * coeff;
        }
        inline for (0..columns) |j| {
            var values: [width]T = sums[j];
            inline for (0..width) |r| {
                inline for (0..r) |k| values[r] -= values[k] * diag[k][r];
                values[r] /= diag[r][r];
                if (!std.math.isFinite(values[r])) return false;
            }
            panel[first + j - end] = values;
        }
    }
    inline for (0..width) |c| {
        const base = start + (start + c) * ld;
        inline for (0..c + 1) |r| m[base + r] = diag[r][c];
    }
    for (panel[0 .. n - end], end..) |v, c| m[start + c * ld ..][0..width].* = v;
    return true;
}

fn panelMinimum(comptime T: type, comptime triangle: Triangle) usize {
    // With 128-bit x86 vectors the first panel costs more than the few
    // remaining updates on small lower F32 and upper F64 matrices.
    const narrow_x86 = @import("builtin").cpu.arch == .x86_64 and
        (std.simd.suggestVectorLength(f32) orelse 1) <= 4;
    if (narrow_x86 and ((triangle == .lower and T == f32) or (triangle == .upper and T == f64))) return 24;
    return 16;
}

fn factorizeDetailedWithContract(comptime T: type, a: dense.Matrix(T), comptime triangle: Triangle, comptime contract: FactorContract) Factorization {
    const n: usize = a.row_count;
    if (n == 0) return .{};
    const ld: usize = a.leading_dimension;
    var j: usize = 0;
    // A panel can evaluate a later entry before the scalar failure point.
    // Preserve unmasked traps and non-default rounding on the scalar path.
    var allow_panels = contract == .checked_v1 and n >= panelMinimum(T, triangle) and floating_point.defaultControls();
    while (j < n) {
        if (comptime contract == .checked_v1) {
            const remaining = n - j;
            const group = if (triangle == .lower) panelLanes(T) else upper_panel_columns;
            if (allow_panels and remaining <= panel_width + panel_capacity and remaining >= panel_width + group) {
                const status = floating_point.Status.capture();
                const complete = switch (triangle) {
                    .lower => factorLowerPanel(T, a, j),
                    .upper => factorUpperPanel(T, a, j),
                };
                if (complete) {
                    j += panel_width;
                    continue;
                }
                // Discard flags from speculative arithmetic, then replay the
                // failing prefix once so only its own exceptions are visible.
                status.restore();
                allow_panels = false;
            }
        }
        var diagonal = a.values[j + j * ld];
        for (0..j) |k| {
            const entry = a.values[triangleIndex(j, k, ld, triangle)];
            diagonal -= entry * entry;
        }
        if (comptime contract == .checked_v1) {
            if (!std.math.isFinite(diagonal)) return .{ .status = .nonfinite_arithmetic, .failing_pivot = j + 1 };
            if (diagonal <= 0) return .{ .status = .not_positive_definite, .failing_pivot = j + 1 };
        } else {
            if (diagonal <= 0 or std.math.isNan(diagonal)) return .{ .status = .not_positive_definite, .failing_pivot = j + 1 };
        }
        const root = @sqrt(diagonal);
        a.values[j + j * ld] = root;
        if (triangle == .lower) {
            // Traverse each source and destination column contiguously. The
            // subtraction order for each entry remains k=0,...,j-1.
            const destination = a.values[j + 1 + j * ld .. n + j * ld];
            for (0..j) |k| update.subtractScaled(T, destination, a.values[j + 1 + k * ld .. n + k * ld], a.values[j + k * ld]);
            for (destination) |*entry| {
                const value = entry.* / root;
                if (comptime contract == .checked_v1) {
                    if (!std.math.isFinite(value)) return .{ .status = .nonfinite_arithmetic, .failing_pivot = j + 1 };
                }
                entry.* = value;
            }
            j += 1;
            continue;
        }
        for (j + 1..n) |i| {
            const position = triangleIndex(i, j, ld, triangle);
            var entry = a.values[position];
            for (0..j) |k| {
                entry -= a.values[triangleIndex(i, k, ld, triangle)] *
                    a.values[triangleIndex(j, k, ld, triangle)];
            }
            entry /= root;
            if (comptime contract == .checked_v1) {
                if (!std.math.isFinite(entry)) return .{ .status = .nonfinite_arithmetic, .failing_pivot = j + 1 };
            }
            a.values[position] = entry;
        }
        j += 1;
    }
    return .{};
}

/// Existing numerical diagonal and substitution policy, without frontend scans.
/// A numerical failure may retain a partial RHS; factor storage is read-only.
pub fn solve(comptime T: type, factor: dense.ConstMatrix(T), rhs: dense.Matrix(T), comptime triangle: Triangle) usize {
    return solveWithContract(T, factor, rhs, triangle, .checked_v1);
}

/// Internal non-checked policies use full diagonals and two all-RHS legs.
/// finite_v1 requires its finite numerical domain; ieee_v1 continues exceptional
/// arithmetic using Zynum's rules. Neither establishes standard POTRS API/ABI.
pub fn solveWithContract(comptime T: type, factor: dense.ConstMatrix(T), rhs: dense.Matrix(T), comptime triangle: Triangle, comptime contract: SolveContract) SolveResult(contract) {
    return substitute.solve(T, factor, rhs, switch (triangle) {
        .lower => .lower,
        .upper => .upper,
    }, contract);
}

test "real Cholesky core computes with valid native width strides and empty dimensions" {
    inline for (.{ f32, f64 }) |T| {
        inline for (.{ Triangle.lower, Triangle.upper }) |triangle| {
            var a = [_]T{4};
            var b = [_]T{12};
            const factor: dense.Matrix(T) = .{ .values = &a, .row_count = 1, .column_count = 1, .leading_dimension = std.math.maxInt(usize) };
            const rhs: dense.Matrix(T) = .{ .values = &b, .row_count = 1, .column_count = 1, .leading_dimension = std.math.maxInt(usize) };
            try std.testing.expectEqual(@as(usize, 1), try factor.check());
            try std.testing.expectEqual(@as(usize, 1), try rhs.check());
            try std.testing.expectEqual(@as(usize, 0), factorize(T, factor, triangle));
            try std.testing.expectEqual(@as(T, 2), a[0]);
            try std.testing.expectEqual(@as(usize, 0), solve(T, factor.asConst(), rhs, triangle));
            try std.testing.expectEqual(@as(T, 3), b[0]);
            const empty: dense.Matrix(T) = .{ .values = &.{}, .row_count = 0, .column_count = 0, .leading_dimension = 0 };
            const many_rhs: dense.Matrix(T) = .{ .values = &.{}, .row_count = 0, .column_count = @as(usize, std.math.maxInt(i32)) + 1, .leading_dimension = std.math.maxInt(usize) };
            try std.testing.expectEqual(@as(usize, 0), try many_rhs.check());
            try std.testing.expectEqual(@as(usize, 0), factorize(T, empty, triangle));
            try std.testing.expectEqual(@as(usize, 0), solve(T, empty.asConst(), many_rhs, triangle));
        }
    }
}

test "computational core has numerical failure policy without strict full input scan" {
    inline for (.{ f32, f64 }) |T| {
        var values = [_]T{ 4, 0, 77, std.math.nan(T) };
        const a: dense.Matrix(T) = .{ .values = &values, .row_count = 2, .column_count = 2, .leading_dimension = 2 };
        try std.testing.expectEqual(@as(usize, 4), try a.check());
        // A frontend which elects not to reject NaN upfront gets the retained
        // numerical step status and partial factor, not checked API Error.
        try std.testing.expectEqual(@as(usize, 2), factorize(T, a, .lower));
        try std.testing.expectEqual(@as(T, 2), values[0]);
        try std.testing.expectEqual(@as(T, 77), values[2]);
        try std.testing.expect(std.math.isNan(values[3]));
    }
}
