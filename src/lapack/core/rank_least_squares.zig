// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Borrowed-workspace real rank-revealing least squares, tall/square/wide.
const std = @import("std");
const builtin = @import("builtin");
const dense = @import("../../numerics/dense.zig");
const storage = @import("../../numerics/storage.zig");
const svd = @import("bidiagonal_svd.zig");
const bidiagonal = @import("bidiagonal.zig");
const qr = @import("real_tall_qr.zig");
const floating_point = @import("../../numerics/floating_point.zig");
const binary128 = @import("../../numerics/binary128.zig");
const Status = @import("svd.zig").Status;
const reconstruction = @import("minimum_norm.zig");
pub const Error = svd.Error || reconstruction.Error;
pub const WorkspaceScalar = svd.WorkspaceScalar;
pub const Plan = struct { scalar_elements: usize, wide_elements: usize, a_elements: usize, v_elements: usize, singular_elements: usize, residual_elements: usize };
pub const Options = struct {
    max_steps: usize = 4096,
    relative_tolerance: ?f64 = null,
    output_policy: reconstruction.OutputPolicy = .finite,
    rhs_policy: reconstruction.RhsPolicy = .finite,
    cutoff_policy: reconstruction.CutoffPolicy = .finite,
    numerical_policy: svd.NumericalPolicy = .finite,
};
pub const Result = struct { status: Status, rank: usize, steps: usize, unconverged: usize = 0 };

pub fn plan(comptime T: type, m: usize, n: usize, rhs: usize) Error!Plan {
    return planWithResidual(T, m, n, rhs, false);
}

pub fn planWithResidual(comptime T: type, m: usize, n: usize, rhs: usize, include_residual: bool) Error!Plan {
    const k = @min(m, n);
    if (useTallReduction(m, n)) {
        const wide = try tallWorkspaceLength(T, m, n, rhs, include_residual);
        _ = try storage.byteLength(wide, @sizeOf(WorkspaceScalar(T)));
        return .{ .scalar_elements = 0, .wide_elements = wide, .a_elements = 0, .v_elements = 0, .singular_elements = k, .residual_elements = 0 };
    }
    const a = std.math.mul(usize, m, n) catch return error.SizeOverflow;
    const v = std.math.mul(usize, n, k) catch return error.SizeOverflow;
    var total = std.math.add(usize, a, v) catch return error.SizeOverflow;
    total = std.math.add(usize, total, k) catch return error.SizeOverflow;
    const residual = if (include_residual) std.math.mul(usize, m -| n, rhs) catch return error.SizeOverflow else 0;
    total = std.math.add(usize, total, residual) catch return error.SizeOverflow;
    _ = try storage.byteLength(total, @sizeOf(T));
    const wide = std.math.add(usize, k, @max(try svd.workspaceLength(T, m, n), try reconstruction.workspaceLength(T, n, rhs))) catch return error.SizeOverflow;
    _ = try storage.byteLength(wide, @sizeOf(WorkspaceScalar(T)));
    return .{ .scalar_elements = total, .wide_elements = wide, .a_elements = a, .v_elements = v, .singular_elements = k, .residual_elements = residual };
}
fn range(comptime T: type, values: []const T) Error!storage.ByteRange {
    return storage.byteRange(@intFromPtr(values.ptr), try storage.byteLength(values.len, @sizeOf(T)));
}

/// A and B are immutable. X and singular values commit only on success; scratch
/// may change on failure. Active writable spans cannot overlap each other or
/// either input. Matrix padding and all unused suffixes are preserved.
/// Uses widened bidiagonal QR SVD, not a claim of LAPACK's divide-and-conquer algorithm.
pub fn solve(comptime T: type, a: dense.ConstMatrix(T), b: dense.ConstMatrix(T), x: dense.Matrix(T), singular: []T, rcond: T, scalar_scratch: []T, wide_scratch: []WorkspaceScalar(T), options: Options) Error!Result {
    return solveImpl(T, a, b, x, singular, null, rcond, scalar_scratch, wide_scratch, options);
}

/// Residual receives (m-n)-by-nrhs orthogonal residual coordinates only for a
/// full-column-rank tall system. Their squares sum to ||B-A*X||^2 per RHS.
/// For rank-deficient systems it remains untouched. It shares the transactional
/// commit and non-overlap rules of X and singular. Use planWithResidual(...,true).
pub fn solveWithResidual(comptime T: type, a: dense.ConstMatrix(T), b: dense.ConstMatrix(T), x: dense.Matrix(T), singular: []T, residual: dense.Matrix(T), rcond: T, scalar_scratch: []T, wide_scratch: []WorkspaceScalar(T), options: Options) Error!Result {
    return solveImpl(T, a, b, x, singular, residual, rcond, scalar_scratch, wide_scratch, options);
}

fn solveImpl(comptime T: type, a: dense.ConstMatrix(T), b: dense.ConstMatrix(T), x: dense.Matrix(T), singular: []T, residual: ?dense.Matrix(T), rcond: T, scalar_scratch: []T, wide_scratch: []WorkspaceScalar(T), options: Options) Error!Result {
    const aspan = try a.check();
    const bspan = try b.check();
    const xspan = try x.check();
    const m = a.row_count;
    const n = a.column_count;
    if (b.row_count != m or x.row_count != n or b.column_count != x.column_count) return error.DimensionMismatch;
    if (!std.math.isFinite(rcond) and !(options.cutoff_policy == .unordered and std.math.isNan(rcond))) return error.InvalidTolerance;
    const residual_span = if (residual) |r| try r.check() else 0;
    if (residual) |r| {
        if (r.row_count != m -| n or r.column_count != b.column_count) return error.DimensionMismatch;
    }
    const needed = try planWithResidual(T, m, n, b.column_count, residual != null);
    const k = needed.singular_elements;
    if (singular.len < k or scalar_scratch.len < needed.scalar_elements or wide_scratch.len < needed.wide_elements) return error.BufferTooSmall;
    const writes = [_]storage.ByteRange{ try range(T, if (residual) |r| r.values[0..residual_span] else &.{}), try range(T, x.values[0..xspan]), try range(T, singular[0..k]), try range(T, scalar_scratch[0..needed.scalar_elements]), try range(WorkspaceScalar(T), wide_scratch[0..needed.wide_elements]) };
    const reads = [_]storage.ByteRange{ try range(T, a.values[0..aspan]), try range(T, b.values[0..bspan]) };
    for (writes, 0..) |out, i| {
        for (writes[i + 1 ..]) |other| if (storage.overlaps(out, other)) return error.AliasingNotAllowed;
        for (reads) |in| if (storage.overlaps(out, in)) return error.AliasingNotAllowed;
    }
    if (useTallReduction(m, n)) {
        return solveTall(T, a, b, x, singular[0..k], residual, rcond, wide_scratch[0..needed.wide_elements], options);
    }
    const factor_a = scalar_scratch[0..needed.a_elements];
    const factor_v = scalar_scratch[needed.a_elements..][0..needed.v_elements];
    const values = wide_scratch[0..k];
    const algorithm_scratch = wide_scratch[k..needed.wide_elements];
    if (m != 0) for (0..n) |j| {
        @memcpy(factor_a[j * m ..][0..m], a.values[j * a.leading_dimension ..][0..m]);
    };
    const decomposed = try svd.decomposeWithSingularType(T, WorkspaceScalar(T), .{ .values = factor_a, .row_count = m, .column_count = n, .leading_dimension = m }, values, .{ .values = factor_v, .row_count = n, .column_count = k, .leading_dimension = n }, algorithm_scratch, .{ .max_steps = options.max_steps, .relative_tolerance = options.relative_tolerance, .numerical_policy = options.numerical_policy });
    if (decomposed.status != .converged) return .{ .status = decomposed.status, .rank = 0, .steps = decomposed.steps, .unconverged = decomposed.unconverged };
    if (options.output_policy == .finite) for (values) |value| {
        if (!std.math.isFinite(@as(T, @floatCast(value)))) return .{ .status = .non_finite_result, .rank = 0, .steps = decomposed.steps };
    };
    const expected_rank = reconstruction.rankWithPolicy(T, WorkspaceScalar(T), values, rcond, options.cutoff_policy);
    const residual_rows = m -| n;
    const residual_values = scalar_scratch[needed.a_elements + needed.v_elements + k ..][0..needed.residual_elements];
    const emit_residual = residual != null and m > n and expected_rank == n;
    if (emit_residual) {
        // U is still in widened SVD storage; reconstruction reuses that storage.
        // Empty-column matrices have no U allocation and use the identity basis.
        const W = WorkspaceScalar(T);
        const complement = if (n != 0) try svd.leftComplement(T, m, n, algorithm_scratch) else null;
        for (0..b.column_count) |j| for (0..residual_rows) |i| {
            var sum: W = 0;
            var correction: W = 0;
            var nonfinite_rhs = false;
            var nonfinite_factor = false;
            for (0..m) |r| {
                const input = b.values[r + j * b.leading_dimension];
                if (!std.math.isFinite(input)) {
                    if (options.rhs_policy == .finite) return error.NonFiniteInput;
                    nonfinite_rhs = true;
                }
                const coefficient: W = if (n == 0) (if (r == i) 1 else 0) else complement.?.values[r + i * complement.?.leading_dimension];
                nonfinite_factor = nonfinite_factor or !std.math.isFinite(coefficient);
                const term = coefficient * @as(W, input) - correction;
                const next = sum + term;
                correction = (next - sum) - term;
                sum = next;
            }
            if ((!nonfinite_rhs and !nonfinite_factor and !std.math.isFinite(sum)) or (options.output_policy == .finite and !std.math.isFinite(@as(T, @floatCast(sum))))) return .{ .status = .non_finite_result, .rank = expected_rank, .steps = decomposed.steps };
            residual_values[i + j * residual_rows] = @floatCast(sum);
        };
    }
    const solved = try reconstruction.solveWithPolicies(T, WorkspaceScalar(T), .{ .values = factor_a, .row_count = m, .column_count = k, .leading_dimension = m }, values, .{ .values = factor_v, .row_count = n, .column_count = k, .leading_dimension = n }, b, x, rcond, algorithm_scratch, .{ .output = options.output_policy, .rhs = options.rhs_policy, .cutoff = options.cutoff_policy, .factors = if (options.numerical_policy == .ieee) .ieee else .finite });
    if (solved.status != .success) return .{ .status = .non_finite_result, .rank = solved.rank, .steps = decomposed.steps };
    for (values, singular[0..k]) |value, *out| out.* = @floatCast(value);
    if (emit_residual) {
        const out = residual.?;
        for (0..out.column_count) |j| @memcpy(out.values[j * out.leading_dimension ..][0..residual_rows], residual_values[j * residual_rows ..][0..residual_rows]);
    }
    return .{ .status = .converged, .rank = solved.rank, .steps = decomposed.steps };
}

// The ordinary SVD path explicitly forms the m-by-m left basis. For tall
// matrices, first compress to a square triangular factor and apply those
// reflectors to the RHS. Select by geometry alone, independently of values,
// floating-point policy and requested residual output.
fn useTallReduction(m: usize, n: usize) bool {
    return n != 0 and m / n >= 4;
}

fn tallWorkspaceLength(comptime T: type, m: usize, n: usize, rhs: usize, include_residual: bool) Error!usize {
    // Packed A and RHS, square R/U/V, singular values, reflectors,
    // one thin left vector, and one solution column.
    const a = std.math.mul(usize, m, n) catch return error.SizeOverflow;
    const b = std.math.mul(usize, if (include_residual) m else n, rhs) catch return error.SizeOverflow;
    const square = try svd.workspaceLength(T, n, n);
    const vectors = std.math.mul(usize, 3, n) catch return error.SizeOverflow;
    const projection = std.math.add(usize, m, vectors) catch return error.SizeOverflow;
    const panels = std.math.add(usize, a, b) catch return error.SizeOverflow;
    const factor = std.math.add(usize, square, projection) catch return error.SizeOverflow;
    return std.math.add(usize, panels, factor) catch error.SizeOverflow;
}

// Match the existing bidiagonal SVD postcondition on rounded factors.
// Householder reflectors are orthogonal by construction, so only the small
// factors need the explicit column check.
fn roundedOrthogonality(comptime T: type, matrix: dense.Matrix(WorkspaceScalar(T))) WorkspaceScalar(T) {
    const W = WorkspaceScalar(T);
    var worst: W = 0;
    for (0..matrix.column_count) |i| for (i..matrix.column_count) |j| {
        var dot: W = 0;
        var correction: W = 0;
        for (0..matrix.row_count) |r| {
            const lhs: T = @floatCast(matrix.values[r + i * matrix.leading_dimension]);
            const rhs: T = @floatCast(matrix.values[r + j * matrix.leading_dimension]);
            qr.addTerm(W, &dot, &correction, @as(W, lhs) * @as(W, rhs));
        }
        worst = @max(worst, @abs(dot - @as(W, if (i == j) 1 else 0)));
    };
    return worst;
}

// Where the residual is requested, the leading coordinates of Q^T b
// are already available. Reuse them only if both projection orders
// are safely inside the same binary64 rounding intervals.
fn tryCompactProjection(
    a: dense.ConstMatrix(f64),
    b: []const f64,
    qt_b: []f128,
    packed_a: []const f128,
    taus: []const f128,
    u: dense.Matrix(f128),
    v: dense.Matrix(f128),
    values: []const f128,
    coefficients: []f128,
    solution: []f128,
) bool {
    const n = values.len;
    const mn: f128 = @floatFromInt(packed_a.len);
    const smallest = values[n - 1];
    if (mn > 0x1p38 or smallest < std.math.floatMin(f64) or values[0] > std.math.floatMax(f64)) return false;

    // The expanded route explicitly restores structural zeros in these
    // leading rows. Keep it for such systems, even for a small RHS.
    for (0..n) |i| {
        for (0..n) |j| {
            if (a.values[i + j * a.leading_dimension] != 0) break;
        } else return false;
    }

    if (!qr.boundedReflectors(packed_a, taus)) return false;
    for (0..n) |j| {
        if (!(qr.squaredNorm(0, u.values[j * n ..][0..n]) <= 3 and
            qr.squaredNorm(0, v.values[j * n ..][0..n]) <= 3)) return false;
    }

    var maximum: f64 = 0;
    for (b) |value| {
        if (!std.math.isFinite(value)) return false;
        maximum = @max(maximum, @abs(value));
    }
    if (maximum == 0) return false;
    // Compare both evaluation orders on the same rounded factors. Let
    // e=2^-112 and D=m*max|b|. For a vector of norm L, a compensated dot
    // with a norm-two vector costs at most 64*m*e*L absolute roundoff
    // (bound partial sums by 4L and each correction by 20eL). Allow
    // 512*m*e*L per reflection including its scaled update. The two
    // partial products around each local error amplify by at most four,
    // giving 2048*m*n*e*L for a chain. Including U, the final dot and
    // both orders gives < 2^14*m*n*e*D per singular direction. Divide
    // by sigma_min and allow 2n for each row of V. A further factor
    // four covers the small factor products and rounding this radius.
    // Binary64 input and sigma bounds keep any absolute binary128
    // subnormal error far below e*D, even after division.
    const envelope = 0x1p17 * std.math.floatEps(f128) * mn * mn * maximum / smallest;

    for (values, 0..) |sigma, j| {
        var dot: f128 = 0;
        var correction: f128 = 0;
        for (u.values[j * n ..][0..n], qt_b) |entry, coordinate|
            qr.addTerm(f128, &dot, &correction, entry * coordinate);
        coefficients[j] = dot / sigma;
    }
    // Include cancellation in V. A single ambiguous rounding retains the
    // original path for the entire RHS, with the residual still intact.
    for (0..n) |i| {
        var value: f128 = 0;
        var correction: f128 = 0;
        for (coefficients, 0..) |c, j|
            qr.addTerm(f128, &value, &correction, v.values[i + j * n] * c);
        const low: f64 = @floatCast(std.math.nextAfter(f128, value - envelope, -std.math.inf(f128)));
        const high: f64 = @floatCast(std.math.nextAfter(f128, value + envelope, std.math.inf(f128)));
        if (low == 0 or !std.math.isFinite(low) or low != high) return false;
        solution[i] = value;
    }
    @memcpy(qt_b, solution);
    return true;
}

fn solveTall(comptime T: type, a: dense.ConstMatrix(T), b: dense.ConstMatrix(T), x: dense.Matrix(T), singular: []T, residual: ?dense.Matrix(T), rcond: T, scratch: []WorkspaceScalar(T), options: Options) Error!Result {
    const W = WorkspaceScalar(T);
    const m = a.row_count;
    const n = a.column_count;
    const rhs = b.column_count;
    const tolerance = options.relative_tolerance orelse 32 * @as(f64, std.math.floatEps(T));
    if (!std.math.isFinite(tolerance) or tolerance <= 0 or tolerance >= 1) return error.InvalidTolerance;

    const packed_a = scratch[0 .. m * n];
    const b_rows = if (residual != null) m else n;
    const transformed_b = scratch[m * n ..][0 .. b_rows * rhs];
    const factor = scratch[m * n + b_rows * rhs ..];
    const r: dense.Matrix(W) = .{ .values = factor[0 .. n * n], .row_count = n, .column_count = n, .leading_dimension = n };
    const u: dense.Matrix(W) = .{ .values = factor[n * n ..][0 .. n * n], .row_count = n, .column_count = n, .leading_dimension = n };
    const v: dense.Matrix(W) = .{ .values = factor[2 * n * n ..][0 .. n * n], .row_count = n, .column_count = n, .leading_dimension = n };
    const values = factor[3 * n * n ..][0..n];
    const taus = factor[3 * n * n + n ..][0..n];
    const solution = factor[3 * n * n + 2 * n ..][0..n];
    const left_vector = factor[3 * n * n + 3 * n ..][0..m];

    const scan_f64 = T == f64 and floating_point.defaultWideControls();
    // The integer magnitude scan preserves the original scale exactly.
    // The specialized addition and widening win on Apple arm64; x86-64
    // retains stock wide arithmetic because the measured route is faster.
    const nearest = scan_f64 and builtin.target.cpu.arch == .aarch64 and builtin.target.os.tag == .macos;
    var finite_input = true;
    var scale: W = 0;
    if (scan_f64) {
        var maximum: u64 = 0;
        for (0..n) |j| for (a.values[j * a.leading_dimension ..][0..m]) |value| {
            const magnitude = @as(u64, @bitCast(value)) & 0x7fff_ffff_ffff_ffff;
            finite_input = finite_input and magnitude < 0x7ff0_0000_0000_0000;
            maximum = @max(maximum, magnitude);
        };
        if (finite_input) {
            const native_maximum: f64 = @bitCast(maximum);
            scale = if (nearest) binary128.widenF64(native_maximum) else @as(W, native_maximum);
        }
    } else {
        for (0..n) |j| for (a.values[j * a.leading_dimension ..][0..m]) |value| {
            finite_input = finite_input and std.math.isFinite(value);
            scale = @max(scale, @abs(@as(W, value)));
        };
    }
    if (!finite_input and options.numerical_policy == .finite) return error.NonFiniteInput;
    // Normalize in the widened exponent range before QR. The squared norms
    // remain representable for the full finite range of native T.
    if (!finite_input or scale == 0) scale = 1;
    for (0..n) |j| for (a.values[j * a.leading_dimension ..][0..m], packed_a[j * m ..][0..m]) |value, *out| {
        const widened = if (nearest and finite_input) binary128.widenF64(value) else @as(W, value);
        out.* = widened / scale;
    };
    if (nearest and finite_input)
        qr.compressTallNearestEven(packed_a, taus, m, n)
    else
        qr.compressTall(W, packed_a, taus, m, n);
    for (0..n) |j| for (0..n) |i| {
        r.values[i + j * n] = if (i <= j) packed_a[i + j * m] else 0;
    };
    try bidiagonal.reduceWithPolicy(W, r, u, v, options.numerical_policy);
    const decomposed = try bidiagonal.diagonalize(W, r, u, v, .{ .max_steps = options.max_steps, .numerical_policy = options.numerical_policy });
    if (!decomposed.converged) return .{ .status = .no_convergence, .rank = 0, .steps = decomposed.steps, .unconverged = decomposed.unconverged };
    for (values, 0..) |*value, i| value.* = r.values[i + i * n] * scale;
    if (options.output_policy == .finite) for (values) |value| {
        if (!std.math.isFinite(@as(T, @floatCast(value)))) return .{ .status = .non_finite_result, .rank = 0, .steps = decomposed.steps };
    };
    if (finite_input and (roundedOrthogonality(T, u) > tolerance or roundedOrthogonality(T, v) > tolerance)) return .{ .status = .range_limit, .rank = 0, .steps = decomposed.steps };

    // Keep the existing singular-value cutoff, IEEE admission and transactional
    // conversion semantics. The triangular factor and transformed RHS retain W;
    // narrowing here could lose a singular direction or overflow an intermediate.
    const rank = reconstruction.rankWithPolicy(T, W, values, rcond, options.cutoff_policy);
    const failure: Result = .{ .status = .non_finite_result, .rank = rank, .steps = decomposed.steps };
    var nonfinite_factors = !finite_input;
    for (values, 0..) |s, i| {
        nonfinite_factors = nonfinite_factors or !std.math.isFinite(s);
        if ((options.numerical_policy == .finite and !std.math.isFinite(s)) or s < 0 or (i > 0 and s > values[i - 1])) return error.InvalidSingularValues;
    }
    inline for (.{ u, v }) |matrix| {
        for (matrix.values) |value| {
            if (!std.math.isFinite(value)) {
                if (options.numerical_policy == .finite) return error.NonFiniteInput;
                nonfinite_factors = true;
            }
        }
    }
    if (options.rhs_policy == .finite) for (0..rhs) |j| for (b.values[j * b.leading_dimension ..][0..m]) |value| {
        if (!std.math.isFinite(value)) return error.NonFiniteInput;
    };
    const emit_residual = residual != null and rank == n;
    const cutoff = values[0] * @as(W, if (rcond < 0) std.math.floatEps(T) else rcond);
    // Only full-rank callers need the orthogonal residual coordinates.
    // Delay this transformation until rank is known so other cases never
    // evaluate or write the residual output.
    if (emit_residual) for (0..rhs) |j| {
        const column = transformed_b[j * m ..][0..m];
        var nonfinite_rhs = false;
        for (b.values[j * b.leading_dimension ..][0..m], column) |value, *out| {
            nonfinite_rhs = nonfinite_rhs or !std.math.isFinite(value);
            out.* = if (nearest) binary128.widenF64(value) else @as(W, value);
        }
        for (taus, 0..) |tau, k| {
            if (tau == 0) continue;
            const reflector = packed_a[k * m + k + 1 ..][0 .. m - k - 1];
            if (nearest and !nonfinite_factors and !nonfinite_rhs)
                qr.applyReflectorNearestEven(reflector, tau, column[k..])
            else
                qr.applyReflector(W, reflector, tau, column[k..]);
        }
        for (column[n..]) |value| {
            if ((finite_input and !nonfinite_rhs and !std.math.isFinite(value)) or (options.output_policy == .finite and !std.math.isFinite(@as(T, @floatCast(value))))) return failure;
        }
    };

    const reused = T == f64 and emit_residual and rhs == 1 and !nonfinite_factors and
        tryCompactProjection(a, b.values[0..m], transformed_b[0..n], packed_a, taus, u, v, values, left_vector[0..n], solution);
    if (!reused) {
        // Form one thin left singular vector at a time by reversing the compact
        // reflectors. Project the original B rather than its successively modified
        // leading coordinates. This avoids feeding cancellation errors from a huge
        // RHS direction into a much smaller, spatially disjoint singular direction.
        for (values, 0..) |value, q| {
            const keep = if (options.cutoff_policy == .unordered) !(value <= cutoff) else value > cutoff;
            if (!keep) continue;
            if (nearest and !nonfinite_factors)
                qr.expandNearestEven(packed_a, taus, u.values[q * n ..][0..n], left_vector)
            else
                qr.expand(W, packed_a, taus, u.values[q * n ..][0..n], left_vector);
            if (finite_input) qr.restoreStructuralZeros(W, a, left_vector, null);
            for (0..rhs) |j| {
                var dot: W = 0;
                var correction: W = 0;
                for (left_vector, b.values[j * b.leading_dimension ..][0..m]) |coefficient, entry| qr.addTerm(W, &dot, &correction, coefficient * @as(W, entry));
                transformed_b[q + j * b_rows] = dot / value;
            }
        }

        for (0..rhs) |j| {
            const column = transformed_b[j * b_rows ..][0..b_rows];
            var nonfinite_rhs = false;
            for (b.values[j * b.leading_dimension ..][0..m]) |value| nonfinite_rhs = nonfinite_rhs or !std.math.isFinite(value);
            // Store every result in W until all RHS columns have passed conversion.
            for (0..n) |i| {
                var sum: W = 0;
                var correction: W = 0;
                for (0..n) |q| {
                    const keep = if (options.cutoff_policy == .unordered) !(values[q] <= cutoff) else values[q] > cutoff;
                    if (keep) qr.addTerm(W, &sum, &correction, v.values[i + q * n] * column[q]);
                }
                if ((!nonfinite_factors and !nonfinite_rhs and !std.math.isNan(rcond) and !std.math.isFinite(sum)) or (options.output_policy == .finite and !std.math.isFinite(@as(T, @floatCast(sum))))) return failure;
                solution[i] = sum;
            }
            @memcpy(column[0..n], solution);
        }
    }
    for (0..rhs) |j| for (0..n) |i| {
        x.values[i + j * x.leading_dimension] = @floatCast(transformed_b[i + j * b_rows]);
    };
    for (values, singular) |value, *out| out.* = @floatCast(value);
    if (emit_residual) {
        const out = residual.?;
        for (0..rhs) |j| for (0..m - n) |i| {
            out.values[i + j * out.leading_dimension] = @floatCast(transformed_b[n + i + j * m]);
        };
    }
    return .{ .status = .converged, .rank = rank, .steps = decomposed.steps };
}
