// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Full-spectrum real symmetric-definite eigensolve over one admitted operation.
const std = @import("std");
const execution = @import("zynum-execution");
const dense = @import("../numerics/dense.zig");
const storage = @import("../numerics/storage.zig");
const triangular = @import("inverse/triangular_ieee.zig");
const views = @import("../blas/api/views.zig");
const factorization = @import("factorization.zig");
const symmetric_eigen = @import("symmetric_eigen.zig");
const multiplyF64Wide = @import("../numerics/recurrence_arithmetic.zig").multiplyF64Wide;
const symmetric_tridiagonal = @import("core/symmetric_tridiagonal.zig");

pub const ScratchExclusion = storage.ByteRange;
pub const scratchExclusion = storage.byteRange;
pub const Arguments = struct {
    h: dense.ConstMatrix(f64),
    s: dense.ConstMatrix(f64),
    eigenvalues: []f64,
    coefficients: dense.Matrix(f64),
    options: symmetric_eigen.Options = .{},
    /// Prevalidated spans of controls that must not be occupied by scratch.
    excluded_scratch: []const ScratchExclusion = &.{},
};

pub const Error = execution.ExecutionError || symmetric_eigen.Error || error{ InvalidView, NonSymmetricInput };
pub const Status = enum { converged, not_positive_definite, iteration_limit, nonfinite_arithmetic, accuracy_not_met };
pub const Result = struct {
    status: Status,
    /// One-based nonpositive pivot, or zero when not applicable.
    failing_pivot: usize = 0,
    sweeps: usize = 0,
};

pub const QlResult = struct {
    status: Status,
    /// One-based nonpositive pivot, or zero when not applicable.
    failing_pivot: usize = 0,
    iterations: usize = 0,
};

const Algorithm = enum { jacobi, ql };

fn ResultFor(comptime algorithm: Algorithm) type {
    return if (algorithm == .ql) QlResult else Result;
}

fn matrixExtent(matrix: anytype) Error!usize {
    return matrix.check() catch |err| switch (err) {
        error.SizeOverflow => error.ExtentOverflow,
        error.InvalidLeadingDimension => error.InvalidLeadingDimension,
        error.BufferTooSmall => error.BufferTooSmall,
    };
}

fn byteRange(values: []const f64) Error!storage.ByteRange {
    const bytes = storage.byteLength(values.len, @sizeOf(f64)) catch return error.ExtentOverflow;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    const address = @intFromPtr(values.ptr);
    if ((bytes != 0 and address == 0) or address % @alignOf(f64) != 0) return error.InvalidView;
    return storage.byteRange(address, bytes) catch error.ExtentOverflow;
}

fn checkSymmetric(matrix: dense.ConstMatrix(f64)) Error!void {
    const n = matrix.row_count;
    const ld = matrix.leading_dimension;
    for (0..n) |j| {
        if (!allFinite(matrix.values[j * ld ..][0..n])) return error.NonFiniteInput;
    }
    for (0..n) |j| for (j + 1..n) |i| {
        const lower: u64 = @bitCast(matrix.values[i + j * ld]);
        const upper: u64 = @bitCast(matrix.values[j + i * ld]);
        if (lower != upper) return error.NonSymmetricInput;
    };
}

fn allFinite(values: []const f64) bool {
    for (values) |value| if (!std.math.isFinite(value)) return false;
    return true;
}

pub const workspace_alignment = @alignOf(f128);

pub fn workspaceBytes(n: usize) error{ExtentOverflow}!usize {
    _ = std.math.cast(views.BlasInt, n) orelse return error.ExtentOverflow;
    const square = std.math.mul(usize, n, n) catch return error.ExtentOverflow;
    return leaseWords(try workspaceLength(square, n)) * @sizeOf(f128);
}

fn leaseWords(length: usize) usize {
    return length / 2 + length % 2;
}

fn workspaceLength(square: usize, n: usize) error{ExtentOverflow}!usize {
    // Reduced H, factor of S, standard eigensolver work, staged C and lambda.
    const matrix_elements = std.math.mul(usize, 4, square) catch return error.ExtentOverflow;
    const elements = std.math.add(usize, matrix_elements, n) catch return error.ExtentOverflow;
    const rounded = std.math.add(usize, elements, elements % 2) catch return error.ExtentOverflow;
    const bytes = storage.byteLength(rounded, @sizeOf(f64)) catch return error.ExtentOverflow;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    return elements;
}

fn view(values: []f64, dim: views.BlasInt) views.Matrix(f64) {
    return .{ .values = values, .row_count = dim, .column_count = dim, .leading_dimension = dim };
}

fn columnMajor(values: []f64, n: usize) dense.Matrix(f64) {
    return .{ .values = values, .row_count = n, .column_count = n, .leading_dimension = n };
}

fn pack(source: dense.ConstMatrix(f64), destination: []f64) void {
    const n = source.row_count;
    for (0..n) |j| @memcpy(destination[j * n ..][0..n], source.values[j * source.leading_dimension ..][0..n]);
}

const orthogonality_tolerance: f128 = 1e-10;
const residual_tolerance: f128 = 1e-12;

const NormBounds = struct {
    frobenius: f128,
    spectral_lower_bound: f128,
};

fn normBounds(matrix: dense.ConstMatrix(f64)) NormBounds {
    var frobenius_squared: f128 = 0;
    var largest_column_squared: f128 = 0;
    for (0..matrix.column_count) |j| {
        var column_squared: f128 = 0;
        const column = matrix.values[j * matrix.leading_dimension ..][0..matrix.row_count];
        for (column) |value| {
            column_squared += multiplyF64Wide(value, value);
        }
        frobenius_squared += column_squared;
        largest_column_squared = @max(largest_column_squared, column_squared);
    }
    return .{ .frobenius = @sqrt(frobenius_squared), .spectral_lower_bound = @sqrt(largest_column_squared) };
}

fn dot(first: []const f64, second: []const f64) f128 {
    var total: f128 = 0;
    for (first, second) |a, b| total += multiplyF64Wide(a, b);
    return total;
}

const proof = @import("core/eigen_proof.zig");
const compensated_proof = @import("core/compensated_eigen_proof.zig");
const client = @import("../blas/kernels/multiversion/client.zig");
const DotEstimate = proof.Estimate;
const residualBoundSquared = proof.residualBoundSquared;

fn ordinaryDot(first: []const f64, second: []const f64) DotEstimate {
    var value: f64 = 0;
    var absolute_sum: f64 = 0;
    for (first, second) |a, b| {
        const product = a * b;
        value += product;
        absolute_sum += @abs(product);
    }
    return .{ .value = value, .absolute_sum = absolute_sum };
}

const proof_lanes = @min(4, std.simd.suggestVectorLength(f64) orelse 1);
const ProofVec = @Vector(proof_lanes, f64);
const ProofDot = struct {
    h_value: ProofVec = @splat(0),
    h_absolute: ProofVec = @splat(0),
    s_value: ProofVec = @splat(0),
    s_absolute: ProofVec = @splat(0),
};

// Symmetry lets adjacent result rows load adjacent input values. Each lane
// follows the same dot order as ordinaryDot, including the envelope sum.
inline fn proofDots(args: Arguments, vector: []const f64, row: usize) ProofDot {
    var dot_result: ProofDot = .{};
    for (vector, 0..) |value, k| {
        const x: ProofVec = @splat(value);
        const h: ProofVec = args.h.values[k * args.h.leading_dimension + row ..][0..proof_lanes].*;
        const s: ProofVec = args.s.values[k * args.s.leading_dimension + row ..][0..proof_lanes].*;
        const hx = h * x;
        const sx = s * x;
        dot_result.h_value += hx;
        dot_result.h_absolute += @abs(hx);
        dot_result.s_value += sx;
        dot_result.s_absolute += @abs(sx);
    }
    return dot_result;
}

fn boundedSquaredNorm(values: []const f64) ?f64 {
    const min_magnitude: u64 = @bitCast(@as(f64, 0x1p-128));
    const max_magnitude: u64 = @bitCast(@as(f64, 0x1p128));
    const magnitude_mask = std.math.maxInt(u64) >> 1;
    var squared: f64 = 0;
    for (values) |value| {
        // Bitwise admission also detects stored subnormals when the floating
        // environment flushes denormal operands.
        const magnitude = @as(u64, @bitCast(value)) & magnitude_mask;
        if (magnitude != 0 and (magnitude < min_magnitude or magnitude > max_magnitude)) return null;
        squared += value * value;
    }
    return squared;
}

fn boundedMaxColumnNorm(matrix: dense.ConstMatrix(f64)) ?f64 {
    var largest: f64 = 0;
    for (0..matrix.column_count) |j| {
        const column = matrix.values[j * matrix.leading_dimension ..][0..matrix.row_count];
        largest = @max(largest, boundedSquaredNorm(column) orelse return null);
    }
    return @sqrt(largest);
}

/// Check the executing thread's rounding and exception controls. The x86
/// comparison leaves out the six sticky status bits.
const defaultFloatControls = @import("../numerics/floating_point.zig").defaultControls;

const proof_width = proof.streams * proof_lanes;

// The integrated archive has private panel objects, whereas standalone
// dynamic builds use the full operation table. Both keep resource admission
// and all public entry points in the portable owner.
const dispatch_options = @import("zynum-build-options");
const integrated_x86 = @import("builtin").target.cpu.arch == .x86_64 and
    @hasDecl(dispatch_options, "panel_dispatch") and dispatch_options.panel_dispatch;

extern fn zynum_internal_certify_f64_x86_avx512(raw: *anyopaque) callconv(.c) void;
extern fn zynum_internal_certify_f64_x86_avx2_fma(raw: *anyopaque) callconv(.c) void;
extern fn zynum_internal_ql_f64_x86_avx512(raw: *anyopaque) callconv(.c) void;
extern fn zynum_internal_ql_f64_x86_avx2_fma(raw: *anyopaque) callconv(.c) void;

fn checkColumn(packet: *proof.Column) void {
    if (comptime integrated_x86 and proof_lanes == 2) {
        switch (client.selectedTier()) {
            .x86_avx512 => return zynum_internal_certify_f64_x86_avx512(packet),
            .x86_avx2_fma => if (packet.sy.len >= 68) return zynum_internal_certify_f64_x86_avx2_fma(packet),
            else => {},
        }
    }
    if (comptime @import("builtin").target.cpu.arch == .x86_64 and proof_lanes == 2 and
        @import("zynum-build-options").dynamic_dispatch)
    {
        // At the boundary of the large proof, the two-register AVX2
        // batches can cost more than the short baseline dot products.
        if (packet.sy.len >= 68 or client.selectedTier() == .x86_avx512) {
            if (client.callX86Fma(.transform_checkEigenColumn, void, .{packet})) return;
        }
    }
    if (packet.batch != null) return compensated_proof.check(2 * proof_lanes, packet);
    if (comptime @import("builtin").target.cpu.arch == .aarch64 and proof_lanes == 2) {
        proof.checkPaired(2, 1, 1, 2, packet);
        return;
    }
    proof.check(proof_lanes, 1, 1, packet);
}

fn setPanelLimits(batch: *proof.Batch, vectors: []const f64, j: usize, n: usize, h_lower: f64, s_lower: f64) bool {
    @setFloatMode(.strict);
    const residual_factor: f64 = @floatCast(0.25 * residual_tolerance);
    for (batch.values, 0..) |lambda, offset| {
        const vector = vectors[(j + offset) * n ..][0..n];
        const vector_squared = boundedSquaredNorm(vector) orelse return false;
        if (vector_squared == 0) return false;
        const scale = (h_lower + @abs(lambda) * s_lower) * @sqrt(vector_squared);
        batch.limits[offset] = residual_factor * scale;
    }
    return true;
}

fn certifyLarge(args: Arguments, values: []const f64, vectors: []const f64, s_values: []f64, s_absolute: []f64, h_lower: f64, s_lower: f64, compensated: bool) bool {
    @setFloatMode(.strict);
    const n = values.len;
    const unit_roundoff: f64 = 0x1p-53;
    // One product, the longer of the full and tail reductions, and their
    // final addition. Count the horizontal sum as sequential.
    const depth: f64 = @floatFromInt(2 + @max(n / proof_width + 2 + proof_lanes, n % proof_width));
    const residual_error = 4 * (depth + 2) * unit_roundoff;
    const gram_error = 4 * (2 * depth + 1) * unit_roundoff;
    const gram_factor: f64 = @floatCast(0.25 * orthogonality_tolerance);
    var gram_squared: f64 = 0;
    // Keep the ordinary verifier's accumulation order exactly as before.
    // Compensated panels share matrix rows across the right hand sides.
    const step = if (compensated) @min(proof.Batch.capacity, s_values.len / n) else 1;
    var j: usize = 0;
    while (j < n) : (j += step) {
        const count = @min(step, n - j);
        var batch = proof.Batch{ .values = values[j..][0..count] };
        if (!setPanelLimits(&batch, vectors, j, n, h_lower, s_lower)) return false;

        var packet = proof.Column{
            .batch = if (compensated) &batch else null,
            .h = args.h.values,
            .ldh = args.h.leading_dimension,
            .s = args.s.values,
            .lds = args.s.leading_dimension,
            .vectors = vectors,
            .index = j,
            .lambda = values[j],
            .sy = s_values[0 .. n * count],
            .sy_abs = s_absolute[0 .. n * count],
            .residual_error = residual_error,
            .gram_error = gram_error,
            .residual_limit = batch.limits[0],
            .gram_squared = gram_squared,
        };
        checkColumn(&packet);
        if (!packet.residual_passed) return false;
        gram_squared = packet.gram_squared;
        if (!(@sqrt(gram_squared) <= gram_factor)) return false;
    }
    return true;
}

// Each task owns complete panels of consecutive right hand sides. Cycle
// through panels so the longer Gram prefixes are shared across workers.
const ProofTask = struct {
    h: dense.ConstMatrix(f64),
    s: dense.ConstMatrix(f64),
    h_lower: f64,
    s_lower: f64,
    values: []const f64,
    vectors: []const f64,
    sy: []f64,
    bounds: []f64,
    terms: []f64,
    stride: usize,
    controls_ok: bool = false,
    passed: bool = false,

    fn run(task: *ProofTask, index: usize) void {
        task.controls_ok = defaultFloatControls();
        if (!task.controls_ok) return;

        const n = task.values.len;
        var j = index * proof.Batch.capacity;
        while (j < n) : (j += task.stride) {
            const count = @min(proof.Batch.capacity, n - j);
            var batch = proof.Batch{ .values = task.values[j..][0..count] };
            if (!setPanelLimits(&batch, task.vectors, j, n, task.h_lower, task.s_lower)) return;
            const span = j * n;
            var packet = proof.Column{
                .batch = &batch,
                .h = task.h.values,
                .ldh = task.h.leading_dimension,
                .s = task.s.values,
                .lds = task.s.leading_dimension,
                .vectors = task.vectors,
                .index = j,
                .lambda = task.values[j],
                .sy = task.sy[span..][0 .. n * count],
                .sy_abs = task.bounds[span..][0 .. n * count],
                .gram_terms = task.terms[span..][0 .. n * count],
                .residual_limit = batch.limits[0],
                .residual_error = 0,
                .gram_error = 0,
                .gram_squared = 0,
            };
            checkColumn(&packet);
            if (!packet.residual_passed) return;
        }
        task.passed = true;
    }
};

const SolveTask = struct {
    factor: dense.ConstMatrix(f64),
    rhs: dense.Matrix(f64),
    controls_ok: bool = false,

    fn run(self: *SolveTask, comptime mode: triangular.Operation) void {
        self.controls_ok = defaultFloatControls();
        if (self.controls_ok) triangular.solveLowerF64Panels(self.factor, self.rhs, mode);
    }
};

// The task bodies may come from the selected private ISA tier. Their
// borrowed context remains on the submitting stack until the lease's
// checked synchronous call returns.
const ReplayTask = struct {
    callback: execution.TaskFn,
    data: *const anyopaque,
    controls_ok: bool = false,

    fn run(self: *ReplayTask, index: usize) void {
        if (!defaultFloatControls()) return;
        self.callback(self.data, index);
        self.controls_ok = defaultFloatControls();
    }
};

// Refill the same task slots only after a checked synchronous submission
// returns. All descriptors borrow the single admitted workspace.
const PhaseTask = union(enum) {
    solve: SolveTask,
    proof: ProofTask,
    replay: ReplayTask,

    fn at(raw: *const anyopaque, index: usize) *PhaseTask {
        const tasks: [*]PhaseTask = @ptrCast(@alignCast(@constCast(raw)));
        return &tasks[index];
    }

    fn runNormal(raw: *const anyopaque, index: usize) void {
        at(raw, index).solve.run(.normal);
    }

    fn runTransposed(raw: *const anyopaque, index: usize) void {
        at(raw, index).solve.run(.transposed);
    }

    fn runProof(raw: *const anyopaque, index: usize) void {
        at(raw, index).proof.run(index);
    }

    fn runReplay(raw: *const anyopaque, index: usize) void {
        at(raw, index).replay.run(index);
    }
};

// The native report covers the whole sequence. Keep diagnostics from the
// latest attempt, but retain callback counts and the established quiescence
// of all preceding phases. Public results are still wholly private here.
fn submitPhase(batch: anytype, callback: execution.TaskFn, report: *execution.CallReport) Error!void {
    const previous = report.provider;
    var phase: execution.CallReport = .{};
    const outcome = batch.submit(callback, &phase);
    report.* = phase;
    report.provider.callbacks_started +|= previous.callbacks_started;
    report.provider.callbacks_completed +|= previous.callbacks_completed;
    if (previous.state == .quiescent and report.provider.state != .quiescent)
        report.provider.state = .quiescent;
    report.output = .unchanged;
    try outcome;
}

fn parallelLower(factor: dense.ConstMatrix(f64), rhs: dense.Matrix(f64), comptime mode: triangular.Operation, batch: anytype, report: *execution.CallReport) Error!void {
    if (!defaultFloatControls()) return error.Unsupported;
    // Keep each original four-column group intact, including its zero
    // skip decision and the scalar tail. Consecutive panel ranges are
    // balanced to within one panel and own disjoint staged columns.
    const width = triangular.lower_f64_rhs_lanes;
    const panels = @divCeil(rhs.column_count, width);
    const count = batch.values.len;
    const quotient = panels / count;
    const remainder = panels % count;
    var first_panel: usize = 0;
    for (batch.values, 0..) |*item, index| {
        const limit = first_panel + quotient + @intFromBool(index < remainder);
        const first = first_panel * width;
        const end = @min(rhs.column_count, limit * width);
        var part = rhs;
        part.column_count = end - first;
        const start_element = first * rhs.leading_dimension;
        // Last RHS may have no trailing padding in the borrowed backing.
        const end_element = if (end == rhs.column_count) rhs.values.len else end * rhs.leading_dimension;
        part.values = rhs.values[start_element..end_element];
        item.* = .{ .solve = .{ .factor = factor, .rhs = part } };
        first_panel = limit;
    }
    try submitPhase(batch, if (mode == .normal) PhaseTask.runNormal else PhaseTask.runTransposed, report);
    if (!defaultFloatControls()) return error.Unsupported;
    for (batch.values) |*item| if (!item.solve.controls_ok) return error.Unsupported;
}

fn lowerStaged(factor: dense.ConstMatrix(f64), rhs: dense.Matrix(f64), comptime mode: triangular.Operation, use_batches: bool, batch: anytype, report: *execution.CallReport) Error!void {
    if (comptime @TypeOf(batch) != @TypeOf(null)) {
        if (!defaultFloatControls()) return error.Unsupported;
        if (batch.values.len > 1) return parallelLower(factor, rhs, mode, batch, report);
    }
    if (use_batches)
        triangular.solveLowerF64Panels(factor, rhs, mode)
    else
        triangular.solve(f64, factor, rhs, .lower, mode, .non_unit);
}

// Never reduce floating-point contributions in worker completion order.
// Replay the scalar check's panel, row, column order and its early exits.
fn foldGram(terms: []const f64, n: usize) bool {
    @setFloatMode(.strict);
    const limit: f64 = @floatCast(0.25 * orthogonality_tolerance);
    var accumulated: f64 = 0;
    var j: usize = 0;
    while (j < n) : (j += proof.Batch.capacity) {
        const end = @min(j + proof.Batch.capacity, n);
        for (0..end) |i| {
            for (@max(j, i)..end) |column| accumulated += terms[column * n + i];
        }
        if (!(@sqrt(accumulated) <= limit)) return false;
    }
    return true;
}

fn parallelCertificate(args: Arguments, values: []const f64, vectors: []const f64, sy: []f64, bounds: []f64, terms: []f64, batch: anytype, report: *execution.CallReport) Error!bool {
    if (!defaultFloatControls()) return false;
    _ = boundedSquaredNorm(values) orelse return false;
    _ = boundedSquaredNorm(vectors) orelse return false;
    const h_lower = boundedMaxColumnNorm(args.h) orelse return false;
    const s_lower = boundedMaxColumnNorm(args.s) orelse return false;
    const task = ProofTask{
        .h = args.h,
        .s = args.s,
        .h_lower = h_lower,
        .s_lower = s_lower,
        .values = values,
        .vectors = vectors,
        .sy = sy,
        .bounds = bounds,
        .terms = terms,
        .stride = proof.Batch.capacity * batch.values.len,
    };
    @memset(batch.values, .{ .proof = task });
    try submitPhase(batch, PhaseTask.runProof, report);
    if (!defaultFloatControls()) return error.Unsupported;
    for (batch.values) |*item| if (!item.proof.controls_ok) return error.Unsupported;
    for (batch.values) |*item| if (!item.proof.passed) return false;
    return foldGram(terms, values.len);
}

fn certificateSizeSupported(n: usize) bool {
    // Keep the normal-range and rounding budgets valid for all reductions.
    return n <= 1024;
}

fn accuracyCompensated(args: Arguments, values: []const f64, vectors: []const f64, scratch: []f128) bool {
    return certifyCompensated(args, values, vectors, std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(scratch)));
}

fn certifyCompensated(args: Arguments, values: []const f64, vectors: []const f64, words: []f64) bool {
    @setFloatMode(.strict);
    const n = values.len;
    if (n <= 64 or n > 4096 or !defaultFloatControls()) return false;
    _ = boundedSquaredNorm(values) orelse return false;
    _ = boundedSquaredNorm(vectors) orelse return false;
    const h_lower = boundedMaxColumnNorm(args.h) orelse return false;
    const s_lower = boundedMaxColumnNorm(args.s) orelse return false;
    const span = words.len / 2;
    if (span < n) return false;
    return certifyLarge(args, values, vectors, words[0..span], words[span..], h_lower, s_lower, true);
}

/// Certify the existing residual and metric-defect bounds with conservative
/// roundoff envelopes. The original wide check handles every inconclusive case.
fn accuracyCertified(args: Arguments, values: []const f64, vectors: []const f64, scratch: []f128) bool {
    @setFloatMode(.strict);
    const n = values.len;
    if (!certificateSizeSupported(n) or !defaultFloatControls()) return false;
    _ = boundedSquaredNorm(values) orelse return false;
    _ = boundedSquaredNorm(vectors) orelse return false;
    const h_lower = boundedMaxColumnNorm(args.h) orelse return false;
    const s_lower = boundedMaxColumnNorm(args.s) orelse return false;

    // Each term follows at most n+3 rounded operations in the residual and
    // 2*n+3 in the Gram defect. The factors cover both dot roundoff and the
    // rounded absolute sums. The exponent gate keeps nonzero products and
    // sums in the normal range, including after two nested products.
    const unit_roundoff: f64 = 0x1p-53;
    const order: f64 = @floatFromInt(n);
    const residual_error = 4 * (order + 3) * unit_roundoff;
    const gram_error = 4 * (2 * order + 3) * unit_roundoff;
    const residual_factor: f64 = @floatCast(0.25 * residual_tolerance);
    const gram_factor: f64 = @floatCast(0.25 * orthogonality_tolerance);
    const gram_element_limit = gram_factor / order;

    const words = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(scratch));
    const s_values = words[0..n];
    const s_absolute = words[n..][0..n];
    if (n > 64) return certifyLarge(args, values, vectors, s_values, s_absolute, h_lower, s_lower, false);
    for (values, 0..) |lambda, j| {
        const vector = vectors[j * n ..][0..n];
        const vector_squared = boundedSquaredNorm(vector) orelse return false;
        if (vector_squared == 0) return false;

        var residual_squared: f64 = 0;
        var start: usize = 0;
        if (proof_lanes > 1 and n >= 16) {
            while (start + proof_lanes <= n) : (start += proof_lanes) {
                const batch = proofDots(args, vector, start);
                inline for (0..proof_lanes) |lane| {
                    s_values[start + lane] = batch.s_value[lane];
                    s_absolute[start + lane] = batch.s_absolute[lane];
                    const h: DotEstimate = .{ .value = batch.h_value[lane], .absolute_sum = batch.h_absolute[lane] };
                    const s: DotEstimate = .{ .value = batch.s_value[lane], .absolute_sum = batch.s_absolute[lane] };
                    residual_squared += residualBoundSquared(h, s, lambda, residual_error);
                }
            }
        }
        for (s_values[start..], s_absolute[start..], start..) |*sy, *sy_absolute, i| {
            const h_row = args.h.values[i * args.h.leading_dimension ..][0..n];
            const s_row = args.s.values[i * args.s.leading_dimension ..][0..n];
            const h = ordinaryDot(h_row, vector);
            const s = ordinaryDot(s_row, vector);
            sy.* = s.value;
            sy_absolute.* = s.absolute_sum;
            residual_squared += residualBoundSquared(h, s, lambda, residual_error);
        }
        // The largest column norms lower-bound the operator norms. The
        // residual margin covers rounding in the computed Euclidean norms.
        // The per-column bounds imply the whole-pencil bound by the triangle inequality.
        const column_scale = (h_lower + @abs(lambda) * s_lower) * @sqrt(vector_squared);
        if (!(@sqrt(residual_squared) <= residual_factor * column_scale)) return false;

        for (0..n) |i| {
            const other = vectors[i * n ..][0..n];
            const target: f64 = if (i == j) 1 else 0;
            var gram: f64 = 0;
            var absolute_sum: f64 = 0;
            for (other, s_values, s_absolute) |value, sy, sy_absolute| {
                gram += value * sy;
                absolute_sum += @abs(value) * sy_absolute;
            }
            const deviation = @abs(gram - target);
            const envelope = gram_error * (absolute_sum + target);
            if (!(deviation + envelope <= gram_element_limit)) return false;
        }
    }
    return true;
}

/// Check the original eigenproblem before any output write. Frobenius
/// orthogonality upper-bounds the spectral defect. The largest column norm
/// lower-bounds each operator spectral norm, giving a conservative
/// normalized residual bound for each eigenpair.
fn accuracyMet(args: Arguments, values: []const f64, vectors: []const f64, s_times_vector: []f128) bool {
    const n = values.len;
    const h_norm = normBounds(args.h);
    const s_norm = normBounds(args.s);
    var residual_squared: f128 = 0;
    var vectors_squared: f128 = 0;
    var weighted_vectors_squared: f128 = 0;
    var orthogonality_squared: f128 = 0;
    for (values, 0..) |value, j| {
        const lambda: f128 = value;
        const vector = vectors[j * n ..][0..n];
        const vector_squared = dot(vector, vector);
        if (vector_squared == 0) return false;

        var column_residual_squared: f128 = 0;
        for (s_times_vector, 0..) |*sc, i| {
            // H/S are bit-symmetric, so a contiguous column also gives the row.
            const h_row = args.h.values[i * args.h.leading_dimension ..][0..n];
            const s_row = args.s.values[i * args.s.leading_dimension ..][0..n];
            sc.* = dot(s_row, vector);
            const residual = dot(h_row, vector) - lambda * sc.*;
            column_residual_squared += residual * residual;
        }
        const column_scale = (h_norm.spectral_lower_bound + @abs(lambda) * s_norm.spectral_lower_bound) * @sqrt(vector_squared);
        if (!(@sqrt(column_residual_squared) <= residual_tolerance * column_scale)) return false;
        residual_squared += column_residual_squared;
        vectors_squared += vector_squared;
        weighted_vectors_squared += lambda * lambda * vector_squared;

        for (0..n) |i| {
            const other = vectors[i * n ..][0..n];
            const target: f128 = if (i == j) 1 else 0;
            var inner_product: f128 = 0;
            for (other, s_times_vector) |c, sc| inner_product += @as(f128, c) * sc;
            const defect = inner_product - target;
            orthogonality_squared += defect * defect;
        }
    }
    const residual_scale = h_norm.frobenius * @sqrt(vectors_squared) + s_norm.frobenius * @sqrt(weighted_vectors_squared);
    return @sqrt(residual_squared) <= residual_tolerance * residual_scale and
        @sqrt(orthogonality_squared) <= orthogonality_tolerance;
}

/// Access to the independent checks for already validated test fixtures.
pub const testing = if (@import("builtin").is_test) struct {
    pub const certified = accuracyCertified;
    pub const ParallelTask = PhaseTask;
    pub const parallel = parallelCertificate;
    pub const compensated = accuracyCompensated;
    pub const compensatedDot = compensated_proof.testingDot;
    pub const wide = accuracyMet;
    pub const sizeSupported = certificateSizeSupported;
    pub const controlsSupported = defaultFloatControls;
} else struct {};

fn solveBatchedQl(packet: *symmetric_tridiagonal.NativePacket) void {
    if (comptime integrated_x86) {
        switch (client.selectedTier()) {
            .x86_avx512 => return zynum_internal_ql_f64_x86_avx512(packet),
            .x86_avx2_fma => return zynum_internal_ql_f64_x86_avx2_fma(packet),
            else => {},
        }
    }
    if (comptime @import("builtin").target.cpu.arch == .x86_64 and @import("zynum-build-options").dynamic_dispatch) {
        if (client.callX86Fma(.transform_solveBatchedQl, void, .{packet})) return;
    }
    packet.result = symmetric_tridiagonal.solveWithReplayExecutor(
        packet.matrix,
        packet.diagonal,
        packet.work,
        packet.vectors,
        packet.options,
        packet.replay,
        packet.executor,
    );
}

// Bridge the selected numerical tier to the same resource batch that owns
// the triangular and verification phases. A replay failure is recorded here
// and propagated before any further numerical work or public publication.
fn solveBatchedQlWithPhases(packet: *symmetric_tridiagonal.NativePacket, batch: anytype, report: *execution.CallReport) Error!void {
    if (comptime @TypeOf(batch) == @TypeOf(null)) return solveBatchedQl(packet);
    if (batch.values.len <= 1 or packet.diagonal.len < symmetric_tridiagonal.parallel_replay_min_order) return solveBatchedQl(packet);

    const Owner = struct {
        batch: @TypeOf(batch),
        report: *execution.CallReport,
        failure: ?Error = null,

        fn submit(raw: *anyopaque, callback: execution.TaskFn, data: *const anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (!defaultFloatControls()) {
                self.failure = error.Unsupported;
                return false;
            }
            @memset(self.batch.values, .{ .replay = .{ .callback = callback, .data = data } });
            submitPhase(self.batch, PhaseTask.runReplay, self.report) catch |err| {
                self.failure = err;
                return false;
            };
            if (!defaultFloatControls()) {
                self.failure = error.Unsupported;
                return false;
            }
            for (self.batch.values) |*item| {
                if (!item.replay.controls_ok) {
                    self.failure = error.Unsupported;
                    return false;
                }
            }
            return true;
        }
    };
    var owner: Owner = .{ .batch = batch, .report = report };
    var executor: symmetric_tridiagonal.ReplayExecutor = .{
        .context = &owner,
        .task_count = batch.values.len,
        .submit_fn = Owner.submit,
    };
    packet.executor = &executor;
    solveBatchedQl(packet);
    packet.executor = null;
    if (owner.failure) |err| return err;
}

fn solveStaged(
    comptime algorithm: Algorithm,
    operation: *const execution.Operation,
    args: Arguments,
    dim: views.BlasInt,
    square: usize,
    work: []f64,
    measured_s_times_vector: []f128,
    max_iterations: ?usize,
    proof_batch: anytype,
    report: *execution.CallReport,
) Error!ResultFor(algorithm) {
    const n: usize = @intCast(dim);
    const reduced = work[0..square];
    const lower = work[square .. 2 * square];
    const standard_work = work[2 * square .. 3 * square];
    const vectors = work[3 * square .. 4 * square];
    const values = work[4 * square ..];
    pack(args.h, reduced);
    pack(args.s, lower);

    const factor = try factorization.realCholeskyFactorizeDetailedAdmitted(operation, f64, view(lower, dim), .lower);
    switch (factor.status) {
        .complete => {},
        .not_positive_definite => return .{ .status = .not_positive_definite, .failing_pivot = factor.failing_pivot },
        .nonfinite_arithmetic => return .{ .status = .nonfinite_arithmetic },
    }

    // Form L^-1 H L^-T. Transposing between left solves applies the second
    // solve from the right, using symmetry of the input. The resulting matrix
    // is symmetric up to rounding in the two triangular solves.
    const l = columnMajor(lower, n).asConst();
    const b = columnMajor(reduced, n);
    const use_batches = algorithm == .ql and n >= 16 and defaultFloatControls();
    try lowerStaged(l, b, .normal, use_batches, proof_batch, report);
    if (!allFinite(reduced)) return .{ .status = .nonfinite_arithmetic };
    for (0..n) |j| for (j + 1..n) |i| {
        std.mem.swap(f64, &reduced[i + j * n], &reduced[j + i * n]);
    };
    try lowerStaged(l, b, .normal, use_batches, proof_batch, report);
    if (!allFinite(reduced)) return .{ .status = .nonfinite_arithmetic };

    for (0..n) |j| for (j + 1..n) |i| {
        const a = &reduced[i + j * n];
        const transposed = reduced[j + i * n];
        if (a.* != transposed) a.* = a.* * 0.5 + transposed * 0.5;
    };
    var result: ResultFor(algorithm) = switch (algorithm) {
        .jacobi => jacobi: {
            const standard = try symmetric_eigen.decomposeAdmitted(
                operation,
                f64,
                view(reduced, dim).asConst(),
                .lower,
                view(standard_work, dim),
                values,
                view(vectors, dim),
                args.options,
            );
            break :jacobi .{
                .status = switch (standard.status) {
                    .converged => .converged,
                    .iteration_limit => .iteration_limit,
                    .nonfinite_iteration, .eigenvalue_out_of_range => .nonfinite_arithmetic,
                },
                .sweeps = standard.sweeps,
            };
        },
        .ql => ql: {
            const columns = columnMajor(vectors, n);
            const standard = if (use_batches) batched: {
                var packet: symmetric_tridiagonal.NativePacket = .{
                    .matrix = reduced,
                    .diagonal = values,
                    .work = standard_work,
                    .vectors = columns,
                    .options = .{ .max_iterations = max_iterations },
                    .replay = if (comptime @TypeOf(proof_batch) == @TypeOf(null)) .original else .tiled_sweeps,
                };
                try solveBatchedQlWithPhases(&packet, proof_batch, report);
                break :batched packet.result;
            } else symmetric_tridiagonal.solve(reduced, values, standard_work, columns, .{ .max_iterations = max_iterations });
            break :ql .{
                .status = switch (standard.status) {
                    .converged => .converged,
                    .iteration_limit => .iteration_limit,
                    .nonfinite_input, .range_limit => .nonfinite_arithmetic,
                },
                .iterations = standard.iterations,
            };
        },
    };
    if (result.status != .converged) return result;

    // Backtransform the orthonormal eigenvectors to the S metric.
    try lowerStaged(l, columnMajor(vectors, n), .transposed, use_batches, proof_batch, report);
    if (!allFinite(vectors)) {
        result.status = .nonfinite_arithmetic;
        return result;
    }

    // Reuse the three dead matrices for S*C, error bounds, and the
    // ordered Gram contributions. The wide verifier may reuse the third
    // region only after the synchronous proof returns.
    const certified = if (comptime @TypeOf(proof_batch) == @TypeOf(null))
        accuracyCertified(args, values, vectors, measured_s_times_vector) or
            certifyCompensated(args, values, vectors, work[0 .. 2 * square])
    else
        try parallelCertificate(args, values, vectors, reduced, lower, standard_work, proof_batch, report);
    if (!certified and !accuracyMet(args, values, vectors, measured_s_times_vector)) {
        result.status = .accuracy_not_met;
        return result;
    }

    @memcpy(args.eigenvalues[0..n], values);
    for (0..n) |j| {
        @memcpy(args.coefficients.values[j * args.coefficients.leading_dimension ..][0..n], vectors[j * n ..][0..n]);
    }
    return result;
}

/// Solve H C = S C diag(lambda) with ascending eigenvalues. H and S are full,
/// finite, bit-symmetric real matrices. Both input matrices may share storage.
/// The used writable spans (including inter-column padding) must be disjoint
/// from each other and both inputs. Unused output padding and tails survive.
/// One provider scratch lease stages the full result and checks backward
/// residual (1e-12) and metric orthogonality (1e-10) in the original problem.
/// A conservative binary64 certificate can establish both bounds. Every
/// inconclusive case receives the full binary128 verification. Numerical
/// failure, invalid extents or arguments, and allocation rejection preserve
/// both outputs.
/// The caller owns admission; the solver returns with its scratch released.
pub fn solveAdmitted(
    operation: *const execution.Operation,
    args: Arguments,
    report: *execution.CallReport,
) Error!Result {
    return solveAdmittedImpl(.jacobi, false, operation, args, null, report);
}

/// Solve using a real Householder reduction and checked tridiagonal QL.
pub fn solveAdmittedQl(operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport) Error!QlResult {
    return solveAdmittedImpl(.ql, false, operation, args, max_iterations, report);
}

/// Same QL iteration and publication contract. Checked synchronous
/// phases may solve independent RHS panels and verify the original pencil.
pub fn solveAdmittedQlParallel(operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport) Error!QlResult {
    if (!defaultFloatControls()) {
        report.* = .{};
        return error.Unsupported;
    }
    const result = try solveAdmittedImpl(.ql, true, operation, args, max_iterations, report);
    // A release callback runs after publication. Never advertise valid
    // results if it left the caller with unsupported control settings.
    if (!defaultFloatControls()) {
        if (report.output == .complete) report.output = .partial_or_invalid;
        return error.Unsupported;
    }
    return result;
}

fn checkLease(leased: storage.ByteRange, backing: []const storage.ByteRange, excluded: []const ScratchExclusion) Error!void {
    for (backing) |range| {
        if (storage.overlaps(leased, range)) return error.InvalidProvider;
    }
    for (excluded) |range| {
        if (storage.overlaps(leased, range)) return error.InvalidProvider;
    }
}

fn solveAdmittedImpl(comptime algorithm: Algorithm, comptime parallel: bool, operation: *const execution.Operation, args: Arguments, max_iterations: ?usize, report: *execution.CallReport) Error!ResultFor(algorithm) {
    _ = operation.borrowedContext();
    report.* = .{};
    const n = args.h.row_count;
    if (args.h.column_count != n or args.s.row_count != n or args.s.column_count != n or
        args.coefficients.row_count != n or args.coefficients.column_count != n)
        return error.DimensionMismatch;
    const dim = std.math.cast(views.BlasInt, n) orelse return error.ExtentOverflow;
    const square = std.math.mul(usize, n, n) catch return error.ExtentOverflow;
    const length = try workspaceLength(square, n);

    const h = try byteRange(args.h.values[0..try matrixExtent(args.h)]);
    const s = try byteRange(args.s.values[0..try matrixExtent(args.s)]);
    const c = try byteRange(args.coefficients.values[0..try matrixExtent(args.coefficients)]);
    if (args.eigenvalues.len < n) return error.BufferTooSmall;
    const values = try byteRange(args.eigenvalues[0..n]);
    if (storage.overlaps(h, c) or storage.overlaps(s, c) or
        storage.overlaps(h, values) or storage.overlaps(s, values) or storage.overlaps(c, values))
        return error.AliasingNotAllowed;
    const backing = [_]storage.ByteRange{
        try byteRange(args.h.values),
        try byteRange(args.s.values),
        try byteRange(args.coefficients.values),
        try byteRange(args.eigenvalues),
    };
    try checkSymmetric(args.h);
    try checkSymmetric(args.s);

    const result: ResultFor(algorithm) = if (n == 0) .{ .status = .converged } else if (parallel and n > 64 and n <= 4096) parallel_result: {
        // The task descriptors, claims and staged arrays share one lease.
        // No output belongs to a task, even when submission fails midway.
        errdefer report.output = .unchanged;
        const resources = execution.admittedResources(operation);
        const panels = (n + proof.Batch.capacity - 1) / proof.Batch.capacity;
        const count = resources.taskCount(panels, 1);
        var batch = try resources.acquireBatch(PhaseTask, count, f128, leaseWords(length), report);
        defer batch.release(report);
        const raw = batch.backing();
        const leased = storage.byteRange(@intFromPtr(raw.ptr), raw.len) catch return error.ExtentOverflow;
        try checkLease(leased, &backing, args.excluded_scratch);
        if (parallel and !defaultFloatControls()) return error.Unsupported;
        const workspace = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(batch.workspace));
        const s_times_vector = batch.workspace[square..][0..n];
        break :parallel_result try solveStaged(algorithm, operation, args, dim, square, workspace[0..length], s_times_vector, max_iterations, &batch, report);
    } else result: {
        // One aligned block for f64 staging. Reuse the standard eigensolver
        // workspace afterward for an f128 column of S*C.
        var scratch = try execution.acquireOperationScratch(operation, f128, leaseWords(length), report);
        defer scratch.release(report);
        const workspace = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(scratch.values));
        const leased = try byteRange(workspace);
        try checkLease(leased, &backing, args.excluded_scratch);
        if (parallel and !defaultFloatControls()) return error.Unsupported;
        var scalar_product: [1]f128 = undefined;
        const s_times_vector: []f128 = if (n == 1) &scalar_product else scratch.values[square..][0..n];
        break :result try solveStaged(algorithm, operation, args, dim, square, workspace[0..length], s_times_vector, max_iterations, null, report);
    };
    report.output = if (result.status == .converged) .complete else .unchanged;
    return result;
}
