// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Checked standard and generalized eigensolves on caller-owned column-major matrices.

const execution = @import("zynum-execution");
const dense = @import("../numerics/dense.zig");
const storage = @import("../numerics/storage.zig");
const C128 = @import("../numerics/complex.zig").scalar.ComplexF64;
const core = @import("core/hermitian_eigen.zig");
const symmetric = @import("generalized_symmetric_eigen.zig");
const hermitian = @import("generalized_hermitian_eigen.zig");

/// Size and alignment of the solver's single provider scratch lease.
pub const WorkspaceRequirement = struct { bytes: usize, alignment: usize };

/// An empty real problem requires no scratch lease.
pub fn symmetricF64Workspace(order: usize) error{ExtentOverflow}!WorkspaceRequirement {
    return .{ .bytes = try symmetric.workspaceBytes(order), .alignment = symmetric.workspace_alignment };
}

/// Complex problems require a positive order.
pub fn hermitianC128Workspace(order: usize) error{ ExtentOverflow, InvalidLength }!WorkspaceRequirement {
    return .{ .bytes = try hermitian.workspaceBytes(order), .alignment = hermitian.workspace_alignment };
}

/// The standard solver only needs the dense basis when vectors are requested.
/// Zero order requires no scratch. The byte count includes all staging.
pub fn hermitianC128NativeWorkspace(order: usize, vectors: bool) error{ExtentOverflow}!WorkspaceRequirement {
    const count = core.nativeStandardWorkspaceLength(order, vectors) catch return error.ExtentOverflow;
    const T = core.NativeTrialComplex;
    return .{ .bytes = count * @sizeOf(T), .alignment = @alignOf(T) };
}

pub const HermitianC128Native = struct {
    pub const Result = core.NativeStandardResult;
    pub const Error = execution.ExecutionError || core.NativeStandardError;

    matrix: dense.ConstMatrix(C128),
    /// Only this triangle and the real parts of the diagonal are read.
    triangle: core.Triangle = .lower,
    eigenvalues: []f64,
    /// Null computes only the eigenvalues. Otherwise each column receives
    /// the normalized eigenvector for the corresponding eigenvalue.
    eigenvectors: ?dense.Matrix(C128) = null,
    /// Maximum shifted QL steps. Null selects the default of 30 per row.
    max_iterations: ?usize = null,
};

/// Solve A*v = lambda*v in binary64. Accuracy is normwise, so eigenvalues
/// near zero may have large relative errors. The floating-point environment
/// must use round-to-nearest with gradual underflow. No metric is required.
///
/// All backing slices, the Context and the report must be disjoint. Publish
/// the ascending spectrum and optional basis together on convergence only.
/// The input, including ignored entries and padding, is preserved.
pub fn hermitianC128Native(context: *execution.Context, args: HermitianC128Native, report: *execution.CallReport) HermitianC128Native.Error!HermitianC128Native.Result {
    const operands = [_]storage.ByteRange{
        try backingRange(args.matrix.values),
        try backingRange(args.eigenvalues),
        if (args.eigenvectors) |z| try backingRange(z.values) else .{ .start = 0, .end = 0 },
    };
    var call = try admitOperands(context, &operands, report);
    defer call.operation.end();
    const problem = core.NativeStandard.prepare(args.matrix, args.triangle, args.eigenvalues, args.eigenvectors) catch |err| return switch (err) {
        error.SizeOverflow, error.InvalidLength => error.ExtentOverflow,
        else => err,
    };
    if (problem.workspace_length == 0) {
        report.output = .complete;
        return .{ .status = .converged };
    }
    var lease = try execution.acquireOperationScratch(&call.operation, core.NativeTrialComplex, problem.workspace_length, report);
    defer lease.release(report);
    const leased = try backingRange(lease.values);
    for (call.excluded_scratch) |range| {
        if (storage.overlaps(leased, range)) return error.InvalidProvider;
    }
    const result = problem.solve(lease.values, args.max_iterations) catch |err| return switch (err) {
        error.AliasingNotAllowed => error.InvalidProvider,
        else => err,
    };
    if (result.status == .converged) report.output = .complete;
    return result;
}

pub const SymmetricF64 = struct {
    matrix: dense.ConstMatrix(f64),
    metric: dense.ConstMatrix(f64),
    eigenvalues: []f64,
    eigenvectors: dense.Matrix(f64),
    options: @FieldType(symmetric.Arguments, "options") = .{},
};

pub const SymmetricF64Ql = struct {
    matrix: dense.ConstMatrix(f64),
    metric: dense.ConstMatrix(f64),
    eigenvalues: []f64,
    eigenvectors: dense.Matrix(f64),
    /// Maximum shifted QL iterations. Null selects the default of 30 per row.
    max_iterations: ?usize = null,
};

pub const HermitianC128 = struct {
    matrix: dense.ConstMatrix(C128),
    metric: dense.ConstMatrix(C128),
    eigenvalues: []f64,
    eigenvectors: dense.Matrix(C128),
    options: @FieldType(hermitian.Arguments, "options") = .{},
};

pub const HermitianC128Ql = struct {
    matrix: dense.ConstMatrix(C128),
    metric: dense.ConstMatrix(C128),
    eigenvalues: []f64,
    eigenvectors: dense.Matrix(C128),
    /// Maximum shifted QL iterations. Null selects the default of 30 per row.
    max_iterations: ?usize = null,
};

/// Solve A*v = lambda*B*v for symmetric A and positive-definite symmetric B.
/// On convergence, write sorted eigenvalues and B-orthonormal eigenvectors.
/// The Context, report, and all declared operand storage must remain live
/// through return. The report and Context each require disjoint storage.
/// Once that disjointness is checked, the report is reset before admission.
/// A valid empty real problem converges without requesting scratch.
pub fn symmetricF64(context: *execution.Context, args: SymmetricF64, report: *execution.CallReport) symmetric.Error!symmetric.Result {
    return solve(symmetric, context, args, report);
}

/// Solve the symmetric-definite problem using real Householder reduction and
/// implicit QL iteration. Borrowing and checked publication follow symmetricF64.
pub fn symmetricF64Ql(context: *execution.Context, args: SymmetricF64Ql, report: *execution.CallReport) symmetric.Error!symmetric.QlResult {
    var call = try admit(context, args, report);
    defer call.operation.end();
    return symmetric.solveAdmittedQl(&call.operation, .{
        .h = args.matrix,
        .s = args.metric,
        .eigenvalues = args.eigenvalues,
        .coefficients = args.eigenvectors,
        .excluded_scratch = &call.excluded_scratch,
    }, args.max_iterations, report);
}

/// Solve the corresponding Hermitian-definite problem with complex matrices
/// and real eigenvalues. The same borrowing rules apply. The order must be
/// positive.
pub fn hermitianC128(context: *execution.Context, args: HermitianC128, report: *execution.CallReport) hermitian.Error!hermitian.Result {
    return solve(hermitian, context, args, report);
}

/// Solve the Hermitian-definite problem using widened Householder reduction
/// and implicit QL iteration. Borrowing and checked publication follow
/// hermitianC128. The result reports QL iterations.
pub fn hermitianC128Ql(context: *execution.Context, args: HermitianC128Ql, report: *execution.CallReport) hermitian.Error!hermitian.QlResult {
    var call = try admit(context, args, report);
    defer call.operation.end();
    return hermitian.solveAdmittedQl(&call.operation, .{
        .h = args.matrix,
        .s = args.metric,
        .eigenvalues = args.eigenvalues,
        .coefficients = args.eigenvectors,
        .excluded_scratch = &call.excluded_scratch,
    }, args.max_iterations, report);
}

/// Opt in to a binary64 trial with normwise pencil residual and metric
/// orthogonality bounds. Disjoint spectral enclosures match the sorted
/// eigenvalues and certify their signs. Relative eigenvalue accuracy can be
/// weaker for small values. For example, a relative difference of 0.195%
/// from the widened result can satisfy the normwise bounds. Individual
/// eigenvector accuracy depends on its spectral separation.
///
/// Unresolved enclosures use widened QL. The reported iterations describe
/// the returned solve and exclude iterations of a rejected trial. Borrowing
/// and checked publication follow hermitianC128Ql.
pub fn hermitianC128QlCertified(context: *execution.Context, args: HermitianC128Ql, report: *execution.CallReport) hermitian.Error!hermitian.CertifiedQlResult {
    var call = try admit(context, args, report);
    defer call.operation.end();
    return hermitian.solveAdmittedQlCertified(&call.operation, .{
        .h = args.matrix,
        .s = args.metric,
        .eigenvalues = args.eigenvalues,
        .coefficients = args.eigenvectors,
        .excluded_scratch = &call.excluded_scratch,
    }, args.max_iterations, report);
}

fn controlRange(pointer: anytype) error{ExtentOverflow}!storage.ByteRange {
    const T = @typeInfo(@TypeOf(pointer)).pointer.child;
    return storage.byteRange(@intFromPtr(pointer), @sizeOf(T)) catch error.ExtentOverflow;
}

fn backingRange(values: anytype) error{ExtentOverflow}!storage.ByteRange {
    const T = @typeInfo(@TypeOf(values)).pointer.child;
    const bytes = storage.byteLength(values.len, @sizeOf(T)) catch return error.ExtentOverflow;
    return storage.byteRange(@intFromPtr(values.ptr), bytes) catch error.ExtentOverflow;
}

const Admission = struct {
    operation: execution.Operation,
    excluded_scratch: [2]storage.ByteRange,
};

const AdmissionError = error{ ExtentOverflow, AliasingNotAllowed, ContextClosing, CounterOverflow };

fn admit(context: *execution.Context, args: anytype, report: *execution.CallReport) AdmissionError!Admission {
    const backing = [_]storage.ByteRange{
        try backingRange(args.matrix.values),
        try backingRange(args.metric.values),
        try backingRange(args.eigenvalues),
        try backingRange(args.eigenvectors.values),
    };
    return admitOperands(context, &backing, report);
}

fn admitOperands(context: *execution.Context, backing: []const storage.ByteRange, report: *execution.CallReport) AdmissionError!Admission {
    const report_range = try controlRange(report);
    const context_range = try controlRange(context);
    if (storage.overlaps(report_range, context_range)) return error.AliasingNotAllowed;
    for (backing) |range| {
        if (storage.overlaps(report_range, range) or storage.overlaps(context_range, range))
            return error.AliasingNotAllowed;
    }

    report.* = .{};
    const operation = context.begin() catch |err| return switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
    return .{ .operation = operation, .excluded_scratch = .{ report_range, context_range } };
}

fn solve(comptime solver: type, context: *execution.Context, args: anytype, report: *execution.CallReport) solver.Error!solver.Result {
    var call = try admit(context, args, report);
    defer call.operation.end();
    return solver.solveAdmitted(&call.operation, .{
        .h = args.matrix,
        .s = args.metric,
        .eigenvalues = args.eigenvalues,
        .coefficients = args.eigenvectors,
        .options = args.options,
        .excluded_scratch = &call.excluded_scratch,
    }, report);
}
