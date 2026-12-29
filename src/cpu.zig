// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Standalone CPU C operations with caller-owned workspace.
const std = @import("std");
const core = @import("zynum-core");
const abi = @import("cpu_abi.zig");
const foreign_storage = @import("numerics/foreign_storage.zig");
const explicit = core.explicit;
const storage = core.internal.numerics.Storage;
const ComplexF64 = core.ComplexF64;

comptime {
    _ = @import("cpu_fourier.zig");
    _ = @import("cpu_sparse.zig");
    if (core.lapack.PivotInt != core.BlasInt)
        @compileError("CPU matrix views and LAPACK must use the same index width");
    if (@sizeOf(ComplexF64) != 16 or @alignOf(ComplexF64) != 8)
        @compileError("CPU complex f64 layout");
    if (@offsetOf(ComplexF64, "re") != 0 or @offsetOf(ComplexF64, "im") != 8)
        @compileError("CPU complex f64 component offsets");
}

const DenseShape = struct {
    rows: core.BlasInt,
    columns: core.BlasInt,
    leading_dimension: core.BlasInt,
};

fn denseShape(descriptor: anytype) !DenseShape {
    const max_index = std.math.maxInt(core.BlasInt);
    if (descriptor.rows < 0 or descriptor.rows > max_index or
        descriptor.columns < 0 or descriptor.columns > max_index) return error.InvalidDimension;
    if (descriptor.leading_dimension < 0 or descriptor.leading_dimension > max_index)
        return error.InvalidLeadingDimension;
    const capacity = try foreign_storage.count(descriptor.storage.elements);
    if (descriptor.rows != 0 and descriptor.columns != 0 and descriptor.leading_dimension < descriptor.rows)
        return error.InvalidLeadingDimension;
    const extent = try storage.columnMajorExtent(
        @intCast(descriptor.rows),
        @intCast(descriptor.columns),
        @intCast(descriptor.leading_dimension),
    );
    if (capacity < extent) return error.BufferTooSmall;
    return .{
        .rows = @intCast(descriptor.rows),
        .columns = @intCast(descriptor.columns),
        .leading_dimension = @intCast(descriptor.leading_dimension),
    };
}

fn checkByteExtent(comptime T: type, count: usize) !void {
    if (try storage.byteLength(count, @sizeOf(T)) > std.math.maxInt(isize))
        return error.SizeOverflow;
}

fn declaredRange(comptime T: type, values: []const T) !storage.ByteRange {
    const bytes = try storage.byteLength(values.len, @sizeOf(T));
    return storage.byteRange(@intFromPtr(values.ptr), bytes);
}

fn checkWorkspace(workspace: []u8, operands: []const storage.ByteRange) !void {
    const scratch = try declaredRange(u8, workspace);
    for (operands) |operand| {
        if (storage.overlaps(scratch, operand)) return error.AliasingNotAllowed;
    }
}

fn OperationOutput(comptime operation: anytype) type {
    const function = @typeInfo(@TypeOf(operation)).@"fn";
    return @typeInfo(function.return_type.?).error_union.payload;
}

fn runWithWorkspace(comptime operation: anytype, args: anytype, workspace: []u8) !OperationOutput(operation) {
    // Create every owner at its final stack address before lending it out.
    var backing = std.heap.FixedBufferAllocator.init(workspace);
    var resources = explicit.SerialResources.init(backing.allocator(), workspace.len);
    var context = resources.initContext();
    var report: explicit.CallReport = .{};
    const result = operation(&context, args, &report);
    _ = context.requestClose();
    if (context.tryProgressClose(&report) != .closed) return error.InternalError;
    return result;
}

fn gemm(
    comptime T: type,
    comptime operation: anytype,
    comptime left: core.MatrixTransform,
    comptime right: core.MatrixTransform,
    a: abi.ConstMatrixView,
    b: abi.ConstMatrixView,
    c: abi.MatrixView,
    alpha: T,
    beta: T,
    workspace: abi.Workspace,
) !void {
    const a_shape = try denseShape(a);
    const b_shape = try denseShape(b);
    const c_shape = try denseShape(c);
    const a_values = try abi.readBuffer(T, a.storage);
    const b_values = try abi.readBuffer(T, b.storage);
    const c_values = try abi.writeBuffer(T, c.storage);
    const scratch = try abi.workspaceBytes(workspace);
    try checkWorkspace(scratch, &.{
        try declaredRange(T, a_values),
        try declaredRange(T, b_values),
        try declaredRange(T, c_values),
    });

    const Product = if (T == f64) explicit.MatrixProductF64 else explicit.MatrixProductC128;
    const args: Product = .{
        .left_matrix = .{
            .values = a_values,
            .row_count = a_shape.rows,
            .column_count = a_shape.columns,
            .leading_dimension = a_shape.leading_dimension,
            .operation = left,
        },
        .right_matrix = .{
            .values = b_values,
            .row_count = b_shape.rows,
            .column_count = b_shape.columns,
            .leading_dimension = b_shape.leading_dimension,
            .operation = right,
        },
        .result_matrix = .{
            .values = c_values,
            .row_count = c_shape.rows,
            .column_count = c_shape.columns,
            .leading_dimension = c_shape.leading_dimension,
        },
        .product_scale = alpha,
        .result_scale = beta,
    };
    try runWithWorkspace(operation, args, scratch);
}

fn gridDimension(value: i64) !usize {
    if (value < 0) return error.InvalidDimension;
    return std.math.cast(usize, value) orelse error.SizeOverflow;
}

fn gridShape(dimensions: [3]i64) ![3]usize {
    return .{
        try gridDimension(dimensions[0]),
        try gridDimension(dimensions[1]),
        try gridDimension(dimensions[2]),
    };
}

fn gridLength(shape: [3]usize) !usize {
    for (shape) |extent| if (extent == 0) return 0;
    const plane = std.math.mul(usize, shape[0], shape[1]) catch return error.SizeOverflow;
    return std.math.mul(usize, plane, shape[2]) catch error.SizeOverflow;
}

fn periodicLaplacian(input: abi.ConstBufferView, output: abi.BufferView, dimensions: [3]i64, inv_h2: [3]f64, workspace: abi.Workspace) !void {
    const shape = try gridShape(dimensions);
    const length = try gridLength(shape);
    try checkByteExtent(f64, length);
    const input_values = try abi.readBuffer(f64, input);
    const output_values = try abi.writeBuffer(f64, output);
    if (input_values.len < length or output_values.len < length) return error.BufferTooSmall;
    const scratch = try abi.workspaceBytes(workspace);
    try checkWorkspace(scratch, &.{
        try declaredRange(f64, input_values),
        try declaredRange(f64, output_values),
    });

    // The stencil checks alignment even for an empty view. Use real aligned
    // storage instead of the buffer view helper's unspecified empty-slice address.
    var empty_storage: [1]f64 = undefined;
    const empty: []f64 = empty_storage[0..0];
    const args: explicit.PeriodicLaplacianF64 = .{
        .shape = shape,
        .input = if (input_values.len == 0) empty else input_values,
        .output = if (output_values.len == 0) empty else output_values,
        .inv_h2 = inv_h2,
    };
    try runWithWorkspace(explicit.periodicLaplacianF64, args, scratch);
}

const PeriodicPoissonOptions = extern struct {
    nx: i64,
    ny: i64,
    nz: i64,
    inv_hx2: f64,
    inv_hy2: f64,
    inv_hz2: f64,
    absolute_tolerance_l2: f64,
    relative_tolerance: f64,
    max_iterations: u32,
};

const PeriodicPoissonSize = extern struct {
    status: abi.Status,
    points: i64 = 0,
    workspace_bytes: i64 = 0,
};

const PeriodicPoissonReport = extern struct {
    status: abi.Status,
    termination_reason: u32 = 0,
    iterations: u64 = 0,
    action_count: u64 = 0,
    residual_l2: f64 = 0,
    solution_mean: f64 = 0,
    has_final: u32 = 0,
};

const periodic_solve_alignment = @max(@alignOf(f64), core.native_grid.serial_scratch_alignment);

const PeriodicSolveLayout = struct {
    problem: explicit.PeriodicSolveF64,
    solver: explicit.PeriodicSolveRequirementsF64,
    arena_offset: usize,
    capacity: usize,
};

fn periodicSolveLayout(options: PeriodicPoissonOptions) !PeriodicSolveLayout {
    const shape = try gridShape(.{ options.nx, options.ny, options.nz });
    for (shape) |axis| if (axis == 0) return error.InvalidDimension;
    const problem: explicit.PeriodicSolveF64 = .{
        .shape = shape,
        .inv_h2 = .{ options.inv_hx2, options.inv_hy2, options.inv_hz2 },
        .max_iterations = options.max_iterations,
        .absolute_tolerance_l2 = options.absolute_tolerance_l2,
        .relative_tolerance = options.relative_tolerance,
    };
    const solver = explicit.periodicSolveRequirementsF64(problem) catch |err| return switch (err) {
        // Dimension validity was handled above. The remaining query checks
        // cover spacings and tolerances.
        error.InvalidArgument => error.InvalidCoefficient,
        error.ExtentOverflow => error.SizeOverflow,
    };
    // query() already bounds solver.workspace_bytes by the signed address
    // range, leaving headroom to align the small provider arena safely.
    const arena_offset = std.mem.alignForward(usize, solver.workspace_bytes, periodic_solve_alignment);
    const allocation_bytes = std.math.add(usize, arena_offset, core.native_grid.serial_scratch_bytes) catch return error.SizeOverflow;
    const capacity = std.math.add(usize, allocation_bytes, periodic_solve_alignment - 1) catch return error.SizeOverflow;
    try checkByteExtent(u8, capacity);
    return .{ .problem = problem, .solver = solver, .arena_offset = arena_offset, .capacity = capacity };
}

fn periodicSolve(rhs: abi.ConstBufferView, initial: ?abi.ConstBufferView, solution: abi.BufferView, options: PeriodicPoissonOptions, workspace: abi.Workspace, report: *explicit.PeriodicSolveReportF64) !void {
    const layout = try periodicSolveLayout(options);
    const rhs_values = try abi.readBuffer(f64, rhs);
    const solution_values = try abi.writeBuffer(f64, solution);
    if (rhs_values.len < layout.solver.points or solution_values.len < layout.solver.points)
        return error.BufferTooSmall;
    const initial_values: ?[]const f64 = if (initial) |view| blk: {
        const values = try abi.readBuffer(f64, view);
        if (values.len < layout.solver.points) return error.BufferTooSmall;
        break :blk values;
    } else null;
    const scratch = try abi.workspaceBytes(workspace);
    const input_range = try declaredRange(f64, rhs_values);
    const output_range = try declaredRange(f64, solution_values);
    if (storage.overlaps(input_range, output_range)) return error.AliasingNotAllowed;
    try checkWorkspace(scratch, &.{ input_range, output_range });
    if (initial_values) |values| {
        const initial_range = try declaredRange(f64, values);
        if (storage.overlaps(initial_range, output_range) and
            (initial_range.start != output_range.start or initial_range.end != output_range.end))
            return error.AliasingNotAllowed;
        try checkWorkspace(scratch, &.{initial_range});
    }
    if (scratch.len < layout.capacity) return error.OutOfMemory;

    const padding = (0 -% @intFromPtr(scratch.ptr)) & (periodic_solve_alignment - 1);
    const aligned = scratch[padding..];
    const solver_bytes: []align(@alignOf(f64)) u8 = @alignCast(aligned[0..layout.solver.workspace_bytes]);
    const solver_workspace = std.mem.bytesAsSlice(f64, solver_bytes);
    const arena = aligned[layout.arena_offset..][0..core.native_grid.serial_scratch_bytes];

    // Each serial stencil borrows the arena and returns its single lease
    // before the next action. Solver vectors occupy the separate typed prefix.
    var allocator = std.heap.FixedBufferAllocator.init(arena);
    var resources = explicit.SerialResources.init(allocator.allocator(), arena.len);
    var context = resources.initContext();
    const result = if (initial_values) |values|
        explicit.periodicSolveWithInitialF64(&context, layout.problem, rhs_values, values, solution_values, solver_workspace, report)
    else
        explicit.periodicSolveF64(&context, layout.problem, rhs_values, solution_values, solver_workspace, report);
    _ = context.requestClose();
    var close_report: explicit.CallReport = .{};
    if (context.tryProgressClose(&close_report) != .closed) return error.InternalError;
    // The problem was already validated. The solver's InvalidArgument here
    // is the check for nonfinite elements in the input grids.
    result catch |err| return switch (err) {
        error.InvalidArgument => error.NonFiniteInput,
        else => err,
    };
}

comptime {
    if (@sizeOf(PeriodicPoissonOptions) != 72 or @alignOf(PeriodicPoissonOptions) != 8 or
        @sizeOf(PeriodicPoissonSize) != 24 or @alignOf(PeriodicPoissonSize) != 8 or
        @sizeOf(PeriodicPoissonReport) != 48 or @alignOf(PeriodicPoissonReport) != 8)
        @compileError("periodic Poisson ABI sizes");
    if (@offsetOf(PeriodicPoissonOptions, "max_iterations") != 64 or
        @offsetOf(PeriodicPoissonSize, "status") != 0 or
        @offsetOf(PeriodicPoissonSize, "points") != 8 or
        @offsetOf(PeriodicPoissonSize, "workspace_bytes") != 16 or
        @offsetOf(PeriodicPoissonReport, "status") != 0 or
        @offsetOf(PeriodicPoissonReport, "termination_reason") != 4 or
        @offsetOf(PeriodicPoissonReport, "iterations") != 8 or
        @offsetOf(PeriodicPoissonReport, "action_count") != 16 or
        @offsetOf(PeriodicPoissonReport, "residual_l2") != 24 or
        @offsetOf(PeriodicPoissonReport, "solution_mean") != 32 or
        @offsetOf(PeriodicPoissonReport, "has_final") != 40)
        @compileError("periodic Poisson ABI field offsets");
}

pub export fn zynum_grid_periodic_poisson_requirements_f64_v1(options: PeriodicPoissonOptions) callconv(.c) PeriodicPoissonSize {
    const layout = periodicSolveLayout(options) catch |err|
        return .{ .status = abi.statusCode(err), .points = 0, .workspace_bytes = 0 };
    return .{ .status = abi.ok, .points = @intCast(layout.solver.points), .workspace_bytes = @intCast(layout.capacity) };
}

fn periodicPoissonReport(rhs: abi.ConstBufferView, initial: ?abi.ConstBufferView, solution: abi.BufferView, options: PeriodicPoissonOptions, workspace: abi.Workspace) PeriodicPoissonReport {
    var report: explicit.PeriodicSolveReportF64 = .{};
    periodicSolve(rhs, initial, solution, options, workspace, &report) catch |err|
        return .{ .status = abi.statusCode(err) };
    var result: PeriodicPoissonReport = .{ .status = abi.ok, .termination_reason = @backingInt(report.stop_reason) };
    if (report.stop_reason != .converged) result.status = abi.numerical_failure;
    if (report.solver) |solver| {
        result.iterations = @intCast(solver.iterations);
        result.action_count = @intCast(solver.action_count);
    }
    if (report.final) |final| {
        result.has_final = 1;
        result.residual_l2 = final.residual_l2;
        result.solution_mean = final.solution_mean;
    }
    return result;
}

pub export fn zynum_grid_periodic_poisson_f64_v1(rhs: abi.ConstBufferView, solution: abi.BufferView, options: PeriodicPoissonOptions, workspace: abi.Workspace) callconv(.c) PeriodicPoissonReport {
    return periodicPoissonReport(rhs, null, solution, options, workspace);
}

pub export fn zynum_grid_periodic_poisson_with_initial_f64_v1(rhs: abi.ConstBufferView, initial: abi.ConstBufferView, solution: abi.BufferView, options: PeriodicPoissonOptions, workspace: abi.Workspace) callconv(.c) PeriodicPoissonReport {
    return periodicPoissonReport(rhs, initial, solution, options, workspace);
}

const GeneralizedEigenReport = extern struct {
    status: abi.Status,
    termination_reason: u32 = 0,
    iterations: u64 = 0,
    failing_pivot: u64 = 0,
};

comptime {
    if (@sizeOf(GeneralizedEigenReport) != 24 or @alignOf(GeneralizedEigenReport) != 8 or
        @offsetOf(GeneralizedEigenReport, "status") != 0 or
        @offsetOf(GeneralizedEigenReport, "termination_reason") != 4 or
        @offsetOf(GeneralizedEigenReport, "iterations") != 8 or
        @offsetOf(GeneralizedEigenReport, "failing_pivot") != 16)
        @compileError("generalized eigen ABI layout");
}

fn generalizedEigenWorkspace(comptime T: type, order: i64) !usize {
    if (order <= 0 or order > std.math.maxInt(core.BlasInt)) return error.InvalidDimension;
    const requirement = if (T == f64)
        try explicit.eigen.symmetricF64Workspace(@intCast(order))
    else
        try explicit.eigen.hermitianC128Workspace(@intCast(order));
    // The provider takes its single lease from the front of the workspace.
    // Allow the caller to pass an arbitrary byte address.
    const capacity = std.math.add(usize, requirement.bytes, requirement.alignment - 1) catch return error.SizeOverflow;
    try checkByteExtent(u8, capacity);
    return capacity;
}

fn generalizedEigenRequirements(comptime T: type, order: i64) abi.WorkspaceSize {
    const bytes = generalizedEigenWorkspace(T, order) catch |err| return .{ .status = abi.statusCode(err) };
    return .{ .status = abi.ok, .workspace_bytes = @intCast(bytes) };
}

fn generalizedEigen(comptime T: type, a: abi.ConstMatrixView, b: abi.ConstMatrixView, eigenvalues: abi.BufferView, eigenvectors: abi.MatrixView, max_iterations: i64, workspace: abi.Workspace) !GeneralizedEigenReport {
    if (max_iterations < -1) return error.InvalidLength;
    const limit: ?usize = if (max_iterations == -1) null else std.math.cast(usize, max_iterations) orelse return error.SizeOverflow;
    const a_shape = try denseShape(a);
    const b_shape = try denseShape(b);
    const vector_shape = try denseShape(eigenvectors);
    if (a_shape.rows != a_shape.columns or b_shape.rows != a_shape.rows or b_shape.columns != a_shape.rows or
        vector_shape.rows != a_shape.rows or vector_shape.columns != a_shape.rows)
        return error.DimensionMismatch;
    const capacity = try generalizedEigenWorkspace(T, a_shape.rows);
    const a_values = try abi.readBuffer(T, a.storage);
    const b_values = try abi.readBuffer(T, b.storage);
    const values = try abi.writeBuffer(f64, eigenvalues);
    const vectors = try abi.writeBuffer(T, eigenvectors.storage);
    const scratch = try abi.workspaceBytes(workspace);
    if (values.len < a_shape.rows) return error.BufferTooSmall;

    const a_range = try declaredRange(T, a_values);
    const b_range = try declaredRange(T, b_values);
    const value_range = try declaredRange(f64, values);
    const vector_range = try declaredRange(T, vectors);
    if (storage.overlaps(value_range, vector_range) or
        storage.overlaps(value_range, a_range) or storage.overlaps(value_range, b_range) or
        storage.overlaps(vector_range, a_range) or storage.overlaps(vector_range, b_range))
        return error.AliasingNotAllowed;
    try checkWorkspace(scratch, &.{ a_range, b_range, value_range, vector_range });
    if (scratch.len < capacity) return error.OutOfMemory;

    const Args = if (T == f64) explicit.eigen.SymmetricF64Ql else explicit.eigen.HermitianC128Ql;
    const solve = if (T == f64) explicit.eigen.symmetricF64Ql else explicit.eigen.hermitianC128Ql;
    const order: usize = @intCast(a_shape.rows);
    const args: Args = .{
        .matrix = .{ .values = a_values, .row_count = order, .column_count = order, .leading_dimension = @intCast(a_shape.leading_dimension) },
        .metric = .{ .values = b_values, .row_count = order, .column_count = order, .leading_dimension = @intCast(b_shape.leading_dimension) },
        .eigenvalues = values,
        .eigenvectors = .{ .values = vectors, .row_count = order, .column_count = order, .leading_dimension = @intCast(vector_shape.leading_dimension) },
        .max_iterations = limit,
    };
    const report = try runWithWorkspace(solve, args, scratch);
    return .{
        .status = if (report.status == .converged) abi.ok else abi.numerical_failure,
        .termination_reason = switch (report.status) {
            .converged => 1,
            .not_positive_definite => 2,
            .iteration_limit => 3,
            .nonfinite_arithmetic => 4,
            .accuracy_not_met => 5,
        },
        .iterations = @intCast(report.iterations),
        .failing_pivot = @intCast(report.failing_pivot),
    };
}

pub export fn zynum_dense_generalized_eigen_requirements_f64_v1(order: i64) callconv(.c) abi.WorkspaceSize {
    return generalizedEigenRequirements(f64, order);
}

pub export fn zynum_dense_generalized_eigen_requirements_c128_v1(order: i64) callconv(.c) abi.WorkspaceSize {
    return generalizedEigenRequirements(ComplexF64, order);
}

pub export fn zynum_dense_generalized_eigen_f64_v1(a: abi.ConstMatrixView, b: abi.ConstMatrixView, eigenvalues: abi.BufferView, eigenvectors: abi.MatrixView, max_iterations: i64, workspace: abi.Workspace) callconv(.c) GeneralizedEigenReport {
    return generalizedEigen(f64, a, b, eigenvalues, eigenvectors, max_iterations, workspace) catch |err| .{ .status = abi.statusCode(err) };
}

pub export fn zynum_dense_generalized_eigen_c128_v1(a: abi.ConstMatrixView, b: abi.ConstMatrixView, eigenvalues: abi.BufferView, eigenvectors: abi.MatrixView, max_iterations: i64, workspace: abi.Workspace) callconv(.c) GeneralizedEigenReport {
    return generalizedEigen(ComplexF64, a, b, eigenvalues, eigenvectors, max_iterations, workspace) catch |err| .{ .status = abi.statusCode(err) };
}

const spectral = explicit.spectral;
const ChebyshevApply = *const fn (?*anyopaque, abi.ConstMatrixView, abi.MatrixView) callconv(.c) i32;

const ChebyshevReport = extern struct {
    status: abi.Status,
    phase: u32 = 0,
    callbacks_returned: u64 = 0,
    order: i64 = -1,
    callback_order: i64 = -1,
    callback_status: i32 = 0,
};

comptime {
    if (@sizeOf(ChebyshevReport) != 40 or @alignOf(ChebyshevReport) != 8 or
        @offsetOf(ChebyshevReport, "status") != 0 or @offsetOf(ChebyshevReport, "phase") != 4 or
        @offsetOf(ChebyshevReport, "callbacks_returned") != 8 or
        @offsetOf(ChebyshevReport, "order") != 16 or @offsetOf(ChebyshevReport, "callback_order") != 24 or
        @offsetOf(ChebyshevReport, "callback_status") != 32)
        @compileError("Chebyshev ABI layout");
}

const ChebyshevWorkspace = struct {
    elements: usize,
    capacity: usize,

    fn init(kind: spectral.Kind, rows: i64, columns: i64, orders: i64) !ChebyshevWorkspace {
        if (rows < 0 or rows > std.math.maxInt(core.BlasInt) or
            columns < 0 or columns > std.math.maxInt(core.BlasInt)) return error.InvalidDimension;
        if (orders < 1 or orders > std.math.maxInt(core.BlasInt)) return error.InvalidLength;
        const elements = try spectral.workspaceElements(kind, @intCast(rows), @intCast(columns), @intCast(orders));
        const bytes = try storage.byteLength(elements, @sizeOf(f64));
        if (bytes == 0) return .{ .elements = 0, .capacity = 0 };
        const capacity = std.math.add(usize, bytes, @alignOf(f64) - 1) catch return error.SizeOverflow;
        try checkByteExtent(u8, capacity);
        return .{ .elements = elements, .capacity = capacity };
    }

    fn borrow(self: ChebyshevWorkspace, bytes: []u8) ![]f64 {
        if (bytes.len < self.capacity) return error.OutOfMemory;
        if (self.elements == 0) return &.{};
        const padding = (0 -% @intFromPtr(bytes.ptr)) & (@alignOf(f64) - 1);
        const aligned: []align(@alignOf(f64)) u8 = @alignCast(bytes[padding..][0 .. self.elements * @sizeOf(f64)]);
        return std.mem.bytesAsSlice(f64, aligned);
    }
};

const ChebyshevCallback = struct {
    apply: ChebyshevApply,
    data: ?*anyopaque,
    status: i32 = 0,

    fn call(raw: ?*anyopaque, _: *explicit.Context, input: explicit.ConstColumnMajorMatrix(f64), output: explicit.ColumnMajorMatrix(f64)) !void {
        const self: *ChebyshevCallback = @ptrCast(@alignCast(raw.?));
        // The borrowed panel is compact. A callback that leaves a cell
        // unwritten cannot accidentally reuse a previous recurrence value.
        @memset(output.values, std.math.nan(f64));
        const source: abi.ConstMatrixView = .{
            .storage = .{ .data = if (input.values.len == 0) null else input.values.ptr, .elements = @intCast(input.values.len) },
            .rows = @intCast(input.row_count),
            .columns = @intCast(input.column_count),
            .leading_dimension = @intCast(input.leading_dimension),
        };
        const destination: abi.MatrixView = .{
            .storage = .{ .data = if (output.values.len == 0) null else output.values.ptr, .elements = @intCast(output.values.len) },
            .rows = @intCast(output.row_count),
            .columns = @intCast(output.column_count),
            .leading_dimension = @intCast(output.leading_dimension),
        };
        self.status = self.apply(self.data, source, destination);
        if (self.status != 0) return error.CallbackRejected;
    }
};

fn chebyshev(comptime kind: spectral.Kind, comptime native_f64: bool, input: abi.ConstMatrixView, output: abi.MatrixView, coefficients_or_orders: if (kind == .series) abi.ConstBufferView else i64, lower: f64, upper: f64, apply: ?ChebyshevApply, data: ?*anyopaque, workspace: abi.Workspace) !ChebyshevReport {
    const callback = apply orelse return error.NullPointer;
    if (!std.math.isFinite(lower) or !std.math.isFinite(upper) or !(lower < upper)) return error.InvalidCoefficient;
    _ = try denseShape(input);
    _ = try denseShape(output);
    const orders = if (kind == .series) coefficients_or_orders.elements else coefficients_or_orders;
    const layout = try ChebyshevWorkspace.init(kind, input.rows, input.columns, orders);
    if (output.rows != (if (kind == .series) input.rows else orders) or output.columns != input.columns)
        return error.DimensionMismatch;

    const input_values = try abi.readBuffer(f64, input.storage);
    const output_values = try abi.writeBuffer(f64, output.storage);
    const coefficients: []const f64 = if (kind == .series) try abi.readBuffer(f64, coefficients_or_orders) else &.{};
    const scratch = try abi.workspaceBytes(workspace);
    const coefficient_range = try declaredRange(f64, coefficients);
    const output_range = try declaredRange(f64, output_values);
    if (storage.overlaps(coefficient_range, output_range)) return error.AliasingNotAllowed;
    try checkWorkspace(scratch, &.{ try declaredRange(f64, input_values), output_range, coefficient_range });

    const work = try layout.borrow(scratch);
    const source: explicit.ConstColumnMajorMatrix(f64) = .{
        .values = input_values,
        .row_count = @intCast(input.rows),
        .column_count = @intCast(input.columns),
        .leading_dimension = @intCast(input.leading_dimension),
    };
    const destination: explicit.ColumnMajorMatrix(f64) = .{
        .values = output_values,
        .row_count = @intCast(output.rows),
        .column_count = @intCast(output.columns),
        .leading_dimension = @intCast(output.leading_dimension),
    };
    var bridge: ChebyshevCallback = .{ .apply = callback, .data = data };
    const operator: spectral.Operator = .{ .context = &bridge, .apply = ChebyshevCallback.call };

    // The recurrence uses the typed caller buffer directly. This lightweight
    // owner supplies just the lifetime required by the explicit Zig interface.
    var allocator = std.heap.FixedBufferAllocator.init(&.{});
    var resources = explicit.SerialResources.init(allocator.allocator(), 0);
    var context = resources.initContext();
    var report: spectral.Report = .{};
    const run_series = if (native_f64) spectral.seriesNativeF64 else spectral.series;
    const run_moments = if (native_f64) spectral.momentsNativeF64 else spectral.moments;
    const outcome = if (kind == .series) run_series(&context, .{
        .input = source,
        .output = destination,
        .workspace = work,
        .coefficients = coefficients,
        .lower = lower,
        .upper = upper,
        .operator = operator,
    }, &report) else run_moments(&context, .{
        .input = source,
        .output = destination,
        .workspace = work,
        .orders = @intCast(orders),
        .lower = lower,
        .upper = upper,
        .operator = operator,
    }, &report);
    _ = context.requestClose();
    var close_report: explicit.CallReport = .{};
    if (context.tryProgressClose(&close_report) != .closed) return error.InternalError;

    return .{
        .status = abi.statusCode(outcome),
        .phase = switch (report.phase) {
            .validation => 0,
            .admission => 1,
            .initialize => 2,
            .apply => 3,
            .recurrence => 4,
            .moment => 5,
            .commit => 6,
            .complete => 7,
        },
        .callback_status = bridge.status,
        .callbacks_returned = @intCast(report.callbacks_returned),
        .order = if (report.order) |order| @intCast(order) else -1,
        .callback_order = if (report.callback_order) |order| @intCast(order) else -1,
    };
}

pub export fn zynum_spectral_chebyshev_requirements_f64_v1(kind: u32, rows: i64, columns: i64, orders: i64) callconv(.c) abi.WorkspaceSize {
    const operation: spectral.Kind = switch (kind) {
        1 => .series,
        2 => .moments,
        else => return .{ .status = abi.statusCode(error.InvalidFlag) },
    };
    const layout = ChebyshevWorkspace.init(operation, rows, columns, orders) catch |err| return .{ .status = abi.statusCode(err) };
    return .{ .status = abi.ok, .workspace_bytes = @intCast(layout.capacity) };
}

pub export fn zynum_spectral_chebyshev_series_f64_v1(input: abi.ConstMatrixView, output: abi.MatrixView, coefficients: abi.ConstBufferView, lower: f64, upper: f64, apply: ?ChebyshevApply, data: ?*anyopaque, workspace: abi.Workspace) callconv(.c) ChebyshevReport {
    return chebyshev(.series, false, input, output, coefficients, lower, upper, apply, data, workspace) catch |err| .{ .status = abi.statusCode(err) };
}

pub export fn zynum_spectral_chebyshev_moments_f64_v1(input: abi.ConstMatrixView, output: abi.MatrixView, orders: i64, lower: f64, upper: f64, apply: ?ChebyshevApply, data: ?*anyopaque, workspace: abi.Workspace) callconv(.c) ChebyshevReport {
    return chebyshev(.moments, false, input, output, orders, lower, upper, apply, data, workspace) catch |err| .{ .status = abi.statusCode(err) };
}

pub export fn zynum_spectral_chebyshev_series_native_f64_v1(input: abi.ConstMatrixView, output: abi.MatrixView, coefficients: abi.ConstBufferView, lower: f64, upper: f64, apply: ?ChebyshevApply, data: ?*anyopaque, workspace: abi.Workspace) callconv(.c) ChebyshevReport {
    return chebyshev(.series, true, input, output, coefficients, lower, upper, apply, data, workspace) catch |err| .{ .status = abi.statusCode(err) };
}

pub export fn zynum_spectral_chebyshev_moments_native_f64_v1(input: abi.ConstMatrixView, output: abi.MatrixView, orders: i64, lower: f64, upper: f64, apply: ?ChebyshevApply, data: ?*anyopaque, workspace: abi.Workspace) callconv(.c) ChebyshevReport {
    return chebyshev(.moments, true, input, output, orders, lower, upper, apply, data, workspace) catch |err| .{ .status = abi.statusCode(err) };
}

pub export fn zynum_dense_gemm_f64_nn_v1(a: abi.ConstMatrixView, b: abi.ConstMatrixView, c: abi.MatrixView, alpha: f64, beta: f64, workspace: abi.Workspace) callconv(.c) abi.Status {
    return abi.statusCode(gemm(f64, explicit.matrixMultiplyF64NN, .normal, .normal, a, b, c, alpha, beta, workspace));
}

pub export fn zynum_dense_gemm_f64_tn_v1(a: abi.ConstMatrixView, b: abi.ConstMatrixView, c: abi.MatrixView, alpha: f64, beta: f64, workspace: abi.Workspace) callconv(.c) abi.Status {
    return abi.statusCode(gemm(f64, explicit.matrixMultiplyF64TN, .transposed, .normal, a, b, c, alpha, beta, workspace));
}

pub export fn zynum_dense_gemm_f64_nt_v1(a: abi.ConstMatrixView, b: abi.ConstMatrixView, c: abi.MatrixView, alpha: f64, beta: f64, workspace: abi.Workspace) callconv(.c) abi.Status {
    return abi.statusCode(gemm(f64, explicit.matrixMultiplyF64NT, .normal, .transposed, a, b, c, alpha, beta, workspace));
}

pub export fn zynum_dense_gemm_c128_tn_v1(a: abi.ConstMatrixView, b: abi.ConstMatrixView, c: abi.MatrixView, alpha: ComplexF64, beta: ComplexF64, workspace: abi.Workspace) callconv(.c) abi.Status {
    return abi.statusCode(gemm(ComplexF64, explicit.matrixMultiplyC128TN, .transposed, .normal, a, b, c, alpha, beta, workspace));
}

pub export fn zynum_dense_gemm_c128_nc_v1(a: abi.ConstMatrixView, b: abi.ConstMatrixView, c: abi.MatrixView, alpha: ComplexF64, beta: ComplexF64, workspace: abi.Workspace) callconv(.c) abi.Status {
    return abi.statusCode(gemm(ComplexF64, explicit.matrixMultiplyC128NC, .normal, .adjoint, a, b, c, alpha, beta, workspace));
}

pub export fn zynum_grid_periodic_laplacian_f64_v1(input: abi.ConstBufferView, output: abi.BufferView, nx: i64, ny: i64, nz: i64, inv_hx2: f64, inv_hy2: f64, inv_hz2: f64, workspace: abi.Workspace) callconv(.c) abi.Status {
    return abi.statusCode(periodicLaplacian(input, output, .{ nx, ny, nz }, .{ inv_hx2, inv_hy2, inv_hz2 }, workspace));
}
