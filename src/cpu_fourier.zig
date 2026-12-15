// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Versioned, caller-owned Fourier plans for the standalone CPU SDK.
const std = @import("std");
const core = @import("zynum-core");
const abi = @import("cpu_abi.zig");
const storage = core.internal.numerics.Storage;
const Fft = core.fft;
const Poisson = core.periodic_fourier.Plan;
const C64 = core.ComplexF32;
const C128 = core.ComplexF64;
const Read = abi.ConstBufferView;
const Write = abi.BufferView;

const Shape = extern struct {
    nx: i64 = 0,
    ny: i64 = 0,
    nz: i64 = 0,

    fn axes(self: Shape) ![3]usize {
        if (self.nx <= 0 or self.ny <= 0 or self.nz <= 0) return error.InvalidDimension;
        return .{ @intCast(self.nx), @intCast(self.ny), @intCast(self.nz) };
    }

    fn line(self: Shape) bool {
        return self.nx == 1 and self.ny == 1;
    }
};

const FftSize = extern struct {
    status: abi.Status,
    points: i64 = 0,
    spectrum_elements: i64 = 0,
    table_elements: i64 = 0,
    complex_workspace_elements: i64 = 0,
    real_workspace_elements: i64 = 0,
    ieee_workspace_elements: i64 = 0,
};

const empty: Read = .{ .data = null, .elements = 0 };

const FftPlan = extern struct {
    status: abi.Status,
    precision: u32 = 0,
    shape: Shape = .{},
    table: Read = empty,
};

const GridSize = extern struct {
    status: abi.Status,
    points: i64 = 0,
    table_elements: i64 = 0,
    line_elements: i64 = 0,
};

const GridPlan = extern struct {
    status: abi.Status,
    shape: Shape = .{},
    inv_hx2: f64 = 0,
    inv_hy2: f64 = 0,
    inv_hz2: f64 = 0,
    table: Read = empty,
    multipliers: Read = empty,
};

const GridReport = extern struct {
    status: abi.Status,
    has_residual: u32 = 0,
    rhs_mean: f64 = 0,
    projected_rhs_l2: f64 = 0,
    solution_mean: f64 = 0,
    residual_l2: f64 = 0,
    tolerance_l2: f64 = 0,
};

fn layout(comptime T: type, comptime size: usize, comptime offsets: []const usize) void {
    const fields = std.meta.fieldNames(T);
    if (@sizeOf(T) != size or @alignOf(T) != 8 or fields.len != offsets.len)
        @compileError("Fourier descriptor layout: " ++ @typeName(T));
    for (fields, offsets) |field, offset| {
        if (@offsetOf(T, field) != offset) @compileError("Fourier field offset: " ++ field);
    }
}

comptime {
    if (@sizeOf(C64) != 8 or @alignOf(C64) != 4 or @offsetOf(C64, "re") != 0 or @offsetOf(C64, "im") != 4)
        @compileError("CPU complex f32 layout");
    layout(Shape, 24, &.{ 0, 8, 16 });
    layout(FftSize, 56, &.{ 0, 8, 16, 24, 32, 40, 48 });
    layout(FftPlan, 48, &.{ 0, 4, 8, 32 });
    layout(GridSize, 32, &.{ 0, 8, 16, 24 });
    layout(GridPlan, 88, &.{ 0, 8, 32, 40, 48, 56, 72 });
    layout(GridReport, 48, &.{ 0, 4, 8, 16, 24, 32, 40 });
}

fn status(err: anyerror) abi.Status {
    return switch (err) {
        error.UnsupportedFactor => 19,
        error.UnsupportedFloatingPointMode => 20,
        error.InvalidTolerance => abi.statusCode(error.InvalidCoefficient),
        error.NonFiniteResult => abi.numerical_failure,
        error.WorkspaceTooSmall => abi.statusCode(error.ResourceBudgetExceeded),
        else => abi.statusCode(err),
    };
}

fn borrowed(view: Write) Read {
    return .{ .data = view.data, .elements = view.elements };
}

fn range(values: anytype) !storage.ByteRange {
    return storage.byteRange(@intFromPtr(values.ptr), try storage.byteLength(values.len, @sizeOf(std.meta.Elem(@TypeOf(values)))));
}

// The Zig plans retain only the initialized prefix. The C descriptor keeps
// the whole capacity, so even unused elements stay protected during a call.
fn protect(values: anytype, others: []const storage.ByteRange) !void {
    const full = try range(values);
    for (others) |other| if (storage.overlaps(full, other)) return error.AliasingNotAllowed;
}

const Precision = enum(u32) { c64 = 1, c128 = 2 };
const Operation = enum(u32) { forward = 1, backward, real_forward, real_backward, ieee_forward, ieee_backward };

fn precisionType(comptime kind: Precision) type {
    return if (kind == .c64) C64 else C128;
}

fn fftSize(comptime C: type, shape: Shape) !FftSize {
    const axes = try shape.axes();
    const s = try Fft.NativeTensorPlan(C).requirements(&axes);
    return .{
        .status = abi.ok,
        .points = @intCast(s.points),
        .spectrum_elements = @intCast(s.spectrum_elements),
        .table_elements = @intCast(s.table_elements),
        .complex_workspace_elements = @intCast(if (shape.line()) s.points else s.workspace_elements),
        .real_workspace_elements = @intCast(s.workspace_elements),
        .ieee_workspace_elements = @intCast(if (shape.line()) 0 else s.ieee_workspace_elements),
    };
}

pub export fn zynum_fft_requirements_v1(shape: Shape, precision: u32) callconv(.c) FftSize {
    const kind = std.enums.fromInt(Precision, precision) orelse return .{ .status = status(error.InvalidFlag) };
    return switch (kind) {
        inline else => |k| fftSize(precisionType(k), shape) catch |err| .{ .status = status(err) },
    };
}

fn initFft(comptime C: type, shape: Shape, table: Write) !void {
    const axes = try shape.axes();
    _ = try Fft.NativeTensorPlan(C).init(&axes, try abi.writeBuffer(C, table));
}

pub export fn zynum_fft_init_v1(shape: Shape, precision: u32, table: Write) callconv(.c) FftPlan {
    const kind = std.enums.fromInt(Precision, precision) orelse return .{ .status = status(error.InvalidFlag) };
    switch (kind) {
        inline else => |k| initFft(precisionType(k), shape, table) catch |err| return .{ .status = status(err) },
    }
    return .{ .status = abi.ok, .precision = precision, .shape = shape, .table = borrowed(table) };
}

fn runFft(comptime C: type, plan: FftPlan, op: Operation, input: Read, output: Write, workspace: Write) !void {
    const R = if (C == C64) f32 else f64;
    const axes = try plan.shape.axes();
    const Tensor = Fft.NativeTensorPlan(C);
    const sizes = try Tensor.requirements(&axes);
    const table = try abi.readBuffer(C, plan.table);
    const work = try abi.writeBuffer(C, workspace);
    if (table.len < sizes.table_elements) return error.BufferTooSmall;
    const is_line = plan.shape.line();
    const need = switch (op) {
        .forward, .backward => if (is_line) sizes.points else sizes.workspace_elements,
        .real_forward, .real_backward => sizes.workspace_elements,
        .ieee_forward, .ieee_backward => if (is_line) 0 else sizes.ieee_workspace_elements,
    };
    if (work.len < need) return error.WorkspaceTooSmall;
    const tensor = Tensor{ .shape = &axes, .roots = table[0..sizes.table_elements] };
    switch (op) {
        .real_forward => {
            const src = try abi.readBuffer(R, input);
            const dst = try abi.writeBuffer(C, output);
            try protect(table, &.{ try range(work), try range(dst) });
            try tensor.forwardReal(src, dst, work);
        },
        .real_backward => {
            const src = try abi.readBuffer(C, input);
            const dst = try abi.writeBuffer(R, output);
            try protect(table, &.{ try range(work), try range(dst) });
            try tensor.backwardReal(src, dst, work);
        },
        else => {
            const src = try abi.readBuffer(C, input);
            const dst = try abi.writeBuffer(C, output);
            try protect(table, &.{ try range(work), try range(dst) });
            const dir: Fft.Direction = if (op == .forward or op == .ieee_forward) .forward else .backward;
            const ieee = op == .ieee_forward or op == .ieee_backward;
            if (is_line) {
                const line = Fft.NativePlan(C){ .roots = tensor.roots };
                if (ieee) {
                    // An oversized, unused scratch view is still exclusive.
                    try protect(work, &.{ try range(src), try range(dst) });
                    return line.executeIeee(dir, src, dst);
                }
                return line.execute(dir, src, dst, work);
            }
            if (ieee) return tensor.executeIeee(dir, src, dst, work);
            return tensor.execute(dir, src, dst, work);
        },
    }
}

pub export fn zynum_fft_execute_v1(plan: FftPlan, operation: u32, input: Read, output: Write, workspace: Write) callconv(.c) abi.Status {
    if (plan.status != abi.ok) return status(error.InvalidFlag);
    const kind = std.enums.fromInt(Precision, plan.precision) orelse return status(error.InvalidFlag);
    const op = std.enums.fromInt(Operation, operation) orelse return status(error.InvalidFlag);
    switch (kind) {
        inline else => |k| runFft(precisionType(k), plan, op, input, output, workspace) catch |err| return status(err),
    }
    return abi.ok;
}

pub export fn zynum_grid_fourier_requirements_f64_v1(shape: Shape) callconv(.c) GridSize {
    const axes = shape.axes() catch |err| return .{ .status = status(err) };
    const sizes = Poisson.requirements(axes) catch |err| return .{ .status = status(err) };
    return .{ .status = abi.ok, .points = @intCast(sizes.points), .table_elements = @intCast(sizes.table_elements), .line_elements = @intCast(sizes.line_elements) };
}

fn initGrid(shape: Shape, weights: [3]f64, table: Write, multipliers: Write) !void {
    const axes = try shape.axes();
    _ = try Poisson.init(axes, weights, try abi.writeBuffer(C128, table), try abi.writeBuffer(f64, multipliers));
}

pub export fn zynum_grid_fourier_init_f64_v1(shape: Shape, inv_hx2: f64, inv_hy2: f64, inv_hz2: f64, table: Write, multipliers: Write) callconv(.c) GridPlan {
    initGrid(shape, .{ inv_hx2, inv_hy2, inv_hz2 }, table, multipliers) catch |err| return .{ .status = status(err) };
    return .{
        .status = abi.ok,
        .shape = shape,
        .inv_hx2 = inv_hx2,
        .inv_hy2 = inv_hy2,
        .inv_hz2 = inv_hz2,
        .table = borrowed(table),
        .multipliers = borrowed(multipliers),
    };
}

fn solveGrid(plan: GridPlan, input: Read, output: Write, grid: Write, lines: Write, tolerance: Poisson.Tolerance) !Poisson.Report {
    if (plan.status != abi.ok) return error.InvalidFlag;
    const shape = try plan.shape.axes();
    const sizes = try Poisson.requirements(shape);
    const table = try abi.readBuffer(C128, plan.table);
    const multipliers = try abi.readBuffer(f64, plan.multipliers);
    const src = try abi.readBuffer(f64, input);
    const dst = try abi.writeBuffer(f64, output);
    const work = try abi.writeBuffer(f64, grid);
    const line_work = try abi.writeBuffer(C128, lines);
    if (table.len < sizes.table_elements or multipliers.len < sizes.multiplier_elements)
        return error.BufferTooSmall;
    if (work.len < sizes.grid_elements or line_work.len < sizes.line_elements) return error.WorkspaceTooSmall;
    const operands = [_]storage.ByteRange{ try range(src), try range(dst), try range(work), try range(line_work) };
    try protect(table, &operands);
    try protect(multipliers, &operands);
    try protect(table, &.{try range(multipliers)});
    const solver = Poisson{
        .shape = shape,
        .inv_h2 = .{ plan.inv_hx2, plan.inv_hy2, plan.inv_hz2 },
        .roots = table[0..sizes.table_elements],
        .inverse = multipliers[0..sizes.multiplier_elements],
    };
    // Both work arrays are supplied explicitly. The serial operation has
    // no scratch budget and cannot request additional memory.
    var backing = std.heap.FixedBufferAllocator.init(&.{});
    var resources = core.explicit.SerialResources.init(backing.allocator(), 0);
    var context = resources.initContext();
    var report: core.explicit.CallReport = .{};
    const outcome = solver.solve(&context, src, dst, .{ .grid = work, .lines = line_work }, tolerance);
    _ = context.requestClose();
    if (context.tryProgressClose(&report) != .closed) return error.InternalError;
    return outcome;
}

pub export fn zynum_grid_fourier_poisson_f64_v1(plan: GridPlan, rhs: Read, solution: Write, grid: Write, lines: Write, absolute_tolerance_l2: f64, relative_tolerance: f64) callconv(.c) GridReport {
    const r = solveGrid(plan, rhs, solution, grid, lines, .{
        .absolute_l2 = absolute_tolerance_l2,
        .relative = relative_tolerance,
    }) catch |err| return .{ .status = status(err) };
    return .{
        .status = if (r.status == .converged) abi.ok else abi.numerical_failure,
        .has_residual = 1,
        .rhs_mean = r.rhs_mean,
        .projected_rhs_l2 = r.projected_rhs_l2,
        .solution_mean = r.solution_mean,
        .residual_l2 = r.residual_l2,
        .tolerance_l2 = r.tolerance_l2,
    };
}
