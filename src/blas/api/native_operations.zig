// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Typed BLAS operations with an explicit execution context.
const std = @import("std");
const storage = @import("../../numerics/storage.zig");
const execution = @import("zynum-execution");
const views = @import("views.zig");
const aliasing = @import("aliasing.zig");
const core = @import("../core/operand_kernels.zig");

pub const MatrixProductF64 = struct {
    left_matrix: views.ConstMatrix(f64),
    right_matrix: views.ConstMatrix(f64),
    result_matrix: views.Matrix(f64),
    product_scale: f64 = 1,
    result_scale: f64 = 0,
};
pub const NativeError = views.Error || execution.ExecutionError;

/// Column-major FP64 NN GEMM. Validation precedes admission, allocation, and
/// every output write in all optimization modes. The borrowed buffers must
/// remain valid until this synchronous call returns.
pub fn matrixMultiplyF64NN(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    report.* = .{};
    const a = args.left_matrix;
    const b = args.right_matrix;
    const c = args.result_matrix;
    try a.check();
    try b.check();
    try c.check();
    if (a.operation != .normal or b.operation != .normal) return error.Unsupported;
    if (a.column_count != b.row_count or a.row_count != c.row_count or b.column_count != c.column_count) return error.DimensionMismatch;
    try aliasing.ensureNoMatrixOverlap(f64, a, c);
    try aliasing.ensureNoMatrixOverlap(f64, b, c);
    var operation = context.begin() catch |err| return switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
    defer operation.end();
    try core.multiplyF64NNExplicit(&operation, .{
        .left = .{ .values = a.values.ptr, .row_count = a.row_count, .column_count = a.column_count, .leading_dimension = a.leading_dimension },
        .right = .{ .values = b.values.ptr, .row_count = b.row_count, .column_count = b.column_count, .leading_dimension = b.leading_dimension },
        .output = .{ .values = c.values.ptr, .row_count = c.row_count, .column_count = c.column_count, .leading_dimension = c.leading_dimension },
        .product_scale = args.product_scale,
        .output_scale = args.result_scale,
    }, report);
}

/// Column-major FP64 TN. Views retain physical dimensions: A(k,m) must
/// explicitly carry .transposed, B(k,n) must carry .normal, and C is (m,n).
/// Validation and the one admission cover both synchronous provider phases.
pub fn matrixMultiplyF64TN(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    report.* = .{};
    const a = args.left_matrix;
    const b = args.right_matrix;
    const c = args.result_matrix;
    try a.check();
    try b.check();
    try c.check();
    if (a.operation != .transposed or b.operation != .normal) return error.Unsupported;
    if (a.row_count != b.row_count or a.column_count != c.row_count or b.column_count != c.column_count) return error.DimensionMismatch;
    try aliasing.ensureNoMatrixOverlap(f64, a, c);
    try aliasing.ensureNoMatrixOverlap(f64, b, c);
    var operation = context.begin() catch |err| return switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
    defer operation.end();
    try core.multiplyF64TNExplicit(&operation, .{
        .left = .{ .values = a.values.ptr, .row_count = a.row_count, .column_count = a.column_count, .leading_dimension = a.leading_dimension, .transpose = .trans },
        .right = .{ .values = b.values.ptr, .row_count = b.row_count, .column_count = b.column_count, .leading_dimension = b.leading_dimension },
        .output = .{ .values = c.values.ptr, .row_count = c.row_count, .column_count = c.column_count, .leading_dimension = c.leading_dimension },
        .product_scale = args.product_scale,
        .output_scale = args.result_scale,
    }, report);
}

pub const ComplexF64 = views.ComplexF64;
/// Column-major FP64 NT, physical A(m,k), B(n,k), C(m,n). One admission
/// spans provider packing of B and the original explicit NN Core.
pub fn matrixMultiplyF64NT(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    return multiplyNT(.pack_right, context, args, .{}, report);
}

/// Column-major FP64 NT over borrowed, strided operands. Each worker
/// consumes physical B(n,k) directly and accumulates in increasing K.
pub fn matrixMultiplyF64NTOrdered(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    return multiplyNT(.ordered, context, args, .{}, report);
}

const AdapterControls = struct { owner: []const u8 = &.{}, result: []const u8 = &.{} };

/// Only the adapter knows the size of its enclosing objects. These spans
/// supplement the typed context and report protected by every ordered call.
pub const adapter = struct {
    pub fn orderedNT(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport, controls: AdapterControls) NativeError!void {
        return multiplyNT(.ordered, context, args, controls, report);
    }
};

// Keep checked byte extents at the API boundary. The scheduler only needs
// to know whether its private lease is safe to initialize.
const ScratchGuard = struct {
    reserved: []const storage.ByteRange,

    pub fn check(self: ScratchGuard, bytes: []const u8) execution.ExecutionError!void {
        const lease = storage.byteRange(@intFromPtr(bytes.ptr), bytes.len) catch return error.InvalidProvider;
        for (self.reserved) |view| if (storage.overlaps(lease, view)) return error.InvalidProvider;
    }
};

fn span(values: anytype) NativeError!storage.ByteRange {
    const bytes = storage.byteLength(values.len, @sizeOf(@TypeOf(values[0]))) catch return error.ExtentOverflow;
    return storage.byteRange(@intFromPtr(values.ptr), bytes) catch error.ExtentOverflow;
}

fn multiplyNT(comptime method: core.NTMethod, context: *execution.Context, args: MatrixProductF64, controls: AdapterControls, report: *execution.CallReport) NativeError!void {
    report.* = .{};
    const a = args.left_matrix;
    const b = args.right_matrix;
    const c = args.result_matrix;
    try a.check();
    try b.check();
    try c.check();
    if (a.operation != .normal or b.operation != .transposed) return error.Unsupported;
    if (a.column_count != b.column_count or a.row_count != c.row_count or b.row_count != c.column_count) return error.DimensionMismatch;
    try aliasing.ensureNoMatrixOverlap(f64, a, c);
    try aliasing.ensureNoMatrixOverlap(f64, b, c);
    const reserved = if (method == .ordered) [_]storage.ByteRange{
        try span(a.values),                                  try span(b.values),                                 try span(c.values),
        try span(@as([]const u8, std.mem.asBytes(context))), try span(@as([]const u8, std.mem.asBytes(report))), try span(controls.owner),
        try span(controls.result),
    } else [0]storage.ByteRange{};
    var operation = context.begin() catch |err| return switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
    defer operation.end();
    try core.multiplyF64NTExplicit(method, &operation, ScratchGuard{ .reserved = &reserved }, .{
        .left = .{ .values = a.values.ptr, .row_count = a.row_count, .column_count = a.column_count, .leading_dimension = a.leading_dimension },
        .right = .{ .values = b.values.ptr, .row_count = b.row_count, .column_count = b.column_count, .leading_dimension = b.leading_dimension, .transpose = .trans },
        .output = .{ .values = c.values.ptr, .row_count = c.row_count, .column_count = c.column_count, .leading_dimension = c.leading_dimension },
        .product_scale = args.product_scale,
        .output_scale = args.result_scale,
    }, report);
}

pub const MatrixProductC128 = struct {
    left_matrix: views.ConstMatrix(ComplexF64),
    right_matrix: views.ConstMatrix(ComplexF64),
    result_matrix: views.Matrix(ComplexF64),
    product_scale: ComplexF64 = .{ .re = 1, .im = 0 },
    result_scale: ComplexF64 = .{ .re = 0, .im = 0 },
};

/// Column-major NC, physical A(m,k), B(n,k), C(m,n). One admission owns
/// all provider scratch and synchronous callbacks; no legacy fallback is used.
/// Alias checks for typed Zig views use logical storage extents, and coefficients
/// follow IEEE arithmetic. The C facade requires finite coefficients and disjoint
/// full declared spans.
pub fn matrixMultiplyC128NC(context: *execution.Context, args: MatrixProductC128, report: *execution.CallReport) NativeError!void {
    return matrixMultiplyC128(.normal, .adjoint, context, args, report);
}

/// Column-major TN, physical A(k,m), B(k,n), C(m,n). The left
/// transform is an ordinary transpose, with no conjugation of A or B.
pub fn matrixMultiplyC128TN(context: *execution.Context, args: MatrixProductC128, report: *execution.CallReport) NativeError!void {
    return matrixMultiplyC128(.transposed, .normal, context, args, report);
}

fn matrixMultiplyC128(comptime left_transform: views.MatrixTransform, comptime right_transform: views.MatrixTransform, context: *execution.Context, args: MatrixProductC128, report: *execution.CallReport) NativeError!void {
    report.* = .{};
    const a = args.left_matrix;
    const b = args.right_matrix;
    const c = args.result_matrix;
    try a.check();
    try b.check();
    try c.check();
    if (a.operation != left_transform or b.operation != right_transform) return error.Unsupported;
    if (a.effectiveColumnCount() != b.effectiveRowCount() or a.effectiveRowCount() != c.row_count or b.effectiveColumnCount() != c.column_count) return error.DimensionMismatch;
    try aliasing.ensureNoMatrixOverlap(ComplexF64, a, c);
    try aliasing.ensureNoMatrixOverlap(ComplexF64, b, c);
    var operation = context.begin() catch |err| return switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
    defer operation.end();
    const transa = comptime views.toCoreTranspose(left_transform);
    const transb = comptime views.toCoreTranspose(right_transform);
    try core.multiplyC128Explicit(transa, transb, &operation, .{
        .left = .{ .values = a.values.ptr, .row_count = a.row_count, .column_count = a.column_count, .leading_dimension = a.leading_dimension, .transpose = transa },
        .right = .{ .values = b.values.ptr, .row_count = b.row_count, .column_count = b.column_count, .leading_dimension = b.leading_dimension, .transpose = transb },
        .output = .{ .values = c.values.ptr, .row_count = c.row_count, .column_count = c.column_count, .leading_dimension = c.leading_dimension },
        .product_scale = args.product_scale,
        .output_scale = args.result_scale,
    }, report);
}
