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

pub const ComplexF64 = views.ComplexF64;

/// All FP64 products borrow physical column-major views through the call.
/// Even one-task and scaling-only writes run under the admitted provider.
pub fn matrixMultiplyF64NN(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    return adapter.multiplyF64(.nn, context, args, report, .{});
}

/// The transposed left view stores A(k,m). The right view stores B(k,n).
pub fn matrixMultiplyF64TN(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    return adapter.multiplyF64(.tn, context, args, report, .{});
}

/// Use the physical B(n,k) view. The planner may stage a transpose or
/// borrow a long AArch64 panel directly; use NTOrdered to bound scratch.
pub fn matrixMultiplyF64NT(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    return adapter.multiplyF64(.nt, context, args, report, .{});
}

/// Read B(n,k) directly and accumulate in increasing K.
pub fn matrixMultiplyF64NTOrdered(context: *execution.Context, args: MatrixProductF64, report: *execution.CallReport) NativeError!void {
    return adapter.multiplyF64(.ordered_nt, context, args, report, .{});
}

/// Ordered NT with an optional caller-owned packing area. The entire
/// borrowed slice must be disjoint from operands, output and controls.
pub fn matrixMultiplyF64NTOrderedWithWork(context: *execution.Context, args: MatrixProductF64, work: []f64, report: *execution.CallReport) NativeError!void {
    return adapter.multiplyF64WithWork(.ordered_nt, context, args, work, report, .{});
}

pub const AdapterControls = struct { owner: []const u8 = &.{}, result: []const u8 = &.{} };

/// An adapter supplies the enclosing context and report extents it owns.
/// The typed entry points above already protect all their own storage.
pub const adapter = struct {
    pub fn multiplyF64(
        comptime method: core.explicit_f64.Method,
        context: *execution.Context,
        args: MatrixProductF64,
        report: *execution.CallReport,
        controls: AdapterControls,
    ) NativeError!void {
        return multiplyF64WithWork(method, context, args, &.{}, report, controls);
    }

    pub fn multiplyF64WithWork(
        comptime method: core.explicit_f64.Method,
        context: *execution.Context,
        args: MatrixProductF64,
        work: []f64,
        report: *execution.CallReport,
        controls: AdapterControls,
    ) NativeError!void {
        if (method != .ordered_nt and work.len != 0) return error.Unsupported;
        // Check a borrowed span before any report write. Empty-work calls
        // keep the original matrix validation and error order.
        if (work.len != 0) {
            const borrowed = try span(work);
            for (try protectedRanges(context, args, controls, report)) |other| {
                if (storage.overlaps(borrowed, other)) return error.AliasingNotAllowed;
            }
        }
        report.* = .{};
        if (method == .accumulate_nn_fused or method == .accumulate_nn_separate) {
            const alpha: u64 = @bitCast(args.product_scale);
            const beta: u64 = @bitCast(args.result_scale);
            if (alpha != 0x3ff0000000000000 or (beta & 0x7fffffffffffffff != 0 and beta != 0x3ff0000000000000)) return error.Unsupported;
        }
        const a = args.left_matrix;
        const b = args.right_matrix;
        const c = args.result_matrix;
        try a.check();
        try b.check();
        try c.check();
        const ta = method == .tn;
        const tb = method == .nt or method == .ordered_nt;
        if (a.operation != (if (ta) .transposed else .normal) or
            b.operation != (if (tb) .transposed else .normal)) return error.Unsupported;
        const m = if (ta) a.column_count else a.row_count;
        const n = if (tb) b.row_count else b.column_count;
        const k = if (ta) a.row_count else a.column_count;
        if (m != c.row_count or n != c.column_count or k != (if (tb) b.column_count else b.row_count))
            return error.DimensionMismatch;
        try aliasing.ensureNoMatrixOverlap(f64, a, c);
        try aliasing.ensureNoMatrixOverlap(f64, b, c);
        const reserved = (try protectedRanges(context, args, controls, report)) ++ [1]storage.ByteRange{try span(work)};
        const ordered_nn = method == .accumulate_nn_fused or method == .accumulate_nn_separate;
        const fp = @import("../fp_environment.zig");
        if (ordered_nn and !fp.defaultControls()) return error.Unsupported;
        var operation = context.begin() catch |err| return switch (err) {
            error.Closing => error.ContextClosing,
            error.CounterOverflow => error.CounterOverflow,
        };
        defer operation.end();
        try core.explicit_f64.multiply(method, &operation, .{
            .left = .{
                .values = a.values.ptr,
                .row_count = a.row_count,
                .column_count = a.column_count,
                .leading_dimension = a.leading_dimension,
                .transpose = if (ta) .trans else .no_trans,
            },
            .right = .{
                .values = b.values.ptr,
                .row_count = b.row_count,
                .column_count = b.column_count,
                .leading_dimension = b.leading_dimension,
                .transpose = if (tb) .trans else .no_trans,
            },
            .output = .{
                .values = c.values.ptr,
                .row_count = m,
                .column_count = n,
                .leading_dimension = c.leading_dimension,
            },
            .product_scale = args.product_scale,
            .output_scale = args.result_scale,
        }, work, ScratchGuard{ .reserved = &reserved }, report);
        // The provider also runs on the submitting thread while releasing
        // the checked batch. Only report success after the final callback.
        if (ordered_nn and !fp.defaultControls()) {
            report.output = .partial_or_invalid;
            return error.Unsupported;
        }
    }

    pub fn multiplyC128(
        comptime left_transform: views.MatrixTransform,
        comptime right_transform: views.MatrixTransform,
        context: *execution.Context,
        args: MatrixProductC128,
        report: *execution.CallReport,
        controls: AdapterControls,
    ) NativeError!void {
        return matrixMultiplyC128(left_transform, right_transform, context, args, report, controls);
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

fn protectedRanges(
    context: *execution.Context,
    args: anytype,
    controls: AdapterControls,
    report: *execution.CallReport,
) NativeError![7]storage.ByteRange {
    return .{
        try span(args.left_matrix.values),
        try span(args.right_matrix.values),
        try span(args.result_matrix.values),
        try span(@as([]const u8, std.mem.asBytes(context))),
        try span(@as([]const u8, std.mem.asBytes(report))),
        try span(controls.owner),
        try span(controls.result),
    };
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
    return adapter.multiplyC128(.normal, .adjoint, context, args, report, .{});
}

/// Column-major TN, physical A(k,m), B(k,n), C(m,n). The left
/// transform is an ordinary transpose, with no conjugation of A or B.
pub fn matrixMultiplyC128TN(context: *execution.Context, args: MatrixProductC128, report: *execution.CallReport) NativeError!void {
    return adapter.multiplyC128(.transposed, .normal, context, args, report, .{});
}

fn matrixMultiplyC128(comptime left_transform: views.MatrixTransform, comptime right_transform: views.MatrixTransform, context: *execution.Context, args: MatrixProductC128, report: *execution.CallReport, controls: AdapterControls) NativeError!void {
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
    const reserved = try protectedRanges(context, args, controls, report);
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
    }, ScratchGuard{ .reserved = &reserved }, report);
}
