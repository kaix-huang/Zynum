// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Standalone C CSR products with a stack-owned, explicit serial resource scope.
const std = @import("std");
const core = @import("zynum-core");
const abi = @import("cpu_abi.zig");
const sparse = core.sparse;
const checked = core.internal.sparse_checked;
const dense = core.internal.numerics.Dense;
const storage = core.internal.numerics.Storage;
const ComplexF64 = core.ComplexF64;

const ConstCsrView = extern struct {
    row_offsets: abi.ConstBufferView,
    column_indices: abi.ConstBufferView,
    values: abi.ConstBufferView,
    rows: i64,
    columns: i64,
    row_offset_bits: i32,
    column_index_bits: i32,
};

fn PanelView(comptime BufferView: type) type {
    return extern struct {
        storage: BufferView,
        rows: i64,
        columns: i64,
        leading_dimension: i64,
        layout: i32,
        reserved: i32,
    };
}

const ConstPanelView = PanelView(abi.ConstBufferView);
const OutputPanelView = PanelView(abi.BufferView);

comptime {
    if (@sizeOf(ConstCsrView) != 72 or @alignOf(ConstCsrView) != 8 or
        @offsetOf(ConstCsrView, "row_offsets") != 0 or
        @offsetOf(ConstCsrView, "column_indices") != 16 or
        @offsetOf(ConstCsrView, "values") != 32 or
        @offsetOf(ConstCsrView, "rows") != 48 or
        @offsetOf(ConstCsrView, "columns") != 56 or
        @offsetOf(ConstCsrView, "row_offset_bits") != 64 or
        @offsetOf(ConstCsrView, "column_index_bits") != 68)
        @compileError("CPU CSR descriptor layout");
    for (.{ ConstPanelView, OutputPanelView }) |Panel| {
        if (@sizeOf(Panel) != 48 or @alignOf(Panel) != 8 or
            @offsetOf(Panel, "storage") != 0 or
            @offsetOf(Panel, "rows") != 16 or
            @offsetOf(Panel, "columns") != 24 or
            @offsetOf(Panel, "leading_dimension") != 32 or
            @offsetOf(Panel, "layout") != 40 or
            @offsetOf(Panel, "reserved") != 44)
            @compileError("CPU panel descriptor layout");
    }
}

fn transform(op: i32) !sparse.MatrixTransform {
    return switch (op) {
        111 => .normal,
        112 => .transposed,
        113 => .adjoint,
        else => error.InvalidFlag,
    };
}

fn panelShape(descriptor: anytype) !dense.PanelShape {
    if (descriptor.rows < 0 or descriptor.columns < 0) return error.InvalidDimension;
    if (descriptor.leading_dimension < 0) return error.InvalidLeadingDimension;
    if (descriptor.reserved != 0) return error.InvalidFlag;
    const layout: dense.Layout = switch (descriptor.layout) {
        101 => .row_major,
        102 => .column_major,
        else => return error.InvalidFlag,
    };
    return .{
        .row_count = @intCast(descriptor.rows),
        .column_count = @intCast(descriptor.columns),
        .leading_dimension = @intCast(descriptor.leading_dimension),
        .layout = layout,
    };
}

fn range(comptime T: type, values: []const T) !storage.ByteRange {
    return storage.byteRange(@intFromPtr(values.ptr), try storage.byteLength(values.len, @sizeOf(T)));
}

fn requireDisjoint(output: storage.ByteRange, inputs: []const storage.ByteRange) !void {
    for (inputs) |input| {
        if (storage.overlaps(output, input)) return error.AliasingNotAllowed;
    }
}

fn run(comptime product: anytype, args: anytype) !void {
    var empty: [0]u8 = .{};
    var backing = std.heap.FixedBufferAllocator.init(&empty);
    var resources = core.explicit.SerialResources.init(backing.allocator(), empty.len);
    var context = resources.initContext();
    var operation = try context.begin();
    const result = product(&operation, args);
    operation.end();
    _ = context.requestClose();
    var report: core.explicit.CallReport = .{};
    if (context.tryProgressClose(&report) != .closed) return error.InternalError;
    return result;
}

fn multiply(comptime T: type, comptime O: type, comptime I: type, a: ConstCsrView, op: i32, alpha: T, x: anytype, beta: T, y: anytype) !void {
    if (a.rows < 0 or a.columns < 0) return error.InvalidDimension;
    const matrix: sparse.ConstCsrMatrixWithIndexTypes(T, O, I) = .{
        .row_offsets = try abi.readBuffer(O, a.row_offsets),
        .column_indices = try abi.readBuffer(I, a.column_indices),
        .values = try abi.readBuffer(T, a.values),
        .row_count = @intCast(a.rows),
        .column_count = @intCast(a.columns),
        .operation = try transform(op),
    };

    if (comptime @TypeOf(x) == abi.ConstBufferView) {
        return run(checked.matrixVectorMultiplyAdmitted, .{
            .matrix = matrix,
            .input_vector = try abi.readBuffer(T, x),
            .result_vector = try abi.writeBuffer(T, y),
            .product_scale = alpha,
            .result_scale = beta,
        });
    }

    const input: dense.ConstPanel(T) = .{
        .values = try abi.readBuffer(T, x.storage),
        .shape = try panelShape(x),
    };
    const output: dense.Panel(T) = .{
        .values = try abi.writeBuffer(T, y.storage),
        .shape = try panelShape(y),
    };
    // The public ABI protects complete declared capacities, even when the
    // numerical operand uses only a prefix of its backing storage.
    try requireDisjoint(try range(T, output.values), &.{
        try range(T, input.values),
        try range(O, matrix.row_offsets),
        try range(I, matrix.column_indices),
        try range(T, matrix.values),
    });
    return run(checked.matrixMultiplyAdmitted, .{
        .left_matrix = matrix,
        .right_matrix = input,
        .result_matrix = output,
        .product_scale = alpha,
        .result_scale = beta,
    });
}

fn multiplyOffsets(comptime T: type, comptime O: type, a: ConstCsrView, op: i32, alpha: T, x: anytype, beta: T, y: anytype) !void {
    return switch (a.column_index_bits) {
        32 => multiply(T, O, i32, a, op, alpha, x, beta, y),
        64 => multiply(T, O, i64, a, op, alpha, x, beta, y),
        else => error.InvalidFlag,
    };
}

fn dispatch(comptime T: type, a: ConstCsrView, op: i32, alpha: T, x: anytype, beta: T, y: anytype) abi.Status {
    return abi.statusCode(switch (a.row_offset_bits) {
        32 => multiplyOffsets(T, i32, a, op, alpha, x, beta, y),
        64 => multiplyOffsets(T, i64, a, op, alpha, x, beta, y),
        else => error.InvalidFlag,
    });
}

pub export fn zynum_csr_spmv_f32_v1(a: ConstCsrView, op: i32, alpha: f32, x: abi.ConstBufferView, beta: f32, y: abi.BufferView) callconv(.c) abi.Status {
    return dispatch(f32, a, op, alpha, x, beta, y);
}

pub export fn zynum_csr_spmv_f64_v1(a: ConstCsrView, op: i32, alpha: f64, x: abi.ConstBufferView, beta: f64, y: abi.BufferView) callconv(.c) abi.Status {
    return dispatch(f64, a, op, alpha, x, beta, y);
}

pub export fn zynum_csr_spmv_c128_v1(a: ConstCsrView, op: i32, alpha: ComplexF64, x: abi.ConstBufferView, beta: ComplexF64, y: abi.BufferView) callconv(.c) abi.Status {
    return dispatch(ComplexF64, a, op, alpha, x, beta, y);
}

pub export fn zynum_csr_spmm_f32_v1(a: ConstCsrView, op: i32, alpha: f32, x: ConstPanelView, beta: f32, y: OutputPanelView) callconv(.c) abi.Status {
    return dispatch(f32, a, op, alpha, x, beta, y);
}

pub export fn zynum_csr_spmm_f64_v1(a: ConstCsrView, op: i32, alpha: f64, x: ConstPanelView, beta: f64, y: OutputPanelView) callconv(.c) abi.Status {
    return dispatch(f64, a, op, alpha, x, beta, y);
}

pub export fn zynum_csr_spmm_c128_v1(a: ConstCsrView, op: i32, alpha: ComplexF64, x: ConstPanelView, beta: ComplexF64, y: OutputPanelView) callconv(.c) abi.Status {
    return dispatch(ComplexF64, a, op, alpha, x, beta, y);
}
