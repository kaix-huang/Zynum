// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Fixed-width data and status shared by the standalone CPU C domains.
const foreign_storage = @import("numerics/foreign_storage.zig");

pub const Status = i32;
pub const ok: Status = 0;
pub const numerical_failure: Status = 12;

pub const ConstBufferView = extern struct { data: ?*const anyopaque, elements: i64 };
pub const BufferView = extern struct { data: ?*anyopaque, elements: i64 };
pub const Workspace = extern struct { data: ?*anyopaque, bytes: i64 };
pub const ConstMatrixView = extern struct {
    storage: ConstBufferView,
    rows: i64,
    columns: i64,
    leading_dimension: i64,
};
pub const MatrixView = extern struct {
    storage: BufferView,
    rows: i64,
    columns: i64,
    leading_dimension: i64,
};
pub const WorkspaceSize = extern struct { status: Status, workspace_bytes: i64 = 0 };

comptime {
    if (@sizeOf(usize) != 8) @compileError("CPU C ABI requires 64-bit pointers");
    for (.{ ConstBufferView, BufferView, Workspace }) |Buffer| {
        if (@sizeOf(Buffer) != 16 or @alignOf(Buffer) != 8 or @offsetOf(Buffer, "data") != 0)
            @compileError("CPU buffer descriptor layout");
    }
    if (@offsetOf(ConstBufferView, "elements") != 8 or @offsetOf(BufferView, "elements") != 8 or
        @offsetOf(Workspace, "bytes") != 8) @compileError("CPU buffer descriptor lengths");
    for (.{ ConstMatrixView, MatrixView }) |Matrix| {
        if (@sizeOf(Matrix) != 40 or @alignOf(Matrix) != 8 or @offsetOf(Matrix, "storage") != 0 or
            @offsetOf(Matrix, "rows") != 16 or @offsetOf(Matrix, "columns") != 24 or
            @offsetOf(Matrix, "leading_dimension") != 32) @compileError("CPU matrix descriptor layout");
    }
    if (@sizeOf(WorkspaceSize) != 16 or @alignOf(WorkspaceSize) != 8 or
        @offsetOf(WorkspaceSize, "status") != 0 or @offsetOf(WorkspaceSize, "workspace_bytes") != 8)
        @compileError("CPU workspace requirements layout");
}

pub fn readBuffer(comptime T: type, buffer: ConstBufferView) ![]const T {
    return foreign_storage.readElements(T, buffer.data, buffer.elements);
}

pub fn writeBuffer(comptime T: type, buffer: BufferView) ![]T {
    return foreign_storage.writeElements(T, buffer.data, buffer.elements);
}

pub fn workspaceBytes(workspace: Workspace) ![]u8 {
    return foreign_storage.writeElements(u8, workspace.data, workspace.bytes);
}

pub fn statusCode(outcome: anyerror!void) Status {
    return if (outcome) |_| ok else |failure| switch (failure) {
        error.InvalidFlag, error.InvalidMatrixOperation => 1,
        error.InvalidDimension => 2,
        error.InvalidLeadingDimension => 3,
        error.BufferTooSmall => 4,
        error.NullPointer => 5,
        error.MisalignedPointer => 6,
        error.SizeOverflow, error.ExtentOverflow => 7,
        error.DimensionMismatch => 8,
        error.AliasingNotAllowed => 9,
        error.NonFiniteInput => 11,
        error.NumericalFailure => numerical_failure,
        error.InvalidLength => 13,
        error.OutOfMemory, error.ResourceBudgetExceeded => 15,
        error.InvalidCoefficient => 16,
        error.NonSymmetricInput, error.NonHermitianInput => 17,
        error.CallbackRejected => 18,
        error.InvalidRowOffsets => 21,
        error.InvalidColumnIndex => 22,
        else => 14,
    };
}
