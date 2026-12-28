// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Synchronous checked single-grid operation; all work uses its admitted provider.
const std = @import("std");
const execution = @import("zynum-execution");
const kernel = @import("periodic_laplacian.zig");
const storage = @import("../numerics/storage.zig");

pub const PeriodicLaplacianF64 = struct {
    shape: [3]usize,
    input: []const f64,
    output: []f64,
    inv_h2: [3]f64,
};
pub const Error = execution.ExecutionError || error{ InvalidView, InvalidCoefficient, AliasingNotAllowed };

fn required(shape: [3]usize) Error!usize {
    for (shape) |length| if (length == 0) return 0;
    const plane = std.math.mul(usize, shape[0], shape[1]) catch return error.ExtentOverflow;
    const count = std.math.mul(usize, plane, shape[2]) catch return error.ExtentOverflow;
    _ = std.math.mul(usize, count, @sizeOf(f64)) catch return error.ExtentOverflow;
    return count;
}
fn range(values: []const f64) Error!storage.ByteRange {
    const address = @intFromPtr(values.ptr);
    if (address % @alignOf(f64) != 0 or (address == 0 and values.len != 0)) return error.InvalidView;
    const bytes = storage.byteLength(values.len, @sizeOf(f64)) catch return error.ExtentOverflow;
    return storage.byteRange(address, bytes) catch error.ExtentOverflow;
}
fn check(args: PeriodicLaplacianF64) Error!usize {
    const count = try required(args.shape);
    const input = try range(args.input);
    if (args.input.len < count) return error.InvalidView;
    const output = try range(args.output);
    if (args.output.len < count) return error.InvalidView;
    for (args.inv_h2) |h| if (!std.math.isFinite(h) or h <= 0) return error.InvalidCoefficient;
    if (storage.overlaps(input, output)) return error.AliasingNotAllowed;
    return count;
}

const stencil_lanes = std.simd.suggestVectorLength(f64) orelse 1;
const StencilVector = @Vector(stencil_lanes, f64);
const Operator = enum { laplacian, negative_laplacian };

inline fn storeValue(comptime operator: Operator, value: anytype) @TypeOf(value) {
    @setFloatMode(.strict);
    return if (operator == .negative_laplacian) -value else value;
}

inline fn accumulateVectorAxis(value: StencilVector, weight: StencilVector, left: StencilVector, center: StencilVector, right: StencilVector) StencilVector {
    @setFloatMode(.strict);
    const two: StencilVector = @splat(2);
    return value + weight * (left - two * center + right);
}

const StencilRow = struct {
    center: []const f64,
    previous_plane: []const f64,
    next_plane: []const f64,
    previous_row: []const f64,
    next_row: []const f64,

    inline fn valueAt(self: StencilRow, z: usize, left: usize, right: usize, inv_h2: [3]f64) f64 {
        const center = self.center[z];
        const x = kernel.accumulateAxis(0, inv_h2[0], self.previous_plane[z], center, self.next_plane[z]);
        const xy = kernel.accumulateAxis(x, inv_h2[1], self.previous_row[z], center, self.next_row[z]);
        return kernel.accumulateAxis(xy, inv_h2[2], self.center[left], center, self.center[right]);
    }

    inline fn apply(comptime operator: Operator, self: StencilRow, first: usize, noalias output: []f64, inv_h2: [3]f64) void {
        const last = self.center.len - 1;
        var z = first;
        if (z == 0) {
            output[z] = storeValue(operator, self.valueAt(z, last, @min(last, 1), inv_h2));
            z += 1;
        }
        const interior_end = @min(last, output.len);
        if (comptime stencil_lanes > 1) {
            const weights: [3]StencilVector = .{ @splat(inv_h2[0]), @splat(inv_h2[1]), @splat(inv_h2[2]) };
            while (z < interior_end and interior_end - z >= stencil_lanes) : (z += stencil_lanes) {
                const center: StencilVector = self.center[z..][0..stencil_lanes].*;
                const x = accumulateVectorAxis(@splat(0), weights[0], self.previous_plane[z..][0..stencil_lanes].*, center, self.next_plane[z..][0..stencil_lanes].*);
                const xy = accumulateVectorAxis(x, weights[1], self.previous_row[z..][0..stencil_lanes].*, center, self.next_row[z..][0..stencil_lanes].*);
                const value = accumulateVectorAxis(xy, weights[2], self.center[z - 1 ..][0..stencil_lanes].*, center, self.center[z + 1 ..][0..stencil_lanes].*);
                output[z..][0..stencil_lanes].* = storeValue(operator, value);
            }
        }
        while (z < interior_end) : (z += 1) {
            output[z] = storeValue(operator, self.valueAt(z, z - 1, z + 1, inv_h2));
        }
        if (z < output.len) output[z] = storeValue(operator, self.valueAt(z, z - 1, 0, inv_h2));
    }
};

fn applyRange(comptime operator: Operator, shape: [3]usize, noalias input: []const f64, noalias output: []f64, inv_h2: [3]f64, begin: usize, end: usize) void {
    // For nonempty tasks check() has bounded all products by the full extent.
    const row_length = shape[2];
    const plane_length = shape[1] * row_length;
    const last_plane = (shape[0] - 1) * plane_length;
    const last_row = plane_length - row_length;
    var plane = (begin / plane_length) * plane_length;
    var row = ((begin - plane) / row_length) * row_length;
    var first = begin - plane - row;
    var position = begin;
    while (position < end) : ({
        plane += plane_length;
        row = 0;
    }) {
        const previous_plane = if (plane == 0) last_plane else plane - plane_length;
        const next_plane = if (plane == last_plane) 0 else plane + plane_length;
        while (row < plane_length and position < end) : ({
            row += row_length;
            first = 0;
        }) {
            const previous_row = if (row == 0) last_row else row - row_length;
            const next_row = if (row == last_row) 0 else row + row_length;
            const start = plane + row;
            const stop = @min(row_length, end - start);
            const stencil_row: StencilRow = .{
                .center = input[start..][0..row_length],
                .previous_plane = input[previous_plane + row ..][0..row_length],
                .next_plane = input[next_plane + row ..][0..row_length],
                .previous_row = input[plane + previous_row ..][0..row_length],
                .next_row = input[plane + next_row ..][0..row_length],
            };
            StencilRow.apply(operator, stencil_row, first, output[start..][0..stop], inv_h2);
            position = start + stop;
        }
    }
}

const Task = struct {
    args: PeriodicLaplacianF64,
    begin: usize,
    end: usize,

    fn callback(comptime operator: Operator) execution.TaskFn {
        return struct {
            fn run(raw: *const anyopaque, task_index: usize) void {
                const tasks: [*]const Task = @ptrCast(@alignCast(raw));
                const task = tasks[task_index];
                const args = task.args;
                applyRange(operator, args.shape, args.input, args.output, args.inv_h2, task.begin, task.end);
            }
        }.run;
    }
};
// The serial stencil's single lease contains its submission control and task.
// The caller-owned serial arena must cover the same aligned partitions.
const TaskBatch = execution.resource_port.CheckedBatch;
pub const serial_scratch_alignment = @max(@alignOf(Task), @alignOf(TaskBatch));
pub const serial_scratch_bytes = std.mem.alignForward(usize, @sizeOf(TaskBatch), serial_scratch_alignment) +
    std.mem.alignForward(usize, @sizeOf(Task), serial_scratch_alignment);

/// Borrow the one outer admission. Geometry and views have passed check().
fn applyAdmitted(comptime operator: Operator, operation: *const execution.Operation, args: PeriodicLaplacianF64, count: usize, protected: []const []const u8, report: *execution.CallReport) Error!void {
    const resources = execution.admittedResources(operation);
    const limit = @min(resources.maxThreads(), execution.max_tasks);
    if (limit == 0) return error.Unsupported;
    if (count == 0) return;
    const task_count = @min(count, limit);
    var batch = try resources.acquireBatch(Task, task_count, u8, 0, report);
    defer batch.release(report);
    const backing = batch.backing();
    const lease = storage.byteRange(@intFromPtr(backing.ptr), backing.len) catch return error.InvalidProvider;
    const reserved = [_][]const u8{
        std.mem.sliceAsBytes(args.input),
        std.mem.sliceAsBytes(args.output),
        std.mem.asBytes(operation),
        std.mem.asBytes(operation.borrowedContext()),
        std.mem.asBytes(report),
    };
    for (reserved) |bytes| try checkScratchRange(lease, bytes);
    for (protected) |bytes| try checkScratchRange(lease, bytes);
    const quotient = count / task_count;
    const remainder = count % task_count;
    var begin: usize = 0;
    for (batch.values, 0..) |*task, index| {
        const length = quotient + @intFromBool(index < remainder);
        const end = begin + length;
        task.* = .{ .args = args, .begin = begin, .end = end };
        begin = end;
    }
    try batch.submit(Task.callback(operator), report);
}
fn checkScratchRange(lease: storage.ByteRange, bytes: []const u8) Error!void {
    const reserved = storage.byteRange(@intFromPtr(bytes.ptr), bytes.len) catch return error.InvalidProvider;
    if (storage.overlaps(lease, reserved)) return error.InvalidProvider;
}

/// Negate the original stencil result as it is stored under an existing admission.
pub fn negativePeriodicLaplacianBorrowedAdmittedF64(operation: *const execution.Operation, args: PeriodicLaplacianF64, report: *execution.CallReport) Error!void {
    return negativePeriodicLaplacianProtected(operation, args, &.{}, report);
}

pub fn negativePeriodicLaplacianProtected(operation: *const execution.Operation, args: PeriodicLaplacianF64, protected: []const []const u8, report: *execution.CallReport) Error!void {
    report.* = .{};
    try applyAdmitted(.negative_laplacian, operation, args, try check(args), protected, report);
}
/// No finite-output promise: success means completed original IEEE arithmetic.
/// Caller buffers, Context, report and implementation remain live through return.
pub fn periodicLaplacianF64(context: *execution.Context, args: PeriodicLaplacianF64, report: *execution.CallReport) Error!void {
    return periodicLaplacianProtected(context, args, &.{}, report);
}

/// Adapter-owned enclosing storage is borrowed for the synchronous call.
pub fn periodicLaplacianProtected(context: *execution.Context, args: PeriodicLaplacianF64, protected: []const []const u8, report: *execution.CallReport) Error!void {
    report.* = .{};
    const count = try check(args);
    var operation = context.begin() catch |err| return switch (err) {
        error.Closing => error.ContextClosing,
        error.CounterOverflow => error.CounterOverflow,
    };
    defer operation.end();
    try applyAdmitted(.laplacian, &operation, args, count, protected, report);
}
