// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
const std = @import("std");
const common = @import("context.zig");
const contracts = @import("contracts.zig");
const results = @import("results.zig");
const ports = @import("resource_port.zig");

// One lease owns the typed tasks and their synchronous submission control.
// For a private batch the provider may not lend any caller-owned storage.
fn OwnedBatch(comptime Task: type) type {
    const Control = ports.TaskBatch;
    const alignment = @max(@alignOf(Task), @alignOf(Control));
    const Word = struct { byte: u8 align(alignment) };
    const control_words = std.mem.alignForward(usize, @sizeOf(Control), alignment) / alignment;
    comptime {
        if (@sizeOf(Word) != alignment or @sizeOf(Task) == 0) @compileError("invalid task layout");
    }
    return struct {
        scratch: common.OperationScratch(Word),
        port: ports.ResourcePort,
        control: *Control,
        values: []Task,

        fn acquire(resources: AdmittedCallResources, count: usize, report: *results.CallReport) results.ExecutionError!@This() {
            if (count == 0 or count > contracts.max_tasks) return error.Unsupported;
            const port = resources.operation.borrowedContext().resourcePort() orelse return error.Unsupported;
            const bytes = std.math.mul(usize, count, @sizeOf(Task)) catch return error.ExtentOverflow;
            const task_words = 1 + (bytes - 1) / alignment;
            const words = std.math.add(usize, control_words, task_words) catch return error.ExtentOverflow;
            const scratch = try resources.acquireScratch(Word, words, report);
            const tasks: [*]Task = @ptrCast(scratch.values.ptr + control_words);
            return .{ .scratch = scratch, .port = port, .control = @ptrCast(scratch.values.ptr), .values = tasks[0..count] };
        }

        // Inspect the entire region, including header and alignment gaps,
        // before initializing the descriptors or submitting the batch.
        pub fn backing(self: *const @This()) []const u8 {
            return self.scratch.lease.values;
        }

        pub fn submit(self: *@This(), task_fn: contracts.TaskFn, report: *results.CallReport) results.ExecutionError!void {
            report.* = .{};
            self.control.* = .{ .task_fn = task_fn, .tasks = self.values.ptr, .count = self.values.len };
            try self.port.runSync(self.control, report);
        }

        pub fn release(self: *@This(), report: *results.CallReport) void {
            self.scratch.release(report);
            self.* = undefined;
        }
    };
}

pub const AdmittedCallResources = struct {
    operation: *const common.Operation,
    pub fn maxThreads(self: @This()) usize {
        const port = self.operation.borrowedContext().resourcePort() orelse return 0;
        return port.parallel_limit;
    }
    pub fn taskCount(self: @This(), items: usize, min_items_per_task: usize) usize {
        if (items == 0) return 0;
        const minimum = @max(min_items_per_task, 1);
        return @min(self.maxThreads(), contracts.max_tasks, @max(1, items / minimum));
    }
    pub fn acquireScratch(self: @This(), comptime T: type, count: usize, report: *results.CallReport) results.ExecutionError!common.OperationScratch(T) {
        return common.acquireOperationScratch(self.operation, T, count, report);
    }
    pub fn acquireBatch(self: @This(), comptime Task: type, count: usize, report: *results.CallReport) results.ExecutionError!OwnedBatch(Task) {
        return OwnedBatch(Task).acquire(self, count, report);
    }
    pub fn runChecked(self: @This(), task_fn: contracts.TaskFn, tasks: *const anyopaque, count: usize, report: *results.CallReport) results.ExecutionError!void {
        report.* = .{};
        const port = self.operation.borrowedContext().resourcePort() orelse return error.Unsupported;
        _ = std.math.cast(u64, count) orelse return error.ExtentOverflow;
        if (count > contracts.max_tasks) return error.Unsupported;
        if (count == 0) return;
        var control = try self.acquireScratch(ports.TaskBatch, 1, report);
        defer control.release(report);
        control.values[0] = .{ .task_fn = task_fn, .tasks = tasks, .count = count };
        try port.runSync(&control.values[0], report);
    }

    pub fn runTypedChecked(self: @This(), comptime Task: type, comptime task_fn: fn (Task) void, tasks: []const Task, report: *results.CallReport) results.ExecutionError!void {
        report.* = .{};
        if (self.operation.borrowedContext().resourcePort() == null) return error.Unsupported;
        if (tasks.len == 0) return;
        if (tasks.len > contracts.max_tasks) return error.Unsupported;
        const Adapter = struct {
            fn invoke(raw: *const anyopaque, index: usize) void {
                const values: [*]const Task = @ptrCast(@alignCast(raw));
                task_fn(values[index]);
            }
        };
        var copied = try self.acquireScratch(Task, tasks.len, report);
        defer copied.release(report);
        @memcpy(copied.values, tasks);
        try self.runChecked(Adapter.invoke, @ptrCast(copied.values.ptr), copied.values.len, report);
    }
};
pub fn admittedResources(operation: *const common.Operation) AdmittedCallResources {
    return .{ .operation = operation };
}
