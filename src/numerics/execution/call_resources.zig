// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
const std = @import("std");
const common = @import("context.zig");
const contracts = @import("contracts.zig");
const results = @import("results.zig");
const ports = @import("resource_port.zig");

// One lease owns the typed tasks and their synchronous submission control.
// For a private batch the provider may not lend any caller-owned storage.
// A caller may append a typed, shared workspace. All partitions start at
// the strictest alignment and leave the provider under the same resource pin.
fn OwnedBatch(comptime Task: type, comptime Element: type, comptime Control: type) type {
    const alignment = @max(@alignOf(Task), @alignOf(Control), @alignOf(Element));
    const Word = struct { byte: u8 align(alignment) };
    const control_words = std.mem.alignForward(usize, @sizeOf(Control), alignment) / alignment;
    comptime {
        if (@sizeOf(Word) != alignment or @sizeOf(Task) == 0 or @sizeOf(Element) == 0) @compileError("invalid task layout");
    }
    return struct {
        scratch: common.OperationScratch(Word),
        port: ports.ResourcePort,
        control: *Control,
        values: []Task,
        workspace: []Element,

        fn wordsFor(comptime T: type, count: usize) results.ExecutionError!usize {
            const bytes = std.math.mul(usize, count, @sizeOf(T)) catch return error.ExtentOverflow;
            return if (bytes == 0) 0 else 1 + (bytes - 1) / alignment;
        }

        fn acquire(resources: AdmittedCallResources, count: usize, elements: usize, report: *results.CallReport) results.ExecutionError!@This() {
            if (count == 0 or count > contracts.max_tasks) return error.Unsupported;
            const port = resources.operation.borrowedContext().resourcePort() orelse return error.Unsupported;
            const workspace_at = std.math.add(usize, control_words, try wordsFor(Task, count)) catch return error.ExtentOverflow;
            const words = std.math.add(usize, workspace_at, try wordsFor(Element, elements)) catch return error.ExtentOverflow;
            const scratch = try resources.acquireScratch(Word, words, report);
            const tasks: [*]Task = @ptrCast(scratch.values.ptr + control_words);
            const work: [*]Element = @ptrCast(scratch.values.ptr + workspace_at);
            return .{
                .scratch = scratch,
                .port = port,
                .control = @ptrCast(scratch.values.ptr),
                .values = tasks[0..count],
                .workspace = work[0..elements],
            };
        }

        // Inspect the entire region, including header and alignment gaps,
        // before initializing the descriptors or submitting the batch.
        pub fn backing(self: *const @This()) []const u8 {
            return self.scratch.lease.values;
        }

        // Preparation and computation never overlap. Reuse the first
        // slot for a smaller descriptor until the synchronous call returns.
        pub fn prepare(self: *@This(), value: anytype, comptime run: fn (@TypeOf(value)) void, report: *results.CallReport) results.ExecutionError!void {
            const Init = @TypeOf(value);
            comptime {
                if (@sizeOf(Init) > @sizeOf(Task) or @alignOf(Init) > @alignOf(Task))
                    @compileError("preparation descriptor does not fit a task slot");
            }
            const slot: *Init = @ptrCast(self.values.ptr);
            slot.* = value;
            const Adapter = struct {
                fn invoke(raw: *const anyopaque, _: usize) void {
                    const descriptor: *const Init = @ptrCast(@alignCast(raw));
                    run(descriptor.*);
                }
            };
            try self.submitCount(Adapter.invoke, 1, report);
        }

        pub fn submit(self: *@This(), task_fn: contracts.TaskFn, report: *results.CallReport) results.ExecutionError!void {
            try self.submitCount(task_fn, self.values.len, report);
        }

        fn submitCount(self: *@This(), task_fn: contracts.TaskFn, count: usize, report: *results.CallReport) results.ExecutionError!void {
            report.* = .{};
            const batch: ports.TaskBatch = .{ .task_fn = task_fn, .tasks = self.values.ptr, .count = count };
            if (Control == ports.CheckedBatch) return self.control.run(self.port, batch, report);
            self.control.* = batch;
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
    pub fn acquireBatch(self: @This(), comptime Task: type, count: usize, comptime Element: type, elements: usize, report: *results.CallReport) results.ExecutionError!OwnedBatch(Task, Element, ports.CheckedBatch) {
        return OwnedBatch(Task, Element, ports.CheckedBatch).acquire(self, count, elements, report);
    }
    /// For kernels with their own per-task claim and post-quiescence
    /// validation. Do not take two atomic claims in the same hot loop.
    pub fn acquireSelfCheckedBatch(self: @This(), comptime Task: type, count: usize, comptime Element: type, elements: usize, report: *results.CallReport) results.ExecutionError!OwnedBatch(Task, Element, ports.TaskBatch) {
        return OwnedBatch(Task, Element, ports.TaskBatch).acquire(self, count, elements, report);
    }
    pub fn runChecked(self: @This(), task_fn: contracts.TaskFn, tasks: *const anyopaque, count: usize, report: *results.CallReport) results.ExecutionError!void {
        report.* = .{};
        const port = self.operation.borrowedContext().resourcePort() orelse return error.Unsupported;
        _ = std.math.cast(u64, count) orelse return error.ExtentOverflow;
        if (count > contracts.max_tasks) return error.Unsupported;
        if (count == 0) return;
        var control = try self.acquireScratch(ports.CheckedBatch, 1, report);
        defer control.release(report);
        try control.values[0].run(port, .{ .task_fn = task_fn, .tasks = tasks, .count = count }, report);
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
