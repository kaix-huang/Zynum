// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Allocator-backed CPU execution with an explicitly supplied scheduler.
const std = @import("std");
const contracts = @import("contracts.zig");
const lifetime = @import("context.zig");
const ports = @import("resource_port.zig");
const results = @import("results.zig");
const serial_resources = @import("serial_resources.zig");

/// Keep this object, its allocator and the backing state of its Io alive
/// at stable addresses until all borrowing contexts have closed. The scratch
/// budget and the single live batch are shared across those contexts.
pub const ConcurrentResources = struct {
    io: std.Io,
    serial: serial_resources.SerialResources,
    parallel_limit: usize,

    /// The calling task counts toward the parallel limit.
    pub fn init(io: std.Io, allocator: std.mem.Allocator, scratch_limit: usize, parallel_limit: usize) error{InvalidParallelLimit}!ConcurrentResources {
        if (parallel_limit == 0 or parallel_limit > contracts.max_tasks) return error.InvalidParallelLimit;
        return .{
            .io = io,
            .serial = .init(allocator, scratch_limit),
            .parallel_limit = parallel_limit,
        };
    }

    /// The returned context borrows this resource owner. Place the context
    /// at a stable address before using it.
    pub fn initContext(self: *ConcurrentResources) lifetime.Context {
        return lifetime.Context.initResources(.{ .owner = self, .vtable = &vtable, .parallel_limit = self.parallel_limit });
    }

    fn acquireBytes(raw: *anyopaque, bytes: usize, alignment: usize, report: *results.CallReport) results.ExecutionError!ports.ByteLease {
        const self: *ConcurrentResources = @ptrCast(@alignCast(raw));
        return serial_resources.acquireSerialScratch(&self.serial, bytes, alignment, report);
    }

    fn releaseBorrow(raw: *anyopaque, report: *results.CallReport) bool {
        const self: *ConcurrentResources = @ptrCast(@alignCast(raw));
        return serial_resources.releaseSerialBorrow(&self.serial, report);
    }

    const Start = enum(u32) { pending, run, reject };
    const StartFlag = std.atomic.Value(Start);

    fn runStride(batch: *const ports.TaskBatch, first: usize, stride: usize) void {
        var index = first;
        while (index < batch.count) : (index += stride) {
            batch.task_fn(batch.tasks, index);
        }
    }

    fn helper(io: std.Io, start: *const StartFlag, batch: *const ports.TaskBatch, index: usize, workers: usize) void {
        while (true) {
            switch (start.load(.acquire)) {
                .pending => io.futexWaitUncancelable(Start, &start.raw, .pending),
                .run => return runStride(batch, index, workers),
                .reject => return,
            }
        }
    }

    fn runParallel(io: std.Io, batch: *const ports.TaskBatch, workers: usize) error{ProviderRejected}!void {
        var group: std.Io.Group = .init;
        var start: StartFlag = .init(.pending);
        var admitted: usize = 0;
        for (1..workers) |index| {
            group.concurrent(io, helper, .{ io, &start, batch, index, workers }) catch break;
            admitted += 1;
        }
        // With no admitted helpers, there is nobody to wake or join. An Io
        // implementation without concurrency need not support cancel protection.
        if (admitted == 0) return error.ProviderRejected;

        // All helpers are still behind the gate. Protect the calling task
        // until every admitted helper has finished accessing the batch.
        const previous_protection = io.swapCancelProtection(.blocked);
        defer _ = io.swapCancelProtection(previous_protection);
        const run = admitted == workers - 1;
        start.store(if (run) .run else .reject, .release);
        io.futexWake(Start, &start.raw, @intCast(admitted));
        if (run) runStride(batch, 0, workers);
        group.await(io) catch @panic("protected resource join canceled");
        if (!run) return error.ProviderRejected;
    }

    fn runSync(raw: *anyopaque, batch: *const ports.TaskBatch, report: *results.CallReport) results.ExecutionError!void {
        const self: *ConcurrentResources = @ptrCast(@alignCast(raw));
        report.provider.stage = .submit;
        report.provider.callbacks_started = 0;
        report.provider.callbacks_completed = 0;
        report.output = .unchanged;
        if (self.serial.running.cmpxchgStrong(false, true, .acquire, .monotonic) != null) {
            report.provider.state = .rejected;
            return error.ProviderBusy;
        }
        defer self.serial.running.store(false, .release);

        const workers = @min(batch.count, self.parallel_limit);
        if (workers <= 1) {
            runStride(batch, 0, 1);
        } else {
            runParallel(self.io, batch, workers) catch |err| {
                report.provider.state = .rejected;
                return err;
            };
        }
        report.provider.state = .quiescent;
        report.provider.callbacks_started = @intCast(batch.count);
        report.provider.callbacks_completed = @intCast(batch.count);
        report.output = .complete;
    }

    const vtable: ports.VTable = .{
        .acquire_bytes = acquireBytes,
        .run_sync = runSync,
        .release_provider = releaseBorrow,
    };
};
