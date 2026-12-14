// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Allocator-backed CPU execution on the calling thread.
const std = @import("std");
const lifetime = @import("context.zig");
const ports = @import("resource_port.zig");
const results = @import("results.zig");

/// Keep this object and its allocator alive at stable addresses until all
/// contexts borrowing it have closed. The limit covers live scratch bytes
/// across those contexts, including one backing byte for each empty lease.
pub const SerialResources = struct {
    allocator: std.mem.Allocator,
    scratch_limit: usize,
    scratch_live: usize = 0,
    scratch_locked: std.atomic.Value(bool) = .init(false),
    running: std.atomic.Value(bool) = .init(false),

    const Lease = struct {
        owner: *SerialResources,
        backing: []u8,
        alignment: std.mem.Alignment,
    };

    pub fn init(allocator: std.mem.Allocator, scratch_limit: usize) SerialResources {
        return .{ .allocator = allocator, .scratch_limit = scratch_limit };
    }

    /// The returned context borrows this resource owner. Place the context
    /// at a stable address before using it.
    pub fn initContext(self: *SerialResources) lifetime.Context {
        return lifetime.Context.initResources(.{ .owner = self, .vtable = &vtable, .parallel_limit = 1 });
    }

    fn lockScratch(self: *SerialResources) void {
        while (self.scratch_locked.cmpxchgStrong(false, true, .acquire, .monotonic) != null)
            std.atomic.spinLoopHint();
    }

    fn unlockScratch(self: *SerialResources) void {
        self.scratch_locked.store(false, .release);
    }

    fn acquireBytes(raw: *anyopaque, bytes: usize, alignment: usize, report: *results.CallReport) results.ExecutionError!ports.ByteLease {
        const self: *SerialResources = @ptrCast(@alignCast(raw));
        report.provider.stage = .scratch_allocate;
        const size = @max(bytes, 1);
        const requested_alignment = std.mem.Alignment.fromByteUnits(alignment);
        self.lockScratch();
        defer self.unlockScratch();
        if (size > self.scratch_limit - self.scratch_live) return error.ResourceBudgetExceeded;
        const pointer = self.allocator.rawAlloc(size, requested_alignment, @returnAddress()) orelse return error.OutOfMemory;
        self.scratch_live += size;
        return .{
            .values = pointer[0..bytes],
            .alignment = alignment,
            .ownership = ports.Ownership.init(Lease, .{ .owner = self, .backing = pointer[0..size], .alignment = requested_alignment }),
            .release_fn = freeBytes,
        };
    }

    fn freeBytes(ownership: *const ports.Ownership, _: *results.CallReport) void {
        const lease = ownership.value(Lease);
        const self = lease.owner;
        self.lockScratch();
        defer self.unlockScratch();
        self.allocator.rawFree(lease.backing, lease.alignment, @returnAddress());
        self.scratch_live -= lease.backing.len;
    }

    fn runSync(raw: *anyopaque, batch: *const ports.TaskBatch, report: *results.CallReport) results.ExecutionError!void {
        const self: *SerialResources = @ptrCast(@alignCast(raw));
        report.provider.stage = .submit;
        if (self.running.cmpxchgStrong(false, true, .acquire, .monotonic) != null) {
            report.provider.state = .rejected;
            return error.ProviderBusy;
        }
        defer self.running.store(false, .release);
        for (0..batch.count) |i| batch.task_fn(batch.tasks, i);
        report.provider.state = .quiescent;
        report.provider.callbacks_started = @intCast(batch.count);
        report.provider.callbacks_completed = @intCast(batch.count);
        report.output = .complete;
    }

    fn releaseBorrow(_: *anyopaque, report: *results.CallReport) bool {
        report.provider.stage = .provider_release;
        return true;
    }

    const vtable: ports.VTable = .{
        .acquire_bytes = acquireBytes,
        .run_sync = runSync,
        .release_provider = releaseBorrow,
    };
};

// Private resource-port adapters shared with the concurrent owner.
pub const acquireSerialScratch = SerialResources.acquireBytes;
pub const releaseSerialBorrow = SerialResources.releaseBorrow;
