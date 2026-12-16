// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Checked f64 panel actions. Input and output rows are densely packed,
//! with one column per right-hand side. No default context is constructed.
const execution = @import("zynum-execution");
const rows = @import("../sparse/indexed_rows.zig");
const stencil = @import("../poisson/periodic_stencil.zig");

const kernel = @import("panel_task.zig");
const Task = kernel.Task;
const Panel = kernel.Panel;
const Action = kernel.Action;
const CallError = execution.ExecutionError || rows.Error;
const options = @import("zynum-build-options");
const storage = @import("storage.zig");
const std = @import("std");

const ByteRange = storage.ByteRange;
const Span = []const u8;

// A typed Zig view and a borrowed C record can describe the same storage.
// Check the physical range before reading any indices or weights.
fn range(comptime T: type, ptr: anytype, count: usize) CallError!ByteRange {
    if (count == 0) return .{ .start = 0, .end = 0 };
    const base = @intFromPtr(ptr);
    if (base == 0 or base % @alignOf(T) != 0) return error.InvalidArgument;
    const len = storage.byteLength(count, @sizeOf(T)) catch return error.ExtentOverflow;
    if (len > std.math.maxInt(isize)) return error.ExtentOverflow;
    return storage.byteRange(base, len) catch error.ExtentOverflow;
}

fn span(values: anytype) CallError!ByteRange {
    return range(@TypeOf(values[0]), values.ptr, values.len);
}

const Writers = struct {
    protected: []const ByteRange,

    fn exclude(self: Writers, view: ByteRange) CallError!void {
        for (self.protected) |writer| if (storage.overlaps(writer, view)) return error.Aliasing;
    }

    fn checkReaders(self: Writers, p: Panel, action: Action) CallError!void {
        try self.exclude(try span(p.input));
        switch (action) {
            .gather => |list| {
                try self.exclude(try span(list));
                for (list) |row| {
                    const n = std.math.cast(usize, row.count) orelse return error.ExtentOverflow;
                    try self.exclude(try range(i64, row.indices, n));
                    try self.exclude(try range(f64, row.weights, n));
                }
            },
            .accumulate => |csr| {
                try self.exclude(try span(csr.offsets));
                try self.exclude(try span(csr.entries));
            },
            .stencil => |spec| {
                for (spec.offsets) |offsets| try self.exclude(try span(offsets));
                try self.exclude(try span(spec.diagonal));
                try self.exclude(try span(spec.coefficients));
                try self.exclude(try span(spec.correction));
            },
        }
    }
};

// One selection per submission. The callback uses Zig's task convention,
// and each ISA boundary uses a private C calling convention.
extern fn zynum_internal_panels_x86_avx2_fma(*const anyopaque, usize) callconv(.c) void;
extern fn zynum_internal_panels_x86_avx512(*const anyopaque, usize) callconv(.c) void;

fn invoke(comptime entry: anytype) execution.TaskFn {
    return struct {
        fn run(raw: *const anyopaque, index: usize) void {
            entry(raw, index);
        }
    }.run;
}

// A partition boundary can break an otherwise wide group. Keep the
// decision local to each gather task, after the single CPU tier check.
fn gatherOnWideCpu(raw: *const anyopaque, index: usize) void {
    const tasks: [*]const Task = @ptrCast(@alignCast(raw));
    const task = tasks[index];
    if (rows.canUseWideGather(task.action.gather[task.begin..task.end]))
        zynum_internal_panels_x86_avx512(raw, index)
    else
        zynum_internal_panels_x86_avx2_fma(raw, index);
}

fn selectTask(action: Action) execution.TaskFn {
    const tiered = options.dynamic_dispatch or
        (@hasDecl(options, "panel_dispatch") and options.panel_dispatch);
    if (comptime !tiered or @import("builtin").target.cpu.arch != .x86_64) return Task.execute;
    return switch (@import("../blas/cpu/dispatch.zig").selectedTier()) {
        .x86_avx2_fma => invoke(zynum_internal_panels_x86_avx2_fma),
        .x86_avx512 => if (action == .gather) gatherOnWideCpu else invoke(zynum_internal_panels_x86_avx512),
        else => Task.execute,
    };
}

pub const api = struct {
    pub const IndexedRow = kernel.IndexedRow;
    pub const Entry = kernel.Entry;
    pub const Compressed = kernel.Compressed;
    pub const Stencil = kernel.Stencil;
    pub const Arithmetic = kernel.Arithmetic;
    pub const Panel = kernel.Panel;
    pub const Action = kernel.Action;
    pub const Error = CallError;
    pub const apply = applyPanel;
};

/// Storage is borrowed through synchronous return. Invalid arguments leave
/// both output and report unchanged. Each nonempty action uses a single
/// provider lease for control and tasks and submits one batch.
fn applyPanel(context: *execution.Context, panel: Panel, action: Action, report: *execution.CallReport) CallError!void {
    return adapter.applyBorrowed(context, panel, action, report, .{});
}

/// Language adapters also protect their enclosing context, report and any
/// by-reference descriptors while the operation has borrowed them.
pub const adapter = struct {
    const Controls = struct {
        owner: Span = &.{},
        result: Span = &.{},
        panel: Span = &.{},
        stencil: Span = &.{},
    };

    pub fn applyBorrowed(context: *execution.Context, panel: Panel, action: Action, report: *execution.CallReport, extra: Controls) CallError!void {
        if (action != .stencil and panel.arithmetic == .fused_neighbors) return error.InvalidArgument;
        const core = try span(std.mem.asBytes(context));
        const owner = try span(extra.owner);
        // The outer owner may enclose the core. Require full coverage.
        if (extra.owner.len != 0 and (core.start < owner.start or core.end > owner.end)) return error.InvalidArgument;
        const protected = [_]ByteRange{
            if (extra.owner.len == 0) core else owner,
            try span(std.mem.asBytes(report)),
            try span(panel.output),
            try span(extra.result),
        };
        for (protected, 0..) |writer, i| {
            for (protected[i + 1 ..]) |other| if (storage.overlaps(writer, other)) return error.Aliasing;
        }
        const readers = [_]ByteRange{
            try span(extra.panel),             try span(extra.stencil),
            try span(std.mem.asBytes(&panel)), try span(std.mem.asBytes(&action)),
        };
        const writers: Writers = .{ .protected = &protected };
        for (readers) |r| try writers.exclude(r);
        try writers.checkReaders(panel, action);
        switch (action) {
            .gather => |list| try rows.validate(.{ .gather = list }, panel.width, panel.input, panel.output),
            .accumulate => |csr| try rows.validate(.{ .accumulate = csr }, panel.width, panel.input, panel.output),
            .stencil => |spec| try stencil.validate(spec, panel.width, panel.input, panel.output),
        }
        report.* = .{};
        var operation = context.begin() catch |err| return switch (err) {
            error.Closing => error.ContextClosing,
            error.CounterOverflow => error.CounterOverflow,
        };
        defer operation.end();
        const resources = execution.admittedResources(&operation);
        const items = if (action == .stencil) action.stencil.shape[1] else panel.output.len / panel.width;
        if (items == 0) return;
        const parts = resources.taskCount(items, 1);
        if (parts == 0) return error.Unsupported;
        var batch = try resources.acquireBatch(Task, parts, kernel.Claim, parts, report);
        defer batch.release(report);
        // Including lease padding. No control or task writes before this check.
        const lease = span(batch.backing()) catch return error.InvalidProvider;
        writers.exclude(lease) catch return error.InvalidProvider;
        for (readers) |r| if (storage.overlaps(lease, r)) return error.InvalidProvider;
        const scratch: Writers = .{ .protected = &.{lease} };
        scratch.checkReaders(panel, action) catch return error.InvalidProvider;

        @memset(batch.workspace, .pending);
        var begin: usize = 0;
        for (batch.values, 0..) |*task, i| {
            const end = begin + items / parts + @intFromBool(i < items % parts);
            task.* = .{ .claim = &batch.workspace[i], .panel = &panel, .action = &action, .begin = begin, .end = end };
            begin = end;
        }
        try batch.submit(selectTask(action), report);
        // Submission is synchronous. Inspect claims only after quiescence.
        var unsupported = false;
        for (batch.workspace) |claim| switch (claim) {
            .claimed => {},
            .unsupported => unsupported = true,
            .pending, .duplicate => {
                report.output = .partial_or_invalid;
                return error.InvalidProvider;
            },
        };
        if (unsupported) {
            report.output = .partial_or_invalid;
            return error.Unsupported;
        }
    }
};
