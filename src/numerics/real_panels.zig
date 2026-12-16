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
const memory = @import("panel_memory.zig");
const plans = @import("prepared_panel.zig");
const CallError = execution.ExecutionError || rows.Error || memory.Error;
const options = @import("zynum-build-options");
const storage = @import("storage.zig");
const std = @import("std");

const ByteRange = storage.ByteRange;
const Span = []const u8;

const range = memory.range;
const span = memory.span;

const Writers = struct {
    protected: []const ByteRange,

    fn exclude(self: Writers, view: ByteRange) CallError!void {
        try memory.exclude(self.protected, view);
    }

    fn checkReaders(self: Writers, p: Panel, work: kernel.Work) CallError!void {
        try self.exclude(try span(p.input));
        // A prepared view is covered in full by its backing span.
        if (work == .prepared) return;
        switch (work.borrowed.*) {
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
    if (rows.canUseWideGather(task.work.borrowed.gather[task.begin..task.end]))
        zynum_internal_panels_x86_avx512(raw, index)
    else
        zynum_internal_panels_x86_avx2_fma(raw, index);
}

fn selectTask(gather: bool) execution.TaskFn {
    const tiered = options.dynamic_dispatch or
        (@hasDecl(options, "panel_dispatch") and options.panel_dispatch);
    if (comptime !tiered or @import("builtin").target.cpu.arch != .x86_64) return Task.execute;
    return switch (@import("../blas/cpu/dispatch.zig").selectedTier()) {
        .x86_avx2_fma => invoke(zynum_internal_panels_x86_avx2_fma),
        .x86_avx512 => if (gather) gatherOnWideCpu else invoke(zynum_internal_panels_x86_avx512),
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
    pub const PreparedRows = plans.Handle;

    /// Copy validated indices and weights into one pinned provider lease.
    /// The source arrays need only survive this call.
    pub fn prepareRows(context: *execution.Context, input_rows: usize, csr: kernel.Compressed, report: *execution.CallReport) Error!*PreparedRows {
        return plans.prepare(context, input_rows, csr, report, .{});
    }

    /// The width may vary between calls. Retain both logical row counts.
    pub fn accumulatePrepared(context: *execution.Context, panel: kernel.Panel, handle: *const PreparedRows, report: *execution.CallReport) Error!void {
        return adapter.applyPrepared(context, panel, handle, report, .{});
    }

    /// Serialize with all applications. Valid even after requestClose.
    pub fn releaseRows(context: *execution.Context, handle: *PreparedRows, report: *execution.CallReport) Error!void {
        return plans.release(context, handle, report, .{});
    }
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
        return submit(context, panel, action, report, extra);
    }

    pub const prepareRows = plans.prepare;
    pub const releaseRows = plans.release;

    pub fn applyPrepared(context: *execution.Context, panel: Panel, handle: *const plans.Handle, report: *execution.CallReport, extra: Controls) CallError!void {
        return submit(context, panel, handle, report, extra);
    }

    fn submit(context: *execution.Context, panel: Panel, action: anytype, report: *execution.CallReport, extra: Controls) CallError!void {
        const prepared = @TypeOf(action) == *const plans.Handle;
        if (panel.arithmetic == .fused_neighbors and (prepared or action != .stencil)) return error.InvalidArgument;
        const controls: memory.Controls = .{ .owner = extra.owner, .result = extra.result };
        const protected = try controls.protected(context, report, try span(panel.output));
        const view = if (prepared) try plans.borrow(context, action, &protected) else {};
        const work: kernel.Work = if (prepared) .{ .prepared = view.snapshot } else .{ .borrowed = &action };
        const backing: Span = if (prepared) view.backing else &.{};
        const readers = [_]ByteRange{
            try span(extra.panel),             try span(extra.stencil),            try span(backing),
            try span(std.mem.asBytes(&panel)), try span(std.mem.asBytes(&action)), try span(std.mem.asBytes(&work)),
        };
        const writers: Writers = .{ .protected = &protected };
        for (readers) |r| try writers.exclude(r);
        try writers.checkReaders(panel, work);
        if (prepared) {
            if (panel.width == 0 or panel.input.len % panel.width != 0 or panel.output.len % panel.width != 0 or
                view.snapshot.input_rows != panel.input.len / panel.width or view.snapshot.output_rows != panel.output.len / panel.width)
                return error.InvalidArgument;
        } else switch (action) {
            .gather => |list| try rows.validate(.{ .gather = list }, panel.width, panel.input, panel.output),
            .accumulate => |csr| try rows.validate(.{ .accumulate = csr }, panel.width, panel.input, panel.output),
            .stencil => |spec| try stencil.validate(spec, panel.width, panel.input, panel.output),
        }
        report.* = .{};
        var operation = try memory.admit(context);
        defer operation.end();
        const resources = execution.admittedResources(&operation);
        const items = if (!prepared and action == .stencil) action.stencil.shape[1] else panel.output.len / panel.width;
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
        scratch.checkReaders(panel, work) catch return error.InvalidProvider;

        @memset(batch.workspace, .pending);
        var ends: [execution.max_tasks]usize = undefined;
        const gather = work == .borrowed and work.borrowed.* == .gather;
        const weighted = gather and rows.balanceGather(work.borrowed.gather, ends[0..parts]);
        var begin: usize = 0;
        for (batch.values, 0..) |*task, i| {
            const end = if (weighted) ends[i] else begin + items / parts + @intFromBool(i < items % parts);
            task.* = .{ .claim = &batch.workspace[i], .panel = &panel, .work = &work, .begin = begin, .end = end };
            begin = end;
        }
        try batch.submit(selectTask(gather), report);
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
