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
const sparse = @import("../sparse/prepared_rows.zig");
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

    fn checkStencil(self: Writers, spec: kernel.Stencil) CallError!void {
        for (spec.offsets) |offsets| try self.exclude(try span(offsets));
        try self.exclude(try span(spec.diagonal));
        try self.exclude(try span(spec.coefficients));
        try self.exclude(try span(spec.correction));
    }

    fn checkReaders(self: Writers, p: Panel, work: kernel.Work) CallError!void {
        try self.exclude(try span(p.input));
        // A copied prepared view is covered in full by its backing span.
        // A borrowed plan can also retain independent caller storage.
        if (work == .prepared_gather) {
            try work.prepared_gather.snapshot.excludeBorrowed(self.protected);
            if (work.prepared_gather.scale) |scale| try self.exclude(try span(scale));
            return;
        }
        if (work == .stencil_accumulate) {
            try self.checkScatter(work.stencil_accumulate.snapshot);
            if (work.stencil_accumulate.step) |step| try self.exclude(try span(step.previous));
            if (work.stencil_accumulate.products) |projection| try self.exclude(try span(projection.seed));
            try self.exclude(try span(work.stencil_accumulate.terms));
            try self.exclude(try span(work.stencil_accumulate.window));
            try self.exclude(try span(work.stencil_accumulate.coefficients));
            return self.checkStencil(work.stencil_accumulate.spec);
        }
        if (work == .prepared) return self.checkScatter(work.prepared);
        if (work != .borrowed) return;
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
            .stencil => |spec| try self.checkStencil(spec),
        }
    }

    fn checkScatter(self: Writers, snapshot: *const sparse.Snapshot) CallError!void {
        if (snapshot.borrowed) |borrowed| switch (borrowed) {
            .classic => |csr| {
                try self.exclude(try span(csr.offsets));
                try self.exclude(try span(csr.entries));
            },
            .compact => |csr| {
                try self.exclude(try span(csr.offsets));
                try self.exclude(try span(csr.indices));
                try self.exclude(try span(csr.weights));
            },
            .run => |csr| {
                try self.exclude(try span(csr.offsets));
                try self.exclude(try span(csr.index_offsets));
                try self.exclude(try span(csr.indices));
                try self.exclude(try span(csr.weights));
            },
            .row16 => |csr| {
                try self.exclude(try span(csr.offsets));
                try self.exclude(try span(csr.indices));
                try self.exclude(try span(csr.weights));
            },
            .tiled => |csr| {
                try self.exclude(try span(csr.boundaries));
                try self.exclude(try span(csr.groups));
                try self.exclude(try span(csr.row_offsets));
                try self.exclude(try span(csr.group_weight_offsets));
                try self.exclude(try span(csr.weights));
            },
        };
    }
};

// One selection per submission. The callback uses Zig's task convention,
// and each ISA boundary uses a private C calling convention.
extern fn zynum_internal_panels_aarch64_sme2(*const anyopaque, usize) callconv(.c) void;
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
    const list = gatherRows(task.work.*).?;
    if (rows.canUseWideGather(list[task.begin..task.end]))
        zynum_internal_panels_x86_avx512(raw, index)
    else
        zynum_internal_panels_x86_avx2_fma(raw, index);
}

fn gatherRows(work: kernel.Work) ?[]const rows.Row {
    return switch (work) {
        .borrowed => |action| if (action.* == .gather) action.gather else null,
        .prepared_gather => |op| op.snapshot.borrowedRows(),
        else => null,
    };
}

fn selectTask(gather: bool, prepared_shared: bool) execution.TaskFn {
    if (comptime @import("builtin").target.cpu.arch == .aarch64 and
        @hasDecl(options, "panel_dispatch") and options.panel_dispatch)
    {
        if (!prepared_shared) return Task.execute;
        return switch (@import("../blas/cpu/dispatch.zig").selectedTier()) {
            .aarch64_sme2, .aarch64_sme2p1 => invoke(zynum_internal_panels_aarch64_sme2),
            else => Task.execute,
        };
    }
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
    pub const Step = kernel.Step;
    pub const SeriesTerm = kernel.SeriesTerm;
    pub const WindowTerm = kernel.WindowTerm;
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

    /// Snapshot borrowed index prefixes and weights into one provider lease.
    pub fn prepareGather(context: *execution.Context, input_rows: usize, list: []const IndexedRow, report: *execution.CallReport) Error!*PreparedRows {
        return plans.prepareGather(context, input_rows, list, report, .{});
    }

    /// Overwrite the destination. A scatter handle cannot be used here.
    pub fn gatherPrepared(context: *execution.Context, panel: kernel.Panel, handle: *const PreparedRows, report: *execution.CallReport) Error!void {
        return adapter.applyGatherPrepared(context, panel, handle, report, .{});
    }

    /// One factor per output row, read during the call. Each output lane is
    /// scaled as (+0 + gathered) * factor, before returning to the caller.
    pub fn gatherScaledPrepared(context: *execution.Context, panel: kernel.Panel, handle: *const PreparedRows, scale: []const f64, report: *execution.CallReport) Error!void {
        return adapter.applyGatherRows(context, panel, .{ .handle = handle, .scale = scale }, report, .{});
    }

    /// The width may vary between calls. Retain both logical row counts.
    pub fn accumulatePrepared(context: *execution.Context, panel: kernel.Panel, handle: *const PreparedRows, report: *execution.CallReport) Error!void {
        return adapter.applyPrepared(context, panel, handle, report, .{});
    }

    /// One batch, identical element order to stencil followed by prepared
    /// accumulation. Neighbor-only contraction leaves the row products split.
    /// An optional step maps the result to twice the action minus the
    /// previous state and can copy or accumulate this into a separate series.
    pub fn stencilAccumulatePrepared(context: *execution.Context, panel: kernel.Panel, spec: kernel.Stencil, handle: *const PreparedRows, coefficients: []const f64, step: ?Step, report: *execution.CallReport) Error!void {
        return adapter.applyStencilPrepared(context, panel, .{ .spec = spec, .handle = handle, .coefficients = coefficients, .step = step }, report, .{});
    }

    /// Complete one recurrence and accumulate 1..16 weighted series.
    /// Each pair of lanes stores the real and imaginary parts of a value.
    /// Rotate by i before accumulation for terms marked imaginary.
    pub fn stencilAccumulateSeriesPrepared(context: *execution.Context, panel: kernel.Panel, spec: kernel.Stencil, handle: *const PreparedRows, coefficients: []const f64, previous: []const f64, terms: []const SeriesTerm, report: *execution.CallReport) Error!void {
        if (terms.len == 0) return error.InvalidArgument;
        return adapter.applyStencilPrepared(context, panel, .{
            .spec = spec,
            .handle = handle,
            .coefficients = coefficients,
            .step = .{ .previous = previous },
            .terms = terms,
        }, report, .{});
    }

    /// Complete a recurrence and add selected previous, current and new
    /// states to each destination. Consume state bits in ascending order.
    pub fn stencilAccumulateWindowPrepared(context: *execution.Context, panel: kernel.Panel, spec: kernel.Stencil, handle: *const PreparedRows, coefficients: []const f64, previous: []const f64, terms: []const WindowTerm, report: *execution.CallReport) Error!void {
        if (terms.len == 0) return error.InvalidArgument;
        return adapter.applyStencilPrepared(context, panel, .{
            .spec = spec,
            .handle = handle,
            .coefficients = coefficients,
            .step = .{ .previous = previous },
            .window = terms,
        }, report, .{});
    }

    /// Complete one state-only recurrence and overwrite one or three lane
    /// reductions. Width is 4, 8, 16 or 32. For each lane, sum
    /// (weight * seed) * next, and for a 3*width result also sum
    /// (weight * next) * current and (weight * next) * next.
    /// Previous and seed match the full panel. Products round separately;
    /// the caller and workers require default floating-point controls.
    /// The result is published after successful synchronous completion.
    pub fn stencilAccumulateProductsPrepared(context: *execution.Context, panel: kernel.Panel, spec: kernel.Stencil, handle: *const PreparedRows, coefficients: []const f64, previous: []const f64, seed: []const f64, weight: f64, result: []f64, report: *execution.CallReport) Error!void {
        return reduceProducts(false, context, panel, spec, handle, coefficients, previous, seed, weight, result, report);
    }

    /// Same operands as stencilAccumulateProductsPrepared. Form one
    /// partial per physical x-line (1..65536) and use the contiguous
    /// column-product tree, independently of task count.
    pub fn stencilAccumulateLineProductsPrepared(context: *execution.Context, panel: kernel.Panel, spec: kernel.Stencil, handle: *const PreparedRows, coefficients: []const f64, previous: []const f64, seed: []const f64, weight: f64, result: []f64, report: *execution.CallReport) Error!void {
        return reduceProducts(true, context, panel, spec, handle, coefficients, previous, seed, weight, result, report);
    }

    fn reduceProducts(comptime by_line: bool, context: *execution.Context, panel: kernel.Panel, spec: kernel.Stencil, handle: *const PreparedRows, coefficients: []const f64, previous: []const f64, seed: []const f64, weight: f64, result: []f64, report: *execution.CallReport) Error!void {
        return adapter.applyStencilProjected(context, panel, .{
            .spec = spec,
            .handle = handle,
            .coefficients = coefficients,
            .step = .{ .previous = previous },
            .products = .{ .seed = seed, .weight = weight, .result = result, .by_line = by_line },
        }, report, .{});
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
        step: Span = &.{},
        terms: Span = &.{},
    };

    pub fn applyBorrowed(context: *execution.Context, panel: Panel, action: Action, report: *execution.CallReport, extra: Controls) CallError!void {
        return submit(null, context, panel, action, report, extra);
    }

    pub const prepareRows = plans.prepare;
    pub const prepareBorrowedRows = plans.prepareBorrowed;
    pub const prepareBorrowedCompactRows = plans.prepareBorrowedCompact;
    pub const prepareBorrowedRunRows = plans.prepareBorrowedRun;
    pub const prepareBorrowedRow16Rows = plans.prepareBorrowedRow16;
    pub const prepareBorrowedTiled = plans.prepareBorrowedTiled;
    pub const TileBoundary = @import("../sparse/tiled_scatter.zig").Boundary;
    pub const TileGroup = @import("../sparse/tiled_scatter.zig").Group;
    pub const prepareGather = plans.prepareGather;
    pub const prepareBorrowedGather = plans.prepareBorrowedGather;
    pub const releaseRows = plans.release;

    pub fn applyPrepared(context: *execution.Context, panel: Panel, handle: *const plans.Handle, report: *execution.CallReport, extra: Controls) CallError!void {
        return submit(.scatter, context, panel, handle, report, extra);
    }

    pub fn applyGatherPrepared(context: *execution.Context, panel: Panel, handle: *const plans.Handle, report: *execution.CallReport, extra: Controls) CallError!void {
        return applyGatherRows(context, panel, .{ .handle = handle }, report, extra);
    }

    pub const GatherRows = struct {
        handle: *const plans.Handle,
        scale: ?[]const f64 = null,
    };

    pub fn applyGatherRows(context: *execution.Context, panel: Panel, action: GatherRows, report: *execution.CallReport, extra: Controls) CallError!void {
        return submit(.gather, context, panel, action, report, extra);
    }

    pub const SeriesTerm = kernel.SeriesTerm;
    pub const WindowTerm = kernel.WindowTerm;
    pub const max_series_terms = 16;

    pub const ProductRequest = struct {
        seed: []const f64,
        weight: f64,
        result: []f64,
        by_line: bool = false,
    };

    pub const StencilRows = struct {
        spec: kernel.Stencil,
        handle: *const plans.Handle,
        coefficients: []const f64,
        step: ?kernel.Step = null,
        terms: []const SeriesTerm = &.{},
        window: []const WindowTerm = &.{},
        products: ?ProductRequest = null,
    };

    pub fn applyStencilProjected(context: *execution.Context, panel: Panel, action: StencilRows, report: *execution.CallReport, extra: Controls) CallError!void {
        if (action.products == null) return error.InvalidArgument;
        return applyStencilPrepared(context, panel, action, report, extra);
    }

    pub fn applyStencilPrepared(context: *execution.Context, panel: Panel, action: StencilRows, report: *execution.CallReport, extra: Controls) CallError!void {
        return submit(.scatter, context, panel, action, report, extra);
    }

    fn submit(comptime kind: ?plans.Kind, context: *execution.Context, panel: Panel, action: anytype, report: *execution.CallReport, extra: Controls) CallError!void {
        const prepared = kind != null;
        const combined = @TypeOf(action) == StencilRows;
        if (panel.arithmetic == .fused_neighbors and !combined and (prepared or action != .stencil)) return error.InvalidArgument;
        const controls: memory.Controls = .{ .owner = extra.owner, .result = extra.result };
        const base = try controls.protected(context, report, try span(panel.output));
        const step: ?kernel.Step = if (combined) action.step else null;
        const series = if (step) |post| try span(post.series) else try span(@as(Span, &.{}));
        try memory.exclude(&base, series);
        const products: ?kernel.Products = if (combined) if (action.products) |projection| .{
            .seed = projection.seed,
            .weight = projection.weight,
            .result = projection.result,
            .by_line = projection.by_line,
        } else null else null;
        const terms: []const SeriesTerm = if (combined) action.terms else &.{};
        const window: []const WindowTerm = if (combined) action.window else &.{};
        if (terms.len != 0 and window.len != 0) return error.InvalidArgument;
        const destinations = @max(terms.len, window.len);
        if (destinations > max_series_terms) return error.InvalidArgument;
        if (destinations != 0) {
            const post = step orelse return error.InvalidArgument;
            if (panel.width % 2 != 0 or post.series.len != 0 or post.weight != null) return error.InvalidArgument;
        }
        var ranges: [base.len + 1 + max_series_terms]ByteRange = undefined;
        if (products) |projection| {
            const post = step orelse return error.InvalidArgument;
            if (post.series.len != 0 or post.weight != null or destinations != 0) return error.InvalidArgument;
            if (panel.width != 4 and panel.width != 8 and panel.width != 16 and panel.width != 32) return error.InvalidArgument;
            if (!std.math.isFinite(projection.weight) or projection.seed.len != panel.output.len or
                (projection.result.len != panel.width and projection.result.len != 3 * panel.width)) return error.InvalidArgument;
            const result = try span(projection.result);
            try memory.exclude(&base, result);
            ranges[base.len + 1] = result;
        }
        @memcpy(ranges[0..base.len], &base);
        ranges[base.len] = series;
        inline for (.{ terms, window }) |list| {
            for (list, 0..) |term, i| {
                const valid = if (@TypeOf(term) == SeriesTerm) std.math.isFinite(term.weight) else term.valid();
                if (term.output.len != panel.output.len or !valid) return error.InvalidArgument;
                const destination = try span(term.output);
                try memory.exclude(ranges[0 .. base.len + 1 + i], destination);
                ranges[base.len + 1 + i] = destination;
            }
        }
        const protected = ranges[0 .. base.len + 1 + (if (products != null) 1 else destinations)];
        const view = if (prepared) try plans.borrow(kind.?, context, if (combined or kind == .gather) action.handle else action, protected) else {};
        var work: kernel.Work = if (kind) |plan_kind| switch (plan_kind) {
            .scatter => if (combined) .{ .stencil_accumulate = .{
                .spec = action.spec,
                .snapshot = view.snapshot,
                .coefficients = action.coefficients,
                .step = step,
                .terms = terms,
                .window = window,
                .products = products,
            } } else .{ .prepared = view.snapshot },
            .gather => .{ .prepared_gather = .{ .snapshot = view.snapshot, .scale = action.scale } },
        } else .{ .borrowed = &action };
        const backing: Span = if (prepared) view.backing else &.{};
        const readers = [_]ByteRange{
            try span(extra.step),
            try span(extra.terms),
            try span(extra.panel),
            try span(extra.stencil),
            try span(backing),
            try span(std.mem.asBytes(&panel)),
            try span(std.mem.asBytes(&action)),
            try span(std.mem.asBytes(&work)),
        };
        const writers: Writers = .{ .protected = protected };
        for (readers) |r| try writers.exclude(r);
        try writers.checkReaders(panel, work);
        if (prepared) {
            if (combined) try stencil.validate(action.spec, panel.width, panel.input, panel.output);
            if (kind == .gather) {
                if (action.scale) |scale| {
                    if (scale.len != view.snapshot.output_rows) return error.InvalidArgument;
                }
            }
            if (step) |post| {
                const n = panel.output.len;
                if (post.previous.len != n or (post.series.len != 0 and post.series.len != n)) return error.InvalidArgument;
                if (post.weight) |weight| {
                    if (post.series.len == 0 or !std.math.isFinite(weight)) return error.InvalidArgument;
                }
            }
            const values = if (combined) action.coefficients else panel.input;
            if (panel.width == 0 or values.len % panel.width != 0 or panel.output.len % panel.width != 0 or
                view.snapshot.input_rows != values.len / panel.width or view.snapshot.output_rows != panel.output.len / panel.width)
                return error.InvalidArgument;
        } else switch (action) {
            .gather => |list| try rows.validate(.{ .gather = list }, panel.width, panel.input, panel.output),
            .accumulate => |csr| try rows.validate(.{ .accumulate = csr }, panel.width, panel.input, panel.output),
            .stencil => |spec| try stencil.validate(spec, panel.width, panel.input, panel.output),
        }
        report.* = .{};
        if (products != null and !@import("floating_point.zig").defaultControls()) return error.Unsupported;
        var operation = try memory.admit(context);
        defer operation.end();
        const resources = execution.admittedResources(&operation);
        const items = if (kind == .gather)
            view.snapshot.taskCount()
        else if (combined)
            action.spec.shape[1] * action.spec.shape[2]
        else if (!prepared and action == .stencil)
            action.stencil.shape[1] * action.stencil.shape[2]
        else
            panel.output.len / panel.width;
        if (items == 0) return;
        const parts = resources.taskCount(items, 1);
        if (parts == 0) return error.Unsupported;
        if (products != null) {
            return executeBatch(true, resources, parts, items, &panel, &work, writers, &readers, report);
        }
        return executeBatch(false, resources, parts, items, &panel, &work, writers, &readers, report);
    }

    fn executeBatch(comptime projected: bool, resources: anytype, parts: usize, items: usize, panel: *const Panel, work: *kernel.Work, writers: Writers, readers: []const ByteRange, report: *execution.CallReport) CallError!void {
        const Element = if (projected) f64 else kernel.Claim;
        // The products batch adds a result-width partial per task or
        // physical x-line. The same lease also covers packed claim bytes.
        const by_line = projected and work.stencil_accumulate.products.?.by_line;
        if (by_line and items > 65536) return error.Unsupported;
        const partial_count = if (by_line) items else parts;
        const partial_elements = if (projected)
            std.math.mul(usize, partial_count, work.stencil_accumulate.products.?.result.len) catch return error.ExtentOverflow
        else
            0;
        const claim_elements = if (projected) (parts - 1) / @sizeOf(f64) + 1 else parts;
        const total = std.math.add(usize, partial_elements, claim_elements) catch return error.ExtentOverflow;
        var batch = try resources.acquireSelfCheckedBatch(Task, parts, Element, total, report);
        defer batch.release(report);
        // Including lease padding. No control or task writes before this check.
        const lease = span(batch.backing()) catch return error.InvalidProvider;
        writers.exclude(lease) catch return error.InvalidProvider;
        for (readers) |r| if (storage.overlaps(lease, r)) return error.InvalidProvider;
        const scratch: Writers = .{ .protected = &.{lease} };
        scratch.checkReaders(panel.*, work.*) catch return error.InvalidProvider;

        const claims: []kernel.Claim = if (projected) blk: {
            if (!@import("floating_point.zig").defaultControls()) return error.Unsupported;
            work.stencil_accumulate.products.?.partials = batch.workspace[0..partial_elements];
            const bytes = std.mem.sliceAsBytes(batch.workspace[partial_elements..]);
            const ptr: [*]kernel.Claim = @ptrCast(bytes.ptr);
            break :blk ptr[0..parts];
        } else batch.workspace;
        @memset(claims, .pending);
        var ends: [execution.max_tasks]usize = undefined;
        const gather = gatherRows(work.*);
        const cached_ends = switch (work.*) {
            .prepared_gather => |g| g.snapshot.borrowedTaskEnds(ends[0..parts]),
            .prepared => |snapshot| snapshot.borrowedTaskEnds(ends[0..parts]),
            else => null,
        };
        const weighted = if (cached_ends != null) true else if (gather) |list| rows.balanceGather(list, ends[0..parts]) else false;
        const cuts = cached_ends orelse ends[0..parts];
        var begin: usize = 0;
        for (batch.values, 0..) |*task, i| {
            const end = if (weighted) cuts[i] else begin + items / parts + @intFromBool(i < items % parts);
            task.* = .{ .claim = &claims[i], .panel = panel, .work = work, .begin = begin, .end = end };
            begin = end;
        }
        const prepared_shared = work.* == .prepared_gather and gather == null and panel.arithmetic == .fused and
            @import("../sparse/prepared_gather.zig").prefersStreaming(panel.width, work.prepared_gather.snapshot.input_rows, parts == 1);
        batch.submit(selectTask(gather != null, prepared_shared), report) catch |err| {
            // Rejection promises the provider never accessed the task data.
            // A claim is independent evidence to the contrary. In that case
            // quiescence cannot be established, and releasing the batch or
            // returning borrowed storage would violate the lifetime contract.
            // This check is confined to the failed submission path.
            if (report.provider.state != .quiescent) {
                for (claims) |*claim| {
                    if (@atomicLoad(kernel.Claim, claim, .acquire) != .pending)
                        std.debug.panic("ZYNUM_PANEL_PROVIDER_CONTRACT_FAILURE: provider reported no access after a panel task ran; state={d} status={d}", .{ @backingInt(report.provider.state), report.provider.returned_status });
                }
            }
            return err;
        };
        // Submission is synchronous. Inspect claims only after quiescence.
        var unsupported = false;
        for (claims) |claim| switch (claim) {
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
        if (projected) {
            // A synchronous provider can leave the submitting thread with
            // altered controls even when every worker claim is valid.
            if (!@import("floating_point.zig").defaultControls()) {
                report.output = .partial_or_invalid;
                return error.Unsupported;
            }
            work.stencil_accumulate.products.?.finish(partial_count);
        }
    }
};
