// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Synchronous checked F64 Chebyshev operations on caller-owned column-major panels.
const std = @import("std");
const dense = @import("../../numerics/dense.zig");
const native = @import("native.zig");
const storage = @import("../../numerics/storage.zig");
const execution = @import("zynum-execution");

pub const Kind = enum { series, moments };
pub const Phase = native.Phase;

pub const Report = struct {
    phase: Phase = .validation,
    output_complete: bool = false,
    admission_attempted: bool = false,
    admission_succeeded: bool = false,
    order: ?usize = null,
    callback_order: ?usize = null,
    callbacks_returned: usize = 0,
};

/// Apply the original, unscaled operator to the input panel and write all
/// logical output elements before returning. The compact panels and Context
/// are borrowed only for the callback. An empty panel has an empty slice.
pub const Operator = struct {
    context: ?*anyopaque = null,
    apply: *const fn (?*anyopaque, *execution.Context, dense.ConstMatrix(f64), dense.Matrix(f64)) anyerror!void,
};

pub const Series = struct {
    input: dense.ConstMatrix(f64),
    output: dense.Matrix(f64),
    workspace: []f64,
    coefficients: []const f64,
    lower: f64,
    upper: f64,
    operator: Operator,
};

pub const Moments = struct {
    input: dense.ConstMatrix(f64),
    output: dense.Matrix(f64),
    workspace: []f64,
    orders: usize,
    lower: f64,
    upper: f64,
    operator: Operator,
};

fn nativeKind(kind: Kind) native.Kind {
    return switch (kind) {
        .series => .series,
        .moments => .moments,
    };
}

/// Required workspace in f64 elements. Orders include order zero.
pub fn workspaceElements(kind: Kind, rows: usize, columns: usize, orders: usize) !usize {
    const max_elements = std.math.maxInt(isize) / @sizeOf(f64);
    if (kind == .series and orders > max_elements) return error.ExtentOverflow;
    const elements = native.workspaceElements(nativeKind(kind), rows, columns, orders) catch |err| return switch (err) {
        error.InvalidArgument => error.InvalidArgument,
        error.InvalidView => error.InvalidView,
        error.Overflow => error.ExtentOverflow,
    };
    if (elements > max_elements) return error.ExtentOverflow;
    return @intCast(elements);
}

/// Evaluate the interval-scaled Chebyshev series, one coefficient per order.
/// Keep the Context, operator state, and panel storage live through return.
/// Workspace and report require exclusive, disjoint storage. Input and output
/// may overlap. Input and coefficients stay immutable until publication.
/// Coefficient storage must be disjoint from output storage.
/// Only a completed call publishes logical output; workspace may change on
/// failure. Leading-dimension padding and excess workspace stay untouched.
pub fn series(context: *execution.Context, args: Series, report: *Report) !void {
    return invoke(.series, false, false, context, args, report);
}

/// Compute raw moments independently per input column. Output rows index
/// orders starting at zero. The borrowing and publication rules match series.
pub fn moments(context: *execution.Context, args: Moments, report: *Report) !void {
    return invoke(.moments, false, false, context, args, report);
}

/// Evaluate the series with explicitly selected binary64 recurrence and
/// coefficient arithmetic. Borrowing and publication follow series.
/// Intermediate overflow or unsupported floating-point controls result in
/// NumericalFailure with unchanged output. The callback must preserve
/// nearest rounding, masked exceptions, and gradual underflow. The
/// recurrence observes native overflow even when a widened result would
/// be representable. The interval midpoint and recurrence scales are
/// rounded to binary64 before use. Arithmetic and callback errors can
/// accumulate with order and conditioning. Relative accuracy can be poor
/// under cancellation. A successful call certifies completion and
/// finiteness of the result.
pub fn seriesNativeF64(context: *execution.Context, args: Series, report: *Report) !void {
    return invoke(.series, true, false, context, args, report);
}

/// Compute raw moments using the same native recurrence as seriesNativeF64.
/// Products round to binary64 and compensated lane and column reductions
/// limit summation error. The borrowing rules and native numerical contract
/// match seriesNativeF64.
pub fn momentsNativeF64(context: *execution.Context, args: Moments, report: *Report) !void {
    return invoke(.moments, true, false, context, args, report);
}

/// Compute raw moments for a real self-adjoint operator using the identities
/// T[2j] = 2*T[j]^2 - I and T[2j-1] = 2*T[j]*T[j-1] - T[1].
/// The caller explicitly asserts self-adjointness in the Euclidean inner
/// product, a fixed linear operator, and an interval enclosing its spectrum.
/// This precondition is not checked. No normalization is applied.
/// Uses the same workspace and native binary64 contract as momentsNativeF64,
/// with floor(orders/2) callbacks (none for zero columns). Callback order is
/// the recurrence state degree j. During reduction and completion, report.order
/// is the requested moment degree. Cancellation and roundoff differ from the
/// direct recurrence; compare against an accuracy requirement before use.
pub fn momentsSelfAdjointNativeF64(context: *execution.Context, args: Moments, report: *Report) !void {
    return invoke(.moments, true, true, context, args, report);
}

fn sliceRange(values: []const f64) !storage.ByteRange {
    if (values.len == 0) return .{ .start = 0, .end = 0 };
    const bytes = storage.byteLength(values.len, @sizeOf(f64)) catch return error.ExtentOverflow;
    if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
    return storage.byteRange(@intFromPtr(values.ptr), bytes) catch error.ExtentOverflow;
}

fn buffer(values: []const f64, ld: usize) native.ConstBuffer {
    return .{ .address = if (values.len == 0) 0 else @intFromPtr(values.ptr), .backing = values.len, .ld = ld };
}

fn callbackView(comptime View: type, panel: anytype) View {
    const rows: usize = @intCast(panel.rows);
    const columns: usize = @intCast(panel.columns);
    const ld: usize = @intCast(panel.ld);
    // The checked Core owns this work panel's geometry and backing.
    const extent = dense.extent(rows, columns, ld) catch @panic("invalid spectral work panel");
    return .{
        .values = if (extent == 0) &.{} else panel.data.?[0..extent],
        .row_count = rows,
        .column_count = columns,
        .leading_dimension = ld,
    };
}

const Bridge = struct {
    operator: Operator,
    callback_error: ?anyerror = null,

    fn apply(raw: ?*anyopaque, context: *execution.Context, input: native.ConstPanel, output: native.Panel) i32 {
        const self: *Bridge = @ptrCast(@alignCast(raw.?));
        self.operator.apply(
            self.operator.context,
            context,
            callbackView(dense.ConstMatrix(f64), input),
            callbackView(dense.Matrix(f64), output),
        ) catch |err| {
            self.callback_error = err;
            return -1;
        };
        return 0;
    }
};

fn invoke(comptime kind: Kind, comptime native_f64: bool, comptime self_adjoint: bool, context: *execution.Context, args: if (kind == .series) Series else Moments, report: *Report) !void {
    const coefficients: []const f64 = if (kind == .series) args.coefficients else &.{};
    const orders = if (kind == .series) coefficients.len else args.orders;
    const ranges = [_]storage.ByteRange{
        try sliceRange(args.input.values),
        try sliceRange(args.output.values),
        try sliceRange(args.workspace),
        try sliceRange(coefficients),
    };
    const context_range = storage.byteRange(@intFromPtr(context), @sizeOf(execution.Context)) catch return error.ExtentOverflow;
    const report_range = storage.byteRange(@intFromPtr(report), @sizeOf(Report)) catch return error.ExtentOverflow;
    if (storage.overlaps(context_range, report_range)) return error.AliasingNotAllowed;
    for (ranges) |range| {
        if (storage.overlaps(report_range, range)) return error.AliasingNotAllowed;
    }
    report.* = .{};
    for (ranges) |range| {
        if (storage.overlaps(context_range, range)) return error.AliasingNotAllowed;
    }
    if (args.output.row_count != (if (kind == .series) args.input.row_count else orders) or
        args.output.column_count != args.input.column_count) return error.DimensionMismatch;

    // The typed borrow contract provides exclusive access to the workspace
    // and report. Callback code receives just its borrowed panel views.
    var bridge: Bridge = .{ .operator = args.operator };
    var core_report: native.Report = .{};
    const call = if (self_adjoint) native.invokeSelfAdjointNativeF64 else if (native_f64) native.invokeNativeF64 else native.invoke;
    const status = call(context, .{
        .kind = nativeKind(kind),
        .rows = args.input.row_count,
        .columns = args.input.column_count,
        .orders = orders,
        .lower = args.lower,
        .upper = args.upper,
        .input = buffer(args.input.values, args.input.leading_dimension),
        .coefficients = buffer(coefficients, orders),
        .output = buffer(args.output.values, args.output.leading_dimension),
        .work = buffer(args.workspace, args.input.row_count),
        .operator = .{ .data = &bridge, .apply = Bridge.apply },
    }, &core_report);
    report.* = .{
        .phase = core_report.phase,
        .output_complete = core_report.output_complete,
        .admission_attempted = core_report.admission_attempted,
        .admission_succeeded = core_report.admission_succeeded,
        .order = if (core_report.progress.order_valid) @intCast(core_report.progress.order) else null,
        .callback_order = if (core_report.progress.callback_returned) @intCast(core_report.progress.callback_order) else null,
        .callbacks_returned = @intCast(core_report.progress.callbacks_returned),
    };
    return switch (status) {
        .ok => {},
        .invalid_argument, .invalid_control => error.InvalidArgument,
        .view_invalid => error.InvalidView,
        .overflow => error.ExtentOverflow,
        .aliasing => error.AliasingNotAllowed,
        .busy => error.ContextBusy,
        .context_failure => switch (core_report.admission) {
            .closing => error.ContextClosing,
            .counter_overflow => error.CounterOverflow,
            .ok => error.ContextFailure,
        },
        .callback_failure => bridge.callback_error orelse error.CallbackFailure,
        .nonfinite_input => error.NonFiniteInput,
        .numerical_failure => error.NumericalFailure,
    };
}
