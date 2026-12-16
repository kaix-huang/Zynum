// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! A provider-backed CSR snapshot stays pinned independently of each application.
const std = @import("std");
const execution = @import("zynum-execution");
const memory = @import("panel_memory.zig");
const sparse = @import("../sparse/prepared_rows.zig");
const rows = @import("../sparse/indexed_rows.zig");

pub const Handle = opaque {};
const Error = memory.Error || execution.ExecutionError || rows.Error;
const alignment = @max(8, @alignOf(execution.OperationScratch(u8)));
const Word = struct { byte: u8 align(alignment) };
const State = struct {
    owner: *execution.Context,
    scratch: execution.OperationScratch(Word),
    rows: sparse.Snapshot,
};

comptime {
    if (@alignOf(State) > alignment or @sizeOf(State) % alignment != 0 or @sizeOf(Word) != alignment)
        @compileError("unexpected prepared panel alignment");
}

pub const Controls = struct {
    owner: []const u8 = &.{},
    result: []const u8 = &.{},
    slot: []const u8 = &.{},

    fn writers(self: Controls, context: *execution.Context, report: *execution.CallReport) Error![4]memory.Bounds {
        const controls: memory.Controls = .{ .owner = self.owner, .result = self.result };
        return controls.protected(context, report, try memory.span(self.slot));
    }
};

pub fn prepare(context: *execution.Context, input_rows: usize, csr: rows.Compressed, report: *execution.CallReport, extra: Controls) Error!*Handle {
    const writers = try extra.writers(context, report);
    const readers = [_]memory.Bounds{
        try memory.span(std.mem.asBytes(&csr)), try memory.span(csr.offsets), try memory.span(csr.entries),
    };
    for (readers) |reader| try memory.exclude(&writers, reader);
    if (csr.offsets.len == 0) return error.InvalidArgument;
    const max_rows = std.math.maxInt(isize) / @sizeOf(f64);
    if (input_rows > max_rows or csr.offsets.len - 1 > max_rows) return error.ExtentOverflow;
    const layout = try sparse.measure(csr, input_rows, csr.offsets.len - 1);
    const size = std.math.add(usize, @sizeOf(State), layout.bytes) catch return error.ExtentOverflow;
    if (size > std.math.maxInt(isize) - (alignment - 1)) return error.ExtentOverflow;
    report.* = .{};
    var operation = try memory.admit(context);
    defer operation.end();
    var scratch = try execution.admittedResources(&operation).acquireScratch(Word, 1 + (size - 1) / alignment, report);
    errdefer scratch.release(report);

    // Include header, payload and trailing padding. Do not initialize any of
    // them until a misbehaving provider can no longer alias caller storage.
    const bytes = scratch.lease.values;
    const lease = memory.span(bytes) catch return error.InvalidProvider;
    memory.exclude(&writers, lease) catch return error.InvalidProvider;
    memory.exclude(&readers, lease) catch return error.InvalidProvider;
    const packed_rows = try sparse.pack(layout, csr, @alignCast(bytes[@sizeOf(State)..size]));
    const state: *State = @ptrCast(scratch.values.ptr);
    state.* = .{ .owner = context, .scratch = scratch, .rows = packed_rows };
    return @ptrCast(state);
}

/// The caller guarantees a live handle and serializes release with all uses.
/// The owning context is protected even when passed via a larger C envelope.
fn resolve(context: *execution.Context, handle: *const Handle, writers: []const memory.Bounds) Error!*const State {
    try memory.exclude(writers, try memory.range(State, handle, 1));
    const state: *const State = @ptrCast(@alignCast(handle));
    if (state.owner != context) return error.InvalidArgument;
    try memory.exclude(writers, try memory.span(state.scratch.lease.values));
    return state;
}

pub const View = struct { snapshot: *const sparse.Snapshot, backing: []const u8 };

pub fn borrow(context: *execution.Context, handle: *const Handle, writers: []const memory.Bounds) Error!View {
    const state = try resolve(context, handle, writers);
    return .{ .snapshot = &state.rows, .backing = state.scratch.lease.values };
}

pub fn release(context: *execution.Context, handle: *Handle, report: *execution.CallReport, extra: Controls) Error!void {
    const writers = try extra.writers(context, report);
    const state = try resolve(context, handle, &writers);
    // Closing rejects new operations. The existing pin still protects the
    // provider. Move the release obligation off the lease before freeing it.
    var scratch = state.scratch;
    report.* = .{};
    scratch.release(report);
}
