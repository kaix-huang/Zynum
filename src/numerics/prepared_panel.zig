// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! A provider-backed gather or scatter snapshot stays pinned independently of each application.
const std = @import("std");
const execution = @import("zynum-execution");
const memory = @import("panel_memory.zig");
const sparse = @import("../sparse/prepared_rows.zig");
const rows = @import("../sparse/indexed_rows.zig");
const packed_gather = @import("../sparse/prepared_gather.zig");

pub const Kind = enum { scatter, gather };
const Payload = union(Kind) {
    scatter: sparse.Snapshot,
    gather: packed_gather.Snapshot,
};

pub const Handle = opaque {};
const Error = memory.Error || execution.ExecutionError || rows.Error;
const alignment = @max(8, @alignOf(execution.OperationScratch(u8)));
const Word = struct { byte: u8 align(alignment) };
const State = struct {
    owner: *execution.Context,
    scratch: execution.OperationScratch(Word),
    rows: Payload,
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
    return prepareImpl(.scatter, context, input_rows, csr, report, extra);
}

pub fn prepareGather(context: *execution.Context, input_rows: usize, list: []const rows.Row, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.gather, context, input_rows, list, report, extra);
}

fn checkSource(comptime kind: Kind, descriptor: anytype, writers: []const memory.Bounds) Error!void {
    try memory.exclude(writers, try memory.span(std.mem.asBytes(descriptor)));
    const source = descriptor.*;
    switch (kind) {
        .scatter => {
            try memory.exclude(writers, try memory.span(source.offsets));
            try memory.exclude(writers, try memory.span(source.entries));
        },
        .gather => {
            try memory.exclude(writers, try memory.span(source));
            for (source) |row| {
                const n = std.math.cast(usize, row.count) orelse return error.ExtentOverflow;
                try memory.exclude(writers, try memory.range(i64, row.indices, n));
                try memory.exclude(writers, try memory.range(f64, row.weights, n));
            }
        },
    }
}

fn prepareImpl(comptime kind: Kind, context: *execution.Context, input_rows: usize, source: anytype, report: *execution.CallReport, extra: Controls) Error!*Handle {
    const writers = try extra.writers(context, report);
    try checkSource(kind, &source, &writers);
    const max_rows = std.math.maxInt(isize) / @sizeOf(f64);
    const output_rows = switch (kind) {
        .scatter => (if (source.offsets.len == 0) return error.InvalidArgument else source.offsets.len - 1),
        .gather => source.len,
    };
    if (input_rows > max_rows or output_rows > max_rows) return error.ExtentOverflow;
    const layout = switch (kind) {
        .scatter => try sparse.measure(source, input_rows, output_rows),
        .gather => try packed_gather.measure(source, input_rows),
    };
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
    checkSource(kind, &source, &.{lease}) catch return error.InvalidProvider;
    const payload: []align(8) u8 = @alignCast(bytes[@sizeOf(State)..size]);
    const packed_rows: Payload = switch (kind) {
        .scatter => .{ .scatter = try sparse.pack(layout, source, payload) },
        .gather => .{ .gather = try packed_gather.pack(layout, source, payload) },
    };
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

fn View(comptime kind: Kind) type {
    return struct {
        snapshot: *const @FieldType(Payload, @tagName(kind)),
        backing: []const u8,
    };
}

pub fn borrow(comptime kind: Kind, context: *execution.Context, handle: *const Handle, writers: []const memory.Bounds) Error!View(kind) {
    const state = try resolve(context, handle, writers);
    if (state.rows != kind) return error.InvalidArgument;
    return .{ .snapshot = &@field(state.rows, @tagName(kind)), .backing = state.scratch.lease.values };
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
