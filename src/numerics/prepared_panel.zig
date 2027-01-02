// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! A provider-backed prepared row plan stays pinned independently of each application.
const std = @import("std");
const execution = @import("zynum-execution");
const memory = @import("panel_memory.zig");
const sparse = @import("../sparse/prepared_rows.zig");
const rows = @import("../sparse/indexed_rows.zig");
const tiled = @import("../sparse/tiled_scatter.zig");
// Unlike CSR offsets, tile boundaries do not encode the length of the final tile.
const TiledSource = struct { output_rows: usize, data: tiled.Compressed };
const row16 = @import("../sparse/row16.zig");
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
    return prepareImpl(.scatter, false, context, input_rows, csr, report, extra);
}

pub fn prepareBorrowed(context: *execution.Context, input_rows: usize, csr: rows.Compressed, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.scatter, true, context, input_rows, csr, report, extra);
}

pub fn prepareBorrowedCompact(context: *execution.Context, input_rows: usize, csr: rows.CompactCompressed, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.scatter, true, context, input_rows, csr, report, extra);
}

pub fn prepareBorrowedRun(context: *execution.Context, input_rows: usize, csr: rows.RunCompressed, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.scatter, true, context, input_rows, csr, report, extra);
}

pub fn prepareBorrowedRow16(context: *execution.Context, input_rows: usize, csr: row16.Compressed, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.scatter, true, context, input_rows, csr, report, extra);
}

pub fn prepareBorrowedTiled(context: *execution.Context, input_rows: usize, output_rows: usize, data: tiled.Compressed, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.scatter, true, context, input_rows, TiledSource{ .data = data, .output_rows = output_rows }, report, extra);
}

pub fn prepareGather(context: *execution.Context, input_rows: usize, list: []const rows.Row, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.gather, false, context, input_rows, list, report, extra);
}

pub fn prepareBorrowedGather(context: *execution.Context, input_rows: usize, list: []const rows.Row, report: *execution.CallReport, extra: Controls) Error!*Handle {
    return prepareImpl(.gather, true, context, input_rows, list, report, extra);
}

fn checkSource(comptime kind: Kind, descriptor: anytype, writers: []const memory.Bounds) Error!void {
    try memory.exclude(writers, try memory.span(std.mem.asBytes(descriptor)));
    const source = descriptor.*;
    switch (kind) {
        .scatter => {
            if (@TypeOf(source) == TiledSource) {
                try memory.exclude(writers, try memory.span(source.data.boundaries));
                try memory.exclude(writers, try memory.span(source.data.groups));
                try memory.exclude(writers, try memory.span(source.data.row_offsets));
                try memory.exclude(writers, try memory.span(source.data.group_weight_offsets));
                try memory.exclude(writers, try memory.span(source.data.weights));
                return;
            }
            try memory.exclude(writers, try memory.span(source.offsets));
            if (@TypeOf(source) == rows.CompactCompressed or @TypeOf(source) == rows.RunCompressed or @TypeOf(source) == row16.Compressed) {
                if (@TypeOf(source) == rows.RunCompressed)
                    try memory.exclude(writers, try memory.span(source.index_offsets));
                try memory.exclude(writers, try memory.span(source.indices));
                try memory.exclude(writers, try memory.span(source.weights));
            } else {
                try memory.exclude(writers, try memory.span(source.entries));
            }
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

fn prepareImpl(comptime kind: Kind, comptime borrowed: bool, context: *execution.Context, input_rows: usize, source: anytype, report: *execution.CallReport, extra: Controls) Error!*Handle {
    const writers = try extra.writers(context, report);
    try checkSource(kind, &source, &writers);
    const max_rows = std.math.maxInt(isize) / @sizeOf(f64);
    const output_rows = switch (kind) {
        .scatter => if (@TypeOf(source) == TiledSource)
            source.output_rows
        else if (source.offsets.len == 0)
            return error.InvalidArgument
        else
            source.offsets.len - 1,
        .gather => source.len,
    };
    if (input_rows > max_rows or output_rows > max_rows) return error.ExtentOverflow;
    const layout = if (borrowed) switch (kind) {
        .scatter => blk: {
            if (@TypeOf(source) == rows.CompactCompressed)
                try rows.validateCompact(source, input_rows, output_rows)
            else if (@TypeOf(source) == rows.RunCompressed)
                try rows.validateRun(source, input_rows, output_rows)
            else if (@TypeOf(source) == row16.Compressed)
                try row16.validate(source, input_rows, output_rows)
            else if (@TypeOf(source) == TiledSource)
                try tiled.validate(source.data, input_rows, output_rows)
            else
                try rows.validateCompressed(source, input_rows, output_rows);
            break :blk @as(usize, 0);
        },
        .gather => try packed_gather.measureBorrowed(source, input_rows),
    } else switch (kind) {
        .scatter => try sparse.measure(source, input_rows, output_rows),
        .gather => try packed_gather.measure(source, input_rows),
    };
    const base_size = std.math.add(usize, @sizeOf(State), if (borrowed) layout else layout.bytes) catch return error.ExtentOverflow;
    if (base_size > std.math.maxInt(isize) - (alignment - 1)) return error.ExtentOverflow;
    report.* = .{};
    var operation = try memory.admit(context);
    defer operation.end();
    const resources = execution.admittedResources(&operation);
    const parts = if (borrowed and kind == .gather) resources.taskCount(output_rows, 1) else 0;
    const ends_bytes = std.math.mul(usize, parts, @sizeOf(usize)) catch return error.ExtentOverflow;
    const size = std.math.add(usize, base_size, ends_bytes) catch return error.ExtentOverflow;
    if (size > std.math.maxInt(isize) - (alignment - 1)) return error.ExtentOverflow;
    var scratch = try resources.acquireScratch(Word, 1 + (size - 1) / alignment, report);
    errdefer scratch.release(report);

    // Include header, payload and trailing padding. Do not initialize any of
    // them until a misbehaving provider can no longer alias caller storage.
    const bytes = scratch.lease.values;
    const lease = memory.span(bytes) catch return error.InvalidProvider;
    memory.exclude(&writers, lease) catch return error.InvalidProvider;
    checkSource(kind, &source, &.{lease}) catch return error.InvalidProvider;
    const payload: []align(8) u8 = @alignCast(bytes[@sizeOf(State)..size]);
    const packed_rows: Payload = switch (kind) {
        .scatter => .{ .scatter = if (borrowed) blk: {
            var snapshot = if (@TypeOf(source) == rows.CompactCompressed)
                sparse.Snapshot.fromValidatedBorrowedCompact(source, input_rows, output_rows)
            else if (@TypeOf(source) == rows.RunCompressed)
                sparse.Snapshot.fromValidatedBorrowedRun(source, input_rows, output_rows)
            else if (@TypeOf(source) == row16.Compressed)
                sparse.Snapshot.fromValidatedBorrowedRow16(source, input_rows, output_rows)
            else if (@TypeOf(source) == TiledSource)
                sparse.Snapshot.fromValidatedBorrowedTiled(source.data, input_rows, output_rows)
            else
                sparse.Snapshot.fromValidatedBorrowed(source, input_rows, output_rows);
            var ends: [execution.max_tasks]usize = undefined;
            const scatter_parts = resources.taskCount(output_rows, 1);
            snapshot.balance_scatter = if (@TypeOf(source) == row16.Compressed)
                rows.balanceScatterMasked(row16.offset_mask, source.offsets, ends[0..scatter_parts])
            else if (@TypeOf(source) == TiledSource)
                tiled.balance(source.data, output_rows, ends[0..scatter_parts])
            else
                rows.balanceScatter(source.offsets, ends[0..scatter_parts]);
            break :blk snapshot;
        } else try sparse.pack(layout, source, payload) },
        .gather => .{ .gather = if (borrowed) packed_gather.fromValidatedBorrowed(input_rows, source, payload, parts) else try packed_gather.pack(layout, source, payload) },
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
    if (state.rows == .scatter) {
        if (state.rows.scatter.borrowed) |borrowed| switch (borrowed) {
            .classic => |csr| {
                try memory.exclude(writers, try memory.span(csr.offsets));
                try memory.exclude(writers, try memory.span(csr.entries));
            },
            .compact => |csr| {
                try memory.exclude(writers, try memory.span(csr.offsets));
                try memory.exclude(writers, try memory.span(csr.indices));
                try memory.exclude(writers, try memory.span(csr.weights));
            },
            .run => |csr| {
                try memory.exclude(writers, try memory.span(csr.offsets));
                try memory.exclude(writers, try memory.span(csr.index_offsets));
                try memory.exclude(writers, try memory.span(csr.indices));
                try memory.exclude(writers, try memory.span(csr.weights));
            },
            .row16 => |csr| {
                try memory.exclude(writers, try memory.span(csr.offsets));
                try memory.exclude(writers, try memory.span(csr.indices));
                try memory.exclude(writers, try memory.span(csr.weights));
            },
            .tiled => |csr| {
                try memory.exclude(writers, try memory.span(csr.boundaries));
                try memory.exclude(writers, try memory.span(csr.groups));
                try memory.exclude(writers, try memory.span(csr.row_offsets));
                try memory.exclude(writers, try memory.span(csr.group_weight_offsets));
                try memory.exclude(writers, try memory.span(csr.weights));
            },
        };
    } else try state.rows.gather.excludeBorrowed(writers);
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
