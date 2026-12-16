// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Translate fixed-width borrowed panel views. No context access, report
//! writes or output publication until all control ranges are separated.
const std = @import("std");
const native = @import("zynum-native");
const panels = native.real_panels;
const c = @import("heteris-provider-c");
const contract = @import("native_contract.zig");
const Context = native.IntegratedContext;
const Descriptor = c.zynum_native_panel_f64_v1;
const Stencil = c.zynum_native_stencil_f64_v1;
const Report = c.zynum_native_report_v1;

comptime {
    // These two arrays are borrowed without materializing a second index.
    for (.{ .{ panels.IndexedRow, c.zynum_native_indexed_row_f64_v1 }, .{ panels.Entry, c.zynum_native_row_term_f64_v1 } }) |pair| {
        const A, const B = pair;
        if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B))
            @compileError("panel record ABI mismatch");
        for (@typeInfo(A).@"struct".field_names) |name| {
            if (@offsetOf(A, name) != @offsetOf(B, name) or
                @sizeOf(@FieldType(A, name)) != @sizeOf(@FieldType(B, name)))
                @compileError("panel field ABI mismatch");
        }
    }
}

const Error = error{ InvalidArgument, ExtentOverflow };
fn size(x: u64) Error!usize {
    return std.math.cast(usize, x) orelse error.ExtentOverflow;
}
fn status(err: Error) i32 {
    return if (err == error.ExtentOverflow) c.ZYNUM_NATIVE_OVERFLOW else c.ZYNUM_NATIVE_INVALID_ARGUMENT;
}

const Address = struct {
    base: usize,
    bytes: usize,

    fn init(comptime T: type, ptr: anytype, n: u64) Error!Address {
        if (n == 0) return .{ .base = 0, .bytes = 0 };
        const base = @intFromPtr(ptr);
        const bytes = std.math.mul(usize, try size(n), @sizeOf(T)) catch return error.ExtentOverflow;
        if (bytes > std.math.maxInt(isize)) return error.ExtentOverflow;
        if (!contract.validAddress(base, bytes, @alignOf(T))) return error.InvalidArgument;
        return .{ .base = base, .bytes = bytes };
    }

    fn separate(self: Address, other: Address) Error!void {
        if (contract.overlaps(self.base, self.bytes, other.base, other.bytes)) return error.InvalidArgument;
    }

    fn view(self: Address, comptime T: type) []const T {
        if (self.bytes == 0) return &.{};
        const data: [*]const T = @ptrFromInt(self.base);
        return data[0 .. self.bytes / @sizeOf(T)];
    }
};

const Call = struct {
    context: *Context,
    report: *Report,
    panel: panels.Panel,
    writers: [3]Address,
    descriptor: []const u8,
    geometry: []const u8 = &.{},

    fn init(storage: ?*anyopaque, descriptor: ?*align(1) const Descriptor, result: ?*align(1) Report) Error!Call {
        const ctx = contract.contextPointer(storage) orelse return error.InvalidArgument;
        const context = try Address.init(Context, storage, 1);
        const report = try Address.init(Report, result, 1);
        const desc = try Address.init(Descriptor, descriptor, 1);
        try context.separate(report);
        try context.separate(desc);
        try report.separate(desc);
        const d = desc.view(Descriptor)[0];
        if (d.abi_version != c.ZYNUM_NATIVE_ABI_VERSION or d.struct_size != @sizeOf(Descriptor) or d.reserved != 0 or d.width == 0)
            return error.InvalidArgument;
        const src = try Address.init(f64, d.input, d.input_elements);
        const dst = try Address.init(f64, d.output, d.output_elements);
        try context.separate(dst);
        try report.separate(dst);
        try desc.separate(dst);
        const writers = [_]Address{ context, report, dst };
        for (writers) |writer| try writer.separate(src);
        return .{
            .context = ctx,
            .report = @ptrFromInt(report.base),
            .writers = writers,
            .descriptor = desc.view(u8),
            .panel = .{
                .width = try size(d.width),
                .input = src.view(f64),
                .output = @constCast(dst.view(f64)),
                .arithmetic = switch (d.arithmetic) {
                    c.ZYNUM_NATIVE_PANEL_SEPARATE => .separate,
                    c.ZYNUM_NATIVE_PANEL_FUSED => .fused,
                    c.ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS => .fused_neighbors,
                    else => return error.InvalidArgument,
                },
            },
        };
    }

    fn read(self: *const Call, comptime T: type, ptr: anytype, count: u64) Error![]const T {
        const source = try Address.init(T, ptr, count);
        for (self.writers) |writer| try writer.separate(source);
        return source.view(T);
    }

    fn gather(self: *const Call, raw: ?*align(1) const c.zynum_native_indexed_row_f64_v1, count: u64) Error!panels.Action {
        const list = try self.read(panels.IndexedRow, raw, count);
        if (list.len != self.panel.output.len / self.panel.width) return error.InvalidArgument;
        for (list) |row| {
            _ = try self.read(i64, row.indices, row.count);
            _ = try self.read(f64, row.weights, row.count);
        }
        return .{ .gather = list };
    }

    fn stencil(self: *Call, raw: ?*align(1) const Stencil) Error!panels.Action {
        const s = (try self.read(Stencil, raw, 1))[0];
        self.geometry = std.mem.asBytes(raw orelse return error.InvalidArgument);
        if (s.abi_version != c.ZYNUM_NATIVE_ABI_VERSION or s.struct_size != @sizeOf(Stencil)) return error.InvalidArgument;
        var spec: panels.Stencil = .{
            .shape = undefined,
            .order = try size(s.order),
            .offsets = undefined,
            .diagonal = try self.read(f64, s.diagonal, s.diagonal_count),
            .coefficients = try self.read(f64, s.coefficients, s.coefficient_count),
            .correction = try self.read(f64, s.correction, s.correction_count),
            .divisor = s.divisor,
        };
        for (0..3) |axis| {
            spec.shape[axis] = try size(s.shape[axis]);
            spec.offsets[axis] = try self.read(i64, s.offsets[axis], s.offset_counts[axis]);
        }
        return .{ .stencil = spec };
    }

    fn run(self: *const Call, action: panels.Action) i32 {
        return self.submit(native.panel_adapter.applyBorrowed, action);
    }

    fn submit(self: *const Call, comptime operation: anytype, action: anytype) i32 {
        var result: native.CallReport = .{};
        operation(self.context.core(), self.panel, action, &result, .{
            .owner = std.mem.asBytes(self.context),
            .result = std.mem.asBytes(self.report),
            .panel = self.descriptor,
            .stencil = self.geometry,
        }) catch |err| return finish(self.context, self.report, result, err);
        return finish(self.context, self.report, result, null);
    }
};

export fn zynum_native_gather_rows_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, rows: ?*align(1) const c.zynum_native_indexed_row_f64_v1, count: u64, report: ?*align(1) Report) i32 {
    const call = Call.init(storage, panel, report) catch |err| return status(err);
    return call.run(call.gather(rows, count) catch |err| return status(err));
}

export fn zynum_native_accumulate_rows_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, offsets: ?*align(1) const u64, count: u64, entries: ?*align(1) const c.zynum_native_row_term_f64_v1, terms: u64, report: ?*align(1) Report) i32 {
    const call = Call.init(storage, panel, report) catch |err| return status(err);
    return call.run(.{ .accumulate = .{
        .offsets = call.read(u64, offsets, count) catch |err| return status(err),
        .entries = call.read(panels.Entry, entries, terms) catch |err| return status(err),
    } });
}

export fn zynum_native_periodic_stencil_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, report: ?*align(1) Report) i32 {
    var call = Call.init(storage, panel, report) catch |err| return status(err);
    const action = call.stencil(stencil) catch |err| return status(err);
    return call.run(action);
}

// Keep validation failures transactional across both the Zig and C APIs.
// Execution diagnostics are published only after all control spans pass.
fn finish(context: *Context, report: *Report, result: native.CallReport, failure: ?panels.Error) i32 {
    const code: i32 = if (failure) |err| switch (err) {
        error.InvalidArgument, error.Aliasing => return c.ZYNUM_NATIVE_INVALID_ARGUMENT,
        error.ExtentOverflow => return c.ZYNUM_NATIVE_OVERFLOW,
        else => |reason| contract.errorStatus(reason),
    } else c.ZYNUM_NATIVE_OK;
    const out = contract.reportPointer(report, context, @sizeOf(Context)) orelse unreachable;
    contract.reportResult(out, result);
    return code;
}

const Prepared = c.zynum_native_prepared_rows_f64_v1;
const Slot = ?*Prepared;

const PlanCall = struct {
    context: *Context,
    report: *Report,
    slot: *Slot,

    fn init(storage: ?*anyopaque, raw: ?*align(1) Slot, result: ?*align(1) Report) Error!PlanCall {
        const ctx = contract.contextPointer(storage) orelse return error.InvalidArgument;
        const context = try Address.init(Context, storage, 1);
        const report = try Address.init(Report, result, 1);
        const slot = try Address.init(Slot, raw, 1);
        try context.separate(report);
        try context.separate(slot);
        try report.separate(slot);
        return .{ .context = ctx, .report = @ptrFromInt(report.base), .slot = @ptrFromInt(slot.base) };
    }
};

export fn zynum_native_prepare_rows_f64_v1(storage: ?*anyopaque, input_rows: u64, offsets: ?*align(1) const u64, count: u64, entries: ?*align(1) const c.zynum_native_row_term_f64_v1, terms: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    const call = PlanCall.init(storage, out, report) catch |err| return status(err);
    const indices = Address.init(u64, offsets, count) catch |err| return status(err);
    const values = Address.init(panels.Entry, entries, terms) catch |err| return status(err);
    // Check the slot before reading its value. Replacing an outstanding
    // handle would strand its provider lease and pin the context.
    const slot = Address.init(Slot, call.slot, 1) catch unreachable;
    slot.separate(indices) catch |err| return status(err);
    slot.separate(values) catch |err| return status(err);
    if (call.slot.* != null) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    var result: native.CallReport = .{};
    const handle = native.panel_adapter.prepareRows(call.context.core(), size(input_rows) catch |err| return status(err), .{
        .offsets = indices.view(u64),
        .entries = values.view(panels.Entry),
    }, &result, .{
        .owner = std.mem.asBytes(call.context),
        .result = std.mem.asBytes(call.report),
        .slot = std.mem.asBytes(call.slot),
    }) catch |err| return finish(call.context, call.report, result, err);
    call.slot.* = @ptrCast(handle);
    return finish(call.context, call.report, result, null);
}

export fn zynum_native_accumulate_prepared_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, handle: ?*const Prepared, report: ?*align(1) Report) i32 {
    const call = Call.init(storage, panel, report) catch |err| return status(err);
    const rows: *const panels.PreparedRows = @ptrCast(handle orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT);
    return call.submit(native.panel_adapter.applyPrepared, rows);
}

export fn zynum_native_release_rows_f64_v1(storage: ?*anyopaque, handle: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    const call = PlanCall.init(storage, handle, report) catch |err| return status(err);
    const rows: *panels.PreparedRows = @ptrCast(call.slot.* orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT);
    var result: native.CallReport = .{};
    native.panel_adapter.releaseRows(call.context.core(), rows, &result, .{
        .owner = std.mem.asBytes(call.context),
        .result = std.mem.asBytes(call.report),
        .slot = std.mem.asBytes(call.slot),
    }) catch |err| return finish(call.context, call.report, result, err);
    call.slot.* = null;
    return finish(call.context, call.report, result, null);
}
