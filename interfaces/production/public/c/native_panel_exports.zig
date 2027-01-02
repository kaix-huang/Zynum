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
    step: []const u8 = &.{},
    terms: []const u8 = &.{},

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
            .step = self.step,
            .terms = self.terms,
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

export fn zynum_native_periodic_stencil_accumulate_prepared_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, handle: ?*const Prepared, coefficients: ?*align(1) const f64, coefficient_elements: u64, raw_step: ?*align(1) const c.zynum_native_panel_step_f64_v1, report: ?*align(1) Report) i32 {
    var call = Call.init(storage, panel, report) catch |err| return status(err);
    const action = call.stencil(stencil) catch |err| return status(err);
    const rows: *const panels.PreparedRows = @ptrCast(handle orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT);
    const weights = call.read(f64, coefficients, coefficient_elements) catch |err| return status(err);
    const step = if (raw_step) |p| readStep(&call, p) catch |err| return status(err) else null;
    return call.submit(native.panel_adapter.applyStencilPrepared, native.panel_adapter.StencilRows{
        .step = step,
        .spec = action.stencil,
        .handle = rows,
        .coefficients = weights,
    });
}

export fn zynum_native_periodic_stencil_accumulate_products_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, handle: ?*const Prepared, coefficients: ?*align(1) const f64, coefficient_elements: u64, raw_step: ?*align(1) const c.zynum_native_panel_step_f64_v1, seed: ?*align(1) const f64, seed_elements: u64, weight: f64, sums: ?*align(1) f64, sum_elements: u64, report: ?*align(1) Report) i32 {
    return submitProducts(false, storage, panel, stencil, handle, coefficients, coefficient_elements, raw_step, seed, seed_elements, weight, sums, sum_elements, report);
}

export fn zynum_native_periodic_stencil_accumulate_line_products_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, handle: ?*const Prepared, coefficients: ?*align(1) const f64, coefficient_elements: u64, raw_step: ?*align(1) const c.zynum_native_panel_step_f64_v1, seed: ?*align(1) const f64, seed_elements: u64, weight: f64, sums: ?*align(1) f64, sum_elements: u64, report: ?*align(1) Report) i32 {
    return submitProducts(true, storage, panel, stencil, handle, coefficients, coefficient_elements, raw_step, seed, seed_elements, weight, sums, sum_elements, report);
}

fn submitProducts(by_line: bool, storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, handle: ?*const Prepared, coefficients: ?*align(1) const f64, coefficient_elements: u64, raw_step: ?*align(1) const c.zynum_native_panel_step_f64_v1, seed: ?*align(1) const f64, seed_elements: u64, weight: f64, sums: ?*align(1) f64, sum_elements: u64, report: ?*align(1) Report) i32 {
    var call = Call.init(storage, panel, report) catch |err| return status(err);
    const action = call.stencil(stencil) catch |err| return status(err);
    const rows: *const panels.PreparedRows = @ptrCast(handle orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT);
    const weights = call.read(f64, coefficients, coefficient_elements) catch |err| return status(err);
    const step = if (raw_step) |p| readStep(&call, p) catch |err| return status(err) else null;
    const initial = call.read(f64, seed, seed_elements) catch |err| return status(err);
    const dest = call.read(f64, sums, sum_elements) catch |err| return status(err);
    return call.submit(native.panel_adapter.applyStencilProjected, native.panel_adapter.StencilRows{
        .step = step,
        .products = .{ .seed = initial, .weight = weight, .result = @constCast(dest), .by_line = by_line },
        .spec = action.stencil,
        .handle = rows,
        .coefficients = weights,
    });
}

export fn zynum_native_periodic_stencil_accumulate_series_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, handle: ?*const Prepared, coefficients: ?*align(1) const f64, coefficient_elements: u64, raw_step: ?*align(1) const c.zynum_native_panel_step_f64_v1, raw_terms: ?*align(1) const c.zynum_native_series_term_f64_v1, term_count: u64, report: ?*align(1) Report) i32 {
    return submitSeries(c.zynum_native_series_term_f64_v1, storage, panel, stencil, handle, coefficients, coefficient_elements, raw_step, raw_terms, term_count, report);
}

export fn zynum_native_periodic_stencil_accumulate_window_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, handle: ?*const Prepared, coefficients: ?*align(1) const f64, coefficient_elements: u64, raw_step: ?*align(1) const c.zynum_native_panel_step_f64_v1, raw_terms: ?*align(1) const c.zynum_native_window_term_f64_v1, term_count: u64, report: ?*align(1) Report) i32 {
    return submitSeries(c.zynum_native_window_term_f64_v1, storage, panel, stencil, handle, coefficients, coefficient_elements, raw_step, raw_terms, term_count, report);
}

fn submitSeries(comptime Raw: type, storage: ?*anyopaque, panel: ?*align(1) const Descriptor, stencil: ?*align(1) const Stencil, handle: ?*const Prepared, coefficients: ?*align(1) const f64, coefficient_elements: u64, raw_step: ?*align(1) const c.zynum_native_panel_step_f64_v1, raw_terms: ?*align(1) const Raw, term_count: u64, report: ?*align(1) Report) i32 {
    const adapter = native.panel_adapter;
    if (term_count == 0 or term_count > adapter.max_series_terms) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    var call = Call.init(storage, panel, report) catch |err| return status(err);
    if (call.panel.width % 2 != 0) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    const action = call.stencil(stencil) catch |err| return status(err);
    const rows: *const panels.PreparedRows = @ptrCast(handle orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT);
    const weights = call.read(f64, coefficients, coefficient_elements) catch |err| return status(err);
    const step = readStep(&call, raw_step orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT) catch |err| return status(err);
    if (step.series.len != 0 or step.weight != null) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    const list = call.read(Raw, raw_terms, term_count) catch |err| return status(err);
    call.terms = std.mem.sliceAsBytes(list);
    const window = Raw == c.zynum_native_window_term_f64_v1;
    const Term = if (window) adapter.WindowTerm else adapter.SeriesTerm;
    var terms: [adapter.max_series_terms]Term = undefined;
    for (list, 0..) |item, i| {
        const output = @constCast(call.read(f64, item.output, item.elements) catch |err| return status(err));
        if (window) {
            if (item.active > 7 or item.imaginary > 7) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
            terms[i] = .{ .output = output, .weights = item.weights, .active = @intCast(item.active), .imaginary = @intCast(item.imaginary) };
        } else {
            if (item.imaginary > 1 or item.reserved != 0 or !std.math.isFinite(item.weight)) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
            terms[i] = .{ .output = output, .weight = item.weight, .imaginary = item.imaginary == 1 };
        }
    }
    return call.submit(adapter.applyStencilPrepared, adapter.StencilRows{
        .step = step,
        .terms = if (window) &.{} else terms[0..list.len],
        .window = if (window) terms[0..list.len] else &.{},
        .spec = action.stencil,
        .handle = rows,
        .coefficients = weights,
    });
}

fn readStep(call: *Call, raw: *align(1) const c.zynum_native_panel_step_f64_v1) Error!panels.Step {
    const T = c.zynum_native_panel_step_f64_v1;
    const header = try call.read(T, raw, 1);
    const step = header[0];
    if (step.abi_version != c.ZYNUM_NATIVE_ABI_VERSION or step.struct_size != @sizeOf(T) or
        step.accumulate > 1 or step.reserved != 0 or
        ((step.series_elements == 0) != (step.series == null)) or
        (step.accumulate == 0 and (@as(u64, @bitCast(step.weight)) << 1) != 0)) return error.InvalidArgument;
    call.step = std.mem.sliceAsBytes(header);
    return .{
        .previous = try call.read(f64, step.previous, step.previous_elements),
        .series = @constCast(try call.read(f64, step.series, step.series_elements)),
        .weight = if (step.accumulate == 1) step.weight else null,
    };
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
    return prepareRows(false, storage, input_rows, offsets, count, entries, terms, out, report);
}

export fn zynum_native_prepare_borrowed_rows_f64_v1(storage: ?*anyopaque, input_rows: u64, offsets: ?*align(1) const u64, count: u64, entries: ?*align(1) const c.zynum_native_row_term_f64_v1, terms: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    return prepareRows(true, storage, input_rows, offsets, count, entries, terms, out, report);
}

export fn zynum_native_prepare_borrowed_csr_u32_f64_v1(storage: ?*anyopaque, input_rows: u64, offsets: ?*align(1) const u64, count: u64, columns: ?*align(1) const u32, weights: ?*align(1) const f64, terms: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    return prepareBorrowedCsr(u32, false, storage, input_rows, offsets, null, count, columns, terms, weights, terms, out, report);
}

export fn zynum_native_prepare_borrowed_csr_run8_u32_f64_v1(storage: ?*anyopaque, input_rows: u64, offsets: ?*align(1) const u64, index_offsets: ?*align(1) const u64, count: u64, columns: ?*align(1) const u32, index_count: u64, weights: ?*align(1) const f64, terms: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    return prepareBorrowedCsr(u32, true, storage, input_rows, offsets, index_offsets, count, columns, index_count, weights, terms, out, report);
}

export fn zynum_native_prepare_borrowed_csr_row16_f64_v1(storage: ?*anyopaque, input_rows: u64, offsets: ?*align(1) const u64, count: u64, columns: ?*align(1) const u16, weights: ?*align(1) const f64, terms: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    return prepareBorrowedCsr(u16, false, storage, input_rows, offsets, null, count, columns, terms, weights, terms, out, report);
}

export fn zynum_native_prepare_borrowed_tiled_scatter_f64_v1(
    storage: ?*anyopaque,
    input_rows: u64,
    output_rows: u64,
    tile_rows: u64,
    boundaries: ?*align(1) const u64,
    boundary_words: u64,
    groups: ?*align(1) const u32,
    group_words: u64,
    row_offsets: ?*align(1) const u16,
    point_count: u64,
    group_weight_offsets: ?*align(1) const u64,
    group_weight_offset_count: u64,
    weights: ?*align(1) const f64,
    terms: u64,
    out: ?*align(1) Slot,
    report: ?*align(1) Report,
) i32 {
    const adapter = native.panel_adapter;
    comptime {
        if (@sizeOf(adapter.TileBoundary) != 3 * @sizeOf(u64) or
            @sizeOf(adapter.TileGroup) != 3 * @sizeOf(u32))
            @compileError("Native scatter triples must be dense");
    }
    const call = PlanCall.init(storage, out, report) catch |err| return status(err);
    if (boundary_words % 3 != 0 or group_words % 3 != 0) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    const inputs = size(input_rows) catch |err| return status(err);
    const outputs = size(output_rows) catch |err| return status(err);
    const height = size(tile_rows) catch |err| return status(err);
    const bounds = Address.init(u64, boundaries, boundary_words) catch |err| return status(err);
    const runs = Address.init(u32, groups, group_words) catch |err| return status(err);
    const points = Address.init(u16, row_offsets, point_count) catch |err| return status(err);
    const offsets = Address.init(u64, group_weight_offsets, group_weight_offset_count) catch |err| return status(err);
    const values = Address.init(f64, weights, terms) catch |err| return status(err);
    const slot = Address.init(Slot, call.slot, 1) catch unreachable;
    for ([_]Address{ bounds, runs, points, offsets, values }) |source|
        slot.separate(source) catch |err| return status(err);
    if (call.slot.* != null) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    var result: native.CallReport = .{};
    const handle = adapter.prepareBorrowedTiled(call.context.core(), inputs, outputs, .{
        .tile_rows = height,
        .boundaries = bounds.view(adapter.TileBoundary),
        .groups = runs.view(adapter.TileGroup),
        .row_offsets = points.view(u16),
        .group_weight_offsets = offsets.view(u64),
        .weights = values.view(f64),
    }, &result, .{
        .owner = std.mem.asBytes(call.context),
        .result = std.mem.asBytes(call.report),
        .slot = std.mem.asBytes(call.slot),
    }) catch |err| return finish(call.context, call.report, result, err);
    call.slot.* = @ptrCast(handle);
    return finish(call.context, call.report, result, null);
}

fn prepareBorrowedCsr(comptime Column: type, comptime runs: bool, storage: ?*anyopaque, input_rows: u64, offsets: ?*align(1) const u64, index_offsets: ?*align(1) const u64, count: u64, columns: ?*align(1) const Column, index_count: u64, weights: ?*align(1) const f64, terms: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    const call = PlanCall.init(storage, out, report) catch |err| return status(err);
    const input_count = size(input_rows) catch |err| return status(err);
    const offsets_view = Address.init(u64, offsets, count) catch |err| return status(err);
    const index_offsets_view = Address.init(u64, index_offsets, if (runs) count else 0) catch |err| return status(err);
    const columns_view = Address.init(Column, columns, index_count) catch |err| return status(err);
    const weights_view = Address.init(f64, weights, terms) catch |err| return status(err);
    // Never read or write the handle slot through the caller's CSR. Check all
    // remaining writable ranges again before validation and provider admission.
    const slot = Address.init(Slot, call.slot, 1) catch unreachable;
    for ([_]Address{ offsets_view, index_offsets_view, columns_view, weights_view }) |source|
        slot.separate(source) catch |err| return status(err);
    if (call.slot.* != null) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    var result: native.CallReport = .{};
    const prepare = if (runs) native.panel_adapter.prepareBorrowedRunRows else if (Column == u16) native.panel_adapter.prepareBorrowedRow16Rows else native.panel_adapter.prepareBorrowedCompactRows;
    const handle = prepare(call.context.core(), input_count, if (runs) .{
        .offsets = offsets_view.view(u64),
        .index_offsets = index_offsets_view.view(u64),
        .indices = columns_view.view(Column),
        .weights = weights_view.view(f64),
    } else .{
        .offsets = offsets_view.view(u64),
        .indices = columns_view.view(Column),
        .weights = weights_view.view(f64),
    }, &result, .{
        .owner = std.mem.asBytes(call.context),
        .result = std.mem.asBytes(call.report),
        .slot = std.mem.asBytes(call.slot),
    }) catch |err| return finish(call.context, call.report, result, err);
    call.slot.* = @ptrCast(handle);
    return finish(call.context, call.report, result, null);
}

fn prepareRows(comptime borrowed: bool, storage: ?*anyopaque, input_rows: u64, offsets: ?*align(1) const u64, count: u64, entries: ?*align(1) const c.zynum_native_row_term_f64_v1, terms: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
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
    const prepare = if (borrowed) native.panel_adapter.prepareBorrowedRows else native.panel_adapter.prepareRows;
    const handle = prepare(call.context.core(), size(input_rows) catch |err| return status(err), .{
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

export fn zynum_native_prepare_gather_f64_v1(storage: ?*anyopaque, input_rows: u64, raw: ?*align(1) const c.zynum_native_indexed_row_f64_v1, count: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    return prepareGather(false, storage, input_rows, raw, count, out, report);
}

export fn zynum_native_prepare_borrowed_gather_f64_v1(storage: ?*anyopaque, input_rows: u64, raw: ?*align(1) const c.zynum_native_indexed_row_f64_v1, count: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    return prepareGather(true, storage, input_rows, raw, count, out, report);
}

fn prepareGather(comptime borrowed: bool, storage: ?*anyopaque, input_rows: u64, raw: ?*align(1) const c.zynum_native_indexed_row_f64_v1, count: u64, out: ?*align(1) Slot, report: ?*align(1) Report) i32 {
    const call = PlanCall.init(storage, out, report) catch |err| return status(err);
    const table = Address.init(panels.IndexedRow, raw, count) catch |err| return status(err);
    const slot = Address.init(Slot, call.slot, 1) catch unreachable;
    const ctx = Address.init(Context, call.context, 1) catch unreachable;
    const result_span = Address.init(Report, call.report, 1) catch unreachable;
    // Do not interpret overlapping report or context bytes as row pointers.
    for ([_]Address{ slot, ctx, result_span }) |writer|
        writer.separate(table) catch |err| return status(err);
    const list = table.view(panels.IndexedRow);
    for (list) |row| {
        slot.separate(Address.init(i64, row.indices, row.count) catch |err| return status(err)) catch |err| return status(err);
        slot.separate(Address.init(f64, row.weights, row.count) catch |err| return status(err)) catch |err| return status(err);
    }
    if (call.slot.* != null) return c.ZYNUM_NATIVE_INVALID_ARGUMENT;
    var result: native.CallReport = .{};
    const prepare = if (borrowed) native.panel_adapter.prepareBorrowedGather else native.panel_adapter.prepareGather;
    const handle = prepare(call.context.core(), size(input_rows) catch |err| return status(err), list, &result, .{
        .owner = std.mem.asBytes(call.context),
        .result = std.mem.asBytes(call.report),
        .slot = std.mem.asBytes(call.slot),
    }) catch |err| return finish(call.context, call.report, result, err);
    call.slot.* = @ptrCast(handle);
    return finish(call.context, call.report, result, null);
}

export fn zynum_native_gather_prepared_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, handle: ?*const Prepared, report: ?*align(1) Report) i32 {
    const call = Call.init(storage, panel, report) catch |err| return status(err);
    const rows: *const panels.PreparedRows = @ptrCast(handle orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT);
    return call.submit(native.panel_adapter.applyGatherPrepared, rows);
}

export fn zynum_native_gather_scaled_prepared_f64_v1(storage: ?*anyopaque, panel: ?*align(1) const Descriptor, handle: ?*const Prepared, scale: ?*align(1) const f64, scale_count: u64, report: ?*align(1) Report) i32 {
    const call = Call.init(storage, panel, report) catch |err| return status(err);
    const rows: *const panels.PreparedRows = @ptrCast(handle orelse return c.ZYNUM_NATIVE_INVALID_ARGUMENT);
    const action: native.panel_adapter.GatherRows = .{
        .handle = rows,
        .scale = call.read(f64, scale, scale_count) catch |err| return status(err),
    };
    return call.submit(native.panel_adapter.applyGatherRows, action);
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
