// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Explicit pure Zig fixture only; not a production provider or qualification.
const std = @import("std");
const E = @import("zynum-execution");
const core = @import("zynum-core");
const native = core.native;
const dense = core.internal.numerics.Dense;
const ports = E.resource_port;
const panel_marker = -0x1p20;
const Fixture = struct {
    allocator: std.mem.Allocator,
    live: usize = 0,
    allocations: usize = 0,
    runs: usize = 0,
    releases: usize = 0,
    budget: usize = std.math.maxInt(usize),
    last_bytes: usize = 0,
    last_tasks: usize = 0,
    reject: bool = false,
    reject_run: ?usize = null,
    callback_failure_run: ?usize = null,
    scratch_error: ?E.ExecutionError = null,
    scratch_backing: ?[]u8 = null,
    context: ?*E.Context = null,
    panel_partitions: ?[]const []const f64 = null,
    reverse_tasks: bool = false,
    const Lease = struct {
        owner: *Fixture,
        pointer: [*]u8,
        bytes: usize,
        alignment: std.mem.Alignment,
        owned: bool,
    };
    fn cast(raw: *anyopaque) *Fixture {
        return @ptrCast(@alignCast(raw));
    }
    fn acquire(raw: *anyopaque, bytes: usize, alignment: usize, report: *E.CallReport) E.ExecutionError!ports.ByteLease {
        const self = cast(raw);
        if (self.context.?.snapshot().resource_pins == 0) @panic("allocation before pin");
        self.allocations += 1;
        report.provider.stage = .scratch_allocate;
        if (self.scratch_error) |err| return err;
        self.last_bytes = bytes;
        if (bytes > self.budget) return error.ResourceBudgetExceeded;
        const a = std.mem.Alignment.fromByteUnits(alignment);
        const pointer = if (self.scratch_backing) |backing| available: {
            if (backing.len < @max(bytes, 1) or @intFromPtr(backing.ptr) % alignment != 0) return error.InvalidProvider;
            break :available backing.ptr;
        } else self.allocator.rawAlloc(@max(bytes, 1), a, @returnAddress()) orelse return error.OutOfMemory;
        self.live += 1;
        return .{ .values = pointer[0..bytes], .alignment = alignment, .ownership = ports.Ownership.init(Lease, .{ .owner = self, .pointer = pointer, .bytes = @max(bytes, 1), .alignment = a, .owned = self.scratch_backing == null }), .release_fn = free };
    }
    fn free(storage: *const ports.Ownership, _: *E.CallReport) void {
        const lease = storage.value(Lease);
        if (lease.owner.context.?.snapshot().resource_pins == 0) @panic("release after pin");
        if (lease.owned) lease.owner.allocator.rawFree(lease.pointer[0..lease.bytes], lease.alignment, @returnAddress());
        lease.owner.live -= 1;
    }
    fn run(raw: *anyopaque, batch: *const ports.TaskBatch, report: *E.CallReport) E.ExecutionError!void {
        const self = cast(raw);
        if (self.context.?.snapshot().active_operations != 1) @panic("expected one admission");
        self.runs += 1;
        self.last_tasks = batch.count;
        report.provider.stage = .submit;
        if (self.reject or self.reject_run == self.runs) {
            report.provider.returned_status = -27181; // Opaque to Core; no external status namespace.
            report.provider.state = .rejected;
            return error.ProviderRejected;
        }
        const partitions = self.panel_partitions;
        if (partitions) |parts| if (parts.len != batch.count) @panic("unexpected panel partition count");
        for (0..batch.count) |i| {
            const index = if (self.reverse_tasks) batch.count - 1 - i else i;
            batch.task_fn(batch.tasks, index);
            if (self.callback_failure_run == self.runs) {
                report.provider.state = .quiescent;
                report.provider.callbacks_started = i + 1;
                report.provider.callbacks_completed = i + 1;
                report.provider.callback_status = -27182;
                report.provider.returned_status = -27182;
                report.output = .partial_or_invalid;
                return error.ProviderCallbackFailed;
            }
            if (partitions) |parts| {
                for (parts[index]) |value| if (value == panel_marker) @panic("panel leaves a row unwritten");
                const pending = if (self.reverse_tasks) parts[0..index] else parts[index + 1 ..];
                for (pending) |part| for (part) |value| {
                    if (value != panel_marker) @panic("panel writes outside its task partition");
                };
            }
        }
        report.provider.state = .quiescent;
        report.provider.callbacks_started = batch.count;
        report.provider.callbacks_completed = batch.count;
        report.output = .complete;
    }
    fn release(raw: *anyopaque, _: *E.CallReport) bool {
        const self = cast(raw);
        const snapshot = self.context.?.snapshot();
        if (snapshot.active_operations != 0 or snapshot.resource_pins != 0 or snapshot.phase != .releasing or self.live != 0) @panic("invalid release ordering");
        self.releases += 1;
        return true;
    }
    const vtable: ports.VTable = .{ .acquire_bytes = acquire, .run_sync = run, .release_provider = release };
    fn port(self: *Fixture) ports.ResourcePort {
        return .{ .owner = self, .vtable = &vtable, .parallel_limit = 1 };
    }
};
test "header-free single Core uses explicit resource port and preserves rejection" {
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const b = [_]f64{ 7, 8, 9, 10, 11, 12 };
    var c = [_]f64{ 0, 0, 0, 0 };
    const args: native.MatrixProductF64 = .{
        .left_matrix = .{ .values = &a, .row_count = 2, .column_count = 3, .leading_dimension = 2 },
        .right_matrix = .{ .values = &b, .row_count = 3, .column_count = 2, .leading_dimension = 3 },
        .result_matrix = .{ .values = &c, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
    };
    try native.matrixMultiplyF64NN(&context, args, &report);
    try std.testing.expectEqualSlices(f64, &.{ 76, 100, 103, 136 }, &c);
    fixture.reject = true;
    try std.testing.expectError(error.ProviderRejected, native.matrixMultiplyF64NN(&context, args, &report));
    try std.testing.expectEqual(@as(i32, -27181), report.provider.returned_status);
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &.{ 76, 100, 103, 136 }, &c);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    try std.testing.expectEqual(@as(usize, 2), fixture.runs);

    // The ordered NT path runs on the same SDK-free port with one batch.
    // Exercise all lanes of a physical strided B and retain its padding.
    const bt = [_]f64{ 7, 10, -1, 8, 11, -1, 9, 12 };
    var ordered = args;
    ordered.right_matrix = .{
        .values = &bt,
        .row_count = 2,
        .column_count = 3,
        .leading_dimension = 3,
        .operation = .transposed,
    };
    @memset(&c, -1);
    try std.testing.expectError(error.ProviderRejected, native.matrixMultiplyF64NTOrdered(&context, ordered, &report));
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &.{ -1, -1, -1, -1 }, &c);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    fixture.reject = false;
    try native.matrixMultiplyF64NTOrdered(&context, ordered, &report);
    try std.testing.expectEqualSlices(f64, &.{ 76, 100, 103, 136 }, &c);
    try std.testing.expectEqual(@as(usize, 4), fixture.runs);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    _ = context.requestClose();
    try std.testing.expectEqual(E.CloseResult.closed, context.tryProgressClose(&report));
    try std.testing.expectEqual(@as(usize, 1), fixture.releases);

    try checkOrderedBudget();
    const cpu = @import("builtin").target.cpu;
    if (comptime cpu.arch == .x86_64 and cpu.has(.x86, .avx512f) and cpu.has(.x86, .fma))
        try checkPackedOrderedWork();
    for ([_]usize{ 3, 33, 69 }) |width| {
        // Keep even cuts on a tie. With three more rows at the tail,
        // shifting the boundaries reduces the maximum work.
        try checkIndexedPartitions(width, .{ 16, 32, 47 });
        try checkIndexedPartitions(width, .{ 16, 30, 50 });
    }
}

fn checkIndexedPartitions(width: usize, comptime gather_ends: [3]usize) !void {
    @setFloatMode(.strict);
    const panels = core.explicit.real_panels;
    const input_rows = 5;
    const max_width = 69;
    const row_count = gather_ends[2];
    const common_terms = 17;
    const empty_row = 30;
    const one_term_row = 31;
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var port = fixture.port();
    port.parallel_limit = 3;
    var context = E.Context.initResources(port);
    fixture.context = &context;
    var report: E.CallReport = .{};

    var input: [input_rows * max_width]f64 = undefined;
    for (0..input_rows) |row| for (0..width) |col| {
        input[row * width + col] = (@as(f64, @floatFromInt((11 * row + col) % 17)) - 8) / 8;
    };
    input[0] = 1;
    input[width] = 1 + 0x1p-27;
    input[1] = -0.0;
    input[input_rows * width - 1] = std.math.inf(f64);

    var shared = [_]i64{ 0, 1, 2, 0, 4, 3, 2, 1, 4, 0, 1, 2, 0, 3, 4, 1, 2, 3 };
    comptime std.debug.assert(shared.len == common_terms + 1);
    var distinct: [common_terms]i64 = undefined;
    for (&distinct, shared[0..common_terms]) |*index, first| index.* = @mod(first + 1, input_rows);
    var weights: [row_count][common_terms + 1]f64 = undefined;
    for (&weights, 0..) |*coefficients, row| {
        for (coefficients, 0..) |*weight, term|
            weight.* = (@as(f64, @floatFromInt((row * 5 + term * 7) % 19)) - 9) / 8;
        coefficients[0] = @as(f64, @floatFromInt(row + 1)) / 8;
    }
    @memset(&weights[0], 0);
    weights[0][0..2].* = .{ -1, 1 - 0x1p-27 };
    // Combining the two contributions to index 0 would keep the term
    // between them that rounds away in the prescribed order.
    @memset(&weights[1], 0);
    weights[1][0..4].* = .{ 0x1p54, 1, 0, -0x1p54 };
    weights[one_term_row][0] = 1;

    const Channel = struct { indices: []const i64, weights: []const f64 };
    var channels: [row_count]Channel = undefined;
    var rows: [row_count]panels.IndexedRow = undefined;
    for (&channels, &rows, 0..) |*channel, *row, i| {
        // The first 24 equal channels span a task boundary. The next six
        // share a different list, and most later channels use a shorter prefix.
        const indices: []const i64 = if (24 <= i and i < empty_row) &distinct else &shared;
        const count: usize = switch (i) {
            empty_row => 0,
            one_term_row => 1,
            row_count - 1 => common_terms + 1,
            else => if (i > one_term_row) 8 else common_terms,
        };
        channel.* = .{ .indices = indices[0..count], .weights = weights[i][0..count] };
        row.* = if (count == 0)
            .{ .indices = null, .weights = null, .count = 0 }
        else
            try panels.IndexedRow.init(channel.indices, channel.weights);
    }

    var storage: [row_count * max_width + 2]f64 = undefined;
    const output = storage[1..][0 .. row_count * width];
    var partitions: [3][]const f64 = undefined;
    // These expected ranges are independent of the scheduler implementation.
    var start: usize = 0;
    for (&partitions, gather_ends) |*part, end| {
        part.* = output[start * width .. end * width];
        start = end;
    }
    fixture.panel_partitions = &partitions;
    var single: Fixture = .{ .allocator = std.testing.allocator };
    var single_context = E.Context.initResources(single.port());
    single.context = &single_context;
    var reference: [row_count * max_width]f64 = undefined;
    for ([_]panels.Arithmetic{ .separate, .fused }) |arithmetic| {
        const panel: panels.Panel = .{
            .width = width,
            .input = input[0 .. input_rows * width],
            .output = output,
            .arithmetic = arithmetic,
        };
        var single_panel = panel;
        single_panel.output = reference[0..output.len];
        try panels.apply(&single_context, single_panel, .{ .gather = &rows }, &report);
        try std.testing.expectEqual(@as(u64, 1), report.provider.callbacks_completed);
        for ([_]bool{ false, true }) |reverse| {
            fixture.reverse_tasks = reverse;
            @memset(&storage, panel_marker);
            const allocations_before = fixture.allocations;
            const runs_before = fixture.runs;
            try panels.apply(&context, panel, .{ .gather = &rows }, &report);
            try std.testing.expectEqual(allocations_before + 1, fixture.allocations);
            try std.testing.expectEqual(runs_before + 1, fixture.runs);
            try std.testing.expectEqual(@as(u64, 3), report.provider.callbacks_completed);
            try std.testing.expectEqual(@as(usize, 0), fixture.live);
            try std.testing.expectEqual(panel_marker, storage[0]);
            try std.testing.expectEqual(panel_marker, storage[output.len + 1]);
            for (channels, 0..) |channel, row| for (0..width) |col| {
                var expected: f64 = 0;
                for (channel.indices[0..channel.weights.len], channel.weights) |index, weight| {
                    const term = input[@as(usize, @intCast(index)) * width + col];
                    expected = if (arithmetic == .fused) @mulAdd(f64, weight, term, expected) else expected + weight * term;
                }
                const actual = output[row * width + col];
                if (std.math.isNan(expected)) {
                    try std.testing.expect(std.math.isNan(actual));
                } else {
                    try std.testing.expectEqual(@as(u64, @bitCast(reference[row * width + col])), @as(u64, @bitCast(actual)));
                    try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                }
            };
            try std.testing.expectEqual(@as(f64, if (arithmetic == .fused) -0x1p-54 else 0), output[0]);
            try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(output[width])));
            try std.testing.expect(std.math.isNan(output[width - 1])); // Zero weight times infinity is a term.
            try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(output[one_term_row * width + 1])));
        }

        // The last channel extends a valid prefix. The distinct index list
        // follows an equal-length channel. Neither can bypass validation.
        const valid_report = report;
        const allocations = fixture.allocations;
        const runs = fixture.runs;
        @memset(&storage, panel_marker);
        const invalid_indices = [_]struct { index: *i64, value: i64 }{
            .{ .index = &shared[common_terms], .value = -1 },
            .{ .index = &shared[common_terms], .value = input_rows },
            .{ .index = &distinct[common_terms - 1], .value = input_rows },
        };
        for (invalid_indices) |invalid| {
            const saved = invalid.index.*;
            invalid.index.* = invalid.value;
            defer invalid.index.* = saved;
            try std.testing.expectError(error.InvalidArgument, panels.apply(&context, panel, .{ .gather = &rows }, &report));
            try std.testing.expectEqualDeep(valid_report, report);
            try std.testing.expectEqual(allocations, fixture.allocations);
            try std.testing.expectEqual(runs, fixture.runs);
            for (storage) |value| try std.testing.expectEqual(panel_marker, value);
        }
    }
    _ = single_context.requestClose();
    try std.testing.expectEqual(E.CloseResult.closed, single_context.tryProgressClose(&report));
    try std.testing.expectEqual(@as(usize, 1), single.releases);
    // Identical CSR rows straddle each three-row partition. A pair
    // must never claim the next task's first row, in either order.
    const csr_output = output[0 .. 9 * width];
    for (&partitions, 0..) |*part, i| part.* = csr_output[3 * i * width ..][0 .. 3 * width];
    var entries: [9 * 4]panels.Entry = undefined;
    for (&entries, 0..) |*term, i| term.* = .{ .index = i % 4, .weight = @floatFromInt(1 + i / 4) };
    const csr: panels.Action = .{ .accumulate = .{ .offsets = &.{ 0, 4, 8, 12, 16, 20, 24, 28, 32, 36 }, .entries = &entries } };
    const ones = input[0 .. 4 * width];
    @memset(ones, 1);
    for ([_]bool{ false, true }) |reverse| {
        fixture.reverse_tasks = reverse;
        @memset(&storage, panel_marker);
        try panels.apply(&context, .{ .width = width, .input = ones, .output = csr_output, .arithmetic = .fused }, csr, &report);
        try std.testing.expectEqual(@as(u64, 3), report.provider.callbacks_completed);
        for (csr_output, 0..) |value, i|
            try std.testing.expectEqual(panel_marker + @as(f64, @floatFromInt(4 * (1 + i / width))), value);
        try std.testing.expectEqual(panel_marker, storage[0]);
        try std.testing.expectEqual(panel_marker, storage[csr_output.len + 1]);
    }
    _ = context.requestClose();
    try std.testing.expectEqual(E.CloseResult.closed, context.tryProgressClose(&report));
    try std.testing.expectEqual(@as(usize, 1), fixture.releases);
}

fn checkOrderedBudget() !void {
    const m = 24;
    const n = 21;
    const k = 4097;
    var fixture: Fixture = .{ .allocator = std.testing.allocator, .budget = 0 };
    var port = fixture.port();
    port.parallel_limit = 8;
    var context = E.Context.initResources(port);
    fixture.context = &context;
    var report: E.CallReport = .{};
    const a = try fixture.allocator.alloc(f64, m * k);
    defer fixture.allocator.free(a);
    const bt = try fixture.allocator.alloc(f64, n * k);
    defer fixture.allocator.free(bt);
    @memset(a, 0.5);
    @memset(bt, -0.25);
    const initial: [m * n]f64 = @splat(2);
    var c = initial;
    const args: native.MatrixProductF64 = .{
        .left_matrix = .{ .values = a, .row_count = m, .column_count = k, .leading_dimension = m },
        .right_matrix = .{ .values = bt, .row_count = n, .column_count = k, .leading_dimension = n, .operation = .transposed },
        .result_matrix = .{ .values = &c, .row_count = m, .column_count = n, .leading_dimension = m },
        .product_scale = -2,
        .result_scale = 0.5,
    };

    // Discover the exact batch size on this ISA, then deny it by one byte.
    try std.testing.expectError(error.ResourceBudgetExceeded, native.matrixMultiplyF64NTOrdered(&context, args, &report));
    const required = fixture.last_bytes;
    try std.testing.expect(required > 0);
    try std.testing.expectEqualSlices(f64, &initial, &c);
    fixture.budget = required - 1;
    try std.testing.expectError(error.ResourceBudgetExceeded, native.matrixMultiplyF64NTOrdered(&context, args, &report));
    try std.testing.expectEqual(required, fixture.last_bytes);
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &initial, &c);
    try std.testing.expectEqual(@as(usize, 0), fixture.runs);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);

    fixture.budget = required;
    try native.matrixMultiplyF64NTOrdered(&context, args, &report);
    for (c) |value| try std.testing.expectEqual(@as(f64, 1 + 0.25 * k), value);
    try std.testing.expectEqual(required, fixture.last_bytes);
    try std.testing.expectEqual(@as(usize, 1), fixture.runs);
    try std.testing.expect(fixture.last_tasks > 0 and fixture.last_tasks <= port.parallel_limit);
    const cpu = @import("builtin").target.cpu;
    if (comptime cpu.arch == .x86_64 and cpu.has(.x86, .avx512f) and cpu.has(.x86, .fma))
        try std.testing.expectEqual(@as(usize, 4), fixture.last_tasks);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);

    // An optional borrowed work view may not intersect any operand, including
    // an unused suffix, and alias checking must precede provider admission.
    const valid_report = report;
    const runs = fixture.runs;
    const allocations = fixture.allocations;
    const expected = c;
    for ([_][]f64{ a[a.len - 1 ..], bt[0..1], c[1..2] }) |overlapping| {
        try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64NTOrderedWithWork(&context, args, overlapping, &report));
        try std.testing.expectEqualDeep(valid_report, report);
        try std.testing.expectEqualSlices(f64, &expected, &c);
        try std.testing.expectEqual(runs, fixture.runs);
        try std.testing.expectEqual(allocations, fixture.allocations);
    }

    var work: [1024]f64 align(64) = @splat(-17);
    c = initial;
    fixture.reject = true;
    try std.testing.expectError(error.ProviderRejected, native.matrixMultiplyF64NTOrderedWithWork(&context, args, &work, &report));
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &initial, &c);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    fixture.reject = false;

    // Even a provider-owned metadata lease must be disjoint from the
    // caller work span. No task may execute after this rejection.
    fixture.scratch_backing = std.mem.sliceAsBytes(work[0..]);
    const rejected_runs = fixture.runs;
    try std.testing.expectError(error.InvalidProvider, native.matrixMultiplyF64NTOrderedWithWork(&context, args, &work, &report));
    try std.testing.expectEqual(rejected_runs, fixture.runs);
    try std.testing.expectEqualSlices(f64, &initial, &c);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    fixture.scratch_backing = null;

    try native.matrixMultiplyF64NTOrderedWithWork(&context, args, &work, &report);
    try std.testing.expectEqualSlices(f64, &expected, &c);
    try std.testing.expectEqual(required, fixture.last_bytes);
    try std.testing.expectEqual(E.OutputState.complete, report.output);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    _ = context.requestClose();
    try std.testing.expectEqual(E.CloseResult.closed, context.tryProgressClose(&report));
    try std.testing.expectEqual(@as(usize, 1), fixture.releases);
}

fn checkPackedOrderedWork() !void {
    // One admitted task keeps this non-multiple tile large enough to use the
    // optional AVX512 packing path. The extra elements guard both ends.
    const m = 129;
    const n = 97;
    const k = 4097;
    const lda = m + 1;
    const ldb = n + 1;
    const ldc = m + 1;
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }
    const a = try fixture.allocator.alloc(f64, lda * k);
    defer fixture.allocator.free(a);
    const bt = try fixture.allocator.alloc(f64, ldb * k);
    defer fixture.allocator.free(bt);
    for (a, 0..) |*v, i| v.* = @as(f64, @floatFromInt(@as(i64, @intCast(i % 23)) - 11)) / 13;
    for (bt, 0..) |*v, i| v.* = @as(f64, @floatFromInt(@as(i64, @intCast(i % 19)) - 9)) / 7;
    const c = try fixture.allocator.alloc(f64, ldc * n);
    defer fixture.allocator.free(c);
    const reference = try fixture.allocator.alloc(f64, ldc * n);
    defer fixture.allocator.free(reference);
    @memset(c, panel_marker);
    @memset(reference, panel_marker);
    var args: native.MatrixProductF64 = .{
        .left_matrix = .{ .values = a, .row_count = m, .column_count = k, .leading_dimension = lda },
        .right_matrix = .{ .values = bt, .row_count = n, .column_count = k, .leading_dimension = ldb, .operation = .transposed },
        .result_matrix = .{ .values = reference, .row_count = m, .column_count = n, .leading_dimension = ldc },
    };
    try native.matrixMultiplyF64NTOrdered(&context, args, &report);
    const metadata_bytes = fixture.last_bytes;
    const work = try fixture.allocator.alloc(f64, 32768 + 2);
    defer fixture.allocator.free(work);
    @memset(work, panel_marker);
    args.result_matrix.values = c;
    try native.matrixMultiplyF64NTOrderedWithWork(&context, args, work[1 .. work.len - 1], &report);
    for (reference, c) |expected, actual| {
        try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
    }
    try std.testing.expectEqual(panel_marker, work[0]);
    try std.testing.expectEqual(panel_marker, work[work.len - 1]);
    // The optimized path may not silently fall back for this eligible tile.
    try std.testing.expect(work[1] != panel_marker);
    try std.testing.expectEqual(metadata_bytes, fixture.last_bytes);
    try std.testing.expectEqual(@as(usize, 1), fixture.last_tasks);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
}

test "scaled gather and mapped stencil share row owners in a single batch each" {
    const panels = core.explicit.real_panels;
    var fixture: Fixture = .{ .allocator = std.testing.allocator, .reverse_tasks = true };
    var port = fixture.port();
    port.parallel_limit = 3;
    var ctx = E.Context.initResources(port);
    fixture.context = &ctx;
    var report: E.CallReport = .{};
    const rows = [_]panels.IndexedRow{
        .{ .indices = &.{ 1, 3 }, .weights = &.{ 2, -1 }, .count = 2 },
        .{ .indices = null, .weights = null, .count = 0 },
    };
    const gather = try panels.prepareGather(&ctx, 4, &rows, &report);
    const scatter = try panels.prepareRows(&ctx, 2, .{
        .offsets = &.{ 0, 0, 1, 2, 3 },
        .entries = &.{
            .{ .index = 0, .weight = 3 },
            .{ .index = 0, .weight = -1 },
            .{ .index = 1, .weight = 2 },
        },
    }, &report);
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var coeff: [4]f64 = @splat(-1);
    const project: panels.Panel = .{ .input = &x, .output = &coeff, .width = 2, .arithmetic = .fused };
    try std.testing.expectError(error.InvalidArgument, panels.gatherScaledPrepared(&ctx, project, gather, &.{1}, &report));
    try std.testing.expectError(error.Aliasing, panels.gatherScaledPrepared(&ctx, project, gather, coeff[0..2], &report));
    try std.testing.expectEqual(@as(usize, 0), fixture.runs);
    try panels.gatherScaledPrepared(&ctx, project, gather, &.{ 0.5, -1 }, &report);
    try std.testing.expectEqualSlices(f64, &.{ -0.5, 0, 0, 0 }, &coeff);
    try std.testing.expect(std.math.signbit(coeff[2]));
    const spec: panels.Stencil = .{
        .shape = .{ 2, 2, 1 },
        .order = 1,
        .offsets = .{ &.{ 1, 1, -1, -1 }, &.{ 2, 2, -2, -2 }, &.{ 0, 0 } },
        .coefficients = &.{ 0, 1, 0, -0.5, 0, 0.25 },
        .diagonal = &.{ 4, 4, 4, 4 },
        .correction = &.{ 2, 2, 2, 2 },
        .divisor = 2,
    };
    var output: [8]f64 = @splat(1);
    var series: [8]f64 = @splat(2);
    const p: panels.Panel = .{ .input = &x, .output = &output, .width = 2, .arithmetic = .fused_neighbors };
    var step: panels.Step = .{ .previous = &x, .series = &series, .weight = 0.25 };
    step.previous = &output;
    try std.testing.expectError(error.Aliasing, panels.stencilAccumulatePrepared(&ctx, p, spec, scatter, &coeff, step, &report));
    step.previous = &x;
    try std.testing.expectEqual(@as(usize, 1), fixture.runs);
    try panels.stencilAccumulatePrepared(&ctx, p, spec, scatter, &coeff, step, &report);
    const additions = [_]f64{ 0, 0, -1.5, 0, 0.5, 0, 0, 0 };
    for (output, 0..) |y, i| {
        const want = 2 * (5.5 * x[i] + 2 * x[i ^ 2] - x[i ^ 4] + additions[i]) - x[i];
        try std.testing.expectEqual(want, y);
        try std.testing.expectEqual(2 + 0.25 * want, series[i]);
    }
    var rotated: [8]f64 = @splat(0);
    var terms = [_]panels.SeriesTerm{
        .{ .output = &series, .weight = -0.25, .imaginary = false },
        .{ .output = &series, .weight = 0.5, .imaginary = true },
    };
    const old_output = output;
    const old_series = series;
    try std.testing.expectError(error.InvalidArgument, panels.stencilAccumulateSeriesPrepared(&ctx, p, spec, scatter, &coeff, &x, &.{}, &report));
    try std.testing.expectError(error.Aliasing, panels.stencilAccumulateSeriesPrepared(&ctx, p, spec, scatter, &coeff, &x, &terms, &report));
    try std.testing.expectEqualSlices(f64, &old_output, &output);
    try std.testing.expectEqualSlices(f64, &old_series, &series);
    try std.testing.expectEqual(@as(usize, 2), fixture.runs);
    terms[1].output = &rotated;
    try panels.stencilAccumulateSeriesPrepared(&ctx, p, spec, scatter, &coeff, &x, &terms, &report);
    try std.testing.expectEqualSlices(f64, &old_output, &output);
    for (rotated, 0..) |value, i| {
        try std.testing.expectEqual(@as(f64, 2), series[i]);
        try std.testing.expectEqual((if (i & 1 == 0) @as(f64, -0.5) else 0.5) * output[i ^ 1], value);
    }
    try std.testing.expectEqual(@as(usize, 3), fixture.runs);
    try panels.releaseRows(&ctx, scatter, &report);
    try panels.releaseRows(&ctx, gather, &report);
    _ = ctx.requestClose();
    try std.testing.expectEqual(E.CloseResult.closed, ctx.tryProgressClose(&report));
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
}

test "prepared panel retains one lease across widths, partitions, failures and close" {
    const panels = core.explicit.real_panels;
    const expect = std.testing.expect;
    const failure = std.testing.expectError;
    var fixture: Fixture = .{ .allocator = std.testing.allocator, .budget = 0 };
    var port = fixture.port();
    port.parallel_limit = 3;
    var ctx = E.Context.initResources(port);
    fixture.context = &ctx;
    var report: E.CallReport = .{};
    var offsets = [_]u64{ 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 27 };
    var entries: [27]panels.Entry = undefined;
    for (&entries, 0..) |*term, i| term.* = .{ .index = if (i % 3 == 1) 1 else 0, .weight = @floatFromInt(1 + i % 6) };
    const source: panels.Compressed = .{ .offsets = &offsets, .entries = &entries };
    try failure(error.ResourceBudgetExceeded, panels.prepareRows(&ctx, 2, source, &report));
    try expect(ctx.snapshot().resource_pins == 0 and fixture.live == 0 and fixture.runs == 0);
    fixture.budget = std.math.maxInt(usize);
    var fake: [4096]u8 align(64) = @splat(0);
    const alias: []panels.Entry = std.mem.bytesAsSlice(panels.Entry, fake[0 .. @sizeOf(panels.Entry) * entries.len]);
    @memcpy(alias, &entries);
    fixture.scratch_backing = &fake;
    try failure(error.InvalidProvider, panels.prepareRows(&ctx, 2, .{ .offsets = &offsets, .entries = alias }, &report));
    try expect(ctx.snapshot().resource_pins == 0 and fixture.live == 0);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&entries), std.mem.sliceAsBytes(alias));
    const handle = try panels.prepareRows(&ctx, 2, source, &report);
    try expect(fixture.live == 1 and ctx.snapshot().resource_pins == 1 and fixture.runs == 0);
    const saved = fake;
    offsets[3] = 0;
    for (&entries) |*e| e.index = 99;
    var out: [10 * 35]f64 = undefined;
    var in: [2 * 35]f64 = undefined;
    @memset(&in, 1);
    @memset(&out, 7);
    const panel: panels.Panel = .{ .width = 35, .input = &in, .output = &out, .arithmetic = .fused };
    // A provider may not lend any part of the live plan again for a batch.
    try failure(error.InvalidProvider, panels.accumulatePrepared(&ctx, panel, handle, &report));
    try std.testing.expectEqualSlices(u8, &saved, &fake);
    try expect(fixture.live == 1 and fixture.runs == 0);
    fixture.scratch_backing = null;
    var other = E.Context.initResources(port);
    try failure(error.InvalidArgument, panels.accumulatePrepared(&other, panel, handle, &report));
    try failure(error.InvalidArgument, panels.releaseRows(&other, handle, &report));
    var wrong = panel;
    wrong.arithmetic = .fused_neighbors;
    try failure(error.InvalidArgument, panels.accumulatePrepared(&ctx, wrong, handle, &report));
    wrong = panel;
    wrong.input = in[1..];
    try failure(error.InvalidArgument, panels.accumulatePrepared(&ctx, wrong, handle, &report));
    try expect(fixture.runs == 0);
    fixture.reject = true;
    try failure(error.ProviderRejected, panels.accumulatePrepared(&ctx, panel, handle, &report));
    try expect(fixture.live == 1 and ctx.snapshot().resource_pins == 1);
    fixture.reject = false;
    for (out) |v| try expect(v == 7);
    for ([_]usize{ 1, 7, 16, 33, 35 }, 0..) |width, i| {
        fixture.reverse_tasks = i % 2 == 1;
        @memset(&out, 7);
        @memset(&in, @floatFromInt(i + 1));
        try panels.accumulatePrepared(&ctx, .{ .width = width, .input = in[0 .. 2 * width], .output = out[0 .. 10 * width], .arithmetic = if (i % 2 == 0) .fused else .separate }, handle, &report);
        try expect(report.provider.callbacks_completed == 3 and fixture.live == 1);
        for (out, 0..) |v, j| {
            const row = j / width;
            const sum: usize = if (row >= 9) 0 else if (row % 2 == 0) 6 else 15;
            try expect(v == 7 + @as(f64, @floatFromInt(sum * (i + 1))));
        }
    }
    _ = ctx.requestClose();
    try failure(error.ContextClosing, panels.accumulatePrepared(&ctx, panel, handle, &report));
    try expect(ctx.tryProgressClose(&report) == .waiting_resources);
    try panels.releaseRows(&ctx, handle, &report);
    try expect(ctx.tryProgressClose(&report) == .closed and fixture.live == 0 and fixture.releases == 1);
}

test "neutral scratch keeps exact ownership and pin until released after operation" {
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    var operation = try context.begin();
    const T = struct { byte: u8 align(64) };
    var scratch = try E.acquireOperationScratch(&operation, T, 0, &report);
    try std.testing.expectEqual(@as(usize, 0), scratch.values.len);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(scratch.values.ptr) % 64);
    try std.testing.expectError(error.ExtentOverflow, E.acquireOperationScratch(&operation, f64, std.math.maxInt(usize), &report));
    try std.testing.expectEqual(@as(usize, 1), fixture.allocations);
    operation.end();
    _ = context.requestClose();
    try std.testing.expectEqual(E.CloseResult.waiting_resources, context.tryProgressClose(&report));
    scratch.release(&report);
    try std.testing.expectEqual(E.CloseResult.closed, context.tryProgressClose(&report));
}

const G = core.internal.lapack_checked.generalized_symmetric_eigen;
const ritz_h = [_]f64{ 4.8, -2.4, -2.4, -3.8 };
const ritz_s = [_]f64{ 4, 2, 2, 2 };

fn setCertificateTestMxcsr(control: *const u32) void {
    if (@import("builtin").zig_backend == .stage2_x86_64) {
        asm volatile ("ldmxcsr %[control]"
            :
            : [control] "m" (control.*),
            : .{ .memory = true });
    } else {
        asm volatile ("ldmxcsr (%[control])"
            :
            : [control] "r" (control),
            : .{ .memory = true });
    }
}

fn expectCertificateFloatControlFallback(args: G.Arguments, values: []const f64, vectors: []const f64, scratch: []f128) !void {
    switch (@import("builtin").target.cpu.arch) {
        .x86_64 => {
            var mxcsr: u32 = undefined;
            asm volatile ("stmxcsr %[value]"
                : [value] "=m" (mxcsr),
                :
                : .{ .memory = true });
            // FTZ is architectural. Only enable the optional DAZ bit
            // when FXSAVE reports support. The self-hosted x86 backend
            // cannot encode the FXSAVE memory operand used by LLVM.
            const supported: u32 = if (@import("builtin").zig_backend == .stage2_x86_64) 0x8000 else mask: {
                var state: [512]u8 align(16) = undefined;
                asm volatile ("fxsave (%[state])"
                    :
                    : [state] "r" (&state),
                    : .{ .memory = true });
                const flags = std.mem.readInt(u32, state[28..32], .little);
                break :mask if (flags == 0) 0xffbf else flags;
            };
            const flush = mxcsr | (supported & 0x8040);
            defer setCertificateTestMxcsr(&mxcsr);
            for ([_]u32{ flush, mxcsr | 0x2000, mxcsr | 0x4000 }) |mode| {
                setCertificateTestMxcsr(&mode);
                try std.testing.expect(!G.testing.certified(args, values, vectors, scratch));
                try std.testing.expect(!G.testing.compensated(args, values, vectors, scratch));
                try std.testing.expect(G.testing.wide(args, values, vectors, scratch));
            }
        },
        .aarch64, .aarch64_be => {
            const fpcr = asm volatile ("mrs %[control], fpcr"
                : [control] "=r" (-> u64),
            );
            defer asm volatile ("msr fpcr, %[control]"
                :
                : [control] "r" (fpcr),
                : .{ .memory = true });
            for ([_]u64{ 1 << 24, 1 << 22, 1 << 23 }) |mode| {
                asm volatile ("msr fpcr, %[control]"
                    :
                    : [control] "r" (fpcr | mode),
                    : .{ .memory = true });
                try std.testing.expect(!G.testing.certified(args, values, vectors, scratch));
                try std.testing.expect(!G.testing.compensated(args, values, vectors, scratch));
                try std.testing.expect(G.testing.wide(args, values, vectors, scratch));
            }
        },
        else => {},
    }
}

fn expectLargeRealEigenCertificate() !void {
    @setFloatMode(.strict);
    const n = 79;
    var identity: [n * n]f64 = @splat(0);
    for (0..n) |i| identity[i * n + i] = 1;
    var values: [n]f64 = @splat(1);
    var vectors = identity;
    var scratch: [n]f128 = undefined;
    const identity_view: dense.ConstMatrix(f64) = .{
        .values = &identity,
        .row_count = n,
        .column_count = n,
        .leading_dimension = n,
    };
    const args: G.Arguments = .{
        .h = identity_view,
        .s = identity_view,
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = n, .column_count = n, .leading_dimension = n },
    };
    try std.testing.expect(G.testing.sizeSupported(1024));
    try std.testing.expect(!G.testing.sizeSupported(1025));
    const default_controls = G.testing.controlsSupported();
    try std.testing.expectEqual(default_controls, G.testing.certified(args, &values, &vectors, &scratch));
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    if (default_controls) {
        try expectCertificateFloatControlFallback(args, &values, &vectors, &scratch);
        try std.testing.expect(G.testing.controlsSupported());
    }

    // The wider check can accept a Ritz error near the tolerance. The
    // certificate needs more margin before committing to the same result.
    values[n - 1] = 1 + 0x1p-38;
    try std.testing.expect(!G.testing.certified(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.wide(args, &values, &vectors, &scratch));
    values[n - 1] = 1 + 0x1p-40;
    try std.testing.expect(!G.testing.certified(args, &values, &vectors, &scratch));
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    values[n - 1] = 1;

    // H = S and all Ritz values are 1, giving exact zero residual.
    // Individual off-diagonal defects are small, while their Frobenius
    // norm exceeds the original Gram tolerance.
    for (0..n) |j| for (j + 1..n) |i| {
        vectors[i + j * n] = 0x1p-39;
    };
    try std.testing.expect(!G.testing.certified(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.wide(args, &values, &vectors, &scratch));
    vectors = identity;
    vectors[0] = 1 + 0x1p-35;
    try std.testing.expect(!G.testing.certified(args, &values, &vectors, &scratch));
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));

    // This exact eigenbasis is normalized in the wide metric. The
    // small diagonal tests admission, independent of roundoff margins.
    identity[0] = 0x1p-130;
    vectors[0] = 0x1p65;
    try std.testing.expect(!G.testing.certified(args, &values, &vectors, &scratch));
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
}

test "compensated products bound lane and tail cancellation against exact dyadic dot products" {
    @setFloatMode(.strict);
    if (!G.testing.controlsSupported()) return error.SkipZigTest;
    var a: [4096]f64 = undefined;
    var b: [4096]f64 = undefined;
    for ([_]usize{ 65, 79, 1025, 2880, 4095, 4096 }) |n| {
        // Each product in the first half rounds to 1, but its exact value
        // is 1 - 2^-54. All prefix sums fit in 67 bits of significance.
        // The negative half cancels the rounded products across SIMD lanes.
        var reference: f128 = 0;
        for (0..n) |i| {
            a[i] = if (i < n / 2) 1 + 0x1p-27 else if (i < n - n % 2) -1 else 0x1p-54;
            b[i] = if (i < n / 2) 1 - 0x1p-27 else 1;
            reference += @as(f128, a[i]) * @as(f128, b[i]);
        }
        try std.testing.expect(reference < 0);
        const scale = @as(f64, @floatFromInt(n + 16)) * 0x1p-53;
        inline for (.{ 2, 4, 8, 16 }) |lanes| {
            const result = G.testing.compensatedDot(lanes, false, a[0..n], b[0..n], &.{}, 128 * scale * scale);
            try std.testing.expect(@abs(reference - result.value) <= result.bound);
            try std.testing.expect(result.bound < @abs(reference));
        }
    }
}

test "compensated generalized eigen certificate agrees with wide dense strided fixtures" {
    @setFloatMode(.strict);
    const n = 67;
    const ldh = n + 3;
    const lds = n + 5;
    const ldc = n + 2;
    const padding = std.math.nan(f64);
    var h: [ldh * n]f64 = @splat(padding);
    var s: [lds * n]f64 = @splat(padding);
    var coefficients: [ldc * n]f64 = @splat(padding);
    var vectors: [n * n]f64 = undefined;
    var values: [n]f64 = undefined;
    var scale: [n]f128 = undefined;
    var scratch: [n]f128 = undefined;
    const reflection = 2.0 / @as(f128, @floatFromInt(n));
    var sum: f128 = 0;
    for (0..n) |j| {
        values[j] = @as(f64, @floatFromInt(j)) / 16 - 1.5;
        sum += values[j];
        scale[j] = if (j % 3 == 0) 0x1p-8 else 1;
    }
    // Q = I - (2/n) ee^T is orthogonal; S = D^2 has condition number
    // 2^16. H = D Q Lambda Q^T D and C = D^-1 Q give an analytic dense
    // eigenbasis with nondegenerate signed eigenvalues. Round the independent
    // FP128 construction once to the actual binary64 input representation.
    for (0..n) |j| for (0..n) |i| {
        const delta: f128 = if (i == j) 1 else 0;
        const li: f128 = values[i];
        const lj: f128 = values[j];
        const h_ij = delta * li - reflection * (li + lj) + reflection * reflection * sum;
        h[i + j * ldh] = @floatCast(scale[i] * scale[j] * h_ij);
        s[i + j * lds] = @floatCast(delta * scale[i] * scale[j]);
        vectors[i + j * n] = @floatCast((delta - reflection) / scale[i]);
        coefficients[i + j * ldc] = vectors[i + j * n];
    };
    const args: G.Arguments = .{
        .h = .{ .values = &h, .row_count = n, .column_count = n, .leading_dimension = ldh },
        .s = .{ .values = &s, .row_count = n, .column_count = n, .leading_dimension = lds },
        .eigenvalues = &values,
        .coefficients = .{ .values = &coefficients, .row_count = n, .column_count = n, .leading_dimension = ldc },
    };
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expectEqual(G.testing.controlsSupported(), G.testing.compensated(args, &values, &vectors, &scratch));

    // Forward the same scratch sizes as a partial panel, a full panel and
    // an oversized lease. The last panel and all leading dimensions are odd.
    var panel: [n * 11 + 2]f128 = @splat(-137);
    for ([_]usize{ 1, 2, 3, 7, 8, 11 }) |count| {
        const staged = panel[1..][0 .. n * count];
        try std.testing.expectEqual(G.testing.controlsSupported(), G.testing.compensated(args, &values, &vectors, staged));
        try std.testing.expectEqual(@as(f128, -137), panel[0]);
        try std.testing.expectEqual(@as(f128, -137), panel[1 + n * count]);
    }
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, scratch[0 .. n - 1]));

    // Perturb the last eigenvalue, including the nonaligned tail in the
    // residual verifier. The metric orthogonality itself is unchanged.
    const last = values[n - 1];
    values[n - 1] += 0x1p-24;
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, panel[1..][0 .. n * 8]));
    try std.testing.expect(!G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    values[n - 1] = last;

    // Scaling the final Ritz vector preserves its eigen-equation but
    // invalidates C^T S C = I. Exercise a complete dense erroneous column.
    const column = vectors[(n - 1) * n ..][0..n];
    var original: [n]f64 = undefined;
    @memcpy(&original, column);
    for (column) |*entry| entry.* *= 1 + 0x1p-28;
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, panel[1..][0 .. n * 8]));
    try std.testing.expect(!G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    @memcpy(column, &original);

    const h_last = h[(n - 1) * ldh + n - 1];
    h[(n - 1) * ldh + n - 1] = std.math.inf(f64);
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    h[(n - 1) * ldh + n - 1] = h_last;
    values[n - 1] = std.math.nan(f64);
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    values[n - 1] = last;
    const vector_last = vectors[n * n - 1];
    vectors[n * n - 1] = std.math.nan(f64);
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    vectors[n * n - 1] = vector_last;
    try std.testing.expectEqual(G.testing.controlsSupported(), G.testing.compensated(args, &values, &vectors, &scratch));

    for (0..n) |j| {
        for (h[j * ldh + n ..][0 .. ldh - n]) |entry| try std.testing.expect(std.math.isNan(entry));
        for (s[j * lds + n ..][0 .. lds - n]) |entry| try std.testing.expect(std.math.isNan(entry));
        for (coefficients[j * ldc + n ..][0 .. ldc - n]) |entry| try std.testing.expect(std.math.isNan(entry));
    }
}

test "compensated generalized eigen certificate rejects inconclusive exponent and accuracy cases" {
    @setFloatMode(.strict);
    const n = 79;
    var metric: [n * n]f64 = @splat(0);
    var values: [n]f64 = @splat(1);
    var vectors: [n * n]f64 = @splat(0);
    var scratch: [n]f128 = undefined;
    for (0..n) |i| {
        metric[i * n + i] = 1;
        vectors[i * n + i] = 1;
    }
    const matrix: dense.ConstMatrix(f64) = .{ .values = &metric, .row_count = n, .column_count = n, .leading_dimension = n };
    const args: G.Arguments = .{
        .h = matrix,
        .s = matrix,
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = n, .column_count = n, .leading_dimension = n },
    };
    const controls = G.testing.controlsSupported();
    try std.testing.expectEqual(controls, G.testing.compensated(args, &values, &vectors, &scratch));
    // An exact normalized eigenbasis can pass wide arithmetic while the
    // compensated proof must reject out-of-range nonzero input magnitudes.
    metric[0] = 0x1p-128;
    vectors[0] = 0x1p64;
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expectEqual(controls, G.testing.compensated(args, &values, &vectors, &scratch));
    metric[0] = 0x1p-130;
    vectors[0] = 0x1p65;
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    metric[0] = 0x1p128;
    vectors[0] = 0x1p-64;
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expectEqual(controls, G.testing.compensated(args, &values, &vectors, &scratch));
    metric[0] = 0x1p130;
    vectors[0] = 0x1p-65;
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    metric[0] = 1;
    vectors[0] = 1;

    // A unimodular 2x2 shear gives an exact normalized basis. Computing
    // S*c cancels terms of order 2^50. Its propagated uncertainty alone
    // exhausts the Gram bound, so the wide check must decide this case.
    // Identical eigenvalues leave all equations exact. Choose a defect
    // that passes the 2.5e-11 Gram screen for one triangle alone, but
    // exceeds it when each distinct off-diagonal is counted twice.
    var panel: [8 * n]f128 = undefined;
    for ([_]usize{ 1, 7, 8, n - 1 }) |j| {
        vectors[j * n] = 2.1e-11;
        try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
        try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &panel));
        vectors[j * n] = 0;
        vectors[j] = 0x1p-28;
        try std.testing.expect(!G.testing.wide(args, &values, &vectors, &scratch));
        try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &panel));
        vectors[j] = 0;
    }
    try std.testing.expectEqual(controls, G.testing.compensated(args, &values, &vectors, &panel));

    const shear = 0x1p25;
    metric[1] = shear;
    metric[n] = shear;
    metric[n + 1] = shear * shear + 1;
    vectors[n] = -shear;
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    metric[1] = 0;
    metric[n] = 0;
    metric[n + 1] = 1;
    vectors[n] = 0;

    // Values near the original numerical tolerances are independently
    // adjudicated by FP128; a conservative proof may be inconclusive.
    values[n - 1] = 1 + 0x1p-38;
    try std.testing.expect(!G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    values[n - 1] = 1 + 0x1p-40;
    try std.testing.expect(G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
    values[n - 1] = 1;

    // Every eigen-equation remains exact because H == S. The accumulated
    // metric error exceeds the Frobenius tolerance (1e-10).
    for (0..n) |j| for (j + 1..n) |i| {
        vectors[i + j * n] = 0x1p-39;
    };
    try std.testing.expect(!G.testing.wide(args, &values, &vectors, &scratch));
    try std.testing.expect(!G.testing.compensated(args, &values, &vectors, &scratch));
}

test "real generalized eigenpairs use one neutral lease and preserve strided padding" {
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    var operation = try context.begin();
    defer {
        operation.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("failed to close test context");
    }

    const h = [_]f64{ 4.8, -2.4, std.math.nan(f64), -2.4, -3.8, 91 };
    const s = [_]f64{ 4, 2, 92, 2, 2, 93 };
    var values = [_]f64{ 101, 102, 103 };
    var vectors = [_]f64{ 104, 105, 106, 107, 108, 109 };
    const result = try G.solveAdmitted(&operation, .{
        .h = .{ .values = &h, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
        .s = .{ .values = &s, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
    }, &report);
    try std.testing.expectEqual(G.Status.converged, result.status);
    try std.testing.expectEqual(@as(usize, 0), result.failing_pivot);
    try std.testing.expectEqual(E.OutputState.complete, report.output);
    try std.testing.expectEqual(E.SubmissionState.not_submitted, report.provider.state);
    try std.testing.expectEqual(@as(usize, 1), fixture.allocations);
    try std.testing.expectEqual(@as(usize, 0), fixture.runs);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    const snapshot = context.snapshot();
    try std.testing.expectEqual(@as(usize, 1), snapshot.active_operations);
    try std.testing.expectEqual(@as(usize, 0), snapshot.resource_pins);

    try std.testing.expectApproxEqAbs(@as(f64, -2), values[0], 1e-13);
    try std.testing.expectApproxEqAbs(@as(f64, 3), values[1], 1e-13);
    try std.testing.expectEqual(@as(f64, 103), values[2]);
    // C = L^-T Q, with L = [[2,0],[1,1]] and each column's sign free.
    const expected = [2][2]f64{ .{ -0.1, 0.8 }, .{ -0.7, 0.6 } };
    for (expected, 0..) |column, j| {
        const sign: f64 = if (vectors[j * 3 + 1] < 0) -1 else 1;
        for (column, 0..) |v, i| try std.testing.expectApproxEqAbs(v, sign * vectors[i + j * 3], 1e-13);
    }
    try std.testing.expectEqual(@as(f64, 106), vectors[2]);
    try std.testing.expectEqual(@as(f64, 109), vectors[5]);
}

test "real generalized eigensolve preserves outputs on pivot, arithmetic and convergence failures" {
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    var operation = try context.begin();
    defer {
        operation.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("failed to close test context");
    }

    const indefinite = [_]f64{ 4, 2, 2, 0.5 };
    const singular = [_]f64{ 2, 2, 2, 2 };
    const identity = [_]f64{ 1, 0, 0, 1 };
    const largest = std.math.floatMax(f64);
    const overflow_pivot = [_]f64{ 1, largest, largest, 1 };
    const overflow_factor = [_]f64{ 1e-308, 1e308, 1e308, 1 };
    const tiny = [_]f64{ 1e-300, 0, 0, 1e-300 };
    const huge_h = [_]f64{ largest, 0, 0, largest };
    const cases = [_]struct {
        h: []const f64 = &ritz_h,
        s: []const f64,
        sweeps: usize = 64,
        status: G.Status,
        pivot: usize = 0,
    }{
        .{ .s = &indefinite, .status = .not_positive_definite, .pivot = 2 },
        .{ .h = &identity, .s = &singular, .status = .accuracy_not_met },
        .{ .s = &overflow_pivot, .status = .nonfinite_arithmetic },
        .{ .s = &overflow_factor, .status = .nonfinite_arithmetic },
        .{ .h = &huge_h, .s = &tiny, .status = .nonfinite_arithmetic },
        .{ .s = &ritz_s, .sweeps = 0, .status = .iteration_limit },
    };
    var values = [_]f64{ 10, 11 };
    var vectors = [_]f64{ 12, 13, 14, 15 };
    for (cases) |case| {
        const result = try G.solveAdmitted(&operation, .{
            .h = .{ .values = case.h, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
            .s = .{ .values = case.s, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
            .eigenvalues = &values,
            .coefficients = .{ .values = &vectors, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
            .options = .{ .max_sweeps = case.sweeps },
        }, &report);
        // A singular metric can also be rejected directly by its second
        // factorization pivot if the rounded Cholesky kernel detects it.
        if (case.status == .accuracy_not_met and result.status == .not_positive_definite) {
            try std.testing.expectEqual(@as(usize, 2), result.failing_pivot);
        } else {
            try std.testing.expectEqual(case.status, result.status);
            try std.testing.expectEqual(case.pivot, result.failing_pivot);
        }
        if (case.status != .accuracy_not_met) try std.testing.expectEqual(@as(usize, 0), result.sweeps);
        try std.testing.expectEqual(E.OutputState.unchanged, report.output);
        try std.testing.expectEqual(@as(usize, 0), fixture.live);
        try std.testing.expectEqual(@as(usize, 0), context.snapshot().resource_pins);
        try std.testing.expectEqualSlices(f64, &.{ 10, 11 }, &values);
        try std.testing.expectEqualSlices(f64, &.{ 12, 13, 14, 15 }, &vectors);
    }
    try std.testing.expectEqual(cases.len, fixture.allocations);
    try std.testing.expectEqual(@as(usize, 0), fixture.runs);
    try expectLargeRealEigenCertificate();
}

test "real generalized eigensolve rejects bad views before scratch and preserves outputs on budget rejection" {
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    var operation = try context.begin();
    defer {
        operation.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("failed to close test context");
    }

    var values = [_]f64{ 21, 22 };
    var vectors = [_]f64{ 23, 24, 25, 26, 27, 28 };
    const args: G.Arguments = .{
        .h = .{ .values = &ritz_h, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .s = .{ .values = &ritz_s, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
    };
    var bad = args;
    bad.coefficients.column_count = 1;
    try std.testing.expectError(error.DimensionMismatch, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    bad.h.leading_dimension = 1;
    try std.testing.expectError(error.InvalidLeadingDimension, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    bad.s.values = ritz_s[0..3];
    try std.testing.expectError(error.BufferTooSmall, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    bad.h.leading_dimension = std.math.maxInt(usize);
    try std.testing.expectError(error.ExtentOverflow, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    const too_wide = @as(usize, std.math.maxInt(i32)) + 1;
    bad.h.row_count = too_wide;
    bad.h.column_count = too_wide;
    bad.s.row_count = too_wide;
    bad.s.column_count = too_wide;
    bad.coefficients.row_count = too_wide;
    bad.coefficients.column_count = too_wide;
    try std.testing.expectError(error.ExtentOverflow, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    bad.eigenvalues = vectors[2..4];
    try std.testing.expectError(error.AliasingNotAllowed, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    bad.s.values = &.{ 4, 2, 3, 2 };
    try std.testing.expectError(error.NonSymmetricInput, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    bad.h.values = &.{ 4, 0.0, -0.0, 2 };
    try std.testing.expectError(error.NonSymmetricInput, G.solveAdmitted(&operation, bad, &report));
    bad = args;
    bad.h.values = &.{ 4, 2, std.math.nan(f64), 2 };
    try std.testing.expectError(error.NonFiniteInput, G.solveAdmitted(&operation, bad, &report));
    try std.testing.expectEqual(@as(usize, 0), fixture.allocations);

    fixture.scratch_error = error.ResourceBudgetExceeded;
    try std.testing.expectError(error.ResourceBudgetExceeded, G.solveAdmitted(&operation, args, &report));
    try std.testing.expectEqual(E.ResourceStage.scratch_allocate, report.provider.stage);
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqual(@as(usize, 0), context.snapshot().resource_pins);
    try std.testing.expectEqual(@as(usize, 1), fixture.allocations);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    try std.testing.expectEqualSlices(f64, &.{ 21, 22 }, &values);
    try std.testing.expectEqualSlices(f64, &.{ 23, 24, 25, 26, 27, 28 }, &vectors);
}

test "real generalized eigensolve accepts shared read-only inputs and an empty typed problem" {
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    var operation = try context.begin();
    defer {
        operation.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("failed to close test context");
    }

    const empty: dense.Matrix(f64) = .{ .values = &.{}, .row_count = 0, .column_count = 0, .leading_dimension = 0 };
    const no_work = try G.solveAdmitted(&operation, .{
        .h = empty.asConst(),
        .s = empty.asConst(),
        .eigenvalues = &.{},
        .coefficients = empty,
    }, &report);
    try std.testing.expectEqual(G.Status.converged, no_work.status);
    try std.testing.expectEqual(E.OutputState.complete, report.output);
    try std.testing.expectEqual(@as(usize, 0), fixture.allocations);
    const source = [_]f64{4};
    var values = [_]f64{-1};
    var vectors = [_]f64{-1};
    const shared: dense.ConstMatrix(f64) = .{ .values = &source, .row_count = 1, .column_count = 1, .leading_dimension = 1 };
    const outcome = try G.solveAdmitted(&operation, .{
        .h = shared,
        .s = shared,
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = 1, .column_count = 1, .leading_dimension = 1 },
    }, &report);
    try std.testing.expectEqual(G.Status.converged, outcome.status);
    try std.testing.expectEqual(E.OutputState.complete, report.output);
    try std.testing.expectEqual(@as(f64, 1), values[0]);
    try std.testing.expectEqual(@as(f64, 0.5), vectors[0]);
    try std.testing.expectEqual(@as(usize, 1), fixture.allocations);

    // Extreme but full-rank S does not require a hidden rank cutoff. A scaled
    // vector is correct in the S metric even when its Euclidean norm is large.
    const extreme = [_]f64{ 1e-300, 0, 0, 1e300 };
    const diagonal: dense.ConstMatrix(f64) = .{ .values = &extreme, .row_count = 2, .column_count = 2, .leading_dimension = 2 };
    var extreme_values: [2]f64 = undefined;
    var extreme_vectors: [4]f64 = undefined;
    const scaled = try G.solveAdmitted(&operation, .{
        .h = diagonal,
        .s = diagonal,
        .eigenvalues = &extreme_values,
        .coefficients = .{ .values = &extreme_vectors, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
    }, &report);
    try std.testing.expectEqual(G.Status.converged, scaled.status);
    for (extreme_values) |lambda| try std.testing.expectApproxEqAbs(@as(f64, 1), lambda, 1e-13);
    // A homogeneous zero H gives a zero residual and a zero residual scale.
    const zeros = [_]f64{0};
    const zero_h: dense.ConstMatrix(f64) = .{ .values = &zeros, .row_count = 1, .column_count = 1, .leading_dimension = 1 };
    const homogeneous = try G.solveAdmitted(&operation, .{
        .h = zero_h,
        .s = shared,
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = 1, .column_count = 1, .leading_dimension = 1 },
    }, &report);
    try std.testing.expectEqual(G.Status.converged, homogeneous.status);
    try std.testing.expectEqual(@as(f64, 0), values[0]);
    try std.testing.expectEqual(@as(f64, 0.5), vectors[0]);
    try std.testing.expectEqual(@as(usize, 3), fixture.allocations);
}

test "real generalized eigensolve refuses scratch across a backing tail or control span" {
    const untouched: [32]f64 = @splat(81);
    var vectors: [32]f64 align(16) = untouched;
    var values = [_]f64{ 91, 92 };
    const borrowed_scratch = std.mem.sliceAsBytes(vectors[8..26]);
    var fixture: Fixture = .{ .allocator = std.testing.allocator, .scratch_backing = borrowed_scratch };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    var operation = try context.begin();
    defer {
        operation.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("failed to close test context");
    }

    var args: G.Arguments = .{
        .h = .{ .values = &ritz_h, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .s = .{ .values = &ritz_s, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
    };
    try std.testing.expectError(error.InvalidProvider, G.solveAdmitted(&operation, args, &report));
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    try std.testing.expectEqualSlices(f64, &untouched, &vectors);
    try std.testing.expectEqualSlices(f64, &.{ 91, 92 }, &values);

    const control = try G.scratchExclusion(@intFromPtr(borrowed_scratch.ptr), borrowed_scratch.len);
    args.coefficients.values = vectors[0..4];
    args.excluded_scratch = &.{control};
    try std.testing.expectError(error.InvalidProvider, G.solveAdmitted(&operation, args, &report));
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqual(@as(usize, 2), fixture.allocations);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    try std.testing.expectEqual(@as(usize, 0), context.snapshot().resource_pins);
    try std.testing.expectEqualSlices(f64, &untouched, &vectors);
    try std.testing.expectEqualSlices(f64, &.{ 91, 92 }, &values);
}

test "complex generalized eigen preserves outputs across budget and sweep exhaustion" {
    const solver = core.internal.lapack_checked.generalized_hermitian_eigen;
    const C128 = native.ComplexF64;
    const h = [_]C128{ .{ .re = 2, .im = 0 }, .{ .re = 0, .im = 1 }, .{ .re = 0, .im = -1 }, .{ .re = 2, .im = 0 } };
    const s = [_]C128{ .{ .re = 1, .im = 0 }, .{ .re = 0, .im = 0 }, .{ .re = 0, .im = -0.0 }, .{ .re = 1, .im = 0 } };
    var values = [_]f64{ 71, 72 };
    const placeholder: C128 = .{ .re = 73, .im = -74 };
    var coefficients: [4]C128 = @splat(placeholder);
    var fixture: Fixture = .{ .allocator = std.testing.allocator, .scratch_error = error.ResourceBudgetExceeded };
    var context = E.Context.initResources(fixture.port());
    fixture.context = &context;
    var report: E.CallReport = .{};
    var operation = try context.begin();
    defer {
        operation.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("failed to close test context");
    }
    const args: solver.Arguments = .{
        .h = .{ .values = &h, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .s = .{ .values = &s, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &values,
        .coefficients = .{ .values = &coefficients, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .options = .{ .max_sweeps = 0 },
    };
    try std.testing.expectError(error.ResourceBudgetExceeded, solver.solveAdmitted(&operation, args, &report));
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqual(@as(usize, 0), context.snapshot().resource_pins);
    try std.testing.expectEqual(@as(usize, 1), fixture.allocations);

    fixture.scratch_error = null;
    const limited = try solver.solveAdmitted(&operation, args, &report);
    try std.testing.expectEqual(solver.Status.iteration_limit, limited.status);
    try std.testing.expectEqual(@as(usize, 0), limited.sweeps);
    try std.testing.expectEqual(E.OutputState.unchanged, report.output);
    try std.testing.expectEqual(@as(usize, 0), context.snapshot().resource_pins);
    try std.testing.expectEqual(@as(usize, 2), fixture.allocations);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    try std.testing.expectEqual(@as(usize, 0), fixture.runs);
    try std.testing.expectEqualSlices(f64, &.{ 71, 72 }, &values);
    const expected: [4]C128 = @splat(placeholder);
    try std.testing.expectEqualSlices(C128, &expected, &coefficients);
}

const spectral = core.explicit.spectral;

const SelfAdjointProbe = struct {
    count: usize = 0,
    reject_at: ?usize = null,
    nonfinite_at: ?usize = null,

    fn apply(raw: ?*anyopaque, _: *E.Context, input: dense.ConstMatrix(f64), output: dense.Matrix(f64)) !void {
        const self: *SelfAdjointProbe = @ptrCast(@alignCast(raw.?));
        self.count += 1;
        if (self.reject_at == self.count) return error.OperatorRejected;
        // Pairwise real symmetric blocks with eigenvalues 1 and 3.
        for (0..input.column_count) |j| {
            for (0..input.row_count) |i| {
                const offset = j * input.leading_dimension;
                output.values[j * output.leading_dimension + i] =
                    2 * input.values[offset + i] + input.values[offset + (i ^ 1)];
            }
        }
        if (self.nonfinite_at == self.count and output.values.len != 0)
            output.values[0] = std.math.inf(f64);
    }
};

test "self-adjoint native moments agree with real spectral decomposition and direct recurrence" {
    var resources = E.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    defer {
        var close_report: E.CallReport = .{};
        _ = context.requestClose();
        if (context.tryProgressClose(&close_report) != .closed) @panic("failed to close test context");
    }
    var probe: SelfAdjointProbe = .{};
    const x = [_]f64{ 1, 2, -99, -3, 0.25 };
    var direct: [44]f64 = undefined;
    var reduced: [44]f64 = undefined;
    var work: [64]f64 = undefined;
    var report: spectral.Report = .{};
    var args: spectral.Moments = .{
        .input = .{ .values = &x, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
        .output = .{ .values = &reduced, .row_count = 0, .column_count = 2, .leading_dimension = 22 },
        .workspace = &work,
        .orders = 0,
        .lower = -4,
        .upper = 4,
        .operator = .{ .apply = SelfAdjointProbe.apply, .context = &probe },
    };
    try std.testing.expectError(error.InvalidArgument, spectral.momentsSelfAdjointNativeF64(&context, args, &report));
    try std.testing.expectEqual(@as(usize, 0), probe.count);
    for ([_][2]f64{ .{ -4, 4 }, .{ 0, 5 }, .{ 1, 3 } }) |bounds| {
        args.lower = bounds[0];
        args.upper = bounds[1];
        const center = (bounds[0] + bounds[1]) / 2;
        const radius = (bounds[1] - bounds[0]) / 2;
        for ([_]usize{ 1, 2, 3, 4, 20, 21 }) |count| {
            args.orders = count;
            args.output.row_count = count;
            @memset(&direct, -99);
            @memset(&reduced, -99);
            @memset(&work, -99);
            args.output.values = &direct;
            probe.count = 0;
            try spectral.momentsNativeF64(&context, args, &report);
            try std.testing.expectEqual(count - 1, probe.count);
            args.output.values = &reduced;
            probe.count = 0;
            try spectral.momentsSelfAdjointNativeF64(&context, args, &report);
            try std.testing.expect(report.output_complete);
            try std.testing.expectEqual(count / 2, probe.count);
            try std.testing.expectEqual(count / 2, report.callbacks_returned);
            try std.testing.expectEqual(@as(?usize, if (count == 1) null else count / 2), report.callback_order);
            try std.testing.expectEqual(@as(?usize, count - 1), report.order);
            for (0..2) |j| {
                const a = x[j * 3];
                const b = x[j * 3 + 1];
                const minus = (a - b) * (a - b) / 2;
                const plus = (a + b) * (a + b) / 2;
                for (0..count) |k| {
                    const degree: f64 = @floatFromInt(k);
                    const expected = minus * @cos(degree * std.math.acos((1 - center) / radius)) +
                        plus * @cos(degree * std.math.acos((3 - center) / radius));
                    try std.testing.expectApproxEqAbs(expected, reduced[j * 22 + k], 1e-12);
                    try std.testing.expectApproxEqAbs(direct[j * 22 + k], reduced[j * 22 + k], 1e-12);
                }
                for (count..22) |k| try std.testing.expectEqual(@as(f64, -99), reduced[j * 22 + k]);
            }
            const required = try spectral.workspaceElements(.moments, 2, 2, count);
            for (work[required..]) |value| try std.testing.expectEqual(@as(f64, -99), value);
        }
    }
}

test "self-adjoint native moments preserve publication, alias and empty-panel rules" {
    var resources = E.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    defer {
        var close_report: E.CallReport = .{};
        _ = context.requestClose();
        if (context.tryProgressClose(&close_report) != .closed) @panic("failed to close test context");
    }
    var probe: SelfAdjointProbe = .{};
    var x = [_]f64{ 1, 2, -99, -99, -99 };
    const sentinel: [5]f64 = @splat(-99);
    var output = sentinel;
    var work: [11]f64 = undefined;
    var report: spectral.Report = .{};
    var args: spectral.Moments = .{
        .input = .{ .values = &x, .row_count = 2, .column_count = 1, .leading_dimension = 2 },
        .output = .{ .values = &output, .row_count = 5, .column_count = 1, .leading_dimension = 5 },
        .workspace = &work,
        .orders = 5,
        .lower = 1,
        .upper = 3,
        .operator = .{ .apply = SelfAdjointProbe.apply, .context = &probe },
    };
    probe.reject_at = 2;
    try std.testing.expectError(error.OperatorRejected, spectral.momentsSelfAdjointNativeF64(&context, args, &report));
    try std.testing.expectEqual(spectral.Phase.apply, report.phase);
    try std.testing.expectEqual(@as(?usize, 2), report.callback_order);
    try std.testing.expectEqual(@as(usize, 2), report.callbacks_returned);
    try std.testing.expect(!report.output_complete);
    try std.testing.expectEqualSlices(f64, &sentinel, &output);
    probe = .{ .nonfinite_at = 2 };
    try std.testing.expectError(error.NumericalFailure, spectral.momentsSelfAdjointNativeF64(&context, args, &report));
    try std.testing.expectEqualSlices(f64, &sentinel, &output);
    probe = .{};
    args.input.values = work[0..2];
    try std.testing.expectError(error.AliasingNotAllowed, spectral.momentsSelfAdjointNativeF64(&context, args, &report));
    args.input.values = &x;
    x[0] = std.math.nan(f64);
    try std.testing.expectError(error.NonFiniteInput, spectral.momentsSelfAdjointNativeF64(&context, args, &report));
    try std.testing.expectEqual(@as(usize, 0), probe.count);
    x[0] = 1;
    args.output.values = &x;
    try spectral.momentsSelfAdjointNativeF64(&context, args, &report);
    try std.testing.expectEqualSlices(f64, &.{ 5, 4, 5, 4, 5 }, &x);

    probe = .{};
    args.input = .{ .values = &.{}, .row_count = 2, .column_count = 0, .leading_dimension = 2 };
    args.output = .{ .values = &.{}, .row_count = 5, .column_count = 0, .leading_dimension = 5 };
    args.workspace = &.{};
    try spectral.momentsSelfAdjointNativeF64(&context, args, &report);
    try std.testing.expectEqual(@as(?usize, null), report.order);
    try std.testing.expectEqual(@as(usize, 0), probe.count);
    args.input = .{ .values = &.{}, .row_count = 0, .column_count = 1, .leading_dimension = 0 };
    args.output = .{ .values = &output, .row_count = 5, .column_count = 1, .leading_dimension = 5 };
    args.workspace = &work;
    try spectral.momentsSelfAdjointNativeF64(&context, args, &report);
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 0, 0, 0 }, &output);
    try std.testing.expectEqual(@as(usize, 2), probe.count);
}

test "self-adjoint native moments avoid intermediate doubled-dot overflow" {
    var resources = E.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    defer {
        var close_report: E.CallReport = .{};
        _ = context.requestClose();
        if (context.tryProgressClose(&close_report) != .closed) @panic("failed to close test context");
    }
    var probe: SelfAdjointProbe = .{};
    // With the input in the eigenvalue-3 subspace, T1 and T2 both
    // preserve it. Its squared norm is representable; twice that norm is not.
    const x = [_]f64{ 0x1.4p511, 0x1.4p511 };
    var output: [3]f64 = undefined;
    var work: [9]f64 = undefined;
    var report: spectral.Report = .{};
    try spectral.momentsSelfAdjointNativeF64(&context, .{
        .input = .{ .values = &x, .row_count = 2, .column_count = 1, .leading_dimension = 2 },
        .output = .{ .values = &output, .row_count = 3, .column_count = 1, .leading_dimension = 3 },
        .workspace = &work,
        .orders = 3,
        .lower = 1,
        .upper = 3,
        .operator = .{ .apply = SelfAdjointProbe.apply, .context = &probe },
    }, &report);
    const norm = 2 * x[0] * x[0];
    try std.testing.expectEqualSlices(f64, &.{ norm, norm, norm }, &output);
}

test "self-adjoint native moments compare same-precision operator schedules" {
    const rows = 2048;
    const columns = 4;
    const count = 256;
    var resources = E.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    defer {
        var close_report: E.CallReport = .{};
        _ = context.requestClose();
        if (context.tryProgressClose(&close_report) != .closed) @panic("failed to close test context");
    }
    var probe: SelfAdjointProbe = .{};
    var report: spectral.Report = .{};
    const x = try std.testing.allocator.alloc(f64, rows * columns);
    defer std.testing.allocator.free(x);
    for (x, 0..) |*value, i| value.* = @as(f64, @floatFromInt(i % 31)) / 31 - 0.5;
    const direct = try std.testing.allocator.alloc(f64, count * columns);
    defer std.testing.allocator.free(direct);
    const reduced = try std.testing.allocator.alloc(f64, count * columns);
    defer std.testing.allocator.free(reduced);
    const work = try std.testing.allocator.alloc(f64, try spectral.workspaceElements(.moments, rows, columns, count));
    defer std.testing.allocator.free(work);
    var args: spectral.Moments = .{
        .input = .{ .values = x, .row_count = rows, .column_count = columns, .leading_dimension = rows },
        .output = .{ .values = direct, .row_count = count, .column_count = columns, .leading_dimension = count },
        .workspace = work,
        .orders = count,
        .lower = 0,
        .upper = 4,
        .operator = .{ .apply = SelfAdjointProbe.apply, .context = &probe },
    };
    try spectral.momentsNativeF64(&context, args, &report);
    try std.testing.expectEqual(@as(usize, count - 1), probe.count);
    args.output.values = reduced;
    probe.count = 0;
    try spectral.momentsSelfAdjointNativeF64(&context, args, &report);
    try std.testing.expectEqual(@as(usize, count / 2), probe.count);
    for (direct, reduced) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-10);
}

test "borrowed run CSR preserves fixed plan storage and exact mixed-row accumulation" {
    @setFloatMode(.strict);
    const panels = core.explicit.real_panels;
    const adapter = core.native_real_panels.adapter;
    const expect = std.testing.expect;
    const fail = std.testing.expectError;
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var port = fixture.port();
    port.parallel_limit = 3;
    var ctx = E.Context.initResources(port);
    fixture.context = &ctx;
    var report: E.CallReport = .{};

    const nr = 6;
    const ni = 16;
    var offsets = [_]u64{ 0, 16, 32, 35, 35, 43, 44 };
    var index_offsets = [_]u64{ 0, 2, 4, 7, 7, 8, 9 };
    var tokens: [16]u32 align(8) = @splat(0);
    @memcpy(tokens[0..9], &[_]u32{ 8, 0, 0, 0, 1, 1, 15, 7, 2 });
    var weights: [44]f64 = undefined;
    var indices: [44]u32 = undefined;
    for (0..nr) |row| {
        const begin: usize = @intCast(offsets[row]);
        const end: usize = @intCast(offsets[row + 1]);
        const first: usize = @intCast(index_offsets[row]);
        const last: usize = @intCast(index_offsets[row + 1]);
        for (begin..end, 0..) |i, j| {
            indices[i] = if (end - begin == last - first) tokens[first + j] else tokens[first + j / 8] + @as(u32, @intCast(j % 8));
            weights[i] = (@as(f64, @floatFromInt(i % 13)) - 6) / 7;
        }
    }
    weights[0] = -1;
    weights[1] = 1 - 0x1p-27;

    // Both plans have fixed state only.  The borrowed run plan must not
    // retain a copied dictionary, even with a mixed, multi-row source.
    const compact = try adapter.prepareBorrowedCompactRows(&ctx, ni, .{ .offsets = &offsets, .indices = &indices, .weights = &weights }, &report, .{});
    const ordinary_bytes = fixture.last_bytes;
    fixture.budget = ordinary_bytes;
    const handle = try adapter.prepareBorrowedRunRows(&ctx, ni, .{ .offsets = &offsets, .index_offsets = &index_offsets, .indices = tokens[0..9], .weights = &weights }, &report, .{});
    try expect(fixture.last_bytes == ordinary_bytes and fixture.live == 2 and fixture.runs == 0);
    fixture.budget = std.math.maxInt(usize);
    var invalid = index_offsets;
    invalid[2] = 5; // 16 weights cannot correspond to 3 tokens.
    const allocations = fixture.allocations;
    try fail(error.InvalidArgument, adapter.prepareBorrowedRunRows(&ctx, ni, .{ .offsets = &offsets, .index_offsets = &invalid, .indices = tokens[0..9], .weights = &weights }, &report, .{}));
    try expect(fixture.allocations == allocations);
    try fail(error.Aliasing, adapter.prepareBorrowedRunRows(&ctx, ni, .{ .offsets = &offsets, .index_offsets = &index_offsets, .indices = tokens[0..9], .weights = &weights }, &report, .{ .result = std.mem.sliceAsBytes(&index_offsets) }));
    try expect(fixture.allocations == allocations);

    var input_storage: [ni * 19 + 1]f64 = undefined;
    var run_storage: [nr * 19 + 2]f64 = undefined;
    var compact_storage: [nr * 19 + 2]f64 = undefined;
    var expected_storage: [nr * 19]f64 = undefined;
    for ([_]usize{ 1, 2, 4, 5, 8, 16, 19 }) |width| {
        const input = input_storage[1..][0 .. ni * width];
        const run_out = run_storage[1..][0 .. nr * width];
        const compact_out = compact_storage[1..][0 .. nr * width];
        const expected = expected_storage[0 .. nr * width];
        for (input, 0..) |*v, i| v.* = (@as(f64, @floatFromInt(i % 23)) - 11) / 9;
        input[8 * width] = 1;
        input[9 * width] = 1 + 0x1p-27;
        inline for (.{ false, true }) |fused| {
            for ([_]bool{ false, true }) |reverse| {
                fixture.reverse_tasks = reverse;
                @memset(&run_storage, -99);
                @memset(&compact_storage, -99);
                @memset(expected, -99);
                for (0..nr) |row| {
                    for (0..width) |lane| {
                        const at = row * width + lane;
                        expected[at] = if (row == 3) -0.0 else 1;
                        run_out[at] = expected[at];
                        compact_out[at] = expected[at];
                        const begin: usize = @intCast(offsets[row]);
                        const end: usize = @intCast(offsets[row + 1]);
                        for (begin..end) |term| {
                            const x = input[@as(usize, indices[term]) * width + lane];
                            const w = weights[term];
                            expected[at] = if (fused) @mulAdd(f64, w, x, expected[at]) else expected[at] + w * x;
                        }
                    }
                }
                const arithmetic: panels.Arithmetic = if (fused) .fused else .separate;
                try adapter.applyPrepared(&ctx, .{ .width = width, .input = input, .output = run_out, .arithmetic = arithmetic }, handle, &report, .{});
                try expect(report.provider.callbacks_completed == 3 and fixture.live == 2);
                try adapter.applyPrepared(&ctx, .{ .width = width, .input = input, .output = compact_out, .arithmetic = arithmetic }, compact, &report, .{});
                for (expected, run_out, compact_out) |want, run, raw| {
                    try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(run)));
                    try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(raw)));
                }
                try expect(run_storage[0] == -99 and run_storage[nr * width + 1] == -99);
            }
        }
    }
    // W8 combined stencil, scatter, Chebyshev recurrence and weighted
    // series uses the same continuation path as compact CSR.
    const width = 8;
    const spec: panels.Stencil = .{
        .shape = .{ nr, 1, 1 },
        .order = 1,
        .offsets = .{ &.{ 1, 5, 1, -1, 1, -1, 1, -1, 1, -1, -5, -1 }, &.{ 0, 0 }, &.{ 0, 0 } },
        .coefficients = &.{ 0, 0, 0, 0, 0, 0 },
        .diagonal = &.{ 2, 2, 2, 2, 2, 2 },
        .correction = &.{ 0, 0, 0, 0, 0, 0 },
        .divisor = 1,
    };
    var wave: [nr * width]f64 = undefined;
    var previous: [nr * width]f64 = undefined;
    var run_wide: [nr * width]f64 = undefined;
    var compact_wide: [nr * width]f64 = undefined;
    var run_series: [nr * width]f64 = undefined;
    var compact_series: [nr * width]f64 = undefined;
    const coefficients = input_storage[1..][0 .. ni * width];
    for (&wave, &previous, 0..) |*x, *old, i| {
        x.* = (@as(f64, @floatFromInt(i % 11)) - 5) / 9;
        old.* = (@as(f64, @floatFromInt(i % 7)) - 3) / 11;
    }
    for (coefficients, 0..) |*x, i| x.* = (@as(f64, @floatFromInt(i % 13)) - 6) / 7;
    for ([_]panels.Arithmetic{ .fused, .separate }) |arithmetic| {
        @memset(&run_series, 2);
        @memset(&compact_series, 2);
        @memset(&run_wide, 1);
        @memset(&compact_wide, 1);
        try adapter.applyStencilPrepared(&ctx, .{ .input = &wave, .output = &run_wide, .width = width, .arithmetic = arithmetic }, .{
            .spec = spec,
            .handle = handle,
            .coefficients = coefficients,
            .step = .{ .previous = &previous, .series = &run_series, .weight = 0.25 },
        }, &report, .{});
        try adapter.applyStencilPrepared(&ctx, .{ .input = &wave, .output = &compact_wide, .width = width, .arithmetic = arithmetic }, .{
            .spec = spec,
            .handle = compact,
            .coefficients = coefficients,
            .step = .{ .previous = &previous, .series = &compact_series, .weight = 0.25 },
        }, &report, .{});
        for (run_wide, compact_wide, run_series, compact_series) |x, y, a, b| {
            try std.testing.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
            try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
        }
    }
    // Every borrowed backing must be protected from writable panels and
    // from faulted providers returning aliasing batch scratch.
    const source_before = index_offsets;
    const runs = fixture.runs;
    const input = input_storage[1..][0..ni];
    const output_aliases = [_][]f64{
        std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(offsets[0..nr])),
        std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(index_offsets[0..nr])),
        std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(tokens[0 .. 2 * nr])),
        weights[0..nr],
    };
    for (output_aliases) |out| {
        try fail(error.Aliasing, adapter.applyPrepared(&ctx, .{ .width = 1, .input = input, .output = out, .arithmetic = .separate }, handle, &report, .{}));
    }
    try expect(fixture.runs == runs);
    try std.testing.expectEqualSlices(u64, &source_before, &index_offsets);
    fixture.reject = true;
    const out = run_storage[1..][0..nr];
    @memset(out, 7);
    try fail(error.ProviderRejected, adapter.applyPrepared(&ctx, .{ .width = 1, .input = input, .output = out, .arithmetic = .separate }, handle, &report, .{}));
    for (out) |x| try expect(x == 7);
    fixture.reject = false;
    try adapter.releaseRows(&ctx, compact, &report, .{});
    _ = ctx.requestClose();
    try expect(ctx.tryProgressClose(&report) == .waiting_resources);
    try adapter.releaseRows(&ctx, handle, &report, .{});
    try expect(ctx.tryProgressClose(&report) == .closed and fixture.live == 0);
}

test "borrowed run CSR excludes the complete index offset array from provider scratch" {
    const adapter = core.native_real_panels.adapter;
    const fail = std.testing.expectError;
    const expect = std.testing.expect;
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var ctx = E.Context.initResources(fixture.port());
    fixture.context = &ctx;
    var report: E.CallReport = .{};
    var arena: [4096]u8 align(64) = @splat(0);
    const index_offsets = std.mem.bytesAsSlice(u64, arena[0..16]);
    @memcpy(index_offsets, &[_]u64{ 0, 1 });
    const saved = arena;
    const source: @typeInfo(@TypeOf(adapter.prepareBorrowedRunRows)).@"fn".param_types[2].? = .{ .offsets = &[_]u64{ 0, 8 }, .index_offsets = index_offsets, .indices = &[_]u32{0}, .weights = &[_]f64{ 1, 1, 1, 1, 1, 1, 1, 1 } };
    fixture.scratch_backing = &arena;
    try fail(error.InvalidProvider, adapter.prepareBorrowedRunRows(&ctx, 8, source, &report, .{}));
    try expect(fixture.live == 0 and fixture.runs == 0);
    try std.testing.expectEqualSlices(u8, &saved, &arena);
    fixture.scratch_backing = null;
    const handle = try adapter.prepareBorrowedRunRows(&ctx, 8, source, &report, .{});
    fixture.scratch_backing = &arena;
    var output = [_]f64{17};
    try fail(error.InvalidProvider, adapter.applyPrepared(&ctx, .{ .width = 1, .input = &[_]f64{ 2, 2, 2, 2, 2, 2, 2, 2 }, .output = &output, .arithmetic = .fused }, handle, &report, .{}));
    try expect(fixture.live == 1 and fixture.runs == 0 and output[0] == 17);
    try std.testing.expectEqualSlices(u8, &saved, &arena);
    fixture.scratch_backing = null;
    try adapter.releaseRows(&ctx, handle, &report, .{});
    _ = ctx.requestClose();
    try expect(ctx.tryProgressClose(&report) == .closed and fixture.live == 0);
}

test "QL parallel phases own RHS panels, preserve order and stage rejected results" {
    const n = 73;
    const size = n * n;
    var fixture: Fixture = .{ .allocator = std.testing.allocator };
    var port = fixture.port();
    port.parallel_limit = 3;
    var context = E.Context.initResources(port);
    fixture.context = &context;
    var report: E.CallReport = .{};
    var op = try context.begin();
    defer {
        op.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("unreleased certificate");
    }

    var h: [size]f64 = @splat(0x1p-9);
    var s: [size]f64 = @splat(0x1p-10);
    for (0..n) |i| {
        h[i * n + i] += 1.0 + @as(f64, @floatFromInt(i)) * 0x1p-6;
        s[i * n + i] += 1.0 + @as(f64, @floatFromInt(i % 3)) * 0x1p-4;
    }
    var values: [n]f64 = undefined;
    var vectors: [size]f64 = undefined;
    const args = G.Arguments{
        .h = .{ .values = &h, .row_count = n, .column_count = n, .leading_dimension = n },
        .s = .{ .values = &s, .row_count = n, .column_count = n, .leading_dimension = n },
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = n, .column_count = n, .leading_dimension = n },
    };
    const baseline = try G.solveAdmittedQl(&op, args, null, &report);
    try std.testing.expectEqual(G.Status.converged, baseline.status);
    try std.testing.expectEqual(@as(usize, 0), fixture.runs);
    const reference_values = values;
    const reference_vectors = vectors;
    const serial_bytes = fixture.last_bytes;
    try std.testing.expectEqual(try G.workspaceBytes(n), serial_bytes);
    for ([_]bool{ true, false }) |reverse| {
        @memset(&values, -17);
        @memset(&vectors, -18);
        fixture.reverse_tasks = reverse;
        const runs = fixture.runs;
        const allocations_before = fixture.allocations;
        const attempt = try G.solveAdmittedQlParallel(&op, args, null, &report);
        try std.testing.expectEqual(G.Status.converged, attempt.status);
        try std.testing.expectEqual(baseline.iterations, attempt.iterations);
        try std.testing.expectEqual(E.SubmissionState.quiescent, report.provider.state);
        try std.testing.expectEqual(@as(usize, 3), fixture.last_tasks);
        try std.testing.expectEqual(runs + 4, fixture.runs);
        try std.testing.expectEqual(allocations_before + 1, fixture.allocations);
        try std.testing.expectEqual(@as(u64, 12), report.provider.callbacks_started);
        try std.testing.expectEqual(report.provider.callbacks_started, report.provider.callbacks_completed);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&reference_values), std.mem.asBytes(&values));
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&reference_vectors), std.mem.asBytes(&vectors));
        try std.testing.expectEqual(@as(usize, 0), fixture.live);
    }
    @memset(&values, -17);
    @memset(&vectors, -18);
    // A rejected later phase leaves preceding callbacks quiescent.
    for (0..4) |phase| {
        const runs = fixture.runs;
        const allocations_before = fixture.allocations;
        fixture.reject_run = runs + phase + 1;
        try std.testing.expectError(error.ProviderRejected, G.solveAdmittedQlParallel(&op, args, null, &report));
        try std.testing.expectEqual(if (phase == 0) E.SubmissionState.rejected else .quiescent, report.provider.state);
        try std.testing.expectEqual(@as(u64, 3 * phase), report.provider.callbacks_started);
        try std.testing.expectEqual(report.provider.callbacks_started, report.provider.callbacks_completed);
        try std.testing.expectEqual(@as(i32, -27181), report.provider.returned_status);
        try std.testing.expectEqual(E.OutputState.unchanged, report.output);
        try std.testing.expectEqual(runs + phase + 1, fixture.runs);
        try std.testing.expectEqual(allocations_before + 1, fixture.allocations);
        try std.testing.expect(std.mem.allEqual(f64, &values, -17) and std.mem.allEqual(f64, &vectors, -18));
        try std.testing.expectEqual(@as(usize, 0), fixture.live);
    }
    fixture.reject_run = null;
    // A callback may fail after one worker has touched only private staging.
    for (0..4) |phase| {
        const runs = fixture.runs;
        fixture.callback_failure_run = runs + phase + 1;
        try std.testing.expectError(error.ProviderCallbackFailed, G.solveAdmittedQlParallel(&op, args, null, &report));
        try std.testing.expectEqual(E.SubmissionState.quiescent, report.provider.state);
        try std.testing.expectEqual(@as(u64, 3 * phase + 1), report.provider.callbacks_started);
        try std.testing.expectEqual(report.provider.callbacks_started, report.provider.callbacks_completed);
        try std.testing.expectEqual(@as(i32, -27182), report.provider.callback_status);
        try std.testing.expectEqual(E.OutputState.unchanged, report.output);
        try std.testing.expectEqual(runs + phase + 1, fixture.runs);
        try std.testing.expect(std.mem.allEqual(f64, &values, -17) and std.mem.allEqual(f64, &vectors, -18));
        try std.testing.expectEqual(@as(usize, 0), fixture.live);
    }
    fixture.callback_failure_run = null;
    const allocations = fixture.allocations;
    const parallel_bytes = fixture.last_bytes;
    try std.testing.expect(parallel_bytes > serial_bytes);
    const runs = fixture.runs;
    fixture.budget = serial_bytes;
    try std.testing.expectError(error.ResourceBudgetExceeded, G.solveAdmittedQlParallel(&op, args, null, &report));
    fixture.budget = parallel_bytes - 1;
    try std.testing.expectError(error.ResourceBudgetExceeded, G.solveAdmittedQlParallel(&op, args, null, &report));
    try std.testing.expect(std.mem.allEqual(f64, &values, -17) and std.mem.allEqual(f64, &vectors, -18));
    try std.testing.expectEqual(allocations + 2, fixture.allocations);
    try std.testing.expectEqual(runs, fixture.runs);
    fixture.budget = parallel_bytes;
    const recovered = try G.solveAdmittedQlParallel(&op, args, null, &report);
    try std.testing.expectEqual(G.Status.converged, recovered.status);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&reference_vectors), std.mem.asBytes(&vectors));
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    try checkParallelReplay();
}

// Exercise the production owner with enough rows to submit both replay
// phases. This explicitly sequential, reverse-order fixture permits no
// inter-task waiting and injects failure at the first replay submission.
fn checkParallelReplay() !void {
    const n = 257;
    const ld = n + 3;
    const size = n * n;
    const alloc = std.testing.allocator;
    var fixture: Fixture = .{ .allocator = alloc, .reverse_tasks = true };
    var port = fixture.port();
    port.parallel_limit = 3;
    var context = E.Context.initResources(port);
    fixture.context = &context;
    var report: E.CallReport = .{};
    var op = try context.begin();
    defer {
        op.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("unreleased replay lease");
    }
    const h = try alloc.alloc(f64, size);
    defer alloc.free(h);
    const s = try alloc.alloc(f64, size);
    defer alloc.free(s);
    const values = try alloc.alloc(f64, n + 2);
    defer alloc.free(values);
    const vectors = try alloc.alloc(f64, ld * n);
    defer alloc.free(vectors);
    const reference_values = try alloc.alloc(f64, values.len);
    defer alloc.free(reference_values);
    const reference_vectors = try alloc.alloc(f64, vectors.len);
    defer alloc.free(reference_vectors);

    @memset(h, 0x1p-8);
    @memset(s, 0);
    for (0..n) |i| {
        h[i * n + i] += 1 + @as(f64, @floatFromInt(i)) * 0x1p-5;
        s[i * n + i] = 1;
    }
    @memset(values, -17);
    @memset(vectors, -18);
    const args = G.Arguments{
        .h = .{ .values = h, .row_count = n, .column_count = n, .leading_dimension = n },
        .s = .{ .values = s, .row_count = n, .column_count = n, .leading_dimension = n },
        .eigenvalues = values,
        .coefficients = .{ .values = vectors, .row_count = n, .column_count = n, .leading_dimension = ld },
    };
    const baseline = try G.solveAdmittedQl(&op, args, null, &report);
    try std.testing.expectEqual(G.Status.converged, baseline.status);
    try std.testing.expectEqual(@as(usize, 0), fixture.runs);
    @memcpy(reference_values, values);
    @memcpy(reference_vectors, vectors);
    @memset(values, -17);
    @memset(vectors, -18);

    const allocations = fixture.allocations;
    const result = try G.solveAdmittedQlParallel(&op, args, null, &report);
    try std.testing.expectEqual(G.Status.converged, result.status);
    try std.testing.expectEqual(baseline.iterations, result.iterations);
    try std.testing.expect(fixture.runs > 4);
    try std.testing.expect(fixture.runs <= 4 + result.iterations + n);
    try std.testing.expectEqual(allocations + 1, fixture.allocations);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
    try std.testing.expectEqual(E.SubmissionState.quiescent, report.provider.state);
    try std.testing.expectEqual(@as(u64, fixture.runs * 3), report.provider.callbacks_started);
    try std.testing.expectEqual(report.provider.callbacks_started, report.provider.callbacks_completed);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(reference_values), std.mem.sliceAsBytes(values));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(reference_vectors), std.mem.sliceAsBytes(vectors));

    // Both triangular batches have already completed before the Givens
    // stage. Confirm that a rejected replay and a partially executed replay
    // terminate the sequence with original diagnostics and untouched output.
    for ([_]bool{ false, true }) |after_callback| {
        @memset(values, -17);
        @memset(vectors, -18);
        const before = fixture.runs;
        if (after_callback)
            fixture.callback_failure_run = before + 3
        else
            fixture.reject_run = before + 3;
        try std.testing.expectError(
            if (after_callback) error.ProviderCallbackFailed else error.ProviderRejected,
            G.solveAdmittedQlParallel(&op, args, null, &report),
        );
        try std.testing.expectEqual(before + 3, fixture.runs);
        try std.testing.expectEqual(E.OutputState.unchanged, report.output);
        try std.testing.expectEqual(E.SubmissionState.quiescent, report.provider.state);
        try std.testing.expectEqual(@as(u64, 6) + @as(u64, @intFromBool(after_callback)), report.provider.callbacks_started);
        try std.testing.expectEqual(report.provider.callbacks_started, report.provider.callbacks_completed);
        try std.testing.expectEqual(@as(i32, if (after_callback) -27182 else -27181), report.provider.returned_status);
        try std.testing.expect(std.mem.allEqual(f64, values, -17) and std.mem.allEqual(f64, vectors, -18));
        try std.testing.expectEqual(@as(usize, 0), fixture.live);
        fixture.reject_run = null;
        fixture.callback_failure_run = null;
    }
    const recovered = try G.solveAdmittedQlParallel(&op, args, null, &report);
    try std.testing.expectEqual(G.Status.converged, recovered.status);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(reference_vectors), std.mem.sliceAsBytes(vectors));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(reference_values), std.mem.sliceAsBytes(values));
}

test "QL panel proof checks the tail column against every preceding panel" {
    const n = 65;
    const size = n * n;
    var fixture: Fixture = .{ .allocator = std.testing.allocator, .reverse_tasks = true };
    var port = fixture.port();
    port.parallel_limit = 3;
    var context = E.Context.initResources(port);
    fixture.context = &context;
    var report: E.CallReport = .{};
    var op = try context.begin();
    defer {
        op.end();
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("unreleased certificate");
    }

    var identity: [size]f64 = @splat(0);
    for (0..n) |i| identity[i * n + i] = 1;
    var vectors = identity;
    var values: [n]f64 = @splat(1);
    const args = G.Arguments{
        .h = .{ .values = &identity, .row_count = n, .column_count = n, .leading_dimension = n },
        .s = .{ .values = &identity, .row_count = n, .column_count = n, .leading_dimension = n },
        .eigenvalues = &values,
        .coefficients = .{ .values = &vectors, .row_count = n, .column_count = n, .leading_dimension = n },
    };
    var sy: [size]f64 = undefined;
    var bounds: [size]f64 = undefined;
    var terms: [size]f64 = undefined;
    for (0..3) |pass| {
        @memset(&terms, std.math.nan(f64));
        var batch = try E.admittedResources(&op).acquireBatch(G.testing.ParallelTask, 3, f128, 1, &report);
        defer batch.release(&report);
        switch (pass) {
            0 => {},
            1 => {
                // Duplicate the first vector in the one-column final panel.
                // Unit column norms and zero eigen residuals cannot detect it.
                vectors[size - 1] = 0;
                vectors[size - n] = 1;
            },
            2 => {
                // Perfect Gram matrix, wrong last eigenpair.
                vectors = identity;
                values[n - 1] = 2;
            },
            else => unreachable,
        }
        const good = try G.testing.parallel(args, &values, &vectors, &sy, &bounds, &terms, &batch, &report);
        try std.testing.expectEqual(pass == 0, good);
    }
    try std.testing.expectEqual(@as(usize, 3), fixture.runs);
    try std.testing.expectEqual(@as(usize, 0), fixture.live);
}

test "buffered Givens chains pack overlapping row strips in original arithmetic order" {
    try core.internal.numerics.TridiagonalEigen.checkBufferedGivensChainsForTest();
}
