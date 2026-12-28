// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Local original-Heteris numerical/ownership evidence; no cluster qualification.
const std = @import("std");
const native = @import("zynum-core").native;
const grid_solve = @import("zynum-core").native_grid_solve;
const execution = @import("zynum-execution");
const c = @import("heteris-provider-c");
const resource_adapter = @import("zynum-resource-heteris");
const tn_reference = @import("gemm-test-reference").referenceGemmTransposedA;
const Mode = enum { normal, budget, oom, reject, callback_error };
var mode: Mode = .normal;
var original: c.heteris_runtime_provider_api_v1 = undefined;
var allocations: usize = 0;
var submissions: usize = 0;
var callbacks: std.atomic.Value(usize) = .init(0);
var caller: std.Thread.Id = undefined;
const BulkFailure = enum { none, reject, execution, callback };
var fail_allocation: usize = 0;
var allocation_status: i32 = 0;
var fail_submission: usize = 0;
var bulk_failure: BulkFailure = .none;
var live_scratch: usize = 0;
var scratch_alias: ?[]u8 = null;
var bulk_results: [2]c.heteris_rp_bulk_result_v1 = undefined;
var bulk_statuses: [2]i32 = undefined;
var close_after_packing: ?*execution.Context = null;
var close_was_busy: bool = false;
var second_phase_admitted: bool = false;
var grid_close_during: ?*execution.Context = null;
var close_during_expected_leases: usize = 0;
var grid_close_during_busy: std.atomic.Value(bool) = .init(false);
fn allocate(token: c.heteris_rp_token, bytes: u64, alignment: u64, out: [*c]c.heteris_rp_scratch_v1) callconv(.c) i32 {
    allocations += 1;
    if (mode == .budget) return c.HETERIS_BUDGET_EXCEEDED;
    if (mode == .oom) return c.HETERIS_OUT_OF_MEMORY;
    if (allocations == fail_allocation) return allocation_status;
    const status = original.scratch_allocate.?(token, bytes, alignment, out);
    if (status == 0) {
        live_scratch += 1;
        // Simulate reuse before substituting any caller-owned alias. All-ones
        // is a quiet NaN in both binary32 and binary64.
        if (bytes != 0) {
            const scratch: [*]u8 = @ptrCast(out[0].data.?);
            @memset(scratch[0..@intCast(bytes)], 0xff);
        }
        if (scratch_alias) |alias| {
            if (bytes > alias.len or @intFromPtr(alias.ptr) % alignment != 0) @panic("invalid alias fixture");
            out[0].data = alias.ptr;
        }
    }
    return status;
}
fn releaseScratch(token: c.heteris_rp_token) callconv(.c) i32 {
    const status = original.scratch_release.?(token);
    if (status == 0) live_scratch -= 1;
    return status;
}
const Forward = struct { callback: c.heteris_rp_cpu_range_fn, data: ?*anyopaque, submission: usize };
fn callback(data: ?*anyopaque, begin: u64, end: u64) callconv(.c) i32 {
    if (std.Thread.getCurrentId() == caller) @panic("mathematics ran on submitting caller");
    const forward: *const Forward = @ptrCast(@alignCast(data.?));
    _ = callbacks.fetchAdd(1, .monotonic);
    if (grid_close_during) |context| {
        _ = context.requestClose();
        var report: execution.CallReport = .{};
        if (context.tryProgressClose(&report) == .busy and context.snapshot().active_operations == 1)
            grid_close_during_busy.store(true, .release);
    }
    const status = forward.callback.?(forward.data, begin, end);
    return if (status == 0 and (mode == .callback_error or (forward.submission == fail_submission and bulk_failure == .callback))) -1903 else status;
}
fn submit(token: c.heteris_rp_token, begin: u64, end: u64, grain: u64, limit: u32, task_fn: c.heteris_rp_cpu_range_fn, data: ?*anyopaque, out: [*c]c.heteris_rp_bulk_result_v1) callconv(.c) i32 {
    submissions += 1;
    if (grid_close_during) |context| {
        const snapshot = context.snapshot();
        if (snapshot.active_operations != 1 or snapshot.resource_pins != close_during_expected_leases or live_scratch != close_during_expected_leases)
            @panic("expected one admission and the operation-specific live leases");
    }
    if (mode == .reject or (submissions == fail_submission and bulk_failure == .reject)) {
        out[0] = .{ .abi_version = 1, .struct_size = @sizeOf(c.heteris_rp_bulk_result_v1), .state = c.HETERIS_RP_REJECTED, .reserved = 0, .execution_status = -778, .callback_status = 0, .callbacks_started = 0, .callbacks_completed = 0 };
        if (submissions <= 2) {
            bulk_results[submissions - 1] = out[0];
            bulk_statuses[submissions - 1] = -778;
        }
        return -778;
    }
    if (submissions == 2) if (close_after_packing) |context| {
        const snapshot = context.snapshot();
        second_phase_admitted = snapshot.active_operations == 1 and snapshot.resource_pins == 1 and live_scratch == 1;
    };
    var forward: Forward = .{ .callback = task_fn, .data = data, .submission = submissions };
    var status = original.cpu_bulk_sync.?(token, begin, end, grain, limit, callback, &forward, out);
    if (submissions == fail_submission and bulk_failure == .execution) {
        out[0].execution_status = -1904;
        status = -1904;
    }
    if (submissions <= 2) {
        bulk_results[submissions - 1] = out[0];
        bulk_statuses[submissions - 1] = status;
    }
    if (submissions == 1) if (close_after_packing) |context| {
        _ = context.requestClose();
        var report: execution.CallReport = .{};
        const snapshot = context.snapshot();
        close_was_busy = context.tryProgressClose(&report) == .busy and
            snapshot.active_operations == 1 and snapshot.resource_pins == 1 and live_scratch == 1;
    };
    return status;
}
const Fixture = struct {
    root: c.heteris_rp_token = undefined,
    source: c.heteris_runtime_provider_v1 = undefined,
    api: c.heteris_runtime_provider_api_v1 = undefined,
    context: execution.Context = undefined,
    binding: resource_adapter.Binding = undefined,
    report: execution.CallReport = .{},
    fn init(self: *@This(), limit: u32) !void {
        mode = .normal;
        allocations = 0;
        submissions = 0;
        callbacks.store(0, .monotonic);
        caller = std.Thread.getCurrentId();
        fail_allocation = 0;
        allocation_status = 0;
        fail_submission = 0;
        bulk_failure = .none;
        live_scratch = 0;
        scratch_alias = null;
        close_after_packing = null;
        close_was_busy = false;
        second_phase_admitted = false;
        grid_close_during = null;
        close_during_expected_leases = 0;
        grid_close_during_busy.store(false, .monotonic);
        const desc: c.heteris_rp_cpu_create_desc_v1 = .{ .abi_version = 1, .struct_size = @sizeOf(c.heteris_rp_cpu_create_desc_v1), .compute_workers = 2, .managed_thread_limit = 3, .max_tasks = 16, .max_dependencies = 8, .host_bytes_limit = 4 * 1024 * 1024, .task_scratch_bytes_limit = 0, .reserved = .{ 0, 0 } };
        try std.testing.expectEqual(@as(i32, 0), c.heteris_cpu_runtime_create_v1(&desc, &self.root));
        try std.testing.expectEqual(@as(i32, 0), c.heteris_cpu_runtime_export_provider_v1(self.root, &self.source));
        original = self.source.api[0];
        self.api = original;
        self.api.scratch_allocate = allocate;
        self.api.scratch_release = releaseScratch;
        self.api.cpu_bulk_sync = submit;
        self.source.api = &self.api;
        self.binding = try resource_adapter.Binding.init(&self.source, .{ .max_parallel_tasks = limit }, &self.report);
        self.context = execution.Context.initResources(self.binding.port());
    }
    fn deinit(self: *@This()) void {
        if (live_scratch != 0) @panic("native math scratch leak");
        _ = self.context.requestClose();
        if (self.context.tryProgressClose(&self.report) != .closed) @panic("native math leaked admission or scratch");
        if (original.provider_release.?(self.source.provider) != 0) @panic("provider reference leak");
        if (c.heteris_cpu_runtime_destroy_v1(self.root) != 0) @panic("runtime resource leak");
    }
};
fn args(a: []const f64, b: []const f64, output: []f64, m: i32, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32, alpha: f64, beta: f64) native.MatrixProductF64 {
    return .{
        .left_matrix = .{ .values = a, .row_count = m, .column_count = k, .leading_dimension = lda },
        .right_matrix = .{ .values = b, .row_count = k, .column_count = n, .leading_dimension = ldb },
        .result_matrix = .{ .values = output, .row_count = m, .column_count = n, .leading_dimension = ldc },
        .product_scale = alpha,
        .result_scale = beta,
    };
}

test "native original generic GEMM covers padded row-column partitions and single-task execution" {
    const shapes = [_][3]usize{
        .{ 1, 1, 1 },    .{ 1, 9, 19 },   .{ 9, 1, 19 },      .{ 7, 9, 5 },
        .{ 33, 17, 19 }, .{ 35, 17, 17 }, .{ 17, 2048, 128 }, .{ 34, 2048, 256 },
    };
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        for (shapes) |shape| {
            const m, const n, const k = shape;
            const lda = m + 2;
            const ldb = k + 3;
            const ldc = m + 4;
            const a = try std.testing.allocator.alloc(f64, lda * k);
            defer std.testing.allocator.free(a);
            const b = try std.testing.allocator.alloc(f64, ldb * n);
            defer std.testing.allocator.free(b);
            const output = try std.testing.allocator.alloc(f64, ldc * n);
            defer std.testing.allocator.free(output);
            for (a, 0..) |*value, i| value.* = @as(f64, @floatFromInt(i % 7)) - 3;
            for (b, 0..) |*value, i| value.* = @as(f64, @floatFromInt(i % 5)) - 2;
            @memset(output, 7);
            try native.matrixMultiplyF64NN(&fixture.context, args(a, b, output, @intCast(m), @intCast(n), @intCast(k), @intCast(lda), @intCast(ldb), @intCast(ldc), 1.5, -0.25), &fixture.report);
            try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
            for (0..n) |j| {
                for (0..m) |i| {
                    var sum: f64 = 0;
                    for (0..k) |q| sum += a[i + q * lda] * b[q + j * ldb];
                    try std.testing.expectEqual(1.5 * sum - 0.25 * 7, output[i + j * ldc]);
                }
                for (m..ldc) |i| try std.testing.expectEqual(@as(f64, 7), output[i + j * ldc]);
            }
        }
        try std.testing.expectEqual(@as(usize, shapes.len), submissions);
        try std.testing.expectEqual(@as(usize, shapes.len), allocations);
        try std.testing.expect(callbacks.load(.monotonic) >= shapes.len);
    }
}

test "scaling-only and beta-zero paths use provider and do not read empty operands or NaN output" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    var output = [_]f64{ std.math.nan(f64), std.math.nan(f64), 99, std.math.nan(f64), std.math.nan(f64), 99 };
    try native.matrixMultiplyF64NN(&fixture.context, args(&.{}, &.{}, &output, 2, 2, 0, 2, 0, 3, 1, 0), &fixture.report);
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 99, 0, 0, 99 }, &output);
    const nan: [4]f64 = @splat(std.math.nan(f64));
    output = .{ 2, 3, 99, 4, 5, 99 };
    try native.matrixMultiplyF64NN(&fixture.context, args(&nan, &nan, &output, 2, 2, 2, 2, 2, 3, 0, 2), &fixture.report);
    try std.testing.expectEqualSlices(f64, &.{ 4, 6, 99, 8, 10, 99 }, &output);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try std.testing.expectEqual(@as(usize, 2), allocations);
    var singleton = [_]f64{std.math.nan(f64)};
    try native.matrixMultiplyF64NN(&fixture.context, args(&.{2}, &.{3}, &singleton, 1, 1, 1, 1, 1, 1, 1, 0), &fixture.report);
    try std.testing.expectEqual(@as(f64, 6), singleton[0]);
}

test "scratch failures and rejected submissions leave output unchanged without replay" {
    const Failure = enum { budget, out_of_memory, reject };
    for ([_]Failure{ .budget, .out_of_memory, .reject }) |failure| {
        var fixture: Fixture = .{};
        try fixture.init(2);
        defer fixture.deinit();
        mode = switch (failure) {
            .budget => .budget,
            .out_of_memory => .normal,
            .reject => .reject,
        };
        if (failure == .out_of_memory) {
            fail_allocation = 1;
            allocation_status = c.HETERIS_OUT_OF_MEMORY;
        }
        var output = [_]f64{ 7, 7, 7, 7 };
        const input = [_]f64{ 1, 2, 3, 4 };
        const expected: native.NativeError = switch (failure) {
            .budget => error.ResourceBudgetExceeded,
            .out_of_memory => error.OutOfMemory,
            .reject => error.ProviderRejected,
        };
        try std.testing.expectError(expected, native.matrixMultiplyF64NN(&fixture.context, args(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report));
        try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &output);
        try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
        try std.testing.expectEqual(@as(usize, if (failure == .reject) 1 else 0), submissions);
        try std.testing.expectEqual(@as(usize, 0), callbacks.load(.monotonic));
        if (failure == .reject) {
            try expectBulkDiagnostic(fixture.report, 1);
        } else {
            const status = if (failure == .budget) c.HETERIS_BUDGET_EXCEEDED else c.HETERIS_OUT_OF_MEMORY;
            try std.testing.expectEqualDeep(execution.CallReport{ .provider = .{ .stage = .scratch_allocate, .returned_status = status } }, fixture.report);
        }
        // A later independent request succeeds on the same Runtime after all
        // failed-call leases are freed. It is not an automatic retry.
        try std.testing.expectEqual(@as(usize, 1), allocations);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        mode = .normal;
        fail_allocation = 0;
        try native.matrixMultiplyF64NN(&fixture.context, args(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report);
        try std.testing.expectEqualSlices(f64, &.{ 14, 17, 22, 29 }, &output);
    }
}

test "real-worker callback failure is quiescent partial-invalid and never replays completed tiles" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    mode = .callback_error;
    close_after_packing = &fixture.context;
    var output = [_]f64{ 7, 7, 7, 7 };
    const input = [_]f64{ 1, 2, 3, 4 };
    try std.testing.expectError(error.ProviderCallbackFailed, native.matrixMultiplyF64NN(&fixture.context, args(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report));
    try std.testing.expectEqual(execution.OutputState.partial_or_invalid, fixture.report.output);
    try std.testing.expectEqual(execution.SubmissionState.quiescent, fixture.report.provider.state);
    try std.testing.expectEqual(@as(i32, -1903), fixture.report.provider.callback_status);
    try std.testing.expectEqual(@as(usize, 1), submissions);
    const expected = [_]f64{ 14, 17, 22, 29 };
    for (output, expected) |value, full| try std.testing.expect(value == 7 or value == full);
    try std.testing.expect(callbacks.load(.monotonic) > 0);
    try std.testing.expectEqual(@as(usize, 1), allocations);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expect(close_was_busy);
}

test "invalid and empty views never allocate or submit; closing Context rejects valid work" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var output = [_]f64{ 7, 7, 7, 7 };
    const input = [_]f64{ 1, 2, 3, 4 };
    var request = args(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 0);
    request.left_matrix.values = input[0..3];
    try std.testing.expectError(error.BufferTooSmall, native.matrixMultiplyF64NN(&fixture.context, request, &fixture.report));
    request.left_matrix.values = &output;
    try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64NN(&fixture.context, request, &fixture.report));
    request.left_matrix.values = &input;
    request.left_matrix.operation = .transposed;
    try std.testing.expectError(error.Unsupported, native.matrixMultiplyF64NN(&fixture.context, request, &fixture.report));
    request.left_matrix.operation = .normal;
    request.right_matrix.row_count = 1;
    try std.testing.expectError(error.DimensionMismatch, native.matrixMultiplyF64NN(&fixture.context, request, &fixture.report));
    try native.matrixMultiplyF64NN(&fixture.context, args(&.{}, &input, output[0..0], 0, 2, 2, 0, 2, 0, 1, 0), &fixture.report);
    try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
    try std.testing.expectEqual(@as(usize, 0), allocations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
    _ = fixture.context.requestClose();
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64NN(&fixture.context, args(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 0), &fixture.report));
    try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &output);
}

fn tnArgs(a: []const f64, b: []const f64, output: []f64, m: i32, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32, alpha: f64, beta: f64) native.MatrixProductF64 {
    var result = args(a, b, output, m, n, k, lda, ldb, ldc, alpha, beta);
    result.left_matrix.row_count = k;
    result.left_matrix.column_count = m;
    result.left_matrix.operation = .transposed;
    return result;
}
fn expectBulkDiagnostic(report: execution.CallReport, phase: usize) !void {
    const result = bulk_results[phase - 1];
    try std.testing.expectEqual(execution.ResourceStage.submit, report.provider.stage);
    try std.testing.expectEqual(bulk_statuses[phase - 1], report.provider.returned_status);
    try std.testing.expectEqual(result.execution_status, report.provider.execution_status);
    try std.testing.expectEqual(result.callback_status, report.provider.callback_status);
    try std.testing.expectEqual(@as(i32, 0), report.provider.cleanup_status);
    try std.testing.expectEqual(result.callbacks_started, report.provider.callbacks_started);
    try std.testing.expectEqual(result.callbacks_completed, report.provider.callbacks_completed);
    try std.testing.expectEqual(if (result.state == c.HETERIS_RP_REJECTED) execution.SubmissionState.rejected else execution.SubmissionState.quiescent, report.provider.state);
}
fn sampleTN(row: usize, column: usize, salt: usize) f64 {
    const raw = ((row + 1) * (salt + 3) + (column + 1) * (salt + 7)) % 29;
    return (@as(f64, @floatFromInt(raw)) - 14.0) / 9.0;
}
fn expectTNCase(fixture: *Fixture, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, alpha: f64, beta: f64) !void {
    const allocator = std.testing.allocator;
    const a = try allocator.alloc(f64, lda * m);
    defer allocator.free(a);
    const b = try allocator.alloc(f64, ldb * n);
    defer allocator.free(b);
    const output = try allocator.alloc(f64, ldc * n);
    defer allocator.free(output);
    const expected = try allocator.alloc(f64, ldc * n);
    defer allocator.free(expected);
    @memset(a, -999);
    @memset(b, -999);
    @memset(output, -999);
    for (0..m) |i| for (0..k) |q| {
        a[q + i * lda] = sampleTN(q, i, 23);
    };
    for (0..n) |j| {
        for (0..k) |q| b[q + j * ldb] = sampleTN(q, j, 29);
        for (0..m) |i| output[i + j * ldc] = sampleTN(i, j, 31);
    }
    @memcpy(expected, output);
    tn_reference(f64, false, m, n, k, alpha, a, @intCast(lda), b, @intCast(ldb), beta, expected, @intCast(ldc));
    const before = submissions;
    try native.matrixMultiplyF64TN(&fixture.context, tnArgs(a, b, output, @intCast(m), @intCast(n), @intCast(k), @intCast(lda), @intCast(ldb), @intCast(ldc), alpha, beta), &fixture.report);
    try std.testing.expectEqual(@as(usize, if (k == 0 or alpha == 0 or m * k <= 256) 1 else 2), submissions - before);
    try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
    for (0..n) |j| for (0..ldc) |i| {
        const index = i + j * ldc;
        if (i < m) try std.testing.expectApproxEqAbs(expected[index], output[index], 1e-10) else try std.testing.expectEqual(expected[index], output[index]);
    };
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
}

test "native TN reuses original Fortran oracle across padded tails large K and tiled packing" {
    const cases = [_][6]usize{
        .{ 1, 1, 1, 3, 4, 5 },
        .{ 1, 9, 19, 23, 25, 5 },
        .{ 9, 1, 19, 23, 25, 13 },
        .{ 5, 7, 3, 5, 5, 11 },
        .{ 15, 5, 17, 20, 21, 19 },
        .{ 16, 5, 16, 19, 20, 19 },
        .{ 1, 5, 257, 260, 261, 5 },
        .{ 35, 37, 67, 71, 73, 43 },
        .{ 37, 35, 71, 73, 79, 43 },
        .{ 127, 129, 65, 69, 71, 137 },
        .{ 17, 19, 2049, 2053, 2057, 23 },
        .{ 193, 65, 577, 581, 583, 199 },
        .{ 65, 33, 1025, 1029, 1031, 71 },
    };
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        for (cases) |shape| {
            allocations = 0;
            submissions = 0;
            try expectTNCase(&fixture, shape[0], shape[1], shape[2], shape[3], shape[4], shape[5], 0.75, -0.25);
            try std.testing.expectEqual(@as(usize, 1), allocations);
            try expectBulkDiagnostic(fixture.report, if (shape[0] * shape[2] <= 256) 1 else 2);
            try std.testing.expectEqual(@as(u64, @min(limit, shape[0] * shape[1])), fixture.report.provider.callbacks_completed);
        }
    }
}

test "native small TN shares one lease and batch across padded arithmetic faults and close" {
    try expectSmallTNBatch(9, 1025, 8);
    try expectSmallTNBatch(2, 3, 2);
    try expectSmallTNBatch(16, 5, 16);
    try expectSmallTNBatch(2, 3, 128);
}

fn expectSmallTNBatch(m: usize, n: usize, k: usize) !void {
    const allocator = std.testing.allocator;
    const lda = k + 3;
    const ldb = k + 2;
    const ldc = m + 2;
    const a = try allocator.alloc(f64, lda * m);
    defer allocator.free(a);
    const b = try allocator.alloc(f64, ldb * n);
    defer allocator.free(b);
    const output = try allocator.alloc(f64, ldc * n);
    defer allocator.free(output);
    const initial = try allocator.alloc(f64, ldc * n);
    defer allocator.free(initial);
    const expected = try allocator.alloc(f64, ldc * n);
    defer allocator.free(expected);
    @memset(a, std.math.nan(f64));
    @memset(b, std.math.nan(f64));
    @memset(initial, -777);
    for (0..m) |i| for (0..k) |q| {
        a[i * lda + q] = sampleTN(q, i, 23);
    };
    for (0..n) |j| {
        for (0..k) |q| b[j * ldb + q] = sampleTN(q, j, 29);
        for (0..m) |i| initial[j * ldc + i] = sampleTN(i, j, 31);
    }
    // An exact ascending-K oracle, independent of the matrix packing.
    @memcpy(expected, initial);
    for (0..n) |j| for (0..m) |i| {
        var sum: f64 = 0;
        for (0..k) |q| sum = @mulAdd(f64, a[i * lda + q], b[j * ldb + q], sum);
        expected[j * ldc + i] = @mulAdd(f64, 0.75, sum, -0.25 * initial[j * ldc + i]);
    };

    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        const product = tnArgs(a, b, output, @intCast(m), @intCast(n), @intCast(k), @intCast(lda), @intCast(ldb), @intCast(ldc), 0.75, -0.25);
        for ([_]BulkFailure{ .reject, .callback, .execution, .none }) |failure| {
            @memcpy(output, initial);
            allocations = 0;
            submissions = 0;
            callbacks.store(0, .monotonic);
            fail_submission = 1;
            bulk_failure = failure;
            if (failure == .none) close_after_packing = &fixture.context;
            const result = native.matrixMultiplyF64TN(&fixture.context, product, &fixture.report);
            switch (failure) {
                .reject => {
                    try std.testing.expectError(error.ProviderRejected, result);
                    try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
                    try std.testing.expectEqualSlices(f64, initial, output);
                },
                .callback, .execution => {
                    const err: native.NativeError = if (failure == .callback) error.ProviderCallbackFailed else error.ProviderExecutionFailed;
                    try std.testing.expectError(err, result);
                    try std.testing.expectEqual(execution.OutputState.partial_or_invalid, fixture.report.output);
                    for (output, initial, expected) |got, old, complete|
                        try std.testing.expect(got == old or got == complete);
                },
                .none => {
                    try result;
                    try std.testing.expect(close_was_busy);
                    try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
                    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(output));
                    try std.testing.expectEqual(@as(u64, limit), fixture.report.provider.callbacks_completed);
                },
            }
            try std.testing.expectEqual(@as(usize, 1), allocations);
            try std.testing.expectEqual(@as(usize, 1), submissions);
            try expectBulkDiagnostic(fixture.report, 1);
            try std.testing.expectEqual(@as(usize, 0), live_scratch);
            try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
        }
        try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64TN(&fixture.context, product, &fixture.report));
    }
}

test "small TN respects a strided subview ending at the last logical row" {
    const nan = std.math.nan(f64);
    const a = [_]f64{ 1, 0, 0, nan, 0, 1, 0, nan, 0, 0, 1 };
    const b = [_]f64{ 1, 2, 3, nan, 4, 5, 6 };
    const expected = [_]f64{ -77, 1, 2, 3, -88, 4, 5, 6 };
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        var output = [_]f64{ -77, nan, nan, nan, -88, nan, nan, nan };
        const product = tnArgs(&a, &b, output[1..], 3, 2, 3, 4, 4, 4, 1, 0);
        try native.matrixMultiplyF64TN(&fixture.context, product, &fixture.report);
        try std.testing.expectEqualSlices(f64, &expected, &output);
        try std.testing.expectEqual(@as(usize, 1), submissions);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
    }
}

test "native TN scaling empty and beta zero preserve provider semantics and NaN no-read" {
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        var output = [_]f64{ std.math.nan(f64), std.math.nan(f64), 99, std.math.nan(f64), std.math.nan(f64), 99 };
        try native.matrixMultiplyF64TN(&fixture.context, tnArgs(&.{}, &.{}, &output, 2, 2, 0, 0, 0, 3, 1, 0), &fixture.report);
        try std.testing.expectEqualSlices(f64, &.{ 0, 0, 99, 0, 0, 99 }, &output);
        const nan: [4]f64 = @splat(std.math.nan(f64));
        output = .{ 2, 3, 99, 4, 5, 99 };
        try native.matrixMultiplyF64TN(&fixture.context, tnArgs(&nan, &nan, &output, 2, 2, 2, 2, 2, 3, 0, 2), &fixture.report);
        try std.testing.expectEqualSlices(f64, &.{ 4, 6, 99, 8, 10, 99 }, &output);
        try std.testing.expectEqual(@as(usize, 2), submissions);
        try std.testing.expectEqual(@as(usize, 2), allocations);
        output = .{ std.math.nan(f64), std.math.nan(f64), 99, std.math.nan(f64), std.math.nan(f64), 99 };
        const finite = [_]f64{ 1, 2, 3, 4 };
        try native.matrixMultiplyF64TN(&fixture.context, tnArgs(&finite, &finite, &output, 2, 2, 2, 2, 2, 3, 1, 0), &fixture.report);
        try std.testing.expectEqualSlices(f64, &.{ 5, 11, 99, 11, 25, 99 }, &output);
        try expectTNCase(&fixture, 5, 7, 11, 13, 13, 11, 0, -0.25);
        try expectTNCase(&fixture, 5, 7, 0, 3, 3, 11, 1, 2);
        var singleton = [_]f64{std.math.nan(f64)};
        try native.matrixMultiplyF64TN(&fixture.context, tnArgs(&.{2}, &.{3}, &singleton, 1, 1, 1, 1, 1, 1, 1, 0), &fixture.report);
        try std.testing.expectEqual(@as(f64, 6), singleton[0]);
        const before = allocations;
        const before_submit = submissions;
        try native.matrixMultiplyF64TN(&fixture.context, tnArgs(&.{}, &.{}, &.{}, 0, 2, 0, 0, 0, 0, 1, 0), &fixture.report);
        try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
        try std.testing.expectEqual(before, allocations);
        try std.testing.expectEqual(before_submit, submissions);
    }
}

test "native TN rejected unified lease preserves C and terminal allocation diagnostics" {
    for ([_]u32{ 1, 2 }) |limit| for ([_]i32{ c.HETERIS_BUDGET_EXCEEDED, c.HETERIS_OUT_OF_MEMORY }) |status| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        fail_allocation = 1;
        allocation_status = status;
        var output = [_]f64{ 7, 7, 7, 7 };
        const input = [_]f64{ 1, 2, 3, 4 };
        const expected: native.NativeError = if (status == c.HETERIS_BUDGET_EXCEEDED) error.ResourceBudgetExceeded else error.OutOfMemory;
        try std.testing.expectError(expected, native.matrixMultiplyF64TN(&fixture.context, tnArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report));
        try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &output);
        try std.testing.expectEqualDeep(execution.CallReport{ .provider = .{ .stage = .scratch_allocate, .returned_status = status } }, fixture.report);
        try std.testing.expectEqual(@as(usize, 1), allocations);
        try std.testing.expectEqual(@as(usize, 0), submissions);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
        fail_allocation = 0;
        // An explicit subsequent request proves cleanup; no implicit replay.
        try native.matrixMultiplyF64TN(&fixture.context, tnArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report);
        try std.testing.expectEqualSlices(f64, &.{ 12, 18, 18, 32 }, &output);
    };
}

fn longTNInput() [258]f64 {
    var input: [258]f64 = @splat(0);
    input[0] = 1;
    input[1] = 2;
    input[129] = 3;
    input[130] = 4;
    return input;
}

test "native TN both bulks preserve exact rejection execution and callback diagnostics without replay" {
    for ([_]u32{ 1, 2 }) |limit| for ([_]BulkFailure{ .reject, .execution, .callback }) |failure| {
        for (1..3) |phase| {
            var fixture: Fixture = .{};
            try fixture.init(limit);
            defer fixture.deinit();
            fail_submission = phase;
            bulk_failure = failure;
            var output = [_]f64{ 7, 7, 7, 7 };
            const input = longTNInput();
            const expected: native.NativeError = switch (failure) {
                .reject => error.ProviderRejected,
                .execution => error.ProviderExecutionFailed,
                .callback => error.ProviderCallbackFailed,
                .none => unreachable,
            };
            try std.testing.expectError(expected, native.matrixMultiplyF64TN(&fixture.context, tnArgs(&input, &input, &output, 2, 2, 129, 129, 129, 2, 1, 1), &fixture.report));
            try std.testing.expectEqual(phase, submissions);
            try expectBulkDiagnostic(fixture.report, phase);
            if (phase == 1 or failure == .reject) {
                try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
                try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &output);
            } else {
                try std.testing.expectEqual(execution.OutputState.partial_or_invalid, fixture.report.output);
                const full = [_]f64{ 12, 18, 18, 32 };
                for (output, full) |value, complete| try std.testing.expect(value == 7 or value == complete);
            }
            try std.testing.expectEqual(@as(usize, 1), allocations);
            try std.testing.expectEqual(@as(usize, 0), live_scratch);
            try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
        }
    };
}

test "native TN close after quiescent packing keeps one admission and packed lease through C" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    close_after_packing = &fixture.context;
    var output = [_]f64{ 7, 7, 7, 7 };
    const input = longTNInput();
    try native.matrixMultiplyF64TN(&fixture.context, tnArgs(&input, &input, &output, 2, 2, 129, 129, 129, 2, 1, 1), &fixture.report);
    try std.testing.expect(close_was_busy);
    try std.testing.expect(second_phase_admitted);
    try std.testing.expectEqualSlices(f64, &.{ 12, 18, 18, 32 }, &output);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try expectBulkDiagnostic(fixture.report, 2);
    try std.testing.expectEqual(@as(usize, 1), allocations);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64TN(&fixture.context, tnArgs(&input, &input, &output, 2, 2, 129, 129, 129, 2, 1, 1), &fixture.report));
    // Closing one mathematical Context must leave the shared Runtime usable.
    var other_binding = try resource_adapter.Binding.init(&fixture.source, .{}, &fixture.report);
    var other = execution.Context.initResources(other_binding.port());
    try native.matrixMultiplyF64TN(&other, tnArgs(&input, &input, &output, 2, 2, 129, 129, 129, 2, 1, 0), &fixture.report);
    try std.testing.expectEqualSlices(f64, &.{ 5, 11, 11, 25 }, &output);
    _ = other.requestClose();
    try std.testing.expect(other.tryProgressClose(&fixture.report) == .closed);
}

test "native long TN streams bounded overlapping slabs with ordered F64 results" {
    @setFloatMode(.strict);
    const builtin = @import("builtin");
    if (comptime !(builtin.target.cpu.arch == .aarch64 and
        builtin.zig_backend == .stage2_llvm and
        builtin.target.cpu.hasAll(.aarch64, &.{ .neon, .fp_armv8 }))) return error.SkipZigTest;

    const m = 63;
    const n = 64;
    const k = 8705;
    const ld = k + 3;
    const ldc = m + 5;
    // A full K*M transpose does not fit the 4 MiB Fixture. The odd final
    // slab has one K row and the output has an odd row tail.
    comptime std.debug.assert(k * m * @sizeOf(f64) > 4 * 1024 * 1024);
    const input = try std.testing.allocator.alloc(f64, ld * (n + 1));
    defer std.testing.allocator.free(input);
    const saved = try std.testing.allocator.alloc(f64, input.len);
    defer std.testing.allocator.free(saved);
    var output: [ldc * n]f64 = undefined;
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();

    // Same start, whole-column overlap, and an offset within a column.
    // The aligned overlap permits compact A reuse for one worker.
    for ([_]usize{ 0, ld, 1 }, 0..) |right_offset, trial| {
        @memset(input, std.math.nan(f64));
        for (0..n + 1) |i| for (0..k + 1) |q| {
            // Include row k for the third trial's shifted B view.
            input[i * ld + q] = if (i == 2) -0.0 else @floatFromInt(@as(i32, @intCast((q + i * 3) % 7)) - 3);
        };
        if (trial != 0) {
            // A range proof can first fail only after K=512. The large
            // opposite terms also expose reordering of the partial sum.
            input[512] = 0x1p300;
            input[513] = -0x1p300;
            input[ld + 512] = 1;
            input[ld + 513] = 1;
        }
        if (trial == 2) {
            input[3 * ld + 1024] = @bitCast(@as(u64, 0x7ff8000000000123));
            input[4 * ld + 1025] = @bitCast(@as(u64, 0x7ff0000000000234));
            input[5 * ld + 1536] = std.math.inf(f64);
            input[6 * ld + 2048] = 0x0.0000000000001p-1022;
        }
        @memcpy(saved, input);
        @memset(&output, 617);
        for (0..n) |j| @memset(output[j * ldc ..][0..m], std.math.nan(f64));
        try native.matrixMultiplyF64TN(&fixture.context, tnArgs(input, input[right_offset..], &output, m, n, k, ld, ld, ldc, 1, -0.0), &fixture.report);
        try std.testing.expectEqual(trial + 1, allocations);
        try std.testing.expectEqual(trial + 1, submissions);
        try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
        try std.testing.expectEqual(execution.SubmissionState.quiescent, fixture.report.provider.state);
        try std.testing.expect(callbacks.load(.monotonic) > 0);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
        for (0..n) |j| {
            for (0..m) |i| {
                var sum: f64 = 0;
                for (0..k) |q| sum = @mulAdd(f64, saved[i * ld + q], saved[right_offset + j * ld + q], sum);
                const actual = output[j * ldc + i];
                if (std.math.isNan(sum)) {
                    // NaN payload precedence is target-specific. FMA
                    // arithmetic must quiet even a signalling operand.
                    try std.testing.expect(std.math.isNan(actual));
                    try std.testing.expect(@as(u64, @bitCast(actual)) & 0x0008000000000000 != 0);
                } else {
                    try std.testing.expectEqual(@as(u64, @bitCast(sum)), @as(u64, @bitCast(actual)));
                }
            }
            for (m..ldc) |i| try std.testing.expectEqual(@as(f64, 617), output[j * ldc + i]);
        }
        // Bit comparison also verifies poisoned NaN padding and sNaN
        // inputs, which floating equality cannot check.
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(saved), std.mem.sliceAsBytes(input));
    }
}

test "native long TN rejects before publication and reports failed computation bulk" {
    const builtin = @import("builtin");
    if (comptime !(builtin.target.cpu.arch == .aarch64 and
        builtin.zig_backend == .stage2_llvm and
        builtin.target.cpu.hasAll(.aarch64, &.{ .neon, .fp_armv8 }))) return error.SkipZigTest;

    const m = 17;
    const n = 19;
    const k = 4096;
    const ldc = m + 1;
    const input = try std.testing.allocator.alloc(f64, k * n);
    defer std.testing.allocator.free(input);
    @memset(input, 1);
    var output: [ldc * n]f64 = @splat(617);
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    const request = tnArgs(input, input, &output, m, n, k, k, k, ldc, 1, 0);
    var invalid = request;
    invalid.left_matrix.leading_dimension = std.math.maxInt(i32);
    try std.testing.expectError(error.BufferTooSmall, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    try std.testing.expectEqual(@as(usize, 0), allocations);

    mode = .budget;
    try std.testing.expectError(error.ResourceBudgetExceeded, native.matrixMultiplyF64TN(&fixture.context, request, &fixture.report));
    try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
    mode = .normal;
    scratch_alias = std.mem.sliceAsBytes(input);
    try std.testing.expectError(error.InvalidProvider, native.matrixMultiplyF64TN(&fixture.context, request, &fixture.report));
    scratch_alias = null;
    try std.testing.expectEqual(@as(usize, 2), allocations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
    for (input) |value| try std.testing.expectEqual(@as(f64, 1), value);
    for (output) |value| try std.testing.expectEqual(@as(f64, 617), value);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);

    mode = .reject;
    try std.testing.expectError(error.ProviderRejected, native.matrixMultiplyF64TN(&fixture.context, request, &fixture.report));
    try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
    try expectBulkDiagnostic(fixture.report, 1);
    for (output) |value| try std.testing.expectEqual(@as(f64, 617), value);

    mode = .callback_error;
    try std.testing.expectError(error.ProviderCallbackFailed, native.matrixMultiplyF64TN(&fixture.context, request, &fixture.report));
    try std.testing.expectEqual(execution.OutputState.partial_or_invalid, fixture.report.output);
    try expectBulkDiagnostic(fixture.report, 2);
    for (0..n) |j| {
        for (0..m) |i| try std.testing.expect(output[j * ldc + i] == k or output[j * ldc + i] == 617);
        try std.testing.expectEqual(@as(f64, 617), output[j * ldc + m]);
    }
    try std.testing.expectEqual(@as(usize, 4), allocations);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
}

test "native TN physical validation aliases transforms and closing precedence precede resources" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    const input = [_]f64{ 1, 2, 3, 4, 5, 6 };
    var output = [_]f64{ 7, 7, 7, 7 };
    const request = tnArgs(&input, &input, &output, 2, 2, 3, 3, 3, 2, 1, 0);
    var invalid = request;
    invalid.left_matrix.values = input[0..5];
    try std.testing.expectError(error.BufferTooSmall, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    invalid = request;
    invalid.left_matrix.leading_dimension = 2;
    try std.testing.expectError(error.InvalidLeadingDimension, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    for ([_]@TypeOf(request.left_matrix.operation){ .normal, .adjoint }) |transform| {
        invalid = request;
        invalid.left_matrix.operation = transform;
        try std.testing.expectError(error.Unsupported, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    }
    invalid = request;
    invalid.right_matrix.operation = .transposed;
    try std.testing.expectError(error.Unsupported, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    invalid = request;
    invalid.right_matrix.row_count = 2;
    try std.testing.expectError(error.DimensionMismatch, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    invalid = tnArgs(&output, &input, &output, 2, 2, 2, 2, 2, 2, 0, 0);
    try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    invalid = tnArgs(&input, &output, &output, 2, 2, 2, 2, 2, 2, 0, 0);
    try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    try std.testing.expectEqual(@as(usize, 0), allocations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
    _ = fixture.context.requestClose();
    try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64TN(&fixture.context, invalid, &fixture.report));
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64TN(&fixture.context, request, &fixture.report));
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64TN(&fixture.context, tnArgs(&.{}, &.{}, &.{}, 0, 0, 0, 0, 0, 0, 1, 0), &fixture.report));
    try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &output);
    try std.testing.expectEqual(@as(usize, 0), allocations);
}

const grid = @import("zynum-core").native_grid;
const periodic_reference = @import("periodic-test-reference");
fn gridArgs(shape: [3]usize, input: []const f64, output: []f64) grid.PeriodicLaplacianF64 {
    return .{ .shape = shape, .input = input, .output = output, .inv_h2 = .{ 2, 3, 4 } };
}
fn expectGridCase(fixture: *Fixture, shape: [3]usize, permutation: [3]usize) !void {
    @setFloatMode(.strict);
    const n = shape[0] * shape[1] * shape[2];
    const input = try std.testing.allocator.alloc(f64, n + 3);
    defer std.testing.allocator.free(input);
    const output = try std.testing.allocator.alloc(f64, n + 5);
    defer std.testing.allocator.free(output);
    @memset(input, -991);
    @memset(output, 773);
    const h: [3]f64 = .{ 2, 3, 4 };
    for (0..shape[0]) |i| for (0..shape[1]) |j| for (0..shape[2]) |k| {
        const index: [3]usize = .{ i, j, k };
        input[(i * shape[1] + j) * shape[2] + k] = periodic_reference.fourierInput(index[permutation[0]], index[permutation[2]], shape[permutation[0]], shape[permutation[2]]);
    };
    const saved = try std.testing.allocator.dupe(f64, input);
    defer std.testing.allocator.free(saved);
    const before_allocations = allocations;
    const before_submissions = submissions;
    try grid.periodicLaplacianF64(&fixture.context, gridArgs(shape, input, output), &fixture.report);
    try std.testing.expectEqual(@as(usize, 1), allocations - before_allocations);
    try std.testing.expectEqual(@as(usize, 1), submissions - before_submissions);
    try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
    try std.testing.expectEqual(execution.SubmissionState.quiescent, fixture.report.provider.state);
    for (0..shape[0]) |i| for (0..shape[1]) |j| for (0..shape[2]) |k| {
        const index: [3]usize = .{ i, j, k };
        const expected = periodic_reference.fourierExpected(index[permutation[0]], index[permutation[2]], shape[permutation[0]], shape[permutation[2]], .{ h[permutation[0]], h[permutation[1]], h[permutation[2]] });
        const center = input[(i * shape[1] + j) * shape[2] + k];
        const actual = output[(i * shape[1] + j) * shape[2] + k];
        try std.testing.expectApproxEqAbs(expected, actual, 2e-13);
        // Independent scalar stencil. Match the ordered IEEE arithmetic,
        // including zero encodings, across task and SIMD boundaries.
        var stencil: f64 = 0;
        for (0..3) |axis| {
            var left = index;
            var right = index;
            left[axis] = (index[axis] + shape[axis] - 1) % shape[axis];
            right[axis] = (index[axis] + 1) % shape[axis];
            const lv = input[(left[0] * shape[1] + left[1]) * shape[2] + left[2]];
            const rv = input[(right[0] * shape[1] + right[1]) * shape[2] + right[2]];
            stencil += h[axis] * (lv - 2 * center + rv);
        }
        try std.testing.expectEqual(@as(u64, @bitCast(stencil)), @as(u64, @bitCast(actual)));
    };
    try std.testing.expectEqualSlices(f64, saved, input);
    for (output[n..]) |value| try std.testing.expectEqual(@as(f64, 773), value);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
}

test "native periodic Laplacian reuses original Fourier oracle across geometry and task limits" {
    const shapes = [_][3]usize{ .{ 1, 1, 1 }, .{ 1, 2, 3 }, .{ 2, 1, 3 }, .{ 2, 3, 1 }, .{ 2, 2, 2 }, .{ 4, 3, 5 }, .{ 7, 8, 9 } };
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        for (shapes) |shape| for ([_][3]usize{ .{ 0, 1, 2 }, .{ 1, 2, 0 }, .{ 2, 0, 1 } }) |permutation| try expectGridCase(&fixture, shape, permutation);
        const x = [_]f64{ 1, 2, -1, 4, 3, -2, 7, 0 };
        const y = [_]f64{ 2, -1, 3, 1, -2, 4, 0, 5 };
        var lx: [8]f64 = undefined;
        var ly: [8]f64 = undefined;
        try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 2, 2, 2 }, &x, &lx), &fixture.report);
        try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 2, 2, 2 }, &y, &ly), &fixture.report);
        var xly: f64 = 0;
        var lxy: f64 = 0;
        for (x, lx, y, ly) |a, la, b, lb| {
            xly += a * lb;
            lxy += la * b;
        }
        try std.testing.expectEqual(xly, lxy);
        const constant: [8]f64 = @splat(1);
        try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 2, 2, 2 }, &constant, &lx), &fixture.report);
        for (lx) |value| try std.testing.expectEqual(@as(f64, 0), value);
    }
}

test "native periodic Laplacian zero axes and extreme geometry preserve validation and admission" {
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        for (0..8) |bits| {
            const shape: [3]usize = .{ if ((bits & 1) == 0) 0 else 1, if ((bits & 2) == 0) 0 else 1, if ((bits & 4) == 0) 0 else 1 };
            const x = [_]f64{3};
            var y = [_]f64{9};
            allocations = 0;
            submissions = 0;
            try grid.periodicLaplacianF64(&fixture.context, gridArgs(shape, &x, &y), &fixture.report);
            try std.testing.expectEqual(@as(usize, if (bits == 7) 1 else 0), allocations);
            try std.testing.expectEqual(@as(usize, if (bits == 7) 1 else 0), submissions);
            try std.testing.expectEqual(if (bits == 7) execution.OutputState.complete else execution.OutputState.unchanged, fixture.report.output);
            try std.testing.expectEqual(@as(f64, if (bits == 7) 0 else 9), y[0]);
        }
        allocations = 0;
        submissions = 0;
        try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ std.math.maxInt(usize), 0, std.math.maxInt(usize) }, &.{}, &.{}), &fixture.report);
        try std.testing.expectError(error.ExtentOverflow, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ std.math.maxInt(usize), 2, 1 }, &.{}, &.{}), &fixture.report));
        try std.testing.expectError(error.ExtentOverflow, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ std.math.maxInt(usize), 1, 1 }, &.{}, &.{}), &fixture.report));
        _ = fixture.context.requestClose();
        try std.testing.expectError(error.ContextClosing, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 0, 1, 1 }, &.{}, &.{}), &fixture.report));
        try std.testing.expectEqual(@as(usize, 0), allocations);
        try std.testing.expectEqual(@as(usize, 0), submissions);
    }
}

test "native periodic Laplacian bounded controls views aliases and coefficients precede resources" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    const x = [_]f64{ 1, 2, 3, 4 };
    var y = [_]f64{ 7, 7, 7, 7 };
    try std.testing.expectError(error.InvalidView, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, x[0..3], &y), &fixture.report));
    try std.testing.expectError(error.InvalidView, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, y[0..3]), &fixture.report));
    try std.testing.expectError(error.AliasingNotAllowed, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 0, 2, 2 }, y[0..3], y[2..]), &fixture.report));
    for ([_]f64{ 0, -0.0, -1, std.math.nan(f64), std.math.inf(f64) }) |h| for (0..3) |axis| {
        var request = gridArgs(.{ 0, 2, 2 }, &x, &y);
        request.inv_h2[axis] = h;
        try std.testing.expectError(error.InvalidCoefficient, grid.periodicLaplacianF64(&fixture.context, request, &fixture.report));
    };
    _ = fixture.context.requestClose();
    var request = gridArgs(.{ 0, 2, 2 }, &x, &y);
    request.inv_h2[0] = -1;
    try std.testing.expectError(error.InvalidCoefficient, grid.periodicLaplacianF64(&fixture.context, request, &fixture.report));
    try std.testing.expectEqualDeep(execution.CallReport{}, fixture.report);
    try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &y);
    try std.testing.expectEqual(@as(usize, 0), allocations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
    // Opaque C controls, null capacities and uncheckable declared ranges are
    // exercised by the independent C consumer, not by invalid Zig slices.
}

test "native periodic Laplacian rejects lease overlap with logical views and declared tails" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    var x: [128]f64 align(64) = @splat(1);
    var y: [128]f64 align(64) = @splat(7);
    const saved_x = x;
    const saved_y = y;
    for ([_][]f64{ &x, &y, x[16..], y[16..] }, 1..) |alias, trial| {
        scratch_alias = std.mem.sliceAsBytes(alias);
        try std.testing.expectError(error.InvalidProvider, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report));
        try std.testing.expectEqualSlices(f64, &saved_x, &x);
        try std.testing.expectEqualSlices(f64, &saved_y, &y);
        try std.testing.expectEqual(trial, allocations);
        try std.testing.expectEqual(@as(usize, 0), submissions);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(.unchanged, fixture.report.output);
    }
    {
        var operation = try fixture.context.begin();
        defer operation.end();
        scratch_alias = std.mem.sliceAsBytes(y[16..]);
        try std.testing.expectError(error.InvalidProvider, grid.negativePeriodicLaplacianBorrowedAdmittedF64(&operation, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report));
        try std.testing.expectEqualSlices(f64, &saved_y, &y);
        try std.testing.expectEqual(@as(usize, 5), allocations);
        try std.testing.expectEqual(@as(usize, 0), submissions);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
    }
    scratch_alias = null;
    try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report);
    try std.testing.expectEqual(@as(usize, 1), submissions);
}

test "native scratch acquisition keeps provider binding storage reserved" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    var operation = try fixture.context.begin();
    defer operation.end();
    const resources = execution.admittedResources(&operation);

    scratch_alias = std.mem.asBytes(&fixture.binding);
    try std.testing.expectError(error.InvalidProvider, resources.acquireScratch(u8, 1, &fixture.report));
    try std.testing.expectEqual(@as(usize, 1), allocations);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
    try std.testing.expectEqual(@as(usize, 0), submissions);

    scratch_alias = null;
    var scratch = try resources.acquireScratch(f64, 8, &fixture.report);
    try std.testing.expectEqual(@as(usize, 8), scratch.values.len);
    scratch.release(&fixture.report);
    try std.testing.expectEqual(@as(usize, 2), allocations);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
}

test "native borrowed periodic Laplacian preserves the caller admission" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    var operation = try fixture.context.begin();
    defer operation.end();
    const input = [_]f64{ 1, 2, 3, 4 };
    var output: [4]f64 = undefined;
    var negative: [4]f64 = undefined;
    try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &input, &output), &fixture.report);
    try grid.negativePeriodicLaplacianBorrowedAdmittedF64(&operation, gridArgs(.{ 1, 2, 2 }, &input, &negative), &fixture.report);
    for (output, negative) |positive, value| try std.testing.expectEqual(-positive, value);
    try std.testing.expectEqual(@as(usize, 1), fixture.context.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
}

test "native periodic Laplacian allocation rejection and quiescent failures preserve raw diagnostics" {
    for ([_]u32{ 1, 2 }) |limit| {
        for ([_]i32{ c.HETERIS_BUDGET_EXCEEDED, c.HETERIS_OUT_OF_MEMORY }) |status| {
            var fixture: Fixture = .{};
            try fixture.init(limit);
            defer fixture.deinit();
            const x = [_]f64{ 1, 2, 3, 4 };
            var y = [_]f64{ 7, 7, 7, 7 };
            fail_allocation = 1;
            allocation_status = status;
            const expected: grid.Error = if (status == c.HETERIS_BUDGET_EXCEEDED) error.ResourceBudgetExceeded else error.OutOfMemory;
            try std.testing.expectError(expected, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report));
            try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &y);
            try std.testing.expectEqualDeep(execution.CallReport{ .provider = .{ .stage = .scratch_allocate, .returned_status = status } }, fixture.report);
            try std.testing.expectEqual(@as(usize, 1), allocations);
            try std.testing.expectEqual(@as(usize, 0), submissions);
            try std.testing.expectEqual(@as(usize, 0), live_scratch);
            fail_allocation = 0;
            try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report);
            try std.testing.expectEqual(@as(usize, 1), submissions);
        }
        for ([_]BulkFailure{ .reject, .execution, .callback }) |failure| {
            var fixture: Fixture = .{};
            try fixture.init(limit);
            defer fixture.deinit();
            const x = [_]f64{ 1, 2, 3, 4 };
            var y = [_]f64{ 7, 7, 7, 7 };
            fail_submission = 1;
            bulk_failure = failure;
            const expected: grid.Error = switch (failure) {
                .reject => error.ProviderRejected,
                .execution => error.ProviderExecutionFailed,
                .callback => error.ProviderCallbackFailed,
                .none => unreachable,
            };
            try std.testing.expectError(expected, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report));
            try expectBulkDiagnostic(fixture.report, 1);
            try std.testing.expectEqual(@as(usize, 1), submissions);
            try std.testing.expectEqual(@as(usize, 0), live_scratch);
            try std.testing.expectEqual(if (failure == .reject) execution.OutputState.unchanged else execution.OutputState.partial_or_invalid, fixture.report.output);
            if (failure == .reject) try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &y);
        }
    }
}
const GridWorker = struct {
    context: *execution.Context,
    nonempty_error: ?grid.Error = null,
    empty_ok: bool = false,
    fn run(raw: ?*anyopaque, begin: u64, end: u64) callconv(.c) i32 {
        if (begin != 0 or end != 1) return c.HETERIS_INVALID_ARGUMENT;
        const self: *@This() = @ptrCast(@alignCast(raw.?));
        const x = [_]f64{1};
        var y = [_]f64{7};
        var report: execution.CallReport = .{};
        grid.periodicLaplacianF64(self.context, gridArgs(.{ 1, 1, 1 }, &x, &y), &report) catch |err| {
            self.nonempty_error = err;
        };
        grid.periodicLaplacianF64(self.context, gridArgs(.{ 0, 1, 1 }, &.{}, &.{}), &report) catch return c.HETERIS_INVALID_ARGUMENT;
        self.empty_ok = report.output == .unchanged and report.provider.state == .not_submitted and y[0] == 7;
        return c.HETERIS_OK;
    }
};
test "native periodic Laplacian admitted close and managed worker paths preserve lifecycle" {
    {
        var fixture: Fixture = .{};
        try fixture.init(2);
        defer fixture.deinit();
        grid_close_during = &fixture.context;
        close_during_expected_leases = 1;
        const x = [_]f64{ 1, 2, 3, 4 };
        var y = [_]f64{ 7, 7, 7, 7 };
        try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report);
        try std.testing.expect(grid_close_during_busy.load(.acquire));
        try std.testing.expectEqual(@as(usize, 1), submissions);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
        try std.testing.expectError(error.ContextClosing, grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report));
        var other_binding = try resource_adapter.Binding.init(&fixture.source, .{}, &fixture.report);
        var other = execution.Context.initResources(other_binding.port());
        grid_close_during = null;
        try grid.periodicLaplacianF64(&other, gridArgs(.{ 1, 2, 2 }, &x, &y), &fixture.report);
        _ = other.requestClose();
        try std.testing.expect(other.tryProgressClose(&fixture.report) == .closed);
    }
    {
        var fixture: Fixture = .{};
        try fixture.init(1);
        defer fixture.deinit();
        var worker: GridWorker = .{ .context = &fixture.context };
        var outcome: c.heteris_rp_bulk_result_v1 = undefined;
        try std.testing.expectEqual(@as(i32, 0), original.cpu_bulk_sync.?(fixture.source.provider, 0, 1, 1, 1, GridWorker.run, &worker, &outcome));
        try std.testing.expectEqual(@as(?grid.Error, error.WouldDeadlock), worker.nonempty_error);
        try std.testing.expect(worker.empty_ok);
        try std.testing.expectEqual(@as(u32, c.HETERIS_RP_QUIESCENT), outcome.state);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
    }
}

test "native periodic Laplacian IEEE outputs and capacity tails retain direct output semantics" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), std.math.floatMax(f64) }) |value| {
        const x = [_]f64{ value, 991 };
        var y = [_]f64{ 7, 773 };
        try grid.periodicLaplacianF64(&fixture.context, gridArgs(.{ 1, 1, 1 }, &x, &y), &fixture.report);
        try std.testing.expect(!std.math.isFinite(y[0]));
        try std.testing.expectEqual(@as(f64, 773), y[1]);
        try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
    }
    const x = [_]f64{ 1, 0 };
    var y = [_]f64{ 7, 7, 773 };
    var request = gridArgs(.{ 1, 1, 2 }, &x, &y);
    request.inv_h2[2] = std.math.floatMax(f64);
    try grid.periodicLaplacianF64(&fixture.context, request, &fixture.report);
    try std.testing.expect(std.math.isInf(y[0]) and std.math.isInf(y[1]));
    try std.testing.expectEqual(@as(f64, 773), y[2]);
    try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
}

// Additive spectral source coverage: existing fixture/provider/Context are reused.
// These tests enter the trusted Core seam with actual typed objects/ranges;
// control preflight and passive guard ABI behavior are exercised by C/C++ cases.
const spectral = @import("zynum-core").native_spectral;
const SpectralSpan = struct {
    lease: c.heteris_rp_scratch_v1,
    values: []f64,
    fn init(fixture: *Fixture, count: usize) !SpectralSpan {
        var lease: c.heteris_rp_scratch_v1 = undefined;
        try std.testing.expectEqual(@as(i32, 0), fixture.api.scratch_allocate.?(fixture.source.provider, count * @sizeOf(f64), @alignOf(f64), &lease));
        const pointer: [*]f64 = @ptrCast(@alignCast(lease.data.?));
        const values = pointer[0..count];
        @memset(values, 991);
        return .{ .lease = lease, .values = values };
    }
    fn deinit(self: *SpectralSpan, fixture: *Fixture) void {
        if (fixture.api.scratch_release.?(self.lease.lease) != 0) @panic("spectral fixture scratch release");
    }
};
fn spectralBuffer(values: []const f64, ld: u64) spectral.ConstBuffer {
    return .{ .address = @intFromPtr(values.ptr), .backing = @intCast(values.len), .ld = ld };
}
const SpectralProbe = struct {
    diagonal: [3]f64 = .{ -2, 1, 4 },
    dense: ?[9]f64 = null,
    calls: u64 = 0,
    failure_order: u64 = 0,
    failure_code: i32 = 0,
    nonfinite_order: u64 = 0,
    close_order: u64 = 0,
    busy_during_close: bool = false,
    nested: bool = false,
    nested_admitted: bool = false,
    owner: std.Thread.Id,
    fn apply(raw: ?*anyopaque, context: *execution.Context, input: spectral.ConstPanel, output: spectral.Panel) i32 {
        const self: *SpectralProbe = @ptrCast(@alignCast(raw.?));
        if (std.Thread.getCurrentId() != self.owner) @panic("spectral loop left its synchronous caller");
        self.calls += 1;
        if (input.rows != output.rows or input.columns != output.columns or input.ld != input.rows or output.ld != input.rows) @panic("spectral callback geometry");
        if (self.nested) {
            var child = context.begin() catch return -28001;
            self.nested_admitted = context.snapshot().active_operations == 2;
            child.end();
        }
        if (self.calls == self.close_order) {
            _ = context.requestClose();
            var report: execution.CallReport = .{};
            self.busy_during_close = context.tryProgressClose(&report) == .busy;
        }
        if (self.calls == self.failure_order) return self.failure_code;
        if (input.rows == 0 or input.columns == 0) {
            if (input.data != null or output.data != null) @panic("empty callback formed pointers");
            return 0;
        }
        for (0..@intCast(input.columns)) |j| for (0..@intCast(input.rows)) |i| {
            if (self.dense) |matrix| {
                var product: f128 = 0;
                for (0..3) |k| product += @as(f128, matrix[k * 3 + i]) * input.cell(k, j).*;
                output.cell(i, j).* = @floatCast(product);
            } else output.cell(i, j).* = self.diagonal[i % self.diagonal.len] * input.cell(i, j).*;
        };
        if (self.calls == self.nonfinite_order) output.cell(0, 0).* = std.math.nan(f64);
        return 0;
    }
};
fn spectralRequest(kind: spectral.Kind, probe: *SpectralProbe, rows: u64, columns: u64, orders: u64, x: []const f64, ldx: u64, coefficients: []const f64, y: []f64, ldy: u64, work: []f64, lower: f64, upper: f64) spectral.Args {
    return .{ .kind = kind, .rows = rows, .columns = columns, .orders = orders, .lower = lower, .upper = upper, .input = spectralBuffer(x, ldx), .coefficients = spectralBuffer(coefficients, orders), .output = spectralBuffer(y, ldy), .work = spectralBuffer(work, rows), .operator = .{ .apply = SpectralProbe.apply, .data = probe } };
}
// Closed-form degree <=3 polynomials, independent of the production recurrence.
fn spectralPolynomial(order: usize, value: f128) f128 {
    return switch (order) {
        0 => 1,
        1 => value,
        2 => 2 * value * value - 1,
        3 => 4 * value * value * value - 3 * value,
        else => unreachable,
    };
}

test "native spectral diagonal polynomial and raw moments match independent closed forms with padded borrowed panels" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 32);
    defer scratch.deinit(&fixture);
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId(), .nested = true };
    const x = [_]f64{ 1, 2, 3, std.math.nan(f64), 991, -2, 0.5, 4, std.math.nan(f64), 991 };
    const coefficients = [_]f64{ 0.5, -0.75, 0.25, 0.125 };
    var output: [10]f64 = @splat(773);
    var report: spectral.Report = .{};
    var request = spectralRequest(.series, &probe, 3, 2, 4, &x, 5, &coefficients, &output, 4, scratch.values, -3, 5);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    for (0..2) |j| for (0..3) |i| {
        const scaled = (@as(f128, probe.diagonal[i]) - 1) / 4;
        var expected: f128 = 0;
        for (coefficients, 0..) |coefficient, k| expected += @as(f128, coefficient) * spectralPolynomial(k, scaled) * x[j * 5 + i];
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(expected)), output[j * 4 + i], 1e-13);
    };
    try std.testing.expectEqual(@as(f64, 773), output[3]);
    try std.testing.expectEqual(@as(f64, 773), output[7]);
    try std.testing.expectEqual(@as(f64, 773), output[8]);
    try std.testing.expectEqual(@as(u64, 3), probe.calls);
    try std.testing.expect(probe.nested_admitted and report.admission_succeeded and report.progress.callback_returned);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
    probe.calls = 0;
    @memset(&output, 773);
    request.kind = .moments;
    request.orders = 4;
    request.output = spectralBuffer(&output, 5);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    for (0..2) |j| for (0..4) |k| {
        var expected: f128 = 0;
        for (0..3) |i| {
            const scaled = (@as(f128, probe.diagonal[i]) - 1) / 4;
            expected += @as(f128, x[j * 5 + i]) * x[j * 5 + i] * spectralPolynomial(k, scaled);
        }
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(expected)), output[j * 5 + k], 1e-12);
    };
    try std.testing.expectEqual(@as(f64, 773), output[4]);
    try std.testing.expectEqual(@as(f64, 773), output[9]);
    for (scratch.values[26..]) |value| try std.testing.expectEqual(@as(f64, 991), value);
    try std.testing.expectEqual(@as(u64, 3), probe.calls);
    try std.testing.expectEqual(@as(u64, 3), report.progress.callback_order);
}

fn setSpectralTestMxcsr(control: *const u32) void {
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

fn expectSpectralSubnormalCoefficients(fixture: *Fixture, scratch: []f64) !void {
    const input = [_]f64{ 0x1p1020, 0x1p1020 };
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId(), .diagonal = .{ 2, 2, 2 } };
    const cases = [_]struct { coefficient: u64, expected: u64 }{
        .{ .coefficient = 0x0000_0000_0000_0001, .expected = 0x3fd0_0000_0000_0001 },
        .{ .coefficient = 0x8000_0000_0000_0001, .expected = 0x3fcf_ffff_ffff_fffe },
        .{ .coefficient = 0x0000_0000_0000_0000, .expected = 0x3fd0_0000_0000_0000 },
        .{ .coefficient = 0x8000_0000_0000_0000, .expected = 0x3fd0_0000_0000_0000 },
    };
    for (cases) |case| {
        // The scaled operator is I, so the exact result is 1/4 plus
        // the second coefficient times 2^1020, even for a subnormal weight.
        const coefficients = [_]f64{ 0x1p-1022, @bitCast(case.coefficient) };
        var output = [_]f64{ 773, 773, 773 };
        var report: spectral.Report = .{};
        const request = spectralRequest(.series, &probe, 2, 1, 2, &input, 2, &coefficients, &output, 2, scratch, -2, 2);
        try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
        try std.testing.expectEqual(@as(u64, 1), report.progress.callbacks_returned);
        for (output[0..2]) |value| try std.testing.expectEqual(case.expected, @as(u64, @bitCast(value)));
        try std.testing.expectEqual(@as(f64, 773), output[2]);
    }
}

test "native spectral extreme and adjacent intervals preserve widened affine and accumulation arithmetic" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 8);
    defer scratch.deinit(&fixture);
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId() };
    var output = [_]f64{ 773, 773 };
    const input = [_]f64{1};
    const coefficients = [_]f64{ 0, 1 };
    var report: spectral.Report = .{};
    // Exact adjacent f64 endpoints. A premature f64 midpoint would be 1.
    const adjacent: f64 = @bitCast(@as(u64, @bitCast(@as(f64, 1))) + 1);
    probe.diagonal = .{ 1, 1, 1 };
    var request = spectralRequest(.series, &probe, 1, 1, 2, &input, 1, &coefficients, &output, 1, scratch.values, 1, adjacent);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(@as(f64, -1), output[0]);
    probe.diagonal[0] = 0;
    request.lower = -std.math.floatMax(f64);
    request.upper = std.math.floatMax(f64);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(@as(f64, 0), output[0]);
    // Endpoint action and representable cancellation with extreme coefficients.
    probe.diagonal[0] = std.math.floatMax(f64);
    const cancelling = [_]f64{ std.math.floatMax(f64), -std.math.floatMax(f64) };
    request.coefficients = spectralBuffer(&cancelling, 2);
    request.lower = std.math.floatMax(f64) / 2;
    request.upper = std.math.floatMax(f64);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(@as(f64, 0), output[0]);
    try std.testing.expectEqual(@as(f64, 773), output[1]);

    try expectSpectralSubnormalCoefficients(&fixture, scratch.values);
    switch (@import("builtin").target.cpu.arch) {
        .aarch64, .aarch64_be => {
            const fpcr = asm volatile ("mrs %[control], fpcr"
                : [control] "=r" (-> u64),
            );
            defer asm volatile ("msr fpcr, %[control]"
                :
                : [control] "r" (fpcr),
                : .{ .memory = true });
            asm volatile ("msr fpcr, %[control]"
                :
                : [control] "r" (fpcr | @as(u64, 1) << 24),
                : .{ .memory = true });
            try expectSpectralSubnormalCoefficients(&fixture, scratch.values);
        },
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
            defer setSpectralTestMxcsr(&mxcsr);
            setSpectralTestMxcsr(&flush);
            try expectSpectralSubnormalCoefficients(&fixture, scratch.values);
        },
        else => {},
    }
}

test "native spectral moment row order retains wide cancellation and narrows only the final dot" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 25);
    defer scratch.deinit(&fixture);
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId(), .diagonal = .{ 0x1p53, 1, -0x1p53 } };
    const input = [_]f64{ 1, 1, 1 };
    var output = [_]f64{ 773, 773, 773 };
    var report: spectral.Report = .{};
    const request = spectralRequest(.moments, &probe, 3, 1, 2, &input, 3, &.{}, &output, 2, scratch.values, -0x1p53, 0x1p53);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(@as(f64, 3), output[0]);
    try std.testing.expectEqual(@as(f64, 0x1p-53), output[1]);
    try std.testing.expectEqual(@as(f64, 773), output[2]);

    // The tiny square terms miss exact alignment. The eventual large
    // term still contributes when the wide suffix of the dot is evaluated.
    const spread = [_]f64{ 0x1p100, 1, 1, 1, 1, 1, 1, 0x1p100 };
    const spread_request = spectralRequest(.moments, &probe, 8, 1, 1, &spread, 8, &.{}, &output, 2, scratch.values, -1, 1);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, spread_request, &report));
    try std.testing.expectEqual(@as(f64, 0x1p201), output[0]);
    try std.testing.expectEqual(@as(f64, 773), output[2]);
    try std.testing.expectEqual(@as(u64, 0), report.progress.callbacks_returned);
}

test "native spectral numerical and raw callback failures preserve public bytes and distinguish returned status" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 16);
    defer scratch.deinit(&fixture);
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId(), .diagonal = .{ 1, 1, 1 } };
    var input = [_]f64{ 2, 3 };
    var coefficients = [_]f64{ 1, 2, 3 };
    var output = [_]f64{ 773, 773, 773, 773 };
    const saved = output;
    var report: spectral.Report = .{};
    var request = spectralRequest(.series, &probe, 2, 1, 3, &input, 2, &coefficients, &output, 2, scratch.values, -1, 1);
    for ([_]i32{ std.math.minInt(i32), -1907, 1, 8, 10, std.math.maxInt(i32) }) |code| {
        probe.calls = 0;
        probe.failure_order = 2;
        probe.failure_code = code;
        try std.testing.expectEqual(spectral.Status.callback_failure, spectral.invoke(&fixture.context, request, &report));
        try std.testing.expectEqualSlices(f64, &saved, &output);
        try std.testing.expectEqual(spectral.Phase.apply, report.phase);
        try std.testing.expectEqual(code, report.progress.callback_status);
        try std.testing.expectEqual(@as(u64, 2), report.progress.callbacks_returned);
    }
    probe.failure_order = 0;
    probe.calls = 0;
    probe.nonfinite_order = 1;
    try std.testing.expectEqual(spectral.Status.numerical_failure, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(spectral.Phase.recurrence, report.phase);
    try std.testing.expect(report.progress.callback_returned and report.progress.callback_status == 0);
    probe.nonfinite_order = 0;
    request.orders = 1;
    coefficients[0] = std.math.floatMax(f64);
    try std.testing.expectEqual(spectral.Status.numerical_failure, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(spectral.Phase.initialize, report.phase);
    try std.testing.expect(!report.progress.callback_returned and report.progress.order == 0);
    coefficients[0] = 1;
    input[0] = std.math.floatMax(f64);
    request.kind = .moments;
    try std.testing.expectEqual(spectral.Status.numerical_failure, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(spectral.Phase.moment, report.phase);
    try std.testing.expect(!report.progress.callback_returned);
    try std.testing.expectEqualSlices(f64, &saved, &output);
}

test "native spectral admission counter and closing failures preserve validation and callback validity" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 8);
    defer scratch.deinit(&fixture);
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId(), .diagonal = .{ 1, 1, 1 } };
    var output = [_]f64{773};
    var report: spectral.Report = .{};
    const request = spectralRequest(.series, &probe, 1, 1, 3, &.{1}, 1, &.{ 1, 2, 3 }, &output, 1, scratch.values, -1, 1);
    execution.Context.testing.configure(&fixture.context, 0, null);
    try std.testing.expectEqual(spectral.Status.context_failure, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(spectral.Admission.counter_overflow, report.admission);
    try std.testing.expect(report.admission_attempted and !report.admission_succeeded and !report.progress.order_valid and !report.progress.callback_returned);
    execution.Context.testing.configure(&fixture.context, std.math.maxInt(usize), null);
    probe.close_order = 2;
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expect(probe.busy_during_close and report.output_complete and report.admission_succeeded);
    try std.testing.expectEqual(@as(f64, 6), output[0]);
    try std.testing.expectEqual(spectral.Status.context_failure, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expectEqual(spectral.Admission.closing, report.admission);
    try std.testing.expect(!report.progress.callback_returned and !report.progress.order_valid);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
}

test "native spectral dense symmetric degree two agrees with direct matrix polynomial and moments" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 13);
    defer scratch.deinit(&fixture);
    const matrix = [9]f64{ 1, 0.25, 0, 0.25, 2, -0.5, 0, -0.5, 3 };
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId(), .dense = matrix };
    const x = [_]f64{ 1, -2, 0.5 };
    const coefficients = [_]f64{ 0.5, -0.75, 0.125 };
    var y = [_]f64{ 773, 773, 773, 773 };
    // Gershgorin intervals lie in [0,4]. Build K and K^2 directly; no
    // production recurrence or recurrence_arithmetic helper enters the oracle.
    var k_matrix: [9]f128 = undefined;
    var t2_matrix: [9]f128 = undefined;
    for (0..3) |j| for (0..3) |i| {
        k_matrix[j * 3 + i] = (@as(f128, matrix[j * 3 + i]) - (if (i == j) @as(f128, 2) else 0)) / 2;
    };
    for (0..3) |j| for (0..3) |i| {
        var squared: f128 = 0;
        for (0..3) |k| squared += k_matrix[k * 3 + i] * k_matrix[j * 3 + k];
        t2_matrix[j * 3 + i] = 2 * squared - (if (i == j) @as(f128, 1) else 0);
    };
    var reference: [3][3]f128 = undefined;
    for (0..3) |i| {
        reference[0][i] = x[i];
        reference[1][i] = 0;
        reference[2][i] = 0;
        for (0..3) |j| {
            reference[1][i] += k_matrix[j * 3 + i] * x[j];
            reference[2][i] += t2_matrix[j * 3 + i] * x[j];
        }
    }
    var report: spectral.Report = .{};
    var request = spectralRequest(.series, &probe, 3, 1, 3, &x, 3, &coefficients, &y, 3, scratch.values, 0, 4);
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    for (0..3) |i| {
        var expected: f128 = 0;
        for (coefficients, 0..) |coefficient, k| expected += @as(f128, coefficient) * reference[k][i];
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(expected)), y[i], 1e-14);
    }
    request.kind = .moments;
    try std.testing.expectEqual(spectral.Status.ok, spectral.invoke(&fixture.context, request, &report));
    for (0..3) |k| {
        var expected: f128 = 0;
        for (0..3) |i| expected += @as(f128, x[i]) * reference[k][i];
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(expected)), y[k], 1e-14);
    }
    try std.testing.expectEqual(@as(f64, 773), y[3]);
    try std.testing.expectEqual(@as(f64, 991), scratch.values[12]);
}

// Two independent produced-overflow sites, appended under the narrow repair
// window. Duplicate input columns give real output padding as well as tails.
test "native spectral finite shifted state reports final series accumulation overflow without publishing bytes" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 10);
    defer scratch.deinit(&fixture);
    var probe: SpectralProbe = .{ .owner = std.Thread.getCurrentId(), .diagonal = .{ 1, 1, 1 } };
    const input = [_]f64{ 1e308, 1e308 };
    const coefficients = [_]f64{ 1, 1 };
    const sentinel_nan: f64 = @bitCast(@as(u64, 0x7ff8000000000371));
    var output = [_]f64{ 773, sentinel_nan, -0.0, 773, sentinel_nan, -0.0, 991, 991 };
    const saved = output;
    var report: spectral.Report = .{};
    // H=I, [-1,1]: initial sum=x and T1=x are finite, but x+x>MAX.
    // No production arithmetic helper is used to derive this expectation.
    try std.testing.expect(std.math.isFinite(input[0]));
    try std.testing.expect(@as(f128, 2) * input[0] > @as(f128, std.math.floatMax(f64)));
    const request = spectralRequest(.series, &probe, 1, 2, 2, &input, 1, &coefficients, &output, 3, scratch.values, -1, 1);
    try std.testing.expectEqual(spectral.Status.numerical_failure, spectral.invoke(&fixture.context, request, &report));
    // Workspace layout is the documented previous/current/next/sum prefix.
    // The first shifted value was produced and stored before accumulation failed.
    try std.testing.expectEqual(input[0], scratch.values[4]);
    try std.testing.expect(std.math.isFinite(scratch.values[4]));
    try std.testing.expectEqual(input[0], scratch.values[6]);
    try std.testing.expectEqual(spectral.Phase.recurrence, report.phase);
    try std.testing.expect(report.admission_attempted and report.admission_succeeded and !report.output_complete);
    try std.testing.expect(report.progress.order_valid and report.progress.order == 1);
    try std.testing.expect(report.progress.callback_returned and report.progress.callback_order == 1);
    try std.testing.expectEqual(@as(i32, 0), report.progress.callback_status);
    try std.testing.expectEqual(@as(u64, 1), report.progress.callbacks_returned);
    try std.testing.expectEqual(@as(u64, 1), probe.calls);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&saved), std.mem.asBytes(&output));
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
}

const SpectralDyadicShiftProbe = struct {
    calls: u64 = 0,
    raw_first: f64 = 0,
    raw_second: f64 = 0,
    raw_finite: bool = true,
    returned_status: i32 = -1,
    owner: std.Thread.Id,
    fn apply(raw: ?*anyopaque, context: *execution.Context, input: spectral.ConstPanel, output: spectral.Panel) i32 {
        const self: *SpectralDyadicShiftProbe = @ptrCast(@alignCast(raw.?));
        if (std.Thread.getCurrentId() != self.owner or context.snapshot().active_operations != 1) @panic("dyadic spectral callback caller/admission");
        if (input.rows != 2 or output.rows != 2 or input.columns != output.columns or input.ld != 2 or output.ld != 2) @panic("dyadic spectral callback geometry");
        self.calls += 1;
        for (0..@intCast(input.columns)) |j| {
            // Compute the two finite products separately. Factoring this as
            // (11/32)*(x0+x1) would overflow inside H and test the wrong site.
            const left: f64 = (11.0 / 32.0) * input.cell(0, j).*;
            const right: f64 = (11.0 / 32.0) * input.cell(1, j).*;
            const first = left + right;
            const second = left - right;
            self.raw_finite = self.raw_finite and std.math.isFinite(left) and std.math.isFinite(right) and std.math.isFinite(first) and std.math.isFinite(second);
            if (j == 0) {
                self.raw_first = first;
                self.raw_second = second;
            }
            output.cell(0, j).* = first;
            output.cell(1, j).* = second;
        }
        self.returned_status = 0;
        return 0;
    }
};

test "native spectral enclosed dyadic symmetric action reports shifted recurrence overflow after finite callback" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    var scratch = try SpectralSpan.init(&fixture, 18);
    defer scratch.deinit(&fixture);
    var probe: SpectralDyadicShiftProbe = .{ .owner = std.Thread.getCurrentId() };
    const input = [_]f64{ 1.4e308, 1.4e308, 1.4e308, 1.4e308 };
    const coefficients = [_]f64{ 1, 1 };
    const sentinel_nan: f64 = @bitCast(@as(u64, 0x7ff8000000000372));
    var output = [_]f64{ 773, 773, sentinel_nan, -0.0, 773, 773, sentinel_nan, -0.0, 991, 991 };
    const saved = output;
    var report: spectral.Report = .{};
    // H=(11/32)*[[1,1],[1,-1]], H^2=(121/512)I, so the
    // exact spectral radius is 11*sqrt(2)/32 < 1/2. The enclosure is valid.
    const radius = (@as(f128, 11) * @sqrt(@as(f128, 2))) / 32;
    try std.testing.expect(radius < @as(f128, 0.5));
    // Hx=(9.625e307,0) is finite; interval scaling gives
    // T1=(1.925e308,0), whose first scalar exceeds f64 MAX.
    const expected_raw = (@as(f128, 11) / 32) * input[0] + (@as(f128, 11) / 32) * input[1];
    try std.testing.expect(expected_raw < @as(f128, std.math.floatMax(f64)));
    try std.testing.expect(2 * expected_raw > @as(f128, std.math.floatMax(f64)));
    const request: spectral.Args = .{
        .kind = .series,
        .rows = 2,
        .columns = 2,
        .orders = 2,
        .lower = -0.5,
        .upper = 0.5,
        .input = spectralBuffer(&input, 2),
        .coefficients = spectralBuffer(&coefficients, 2),
        .output = spectralBuffer(&output, 4),
        .work = spectralBuffer(scratch.values, 2),
        .operator = .{ .apply = SpectralDyadicShiftProbe.apply, .data = &probe },
    };
    try std.testing.expectEqual(spectral.Status.numerical_failure, spectral.invoke(&fixture.context, request, &report));
    try std.testing.expect(probe.raw_finite);
    try std.testing.expectApproxEqRel(@as(f64, @floatCast(expected_raw)), probe.raw_first, 1e-15);
    try std.testing.expectEqual(@as(f64, 0), probe.raw_second);
    try std.testing.expect(2 * @as(f128, probe.raw_first) > @as(f128, std.math.floatMax(f64)));
    try std.testing.expectEqual(@as(i32, 0), probe.returned_status);
    try std.testing.expectEqual(@as(u64, 1), probe.calls);
    // c0*x was finite; the initial sum is intact because the first shift failed.
    try std.testing.expectEqual(input[0], scratch.values[12]);
    try std.testing.expectEqual(spectral.Phase.recurrence, report.phase);
    try std.testing.expect(report.admission_attempted and report.admission_succeeded and !report.output_complete);
    try std.testing.expect(report.progress.order_valid and report.progress.order == 1);
    try std.testing.expect(report.progress.callback_returned and report.progress.callback_order == 1);
    try std.testing.expectEqual(@as(i32, 0), report.progress.callback_status);
    try std.testing.expectEqual(@as(u64, 1), report.progress.callbacks_returned);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&saved), std.mem.asBytes(&output));
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
}

test "projected periodic solve matches an independent anisotropic matrix through one closing admission" {
    // The singleton axis contributes zero. The size-two axis contributes its
    // neighbor twice. Independent dense A=-Delta for [1,2,3], h^-2=[2,3,4].
    const matrix = [6][6]f64{
        .{ 14, -4, -4, -6, 0, 0 },
        .{ -4, 14, -4, 0, -6, 0 },
        .{ -4, -4, 14, 0, 0, -6 },
        .{ -6, 0, 0, 14, -4, -4 },
        .{ 0, -6, 0, -4, 14, -4 },
        .{ 0, 0, -6, -4, -4, 14 },
    };
    const expected = [6]f64{ 1, 2, -1, 3, -4, -1 };
    var rhs = [7]f64{ 0, 0, 0, 0, 0, 0, 123 };
    for (matrix, rhs[0..6]) |row, *b| {
        for (row, expected) |a, x| b.* += a * x;
    }
    const original_rhs = rhs;

    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    grid_close_during = &fixture.context;
    close_during_expected_leases = 1;
    defer grid_close_during = null;
    const problem: grid_solve.Problem = .{
        .shape = .{ 1, 2, 3 },
        .inv_h2 = .{ 2, 3, 4 },
        .max_iterations = 24,
        .absolute_tolerance_l2 = 1e-11,
        .relative_tolerance = 0,
    };
    const sizes = try grid_solve.query(problem);
    try std.testing.expectEqual(@as(usize, 6), sizes.points);
    try std.testing.expectEqual(@as(usize, 72), sizes.workspace_elements);
    try std.testing.expectEqual(@as(usize, 576), sizes.workspace_bytes);
    var work: [73]f64 = @splat(999);
    var out: [7]f64 = @splat(777);
    var report: grid_solve.Report = .{};
    try grid_solve.solve(&fixture.context, problem, &rhs, &out, &work, &report);
    try std.testing.expectEqual(grid_solve.Phase.published, report.phase);
    try std.testing.expectEqual(grid_solve.StopReason.converged, report.stop_reason);
    try std.testing.expectEqual(.complete, report.native.output);
    try std.testing.expectEqual(@as(f64, 0), report.rhs.?.mean);
    try std.testing.expectEqual(report.rhs.?.norm_l2, report.rhs.?.projected_norm_l2);
    try std.testing.expectApproxEqAbs(@as(f64, 0), report.final.?.solution_mean, 1e-15);
    try std.testing.expect(report.solver.?.iterations > 1);
    try std.testing.expectEqual(report.solver.?.action_count + 1, submissions);
    try std.testing.expectEqual(submissions, allocations);
    try std.testing.expectEqual(@as(u64, 2), report.native.provider.callbacks_completed);
    try std.testing.expect(grid_close_during_busy.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    var residual_squares: f128 = 0;
    for (matrix, rhs[0..6]) |row, b| {
        var ax: f128 = 0;
        for (row, out[0..6]) |a, x| ax += @as(f128, a) * x;
        const residual = b - ax;
        residual_squares += residual * residual;
    }
    try std.testing.expect(@sqrt(residual_squares) <= problem.absolute_tolerance_l2);
    for (expected, out[0..6]) |wanted, actual| try std.testing.expectApproxEqAbs(wanted, actual, 1e-12);
    try std.testing.expectEqualSlices(f64, &original_rhs, &rhs);
    try std.testing.expectEqual(@as(f64, 777), out[6]);
    try std.testing.expectEqual(@as(f64, 999), work[72]);
}

test "projected periodic solve protects unused warm-start capacity before submission" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    const problem: grid_solve.Problem = .{
        .shape = .{ 1, 2, 2 },
        .inv_h2 = .{ 1, 2, 3 },
        .max_iterations = 4,
        .absolute_tolerance_l2 = 1e-12,
        .relative_tolerance = 0,
    };
    const rhs = [4]f64{ 5, -5, 5, -5 };
    var guess: [128]f64 align(64) = @splat(13);
    @memcpy(guess[0..4], &[_]f64{ 1, -1, 0, 0 });
    const saved_guess = guess;
    var work: [48]f64 = undefined;
    var out = [_]f64{ 700, 701, 702, 703 };
    const saved_out = out;
    var report: grid_solve.Report = .{};

    scratch_alias = std.mem.sliceAsBytes(guess[16..]);
    try std.testing.expectError(error.InvalidProvider, grid_solve.solveWithInitial(&fixture.context, problem, &rhs, &guess, &out, &work, &report));
    try std.testing.expectEqualSlices(f64, &saved_guess, &guess);
    try std.testing.expectEqualSlices(f64, &saved_out, &out);
    try std.testing.expectEqual(.unchanged, report.native.output);
    try std.testing.expectEqual(@as(usize, 1), allocations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
}

test "projected periodic solve preserves solution after a later rejection and a failed final callback" {
    const problem: grid_solve.Problem = .{
        .shape = .{ 2, 1, 3 },
        .inv_h2 = .{ 2, 3, 4 },
        .max_iterations = 4,
        .absolute_tolerance_l2 = 1e-12,
        .relative_tolerance = 0,
    };
    const rhs = [6]f64{ 8, 8, 8, -8, -8, -8 };
    for ([_]usize{ 2, 3 }) |failing| {
        var fixture: Fixture = .{};
        try fixture.init(2);
        defer fixture.deinit();
        fail_submission = failing;
        bulk_failure = if (failing == 2) .reject else .callback;
        var work: [72]f64 = undefined;
        var out = [_]f64{ 777, -0.0, 778, 779, 780, 781, 991 };
        const saved = out;
        var report: grid_solve.Report = .{};
        try std.testing.expectError(if (failing == 2) error.ProviderRejected else error.ProviderCallbackFailed, grid_solve.solve(&fixture.context, problem, &rhs, &out, &work, &report));
        try std.testing.expectEqual(if (failing == 2) grid_solve.Phase.iteration else .final_verification, report.phase);
        try std.testing.expectEqual(grid_solve.StopReason.none, report.stop_reason);
        try std.testing.expect(report.rhs != null and report.final == null);
        try std.testing.expectEqual(failing == 3, report.solver != null);
        try std.testing.expectEqual(.unchanged, report.native.output);
        try std.testing.expectEqual(.submit, report.native.provider.stage);
        try std.testing.expectEqual(@as(i32, if (failing == 2) -778 else -1903), report.native.provider.returned_status);
        try std.testing.expectEqual(@as(i32, if (failing == 2) -778 else 0), report.native.provider.execution_status);
        try std.testing.expectEqual(@as(i32, if (failing == 2) 0 else -1903), report.native.provider.callback_status);
        try std.testing.expectEqual(failing, submissions);
        try std.testing.expectEqual(failing, allocations);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&saved), std.mem.asBytes(&out));
    }
}

test "projected periodic solve reports produced nonfinite stencil arithmetic without publishing" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    const problem: grid_solve.Problem = .{
        .shape = .{ 2, 1, 1 },
        .inv_h2 = .{ std.math.floatMax(f64), 1, 1 },
        .max_iterations = 4,
        .absolute_tolerance_l2 = 0,
        .relative_tolerance = 0,
    };
    var work: [24]f64 = undefined;
    var out = [_]f64{ 777, -0.0, 991 };
    const saved = out;
    var report: grid_solve.Report = .{};
    try grid_solve.solve(&fixture.context, problem, &.{ 1, -1 }, &out, &work, &report);
    try std.testing.expectEqual(grid_solve.Phase.iteration, report.phase);
    try std.testing.expectEqual(grid_solve.StopReason.numerical_failure, report.stop_reason);
    try std.testing.expect(report.rhs != null and report.solver == null and report.final == null);
    try std.testing.expectEqual(.unchanged, report.native.output);
    try std.testing.expectEqual(.quiescent, report.native.provider.state);
    try std.testing.expectEqual(@as(usize, 1), submissions);
    try std.testing.expectEqual(@as(usize, 1), allocations);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&saved), std.mem.asBytes(&out));
}

const C128 = native.ComplexF64;
fn complexArgs(a: []const C128, b: []const C128, output: []C128, m: i32, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32, alpha: C128, beta: C128) native.MatrixProductC128 {
    return .{
        .left_matrix = .{ .values = a, .row_count = m, .column_count = k, .leading_dimension = lda },
        .right_matrix = .{ .values = b, .row_count = n, .column_count = k, .leading_dimension = ldb, .operation = .adjoint },
        .result_matrix = .{ .values = output, .row_count = m, .column_count = n, .leading_dimension = ldc },
        .product_scale = alpha,
        .result_scale = beta,
    };
}

test "native complex NC portable leaf matches scalar oracle for padded non-square tasks" {
    const alpha: C128 = .{ .re = 1.25, .im = -0.75 };
    const initial: C128 = .{ .re = 7, .im = -3 };
    const nan: C128 = .{ .re = std.math.nan(f64), .im = std.math.nan(f64) };
    const shapes = [_][3]usize{
        .{ 3, 2, 4 },  .{ 1, 5, 3 },   .{ 5, 1, 2 },
        .{ 3, 7, 31 }, .{ 5, 11, 32 }, .{ 3, 7, 129 },
    };
    const betas = [_]C128{ .{ .re = -0.5, .im = 0.25 }, .{ .re = -0.0, .im = 0 } };
    const allocator = std.testing.allocator;
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        for (shapes) |shape| {
            const m, const n, const k = shape;
            const lda = m + 2;
            const ldb = n + 3;
            const ldc = m + 4;
            const a = try allocator.alloc(C128, lda * k);
            defer allocator.free(a);
            const b = try allocator.alloc(C128, ldb * k);
            defer allocator.free(b);
            const output = try allocator.alloc(C128, ldc * n + 2);
            defer allocator.free(output);
            for (a, 0..) |*v, i| v.* = .{ .re = @as(f64, @floatFromInt(i % 7)) - 2, .im = @as(f64, @floatFromInt(i % 3)) - 1 };
            for (b, 0..) |*v, i| v.* = .{ .re = @as(f64, @floatFromInt(i % 5)) - 1, .im = @as(f64, @floatFromInt(i % 4)) - 2 };
            if (k >= 31) {
                // The first output loses its unit term in the sequential sum.
                for (0..k) |q| {
                    a[q * lda] = .{ .re = switch (q) {
                        0 => 0x1p53,
                        1 => 1,
                        2 => -0x1p53,
                        else => 0,
                    }, .im = 0 };
                    b[q * ldb] = .{ .re = 1, .im = -0.0 };
                }
            }
            const saved_a = try allocator.dupe(C128, a);
            defer allocator.free(saved_a);
            const saved_b = try allocator.dupe(C128, b);
            defer allocator.free(saved_b);
            for (betas) |beta| {
                const read_output = beta.re != 0 or beta.im != 0;
                @memset(output, initial);
                if (!read_output) {
                    for (0..n) |j| @memset(output[j * ldc ..][0..m], nan);
                }
                try native.matrixMultiplyC128NC(&fixture.context, complexArgs(a, b, output, @intCast(m), @intCast(n), @intCast(k), @intCast(lda), @intCast(ldb), @intCast(ldc), alpha, beta), &fixture.report);
                try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
                for (output, 0..) |actual, index| {
                    const i = index % ldc;
                    const j = index / ldc;
                    var expected = initial;
                    if (i < m and j < n) {
                        var sr: f64 = 0;
                        var si: f64 = 0;
                        for (0..k) |q| {
                            const av = a[i + q * lda];
                            const bv = b[j + q * ldb];
                            sr += av.re * bv.re - av.im * (-bv.im);
                            si += av.re * (-bv.im) + av.im * bv.re;
                        }
                        const previous_re = if (read_output) beta.re * initial.re - beta.im * initial.im else 0;
                        const previous_im = if (read_output) beta.re * initial.im + beta.im * initial.re else 0;
                        expected = .{
                            .re = (alpha.re * sr - alpha.im * si) + previous_re,
                            .im = (alpha.re * si + alpha.im * sr) + previous_im,
                        };
                    }
                    try std.testing.expectEqual(@as(u64, @bitCast(expected.re)), @as(u64, @bitCast(actual.re)));
                    try std.testing.expectEqual(@as(u64, @bitCast(expected.im)), @as(u64, @bitCast(actual.im)));
                }
                try std.testing.expectEqualSlices(C128, saved_a, a);
                try std.testing.expectEqualSlices(C128, saved_b, b);
            }
        }
        try std.testing.expectEqual(@as(usize, shapes.len * betas.len), submissions);
        try std.testing.expectEqual(@as(usize, shapes.len * betas.len), allocations);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
    }
}

test "native complex zero semantics and empty output use one admission without fallback" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    const zero: C128 = .{ .re = 0, .im = 0 };
    const one: C128 = .{ .re = 1, .im = 0 };
    const nan: C128 = .{ .re = std.math.nan(f64), .im = std.math.nan(f64) };
    const sentinel: [16]C128 = @splat(nan);
    var output: [6]C128 = @splat(nan);
    output[2] = .{ .re = 97, .im = 98 };
    output[5] = output[2];
    try native.matrixMultiplyC128NC(&fixture.context, complexArgs(&sentinel, &sentinel, &output, 2, 2, 2, 3, 4, 3, zero, zero), &fixture.report);
    for ([_]usize{ 0, 1, 3, 4 }) |i| {
        try std.testing.expectEqual(@as(f64, 0), output[i].re);
        try std.testing.expectEqual(@as(f64, 0), output[i].im);
    }
    try std.testing.expectEqual(@as(f64, 97), output[2].re);
    try native.matrixMultiplyC128NC(&fixture.context, complexArgs(&.{}, &.{}, &output, 2, 2, 0, 0, 0, 3, one, .{ .re = 2, .im = -1 }), &fixture.report);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try std.testing.expectEqual(@as(usize, 2), allocations);
    try native.matrixMultiplyC128NC(&fixture.context, complexArgs(&.{}, &.{}, &.{}, 0, 2, 0, 0, 0, 0, one, zero), &fixture.report);
    try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try std.testing.expectEqual(@as(usize, 2), allocations);
    _ = fixture.context.requestClose();
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyC128NC(&fixture.context, complexArgs(&.{}, &.{}, &.{}, 0, 2, 0, 0, 0, 0, one, zero), &fixture.report));
}

test "native complex scratch submit callback execution failures preserve diagnostics and owners" {
    const input: [8]C128 = @splat(.{ .re = 2, .im = 1 });
    const alpha: C128 = .{ .re = 1, .im = -0.5 };
    const beta: C128 = .{ .re = 0, .im = 0 };
    for ([_]Mode{ .budget, .oom, .reject, .callback_error }) |failure| {
        var fixture: Fixture = .{};
        try fixture.init(2);
        defer fixture.deinit();
        mode = failure;
        var output: [8]C128 = @splat(.{ .re = 77, .im = -99 });
        const saved = output;
        const expected = switch (failure) {
            .budget => error.ResourceBudgetExceeded,
            .oom => error.OutOfMemory,
            .reject => error.ProviderRejected,
            .callback_error => error.ProviderCallbackFailed,
            else => unreachable,
        };
        try std.testing.expectError(expected, native.matrixMultiplyC128NC(&fixture.context, complexArgs(&input, &input, &output, 2, 3, 2, 2, 3, 2, alpha, beta), &fixture.report));
        if (failure == .callback_error) {
            try std.testing.expectEqual(execution.OutputState.partial_or_invalid, fixture.report.output);
            try std.testing.expectEqual(@as(i32, -1903), fixture.report.provider.callback_status);
        } else {
            try std.testing.expectEqualSlices(C128, &saved, &output);
            try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
        }
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    }
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    fail_submission = 1;
    bulk_failure = .execution;
    var output: [8]C128 = @splat(.{ .re = 77, .im = -99 });
    try std.testing.expectError(error.ProviderExecutionFailed, native.matrixMultiplyC128NC(&fixture.context, complexArgs(&input, &input, &output, 2, 3, 2, 2, 3, 2, alpha, beta), &fixture.report));
    try std.testing.expectEqual(execution.OutputState.partial_or_invalid, fixture.report.output);
    try std.testing.expectEqual(@as(i32, -1904), fixture.report.provider.execution_status);
    try std.testing.expectEqual(@as(usize, 1), submissions);
}

test "native complex admitted close stays busy until provider callbacks and scratch complete" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    grid_close_during = &fixture.context;
    close_during_expected_leases = 1;
    const input: [8]C128 = @splat(.{ .re = 2, .im = 1 });
    var output: [8]C128 = undefined;
    try native.matrixMultiplyC128NC(&fixture.context, complexArgs(&input, &input, &output, 2, 3, 2, 2, 3, 2, .{ .re = 1, .im = 0 }, .{ .re = 0, .im = 0 }), &fixture.report);
    try std.testing.expect(grid_close_during_busy.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
}

test "native complex TN preserves output before submission and releases every provider lease" {
    const input: [8]C128 = @splat(.{ .re = 2, .im = 1 });
    const sentinel: [8]C128 = @splat(.{ .re = 77, .im = -99 });
    const failures = [_]struct {
        allocation_mode: Mode = .normal,
        submit_failure: BulkFailure = .none,
        expected: native.NativeError,
        output: execution.OutputState,
        allocation_count: usize,
        submission_count: usize,
    }{
        .{ .allocation_mode = .budget, .expected = error.ResourceBudgetExceeded, .output = .unchanged, .allocation_count = 1, .submission_count = 0 },
        .{ .allocation_mode = .oom, .expected = error.OutOfMemory, .output = .unchanged, .allocation_count = 1, .submission_count = 0 },
        .{ .submit_failure = .reject, .expected = error.ProviderRejected, .output = .unchanged, .allocation_count = 1, .submission_count = 1 },
        .{ .submit_failure = .callback, .expected = error.ProviderCallbackFailed, .output = .partial_or_invalid, .allocation_count = 1, .submission_count = 1 },
        .{ .submit_failure = .execution, .expected = error.ProviderExecutionFailed, .output = .partial_or_invalid, .allocation_count = 1, .submission_count = 1 },
    };
    for ([_]u32{ 1, 2 }) |limit| {
        for (failures) |failure| {
            var fixture: Fixture = .{};
            try fixture.init(limit);
            defer fixture.deinit();
            mode = failure.allocation_mode;
            fail_submission = 1;
            bulk_failure = failure.submit_failure;
            var output = sentinel;
            const product: native.MatrixProductC128 = .{
                .left_matrix = .{ .values = &input, .row_count = 2, .column_count = 2, .leading_dimension = 3, .operation = .transposed },
                .right_matrix = .{ .values = &input, .row_count = 2, .column_count = 3, .leading_dimension = 2 },
                .result_matrix = .{ .values = &output, .row_count = 2, .column_count = 3, .leading_dimension = 3 },
            };
            try std.testing.expectError(failure.expected, native.matrixMultiplyC128TN(&fixture.context, product, &fixture.report));
            try std.testing.expectEqual(failure.output, fixture.report.output);
            if (failure.output == .unchanged) {
                try std.testing.expectEqualSlices(C128, &sentinel, &output);
            } else {
                try std.testing.expectEqual(.quiescent, fixture.report.provider.state);
                try std.testing.expectEqual(fixture.report.provider.callbacks_started, fixture.report.provider.callbacks_completed);
            }
            switch (failure.submit_failure) {
                .none => try std.testing.expectEqual(.not_submitted, fixture.report.provider.state),
                .reject => try std.testing.expectEqual(.rejected, fixture.report.provider.state),
                .callback => try std.testing.expectEqual(@as(i32, -1903), fixture.report.provider.callback_status),
                .execution => try std.testing.expectEqual(@as(i32, -1904), fixture.report.provider.execution_status),
            }
            try std.testing.expectEqual(failure.allocation_count, allocations);
            try std.testing.expectEqual(failure.submission_count, submissions);
            try std.testing.expectEqual(@as(usize, 0), live_scratch);
            const snapshot = fixture.context.snapshot();
            try std.testing.expectEqual(@as(usize, 0), snapshot.active_operations);
            try std.testing.expectEqual(@as(usize, 0), snapshot.resource_pins);
        }
    }
}

test "native complex TN keeps the admitted Context live through callback and lease release" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    grid_close_during = &fixture.context;
    close_during_expected_leases = 1;
    const input: [2]C128 = .{ .{ .re = 2, .im = 3 }, .{ .re = 4, .im = -1 } };
    var output: [2]C128 = undefined;
    const product: native.MatrixProductC128 = .{
        .left_matrix = .{ .values = &input, .row_count = 1, .column_count = 1, .leading_dimension = 1, .operation = .transposed },
        .right_matrix = .{ .values = &input, .row_count = 1, .column_count = 2, .leading_dimension = 1 },
        .result_matrix = .{ .values = &output, .row_count = 1, .column_count = 2, .leading_dimension = 1 },
    };
    try native.matrixMultiplyC128TN(&fixture.context, product, &fixture.report);
    try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
    try std.testing.expect(grid_close_during_busy.load(.acquire));
    const expected: [2]C128 = .{ .{ .re = -5, .im = 12 }, .{ .re = 11, .im = 10 } };
    try std.testing.expectEqualSlices(C128, &expected, &output);
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyC128TN(&fixture.context, product, &fixture.report));
    try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
    try std.testing.expectEqual(@as(usize, 1), submissions);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
}

fn ntArgs(a: []const f64, b: []const f64, output: []f64, m: i32, n: i32, k: i32, lda: i32, ldb: i32, ldc: i32, alpha: f64, beta: f64) native.MatrixProductF64 {
    var result = args(a, b, output, m, n, k, lda, ldb, ldc, alpha, beta);
    result.right_matrix.row_count = n;
    result.right_matrix.column_count = k;
    result.right_matrix.operation = .transposed;
    return result;
}

test "native NT rectangular padded independent widened oracle exercises original transpose packing" {
    const shapes = [_][3]usize{ .{ 1, 9, 19 }, .{ 9, 1, 19 }, .{ 3, 5, 7 }, .{ 33, 17, 67 }, .{ 5, 3, 2049 }, .{ 3, 1025, 65 } };
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        for (shapes) |shape| {
            const m, const n, const k = shape;
            const lda = m + 2;
            const ldb = n + 3;
            const ldc = m + 4;
            const a = try std.testing.allocator.alloc(f64, lda * k);
            defer std.testing.allocator.free(a);
            const b = try std.testing.allocator.alloc(f64, ldb * k);
            defer std.testing.allocator.free(b);
            const output = try std.testing.allocator.alloc(f64, ldc * n);
            defer std.testing.allocator.free(output);
            @memset(a, -991);
            @memset(b, -997);
            @memset(output, 17);
            for (0..k) |q| {
                for (0..m) |i| a[i + q * lda] = sampleTN(i, q, 7);
                for (0..n) |j| b[j + q * ldb] = sampleTN(q, j, 13);
            }
            const before = submissions;
            const before_allocations = allocations;
            try native.matrixMultiplyF64NT(&fixture.context, ntArgs(a, b, output, @intCast(m), @intCast(n), @intCast(k), @intCast(lda), @intCast(ldb), @intCast(ldc), 0.75, -0.25), &fixture.report);
            for (0..n) |j| for (0..ldc) |i| {
                if (i >= m) {
                    try std.testing.expectEqual(@as(f64, 17), output[i + j * ldc]);
                } else {
                    // Independent physical NT indexing, widened accumulation;
                    // neither the pack helper nor the NN/TN implementation is an oracle.
                    var sum: f128 = 0;
                    for (0..k) |q| sum += @as(f128, a[i + q * lda]) * @as(f128, b[j + q * ldb]);
                    const expected: f64 = @floatCast(0.75 * sum - 0.25 * 17);
                    try std.testing.expectApproxEqAbs(expected, output[i + j * ldc], 1e-10);
                }
            };
            try std.testing.expectEqual(@as(usize, 2), submissions - before);
            try std.testing.expectEqual(@as(usize, 1), allocations - before_allocations);
            try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
            try std.testing.expectEqual(@as(usize, 0), live_scratch);
        }
    }
}

test "native long NT borrows physical panels within the provider budget on AArch64" {
    @setFloatMode(.strict);
    const builtin = @import("builtin");
    const direct = comptime builtin.target.cpu.arch == .aarch64 and
        builtin.zig_backend == .stage2_llvm and
        builtin.target.cpu.hasAll(.aarch64, &.{ .neon, .fp_armv8 });
    const m = 9;
    const n = 65;
    const k = 8193;
    const ld = n + 4;
    const ldc = m + 3;
    // The ordinary transpose alone exceeds the Fixture's 4 MiB provider
    // budget. The inputs are borrowed, padded and deliberately overlapping.
    comptime std.debug.assert(k * n * @sizeOf(f64) > 4 * 1024 * 1024);
    const input = try std.testing.allocator.alloc(f64, ld * k);
    defer std.testing.allocator.free(input);
    @memset(input, std.math.nan(f64));
    for (0..k) |q| for (0..n + 1) |i| {
        input[q * ld + i] = sampleTN(i, q, 19);
    };
    var output: [ldc * n]f64 = undefined;
    @memset(&output, 617);
    for (0..n) |j| @memset(output[j * ldc ..][0..m], std.math.nan(f64));

    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    var request = ntArgs(input, input[1..], &output, m, n, k, ld, ld, ldc, 1, -0.0);
    if (direct) {
        try native.matrixMultiplyF64NT(&fixture.context, request, &fixture.report);
        try std.testing.expectEqual(@as(usize, 1), allocations);
    } else {
        // Other targets still use the packed ordinary NT planner. The
        // explicitly requested ordered method provides the same oracle case.
        try std.testing.expectError(error.ResourceBudgetExceeded, native.matrixMultiplyF64NT(&fixture.context, request, &fixture.report));
        try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
        try std.testing.expectEqual(@as(usize, 0), submissions);
        for (0..n) |j| for (0..m) |i| try std.testing.expect(std.math.isNan(output[j * ldc + i]));
        try native.matrixMultiplyF64NTOrdered(&fixture.context, request, &fixture.report);
        try std.testing.expectEqual(@as(usize, 2), allocations);
    }
    try std.testing.expectEqual(@as(usize, 1), submissions);
    try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
    try std.testing.expectEqual(execution.SubmissionState.quiescent, fixture.report.provider.state);
    try std.testing.expect(callbacks.load(.monotonic) > 0);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    for (0..n) |j| {
        for (0..m) |i| {
            var sum: f64 = 0;
            for (0..k) |q| sum = @mulAdd(f64, input[q * ld + i], input[q * ld + j + 1], sum);
            try std.testing.expectEqual(@as(u64, @bitCast(sum)), @as(u64, @bitCast(output[j * ldc + i])));
        }
        for (m..ldc) |i| try std.testing.expectEqual(@as(f64, 617), output[j * ldc + i]);
    }
    for (0..k) |q| {
        for (0..n + 1) |i| try std.testing.expectEqual(sampleTN(i, q, 19), input[q * ld + i]);
        for (n + 1..ld) |i| try std.testing.expect(std.math.isNan(input[q * ld + i]));
    }

    // Changes in either scaling coefficient retain the packed planner.
    // Allocation rejection must happen before a worker observes the output.
    for ([_][2]f64{ .{ 0.75, 0 }, .{ 1, 0.25 } }) |scale| {
        @memset(&output, 617);
        request.product_scale = scale[0];
        request.result_scale = scale[1];
        const before = allocations;
        try std.testing.expectError(error.ResourceBudgetExceeded, native.matrixMultiplyF64NT(&fixture.context, request, &fixture.report));
        try std.testing.expectEqual(before + 1, allocations);
        try std.testing.expectEqual(@as(usize, 1), submissions);
        try std.testing.expectEqualDeep(execution.CallReport{ .provider = .{ .stage = .scratch_allocate, .returned_status = c.HETERIS_BUDGET_EXCEEDED } }, fixture.report);
        for (output) |value| try std.testing.expectEqual(@as(f64, 617), value);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
    }
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
}

test "native NT zero scaling empty output and IEEE data retain explicit provider semantics" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    var output = [_]f64{ std.math.nan(f64), std.math.nan(f64), 99, std.math.nan(f64), std.math.nan(f64), 99 };
    try native.matrixMultiplyF64NT(&fixture.context, ntArgs(&.{}, &.{}, &output, 2, 2, 0, 0, 0, 3, 1, 0), &fixture.report);
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 99, 0, 0, 99 }, &output);
    const nan: [4]f64 = @splat(std.math.nan(f64));
    output = .{ 2, 3, 99, 4, 5, 99 };
    try native.matrixMultiplyF64NT(&fixture.context, ntArgs(&nan, &nan, &output, 2, 2, 2, 2, 2, 3, -0.0, 2), &fixture.report);
    try std.testing.expectEqualSlices(f64, &.{ 4, 6, 99, 8, 10, 99 }, &output);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try std.testing.expectEqual(@as(usize, 2), allocations);
    output = .{ std.math.nan(f64), std.math.nan(f64), 99, std.math.nan(f64), std.math.nan(f64), 99 };
    const finite = [_]f64{ 1, 2, 3, 4 };
    try native.matrixMultiplyF64NT(&fixture.context, ntArgs(&finite, &finite, &output, 2, 2, 2, 2, 2, 3, 1, 0), &fixture.report);
    try std.testing.expectEqualSlices(f64, &.{ 10, 14, 99, 14, 20, 99 }, &output);
    try native.matrixMultiplyF64NT(&fixture.context, ntArgs(&nan, &finite, &output, 2, 2, 2, 2, 2, 3, 1, 0), &fixture.report);
    try std.testing.expect(std.math.isNan(output[0]));
    const before = allocations;
    const before_submit = submissions;
    try native.matrixMultiplyF64NT(&fixture.context, ntArgs(&.{}, &.{}, &.{}, 0, 2, 0, 0, 0, 0, 1, 0), &fixture.report);
    try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
    try std.testing.expectEqual(before, allocations);
    try std.testing.expectEqual(before_submit, submissions);
}

test "native NT physical validation aliases transforms and closing precede resources" {
    var fixture: Fixture = .{};
    try fixture.init(1);
    defer fixture.deinit();
    const input = [_]f64{ 1, 2, 3, 4, 5, 6 };
    var output = [_]f64{ 7, 7, 7, 7 };
    const request = ntArgs(&input, &input, &output, 2, 2, 3, 2, 2, 2, 1, 0);
    var invalid = request;
    invalid.right_matrix.values = input[0..5];
    try std.testing.expectError(error.BufferTooSmall, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    invalid = request;
    invalid.right_matrix.leading_dimension = 1;
    try std.testing.expectError(error.InvalidLeadingDimension, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    for ([_]@TypeOf(request.right_matrix.operation){ .normal, .adjoint }) |transform| {
        invalid = request;
        invalid.right_matrix.operation = transform;
        try std.testing.expectError(error.Unsupported, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    }
    invalid = request;
    invalid.left_matrix.operation = .transposed;
    try std.testing.expectError(error.Unsupported, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    invalid = request;
    invalid.right_matrix.row_count = 1;
    try std.testing.expectError(error.DimensionMismatch, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    invalid = ntArgs(&output, &input, &output, 2, 2, 2, 2, 2, 2, 0, 0);
    try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    invalid = ntArgs(&input, &output, &output, 2, 2, 2, 2, 2, 2, 0, 0);
    try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    try std.testing.expectEqual(@as(usize, 0), allocations);
    try std.testing.expectEqual(@as(usize, 0), submissions);
    _ = fixture.context.requestClose();
    try std.testing.expectError(error.AliasingNotAllowed, native.matrixMultiplyF64NT(&fixture.context, invalid, &fixture.report));
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64NT(&fixture.context, request, &fixture.report));
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64NT(&fixture.context, ntArgs(&.{}, &.{}, &.{}, 0, 0, 0, 0, 0, 0, 1, 0), &fixture.report));
}

test "native NT rejected unified lease preserves C and terminal allocation diagnostics" {
    for ([_]u32{ 1, 2 }) |limit| for ([_]i32{ c.HETERIS_BUDGET_EXCEEDED, c.HETERIS_OUT_OF_MEMORY }) |status| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        fail_allocation = 1;
        allocation_status = status;
        var output = [_]f64{ 7, 7, 7, 7 };
        const input = [_]f64{ 1, 2, 3, 4 };
        const expected: native.NativeError = if (status == c.HETERIS_BUDGET_EXCEEDED) error.ResourceBudgetExceeded else error.OutOfMemory;
        try std.testing.expectError(expected, native.matrixMultiplyF64NT(&fixture.context, ntArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report));
        try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &output);
        try std.testing.expectEqualDeep(execution.CallReport{ .provider = .{ .stage = .scratch_allocate, .returned_status = status } }, fixture.report);
        try std.testing.expectEqual(@as(usize, 1), allocations);
        try std.testing.expectEqual(@as(usize, 0), submissions);
        try std.testing.expectEqual(@as(usize, 0), live_scratch);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
        try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
        fail_allocation = 0;
        // An explicit subsequent request proves cleanup; no implicit replay.
        try native.matrixMultiplyF64NT(&fixture.context, ntArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report);
        try std.testing.expectEqualSlices(f64, &.{ 17, 21, 21, 27 }, &output);
    };
}

test "native NT both bulks preserve exact rejection execution and callback diagnostics without replay" {
    for ([_]u32{ 1, 2 }) |limit| for ([_]BulkFailure{ .reject, .execution, .callback }) |failure| {
        for (1..3) |phase| {
            var fixture: Fixture = .{};
            try fixture.init(limit);
            defer fixture.deinit();
            fail_submission = phase;
            bulk_failure = failure;
            var output = [_]f64{ 7, 7, 7, 7 };
            const input = [_]f64{ 1, 2, 3, 4 };
            const expected: native.NativeError = switch (failure) {
                .reject => error.ProviderRejected,
                .execution => error.ProviderExecutionFailed,
                .callback => error.ProviderCallbackFailed,
                .none => unreachable,
            };
            try std.testing.expectError(expected, native.matrixMultiplyF64NT(&fixture.context, ntArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report));
            try std.testing.expectEqual(phase, submissions);
            try expectBulkDiagnostic(fixture.report, phase);
            if (phase == 1 or failure == .reject) {
                try std.testing.expectEqual(execution.OutputState.unchanged, fixture.report.output);
                try std.testing.expectEqualSlices(f64, &.{ 7, 7, 7, 7 }, &output);
            } else {
                try std.testing.expectEqual(execution.OutputState.partial_or_invalid, fixture.report.output);
                const full = [_]f64{ 17, 21, 21, 27 };
                for (output, full) |value, complete| try std.testing.expect(value == 7 or value == complete);
            }
            try std.testing.expectEqual(@as(usize, 1), allocations);
            try std.testing.expectEqual(@as(usize, 0), live_scratch);
            try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().resource_pins);
        }
    };
}

test "native NT close after quiescent packing keeps one admission and packed lease through C" {
    var fixture: Fixture = .{};
    try fixture.init(2);
    defer fixture.deinit();
    close_after_packing = &fixture.context;
    var output = [_]f64{ 7, 7, 7, 7 };
    const input = [_]f64{ 1, 2, 3, 4 };
    try native.matrixMultiplyF64NT(&fixture.context, ntArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report);
    try std.testing.expect(close_was_busy);
    try std.testing.expect(second_phase_admitted);
    try std.testing.expectEqualSlices(f64, &.{ 17, 21, 21, 27 }, &output);
    try std.testing.expectEqual(@as(usize, 2), submissions);
    try expectBulkDiagnostic(fixture.report, 2);
    try std.testing.expectEqual(@as(usize, 1), allocations);
    try std.testing.expectEqual(@as(usize, 0), live_scratch);
    try std.testing.expectEqual(@as(usize, 0), fixture.context.snapshot().active_operations);
    try std.testing.expectError(error.ContextClosing, native.matrixMultiplyF64NT(&fixture.context, ntArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 1), &fixture.report));
    // Closing one mathematical Context must leave the shared Runtime usable.
    var other_binding = try resource_adapter.Binding.init(&fixture.source, .{}, &fixture.report);
    var other = execution.Context.initResources(other_binding.port());
    try native.matrixMultiplyF64NT(&other, ntArgs(&input, &input, &output, 2, 2, 2, 2, 2, 2, 1, 0), &fixture.report);
    _ = other.requestClose();
    try std.testing.expect(other.tryProgressClose(&fixture.report) == .closed);
}

test "native tall shallow NN reuses disjoint row tasks with padded tails and strict FMA order" {
    @setFloatMode(.strict);
    const allocator = std.testing.allocator;
    const shapes = [_]struct { m: usize, n: usize, k: usize }{
        .{ .m = 4095, .n = 15, .k = 4 }, // immediately before row-tile threshold
        .{ .m = 4097, .n = 15, .k = 4 },
        .{ .m = 4097, .n = 3, .k = 2 }, // one complete coefficient pair
        .{ .m = 4101, .n = 7, .k = 3 }, // pair plus scalar K tail
        .{ .m = 4103, .n = 15, .k = 16 },
        .{ .m = 4111, .n = 11, .k = 9 },
        .{ .m = 4099, .n = 16, .k = 32 },
        .{ .m = 4098, .n = 1, .k = 1 },
        .{ .m = 4097, .n = 17, .k = 4 }, // first partial column tile
        .{ .m = 4099, .n = 33, .k = 9 },
        .{ .m = 17, .n = 65, .k = 4 },
        .{ .m = 4097, .n = 95, .k = 4 },
        .{ .m = 4098, .n = 97, .k = 4 }, // beyond column limit
        .{ .m = 4097, .n = 15, .k = 33 }, // beyond shallow-depth threshold
    };
    for ([_]u32{ 1, 2 }) |limit| {
        var fixture: Fixture = .{};
        try fixture.init(limit);
        defer fixture.deinit();
        var calls: usize = 0;
        for (shapes) |shape| {
            const m = shape.m;
            const n = shape.n;
            const k = shape.k;
            const lda = m + 3;
            const ldb = k + 2;
            const ldc = m + 5;
            const a = try allocator.alloc(f64, lda * k);
            defer allocator.free(a);
            const b = try allocator.alloc(f64, ldb * n);
            defer allocator.free(b);
            const out = try allocator.alloc(f64, ldc * n);
            defer allocator.free(out);
            @memset(a, 913);
            @memset(b, -731);
            for (0..k) |d| for (0..m) |i| {
                a[d * lda + i] = (@as(f64, @floatFromInt((d * 31 + i * 17 + 7) % 113)) - 56) / 37;
            };
            for (0..n) |j| for (0..k) |d| {
                b[j * ldb + d] = (@as(f64, @floatFromInt((j * 29 + d * 13 + 5) % 103)) - 51) / 41;
            };
            // General alpha/beta, direct beta-zero (including poison),
            // and the AB density-contraction accumulate case.
            const params = [_][2]f64{ .{ -1.125, -0.375 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0.875, -0.0 } };
            for (params) |param| {
                const alpha = param[0];
                const beta = param[1];
                @memset(out, 617);
                for (0..n) |j| for (0..m) |i| {
                    out[j * ldc + i] = if (beta == 0) std.math.nan(f64) else (@as(f64, @floatFromInt((j * 11 + i * 19) % 67)) - 33) / 23;
                };
                try native.matrixMultiplyF64NN(&fixture.context, args(a, b, out, @intCast(m), @intCast(n), @intCast(k), @intCast(lda), @intCast(ldb), @intCast(ldc), alpha, beta), &fixture.report);
                calls += 1;
                try std.testing.expectEqual(execution.OutputState.complete, fixture.report.output);
                try std.testing.expectEqual(fixture.report.provider.callbacks_started, fixture.report.provider.callbacks_completed);
                try std.testing.expectEqual(@as(usize, limit), @as(usize, @intCast(fixture.report.provider.callbacks_started)));
                for (0..n) |j| {
                    for (0..m) |i| {
                        var sum: f64 = 0;
                        for (0..k) |d| sum = @mulAdd(f64, a[d * lda + i], b[j * ldb + d], sum);
                        const old = if (beta == 0) @as(f64, 0) else (@as(f64, @floatFromInt((j * 11 + i * 19) % 67)) - 33) / 23;
                        const expected = if (alpha == 1 and beta == 0) sum else @mulAdd(f64, alpha, sum, if (beta == 1) old else beta * old);
                        try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(out[j * ldc + i])));
                    }
                    for (m..ldc) |i| try std.testing.expectEqual(@as(f64, 617), out[j * ldc + i]);
                }
            }
            for (0..k) |d| for (m..lda) |i| try std.testing.expectEqual(@as(f64, 913), a[d * lda + i]);
            for (0..n) |j| for (k..ldb) |d| try std.testing.expectEqual(@as(f64, -731), b[j * ldb + d]);
        }
        try std.testing.expectEqual(calls, allocations);
        try std.testing.expectEqual(calls, submissions);
        try std.testing.expectEqual(calls * limit, callbacks.load(.monotonic));
    }
}
