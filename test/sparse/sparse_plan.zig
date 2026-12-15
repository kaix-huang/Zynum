// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
const std = @import("std");
const z = @import("zynum");
const t = std.testing;

fn bitsEqual(comptime T: type, expected: []const T, actual: []const T) !void {
    const U = if (T == f32) u32 else u64;
    try t.expectEqual(expected.len, actual.len);
    for (expected, actual) |lhs, rhs| {
        if (std.math.isNan(lhs)) {
            try t.expect(std.math.isNan(rhs));
        } else {
            try t.expectEqual(@as(U, @bitCast(lhs)), @as(U, @bitCast(rhs)));
        }
    }
}

fn oracle(comptime T: type, offsets: []const i32, indices: []const i32, values: []const T, input: []const T, output: []T, alpha: T, beta: T, transposed: bool) void {
    @setFloatMode(.strict);
    if (alpha == 0 or values.len == 0 or transposed) {
        for (output) |*y| {
            if (beta == 0) y.* = 0 else if (beta != 1) y.* *= beta;
        }
        if (alpha == 0 or values.len == 0) return;
    }
    for (offsets[0 .. offsets.len - 1], offsets[1..], 0..) |begin, end, row| {
        var sum: T = 0;
        for (@as(usize, @intCast(begin))..@as(usize, @intCast(end))) |p| {
            const col: usize = @intCast(indices[p]);
            if (transposed) {
                output[col] += alpha * (values[p] * input[row]);
            } else {
                sum += values[p] * input[col];
            }
        }
        if (!transposed) {
            const old: T = if (beta == 0) 0 else if (beta == 1) output[row] else beta * output[row];
            output[row] = old + alpha * sum;
        }
    }
}

fn fixture(comptime T: type, comptime rows: usize) type {
    return struct {
        offsets: [rows + 1]i32 = undefined,
        indices: [rows * 9]i32 = undefined,
        values: [rows * 9]T = undefined,
        nnz: usize = 0,

        fn init(poison: bool) @This() {
            var f: @This() = .{};
            for (0..rows) |row| {
                f.offsets[row] = @intCast(f.nnz);
                const n = if (row % 7 == 0) 0 else 1 + row * 3 % 9;
                for (0..n) |p| {
                    const k = if (row % 5 == 0 and p == 3) 0 else p;
                    f.indices[f.nnz] = @intCast((row + k * 9) % 19);
                    f.values[f.nnz] = if (poison and f.nnz % 17 == 0)
                        std.math.inf(T)
                    else if (row % 11 == 0 and p % 2 == 0)
                        -0.0
                    else
                        @as(T, @floatFromInt(@as(i32, @intCast((f.nnz * 3 + p * 7 + row * 5) % 21)) - 10)) / 3;
                    f.nnz += 1;
                }
            }
            f.offsets[rows] = @intCast(f.nnz);
            return f;
        }
    };
}

test "checked real vector preserves per-row order transpose coefficients and padding" {
    if (comptime !@hasDecl(z, "sparse")) return error.SkipZigTest;
    const sparse = z.sparse;
    inline for (.{ f32, f64 }) |T| {
        inline for (.{ 3, 32, 33, 68 }) |rows| {
            for ([_]bool{ false, true }) |poison| {
                const f = fixture(T, rows).init(poison);
                const m = try sparse.constCsrMatrix(T, i32, &f.offsets, f.indices[0..f.nnz], f.values[0..f.nnz], .{ .row_count = rows, .column_count = 19 });
                for ([_]bool{ false, true }) |tr| {
                    const current = if (tr) m.adjoint() else m;
                    const ni: usize = if (tr) rows else 19;
                    const no = if (tr) @as(usize, 19) else rows;
                    var x: [rows + 23]T = undefined;
                    for (&x, 0..) |*value, j| value.* = @as(T, @floatFromInt(@as(i32, @intCast(j % 7)) - 3)) / 11;
                    const saved_x = x;
                    for ([_][2]T{ .{ 1, 0 }, .{ -0.75, 0.5 }, .{ std.math.inf(T), 1 }, .{ 0, -0.5 } }) |scale| {
                        var actual: [rows + 23]T = @splat(5678);
                        for (actual[1..][0..no], 0..) |*value, j| value.* = if (scale[1] == 0) std.math.nan(T) else x[j + 1];
                        var expected = actual;
                        oracle(T, &f.offsets, f.indices[0..f.nnz], f.values[0..f.nnz], x[1..][0..ni], expected[1..][0..no], scale[0], scale[1], tr);
                        try sparse.matrixVectorMultiply(.{ .matrix = current, .input_vector = x[1..][0..ni], .result_vector = actual[1..][0..no], .product_scale = scale[0], .result_scale = scale[1] });
                        try bitsEqual(T, &expected, &actual);
                        try bitsEqual(T, &saved_x, &x);
                    }
                }
            }
        }
    }
}

test "checked descriptors reject corrupt metadata and aliased output before mutation" {
    if (comptime !@hasDecl(z, "sparse")) return error.SkipZigTest;
    const sparse = z.sparse;
    var offsets = [_]i32{ 0, 2, 3 };
    var ordinals = [_]i32{ 0, 1, 1 };
    var coefficients = [_]f32{ 2, 3, 4, 555 };
    const matrix = try sparse.constCsrMatrix(f32, i32, &offsets, &ordinals, coefficients[0..3], .{ .row_count = 2, .column_count = 2 });
    var out = [_]f32{ 8, 9 };
    const before = out;
    const input = [_]f32{ 2, -1 };
    offsets[1] = 4;
    try t.expectError(error.InvalidRowOffsets, sparse.matrixVectorMultiply(.{ .matrix = matrix, .input_vector = &input, .result_vector = &out, .product_scale = @as(f32, 0) }));
    offsets[1] = 2;
    ordinals[1] = 2;
    try t.expectError(error.InvalidColumnIndex, sparse.matrixVectorMultiply(.{ .matrix = matrix, .input_vector = &input, .result_vector = &out }));
    ordinals[1] = 1;
    try t.expectError(error.AliasingNotAllowed, sparse.matrixVectorMultiply(.{ .matrix = matrix, .input_vector = &out, .result_vector = &out }));
    const old_coefficients = coefficients;
    try t.expectError(error.AliasingNotAllowed, sparse.matrixVectorMultiply(.{ .matrix = matrix, .input_vector = &input, .result_vector = coefficients[2..4] }));
    const metadata: *[3]f32 = @ptrCast(&ordinals);
    try t.expectError(error.AliasingNotAllowed, sparse.matrixVectorMultiply(.{ .matrix = matrix, .input_vector = &input, .result_vector = metadata[0..2] }));
    try bitsEqual(f32, &before, &out);
    try bitsEqual(f32, &old_coefficients, &coefficients);
    try t.expectEqualDeep([_]i32{ 0, 1, 1 }, ordinals);
}

test "prepared CSR snapshots detach from storage and account exactly one explicit call" {
    inline for (.{ f32, f64 }) |T| {
        const Plan = z.explicit.PreparedCsrVector(T, i32);
        const rows = 69;
        var f = fixture(T, rows).init(false);
        const csr: Plan.Source = .{ .row_offsets = &f.offsets, .column_indices = f.indices[0..f.nnz], .values = f.values[0..f.nnz], .row_count = rows, .column_count = 19 };
        var input: [19]T = undefined;
        for (&input, 0..) |*x, j| x.* = @as(T, @floatFromInt(@as(i32, @intCast(j)) - 10)) / 7;
        const saved = input;
        var expected: [rows + 2]T = @splat(87);
        oracle(T, csr.row_offsets, csr.column_indices, csr.values, &input, expected[1..][0..rows], -0.75, 0.5, false);
        const plan = try Plan.create(t.allocator, csr);
        defer plan.destroy();
        @memset(&f.offsets, -1);
        @memset(&f.indices, -1);
        @memset(&f.values, std.math.nan(T));
        var resource = z.execution.SerialResources.init(t.failing_allocator, 0);
        var ctx = resource.initContext();
        z.execution.Context.testing.configure(&ctx, 1, null);
        var output: [rows + 2]T = @splat(87);
        var occupied = try ctx.begin();
        try t.expectError(error.CounterOverflow, plan.execute(&ctx, &input, output[1..][0..rows], -0.75, 0.5));
        try t.expectEqual(1, ctx.snapshot().active_operations);
        occupied.end();
        try plan.execute(&ctx, &input, output[1..][0..rows], -0.75, 0.5);
        try bitsEqual(T, &expected, &output);
        try bitsEqual(T, &saved, &input);
        try t.expectEqual(0, ctx.snapshot().active_operations);
        try t.expectEqual(0, ctx.snapshot().resource_pins);
        try t.expectError(error.DimensionMismatch, plan.execute(&ctx, &input, &output, 1, 0));
        const arena: [rows + 2]T = @splat(7);
        var joint = arena;
        try t.expectError(error.AliasingNotAllowed, plan.execute(&ctx, joint[0..19], joint[1..][0..rows], 1, 0));
        try bitsEqual(T, &arena, &joint);
        try t.expectEqual(0, ctx.snapshot().active_operations);
        _ = ctx.requestClose();
        var report: z.execution.CallReport = .{};
        try t.expectEqual(.closed, ctx.tryProgressClose(&report));
        try t.expectError(error.Closing, plan.execute(&ctx, &input, output[1..][0..rows], 1, 0));
        try bitsEqual(T, &expected, &output);
    }
}

test "prepared constructor rejects malformed mixed widths unsupported transform and allocation failure" {
    const Plan = z.explicit.PreparedCsrVector(f64, u32);
    const Csr = Plan.SourceWithOffsets(i64);
    var csr: Csr = .{ .row_offsets = &.{ 0, 2 }, .column_indices = &.{0}, .values = &.{1}, .row_count = 1, .column_count = 1 };
    try t.expectError(error.InvalidRowOffsets, Plan.create(t.allocator, csr));
    csr.row_offsets = &.{ 0, 1 };
    csr.column_indices = &.{1};
    try t.expectError(error.InvalidColumnIndex, Plan.create(t.allocator, csr));
    csr.column_indices = &.{0};
    csr.operation = .transposed;
    try t.expectError(error.UnsupportedTransform, Plan.create(t.allocator, csr));
    csr.operation = .normal;
    try t.expectError(error.OutOfMemory, Plan.create(t.failing_allocator, csr));
    const check = struct {
        fn run(allocator: std.mem.Allocator, source: Csr) !void {
            const plan = try Plan.create(allocator, source);
            defer plan.destroy();
        }
    }.run;
    try t.checkAllAllocationFailures(t.allocator, check, .{csr});
    csr.row_count = std.math.maxInt(usize);
    try t.expectError(error.SizeOverflow, Plan.create(t.allocator, csr));
}

fn testControl() u64 {
    switch (@import("builtin").target.cpu.arch) {
        .x86_64 => {
            var value: u32 = undefined;
            asm volatile ("stmxcsr %[value]"
                : [value] "=m" (value),
                :
                : .{ .memory = true });
            return value;
        },
        .aarch64, .aarch64_be => return asm volatile ("mrs %[value], fpcr"
            : [value] "=r" (-> u64),
            :
            : .{ .memory = true }),
        else => unreachable,
    }
}

fn setTestControl(control: u64) void {
    switch (@import("builtin").target.cpu.arch) {
        .x86_64 => {
            const value: u32 = @intCast(control);
            if (@import("builtin").zig_backend == .stage2_x86_64) {
                asm volatile ("ldmxcsr %[value]"
                    :
                    : [value] "m" (value),
                    : .{ .memory = true });
            } else {
                asm volatile ("ldmxcsr (%[ptr])"
                    :
                    : [ptr] "r" (&value),
                    : .{ .memory = true });
            }
        },
        .aarch64, .aarch64_be => asm volatile ("msr fpcr, %[value]"
            :
            : [value] "r" (control),
            : .{ .memory = true }),
        else => unreachable,
    }
}

fn crossCheckMode(comptime T: type, comptime prepared: bool, ctl: [3]u64, fp_mask: u64) !void {
    const rows = 39;
    var offsets: [rows + 1]i32 = undefined;
    var indices: [rows * 2]i32 = undefined;
    var coefficients: [rows * 2]T = undefined;
    const gap: T = if (T == f32) 0x1p-22 else 0x1p-51;
    const halfway: T = if (T == f32) 0x1p-24 else 0x1p-53;
    const x = [_]T{ 1, 1 - gap, 0.5 };
    for (0..rows) |row| {
        offsets[row] = @intCast(row * 2);
        switch (row % 3) {
            0 => {
                indices[row * 2] = 0;
                indices[row * 2 + 1] = 1;
                coefficients[row * 2] = -1;
                coefficients[row * 2 + 1] = 1 + gap;
            },
            1 => {
                indices[row * 2] = 2;
                indices[row * 2 + 1] = 0;
                coefficients[row * 2] = std.math.floatMin(T);
                coefficients[row * 2 + 1] = 0;
            },
            else => {
                indices[row * 2] = 0;
                indices[row * 2 + 1] = 0;
                coefficients[row * 2] = 1;
                coefficients[row * 2 + 1] = halfway;
            },
        }
    }
    offsets[rows] = rows * 2;
    const Plan = if (prepared) z.explicit.PreparedCsrVector(T, i32) else void;
    const source: if (prepared) Plan.Source else z.sparse.ConstCsrMatrix(T, i32) = .{
        .values = &coefficients,
        .column_indices = &indices,
        .row_offsets = &offsets,
        .row_count = rows,
        .column_count = x.len,
    };
    const handle = if (prepared) try Plan.create(t.allocator, source) else {};
    defer if (prepared) handle.destroy();
    var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
    var context = resources.initContext();
    defer {
        _ = context.requestClose();
        var report: z.execution.CallReport = .{};
        if (context.tryProgressClose(&report) != .closed) @panic("outstanding operation");
    }
    for (ctl, 0..) |mode, index| {
        setTestControl(mode);
        try t.expectEqual(mode & fp_mask, testControl() & fp_mask);
        var out: [rows]T = @splat(std.math.nan(T));
        var expected = out;
        oracle(T, &offsets, &indices, &coefficients, &x, &expected, 1, 0, false);
        if (prepared) {
            try handle.execute(&context, &x, &out, 1, 0);
        } else {
            try z.sparse.matrixVectorMultiply(.{ .matrix = source, .input_vector = &x, .result_vector = &out });
        }
        try bitsEqual(T, &expected, &out);
        try t.expectEqual(mode & fp_mask, testControl() & fp_mask);
        if (index == 0) {
            try t.expectEqual(@as(T, 0), out[0]); // No contraction of a product into the reduction.
            try t.expect(out[1] > 0 and out[1] < std.math.floatMin(T));
            try t.expectEqual(@as(T, 1), out[2]);
        } else if (index == 1) {
            try t.expectEqual(@as(T, 0), out[1]);
        } else {
            try t.expect(out[2] > 1); // Directed rounding was visible to the kernel.
        }
    }
}

test "CSR real execution respects directed rounding and flush controls without contraction" {
    const arch = @import("builtin").target.cpu.arch;
    if (comptime arch != .x86_64 and arch != .aarch64 and arch != .aarch64_be) return error.SkipZigTest;
    const original = testControl();
    defer setTestControl(original);
    const mask: u64 = if (arch == .x86_64) 0xffc0 else std.math.maxInt(u64);
    const nearest: u64 = if (arch == .x86_64) 0x1f80 else 0;
    const flush: u64 = nearest | if (arch == .x86_64) @as(u64, 1 << 15) else 1 << 24;
    const upward: u64 = nearest | if (arch == .x86_64) @as(u64, 1 << 14) else 1 << 22;
    const modes = [3]u64{ nearest, flush, upward };
    inline for (.{ f32, f64 }) |T| {
        if (comptime @hasDecl(z, "sparse")) try crossCheckMode(T, false, modes, mask);
        if (comptime @hasDecl(z.explicit, "PreparedCsrVector")) try crossCheckMode(T, true, modes, mask);
    }
}

test "prepared SpMV rejects output overlapping its opaque owner or the context" {
    const Plan = z.explicit.PreparedCsrVector(f64, i32);
    const csr: Plan.Source = .{
        .row_offsets = &.{ 0, 1 },
        .column_indices = &.{0},
        .values = &.{2},
        .row_count = 1,
        .column_count = 1,
    };
    const plan = try Plan.create(t.allocator, csr);
    defer plan.destroy();
    var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
    var ctx = resources.initContext();
    defer {
        _ = ctx.requestClose();
        var report: z.execution.CallReport = .{};
        if (ctx.tryProgressClose(&report) != .closed) @panic("outstanding operation");
    }
    // Deliberately create writable spans over existing live objects to
    // exercise address checks. No reinterpretation is dereferenced.
    const plan_destination: *[1]f64 = @ptrCast(@alignCast(@constCast(plan)));
    const context_destination: *[1]f64 = @ptrCast(@alignCast(&ctx));
    try t.expectError(error.AliasingNotAllowed, plan.execute(&ctx, &.{3}, plan_destination, 1, 0));
    try t.expectError(error.AliasingNotAllowed, plan.execute(&ctx, &.{3}, context_destination, 1, 0));
    try t.expectError(error.AliasingNotAllowed, plan.execute(&ctx, context_destination, plan_destination, 1, 0));
    try t.expectEqual(0, ctx.snapshot().active_operations);
    var normal_output = [_]f64{std.math.nan(f64)};
    try plan.execute(&ctx, &.{3}, &normal_output, 1, 0);
    try t.expectEqualDeep([_]f64{6}, normal_output);
}

test "prepared plan reclaims the exact odd fixed-buffer allocation for mixed widths" {
    const Plan = z.explicit.PreparedCsrVector(f64, u32);
    const Matrix = Plan.SourceWithOffsets(i64);
    const csr: Matrix = .{
        .row_offsets = &.{ 0, 3, 4, 7 },
        .column_indices = &.{ 0, 1, 2, 1, 0, 1, 2 },
        .values = &.{ 2, 3, 4, 5, 6, 7, 8 },
        .row_count = 3,
        .column_count = 3,
    };
    var arena: [4096]u8 align(64) = @splat(0xd6);
    var fba = std.heap.FixedBufferAllocator.init(arena[1..]);
    const alloc = fba.allocator();
    const prefix = try alloc.alloc(u8, 5);
    @memset(prefix, 0x69);
    const initial = fba.end_index;
    var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
    var ctx = resources.initContext();
    defer {
        _ = ctx.requestClose();
        var report: z.execution.CallReport = .{};
        if (ctx.tryProgressClose(&report) != .closed) @panic("outstanding operation");
    }

    var exact_size: usize = 0;
    for (0..1536) |_| {
        const plan = try Plan.create(alloc, csr);
        const current_size = fba.end_index;
        defer plan.destroy();
        if (exact_size == 0) exact_size = current_size;
        try t.expectEqual(exact_size, current_size);
        var y = [_]f64{ 19, std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), -24 };
        try plan.execute(&ctx, &.{ 1, 2, 3 }, y[1..4], 1, 0);
        try t.expectEqualDeep([_]f64{ 19, 20, 10, 44, -24 }, y);
        try t.expectEqual(@as(u8, 0xd6), arena[1 + current_size]);
        try t.expectEqualSlices(u8, &.{ 0x69, 0x69, 0x69, 0x69, 0x69 }, prefix);
    }
    try t.expectEqual(initial, fba.end_index);
    alloc.free(prefix);
    try t.expectEqual(@as(usize, 0), fba.end_index);

    var tight = std.heap.FixedBufferAllocator.init(arena[1..][0..exact_size]);
    const tight_prefix = try tight.allocator().alloc(u8, 5);
    defer tight.allocator().free(tight_prefix);
    const exact = try Plan.create(tight.allocator(), csr);
    try t.expectEqual(exact_size, tight.end_index);
    exact.destroy();
    try t.expectEqual(initial, tight.end_index);

    var short = std.heap.FixedBufferAllocator.init(arena[1..][0 .. exact_size - 1]);
    const short_prefix = try short.allocator().alloc(u8, 5);
    defer short.allocator().free(short_prefix);
    try t.expectError(error.OutOfMemory, Plan.create(short.allocator(), csr));
    try t.expectEqual(initial, short.end_index);
}

test "prepared zero shapes and empty products own one recoverable allocation" {
    const Plan = z.explicit.PreparedCsrVector(f64, u32);
    const Matrix = Plan.SourceWithOffsets(i64);
    const zero: Matrix = .{
        .row_offsets = &.{0},
        .column_indices = &.{},
        .values = &.{},
        .row_count = 0,
        .column_count = 0,
    };
    var arena: [512]u8 align(64) = undefined;
    var fba = std.heap.FixedBufferAllocator.init(arena[3..]);
    const base = fba.allocator();
    const prefix = try base.alloc(u8, 7);
    var failure = std.testing.FailingAllocator.init(base, .{ .fail_index = 1 });
    const plan = try Plan.create(failure.allocator(), zero);
    try t.expectEqual(@as(usize, 1), failure.allocations);
    var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
    var ctx = resources.initContext();
    defer {
        _ = ctx.requestClose();
        var report: z.execution.CallReport = .{};
        if (ctx.tryProgressClose(&report) != .closed) @panic("outstanding operation");
    }
    try plan.execute(&ctx, &.{}, &.{}, 1, 0);
    plan.destroy();
    try t.expectEqual(@as(usize, 1), failure.deallocations);
    try t.expectEqual(failure.allocated_bytes, failure.freed_bytes);
    try t.expectEqual(prefix.len, fba.end_index);

    const empty: Matrix = .{
        .row_offsets = &.{ 0, 0, 0 },
        .column_indices = &.{},
        .values = &.{},
        .row_count = 2,
        .column_count = 0,
    };
    const second = try Plan.create(base, empty);
    var out = [_]f64{ 3, 7 };
    try second.execute(&ctx, &.{}, &out, std.math.inf(f64), -2);
    try t.expectEqualDeep([_]f64{ -6, -14 }, out);
    second.destroy();
    try t.expectEqual(prefix.len, fba.end_index);
    base.free(prefix);
    try t.expectEqual(@as(usize, 0), fba.end_index);
}

test "prepared SpMV rejects external spans intersecting only packed headroom or slack" {
    if (comptime !@hasDecl(z.explicit, "PreparedCsrVector") or @sizeOf(usize) < 8) return error.SkipZigTest;
    const Plan = z.explicit.PreparedCsrVector(f32, i32);
    const Csr = Plan.SourceWithOffsets(u64);
    const csr: Csr = .{
        .row_offsets = &.{ 0, 1 },
        .column_indices = &.{0},
        .values = &.{2},
        .row_count = 1,
        .column_count = 1,
    };
    var arena: [512]u8 align(64) = @splat(0xdc);
    var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
    var ctx = resources.initContext();
    defer {
        _ = ctx.requestClose();
        var report: z.execution.CallReport = .{};
        if (ctx.tryProgressClose(&report) != .closed) @panic("outstanding operation");
    }

    var unaligned = std.heap.FixedBufferAllocator.init(arena[1..]);
    const first = try Plan.create(unaligned.allocator(), csr);
    const head_start = @intFromPtr(arena[4..].ptr);
    try t.expect(head_start + @sizeOf(f32) <= @intFromPtr(first));
    const head = std.mem.bytesAsSlice(f32, @as([]align(4) u8, arena[4..8]));
    try t.expectError(error.AliasingNotAllowed, first.execute(&ctx, &.{1}, head, 1, 0));
    var out = [_]f32{29};
    try t.expectError(error.AliasingNotAllowed, first.execute(&ctx, head, &out, 1, 0));
    try t.expectEqualDeep([_]f32{29}, out);
    first.destroy();
    try t.expectEqual(@as(usize, 0), unaligned.end_index);

    var aligned = std.heap.FixedBufferAllocator.init(&arena);
    const last = try Plan.create(aligned.allocator(), csr);
    const reserved_end = aligned.end_index;
    const tail_at = (reserved_end - @sizeOf(f32)) & ~@as(usize, @alignOf(f32) - 1);
    // On this 64-bit target the two leading slack scenarios are 7:0 and 0:7.
    // With array sizes divisible by four, this final four-byte span lies
    // inside the latter's slack while fitting exactly in the backing store.
    try t.expectEqual(@as(usize, 3), reserved_end - (tail_at + @sizeOf(f32)));
    const tail = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(arena[tail_at..][0..4])));
    try t.expectError(error.AliasingNotAllowed, last.execute(&ctx, &.{1}, tail, 1, 0));
    try t.expectError(error.AliasingNotAllowed, last.execute(&ctx, tail, &out, 1, 0));
    try t.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
    try last.execute(&ctx, &.{4}, &out, 1, 0);
    try t.expectEqualDeep([_]f32{8}, out);
    last.destroy();
    try t.expectEqual(@as(usize, 0), aligned.end_index);
}

test "prepared CSR rejects construction when the arena overlaps any source buffer" {
    const Plan = z.explicit.PreparedCsrVector(f64, u32);
    const Matrix = Plan.SourceWithOffsets(i64);
    var raw: [2048]u8 align(64) = @splat(0xb7);
    const offsets = std.mem.bytesAsSlice(i64, @as([]align(8) u8, raw[0..16]));
    const cols = std.mem.bytesAsSlice(u32, @as([]align(4) u8, raw[512..516]));
    const values = std.mem.bytesAsSlice(f64, @as([]align(8) u8, raw[1024..1032]));
    @memcpy(offsets, &[_]i64{ 0, 1 });
    @memcpy(cols, &[_]u32{0});
    @memcpy(values, &[_]f64{2});
    const csr: Matrix = .{
        .row_offsets = offsets,
        .column_indices = cols,
        .values = values,
        .row_count = 1,
        .column_count = 1,
    };
    const before = raw;
    for ([_]usize{ 0, 512, 1024 }) |at| {
        var fba = std.heap.FixedBufferAllocator.init(raw[at..][0..256]);
        try t.expectError(error.AliasingNotAllowed, Plan.create(fba.allocator(), csr));
        try t.expectEqual(@as(usize, 0), fba.end_index);
        try t.expectEqualSlices(u8, &before, &raw);
    }
}

fn closePatternContext(context: *z.execution.Context) void {
    _ = context.requestClose();
    var report: z.execution.CallReport = .{};
    if (context.tryProgressClose(&report) != .closed) @panic("outstanding operation");
}

test "prepared CSR composes in Chebyshev and Lanczos under a single admission" {
    inline for (.{ f32, f64 }) |T| {
        const Plan = z.explicit.PreparedCsrVector(T, i32);
        const Operator = z.patterns.Operator(T);
        var values = [_]T{ 0.25, 0.25, -0.5 };
        const plan = try Plan.create(t.allocator, Plan.Source{
            .row_offsets = &.{ 0, 2, 3 },
            .column_indices = &.{ 0, 0, 1 },
            .values = &values,
            .row_count = 2,
            .column_count = 2,
        });
        defer plan.destroy();
        @memset(&values, std.math.nan(T));
        const action = try plan.asOperator();
        try t.expectEqual(@as(usize, 2), try action.workspaceElements());
        const shifted = Operator.affine(&action, 1, 0.25);
        const series = Operator.scaledChebyshev(&shifted, &.{ 0, 0, 1 });
        const steps = [_]Operator{ series, action };
        const nested = Operator.compose(2, &steps);

        var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
        var ctx = resources.initContext();
        defer closePatternContext(&ctx);
        z.execution.Context.testing.configure(&ctx, 1, null);

        const length = try nested.workspaceElements();
        var work: [24]T = @splat(97);
        var output = [2]T{ 71, 83 };
        var shortened = action;
        shortened.vector_length = 1;
        const full_input = [2]T{ 4, 8 };
        try t.expectError(error.DimensionMismatch, shortened.apply(&ctx, full_input[0..1], output[0..1], &work));
        try bitsEqual(T, &.{ 71, 83 }, &output);
        // The pattern may poison its first publication slot. The remaining
        // scratch must stay intact when the plan rejects the wrong length.
        try t.expectEqual(@as(T, 97), work[1]);
        try t.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
        try nested.apply(&ctx, &.{ 4, 8 }, &output, &work);
        try bitsEqual(T, &.{ 0.25, 3.5 }, &output);
        try t.expectEqual(@as(T, 97), work[length]);
        try t.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);

        const Failing = struct {
            fn apply(_: *const void, _: []const T, _: []T, _: []T) error{InjectedFailure}!void {
                return error.InjectedFailure;
            }
        };
        const state: void = {};
        const failing = Operator.fromCallback(void, &state, 2, 0, Failing.apply);
        const failing_steps = [_]Operator{ nested, failing };
        const failing_chain = Operator.compose(2, &failing_steps);
        try t.expectError(error.InjectedFailure, failing_chain.apply(&ctx, &.{ 4, 8 }, &output, &work));
        try bitsEqual(T, &.{ 0.25, 3.5 }, &output);

        var vectors: [8]T = undefined;
        var real: [8]T = undefined;
        const ritz = try action.lanczos(&ctx, &.{ 1, 1 }, .{ .max_order = 2, .ritz_tolerance = 0 }, .{ .vectors = &vectors, .real = &real });
        const tolerance: T = 64 * std.math.floatEps(T);
        try t.expectEqual(@as(usize, 2), ritz.action_count);
        try t.expectApproxEqAbs(@as(T, -0.5), ritz.minimum, tolerance);
        try t.expectApproxEqAbs(@as(T, 0.5), ritz.maximum, tolerance);
        try t.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
    }
}

test "prepared CSR operator rejects rectangular and mismatched inputs and applies empty products" {
    const Plan = z.explicit.PreparedCsrVector(f64, u32);
    var matrix: Plan.Source = .{
        .row_offsets = &.{ 0, 0, 0 },
        .column_indices = &.{},
        .values = &.{},
        .row_count = 2,
        .column_count = 3,
    };
    const rectangular = try Plan.create(t.allocator, matrix);
    defer rectangular.destroy();
    try t.expectError(error.DimensionMismatch, rectangular.asOperator());

    matrix.column_count = 2;
    const empty = try Plan.create(t.allocator, matrix);
    defer empty.destroy();
    const action = try empty.asOperator();
    var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
    var ctx = resources.initContext();
    defer closePatternContext(&ctx);
    var output = [2]f64{ 19, 23 };
    var work = [2]f64{ 29, 31 };
    try t.expectError(error.DimensionMismatch, action.apply(&ctx, &.{1}, &output, &work));
    try bitsEqual(f64, &.{ 19, 23 }, &output);
    try bitsEqual(f64, &.{ 29, 31 }, &work);
    try action.apply(&ctx, &.{ 3, 5 }, &output, &work);
    try bitsEqual(f64, &.{ 0, 0 }, &output);

    matrix.row_offsets = &.{0};
    matrix.row_count = 0;
    matrix.column_count = 0;
    const zero = try Plan.create(t.allocator, matrix);
    defer zero.destroy();
    const zero_action = try zero.asOperator();
    try t.expectEqual(@as(usize, 0), try zero_action.workspaceElements());
    try zero_action.apply(&ctx, &.{}, &.{}, &.{});
}

test "nested prepared CSR actions protect allocation headroom and slack in preflight" {
    if (comptime @sizeOf(usize) < 8) return error.SkipZigTest;
    const Plan = z.explicit.PreparedCsrVector(f32, i32);
    const Operator = z.patterns.Operator(f32);
    const Context = z.execution.Context;
    const matrix: Plan.Source = .{
        .row_offsets = &.{ 0, 1 },
        .column_indices = &.{0},
        .values = &.{0.5},
        .row_count = 1,
        .column_count = 1,
    };

    var resources = z.execution.SerialResources.init(t.failing_allocator, 0);
    var ctx = resources.initContext();
    defer closePatternContext(&ctx);
    var arena: [512]u8 align(64) = @splat(0xa1);
    var work: [8]f32 = @splat(11);
    var output = [1]f32{13};

    {
        var allocator = std.heap.FixedBufferAllocator.init(arena[1..]);
        const plan = try Plan.create(allocator.allocator(), matrix);
        defer plan.destroy();
        const action = try plan.asOperator();
        const power = Operator.power(&action, 2);
        const nested = Operator.scaledChebyshev(&power, &.{ 0, 1 });
        const head = std.mem.bytesAsSlice(f32, @as([]align(4) u8, arena[4..8]));
        try t.expect(@intFromPtr(head.ptr) + @sizeOf(f32) <= @intFromPtr(plan));
        try t.expectError(error.AliasingNotAllowed, nested.apply(&ctx, &.{4}, head, &work));
        try t.expectEqualSlices(f32, &@as([8]f32, @splat(11)), &work);
    }
    {
        var allocator = std.heap.FixedBufferAllocator.init(&arena);
        const plan = try Plan.create(allocator.allocator(), matrix);
        defer plan.destroy();
        const action = try plan.asOperator();
        const steps = [_]Operator{ action, action };
        const nested = Operator.compose(1, &steps);
        const tail_at = allocator.end_index - 7;
        try t.expectEqual(@as(usize, 0), tail_at % @alignOf(Context));
        // The one-entry F32 plan in the aligned buffer ends with seven bytes
        // of slack. Use spans starting there, outside its packed state.
        const tail_work = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(arena[tail_at..][0 .. 8 * @sizeOf(f32)])));
        try t.expectError(error.AliasingNotAllowed, nested.apply(&ctx, &.{4}, &output, tail_work));
        const tail_context: *Context = @ptrCast(@alignCast(arena[tail_at..][0..@sizeOf(Context)].ptr));
        try t.expectError(error.AliasingNotAllowed, nested.apply(tail_context, &.{4}, &output, &work));
        try bitsEqual(f32, &.{13}, &output);
        try t.expectEqualSlices(f32, &@as([8]f32, @splat(11)), &work);
        try t.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
        try nested.apply(&ctx, &.{4}, &output, &work);
        try bitsEqual(f32, &.{1}, &output);
    }
}
