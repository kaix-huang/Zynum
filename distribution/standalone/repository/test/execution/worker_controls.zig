// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Exercise packing and row/column offsets under mixed denormal controls.
//! A synchronous test provider emulates four workers with gradual underflow.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("zynum");
const E = @import("zynum-execution");
const arm = builtin.cpu.arch == .aarch64;
const x86 = builtin.cpu.arch == .x86_64;
const Control = if (arm) u64 else u32;
const flush: Control = if (arm) 1 << 24 else 0x40;

fn readControl() Control {
    if (arm) return asm volatile ("mrs %[value], fpcr"
        : [value] "=r" (-> u64),
        :
        : .{ .memory = true });
    var control: u32 = undefined;
    asm volatile ("stmxcsr %[value]"
        : [value] "=m" (control),
        :
        : .{ .memory = true });
    return control;
}

fn writeControl(control: Control) void {
    if (arm) {
        asm volatile ("msr fpcr, %[value]"
            :
            : [value] "r" (control),
            : .{ .memory = true });
    } else if (builtin.zig_backend == .stage2_x86_64) {
        // The native assembler takes the memory operand directly.
        asm volatile ("ldmxcsr %[value]"
            :
            : [value] "m" (control),
            : .{ .memory = true });
    } else {
        asm volatile ("ldmxcsr (%[value])"
            :
            : [value] "r" (&control),
            : .{ .memory = true });
    }
}

fn run(_: *anyopaque, batch: *const E.resource_port.TaskBatch, report: *E.CallReport) E.ExecutionError!void {
    const saved = readControl();
    defer writeControl(saved);
    writeControl(if (arm) 0 else 0x1f80);
    for (0..batch.count) |i| batch.task_fn(batch.tasks, i);
    report.provider.stage = .submit;
    report.provider.state = .quiescent;
    report.provider.callbacks_started = @intCast(batch.count);
    report.provider.callbacks_completed = @intCast(batch.count);
    report.output = .complete;
}

fn close(context: *E.Context) void {
    var report: E.CallReport = .{};
    _ = context.requestClose();
    if (context.tryProgressClose(&report) != .closed) @panic("live test resource");
}

fn requireFlushSupport() !void {
    if (comptime (!x86 and !arm) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    if (comptime x86) {
        var state: [512]u8 align(16) = undefined;
        asm volatile ("fxsave (%[state])"
            :
            : [state] "r" (&state),
            : .{ .memory = true });
        if (std.mem.readInt(u32, state[28..32], .little) & flush == 0) return error.SkipZigTest;
    }
}

test "Hermitian diagonals require an encoded imaginary zero even under flushing" {
    try requireFlushSupport();
    var serial = E.SerialResources.init(std.testing.allocator, 0);
    var context = serial.initContext();
    defer close(&context);
    var report: E.CallReport = .{};
    const saved = readControl();
    defer writeControl(saved);
    writeControl(saved | flush);
    const factorize = api.dense.factorization.choleskyFactorize;
    inline for (.{ api.dense.ComplexF32, api.dense.ComplexF64 }) |C| {
        const U = @Int(.unsigned, @bitSizeOf(@FieldType(C, "im")));
        const tiny: U = 1;
        const bits: *const volatile U = &tiny;
        for ([_]api.dense.factorization.Triangle{ .upper, .lower }) |triangle| {
            var data = [_]C{.{ .re = 4, .im = @bitCast(bits.*) }};
            const original = data;
            const a = try api.matrix(C, &data, .{ .row_count = 1, .column_count = 1 });
            try std.testing.expectError(error.InvalidHermitianDiagonal, factorize(&context, C, a, triangle, &report));
            try std.testing.expectEqual(.unchanged, report.output);
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&original), std.mem.asBytes(&data));
            data[0].im = -0.0;
            try std.testing.expectEqual(0, try factorize(&context, C, a, triangle, &report));
            try std.testing.expectEqual(2.0, data[0].re);
            try std.testing.expectEqual(@as(U, 0), @as(U, @bitCast(data[0].im)));
        }
    }
}

test "explicit products partition operands independently of the caller's subnormal controls" {
    try requireFlushSupport();
    var serial = E.SerialResources.init(std.testing.allocator, 65536);
    var native = serial.initContext();
    defer close(&native);
    var port = native.resourcePort().?;
    var table = port.vtable.*;
    table.run_sync = run;
    port.vtable = &table;
    port.parallel_limit = 4;
    var context = E.Context.initResources(port);
    defer close(&context);
    var report: E.CallReport = .{};

    const large = 0x1p1020;
    const alpha: f64 = 0x1p-1023;
    const expected = [_]f64{ 0.125, 0.625, 0.25, 1 };
    const dims = .{ .row_count = 2, .column_count = 2, .leading_dimension = 2 };
    const saved = readControl();
    defer writeControl(saved);
    writeControl(saved | flush);

    const a = try api.constMatrix(f64, &.{ large, large, 0, large }, dims);
    const at = try api.constMatrix(f64, &.{ large, 0, large, large }, dims);
    const b = try api.constMatrix(f64, &.{ 1, 4, 2, 6 }, dims);
    const bt = try api.constMatrix(f64, &.{ 1, 2, 4, 6 }, dims);
    inline for (.{
        .{ a, b, api.dense.matrixMultiplyF64NN },
        .{ at.transposed(), b, api.dense.matrixMultiplyF64TN },
        .{ a, bt.transposed(), api.dense.matrixMultiplyF64NT },
        .{ a, bt.transposed(), api.dense.matrixMultiplyF64NTOrdered },
    }) |trial| {
        var cv: [4]f64 = @splat(std.math.nan(f64));
        try trial[2](&context, .{
            .left_matrix = trial[0],
            .right_matrix = trial[1],
            .result_matrix = try api.matrix(f64, &cv, dims),
            .product_scale = alpha,
        }, &report);
        try std.testing.expectEqualSlices(f64, &expected, &cv);
    }
    const C = api.ComplexF64;
    const z: C = .{ .re = 0, .im = 0 };
    const h: C = .{ .re = large, .im = 0 };
    const ca = try api.constMatrix(C, &.{ h, h, z, h }, dims);
    const cat = try api.constMatrix(C, &.{ h, z, h, h }, dims);
    const one: C = .{ .re = 1, .im = 0 };
    const two: C = .{ .re = 2, .im = 0 };
    const four: C = .{ .re = 4, .im = 0 };
    const six: C = .{ .re = 6, .im = 0 };
    const cb = try api.constMatrix(C, &.{ one, four, two, six }, dims);
    const cbt = try api.constMatrix(C, &.{ one, two, four, six }, dims);
    inline for (.{
        .{ cat.transposed(), cb, api.dense.matrixMultiplyC128TN },
        .{ ca, cbt.adjoint(), api.dense.matrixMultiplyC128NC },
    }) |trial| {
        var cv: [4]C = @splat(z);
        try trial[2](&context, .{
            .left_matrix = trial[0],
            .right_matrix = trial[1],
            .result_matrix = try api.matrix(C, &cv, dims),
            .product_scale = .{ .re = -0.0, .im = alpha },
        }, &report);
        for (cv, expected) |v, ref| {
            try std.testing.expectEqual(0.0, v.re);
            try std.testing.expectEqual(ref, v.im);
        }
    }
    try std.testing.expectEqual(flush, readControl() & flush);
}

fn readStatus() Control {
    if (!arm) return readControl();
    return asm volatile ("mrs %[value], fpsr"
        : [value] "=r" (-> u64),
        :
        : .{ .memory = true });
}

fn writeStatus(word: Control) void {
    if (!arm) return writeControl(word);
    asm volatile ("msr fpsr, %[value]"
        :
        : [value] "r" (word),
        : .{ .memory = true });
}

test "a last exact subnormal in a checked solve raises no extra floating point flags" {
    if (comptime (!x86 and !arm) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    var resources = E.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    var report: E.CallReport = .{};
    const saved_control = readControl();
    const saved_status = readStatus();
    defer {
        writeStatus(saved_status);
        writeControl(saved_control);
    }
    const nearest: Control = if (arm) 0 else 0x1f80;
    const seed: Control = if (arm) 2 else nearest | 4;
    const n = 8;
    const f = api.dense.factorization;
    var pivots: [n]f.Pivot = undefined;
    for (&pivots, 0..) |*pivot, i| pivot.* = @intCast(i);
    inline for (.{ f32, f64 }) |T| {
        var storage: [n * n]T = @splat(0);
        for (0..n) |j| storage[j * (n + 1)] = if (j == 0) 2 else 1;
        const matrix = try api.constMatrix(T, &storage, .{ .row_count = n, .column_count = n });
        for ([_]?f.Triangle{ null, .lower, .upper }) |side| {
            for ([_]usize{ 1, 2, 3, 4, 7, 8, 10 }) |columns| {
                var input: [n * 10]T = @splat(0);
                for (0..columns) |j| input[j * n] = if (side == null) std.math.floatMin(T) else 2 * std.math.floatMin(T);
                const rhs = try api.matrix(T, &input, .{ .row_count = n, .column_count = @as(i32, @intCast(columns)) });
                writeControl(nearest);
                writeStatus(seed);
                const info = if (side) |triangle|
                    try f.choleskySolve(&context, T, matrix, rhs, triangle, &report)
                else
                    try f.luSolve(&context, T, matrix, &pivots, rhs, &report);
                const actual = readStatus();
                try std.testing.expectEqual(0, info);
                try std.testing.expectEqual(seed, actual);
                for (0..columns) |j| try std.testing.expectEqual(std.math.floatMin(T) / 2, input[j * n]);
            }
        }
    }
}

test "checking a completed panel does not consume an exact subnormal as a floating operand" {
    if (comptime (!x86 and !arm) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    var resources = E.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    var report: E.CallReport = .{};
    const saved_control = readControl();
    const saved_status = readStatus();
    defer {
        writeStatus(saved_status);
        writeControl(saved_control);
    }
    const nearest: Control = if (arm) 0 else 0x1f80;
    const seed: Control = if (arm) 2 else nearest | 4;
    const f = api.dense.factorization;
    inline for (.{ f32, f64 }) |T| {
        const U = @Int(.unsigned, @bitSizeOf(T));
        const half = @as(U, @bitCast(std.math.floatMin(T))) >> 1;
        const n = 24;
        // A first panel ends with floatMin / 2. The next pivot fails
        // before any arithmetic observes the last entry in column four.
        for ([_]f.Triangle{ .lower, .upper }) |triangle| {
            var values: [n * n]T = @splat(0);
            for (0..n) |j| values[j * (n + 1)] = 1;
            values[3 * (n + 1)] = 4;
            values[4 * (n + 1)] = -1;
            const pos: usize = if (triangle == .lower) 3 * n + n - 1 else (n - 1) * n + 3;
            values[pos] = std.math.floatMin(T);
            const a = try api.matrix(T, &values, .{ .row_count = n, .column_count = n });
            writeControl(nearest);
            writeStatus(seed);
            const info = try f.choleskyFactorize(&context, T, a, triangle, &report);
            const actual = readStatus();
            try std.testing.expectEqual(5, info);
            try std.testing.expectEqual(half, @as(U, @bitCast(values[pos])));
            try std.testing.expectEqual(seed, actual);
        }
        // A single LU update computes 1.5 * floatMin - floatMin. The
        // remaining pivots are zero. Cover both direct and blocked LU.
        inline for (.{ 12, 24 }) |order| {
            var values: [order * order]T = @splat(0);
            var pivots: [order]f.Pivot = undefined;
            const last = (order - 1) * order;
            values[0] = 1;
            values[1] = 1;
            values[last] = std.math.floatMin(T);
            values[last + 1] = 1.5 * std.math.floatMin(T);
            const a = try api.matrix(T, &values, .{ .row_count = order, .column_count = order });
            writeControl(nearest);
            writeStatus(seed);
            const info = try f.luFactorize(&context, T, a, &pivots, &report);
            const actual = readStatus();
            try std.testing.expectEqual(2, info);
            try std.testing.expectEqual(half, @as(U, @bitCast(values[last + 1])));
            try std.testing.expectEqual(seed, actual);
        }
    }
}

test "a failed Cholesky pivot leaves only the exception flags of the computed prefix" {
    if (comptime (!x86 and !arm) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    var serial = E.SerialResources.init(std.testing.allocator, 0);
    var context = serial.initContext();
    defer close(&context);
    var report: E.CallReport = .{};
    const saved_control = readControl();
    const saved_status = readStatus();
    defer {
        writeStatus(saved_status);
        writeControl(saved_control);
    }
    const nearest: Control = if (arm) 0 else 0x1f80;
    const directed: Control = if (arm) 1 << 22 else 1 << 13;
    const n = 32;
    inline for (.{ f32, f64 }) |T| {
        for ([_]api.dense.factorization.Triangle{ .lower, .upper }) |triangle| {
            const stride: usize = if (triangle == .lower) 1 else n;
            for ([_]Control{ nearest, nearest | directed }) |word| {
                var values: [n * n]T = @splat(0);
                for (0..n) |j| values[j * (n + 1)] = 1;
                // Pivot two is negative. A speculative later row would also
                // multiply floatMax by two, raising overflow and inexact.
                values[stride] = 2;
                values[2 * stride] = std.math.floatMax(T);
                const a = try api.matrix(T, &values, .{ .row_count = n, .column_count = n, .leading_dimension = n });
                writeControl(word);
                const seed = if (arm) @as(Control, 1) else word | 1;
                writeStatus(seed);
                const info = try api.dense.factorization.choleskyFactorize(&context, T, a, triangle, &report);
                const actual_status = readStatus();
                try std.testing.expectEqual(2, info);
                try std.testing.expectEqual(seed, actual_status);
                if (arm) try std.testing.expectEqual(word, readControl());
            }
        }
    }
}

noinline fn referenceScatter(
    comptime T: type,
    matrix: anytype,
    input: api.sparse.ConstMatrix(T),
    output: api.sparse.Matrix(T),
    alpha: T,
    beta: T,
) void {
    @setFloatMode(.strict);
    for (0..output.column_count) |rhs| {
        const y = output.values[rhs * output.leading_dimension ..][0..output.row_count];
        const x = input.values[rhs * input.leading_dimension ..][0..input.row_count];
        if (beta == 0) {
            @memset(y, 0);
        } else if (beta != 1) {
            for (y) |*element| element.* *= beta;
        }
        for (x, matrix.row_offsets[0..input.row_count], matrix.row_offsets[1..]) |sample, begin, end| {
            for (@as(usize, @intCast(begin))..@as(usize, @intCast(end))) |entry| {
                const column: usize = @intCast(matrix.column_indices[entry]);
                y[column] += alpha * (matrix.values[entry] * sample);
            }
        }
    }
    std.mem.doNotOptimizeAway(output.values.ptr);
}

fn checkPanel(comptime T: type, comptime I: type) !void {
    const sparse = api.sparse;
    const exception_mask: Control = if (arm) 0x9f else 0x3f;
    const U = if (T == f32) u32 else u64;
    const rhs = 9;
    const input_rows = 6;
    const output_rows = 17;
    const input_ld = input_rows + 1;
    const output_ld = output_rows + 3;
    const saved_status = readStatus();
    defer writeStatus(saved_status);

    const large: T = 2 / std.math.floatEps(T);
    const subnormal: T = @bitCast(@as(U, 1));
    const offsets = [_]u32{ 0, 5, 5, 9, 13, 17, 21 };
    var columns = [_]I{ 1, 2, 3, 4, 1, 3, 3, 3, 2, 1, 3, 2, 4, 13, 14, 15, 16, 1, 2, 3, 4 };
    const values = [_]T{
        large, 3,    -0.0,   subnormal, -1,
        large, 1,    -large, -0.0,      -large,
        -2,    -0.0, 0,      subnormal, -subnormal,
        -2,    4,    1,      2,         3,
        4,
    };
    const matrix = try sparse.constCsrMatrixWithIndexTypes(T, u32, I, &offsets, &columns, &values, .{
        .row_count = input_rows,
        .column_count = output_rows,
        .operation = sparse.MatrixTransform.transposed,
    });
    var x: [rhs * input_ld]T = @splat(81);
    for (0..rhs) |lane| {
        x[lane * input_ld ..][0..input_rows].* = .{
            1, std.math.nan(T), 1, if (lane % 2 == 0) 0.5 else -1, 0.5, if (lane % 3 == 0) 1 else 0,
        };
    }
    const input = try sparse.constMatrix(T, &x, .{ .row_count = input_rows, .column_count = rhs, .leading_dimension = input_ld });
    var actual: [rhs * output_ld]T = undefined;
    var expected: [rhs * output_ld]T = undefined;
    const shape = .{ .row_count = output_rows, .column_count = rhs, .leading_dimension = output_ld };
    const y = try sparse.matrix(T, &actual, shape);
    const want = try sparse.matrix(T, &expected, shape);
    for ([_][2]T{ .{ 1, -0.0 }, .{ 0.75, -0.5 }, .{ std.math.inf(T), 1 } }) |scales| {
        @memset(&actual, 42);
        for (0..rhs) |lane| {
            for (actual[lane * output_ld ..][0..output_rows], 0..) |*element, i| {
                element.* = if (scales[1] == 0) std.math.nan(T) else if (i % 2 == 0) -0.0 else @as(T, @floatFromInt(i)) / 11;
            }
        }
        expected = actual;
        writeStatus(saved_status & ~exception_mask);
        referenceScatter(T, matrix, input, want, scales[0], scales[1]);
        const expected_flags = readStatus() & exception_mask;
        writeStatus(saved_status & ~exception_mask);
        try sparse.matrixMultiply(.{ .left_matrix = matrix, .right_matrix = input, .result_matrix = y, .product_scale = scales[0], .result_scale = scales[1] });
        const actual_flags = readStatus() & exception_mask;

        try std.testing.expectEqual(expected_flags, actual_flags);
        for (expected, actual) |expected_element, actual_element| {
            if (std.math.isNan(expected_element)) {
                try std.testing.expect(std.math.isNan(actual_element));
            } else {
                try std.testing.expectEqual(@as(U, @bitCast(expected_element)), @as(U, @bitCast(actual_element)));
            }
        }
    }

    @memset(&actual, 42);
    columns[9] = output_rows;
    try std.testing.expectError(error.InvalidColumnIndex, sparse.matrixMultiply(.{
        .left_matrix = matrix,
        .right_matrix = input,
        .result_matrix = y,
        .product_scale = @as(T, 0),
    }));
    try std.testing.expectEqualSlices(T, &@as([rhs * output_ld]T, @splat(42)), &actual);
}

test "checked transpose panels preserve duplicate updates, subnormals, flags and padding" {
    if (comptime !@hasDecl(api, "sparse")) return error.SkipZigTest;
    if (comptime (!x86 and !arm) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    try checkPanel(f32, i32);
    try checkPanel(f64, i64);
}

// Keep the load and the arithmetic between the two status observations.
noinline fn normalPanel(source: []const f32, x: *const [10]f32, y: *[10]f32, width: usize) !void {
    const sparse = api.sparse;
    const columns: [5]u32 = @splat(0);
    const left = try sparse.constCsrMatrix(f32, u32, &.{ 0, @intCast(source.len) }, columns[0..source.len], source, .{ .row_count = 1, .column_count = 1 });
    const shape = .{ .row_count = 1, .column_count = width };
    try sparse.matrixMultiply(.{
        .left_matrix = left,
        .right_matrix = try sparse.constMatrix(f32, x, shape),
        .result_matrix = try sparse.matrix(f32, y, shape),
    });
}

test "normal CSR f32 panel tails expose only exceptions from active columns" {
    if (comptime !@hasDecl(api, "sparse")) return error.SkipZigTest;
    if (comptime (!x86 and !arm) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    const saved_control = readControl();
    const saved_status = readStatus();
    defer {
        writeControl(saved_control);
        writeStatus(saved_status);
    }
    const standard: Control = if (arm) 0 else 0x1f80;
    writeControl(standard);
    // One term, one complete group and a group with a remainder.
    var values = [_]f32{ std.math.inf(f32), 1, 1, 1, 1 };
    std.mem.doNotOptimizeAway(&values);
    for ([_]usize{ 1, 4, 5 }) |terms| {
        for ([_]usize{ 1, 2, 3, 4, 6, 7, 10 }) |width| {
            for ([_]f32{ 2, 0 }) |multiplier| {
                var x: [10]f32 = @splat(multiplier);
                var y: [10]f32 = @splat(-99);
                std.mem.doNotOptimizeAway(&x);
                writeStatus(standard);
                try normalPanel(values[0..terms], &x, &y, width);
                const invalid = readStatus() & 1 != 0;
                try std.testing.expectEqual(multiplier == 0, invalid);
                for (y[0..width]) |result| {
                    if (multiplier == 0) try std.testing.expect(std.math.isNan(result)) else try std.testing.expectEqual(std.math.inf(f32), result);
                }
                for (y[width..]) |untouched| try std.testing.expectEqual(@as(f32, -99), untouched);
            }
        }
    }
}

fn PaddedNN(comptime rows: usize, comptime depth: usize, comptime pitch: usize) type {
    return struct {
        // Neither dimension divides evenly into the streaming tile. Keep the
        // extra rows and the end of the allocation filled with a quiet NaN.
        const m = rows;
        const n = 51;
        const k = depth;
        const lda = pitch;
        const ldb = k + 3;
        const ldc = m + 4;
        const guard: f64 = @bitCast(@as(u64, 0x7ff8_0000_0000_0765));
        const Output = [ldc * n + 3]f64;
        a: [lda * k]f64,
        b: [ldb * n]f64,

        noinline fn reference(self: *const @This(), output: *Output, scaled: bool) void {
            @setFloatMode(.strict);
            for (0..n) |j| {
                for (0..m) |i| {
                    var sum: f64 = 0;
                    for (0..k) |p| sum = @mulAdd(f64, self.a[i + p * lda], self.b[p + j * ldb], sum);
                    const idx = i + j * ldc;
                    output[idx] = if (scaled) @mulAdd(f64, -0.75, sum, 0.25 * output[idx]) else sum;
                }
            }
        }
    };
}

fn checkOrderedNN(comptime S: type) !void {
    const D = api.dense;
    var resources = E.SerialResources.init(std.testing.allocator, 1024 * 1024);
    var context = resources.initContext();
    defer close(&context);
    var report: E.CallReport = .{};
    const control = readControl();
    const saved = readStatus();
    defer {
        writeStatus(saved);
        writeControl(control);
    }
    writeControl(if (arm) 0 else 0x1f80);
    const inputs = try std.testing.allocator.create(S);
    defer std.testing.allocator.destroy(inputs);
    @memset(&inputs.a, S.guard);
    @memset(&inputs.b, S.guard);
    const Case = enum { exact, late_inexact, inexact, seeded, tiny, scaled };
    for ([_]Case{ .exact, .late_inexact, .inexact, .seeded, .tiny, .scaled }) |case| {
        for (0..S.k) |p| {
            for (0..S.m) |i| inputs.a[i + S.lda * p] = if (i % 3 == 0) 1 else -0.5;
        }
        for (0..S.n) |j| {
            for (0..S.k) |p| inputs.b[p + S.ldb * j] = if (j % 2 == 0) 0.25 else -0.0;
        }
        // A clear inexact flag and an exact first dot do not prove that
        // later dots are exact. A streaming implementation must handle both.
        switch (case) {
            .exact => {},
            .late_inexact => inputs.a[S.m - 1] = 0.3,
            .inexact, .seeded, .scaled => inputs.a[0] = 0.3,
            .tiny => {
                inputs.a[S.m - 1] = std.math.floatMin(f64);
                inputs.b[(S.n - 1) * S.ldb] = 0x1p-60;
            },
        }
        var want: S.Output = @splat(S.guard);
        if (case == .scaled) {
            for (0..S.n) |j| @memset(want[j * S.ldc ..][0..S.m], 0.375);
        }
        var got = want;
        const args: D.MatrixProductF64 = .{
            .left_matrix = try D.constMatrix(f64, &inputs.a, .{ .row_count = S.m, .column_count = S.k, .leading_dimension = S.lda }),
            .right_matrix = try D.constMatrix(f64, &inputs.b, .{ .row_count = S.k, .column_count = S.n, .leading_dimension = S.ldb }),
            .result_matrix = try D.matrix(f64, &got, .{ .row_count = S.m, .column_count = S.n, .leading_dimension = S.ldc }),
            .product_scale = if (case == .scaled) -0.75 else 1,
            .result_scale = if (case == .scaled) 0.25 else -0.0,
        };
        const controls: Control = if (arm) 0 else 0x1f80;
        const seed: Control = controls | @as(Control, if (case == .seeded or case == .tiny) 0x12 else 2);
        writeStatus(seed);
        inputs.reference(&want, case == .scaled);
        const expected_flags = readStatus();
        writeStatus(seed);
        try D.matrixMultiplyF64NN(&context, args, &report);
        const flags = readStatus();
        try std.testing.expectEqual(expected_flags, flags);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
        try std.testing.expectEqual(.complete, report.output);
    }
}

test "ordered NN retains the scalar FMA result, sticky flags and both tails" {
    if (comptime (!arm and !x86) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    try checkOrderedNN(PaddedNN(33, 29, 37));
    try checkOrderedNN(PaddedNN(67, 25, 69));
    if (!arm) return;
    // With 64-byte streaming vectors this odd K uses the tall leaf,
    // followed by four-vector, single-vector, row and column tails.
    try checkOrderedNN(PaddedNN(315, 257, 512));
}

fn PaddedNT(comptime row_count: usize, comptime column_count: usize, comptime depth: usize, comptime pad: usize) type {
    return struct {
        const m = row_count;
        const n = column_count;
        const k = depth;
        const lda = m + pad;
        const ldb = n + pad;
        const ldc = m + 4;
        // Any accidental arithmetic on padding or beta-zero C raises invalid.
        const poison: f64 = @bitCast(@as(u64, 0x7ff0_0000_0000_0765));
        const Output = [ldc * n + 1]f64;
        a: [lda * k]f64,
        b: [ldb * k]f64,

        noinline fn reference(self: *const @This(), output: *Output, alpha: f64, beta: f64) void {
            @setFloatMode(.strict);
            for (0..n) |j| {
                for (0..m) |i| {
                    var sum: f64 = 0;
                    for (0..k) |p| sum = @mulAdd(f64, self.a[i + p * lda], self.b[j + p * ldb], sum);
                    const at = i + j * ldc;
                    output[at] = if (beta == 0) sum else @mulAdd(f64, alpha, sum, beta * output[at]);
                }
            }
        }
    };
}

fn checkOrderedNT(comptime S: type) !void {
    @setFloatMode(.strict);
    const D = api.dense;
    var resources = E.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    defer close(&context);
    const control = readControl();
    const saved = readStatus();
    defer {
        writeStatus(saved);
        writeControl(control);
    }

    const inputs = try std.testing.allocator.create(S);
    defer std.testing.allocator.destroy(inputs);
    @memset(&inputs.a, S.poison);
    @memset(&inputs.b, S.poison);
    const left = try D.constMatrix(f64, &inputs.a, .{ .row_count = S.m, .column_count = S.k, .leading_dimension = S.lda });
    const right = try D.constMatrix(f64, &inputs.b, .{ .row_count = S.n, .column_count = S.k, .leading_dimension = S.ldb });
    const Case = enum { exact, cross_inexact, seeded_inexact, directed, exact_after_cancellation, fused_cancellation, finite_inexact, scaled, nonfinite };
    for (std.enums.values(Case)) |case| {
        for (0..S.k) |p| {
            @memset(inputs.a[p * S.lda ..][0..S.m], 0);
            @memset(inputs.b[p * S.ldb ..][0..S.n], 1);
        }
        // A scalar tail carries its sum across both short and long K panels.
        // For an exact chain, starting the second panel at +0 would round.
        const row = S.m - 1;
        switch (case) {
            .exact => {
                inputs.a[row] = 0x1p53;
                inputs.a[row + 63 * S.lda] = -0x1p53;
                inputs.a[row + 512 * S.lda] = 1;
            },
            .cross_inexact, .seeded_inexact, .directed => {
                inputs.a[row] = 1;
                inputs.a[row + 64 * S.lda] = if (case == .directed) -0x1p-54 else 0x1p-53;
                inputs.a[row + 512 * S.lda] = -1;
            },
            .exact_after_cancellation => {
                // The whole chain is exact. Starting a fresh sum at 512
                // rounds 1 + 2^53 and loses the cancellation with -1.
                inputs.a[row] = -1;
                inputs.a[row + 512 * S.lda] = 1;
                inputs.a[row + 513 * S.lda] = 0x1p53;
            },
            .fused_cancellation => {
                inputs.a[row] = -1.5;
                inputs.a[row + 512 * S.lda] = 1.5;
                for (0..S.n) |j| inputs.b[512 * S.ldb + j] = 1 + 0x1p-52;
            },
            .finite_inexact, .scaled => {
                for (0..S.k) |p| {
                    for (0..S.m) |i| inputs.a[i + p * S.lda] = if ((i + p) % 3 == 0) 0.3 else -0.5;
                    for (0..S.n) |j| inputs.b[j + p * S.ldb] = if ((j + p) % 2 == 0) 0.25 else 0.7;
                }
            },
            .nonfinite => {
                inputs.a[row + (S.k - 1) * S.lda] = -std.math.inf(f64);
                inputs.b[S.n - 1 + (S.k - 1) * S.ldb] = 0;
            },
        }

        const alpha: f64 = if (case == .scaled) -0.75 else 1;
        const beta: f64 = if (case == .scaled) 0.25 else -0.0;
        var want: S.Output = @splat(S.poison);
        if (case == .scaled) for (0..S.n) |j| {
            @memset(want[j * S.ldc ..][0..S.m], 0.375);
        };
        var got = want;
        const args: D.MatrixProductF64 = .{
            .left_matrix = left,
            .right_matrix = right.transposed(),
            .result_matrix = try D.matrix(f64, &got, .{ .row_count = S.m, .column_count = S.n, .leading_dimension = S.ldc }),
            .product_scale = alpha,
            .result_scale = beta,
        };

        const default: Control = if (arm) 0 else 0x1f80;
        const down: Control = if (arm) 2 << 22 else 1 << 13;
        // Preset the divide-by-zero flag separately from the inexact flag.
        const inexact: Control = if (arm) 1 << 4 else 1 << 5;
        const divider: Control = if (arm) 1 << 1 else 1 << 2;
        const mode = default | if (case == .directed) down else 0;
        // Software FMA can round its internal split product even when the
        // fused result is exact. Preserve an existing flag for that case.
        // Hardware FMA must also prove that no new inexact flag appears.
        const soft_fma = x86 and !builtin.target.cpu.has(.x86, .fma);
        const preset = case == .seeded_inexact or (soft_fma and case == .fused_cancellation);
        const seed = (if (arm) @as(Control, 0) else mode) | divider | (if (preset) inexact else 0);
        writeControl(mode);
        writeStatus(seed);
        inputs.reference(&want, alpha, beta);
        const expected_flags = readStatus();
        if (case == .directed) try std.testing.expectEqual(@as(f64, -0x1p-53), want[row]);
        if (case == .cross_inexact) try std.testing.expect(expected_flags & inexact != 0);
        if (case == .exact_after_cancellation) {
            try std.testing.expectEqual(@as(f64, 0x1p53), want[row]);
            try std.testing.expectEqual(seed, expected_flags);
        }
        if (case == .fused_cancellation) {
            try std.testing.expectEqual(@as(f64, 0x1.8p-52), want[row]);
            try std.testing.expectEqual(seed, expected_flags);
        }

        var report: E.CallReport = .{};
        writeStatus(seed);
        try D.matrixMultiplyF64NTOrdered(&context, args, &report);
        const flags = readStatus();
        const after = readControl();
        try std.testing.expectEqual(expected_flags, flags);
        try std.testing.expectEqual(if (arm) mode else expected_flags, after);
        try std.testing.expectEqual(.complete, report.output);
        for (want, got, 0..) |expected, actual, i| {
            if (case == .nonfinite and i < S.ldc * S.n and i % S.ldc < S.m and std.math.isNan(expected)) {
                try std.testing.expect(std.math.isNan(actual));
            } else {
                try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
            }
        }
    }
}

test "ordered NT retains scalar FMA results and sticky flags across panels and tails" {
    if (comptime (!arm and !x86) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    try checkOrderedNT(PaddedNT(33, 33, 521, 0));
    try checkOrderedNT(PaddedNT(33, 33, 521, 4));
    try checkOrderedNT(PaddedNT(1, 33, 521, 4));
}

test "ordered NT replays a long reduction with an out-of-range late operand" {
    if (comptime (!arm and !x86) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;

    const D = api.dense;
    const S = PaddedNT(33, 38, 2051, 3);
    const control = readControl();
    const saved = readStatus();
    defer {
        writeStatus(saved);
        writeControl(control);
    }
    const mode: Control = if (arm) 0 else 0x1f80;
    const invalid: Control = 1;
    const inexact: Control = if (arm) 1 << 4 else 1 << 5;
    const saturation: Control = if (arm) 1 << 27 else 0;

    var resources = E.SerialResources.init(std.testing.allocator, 4096);
    var native = resources.initContext();
    defer close(&native);
    var port = native.resourcePort().?;
    // The serial callback executes every task in the submitted batch
    // synchronously. Two task slots exercise a nonzero starting column.
    const inputs = try std.testing.allocator.create(S);
    defer std.testing.allocator.destroy(inputs);
    @memset(&inputs.a, S.poison);
    @memset(&inputs.b, S.poison);
    for (0..S.k) |p| {
        for (0..S.m - 1) |i| inputs.a[i + p * S.lda] = if (i % 2 == 0) 1.25 else -0.75;
        inputs.a[S.m - 1 + p * S.lda] = if (p % 2 == 0) -0.0 else 0.0;
        for (0..S.n) |j| inputs.b[j + p * S.ldb] = if (j % 2 == 0) 0.5 else -2;
    }

    const left = try D.constMatrix(f64, &inputs.a, .{ .row_count = S.m, .column_count = S.k, .leading_dimension = S.lda });
    const right = try D.constMatrix(f64, &inputs.b, .{ .row_count = S.n, .column_count = S.k, .leading_dimension = S.ldb });
    const late = 2049 * S.ldb + S.n - 1;
    for ([_]usize{ 1, 2 }) |task_slots| {
        port.parallel_limit = task_slots;
        var context = E.Context.initResources(port);
        defer close(&context);

        for ([_]bool{ false, true }) |signaling| {
            // The first dot rounds in the first panel even with IXC clear:
            // 1.1 * 1.1 requires more than 53 significand bits.
            inputs.a[0] = 1.1;
            inputs.b[0] = 1.1;
            if (task_slots == 2) inputs.b[S.n / 2] = 1.1;
            inputs.b[late] = if (signaling) S.poison else 0x1p257;
            var want: S.Output = @splat(S.poison);
            var got = want;
            const args: D.MatrixProductF64 = .{
                .left_matrix = left,
                .right_matrix = right.transposed(),
                .result_matrix = try D.matrix(f64, &got, .{ .row_count = S.m, .column_count = S.n, .leading_dimension = S.ldc }),
                .product_scale = 1,
                .result_scale = -0.0,
            };

            // The NaN path must add IOC. The finite path begins with IOC
            // already set and must add IXC only for real rounding.
            const seed = (if (arm) @as(Control, 0) else mode) | saturation |
                (if (signaling) inexact else invalid);
            writeControl(mode);
            writeStatus(seed);
            inputs.reference(&want, 1, -0.0);
            const expected_flags = readStatus();
            try std.testing.expectEqual(seed | invalid | inexact, expected_flags);

            var report: E.CallReport = .{};
            writeStatus(seed);
            try D.matrixMultiplyF64NTOrdered(&context, args, &report);
            const flags = readStatus();
            const after = readControl();
            try std.testing.expectEqual(expected_flags, flags);
            try std.testing.expectEqual(if (arm) mode else expected_flags, after);
            try std.testing.expectEqual(.complete, report.output);
            try std.testing.expectEqual(.quiescent, report.provider.state);
            try std.testing.expectEqual(@as(u64, @intCast(task_slots)), report.provider.callbacks_completed);
            for (want, got, 0..) |expected, actual, i| {
                // Only active entries of the last column consume the sNaN.
                // Compare its category and retain bit equality for zero and padding.
                if (signaling and i / S.ldc == S.n - 1 and i % S.ldc < S.m) {
                    try std.testing.expect(std.math.isNan(expected));
                    try std.testing.expect(std.math.isNan(actual));
                } else {
                    try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                }
            }
        }
    }
}

test "ordered NT proves an exact 53-bit sum and replays the first inexact term" {
    if (comptime (!arm and !x86) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    const D = api.dense;
    const mode: Control = if (arm) 0 else 0x1f80;
    const inexact: Control = if (arm) 1 << 4 else 1 << 5;
    const seed: Control = if (arm) 1 << 1 else mode | 1 << 2;
    const control = readControl();
    const saved = readStatus();
    defer {
        writeStatus(saved);
        writeControl(control);
    }
    var resources = E.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    defer close(&context);

    // At the power-of-two depth the odd product still fits in 53 bits.
    // One more term exceeds 2^53 and is odd, including across a K block.
    inline for (.{ 128, 129, 2048, 2049 }) |depth| {
        const S = PaddedNT(8, 4, depth, 0);
        const input = try std.testing.allocator.create(S);
        defer std.testing.allocator.destroy(input);
        const value = if (depth <= 129) 0x1p23 - 1 else 0x1p21 - 1;
        @memset(&input.a, value);
        @memset(&input.b, value);
        var want: S.Output = @splat(S.poison);
        var got = want;
        const args: D.MatrixProductF64 = .{
            .left_matrix = try D.constMatrix(f64, &input.a, .{ .row_count = S.m, .column_count = depth, .leading_dimension = S.lda }),
            .right_matrix = (try D.constMatrix(f64, &input.b, .{ .row_count = S.n, .column_count = depth, .leading_dimension = S.ldb })).transposed(),
            .result_matrix = try D.matrix(f64, &got, .{ .row_count = S.m, .column_count = S.n, .leading_dimension = S.ldc }),
            .product_scale = 1,
            .result_scale = -0.0,
        };
        writeControl(mode);
        writeStatus(seed);
        input.reference(&want, 1, -0.0);
        const expected_flags = readStatus();
        try std.testing.expectEqual(if (depth % 2 == 0) seed else seed | inexact, expected_flags);
        var report: E.CallReport = .{};
        writeStatus(seed);
        try D.matrixMultiplyF64NTOrdered(&context, args, &report);
        const flags = readStatus();
        try std.testing.expectEqual(expected_flags, flags);
        try std.testing.expectEqual(.complete, report.output);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    }
}

test "prepared TN keeps ordered FMA, flags and padding across two output tasks" {
    if (comptime (!arm and !x86) or builtin.zig_backend != .stage2_llvm) return error.SkipZigTest;
    const D = api.dense;
    const S = PaddedNT(25, 2051, 17, 0);
    const lda = S.k + 3;
    const ldb = S.k;
    const reference = struct {
        noinline fn run(a: []const f64, b: []const f64, c: *S.Output) void {
            @setFloatMode(.strict);
            for (0..S.n) |j| {
                for (0..S.m) |i| {
                    var sum: f64 = 0;
                    for (0..S.k) |p| sum = @mulAdd(f64, a[i * lda + p], b[j * ldb + p], sum);
                    c[j * S.ldc + i] = sum;
                }
            }
        }
    }.run;

    const control = readControl();
    const status = readStatus();
    defer {
        writeStatus(status);
        writeControl(control);
    }
    const mode: Control = if (arm) 0 else 0x1f80;
    const sticky: Control = if (arm) 1 << 1 else 1 << 2;
    const invalid: Control = 1;
    const inexact: Control = if (arm) 1 << 4 else 1 << 5;
    const alloc = std.testing.allocator;
    var resources = E.SerialResources.init(alloc, 1 << 20);
    var serial = resources.initContext();
    defer close(&serial);
    var port = serial.resourcePort().?;
    port.parallel_limit = 2;
    var context = E.Context.initResources(port);
    defer close(&context);

    var a: [S.m * lda]f64 = @splat(S.poison);
    const b = try alloc.alloc(f64, S.n * ldb);
    defer alloc.free(b);
    const want = try alloc.create(S.Output);
    defer alloc.destroy(want);
    const got = try alloc.create(S.Output);
    defer alloc.destroy(got);
    const args: D.MatrixProductF64 = .{
        .left_matrix = (try D.constMatrix(f64, &a, .{ .row_count = S.k, .column_count = S.m, .leading_dimension = lda })).transposed(),
        .right_matrix = try D.constMatrix(f64, b, .{ .row_count = S.k, .column_count = S.n, .leading_dimension = ldb }),
        .result_matrix = try D.matrix(f64, got, .{ .row_count = S.m, .column_count = S.n, .leading_dimension = S.ldc }),
        .product_scale = 1,
        .result_scale = -0.0,
    };

    // Exact prefixes exercise the grid proof. Rounded prefixes need only
    // the range check. Last-column values cover both full groups and tails.
    const Tail = enum { finite, signaling, subnormal, zero_times_inf };
    const cases = [_]Tail{ .finite, .signaling, .subnormal, .zero_times_inf };
    for ([_]bool{ false, true }) |rounded| {
        for (cases) |case| {
            const late_column = if (case == .signaling) S.n - 3 else S.n - 1;
            const nan = case == .signaling or case == .zero_times_inf;
            for (0..S.m) |i| {
                const active = a[i * lda ..][0..S.k];
                @memset(active, if (i % 2 == 0) 1.25 else -0.75);
                active[S.k - 1] = 1;
            }
            for (0..S.n) |j| @memset(b[j * ldb ..][0..S.k], if (j % 2 == 0) 0.5 else -2);

            if (rounded) {
                // The first dot of each task rounds even with the inexact flag clear.
                a[0] = 1.1;
                b[0] = 1.1;
                b[(S.n / 2) * ldb] = 1.1;

                // A separate multiply would round the second product to 1.
                a[lda] = -1;
                a[lda + 1] = 1 + 0x1p-27;
                @memset(b[ldb..][0..S.k], 0);
                b[ldb] = 1;
                b[ldb + 1] = 1 - 0x1p-27;
            }
            if (case != .finite) {
                const column = b[late_column * ldb ..][0..S.k];
                @memset(column, -0.0);
                column[S.k - 1] = switch (case) {
                    .signaling => S.poison,
                    .subnormal => std.math.floatTrueMin(f64),
                    .zero_times_inf => blk: {
                        for (0..S.m) |i| a[i * lda + S.k - 1] = 0;
                        break :blk std.math.inf(f64);
                    },
                    .finite => unreachable,
                };
            }
            @memset(want, S.poison);
            @memset(got, S.poison);
            // Seed x86's denormal-operand flag in the subnormal case so a software
            // reference FMA and a hardware FMA have the same initial status.
            const denormal: Control = if (x86 and case == .subnormal) 1 << 1 else 0;
            const seed = mode | sticky | denormal;
            writeControl(mode);
            writeStatus(seed);
            reference(&a, b, want);
            const expected_flags = readStatus();
            const expected = seed | (if (rounded) inexact else @as(Control, 0)) |
                (if (nan) invalid else 0);
            try std.testing.expectEqual(expected, expected_flags);

            var report: E.CallReport = .{};
            writeStatus(seed);
            try D.matrixMultiplyF64TN(&context, args, &report);
            const actual_flags = readStatus();
            const after = readControl();
            try std.testing.expectEqual(expected_flags, actual_flags);
            try std.testing.expectEqual(if (arm) mode else expected_flags, after);
            try std.testing.expectEqual(.complete, report.output);
            try std.testing.expectEqual(.quiescent, report.provider.state);
            try std.testing.expectEqual(@as(u64, 2), report.provider.callbacks_completed);
            if (rounded) try std.testing.expectEqual(@as(f64, -0x1p-54), got[S.ldc + 1]);
            if (nan) {
                for (got[late_column * S.ldc ..][0..S.m], want[late_column * S.ldc ..][0..S.m]) |*value, scalar| {
                    try std.testing.expect(std.math.isNan(value.*));
                    // Payload selection can differ, but padding and all other
                    // values still have to match bit for bit.
                    try std.testing.expect(std.math.isNan(scalar));
                    value.* = scalar;
                }
            } else if (case == .subnormal) {
                try std.testing.expectEqual(@as(u64, 1), @as(u64, @bitCast(got[late_column * S.ldc])));
            }
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(want), std.mem.asBytes(got));
        }
    }
}
