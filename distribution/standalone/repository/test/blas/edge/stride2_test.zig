// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

const cblas = @import("zynum-blas-abi").cblas;
const blas = @import("zynum").blas;
const runtime = blas.runtime;

const BlasInt = cblas.BlasInt;
const ComplexF32 = cblas.ComplexF32;
const ComplexF64 = cblas.ComplexF64;
const large_odd_n: usize = 512 * 1024 + 17;

const RealUpdate = enum { scal, swap, axpy, axpby, rot, rotm };
const ComplexUpdate = enum { scal, rscal, swap, axpy_real, axpy, axpby, rot };

fn asBlasInt(value: usize) BlasInt {
    return @intCast(value);
}

fn Real(comptime T: type) type {
    return if (T == ComplexF32) f32 else f64;
}

fn realInitialX(comptime T: type, i: usize) T {
    return @floatCast((@as(f64, @floatFromInt(i % 31)) - 15) / 16);
}

fn realInitialY(comptime T: type, i: usize) T {
    return @floatCast((@as(f64, @floatFromInt(i % 29)) - 14) / 15);
}

fn resetReal(comptime T: type, x: []T, y: []T) void {
    for (0..large_odd_n) |i| {
        const physical = 2 * i;
        x[physical] = realInitialX(T, i);
        y[physical] = realInitialY(T, i);
        if (physical + 1 < x.len) {
            x[physical + 1] = 12345;
            y[physical + 1] = -23456;
        }
    }
}

fn prefix(comptime T: type) []const u8 {
    return if (T == f32) "s" else if (T == f64) "d" else if (T == ComplexF32) "c" else "z";
}

fn runRealUpdate(comptime T: type, update: RealUpdate, x: []T, y: []T) void {
    const n = asBlasInt(large_odd_n);
    const inc: BlasInt = 2;
    switch (update) {
        .scal => @field(cblas, "cblas_" ++ prefix(T) ++ "scal")(n, 0.625, x.ptr, inc),
        .swap => @field(cblas, "cblas_" ++ prefix(T) ++ "swap")(n, x.ptr, inc, y.ptr, inc),
        .axpy => @field(cblas, "cblas_" ++ prefix(T) ++ "axpy")(n, -0.75, x.ptr, inc, y.ptr, inc),
        .axpby => @field(cblas, "cblas_" ++ prefix(T) ++ "axpby")(n, -0.75, x.ptr, inc, 0.375, y.ptr, inc),
        .rot => @field(cblas, "cblas_" ++ prefix(T) ++ "rot")(n, x.ptr, inc, y.ptr, inc, 0.8, -0.6),
        .rotm => {
            const param = [_]T{ -1, 0.75, -0.25, 0.5, 0.625 };
            @field(cblas, "cblas_" ++ prefix(T) ++ "rotm")(n, x.ptr, inc, y.ptr, inc, &param);
        },
    }
}

fn expectedRealUpdate(comptime T: type, update: RealUpdate, i: usize) struct { x: T, y: T } {
    const x = realInitialX(T, i);
    const y = realInitialY(T, i);
    return switch (update) {
        .scal => .{ .x = x * 0.625, .y = y },
        .swap => .{ .x = y, .y = x },
        .axpy => .{ .x = x, .y = @mulAdd(T, -0.75, x, y) },
        .axpby => .{ .x = x, .y = @mulAdd(T, -0.75, x, 0.375 * y) },
        .rot => .{
            .x = @mulAdd(T, x, 0.8, y * -0.6),
            .y = @mulAdd(T, -x, -0.6, y * 0.8),
        },
        .rotm => .{
            .x = @mulAdd(T, x, 0.75, y * 0.5),
            .y = @mulAdd(T, x, -0.25, y * 0.625),
        },
    };
}

fn expectRealUpdate(comptime T: type, update: RealUpdate, single_x: []const T, single_y: []const T, multi_x: []const T, multi_y: []const T) !void {
    const tolerance: T = if (T == f32) 2e-6 else 2e-14;
    for (0..large_odd_n) |i| {
        const physical = 2 * i;
        const expected = expectedRealUpdate(T, update, i);
        try std.testing.expectApproxEqAbs(expected.x, single_x[physical], tolerance);
        try std.testing.expectApproxEqAbs(expected.y, single_y[physical], tolerance);
        try std.testing.expectEqual(single_x[physical], multi_x[physical]);
        try std.testing.expectEqual(single_y[physical], multi_y[physical]);
        if (physical + 1 < single_x.len) {
            try std.testing.expectEqual(@as(T, 12345), single_x[physical + 1]);
            try std.testing.expectEqual(@as(T, -23456), single_y[physical + 1]);
            try std.testing.expectEqual(single_x[physical + 1], multi_x[physical + 1]);
            try std.testing.expectEqual(single_y[physical + 1], multi_y[physical + 1]);
        }
    }
}

fn checkRealUpdates(comptime T: type) !void {
    const allocator = std.testing.allocator;
    const storage_len = 2 * large_odd_n - 1;
    const single_x = try allocator.alloc(T, storage_len);
    defer allocator.free(single_x);
    const single_y = try allocator.alloc(T, storage_len);
    defer allocator.free(single_y);
    const multi_x = try allocator.alloc(T, storage_len);
    defer allocator.free(multi_x);
    const multi_y = try allocator.alloc(T, storage_len);
    defer allocator.free(multi_y);
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);

    inline for (std.meta.tags(RealUpdate)) |update| {
        resetReal(T, single_x, single_y);
        resetReal(T, multi_x, multi_y);
        runtime.setMaxThreads(1);
        runRealUpdate(T, update, single_x, single_y);
        runtime.setMaxThreads(2);
        runRealUpdate(T, update, multi_x, multi_y);
        try expectRealUpdate(T, update, single_x, single_y, multi_x, multi_y);
    }
}

fn complexValue(comptime T: type, re: f64, im: f64) T {
    return .{ .re = @floatCast(re), .im = @floatCast(im) };
}

fn complexAdd(comptime T: type, a: T, b: T) T {
    return .{ .re = a.re + b.re, .im = a.im + b.im };
}

fn complexSub(comptime T: type, a: T, b: T) T {
    return .{ .re = a.re - b.re, .im = a.im - b.im };
}

fn complexMul(comptime T: type, a: T, b: T) T {
    return .{
        .re = a.re * b.re - a.im * b.im,
        .im = a.re * b.im + a.im * b.re,
    };
}

fn complexScale(comptime T: type, a: T, value: anytype) T {
    return .{ .re = a.re * value, .im = a.im * value };
}

fn complexInitialX(comptime T: type, i: usize) T {
    return complexValue(T, (@as(f64, @floatFromInt(i % 23)) - 11) / 12, (@as(f64, @floatFromInt(i % 19)) - 9) / 10);
}

fn complexInitialY(comptime T: type, i: usize) T {
    return complexValue(T, (@as(f64, @floatFromInt(i % 17)) - 8) / 9, (@as(f64, @floatFromInt(i % 13)) - 6) / 7);
}

fn resetComplex(comptime T: type, x: []T, y: []T) void {
    for (0..large_odd_n) |i| {
        const physical = 2 * i;
        x[physical] = complexInitialX(T, i);
        y[physical] = complexInitialY(T, i);
        if (physical + 1 < x.len) {
            x[physical + 1] = complexValue(T, 12345, -12345);
            y[physical + 1] = complexValue(T, -23456, 23456);
        }
    }
}

fn realScaleComplex(comptime T: type, n: BlasInt, alpha: Real(T), x: [*]T, inc: BlasInt) void {
    const run = if (T == ComplexF32) cblas.cblas_csscal else cblas.cblas_zdscal;
    run(n, alpha, x, inc);
}

fn runComplexUpdate(comptime T: type, update: ComplexUpdate, x: []T, y: []T) void {
    const n = asBlasInt(large_odd_n);
    const inc: BlasInt = 2;
    const alpha = complexValue(T, -0.75, 0.5);
    const beta = complexValue(T, 0.375, -0.25);
    const real_alpha = complexValue(T, -0.75, 0);
    switch (update) {
        .scal => @field(cblas, "cblas_" ++ prefix(T) ++ "scal")(n, &alpha, x.ptr, inc),
        .rscal => realScaleComplex(T, n, 0.625, x.ptr, inc),
        .swap => @field(cblas, "cblas_" ++ prefix(T) ++ "swap")(n, x.ptr, inc, y.ptr, inc),
        .axpy_real => @field(cblas, "cblas_" ++ prefix(T) ++ "axpy")(n, &real_alpha, x.ptr, inc, y.ptr, inc),
        .axpy => @field(cblas, "cblas_" ++ prefix(T) ++ "axpy")(n, &alpha, x.ptr, inc, y.ptr, inc),
        .axpby => @field(cblas, "cblas_" ++ prefix(T) ++ "axpby")(n, &alpha, x.ptr, inc, &beta, y.ptr, inc),
        .rot => {
            const run = if (T == ComplexF32) cblas.cblas_csrot else cblas.cblas_zdrot;
            run(n, x.ptr, inc, y.ptr, inc, 0.8, -0.6);
        },
    }
}

fn dot(comptime T: type, n: BlasInt, x: [*]const T, incx: BlasInt, y: [*]const T, incy: BlasInt, conjugate: bool) T {
    if (T == f32 or T == f64) return @field(cblas, "cblas_" ++ prefix(T) ++ "dot")(n, x, incx, y, incy);
    var value: T = undefined;
    const unconjugated = @field(cblas, "cblas_" ++ prefix(T) ++ "dotu_sub");
    const conjugated = @field(cblas, "cblas_" ++ prefix(T) ++ "dotc_sub");
    if (conjugate) conjugated(n, x, incx, y, incy, &value) else unconjugated(n, x, incx, y, incy, &value);
    return value;
}

fn reduction(comptime operation: []const u8, comptime T: type, n: BlasInt, x: [*]const T, inc: BlasInt) ReductionResult(operation, T) {
    const scalar_prefix = comptime if (T == ComplexF32) "sc" else if (T == ComplexF64) "dz" else prefix(T);
    const name = comptime if (std.mem.eql(u8, operation, "amax")) "i" ++ prefix(T) ++ operation else scalar_prefix ++ operation;
    return @field(cblas, "cblas_" ++ name)(n, x, inc);
}

fn ReductionResult(comptime operation: []const u8, comptime T: type) type {
    // CBLAS_INDEX is size_t even when lengths and increments are LP64 integers.
    if (std.mem.eql(u8, operation, "amax")) return usize;
    return if (T == f32 or T == f64) T else Real(T);
}

fn expectedComplexUpdate(comptime T: type, update: ComplexUpdate, i: usize) struct { x: T, y: T } {
    const x = complexInitialX(T, i);
    const y = complexInitialY(T, i);
    const alpha = complexValue(T, -0.75, 0.5);
    const beta = complexValue(T, 0.375, -0.25);
    return switch (update) {
        .scal => .{ .x = complexMul(T, alpha, x), .y = y },
        .rscal => .{ .x = complexScale(T, x, 0.625), .y = y },
        .swap => .{ .x = y, .y = x },
        .axpy_real => .{ .x = x, .y = complexAdd(T, y, complexScale(T, x, -0.75)) },
        .axpy => .{ .x = x, .y = complexAdd(T, y, complexMul(T, alpha, x)) },
        .axpby => .{ .x = x, .y = complexAdd(T, complexMul(T, alpha, x), complexMul(T, beta, y)) },
        .rot => .{
            .x = complexAdd(T, complexScale(T, x, 0.8), complexScale(T, y, -0.6)),
            .y = complexSub(T, complexScale(T, y, 0.8), complexScale(T, x, -0.6)),
        },
    };
}

fn expectComplexApprox(comptime T: type, expected: T, actual: T) !void {
    const tolerance: Real(T) = if (T == ComplexF32) 3e-6 else 3e-14;
    try std.testing.expectApproxEqAbs(expected.re, actual.re, tolerance);
    try std.testing.expectApproxEqAbs(expected.im, actual.im, tolerance);
}

fn FloatBits(comptime R: type) type {
    return if (R == f32) u32 else u64;
}

fn negativeZero(comptime R: type) R {
    const Bits = FloatBits(R);
    const sign_mask: Bits = @as(Bits, 1) << (@bitSizeOf(Bits) - 1);
    return @bitCast(sign_mask);
}

fn resetComplexRealScale(comptime T: type, x: []T) void {
    const R = Real(T);
    const neg_zero = negativeZero(R);
    for (0..large_odd_n) |i| {
        const physical = 2 * i;
        x[physical] = .{ .re = 0, .im = neg_zero };
        if (physical + 1 < x.len) x[physical + 1] = complexValue(T, 12345, -12345);
    }
    x[0] = .{ .re = std.math.inf(R), .im = 1 };
    x[2] = .{ .re = -std.math.inf(R), .im = -1 };
    x[4] = .{ .re = 0, .im = neg_zero };
    x[6] = .{ .re = neg_zero, .im = 0 };
}

fn expectComplexRealScale(comptime T: type, x: []const T) !void {
    const R = Real(T);
    const Bits = FloatBits(R);
    const sign_mask: Bits = @as(Bits, 1) << (@bitSizeOf(Bits) - 1);
    try std.testing.expect(std.math.isInf(x[0].re) and x[0].re > 0);
    try std.testing.expectEqual(@as(R, 2), x[0].im);
    try std.testing.expect(std.math.isInf(x[2].re) and x[2].re < 0);
    try std.testing.expectEqual(@as(R, -2), x[2].im);
    try std.testing.expectEqual(@as(Bits, 0), @as(Bits, @bitCast(x[4].re)));
    try std.testing.expectEqual(sign_mask, @as(Bits, @bitCast(x[4].im)));
    try std.testing.expectEqual(sign_mask, @as(Bits, @bitCast(x[6].re)));
    try std.testing.expectEqual(@as(Bits, 0), @as(Bits, @bitCast(x[6].im)));
    for (0..large_odd_n - 1) |i| {
        try std.testing.expectEqual(complexValue(T, 12345, -12345), x[2 * i + 1]);
    }
}

fn checkComplexRealScale(comptime T: type) !void {
    const R = Real(T);
    const allocator = std.testing.allocator;
    const storage_len = 2 * large_odd_n - 1;
    const x = try allocator.alloc(T, storage_len);
    defer allocator.free(x);
    const n = asBlasInt(large_odd_n);
    const inc: BlasInt = 2;
    const alpha: R = 2;
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);
    runtime.setMaxThreads(2);

    resetComplexRealScale(T, x);
    realScaleComplex(T, n, alpha, x.ptr, inc);
    try expectComplexRealScale(T, x);

    const inf = std.math.inf(R);
    const guard = complexValue(T, 12345, -12345);
    for ([_]BlasInt{ 1, 3 }) |step| {
        var small: [7]T = @splat(guard);
        const gap = @abs(step);
        small[0] = .{ .re = inf, .im = 1 };
        small[gap] = .{ .re = -2, .im = -inf };
        small[2 * gap] = .{ .re = negativeZero(R), .im = 0 };
        realScaleComplex(T, 3, alpha, &small, step);
        try std.testing.expectEqual(T{ .re = inf, .im = 2 }, small[0]);
        try std.testing.expectEqual(T{ .re = -4, .im = -inf }, small[gap]);
        try std.testing.expectEqual(@as(FloatBits(R), @bitCast(negativeZero(R))), @as(FloatBits(R), @bitCast(small[2 * gap].re)));
        try std.testing.expectEqual(@as(FloatBits(R), 0), @as(FloatBits(R), @bitCast(small[2 * gap].im)));
        for (small, 0..) |entry, index| {
            if (index != 0 and index != gap and index != 2 * gap) try std.testing.expectEqual(guard, entry);
        }
    }

    // Reference BLAS CSSCAL and ZDSCAL return immediately for INCX <= 0.
    for ([_]BlasInt{ 0, -1, -3 }) |step| {
        var small: [7]T = @splat(guard);
        small[0] = .{ .re = inf, .im = 1 };
        small[3] = .{ .re = -2, .im = -inf };
        small[6] = .{ .re = negativeZero(R), .im = 0 };
        const before = small;
        realScaleComplex(T, 3, alpha, &small, step);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&small));
    }
}

fn highPrecisionNrm2Expected(comptime R: type, component_count: usize) R {
    const W = if (R == f32) f64 else f128;
    const scale: W = @floatCast(std.math.floatTrueMin(R));
    const count: W = @floatFromInt(component_count);
    return @floatCast(scale * @sqrt(count));
}

fn checkSubnormalRealNrm2(comptime T: type) !void {
    const allocator = std.testing.allocator;
    const storage_len = 2 * large_odd_n - 1;
    const x = try allocator.alloc(T, storage_len);
    defer allocator.free(x);
    const tiny = std.math.floatTrueMin(T);
    for (0..large_odd_n) |i| {
        x[2 * i] = if (i % 2 == 0) tiny else -tiny;
        if (2 * i + 1 < storage_len) x[2 * i + 1] = 1;
    }
    const n = asBlasInt(large_odd_n);
    const inc: BlasInt = 2;
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);
    runtime.setMaxThreads(2);
    const candidate = reduction("nrm2", T, n, x.ptr, inc);
    const expected = highPrecisionNrm2Expected(T, large_odd_n);
    const tolerance = tiny * @as(T, 32);
    try std.testing.expect(std.math.isFinite(candidate) and candidate > 0);
    try std.testing.expectApproxEqAbs(expected, candidate, tolerance);
}

fn checkSubnormalComplexNrm2(comptime T: type) !void {
    const R = Real(T);
    const allocator = std.testing.allocator;
    const storage_len = 2 * large_odd_n - 1;
    const x = try allocator.alloc(T, storage_len);
    defer allocator.free(x);
    const tiny = std.math.floatTrueMin(R);
    for (0..large_odd_n) |i| {
        x[2 * i] = .{ .re = tiny, .im = -tiny };
        if (2 * i + 1 < storage_len) x[2 * i + 1] = complexValue(T, 1, 1);
    }
    const n = asBlasInt(large_odd_n);
    const inc: BlasInt = 2;
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);
    runtime.setMaxThreads(2);
    const candidate = reduction("nrm2", T, n, x.ptr, inc);
    const expected = highPrecisionNrm2Expected(R, 2 * large_odd_n);
    const tolerance = tiny * @as(R, 32);
    try std.testing.expect(std.math.isFinite(candidate) and candidate > 0);
    try std.testing.expectApproxEqAbs(expected, candidate, tolerance);
}

fn checkComplexUpdates(comptime T: type) !void {
    const allocator = std.testing.allocator;
    const storage_len = 2 * large_odd_n - 1;
    const single_x = try allocator.alloc(T, storage_len);
    defer allocator.free(single_x);
    const single_y = try allocator.alloc(T, storage_len);
    defer allocator.free(single_y);
    const multi_x = try allocator.alloc(T, storage_len);
    defer allocator.free(multi_x);
    const multi_y = try allocator.alloc(T, storage_len);
    defer allocator.free(multi_y);
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);

    inline for (std.meta.tags(ComplexUpdate)) |update| {
        resetComplex(T, single_x, single_y);
        resetComplex(T, multi_x, multi_y);
        runtime.setMaxThreads(1);
        runComplexUpdate(T, update, single_x, single_y);
        runtime.setMaxThreads(2);
        runComplexUpdate(T, update, multi_x, multi_y);
        for (0..large_odd_n) |i| {
            const physical = 2 * i;
            const expected = expectedComplexUpdate(T, update, i);
            try expectComplexApprox(T, expected.x, single_x[physical]);
            try expectComplexApprox(T, expected.y, single_y[physical]);
            try expectComplexApprox(T, single_x[physical], multi_x[physical]);
            try expectComplexApprox(T, single_y[physical], multi_y[physical]);
            if (physical + 1 < storage_len) {
                try std.testing.expectEqual(complexValue(T, 12345, -12345), single_x[physical + 1]);
                try std.testing.expectEqual(complexValue(T, -23456, 23456), single_y[physical + 1]);
                try std.testing.expectEqual(single_x[physical + 1], multi_x[physical + 1]);
                try std.testing.expectEqual(single_y[physical + 1], multi_y[physical + 1]);
            }
        }
    }
}

fn checkRealReductions(comptime T: type) !void {
    const allocator = std.testing.allocator;
    const storage_len = 2 * large_odd_n - 1;
    const x = try allocator.alloc(T, storage_len);
    defer allocator.free(x);
    const y = try allocator.alloc(T, storage_len);
    defer allocator.free(y);
    for (0..large_odd_n) |i| {
        x[2 * i] = @floatFromInt(@as(i32, @intCast(i % 3)) - 1);
        y[2 * i] = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
        if (2 * i + 1 < storage_len) {
            x[2 * i + 1] = 12345;
            y[2 * i + 1] = -23456;
        }
    }
    const n = asBlasInt(large_odd_n);
    const inc: BlasInt = 2;
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);
    runtime.setMaxThreads(1);
    const single_dot = dot(T, n, x.ptr, inc, y.ptr, inc, false);
    const single_asum = reduction("asum", T, n, x.ptr, inc);
    const single_nrm2 = reduction("nrm2", T, n, x.ptr, inc);
    const single_mixed = if (T == f32) cblas.cblas_dsdot(n, x.ptr, inc, y.ptr, inc) else 0;
    runtime.setMaxThreads(2);
    const multi_dot = dot(T, n, x.ptr, inc, y.ptr, inc, false);
    const multi_asum = reduction("asum", T, n, x.ptr, inc);
    const multi_nrm2 = reduction("nrm2", T, n, x.ptr, inc);
    const multi_mixed = if (T == f32)
        cblas.cblas_dsdot(n, x.ptr, inc, y.ptr, inc)
    else
        0;
    const tolerance: T = if (T == f32) 0.01 else 1e-10;
    var expected_dot: f64 = 0;
    var expected_asum: f64 = 0;
    var expected_squares: f64 = 0;
    for (0..large_odd_n) |i| {
        const x_value: f64 = x[2 * i];
        const y_value: f64 = y[2 * i];
        expected_dot += x_value * y_value;
        expected_asum += @abs(x_value);
        expected_squares += x_value * x_value;
    }
    for ([_]T{ single_dot, multi_dot }) |actual| try std.testing.expectApproxEqAbs(@as(T, @floatCast(expected_dot)), actual, tolerance);
    for ([_]T{ single_asum, multi_asum }) |actual| try std.testing.expectApproxEqAbs(@as(T, @floatCast(expected_asum)), actual, tolerance);
    for ([_]T{ single_nrm2, multi_nrm2 }) |actual| try std.testing.expectApproxEqAbs(@as(T, @floatCast(@sqrt(expected_squares))), actual, tolerance);
    if (T == f32) {
        try std.testing.expectApproxEqAbs(expected_dot, single_mixed, 1e-10);
        try std.testing.expectApproxEqAbs(expected_dot, multi_mixed, 1e-10);
    }

    const nan_index = large_odd_n / 2;
    const first_max = nan_index + 1;
    const second_max = large_odd_n - 9;
    x[2 * nan_index] = std.math.nan(T);
    x[2 * first_max] = -100;
    x[2 * second_max] = 100;
    runtime.setMaxThreads(1);
    const single_iamax = reduction("amax", T, n, x.ptr, inc);
    runtime.setMaxThreads(2);
    const multi_iamax = reduction("amax", T, n, x.ptr, inc);
    try std.testing.expectEqual(@as(usize, first_max), single_iamax);
    try std.testing.expectEqual(single_iamax, multi_iamax);
    const nan_dot = dot(T, n, x.ptr, inc, y.ptr, inc, false);
    const nan_asum = reduction("asum", T, n, x.ptr, inc);
    const nan_nrm2 = reduction("nrm2", T, n, x.ptr, inc);
    try std.testing.expect(std.math.isNan(nan_dot));
    try std.testing.expect(std.math.isNan(nan_asum));
    try std.testing.expect(std.math.isNan(nan_nrm2));
    if (T == f32) {
        const nan_mixed = cblas.cblas_dsdot(n, x.ptr, inc, y.ptr, inc);
        try std.testing.expect(std.math.isNan(nan_mixed));
    }
    x[0] = std.math.nan(T);
    try std.testing.expectEqual(@as(usize, 0), reduction("amax", T, n, x.ptr, inc));
}

fn checkComplexReductions(comptime T: type) !void {
    const R = Real(T);
    const allocator = std.testing.allocator;
    const storage_len = 2 * large_odd_n - 1;
    const x = try allocator.alloc(T, storage_len);
    defer allocator.free(x);
    const y = try allocator.alloc(T, storage_len);
    defer allocator.free(y);
    for (0..large_odd_n) |i| {
        x[2 * i] = complexValue(T, @floatFromInt(@as(i32, @intCast(i % 3)) - 1), @floatFromInt(@as(i32, @intCast(i % 5)) - 2));
        y[2 * i] = complexValue(T, @floatFromInt(@as(i32, @intCast(i % 7)) - 3), @floatFromInt(@as(i32, @intCast(i % 3)) - 1));
        if (2 * i + 1 < storage_len) {
            x[2 * i + 1] = complexValue(T, 12345, -12345);
            y[2 * i + 1] = complexValue(T, -23456, 23456);
        }
    }
    const n = asBlasInt(large_odd_n);
    const inc: BlasInt = 2;
    const previous = runtime.maxThreadsOverride();
    defer runtime.setMaxThreads(previous);
    runtime.setMaxThreads(1);
    const single_dotu = dot(T, n, x.ptr, inc, y.ptr, inc, false);
    const single_dotc = dot(T, n, x.ptr, inc, y.ptr, inc, true);
    const single_asum = reduction("asum", T, n, x.ptr, inc);
    const single_nrm2 = reduction("nrm2", T, n, x.ptr, inc);
    runtime.setMaxThreads(2);
    const multi_dotu = dot(T, n, x.ptr, inc, y.ptr, inc, false);
    const multi_dotc = dot(T, n, x.ptr, inc, y.ptr, inc, true);
    const multi_asum = reduction("asum", T, n, x.ptr, inc);
    const multi_nrm2 = reduction("nrm2", T, n, x.ptr, inc);
    const tolerance: R = if (T == ComplexF32) 0.1 else 1e-9;
    var expected_dotu: [2]f64 = .{ 0, 0 };
    var expected_dotc: [2]f64 = .{ 0, 0 };
    var expected_asum: f64 = 0;
    var expected_squares: f64 = 0;
    for (0..large_odd_n) |i| {
        const xr: f64 = x[2 * i].re;
        const xi: f64 = x[2 * i].im;
        const yr: f64 = y[2 * i].re;
        const yi: f64 = y[2 * i].im;
        expected_dotu[0] += xr * yr - xi * yi;
        expected_dotu[1] += xr * yi + xi * yr;
        expected_dotc[0] += xr * yr + xi * yi;
        expected_dotc[1] += xr * yi - xi * yr;
        expected_asum += @abs(xr) + @abs(xi);
        expected_squares += xr * xr + xi * xi;
    }
    for ([_]T{ single_dotu, multi_dotu }) |actual| {
        try std.testing.expectApproxEqAbs(@as(R, @floatCast(expected_dotu[0])), actual.re, tolerance);
        try std.testing.expectApproxEqAbs(@as(R, @floatCast(expected_dotu[1])), actual.im, tolerance);
    }
    for ([_]T{ single_dotc, multi_dotc }) |actual| {
        try std.testing.expectApproxEqAbs(@as(R, @floatCast(expected_dotc[0])), actual.re, tolerance);
        try std.testing.expectApproxEqAbs(@as(R, @floatCast(expected_dotc[1])), actual.im, tolerance);
    }
    for ([_]R{ single_asum, multi_asum }) |actual| try std.testing.expectApproxEqAbs(@as(R, @floatCast(expected_asum)), actual, tolerance);
    for ([_]R{ single_nrm2, multi_nrm2 }) |actual| try std.testing.expectApproxEqAbs(@as(R, @floatCast(@sqrt(expected_squares))), actual, tolerance);

    const nan_index = large_odd_n / 2;
    const first_max = nan_index + 1;
    const second_max = large_odd_n - 9;
    x[2 * nan_index] = complexValue(T, std.math.nan(R), 0);
    x[2 * first_max] = complexValue(T, -60, 40);
    x[2 * second_max] = complexValue(T, 50, -50);
    runtime.setMaxThreads(1);
    const single_iamax = reduction("amax", T, n, x.ptr, inc);
    runtime.setMaxThreads(2);
    const multi_iamax = reduction("amax", T, n, x.ptr, inc);
    try std.testing.expectEqual(@as(usize, first_max), single_iamax);
    try std.testing.expectEqual(single_iamax, multi_iamax);
    const nan_dot = dot(T, n, x.ptr, inc, y.ptr, inc, false);
    const nan_asum = reduction("asum", T, n, x.ptr, inc);
    const nan_nrm2 = reduction("nrm2", T, n, x.ptr, inc);
    try std.testing.expect(std.math.isNan(nan_dot.re));
    try std.testing.expect(std.math.isNan(nan_dot.im));
    try std.testing.expect(std.math.isNan(nan_asum));
    try std.testing.expect(std.math.isNan(nan_nrm2));
    x[0] = complexValue(T, std.math.nan(R), 0);
    try std.testing.expectEqual(@as(usize, 0), reduction("amax", T, n, x.ptr, inc));
}

test "stride-two real updates match single-thread results with odd exact storage" {
    try checkRealUpdates(f32);
    try checkRealUpdates(f64);
}

test "stride-two complex updates match single-thread results with odd exact storage" {
    // Exercise the published complex ABI storage using bit patterns that
    // distinguish zeros, infinities, NaN payloads and the two components.
    const component_bits = [16]u32{
        0x3f800000, 0x40000000, 0x80000000, 0x00000000,
        0x7f800000, 0xff800000, 0x7fc12345, 0xffc54321,
        0x00000001, 0x80000001, 0x3e800000, 0xbf000000,
        0x40400000, 0xc0800000, 0x40800000, 0xc0900000,
    };
    var pairs: [15]ComplexF32 = @splat(.{ .re = 123, .im = -456 });
    for (0..8) |i| pairs[2 * i] = .{ .re = @bitCast(component_bits[2 * i]), .im = @bitCast(component_bits[2 * i + 1]) };
    var destination: [15]ComplexF32 = @splat(.{ .re = -789, .im = 123 });
    cblas.cblas_cswap(8, &pairs, 2, &destination, 2);
    for (0..8) |i| {
        try std.testing.expectEqual(component_bits[i * 2], @as(u32, @bitCast(destination[2 * i].re)));
        try std.testing.expectEqual(component_bits[i * 2 + 1], @as(u32, @bitCast(destination[2 * i].im)));
        try std.testing.expectEqual(ComplexF32{ .re = -789, .im = 123 }, pairs[2 * i]);
    }
    for (0..7) |i| {
        try std.testing.expectEqual(ComplexF32{ .re = 123, .im = -456 }, pairs[2 * i + 1]);
        try std.testing.expectEqual(ComplexF32{ .re = -789, .im = 123 }, destination[2 * i + 1]);
    }

    try checkComplexUpdates(ComplexF32);
    try checkComplexUpdates(ComplexF64);
}

test "stride-two real reductions preserve ordered results and iamax semantics" {
    try checkRealReductions(f32);
    try checkRealReductions(f64);
}

test "stride-two complex reductions preserve ordered results and iamax semantics" {
    try checkComplexReductions(ComplexF32);
    try checkComplexReductions(ComplexF64);
}

test "stride-two subnormal real nrm2 stays finite" {
    try checkSubnormalRealNrm2(f32);
    try checkSubnormalRealNrm2(f64);
}

test "stride-two subnormal complex nrm2 stays finite" {
    try checkSubnormalComplexNrm2(ComplexF32);
    try checkSubnormalComplexNrm2(ComplexF64);
}

test "CSSCAL and ZDSCAL keep complex components independent" {
    try checkComplexRealScale(ComplexF32);
    try checkComplexRealScale(ComplexF64);
}

test "checked stride-two operations reject malformed and aliased views before writing" {
    var input = [_]f64{ 1, 901, 2, 902, 3, 903, 4 };
    const original = input;
    var output = [_]f64{ 11, 911, 12, 912, 13 };
    const original_output = output;
    const valid_input = try blas.constVector(f64, input[2..], .{ .length = 3, .stride = 2 });
    const valid_output = try blas.vector(f64, &output, .{ .length = 3, .stride = 2 });
    try std.testing.expectError(error.InvalidStride, blas.constVector(f64, &input, .{ .length = 3, .stride = 0 }));
    try std.testing.expectError(error.BufferTooSmall, blas.vector(f64, output[0..4], .{ .length = 3, .stride = 2 }));
    const short_input = try blas.constVector(f64, &input, .{ .length = 2, .stride = 2 });
    try std.testing.expectError(error.DimensionMismatch, blas.scaleVectorInto(.{ .input_vector = short_input, .result_vector = valid_output, .scale = @as(f64, 2) }));
    try std.testing.expectEqualSlices(f64, &original_output, &output);

    const overlapping = try blas.vector(f64, input[0..5], .{ .length = 3, .stride = 2 });
    try std.testing.expectError(error.AliasingNotAllowed, blas.scaleVectorInto(.{ .input_vector = valid_input, .result_vector = overlapping, .scale = @as(f64, 2) }));
    try std.testing.expectError(error.AliasingNotAllowed, blas.copyVector(.{ .source_vector = valid_input, .destination_vector = overlapping }));
    try std.testing.expectEqualSlices(f64, &original, &input);
}
