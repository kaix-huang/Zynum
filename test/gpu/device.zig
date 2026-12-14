// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! End-to-end consumer of the installed public GPU API. This executable
//! requires a real device. Missing hardware or driver is a test failure.
const std = @import("std");
const gpu = @import("zynum-gpu");
const image = @embedFile("zynum-gpu-ptx");
const t = std.testing;
const print = std.debug.print;
const Device = gpu.Device;
const Buffer = gpu.Buffer;

fn near(comptime T: type, actual: T, expected: f64, tol: f64) !void {
    if (!std.math.isFinite(actual) or @abs(@as(f64, actual) - expected) > tol * @max(1, @abs(expected))) {
        print("got {e}, expected {e}, tolerance {e}\n", .{ actual, expected, tol });
        return error.NumericalMismatch;
    }
}
fn upload(comptime T: type, d: *Device, data: []const T) !Buffer(T) {
    const b = try d.alloc(T, data.len);
    errdefer d.free(b) catch {};
    try d.write(b, data);
    return b;
}
fn ownership(d: *Device) !void {
    const initial = try d.info();
    var copy = d.*;
    try t.expectError(error.MovedDevice, copy.info());
    try t.expectError(error.MemoryBudgetExceeded, d.alloc(f64, 64 * 1024 * 1024));
    try t.expectError(error.SizeOverflow, d.alloc(f64, std.math.maxInt(usize)));
    const a = try d.alloc(f64, 16);
    const head = try a.slice(0, 8);
    const tail = try a.slice(8, 16);
    try t.expectError(error.InvalidBuffer, d.free(head));
    try t.expectError(error.InvalidBuffer, a.slice(3, 17));
    var forged = head;
    forged.len = 17;
    try t.expectError(error.InvalidBuffer, gpu.blas.axpby(f64, d, 0, forged, 0, forged));
    try t.expectError(error.AliasingNotAllowed, gpu.blas.axpby(f64, d, 1, head, 0, try a.slice(1, 9)));
    try t.expectError(error.DimensionMismatch, d.write(head, &.{ 3, 4 }));
    try d.write(head, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    try gpu.blas.axpby(f64, d, 3, head, 0, tail);
    try gpu.blas.axpby(f64, d, 2, tail, 1, tail);
    var actual: [8]f64 = undefined;
    try d.read(tail, &actual);
    try t.expectEqualSlices(f64, &.{ 9, 18, 27, 36, 45, 54, 63, 72 }, &actual);
    try d.free(a);
    const b = try d.alloc(f64, 16);
    try t.expectError(error.StaleBuffer, d.free(a));
    try t.expectError(error.StaleBuffer, d.read(tail, &actual));
    try d.free(b);
    const zero = try d.alloc(f32, 0);
    try d.write(zero, &.{});
    try d.free(zero);
    try t.expectEqual(initial.bytes_in_use, (try d.info()).bytes_in_use);
}
fn patternTest(comptime T: type, d: *Device) !void {
    const diag = try upload(T, d, &.{ -1, -0.5, 0, 0.5, 1 });
    defer d.free(diag) catch {};
    const x = try upload(T, d, &.{ 1, 2, 3, 4, 5 });
    defer d.free(x) catch {};
    const y = try d.alloc(T, 5);
    defer d.free(y) catch {};
    const work = try d.alloc(T, 25);
    defer d.free(work) catch {};
    const scratch = [3]Buffer(T){ try work.slice(0, 5), try work.slice(5, 10), try work.slice(10, 15) };
    const pair = [2]Buffer(T){ try work.slice(15, 20), try work.slice(20, 25) };
    const action = gpu.patterns.Diagonal(T){ .values = diag };
    const cheb = gpu.patterns.Chebyshev(T, @TypeOf(action)){
        .action = action,
        .coefficients = &.{ 0, 0, 1 },
        .scratch = scratch,
    };
    var out: [5]T = undefined;
    try cheb.apply(d, x, y);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, -1, -3, -2, 5 }, &out);
    try gpu.patterns.power(T, d, cheb, 2, x, y, pair);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, 0.5, 3, 1, 5 }, &out);
    try gpu.patterns.horner(T, d, action, &.{ -1, 0, 2 }, x, y, pair);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, -1, -3, -2, 5 }, &out);

    const Failing = struct {
        calls: usize = 0,
        pub fn apply(self: *@This(), device: *Device, input: Buffer(T), result: Buffer(T)) !void {
            self.calls += 1;
            if (self.calls == 2) return error.OperatorFailed;
            try gpu.blas.axpby(T, device, 1, input, 0, result);
        }
    };
    var failure = Failing{};
    try t.expectError(error.OperatorFailed, gpu.patterns.chebyshev(T, d, &failure, &.{ 3, 4, 5, 6 }, .{}, x, y, scratch));
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, -1, -3, -2, 5 }, &out);
    try gpu.patterns.chebyshev(T, d, &failure, &.{ 1, 2, 3 }, .{ .scale = 0, .shift = 0.5 }, x, y, scratch);
    try t.expectEqual(2, failure.calls);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 0.5, 1, 1.5, 2, 2.5 }, &out);
    try t.expectError(error.AliasingNotAllowed, gpu.patterns.chebyshev(T, d, action, &.{ 1, 2 }, .{}, x, y, .{ scratch[0], x, scratch[2] }));
    try t.expectError(error.InvalidCoefficient, gpu.patterns.chebyshev(T, d, action, &.{ 1, std.math.nan(T) }, .{}, x, y, scratch));
}

fn denseTest(comptime T: type, d: *Device, m: u32, n: u32, k: u32, mode: gpu.blas.Accumulation) !void {
    const alloc = std.heap.page_allocator;
    const a = try alloc.alloc(T, @as(usize, m) * k);
    defer alloc.free(a);
    const b = try alloc.alloc(T, @as(usize, k) * n);
    defer alloc.free(b);
    const c = try alloc.alloc(T, (@as(usize, m) + 1) * n);
    defer alloc.free(c);
    const lda = m;
    const ldb = k;
    const ldc = m + 1;
    const len = @as(usize, ldc) * n;
    for (a[0 .. m * k], 0..) |*p, i| p.* = (@as(T, @floatFromInt(i % 23)) - 11) / 16;
    for (b[0 .. k * n], 0..) |*p, i| p.* = (@as(T, @floatFromInt(i % 11)) - 5) / 8;
    @memset(c[0..len], -71);
    for (0..n) |j| @memset(c[j * ldc ..][0..m], std.math.nan(T));
    const left = try upload(T, d, a[0 .. m * k]);
    defer d.free(left) catch {};
    const right = try upload(T, d, b[0 .. k * n]);
    defer d.free(right) catch {};
    const out = try upload(T, d, c[0..len]);
    defer d.free(out) catch {};
    const g = gpu.blas.Gemm{ .m = m, .n = n, .k = k, .lda = lda, .ldb = ldb, .ldc = ldc, .accumulation = mode };
    try gpu.blas.gemm(T, d, g, -0.5, left, right, 0, out);
    try d.read(out, c[0..len]);
    for (0..n) |j| {
        for (0..m) |i| {
            var sum: f64 = 0;
            for (0..k) |q| sum += @as(f64, a[q * lda + i]) * @as(f64, b[j * ldb + q]);
            try near(T, c[j * ldc + i], -0.5 * sum, 0);
        }
        try t.expectEqual(-71, c[j * ldc + m]);
    }
    const empty = try left.slice(0, 0);
    try gpu.blas.gemm(T, d, g, 0, empty, empty, 0, out);
    try d.read(out, c[0..len]);
    for (0..n) |j| {
        for (0..m) |i| try t.expectEqual(0, c[j * ldc + i]);
        try t.expectEqual(-71, c[j * ldc + m]);
    }
    try t.expectError(error.BufferTooSmall, gpu.blas.gemm(T, d, g, 1, empty, right, 0, out));
    if (k <= n) try t.expectError(error.AliasingNotAllowed, gpu.blas.gemm(T, d, g, 1, out, right, 0, out));
    if (T == f32) {
        var bad = g;
        bad.accumulation = .fp64_mma;
        try t.expectError(error.UnsupportedPrecision, gpu.blas.gemm(T, d, bad, 1, left, right, 0, out));
    }
}
fn sparseTest(comptime T: type, d: *Device) !void {
    var indices = [_]u32{ 0, 1, 2, 0, 1, 2, 3 };
    const source = gpu.sparse.Csr(T){
        .columns = 4,
        .row_offsets = &.{ 0, 3, 3, 6, 7 },
        .column_indices = &indices,
        .values = &.{ 2, -1, 0.25, -1, 2, -1, 0.5 },
    };
    const a = try gpu.sparse.Plan(T).init(d, source);
    indices[0] = 99999;
    const x = try d.alloc(T, 90);
    defer d.free(x) catch {};
    const y = try d.alloc(T, 108);
    defer d.free(y) catch {};
    var xh: [90]T = undefined;
    var yh: [108]T = undefined;
    for (0..18) |j| {
        const col: T = @floatFromInt(j + 1);
        xh[j * 5 ..][0..5].* = .{ col, 2 * col, 3 * col, 4 * col, -433 };
    }
    try d.write(x, &xh);
    for ([_]u32{ 1, 3, 8, 9, 18 }) |k| {
        @memset(&yh, -71);
        try d.write(y, &yh);
        try a.multiply(d, .{ .rhs = k, .ldx = 5, .ldy = 6 }, 1, x, 0, y);
        try d.read(y, &yh);
        for (0..18) |j| {
            const col: T = @floatFromInt(j + 1);
            if (j < k) try t.expectEqualSlices(T, &.{ 0.75 * col, 0, 0, 2 * col, -71, -71 }, yh[j * 6 ..][0..6]) else for (yh[j * 6 ..][0..6]) |v| try t.expectEqual(-71, v);
        }
    }
    try t.expectError(error.InvalidStride, a.multiply(d, .{ .ldx = 3 }, 1, x, 0, y));
    try t.expectError(error.AliasingNotAllowed, a.multiply(d, .{}, 1, x, 0, x));
    const tmp = try d.alloc(T, 12);
    defer d.free(tmp) catch {};
    const scratch = [3]Buffer(T){ try tmp.slice(0, 4), try tmp.slice(4, 8), try tmp.slice(8, 12) };
    const small = try y.slice(0, 4);
    try gpu.patterns.chebyshev(T, d, a, &.{ 0, 1 }, .{ .scale = 2, .shift = 1 }, try x.slice(0, 4), small, scratch);
    try d.read(small, yh[0..4]);
    try t.expectEqualSlices(T, &.{ 2.5, 2, 3, 8 }, yh[0..4]);
    try a.deinit(d);
    try t.expectError(error.StaleBuffer, a.shape(d));
    try t.expectError(error.InvalidCsr, gpu.sparse.Plan(T).init(d, source));
}
fn lapackTest(comptime T: type, d: *Device, n: u32) !void {
    const count = 5;
    const ld = n + 2;
    const stride = ld * n + 3;
    const span = stride * count;
    const distance = n + 1;
    const marker: T = -77;
    var a: [(34 * 32 + 3) * count]T = undefined;
    var q: [a.len]T = undefined;
    var values: [33 * count]T = undefined;
    var status: [count]u32 = undefined;
    @memset(a[0..span], marker);
    for (0..count) |b| for (0..n) |j| for (0..n) |i| {
        a[b * stride + j * ld + i] = if (i == j) 4 else if (i + 1 == j or j + 1 == i) -1 else 0;
    };
    a[stride] = -1;
    a[2 * stride] = std.math.inf(T);
    if (n > 1) a[3 * stride + ld] = 0.25;
    const left = try upload(T, d, a[0..span]);
    defer d.free(left) catch {};
    const out = try d.alloc(T, span);
    defer d.free(out) catch {};
    const w = try d.alloc(T, distance * count);
    defer d.free(w) catch {};
    const info = try d.alloc(u32, count);
    defer d.free(info) catch {};
    const g = gpu.lapack.MatrixBatch{ .n = n, .count = count, .input_ld = ld, .output_ld = ld, .input_distance = stride, .output_distance = stride };
    @memset(q[0..span], marker);
    try d.write(out, q[0..span]);
    try gpu.lapack.potrf(T, d, g, left, out, info);
    try d.read(out, q[0..span]);
    try d.read(info, &status);
    try t.expectEqualSlices(u32, &.{ 0, 1, gpu.lapack.status.nonfinite, 0, 0 }, &status);
    const tol: f64 = if (T == f32) 2e-4 else 3e-12;
    for (0..count) |b| {
        const base = b * stride;
        for (0..n) |j| for (0..ld) |i| {
            const at = base + j * ld + i;
            if (i >= n or i < j or status[b] != 0) {
                try t.expectEqual(marker, q[at]);
            } else {
                var product: f64 = 0;
                for (0..j + 1) |k| product += @as(f64, q[base + k * ld + i]) * q[base + k * ld + j];
                try near(f64, product, a[at], tol);
            }
        };
        for (q[base + ld * n .. base + stride]) |v| try t.expectEqual(marker, v);
    }
    try t.expectError(error.AliasingNotAllowed, gpu.lapack.potrf(T, d, g, left, left, info));
    @memset(q[0..span], marker);
    @memset(values[0 .. distance * count], marker);
    try d.write(out, q[0..span]);
    try d.write(w, values[0 .. distance * count]);
    try gpu.eigensolver.syev(T, d, .{ .matrix = g, .value_distance = distance }, left, w, out, info);
    try d.read(info, &status);
    try d.read(out, q[0..span]);
    try d.read(w, values[0 .. distance * count]);
    try t.expectEqualSlices(u32, &.{ 0, 0, gpu.lapack.status.nonfinite, if (n > 1) gpu.lapack.status.asymmetric else 0, 0 }, &status);
    for (0..count) |b| {
        const base = b * stride;
        const val = values[b * distance ..][0..distance];
        try t.expectEqual(marker, val[n]);
        if (status[b] != 0) {
            for (val) |v| try t.expectEqual(marker, v);
            for (q[base..][0..stride]) |v| try t.expectEqual(marker, v);
            continue;
        }
        for (0..n) |j| {
            if (j > 0) try t.expect(val[j] >= val[j - 1]);
            if (b == 0) {
                const angle = std.math.pi * @as(f64, @floatFromInt(j + 1)) / @as(f64, @floatFromInt(n + 1));
                try near(T, val[j], 4 - 2 * @cos(angle), tol);
            }
            for (0..n) |i| {
                var product: f64 = 0;
                var gram: f64 = 0;
                for (0..n) |k| {
                    const v: f64 = q[base + j * ld + k];
                    product += @as(f64, a[base + k * ld + i]) * v;
                    gram += @as(f64, q[base + i * ld + k]) * v;
                }
                try near(f64, product, @as(f64, val[j]) * q[base + j * ld + i], tol);
                try near(f64, gram, if (i == j) 1 else 0, tol);
            }
            for (q[base + j * ld + n .. base + (j + 1) * ld]) |v| try t.expectEqual(marker, v);
        }
        for (q[base + ld * n .. base + stride]) |v| try t.expectEqual(marker, v);
    }
    if (n > 1) {
        @memset(q[0..span], marker);
        try d.write(out, q[0..span]);
        try gpu.eigensolver.syev(T, d, .{ .matrix = g, .value_distance = distance, .max_sweeps = 0 }, left, w, out, info);
        try d.read(info, &status);
        try t.expectEqual(gpu.lapack.status.iteration_limit, status[0]);
        try d.read(out, q[0..span]);
        for (q[0..stride]) |v| try t.expectEqual(marker, v);
    }
}
fn fftTest(comptime T: type, d: *Device, n: u32, batch: u32) !void {
    const C = gpu.Complex(T);
    const plan = try gpu.fft.Plan(T).init(d, n);
    try t.expectEqual(n, try plan.length(d));
    const s: usize = if (batch == 3) 2 else 1;
    const dist: usize = n * s + 1;
    const input_len = dist * batch;
    const output_len = @as(usize, n) * (batch + 1);
    const alloc = std.heap.page_allocator;
    var x = try alloc.alloc(C, input_len);
    defer alloc.free(x);
    const y = try alloc.alloc(C, output_len);
    defer alloc.free(y);
    const z = try alloc.alloc(C, input_len);
    defer alloc.free(z);
    const marker = C{ .re = -99, .im = 67 };
    @memset(x, marker);
    @memset(y, marker);
    @memset(z, marker);
    for (0..batch) |b| {
        for (0..n) |i| {
            const re = (@as(T, @floatFromInt((i * 11 + b * 3) % 17)) - 8) / 16;
            const im = (@as(T, @floatFromInt((i * 7 + b * 13) % 19)) - 9) / 16;
            x[b * dist + i * s] = .{ .re = re, .im = im };
        }
    }
    const a = try upload(C, d, x);
    defer d.free(a) catch {};
    const b = try upload(C, d, y);
    defer d.free(b) catch {};
    const inv = try upload(C, d, z);
    defer d.free(inv) catch {};
    const src = gpu.fft.Layout{ .stride = s, .distance = dist };
    const dst = gpu.fft.Layout{ .stride = batch + 1, .distance = 1 };
    if (n > 1) try t.expectError(error.InvalidStride, plan.execute(d, .{ .direction = .forward, .batch = batch, .input = .{ .distance = 1 } }, a, b));
    try t.expectError(error.AliasingNotAllowed, plan.execute(d, .{ .direction = .forward }, a, a));
    try plan.execute(d, .{ .direction = .forward, .batch = batch, .input = src, .output = dst }, a, b);
    try plan.execute(d, .{ .direction = .inverse, .batch = batch, .input = dst, .output = src }, b, inv);
    try d.read(b, y);
    try d.read(inv, z);
    const size: f64 = @floatFromInt(n);
    const tol: f64 = if (T == f32) 2e-5 else 3e-12;
    for (0..n) |i| try t.expectEqual(marker, y[i * (batch + 1) + batch]);
    for (0..batch) |j| {
        for (0..dist) |i| {
            const p = j * dist + i;
            if (i % s != 0 or i / s >= n) try t.expectEqual(marker, z[p]) else {
                try near(f64, @as(f64, z[p].re) / size, x[p].re, tol);
                try near(f64, @as(f64, z[p].im) / size, x[p].im, tol);
            }
        }
        // An independent DFT catches a matching forward/inverse permutation.
        if (j != 0 and j + 1 != batch) continue;
        for ([_]usize{ 0, 1 % n, n / 4, n / 2, n - 1 }) |k| {
            var expected_re: f64 = 0;
            var expected_im: f64 = 0;
            for (0..n) |i| {
                const angle = -std.math.tau * @as(f64, @floatFromInt(k * i % n)) / size;
                const v = x[j * dist + i * s];
                expected_re += v.re * @cos(angle) - v.im * @sin(angle);
                expected_im += v.re * @sin(angle) + v.im * @cos(angle);
            }
            const actual = y[j + k * (batch + 1)];
            try near(T, actual.re, expected_re, tol * @sqrt(size));
            try near(T, actual.im, expected_im, tol * @sqrt(size));
        }
    }
    try plan.deinit(d);
    try t.expectError(error.StaleBuffer, plan.length(d));
}
fn poissonTest(comptime T: type, d: *Device, dims: [3]u32) !void {
    const grid = gpu.poisson.Grid{ .lengths = dims, .spacing = .{ 1, 0.5, 2 } };
    const count = try grid.points();
    const plan = try gpu.poisson.Plan(T).init(d, grid);
    defer plan.deinit(d) catch {};
    try t.expectEqual(count, try plan.points(d));
    const alloc = std.heap.page_allocator;
    const exact = try alloc.alloc(T, count);
    defer alloc.free(exact);
    const rhs = try alloc.alloc(T, count);
    defer alloc.free(rhs);
    const actual = try alloc.alloc(T, count);
    defer alloc.free(actual);
    var mean: f64 = 0;
    for (exact, 0..) |*v, i| {
        const r = (i * 149 + i / 3 + i / 13) % 61;
        v.* = (@as(T, @floatFromInt(r)) - 30) / 16;
        mean += v.*;
    }
    mean /= @floatFromInt(count);
    // Build f with an independent real-space stencil. Offset by a
    // constant so the incompatible mean must be projected out.
    const steps = [3]usize{ 1, dims[0], dims[0] * dims[1] };
    for (rhs, 0..) |*f, i| {
        var value: f64 = 2;
        for (dims, steps, grid.spacing) |n, step, h| {
            const index = (i / step) % n;
            const prev = if (index == 0) i + (n - 1) * step else i - step;
            const next = if (index + 1 == n) i - (n - 1) * step else i + step;
            value += (2 * @as(f64, exact[i]) - exact[prev] - exact[next]) / (h * h);
        }
        f.* = @floatCast(value);
    }
    const src = try upload(T, d, rhs);
    defer d.free(src) catch {};
    const dst = try d.alloc(T, count);
    defer d.free(dst) catch {};
    const scratch = try d.alloc(gpu.Complex(T), count * 2);
    defer d.free(scratch) catch {};
    const a = try scratch.slice(0, count);
    const b = try scratch.slice(count, count * 2);
    try t.expectError(error.AliasingNotAllowed, plan.solveIeee(d, src, dst, .{ a, a }));
    try t.expectError(error.AliasingNotAllowed, plan.solveIeee(d, src, src, .{ a, b }));
    try plan.solveIeee(d, src, dst, .{ a, b });
    try d.read(dst, actual);
    const tol: f64 = if (T == f32) 2e-4 else 8e-12;
    var sum: f64 = 0;
    for (actual, exact) |v, e| {
        try near(T, v, @as(f64, e) - mean, tol);
        sum += v;
    }
    try near(f64, sum / @as(f64, @floatFromInt(count)), 0, tol);
    @memset(rhs, 3);
    try d.write(src, rhs);
    try plan.solveIeee(d, src, dst, .{ a, b });
    try d.read(dst, actual);
    for (actual) |v| try t.expectEqual(0, v);
}

fn resetAndNesting(d: *Device, options: gpu.Options) !void {
    const old = try d.alloc(f32, 4);
    const old_plan = try gpu.fft.Plan(f32).init(d, 8);
    var inner: Device = .{};
    var table: [2]gpu.Slot = undefined;
    var opts = options;
    opts.slots = &table;
    try inner.open(opts);
    errdefer inner.close() catch {};
    try t.expectError(error.WrongDevice, inner.free(old));
    try t.expectError(error.WrongDevice, old_plan.length(&inner));
    try t.expectError(error.InvalidContext, d.close());
    try t.expectEqual(2, (try d.info()).live_allocations);
    try inner.close();
    try d.close();
    d.* = .{};
    try d.open(options);
    const fresh = try d.alloc(f32, 4);
    const plan = try gpu.fft.Plan(f32).init(d, 8);
    try t.expectError(error.StaleBuffer, d.free(old));
    try t.expectError(error.StaleBuffer, old_plan.deinit(d));
    try t.expectEqual(8, try plan.length(d));
    try d.free(fresh);
    try plan.deinit(d);
    try d.close();
    try d.open(options);
    const again = try d.alloc(f32, 4);
    try t.expectError(error.StaleBuffer, d.free(fresh));
    try d.free(again);
}

fn setMxcsr(value: u32) void {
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
}

fn tinyScalars(comptime T: type, d: *Device) !void {
    const U = if (T == f32) u32 else u64;
    // Force the minimum subnormal across a runtime/host boundary.
    const one = try upload(T, d, &.{1});
    defer d.free(one) catch {};
    const y = try upload(T, d, &.{@bitCast(@as(U, 1))});
    defer d.free(y) catch {};
    const empty = try one.slice(0, 0);
    const plan = try gpu.sparse.Plan(T).init(d, .{ .columns = 1, .row_offsets = &.{ 0, 1 }, .column_indices = &.{0}, .values = &.{1} });
    defer plan.deinit(d) catch {};
    const g = gpu.blas.Gemm{ .m = 1, .n = 1, .k = 1, .lda = 1, .ldb = 1, .ldc = 1 };
    var host: [1]T = undefined;
    try d.read(y, &host);
    const alpha = host[0];
    var saved: u32 = 0;
    const x86 = @import("builtin").target.cpu.arch == .x86_64;
    if (x86) {
        asm volatile ("stmxcsr %[value]"
            : [value] "=m" (saved),
            :
            : .{ .memory = true });
        setMxcsr(saved | 0x8040);
    }
    defer if (x86) setMxcsr(saved);
    try t.expectError(error.BufferTooSmall, gpu.blas.gemm(T, d, g, alpha, empty, empty, 0, y));
    try t.expectError(error.BufferTooSmall, plan.multiply(d, .{}, alpha, empty, 0, y));
    try gpu.blas.gemm(T, d, g, alpha, one, one, 0, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
    try plan.multiply(d, .{}, alpha, one, 0, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
    try gpu.blas.axpby(T, d, alpha, one, 1, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 2), @as(U, @bitCast(host[0])));
    const scratch = try d.alloc(T, 3);
    defer d.free(scratch) catch {};
    try gpu.patterns.chebyshev(T, d, plan, &.{ 0, 1 }, .{ .scale = alpha }, one, y, .{ try scratch.slice(0, 1), try scratch.slice(1, 2), try scratch.slice(2, 3) });
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
}

fn splitRhs(d: *Device) !void {
    const n = 65_536;
    const a = try gpu.sparse.Plan(f32).init(d, .{ .columns = 1, .row_offsets = &.{ 0, 1 }, .column_indices = &.{0}, .values = &.{2} });
    defer a.deinit(d) catch {};
    const alloc = std.heap.page_allocator;
    const data = try alloc.alloc(f32, n * 2);
    defer alloc.free(data);
    for (0..n) |i| {
        data[i * 2] = @floatFromInt(i + 1);
        data[i * 2 + 1] = -99;
    }
    const x = try upload(f32, d, data);
    defer d.free(x) catch {};
    const y = try upload(f32, d, data);
    defer d.free(y) catch {};
    try a.multiply(d, .{ .rhs = n, .ldx = 2, .ldy = 2, .reduction = .column_order }, 1, x, 1, y);
    try d.read(y, data);
    for (0..n) |i| {
        try t.expectEqual(@as(f32, @floatFromInt(3 * (i + 1))), data[i * 2]);
        try t.expectEqual(-99, data[i * 2 + 1]);
    }
}

fn extremeDiagonal(comptime T: type, d: *Device, n: u32) !void {
    var a: [32 * 32]T = @splat(0);
    const hi = std.math.floatMax(T);
    const lo = std.math.floatMin(T);
    for (0..n) |i| a[i * n + i] = if (i == 0) hi else if (i + 1 == n) -hi else lo;
    const left = try upload(T, d, a[0 .. n * n]);
    defer d.free(left) catch {};
    const v = try d.alloc(T, n * n);
    defer d.free(v) catch {};
    const w = try d.alloc(T, n);
    defer d.free(w) catch {};
    const info = try d.alloc(u32, 1);
    defer d.free(info) catch {};
    try gpu.eigensolver.syev(T, d, .{ .matrix = .{ .n = n } }, left, w, v, info);
    var stat: [1]u32 = undefined;
    try d.read(info, &stat);
    try t.expectEqual(0, stat[0]);
    try d.read(w, a[0..n]);
    try t.expectEqual(-hi, a[0]);
    try t.expectEqual(hi, a[n - 1]);
    for (a[1 .. n - 1]) |value| try t.expectEqual(lo, value);
    try d.read(v, a[0 .. n * n]);
    for (0..n) |j| for (0..n) |i| {
        const row = if (j == 0) n - 1 else if (j == n - 1) 0 else j;
        try t.expectEqual(@as(T, if (i == row) 1 else 0), a[j * n + i]);
    };
}

pub fn main() !void {
    var d: Device = .{};
    var slots: [20]gpu.Slot = undefined;
    const options = gpu.Options{ .slots = &slots, .ordinal = 0, .byte_limit = 128 * 1024 * 1024, .ptx = image };
    try d.open(options);
    errdefer d.close() catch {};
    const info = try d.info();
    print("Device {d}, SM{d}, driver {d}\n", .{ info.ordinal, info.compute_capability, info.driver_version });
    try ownership(&d);
    try resetAndNesting(&d, options);
    try splitRhs(&d);
    inline for (.{ f32, f64 }) |T| {
        try tinyScalars(T, &d);
        try extremeDiagonal(T, &d, 4);
        try extremeDiagonal(T, &d, 32);
        try patternTest(T, &d);
        print("{s} patterns passed\n", .{@typeName(T)});
        try denseTest(T, &d, 35, 19, 23, .ordered_fma);
        try denseTest(T, &d, 128, 64, 32, .ordered_fma);
        if (T == f64) {
            try denseTest(T, &d, 37, 41, 17, .fp64_mma);
            try denseTest(T, &d, 64, 64, 32, .fp64_mma);
            try denseTest(T, &d, 288, 256, 16, .fp64_mma);
            try denseTest(T, &d, 2048, 1024, 16, .fp64_mma);
        }
        try sparseTest(T, &d);
        print("{s} GEMM, sparse and CSR as a pattern passed\n", .{@typeName(T)});
        for ([_]u32{ 1, 4, 8, 9, 16, 17, 24, 32 }) |n| try lapackTest(T, &d, n);
        print("{s} POTRF and SYEV passed\n", .{@typeName(T)});
        for (gpu.fft.lengths) |n| {
            try fftTest(T, &d, n, 3);
            if (n >= 64) try fftTest(T, &d, n, 129);
        }
        print("{s} FFT passed\n", .{@typeName(T)});
        for ([_][3]u32{ .{ 1, 1, 1 }, .{ 8, 1, 1 }, .{ 1, 4, 16 }, .{ 2, 8, 4 }, .{ 16, 16, 8 }, .{ 64, 4, 32 } }) |shape|
            try poissonTest(T, &d, shape);
        print("{s} periodic Poisson passed\n", .{@typeName(T)});
        try t.expectEqual(0, (try d.info()).live_allocations);
    }
    try d.synchronize();
    try d.close();
    try t.expectError(error.Closed, d.synchronize());
    print("GPU consumer passed\n", .{});
}
