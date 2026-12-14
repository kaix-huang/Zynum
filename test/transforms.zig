// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const z = @import("zynum");
const fft = z.fft;
const Poisson = z.poisson.FourierPlanF64;
const Complex = z.ComplexF64;
const testing = std.testing;
const Context = z.execution.Context;
const marker = Complex{ .re = 19, .im = -73 };

fn close(context: *Context) void {
    _ = context.requestClose();
    var report = z.execution.CallReport{};
    if (context.tryProgressClose(&report) != .closed) @panic("live transform operation");
}

fn checkDirect(comptime C: type) !void {
    const R = @TypeOf(@as(C, undefined).re);
    const P = fft.NativePlan(C);
    const cap = 256;
    const extra = C{ .re = -9, .im = 31 };
    var table: [cap]C = @splat(extra);
    var input: [cap + 1]C = @splat(extra);
    var result: [cap + 1]C = @splat(extra);
    var cmp: [cap + 1]C = @splat(extra);
    var work: [cap + 1]C = @splat(extra);
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 25, 26, 27, 28, 30, 32, 42, 45, 49, 60, 64, 75, 77, 80, 91, 96, 121, 125, 128, 135, 143, 144, 169, 225, 256 }) |n| {
        try testing.expectEqual(n - 1, try P.tableLength(n));
        const p = try P.init(n, &table);
        try testing.expectEqual(extra, table[n - 1]);
        try testing.expectEqual(n, try p.workspaceLength());
        const saved = table;
        const dn: f64 = @floatFromInt(n);
        for (input[0..n], 0..) |*val, i| {
            val.* = .{
                .re = (@as(R, @floatFromInt((i * 31 + 3) % 23)) - 11) / 13,
                .im = (@as(R, @floatFromInt((i * 13 + 11) % 19)) - 9) / 7,
            };
        }
        const error_limit: f64 = if (R == f32) 2e-6 * dn else 4e-14 * dn;
        for ([_]fft.Direction{ .forward, .backward }) |dir| {
            try p.executeIeee(dir, &input, &result);
            try p.execute(dir, &input, &cmp, &work);
            try testing.expectEqualSlices(C, result[0..n], cmp[0..n]);
            for (result[0..n], 0..) |v, k| {
                var re: f64 = 0;
                var im: f64 = 0;
                for (input[0..n], 0..) |x, j| {
                    const sign: f64 = if (dir == .forward) -1 else 1;
                    const t = sign * 2.0 * std.math.pi * @as(f64, @floatFromInt((j * k) % n)) / dn;
                    re += x.re * @cos(t) - x.im * @sin(t);
                    im += x.re * @sin(t) + x.im * @cos(t);
                }
                try testing.expectApproxEqAbs(re, @as(f64, v.re), error_limit);
                try testing.expectApproxEqAbs(im, @as(f64, v.im), error_limit);
            }
            try p.execute(if (dir == .forward) .backward else .forward, &cmp, &cmp, &work);
            for (cmp[0..n], input[0..n]) |v, x| {
                try testing.expectApproxEqAbs(dn * x.re, @as(f64, v.re), error_limit);
                try testing.expectApproxEqAbs(dn * x.im, @as(f64, v.im), error_limit);
            }
            for ([_]C{ result[n], cmp[n], work[n], input[n] }) |tail| try testing.expectEqual(extra, tail);
        }
        try testing.expectEqualSlices(C, &saved, &table);
    }
}

test "native complex FFT agrees with an independent DFT in both directions" {
    try checkDirect(z.ComplexF32);
    try checkDirect(z.ComplexF64);
}

test "native complex FFT checks size, overlap and publication in both execution modes" {
    const P = fft.NativePlan(Complex);
    var t: [6]Complex = @splat(marker);
    const sentinel: [6]Complex = @splat(marker);
    var x = sentinel;
    var y = sentinel;
    var w = sentinel;
    try testing.expectError(error.InvalidLength, P.tableLength(0));
    try testing.expectError(error.SizeOverflow, P.tableLength(std.math.maxInt(usize)));
    try testing.expectError(error.UnsupportedFactor, P.tableLength(34));
    try testing.expectError(error.BufferTooSmall, P.init(5, t[0..3]));
    try testing.expectEqualSlices(Complex, &sentinel, &t);
    const p = try P.init(5, &t);
    try testing.expectError(error.BufferTooSmall, p.executeIeee(.forward, x[0..4], &y));
    try testing.expectError(error.BufferTooSmall, p.execute(.forward, &x, y[0..4], &w));
    try testing.expectError(error.BufferTooSmall, p.execute(.forward, &x, &y, w[0..4]));
    try testing.expectError(error.AliasingNotAllowed, p.executeIeee(.forward, &x, &x));
    try testing.expectError(error.AliasingNotAllowed, p.execute(.forward, &x, x[1..], &w));
    try testing.expectError(error.AliasingNotAllowed, p.execute(.forward, &x, &y, &x));
    try testing.expectError(error.AliasingNotAllowed, p.execute(.forward, &x, &y, &t));
    try testing.expectError(error.AliasingNotAllowed, p.execute(.forward, &x, &t, &w));
    var twiddle: [1]Complex = undefined;
    const pair = try P.init(2, &twiddle);
    try testing.expectError(error.AliasingNotAllowed, pair.execute(.forward, &x, &y, y[2..]));
    try testing.expectError(error.AliasingNotAllowed, pair.executeIeee(.backward, &x, x[2..]));
    try testing.expectEqualSlices(Complex, &sentinel, &x);
    x[1].re = std.math.nan(f64);
    try testing.expectError(error.NonFiniteInput, p.execute(.forward, &x, &y, &w));
    try p.executeIeee(.forward, &x, &w);
    try testing.expect(std.math.isNan(w[0].re));
    for (&x) |*v| v.re = std.math.floatMax(f64);
    try testing.expectError(error.NonFiniteResult, p.execute(.forward, &x, &y, &w));
    try testing.expectEqualSlices(Complex, &sentinel, &y);
}

test "checked FFT scans both complex components including vector boundaries and tails" {
    inline for (.{ z.ComplexF32, z.ComplexF64 }) |C| {
        const R = @FieldType(C, "re");
        const P = fft.NativePlan(C);
        const canary = C{ .re = 13, .im = -21 };
        // The prefix deliberately offsets the buffer by one complex element.
        var table: [19]C = undefined;
        var storage: [21]C = @splat(.{ .re = 0, .im = -0.0 });
        var output: [20]C = @splat(canary);
        var scratch: [20]C = @splat(canary);
        const saved = output;
        for ([_]usize{ 1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 18, 20 }) |n| {
            const plan = try P.init(n, &table);
            const input = storage[1..][0..n];
            for (input) |*x| {
                const value = x.*;
                for ([_]R{ std.math.nan(R), std.math.inf(R), -std.math.inf(R) }) |bad| {
                    x.re = bad;
                    try testing.expectError(error.NonFiniteInput, plan.execute(.forward, input, &output, &scratch));
                    x.* = .{ .re = 0, .im = bad };
                    try testing.expectError(error.NonFiniteInput, plan.execute(.backward, input, &output, &scratch));
                    x.* = value;
                }
            }
            try testing.expectEqualSlices(C, &saved, &output);
            try testing.expectEqualSlices(C, &saved, &scratch);
            // Spare capacity is outside the active transform.
            if (n < 20) storage[n + 1].re = std.math.inf(R);
            input[0] = .{ .re = std.math.floatMin(R), .im = -std.math.floatTrueMin(R) };
            try plan.execute(.forward, storage[1..], &output, &scratch);
            try testing.expectEqualSlices(C, saved[n..], output[n..]);
            @memset(&storage, .{ .re = 0, .im = -0.0 });
            output = saved;
            scratch = saved;
        }
    }
}

test "widened FFTs reject work that overlaps only the destination tail" {
    const C = z.ComplexF32;
    const W = fft.WorkspaceScalar(C);
    const input: [2]C = @splat(.{ .re = std.math.floatMax(f32), .im = 0 });
    var y: [24]C align(@alignOf(W)) = @splat(.{ .re = 7, .im = 6 });
    const saved = y;
    const tail: *[8]W = @ptrCast(@alignCast(y[2..].ptr));
    const plan = try fft.ComplexPlan.init(2, .forward);
    try testing.expectError(error.AliasingNotAllowed, plan.execute(C, &input, &y, tail));
    const real = try fft.RealPlan.init(2);
    try testing.expectError(error.AliasingNotAllowed, real.forward(C, &.{ 1, 2 }, &y, tail));
    const tensor = try fft.TensorPlan.init(&.{ 1, 2 });
    const volume = try fft.VolumePlan.init(.{ 1, 1, 2 });
    inline for (.{ tensor, volume }) |p| {
        try testing.expectError(error.AliasingNotAllowed, p.execute(C, &input, &y, tail, .forward));
        try testing.expectError(error.AliasingNotAllowed, p.forwardReal(C, &.{ 1, 2 }, &y, tail));
        var out = [_]f32{ 1, 2 };
        try testing.expectError(error.AliasingNotAllowed, p.backwardReal(C, &y, &out, tail));
        try testing.expectEqualSlices(f32, &.{ 1, 2 }, &out);
    }
    try testing.expectEqualSlices(C, &saved, &y);
}

test "widened FFT handles a prime length and real rectangular volumes" {
    const C = z.ComplexF32;
    var signal: [7]C = @splat(.{ .re = 0, .im = 0 });
    signal[0] = .{ .re = 1, .im = -2 };
    const p = try fft.ComplexPlan.init(7, .forward);
    var w: [500]fft.WorkspaceScalar(C) = undefined;
    try p.execute(C, &signal, &signal, w[0..try p.workspaceLength(C)]);
    for (signal) |v| {
        try testing.expectApproxEqAbs(@as(f32, 1), v.re, 2e-5);
        try testing.expectApproxEqAbs(@as(f32, -2), v.im, 2e-5);
    }
    var a: [42]f32 = undefined;
    for (&a, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 17)) - 7;
    var b: [42]f32 = undefined;
    var s: [24]C = undefined;
    const shape = [3]usize{ 2, 3, 7 };
    inline for (.{ try fft.VolumePlan.init(shape), try fft.TensorPlan.init(&shape) }) |volume| {
        const scratch = w[0..try volume.workspaceLength(C)];
        try volume.forwardReal(C, &a, &s, scratch);
        try volume.backwardReal(C, &s, &b, scratch);
        for (a, b) |x, y| try testing.expectApproxEqAbs(42 * x, y, 1e-4);
    }
}

fn checkGrid(context: *Context, shape: [3]usize) !void {
    const dims = try Poisson.requirements(shape);
    const count = shape[0] * shape[1] * shape[2];
    try testing.expectEqual(count, dims.points);
    try testing.expectEqual(shape[0] + shape[1] + shape[2] - 3, dims.table_elements);
    try testing.expectEqual(count, dims.grid_elements);
    try testing.expectEqual(count, dims.multiplier_elements);
    const longest = @max(shape[0], shape[1], shape[2]);
    try testing.expect(dims.line_elements >= 2 * longest and dims.line_elements <= 8 * longest);
    const scale = [3]f64{ 0.25, 3, 1.5 };
    var table: [96]Complex = @splat(marker);
    var lines: [257]Complex = @splat(marker);
    var diagonal: [361]f64 = @splat(35);
    var grid: [361]f64 = @splat(35);
    var rhs: [361]f64 = @splat(35);
    var u: [361]f64 = @splat(35);
    var output: [361]f64 = @splat(35);
    const p = try Poisson.init(shape, scale, &table, &diagonal);
    const saved = diagonal;
    const roots = table;
    const space = Poisson.Workspace{ .grid = &grid, .lines = &lines };
    const tol = Poisson.Tolerance{ .absolute_l2 = 2e-12, .relative = 2e-13 };
    var mean: f64 = 0;
    for (u[0..count], 0..) |*x, i| {
        x.* = @as(f64, @floatFromInt((i * i + 37 * i) % 41)) - 13;
        mean += x.*;
    }
    mean /= @floatFromInt(count);
    for (rhs[0..count], 0..) |*b, i| {
        b.* = 3.25;
        var stride: usize = 1;
        for ([_]usize{ 2, 1, 0 }) |axis| {
            const n = shape[axis];
            const k = (i / stride) % n;
            const base = i - k * stride;
            const l = base + (k + n - 1) % n * stride;
            const r = base + (k + 1) % n * stride;
            b.* += scale[axis] * (2 * u[i] - u[l] - u[r]);
            stride *= n;
        }
    }
    const info = try p.solve(context, &rhs, &output, space, tol);
    try testing.expect(info.status == .converged);
    try testing.expectEqual(@as(f64, 3.25), info.rhs_mean);
    try testing.expect(@abs(info.solution_mean) < 1e-13);
    try testing.expect(info.residual_l2 <= info.tolerance_l2);
    for (output[0..count], u[0..count]) |x, y| try testing.expectApproxEqAbs(y - mean, x, 4e-12);
    // A constant source is projected away exactly, even for an odd grid.
    for (rhs[0..count]) |*b| b.* = 0.1;
    const constant = try p.solve(context, &rhs, &output, space, .{ .absolute_l2 = 0, .relative = 0 });
    try testing.expect(constant.status == .converged);
    try testing.expectEqual(@as(f64, 0), constant.projected_rhs_l2);
    try testing.expectEqual(@as(f64, 0), constant.residual_l2);
    for (output[0..count]) |x| try testing.expectEqual(@as(f64, 0), x);
    try testing.expectEqualSlices(f64, &saved, &diagonal);
    try testing.expectEqualSlices(Complex, &roots, &table);
    try testing.expectEqual(marker, table[dims.table_elements]);
    try testing.expectEqual(marker, lines[dims.line_elements]);
    for ([_]f64{ grid[count], diagonal[count], output[count], rhs[count] }) |x| try testing.expectEqual(@as(f64, 35), x);
}

test "Fourier Poisson recovers a discrete solution up to its mean on mixed periodic grids" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    for ([_][3]usize{ .{ 1, 1, 1 }, .{ 2, 1, 2 }, .{ 1, 3, 5 }, .{ 3, 3, 3 }, .{ 5, 9, 3 }, .{ 4, 6, 15 }, .{ 8, 5, 9 }, .{ 25, 1, 1 }, .{ 7, 3, 11 }, .{ 13, 2, 7 }, .{ 28, 3, 4 }, .{ 20, 2, 9 }, .{ 1, 1, 32 } }) |shape| try checkGrid(&ctx, shape);
    try testing.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
}

test "Fourier Poisson retains variations smaller than one ulp of the mean" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    var roots: [1]Complex = undefined;
    var lines: [4]Complex = undefined;
    var inv: [2]f64 = undefined;
    var grid: [2]f64 = undefined;
    var result: [2]f64 = undefined;
    const plan = try Poisson.init(.{ 1, 1, 2 }, .{ 1, 1, 1 }, &roots, &inv);
    const space = Poisson.Workspace{ .grid = &grid, .lines = &lines };
    const tol = Poisson.Tolerance{ .absolute_l2 = 0, .relative = 1e-12 };
    // The second pair also overflows an ordinary f64 sum.
    for ([_]f64{ 0x1p53, 0x1p1023 }) |dc| {
        const delta = dc * 0x1p-52;
        const high = [2]f64{ dc, dc + delta };
        const low = [2]f64{ 0, delta };
        const a = try plan.solve(&ctx, &high, &result, space, tol);
        try testing.expect(a.status == .converged);
        try testing.expectEqual(@as(f64, 0), a.residual_l2);
        try testing.expectApproxEqRel(delta / @sqrt(@as(f64, 2)), a.projected_rhs_l2, 1e-15);
        try testing.expectEqualSlices(f64, &.{ -delta / 8, delta / 8 }, &result);
        const saved = result;
        const b = try plan.solve(&ctx, &low, &result, space, tol);
        try testing.expect(b.status == .converged);
        try testing.expectEqualSlices(f64, &saved, &result);
    }
}

test "Fourier Poisson compares tiny residuals before rounding the norms and tolerance" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    const tiny = std.math.floatTrueMin(f64);
    const rhs = [_]f64{ tiny, -tiny };
    var table: [1]Complex = undefined;
    var inv: [2]f64 = undefined;
    var grid: [2]f64 = undefined;
    var lines: [4]Complex = undefined;
    const space = Poisson.Workspace{ .grid = &grid, .lines = &lines };
    var dest = [_]f64{ 7, 9 };
    const saved = dest;
    // The multiplier produces +/-tiny as the candidate. Substitution
    // yields a relative residual of exactly one quarter.
    const fractional = try Poisson.init(.{ 1, 1, 2 }, .{ 1, 1, 5.0 / 16.0 }, &table, &inv);
    for ([_]f64{ 0, 1e-12, 0.249 }) |relative| {
        const report = try fractional.solve(&ctx, &rhs, &dest, space, .{ .absolute_l2 = 0, .relative = relative });
        try testing.expect(report.status == .residual_rejected and report.residual_l2 > 0);
        try testing.expectEqualSlices(f64, &saved, &dest);
    }
    const unit = try Poisson.init(.{ 1, 1, 2 }, .{ 1, 1, 1 }, &table, &inv);
    for ([_]Poisson.Tolerance{ .{ .absolute_l2 = tiny, .relative = 0 }, .{ .absolute_l2 = 0, .relative = 0.75 } }) |tol| {
        const report = try unit.solve(&ctx, &rhs, &dest, space, tol);
        try testing.expect(report.status == .residual_rejected and report.residual_l2 > 0);
        try testing.expectEqualSlices(f64, &saved, &dest);
    }
    // The exact projected source is +/-tiny/2. Losing the low part of
    // the DC component would overstate the projected norm.
    const half_dc = try unit.solve(&ctx, &.{ 0, tiny }, &dest, space, .{ .absolute_l2 = 0, .relative = 0.75 });
    try testing.expect(half_dc.status == .residual_rejected);
    try testing.expectEqualSlices(f64, &saved, &dest);
    // A representable exact solution at the same scale remains valid.
    const exact = try Poisson.init(.{ 1, 1, 2 }, .{ 1, 1, 0.25 }, &table, &inv);
    const accepted = try exact.solve(&ctx, &rhs, &dest, space, .{ .absolute_l2 = 0, .relative = 0 });
    try testing.expect(accepted.status == .converged and accepted.residual_l2 == 0);
    try testing.expectEqualSlices(f64, &rhs, &dest);
}

test "Fourier Poisson accepts equality at relative one for a constant candidate" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    const shape = [3]usize{ 1, 1, 7 };
    const s = comptime try Poisson.requirements(shape);
    var table: [s.table_elements]Complex = undefined;
    var inv: [s.multiplier_elements]f64 = undefined;
    var grid: [s.grid_elements]f64 = undefined;
    var lines: [s.line_elements]Complex = undefined;
    const plan = try Poisson.init(shape, .{ 1, 1, 0x1p100 }, &table, &inv);
    const tiny = std.math.floatTrueMin(f64);
    const rhs = [_]f64{ 7 * tiny, 8 * tiny, 9 * tiny, 4 * tiny, 12 * tiny, 7 * tiny, 8 * tiny };
    const scratch = Poisson.Workspace{ .grid = &grid, .lines = &lines };
    const saved: [7]f64 = @splat(77);
    var dest = saved;
    const rejected = try plan.solve(&ctx, &rhs, &dest, scratch, .{ .absolute_l2 = 0, .relative = 1 - 0x1p-53 });
    try testing.expectEqual(.residual_rejected, rejected.status);
    try testing.expectEqualSlices(f64, &saved, &dest);
    const accepted = try plan.solve(&ctx, &rhs, &dest, scratch, .{ .absolute_l2 = 0, .relative = 1 });
    try testing.expectEqual(.converged, accepted.status);
    try testing.expectEqual(accepted.residual_l2, accepted.projected_rhs_l2);
    for (dest) |value| try testing.expect(value == 0);
}

test "Fourier Poisson protects its own spacing descriptor from write aliases" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    const s = comptime try Poisson.requirements(.{ 1, 1, 2 });
    var roots: [s.table_elements]Complex = undefined;
    var inv: [s.multiplier_elements]f64 = undefined;
    var lines: [s.line_elements]Complex = undefined;
    var plan = try Poisson.init(.{ 1, 1, 2 }, .{ 1, 1, 1 }, &roots, &inv);
    var result = [_]f64{ 7, 7 };
    const tol = Poisson.Tolerance{ .absolute_l2 = 0, .relative = 1e-12 };
    try testing.expectError(error.AliasingNotAllowed, plan.solve(&ctx, &.{ 3, 1 }, &result, .{ .grid = plan.inv_h2[0..2], .lines = &lines }, tol));
    try testing.expectEqualSlices(f64, &.{ 1, 1, 1 }, &plan.inv_h2);
    try testing.expectEqualSlices(f64, &.{ 7, 7 }, &result);
    try testing.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
}

test "Fourier Poisson validates resource boundaries and rejects unconverged solutions" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    const shape = [3]usize{ 1, 3, 5 };
    const weights = [3]f64{ 1, 1, 1 };
    var roots: [6]Complex = undefined;
    var lines: [10]Complex = undefined;
    var inv: [15]f64 = undefined;
    var grid: [15]f64 = undefined;
    var rhs: [15]f64 = @splat(1);
    const saved: [15]f64 = @splat(71);
    var output = saved;
    rhs[3] = 7;
    const scratch = Poisson.Workspace{ .grid = &grid, .lines = &lines };
    const tol = Poisson.Tolerance{ .absolute_l2 = 1e-10, .relative = 1e-11 };
    try testing.expectError(error.InvalidLength, Poisson.requirements(.{ 1, 0, 1 }));
    try testing.expectError(error.UnsupportedFactor, Poisson.requirements(.{ 17, 2, 1 }));
    const huge = @as(usize, 1) << (@bitSizeOf(usize) / 2);
    try testing.expectError(error.SizeOverflow, Poisson.requirements(.{ huge, 2, huge }));
    try testing.expectError(error.InvalidCoefficient, Poisson.init(shape, .{ 1, 1, -1 }, &roots, &inv));
    try testing.expectError(error.InvalidCoefficient, Poisson.init(shape, .{ 1, std.math.inf(f64), 1 }, &roots, &inv));
    try testing.expectError(error.BufferTooSmall, Poisson.init(shape, weights, roots[0..5], &inv));
    try testing.expectError(error.BufferTooSmall, Poisson.init(shape, weights, &roots, inv[0..14]));
    const plan = try Poisson.init(shape, weights, &roots, &inv);
    try testing.expectError(error.BufferTooSmall, plan.solve(&ctx, &rhs, &output, .{ .grid = &grid, .lines = lines[0..9] }, tol));
    try testing.expectError(error.BufferTooSmall, plan.solve(&ctx, &rhs, &output, .{ .grid = grid[0..14], .lines = &lines }, tol));
    try testing.expectError(error.AliasingNotAllowed, plan.solve(&ctx, &rhs, &rhs, scratch, tol));
    try testing.expectError(error.AliasingNotAllowed, plan.solve(&ctx, &rhs, &inv, scratch, tol));
    try testing.expectError(error.InvalidTolerance, plan.solve(&ctx, &rhs, &output, scratch, .{ .absolute_l2 = -1, .relative = 0 }));
    rhs[2] = std.math.nan(f64);
    try testing.expectError(error.NonFiniteInput, plan.solve(&ctx, &rhs, &output, scratch, tol));
    rhs[2] = 1;
    const result = try plan.solve(&ctx, &rhs, &output, scratch, .{ .absolute_l2 = 0, .relative = 0 });
    try testing.expect(result.status == .residual_rejected and result.residual_l2 > 0);
    try testing.expectEqualSlices(f64, &saved, &output);
    _ = ctx.requestClose();
    try testing.expectError(error.Closing, plan.solve(&ctx, &rhs, &output, scratch, tol));
    try testing.expectEqualSlices(f64, &saved, &output);
}

fn referenceBin(comptime C: type, shape: []const usize, data: []const C, bin: usize) Complex {
    var result = Complex{ .re = 0, .im = 0 };
    for (data, 0..) |x, i| {
        var k = bin;
        var j = i;
        var angle: f64 = 0;
        var axis = shape.len;
        while (axis > 0) {
            axis -= 1;
            const n = shape[axis];
            angle += @as(f64, @floatFromInt((k % n) * (j % n))) / @as(f64, @floatFromInt(n));
            j /= n;
            k /= n;
        }
        const t = (-2 * std.math.pi) * angle;
        result.re += x.re * @cos(t) - x.im * @sin(t);
        result.im += x.re * @sin(t) + x.im * @cos(t);
    }
    return result;
}

fn checkTensor(comptime C: type, shape: []const usize) !void {
    const R = @FieldType(C, "re");
    const P = fft.NativeTensorPlan(C);
    const s = try P.requirements(shape);
    const width = shape[shape.len - 1];
    const half = width / 2 + 1;
    const tail = C{ .re = 37, .im = -11 };
    var table: [64]C = @splat(tail);
    var a: [241]C = @splat(tail);
    var b: [241]C = @splat(tail);
    var checked: [241]C = @splat(tail);
    var work: [369]C = @splat(tail);
    var lines: [129]C = @splat(tail);
    var real: [241]R = @splat(37);
    var inverse: [241]R = @splat(37);
    var spectrum: [241]C = @splat(tail);
    const plan = try P.init(shape, &table);
    const saved = table;
    for (a[0..s.points], 0..) |*v, i| {
        real[i] = @as(R, @floatFromInt((i * 5 + 2) % 7)) - 3;
        v.* = .{ .re = real[i], .im = @as(R, @floatFromInt(i * 11 % 13)) - 6 };
    }
    const volume: f64 = @floatFromInt(s.points);
    const epsilon = volume * @as(f64, if (R == f32) 4e-6 else 1e-13);
    try plan.executeIeee(.forward, &a, &b, &lines);
    try plan.execute(.forward, &a, &checked, &work);
    try testing.expectEqualSlices(C, &b, &checked);
    for (b[0..s.points], 0..) |v, k| {
        const exact = referenceBin(C, shape, a[0..s.points], k);
        try testing.expectApproxEqAbs(exact.re, @as(f64, v.re), epsilon);
        try testing.expectApproxEqAbs(exact.im, @as(f64, v.im), epsilon);
    }
    try plan.execute(.backward, &b, &b, &work);
    for (b[0..s.points], a[0..s.points]) |v, x| {
        try testing.expectApproxEqAbs(volume * x.re, @as(f64, v.re), epsilon);
        try testing.expectApproxEqAbs(volume * x.im, @as(f64, v.im), epsilon);
    }
    for (a[0..s.points]) |*v| v.im = 0;
    try plan.forwardReal(&real, &spectrum, &work);
    try testing.expectEqual(s.points / width * half, s.spectrum_elements);
    for (spectrum[0..s.spectrum_elements], 0..) |v, k| {
        const exact = referenceBin(C, shape, a[0..s.points], k / half * width + k % half);
        try testing.expectApproxEqAbs(exact.re, @as(f64, v.re), epsilon);
        try testing.expectApproxEqAbs(exact.im, @as(f64, v.im), epsilon);
    }
    try plan.backwardReal(&spectrum, &inverse, &work);
    for (inverse[0..s.points], real[0..s.points]) |v, x| try testing.expectApproxEqAbs(volume * x, @as(f64, v), epsilon);
    try testing.expectEqualSlices(C, &saved, &table);
    try testing.expectEqual(@as(R, 37), inverse[s.points]);
    try testing.expectEqual(@as(R, 37), real[s.points]);
    for ([_]C{ table[s.table_elements], lines[s.ieee_workspace_elements], work[s.workspace_elements], a[s.points], b[s.points], checked[s.points], spectrum[s.spectrum_elements] }) |value| try testing.expectEqual(tail, value);
}

test "native tensor FFT matches the full DFT and reduced real spectrum from one to four dimensions" {
    const shapes = [_][]const usize{ &.{1}, &.{2}, &.{15}, &.{32}, &.{ 4, 1 }, &.{ 9, 2 }, &.{ 3, 5 }, &.{ 4, 5, 6 }, &.{ 7, 4, 7 }, &.{ 11, 13 }, &.{ 13, 7 }, &.{ 49, 4 }, &.{ 3, 3, 5 }, &.{ 2, 3, 4, 10 } };
    inline for (.{ z.ComplexF32, z.ComplexF64 }) |C| {
        for (shapes) |shape| try checkTensor(C, shape);
    }
}

test "packing real rows preserves the smallest subnormal and the largest finite impulse" {
    inline for (.{ z.ComplexF32, z.ComplexF64 }) |C| {
        const R = @FieldType(C, "re");
        const P = fft.NativeTensorPlan(C);
        var table: [4]C = undefined;
        var spectrum: [6]C = undefined;
        var work: [16]C = undefined;
        var inverse: [8]R = undefined;
        for (1..3) |rows| {
            const shape = [_]usize{ rows, 4 };
            const plan = try P.init(&shape, &table);
            for (0..rows) |row| {
                const tiny = std.math.floatTrueMin(R);
                for ([_]R{ tiny, -tiny, std.math.floatMax(R) }) |amplitude| {
                    var impulse: [8]R = @splat(0);
                    impulse[4 * row] = amplitude;
                    try plan.forwardReal(&impulse, &spectrum, &work);
                    for (spectrum[0 .. 3 * rows], 0..) |v, k| {
                        try testing.expectEqual(if (row == 1 and k >= 3) -amplitude else amplitude, v.re);
                        try testing.expectEqual(@as(R, 0), v.im);
                    }
                    if (@abs(amplitude) == tiny) {
                        try plan.backwardReal(&spectrum, &inverse, &work);
                        for (inverse[0 .. 4 * rows], 0..) |v, i| {
                            try testing.expectEqual(impulse[i] * @as(R, @floatFromInt(rows * 4)), v);
                        }
                    }
                }
            }
        }
    }
}

test "inverse real FFT rejects overflow in a discarded endpoint" {
    const P = fft.NativeTensorPlan(Complex);
    var table: [4]Complex = undefined;
    const p = try P.init(&.{ 2, 4 }, &table);
    var input: [6]Complex = @splat(.{ .re = 0, .im = 0 });
    const saved: [8]f64 = @splat(3.5);
    var output = saved;
    var work: [16]Complex = undefined;
    for ([_]usize{ 0, 2 }) |k| {
        input[k].im = std.math.floatMax(f64);
        input[k + 3].im = input[k].im;
        try testing.expectError(error.NonFiniteResult, p.backwardReal(&input, &output, &work));
        try testing.expectEqualSlices(f64, &saved, &output);
        input[k].im = 0;
        input[k + 3].im = 0;
    }
}

test "native tensors protect output on invalid geometry, insufficient storage and failed arithmetic" {
    const P = fft.NativeTensorPlan(Complex);
    const shape = [_]usize{ 3, 4 };
    const s = try P.requirements(&shape);
    try testing.expectError(error.InvalidLength, P.requirements(&.{}));
    try testing.expectError(error.InvalidLength, P.requirements(&.{ 1, 0 }));
    try testing.expectError(error.UnsupportedFactor, P.requirements(&.{ 17, 3 }));
    const huge = @as(usize, 1) << (@bitSizeOf(usize) / 2);
    try testing.expectError(error.SizeOverflow, P.requirements(&.{ huge, huge }));
    var table: [12]Complex = @splat(marker);
    try testing.expectError(error.BufferTooSmall, P.init(&shape, table[0..4]));
    const p = try P.init(&shape, &table);
    const saved: [12]Complex = @splat(marker);
    var a = saved;
    var b = saved;
    var w: [20]Complex = undefined;
    var x: [12]f64 = @splat(1);
    try testing.expectError(error.BufferTooSmall, p.executeIeee(.forward, &a, &b, w[0 .. s.ieee_workspace_elements - 1]));
    try testing.expectError(error.AliasingNotAllowed, p.executeIeee(.forward, &a, &a, &w));
    try testing.expectError(error.AliasingNotAllowed, p.execute(.forward, &a, &table, &w));
    try testing.expectError(error.AliasingNotAllowed, p.execute(.forward, &a, w[8..], &w));
    try testing.expectError(error.BufferTooSmall, p.forwardReal(&x, &b, w[0 .. s.workspace_elements - 1]));
    try testing.expectError(error.BufferTooSmall, p.backwardReal(a[0 .. s.spectrum_elements - 1], &x, &w));
    x[3] = std.math.inf(f64);
    try testing.expectError(error.NonFiniteInput, p.forwardReal(&x, &b, &w));
    for (&a) |*v| v.re = std.math.floatMax(f64);
    try testing.expectError(error.NonFiniteResult, p.execute(.forward, &a, &b, &w));
    try testing.expectEqualSlices(Complex, &saved, &b);
    const before = x;
    try testing.expectError(error.NonFiniteResult, p.backwardReal(&a, &x, &w));
    try testing.expectEqualSlices(f64, &before, &x);
}

test "Fourier Poisson retains anisotropic defects below binary128 relative resolution" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    const shape = [3]usize{ 1, 2, 2 };
    const s = comptime try Poisson.requirements(shape);
    var roots: [s.table_elements]Complex = undefined;
    var inv: [s.multiplier_elements]f64 = undefined;
    var grid: [s.grid_elements]f64 = undefined;
    var lines: [s.line_elements]Complex = undefined;
    const scratch = Poisson.Workspace{ .grid = &grid, .lines = &lines };
    const input = [_]f64{ 1, -1, -1, 1 };
    const original = [_]f64{ 7, 8, 9, 10 };
    var result = original;
    // The rounded candidate is ±1/4. The weaker axis contributes an
    // extra ±weight to its stencil even when 1 + weight rounds to 1.
    for ([_]f64{ 0x1p-113, 0x1p-900, 0x1p-1024 }) |weight| {
        const plan = try Poisson.init(shape, .{ 1, weight, 1 }, &roots, &inv);
        const report = try plan.solve(&ctx, &input, &result, scratch, .{ .absolute_l2 = 0, .relative = 0 });
        try testing.expectEqual(.residual_rejected, report.status);
        try testing.expectApproxEqRel(2 * weight, report.residual_l2, 0x1p-50);
        try testing.expectEqualSlices(f64, &original, &result);
    }
}

test "Fourier Poisson preserves finite near-limit Hartley components and rejects infinite projections" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const shape = [3]usize{ 1, 1, 4 };
    const sizes = comptime try Poisson.requirements(shape);
    var roots: [sizes.table_elements]Complex = undefined;
    var inverse: [sizes.multiplier_elements]f64 = undefined;
    var grid: [sizes.grid_elements]f64 = undefined;
    var lines: [sizes.line_elements]Complex = undefined;
    const plan = try Poisson.init(shape, .{ 1, 1, 1 }, &roots, &inverse);
    const work: Poisson.Workspace = .{ .grid = &grid, .lines = &lines };
    const tol: Poisson.Tolerance = .{ .absolute_l2 = 0, .relative = 1e-10 };
    // The first conjugate bins exceed half the binary64 range individually.
    // Their raw sum would overflow even though the Hartley result is finite.
    const amplitude: f64 = 0x1.8p1022;
    var output: [4]f64 = @splat(17);
    const result = try plan.solve(&context, &.{ amplitude, 0, -amplitude, 0 }, &output, work, tol);
    try testing.expectEqual(.converged, result.status);
    // The initialized sine-based multiplier need not round to exactly 1/8.
    const expected = (2 * amplitude * plan.inverse[1]) * 2;
    try testing.expectEqualSlices(f64, &.{ expected, 0, -expected, 0 }, &output);
    try testing.expect(result.residual_l2 <= amplitude * 0x1p-49);

    const seen = output;
    const largest = std.math.floatMax(f64);
    try testing.expectError(error.NonFiniteResult, plan.solve(
        &context,
        &.{ largest, -largest, largest, largest },
        &output,
        work,
        tol,
    ));
    try testing.expectEqualSlices(f64, &seen, &output);
    try testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);
}
