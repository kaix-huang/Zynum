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

fn checkGrid(context: *Context, shape: [3]usize, comptime capacity: usize) !void {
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
    var diagonal: [capacity + 1]f64 = @splat(35);
    var grid: [capacity + 1]f64 = @splat(35);
    var rhs: [capacity + 1]f64 = @splat(35);
    var u: [capacity + 1]f64 = @splat(35);
    var output: [capacity + 1]f64 = @splat(35);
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
    for ([_][3]usize{ .{ 1, 1, 1 }, .{ 2, 1, 2 }, .{ 1, 3, 5 }, .{ 3, 3, 3 }, .{ 5, 9, 3 }, .{ 4, 6, 15 }, .{ 8, 5, 9 }, .{ 25, 1, 1 }, .{ 7, 3, 11 }, .{ 13, 2, 7 }, .{ 28, 3, 4 }, .{ 20, 2, 9 }, .{ 1, 1, 32 } }) |shape| try checkGrid(&ctx, shape, 360);
    try testing.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
}

test "Fourier Poisson tiles strided axes without borrowing beyond the plan" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);
    // The outer stride covers exact tiles, then a partial tile and an odd tail.
    try checkGrid(&ctx, .{ 16, 16, 16 }, 4096);
    try checkGrid(&ctx, .{ 32, 21, 13 }, 8736);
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
    // The middle two weights straddle the exact-accumulation bound.
    for ([_]f64{ 0x1p-104, 0x1p-105, 0x1p-106, 0x1p-107, 0x1p-113, 0x1p-900, 0x1p-1024 }) |weight| {
        for ([_][3]f64{ .{ 1, weight, 1 }, .{ 1, 1, weight } }) |weights| {
            const plan = try Poisson.init(shape, weights, &roots, &inv);
            result = original;
            const report = try plan.solve(&ctx, &input, &result, scratch, .{ .absolute_l2 = weight, .relative = 0 });
            try testing.expectEqual(.residual_rejected, report.status);
            try testing.expectApproxEqRel(2 * weight, report.residual_l2, 0x1p-50);
            try testing.expectEqualSlices(f64, &original, &result);

            const accepted = try plan.solve(&ctx, &input, &result, scratch, .{ .absolute_l2 = 4 * weight, .relative = 0 });
            try testing.expectEqual(.converged, accepted.status);
            try testing.expectEqual(report.residual_l2, accepted.residual_l2);
            try testing.expectEqualSlices(f64, &.{ 0.25, -0.25, -0.25, 0.25 }, &result);
        }
    }
    try testing.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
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

test "Fourier Poisson leaves caller storage untouched when the thread flushes subnormals" {
    const builtin = @import("builtin");
    const Controls = switch (builtin.target.cpu.arch) {
        .x86_64 => struct {
            const flush: u32 = 0x8000;

            fn read() u32 {
                var value: u32 = undefined;
                asm volatile ("stmxcsr %[value]"
                    : [value] "=m" (value),
                    :
                    : .{ .memory = true });
                return value;
            }

            fn write(value: u32) void {
                if (builtin.zig_backend == .stage2_x86_64) {
                    asm volatile ("ldmxcsr %[value]"
                        :
                        : [value] "m" (value),
                        : .{ .memory = true });
                } else {
                    asm volatile ("ldmxcsr (%[value])"
                        :
                        : [value] "r" (&value),
                        : .{ .memory = true });
                }
            }
        },
        .aarch64, .aarch64_be => struct {
            const flush: u64 = 1 << 24;

            fn read() u64 {
                return asm volatile ("mrs %[value], fpcr"
                    : [value] "=r" (-> u64),
                    :
                    : .{ .memory = true });
            }

            fn write(value: u64) void {
                asm volatile ("msr fpcr, %[value]"
                    :
                    : [value] "r" (value),
                    : .{ .memory = true });
            }
        },
        else => return error.SkipZigTest,
    };
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const shape = [3]usize{ 1, 1, 2 };
    const weights = [3]f64{ 1, 1, 0.25 };
    var roots: [1]Complex = undefined;
    var inverse: [2]f64 = undefined;
    const plan = try Poisson.init(shape, weights, &roots, &inverse);
    var unused_roots = [_]Complex{marker};
    var unused_inverse = [_]f64{ 3, 4 };
    var grid = [_]f64{ 5, 6 };
    var lines: [4]Complex = @splat(marker);
    var output = [_]f64{ 7, 8 };
    const rhs = [2]f64{ std.math.floatTrueMin(f64), -std.math.floatTrueMin(f64) };
    const controls = Controls.read();
    const init_result, const solve_result, const controls_unchanged = calls: {
        defer Controls.write(controls);
        Controls.write(controls | Controls.flush);
        const init = Poisson.init(shape, weights, &unused_roots, &unused_inverse);
        const solve = plan.solve(&context, &rhs, &output, .{ .grid = &grid, .lines = &lines }, .{ .absolute_l2 = 0, .relative = 0 });
        break :calls .{ init, solve, Controls.read() == controls | Controls.flush };
    };
    try testing.expectError(error.UnsupportedFloatingPointMode, init_result);
    try testing.expectError(error.UnsupportedFloatingPointMode, solve_result);
    try testing.expect(controls_unchanged);
    try testing.expectEqualSlices(Complex, &.{marker}, &unused_roots);
    try testing.expectEqualSlices(f64, &.{ 3, 4 }, &unused_inverse);
    try testing.expectEqualSlices(f64, &.{ 5, 6 }, &grid);
    try testing.expectEqualSlices(Complex, &.{ marker, marker, marker, marker }, &lines);
    try testing.expectEqualSlices(f64, &.{ 7, 8 }, &output);
    try testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "failed projection retains its ordered scratch writes and preserves the destination" {
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const shape = [3]usize{ 1, 1, 8 };
    const sizes = comptime try Poisson.requirements(shape);
    var roots: [sizes.table_elements]Complex = undefined;
    var inverse: [sizes.multiplier_elements]f64 = undefined;
    var grid: [sizes.grid_elements + 1]f64 = @splat(19);
    var lines: [sizes.line_elements + 1]Complex = @splat(marker);
    var dst: [sizes.points + 1]f64 = @splat(17);
    const plan = try Poisson.init(shape, .{ 1, 1, 1 }, &roots, &inverse);
    const space: Poisson.Workspace = .{ .grid = &grid, .lines = &lines };
    const tol: Poisson.Tolerance = .{ .absolute_l2 = 0, .relative = 1e-10 };
    const largest = std.math.floatMax(f64);
    const original = dst;
    for ([_]usize{ 1, 3 }) |i| {
        @memset(&grid, 19);
        var input: [8]f64 = @splat(largest);
        input[i] = -largest;
        try testing.expectError(error.NonFiniteResult, plan.solve(&context, &input, &dst, space, tol));
        try testing.expectEqualSlices(f64, &original, &dst);
        for (grid[0..i]) |x| {
            try testing.expect(std.math.isFinite(x) and x > 1);
        }
        try testing.expectEqual(-std.math.inf(f64), grid[i]);
        for (grid[i + 1 ..]) |x| try testing.expectEqual(@as(f64, 19), x);
        for (lines) |v| try testing.expectEqual(marker, v);
    }

    const zeroes: [8]f64 = .{ 0, -0.0, 0, -0.0, 0, -0.0, 0, -0.0 };
    const report = try plan.solve(&context, &zeroes, &dst, space, .{ .absolute_l2 = 0, .relative = 0 });
    try testing.expectEqual(.converged, report.status);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&zeroes), std.mem.sliceAsBytes(dst[0..8]));
    try testing.expectEqual(@as(f64, 17), dst[8]);
    try testing.expectEqual(@as(f64, 19), grid[8]);
    try testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "Fourier Poisson fused diagonal matches a separate multiply on contiguous rows" {
    if (!@import("builtin").target.cpu.arch.isAarch64()) return error.SkipZigTest;
    const Controls = struct {
        const default_nan: u64 = 1 << 25;

        fn read() u64 {
            return asm volatile ("mrs %[value], fpcr"
                : [value] "=r" (-> u64),
                :
                : .{ .memory = true });
        }

        fn write(value: u64) void {
            asm volatile ("msr fpcr, %[value]"
                :
                : [value] "r" (value),
                : .{ .memory = true });
        }
    };
    const saved = Controls.read();
    defer Controls.write(saved);
    var resources = z.execution.SerialResources.init(testing.failing_allocator, 0);
    var ctx = resources.initContext();
    defer close(&ctx);

    const capacity = comptime Poisson.requirements(.{ 1, 9, 65 }) catch unreachable;
    var roots: [capacity.table_elements]Complex = undefined;
    var inverse: [capacity.multiplier_elements]f64 = undefined;
    var rhs: [capacity.points]f64 = undefined;
    var grid: [capacity.grid_elements]f64 = undefined;
    var lines: [capacity.line_elements]Complex = undefined;
    const space: Poisson.Workspace = .{ .grid = &grid, .lines = &lines };
    const tol: Poisson.Tolerance = .{ .absolute_l2 = 0, .relative = 1e-10 };
    var fused: [capacity.points]f64 = undefined;
    var separate: [capacity.points]f64 = undefined;

    for ([_]usize{ 5, 7, 9 }) |rows| {
        for ([_]usize{ 7, 8, 21, 24, 65 }) |cols| {
            const shape = [3]usize{ 1, rows, cols };
            const count = rows * cols;
            for (rhs[0..count], 0..) |*value, i| {
                const row = i / cols;
                const col = i % cols;
                value.* = @as(f64, @floatFromInt((17 * row + 31 * col + row * col + col * col) % 83)) / 11 - 3.25;
            }
            Controls.write(0);
            const plan = try Poisson.init(shape, .{ 1, 0.375, 2.5 }, &roots, &inverse);
            try testing.expectEqual(@as(f64, 0), inverse[0]);
            const fused_report = try plan.solve(&ctx, &rhs, &fused, space, tol);
            try testing.expectEqual(.converged, fused_report.status);

            // Default-NaN mode selects a separate diagonal pass. It leaves
            // rounding and arithmetic on this finite data unchanged.
            Controls.write(Controls.default_nan);
            try testing.expectEqual(Controls.default_nan, Controls.read());
            const separate_report = try plan.solve(&ctx, &rhs, &separate, space, tol);
            try testing.expectEqual(.converged, separate_report.status);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(separate[0..count]), std.mem.sliceAsBytes(fused[0..count]));
        }
    }
}
