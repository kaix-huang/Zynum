// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const zynum = @import("zynum");
const Context = zynum.execution.Context;
const Operator = zynum.patterns.Operator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;

fn close(context: *Context) void {
    _ = context.requestClose();
    var report: zynum.execution.CallReport = .{};
    if (context.tryProgressClose(&report) != .closed) @panic("live test operation");
}

fn number(comptime T: type, real: f32, imaginary: f32) T {
    return if (T == f32 or T == f64) real else .{ .re = real, .im = imaginary };
}

fn checkComposition(comptime T: type) !void {
    const Op = Operator(T);
    const Callback = struct {
        owner: *Context,
        count: *usize,
        swap_with_phase: bool,

        fn invoke(self: *const @This(), source: []const T, result: []T, work: []T) !void {
            try expectEqual(@as(usize, 1), work.len);
            try expectEqual(@as(usize, 1), self.owner.snapshot().active_operations);
            self.count.* += 1;
            work[0] = source[0];
            if (self.swap_with_phase) {
                if (comptime T == f32 or T == f64) {
                    result[0] = source[1];
                    result[1] = work[0];
                } else {
                    result[0] = .{ .re = -source[1].im, .im = source[1].re };
                    result[1] = .{ .re = work[0].im, .im = -work[0].re };
                }
            } else if (comptime T == f32 or T == f64) {
                result[0] = work[0] / 2;
                result[1] = -source[1];
            } else {
                result[0] = .{ .re = work[0].re / 2, .im = work[0].im / 2 };
                result[1] = .{ .re = -source[1].re, .im = -source[1].im };
            }
        }
    };
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    var calls: usize = 0;
    const diagonal_state: Callback = .{ .owner = &context, .count = &calls, .swap_with_phase = false };
    const swap_state: Callback = .{ .owner = &context, .count = &calls, .swap_with_phase = true };
    const diagonal = Op.fromCallback(Callback, &diagonal_state, 2, 1, Callback.invoke);
    const swap = Op.fromCallback(Callback, &swap_state, 2, 1, Callback.invoke);
    const coefficients = [_]T{ number(T, 0, 0), number(T, 0, 0), number(T, 1, 0) };
    const polynomial = Op.scaledChebyshev(&diagonal, &coefficients);
    const power = Op.power(&diagonal, 3);
    const stages = [_]Op{ swap, polynomial, power };
    const action = Op.compose(2, &stages);

    const input = [_]T{ number(T, 4, 0), number(T, 2, 0) };
    var output: [2]T = @splat(number(T, -91, -91));
    const scratch_tail = number(T, -73, -73);
    var scratch: [24]T = @splat(scratch_tail);
    try expectEqual(@as(usize, 15), try action.workspaceElements());
    try action.apply(&context, &input, &output, &scratch);
    const expected: [2]T = if (comptime T == f32 or T == f64)
        .{ number(T, -0.125, 0), number(T, -4, 0) }
    else
        .{ number(T, 0, -0.125), number(T, 0, 4) };
    try expectEqualSlices(T, &expected, &output);
    try expectEqualSlices(T, &(@as([9]T, @splat(scratch_tail))), scratch[15..]);
    try expectEqual(@as(usize, 6), calls);

    // The composite action squares to (1/16) I for both the swap and the
    // phase swap. Applying T_2 to this whole action must give (-7/8) I.
    const enclosing = Op.scaledChebyshev(&action, &coefficients);
    try expectEqual(@as(usize, 23), try enclosing.workspaceElements());
    try enclosing.apply(&context, &input, &output, &scratch);
    try expectEqualSlices(T, &.{ number(T, -3.5, 0), number(T, -1.75, 0) }, &output);
    try expectEqual(scratch_tail, scratch[23]);
    try expectEqual(@as(usize, 18), calls);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "ordered polynomial and power patterns support every public scalar" {
    inline for (.{ f32, f64, zynum.ComplexF32, zynum.ComplexF64 }) |T| {
        try checkComposition(T);
    }
}

const F64Op = Operator(f64);

fn copy(_: *const void, input: []const f64, output: []f64, _: []f64) !void {
    @memcpy(output, input);
}

fn failAfterWrite(call_count: *const *usize, _: []const f64, output: []f64, _: []f64) !void {
    call_count.*.* += 1;
    output[0] = 123;
    return error.InjectedFailure;
}

fn missOne(_: *const void, input: []const f64, output: []f64, _: []f64) !void {
    output[0] = input[0];
}

test "validation and nested callback failure preserve the published output" {
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    var calls: usize = 0;
    const call_count = &calls;
    const normal = F64Op.fromCallback(void, &{}, 2, 0, copy);
    const failing = F64Op.fromCallback(*usize, &call_count, 2, 0, failAfterWrite);
    const polynomial = F64Op.scaledChebyshev(&failing, &.{ 1, 2 });
    const stages = [_]F64Op{ normal, polynomial };
    const action = F64Op.compose(2, &stages);
    const input = [_]f64{ 13, 17 };
    const sentinel = [_]f64{ -41, -47 };
    var output = sentinel;
    var scratch: [13]f64 = @splat(-73);

    try expectError(error.WorkspaceTooSmall, action.apply(&context, &input, &output, scratch[0..11]));
    try expectError(error.DimensionMismatch, action.apply(&context, input[0..1], &output, &scratch));
    try expectError(error.DimensionMismatch, F64Op.compose(1, &stages).workspaceElements());
    try expectError(error.AliasingNotAllowed, action.apply(&context, &output, &output, &scratch));
    try expectError(error.AliasingNotAllowed, action.apply(&context, &input, scratch[10..12], &scratch));
    try expectError(error.AliasingNotAllowed, F64Op.scaledChebyshev(&normal, &output).apply(&context, &input, &output, &scratch));
    try expectError(error.EmptyCoefficients, F64Op.scaledChebyshev(&normal, &.{}).workspaceElements());
    try expectError(error.NonFiniteInput, action.apply(&context, &.{ 1, std.math.inf(f64) }, &output, &scratch));
    try expectEqual(@as(usize, 0), calls);
    try expectEqualSlices(f64, &sentinel, &output);
    try expectEqualSlices(f64, &(@as([13]f64, @splat(-73))), &scratch);

    try expectError(error.InjectedFailure, action.apply(&context, &input, &output, &scratch));
    try expectEqual(@as(usize, 1), calls);
    try expectEqualSlices(f64, &sentinel, &output);
    try expectEqual(@as(f64, -73), scratch[12]);
    const incomplete = F64Op.fromCallback(void, &{}, 2, 0, missOne);
    try expectError(error.NonFiniteResult, incomplete.apply(&context, &input, &output, &scratch));
    try expectEqualSlices(f64, &sentinel, &output);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "zero power and constant series bypass the child while wide recurrence remains finite" {
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    var calls: usize = 0;
    const call_count = &calls;
    const bad = F64Op.fromCallback(*usize, &call_count, 1, std.math.maxInt(usize), failAfterWrite);
    const zero = F64Op.power(&bad, 0);
    const constant = F64Op.scaledChebyshev(&bad, &.{3});
    var output = [1]f64{-41};
    var scratch: [5]f64 = undefined;
    try expectError(error.SizeOverflow, bad.workspaceElements());
    try expectEqual(@as(usize, 1), try zero.workspaceElements());
    try expectEqual(@as(usize, 1), try constant.workspaceElements());
    try zero.apply(&context, &.{5}, &output, scratch[0..1]);
    try expectEqual(@as(f64, 5), output[0]);
    try constant.apply(&context, &.{5}, &output, scratch[0..1]);
    try expectEqual(@as(f64, 15), output[0]);
    try expectEqual(@as(usize, 0), calls);

    const normal = F64Op.fromCallback(void, &{}, 1, 0, copy);
    const huge = std.math.floatMax(f64);
    const second_order = F64Op.scaledChebyshev(&normal, &.{ 0, 0, 1 });
    try second_order.apply(&context, &.{huge}, &output, &scratch);
    try expectEqual(huge, output[0]);
    try expectError(error.NonFiniteResult, constant.apply(&context, &.{huge}, &output, &scratch));
    try expectEqual(huge, output[0]);
    try expectError(error.NonFiniteInput, F64Op.scaledChebyshev(&normal, &.{std.math.nan(f64)}).apply(&context, &.{1}, &output, &scratch));
}

test "cyclic and highly shared plans fail sizing without entering a callback" {
    var cyclic = F64Op.fromCallback(void, &{}, 1, 0, copy);
    cyclic = F64Op.power(&cyclic, 1);
    try expectError(error.PlanTooLarge, cyclic.workspaceElements());

    var shared: [17][2]F64Op = undefined;
    shared[0] = @splat(F64Op.fromCallback(void, &{}, 1, 0, copy));
    for (1..shared.len) |i| shared[i] = @splat(F64Op.compose(1, &shared[i - 1]));
    const action = F64Op.compose(1, &shared[shared.len - 1]);
    try expectError(error.PlanTooLarge, action.workspaceElements());
}

test "close requested by a callback still lets its admitted sequence finish" {
    const Callback = struct {
        fn invoke(state: *const *Context, input: []const f64, output: []f64, _: []f64) !void {
            const context = state.*;
            _ = context.requestClose();
            try expectEqual(@as(usize, 1), context.snapshot().active_operations);
            output[0] = 2 * input[0];
        }
    };
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const pointer = &context;
    const child = F64Op.fromCallback(*Context, &pointer, 1, 0, Callback.invoke);
    const twice = F64Op.power(&child, 2);
    var output: [1]f64 = @splat(-41);
    var scratch: [2]f64 = undefined;
    try twice.apply(&context, &.{2}, &output, &scratch);
    try expectEqual(@as(f64, 8), output[0]);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
    try expectError(error.Closing, twice.apply(&context, &.{5}, &output, &scratch));
    try expectEqual(@as(f64, 8), output[0]);
}

test "the root descriptor cannot double as a writable buffer" {
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const base = F64Op.compose(1, &.{});
    var wrapper = F64Op.affine(&base, 2, -1);
    const slot: *[1]f64 = @ptrCast(&wrapper.implementation.affine.scale);
    var work: [1]f64 = undefined;
    var y = [_]f64{13};
    try expectError(error.AliasingNotAllowed, wrapper.apply(&context, &.{3}, slot, &work));
    try expectError(error.AliasingNotAllowed, wrapper.apply(&context, &.{3}, &y, slot));
    try expectEqual(@as(f64, 2), wrapper.implementation.affine.scale);
    try expectEqual(@as(f64, 13), y[0]);
    try wrapper.apply(&context, &.{3}, &y, &work);
    try expectEqual(@as(f64, 3), y[0]);
}

test "affine wrapper rescales a spectrum and skips a zero coefficient" {
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    inline for (.{ f32, f64, zynum.ComplexF32, zynum.ComplexF64 }) |T| {
        const Op = Operator(T);
        const A = struct {
            fn diagonal(calls: *const *usize, x: []const T, y: []T, w: []T) !void {
                calls.*.* += 1;
                try expectEqual(@as(usize, 1), w.len);
                w[0] = x[1];
                y[0] = x[0];
                if (T == f32 or T == f64) y[1] = 4 * w[0] else y[1] = .{ .re = 4 * w[0].re, .im = 4 * w[0].im };
            }
        };
        var count: usize = 0;
        const address = &count;
        const a = Op.fromCallback(*usize, &address, 2, 1, A.diagonal);
        const b = Op.affine(&a, number(T, 0.5, 0), number(T, -1, 0));
        const t = Op.scaledChebyshev(&b, &.{ number(T, 0, 0), number(T, 0, 0), number(T, 1, 0) });
        const x = [_]T{ number(T, 2, -4), number(T, 3, 7) };
        var y: [2]T = undefined;
        var w: [11]T = undefined;
        try expectEqual(w.len, try t.workspaceElements());
        try t.apply(&context, &x, &y, &w);
        try expectEqualSlices(T, &.{ number(T, -1, 2), x[1] }, &y);
        try expectEqual(@as(usize, 2), count);
        const identity = Op.affine(&a, number(T, 0, 0), number(T, 1, 0));
        try expectEqual(x.len, try identity.workspaceElements());
        try identity.apply(&context, &x, &y, w[0..2]);
        try expectEqualSlices(T, &x, &y);
        try expectEqual(@as(usize, 2), count);
        const invalid = Op.affine(&a, number(T, std.math.inf(f32), 0), number(T, 1, 0));
        try expectError(error.NonFiniteInput, invalid.apply(&context, &x, &y, &w));
        try expectEqualSlices(T, &x, &y);
        try expectEqual(@as(usize, 2), count);
    }
}

fn checkHornerCombination(comptime T: type) !void {
    const Op = Operator(T);
    const Seed = struct {
        tag: u8,
        trace: *u32,
        owner: *Context,

        fn apply(self: *const @This(), x: []const T, y: []T, w: []T) !void {
            try expectEqual(@as(usize, 1), self.owner.snapshot().active_operations);
            try expectEqual(@as(usize, self.tag), w.len);
            self.trace.* = self.trace.* * 10 + self.tag;
            const doubled = if (self.tag == 1) @as(usize, 1) else 0;
            w[0] = x[doubled];
            y[1 - doubled] = x[1 - doubled];
            y[doubled] = if (comptime T == f32 or T == f64)
                2 * w[0]
            else
                .{ .re = 2 * w[0].re, .im = 2 * w[0].im };
        }
    };
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    var trace: u32 = 0;
    const left_state: Seed = .{ .tag = 1, .trace = &trace, .owner = &context };
    const right_state: Seed = .{ .tag = 2, .trace = &trace, .owner = &context };
    const left = Op.fromCallback(Seed, &left_state, 2, 1, Seed.apply);
    const right = Op.fromCallback(Seed, &right_state, 2, 2, Seed.apply);
    const zero = number(T, 0, 0);
    const one = number(T, 1, 0);
    const power_basis = [_]T{ one, one, one, zero, zero };
    const poly = Op.polynomial(&left, &power_basis);
    const combination = Op.linearCombination(&poly, number(T, 0.125, 0), &right, number(T, -0.125, 0));
    const actions = [_]Op{ Op.power(&left, 0), combination };
    const chain = Op.compose(2, &actions);
    const enclosing = Op.scaledChebyshev(&chain, &.{ zero, zero, one });
    try expectEqual(@as(usize, 5), try poly.workspaceElements());
    try expectEqual(@as(usize, 7), try combination.workspaceElements());
    try expectEqual(@as(usize, 17), try enclosing.workspaceElements());
    const x = [_]T{ number(T, 4, 1), number(T, -8, 2) };
    const sentinel = number(T, -73, -73);
    var output: [2]T = undefined;
    var work: [18]T = @splat(sentinel);
    try enclosing.apply(&context, &x, &output, &work);
    // (I+A+A^2-B)/8 has diagonal (1/8,3/4). T_2 maps this to (-31/32,1/8).
    try expectEqualSlices(T, &.{ number(T, -3.875, -0.96875), number(T, -1, 0.25) }, &output);
    try expectEqual(@as(u32, 112112), trace);
    try expectEqual(sentinel, work[17]);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);

    if (comptime T != f32 and T != f64) {
        const phase = Op.polynomial(&left, &.{ number(T, 0, 1), number(T, 1, -1) });
        const identity = Op.compose(2, &.{});
        const phased_sum = Op.linearCombination(&phase, number(T, 0, 1), &identity, number(T, 0, -1));
        trace = 0;
        try phased_sum.apply(&context, &x, &output, &work);
        try expectEqualSlices(T, &.{ zero, number(T, -10, -6) }, &output);
        try expectEqual(@as(u32, 1), trace);
    }
}

test "power-basis polynomial and ordered sum compose inside Chebyshev for every scalar" {
    inline for (.{ f32, f64, zynum.ComplexF32, zynum.ComplexF64 }) |T| {
        try checkHornerCombination(T);
    }
}

test "power-basis and sum validate active branches and keep the output transactional" {
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    var calls: usize = 0;
    const counter = &calls;
    const normal = F64Op.fromCallback(void, &{}, 1, 0, copy);
    const failing = F64Op.fromCallback(*usize, &counter, 1, 0, failAfterWrite);
    const large = F64Op.fromCallback(*usize, &counter, 1, std.math.maxInt(usize), failAfterWrite);
    const wrong_size = F64Op.compose(2, &.{});
    const sum = F64Op.linearCombination(&normal, 1, &failing, 1);
    const poly = F64Op.polynomial(&failing, &.{ 0, 0, 1 });
    var output = [_]f64{-41};
    var scratch = [_]f64{ -73, -73, -73 };

    try expectError(error.WorkspaceTooSmall, sum.apply(&context, &.{2}, &output, scratch[0..1]));
    try expectError(error.DimensionMismatch, F64Op.linearCombination(&normal, 1, &wrong_size, 1).workspaceElements());
    try expectError(error.SizeOverflow, F64Op.linearCombination(&normal, 1, &large, 1).workspaceElements());
    try expectError(error.SizeOverflow, F64Op.polynomial(&large, &.{ 0, 0, 1 }).workspaceElements());
    try expectError(error.EmptyCoefficients, F64Op.polynomial(&normal, &.{}).workspaceElements());
    try expectError(error.AliasingNotAllowed, F64Op.polynomial(&normal, &output).apply(&context, &.{2}, &output, &scratch));
    try expectError(error.NonFiniteInput, F64Op.polynomial(&failing, &.{ 0, std.math.nan(f64), 1 }).apply(&context, &.{2}, &output, &scratch));
    try expectError(error.NonFiniteInput, F64Op.linearCombination(&failing, 1, &normal, std.math.inf(f64)).apply(&context, &.{2}, &output, &scratch));
    try expectEqual(@as(usize, 0), calls);

    try expectError(error.InjectedFailure, sum.apply(&context, &.{2}, &output, &scratch));
    try expectEqual(@as(f64, -41), output[0]);
    try expectError(error.InjectedFailure, poly.apply(&context, &.{2}, &output, &scratch));
    try expectEqual(@as(f64, -41), output[0]);
    try expectEqual(@as(f64, -73), scratch[2]);
    try expectEqual(@as(usize, 2), calls);

    const constant = F64Op.polynomial(&large, &.{ 3, 0, -0.0 });
    const selected = F64Op.linearCombination(&large, -0.0, &normal, 2);
    const zero = F64Op.linearCombination(&large, -0.0, &failing, 0);
    inline for (.{ constant, selected, zero }, .{ 6, 4, 0 }) |action, expected| {
        try expectEqual(@as(usize, 1), try action.workspaceElements());
        try action.apply(&context, &.{2}, &output, scratch[0..1]);
        try expectEqual(@as(f64, expected), output[0]);
    }
    try expectEqual(@as(usize, 2), calls);

    const huge = std.math.floatMax(f64);
    const cancelled = F64Op.linearCombination(&normal, 2, &normal, -2);
    try cancelled.apply(&context, &.{huge}, &output, &scratch);
    try expectEqual(@as(f64, 0), output[0]);
    try F64Op.polynomial(&normal, &.{ -2, 2 }).apply(&context, &.{huge}, &output, scratch[0..1]);
    try expectEqual(@as(f64, 0), output[0]);
    try expectError(error.NonFiniteResult, F64Op.polynomial(&normal, &.{ 0, 2 }).apply(&context, &.{huge}, &output, scratch[0..1]));
    try expectEqual(@as(f64, 0), output[0]);

    var cyclic = F64Op.polynomial(&normal, &.{ 1, 1 });
    cyclic = F64Op.linearCombination(&normal, 1, &cyclic, 1);
    try expectError(error.PlanTooLarge, cyclic.workspaceElements());
    cyclic = F64Op.polynomial(&cyclic, &.{ 1, 1 });
    try expectError(error.PlanTooLarge, cyclic.workspaceElements());
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "both sides of a sum and the Horner steps finish in the original admission" {
    const Closing = struct {
        fn run(state: *const *Context, input: []const f64, output: []f64, _: []f64) !void {
            _ = state.*.requestClose();
            try expectEqual(@as(usize, 1), state.*.snapshot().active_operations);
            output[0] = input[0];
        }
    };
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const pointer = &context;
    const child = F64Op.fromCallback(*Context, &pointer, 1, 0, Closing.run);
    const powers = F64Op.polynomial(&child, &.{ 0, 0, 1 });
    const sum = F64Op.linearCombination(&child, 1, &powers, 1);
    var output: [1]f64 = undefined;
    var scratch: [3]f64 = undefined;
    try sum.apply(&context, &.{9}, &output, &scratch);
    try expectEqual(@as(f64, 18), output[0]);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
    try expectError(error.Closing, sum.apply(&context, &.{7}, &output, &scratch));
    try expectEqual(@as(f64, 18), output[0]);
}

fn checkKrylov(comptime T: type) !void {
    const Op = Operator(T);
    const R = if (T == f32 or T == zynum.ComplexF32) f32 else f64;
    const tolerance: R = 64 * std.math.floatEps(R);
    const State = struct {
        context: *Context,

        fn apply(self: *const @This(), x: []const T, y: []T, scratch: []T) !void {
            try expectEqual(@as(usize, 1), self.context.snapshot().active_operations);
            try expectEqual(@as(usize, 1), scratch.len);
            scratch[0] = x[1];
            y[0] = x[0];
            y[1] = if (comptime T == R)
                2 * scratch[0]
            else
                .{ .re = 2 * scratch[0].re, .im = 2 * scratch[0].im };
        }
    };
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const state: State = .{ .context = &context };
    const d = Op.fromCallback(State, &state, 2, 1, State.apply);
    const a = Op.power(&d, 2);
    const sizes = try a.lanczosWorkspace(2);
    try expectEqual(@as(usize, 9), sizes.vectors);
    try expectEqual(@as(usize, 6), sizes.real);
    var v: [10]T = undefined;
    var r: [7]R = undefined;
    v[9] = number(T, 17, 0);
    r[6] = 19;
    const probe = [_]T{ number(T, 1, 0), number(T, 1, 0) };
    const spectrum = try a.lanczos(&context, &probe, .{ .max_order = 2, .ritz_tolerance = 0 }, .{ .vectors = &v, .real = &r });
    try expectEqual(@as(usize, 2), spectrum.action_count);
    try std.testing.expectApproxEqAbs(@as(R, 1), spectrum.minimum, tolerance);
    try std.testing.expectApproxEqAbs(@as(R, 4), spectrum.maximum, tolerance);
    try expectEqual(number(T, 17, 0), v[9]);
    try expectEqual(@as(R, 19), r[6]);

    // p(A) = (5 I - A)/4 is the exact inverse on the spectrum {1,4}.
    const inverse = Op.polynomial(&a, &.{ number(T, 1.25, 0), number(T, -0.25, 0) });
    const required = try a.bicgstabWorkspace(&inverse);
    try expectEqual(@as(usize, 21), required);
    var work: [22]T = undefined;
    work[21] = number(T, 23, 0);
    const rhs = [_]T{ number(T, 1, 1), number(T, -8, 4) };
    const wanted = [_]T{ number(T, 1, 1), number(T, -2, 1) };
    var out: [2]T = undefined;
    const config: Op.BiCGStabOptions = .{ .relative_tolerance = tolerance, .max_iterations = 4, .preconditioner = &inverse };
    const solution = try a.bicgstab(&context, &rhs, &out, config, &work);
    try expect(solution.status == .converged and solution.preconditioner_count != 0);
    try expect(solution.residual_norm <= 10 * tolerance);
    for (out, wanted) |x, y| {
        if (comptime T == R) {
            try std.testing.expectApproxEqAbs(y, x, tolerance);
        } else {
            try std.testing.expectApproxEqAbs(y.re, x.re, tolerance);
            try std.testing.expectApproxEqAbs(y.im, x.im, tolerance);
        }
    }
    try expectEqual(number(T, 23, 0), work[21]);
    const solved = out;
    try expectError(error.WorkspaceTooSmall, a.bicgstab(&context, &rhs, &out, config, work[0 .. required - 1]));
    try expectEqualSlices(T, &solved, &out);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "matrix-free Lanczos and right-preconditioned BiCGStab accept nested actions" {
    inline for (.{ f32, f64, zynum.ComplexF32, zynum.ComplexF64 }) |T| try checkKrylov(T);
}

test "Krylov methods reject aliases and preserve errors separately from controlled stops" {
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const identity = F64Op.fromCallback(void, &{}, 2, 0, copy);
    const rhs = [_]f64{ 3, 4 };
    var work: [25]f64 = undefined;
    const config: F64Op.BiCGStabOptions = .{ .relative_tolerance = 0, .max_iterations = 2 };
    const options: F64Op.LanczosOptions = .{ .max_order = 2, .ritz_tolerance = 0 };
    try expectError(error.InvalidOptions, identity.lanczosWorkspace(0));
    try expectError(error.AliasingNotAllowed, identity.lanczos(&context, &rhs, options, .{ .vectors = work[0..7], .real = work[6..] }));
    try expectError(error.WorkspaceTooSmall, identity.lanczos(&context, &rhs, options, .{ .vectors = work[0..6], .real = work[6..11] }));
    const result = try identity.lanczos(&context, &.{ 1, 0 }, options, .{ .vectors = work[0..6], .real = work[6..] });
    try expect(result.status == .early_breakdown and result.order == 1);
    const unequal = F64Op.compose(1, &.{});
    try expectError(error.DimensionMismatch, identity.bicgstabWorkspace(&unequal));
    const sentinel = [_]f64{ -2, 7 };
    var out = sentinel;
    // A zero right-hand side may converge without visiting the action.
    // Invalid *active* coefficients must still prevent publication.
    const invalid = F64Op.affine(&identity, std.math.nan(f64), 0);
    const invalid_poly = F64Op.polynomial(&identity, &.{ 1, std.math.inf(f64) });
    const invalid_sum = F64Op.linearCombination(&identity, 1, &identity, std.math.nan(f64));
    for ([_]F64Op{ invalid, invalid_poly, invalid_sum }) |op| {
        try expectError(error.NonFiniteInput, op.bicgstab(&context, &.{ 0, 0 }, &out, config, &work));
        try expectEqualSlices(f64, &sentinel, &out);
    }
    const valid = F64Op.linearCombination(&invalid, -0.0, &identity, 1);
    try expectEqual(@as(usize, 18), try valid.bicgstabWorkspace(null));
    const alias = F64Op.scaledChebyshev(&identity, out[0..1]);
    var bad = config;
    bad.preconditioner = &alias;
    try expectError(error.AliasingNotAllowed, identity.bicgstab(&context, &rhs, &out, bad, &work));
    try expectError(error.AliasingNotAllowed, identity.bicgstab(&context, &rhs, work[20..22], config, &work));
    var calls: usize = 0;
    const ptr = &calls;
    const failing = F64Op.fromCallback(*usize, &ptr, 2, 0, failAfterWrite);
    bad.preconditioner = &failing;
    try expectError(error.InjectedFailure, identity.bicgstab(&context, &rhs, &out, bad, &work));
    try expectError(error.InjectedFailure, failing.lanczos(&context, &rhs, options, .{ .vectors = work[0..6], .real = work[6..] }));
    try expectEqual(@as(usize, 2), calls);
    try expectEqualSlices(f64, &sentinel, &out);
    const stop = try identity.bicgstab(&context, &rhs, &out, .{ .max_iterations = 0, .relative_tolerance = 0 }, &work);
    try expect(stop.status == .iteration_limit);
    try expectEqual(@as(f64, 5), stop.residual_norm);
    try expectEqualSlices(f64, &.{ 0, 0 }, &out);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

test "unrepresentable Ritz changes are not published as finite estimates" {
    const Extreme = struct {
        fn apply(_: *const void, x: []const f64, y: []f64, _: []f64) !void {
            y[0] = 0x1.8p1023 * x[0] + 0x1p1021 * x[1];
            y[1] = 0x1p1021 * x[0] - 0x1.8p1023 * x[1];
        }
    };
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const a = F64Op.fromCallback(void, &{}, 2, 0, Extreme.apply);
    var v: [6]f64 = undefined;
    var r: [6]f64 = undefined;
    try expectError(error.NonFiniteResult, a.lanczos(&context, &.{ 1, 0 }, .{ .max_order = 2, .ritz_tolerance = 0 }, .{ .vectors = &v, .real = &r }));
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

noinline fn checkSubnormalStructure(comptime T: type, weight: T) !void {
    const Op = Operator(T);
    const Unused = struct {
        fn apply(_: *const void, _: []const T, _: []T, _: []T) !void {
            return error.UnexpectedCallback;
        }
    };
    const a = Op.fromCallback(void, &{}, 1, 5, Unused.apply);
    const zero = number(T, -0.0, 0);
    try expectEqual(@as(usize, 6), try Op.affine(&a, weight, zero).workspaceElements());
    try expectEqual(@as(usize, 6), try Op.linearCombination(&a, zero, &a, weight).workspaceElements());
    try expectEqual(@as(usize, 6), try Op.polynomial(&a, &.{ zero, weight }).workspaceElements());
    try expectEqual(@as(usize, 1), try Op.polynomial(&a, &.{ weight, zero }).workspaceElements());
    try expectEqual(@as(usize, 1), try Op.affine(&a, zero, weight).workspaceElements());
}

fn checkFlushMode(plan: *const zynum.poisson.FourierPlanF64) !void {
    const tiny32: f32 = @bitCast(@as(u32, 1));
    const tiny64: f64 = @bitCast(@as(u64, 1));
    try checkSubnormalStructure(f32, tiny32);
    try checkSubnormalStructure(f64, tiny64);
    try checkSubnormalStructure(zynum.ComplexF32, .{ .re = tiny32, .im = -0.0 });
    try checkSubnormalStructure(zynum.ComplexF64, .{ .re = -0.0, .im = tiny64 });
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const id = Operator(f32).compose(1, &.{});
    var out = [_]f32{3};
    var w: [9]f32 = undefined;
    try expectError(error.UnsupportedFloatingPointMode, id.bicgstab(&context, &.{tiny32}, &out, .{ .max_iterations = 2, .relative_tolerance = 0 }, &w));
    try expectEqual(@as(f32, 3), out[0]);
    // The inputs and true solution are normal. Only the projected
    // differences are subnormal, so flushing can falsely accept zero.
    const P = zynum.poisson.FourierPlanF64;
    const s = comptime try P.requirements(.{ 1, 1, 2 });
    var roots: [s.table_elements]zynum.ComplexF64 = undefined;
    var multipliers: [s.multiplier_elements]f64 = undefined;
    try expectError(error.UnsupportedFloatingPointMode, P.init(.{ 1, 1, 2 }, .{ 1, 1, 0.0625 }, &roots, &multipliers));
    var grid: [s.grid_elements]f64 = undefined;
    var lines: [s.line_elements]zynum.ComplexF64 = undefined;
    var dst = [_]f64{ 6, 7 };
    try expectError(error.UnsupportedFloatingPointMode, plan.solve(&context, &.{ 0x1p-1022, 0x1.8p-1022 }, &dst, .{ .grid = &grid, .lines = &lines }, .{ .absolute_l2 = 0, .relative = 0 }));
    try expectEqualSlices(f64, &.{ 6, 7 }, &dst);
    try expectEqual(@as(usize, 0), context.snapshot().active_operations);
}

fn setTestMxcsr(control: *const u32) void {
    // Zig's native assembler takes the memory value. The LLVM assembler
    // needs an address and an explicit dereference for this input.
    if (@import("builtin").zig_backend == .stage2_x86_64) {
        asm volatile ("ldmxcsr %[value]"
            :
            : [value] "m" (control.*),
            : .{ .memory = true });
    } else {
        asm volatile ("ldmxcsr (%[value])"
            :
            : [value] "r" (control),
            : .{ .memory = true });
    }
}

test "active weights use exact zero encodings and flushed inputs cannot signal convergence" {
    var roots: [1]zynum.ComplexF64 = undefined;
    var multipliers: [2]f64 = undefined;
    const plan = try zynum.poisson.FourierPlanF64.init(.{ 1, 1, 2 }, .{ 1, 1, 0.0625 }, &roots, &multipliers);
    switch (@import("builtin").target.cpu.arch) {
        .aarch64, .aarch64_be => {
            const saved = asm volatile ("mrs %[value], fpcr"
                : [value] "=r" (-> u64),
            );
            defer asm volatile ("msr fpcr, %[value]"
                :
                : [value] "r" (saved),
                : .{ .memory = true });
            asm volatile ("msr fpcr, %[value]"
                :
                : [value] "r" (saved | 1 << 24),
                : .{ .memory = true });
            try checkFlushMode(&plan);
        },
        .x86_64 => {
            var saved: u32 = undefined;
            asm volatile ("stmxcsr %[value]"
                : [value] "=m" (saved),
                :
                : .{ .memory = true });
            // FTZ is sufficient to erase the projected differences.
            // DAZ is optional, so leave its current setting untouched.
            const flush = saved | 0x8000;
            defer setTestMxcsr(&saved);
            setTestMxcsr(&flush);
            try checkFlushMode(&plan);
        },
        else => {},
    }
}

const PanelAction = struct {
    bad_row: ?usize = null,

    fn diagonal(i: usize) f64 {
        return switch (i) {
            0 => 1,
            4 => 0x1p-60,
            8 => -1,
            else => 0,
        };
    }

    fn apply(raw: ?*anyopaque, _: *Context, x: zynum.explicit.ConstColumnMajorMatrix(f64), y: zynum.explicit.ColumnMajorMatrix(f64)) !void {
        const self: *const PanelAction = @ptrCast(@alignCast(raw.?));
        for (0..x.column_count) |j| {
            for (0..x.row_count) |i| {
                y.values[j * y.leading_dimension + i] = if (i == self.bad_row)
                    std.math.nan(f64)
                else
                    x.values[j * x.leading_dimension + i] * diagonal(i);
            }
        }
    }
};

test "a final Chebyshev subtraction exposes the carry in a full-width scale product" {
    const builtin = @import("builtin");
    const target = builtin.target;
    if (builtin.zig_backend != .stage2_llvm or
        !((target.cpu.arch == .x86_64 and target.os.tag == .linux and target.abi == .gnu) or
            (target.cpu.arch == .aarch64 and target.os.tag == .macos))) return error.SkipZigTest;

    // Isolate the recurrence from the operator. The last subtraction
    // exposes a low product bit even after narrowing the result to f64.
    const Products = struct {
        index: usize = 0,

        fn apply(raw: ?*anyopaque, _: *Context, _: zynum.explicit.ConstColumnMajorMatrix(f64), y: zynum.explicit.ColumnMajorMatrix(f64)) !void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            const products = [_]f64{ 2, 2, 1 };
            if (self.index >= products.len) return error.UnexpectedCall;
            y.values[0] = products[self.index];
            self.index += 1;
        }
    };
    // Computed from exact rationals, rounding every wide operation to
    // 113 significant bits and every stored state to 53, ties to even.
    const cases = [_]struct { lower: f64, initial: f64, final: f64 }{
        .{ .lower = -0x1p-95, .initial = 0x1.ffffcp-95, .final = -0x1.00008p-95 },
        .{ .lower = -0x1p-111, .initial = 0x1.8p-111, .final = -0x1p-110 },
    };
    const cheb = zynum.patterns.chebyshev;
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    for (cases) |case| {
        var action = Products{};
        var output: [1]f64 = undefined;
        var scratch: [4]f64 = undefined;
        var report = cheb.Report{};
        try cheb.series(&context, .{
            .input = .{ .values = &.{case.initial}, .row_count = 1, .column_count = 1, .leading_dimension = 1 },
            .output = .{ .values = &output, .row_count = 1, .column_count = 1, .leading_dimension = 1 },
            .workspace = &scratch,
            .coefficients = &.{ 0, 0, 0, 1 },
            .operator = .{ .context = &action, .apply = Products.apply },
            .lower = case.lower,
            .upper = 2,
        }, &report);
        try expectEqual(case.final, output[0]);
        try expectEqual(@as(usize, 3), report.callbacks_returned);
        try expect(report.output_complete);
    }
}

test "native Chebyshev series and compensated moments use compact scratch and padded panels" {
    switch (@import("builtin").target.cpu.arch) {
        .x86_64, .aarch64, .aarch64_be => {},
        else => return error.SkipZigTest,
    }
    const cheb = zynum.patterns.chebyshev;
    var resources = zynum.execution.SerialResources.init(std.testing.failing_allocator, 0);
    var context = resources.initContext();
    defer close(&context);
    const n = 17;
    const ld = 20;
    const sentinel = 387.25;
    var action = PanelAction{};
    var src: [2 * ld]f64 = @splat(sentinel);
    @memset(src[0..n], 1);
    @memset(src[ld..][0..n], 2);
    const original = src;
    var dst: [2 * ld]f64 = @splat(sentinel);
    const saved = dst;
    var scratch: [8 * n + 2]f64 = @splat(sentinel);
    var report = cheb.Report{};
    const args = cheb.Series{
        .input = .{ .values = &src, .row_count = n, .column_count = 2, .leading_dimension = ld },
        .output = .{ .values = &dst, .row_count = n, .column_count = 2, .leading_dimension = ld },
        .workspace = scratch[1..][0 .. 8 * n],
        .coefficients = &.{ 1, 2, 3 },
        .operator = .{ .context = &action, .apply = PanelAction.apply },
        .lower = -1,
        .upper = 1,
    };
    for ([_]usize{ 0, 16 }) |index| {
        action.bad_row = index;
        try expectError(error.NumericalFailure, cheb.seriesNativeF64(&context, args, &report));
        try expect(!report.output_complete);
        try expectEqualSlices(f64, &saved, &dst);
    }
    action.bad_row = null;
    try cheb.seriesNativeF64(&context, args, &report);
    try expect(report.output_complete and report.callbacks_returned == 2);
    for (0..2) |j| {
        for (0..n) |i| {
            const x = PanelAction.diagonal(i);
            const polynomial = 1 + 2 * x + 3 * (2 * x * x - 1);
            try expectEqual(polynomial * src[j * ld + i], dst[j * ld + i]);
        }
        for (dst[j * ld + n ..][0 .. ld - n]) |v| try expectEqual(@as(f64, sentinel), v);
    }
    var moments: [6]f64 = @splat(sentinel);
    try cheb.momentsNativeF64(&context, .{
        .input = args.input,
        .output = .{ .values = &moments, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
        .workspace = args.workspace,
        .orders = 2,
        .operator = args.operator,
        .lower = -1,
        .upper = 1,
    }, &report);
    try expect(report.output_complete and report.callbacks_returned == 1);
    try expectEqualSlices(f64, &.{ n, 0x1p-60, sentinel, 4 * n, 0x1p-58, sentinel }, &moments);
    try expectEqualSlices(f64, &original, &src);
    try expect(scratch[0] == sentinel and scratch[scratch.len - 1] == sentinel);
}
