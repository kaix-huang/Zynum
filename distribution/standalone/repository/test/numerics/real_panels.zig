// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const explicit = @import("zynum").explicit;
const execution = @import("zynum-execution");
const panels = explicit.real_panels;

fn sum(fused: bool, weight: f64, value: f64, acc: f64) f64 {
    @setFloatMode(.strict);
    return if (fused) @mulAdd(f64, weight, value, acc) else weight * value + acc;
}

fn close(context: *explicit.Context) !void {
    _ = context.requestClose();
    var report: explicit.CallReport = .{};
    try std.testing.expectEqual(.closed, context.tryProgressClose(&report));
}

test "ordered gather and accumulate from width zero through every vector tail" {
    var owner = explicit.SerialResources.init(std.testing.allocator, 4096);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport = .{};
    const indices = [_]i64{ 0, 1, 2, 1 };
    const weights: [4]f64 = @splat(1);
    const row = try panels.IndexedRow.init(&indices, &weights);
    const entries = [_]panels.Entry{
        .{ .index = 0, .weight = 1 }, .{ .index = 1, .weight = 1 },
        .{ .index = 2, .weight = 1 }, .{ .index = 1, .weight = 1 },
    };
    const actions = [_]panels.Action{ .{ .gather = &.{row} }, .{ .accumulate = .{ .offsets = &.{ 0, 4 }, .entries = &entries } } };
    var input: [450]f64 = undefined;
    var output: [151]f64 = undefined;
    for (0..151) |width| {
        for (0..width) |lane| {
            input[lane] = 0x1p54;
            input[width + lane] = if (lane % 2 == 0) 1 else -1;
            input[2 * width + lane] = -0x1p54;
        }
        for ([_]panels.Arithmetic{ .separate, .fused }) |mode| {
            for (actions) |action| {
                @memset(&output, 4);
                const panel: panels.Panel = .{ .width = width, .input = input[0 .. 3 * width], .output = output[0..width], .arithmetic = mode };
                if (width == 0) {
                    try std.testing.expectError(error.InvalidArgument, panels.apply(&ctx, panel, action, &report));
                    try std.testing.expectEqual(.unchanged, report.output);
                } else {
                    try panels.apply(&ctx, panel, action, &report);
                    try std.testing.expectEqual(.complete, report.output);
                    try std.testing.expectEqual(@as(u64, 1), report.provider.callbacks_completed);
                }
                // At this magnitude the first ±1 disappears. Moving the first repeated term past
                // cancellation, or coalescing the two terms, changes the result.
                for (output[0..width], 0..) |value, lane| {
                    const unit = input[width + lane];
                    const want = if (action == .gather) unit else 4 + unit;
                    try std.testing.expectEqual(want, value);
                }
                try std.testing.expectEqual(@as(f64, 4), output[width]);
            }
        }
    }
}

fn expectOrdered(panel: panels.Panel, action: panels.Action, initial: []const f64) !void {
    const fused = panel.arithmetic == .fused;
    for (panel.output, 0..) |value, i| {
        const row = i / panel.width;
        const col = i % panel.width;
        var want: f64 = 0;
        switch (action) {
            .gather => |rows| {
                const terms = rows[row];
                for (0..@as(usize, @intCast(terms.count))) |j| {
                    const index: usize = @intCast(terms.indices.?[j]);
                    want = sum(fused, terms.weights.?[j], panel.input[index * panel.width + col], want);
                }
            },
            .accumulate => |csr| {
                want = initial[i];
                for (csr.entries[@intCast(csr.offsets[row])..@intCast(csr.offsets[row + 1])]) |term| {
                    const index: usize = @intCast(term.index);
                    want = sum(fused, term.weight, panel.input[index * panel.width + col], want);
                }
            },
            .stencil => unreachable,
        }
        try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(value)));
    }
}

fn checkSharedIndices(context: *explicit.Context) !void {
    const width = 33;
    const delta = 0x1p-27;
    var input: [4 * width]f64 = undefined;
    for (&input, 0..) |*value, i| value.* = (@as(f64, @floatFromInt(i)) - 57) / 8;
    input[0] = -1;
    input[width] = 1 + delta;
    const lists = [2][4]i64{ .{ 0, 1, 2, 1 }, .{ 3, 1, 0, 2 } };
    var weights: [14][4]f64 = undefined;
    var rows: [14]panels.IndexedRow = undefined;
    for (&rows, &weights, 0..) |*row, *coef, i| {
        coef.* = .{ @as(f64, @floatFromInt(i + 1)) / 8, 1 - delta, -0.5, 0.25 };
        row.* = try panels.IndexedRow.init(&lists[@intFromBool(i >= 6)], coef);
    }
    weights[0] = .{ 1, 1 - delta, 0, 0 };

    var entries: [16]panels.Entry = undefined;
    for (&entries, 0..) |*term, i| {
        const j = i % 4;
        term.* = .{ .index = @intCast(lists[0][j]), .weight = weights[1 + i / 4][j] };
    }
    entries[0..4].* = .{
        .{ .index = 0, .weight = 0 }, .{ .index = 1, .weight = 1 - delta },
        .{ .index = 2, .weight = 0 }, .{ .index = 1, .weight = 0 },
    };
    // The first pair can share loads. The second pair differs only at its final term.
    entries[15].index = 3;
    const scatter: panels.Action = .{ .accumulate = .{ .offsets = &.{ 0, 4, 8, 12, 16, 16 }, .entries = &entries } };

    var gather_storage: [rows.len * width + 1]f64 = undefined;
    const gathered = gather_storage[0 .. rows.len * width];
    var output: [5 * width]f64 = undefined;
    var initial: @TypeOf(output) = undefined;
    for (&initial, 0..) |*value, i| value.* = @floatFromInt(2 * (i / width) + 1);
    initial[0] = -1;
    @memset(initial[4 * width ..], -0.0);

    var report: explicit.CallReport = .{};
    for ([_]panels.Arithmetic{ .separate, .fused }) |mode| {
        const cancellation: f64 = if (mode == .fused) -0x1p-54 else 0;
        @memset(&gather_storage, 11);
        const gather: panels.Action = .{ .gather = &rows };
        const gather_panel: panels.Panel = .{ .width = width, .input = &input, .output = gathered, .arithmetic = mode };
        try panels.apply(context, gather_panel, gather, &report);
        try expectOrdered(gather_panel, gather, &.{});
        try std.testing.expectEqual(cancellation, gathered[0]);
        try std.testing.expectEqual(@as(f64, 11), gather_storage[gathered.len]);

        output = initial;
        const scatter_panel: panels.Panel = .{ .width = width, .input = &input, .output = &output, .arithmetic = mode };
        try panels.apply(context, scatter_panel, scatter, &report);
        try expectOrdered(scatter_panel, scatter, &initial);
        try std.testing.expectEqual(cancellation, output[0]);
    }
}

test "zeros, NaN multiplication, and explicit contraction in both layouts" {
    var owner = explicit.SerialResources.init(std.testing.allocator, 4096);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport = .{};
    const zero_row = try panels.IndexedRow.init(&.{0}, &.{0});
    const actions = [_]panels.Action{
        .{ .gather = &.{ zero_row, .{ .indices = null, .weights = null, .count = 0 } } },
        .{ .accumulate = .{ .offsets = &.{ 0, 1, 1 }, .entries = &.{.{ .index = 0, .weight = 0 }} } },
    };
    var out: [6]f64 = undefined;
    for (actions) |action| {
        @memset(&out, -0.0);
        try panels.apply(&ctx, .{ .width = 3, .input = &.{ 0.0, -0.0, std.math.nan(f64) }, .output = &out, .arithmetic = .separate }, action, &report);
        const negative_zero: u64 = @bitCast(@as(f64, -0.0));
        try std.testing.expectEqual(@as(u64, 0), @as(u64, @bitCast(out[0])));
        try std.testing.expectEqual(if (action == .gather) 0 else negative_zero, @as(u64, @bitCast(out[1])));
        try std.testing.expect(std.math.isNan(out[2]));
        for (out[3..]) |v| try std.testing.expectEqual(if (action == .gather) 0 else negative_zero, @as(u64, @bitCast(v)));
    }

    const delta = 0x1p-27;
    const row = try panels.IndexedRow.init(&.{ 0, 1 }, &.{ 1, 1 - delta });
    const cancellation = [_]panels.Action{
        .{ .gather = &.{row} },
        .{ .accumulate = .{ .offsets = &.{ 0, 1 }, .entries = &.{.{ .index = 1, .weight = 1 - delta }} } },
    };
    for (cancellation) |action| {
        for ([_]panels.Arithmetic{ .separate, .fused }) |mode| {
            out[0] = -1;
            try panels.apply(&ctx, .{ .width = 1, .input = &.{ -1, 1 + delta }, .output = out[0..1], .arithmetic = mode }, action, &report);
            try std.testing.expectEqual(@as(f64, if (mode == .fused) -0x1p-54 else 0), out[0]);
        }
    }
    try checkSharedIndices(&ctx);
}

fn reject(_: *anyopaque, _: *const execution.resource_port.TaskBatch, report: *execution.CallReport) execution.ExecutionError!void {
    report.provider = .{ .stage = .submit, .state = .rejected, .returned_status = -73 };
    return error.ProviderRejected;
}

test "validation, empty table, rejection and close leave caller storage intact" {
    var owner = explicit.SerialResources.init(std.testing.allocator, 4096);
    var original = owner.initContext();
    defer close(&original) catch unreachable;
    var port = original.resourcePort().?;
    var vtable = port.vtable.*;
    vtable.run_sync = reject;
    port.vtable = &vtable;
    var ctx = explicit.Context.initResources(port);
    var report: explicit.CallReport = .{};
    var storage = [_]f64{ 1, 2, 41, 42 };
    const panel: panels.Panel = .{ .width = 1, .input = storage[0..2], .output = storage[2..], .arithmetic = .separate };
    const one = try panels.IndexedRow.init(&.{1}, &.{1});
    const negative = try panels.IndexedRow.init(&.{-1}, &.{1});
    const huge: panels.IndexedRow = .{ .indices = one.indices, .weights = one.weights, .count = std.math.maxInt(u64) };
    const entries = [_]panels.Entry{.{ .index = 1, .weight = 2 }};
    const cases = [_]struct { action: panels.Action, expected: panels.Error }{
        .{ .action = .{ .gather = &.{ one, negative } }, .expected = error.InvalidArgument },
        .{ .action = .{ .gather = &.{ one, huge } }, .expected = error.ExtentOverflow },
        .{ .action = .{ .accumulate = .{ .offsets = &.{ 0, 2, 1 }, .entries = &entries } }, .expected = error.InvalidArgument },
        .{ .action = .{ .gather = &.{ one, try panels.IndexedRow.init(&.{1}, storage[3..]) } }, .expected = error.Aliasing },
    };
    for (cases) |case| {
        try std.testing.expectError(case.expected, panels.apply(&ctx, panel, case.action, &report));
        try std.testing.expectEqual(.not_submitted, report.provider.state);
    }
    const shared = [_]i64{ 0, 1, 2 };
    const prefix = try panels.IndexedRow.init(&shared, &.{ 1, 1 });
    const extension = try panels.IndexedRow.init(&shared, &.{ 1, 1, 1 });
    const before = report;
    try std.testing.expectError(error.InvalidArgument, panels.apply(&ctx, panel, .{ .gather = &.{ prefix, extension } }, &report));
    try std.testing.expectEqualDeep(before, report);
    try std.testing.expectEqualSlices(f64, &.{ 1, 2, 41, 42 }, &storage);

    var invalid: [5]panels.Entry = @splat(.{ .index = 1, .weight = 2 });
    const csr: panels.Action = .{ .accumulate = .{ .offsets = &.{ 0, 4, 5 }, .entries = &invalid } };
    // Each independent maximum lane and the unrolled loop's tail must reject.
    for (&invalid) |*entry| {
        entry.index = 2;
        defer entry.index = 1;
        try std.testing.expectError(error.InvalidArgument, panels.apply(&ctx, panel, csr, &report));
        try std.testing.expectEqualDeep(before, report);
        try std.testing.expectEqualSlices(f64, &.{ 1, 2, 41, 42 }, &storage);
    }

    var overlap = panel;
    overlap.input = storage[1..3];
    const good: panels.Action = .{ .gather = &.{ one, one } };
    try std.testing.expectError(error.Aliasing, panels.apply(&ctx, overlap, good, &report));
    var mixed = panel;
    mixed.arithmetic = .fused_neighbors;
    try std.testing.expectError(error.InvalidArgument, panels.apply(&ctx, mixed, good, &report));

    const empty: panels.Panel = .{ .width = 1, .input = &.{}, .output = &.{}, .arithmetic = .separate };
    for ([_]panels.Action{ .{ .gather = &.{} }, .{ .accumulate = .{ .offsets = &.{0}, .entries = &.{} } } }) |action| {
        try panels.apply(&ctx, empty, action, &report);
        try std.testing.expectEqual(.not_submitted, report.provider.state);
    }
    try std.testing.expectError(error.ProviderRejected, panels.apply(&ctx, panel, good, &report));
    try std.testing.expectEqual(@as(i32, -73), report.provider.returned_status);
    try std.testing.expectEqual(.unchanged, report.output);
    try std.testing.expectEqual(@as(usize, 0), ctx.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), ctx.snapshot().resource_pins);
    try close(&ctx);
    try std.testing.expectError(error.ContextClosing, panels.apply(&ctx, panel, good, &report));
    try std.testing.expectEqual(.not_submitted, report.provider.state);
    try std.testing.expectEqualSlices(f64, &.{ 1, 2, 41, 42 }, &storage);
}

test "periodic stencil partitions y and preserves all three arithmetic policies" {
    var owner = try explicit.ConcurrentResources.init(std.testing.io, std.testing.allocator, 4096, 2);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport = .{};
    const diagonal = [_]f64{ -0.19, 0.23 };
    const coefficients = [_]f64{ 99, 0.2, 99, -0.3, 99, 0.7 };
    const correction = [_]f64{ 0.27, -0.19 };
    const input = [_]f64{ 0.42, -0.53, 0.64, 0.94, 0.81, 0.76 };
    const spec: panels.Stencil = .{
        .shape = .{ 1, 2, 1 },
        .order = 1,
        .offsets = .{ &.{ 0, 0 }, &.{ 1, 1, -1, -1 }, &.{ 0, 0 } },
        .diagonal = &diagonal,
        .coefficients = &coefficients,
        .correction = &correction,
        .divisor = 0.93,
    };
    var output: [6]f64 = undefined;
    for ([_]panels.Arithmetic{ .separate, .fused_neighbors, .fused }) |mode| {
        try panels.apply(&ctx, .{ .width = 3, .input = &input, .output = &output, .arithmetic = mode }, .{ .stencil = spec }, &report);
        try std.testing.expectEqual(@as(u64, 2), report.provider.callbacks_completed);
        for (output, 0..) |value, i| {
            const row = i / 3;
            var want = diagonal[row] * input[i];
            for ([_]usize{ i, i, (1 - row) * 3 + i % 3, (1 - row) * 3 + i % 3, i, i }, 0..) |source, tap| {
                want = sum(mode != .separate, coefficients[1 + 2 * (tap / 2)], input[source], want);
            }
            want = sum(mode == .fused, correction[row] / 0.93, input[i], want);
            try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(value)));
        }
    }
}

test "panel views cannot borrow the report or execution context" {
    var owner = explicit.SerialResources.init(std.testing.allocator, 4096);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport align(16) = .{};
    report.provider.returned_status = -42;
    const report_values: [*]f64 = @ptrCast(&report);
    const input = [_]f64{3};
    var result = [_]f64{7};
    var p: panels.Panel = .{ .width = 1, .input = &input, .output = &result, .arithmetic = .separate };
    const one = try panels.IndexedRow.init(&.{0}, &.{5});
    const action: panels.Action = .{ .gather = &.{one} };
    p.output = report_values[0..1];
    try std.testing.expectError(error.Aliasing, panels.apply(&ctx, p, action, &report));
    p.output = &result;
    var row = one;
    row.weights = @ptrCast(&report);
    try std.testing.expectError(error.Aliasing, panels.apply(&ctx, p, .{ .gather = &.{row} }, &report));
    row = one;
    row.indices = @ptrCast(&ctx);
    try std.testing.expectError(error.Aliasing, panels.apply(&ctx, p, .{ .gather = &.{row} }, &report));
    try std.testing.expectEqual(@as(i32, -42), report.provider.returned_status);
    try std.testing.expectEqual(@as(f64, 7), result[0]);
    try panels.apply(&ctx, p, action, &report);
    try std.testing.expectEqual(@as(f64, 15), result[0]);
}
