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

test "concurrent gather preserves ordered sums across unequal shared row groups" {
    var owner = try explicit.ConcurrentResources.init(std.testing.io, std.testing.allocator, 4096, 2);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;

    // The first six rows and the last four each have twelve terms in
    // total. The second group is too short for the wide gather kernel.
    const width = 33;
    const indices = [_]i64{ 0, 1, 2 };
    const delta = 0x1p-27;
    var rows: [10]panels.IndexedRow = undefined;
    @memset(rows[0..6], try panels.IndexedRow.init(indices[0..2], &.{ 1, 1 - delta }));
    @memset(rows[6..], try panels.IndexedRow.init(&indices, &.{ 1, 1 - delta, -2 }));
    var input: [3 * width]f64 = undefined;
    for (0..width) |j| {
        input[j] = -1;
        input[width + j] = 1 + delta;
        input[2 * width + j] = if (j == 0) -0.0 else @floatFromInt(j);
    }
    var output: [rows.len * width]f64 = undefined;
    const action: panels.Action = .{ .gather = &rows };
    for ([_]panels.Arithmetic{ .separate, .fused }) |mode| {
        @memset(&output, std.math.nan(f64));
        var report: explicit.CallReport = .{};
        const panel: panels.Panel = .{ .width = width, .input = &input, .output = &output, .arithmetic = mode };
        try panels.apply(&ctx, panel, action, &report);
        try std.testing.expectEqual(@as(u64, 2), report.provider.callbacks_completed);
        try expectOrdered(panel, action, &.{});
    }
}

test "prepared scatter replays copied rows at arbitrary widths across group boundaries" {
    var owner = try explicit.ConcurrentResources.init(std.testing.io, std.testing.allocator, 64 * 1024, 2);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport = .{};
    // A task boundary falls inside the first group. Preserve the two
    // contributions from index 1, the empty row, and the reordered group.
    const offsets = [_]u64{ 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 55, 60, 65 };
    const row_count = offsets.len - 1;
    const delta = 0x1p-27;
    var entries: [65]panels.Entry = undefined;
    for (0..13) |i| {
        const block = entries[5 * i ..][0..5];
        const k: f64 = @floatFromInt(i + 1);
        block.* = .{
            .{ .index = 1, .weight = 1 - delta },
            .{ .index = 0, .weight = k },
            .{ .index = 2, .weight = -k },
            .{ .index = 1, .weight = -1 },
            .{ .index = 3, .weight = k * 0.125 },
        };
        if (i >= 11) std.mem.swap(panels.Entry, &block[1], &block[2]);
    }
    const original = entries;
    const plan = try panels.prepareRows(&ctx, 4, .{ .offsets = &offsets, .entries = &entries }, &report);
    defer panels.releaseRows(&ctx, plan, &report) catch unreachable;
    @memset(&entries, .{ .index = 4, .weight = std.math.nan(f64) });
    const reference: panels.Action = .{ .accumulate = .{ .offsets = &offsets, .entries = &original } };
    var input: [4 * 67]f64 = undefined;
    var initial: [row_count * 67]f64 = undefined;
    var output: [initial.len]f64 = undefined;
    for ([_]usize{ 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 67 }) |width| {
        for (0..width) |col| {
            input[col] = if (col % 3 == 0) 0x1p54 else @floatFromInt(col);
            input[width + col] = 1 + delta;
            input[2 * width + col] = if (col % 3 == 0) 0x1p54 else -0.5;
            input[3 * width + col] = @floatFromInt(width - col);
        }
        const dst = output[0 .. row_count * width];
        @memset(initial[0..dst.len], -1);
        @memset(initial[11 * width .. 12 * width], -0.0);
        for ([_]panels.Arithmetic{ .separate, .fused }) |mode| {
            @memcpy(dst, initial[0..dst.len]);
            const panel: panels.Panel = .{ .width = width, .input = input[0 .. 4 * width], .output = dst, .arithmetic = mode };
            try panels.accumulatePrepared(&ctx, panel, plan, &report);
            try std.testing.expectEqual(@as(u64, 2), report.provider.callbacks_completed);
            try expectOrdered(panel, reference, &initial);
        }
    }
}

test "prepared scatter validates the source before leasing and preserves empty rows" {
    var owner = explicit.SerialResources.init(std.testing.allocator, 4096);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport = .{};
    const entry = [_]panels.Entry{.{ .index = 0, .weight = 1 }};
    for ([_][]const u64{ &.{}, &.{ 1, 1 }, &.{ 0, 1, 0 }, &.{ 0, 2 }, &.{0} }) |offsets| {
        try std.testing.expectError(error.InvalidArgument, panels.prepareRows(&ctx, 1, .{ .offsets = offsets, .entries = &entry }, &report));
    }
    try std.testing.expectError(error.InvalidArgument, panels.prepareRows(&ctx, 0, .{ .offsets = &.{ 0, 1 }, .entries = &entry }, &report));
    try std.testing.expectError(error.ExtentOverflow, panels.prepareRows(&ctx, std.math.maxInt(usize), .{ .offsets = &.{0}, .entries = &.{} }, &report));
    try std.testing.expectEqual(@as(usize, 0), ctx.snapshot().resource_pins);
    const empty = try panels.prepareRows(&ctx, 0, .{ .offsets = &.{ 0, 0, 0 }, .entries = &.{} }, &report);
    defer panels.releaseRows(&ctx, empty, &report) catch unreachable;
    var dst = [_]f64{ -0.0, 1, -3, 2 };
    const before = dst;
    try panels.accumulatePrepared(&ctx, .{ .width = 2, .input = &.{}, .output = &dst, .arithmetic = .fused }, empty, &report);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&dst));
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

test "periodic rows preserve tap order across wraps, odd x tails and partial tiles" {
    try checkPeriodicRows(6);
    try checkPeriodicRows(9);
}

fn checkPeriodicRows(comptime order: usize) !void {
    @setFloatMode(.strict);
    var owner = try explicit.ConcurrentResources.init(std.testing.io, std.testing.allocator, 4096, 2);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    const shape = [3]usize{ 5, 5, 9 };
    const rows = shape[0] * shape[1] * shape[2];
    const taps = 2 * order;
    const divisor = 1.39;
    const strides = [_]usize{ 1, shape[0], shape[0] * shape[1] };
    var offsets: [3][9 * taps]i64 = undefined;
    var axes: [3][]const i64 = undefined;
    for (shape, strides, 0..) |dim, stride, axis| {
        for (0..dim) |coord| {
            for (0..taps) |i| {
                const d: i64 = @intCast(1 + i / 2);
                const value: i64 = @intCast(coord);
                const shifted = @mod(value + if (i % 2 == 0) d else -d, @as(i64, @intCast(dim)));
                offsets[axis][coord * taps + i] = (shifted - value) * @as(i64, @intCast(stride));
            }
        }
        axes[axis] = offsets[axis][0 .. dim * taps];
    }
    var diagonal: [rows]f64 = undefined;
    var correction: [rows]f64 = undefined;
    var coefficients: [3 * (order + 1)]f64 = undefined;
    for (&diagonal, &correction, 0..) |*d, *c, i| {
        d.* = @as(f64, @floatFromInt(i % 11)) / 13 - 0.44;
        c.* = @as(f64, @floatFromInt(i % 17)) / 19 - 0.32;
    }
    for (&coefficients, 0..) |*c, i| c.* = if (i % (order + 1) == 0) std.math.nan(f64) else @as(f64, @floatFromInt(i)) / 31 - 0.61;
    const spec: panels.Stencil = .{
        .shape = shape,
        .order = order,
        .offsets = axes,
        .diagonal = &diagonal,
        .coefficients = &coefficients,
        .correction = &correction,
        .divisor = divisor,
    };

    var input: [rows * 49]f64 = undefined;
    var output: [input.len + 1]f64 = undefined;
    for (&input, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 101)) / 97 - 0.73;
    for ([_]usize{ 2, 4, 5, 8, 11, 16, 17, 23, 24, 25, 32, 33, 37, 41, 48, 49 }) |width| {
        const length = rows * width;
        for ([_]panels.Arithmetic{ .separate, .fused_neighbors, .fused }) |mode| {
            @memset(&output, -911.0);
            var report: explicit.CallReport = .{};
            const panel: panels.Panel = .{ .width = width, .input = input[0..length], .output = output[0..length], .arithmetic = mode };
            try panels.apply(&ctx, panel, .{ .stencil = spec }, &report);
            try std.testing.expectEqual(@as(f64, -911.0), output[length]);
            for (panel.output, 0..) |actual, i| {
                const row = i / width;
                var want = diagonal[row] * input[i];
                for (shape, strides, 0..) |dim, stride, axis| {
                    const x = row / stride % dim;
                    const base = row - x * stride;
                    for (1..order + 1) |d| {
                        const factor = coefficients[axis * (order + 1) + d];
                        for ([_]usize{ (x + d) % dim, (x + dim - d % dim) % dim }) |other| {
                            const source = (base + other * stride) * width + i % width;
                            want = sum(mode != .separate, factor, input[source], want);
                        }
                    }
                }
                want = sum(mode == .fused, correction[row] / divisor, input[i], want);
                try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(actual)));
            }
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

test "public prepared stencil and scaled gather use copied rows and optional series" {
    var owner = explicit.SerialResources.init(std.testing.allocator, 16384);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport = .{};
    var indices = [_]i64{ 0, 1 };
    var weights = [_]f64{ 2, 3 };
    const row = try panels.IndexedRow.init(&indices, &weights);
    const gather = try panels.prepareGather(&ctx, 2, &.{row}, &report);
    defer panels.releaseRows(&ctx, gather, &report) catch unreachable;
    const scatter = try panels.prepareRows(&ctx, 1, .{
        .offsets = &.{ 0, 1, 2 },
        .entries = &.{ .{ .index = 0, .weight = 2 }, .{ .index = 0, .weight = -1 } },
    }, &report);
    defer panels.releaseRows(&ctx, scatter, &report) catch unreachable;
    indices[0] = 1;
    weights[0] = 17;
    var coefficients: [2]f64 = undefined;
    const input: [4]f64 = .{ 1, 2, 4, 5 };
    const gather_panel: panels.Panel = .{ .width = 2, .input = &input, .output = &coefficients, .arithmetic = .fused };
    try panels.gatherPrepared(&ctx, gather_panel, gather, &report);
    try std.testing.expectEqualSlices(f64, &.{ 14, 19 }, &coefficients);
    try panels.gatherScaledPrepared(&ctx, gather_panel, gather, &.{2}, &report);
    try std.testing.expectEqualSlices(f64, &.{ 28, 38 }, &coefficients);
    var output: [4]f64 = undefined;
    var series: [4]f64 = @splat(1);
    const spec: panels.Stencil = .{
        .shape = .{ 1, 2, 1 },
        .order = 1,
        .offsets = .{ &.{ 0, 0 }, &.{ 1, 1, -1, -1 }, &.{ 0, 0 } },
        .diagonal = &.{ 1, 1 },
        .coefficients = &.{ 0, 0, 0, 0, 0, 0 },
        .correction = &.{ 0, 0 },
        .divisor = 1,
    };
    const panel: panels.Panel = .{ .width = 2, .input = &input, .output = &output, .arithmetic = .fused_neighbors };
    try panels.stencilAccumulatePrepared(&ctx, panel, spec, scatter, &coefficients, null, &report);
    try std.testing.expectEqualSlices(f64, &.{ 57, 78, -24, -33 }, &output);
    try panels.stencilAccumulatePrepared(&ctx, panel, spec, scatter, &coefficients, .{
        .previous = &input,
        .series = &series,
        .weight = 0.5,
    }, &report);
    try std.testing.expectEqualSlices(f64, &.{ 113, 154, -52, -71 }, &output);
    try std.testing.expectEqualSlices(f64, &.{ 57.5, 78, -25, -34.5 }, &series);
    var rotated: [4]f64 = @splat(1);
    const terms = [_]panels.SeriesTerm{
        .{ .output = &series, .weight = -0.5, .imaginary = false },
        .{ .output = &rotated, .weight = 2, .imaginary = true },
    };
    try panels.stencilAccumulateSeriesPrepared(&ctx, panel, spec, scatter, &coefficients, &input, &terms, &report);
    try std.testing.expectEqualSlices(f64, &.{ 113, 154, -52, -71 }, &output);
    try std.testing.expectEqualSlices(f64, &.{ 1, 1, 1, 1 }, &series);
    try std.testing.expectEqualSlices(f64, &.{ -307, 227, 143, -103 }, &rotated);
    try std.testing.expectEqual(@as(u64, 1), report.provider.callbacks_completed);
}

fn checkPreparedProducts(context: *explicit.Context, workers: u64) !void {
    @setFloatMode(.strict);
    const shape = [3]usize{ 3, 2, 3 };
    const rows = shape[0] * shape[1] * shape[2];
    const strides = [_]usize{ 1, shape[0], shape[0] * shape[1] };
    const spec: panels.Stencil = .{
        .shape = shape,
        .order = 1,
        .offsets = .{ &.{ 1, 2, 1, -1, -2, -1 }, &.{ 3, 3, -3, -3 }, &.{ 6, 12, 6, -6, -12, -6 } },
        .diagonal = &@as([rows]f64, @splat(1)),
        .coefficients = &.{ 0, 0.5, 0, -0.25, 0, 0.125 },
        .correction = &@as([rows]f64, @splat(0.25)),
        .divisor = 0.5,
    };
    var offsets: [rows + 1]u64 = undefined;
    var entries: [2 * rows]panels.Entry = undefined;
    for (0..rows) |r| {
        offsets[r] = 2 * r;
        entries[2 * r] = .{ .index = r % 2, .weight = 0.5 };
        entries[2 * r + 1] = .{ .index = 1 - r % 2, .weight = -0.25 };
    }
    offsets[rows] = entries.len;
    var report: explicit.CallReport = .{};
    const handle = try panels.prepareRows(context, 2, .{ .offsets = &offsets, .entries = &entries }, &report);
    defer panels.releaseRows(context, handle, &report) catch unreachable;
    var current: [rows * 32]f64 = undefined;
    var previous: [rows * 32]f64 = undefined;
    var seed: [rows * 32]f64 = undefined;
    var coefficients: [2 * 32]f64 = undefined;
    var output: [rows * 32]f64 = undefined;
    var reference: [rows * 32]f64 = undefined;
    var products: [3 * 32 + 2]f64 = undefined;
    var expected: [3 * 32]f64 = undefined;
    for ([_]usize{ 4, 8, 16, 32 }) |width| {
        const n = rows * width;
        for (current[0..n], previous[0..n], seed[0..n], 0..) |*x, *old, *s, i| {
            x.* = (@as(f64, @floatFromInt(i % 13)) - 6) / 4;
            old.* = (@as(f64, @floatFromInt(i % 7)) - 3) / 2;
            s.* = (@as(f64, @floatFromInt(i % 17)) - 8) / 8;
        }
        for (coefficients[0 .. 2 * width], 0..) |*v, i|
            v.* = (@as(f64, @floatFromInt(i % 9)) - 4) / 2;

        // Independent scalar periodic coordinates and the original CSR
        // entries provide a small exact dyadic oracle for every reduction.
        for (reference[0..n], 0..) |*value, i| {
            const row = i / width;
            const lane = i % width;
            var action = current[i];
            for (shape, strides, 0..) |dim, stride, axis| {
                const coord = row / stride % dim;
                for ([_]usize{ (coord + 1) % dim, (coord + dim - 1) % dim }) |neighbor| {
                    const mapped = row - coord * stride + neighbor * stride;
                    action += spec.coefficients[2 * axis + 1] * current[mapped * width + lane];
                }
            }
            action += 0.5 * current[i];
            for (entries[2 * row ..][0..2]) |term|
                action += term.weight * coefficients[@as(usize, @intCast(term.index)) * width + lane];
            value.* = 2 * action - previous[i];
        }
        const panel: panels.Panel = .{
            .width = width,
            .input = current[0..n],
            .output = output[0..n],
            .arithmetic = .fused_neighbors,
        };
        for ([_]usize{ width, 3 * width }, [_]f64{ 0.5, -0.25 }) |length, weight| {
            @memset(expected[0..length], 0);
            for (0..rows) |r| {
                for (0..width) |lane| {
                    const i = r * width + lane;
                    const next = reference[i];
                    expected[lane] += (weight * seed[i]) * next;
                    if (length == 3 * width) {
                        expected[width + lane] += (weight * next) * current[i];
                        expected[2 * width + lane] += (weight * next) * next;
                    }
                }
            }
            inline for (.{ panels.stencilAccumulateProductsPrepared, panels.stencilAccumulateLineProductsPrepared }) |advance| {
                @memset(&output, -99);
                @memset(&products, -99);
                try advance(context, panel, spec, handle, coefficients[0 .. 2 * width], previous[0..n], seed[0..n], weight, products[1..][0..length], &report);
                try std.testing.expectEqual(.complete, report.output);
                try std.testing.expectEqual(.quiescent, report.provider.state);
                try std.testing.expectEqual(workers, report.provider.callbacks_completed);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(reference[0..n]), std.mem.sliceAsBytes(output[0..n]));
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected[0..length]), std.mem.sliceAsBytes(products[1..][0..length]));
                try std.testing.expectEqual(@as(f64, -99), products[0]);
                try std.testing.expectEqual(@as(f64, -99), products[length + 1]);
            }
        }
        if (width == 4) {
            @memset(&output, -99);
            @memset(&products, -99);
            const saved_report = report;
            const weights = coefficients[0 .. 2 * width];
            try std.testing.expectError(error.InvalidArgument, panels.stencilAccumulateProductsPrepared(context, panel, spec, handle, weights, previous[0..n], seed[0..n], 1, products[0 .. width - 1], &report));
            try std.testing.expectError(error.InvalidArgument, panels.stencilAccumulateProductsPrepared(context, panel, spec, handle, weights, previous[0..n], seed[0 .. n - 1], 1, products[0..width], &report));
            try std.testing.expectError(error.InvalidArgument, panels.stencilAccumulateProductsPrepared(context, panel, spec, handle, weights, previous[0 .. n - 1], seed[0..n], 1, products[0..width], &report));
            try std.testing.expectError(error.InvalidArgument, panels.stencilAccumulateProductsPrepared(context, panel, spec, handle, weights, previous[0..n], seed[0..n], std.math.inf(f64), products[0..width], &report));
            try std.testing.expectError(error.Aliasing, panels.stencilAccumulateProductsPrepared(context, panel, spec, handle, weights, previous[0..n], seed[0..n], 1, output[0..width], &report));
            try std.testing.expectError(error.Aliasing, panels.stencilAccumulateProductsPrepared(context, panel, spec, handle, weights, previous[0..n], output[0..n], 1, products[0..width], &report));
            try std.testing.expectError(error.Aliasing, panels.stencilAccumulateProductsPrepared(context, panel, spec, handle, weights, previous[0..n], seed[0..n], 1, seed[0..width], &report));
            try std.testing.expectEqualDeep(saved_report, report);
            for (output) |v| try std.testing.expectEqual(@as(f64, -99), v);
            for (products) |v| try std.testing.expectEqual(@as(f64, -99), v);
        }
    }
}

test "public prepared recurrence returns lane products under serial and concurrent resources" {
    {
        var owner = explicit.SerialResources.init(std.testing.allocator, 64 * 1024);
        var context = owner.initContext();
        defer close(&context) catch unreachable;
        try checkPreparedProducts(&context, 1);
    }
    {
        var owner = try explicit.ConcurrentResources.init(std.testing.io, std.testing.allocator, 64 * 1024, 2);
        var context = owner.initContext();
        defer close(&context) catch unreachable;
        try checkPreparedProducts(&context, 2);
    }
}

test "public order six prepared recurrence overwrites poison and retains nonfinite policy" {
    @setFloatMode(.strict);
    const nx = 14;
    const ny = 9;
    const nz = 2;
    const order = 6;
    const rows = nx * ny * nz;
    const coeff_rows = 16;
    var owner = try explicit.ConcurrentResources.init(std.testing.io, std.testing.allocator, 1024 * 1024, 2);
    var ctx = owner.initContext();
    defer close(&ctx) catch unreachable;
    var report: explicit.CallReport = .{};

    var offset_storage: [3][2 * order * nx]i64 = undefined;
    var offsets: [3][]const i64 = undefined;
    var stride: usize = 1;
    for ([_]usize{ nx, ny, nz }, 0..) |dim, axis| {
        const span = offset_storage[axis][0 .. 2 * order * dim];
        offsets[axis] = span;
        for (0..dim) |coordinate| {
            for (1..order + 1) |distance| {
                const d = distance % dim;
                const plus = (coordinate + d) % dim;
                const minus = (coordinate + dim - d) % dim;
                const i = coordinate * 2 * order + 2 * (distance - 1);
                span[i] = (@as(i64, @intCast(plus)) - @as(i64, @intCast(coordinate))) * @as(i64, @intCast(stride));
                span[i + 1] = (@as(i64, @intCast(minus)) - @as(i64, @intCast(coordinate))) * @as(i64, @intCast(stride));
            }
        }
        stride *= dim;
    }
    const diagonal: [rows]f64 = @splat(1);
    const correction: [rows]f64 = @splat(0);
    const stencil_weights: [3 * (order + 1)]f64 = @splat(0);
    const spec: panels.Stencil = .{
        .shape = .{ nx, ny, nz },
        .order = order,
        .offsets = offsets,
        .diagonal = &diagonal,
        .coefficients = &stencil_weights,
        .correction = &correction,
        .divisor = 1,
    };

    var ptr: [rows + 1]u64 = undefined;
    var entries: [rows * 8]panels.Entry = undefined;
    var cursor: usize = 0;
    for (0..rows) |r| {
        ptr[r] = cursor;
        if (r % 7 == 0) continue;
        const indices = switch ((r / 3) % 3) {
            0 => [_]u64{ 0, 1, 2, 3, 4, 5, 6, 7 },
            1 => [_]u64{ 8, 9, 10, 11, 12, 13, 14, 15 },
            else => [_]u64{ 5, 1, 5, 0, 7, 2, 7, 15 },
        };
        for (indices, 0..) |index, k| {
            entries[cursor] = .{
                .index = index,
                .weight = if (k == 0) 0.0 else (@as(f64, @floatFromInt((r + k) % 13)) - 6) / 8,
            };
            cursor += 1;
        }
    }
    ptr[rows] = cursor;
    const handle = try panels.prepareRows(&ctx, coeff_rows, .{ .offsets = &ptr, .entries = entries[0..cursor] }, &report);
    defer panels.releaseRows(&ctx, handle, &report) catch unreachable;

    const poison_bits: u64 = 0x7ff8000000000042;
    const poison: f64 = @bitCast(poison_bits);
    for ([_]usize{ 8, 16, 32 }) |width| {
        var input_raw: [rows * 32 + 2]f64 align(16) = undefined;
        var previous_raw: [rows * 32 + 2]f64 align(16) = undefined;
        var coeff_raw: [coeff_rows * 32 + 2]f64 align(16) = undefined;
        var output_raw: [rows * 32 + 2]f64 align(16) = undefined;
        var series_raw: [rows * 32 + 2]f64 align(16) = undefined;
        const input = input_raw[1..][0 .. rows * width];
        const previous = previous_raw[1..][0 .. rows * width];
        const coeff = coeff_raw[1..][0 .. coeff_rows * width];
        const output = output_raw[1..][0 .. rows * width];
        const series = series_raw[1..][0 .. rows * width];
        for (input, previous, 0..) |*x, *p, i| {
            // Positive exactly representable input ensures H_local == x
            // with zero neighbor weights and unit diagonal.
            x.* = 1.0 + @as(f64, @floatFromInt(i % 7)) / 8;
            p.* = switch (i % 17) {
                0 => -0.0,
                1 => std.math.inf(f64),
                2 => std.math.nan(f64),
                else => @as(f64, @floatFromInt(i % 11)) / 8,
            };
        }
        for (coeff, 0..) |*value, i| value.* = switch ((i % width) % 7) {
            0 => std.math.nan(f64),
            1 => std.math.inf(f64),
            2 => -std.math.inf(f64),
            3 => -0.0,
            4 => 0x1p-1074,
            else => @as(f64, @floatFromInt(i % 13)) / 8,
        };
        for ([_]panels.Arithmetic{ .separate, .fused_neighbors, .fused }) |arithmetic| {
            for ([_]?f64{ null, null, -0.0, -0.375 }, 0..) |weight, mode| {
                @memset(&output_raw, poison);
                @memset(&series_raw, poison);
                if (mode >= 2) @memset(series, 2.0);
                const panel: panels.Panel = .{ .width = width, .input = input, .output = output, .arithmetic = arithmetic };
                const step: panels.Step = .{ .previous = previous, .series = if (mode == 0) &.{} else series, .weight = weight };
                try panels.stencilAccumulatePrepared(&ctx, panel, spec, handle, coeff, step, &report);
                try std.testing.expectEqual(.complete, report.output);
                try std.testing.expectEqual(@as(u64, 2), report.provider.callbacks_completed);
                for (0..rows) |r| for (0..width) |j| {
                    const i = r * width + j;
                    var h = input[i];
                    for (entries[ptr[r]..ptr[r + 1]]) |entry|
                        h = sum(arithmetic == .fused, entry.weight, coeff[entry.index * width + j], h);
                    const want = 2.0 * h - previous[i];
                    if (std.math.isNan(want)) {
                        try std.testing.expect(std.math.isNan(output[i]));
                    } else {
                        try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(output[i])));
                    }
                    const want_series = switch (mode) {
                        0 => poison,
                        1 => want,
                        else => 2.0 + weight.? * want,
                    };
                    if (mode == 0) {
                        try std.testing.expectEqual(poison_bits, @as(u64, @bitCast(series[i])));
                    } else if (std.math.isNan(want_series)) {
                        try std.testing.expect(std.math.isNan(series[i]));
                    } else {
                        try std.testing.expectEqual(@as(u64, @bitCast(want_series)), @as(u64, @bitCast(series[i])));
                    }
                };
                for ([_]f64{ output_raw[0], output_raw[output.len + 1], series_raw[0], series_raw[series.len + 1] }) |guard|
                    try std.testing.expectEqual(poison_bits, @as(u64, @bitCast(guard)));
            }
        }

        const panel: panels.Panel = .{ .width = width, .input = input, .output = output, .arithmetic = .fused };
        @memset(&output_raw, poison);
        @memset(&series_raw, poison);
        try std.testing.expectError(error.Aliasing, panels.stencilAccumulatePrepared(&ctx, panel, spec, handle, coeff, .{ .previous = output }, &report));
        try std.testing.expectError(error.Aliasing, panels.stencilAccumulatePrepared(&ctx, panel, spec, handle, coeff, .{ .previous = previous, .series = output }, &report));
        try std.testing.expectError(error.InvalidArgument, panels.stencilAccumulatePrepared(&ctx, panel, spec, handle, coeff, .{ .previous = previous, .series = series, .weight = std.math.nan(f64) }, &report));
        for (output) |value| try std.testing.expectEqual(poison_bits, @as(u64, @bitCast(value)));
        for (series) |value| try std.testing.expectEqual(poison_bits, @as(u64, @bitCast(value)));
    }
}
