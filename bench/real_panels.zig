// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const explicit = @import("zynum").explicit;
const panels = explicit.real_panels;
const Action = enum { gather, accumulate, stencil, @"prepared-accumulate" };
const Selection = enum { all, gather, accumulate, stencil, @"prepared-accumulate" };
const Locality = enum { nearby, scattered };
const Config = struct {
    shape: [3]usize = @splat(16),
    width: ?usize = null,
    samples: usize = 21,
    verify_only: bool = false,
    action: Selection = .all,
    terms: usize = 12,
    shared_rows: usize = 1,
    order: usize = 5,
    locality: Locality = .nearby,
    arithmetic: panels.Arithmetic = .fused,
    threads: usize = 1,
};

fn positive(value: []const u8) !usize {
    for (value) |byte| if (!std.ascii.isDigit(byte)) return error.InvalidBenchmarkArguments;
    const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidBenchmarkArguments;
    if (n == 0) return error.InvalidBenchmarkArguments;
    return n;
}

fn option(comptime T: type, value: []const u8) !T {
    return std.meta.stringToEnum(T, value) orelse error.InvalidBenchmarkArguments;
}

fn parse(args: *std.process.Args.Iterator) !Config {
    var config: Config = .{};
    var sampling = false;
    var shape_selected = false;
    while (args.next()) |flag| {
        if (std.mem.eql(u8, flag, "--verify-only")) {
            config.verify_only = true;
            continue;
        }
        const value = args.next() orelse return error.InvalidBenchmarkArguments;
        if (std.mem.eql(u8, flag, "--edge")) {
            if (shape_selected) return error.InvalidBenchmarkArguments;
            shape_selected = true;
            config.shape = @splat(try positive(value));
        } else if (std.mem.eql(u8, flag, "--shape")) {
            if (shape_selected) return error.InvalidBenchmarkArguments;
            shape_selected = true;
            var dims = std.mem.splitScalar(u8, value, ':');
            for (&config.shape) |*dim| dim.* = try positive(dims.next() orelse return error.InvalidBenchmarkArguments);
            if (dims.next() != null) return error.InvalidBenchmarkArguments;
        } else if (std.mem.eql(u8, flag, "--width")) {
            config.width = try positive(value);
        } else if (std.mem.eql(u8, flag, "--samples")) {
            sampling = true;
            config.samples = try positive(value);
        } else if (std.mem.eql(u8, flag, "--terms")) {
            config.terms = try positive(value);
        } else if (std.mem.eql(u8, flag, "--shared-rows")) {
            if (config.shared_rows != 1) return error.InvalidBenchmarkArguments;
            const group = try positive(value);
            if (group < 2) return error.InvalidBenchmarkArguments;
            config.shared_rows = group;
        } else if (std.mem.eql(u8, flag, "--order")) {
            config.order = try positive(value);
        } else if (std.mem.eql(u8, flag, "--threads")) {
            config.threads = try positive(value);
        } else if (std.mem.eql(u8, flag, "--action")) {
            config.action = try option(Selection, value);
        } else if (std.mem.eql(u8, flag, "--locality")) {
            config.locality = try option(Locality, value);
        } else if (std.mem.eql(u8, flag, "--arithmetic")) {
            config.arithmetic = try option(panels.Arithmetic, value);
        } else return error.InvalidBenchmarkArguments;
    }
    if (config.verify_only and sampling or config.order > 9 or
        (config.arithmetic == .fused_neighbors and config.action != .stencil) or
        (config.shared_rows != 1 and (config.action == .all or config.action == .stencil)))
        return error.InvalidBenchmarkArguments;
    return config;
}

fn mixed(i: usize) u64 {
    var x = @as(u64, @intCast(i)) +% 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)) *% 0xbf58_476d_1ce4_e5b9;
    x = (x ^ (x >> 27)) *% 0x94d0_49bb_1331_11eb;
    return x ^ (x >> 31);
}

fn fixtureValue(i: usize, salt: usize) f64 {
    return @as(f64, @floatFromInt(@as(i32, @intCast(mixed(i +% salt) % 401)) - 200)) / 197.0;
}

fn termIndex(config: Config, rows: usize, row: usize, term: usize) usize {
    const group_start = row - row % config.shared_rows;
    return switch (config.locality) {
        .nearby => (group_start + term % rows) % rows,
        .scattered => @intCast(mixed(group_start *% config.terms +% term) % rows),
    };
}

fn fillIndexed(allocator: std.mem.Allocator, config: Config, kind: Action, rows: usize) !panels.Action {
    const count = try std.math.mul(usize, rows, config.terms);
    if (kind == .gather) {
        const groups = 1 + (rows - 1) / config.shared_rows;
        const indices = try allocator.alloc(i64, try std.math.mul(usize, groups, config.terms));
        const weights = try allocator.alloc(f64, count);
        const list = try allocator.alloc(panels.IndexedRow, rows);
        for (list, 0..) |*row, i| {
            const group_base = i / config.shared_rows * config.terms;
            const row_indices = indices[group_base..][0..config.terms];
            if (i % config.shared_rows == 0) {
                for (row_indices, 0..) |*index, term| index.* = @intCast(termIndex(config, rows, i, term));
            }
            const base = i * config.terms;
            const row_weights = weights[base..][0..config.terms];
            for (row_weights, 0..) |*weight, term| weight.* = fixtureValue(base + term, 23);
            row.* = try panels.IndexedRow.init(row_indices, row_weights);
        }
        return .{ .gather = list };
    }
    const offsets = try allocator.alloc(u64, try std.math.add(usize, rows, 1));
    const entries = try allocator.alloc(panels.Entry, count);
    for (offsets, 0..) |*offset, i| offset.* = @intCast(i * config.terms);
    for (entries, 0..) |*entry, i| {
        entry.* = .{ .index = @intCast(termIndex(config, rows, i / config.terms, i % config.terms)), .weight = fixtureValue(i, 23) };
    }
    return .{ .accumulate = .{ .offsets = offsets, .entries = entries } };
}

fn fillStencil(allocator: std.mem.Allocator, config: Config, rows: usize) !panels.Action {
    const diagonal = try allocator.alloc(f64, rows);
    const correction = try allocator.alloc(f64, rows);
    const coefficients = try allocator.alloc(f64, 3 * (config.order + 1));
    for (diagonal, correction, 0..) |*d, *c, i| {
        d.* = fixtureValue(i, 117);
        c.* = fixtureValue(i, 293);
    }
    for (coefficients, 0..) |*c, i| c.* = fixtureValue(i, 23);
    const strides = [3]usize{ 1, config.shape[0], config.shape[0] * config.shape[1] };
    var offsets: [3][]const i64 = undefined;
    for (config.shape, strides, &offsets) |dim, stride, *offset| {
        const list = try allocator.alloc(i64, try std.math.mul(usize, dim, 2 * config.order));
        const n: i64 = @intCast(dim);
        for (0..dim) |i| {
            const coordinate: i64 = @intCast(i);
            for (1..config.order + 1) |distance| {
                const d: i64 = @intCast(distance);
                const j = 2 * (i * config.order + distance - 1);
                list[j] = (@mod(coordinate + d, n) - coordinate) * @as(i64, @intCast(stride));
                list[j + 1] = (@mod(coordinate - d, n) - coordinate) * @as(i64, @intCast(stride));
            }
        }
        offset.* = list;
    }
    return .{ .stencil = .{
        .shape = config.shape,
        .order = config.order,
        .offsets = offsets,
        .diagonal = diagonal,
        .coefficients = coefficients,
        .correction = correction,
        .divisor = 1.125,
    } };
}

fn add(fused: bool, weight: f64, source: f64, acc: f64) f64 {
    @setFloatMode(.strict);
    return if (fused) @mulAdd(f64, weight, source, acc) else acc + weight * source;
}

fn reference(config: Config, action: panels.Action, rows: usize, width: usize, input: []const f64, expected: []f64) void {
    @setFloatMode(.strict);
    const fused = config.arithmetic != .separate;
    for (expected, 0..) |*out, element| {
        const row = element / width;
        const lane = element % width;
        var acc: f64 = if (action == .accumulate) fixtureValue(element, 47) else 0;
        if (action == .stencil) {
            const spec = action.stencil;
            acc = spec.diagonal[row] * input[element];
            var stride: usize = 1;
            for (spec.shape, 0..) |n, axis| {
                const coord = (row / stride) % n;
                const origin = row - coord * stride;
                for (1..spec.order + 1) |distance| {
                    const tap = distance % n;
                    const weight = spec.coefficients[axis * (spec.order + 1) + distance];
                    const plus = origin + ((coord + tap) % n) * stride;
                    const minus = origin + ((coord + n - tap) % n) * stride;
                    acc = add(fused, weight, input[plus * width + lane], acc);
                    acc = add(fused, weight, input[minus * width + lane], acc);
                }
                stride *= n;
            }
            acc = add(config.arithmetic == .fused, spec.correction[row] / spec.divisor, input[element], acc);
        } else {
            for (0..config.terms) |term| {
                const source = termIndex(config, rows, row, term);
                acc = add(fused, fixtureValue(row * config.terms + term, 23), input[source * width + lane], acc);
            }
        }
        out.* = acc;
    }
}

fn toFloat(n: anytype) f64 {
    return @floatFromInt(n);
}

fn csv(writer: *std.Io.Writer, config: Config, kind: Action, width: usize, tag: []const u8, sample: usize, ns: f64, updates: f64, callbacks: u64, hash: u64, retained_bytes: ?usize) !void {
    var label: [48]u8 = undefined;
    const locality = if (kind == .stencil)
        "periodic"
    else if (config.shared_rows == 1)
        @tagName(config.locality)
    else
        try std.fmt.bufPrint(&label, "{s}-shared-{d}", .{ @tagName(config.locality), config.shared_rows });
    try writer.print("{s},{d},{d},{d},{d},{d},{d},{s},{s},{d},{d},{s},{d},{d:.1},{d:.3},{x}", .{
        @tagName(kind),                            config.shape[0], config.shape[1],                        config.shape[2], width,     if (kind == .stencil) @as(usize, 0) else config.terms,
        if (kind == .stencil) config.order else 0, locality,        @tagName(config.arithmetic),            config.threads,  callbacks, tag,
        sample,                                    ns,              if (ns == 0) 0 else updates * 1e9 / ns, hash,
    });
    if (retained_bytes) |n| try writer.print(",{d}", .{n});
    try writer.writeByte('\n');
}

fn runCase(gpa: std.mem.Allocator, io: std.Io, writer: *std.Io.Writer, context: *explicit.Context, scratch_owner: *const explicit.SerialResources, config: Config, kind: Action, width: usize) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const allocator = arena.allocator();
    const plane = try std.math.mul(usize, config.shape[0], config.shape[1]);
    const rows = try std.math.mul(usize, plane, config.shape[2]);
    if (rows < config.shared_rows) return error.InvalidBenchmarkArguments;
    const elements = try std.math.mul(usize, rows, width);
    // Leaves room for byte extents and signed periodic coordinate arithmetic.
    _ = try std.math.mul(usize, elements, @sizeOf(f64));
    if (elements > std.math.maxInt(i64) / @sizeOf(f64)) return error.Overflow;
    const input = try allocator.alloc(f64, elements);
    const output = try allocator.alloc(f64, elements);
    const expected = try allocator.alloc(f64, elements);
    for (input, 0..) |*x, i| x.* = fixtureValue(i, 101);
    const action = if (kind == .stencil) try fillStencil(allocator, config, rows) else try fillIndexed(allocator, config, kind, rows);
    reference(config, action, rows, width, input, expected);
    const bytes = std.mem.sliceAsBytes(expected);
    const hash = std.hash.Wyhash.hash(0, bytes);
    const updates = toFloat(elements) * toFloat(if (kind == .stencil) 6 * config.order else config.terms);
    const samples = try allocator.alloc(i96, if (config.verify_only) 0 else config.samples);
    const panel: panels.Panel = .{ .width = width, .input = input, .output = output, .arithmetic = config.arithmetic };
    var report: explicit.CallReport = .{};
    var prepare_ns: i96 = 0;
    var retained_bytes: ?usize = null;
    const prepared = if (kind == .@"prepared-accumulate") prepare: {
        const before = scratch_owner.scratch_live;
        const start = if (config.verify_only) 0 else std.Io.Clock.awake.now(io).nanoseconds;
        const handle = try panels.prepareRows(context, rows, action.accumulate, &report);
        if (!config.verify_only) prepare_ns = std.Io.Clock.awake.now(io).nanoseconds - start;
        retained_bytes = scratch_owner.scratch_live - before;
        break :prepare handle;
    } else null;
    defer if (prepared) |handle| {
        var release_report: explicit.CallReport = .{};
        panels.releaseRows(context, handle, &release_report) catch @panic("benchmark could not release prepared rows");
    };
    if (prepared != null and !config.verify_only and prepare_ns <= 0) return error.InvalidClockSample;
    const iterations = try std.math.add(usize, samples.len, 1);
    for (0..iterations) |sample| {
        if (action == .accumulate) {
            for (output, 0..) |*out, i| out.* = fixtureValue(i, 47);
        } else {
            @memset(output, std.math.nan(f64));
        }
        const start = if (sample != 0) std.Io.Clock.awake.now(io).nanoseconds else 0;
        if (prepared) |handle| {
            try panels.accumulatePrepared(context, panel, handle, &report);
        } else {
            try panels.apply(context, panel, action, &report);
        }
        const elapsed = if (sample != 0) std.Io.Clock.awake.now(io).nanoseconds - start else 0;
        if (report.output != .complete or report.provider.callbacks_completed == 0) return error.IncompletePanel;
        if (sample == 0 or sample == samples.len) {
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(output), bytes)) return error.PanelReferenceMismatch;
        }
        if (sample != 0) {
            if (elapsed <= 0) return error.InvalidClockSample;
            samples[sample - 1] = elapsed;
        }
    }
    if (config.verify_only) {
        try csv(writer, config, kind, width, "verify", 0, 0, updates, report.provider.callbacks_completed, hash, retained_bytes);
        return;
    }
    if (prepared != null) try csv(writer, config, kind, width, "prepare", 0, toFloat(prepare_ns), 0, 0, hash, retained_bytes);
    for (samples, 1..) |elapsed, i| try csv(writer, config, kind, width, "sample", i, toFloat(elapsed), updates, report.provider.callbacks_completed, hash, retained_bytes);
    std.mem.sort(i96, samples, {}, std.sort.asc(i96));
    const n = samples.len;
    const median = (toFloat(samples[(n - 1) / 2]) + toFloat(samples[n / 2])) / 2;
    try csv(writer, config, kind, width, "median", 0, median, updates, report.provider.callbacks_completed, hash, retained_bytes);
    try csv(writer, config, kind, width, "p95", 0, toFloat(samples[n - n / 20 - 1]), updates, report.provider.callbacks_completed, hash, retained_bytes);
}

pub fn main(init: std.process.Init) !void {
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer args.deinit();
    _ = args.next();
    const config = try parse(&args);
    const use_prepared = config.action == .@"prepared-accumulate";
    // The pinned snapshot and the transient task batch share this budget.
    const scratch_limit: usize = if (use_prepared) std.math.maxInt(usize) else 4096;
    var serial = explicit.SerialResources.init(init.gpa, scratch_limit);
    var concurrent: explicit.ConcurrentResources = undefined;
    var context = if (config.threads == 1) serial.initContext() else ctx: {
        concurrent = try explicit.ConcurrentResources.init(init.io, init.gpa, scratch_limit, config.threads);
        break :ctx concurrent.initContext();
    };
    const scratch_owner = if (config.threads == 1) &serial else &concurrent.serial;
    defer {
        var report: explicit.CallReport = .{};
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("benchmark context did not close");
    }

    var buffer: [4096]u8 = undefined;
    var output = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    const writer = &output.interface;
    try writer.writeAll("action,nx,ny,nz,width,terms,order,locality,arithmetic,threads,callbacks,kind,sample,elapsed_ns,updates_per_second,reference_hash");
    if (use_prepared) try writer.writeAll(",retained_bytes");
    try writer.writeByte('\n');
    const widths: []const usize = if (config.width) |width| &.{width} else &.{ 24, 33, 35 };
    for (widths) |width| {
        for (std.enums.values(Action)) |kind| {
            if ((config.action == .all and kind != .@"prepared-accumulate") or
                std.mem.eql(u8, @tagName(config.action), @tagName(kind)))
            {
                try runCase(init.gpa, init.io, writer, &context, scratch_owner, config, kind, width);
            }
        }
    }
    try output.flush();
}
