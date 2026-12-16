// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Public Zig GPU API benchmark. Timing includes host submission and
//! a synchronized completion, with fixtures and readback outside the window.
const std = @import("std");
const gpu = @import("zynum-gpu");

const max_samples = 200;
const marker = -713.25;

const Profile = enum { smoke, standard, large };
const Selection = enum {
    all,
    gemm,
    @"gemm-tn",
    @"gemm-nt",
    @"gemm-nt-split",
    fft,
    sparse,
    poisson,
    chebyshev,
    cholesky,
    eigen,

    fn transposedGemm(selection: Selection) bool {
        return switch (selection) {
            .@"gemm-tn", .@"gemm-nt", .@"gemm-nt-split" => true,
            else => false,
        };
    }
};
const Precision = enum { all, f32, f64 };

const Options = struct {
    profile: Profile = .standard,
    operation: Selection = .all,
    precision: Precision = .all,
    device: u32 = 0,
    memory_mib: u32 = 256,
    warmups: u32 = 3,
    samples: u32 = 21,
    repeats: u32 = 5,
    fp64_mma: bool = false,
    factorizations: bool = false,
    verify_only: bool = false,
    help: bool = false,
};

const usage =
    \\Usage
    \\  zig build bench-gpu -Doptimize=ReleaseFast -- [options]
    \\
    \\Options
    \\  --profile smoke|standard|large          (standard)
    \\  --operation all|gemm|fft|sparse|poisson|chebyshev|cholesky|eigen
    \\              gemm-tn|gemm-nt|gemm-nt-split (FP64 only, explicit selection)
    \\  --precision all|f32|f64                (all)
    \\  --device ORDINAL                       (0)
    \\  --memory-mib 1..4096                    (256)
    \\  --warmups 0..100                        (3)
    \\  --samples 1..200                        (21)
    \\  --repeats 1..200                        (5)
    \\  --fp64-mma                             add FP64 MMA GEMM cases
    \\  --factorizations                       include Cholesky and eigen with all
    \\  --verify-only                          validate one operation per case
    \\  --help
    \\
    \\CSV is written to standard output. Timing uses a host monotonic clock.
    \\
;

fn take(args: anytype) ![]const u8 {
    return args.next() orelse error.MissingOptionValue;
}

fn parseEnum(comptime E: type, args: anytype) !E {
    return std.meta.stringToEnum(E, try take(args)) orelse error.UnknownOptionValue;
}

fn parseBounded(args: anytype, low: u32, high: u32) !u32 {
    const value = std.fmt.parseInt(u32, try take(args), 10) catch return error.InvalidOptionValue;
    if (value < low or value > high) return error.OptionValueOutOfRange;
    return value;
}

fn parse(args: anytype) !Options {
    var result: Options = .{};
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help")) {
            result.help = true;
        } else if (std.mem.eql(u8, arg, "--verify-only")) {
            result.verify_only = true;
        } else if (std.mem.eql(u8, arg, "--fp64-mma")) {
            result.fp64_mma = true;
        } else if (std.mem.eql(u8, arg, "--factorizations")) {
            result.factorizations = true;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            result.profile = try parseEnum(Profile, args);
        } else if (std.mem.eql(u8, arg, "--operation")) {
            result.operation = try parseEnum(Selection, args);
        } else if (std.mem.eql(u8, arg, "--precision")) {
            result.precision = try parseEnum(Precision, args);
        } else if (std.mem.eql(u8, arg, "--device")) {
            result.device = try parseBounded(args, 0, std.math.maxInt(u32));
        } else if (std.mem.eql(u8, arg, "--memory-mib")) {
            result.memory_mib = try parseBounded(args, 1, 4096);
        } else if (std.mem.eql(u8, arg, "--warmups")) {
            result.warmups = try parseBounded(args, 0, 100);
        } else if (std.mem.eql(u8, arg, "--samples")) {
            result.samples = try parseBounded(args, 1, max_samples);
        } else if (std.mem.eql(u8, arg, "--repeats")) {
            result.repeats = try parseBounded(args, 1, 200);
        } else {
            std.debug.print("Unknown option '{s}'\n", .{arg});
            return error.UnknownOption;
        }
    }
    if (result.fp64_mma and (result.precision == .f32 or (result.operation != .all and result.operation != .gemm)))
        return error.Fp64MmaRequiresFp64Gemm;
    if (result.precision == .f32 and result.operation.transposedGemm()) return error.TransposedGemmRequiresFp64;
    if (result.factorizations and result.operation != .all) return error.FactorizationsFlagRequiresAll;
    return result;
}

const Case = struct {
    operation: []const u8,
    mode: []const u8,
    layout: []const u8,
    shape: [3]u32,
    batch: u32 = 1,
    nnz: u64 = 0,
    inputs: [4]u32 = @splat(0),
    unit: enum { flop, transform, point, element, matrix },
    work: u64,
};

const Context = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    device: *gpu.Device,
    options: Options,
};

fn samplePercentile(sorted: []const f64, percentage: usize) f64 {
    const rank = (sorted.len * percentage + 99) / 100;
    return sorted[rank - 1];
}

fn metadata(comptime T: type, ctx: Context, case: Case, record: []const u8) !void {
    const info = try ctx.device.info();
    const mib = ctx.options.memory_mib;
    try ctx.out.print("{s},{s},{s},{s},{s},{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{s},{d},", .{
        record,         @tagName(ctx.options.profile), case.operation,      @typeName(T),       case.mode,               case.layout,
        case.shape[0],  case.shape[1],                 case.shape[2],       case.batch,         case.nnz,                case.inputs[0],
        case.inputs[1], case.inputs[2],                case.inputs[3],      ctx.options.device, info.compute_capability, info.driver_version,
        mib,            info.bytes_in_use,             @tagName(case.unit), case.work,
    });
}

fn timed(comptime T: type, ctx: Context, case: Case, action: anytype) !void {
    try action.run(ctx.device);
    try ctx.device.synchronize();
    try action.check(ctx);
    if (ctx.options.verify_only) {
        try metadata(T, ctx, case, "verified");
        try ctx.out.writeAll("0,1,,,,,,\n");
        return;
    }

    const opts = ctx.options;
    for (0..opts.warmups) |_| {
        for (0..opts.repeats) |_| try action.run(ctx.device);
        try ctx.device.synchronize();
    }
    var raw: [max_samples]u64 = undefined;
    var latency: [max_samples]f64 = undefined;
    for (0..opts.samples) |i| {
        const begin = std.Io.Clock.awake.now(ctx.io).nanoseconds;
        for (0..opts.repeats) |_| try action.run(ctx.device);
        try ctx.device.synchronize();
        const end = std.Io.Clock.awake.now(ctx.io).nanoseconds;
        if (end <= begin) return error.InvalidTimingSample;
        raw[i] = std.math.cast(u64, end - begin) orelse return error.InvalidTimingSample;
        latency[i] = @as(f64, @floatFromInt(raw[i])) / @as(f64, @floatFromInt(opts.repeats));
    }
    try action.check(ctx);
    for (raw[0..opts.samples], latency[0..opts.samples], 1..) |ns, per_call, i| {
        try metadata(T, ctx, case, "sample");
        try ctx.out.print("{d},{d},{d},{d},{d:.3},,,\n", .{ opts.warmups, opts.repeats, i, ns, per_call });
    }
    const sorted = latency[0..opts.samples];
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    const median = samplePercentile(sorted, 50);
    const p95 = samplePercentile(sorted, 95);
    const rate = @as(f64, @floatFromInt(case.work)) * 1e9 / median;
    try metadata(T, ctx, case, "summary");
    try ctx.out.print("{d},{d},,,,{d:.3},{d:.3},{d:.3}\n", .{ opts.warmups, opts.repeats, median, p95, rate });
}

fn upload(d: *gpu.Device, comptime T: type, data: []const T) !gpu.Buffer(T) {
    const result = try d.alloc(T, data.len);
    errdefer d.free(result) catch {};
    try d.write(result, data);
    return result;
}

fn checkValue(given: anytype, expected: f64, maximum_relative_error: f64, where: []const u8, index: usize) !void {
    const actual: f64 = given;
    if (!std.math.isFinite(actual) or @abs(actual - expected) > maximum_relative_error * @max(1, @abs(expected))) {
        std.debug.print("{s} verification failed at element {d}, got {e}, expected {e}\n", .{ where, index, actual, expected });
        return error.NumericalVerificationFailed;
    }
}

fn checkPadding(given: anytype, goal: f64) !void {
    if (given != goal) return error.PaddingModified;
}

fn real(comptime T: type, n: anytype) T {
    return @floatFromInt(n);
}

fn tolerance(comptime T: type) f64 {
    return if (T == f32) 2e-5 else 1e-11;
}

fn rowFactors(i: usize) [2]f64 {
    return .{ real(f64, i % 11) - 5, real(f64, (i * 5) % 13) - 6 };
}
fn columnFactors(j: usize) [2]f64 {
    return .{ real(f64, j % 7) - 3, real(f64, (j * 3) % 17) - 8 };
}
fn innerFactors(k: usize) [2]f64 {
    return .{ real(f64, k % 9) - 4, real(f64, (k * 7) % 11) - 5 };
}
fn moments(depth: usize) [2][2]f64 {
    var result: [2][2]f64 = .{ @splat(0), @splat(0) };
    for (0..depth) |k| {
        const x = innerFactors(k);
        for (0..2) |i| for (0..2) |j| {
            result[i][j] += x[i] * x[j] / 256;
        };
    }
    return result;
}
fn gemmExpected(i: usize, j: usize, m: [2][2]f64) f64 {
    const a = rowFactors(i);
    const b = columnFactors(j);
    return a[0] * (m[0][0] * b[0] + m[0][1] * b[1]) +
        a[1] * (m[1][0] * b[0] + m[1][1] * b[1]);
}

const GemmLayout = @FieldType(gpu.blas.Gemm, "layout");

fn gemmInputs(comptime T: type, g: gpu.blas.Gemm, left: []T, right: []T) void {
    @memset(left, marker);
    @memset(right, marker);
    const lhs = g.layout.left(g.m, g.k);
    const rhs = g.layout.right(g.n, g.k);
    for (0..lhs.columns) |j| {
        for (0..lhs.rows) |i| {
            const a = rowFactors(if (g.layout == .tn) j else i);
            const f = innerFactors(if (g.layout == .tn) i else j);
            left[j * g.lda + i] = @floatCast((a[0] * f[0] + a[1] * f[1]) / 16);
        }
    }
    for (0..rhs.columns) |j| {
        for (0..rhs.rows) |i| {
            const b = columnFactors(if (g.layout == .nt) i else j);
            const f = innerFactors(if (g.layout == .nt) j else i);
            right[j * g.ldb + i] = @floatCast((b[0] * f[0] + b[1] * f[1]) / 16);
        }
    }
}

fn gemm(comptime T: type, ctx: Context, dims: [3]u32, padded: bool, layout: GemmLayout, mode: gpu.blas.Accumulation) !void {
    const m, const n, const k = dims;
    const lhs = layout.left(m, k);
    const rhs = layout.right(n, k);
    const g = gpu.blas.Gemm{
        .layout = layout,
        .m = m,
        .n = n,
        .k = k,
        .lda = lhs.rows + @as(u32, if (padded) 8 else 0),
        .ldb = rhs.rows + @as(u32, if (padded) 8 else 0),
        .ldc = m + @as(u32, if (padded) 7 else 0),
        .accumulation = mode,
    };
    const left = try ctx.alloc.alloc(T, @as(usize, g.lda) * lhs.columns);
    defer ctx.alloc.free(left);
    const right = try ctx.alloc.alloc(T, @as(usize, g.ldb) * rhs.columns);
    defer ctx.alloc.free(right);
    const output = try ctx.alloc.alloc(T, @as(usize, g.ldc) * n);
    defer ctx.alloc.free(output);
    gemmInputs(T, g, left, right);
    @memset(output, marker);
    for (0..n) |j| @memset(output[j * g.ldc ..][0..m], std.math.nan(T));

    const d = ctx.device;
    const a = try upload(d, T, left);
    defer d.free(a) catch {};
    const b = try upload(d, T, right);
    defer d.free(b) catch {};
    const c = try upload(d, T, output);
    defer d.free(c) catch {};
    const workspace = if (T == f64 and mode == .fp64_split)
        try d.alloc(T, try gpu.blas.gemmSplitWorkspaceLen(g))
    else
        null;
    defer if (workspace) |work| d.free(work) catch {};
    const Action = struct {
        arg: gpu.blas.Gemm,
        a: gpu.Buffer(T),
        b: gpu.Buffer(T),
        c: gpu.Buffer(T),
        workspace: ?gpu.Buffer(T),
        readback: []T,
        oracle: [2][2]f64,

        fn run(self: @This(), device: *gpu.Device) !void {
            if (T == f64) if (self.workspace) |work| {
                return gpu.blas.gemmSplit(device, self.arg, 1, self.a, self.b, 0, self.c, work);
            };
            try gpu.blas.gemm(T, device, self.arg, 1, self.a, self.b, 0, self.c);
        }
        fn check(self: @This(), runner: Context) !void {
            try runner.device.read(self.c, self.readback);
            for (0..self.arg.n) |j| for (0..self.arg.ldc) |i| {
                const at = j * self.arg.ldc + i;
                if (i < self.arg.m) {
                    try checkValue(self.readback[at], gemmExpected(i, j, self.oracle), tolerance(T), "GEMM", at);
                } else try checkPadding(self.readback[at], marker);
            };
        }
    };
    try timed(T, ctx, .{
        .operation = switch (layout) {
            .nn => "gemm",
            .tn => "gemm-tn",
            .nt => if (mode == .fp64_split) "gemm-nt-split" else "gemm-nt",
        },
        .mode = @tagName(mode),
        .layout = if (padded) "padded" else "packed",
        .shape = dims,
        .inputs = .{ g.lda, g.ldb, g.ldc, if (workspace) |work| @intCast(work.len) else 0 },
        .unit = .flop,
        .work = 2 * @as(u64, m) * n * k,
    }, Action{ .arg = g, .a = a, .b = b, .c = c, .workspace = workspace, .readback = output, .oracle = moments(k) });
}

const FftShape = struct { length: u32, batch: u32, padded: bool = false };

fn fftSignal(j: usize, b: usize, impulse_pos: usize) gpu.Complex(f64) {
    const a = real(f64, 1 + b % 17) / 8;
    const c = (real(f64, b % 13) - 6) / 16;
    const alternate: f64 = if (j % 2 == 0) c else -c;
    var out: gpu.Complex(f64) = switch (j % 4) {
        0 => .{ .re = a + alternate, .im = 0 },
        1 => .{ .re = alternate, .im = a },
        2 => .{ .re = -a + alternate, .im = 0 },
        else => .{ .re = alternate, .im = -a },
    };
    if (j == 0) out.re += 0.375;
    if (j == impulse_pos) out.im -= 0.625;
    return out;
}

fn fftExpected(k: usize, b: usize, n: u32, phase: gpu.Complex(f64)) gpu.Complex(f64) {
    const a = real(f64, 1 + b % 17) / 8;
    const c = (real(f64, b % 13) - 6) / 16;
    var re = 0.375 + 0.625 * phase.im;
    if (k == n / 4) re += real(f64, n) * a;
    if (k == n / 2) re += real(f64, n) * c;
    return .{ .re = re, .im = -0.625 * phase.re };
}

fn fft(comptime T: type, ctx: Context, shape: FftShape) !void {
    const C = gpu.Complex(T);
    const n = shape.length;
    const batches = shape.batch;
    const src_step: u32 = if (shape.padded) 2 else 1;
    const dst_step: u32 = if (shape.padded) 3 else 1;
    const src_dist = n * src_step + @as(u32, if (shape.padded) 5 else 0);
    const dst_dist = n * dst_step + @as(u32, if (shape.padded) 7 else 0);
    const sentinel: C = .{ .re = marker, .im = -marker };
    const src = try ctx.alloc.alloc(C, @as(usize, src_dist) * batches);
    defer ctx.alloc.free(src);
    const dst = try ctx.alloc.alloc(C, @as(usize, dst_dist) * batches);
    defer ctx.alloc.free(dst);
    const phases = try ctx.alloc.alloc(gpu.Complex(f64), n);
    defer ctx.alloc.free(phases);
    @memset(src, sentinel);
    @memset(dst, sentinel);
    const pulse = 1 + n / 7;
    for (0..batches) |b| for (0..n) |j| {
        const signal = fftSignal(j, b, pulse);
        src[b * src_dist + j * src_step] = .{ .re = @floatCast(signal.re), .im = @floatCast(signal.im) };
    };
    for (phases, 0..) |*w, k| {
        const angle = -std.math.tau * real(f64, (k * pulse) % n) / real(f64, n);
        w.* = .{ .re = @cos(angle), .im = @sin(angle) };
    }

    const d = ctx.device;
    const p = try gpu.fft.Plan(T).init(d, n);
    defer p.deinit(d) catch {};
    const x = try upload(d, C, src);
    defer d.free(x) catch {};
    const y = try upload(d, C, dst);
    defer d.free(y) catch {};
    const Action = struct {
        n: u32,
        config: gpu.fft.Transform,
        plan: gpu.fft.Plan(T),
        x: gpu.Buffer(C),
        y: gpu.Buffer(C),
        readback: []C,
        phases: []const gpu.Complex(f64),

        fn run(self: @This(), device: *gpu.Device) !void {
            try self.plan.execute(device, self.config, self.x, self.y);
        }
        fn check(self: @This(), runner: Context) !void {
            try runner.device.read(self.y, self.readback);
            const stride = self.config.output.stride;
            const dist = self.config.output.distance.?;
            const error_limit = if (T == f32) @as(f64, 3e-6) * real(f64, self.n) else @as(f64, 5e-13) * real(f64, self.n);
            for (0..self.config.batch) |b| for (0..dist) |column| {
                const at = b * dist + column;
                const freq = column / stride;
                const actual = self.readback[at];
                if (column % stride == 0 and freq < self.n) {
                    const expected = fftExpected(freq, b, self.n, self.phases[freq]);
                    if (freq == self.n / 4 or freq == self.n / 2) {
                        try checkValue(actual.re, expected.re, tolerance(T), "FFT real", at);
                    } else if (!std.math.isFinite(actual.re) or @abs(@as(f64, actual.re) - expected.re) > error_limit) {
                        std.debug.print("FFT real verification failed at element {d}\n", .{at});
                        return error.NumericalVerificationFailed;
                    }
                    if (!std.math.isFinite(actual.im) or @abs(@as(f64, actual.im) - expected.im) > error_limit) {
                        std.debug.print("FFT imaginary verification failed at element {d}\n", .{at});
                        return error.NumericalVerificationFailed;
                    }
                } else {
                    try checkPadding(actual.re, marker);
                    try checkPadding(actual.im, -marker);
                }
            };
        }
    };
    try timed(T, ctx, .{
        .operation = "fft",
        .mode = "forward",
        .layout = if (shape.padded) "strided" else "packed",
        .shape = .{ n, 0, 0 },
        .batch = batches,
        .inputs = .{ src_step, src_dist, dst_step, dst_dist },
        .unit = .transform,
        .work = batches,
    }, Action{
        .n = n,
        .config = .{
            .direction = .forward,
            .batch = batches,
            .input = .{ .stride = src_step, .distance = src_dist },
            .output = .{ .stride = dst_step, .distance = dst_dist },
        },
        .plan = p,
        .x = x,
        .y = y,
        .readback = dst,
        .phases = phases,
    });
}

const SparseShape = struct { rows: u32, columns: u32, degree: u32 };

fn rowLength(row: usize, degree: u32) usize {
    if (row % 29 == 0) return 0;
    if (row % 31 == 0) return 2 * degree;
    return 1 + ((row * 17) % degree);
}

fn sparse(comptime T: type, ctx: Context, shape: SparseShape) !void {
    const d = ctx.device;
    const offsets = try ctx.alloc.alloc(u32, @as(usize, shape.rows) + 1);
    defer ctx.alloc.free(offsets);
    offsets[0] = 0;
    for (0..shape.rows) |row|
        offsets[row + 1] = offsets[row] + @as(u32, @intCast(rowLength(row, shape.degree)));
    const columns = try ctx.alloc.alloc(u32, offsets[shape.rows]);
    defer ctx.alloc.free(columns);
    const values = try ctx.alloc.alloc(T, columns.len);
    defer ctx.alloc.free(values);
    for (0..shape.rows) |row| {
        const count = offsets[row + 1] - offsets[row];
        const start = (row * 17 + 3) % (shape.columns - count + 1);
        for (offsets[row]..offsets[row + 1], 0..) |at, j| {
            columns[at] = @intCast(start + j);
            values[at] = (real(T, (row * 13 + j * 11) % 19) - 9) / 8;
        }
    }

    const source = gpu.sparse.Csr(T){
        .columns = shape.columns,
        .row_offsets = offsets,
        .column_indices = columns,
        .values = values,
    };
    const plan = try gpu.sparse.Plan(T).init(d, source);
    defer plan.deinit(d) catch {};
    const dims = try plan.shape(d);
    if (dims.rows != shape.rows or dims.columns != shape.columns or dims.nonzeros != columns.len)
        return error.UnexpectedSparsePlan;
    for ([_]u32{ 1, 8 }) |rhs| try sparseApply(T, ctx, shape, source, plan, rhs);
}

fn sparseApply(comptime T: type, ctx: Context, shape: SparseShape, source: gpu.sparse.Csr(T), plan: gpu.sparse.Plan(T), rhs: u32) !void {
    const ldx = shape.columns + 3;
    const ldy = shape.rows + 5;
    const right = try ctx.alloc.alloc(T, @as(usize, rhs) * ldx);
    defer ctx.alloc.free(right);
    const output = try ctx.alloc.alloc(T, @as(usize, rhs) * ldy);
    defer ctx.alloc.free(output);
    const expected = try ctx.alloc.alloc(f64, @as(usize, rhs) * shape.rows);
    defer ctx.alloc.free(expected);
    @memset(right, marker);
    @memset(output, marker);
    for (0..rhs) |j| {
        for (0..shape.columns) |i| {
            right[j * ldx + i] = (real(T, (i * 13 + j * 7) % 21) - 10) / 16;
        }
        for (0..shape.rows) |i| {
            var sum: f64 = 0;
            for (source.row_offsets[i]..source.row_offsets[i + 1]) |p|
                sum += @as(f64, source.values[p]) * @as(f64, right[j * ldx + source.column_indices[p]]);
            expected[j * shape.rows + i] = sum;
        }
        @memset(output[j * ldy ..][0..shape.rows], std.math.nan(T));
    }
    const d = ctx.device;
    const x = try upload(d, T, right);
    defer d.free(x) catch {};
    const y = try upload(d, T, output);
    defer d.free(y) catch {};
    const Action = struct {
        shape: SparseShape,
        op: gpu.sparse.Product,
        plan: gpu.sparse.Plan(T),
        x: gpu.Buffer(T),
        y: gpu.Buffer(T),
        readback: []T,
        expected: []const f64,

        fn run(self: @This(), device: *gpu.Device) !void {
            try self.plan.multiply(device, self.op, 1, self.x, 0, self.y);
        }
        fn check(self: @This(), runner: Context) !void {
            try runner.device.read(self.y, self.readback);
            const leading = self.op.ldy.?;
            for (0..self.op.rhs) |j| for (0..leading) |i| {
                const at = j * leading + i;
                if (i < self.shape.rows) {
                    try checkValue(self.readback[at], self.expected[j * self.shape.rows + i], tolerance(T), "CSR", at);
                } else try checkPadding(self.readback[at], marker);
            };
        }
    };
    try timed(T, ctx, .{
        .operation = if (rhs == 1) "spmv" else "spmm",
        .mode = "csr_parallel",
        .layout = "padded",
        .shape = .{ shape.rows, shape.columns, rhs },
        .nnz = source.values.len,
        .inputs = .{ ldx, ldy, shape.degree, 0 },
        .unit = .flop,
        .work = 2 * @as(u64, source.values.len) * rhs,
    }, Action{
        .shape = shape,
        .op = .{ .rhs = rhs, .ldx = ldx, .ldy = ldy },
        .plan = plan,
        .x = x,
        .y = y,
        .readback = output,
        .expected = expected,
    });
}

fn wave(i: usize) f64 {
    return switch (i % 4) {
        0 => 1,
        2 => -1,
        else => 0,
    };
}

fn poisson(comptime T: type, ctx: Context, dims: [3]u32) !void {
    const C = gpu.Complex(T);
    const grid = gpu.poisson.Grid{ .lengths = dims, .spacing = .{ 1, 0.5, 2 } };
    const count = try grid.points();
    const rhs = try ctx.alloc.alloc(T, count);
    defer ctx.alloc.free(rhs);
    const expected = try ctx.alloc.alloc(f64, count);
    defer ctx.alloc.free(expected);
    const output = try ctx.alloc.alloc(T, count);
    defer ctx.alloc.free(output);
    const nx = dims[0];
    const ny = dims[1];
    for (rhs, expected, 0..) |*r, *v, i| {
        const x = wave(i % nx);
        const y = wave(i / nx % ny);
        const z = wave(i / (@as(usize, nx) * ny));
        v.* = x + y / 2 + z / 4;
        // Each quarter-wave eigenvalue is 2 / spacing². The constant
        // component exercises projection of the singular mean mode.
        r.* = @floatCast(2 * x + 4 * y + z / 8 + 3.5);
    }
    const d = ctx.device;
    const plan = try gpu.poisson.Plan(T).init(d, grid);
    defer plan.deinit(d) catch {};
    const f = try upload(d, T, rhs);
    defer d.free(f) catch {};
    const u = try d.alloc(T, count);
    defer d.free(u) catch {};
    const tmp = try d.alloc(C, 2 * count);
    defer d.free(tmp) catch {};
    const scratch = [2]gpu.Buffer(C){ try tmp.slice(0, count), try tmp.slice(count, 2 * count) };
    const Action = struct {
        plan: gpu.poisson.Plan(T),
        f: gpu.Buffer(T),
        u: gpu.Buffer(T),
        scratch: [2]gpu.Buffer(C),
        expected: []const f64,
        readback: []T,
        fn run(self: @This(), device: *gpu.Device) !void {
            try self.plan.solveIeee(device, self.f, self.u, self.scratch);
        }
        fn check(self: @This(), runner: Context) !void {
            try runner.device.read(self.u, self.readback);
            for (self.readback, self.expected, 0..) |actual, want, i|
                try checkValue(actual, want, tolerance(T), "Poisson", i);
        }
    };
    try timed(T, ctx, .{
        .operation = "poisson",
        .mode = "periodic_ieee",
        .layout = "x_fastest",
        .shape = dims,
        .unit = .point,
        .work = count,
    }, Action{
        .plan = plan,
        .f = f,
        .u = u,
        .scratch = scratch,
        .expected = expected,
        .readback = output,
    });
}

fn chebyshev(comptime T: type, ctx: Context, size: u32) !void {
    const coefficients = [_]T{ 0.375, -0.75, 0.25, 0.0625, -0.125, 0.25, 0.03125, 0.125, -0.25 };
    const d = ctx.device;
    const diagonal = try ctx.alloc.alloc(T, size);
    defer ctx.alloc.free(diagonal);
    const source = try ctx.alloc.alloc(T, size);
    defer ctx.alloc.free(source);
    const expected = try ctx.alloc.alloc(f64, size);
    defer ctx.alloc.free(expected);
    const output = try ctx.alloc.alloc(T, size);
    defer ctx.alloc.free(output);
    for (diagonal, source, expected, 0..) |*a, *x, *y, i| {
        a.* = (real(T, i % 65) - 32) / 32;
        x.* = (real(T, (i * 13) % 57) - 28) / 16;
        var sum: f64 = 0;
        const angle = std.math.acos(@as(f64, a.*));
        for (coefficients, 0..) |c, k| sum += @as(f64, c) * @cos(real(f64, k) * angle);
        y.* = sum * @as(f64, x.*);
    }

    const a = try upload(d, T, diagonal);
    defer d.free(a) catch {};
    const x = try upload(d, T, source);
    defer d.free(x) catch {};
    const y = try d.alloc(T, size);
    defer d.free(y) catch {};
    const tmp = try d.alloc(T, 3 * @as(usize, size));
    defer d.free(tmp) catch {};
    const work = [3]gpu.Buffer(T){
        try tmp.slice(0, size), try tmp.slice(size, 2 * size), try tmp.slice(2 * size, 3 * size),
    };
    const Action = struct {
        diagonal: gpu.patterns.Diagonal(T),
        c: []const T,
        x: gpu.Buffer(T),
        y: gpu.Buffer(T),
        work: [3]gpu.Buffer(T),
        expected: []const f64,
        readback: []T,
        fn run(self: @This(), device: *gpu.Device) !void {
            try gpu.patterns.chebyshev(T, device, self.diagonal, self.c, .{}, self.x, self.y, self.work);
        }
        fn check(self: @This(), runner: Context) !void {
            try runner.device.read(self.y, self.readback);
            for (self.readback, self.expected, 0..) |actual, want, i|
                try checkValue(actual, want, tolerance(T), "Chebyshev", i);
        }
    };
    try timed(T, ctx, .{
        .operation = "chebyshev",
        .mode = "diagonal_degree_8",
        .layout = "packed",
        .shape = .{ size, coefficients.len - 1, 0 },
        .unit = .element,
        .work = size,
    }, Action{ .diagonal = .{ .values = a }, .c = &coefficients, .x = x, .y = y, .work = work, .expected = expected, .readback = output });
}

const Factorization = enum { cholesky, eigen };

const MatrixShape = struct {
    order: u32,
    batch: u32,
    padded: bool = false,
};

fn matrixCases(profile: Profile) []const MatrixShape {
    return switch (profile) {
        .smoke => &.{
            .{ .order = 1, .batch = 3, .padded = true },
            .{ .order = 8, .batch = 17, .padded = true },
            .{ .order = 17, .batch = 7 },
            .{ .order = 32, .batch = 5, .padded = true },
        },
        .standard => &.{
            .{ .order = 8, .batch = 257, .padded = true },
            .{ .order = 16, .batch = 513 },
            .{ .order = 32, .batch = 257, .padded = true },
        },
        .large => &.{
            .{ .order = 8, .batch = 4096 },
            .{ .order = 16, .batch = 4096 },
            .{ .order = 32, .batch = 4096 },
        },
    };
}

const MatrixLayout = struct {
    order: u32,
    count: u32,
    lda: u32,
    ldz: u32,
    input_distance: u32,
    output_distance: u32,
    value_distance: u32,

    fn from(shape: MatrixShape) !MatrixLayout {
        const n = shape.order;
        if (n < 1 or n > gpu.lapack.max_order or shape.batch == 0) return error.InvalidMatrixBatch;
        const padding: u32 = if (shape.padded) 1 else 0;
        const lda = n + 2 * padding;
        const ldz = n + 3 * padding;
        return .{
            .order = n,
            .count = shape.batch,
            .lda = lda,
            .ldz = ldz,
            .input_distance = lda * n + 5 * padding,
            .output_distance = ldz * n + 7 * padding,
            .value_distance = n + 3 * padding,
        };
    }

    fn geometry(layout: MatrixLayout) gpu.lapack.MatrixBatch {
        return .{
            .n = layout.order,
            .count = layout.count,
            .input_ld = layout.lda,
            .output_ld = layout.ldz,
            .input_distance = layout.input_distance,
            .output_distance = layout.output_distance,
        };
    }

    fn elements(layout: MatrixLayout, distance: u32) !usize {
        return std.math.mul(usize, layout.count, distance);
    }
};

fn knownEigenvalue(batch: usize, index: usize) f64 {
    return 1 + @as(f64, @floatFromInt(batch % 19)) / 8 + @as(f64, @floatFromInt(index)) / 8;
}

fn diagonalValue(n: u32, batch: usize, i: usize) f64 {
    const permuted = if (batch % 2 == 0) n - 1 - i else (i + batch) % n;
    return knownEigenvalue(batch, permuted);
}

fn vectorSign(batch: usize, i: usize) f64 {
    return if (((i ^ (i >> 2) ^ batch) & 1) == 0) 1 else -1;
}

/// H D H with H = I - 2*u*uᵀ/n and every u[i] equal to ±1.
/// H is symmetric orthogonal. The reversed or rotated D deliberately
/// differs between batches, and the sorted spectrum is known independently.
fn matrixValue(n: u32, batch: usize, row: usize, col: usize) f64 {
    const d0 = knownEigenvalue(batch, 0);
    const d1 = knownEigenvalue(batch, n - 1);
    const size: f64 = @floatFromInt(n);
    const di = diagonalValue(n, batch, row);
    const dj = diagonalValue(n, batch, col);
    const factor = 2 / size;
    const update = vectorSign(batch, row) * vectorSign(batch, col) * (factor * ((d0 + d1) - (di + dj)));
    return (if (row == col) di else 0) + update;
}

fn makeMatrixFixture(comptime T: type, comptime op: Factorization, layout: MatrixLayout, input: []T) void {
    @memset(input, marker);
    for (0..layout.count) |b| for (0..layout.order) |j| {
        const col0 = b * layout.input_distance + j * layout.lda;
        for (j..layout.order) |i| {
            const val: T = @floatCast(matrixValue(layout.order, b, i, j));
            input[col0 + i] = val;
            if (i != j)
                input[b * layout.input_distance + i * layout.lda + j] = if (op == .cholesky) std.math.nan(T) else val;
        }
    };
}

fn validateLower(comptime T: type, layout: MatrixLayout, batch: usize, input: []const T, output: []const T) !void {
    const n = layout.order;
    const a0 = batch * layout.input_distance;
    const l0 = batch * layout.output_distance;
    const tol: f64 = if (T == f32) 4e-5 else 3e-12;
    for (0..n) |j| {
        const diag = output[l0 + j * layout.ldz + j];
        if (!(diag > 0) or !std.math.isFinite(diag)) return error.InvalidCholeskyDiagonal;
        for (j..n) |i| {
            var value: f64 = 0;
            for (0..j + 1) |k| value += @as(f64, output[l0 + k * layout.ldz + i]) * @as(f64, output[l0 + k * layout.ldz + j]);
            const at = a0 + j * layout.lda + i;
            try checkValue(value, input[at], tol, "Cholesky reconstruction", at);
        }
    }
}

fn validateEigen(comptime T: type, layout: MatrixLayout, batch: usize, input: []const T, vectors: []const T, values: []const T) !void {
    const n = layout.order;
    const a0 = batch * layout.input_distance;
    const v0 = batch * layout.output_distance;
    const w0 = batch * layout.value_distance;
    const tol: f64 = if (T == f32) 3e-4 else 8e-12;
    for (0..n) |j| {
        const lambda = values[w0 + j];
        try checkValue(lambda, knownEigenvalue(batch, j), tol, "sorted eigenvalue", w0 + j);
        if (j > 0 and lambda < values[w0 + j - 1]) return error.UnsortedEigenvalues;
        for (0..n) |i| {
            const at = v0 + j * layout.ldz + i;
            var transformed: f64 = 0;
            var gram: f64 = 0;
            for (0..n) |k| {
                const v = @as(f64, vectors[v0 + j * layout.ldz + k]);
                transformed += @as(f64, input[a0 + k * layout.lda + i]) * v;
                gram += @as(f64, vectors[v0 + i * layout.ldz + k]) * v;
            }
            try checkValue(transformed, @as(f64, lambda) * vectors[at], tol, "eigen residual", at);
            try checkValue(gram, if (i == j) @as(f64, 1) else 0, tol, "eigen orthogonality", at);
        }
    }
}

/// The matrices that fail return per-batch status codes and leave output
/// untouched. Expected-error diagnostics never enter a timing interval.
fn trialStatus(comptime op: Factorization, batch: usize, diagnostic: bool) u32 {
    if (!diagnostic or batch == 0) return gpu.lapack.status.success;
    if (batch == 2) return gpu.lapack.status.nonfinite;
    return if (op == .cholesky) 1 else gpu.lapack.status.asymmetric;
}

fn expectGpuRejection(outcome: anyerror!void, expected: anyerror) !void {
    if (outcome) |_| {
        std.debug.print("Factorization diagnostic accepted an invalid request\n", .{});
        return error.ExpectedGpuRejection;
    } else |err| {
        if (err != expected) {
            std.debug.print("Factorization diagnostic got {s}, expected {s}\n", .{ @errorName(err), @errorName(expected) });
            return error.UnexpectedGpuRejection;
        }
    }
}

fn factorization(comptime T: type, ctx: Context, comptime op: Factorization, shape: MatrixShape, diagnostic: bool) !void {
    const l = try MatrixLayout.from(shape);
    const input = try ctx.alloc.alloc(T, try l.elements(l.input_distance));
    defer ctx.alloc.free(input);
    const snapshot = try ctx.alloc.alloc(T, input.len);
    defer ctx.alloc.free(snapshot);
    const output = try ctx.alloc.alloc(T, try l.elements(l.output_distance));
    defer ctx.alloc.free(output);
    const values = try ctx.alloc.alloc(T, if (op == .eigen) try l.elements(l.value_distance) else 0);
    defer ctx.alloc.free(values);
    const status = try ctx.alloc.alloc(u32, l.count);
    defer ctx.alloc.free(status);
    makeMatrixFixture(T, op, l, input);
    if (diagnostic) {
        if (l.count != 3 or l.order < 2) return error.InvalidDiagnosticBatch;
        if (op == .cholesky) {
            input[l.input_distance] = -1;
        } else {
            input[l.input_distance + l.lda] += 0.5;
        }
        input[2 * l.input_distance] = std.math.inf(T);
    }
    @memset(output, marker);
    @memset(values, marker);
    @memset(status, std.math.maxInt(u32));
    const d = ctx.device;
    const a = try upload(d, T, input);
    defer d.free(a) catch {};
    const z = try upload(d, T, output);
    defer d.free(z) catch {};
    const info = try upload(d, u32, status);
    defer d.free(info) catch {};
    const w: ?gpu.Buffer(T) = if (op == .eigen) try upload(d, T, values) else null;
    defer if (w) |buffer| d.free(buffer) catch {};

    const Action = struct {
        layout: MatrixLayout,
        a: gpu.Buffer(T),
        z: gpu.Buffer(T),
        info: gpu.Buffer(u32),
        w: ?gpu.Buffer(T),
        input: []const T,
        snapshot: []T,
        output: []T,
        values: []T,
        statuses: []u32,
        diagnostic: bool,

        fn run(self: @This(), device: *gpu.Device) !void {
            if (op == .cholesky)
                return gpu.lapack.potrf(T, device, self.layout.geometry(), self.a, self.z, self.info);
            return gpu.eigensolver.syev(T, device, .{
                .matrix = self.layout.geometry(),
                .value_distance = self.layout.value_distance,
            }, self.a, self.w.?, self.z, self.info);
        }
        fn check(self: @This(), runner: Context) !void {
            const device = runner.device;
            try device.read(self.a, self.snapshot);
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(self.input), std.mem.sliceAsBytes(self.snapshot)))
                return error.FactorizationInputModified;
            try device.read(self.z, self.output);
            try device.read(self.info, self.statuses);
            if (op == .eigen) try device.read(self.w.?, self.values);
            const g = self.layout;
            const n = g.order;

            for (self.statuses, 0..) |status_code, batch| {
                const expected = trialStatus(op, batch, self.diagnostic);
                if (status_code != expected) {
                    std.debug.print("{s} status for matrix {d}, got {d}, expected {d}\n", .{ @tagName(op), batch, status_code, expected });
                    return error.UnexpectedFactorizationStatus;
                }

                const z0 = batch * g.output_distance;
                const w0 = batch * g.value_distance;
                if (status_code != gpu.lapack.status.success) {
                    for (self.output[z0..][0..g.output_distance]) |value| try checkPadding(value, marker);
                    if (op == .eigen) for (self.values[w0..][0..g.value_distance]) |value| try checkPadding(value, marker);
                    continue;
                }

                for (0..n) |col| {
                    const col0 = z0 + col * g.ldz;
                    for (self.output[col0 + n .. col0 + g.ldz]) |value| try checkPadding(value, marker);
                    if (op == .cholesky) for (self.output[col0..][0..col]) |value| try checkPadding(value, marker);
                }
                for (self.output[z0 + n * g.ldz .. z0 + g.output_distance]) |value| try checkPadding(value, marker);

                if (op == .cholesky) {
                    try validateLower(T, g, batch, self.input, self.output);
                } else {
                    for (self.values[w0 + n .. w0 + g.value_distance]) |value| try checkPadding(value, marker);
                    try validateEigen(T, g, batch, self.input, self.output, self.values);
                }
            }
        }
    };
    const action = Action{
        .layout = l,
        .a = a,
        .z = z,
        .info = info,
        .w = w,
        .input = input,
        .snapshot = snapshot,
        .output = output,
        .values = values,
        .statuses = status,
        .diagnostic = diagnostic,
    };
    if (diagnostic) {
        var undersized = l.geometry();
        undersized.n = gpu.lapack.max_order + 1;
        const short_status = try info.slice(0, l.count - 1);
        if (op == .cholesky) {
            try expectGpuRejection(gpu.lapack.potrf(T, d, undersized, a, z, info), error.InvalidShape);
            try expectGpuRejection(gpu.lapack.potrf(T, d, l.geometry(), a, z, short_status), error.BufferTooSmall);
        } else {
            try expectGpuRejection(gpu.eigensolver.syev(T, d, .{ .matrix = undersized }, a, w.?, z, info), error.InvalidShape);
            const e = gpu.eigensolver.SymmetricEigen{ .matrix = l.geometry(), .value_distance = l.value_distance };
            try expectGpuRejection(gpu.eigensolver.syev(T, d, e, a, w.?, z, short_status), error.BufferTooSmall);
        }
        try action.run(d);
        try d.synchronize();
        return action.check(ctx);
    }

    try timed(T, ctx, .{
        .operation = @tagName(op),
        .mode = if (op == .cholesky) "lower_potrf" else "symmetric_syev",
        .layout = if (shape.padded) "padded" else "packed",
        .shape = .{ l.order, 0, 0 },
        .batch = l.count,
        .unit = .matrix,
        .work = l.count,
        .inputs = .{ l.lda, l.ldz, l.input_distance, l.output_distance },
    }, action);
}

const Cases = struct {
    square: [3]u32,
    rectangle: [3]u32,
    transforms: [2]FftShape,
    sparse: SparseShape,
    grid: [3]u32,
    polynomial: u32,

    fn select(profile: Profile) Cases {
        return switch (profile) {
            .smoke => .{
                .square = .{ 64, 64, 64 },
                .rectangle = .{ 37, 61, 43 },
                .transforms = .{ .{ .length = 64, .batch = 7, .padded = true }, .{ .length = 512, .batch = 7 } },
                .sparse = .{ .rows = 97, .columns = 113, .degree = 7 },
                .grid = .{ 8, 8, 8 },
                .polynomial = 257,
            },
            .standard => .{
                .square = .{ 512, 512, 512 },
                .rectangle = .{ 384, 544, 320 },
                .transforms = .{ .{ .length = 512, .batch = 129, .padded = true }, .{ .length = 1024, .batch = 1024 } },
                .sparse = .{ .rows = 8192, .columns = 8197, .degree = 19 },
                .grid = .{ 32, 32, 16 },
                .polynomial = 65536,
            },
            .large => .{
                .square = .{ 2048, 2048, 2048 },
                .rectangle = .{ 1024, 1568, 768 },
                .transforms = .{ .{ .length = 512, .batch = 4096 }, .{ .length = 1024, .batch = 4096 } },
                .sparse = .{ .rows = 65536, .columns = 65549, .degree = 29 },
                .grid = .{ 64, 64, 64 },
                .polynomial = 1048576,
            },
        };
    }
};

fn suite(comptime T: type, ctx: Context) !void {
    const cases = Cases.select(ctx.options.profile);
    const family = ctx.options.operation;
    if (family == .all or family == .gemm) {
        try gemm(T, ctx, cases.square, false, .nn, .ordered_fma);
        try gemm(T, ctx, cases.rectangle, true, .nn, .ordered_fma);
        if (T == f64 and ctx.options.fp64_mma) {
            try gemm(T, ctx, cases.square, false, .nn, .fp64_mma);
            try gemm(T, ctx, cases.rectangle, true, .nn, .fp64_mma);
        }
    }
    if (T == f64 and family.transposedGemm()) {
        const layout: GemmLayout = if (family == .@"gemm-tn") .tn else .nt;
        const dims: [3]u32 = switch (ctx.options.profile) {
            .smoke => if (layout == .tn) .{ 257, 13, 11 } else .{ 9, 13, 259 },
            .standard => if (layout == .tn) .{ 32768, 24, 24 } else .{ 16, 16, 32768 },
            .large => if (layout == .tn) .{ 65536, 32, 32 } else .{ 24, 24, 32768 },
        };
        const split = family == .@"gemm-nt-split";
        try gemm(f64, ctx, dims, ctx.options.profile == .smoke, layout, if (split) .fp64_split else .ordered_fma);
    }
    if (family == .all or family == .fft) for (cases.transforms) |shape| try fft(T, ctx, shape);
    if (family == .all or family == .sparse) try sparse(T, ctx, cases.sparse);
    if (family == .all or family == .poisson) try poisson(T, ctx, cases.grid);
    if (family == .all or family == .chebyshev) try chebyshev(T, ctx, cases.polynomial);
    if (family == .cholesky or family == .eigen or ctx.options.factorizations) {
        const shapes = matrixCases(ctx.options.profile);
        if (family == .cholesky or ctx.options.factorizations) {
            try factorization(T, ctx, .cholesky, .{ .order = 3, .batch = 3, .padded = true }, true);
            for (shapes) |shape| try factorization(T, ctx, .cholesky, shape, false);
        }
        if (family == .eigen or ctx.options.factorizations) {
            try factorization(T, ctx, .eigen, .{ .order = 3, .batch = 3, .padded = true }, true);
            for (shapes) |shape| try factorization(T, ctx, .eigen, shape, false);
        }
    }
}

pub fn main(init: std.process.Init) !void {
    var args = try init.minimal.args.iterateAllocator(init.arena.allocator());
    _ = args.next();
    var output_buffer: [4096]u8 = undefined;
    var output = std.Io.File.stdout().writerStreaming(init.io, &output_buffer);
    const opts = parse(&args) catch |err| {
        std.debug.print("Invalid GPU benchmark arguments ({s}). Run with --help.\n", .{@errorName(err)});
        return err;
    };
    if (opts.help) {
        try output.interface.writeAll(usage);
        try output.interface.flush();
        return;
    }

    var slots: [16]gpu.Slot = undefined;
    var device: gpu.Device = .{};
    const byte_limit = try std.math.mul(usize, opts.memory_mib, 1024 * 1024);
    device.open(.{
        .ordinal = opts.device,
        .ptx = @embedFile("zynum-gpu-ptx"),
        .slots = &slots,
        .byte_limit = byte_limit,
    }) catch |err| {
        std.debug.print("Could not open GPU ordinal {d} ({s}).\n", .{ opts.device, @errorName(err) });
        return err;
    };
    errdefer device.close() catch {};

    const ctx = Context{
        .alloc = init.gpa,
        .io = init.io,
        .out = &output.interface,
        .device = &device,
        .options = opts,
    };
    try output.interface.writeAll(
        "record,profile,operation,precision,mode,layout,shape_0,shape_1,shape_2,batch,nnz," ++
            "param_0,param_1,param_2,param_3,device,sm,driver_version,memory_cap_mib,live_device_bytes," ++
            "work_unit,work_per_operation,warmups,repeats,sample,elapsed_ns,ns_per_operation,p50_ns,p95_ns,work_per_second\n",
    );
    if (opts.precision != .f64) try suite(f32, ctx);
    if (opts.precision != .f32) try suite(f64, ctx);
    const info = try device.info();
    if (info.live_allocations != 0 or info.bytes_in_use != 0) return error.BenchmarkResourceLeak;
    try device.close();
    try output.interface.flush();
}

test "nearest rank percentiles do not discard a small tail" {
    const validation = std.testing;
    try validation.expectEqual(1, samplePercentile(&.{1}, 95));
    try validation.expectEqual(2, samplePercentile(&.{ 1, 2, 3 }, 50));
    try validation.expectEqual(3, samplePercentile(&.{ 1, 2, 3 }, 95));
    try validation.expectEqual(20, samplePercentile(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 }, 95));
}

test "GEMM moment oracle agrees with a direct scalar product" {
    const validation = std.testing;
    const m = 19;
    const n = 23;
    const k = 71;
    const summary = moments(k);
    for ([_]GemmLayout{ .nn, .tn, .nt }) |layout| {
        const lhs = layout.left(m, k);
        const rhs = layout.right(n, k);
        const g: gpu.blas.Gemm = .{
            .layout = layout,
            .m = m,
            .n = n,
            .k = k,
            .lda = lhs.rows + 1,
            .ldb = rhs.rows + 1,
            .ldc = m,
        };
        var left: [(m + 1) * (k + 1)]f64 = undefined;
        var right: [(n + 1) * (k + 1)]f64 = undefined;
        gemmInputs(f64, g, &left, &right);
        for (0..lhs.columns) |j| try validation.expectEqual(marker, left[j * g.lda + lhs.rows]);
        for (0..rhs.columns) |j| try validation.expectEqual(marker, right[j * g.ldb + rhs.rows]);
        for (0..m) |i| for (0..n) |j| {
            var sum: f64 = 0;
            for (0..k) |p| {
                const ai = if (layout == .tn) i * g.lda + p else p * g.lda + i;
                const bi = if (layout == .nt) p * g.ldb + j else j * g.ldb + p;
                sum += left[ai] * right[bi];
            }
            try validation.expectEqual(sum, gemmExpected(i, j, summary));
        };
    }
}

test "dense FFT signal agrees with its analytic spectrum" {
    const validation = std.testing;
    const n = 64;
    const pulse = 1 + n / 7;
    for (0..5) |b| for (0..n) |k| {
        const angle = -std.math.tau * real(f64, (k * pulse) % n) / n;
        const expected = fftExpected(k, b, n, .{ .re = @cos(angle), .im = @sin(angle) });
        var got: gpu.Complex(f64) = .{ .re = 0, .im = 0 };
        for (0..n) |j| {
            const theta = -std.math.tau * real(f64, (k * j) % n) / n;
            const value = fftSignal(j, b, pulse);
            got.re += value.re * @cos(theta) - value.im * @sin(theta);
            got.im += value.im * @cos(theta) + value.re * @sin(theta);
        }
        try validation.expectApproxEqAbs(expected.re, got.re, 5e-13);
        try validation.expectApproxEqAbs(expected.im, got.im, 5e-13);
    };
}

test "argument parser validates expensive or incompatible options" {
    const Reader = struct {
        fields: []const []const u8,
        index: usize = 0,
        fn next(self: *@This()) ?[]const u8 {
            if (self.index == self.fields.len) return null;
            defer self.index += 1;
            return self.fields[self.index];
        }
    };
    var good = Reader{ .fields = &.{ "--profile", "smoke", "--samples", "7", "--precision", "f64", "--fp64-mma" } };
    const opts = try parse(&good);
    try std.testing.expectEqual(Profile.smoke, opts.profile);
    try std.testing.expectEqual(7, opts.samples);
    try std.testing.expect(opts.fp64_mma);
    var missing = Reader{ .fields = &.{"--device"} };
    try std.testing.expectError(error.MissingOptionValue, parse(&missing));
    var too_many = Reader{ .fields = &.{ "--samples", "201" } };
    try std.testing.expectError(error.OptionValueOutOfRange, parse(&too_many));
    var bad = Reader{ .fields = &.{ "--precision", "f32", "--fp64-mma" } };
    try std.testing.expectError(error.Fp64MmaRequiresFp64Gemm, parse(&bad));
    for ([_]Selection{ .@"gemm-tn", .@"gemm-nt", .@"gemm-nt-split" }) |operation| {
        var transposed = Reader{ .fields = &.{ "--operation", @tagName(operation) } };
        try std.testing.expectEqual(operation, (try parse(&transposed)).operation);
        var transposed_f32 = Reader{ .fields = &.{ "--operation", @tagName(operation), "--precision", "f32" } };
        try std.testing.expectError(error.TransposedGemmRequiresFp64, parse(&transposed_f32));
    }
    var both = Reader{ .fields = &.{"--factorizations"} };
    try std.testing.expect((try parse(&both)).factorizations);
    var cholesky_only = Reader{ .fields = &.{ "--operation", "cholesky" } };
    try std.testing.expectEqual(Selection.cholesky, (try parse(&cholesky_only)).operation);
    var eigen_only = Reader{ .fields = &.{ "--operation", "eigen" } };
    try std.testing.expectEqual(Selection.eigen, (try parse(&eigen_only)).operation);
    var conflict = Reader{ .fields = &.{ "--operation", "fft", "--factorizations" } };
    try std.testing.expectError(error.FactorizationsFlagRequiresAll, parse(&conflict));
}

test "factorization plans retain bounds, shape thresholds and opt-in selection" {
    const validation = std.testing;
    try validation.expectError(error.InvalidMatrixBatch, MatrixLayout.from(.{ .order = 0, .batch = 3 }));
    try validation.expectError(error.InvalidMatrixBatch, MatrixLayout.from(.{ .order = 33, .batch = 3 }));
    try validation.expectError(error.InvalidMatrixBatch, MatrixLayout.from(.{ .order = 7, .batch = 0 }));
    const layout = try MatrixLayout.from(.{ .order = 32, .batch = 5, .padded = true });
    const geometry = layout.geometry();
    try validation.expectEqual(34, geometry.input_ld.?);
    try validation.expectEqual(35, geometry.output_ld.?);
    try validation.expectEqual(1093, geometry.input_distance.?);
    try validation.expectEqual(1127, geometry.output_distance.?);
    try validation.expectEqual(5635, try layout.elements(layout.output_distance));
    try validation.expectEqual(1, trialStatus(.cholesky, 1, true));
    try validation.expectEqual(gpu.lapack.status.asymmetric, trialStatus(.eigen, 1, true));
    try validation.expectEqual(gpu.lapack.status.nonfinite, trialStatus(.eigen, 2, true));
    try expectGpuRejection(error.InvalidShape, error.InvalidShape);
}

test "factorization fixtures have independent eigenvectors and lower factors" {
    const validation = std.testing;
    const n = 7;
    const count = 3;
    const lda = n + 2;
    const input_distance = n * lda + 5;
    const ldz = n + 3;
    const output_distance = n * ldz + 7;
    const value_distance = n + 3;
    const layout = try MatrixLayout.from(.{ .order = n, .batch = count, .padded = true });
    var symmetric: [input_distance * count]f64 = undefined;
    var lower_input: [symmetric.len]f64 = undefined;
    var vectors: [output_distance * count]f64 = @splat(marker);
    var lowers: [vectors.len]f64 = @splat(marker);
    var values: [value_distance * count]f64 = @splat(marker);

    makeMatrixFixture(f64, .eigen, layout, &symmetric);
    makeMatrixFixture(f64, .cholesky, layout, &lower_input);
    for (0..count) |batch| {
        const a0 = batch * input_distance;
        const z0 = batch * output_distance;
        const w0 = batch * value_distance;
        for (0..n) |col| {
            // Build columns of the reflection directly, in sorted spectrum
            // order. This exercises the verifier without a device.
            const rank = if (batch % 2 == 0) n - 1 - col else (col + n - batch % n) % n;
            values[w0 + col] = diagonalValue(n, batch, rank);
            for (0..n) |row| {
                vectors[z0 + col * ldz + row] = (if (row == rank) @as(f64, 1) else 0) -
                    (2.0 / @as(f64, n)) * vectorSign(batch, row) * vectorSign(batch, rank);
                if (row < col) try validation.expect(std.math.isNan(lower_input[a0 + col * lda + row]));
            }

            // Independent scalar Cholesky on the same SPD input.
            for (col..n) |row| {
                var value = lower_input[a0 + col * lda + row];
                for (0..col) |k| value -= lowers[z0 + k * ldz + row] * lowers[z0 + k * ldz + col];
                lowers[z0 + col * ldz + row] = if (row == col)
                    @sqrt(value)
                else
                    value / lowers[z0 + col * ldz + col];
            }
        }
        try validateEigen(f64, layout, batch, &symmetric, &vectors, &values);
        try validateLower(f64, layout, batch, &lower_input, &lowers);
    }
}
