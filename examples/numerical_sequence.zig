// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const zynum = @import("zynum");
const dense = zynum.dense;
const execution = zynum.execution;
const periodic_grid = zynum.grid;
const spectral = zynum.spectral.chebyshev;
const weights: [3]f64 = .{ 0.5, 1.25, 2.0 };
const spectral_upper: f64 = 15;
const basis_mix: f64 = 0.25;
const default_samples = 3;
const series_coefficients = [_]f64{ 1, -0.25, 0.125, -0.0625, 0.03125, -0.015625, 0.0078125, -0.00390625, 0.001953125, -0.0009765625, 0.00048828125, -0.000244140625, 0.0001220703125, -0.00006103515625, 0.000030517578125, -0.0000152587890625 };
const Spec = struct { edge: usize, width: usize, orders: usize };
const cases = [_]Spec{
    .{ .edge = 11, .width = 4, .orders = 8 },
    .{ .edge = 17, .width = 8, .orders = 16 },
    .{ .edge = 32, .width = 8, .orders = 16 },
    .{ .edge = 56, .width = 8, .orders = 16 },
    .{ .edge = 72, .width = 8, .orders = 16 },
};
const default_cases = cases[0..2];

const Counted = struct {
    backing: std.mem.Allocator,
    live: usize = 0,
    peak: usize = 0,
    allocations: usize = 0,

    fn rawAlloc(raw: *anyopaque, n: usize, align_as: std.mem.Alignment, address: usize) ?[*]u8 {
        const self: *Counted = @ptrCast(@alignCast(raw));
        const buffer = self.backing.rawAlloc(n, align_as, address) orelse return null;
        self.live += n;
        self.peak = @max(self.peak, self.live);
        self.allocations += 1;
        return buffer;
    }
    fn rawFree(raw: *anyopaque, buffer: []u8, align_as: std.mem.Alignment, address: usize) void {
        const self: *Counted = @ptrCast(@alignCast(raw));
        self.backing.rawFree(buffer, align_as, address);
        self.live -= buffer.len;
    }
    const vtable: std.mem.Allocator.VTable = .{ .alloc = rawAlloc, .resize = std.mem.Allocator.noResize, .remap = std.mem.Allocator.noRemap, .free = rawFree };
};

fn number(n: usize) f64 {
    return @floatFromInt(n);
}
fn frequency(j: usize) [3]usize {
    return .{ 1 + j % 3, (j / 3) % 3, j % 2 };
}
fn mode(index: [3]usize, edge: usize, frequencies: [3]usize) f64 {
    var phase: f64 = 0;
    for (index, frequencies) |x, k| phase += number(x * k);
    return @cos(2 * std.math.pi * phase / number(edge));
}
fn eigenvalue(frequencies: [3]usize, edge: usize) f64 {
    var value: f64 = 0;
    for (frequencies, weights) |k, weight| {
        const sine = @sin(std.math.pi * number(k) / number(edge));
        value += 4 * weight * sine * sine;
    }
    return value;
}
fn stencilReference(x: []const f64, edge: usize, index: usize) f64 {
    const coords = [3]usize{ index / (edge * edge), (index / edge) % edge, index % edge };
    const strides = [3]usize{ edge * edge, edge, 1 };
    var result: f128 = 0;
    for (coords, strides, weights) |coordinate, stride, weight| {
        const origin = index - coordinate * stride;
        const left = origin + (coordinate + edge - 1) % edge * stride;
        const right = origin + (coordinate + 1) % edge * stride;
        result += @as(f128, weight) * (2 * @as(f128, x[index]) - x[left] - x[right]);
    }
    return @floatCast(result);
}
fn negativeStencil(context: *execution.Context, edge: usize, input: []const f64, output: []f64) !void {
    var report: execution.CallReport = .{};
    try periodic_grid.periodicLaplacianF64(context, .{ .shape = @splat(edge), .input = input, .output = output, .inv_h2 = weights }, &report);
    if (report.output != .complete) return error.IncompleteStencil;
    for (output) |*value| value.* = -value.*;
}
fn linearOperator(raw: ?*anyopaque, context: *execution.Context, input: dense.ConstColumnMajorMatrix(f64), output: dense.ColumnMajorMatrix(f64)) anyerror!void {
    const edge: *const usize = @ptrCast(@alignCast(raw.?));
    for (0..input.column_count) |j| {
        try negativeStencil(context, edge.*, input.values[j * input.leading_dimension ..][0..input.row_count], output.values[j * output.leading_dimension ..][0..output.row_count]);
    }
}
fn validateSolve(solve: []const f64, rhs: []const f64, exact: []const f64, edge: usize) !struct { f64, f64 } {
    var error_norm: f128 = 0;
    var residual: f128 = 0;
    for (solve, rhs, exact, 0..) |value, b, expected, i| {
        const delta = @as(f128, value) - expected;
        const diff = @as(f128, stencilReference(solve, edge, i)) - b;
        error_norm += delta * delta;
        residual += diff * diff;
    }
    const error_l2 = @sqrt(error_norm);
    const residual_l2 = @sqrt(residual);
    if (!(error_l2 <= 1e-8 and residual_l2 <= 1e-8)) return error.GridReferenceMismatch;
    return .{ @floatCast(error_l2), @floatCast(residual_l2) };
}
fn mirrorLower(matrix: []f64, order: usize) void {
    for (0..order) |col| for (0..col) |row| {
        matrix[col * order + row] = matrix[row * order + col];
    };
}
fn validateProjection(spec: Spec, h: []const f64, s: []const f64) !f64 {
    // The distinct Fourier modes have equal squared norm and zero overlap.
    // Adjacent mixed columns share exactly one mode with weight basis_mix.
    const mode_norm = number(spec.edge * spec.edge * spec.edge) / 2;
    var maximum: f64 = 0;
    for (0..spec.width) |col| for (0..spec.width) |row| {
        const lower = @min(row, col);
        const upper = @max(row, col);
        const lambda = eigenvalue(frequency(lower), spec.edge);
        var expected_h: f64 = 0;
        var expected_s: f64 = 0;
        if (lower == upper) {
            expected_h = lambda;
            expected_s = 1;
            if (lower != 0) {
                expected_h += basis_mix * basis_mix * eigenvalue(frequency(lower - 1), spec.edge);
                expected_s += basis_mix * basis_mix;
            }
        } else if (upper - lower == 1) {
            expected_h = basis_mix * lambda;
            expected_s = basis_mix;
        }
        const index = row + col * spec.width;
        const h_error = @abs(h[index] / mode_norm - expected_h);
        const s_error = @abs(s[index] / mode_norm - expected_s);
        if (!(h_error <= 1e-10 and s_error <= 1e-10)) return error.ProjectionReferenceMismatch;
        maximum = @max(maximum, h_error, s_error);
    };
    return maximum;
}
fn directSeries(value: f64, coefficients: []const f64) f64 {
    const angle = std.math.acos(@max(-1, @min(1, 2 * value / spectral_upper - 1)));
    var sum: f128 = 0;
    for (coefficients, 0..) |coefficient, k| sum += @as(f128, coefficient) * @cos(number(k) * angle);
    return @floatCast(sum);
}
fn validateSubspace(spec: Spec, spectrum: []const f64, vectors: []const f64, filtered: []const f64, expected_values: []const f64) !struct { f64, f64, f64, f64 } {
    const n = spec.edge * spec.edge * spec.edge;
    var maximum_eigen_error: f64 = 0;
    var maximum_stencil_error: f64 = 0;
    var maximum_filter_error: f64 = 0;
    var maximum_orthogonality_error: f64 = 0;
    for (spectrum, expected_values, 0..) |lambda, expected, j| {
        const eigen_error = @abs(lambda - expected);
        if (!(eigen_error <= 1e-10)) return error.SubspaceReferenceMismatch;
        maximum_eigen_error = @max(maximum_eigen_error, eigen_error);
        const vector = vectors[j * n ..][0..n];
        const scale = directSeries(lambda, series_coefficients[0..spec.orders]);
        for (filtered[j * n ..][0..n], 0..) |value, i| {
            const stencil_error = @abs(stencilReference(vector, spec.edge, i) - lambda * vector[i]);
            const filter_error = @abs(value - scale * vector[i]);
            if (!(stencil_error <= 1e-10 and filter_error <= 1e-10)) return error.SubspaceReferenceMismatch;
            maximum_stencil_error = @max(maximum_stencil_error, stencil_error);
            maximum_filter_error = @max(maximum_filter_error, filter_error);
        }
        for (0..j + 1) |k| {
            var dot: f128 = 0;
            for (vector, vectors[k * n ..][0..n]) |a, b| dot += @as(f128, a) * b;
            const target: f128 = if (j == k) 1 else 0;
            const orthogonality_error = @abs(dot - target);
            if (!(orthogonality_error <= 1e-10)) return error.SubspaceReferenceMismatch;
            maximum_orthogonality_error = @max(maximum_orthogonality_error, @as(f64, @floatCast(orthogonality_error)));
        }
    }
    return .{ maximum_eigen_error, maximum_stencil_error, maximum_filter_error, maximum_orthogonality_error };
}

fn stamp(io: std.Io, timed: bool) i96 {
    return if (timed) std.Io.Clock.awake.now(io).nanoseconds else 0;
}

fn runCase(gpa: std.mem.Allocator, io: std.Io, writer: *std.Io.Writer, spec: Spec, measured_samples: usize) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const storage = arena.allocator();
    const n = spec.edge * spec.edge * spec.edge;
    const width = spec.width;
    const panel = n * width;
    const square = width * width;
    const grid: periodic_grid.PeriodicPoissonF64 = .{ .shape = @splat(spec.edge), .inv_h2 = weights, .max_iterations = 100, .absolute_tolerance_l2 = 1e-10, .relative_tolerance = 1e-11 };
    const grid_work_len = (try periodic_grid.periodicPoissonRequirementsF64(grid)).workspace_elements;
    const spectral_work_len = try spectral.workspaceElements(.series, n, width, spec.orders);
    const grid_work = try storage.alloc(f64, grid_work_len);
    const spectral_work = try storage.alloc(f64, spectral_work_len);
    const projection_snapshot = try storage.alloc(f64, 2 * square);
    const raw_h = projection_snapshot[0..square];
    const raw_s = projection_snapshot[square..];
    const state = try storage.alloc(f64, 3 * n + 4 * panel + 3 * square + 2 * width);
    @memset(state, 0);
    @memset(grid_work, 0);
    @memset(spectral_work, 0);
    const rhs = state[0..n];
    const expected = state[n..][0..n];
    const solve = state[2 * n ..][0..n];
    const basis = state[3 * n ..][0..panel];
    const action = state[3 * n + panel ..][0..panel];
    const vectors = state[3 * n + 2 * panel ..][0..panel];
    const filtered = state[3 * n + 3 * panel ..][0..panel];
    const h = state[3 * n + 4 * panel ..][0..square];
    const s = state[3 * n + 4 * panel + square ..][0..square];
    const c = state[3 * n + 4 * panel + 2 * square ..][0..square];
    const spectrum = state[state.len - 2 * width ..][0..width];
    const expected_values = state[state.len - width ..];
    for (0..width) |j| {
        const f = frequency(j);
        const eig = eigenvalue(f, spec.edge);
        expected_values[j] = eig;
        for (0..n) |i| {
            const coords: [3]usize = .{ i / (spec.edge * spec.edge), (i / spec.edge) % spec.edge, i % spec.edge };
            const component = mode(coords, spec.edge, f);
            basis[j * n + i] = component + if (j == 0) @as(f64, 0) else basis_mix * mode(coords, spec.edge, frequency(j - 1));
            if (j < 4) {
                expected[i] += component / number(j + 1);
                rhs[i] += eig * component / number(j + 1);
            }
        }
    }
    std.mem.sort(f64, expected_values, {}, std.sort.asc(f64));
    // A transposed projection can lease one packed panel. Reserve additional
    // space for serial task records, the small eigensolve and alignment.
    const provider_bytes = @max(2 * 1024 * 1024, panel * @sizeOf(f64) + 128 * 1024);
    const provider_buffer = try storage.alignedAlloc(u8, .fromByteUnits(64), provider_bytes);
    @memset(provider_buffer, 0);
    var fixed = std.heap.FixedBufferAllocator.init(provider_buffer);
    var counter: Counted = .{ .backing = fixed.allocator() };
    var resources = execution.SerialResources.init(.{ .ptr = &counter, .vtable = &Counted.vtable }, provider_buffer.len);
    var context = resources.initContext();
    var report: execution.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }
    var edge = spec.edge;
    const basis_view = try dense.constMatrix(f64, basis, .{ .row_count = @as(i32, @intCast(n)), .column_count = @as(i32, @intCast(width)) });
    const applied_view = try dense.constMatrix(f64, action, .{ .row_count = @as(i32, @intCast(n)), .column_count = @as(i32, @intCast(width)) });
    const result_geometry = .{ .row_count = @as(i32, @intCast(width)), .column_count = @as(i32, @intCast(width)) };
    const h_view = try dense.matrix(f64, h, result_geometry);
    const s_view = try dense.matrix(f64, s, result_geometry);
    const coefficients_view = try dense.constMatrix(f64, c, result_geometry);
    const eigenvectors_view = try dense.matrix(f64, vectors, .{ .row_count = @as(i32, @intCast(n)), .column_count = @as(i32, @intCast(width)) });
    for (0..measured_samples + 1) |sample| {
        const timed = sample != 0;
        // Each preceding sample returned every provider lease. Reclaim its
        // alignment padding before reusing the backing for the next sample.
        fixed.reset();
        counter.allocations = 0;
        counter.peak = 0;
        var grid_report: periodic_grid.PeriodicPoissonReportF64 = .{};
        var spectrum_report: spectral.Report = .{};
        const start = stamp(io, timed);
        try periodic_grid.periodicPoissonF64(&context, grid, rhs, solve, grid_work, &grid_report);
        const after_solve = stamp(io, timed);
        if (grid_report.phase != .published or grid_report.stop_reason != .converged)
            return error.GridSolveDidNotConverge;
        const solve_result = grid_report.solver orelse return error.MissingGridReport;
        for (0..width) |j| try negativeStencil(&context, spec.edge, basis[j * n ..][0..n], action[j * n ..][0..n]);
        const after_stencil = stamp(io, timed);
        try dense.matrixMultiplyF64TN(&context, .{ .left_matrix = basis_view.transposed(), .right_matrix = applied_view, .result_matrix = h_view }, &report);
        try dense.matrixMultiplyF64TN(&context, .{ .left_matrix = basis_view.transposed(), .right_matrix = basis_view, .result_matrix = s_view }, &report);
        // Save both raw projections for the untimed reference check before
        // mirroring their lower triangles for the eigensolver.
        @memcpy(raw_h, h);
        @memcpy(raw_s, s);
        mirrorLower(h, width);
        mirrorLower(s, width);
        const after_projection = stamp(io, timed);
        const eig = try dense.generalizedEigen.symmetricF64(&context, .{
            .matrix = .{ .values = h, .row_count = width, .column_count = width, .leading_dimension = width },
            .metric = .{ .values = s, .row_count = width, .column_count = width, .leading_dimension = width },
            .eigenvalues = spectrum,
            .eigenvectors = .{ .values = c, .row_count = width, .column_count = width, .leading_dimension = width },
        }, &report);
        const after_eigen = stamp(io, timed);
        if (eig.status != .converged or report.output != .complete)
            return error.EigenSolveDidNotConverge;
        try dense.matrixMultiplyF64NN(&context, .{ .left_matrix = basis_view, .right_matrix = coefficients_view, .result_matrix = eigenvectors_view }, &report);
        const after_update = stamp(io, timed);
        try spectral.series(&context, .{
            .input = .{ .values = vectors, .row_count = n, .column_count = width, .leading_dimension = n },
            .output = .{ .values = filtered, .row_count = n, .column_count = width, .leading_dimension = n },
            .workspace = spectral_work,
            .coefficients = series_coefficients[0..spec.orders],
            .lower = 0,
            .upper = spectral_upper,
            .operator = .{ .context = &edge, .apply = linearOperator },
        }, &spectrum_report);
        const finish = stamp(io, timed);
        if (spectrum_report.phase != .complete or !spectrum_report.output_complete or
            spectrum_report.callbacks_returned != spec.orders - 1)
            return error.IncompleteSpectralSeries;
        const state_after = context.snapshot();
        if (counter.live != 0 or resources.scratch_live != 0 or state_after.active_operations != 0 or state_after.resource_pins != 0)
            return error.OutstandingResources;
        const solve_audit = try validateSolve(solve, rhs, expected, spec.edge);
        const subspace_audit = try validateSubspace(spec, spectrum, vectors, filtered, expected_values);
        const projection_audit = try validateProjection(spec, raw_h, raw_s);
        if (!timed and measured_samples != 0) continue;
        if (timed and finish <= start) return error.InvalidClockSample;
        try writer.print("{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{e},{e},{e},{e},{e},{x},{e},{e}\n", .{
            spec.edge,                          width,                                                   spec.orders - 1,                  sample,                                             finish - start,
            after_solve - start,                after_stencil - after_solve,                             after_projection - after_stencil, after_eigen - after_projection,                     after_update - after_eigen,
            finish - after_update,              counter.peak,                                            counter.allocations,              (grid_work_len + spectral_work_len) * @sizeOf(f64), solve_result.iterations,
            spectrum_report.callbacks_returned, solve_audit[0],                                          solve_audit[1],                   subspace_audit[0],                                  subspace_audit[1],
            subspace_audit[2],                  std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(filtered)), projection_audit,                 subspace_audit[3],
        });
    }
}

fn parseCount(value: ?[]const u8) error{InvalidBenchmarkArguments}!usize {
    const digits = value orelse return error.InvalidBenchmarkArguments;
    if (digits.len == 0) return error.InvalidBenchmarkArguments;
    for (digits) |digit| if (!std.ascii.isDigit(digit)) return error.InvalidBenchmarkArguments;
    return std.fmt.parseInt(usize, digits, 10) catch error.InvalidBenchmarkArguments;
}

fn caseForEdge(edge: usize) error{InvalidBenchmarkArguments}!Spec {
    for (cases) |spec| if (spec.edge == edge) return spec;
    return error.InvalidBenchmarkArguments;
}

pub fn main(init: std.process.Init) !void {
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer args.deinit();
    _ = args.next();
    var selected_case: ?Spec = null;
    var sample_count: ?usize = null;
    var verify_only = false;
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--edge")) {
            if (selected_case != null) return error.InvalidBenchmarkArguments;
            selected_case = try caseForEdge(try parseCount(args.next()));
        } else if (std.mem.eql(u8, arg, "--samples")) {
            if (sample_count != null) return error.InvalidBenchmarkArguments;
            const count = try parseCount(args.next());
            if (count == 0 or count == std.math.maxInt(usize)) return error.InvalidBenchmarkArguments;
            sample_count = count;
        } else if (std.mem.eql(u8, arg, "--verify-only")) {
            if (verify_only) return error.InvalidBenchmarkArguments;
            verify_only = true;
        } else {
            return error.InvalidBenchmarkArguments;
        }
    }
    if (verify_only and sample_count != null) return error.InvalidBenchmarkArguments;
    const measured_samples = if (verify_only) 0 else sample_count orelse default_samples;
    var buffer: [4096]u8 = undefined;
    var output = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    const writer = &output.interface;
    try writer.writeAll("edge,width,degree,sample,total_ns,solve_ns,stencil_ns,projection_ns,eigen_ns,update_ns,spectral_ns,peak_provider_bytes,provider_allocations,caller_work_bytes,solve_iterations,spectral_callbacks,solve_error_l2,solve_residual_l2,eigenvalue_max_error,eigenvector_max_residual,filter_max_error,filtered_hash,projection_max_scaled_error,lifted_gram_max_error\n");
    if (selected_case) |spec| {
        try runCase(init.gpa, init.io, writer, spec, measured_samples);
    } else {
        for (default_cases) |spec| try runCase(init.gpa, init.io, writer, spec, measured_samples);
    }
    try output.flush();
}
