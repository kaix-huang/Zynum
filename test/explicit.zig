// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const surface = @import("zynum");
const build_options = @import("zynum-build-options");

test {
    _ = @import("numerics/real_panels.zig");
    _ = @import("patterns/patterns.zig");
    _ = @import("sparse/sparse_plan.zig");
    _ = @import("sparse/csr_cpu.zig");
    _ = @import("lapack/factorization.zig");
    _ = @import("lapack/cholesky_panel.zig");
    _ = @import("fft/transforms.zig");
    _ = @import("poisson/fourier.zig");
    _ = @import("fft/fft_cpu.zig");
    _ = @import("execution/worker_controls.zig");
}

test "public numerical domains share the explicit API and execution context" {
    const explicit = surface.explicit;
    const execution = surface.execution;
    const dense = surface.dense;
    const grid = surface.grid;
    const eigen = dense.generalizedEigen;
    const chebyshev = surface.spectral.chebyshev;

    try std.testing.expect(execution.Context == explicit.Context);
    try std.testing.expect(execution.CallReport == explicit.CallReport);
    try std.testing.expect(execution.SerialResources == explicit.SerialResources);
    try std.testing.expect(execution.ConcurrentResources == explicit.ConcurrentResources);
    try std.testing.expect(dense.MatrixProductF64 == explicit.MatrixProductF64);
    try std.testing.expect(dense.MatrixProductC128 == explicit.MatrixProductC128);
    try std.testing.expect(dense.ConstColumnMajorMatrix(f64) == explicit.ConstColumnMajorMatrix(f64));
    try std.testing.expect(dense.ColumnMajorMatrix(f64) == explicit.ColumnMajorMatrix(f64));
    inline for (.{
        "matrixMultiplyF64NN",        "matrixMultiplyF64TN",  "matrixMultiplyF64NT",
        "matrixMultiplyF64NTOrdered", "matrixMultiplyC128TN", "matrixMultiplyC128NC",
    }) |name| {
        try std.testing.expect(&@field(dense, name) == &@field(explicit, name));
    }
    try std.testing.expect(eigen == explicit.eigen);
    try std.testing.expect(dense.eigen == surface.eigensolver and dense.eigen == eigen);
    try std.testing.expect(grid.PeriodicLaplacianF64 == explicit.PeriodicLaplacianF64);
    try std.testing.expect(&grid.periodicLaplacianF64 == &explicit.periodicLaplacianF64);
    try std.testing.expect(grid.PeriodicPoissonF64 == explicit.PeriodicSolveF64);
    try std.testing.expect(grid.PeriodicPoissonRequirementsF64 == explicit.PeriodicSolveRequirementsF64);
    try std.testing.expect(grid.PeriodicPoissonReportF64 == explicit.PeriodicSolveReportF64);
    try std.testing.expect(&grid.periodicPoissonF64 == &explicit.periodicSolveF64);
    try std.testing.expect(&grid.periodicPoissonWithInitialF64 == &explicit.periodicSolveWithInitialF64);
    try std.testing.expect(&grid.periodicPoissonRequirementsF64 == &explicit.periodicSolveRequirementsF64);
    try std.testing.expect(chebyshev == explicit.spectral);
    inline for (.{ "blas", "lapack", "sparse", "types", "runtime", "api" }) |name| {
        try std.testing.expectEqual(build_options.reference_compat, @hasDecl(surface, name));
    }

    var resources = execution.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    var report: execution.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }

    const a = try dense.constMatrix(f64, &.{ 2, 3 }, .{ .row_count = 1, .column_count = 2 });
    const b = try dense.constMatrix(f64, &.{ 4, 5 }, .{ .row_count = 2, .column_count = 1 });
    var values: [1]f64 = .{0};
    const c = try dense.matrix(f64, &values, .{ .row_count = 1, .column_count = 1 });
    try dense.matrixMultiplyF64NN(&context, .{ .left_matrix = a, .right_matrix = b, .result_matrix = c }, &report);
    try std.testing.expectEqualSlices(f64, &.{23}, &values);

    var laplacian: [2]f64 = undefined;
    try grid.periodicLaplacianF64(&context, .{ .shape = .{ 2, 1, 1 }, .input = &.{ 2, 5 }, .output = &laplacian, .inv_h2 = .{ 1, 1, 1 } }, &report);
    try std.testing.expectEqualSlices(f64, &.{ 6, -6 }, &laplacian);

    const poisson: grid.PeriodicPoissonF64 = .{
        .shape = .{ 2, 1, 1 },
        .inv_h2 = .{ 1, 1, 1 },
        .max_iterations = 4,
        .absolute_tolerance_l2 = 1e-12,
        .relative_tolerance = 1e-12,
    };
    const grid_sizes = try grid.periodicPoissonRequirementsF64(poisson);
    const grid_workspace = try std.testing.allocator.alloc(f64, grid_sizes.workspace_elements);
    defer std.testing.allocator.free(grid_workspace);
    var solution: [2]f64 = undefined;
    var grid_report: grid.PeriodicPoissonReportF64 = .{};
    try grid.periodicPoissonF64(&context, poisson, &.{ -laplacian[0], -laplacian[1] }, &solution, grid_workspace, &grid_report);
    try std.testing.expectEqual(.published, grid_report.phase);
    try std.testing.expectEqual(.converged, grid_report.stop_reason);
    try std.testing.expectApproxEqAbs(@as(f64, -1.5), solution[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), solution[1], 1e-12);

    var no_iterations = poisson;
    no_iterations.max_iterations = 0;
    var previous = [_]f64{ 2, 5, 127 };
    const rhs = [_]f64{ -6, 6 };
    try grid.periodicPoissonWithInitialF64(&context, no_iterations, &rhs, &previous, &previous, grid_workspace, &grid_report);
    try std.testing.expectEqual(.published, grid_report.phase);
    try std.testing.expectEqual(.converged, grid_report.stop_reason);
    try std.testing.expectEqual(@as(usize, 0), grid_report.solver.?.iterations);
    try std.testing.expectEqual(@as(usize, 1), grid_report.solver.?.action_count);
    try std.testing.expectEqualSlices(f64, &.{ -1.5, 1.5, 127 }, &previous);
    try grid.periodicPoissonWithInitialF64(&context, no_iterations, &rhs, &.{ 1, 1 }, &previous, grid_workspace, &grid_report);
    try std.testing.expectEqual(.iteration_limit, grid_report.stop_reason);
    try std.testing.expectEqualSlices(f64, &.{ -1.5, 1.5, 127 }, &previous);
    try std.testing.expectError(error.AliasingNotAllowed, grid.periodicPoissonWithInitialF64(&context, no_iterations, &rhs, previous[1..], &previous, grid_workspace, &grid_report));
    try std.testing.expectEqualSlices(f64, &.{ -1.5, 1.5, 127 }, &previous);

    try std.testing.expectEqual(@as(usize, 0), (try eigen.symmetricF64Workspace(0)).bytes);
    var eigenvalues: [2]f64 = undefined;
    var eigenvectors: [4]f64 = undefined;
    const eigensolve = try eigen.symmetricF64Ql(&context, .{
        .matrix = .{ .values = &.{ 2, 0, 0, 6 }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .metric = .{ .values = &.{ 1, 0, 0, 2 }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &eigenvalues,
        .eigenvectors = .{ .values = &eigenvectors, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
    }, &report);
    try std.testing.expectEqual(.converged, eigensolve.status);
    try std.testing.expectApproxEqAbs(@as(f64, 2), eigenvalues[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3), eigenvalues[1], 1e-12);

    const series_length = try chebyshev.workspaceElements(.series, 2, 1, 2);
    const moments_length = try chebyshev.workspaceElements(.moments, 2, 1, 2);
    try std.testing.expectEqual(@as(usize, 8), series_length);
    const work = try std.testing.allocator.alloc(f64, @max(series_length, moments_length));
    defer std.testing.allocator.free(work);
    const input: dense.ConstColumnMajorMatrix(f64) = .{ .values = &.{ 3, 4 }, .row_count = 2, .column_count = 1, .leading_dimension = 2 };
    var result: [2]f64 = undefined;
    const output: dense.ColumnMajorMatrix(f64) = .{ .values = &result, .row_count = 2, .column_count = 1, .leading_dimension = 2 };
    var spectral_report: chebyshev.Report = .{};
    try chebyshev.series(&context, .{
        .input = input,
        .output = output,
        .workspace = work,
        .coefficients = &.{ 1, 2 },
        .lower = 0,
        .upper = 2,
        .operator = .{ .apply = applyDiagonalF64 },
    }, &spectral_report);
    try std.testing.expectEqualSlices(f64, &.{ -3, 12 }, &result);
    try std.testing.expect(spectral_report.output_complete);
    try chebyshev.moments(&context, .{
        .input = input,
        .output = output,
        .workspace = work,
        .orders = 2,
        .lower = 0,
        .upper = 2,
        .operator = .{ .apply = applyDiagonalF64 },
    }, &spectral_report);
    try std.testing.expectEqualSlices(f64, &.{ 25, 7 }, &result);
    try std.testing.expect(spectral_report.output_complete);
}

test "explicit periodic solve, generalized eigensolve, and Chebyshev recurrence" {
    var resources = surface.explicit.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    var report: surface.explicit.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }
    try expectExplicitSolvers(&context, &report);
    try expectIndefiniteMetricRejection(&context, &report);
}

test "explicit concurrent stencil and rejected batch admission" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;
    const execution = surface.execution;
    const grid = surface.grid;
    const allocator = std.testing.allocator;
    const padding: f64 = -71;
    // The 34 cells split into tasks of 12, 11, and 11, cutting both rows.
    const row_length = 17;
    const points = 2 * row_length;
    var input: [points + 1]f64 = @splat(-83);
    for (input[0..points], 0..) |*value, i| {
        value.* = (@as(f64, @floatFromInt((7 * i) % 23)) - 11) / 4;
    }
    var expected: [points + 2]f64 = @splat(padding);
    for (expected[0..points], 0..) |*value, i| {
        const z = i % row_length;
        const start = i - z;
        const left = start + (z + row_length - 1) % row_length;
        const right = start + (z + 1) % row_length;
        const other_plane = (i + row_length) % points;
        value.* = 4 * (input[other_plane] - input[i]) + 0.5 * (input[left] - 2 * input[i] + input[right]);
    }
    const initial: [expected.len]f64 = @splat(padding);

    for ([_]usize{ 2, 1 }) |worker_limit| {
        var threads = std.Io.Threaded.init(allocator, .{ .concurrent_limit = std.Io.Limit.limited(worker_limit) });
        defer threads.deinit();
        try std.testing.expectError(error.InvalidParallelLimit, execution.ConcurrentResources.init(threads.io(), allocator, 4096, 0));
        var resources = try execution.ConcurrentResources.init(threads.io(), allocator, 4096, 3);
        var context = resources.initContext();
        var report: execution.CallReport = .{};
        defer {
            _ = context.requestClose();
            if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
        }

        var output = initial;
        const args: grid.PeriodicLaplacianF64 = .{
            .shape = .{ 2, 1, row_length },
            .input = &input,
            .output = &output,
            .inv_h2 = .{ 2, 3, 0.5 },
        };
        if (worker_limit == 1) {
            // The first helper holds the only worker slot until the second
            // submission resolves. No task may run before batch admission.
            try std.testing.expectError(error.ProviderRejected, grid.periodicLaplacianF64(&context, args, &report));
            try std.testing.expectEqual(.rejected, report.provider.state);
            try std.testing.expectEqual(.unchanged, report.output);
            try std.testing.expectEqual(@as(u64, 0), report.provider.callbacks_started);
            try std.testing.expectEqual(@as(u64, 0), report.provider.callbacks_completed);
            try std.testing.expectEqualSlices(f64, &initial, &output);
        } else {
            try grid.periodicLaplacianF64(&context, args, &report);
            try std.testing.expectEqual(.quiescent, report.provider.state);
            try std.testing.expectEqual(.complete, report.output);
            try std.testing.expectEqual(@as(u64, 3), report.provider.callbacks_started);
            try std.testing.expectEqual(@as(u64, 3), report.provider.callbacks_completed);
            try std.testing.expectEqualSlices(f64, &expected, &output);
        }
        const snapshot = context.snapshot();
        try std.testing.expectEqual(.open, snapshot.phase);
        try std.testing.expectEqual(@as(usize, 0), snapshot.active_operations);
        try std.testing.expectEqual(@as(usize, 0), snapshot.resource_pins);
        if (worker_limit == 1) {
            // Retry through the same context without requiring Io to have
            // returned the joined helper's worker slot yet.
            var retry = args;
            retry.shape = .{ 1, 1, 1 };
            try grid.periodicLaplacianF64(&context, retry, &report);
            try std.testing.expectEqual(.quiescent, report.provider.state);
            try std.testing.expectEqual(.complete, report.output);
            try std.testing.expectEqual(@as(u64, 1), report.provider.callbacks_started);
            try std.testing.expectEqual(@as(u64, 1), report.provider.callbacks_completed);
            try std.testing.expectEqual(@as(f64, 0), output[0]);
            try std.testing.expectEqualSlices(f64, initial[1..], output[1..]);
        }
    }
}

test "explicit F64 products with padded NN, TN and NT views" {
    const explicit = surface.explicit;
    const m = 3;
    const n = 7;
    const k = 9;
    const padding: f64 = -101;
    const lda = m + 2;
    const ldb = k + 2;
    const ldat = k + 2;
    const ldbt = n + 2;
    const ldc = m + 2;

    var a_values: [lda * k]f64 = @splat(padding);
    var b_values: [ldb * n]f64 = @splat(padding);
    var at_values: [ldat * m]f64 = @splat(padding);
    var bt_values: [ldbt * k]f64 = @splat(padding);
    for (0..k) |p| {
        for (0..m) |i| {
            const value = @as(f64, @floatFromInt(i + 2 * p)) - 4;
            a_values[i + p * lda] = value;
            at_values[p + i * ldat] = value;
        }
        for (0..n) |j| {
            const value = @as(f64, @floatFromInt(p + 3 * j)) - 9;
            b_values[p + j * ldb] = value;
            bt_values[j + p * ldbt] = value;
        }
    }
    const a = try surface.constMatrix(f64, &a_values, .{ .row_count = m, .column_count = k, .leading_dimension = lda });
    const b = try surface.constMatrix(f64, &b_values, .{ .row_count = k, .column_count = n, .leading_dimension = ldb });
    const at = try surface.constMatrix(f64, &at_values, .{ .row_count = k, .column_count = m, .leading_dimension = ldat });
    const bt = try surface.constMatrix(f64, &bt_values, .{ .row_count = n, .column_count = k, .leading_dimension = ldbt });
    var c_values: [ldc * n]f64 = undefined;
    const c = try surface.matrix(f64, &c_values, .{ .row_count = m, .column_count = n, .leading_dimension = ldc });

    var resources = explicit.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    var report: explicit.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }
    inline for (.{
        .{ a, b, explicit.matrixMultiplyF64NN },
        .{ at.transposed(), b, explicit.matrixMultiplyF64TN },
        .{ a, bt.transposed(), explicit.matrixMultiplyF64NT },
        .{ a, bt.transposed(), explicit.matrixMultiplyF64NTOrdered },
    }) |product| {
        for (0..n) |j| {
            @memset(c_values[j * ldc ..][0..m], 3);
            @memset(c_values[j * ldc + m ..][0 .. ldc - m], padding);
        }
        try product[2](&context, .{
            .left_matrix = product[0],
            .right_matrix = product[1],
            .result_matrix = c,
            .product_scale = 0.75,
            .result_scale = -0.25,
        }, &report);
        for (0..n) |j| {
            for (0..m) |i| {
                var dot: f64 = 0;
                for (0..k) |p| dot += a_values[i + p * lda] * b_values[p + j * ldb];
                try std.testing.expectEqual(0.75 * dot - 0.75, c_values[i + j * ldc]);
            }
            for (m..ldc) |i| try std.testing.expectEqual(padding, c_values[i + j * ldc]);
        }
    }
}

test "complex transpose and adjoint products preserve ordered sums through vector and scalar tails" {
    const C = surface.ComplexF64;
    const m = 19;
    const n = 11;
    const k = 21;
    const lda = 24;
    const ldb = 26;
    const ldc = 23;
    const guard: C = .{ .re = std.math.nan(f64), .im = -std.math.inf(f64) };
    const alpha: C = .{ .re = -0.75, .im = 0.125 };
    const old: C = .{ .re = -0.25, .im = 0.375 };
    var resources = surface.explicit.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    var report: surface.explicit.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }
    inline for (.{ true, false }) |tn| {
        const ac = if (tn) m else k;
        const ar = if (tn) k else m;
        const bc = if (tn) n else k;
        const br = if (tn) k else n;
        var av: [lda * ac]C = @splat(guard);
        var bv: [ldb * bc]C = @splat(guard);
        for (0..k) |p| {
            for (0..m) |i| {
                av[if (tn) i * lda + p else p * lda + i] = .{
                    .re = @as(f64, @floatFromInt((i * 47 + p) % 23)) / 29.0 - 0.5,
                    .im = @as(f64, @floatFromInt((i + p * 11) % 31)) / 37.0 - 0.375,
                };
            }
            for (0..n) |j| {
                bv[if (tn) j * ldb + p else p * ldb + j] = .{
                    .re = @as(f64, @floatFromInt((j * 17 + p) % 41)) / 43.0 - 0.625,
                    .im = @as(f64, @floatFromInt((j + p * 19) % 37)) / 47.0 - 0.25,
                };
            }
        }
        const a = try surface.constMatrix(C, &av, .{ .row_count = ar, .column_count = ac, .leading_dimension = lda });
        const b = try surface.constMatrix(C, &bv, .{ .row_count = br, .column_count = bc, .leading_dimension = ldb });
        const multiply = if (tn) surface.dense.matrixMultiplyC128TN else surface.dense.matrixMultiplyC128NC;
        const padding: C = .{ .re = -71.25, .im = 83.5 };
        var cv: [ldc * n]C = @splat(padding);
        const c = try surface.matrix(C, &cv, .{ .row_count = m, .column_count = n, .leading_dimension = ldc });
        for ([_]C{ .{ .re = -0.0, .im = 0 }, .{ .re = 0.125, .im = -0.5 } }) |beta| {
            for (0..n) |j| @memset(cv[j * ldc ..][0..m], if (beta.re == 0) guard else old);
            try multiply(&context, .{
                .left_matrix = if (tn) a.transposed() else a,
                .right_matrix = if (tn) b else b.adjoint(),
                .result_matrix = c,
                .product_scale = alpha,
                .result_scale = beta,
            }, &report);
            for (0..n) |j| {
                for (0..m) |i| {
                    var real: f64 = 0;
                    var imaginary: f64 = 0;
                    for (0..k) |p| {
                        const x = av[if (tn) i * lda + p else p * lda + i];
                        const y = bv[if (tn) j * ldb + p else p * ldb + j];
                        const yi = if (tn) y.im else -y.im;
                        real += x.re * y.re - x.im * yi;
                        imaginary += x.re * yi + x.im * y.re;
                    }
                    const value = cv[j * ldc + i];
                    const re = (real * alpha.re - imaginary * alpha.im) + (old.re * beta.re - old.im * beta.im);
                    const im = (imaginary * alpha.re + real * alpha.im) + (old.im * beta.re + old.re * beta.im);
                    try std.testing.expectEqual(@as(u64, @bitCast(re)), @as(u64, @bitCast(value.re)));
                    try std.testing.expectEqual(@as(u64, @bitCast(im)), @as(u64, @bitCast(value.im)));
                }
                for (m..ldc) |i| try std.testing.expectEqual(padding, cv[j * ldc + i]);
            }
        }
    }
}

test "explicit C128 adjoint product with padded views and zero beta" {
    const explicit = surface.explicit;
    const C128 = surface.ComplexF64;
    const m = 5;
    const n = 7;
    const k = 4097;
    const lda = m + 2;
    const ldb = n + 2;
    const ldc = m + 2;
    const padding: C128 = .{ .re = -103, .im = 107 };
    const nan = std.math.nan(f64);
    const poison: C128 = .{ .re = nan, .im = nan };

    const allocator = std.testing.allocator;
    const a_values = try allocator.alloc(C128, lda * k);
    defer allocator.free(a_values);
    const b_values = try allocator.alloc(C128, ldb * k);
    defer allocator.free(b_values);
    @memset(a_values, padding);
    @memset(b_values, padding);
    for (0..k) |p| {
        for (0..m) |i| {
            a_values[i + p * lda] = .{
                .re = @as(f64, @floatFromInt((i + 2 * p) % 7)) - 3,
                .im = @as(f64, @floatFromInt((i + p) % 5)) - 2,
            };
        }
        for (0..n) |j| {
            b_values[j + p * ldb] = .{
                .re = @as(f64, @floatFromInt((2 * j + p) % 11)) - 5,
                .im = @as(f64, @floatFromInt((j + 3 * p) % 7)) - 3,
            };
        }
    }
    const a = try surface.constMatrix(C128, a_values, .{ .row_count = m, .column_count = k, .leading_dimension = lda });
    const b = try surface.constMatrix(C128, b_values, .{ .row_count = n, .column_count = k, .leading_dimension = ldb });
    var c_values: [ldc * n]C128 = @splat(padding);
    const c = try surface.matrix(C128, &c_values, .{ .row_count = m, .column_count = n, .leading_dimension = ldc });

    var resources = explicit.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    var report: explicit.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }

    for (0..n) |j| @memset(c_values[j * ldc ..][0..m], poison);
    try surface.dense.matrixMultiplyC128NC(&context, .{
        .left_matrix = a,
        .right_matrix = b.adjoint(),
        .result_matrix = c,
        .product_scale = .{ .re = 0.75, .im = -0.25 },
        .result_scale = .{ .re = -0.0, .im = 0.0 },
    }, &report);
    for (0..n) |j| {
        for (0..m) |i| {
            var real: f64 = 0;
            var imag: f64 = 0;
            for (0..k) |p| {
                const left = a_values[i + p * lda];
                const right = b_values[j + p * ldb];
                real += left.re * right.re + left.im * right.im;
                imag += left.im * right.re - left.re * right.im;
            }
            const value = c_values[i + j * ldc];
            try std.testing.expectEqual(0.75 * real + 0.25 * imag, value.re);
            try std.testing.expectEqual(0.75 * imag - 0.25 * real, value.im);
        }
        for (m..ldc) |i| try std.testing.expectEqual(padding, c_values[i + j * ldc]);
    }
}

fn readTnTestMxcsr() u32 {
    var control: u32 = undefined;
    asm volatile ("stmxcsr %[control]"
        : [control] "=m" (control),
        :
        : .{ .memory = true });
    return control;
}

fn writeTnTestMxcsr(control: u32) void {
    if (@import("builtin").zig_backend == .stage2_x86_64) {
        asm volatile ("ldmxcsr %[control]"
            :
            : [control] "m" (control),
            : .{ .memory = true });
    } else {
        asm volatile ("ldmxcsr (%[control])"
            :
            : [control] "r" (&control),
            : .{ .memory = true });
    }
}

test "explicit C128 transpose product preserves finite extremes and padding" {
    const explicit = surface.explicit;
    const C128 = surface.ComplexF64;
    const m = 3;
    const n = 3;
    const k = 33;
    const lda = k + 2;
    const ldb = k + 3;
    const ldc = m + 2;
    const zero: C128 = .{ .re = 0, .im = 0 };
    const padding: C128 = .{ .re = 19, .im = -37 };
    const poison: C128 = .{ .re = std.math.nan(f64), .im = std.math.nan(f64) };

    var av: [lda * m]C128 = @splat(padding);
    var bv: [ldb * n]C128 = @splat(padding);
    var cv: [ldc * n]C128 = @splat(padding);
    for (0..m) |i| {
        @memset(av[i * lda ..][0..k], zero);
        av[i * lda] = .{ .re = 1, .im = 2 };
    }
    for (0..n) |j| {
        @memset(bv[j * ldb ..][0..k], zero);
        bv[j * ldb] = .{ .re = 0x1.cp1022, .im = -0x1p1022 };
        @memset(cv[j * ldc ..][0..m], poison);
    }
    const a = try surface.constMatrix(C128, &av, .{ .row_count = k, .column_count = m, .leading_dimension = lda });
    const b = try surface.constMatrix(C128, &bv, .{ .row_count = k, .column_count = n, .leading_dimension = ldb });
    const c = try surface.matrix(C128, &cv, .{ .row_count = m, .column_count = n, .leading_dimension = ldc });
    var resources = explicit.SerialResources.init(std.testing.allocator, 4096);
    var context = resources.initContext();
    var report: explicit.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }

    const is_x86_64 = @import("builtin").target.cpu.arch == .x86_64;
    const original = if (comptime is_x86_64) readTnTestMxcsr() else 0;
    defer if (comptime is_x86_64) writeTnTestMxcsr(original);
    if (comptime is_x86_64) writeTnTestMxcsr(original & ~@as(u32, 0x3f));
    try surface.dense.matrixMultiplyC128TN(&context, .{
        .left_matrix = a.transposed(),
        .right_matrix = b,
        .result_matrix = c,
        .product_scale = .{ .re = 1, .im = 0 },
        .result_scale = .{ .re = -0.0, .im = 0 },
    }, &report);
    if (comptime is_x86_64) try std.testing.expectEqual(original & ~@as(u32, 0x3f), readTnTestMxcsr());
    for (0..n) |j| {
        for (0..m) |i| {
            try std.testing.expectEqual(@as(f64, 0x1.ep1023), cv[j * ldc + i].re);
            try std.testing.expectEqual(@as(f64, 0x1.4p1023), cv[j * ldc + i].im);
        }
        for (m..ldc) |i| try std.testing.expectEqual(padding, cv[j * ldc + i]);
    }
}

fn expectIndefiniteMetricRejection(context: *surface.explicit.Context, report: *surface.explicit.CallReport) !void {
    const builtin = @import("builtin");
    if (comptime builtin.target.cpu.arch != .x86_64 or builtin.zig_backend != .stage2_llvm or
        (builtin.target.os.tag != .linux and
            !(builtin.target.os.tag == .windows and builtin.target.abi == .gnu))) return;

    const C128 = surface.ComplexF64;
    const zero: C128 = .{ .re = 0, .im = 0 };
    const a = [9]C128{
        .{ .re = 1, .im = 0 }, zero,                  zero,
        zero,                  .{ .re = 2, .im = 0 }, zero,
        zero,                  zero,                  .{ .re = 3, .im = 0 },
    };
    // Its determinant is -2^-118. Rounding the Cholesky square one bit low
    // can leave a positive third pivot.
    const entries = [9]f64{ 1, 0x1p-58, 0x1p-57, 0x1p-58, 0.25, 0.25, 0x1p-57, 0.25, 0.25 };
    var metric: [9]C128 = undefined;
    for (&metric, entries) |*z, value| z.* = .{ .re = value, .im = 0 };

    var eigenvalues: [4]f64 = @splat(-19);
    const canary: C128 = .{ .re = -71.25, .im = 103.5 };
    var eigenvectors: [12]C128 = @splat(canary);
    const result = try surface.dense.generalizedEigen.hermitianC128Ql(context, .{
        .matrix = .{ .values = &a, .row_count = 3, .column_count = 3, .leading_dimension = 3 },
        .metric = .{ .values = &metric, .row_count = 3, .column_count = 3, .leading_dimension = 3 },
        .eigenvalues = &eigenvalues,
        .eigenvectors = .{ .values = &eigenvectors, .row_count = 3, .column_count = 3, .leading_dimension = 4 },
    }, report);
    try std.testing.expectEqual(.not_positive_definite, result.status);
    try std.testing.expectEqual(@as(usize, 3), result.failing_pivot);
    try std.testing.expectEqual(@as(usize, 0), result.iterations);
    try std.testing.expectEqual(.unchanged, report.output);
    for (eigenvalues) |x| try std.testing.expectEqual(@as(f64, -19), x);
    for (eigenvectors) |x| try std.testing.expectEqual(canary, x);
}

fn nearestTrialControls() bool {
    switch (@import("builtin").target.cpu.arch) {
        .x86_64 => {
            var mxcsr: u32 = undefined;
            asm volatile ("stmxcsr %[value]"
                : [value] "=m" (mxcsr),
                :
                : .{ .memory = true });
            return mxcsr & 0xffc0 == 0x1f80;
        },
        .aarch64, .aarch64_be => {
            const fpcr = asm volatile ("mrs %[value], fpcr"
                : [value] "=r" (-> u64),
            );
            return fpcr == 0;
        },
        else => return false,
    }
}

test "standard Hermitian spectrum reads one triangle and preserves padded storage" {
    if (!nearestTrialControls()) return error.SkipZigTest;
    const C = surface.ComplexF64;
    const eig = surface.eigensolver;
    const pad = C{ .re = -9, .im = 13 };
    const poison = C{ .re = std.math.nan(f64), .im = std.math.nan(f64) };
    const alloc = std.testing.allocator;
    // A tridiagonal with diagonal 2 and subdiagonal i is unitarily
    // equivalent to the real one-dimensional Dirichlet Laplacian.
    for ([_]usize{ 1, 2, 7, 64, 67 }) |n| {
        const ld = n + 1;
        const a = try alloc.alloc(C, n * ld);
        defer alloc.free(a);
        const z = try alloc.alloc(C, n * ld);
        defer alloc.free(z);
        const spectrum = try alloc.alloc(f64, n + 1);
        defer alloc.free(spectrum);
        const first = try alloc.alloc(f64, n);
        defer alloc.free(first);
        for ([_]bool{ true, false }) |lower| {
            @memset(a, poison);
            for (0..n) |j| {
                a[j * ld + j].re = 2;
                for (j + 1..n) |i| {
                    a[if (lower) j * ld + i else i * ld + j] = .{
                        .re = 0,
                        .im = if (i != j + 1) 0 else if (lower) 1 else -1,
                    };
                }
            }
            const copy = try alloc.dupe(C, a);
            defer alloc.free(copy);
            for ([_]bool{ false, true }) |vectors| {
                const needed = try eig.hermitianC128NativeWorkspace(n, vectors);
                const count = if (vectors) 3 * n * n else n * n + 2 * n;
                try std.testing.expectEqual(count * @sizeOf(C), needed.bytes);
                var resources = surface.execution.SerialResources.init(alloc, needed.bytes);
                var context = resources.initContext();
                var report: surface.execution.CallReport = .{};
                defer {
                    _ = context.requestClose();
                    if (context.tryProgressClose(&report) != .closed) @panic("live native resource");
                }
                @memset(z, pad);
                @memset(spectrum, -7);
                const result = try eig.hermitianC128Native(&context, .{
                    .matrix = .{ .values = a, .row_count = n, .column_count = n, .leading_dimension = ld },
                    .triangle = if (lower) .lower else .upper,
                    .eigenvalues = spectrum,
                    .eigenvectors = if (vectors) .{ .values = z, .row_count = n, .column_count = n, .leading_dimension = ld } else null,
                }, &report);
                try std.testing.expectEqual(.converged, result.status);
                try std.testing.expectEqual(.complete, report.output);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(copy), std.mem.sliceAsBytes(a));
                try std.testing.expectEqual(@as(f64, -7), spectrum[n]);
                if (!vectors) {
                    @memcpy(first, spectrum[0..n]);
                    continue;
                }
                try std.testing.expectEqualSlices(f64, first, spectrum[0..n]);
                for (spectrum[0..n], 0..) |w, j| {
                    const angle = std.math.pi * @as(f64, @floatFromInt(j + 1)) / @as(f64, @floatFromInt(n + 1));
                    try std.testing.expectApproxEqAbs(2 - 2 * @cos(angle), w, 1e-12);
                    const column = z[j * ld ..][0..n];
                    try std.testing.expectEqual(pad, z[j * ld + n]);
                    var norm: f64 = 0;
                    for (column, 0..) |v, i| {
                        const zero = C{ .re = 0, .im = 0 };
                        const left = if (i == 0) zero else column[i - 1];
                        const right = if (i + 1 == n) zero else column[i + 1];
                        try std.testing.expect(@abs((2 - w) * v.re - left.im + right.im) < 1e-12);
                        try std.testing.expect(@abs((2 - w) * v.im + left.re - right.re) < 1e-12);
                        norm += v.re * v.re + v.im * v.im;
                    }
                    try std.testing.expectApproxEqAbs(@as(f64, 1), norm, 1e-12);
                }
            }
        }
    }
}

test "standard Hermitian native errors leave both outputs intact and return scratch" {
    const C = surface.ComplexF64;
    const eig = surface.eigensolver;
    const expectError = std.testing.expectError;
    const expectEqual = std.testing.expectEqual;
    const limit = (try eig.hermitianC128NativeWorkspace(2, true)).bytes;
    try expectError(error.ExtentOverflow, eig.hermitianC128NativeWorkspace(std.math.maxInt(usize), false));
    var resources = surface.execution.SerialResources.init(std.testing.allocator, 0);
    var context = resources.initContext();
    var report: surface.execution.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live native resource");
    }
    const empty = try eig.hermitianC128Native(&context, .{
        .matrix = .{ .values = &.{}, .row_count = 0, .column_count = 0, .leading_dimension = 0 },
        .eigenvalues = &.{},
    }, &report);
    try expectEqual(.converged, empty.status);
    try expectEqual(.complete, report.output);
    const mark = C{ .re = -18, .im = 7 };
    var a = [_]C{ .{ .re = 2, .im = 0 }, .{ .re = 0, .im = 1 }, mark, .{ .re = 2, .im = 0 } };
    var out: [5]C = @splat(mark);
    var w = [_]f64{ -4, -3 };
    var args = eig.HermitianC128Native{
        .matrix = .{ .values = &a, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &w,
        .eigenvectors = .{ .values = &out, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
    };
    const run = eig.hermitianC128Native;
    if (!nearestTrialControls()) {
        try expectError(error.UnsupportedFloatingPointMode, run(&context, args, &report));
        return;
    }
    var invalid = args;
    invalid.eigenvalues = @as([*]f64, @ptrCast(&out[4]))[0..2];
    try expectError(error.AliasingNotAllowed, run(&context, invalid, &report));
    invalid.eigenvalues = @as([*]f64, @ptrCast(@alignCast(&report)))[0..2];
    report.output = .complete;
    try expectError(error.AliasingNotAllowed, run(&context, invalid, &report));
    try expectEqual(.complete, report.output);
    invalid = args;
    invalid.matrix.leading_dimension = 1;
    try expectError(error.InvalidLeadingDimension, run(&context, invalid, &report));
    a[1].im = std.math.nan(f64);
    try expectError(error.NonFiniteInput, run(&context, args, &report));
    a[1].im = 1;
    resources.scratch_limit = limit - 1;
    try expectError(error.ResourceBudgetExceeded, run(&context, args, &report));
    resources.scratch_limit = limit;
    args.max_iterations = 0;
    const stopped = try run(&context, args, &report);
    try expectEqual(.iteration_limit, stopped.status);
    try expectEqual(@as(usize, 0), stopped.iterations);
    try expectEqual(@as(usize, 1), stopped.unconverged);
    try expectEqual(.unchanged, report.output);
    args.max_iterations = null;
    a[1].im = 0x1p-1074;
    try expectEqual(.range_limit, (try run(&context, args, &report)).status);
    try expectEqual(.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &.{ -4, -3 }, &w);
    for (out) |v| try expectEqual(mark, v);
    // The smallest complex subdiagonal has a rounded, subnormal norm.
    // Direct division by that norm would form the non-unit phase (1, 1).
    a[0].re = 0.5;
    a[3].re = 0.75;
    a[1].re = 0x1p-1074;
    try expectEqual(.converged, (try run(&context, args, &report)).status);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), w[0], 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), w[1], 1e-14);
    try expectEqual(.complete, report.output);
    for ([_]usize{ 0, 2 }) |j| {
        var norm: f64 = 0;
        for (out[j..][0..2]) |v| norm += v.re * v.re + v.im * v.im;
        try std.testing.expectApproxEqAbs(@as(f64, 1), norm, 1e-14);
    }
}

test "Hermitian certificates still check the original matrix across underflow and unresolved gaps" {
    const C = surface.ComplexF64;
    const eig = surface.eigensolver;
    const expect = std.testing.expect;
    const expectEqual = std.testing.expectEqual;
    const zero: C = .{ .re = 0, .im = 0 };
    const least: f64 = @bitCast(@as(u64, 1));
    const pad: C = .{ .re = 17, .im = -91 };
    for ([_]usize{ 2, 17, 65, 97 }) |n| {
        const ld = n + 1;
        const matrix = try std.testing.allocator.alloc(C, ld * n);
        defer std.testing.allocator.free(matrix);
        const metric = try std.testing.allocator.alloc(C, ld * n);
        defer std.testing.allocator.free(metric);
        const vectors = try std.testing.allocator.alloc(C, ld * n);
        defer std.testing.allocator.free(vectors);
        const values = try std.testing.allocator.alloc(f64, n);
        defer std.testing.allocator.free(values);
        @memset(matrix, zero);
        @memset(metric, zero);
        @memset(vectors, pad);
        for (0..n) |j| {
            matrix[j * ld + j].re = @floatFromInt(4 * (j + 1));
            metric[j * ld + j].re = 1;
        }
        // Scaling the trial can round this off-diagonal to zero. Its
        // residual must still be bounded against the original matrix.
        matrix[1].re = least;
        matrix[ld].re = least;
        const workspace = try eig.hermitianC128Workspace(n);
        var resources = surface.execution.SerialResources.init(std.testing.allocator, workspace.bytes);
        var context = resources.initContext();
        var report: surface.execution.CallReport = .{};
        defer {
            _ = context.requestClose();
            if (context.tryProgressClose(&report) != .closed) @panic("live trial resource");
        }
        const args = eig.HermitianC128Ql{
            .matrix = .{ .values = matrix, .row_count = n, .column_count = n, .leading_dimension = ld },
            .metric = .{ .values = metric, .row_count = n, .column_count = n, .leading_dimension = ld },
            .eigenvectors = .{ .values = vectors, .row_count = n, .column_count = n, .leading_dimension = ld },
            .eigenvalues = values,
        };
        const separated = try eig.hermitianC128QlCertified(&context, args, &report);
        try expectEqual(.converged, separated.result.status);
        try expectEqual(.complete, report.output);
        if (nearestTrialControls()) try expectEqual(.certified_binary64, separated.path);
        for (values, 0..) |lambda, j| {
            try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(4 * (j + 1))), lambda, 1e-11);
            try expectEqual(pad, vectors[j * ld + n]);
            try expect(@abs(@abs(vectors[j * ld + j].re) - 1.0) < 1e-12 or @abs(@abs(vectors[j * ld + j].im) - 1.0) < 1e-12);
        }
        try expectEqual(@as(u64, 1), @as(u64, @bitCast(matrix[ld].re)));
        if (n != 2) continue;
        // A one-ulp gap must not pass the interval-separation test.
        matrix[ld + 1].re = 4 + 0x1p-50;
        const wide = try eig.hermitianC128Ql(&context, args, &report);
        const wide_values = values[0..2].*;
        const wide_vectors = vectors[0..6].*;
        const close = try eig.hermitianC128QlCertified(&context, args, &report);
        try expectEqual(.binary128, close.path);
        try expectEqual(wide, close.result);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&wide_values), std.mem.sliceAsBytes(values));
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&wide_vectors), std.mem.sliceAsBytes(vectors));
    }
}

test "explicit ordered NT needs bounded metadata and leaves output alone on rejection" {
    const explicit = surface.explicit;
    const m = 3;
    const n = 3;
    const k = 521;
    const lda = m + 1;
    const ldb = n + 1;
    const ldc = m + 1;
    const a: [lda * k]f64 = @splat(1);
    const b: [ldb * k]f64 = @splat(2);
    const padding: f64 = -41;
    const initial: [ldc * n]f64 = @splat(padding);
    var output = initial;
    const args: explicit.MatrixProductF64 = .{
        .left_matrix = try surface.constMatrix(f64, &a, .{ .row_count = m, .column_count = k, .leading_dimension = lda }),
        .right_matrix = (try surface.constMatrix(f64, &b, .{ .row_count = n, .column_count = k, .leading_dimension = ldb })).transposed(),
        .result_matrix = try surface.matrix(f64, &output, .{ .row_count = m, .column_count = n, .leading_dimension = ldc }),
        .product_scale = 1,
        .result_scale = 0,
    };
    var counted = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var resources = explicit.SerialResources.init(counted.allocator(), 4096);
    var context = resources.initContext();
    var report: explicit.CallReport = .{};
    defer {
        _ = context.requestClose();
        if (context.tryProgressClose(&report) != .closed) @panic("live execution resource");
    }

    try std.testing.expectError(error.ResourceBudgetExceeded, explicit.matrixMultiplyF64NT(&context, args, &report));
    try std.testing.expectEqual(.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &initial, &output);
    try std.testing.expectEqual(@as(usize, 0), counted.allocations);

    // A busy serial provider rejects the batch before invoking a task.
    resources.running.store(true, .monotonic);
    try std.testing.expectError(error.ProviderBusy, explicit.matrixMultiplyF64NTOrdered(&context, args, &report));
    resources.running.store(false, .monotonic);
    try std.testing.expectEqual(.rejected, report.provider.state);
    try std.testing.expectEqual(.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &initial, &output);
    try std.testing.expectEqual(@as(usize, 1), counted.allocations);
    try std.testing.expectEqual(counted.allocations, counted.deallocations);

    try explicit.matrixMultiplyF64NTOrdered(&context, args, &report);
    try std.testing.expectEqual(.quiescent, report.provider.state);
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqual(@as(u64, 1), report.provider.callbacks_completed);
    try std.testing.expectEqual(@as(usize, 2), counted.allocations);
    try std.testing.expectEqual(counted.allocations, counted.deallocations);
    for (0..n) |j| {
        for (0..m) |i| try std.testing.expectEqual(@as(f64, 2 * k), output[j * ldc + i]);
        try std.testing.expectEqual(padding, output[j * ldc + m]);
    }
}

fn applyDiagonalF64(raw: ?*anyopaque, _: *surface.explicit.Context, input: surface.explicit.ConstColumnMajorMatrix(f64), output: surface.explicit.ColumnMajorMatrix(f64)) anyerror!void {
    if (raw) |state| {
        const remaining: *usize = @ptrCast(@alignCast(state));
        if (remaining.* == 0) return error.RejectedSpectralAction;
        remaining.* -= 1;
    }
    for (0..input.column_count) |j| {
        output.values[j * output.leading_dimension] = 0;
        output.values[j * output.leading_dimension + 1] = 2 * input.values[j * input.leading_dimension + 1];
    }
}

fn expectExplicitF64Ql(context: *surface.explicit.Context, report: *surface.explicit.CallReport) !void {
    const Eigen = surface.explicit.eigen;
    // With D = diag(1, 2, 1), D^-1 H D^-1 has diagonal 2 and two unit couplings.
    const h = [_]f64{ 2, 0, 1, 0, 8, 2, 1, 2, 2 };
    const metric_diagonal = [_]f64{ 1, 4, 1 };
    const value_canaries = [_]f64{ 99, 99, 99, 99 };
    const vector_canaries: [12]f64 = @splat(99);
    var values = value_canaries;
    var vectors = vector_canaries;
    var args: Eigen.SymmetricF64Ql = .{
        .matrix = .{ .values = &h, .row_count = 3, .column_count = 3, .leading_dimension = 3 },
        .metric = .{ .values = &.{ 1, 0, 0, 0, 4, 0, 0, 0, 1 }, .row_count = 3, .column_count = 3, .leading_dimension = 3 },
        .eigenvalues = &values,
        .eigenvectors = .{ .values = &vectors, .row_count = 3, .column_count = 3, .leading_dimension = 4 },
    };
    for ([_]usize{ 0, 1 }) |budget| {
        args.max_iterations = budget;
        const limited = try Eigen.symmetricF64Ql(context, args, report);
        try std.testing.expectEqual(.iteration_limit, limited.status);
        try std.testing.expectEqual(budget, limited.iterations);
        try std.testing.expectEqual(.unchanged, report.output);
        try std.testing.expectEqualSlices(f64, &value_canaries, &values);
        try std.testing.expectEqualSlices(f64, &vector_canaries, &vectors);
        const snapshot = context.snapshot();
        try std.testing.expectEqual(@as(usize, 0), snapshot.active_operations);
        try std.testing.expectEqual(@as(usize, 0), snapshot.resource_pins);
    }

    args.max_iterations = null;
    const result = try Eigen.symmetricF64Ql(context, args, report);
    try std.testing.expectEqual(.converged, result.status);
    try std.testing.expect(result.iterations > 1);
    try std.testing.expectEqual(.complete, report.output);
    const root_two = @sqrt(@as(f64, 2));
    for ([_]f64{ 2 - root_two, 2, 2 + root_two }, 0..) |expected, j| {
        try std.testing.expectApproxEqAbs(expected, values[j], 1e-12);
        const vector = vectors[j * 4 ..][0..3];
        for (metric_diagonal, 0..) |weight, row| {
            var action: f64 = 0;
            for (vector, 0..) |component, col| action += h[row + 3 * col] * component;
            try std.testing.expectApproxEqAbs(values[j] * weight * vector[row], action, 1e-12);
        }
        for (0..j + 1) |i| {
            const other = vectors[i * 4 ..][0..3];
            var gram: f64 = 0;
            for (vector, other, metric_diagonal) |a, b, weight| gram += a * b * weight;
            try std.testing.expectApproxEqAbs(@as(f64, if (i == j) 1 else 0), gram, 1e-12);
        }
        try std.testing.expectEqual(@as(f64, 99), vectors[j * 4 + 3]);
    }
    try std.testing.expectEqual(@as(f64, 99), values[3]);
    const snapshot = context.snapshot();
    try std.testing.expectEqual(@as(usize, 0), snapshot.active_operations);
    try std.testing.expectEqual(@as(usize, 0), snapshot.resource_pins);
}

fn expectExplicitF64QlScaling(context: *surface.explicit.Context, report: *surface.explicit.CallReport) !void {
    const Eigen = surface.explicit.eigen;
    const large: f64 = 0x1p1000;
    const coupling: f64 = 0x1p998;
    const small: f64 = 0x1.8p-73;
    const value_canaries: [5]f64 = @splat(99);
    const vector_canaries: [20]f64 = @splat(99);
    var values = value_canaries;
    var vectors = vector_canaries;
    const disconnected = [_]f64{
        large,    0,     coupling, 0,
        0,        large, 0,        0,
        coupling, 0,     large,    0,
        0,        0,     0,        small,
    };
    const identity = [_]f64{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
    var args: Eigen.SymmetricF64Ql = .{
        .matrix = .{ .values = &disconnected, .row_count = 4, .column_count = 4, .leading_dimension = 4 },
        .metric = .{ .values = &identity, .row_count = 4, .column_count = 4, .leading_dimension = 4 },
        .eigenvalues = &values,
        .eigenvectors = .{ .values = &vectors, .row_count = 4, .column_count = 4, .leading_dimension = 5 },
    };
    const sorted = try Eigen.symmetricF64Ql(context, args, report);
    try std.testing.expectEqual(.converged, sorted.status);
    try std.testing.expectEqual(.complete, report.output);
    try std.testing.expectEqual(small, values[0]);
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 0 }, vectors[0..3]);
    try std.testing.expectEqual(@as(f64, 1), @abs(vectors[3]));
    for ([_]f64{ 0.75, 1, 1.25 }, 1..) |expected, i| {
        try std.testing.expectApproxEqAbs(expected, std.math.ldexp(values[i], -1000), 1e-14);
    }
    try std.testing.expectEqual(@as(f64, 99), values[4]);
    for (0..4) |i| try std.testing.expectEqual(@as(f64, 99), vectors[5 * i + 4]);

    values = value_canaries;
    vectors = vector_canaries;
    args.matrix = .{ .values = &.{ large, 0x1p-101, 0x1p-101, 0x1p-100 }, .row_count = 2, .column_count = 2, .leading_dimension = 2 };
    args.metric = .{ .values = &.{ 1, 0, 0, 1 }, .row_count = 2, .column_count = 2, .leading_dimension = 2 };
    args.eigenvectors.row_count = 2;
    args.eigenvectors.column_count = 2;
    const rejected = try Eigen.symmetricF64Ql(context, args, report);
    try std.testing.expectEqual(.nonfinite_arithmetic, rejected.status);
    try std.testing.expectEqual(@as(usize, 0), rejected.iterations);
    try std.testing.expectEqual(.unchanged, report.output);
    try std.testing.expectEqualSlices(f64, &value_canaries, &values);
    try std.testing.expectEqualSlices(f64, &vector_canaries, &vectors);
    const snapshot = context.snapshot();
    try std.testing.expectEqual(@as(usize, 0), snapshot.active_operations);
    try std.testing.expectEqual(@as(usize, 0), snapshot.resource_pins);
}

fn expectCertifiedHermitianNative() !void {
    const Explicit = surface.explicit;
    const Complex = surface.ComplexF64;
    // Leave one residual row after the supported two- or four-lane batches.
    const n = 17;
    const ld = n + 3;
    const zero: Complex = .{ .re = 0, .im = 0 };
    const canary: Complex = .{ .re = 99, .im = -99 };
    const phase = [_]Complex{
        .{ .re = 1, .im = 0 },  .{ .re = 0, .im = 1 },
        .{ .re = -1, .im = 0 }, .{ .re = 0, .im = -1 },
    };
    var h: [n * ld]Complex = @splat(canary);
    var metric: [n * ld]Complex = @splat(canary);
    var vectors: [n * ld]Complex = @splat(canary);
    var values: [n + 1]f64 = @splat(99);

    // Q is a phased Householder reflector. H=D Q Lambda Q^H D and
    // metric=D^2 have strictly separated eigenvalues 1 through n.
    for (0..n) |j| {
        @memset(metric[j * ld ..][0..n], zero);
        const dj: f64 = @floatFromInt(1 + j % 2);
        metric[j + j * ld].re = dj * dj;
        for (j..n) |i| {
            const di: f64 = @floatFromInt(1 + i % 2);
            const pair: f64 = @floatFromInt(i + j + 2);
            const diagonal: f64 = if (i == j) @floatFromInt(i + 1) else 0;
            const entry = di * dj * (diagonal + 2 * (@as(f64, n + 1) - pair) / n);
            const p = phase[(i + 4 - j % 4) % 4];
            const lower: Complex = .{ .re = p.re * entry, .im = if (i == j) 0 else p.im * entry };
            h[i + j * ld] = lower;
            if (i != j) h[j + i * ld] = .{ .re = lower.re, .im = -lower.im };
        }
    }

    const workspace = try Explicit.eigen.hermitianC128Workspace(n);
    var resources = Explicit.SerialResources.init(std.testing.allocator, workspace.bytes);
    var context = resources.initContext();
    var report: Explicit.CallReport = .{};
    defer {
        _ = context.requestClose();
        std.testing.expectEqual(.closed, context.tryProgressClose(&report)) catch unreachable;
    }
    const result = try Explicit.eigen.hermitianC128QlCertified(&context, .{
        .matrix = .{ .values = &h, .row_count = n, .column_count = n, .leading_dimension = ld },
        .metric = .{ .values = &metric, .row_count = n, .column_count = n, .leading_dimension = ld },
        .eigenvalues = &values,
        .eigenvectors = .{ .values = &vectors, .row_count = n, .column_count = n, .leading_dimension = ld },
    }, &report);
    try std.testing.expectEqual(.converged, result.result.status);
    try std.testing.expectEqual(.complete, report.output);

    const native_controls = switch (@import("builtin").target.cpu.arch) {
        .x86_64 => control: {
            var mxcsr: u32 = undefined;
            asm volatile ("stmxcsr %[value]"
                : [value] "=m" (mxcsr),
                :
                : .{ .memory = true });
            break :control mxcsr & 0xffc0 == 0x1f80;
        },
        .aarch64, .aarch64_be => control: {
            const fpcr = asm volatile ("mrs %[value], fpcr"
                : [value] "=r" (-> u64),
            );
            break :control fpcr == 0;
        },
        else => false,
    };
    try std.testing.expectEqual(if (native_controls) @as(@TypeOf(result.path), .certified_binary64) else .binary128, result.path);

    try std.testing.expectEqual(@as(f64, 99), values[n]);
    for (0..n) |j| {
        const eigenvalue: f64 = @floatFromInt(j + 1);
        try std.testing.expectApproxEqAbs(eigenvalue, values[j], 1e-11);
        var overlap = zero;
        for (0..n) |i| {
            const magnitude: f64 = (if (i == j) @as(f64, 1) else 0) - 2 / @as(f64, n);
            const di: f64 = @floatFromInt(1 + i % 2);
            const p = phase[i % 4];
            const x = vectors[i + j * ld];
            overlap.re += magnitude * di * (p.re * x.re + p.im * x.im);
            overlap.im += magnitude * di * (p.re * x.im - p.im * x.re);
        }
        try std.testing.expectApproxEqAbs(@as(f64, 1), overlap.re * overlap.re + overlap.im * overlap.im, 1e-10);
        for (vectors[j * ld + n ..][0 .. ld - n]) |entry| try std.testing.expectEqual(canary, entry);
    }
}

fn expectExplicitSolvers(context: *surface.explicit.Context, report: *surface.explicit.CallReport) !void {
    const Explicit = surface.explicit;
    const grid: Explicit.PeriodicSolveF64 = .{
        .shape = .{ 2, 1, 1 },
        .inv_h2 = .{ 1, 1, 1 },
        .max_iterations = 4,
        .absolute_tolerance_l2 = 1e-12,
        .relative_tolerance = 1e-12,
    };
    const requirements = try Explicit.periodicSolveRequirementsF64(grid);
    const grid_work = try std.testing.allocator.alloc(f64, requirements.workspace_elements);
    defer std.testing.allocator.free(grid_work);
    var solution = [_]f64{ 99, 99, 99 };
    var grid_report: Explicit.PeriodicSolveReportF64 = .{};
    try Explicit.periodicSolveF64(context, grid, &.{ 4, -4 }, &solution, grid_work, &grid_report);
    try std.testing.expectEqual(.published, grid_report.phase);
    try std.testing.expectEqual(.converged, grid_report.stop_reason);
    try std.testing.expectApproxEqAbs(@as(f64, 1), solution[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1), solution[1], 1e-12);
    try std.testing.expectEqual(@as(f64, 99), solution[2]);

    var no_iterations = grid;
    no_iterations.max_iterations = 0;
    solution = .{ 8, 6, 99 };
    try Explicit.periodicSolveWithInitialF64(context, no_iterations, &.{ 4, -4 }, &solution, &solution, grid_work, &grid_report);
    try std.testing.expectEqual(.published, grid_report.phase);
    try std.testing.expectEqual(@as(usize, 0), grid_report.solver.?.iterations);
    try std.testing.expectEqualSlices(f64, &.{ 1, -1, 99 }, &solution);

    var eigenvalues = [_]f64{ 99, 99, 99 };
    var real_vectors: [6]f64 = @splat(99);
    const real = try Explicit.eigen.symmetricF64(context, .{
        .matrix = .{ .values = &.{ 2, 0, 0, 6 }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .metric = .{ .values = &.{ 1, 0, 0, 2 }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &eigenvalues,
        .eigenvectors = .{ .values = &real_vectors, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
    }, report);
    try std.testing.expectEqual(.converged, real.status);
    try std.testing.expectApproxEqAbs(@as(f64, 2), eigenvalues[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3), eigenvalues[1], 1e-12);
    try std.testing.expectEqual(@as(f64, 99), eigenvalues[2]);
    try std.testing.expectEqual(@as(f64, 99), real_vectors[2]);
    try std.testing.expectEqual(@as(f64, 99), real_vectors[5]);

    const Complex = surface.ComplexF64;
    const zero: Complex = .{ .re = 0, .im = 0 };
    const one: Complex = .{ .re = 1, .im = 0 };
    const two: Complex = .{ .re = 2, .im = 0 };
    const upper: Complex = .{ .re = 0, .im = -1 };
    const lower: Complex = .{ .re = 0, .im = 1 };
    var complex_vectors: [4]Complex = undefined;
    const complex = try Explicit.eigen.hermitianC128(context, .{
        .matrix = .{ .values = &.{ two, lower, upper, two }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .metric = .{ .values = &.{ one, zero, zero, one }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &eigenvalues,
        .eigenvectors = .{ .values = &complex_vectors, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
    }, report);
    try std.testing.expectEqual(.converged, complex.status);
    try std.testing.expectApproxEqAbs(@as(f64, 1), eigenvalues[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3), eigenvalues[1], 1e-12);

    const eigen_decls = std.meta.declarations(Explicit.eigen);
    const expected_decls = .{
        "SymmetricF64",           "SymmetricF64Ql",           "HermitianC128",         "HermitianC128Ql",     "WorkspaceRequirement",
        "symmetricF64",           "symmetricF64Ql",           "symmetricF64Workspace", "hermitianC128",       "hermitianC128Ql",
        "hermitianC128Workspace", "hermitianC128QlCertified", "HermitianC128Native",   "hermitianC128Native", "hermitianC128NativeWorkspace",
    };
    try std.testing.expectEqual(expected_decls.len, eigen_decls.len);
    inline for (expected_decls) |name| try std.testing.expect(@hasDecl(Explicit.eigen, name));
    try std.testing.expectEqual(@as(usize, 0), (try Explicit.eigen.symmetricF64Workspace(0)).bytes);
    try std.testing.expectError(error.InvalidLength, Explicit.eigen.hermitianC128Workspace(0));
    try std.testing.expectError(error.ExtentOverflow, Explicit.eigen.symmetricF64Workspace(std.math.maxInt(usize)));
    try std.testing.expectError(error.ExtentOverflow, Explicit.eigen.hermitianC128Workspace(std.math.maxInt(usize)));
    try expectExplicitF64Ql(context, report);
    try expectExplicitF64QlScaling(context, report);

    const canary: Complex = .{ .re = 99, .im = -99 };
    var ql_vectors: [6]Complex = @splat(canary);
    @memset(&eigenvalues, 99);
    var ql_args: Explicit.eigen.HermitianC128Ql = .{
        .matrix = .{ .values = &.{ two, lower, upper, two }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .metric = .{ .values = &.{ one, zero, zero, one }, .row_count = 2, .column_count = 2, .leading_dimension = 2 },
        .eigenvalues = &eigenvalues,
        .eigenvectors = .{ .values = &ql_vectors, .row_count = 2, .column_count = 2, .leading_dimension = 3 },
        .max_iterations = 0,
    };
    const unstarted = try Explicit.eigen.hermitianC128Ql(context, ql_args, report);
    try std.testing.expectEqual(.iteration_limit, unstarted.status);
    try std.testing.expectEqual(@as(usize, 0), unstarted.iterations);
    try std.testing.expectEqualSlices(f64, &.{ 99, 99, 99 }, &eigenvalues);
    try std.testing.expectEqualSlices(Complex, &@as([6]Complex, @splat(canary)), &ql_vectors);

    ql_args.max_iterations = null;
    const ql = try Explicit.eigen.hermitianC128Ql(context, ql_args, report);
    try std.testing.expectEqual(.converged, ql.status);
    try std.testing.expect(ql.iterations > 0);
    try std.testing.expectApproxEqAbs(@as(f64, 1), eigenvalues[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3), eigenvalues[1], 1e-12);
    try std.testing.expectEqual(@as(f64, 99), eigenvalues[2]);
    try std.testing.expectEqual(canary, ql_vectors[2]);
    try std.testing.expectEqual(canary, ql_vectors[5]);

    const low: Complex = .{ .re = 0x1p-1000, .im = 0 };
    const high: Complex = .{ .re = 0x1p1000, .im = 0 };
    ql_args.metric.values = &.{ low, zero, zero, high };
    ql_args.matrix.values = &.{
        .{ .re = 0x1p-999, .im = 0 }, lower, upper,
        .{ .re = 0x1p1001, .im = 0 },
    };
    const scaled_ql = try Explicit.eigen.hermitianC128Ql(context, ql_args, report);
    try std.testing.expectEqual(.converged, scaled_ql.status);
    try std.testing.expectApproxEqAbs(@as(f64, 1), eigenvalues[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3), eigenvalues[1], 1e-12);
    try std.testing.expectEqual(canary, ql_vectors[2]);
    try std.testing.expectEqual(canary, ql_vectors[5]);

    ql_args.metric.values = &.{ one, zero, zero, one };
    ql_args.matrix.values = &.{ one, lower, upper, .{ .re = 1 + 0x1p-51, .im = 0 } };
    const wide_near_zero = try Explicit.eigen.hermitianC128Ql(context, ql_args, report);
    try std.testing.expectEqual(.converged, wide_near_zero.status);
    try std.testing.expect(eigenvalues[0] > 0);
    const expected_values = eigenvalues;
    const expected_vectors = ql_vectors;
    @memset(&eigenvalues, 99);
    @memset(&ql_vectors, canary);
    const guarded_near_zero = try Explicit.eigen.hermitianC128QlCertified(context, ql_args, report);
    try std.testing.expectEqual(.converged, guarded_near_zero.result.status);
    try std.testing.expectEqual(.binary128, guarded_near_zero.path);
    try std.testing.expectEqual(wide_near_zero.iterations, guarded_near_zero.result.iterations);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected_values), std.mem.asBytes(&eigenvalues));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected_vectors), std.mem.asBytes(&ql_vectors));
    try expectCertifiedHermitianNative();

    const Spectral = Explicit.spectral;
    const input: Explicit.ConstColumnMajorMatrix(f64) = .{
        .values = &.{ 3, 4 },
        .row_count = 2,
        .column_count = 1,
        .leading_dimension = 2,
    };
    const series_length = try Spectral.workspaceElements(.series, 2, 1, 3);
    const moments_length = try Spectral.workspaceElements(.moments, 2, 1, 3);
    const impossible_orders = std.math.maxInt(isize) / @sizeOf(f64) + 1;
    try std.testing.expectError(error.ExtentOverflow, Spectral.workspaceElements(.series, 2, 1, impossible_orders));
    const work = try std.testing.allocator.alloc(f64, @max(series_length, moments_length));
    defer std.testing.allocator.free(work);
    var output = [_]f64{ 99, 99, 99, 99 };
    var spectral_report: Spectral.Report = .{};
    var series_args: Spectral.Series = .{
        .input = input,
        .output = .{ .values = &output, .row_count = 2, .column_count = 1, .leading_dimension = 3 },
        .workspace = work,
        .coefficients = &.{ 1, 2, 3 },
        .lower = 0,
        .upper = 2,
        .operator = .{ .apply = applyDiagonalF64 },
    };
    try Spectral.series(context, series_args, &spectral_report);
    try std.testing.expectEqualSlices(f64, &.{ 6, 24, 99, 99 }, &output);
    try std.testing.expect(spectral_report.output_complete);
    try std.testing.expectEqual(@as(usize, 2), spectral_report.callbacks_returned);
    var successful_callbacks: usize = 1;
    series_args.operator.context = &successful_callbacks;
    try std.testing.expectError(error.RejectedSpectralAction, Spectral.series(context, series_args, &spectral_report));
    try std.testing.expectEqualSlices(f64, &.{ 6, 24, 99, 99 }, &output);
    try std.testing.expect(!spectral_report.output_complete);
    try std.testing.expectEqual(.apply, spectral_report.phase);
    try std.testing.expectEqual(@as(?usize, 2), spectral_report.callback_order);
    try std.testing.expectEqual(@as(usize, 2), spectral_report.callbacks_returned);
    series_args.workspace = work[0 .. series_length - 1];
    try std.testing.expectError(error.InvalidView, Spectral.series(context, series_args, &spectral_report));
    try std.testing.expectEqualSlices(f64, &.{ 6, 24, 99, 99 }, &output);
    try std.testing.expect(!spectral_report.admission_attempted);
    try Spectral.moments(context, .{
        .input = input,
        .output = .{ .values = &output, .row_count = 3, .column_count = 1, .leading_dimension = 4 },
        .workspace = work,
        .orders = 3,
        .lower = 0,
        .upper = 2,
        .operator = .{ .apply = applyDiagonalF64 },
    }, &spectral_report);
    try std.testing.expectEqualSlices(f64, &.{ 25, 7, 25, 99 }, &output);
    try std.testing.expect(spectral_report.output_complete);
    try std.testing.expectEqual(@as(usize, 0), context.snapshot().active_operations);
    try std.testing.expectEqual(@as(usize, 0), context.snapshot().resource_pins);
}
