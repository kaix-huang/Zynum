// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Run with zig build example-patterns. Each call uses the same caller-owned
//! context. All vector storage is explicit in this example.
const std = @import("std");
const zynum = @import("zynum");
const Action = zynum.patterns.Operator(f64);
const C = zynum.ComplexF64;
const FFT = zynum.fft.NativePlan(C);

const Diagonal = struct {
    values: [3]f64,

    fn multiply(self: *const Diagonal, x: []const f64, y: []f64, _: []f64) !void {
        for (x, y, self.values) |v, *out, d| out.* = d * v;
    }
};

fn cycle(_: *const void, x: []const f64, y: []f64, _: []f64) !void {
    y[0] = x[2];
    y[1] = x[0];
    y[2] = x[1];
}

fn forward(plan: *const FFT, x: []const C, y: []C, _: []C) !void {
    // The enclosing pattern checks the result before publishing it.
    try plan.executeIeee(.forward, x, y);
}

fn krylovExample(context: *zynum.execution.Context, matrix: *const Action) !void {
    // The same callback suffices for a spectral estimate and a linear solve.
    // The probe has support in all three eigenspaces of this example.
    const sizes = try matrix.lanczosWorkspace(3);
    var work: [30]f64 = undefined;
    const interval = try matrix.lanczos(context, &.{ 1, 1, 1 }, .{
        .max_order = 3,
        .ritz_tolerance = 0,
    }, .{
        .vectors = work[0..sizes.vectors],
        .real = work[sizes.vectors..][0..sizes.real],
    });
    if (@abs(interval.minimum - 1) > 1e-12 or @abs(interval.maximum - 3) > 1e-12)
        return error.UnexpectedRitzValues;
    std.debug.print("Ritz estimates after {d} steps = [{d:.6}, {d:.6}]\n", .{ interval.order, interval.minimum, interval.maximum });

    // A degree-one approximation to the inverse is exact at 1 and 3.
    const inverse = Action.polynomial(matrix, &.{ 4.0 / 3.0, -1.0 / 3.0 });
    var x: [3]f64 = undefined;
    const report = try matrix.bicgstab(context, &.{ 1, 4, 9 }, &x, .{
        .max_iterations = 6,
        .relative_tolerance = 1e-12,
        .preconditioner = &inverse,
    }, work[0..try matrix.bicgstabWorkspace(&inverse)]);
    if (report.status != .converged) return error.IterativeSolveFailed;
    for (x, [_]f64{ 1, 2, 3 }) |value, reference| {
        if (@abs(value - reference) > 1e-11) return error.UnexpectedSolution;
    }
    std.debug.print("BiCGStab solution = {any}, residual L2 = {e}\n", .{ x, report.residual_norm });
}

fn periodicExample(context: *zynum.execution.Context) !void {
    const Solver = zynum.poisson.FourierPlanF64;
    const shape = [3]usize{ 2, 3, 4 };
    const sizes = comptime Solver.requirements(shape) catch unreachable;
    var roots: [sizes.table_elements]C = undefined;
    var weights: [sizes.multiplier_elements]f64 = undefined;
    const plan = try Solver.init(shape, .{ 1, 1, 1 }, &roots, &weights);
    var grid: [sizes.grid_elements]f64 = undefined;
    var lines: [sizes.line_elements]C = undefined;
    var rhs: [sizes.points]f64 = undefined;
    var u: [sizes.points]f64 = undefined;

    // For unit spacing the alternating z mode has eigenvalue 4. The
    // constant offset 17 belongs to the nullspace and is projected out.
    for (&rhs, 0..) |*v, i| v.* = if (i % 2 == 0) 21 else 13;
    const report = try plan.solve(context, &rhs, &u, .{ .grid = &grid, .lines = &lines }, .{
        .absolute_l2 = 1e-12,
        .relative = 1e-12,
    });
    if (report.status != .converged) return error.ResidualRejected;
    for (u, 0..) |v, i| {
        const expected: f64 = if (i % 2 == 0) 1 else -1;
        if (@abs(v - expected) > 1e-12) return error.UnexpectedSolution;
    }
    std.debug.print("Removed mean = {d}, residual L2 = {e}\n", .{ report.rhs_mean, report.residual_l2 });
}

fn chainExample(context: *zynum.execution.Context) !void {
    // A tridiagonal Dirichlet Laplacian. The sparse action, LU and Cholesky
    // all refer to the same operator on three interior sites.
    const Plan = zynum.explicit.PreparedCsrVector(f64, i32);
    const source: Plan.Source = .{
        .row_count = 3,
        .column_count = 3,
        .row_offsets = &.{ 0, 2, 5, 7 },
        .column_indices = &.{ 0, 1, 0, 1, 2, 1, 2 },
        .values = &.{ 2, -1, -1, 2, -1, -1, 2 },
    };
    var buffer: [512]u8 = undefined;
    var storage = std.heap.FixedBufferAllocator.init(&buffer);
    const plan = try Plan.create(storage.allocator(), source);
    defer plan.destroy();
    const laplacian = try plan.asOperator();
    const scaled = Action.affine(&laplacian, -0.5, 1);
    const filter = Action.scaledChebyshev(&scaled, &.{ 0, 0, 1 });
    const x = [_]f64{ 1, 2, 3 };
    var work: [36]f64 = undefined;
    var filtered: [3]f64 = undefined;
    try filter.apply(context, &x, &filtered, work[0..try filter.workspaceElements()]);
    if (!std.mem.eql(f64, &filtered, &.{ 1, 0, -1 })) return error.UnexpectedPolynomial;

    // Form b = A x through the prepared action and recover x by each route.
    var rhs: [3]f64 = undefined;
    try laplacian.apply(context, &x, &rhs, work[0..try laplacian.workspaceElements()]);
    const fa = zynum.dense.factorization;
    var report: zynum.execution.CallReport = .{};
    inline for (.{ true, false }) |use_lu| {
        var coefficients = [_]f64{ 2, -1, 0, -1, 2, -1, 0, -1, 2 };
        var solution = rhs;
        const a = try zynum.dense.matrix(f64, &coefficients, .{ .row_count = 3, .column_count = 3 });
        const b = try zynum.dense.matrix(f64, &solution, .{ .row_count = 3, .column_count = 1 });
        if (use_lu) {
            var pivots: [3]fa.Pivot = undefined;
            if (try fa.luFactorize(context, f64, a, &pivots, &report) != 0) return error.SingularMatrix;
            if (try fa.luSolve(context, f64, a.asConst(), &pivots, b, &report) != 0) return error.SolveFailed;
        } else {
            if (try fa.choleskyFactorize(context, f64, a, .lower, &report) != 0) return error.CholeskyFailed;
            if (try fa.choleskySolve(context, f64, a.asConst(), b, .lower, &report) != 0) return error.SolveFailed;

            // Use the same factor as an exact right preconditioner for the
            // sparse operator. No entries of the inverse are formed.
            const inverse = try fa.CholeskyInverse(f64).init(a.asConst(), .lower);
            const preconditioner = try inverse.asOperator();
            var iterative: [3]f64 = undefined;
            const required = try laplacian.bicgstabWorkspace(&preconditioner);
            const solved = try laplacian.bicgstab(context, &rhs, &iterative, .{
                .max_iterations = 3,
                .relative_tolerance = 1e-12,
                .preconditioner = &preconditioner,
            }, work[0..required]);
            if (solved.status != .converged) return error.IterativeSolveFailed;
            for (iterative, solution) |got, want| {
                if (!(@abs(got - want) < 1e-12)) return error.UnexpectedSolution;
            }
            std.debug.print("Preconditioned chain residual L2 = {e}\n", .{solved.residual_norm});
        }
        for (solution, x) |got, want| if (!(@abs(got - want) < 1e-12)) return error.UnexpectedSolution;
    }
    std.debug.print("Chain filter = {any}, LU and Cholesky recover {any}\n", .{ filtered, x });
}

pub fn main() !void {
    var empty: [0]u8 = .{};
    var backing = std.heap.FixedBufferAllocator.init(&empty);
    var resources = zynum.execution.SerialResources.init(backing.allocator(), 0);
    var context = resources.initContext();
    defer {
        _ = context.requestClose();
        var report = zynum.execution.CallReport{};
        if (context.tryProgressClose(&report) != .closed) @panic("unfinished numerical operation");
    }

    // Map [0,4] to [-1,1], then apply T2(B) = 2 B² - I and cycle its output.
    const diagonal = Diagonal{ .values = .{ 1, 2, 3 } };
    const matrix = Action.fromCallback(Diagonal, &diagonal, 3, 0, Diagonal.multiply);
    const scaled = Action.affine(&matrix, 0.5, -1);
    const polynomial = Action.scaledChebyshev(&scaled, &.{ 0, 0, 1 });
    const rotate = Action.fromCallback(void, &{}, 3, 0, cycle);
    const stages = [_]Action{ polynomial, rotate };
    const calculation = Action.compose(3, &stages);
    var workspace: [18]f64 = undefined;
    const input = [_]f64{ 2, 3, 4 };
    var result: [3]f64 = undefined;
    try calculation.apply(&context, &input, &result, workspace[0..try calculation.workspaceElements()]);
    if (!std.mem.eql(f64, &result, &.{ -2, -1, -3 })) return error.UnexpectedPolynomial;
    std.debug.print("Filtered and rotated vector = {any}\n", .{result});

    // Check the same filter in the power basis: T2(A/2-I) = I-2A+A²/2.
    const horner = Action.polynomial(&matrix, &.{ 1, -2, 0.5 });
    const difference = Action.linearCombination(&polynomial, 1, &horner, -1);
    try difference.apply(&context, &input, &result, workspace[0..try difference.workspaceElements()]);
    if (!std.mem.eql(f64, &result, &.{ 0, 0, 0 })) return error.DifferentPolynomial;
    try krylovExample(&context, &matrix);
    try chainExample(&context);

    // A callback may run a numerical primitive too. F²/N reverses indices
    // modulo N for this unnormalized complex Fourier transform.
    const ComplexAction = zynum.patterns.Operator(C);
    var table: [3]C = undefined;
    const plan = try FFT.init(4, &table);
    const transform = ComplexAction.fromCallback(FFT, &plan, 4, 0, forward);
    const twice = ComplexAction.power(&transform, 2);
    const reverse = ComplexAction.affine(&twice, .{ .re = 0.25, .im = 0 }, .{ .re = 0, .im = 0 });
    var signal: [4]C = undefined;
    for (&signal, 0..) |*v, i| v.* = .{ .re = @floatFromInt(i), .im = 0 };
    var spectrum_workspace: [8]C = undefined;
    var reversed: [4]C = undefined;
    try reverse.apply(&context, &signal, &reversed, spectrum_workspace[0..try reverse.workspaceElements()]);
    for (reversed, 0..) |v, i| {
        const reference = signal[(signal.len - i) % signal.len];
        if (v.re != reference.re or v.im != reference.im) return error.UnexpectedReversal;
    }
    std.debug.print("Reversed signal = {any}\n", .{[4]f64{ reversed[0].re, reversed[1].re, reversed[2].re, reversed[3].re }});
    try periodicExample(&context);
}
