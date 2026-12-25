// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! FP64 GEMM over the caller's admitted operation. This planner never
//! creates a pool, allocates a fallback buffer or replays a failed batch.

const std = @import("std");
const builtin = @import("builtin");
const floating_point = @import("../../fp_environment.zig");
const operands = @import("../structured/operands.zig");
const gemm_kernels = @import("../../kernels/dispatch/matrix_matrix.zig");
const packing = @import("../../kernels/shared/matrix_matrix/packing.zig");
const execution_api = @import("zynum-execution");
const generic = @import("../../kernels/shared/matrix_matrix/generic.zig");
const basic_gemm = @import("../../kernels/shared/matrix_matrix/generic/basic.zig");
const aarch64_features = @import("../../kernels/arch/aarch64/features.zig");
const ordered_sme = @import("../../kernels/arch/aarch64/matrix_matrix/sme_ordered.zig");
const rotate_sme = @import("../../kernels/arch/aarch64/matrix_matrix/sme_rotate.zig");
const real_scale = @import("real_scale.zig");
const isZeroEncoding = @import("../shared/scalar.zig").isZeroEncoding;
const layout = @import("task_plan.zig");

const MatrixProduct = operands.MatrixProduct(f64);
const Task = gemm_kernels.Task(f64);
const options = @import("zynum-build-options");

/// The public BLAS tier already carries ordered products. Integrated
/// builds use the same kernels from their smaller panel objects, keeping
/// provider, allocator and packing decisions in the portable planner.
const Ordered = if (@hasDecl(options, "panel_dispatch") and options.panel_dispatch) struct {
    const cpu = @import("../../cpu/dispatch.zig");

    extern fn zynum_internal_ordered_f64_x86_avx2_fma(*const Task) callconv(.c) void;
    extern fn zynum_internal_ordered_f64_x86_avx512(*const Task) callconv(.c) void;

    fn isWide() bool {
        return cpu.selectedTier() == .x86_avx512;
    }

    fn workerAllowsFma() bool {
        return switch (cpu.selectedTier()) {
            .x86_avx512, .x86_avx2_fma => floating_point.defaultControls(),
            else => false,
        };
    }

    fn run(task: Task) void {
        switch (cpu.selectedTier()) {
            .x86_avx512 => zynum_internal_ordered_f64_x86_avx512(&task),
            .x86_avx2_fma => zynum_internal_ordered_f64_x86_avx2_fma(&task),
            else => gemm_kernels.orderedF64(task),
        }
    }
} else struct {
    const run = gemm_kernels.orderedF64;
    const workerAllowsFma = gemm_kernels.workerAllowsOrderedFma;

    fn isWide() bool {
        return gemm_kernels.activeCapability() == .x86_64_avx512f_fma;
    }
};

pub const Method = enum { nn, tn, nt, ordered_nt };

/// Transpose a physical matrix into the batch's contiguous workspace.
/// The source view is borrowed. Only the destination resides in the lease.
const Pack = struct {
    input: operands.ConstMatrix(f64),
    output: []f64,

    fn left(self: Pack) void {
        const m: usize = @intCast(self.input.column_count);
        const k: usize = @intCast(self.input.row_count);
        const a = self.input.values;
        const lda = self.input.leading_dimension;
        if (comptime builtin.target.cpu.arch == .x86_64) {
            if ((m >= 4 and m <= 32 and k >= 256) or (m >= 16 and k >= 16))
                return gemm_kernels.packCheckedTransposedAF64(m, k, a, lda, self.output);
        }
        packing.packTransposedA(f64, m, k, a, lda, self.output);
    }

    fn right(self: Pack) void {
        const n: usize = @intCast(self.input.row_count);
        const k: usize = @intCast(self.input.column_count);
        const b = self.input.values;
        const ldb = self.input.leading_dimension;
        if (comptime builtin.target.cpu.arch == .x86_64) {
            if (n > 16 and k >= 16)
                return gemm_kernels.packCheckedTransposedAF64(k, n, b, ldb, self.output);
            if (n >= 3 and n <= 16 and k >= 256)
                return packing.packNarrowTransposedBF64(k, n, b, ldb, self.output);
        }
        packing.packTransposedA(f64, k, n, b, ldb, self.output);
    }

    fn view(self: Pack) operands.ConstMatrix(f64) {
        return .{
            .values = self.output.ptr,
            .row_count = self.input.column_count,
            .column_count = self.input.row_count,
            .leading_dimension = self.input.column_count,
        };
    }
};

/// Views and products are validated before admission. One private lease
/// remains live until the last synchronous submission has quiesced.
pub fn multiply(
    comptime method: Method,
    operation: *const execution_api.Operation,
    args: MatrixProduct,
    guard: anytype,
    report: *execution_api.CallReport,
) execution_api.ExecutionError!void {
    const depth = args.left.effectiveColumnCount();
    if (args.output.row_count < 0 or args.output.column_count < 0 or depth < 0) return error.ExtentOverflow;
    const resources = execution_api.admittedResources(operation);
    const limit = @min(resources.maxThreads(), execution_api.max_tasks);
    if (limit == 0) return error.Unsupported;
    const m: usize = @intCast(args.output.row_count);
    const n: usize = @intCast(args.output.column_count);
    const k: usize = @intCast(depth);
    if (m == 0 or n == 0) return;

    const budget = if (method == .ordered_nt) orderedTaskLimit(m, n, k, limit) else limit;
    const column_tasks = @min(n, budget);
    const row_tasks = @min(m, budget / column_tasks);
    const task_count = std.math.mul(usize, column_tasks, row_tasks) catch return error.ExtentOverflow;
    const scale_only = k == 0 or isZeroEncoding(f64, args.product_scale);
    const min_rotation_rows: usize = if (builtin.target.os.tag == .macos and aarch64_features.has_asimd) 4 else 8;
    const short_rotation = method == .tn and m >= min_rotation_rows and m <= 64 and
        k >= 8 and k <= 64 and n >= 1024;
    const pack = method == .tn or method == .nt;
    const length = if (pack and !scale_only)
        std.math.mul(usize, k, if (method == .tn) m else n) catch return error.ExtentOverflow
    else
        0;
    var batch = try resources.acquireBatch(Task, task_count, f64, length, report);
    defer batch.release(report);
    try guard.check(batch.backing());

    var data = args;
    if (pack and !scale_only) {
        const operand = if (method == .tn) &data.left else &data.right;
        const prep: Pack = .{ .input = operand.*, .output = batch.workspace };
        // Short rotations and left operands of up to 256 doubles do
        // not need a separate worker submission for packing. The submitter
        // only copies bits. Workers perform all output arithmetic.
        if (method == .tn and (length <= 256 or short_rotation)) {
            prep.left();
        } else {
            batch.prepare(prep, if (method == .tn) Pack.left else Pack.right, report) catch |err| {
                report.output = .unchanged;
                return err;
            };
        }
        operand.* = prep.view();
    }

    // Worker packing is quiescent. Its descriptor slot can now hold an
    // output task. Never form offsets into empty scale-only inputs.
    for (batch.values, 0..) |*task, index| {
        const rows = layout.rows(m, index / column_tasks, row_tasks);
        const cols = layout.columns(n, index % column_tasks, column_tasks, 1);
        const a = if (scale_only) data.left.values else data.left.values + rows.m0;
        task.* = layout.task(
            f64,
            rows.m1 - rows.m0,
            cols.n0,
            cols.n1,
            k,
            data.product_scale,
            a,
            data.left.leading_dimension,
            data.right.values,
            data.right.leading_dimension,
            if (method == .ordered_nt) .trans else .no_trans,
            data.output_scale,
            data.output.values + rows.m0,
            data.output.leading_dimension,
            .{
                .kernel = .generic_f64_4x4,
                .execution = .{ .selected_kernel = .generic_f64_4x4, .fallback_kernel = .generic_f64_4x4 },
            },
        );
        if (method == .ordered_nt) task.ordered_f64 = .direct_nt;
        if (builtin.target.cpu.arch == .x86_64 and short_rotation and cols.n1 - cols.n0 > 16)
            task.ordered_f64 = .wide_packed;
    }
    try batch.submit(explicitF64Task(method), report);
}

fn workerHasOrderedSme() bool {
    if (comptime options.dynamic_dispatch) {
        return switch (@import("../../cpu/dispatch.zig").selectedTier()) {
            .aarch64_sme2, .aarch64_sme2p1 => true,
            else => false,
        };
    }
    return aarch64_features.has_sme_f64f64;
}

// A long, narrow Gram product streams A once per task. Keep enough
// columns together to reuse it across complete register tiles. The
// provider supplies a maximum concurrency, never a minimum task count.
fn orderedTaskLimit(m: usize, n: usize, k: usize, limit: usize) usize {
    if (limit == 1 or k < 4096 or m < 8 or m > 64 or n < 4) return limit;
    if (comptime builtin.target.os.tag == .macos and aarch64_features.has_asimd) {
        if (workerHasOrderedSme()) return @min(limit, @max(@as(usize, 1), n / 32));
    }
    if (comptime builtin.target.cpu.arch == .x86_64) {
        if (Ordered.isWide()) {
            // Four long-K streams keep at least four columns per task on
            // these tiles. Keep wider products on the 16-column schedule.
            const floor: usize = if (m >= 16 and n >= 16) 4 else 1;
            return @min(limit, @max(floor, n / 16));
        }
    }
    return limit;
}

fn explicitF64Task(comptime method: Method) execution_api.TaskFn {
    return struct {
        fn run(raw: *const anyopaque, index: usize) void {
            // The operation-owned lease establishes alignment, extent and lifetime.
            const tasks: [*]const gemm_kernels.Task(f64) = @ptrCast(@alignCast(raw));
            const task = tasks[index];
            if (task.k == 0 or isZeroEncoding(f64, task.alpha)) {
                return real_scale.columns(f64, task.m, task.n0, task.n1, task.beta, task.c, task.ldc);
            }
            if (method == .ordered_nt) return Ordered.run(task);
            const transposed = method == .tn or method == .nt;
            const columns = task.n1 - task.n0;
            if (comptime builtin.target.cpu.arch == .x86_64 and (builtin.zig_backend == .stage2_llvm or options.dynamic_dispatch)) {
                // The hardware object can evaluate a partial column tile
                // without giving up the original increasing-K FMA order.
                if (task.m >= 2 and columns != 0 and task.k >= 8 and Ordered.workerAllowsFma()) {
                    var selected = task;
                    if (transposed and task.m <= 16 and columns <= 8 and task.k >= 128) {
                        selected.ordered_f64 = .transposed;
                    } else if (transposed and task.m >= 16 and columns > 16 and task.k >= 16) {
                        selected.ordered_f64 = .wide_packed;
                    } else if (!transposed and task.m >= 96 and columns >= 32 and task.k >= 32) {
                        selected.ordered_f64 = .wide_packed;
                    } else if (!transposed and task.m >= 16 and task.m < 96 and columns > 16) {
                        selected.ordered_f64 = .checked_panel;
                    } else if (task.m >= 16 and columns <= 16) {
                        selected.ordered_f64 = .skinny;
                    }
                    return Ordered.run(selected);
                }
            }
            if (comptime builtin.target.os.tag == .macos and aarch64_features.has_asimd) {
                if (transposed and rotate_sme.prefersRotate(task) and floating_point.defaultControls() and workerHasOrderedSme()) {
                    var selected = task;
                    selected.ordered_f64 = .sme_rotate;
                    return Ordered.run(selected);
                }
                // Keep the unblocked register tile in the measured small and
                // medium contraction range. Long contractions use the usual kernel.
                if (task.m >= 24 and columns >= 12 and task.k >= 16 and task.k <= 512 and floating_point.defaultControls()) {
                    if (!transposed and workerHasOrderedSme() and ordered_sme.prepare(task)) {
                        var selected = task;
                        selected.ordered_f64 = .sme_checked;
                        return Ordered.run(selected);
                    }
                    return basic_gemm.f64x8x4(task);
                }
            }
            generic.noTransRealF64(task);
        }
    }.run;
}
