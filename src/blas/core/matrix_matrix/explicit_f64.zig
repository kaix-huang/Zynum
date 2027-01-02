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
const ordered_tn = @import("../../kernels/shared/matrix_matrix/ordered_tn.zig");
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

// Keep generic GEMM tasks and their exact lease budgets independent of the
// optional pack area. A worker materializes its execution plan locally.
const OutputTile = struct {
    product: MatrixProduct,
    m: usize,
    n0: usize,
    n1: usize,
    k: usize,

    fn task(self: OutputTile, comptime transposed: bool) Task {
        const data = self.product;
        return layout.task(
            f64,
            self.m,
            self.n0,
            self.n1,
            self.k,
            data.product_scale,
            data.left.values,
            data.left.leading_dimension,
            data.right.values,
            data.right.leading_dimension,
            if (transposed) .trans else .no_trans,
            data.output_scale,
            data.output.values,
            data.output.leading_dimension,
            .{
                .kernel = .generic_f64_4x4,
                .execution = .{ .selected_kernel = .generic_f64_4x4, .fallback_kernel = .generic_f64_4x4 },
            },
        );
    }
};

const OrderedTile = struct {
    tile: OutputTile,
    work: []f64,

    comptime {
        if (@sizeOf(@This()) > @sizeOf(Task) or @alignOf(@This()) > @alignOf(Task))
            @compileError("ordered NT descriptors must fit the original batch budget");
    }

    fn run(raw: *const anyopaque, index: usize) void {
        const tiles: [*]const OrderedTile = @ptrCast(@alignCast(raw));
        const entry = tiles[index];
        var task = entry.tile.task(true);
        if (task.k == 0 or isZeroEncoding(f64, task.alpha))
            return real_scale.columns(f64, task.m, task.n0, task.n1, task.beta, task.c, task.ldc);
        task.ordered_f64 = .direct_nt;
        if (builtin.target.cpu.arch == .x86_64 and entry.work.len != 0 and Ordered.isWide()) {
            if (comptime panel_dispatch) {
                return Ordered.zynum_internal_ordered_nt_work_x86_avx512(&task, entry.work.ptr, entry.work.len);
            }
            if (comptime !options.dynamic_dispatch) {
                return @import("../../kernels/shared/matrix_matrix/ordered_nt.zig").runWithWork(task, entry.work);
            }
        }
        Ordered.run(task);
    }
};

/// The public BLAS tier already carries ordered products. Integrated
/// builds use the same kernels from their smaller panel objects, keeping
/// provider, allocator and packing decisions in the portable planner.
const panel_dispatch = @hasDecl(options, "panel_dispatch") and options.panel_dispatch;
const Ordered = if (panel_dispatch) struct {
    const cpu = @import("../../cpu/dispatch.zig");

    extern fn zynum_internal_ordered_f64_aarch64_sme2(*const Task) callconv(.c) void;
    extern fn zynum_internal_ordered_f64_x86_avx2_fma(*const Task) callconv(.c) void;
    extern fn zynum_internal_ordered_f64_x86_avx512(*const Task) callconv(.c) void;
    extern fn zynum_internal_ordered_nt_work_x86_avx512(*const Task, [*]f64, usize) callconv(.c) void;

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
        if (comptime builtin.target.cpu.arch == .aarch64) {
            if (workerHasOrderedSme()) return zynum_internal_ordered_f64_aarch64_sme2(&task);
            return gemm_kernels.orderedF64(task);
        }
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

pub const Method = enum { nn, tn, nt, ordered_nt, accumulate_nn_fused, accumulate_nn_separate };

// The ordinary CheckedBatch already proves each index executes at most
// once. Each accumulation task can therefore own its diagnostic bit.
const AccumulationTask = struct { task: Task, unsupported_controls: bool };

fn accumulateNN(comptime method: Method) bool {
    return method == .accumulate_nn_fused or method == .accumulate_nn_separate;
}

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
    work: []f64,
    guard: anytype,
    report: *execution_api.CallReport,
) execution_api.ExecutionError!void {
    const depth = args.left.effectiveColumnCount();
    if (args.output.row_count < 0 or args.output.column_count < 0 or depth < 0) return error.ExtentOverflow;
    // Long, modest-output A B^T products can stream both physical panels
    // directly. Select before resource planning so an eligible operation
    // needs only the ordered tasks, not a K*N transpose lease or packing
    // submission. Both kernels accumulate F64 products in ascending K.
    // Inspect coefficient encodings on the submitter without FP arithmetic.
    if (comptime method == .nt and builtin.target.cpu.arch == .aarch64 and
        builtin.zig_backend == .stage2_llvm and aarch64_features.has_asimd)
    {
        const rows = args.output.row_count;
        const columns = args.output.column_count;
        if (depth >= 4096 and rows >= 8 and rows <= 96 and columns >= 8 and columns <= 96 and
            @as(u64, @bitCast(args.product_scale)) == @as(u64, @bitCast(@as(f64, 1))) and
            isZeroEncoding(f64, args.output_scale))
        {
            return multiply(.ordered_nt, operation, args, &.{}, guard, report);
        }
    }
    const resources = execution_api.admittedResources(operation);
    const limit = @min(resources.maxThreads(), execution_api.max_tasks);
    if (limit == 0) return error.Unsupported;
    const m: usize = @intCast(args.output.row_count);
    const n: usize = @intCast(args.output.column_count);
    const k: usize = @intCast(depth);
    if (m == 0 or n == 0) return;

    // Bound scratch for long overlap matrices with modest output.
    // Select before the ordinary full transpose and its second submission.
    if (comptime method == .tn and ordered_tn.supported) {
        if (k >= 4096 and m >= 16 and m <= 64 and n >= 16 and n <= 64 and
            @as(u64, @bitCast(args.product_scale)) == @as(u64, @bitCast(@as(f64, 1))) and
            isZeroEncoding(f64, args.output_scale))
        {
            return multiplyLongTN(operation, args, guard, report, m, n, k, limit);
        }
    }

    const scale_only = k == 0 or isZeroEncoding(f64, args.product_scale);
    // Align small NN tasks to streaming tiles without serializing workers.
    // They can still use independent NEON work if a proof or FP check fails.
    const small_nn = method == .nn and builtin.target.os.tag == .macos and
        aarch64_features.has_asimd and m >= 64 and m <= 256 and n >= 48 and n <= 256 and
        k >= 24 and k <= 512 and @as(u64, @bitCast(args.product_scale)) == 0x3ff0_0000_0000_0000 and
        isZeroEncoding(f64, args.output_scale) and workerHasOrderedSme();
    const budget = if (method == .ordered_nt) orderedTaskLimit(m, n, k, limit) else limit;
    // For very large ordered outer products, a two-dimensional output
    // partition bounds each worker's K slab footprint without splitting K.
    // Retain the existing plan on narrow or non-AVX512 products.
    const row_parts = if (method == .ordered_nt and builtin.target.cpu.arch == .x86_64 and
        m >= 512 and n >= 512 and k >= 4096 and Ordered.isWide() and
        @as(u64, @bitCast(args.product_scale)) == 0x3ff0_0000_0000_0000 and isZeroEncoding(f64, args.output_scale))
        orderedNtRowParts(m, n, budget)
    else
        1;
    const column_block: usize = if (row_parts > 1 or (small_nn and n / budget >= 16)) 8 else 1;
    // In tall, shallow NN products every output column needs the same
    // short wave panel. Give each worker a disjoint row interval and all
    // right-hand sides so it can reuse A within that interval.
    const tall_nn = (method == .nn or accumulateNN(method)) and !scale_only and m >= 4096 and n <= 96 and k <= 32;
    const column_tasks = if (tall_nn) 1 else @min(n, budget / row_parts);
    const row_tasks = @min(m, budget / column_tasks);
    const task_count = std.math.mul(usize, column_tasks, row_tasks) catch return error.ExtentOverflow;
    const min_rotation_rows: usize = if (builtin.target.os.tag == .macos and aarch64_features.has_asimd) 4 else 8;
    const short_rotation = method == .tn and m >= min_rotation_rows and m <= 64 and
        k >= 8 and k <= 64 and n >= 1024;
    const pack = method == .tn or method == .nt;
    const length = if (pack and !scale_only)
        std.math.mul(usize, k, if (method == .tn) m else n) catch return error.ExtentOverflow
    else
        0;
    const BatchTask = if (comptime accumulateNN(method)) AccumulationTask else if (method == .ordered_nt) OrderedTile else Task;
    var batch = try resources.acquireBatch(BatchTask, task_count, f64, length, report);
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

    // A task owns its slice across every depth slab, irrespective of the
    // provider's worker order. The rounded stride cannot exceed work.len /
    // task_count. Adjacent starts are an integral number of 64-byte lines apart.
    const stride = if (method == .ordered_nt) std.mem.alignBackward(usize, work.len / task_count, 8) else 0;
    // Worker packing is quiescent. Its descriptor slot can now hold an
    // output task. Never form offsets into empty scale-only inputs.
    for (batch.values, 0..) |*entry, index| {
        const rows = layout.columns(m, index / column_tasks, row_tasks, if (row_parts > 1) 8 else 1);
        const cols = layout.columns(n, index % column_tasks, column_tasks, column_block);
        var tile = OutputTile{
            .product = data,
            .m = rows.n1 - rows.n0,
            .n0 = cols.n0,
            .n1 = cols.n1,
            .k = k,
        };
        if (!scale_only) tile.product.left.values += rows.n0;
        tile.product.output.values += rows.n0;
        if (method == .ordered_nt) {
            entry.* = .{ .tile = tile, .work = work[index * stride ..][0..stride] };
            continue;
        }
        const task = if (comptime accumulateNN(method)) &entry.task else entry;
        if (comptime accumulateNN(method)) entry.unsupported_controls = false;
        task.* = tile.task(false);
        if (tall_nn) task.ordered_f64 = .tall_nn;
        if (accumulateNN(method))
            task.ordered_f64 = if (method == .accumulate_nn_fused) .accumulate_nn_fused else .accumulate_nn_separate;
        if (builtin.target.cpu.arch == .x86_64 and short_rotation and cols.n1 - cols.n0 > 16)
            task.ordered_f64 = .wide_packed;
    }
    if (comptime accumulateNN(method)) {
        // Provider acquisition could have changed the submitting thread's
        // controls. Recheck before submitting any output work.
        if (!floating_point.defaultControls()) return error.Unsupported;
        try batch.submit(accumulationTask, report);
        // The CheckedBatch already validated the provider's claims. No
        // worker can still reach its frame after synchronous return.
        for (batch.values) |entry| {
            if (entry.unsupported_controls) {
                report.output = .partial_or_invalid;
                return error.Unsupported;
            }
        }
    } else {
        try batch.submit(if (method == .ordered_nt) OrderedTile.run else explicitF64Task(method), report);
    }
}

// Keep whole A columns per worker, splitting C across its columns. All
// compact slab storage belongs to the same audited provider lease.
fn multiplyLongTN(
    operation: *const execution_api.Operation,
    args: MatrixProduct,
    guard: anytype,
    report: *execution_api.CallReport,
    m: usize,
    n: usize,
    k: usize,
    limit: usize,
) execution_api.ExecutionError!void {
    const budget = orderedTaskLimit(m, n, k, limit);
    var count = @min(budget, @max(@as(usize, 1), n / 8));
    // Each extra worker duplicates a left slab. Keep their aggregate
    // workspace within the former full-transpose allocation. Select the
    // partition before requesting the lease, never retry a rejected call.
    const transpose = std.math.mul(usize, m, k) catch return error.ExtentOverflow;
    var per_task: usize = undefined;
    var total: usize = undefined;
    while (true) : (count -= 1) {
        per_task = try ordered_tn.workspaceElements(m, @divCeil(n, count), k);
        total = std.math.mul(usize, per_task, count) catch return error.ExtentOverflow;
        if (total <= transpose or count == 1) break;
    }
    const resources = execution_api.admittedResources(operation);
    var batch = try resources.acquireBatch(ordered_tn.Frame, count, f64, total, report);
    defer batch.release(report);
    try guard.check(batch.backing());
    for (batch.values, 0..) |*frame, index| {
        const cols = layout.columns(n, index, count, 1);
        frame.* = .{
            .task = layout.task(
                f64,
                m,
                cols.n0,
                cols.n1,
                k,
                args.product_scale,
                args.left.values,
                args.left.leading_dimension,
                args.right.values,
                args.right.leading_dimension,
                .no_trans,
                args.output_scale,
                args.output.values,
                args.output.leading_dimension,
                .{
                    .kernel = .generic_f64_4x4,
                    .execution = .{ .selected_kernel = .generic_f64_4x4, .fallback_kernel = .generic_f64_4x4 },
                },
            ),
            .workspace = batch.workspace[index * per_task ..][0..per_task],
        };
    }
    try batch.submit(struct {
        extern fn zynum_internal_stream_tn_f64_aarch64_sme2(*const ordered_tn.Frame) callconv(.c) void;

        fn run(raw: *const anyopaque, index: usize) void {
            const frames: [*]const ordered_tn.Frame = @ptrCast(@alignCast(raw));
            if (comptime panel_dispatch and builtin.target.cpu.arch == .aarch64) {
                if (workerHasOrderedSme()) return zynum_internal_stream_tn_f64_aarch64_sme2(&frames[index]);
            }
            ordered_tn.run(&frames[index]);
        }
    }.run, report);
}

fn workerHasOrderedSme() bool {
    if (comptime options.dynamic_dispatch or panel_dispatch) {
        return switch (@import("../../cpu/dispatch.zig").selectedTier()) {
            .aarch64_sme2, .aarch64_sme2p1 => true,
            else => false,
        };
    }
    return aarch64_features.has_sme_f64f64;
}

/// Minimize the number of input elements covered across all K slabs while
/// keeping the full worker budget. Each tile owns a complete ascending-K
/// output rectangle; no output is shared by two tasks.
fn orderedNtRowParts(m: usize, n: usize, budget: usize) usize {
    var best: usize = 1;
    var best_size = m * budget + n;
    for (2..budget + 1) |rows| {
        if (budget % rows != 0) continue;
        const cols = budget / rows;
        if (m / rows < 64 or n / cols < 64) continue;
        const size = m * cols + n * rows;
        if (size < best_size) {
            best = rows;
            best_size = size;
        }
    }
    return best;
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

fn accumulationTask(raw: *const anyopaque, index: usize) void {
    const frames: [*]AccumulationTask = @ptrCast(@alignCast(@constCast(raw)));
    const frame = &frames[index];
    if (!floating_point.defaultControls()) {
        frame.unsupported_controls = true;
        return;
    }
    const task = frame.task;
    if (task.k == 0) {
        // Starting from the previous value requires no arithmetic, even
        // for NaN payloads and negative zero.
        if (isZeroEncoding(f64, task.beta))
            real_scale.columns(f64, task.m, task.n0, task.n1, task.beta, task.c, task.ldc);
        return;
    }
    // Same strictly ordered register kernel on every available ISA tier.
    // No epilogue, alpha/beta multiplication or K reduction.
    Ordered.run(task);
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
            const transposed = method == .tn or method == .nt;
            const columns = task.n1 - task.n0;
            if (comptime builtin.target.cpu.arch == .x86_64 and (builtin.zig_backend == .stage2_llvm or options.dynamic_dispatch)) {
                // The hardware object can evaluate a partial column tile
                // without giving up the original increasing-K FMA order.
                const shallow_nn = method == .nn and task.ordered_f64 == .tall_nn;
                if (task.m >= 2 and columns != 0 and (task.k >= 8 or shallow_nn) and Ordered.workerAllowsFma()) {
                    if (shallow_nn) return Ordered.run(task);
                    var selected = task;
                    if (transposed and task.m <= 16 and columns <= 8 and task.k >= 128) {
                        selected.ordered_f64 = .transposed;
                    } else if (transposed and task.m >= 16 and columns > 16 and task.k >= 16) {
                        selected.ordered_f64 = if (method == .tn and task.m >= 768 and task.k >= 768 and columns >= 384)
                            .rotation_packed
                        else
                            .wide_packed;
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
                if (method == .nn and task.ordered_f64 == .tall_nn and floating_point.defaultControls()) {
                    return basic_gemm.f64TallNN(2, task);
                }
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
