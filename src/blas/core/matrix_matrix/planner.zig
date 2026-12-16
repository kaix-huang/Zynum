// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../../types.zig");
const floating_point = @import("../../fp_environment.zig");
const operands = @import("../structured/operands.zig");
const runtime = @import("../../runtime.zig");
const core_pool = @import("../execution/thread_pool.zig");
const gemm_kernels = @import("../../kernels/dispatch/matrix_matrix.zig");
const catalog = gemm_kernels.catalog;
const packing = @import("../../kernels/shared/matrix_matrix/packing.zig");
const tuning = @import("../../kernels/shared/matrix_matrix/tuning.zig");
const execution_api = @import("zynum-execution");
const generic = @import("../../kernels/shared/matrix_matrix/generic.zig");
const basic_gemm = @import("../../kernels/shared/matrix_matrix/generic/basic.zig");
const aarch64_features = @import("../../kernels/arch/aarch64/features.zig");
const ordered_sme = @import("../../kernels/arch/aarch64/matrix_matrix/sme_ordered.zig");
const rotate_sme = @import("../../kernels/arch/aarch64/matrix_matrix/sme_rotate.zig");
const real_scale = @import("real_scale.zig");
const isZeroEncoding = @import("../shared/scalar.zig").isZeroEncoding;

const BlasInt = types.BlasInt;
const parallel_work_threshold: usize = 192 * 192 * 192;
const max_stack_tasks = 64;
const CallResources = core_pool.CallResources;

const ColumnSplit = struct {
    n0: usize,
    n1: usize,
};

const RowSplit = struct {
    m0: usize,
    m1: usize,
};

const Plan = struct {
    kernel: catalog.Descriptor,
    thread_count: usize,
    column_tasks: usize,
    row_tasks: usize,
    column_block: usize,
    allow_direct_kernel: bool,
    use_parallel_tasks: bool,
    execution: gemm_kernels.ExecutionPlan,

    fn taskCount(self: Plan) usize {
        return self.column_tasks * self.row_tasks;
    }
};

inline fn toUsize(x: BlasInt) usize {
    return @intCast(x);
}

inline fn matIndex(lda: BlasInt, row: usize, col: usize) usize {
    return row + col * toUsize(lda);
}

// The wider intermediate preserves the original floor(index * extent / count)
// partition without overflowing usize. Callers provide index <= count != 0.
fn partitionPoint(extent: usize, index: usize, count: usize) usize {
    const Wide = @Int(.unsigned, @bitSizeOf(usize) * 2);
    return @intCast(@as(Wide, extent) * @as(Wide, index) / @as(Wide, count));
}

fn alignedColumnSplit(n: usize, task_index: usize, task_count: usize, column_block: usize) ColumnSplit {
    const block = @max(@as(usize, 1), column_block);
    if (block == 1) {
        return .{
            .n0 = partitionPoint(n, task_index, task_count),
            .n1 = partitionPoint(n, task_index + 1, task_count),
        };
    }

    // Keep task boundaries aligned to the backend's preferred column
    // block so each worker can run whole packed-B panels.  Splitting
    // through a panel would increase tail work and repeat packing.
    const panels = @divCeil(n, block);
    const p0 = partitionPoint(panels, task_index, task_count);
    const p1 = partitionPoint(panels, task_index + 1, task_count);
    return .{
        .n0 = @min(n, p0 * block),
        .n1 = @min(n, p1 * block),
    };
}

fn splitRows(m: usize, task_index: usize, task_count: usize) RowSplit {
    return .{
        .m0 = partitionPoint(m, task_index, task_count),
        .m1 = partitionPoint(m, task_index + 1, task_count),
    };
}

fn ceilDiv(a: usize, b: usize) usize {
    if (b == 0) return 0;
    return @divCeil(a, b);
}

fn columnBlockForPlan(desc: catalog.Descriptor, execution: gemm_kernels.ExecutionPlan) usize {
    const amx_panel = tuning.amxNPanel(execution.amx);
    return @max(@as(usize, 1), if (amx_panel != 0) amx_panel else desc.tile.n_panel);
}

fn desiredThreadCount(comptime T: type, desc: catalog.Descriptor, requested_threads: usize, m: usize, n: usize, k: usize, allow_direct_kernel: bool) usize {
    if (requested_threads <= 1) return requested_threads;
    const work = m *| n *| k;

    const shape: tuning.Shape = .{ .m = m, .n = n, .k = k };
    const min_dim = tuning.min3(m, n, k);
    const squareish = tuning.isSquareish(shape);
    if (T == f32 and m == 128 and n == 128 and k >= 2048) return @min(requested_threads, 8);
    if (T == f64 and allow_direct_kernel and m >= 512 and n >= 512 and k <= 256) return @min(requested_threads, 8);
    if (T == f32 and allow_direct_kernel and m >= 1024 and m < 4096 and n <= 32 and k >= 128 and k <= 512) return 1;
    if (allow_direct_kernel and squareish and T == f32 and work <= 128 * 128 * 128) return 1;
    const vector_edge = (m == 1 or n == 1) and k >= 128 and work >= 128 * 1024;
    const parallel_threshold: usize = if (vector_edge)
        128 * 1024
    else if (allow_direct_kernel and squareish)
        96 * 96 * 96
    else
        parallel_work_threshold;
    if (work < parallel_threshold) return 1;
    if (vector_edge) return requested_threads;

    var threads = requested_threads;
    const small_parallel = 256 * 256 * 256;
    const medium_parallel = 384 * 384 * 384;
    if (allow_direct_kernel and squareish and T == f64) {
        if (work < small_parallel) threads = @min(threads, 6);
    } else if (work < small_parallel) {
        threads = @min(threads, 2);
    } else if (work < medium_parallel) {
        threads = @min(threads, 4);
    }

    if (T == f64 and allow_direct_kernel and !squareish and m >= 256 and n >= 256 and k >= 512 and k <= 1024) {
        threads = @min(threads, 8);
    }

    if (min_dim <= desc.tile.n_panel and k <= 128) {
        threads = @min(threads, 2);
    } else if (tuning.isNarrowN(desc, n) and m >= 512 and k >= desc.bounds.min_k_block * 8) {
        const narrow_cap: usize = if (T == f32 and allow_direct_kernel and n <= desc.tile.n_panel * 2 and k >= 512) 2 else 4;
        threads = @min(threads, narrow_cap);
    } else if (min_dim >= 256 and squareish and k <= 256 and !(T == f64 and allow_direct_kernel and m >= 512 and n >= 512)) {
        threads = @min(threads, 4);
    }

    return @max(@as(usize, 1), @min(threads, core_pool.max_tasks));
}

fn baseThreadCountForPlan(resources: CallResources, m: usize, n: usize, k: usize) usize {
    if (m == 0 or n < 2 or k == 0) return 1;

    const work = m *| n *| k;
    if (work < parallel_work_threshold) return 1;

    const limit = resources.maxThreads();
    if (limit <= 1) return 1;
    return @max(@as(usize, 1), @min(limit, n));
}

fn requestedThreadCountForPlan(resources: CallResources, m: usize, n: usize, k: usize) usize {
    const requested = baseThreadCountForPlan(resources, m, n, k);
    if (requested > 1) return @min(requested, core_pool.max_tasks);
    if ((m == 1 or n == 1) and k >= 128 and m *| n *| k >= 128 * 1024) {
        return @min(resources.maxThreads(), core_pool.max_tasks);
    }
    return requested;
}

fn forceSingleThreadPlan(comptime T: type, m: usize, n: usize, k: usize, alpha: T, beta: T) bool {
    if (switch (gemm_kernels.activeCapability()) {
        .x86_64_sse2, .x86_64_avx, .x86_64_avx2, .x86_64_avx2_fma, .x86_64_avx512f_fma => true,
        else => false,
    }) return false;
    return T == f32 and alpha == 1 and beta == 0 and m >= 1024 and m < 4096 and n <= 32 and k >= 128 and k <= 512;
}

fn rowMinBlock(desc: catalog.Descriptor, m: usize, k: usize) usize {
    const by_register = @max(desc.bounds.min_m_block * 16, desc.tile.register_m * 8);
    const by_k = if (k >= 1024) @as(usize, 192) else @as(usize, 256);
    return @min(m, @max(by_register, by_k));
}

fn rowTaskCount(desc: catalog.Descriptor, desired_threads: usize, column_tasks: usize, m: usize, n: usize, k: usize) usize {
    if (column_tasks == 0 or column_tasks >= desired_threads) return 1;
    if (m < desc.bounds.min_m_block * 4 or k < desc.bounds.min_k_block * 4) return 1;

    const max_rows_by_threads = desired_threads / column_tasks;
    if (max_rows_by_threads <= 1) return 1;

    const min_rows = rowMinBlock(desc, m, k);
    if (min_rows == 0 or m < min_rows * 2) return 1;

    // Row splits duplicate B-panel packing in each row task. Keep high-K,
    // narrow-N packed kernels column-only until shared packed-B workspaces exist.
    if (desc.pack.kind != .none and tuning.isNarrowN(desc, n) and k >= 1024) return 1;

    var max_by_rows = @max(@as(usize, 1), m / min_rows);
    if (!tuning.isNarrowN(desc, n)) {
        max_by_rows = @min(max_by_rows, @as(usize, 2));
    }
    return @min(max_rows_by_threads, max_by_rows);
}

fn planForDescriptor(comptime T: type, desc: catalog.Descriptor, m: usize, n: usize, k: usize, alpha: T, beta: T, requested_threads: usize) Plan {
    const shape: tuning.Shape = .{ .m = m, .n = n, .k = k };
    const allow_direct = tuning.directKernelAllowed(T, desc, shape, alpha, beta);
    const thread_count = desiredThreadCount(T, desc, requested_threads, m, n, k, allow_direct);
    const execution = tuning.executionPlan(T, desc, shape, thread_count, runtime.performanceL2Bytes());
    const column_block = columnBlockForPlan(desc, execution);
    const panels = @max(@as(usize, 1), ceilDiv(n, column_block));
    const column_tasks = if (thread_count <= 1) @as(usize, 1) else @min(thread_count, panels);
    const rows = rowTaskCount(desc, thread_count, column_tasks, m, n, k);
    const total_tasks = column_tasks * rows;
    return .{
        .kernel = desc,
        .thread_count = thread_count,
        .column_tasks = column_tasks,
        .row_tasks = rows,
        .column_block = column_block,
        .allow_direct_kernel = allow_direct,
        .use_parallel_tasks = total_tasks > 1 and thread_count > 1,
        .execution = execution,
    };
}

fn selectNoTransReal(comptime T: type, m: usize, n: usize, k: usize, alpha: T, beta: T, requested_threads: usize) Plan {
    const shape: tuning.Shape = .{ .m = m, .n = n, .k = k };
    const candidates = gemm_kernels.candidates(T);
    if (comptime builtin.target.cpu.arch == .aarch64 and builtin.target.os.tag == .macos and !@import("zynum-build-options").apple_amx) {
        // The small-K policy is measured for one worker. Read the controls of
        // the caller that will execute this task before selecting that path.
        const preferred = if (requested_threads == 1)
            tuning.appleSmallKStreaming(T, candidates, shape, alpha, beta)
        else
            null;
        if (preferred) |streaming| {
            if (workerHasDefaultFpcr()) return planForDescriptor(T, streaming, m, n, k, alpha, beta, requested_threads);
        }
    }
    const desc = tuning.select(T, candidates, shape, alpha, beta, requested_threads);
    return planForDescriptor(T, desc, m, n, k, alpha, beta, requested_threads);
}

fn selectTransposedBReal(comptime T: type, m: usize, n: usize, k: usize, alpha: T, beta: T, requested_threads: usize) ?Plan {
    const shape: tuning.Shape = .{ .m = m, .n = n, .k = k };
    const candidates = gemm_kernels.candidates(T);
    var best: ?catalog.Descriptor = null;
    var best_score: i64 = std.math.minInt(i64);
    var index: usize = 0;
    while (index < candidates.len) : (index += 1) {
        const desc = candidates.at(index);
        if (!tuning.isFeasible(T, desc, shape, alpha, beta, .transposed_b)) continue;
        const score = tuning.scoreFeasible(T, desc, shape, alpha, beta, requested_threads);
        if (best == null or score > best_score) {
            best = desc;
            best_score = score;
        }
    }
    const desc = best orelse return null;
    return planForDescriptor(T, desc, m, n, k, alpha, beta, requested_threads);
}

fn fallbackNoTrans(comptime T: type, task: gemm_kernels.Task(T)) void {
    if (T == f32) {
        gemm_kernels.noTransRealF32(task);
    } else if (T == f64) {
        gemm_kernels.noTransRealF64(task);
    } else {
        @compileError("GEMM planner supports f32 and f64");
    }
}

fn makeTask(comptime T: type, resources: CallResources, plan: Plan, m: usize, n0: usize, n1: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, b_layout: gemm_kernels.BLayout, beta: T, c: [*]T, ldc: BlasInt) gemm_kernels.Task(T) {
    const task_shape: tuning.Shape = .{ .m = m, .n = n1 - n0, .k = k };
    var execution = tuning.executionPlan(T, plan.kernel, task_shape, plan.thread_count, runtime.performanceL2Bytes());
    if (execution.amx == .none and tuning.amxKernelCompatible(T, plan.execution.amx, task_shape)) {
        execution.amx = plan.execution.amx;
        execution.amx_pack = plan.execution.amx_pack;
    }
    if (b_layout == .trans) {
        // The SME kernels consume packed B panels and can therefore handle
        // op(B) == B^T.  f32 AMX has a layout-specific contiguous packer,
        // while f64 AMX and the f32 transpose4 pack remain NN-only here.
        if (T == f64) {
            execution.amx = .none;
            execution.amx_pack = .{};
        }
        execution.amx_partial_n16 = false;
        execution.b_pack = .dynamic;
    }
    return taskFromParts(T, m, n0, n1, k, alpha, a, lda, b, ldb, b_layout, beta, c, ldc, .{
        .allow_direct = plan.allow_direct_kernel,
        .kernel = plan.kernel.kernel,
        .execution = execution,
        .scratch_allocator = resources.scratchAllocator(),
    });
}

const TaskOptions = struct {
    allow_direct: bool = false,
    kernel: catalog.KernelId,
    execution: gemm_kernels.ExecutionPlan,
    scratch_allocator: ?std.mem.Allocator = null,
};

// One pure constructor is shared by reference planning and explicit-provider
// planning. Resource ownership and policy selection stay with their callers.
fn taskFromParts(comptime T: type, m: usize, n0: usize, n1: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, b_layout: gemm_kernels.BLayout, beta: T, c: [*]T, ldc: BlasInt, options: TaskOptions) gemm_kernels.Task(T) {
    return .{
        .m = m,
        .n0 = n0,
        .n1 = n1,
        .k = k,
        .alpha = alpha,
        .a = a,
        .lda = lda,
        .b = b,
        .ldb = ldb,
        .b_layout = b_layout,
        .beta = beta,
        .c = c,
        .ldc = ldc,
        .allow_sme = options.allow_direct,
        .kernel = options.kernel,
        .execution = options.execution,
        .scratch_allocator = options.scratch_allocator,
    };
}

fn runSharedTasks(comptime T: type, resources: CallResources, tasks: []const gemm_kernels.Task(T)) bool {
    if (comptime builtin.target.cpu.arch == .x86_64) {
        if (T == f32) return resources.runTypedLowLatency(gemm_kernels.Task(f32), gemm_kernels.noTransRealF32, tasks);
        if (T == f64) return resources.runTypedLowLatency(gemm_kernels.Task(f64), gemm_kernels.noTransRealF64, tasks);
    }
    if (T == f32) return resources.runTyped(gemm_kernels.Task(f32), gemm_kernels.noTransRealF32, tasks);
    if (T == f64) return resources.runTyped(gemm_kernels.Task(f64), gemm_kernels.noTransRealF64, tasks);
    @compileError("GEMM planner supports f32 and f64");
}

fn fallbackWholeTask(comptime T: type, resources: CallResources, plan: Plan, m: usize, n: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, b_layout: gemm_kernels.BLayout, beta: T, c: [*]T, ldc: BlasInt) void {
    fallbackNoTrans(T, makeTask(T, resources, plan, m, 0, n, k, alpha, a, lda, b, ldb, b_layout, beta, c, ldc));
}

fn runPlannedTasks(comptime T: type, resources: CallResources, plan: Plan, m: usize, n: usize, k: usize, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, b_layout: gemm_kernels.BLayout, beta: T, c: [*]T, ldc: BlasInt) void {
    const column_task_count = plan.column_tasks;
    const row_task_count = plan.row_tasks;
    const task_count = column_task_count * row_task_count;
    if (task_count <= 1) {
        fallbackWholeTask(T, resources, plan, m, n, k, alpha, a, lda, b, ldb, b_layout, beta, c, ldc);
        return;
    }

    var stack_tasks: [max_stack_tasks]gemm_kernels.Task(T) = undefined;
    const use_stack = task_count <= max_stack_tasks;
    const task_allocator = resources.scratchAllocator() orelse std.heap.page_allocator;
    const tasks: []gemm_kernels.Task(T) = if (use_stack) stack_tasks[0..task_count] else task_allocator.alloc(gemm_kernels.Task(T), task_count) catch {
        fallbackWholeTask(T, resources, plan, m, n, k, alpha, a, lda, b, ldb, b_layout, beta, c, ldc);
        return;
    };
    defer if (!use_stack) task_allocator.free(tasks);

    for (0..task_count) |t| {
        const row_task = t / column_task_count;
        const column_task = t - row_task * column_task_count;
        const rows = splitRows(m, row_task, row_task_count);
        const cols = alignedColumnSplit(n, column_task, column_task_count, plan.column_block);
        // Row-split tasks offset A/C but keep full leading dimensions.
        // Column splits share A and use disjoint C columns.
        tasks[t] = makeTask(T, resources, plan, rows.m1 - rows.m0, cols.n0, cols.n1, k, alpha, a + matIndex(lda, rows.m0, 0), lda, b, ldb, b_layout, beta, c + matIndex(ldc, rows.m0, 0), ldc);
    }

    if (plan.use_parallel_tasks and runSharedTasks(T, resources, tasks)) return;
    fallbackWholeTask(T, resources, plan, m, n, k, alpha, a, lda, b, ldb, b_layout, beta, c, ldc);
}

fn noTransRealWithBLayout(comptime T: type, resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, b_layout: gemm_kernels.BLayout, beta: T, c: [*]T, ldc: BlasInt, require_packed_simd: bool) bool {
    if (m_ <= 0 or n_ <= 0) return true;
    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    if (k == 0 or alpha == 0) {
        real_scale.columns(T, m, 0, n, beta, c, ldc);
        return true;
    }
    if (comptime T == f32) {
        if (b_layout == .no_trans and gemm_kernels.tryNoTransRealF32Fast(m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc, resources.scratchAllocator())) return true;
    }

    const requested_threads = if (forceSingleThreadPlan(T, m, n, k, alpha, beta)) @as(usize, 1) else requestedThreadCountForPlan(resources, m, n, k);
    const plan = if (require_packed_simd)
        selectTransposedBReal(T, m, n, k, alpha, beta, requested_threads) orelse return false
    else
        selectNoTransReal(T, m, n, k, alpha, beta, requested_threads);
    runPlannedTasks(T, resources, plan, m, n, k, alpha, a, lda, b, ldb, b_layout, beta, c, ldc);
    return true;
}

pub fn noTransReal(comptime T: type, resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) void {
    _ = noTransRealWithBLayout(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, .no_trans, beta, c, ldc, false);
}

pub fn noTransTransposedBReal(comptime T: type, resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, beta: T, c: [*]T, ldc: BlasInt) bool {
    return noTransRealWithBLayout(T, resources, m_, n_, k_, alpha, a, lda, b, ldb, .trans, beta, c, ldc, true);
}

pub fn transposedAReal(comptime T: type, resources: CallResources, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: T, a: [*]const T, lda: BlasInt, b: [*]const T, ldb: BlasInt, b_layout: gemm_kernels.BLayout, beta: T, c: [*]T, ldc: BlasInt) bool {
    if (m_ <= 0 or n_ <= 0) return true;
    if (k_ <= 0 or alpha == 0) return false;

    const m = toUsize(m_);
    const n = toUsize(n_);
    const k = toUsize(k_);
    if (m == 1 or n == 1) return false;
    if (m <= 33 and n <= 33 and k <= 33) return false;
    const requested_threads = if (forceSingleThreadPlan(T, m, n, k, alpha, beta)) @as(usize, 1) else requestedThreadCountForPlan(resources, m, n, k);
    const plan = if (b_layout == .trans)
        selectTransposedBReal(T, m, n, k, alpha, beta, requested_threads) orelse return false
    else
        selectNoTransReal(T, m, n, k, alpha, beta, requested_threads);
    if (plan.kernel.family == .generic) return false;

    const packed_len = std.math.mul(usize, m, k) catch return false;
    const allocator = resources.scratchAllocator() orelse std.heap.c_allocator;
    const a_pack = allocator.alloc(T, packed_len) catch return false;
    defer allocator.free(a_pack);

    packing.packTransposedA(T, m, k, a, lda, a_pack);
    runPlannedTasks(T, resources, plan, m, n, k, alpha, a_pack.ptr, m_, b, ldb, b_layout, beta, c, ldc);
    return true;
}

pub fn workerAllowsOrderedFma() bool {
    switch (gemm_kernels.activeCapability()) {
        .x86_64_avx2_fma, .x86_64_avx512f_fma => {},
        else => return false,
    }

    return floating_point.defaultControls();
}

pub const workerHasDefaultFpcr = floating_point.defaultControls;

fn workerHasOrderedSme() bool {
    if (comptime @import("zynum-build-options").dynamic_dispatch) {
        return switch (@import("../../kernels/multiversion/client.zig").selectedTier()) {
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
        if (gemm_kernels.activeCapability() == .x86_64_avx512f_fma)
            return @min(limit, @max(@as(usize, 1), n / 16));
    }
    return limit;
}

const ExplicitProduct = enum { nn, packed_transpose, ordered_nt };

fn explicitF64Task(comptime product: ExplicitProduct) execution_api.TaskFn {
    return struct {
        fn run(raw: *const anyopaque, index: usize) void {
            // The operation-owned lease establishes alignment, extent and lifetime.
            const tasks: [*]const gemm_kernels.Task(f64) = @ptrCast(@alignCast(raw));
            const task = tasks[index];
            if (task.k == 0 or isZeroEncoding(f64, task.alpha)) {
                return real_scale.columns(f64, task.m, task.n0, task.n1, task.beta, task.c, task.ldc);
            }
            if (product == .ordered_nt) return gemm_kernels.noTransRealF64(task);
            const transposed = product == .packed_transpose;
            const columns = task.n1 - task.n0;
            if (comptime builtin.target.cpu.arch == .x86_64 and (builtin.zig_backend == .stage2_llvm or @import("zynum-build-options").dynamic_dispatch)) {
                // The hardware object can evaluate a partial column tile
                // without giving up the original increasing-K FMA order.
                if (task.m >= 2 and columns != 0 and task.k >= 8 and workerAllowsOrderedFma()) {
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
                    return gemm_kernels.noTransRealF64(selected);
                }
            }
            if (comptime builtin.target.os.tag == .macos and aarch64_features.has_asimd) {
                if (transposed and rotate_sme.prefersRotate(task) and workerHasDefaultFpcr() and workerHasOrderedSme()) {
                    var selected = task;
                    selected.ordered_f64 = .sme_rotate;
                    return gemm_kernels.noTransRealF64(selected);
                }
                // Keep the unblocked register tile in the measured small and
                // medium contraction range. Long contractions use the usual kernel.
                if (task.m >= 24 and columns >= 12 and task.k >= 16 and task.k <= 512 and workerHasDefaultFpcr()) {
                    if (!transposed and workerHasOrderedSme() and ordered_sme.prepare(task)) {
                        var selected = task;
                        selected.ordered_f64 = .sme_checked;
                        return gemm_kernels.noTransRealF64(selected);
                    }
                    return basic_gemm.f64x8x4(task);
                }
            }
            generic.noTransRealF64(task);
        }
    }.run;
}

/// Called only after the public checked views have validated all pointer
/// extents. All metadata is leased before submit; a failed submit is never
/// retried, replayed, or converted into a serial mathematical fallback.
pub fn noTransF64Explicit(operation: *const execution_api.Operation, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: f64, a: [*]const f64, lda: BlasInt, b: [*]const f64, ldb: BlasInt, beta: f64, c: [*]f64, ldc: BlasInt, report: *execution_api.CallReport) execution_api.ExecutionError!void {
    return submitF64Explicit(.nn, {}, operation, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc, report);
}

/// Inputs stay in their original views. Only task descriptors and the
/// synchronous batch metadata require provider storage.
pub fn orderedNTF64Explicit(operation: *const execution_api.Operation, args: operands.MatrixProduct(f64), guard: anytype, report: *execution_api.CallReport) execution_api.ExecutionError!void {
    return submitF64Explicit(.ordered_nt, guard, operation, args.output.row_count, args.output.column_count, args.left.column_count, args.product_scale, args.left.values, args.left.leading_dimension, args.right.values, args.right.leading_dimension, args.output_scale, args.output.values, args.output.leading_dimension, report);
}

fn submitF64Explicit(comptime product: ExplicitProduct, guard: anytype, operation: *const execution_api.Operation, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: f64, a: [*]const f64, lda: BlasInt, b: [*]const f64, ldb: BlasInt, beta: f64, c: [*]f64, ldc: BlasInt, report: *execution_api.CallReport) execution_api.ExecutionError!void {
    if (m_ < 0 or n_ < 0 or k_ < 0) return error.ExtentOverflow;
    const resources = execution_api.admittedResources(operation);
    const limit = @min(resources.maxThreads(), execution_api.max_tasks);
    if (limit == 0) return error.Unsupported;
    if (m_ == 0 or n_ == 0) return;
    const m: usize = @intCast(m_);
    const n: usize = @intCast(n_);
    const k: usize = @intCast(k_);
    const budget = if (product == .ordered_nt) orderedTaskLimit(m, n, k, limit) else limit;
    const column_tasks = @min(n, budget);
    const row_tasks = @min(m, budget / column_tasks);
    const task_count = std.math.mul(usize, column_tasks, row_tasks) catch return error.ExtentOverflow;
    const Task = gemm_kernels.Task(f64);
    var tasks = if (product == .ordered_nt)
        try resources.acquireBatch(Task, task_count, report)
    else
        try resources.acquireScratch(Task, task_count, report);
    defer tasks.release(report);
    if (product == .ordered_nt) try guard.check(tasks.backing());
    const scale_only = k == 0 or isZeroEncoding(f64, alpha);
    for (tasks.values, 0..) |*task, index| {
        const rows = splitRows(m, index / column_tasks, row_tasks);
        const columns = alignedColumnSplit(n, index % column_tasks, column_tasks, 1);
        // Scaling-only calls may have empty A/B storage. Do not derive even an
        // unused offset pointer from that storage.
        const task_a = if (scale_only) a else a + rows.m0;
        task.* = taskFromParts(f64, rows.m1 - rows.m0, columns.n0, columns.n1, k, alpha, task_a, lda, b, ldb, if (product == .ordered_nt) .trans else .no_trans, beta, c + rows.m0, ldc, .{
            .kernel = .generic_f64_4x4,
            .execution = .{ .selected_kernel = .generic_f64_4x4, .fallback_kernel = .generic_f64_4x4 },
        });
        if (product == .ordered_nt) task.ordered_f64 = .direct_nt;
    }
    if (product == .ordered_nt) return tasks.submit(explicitF64Task(product), report);
    try resources.runChecked(explicitF64Task(product), @ptrCast(tasks.values.ptr), tasks.values.len, report);
}

const ExplicitTransposedAF64Task = struct {
    m: usize,
    k: usize,
    a: [*]const f64,
    lda: BlasInt,
    packed_a: []f64,

    fn run(task: @This()) void {
        if (comptime builtin.target.cpu.arch == .x86_64) {
            if ((task.m >= 4 and task.m <= 32 and task.k >= 256) or (task.m >= 16 and task.k >= 16))
                return gemm_kernels.packCheckedTransposedAF64(task.m, task.k, task.a, task.lda, task.packed_a);
        }
        packing.packTransposedA(f64, task.m, task.k, task.a, task.lda, task.packed_a);
    }
};

/// One admitted operation spans packing and the original explicit NN planner.
/// Each synchronous phase has its own diagnostic; the public output describes C.
pub fn transposedAF64Explicit(operation: *const execution_api.Operation, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: f64, a: [*]const f64, lda: BlasInt, b: [*]const f64, ldb: BlasInt, beta: f64, c: [*]f64, ldc: BlasInt, report: *execution_api.CallReport) execution_api.ExecutionError!void {
    report.* = .{};
    if (m_ < 0 or n_ < 0 or k_ < 0) return error.ExtentOverflow;
    // Preserve NN empty/scaling behavior without reading or packing A/B.
    if (m_ == 0 or n_ == 0 or k_ == 0 or isZeroEncoding(f64, alpha))
        return noTransF64Explicit(operation, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc, report);
    const resources = execution_api.admittedResources(operation);
    if (resources.maxThreads() == 0) return error.Unsupported;
    const m: usize = @intCast(m_);
    const k: usize = @intCast(k_);
    const packed_len = std.math.mul(usize, m, k) catch return error.ExtentOverflow;
    var allocation_report: execution_api.CallReport = .{};
    var packed_a = resources.acquireScratch(f64, packed_len, &allocation_report) catch |err| {
        report.* = allocation_report;
        return err;
    };
    defer packed_a.release(report);

    const task = [_]ExplicitTransposedAF64Task{.{ .m = m, .k = k, .a = a, .lda = lda, .packed_a = packed_a.values }};
    var packing_report: execution_api.CallReport = .{};
    resources.runTypedChecked(ExplicitTransposedAF64Task, ExplicitTransposedAF64Task.run, &task, &packing_report) catch |err| {
        report.* = packing_report;
        report.output = .unchanged;
        return err;
    };
    // Packing is quiescent here, on the synchronous caller. Never submit NN
    // from the packing callback or re-admit through the public Context API.
    var output_report: execution_api.CallReport = .{};
    submitF64Explicit(.packed_transpose, {}, operation, m_, n_, k_, alpha, packed_a.values.ptr, m_, b, ldb, beta, c, ldc, &output_report) catch |err| {
        report.* = output_report;
        return err;
    };
    report.* = output_report;
}

const ExplicitTransposedBF64Task = struct {
    n: usize,
    k: usize,
    b: [*]const f64,
    ldb: BlasInt,
    packed_b: []f64,

    fn run(task: @This()) void {
        // Physical B(n,k) -> packed B^T(k,n), using the original pure transpose.
        if (comptime builtin.target.cpu.arch == .x86_64) {
            if (task.n > 16 and task.k >= 16)
                return gemm_kernels.packCheckedTransposedAF64(task.k, task.n, task.b, task.ldb, task.packed_b);
            if (task.n >= 3 and task.n <= 16 and task.k >= 256) {
                return packing.packNarrowTransposedBF64(task.k, task.n, task.b, task.ldb, task.packed_b);
            }
        }
        packing.packTransposedA(f64, task.k, task.n, task.b, task.ldb, task.packed_b);
    }
};

/// Explicit NT owns one admission and provider leases across both synchronous
/// phases. In the row-TN C mapping, this packs public A, not public B.
pub fn transposedBF64Explicit(operation: *const execution_api.Operation, m_: BlasInt, n_: BlasInt, k_: BlasInt, alpha: f64, a: [*]const f64, lda: BlasInt, b: [*]const f64, ldb: BlasInt, beta: f64, c: [*]f64, ldc: BlasInt, report: *execution_api.CallReport) execution_api.ExecutionError!void {
    report.* = .{};
    if (m_ < 0 or n_ < 0 or k_ < 0) return error.ExtentOverflow;
    if (m_ == 0 or n_ == 0 or k_ == 0 or isZeroEncoding(f64, alpha))
        return noTransF64Explicit(operation, m_, n_, k_, alpha, a, lda, b, ldb, beta, c, ldc, report);
    const resources = execution_api.admittedResources(operation);
    if (resources.maxThreads() == 0) return error.Unsupported;
    const n: usize = @intCast(n_);
    const k: usize = @intCast(k_);
    const packed_len = std.math.mul(usize, k, n) catch return error.ExtentOverflow;
    var allocation_report: execution_api.CallReport = .{};
    var packed_b = resources.acquireScratch(f64, packed_len, &allocation_report) catch |err| {
        report.* = allocation_report;
        return err;
    };
    defer packed_b.release(report);

    const task = [_]ExplicitTransposedBF64Task{.{ .n = n, .k = k, .b = b, .ldb = ldb, .packed_b = packed_b.values }};
    var packing_report: execution_api.CallReport = .{};
    resources.runTypedChecked(ExplicitTransposedBF64Task, ExplicitTransposedBF64Task.run, &task, &packing_report) catch |err| {
        report.* = packing_report;
        report.output = .unchanged;
        return err;
    };
    // Packing has quiesced. NN is submitted by the synchronous owner, never
    // from its callback, and reuses this same Operation and Context binding.
    var output_report: execution_api.CallReport = .{};
    submitF64Explicit(.packed_transpose, {}, operation, m_, n_, k_, alpha, a, lda, packed_b.values.ptr, k_, beta, c, ldc, &output_report) catch |err| {
        report.* = output_report;
        return err;
    };
    report.* = output_report;
}
