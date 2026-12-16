// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Pure output partitions and task construction shared by both GEMM planners.

const std = @import("std");
const gemm_kernels = @import("../../kernels/dispatch/matrix_matrix.zig");
const catalog = gemm_kernels.catalog;
const BlasInt = @import("../../types.zig").BlasInt;

const ColumnSplit = struct {
    n0: usize,
    n1: usize,
};

const RowSplit = struct {
    m0: usize,
    m1: usize,
};

// The wider intermediate preserves the original floor(index * extent / count)
// partition without overflowing usize. Callers provide index <= count != 0.
fn partitionPoint(extent: usize, index: usize, count: usize) usize {
    if (index == 0) return 0;
    if (index == count) return extent;
    const product, const overflow = @mulWithOverflow(extent, index);
    if (overflow == 0) return product / count;
    const Wide = @Int(.unsigned, @bitSizeOf(usize) * 2);
    return @intCast(@as(Wide, extent) * @as(Wide, index) / @as(Wide, count));
}

pub fn columns(n: usize, task_index: usize, task_count: usize, column_block: usize) ColumnSplit {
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
        .n0 = @min(n, p0 *| block),
        .n1 = @min(n, p1 *| block),
    };
}

pub fn rows(m: usize, task_index: usize, task_count: usize) RowSplit {
    return .{
        .m0 = partitionPoint(m, task_index, task_count),
        .m1 = partitionPoint(m, task_index + 1, task_count),
    };
}

const TaskOptions = struct {
    allow_direct: bool = false,
    kernel: catalog.KernelId,
    execution: gemm_kernels.ExecutionPlan,
    scratch_allocator: ?std.mem.Allocator = null,
};

// One pure constructor is shared by reference planning and explicit-provider
// planning. Resource ownership and policy selection stay with their callers.
pub fn task(
    comptime T: type,
    m: usize,
    n0: usize,
    n1: usize,
    k: usize,
    alpha: T,
    a: [*]const T,
    lda: BlasInt,
    b: [*]const T,
    ldb: BlasInt,
    b_layout: gemm_kernels.BLayout,
    beta: T,
    c: [*]T,
    ldc: BlasInt,
    options: TaskOptions,
) gemm_kernels.Task(T) {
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
