// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ascending-K A^T B, streaming compact K slabs from physical columns.
//! One independently admitted task owns a C rectangle and bounded scratch.

const std = @import("std");
const builtin = @import("builtin");
const Status = @import("../../../fp_environment.zig").Status;
const matrix = @import("task.zig");
const packing = @import("packing.zig");
const ordered = @import("ordered_nt.zig");
const sme = @import("../../arch/aarch64/matrix_matrix/sme_nt.zig");
const arm = @import("../../arch/aarch64/features.zig");
const Task = matrix.Task(f64);
const Tile = matrix.NTPanel;

pub const slab_depth = 512;
pub const supported = builtin.zig_backend == .stage2_llvm and arm.has_asimd;

/// A private callback descriptor. Neither Task's existing layout nor its
/// ordinary execution path is changed.
pub const Frame = struct {
    task: Task,
    workspace: []f64,
};

/// Upper bound for one task's two compact slabs. Every task owns a disjoint
/// subspan of an already admitted lease; no allocator is called by a worker.
pub fn workspaceElements(m: usize, n: usize, k: usize) error{ExtentOverflow}!usize {
    const columns = std.math.add(usize, m, n) catch return error.ExtentOverflow;
    return std.math.mul(usize, columns, @min(k, slab_depth)) catch return error.ExtentOverflow;
}

fn packTile(task: Task, workspace: []f64, offset: usize) Tile {
    const m = task.m;
    const n = task.n1 - task.n0;
    const depth = @min(task.k - offset, slab_depth);
    const left = workspace[0 .. m * depth];
    const right = workspace[m * depth ..][0 .. n * depth];
    packing.packTransposedAF64Vec4(m, depth, task.a + offset, task.lda, left);

    const right_start = task.b + matrix.matIndex(task.ldb, 0, task.n0);
    // An exact Gram subrectangle can borrow the relevant columns of the
    // compact left slab. Physical equivalence follows from matching strides
    // and starting at a complete column inside the left source.
    var b: [*]const f64 = right.ptr;
    var ldb = n;
    if (task.lda == task.ldb and @intFromPtr(right_start) >= @intFromPtr(task.a)) reuse: {
        const stride = @as(usize, @intCast(task.lda)) * @sizeOf(f64);
        const distance = @intFromPtr(right_start) - @intFromPtr(task.a);
        if (distance % stride != 0) break :reuse;
        const column = distance / stride;
        if (column > m or n > m - column) break :reuse;
        b = left.ptr + column;
        ldb = m;
    }
    if (b == right.ptr)
        packing.packTransposedAF64Vec4(n, depth, right_start + offset, task.ldb, right);

    return .{
        .m = m,
        .n = n,
        .a = left.ptr,
        .b = b,
        .c = task.c + matrix.matIndex(task.ldc, 0, task.n0),
        .lda = m,
        .ldb = ldb,
        .ldc = @intCast(task.ldc),
        .depth = depth,
        .first = offset == 0,
        .lookahead = 0,
    };
}

fn trySme(task: Task, workspace: []f64, incoming: u64) bool {
    if (comptime !sme.enabled) return false;
    var tile = packTile(task, workspace, 0);
    var session = sme.Session.begin(tile, task.k, incoming) orelse return false;
    var offset: usize = 0;
    while (true) {
        if (!session.append(tile)) return false;
        offset += tile.depth;
        if (offset == task.k) return session.finish();
        tile = packTile(task, workspace, offset);
    }
}

fn accumulate(task: Task, workspace: []f64) bool {
    var offset: usize = 0;
    while (true) {
        const tile = packTile(task, workspace, offset);
        ordered.accumulateSlab(tile);
        offset += tile.depth;
        if (offset == task.k) return !ordered.hasNaN(tile);
    }
}

/// Reference operand order and exact per-output sequence. Used if default
/// FPCR is unavailable or a packed vector result contains a NaN.
fn scalar(task: Task) void {
    @setFloatMode(.strict);
    for (task.n0..task.n1) |j| for (0..task.m) |i| {
        var sum: f64 = 0;
        for (0..task.k) |p| {
            const a = task.a[matrix.matIndex(task.lda, p, i)];
            const b = task.b[matrix.matIndex(task.ldb, p, j)];
            sum = @mulAdd(f64, a, b, sum);
        }
        task.c[matrix.matIndex(task.ldc, i, j)] = sum;
    };
}

/// Preconditions: physical A(K,M), B(K,N); task.a already selects the first
/// owned physical A column. Task.c selects the corresponding output row.
/// B and C's column subrange is [n0,n1). alpha=1, beta=±0, k>0. Caller has
/// validated all spans and checked the admitted lease against those spans.
pub fn run(frame: *const Frame) void {
    const task = frame.task;
    if (task.n0 >= task.n1 or task.m == 0 or task.k == 0 or
        task.lda <= 0 or task.ldb <= 0 or task.ldc <= 0 or
        task.b_layout != .no_trans or
        @as(u64, @bitCast(task.alpha)) != @as(u64, @bitCast(@as(f64, 1))) or
        (@as(u64, @bitCast(task.beta)) << 1) != 0)
        @panic("invalid ordered TN task");
    if (@as(usize, @intCast(task.lda)) < task.k or
        @as(usize, @intCast(task.ldb)) < task.k or
        @as(usize, @intCast(task.ldc)) < task.m)
        @panic("invalid ordered TN leading dimension");
    const required = workspaceElements(task.m, task.n1 - task.n0, task.k) catch
        @panic("ordered TN workspace overflow");
    if (frame.workspace.len < required) @panic("short ordered TN workspace");

    if (comptime supported) {
        const flags = Status.capture();
        if (flags.allowsOrdered()) {
            if (comptime sme.enabled) {
                if (trySme(task, frame.workspace, flags.bits)) return;
                // A late proof rejection may have written several slabs.
                // Discard every candidate prefix and its speculative flags.
                flags.restore();
            }
            if (accumulate(task, frame.workspace)) return;
            flags.restore();
        }
    }
    scalar(task);
}
