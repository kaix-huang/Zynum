// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Bounded binary64 SME path for explicit NN with alpha=1 and beta=±0.
const std = @import("std");
const builtin = @import("builtin");
const streaming = @import("../asm/streaming_panel.zig");
const SaveWords = streaming.SaveWords;
const builders = @import("../asm/builders.zig");
const task_types = @import("../../../shared/matrix_matrix/task.zig");
const packing = @import("../../../shared/matrix_matrix/packing.zig");
const basic = @import("../../../shared/matrix_matrix/generic/basic.zig");

pub const enabled = streaming.enabled;

const Task = task_types.Task(f64);
const max_k = 512;
const max_width = 8;
const check = @import("ordered_proof.zig");

/// Call under default FPCR. Checking the encodings avoids touching sticky
/// flags on rejected inputs. With k <= 512 and each nonzero magnitude in
/// [2^-112, 2^113), products and partial sums stay bounded and remain
/// multiples of 2^-328. The only exception a scalar FMA could add is inexact.
pub noinline fn prepare(task: Task) bool {
    if (comptime builtin.target.cpu.arch != .aarch64) return false;
    @setFloatMode(.strict);
    const alpha: u64 = @bitCast(task.alpha);
    const beta: u64 = @bitCast(task.beta);
    if (alpha != 0x3ff0_0000_0000_0000 or beta << 1 != 0) return false;
    if (task.m < 64 or task.n1 - task.n0 < 16 or task.k < 24 or task.k > max_k) return false;
    const lda = task_types.toUsize(task.lda);
    const ldb = task_types.toUsize(task.ldb);
    for (0..task.k) |k| if (!check.normalRange(task.a + k * lda, task.m)) return false;
    for (task.n0..task.n1) |j| if (!check.normalRange(task.b + j * ldb, task.k)) return false;

    if (check.readFpsr() & check.inexact != 0) return true;
    // Streaming FMA need not report inexact. Evaluate one of the original
    // dots in its original order before selecting it. If the dot rounds,
    // the original worker would set the same sticky flag before returning.
    const b = task.b + task.n0 * ldb;
    var sum: f64 = 0;
    for (0..task.k) |k| sum = @mulAdd(f64, task.a[k * lda], b[k], sum);
    std.mem.doNotOptimizeAway(sum);
    if (check.readFpsr() & check.inexact != 0) return true;

    // A dot that happens to be exact says nothing about other output
    // elements. Admit exact inputs only if every product and every
    // partial sum fits the 53-bit significand on the common binary grid.
    var grids: [2]check.Grid = .{ .{}, .{} };
    for (0..task.k) |p| grids[0].observe(task.a + p * lda, task.m);
    for (task.n0..task.n1) |j| grids[1].observe(task.b + j * ldb, task.k);
    return check.provesExact(&grids, task.k);
}

const PanelKind = enum { one_by_one, four_by_one, eight_by_one, one_by_two, two_by_two, four_by_two };

inline fn callPanel(comptime kind: PanelKind, a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, lda: usize, ldc: usize) void {
    var saved: SaveWords align(16) = undefined;
    const body = comptime switch (kind) {
        .one_by_one => builders.smeGemmPanel1mAsm("d"),
        .four_by_one => builders.smeGemmPanel4mAsm("d"),
        .eight_by_one => builders.smeOrderedPanel8x1F64Asm(),
        .one_by_two => builders.smeGemmPanel1x2Asm("d"),
        .two_by_two => builders.smeGemmPanel2x2Asm("d"),
        .four_by_two => builders.smeGemmPanel4x2F64Asm(),
    };
    const kernel = streaming.Leaf(usize, usize).bind(body);
    kernel(a, b, c, m, k, lda * @sizeOf(f64), ldc * @sizeOf(f64), &saved);
}

test "ordered SME declines any live mode or ABI TPIDR2 block" {
    try std.testing.expect(streaming.freeSmeState(0, 0));
    try std.testing.expect(!streaming.freeSmeState(1, 0));
    try std.testing.expect(!streaming.freeSmeState(2, 0));
    try std.testing.expect(!streaming.freeSmeState(0, 0x1000));
    try std.testing.expect(!streaming.freeSmeState(2, 0x1000));
}

/// The baseline worker first calls prepare. Refuse live SME state and any
/// ABI lazy-save block. Darwin permits reading TPIDR2_EL0 on SME-enabled
/// targets; this path never writes it or dereferences an ABI-owned block.
pub fn executeProven(task: Task) bool {
    const width = streaming.availableWidth() orelse return false;
    if (width < 4 or width % 4 != 0 or width > max_width) return false;
    executeWithPanel(task, width);
    return true;
}

fn packPanel(task: Task, column: usize, width: usize, storage: []f64) void {
    switch (width) {
        max_width => return packing.packBPanelF64NoTrans(max_width, task, column, storage),
        2 * max_width => return packing.packBPanelF64NoTrans(2 * max_width, task, column, storage),
        else => {},
    }
    const ldb = task_types.toUsize(task.ldb);
    for (0..task.k) |p| {
        for (0..width) |j| storage[p * width + j] = task.b[(column + j) * ldb + p];
    }
}

noinline fn executeWithPanel(task: Task, width: usize) void {
    var panel: [max_width * max_k]f64 align(64) = undefined;
    const lda = task_types.toUsize(task.lda);
    const ldc = task_types.toUsize(task.ldc);
    const full = task.m / width * width;
    const full4 = full / (4 * width) * (4 * width);
    var column = task.n0;
    // Reuse each loaded A vector across two adjacent B tiles whenever
    // both packed tiles fit in scratch and cover at least four wide groups.
    const wide = 2 * width;
    if (task.k * wide <= panel.len and task.n1 - task.n0 >= 4 * wide) {
        const full2 = full / wide * wide;
        while (column + wide <= task.n1) : (column += wide) {
            packPanel(task, column, wide, &panel);
            const output = task.c + column * ldc;
            if (full4 != 0)
                callPanel(.four_by_two, task.a, &panel, output, full4, task.k, lda, ldc);
            if (full2 != full4)
                callPanel(.two_by_two, task.a + full4, &panel, output + full4, full2 - full4, task.k, lda, ldc);
            if (full != full2)
                callPanel(.one_by_two, task.a + full2, &panel, output + full2, full - full2, task.k, lda, ldc);
            if (full != task.m) writeRowTail(task, full, column, wide);
        }
    }
    // The tall tile amortizes one packed group over twice as many rows
    // for large, pitch-aligned A. Keep the shorter tile for other layouts.
    const tall = 8 * width;
    const tall_pitch = 4 * tall;
    const use_tall = width == max_width and task.k * wide > panel.len and
        full >= tall_pitch and lda % tall_pitch == 0;
    const full8 = if (use_tall) full / tall * tall else 0;
    while (column + width <= task.n1) : (column += width) {
        packPanel(task, column, width, &panel);
        const output = task.c + column * ldc;
        if (full8 != 0)
            callPanel(.eight_by_one, task.a, &panel, output, full8, task.k, lda, ldc);
        if (full4 != full8)
            callPanel(.four_by_one, task.a + full8, &panel, output + full8, full4 - full8, task.k, lda, ldc);
        if (full != full4)
            callPanel(.one_by_one, task.a + full4, &panel, output + full4, full - full4, task.k, lda, ldc);
        if (full != task.m) writeRowTail(task, full, column, width);
    }
    if (column != task.n1) {
        var tail = task;
        tail.n0 = column;
        basic.f64x8x4(tail);
    }
}

fn writeRowTail(task: Task, row: usize, column: usize, width: usize) void {
    var tail = task;
    tail.a += row;
    tail.c += row;
    tail.m -= row;
    tail.n0 = column;
    tail.n1 = column + width;
    basic.f64x8x4(tail);
}

test "ordered NN tests the entire exact grid when the first dot leaves IXC clear" {
    if (comptime builtin.target.cpu.arch != .aarch64) return error.SkipZigTest;
    if (!@import("../../../../fp_environment.zig").defaultControls()) return error.SkipZigTest;
    const incoming = check.readFpsr();
    defer check.writeFpsr(incoming);
    const m = 65;
    const k = 32;
    const n = 17;
    const lda = m + 1;
    const ldb = k + 3;
    const signaling: f64 = @bitCast(@as(u64, 0x7ff0000000000001));
    var a: [lda * k]f64 = @splat(signaling);
    var b: [ldb * (n + 1)]f64 = @splat(signaling);
    for (0..k) |p| @memset(a[p * lda ..][0..m], 1);
    for (1..n + 1) |j| @memset(b[j * ldb ..][0..k], 1);
    var task: Task = undefined;
    task.m = m;
    task.k = k;
    task.n0 = 1;
    task.n1 = n + 1;
    task.a = &a;
    task.b = &b;
    task.lda = lda;
    task.ldb = ldb;
    task.alpha = 1;
    task.beta = -0.0;
    const sticky: u64 = 1 << 3;
    check.writeFpsr(sticky);
    a[m - 1] = -0.0;
    try std.testing.expect(prepare(task));
    try std.testing.expectEqual(sticky, check.readFpsr());
    // K=32 leaves 48 product bits. Only the remote corner varies.
    a[m - 1] = 1.0 + 0x1p-23;
    b[n * ldb] = 1.0 + 0x1p-23;
    try std.testing.expect(prepare(task));
    a[m - 1] = 1.0 + 0x1p-24;
    try std.testing.expect(!prepare(task));
    a[m - 1] = 1.0 + 0x1p-52;
    b[n * ldb] = 1.0 + 0x1p-52;
    try std.testing.expect(!prepare(task));
    try std.testing.expectEqual(sticky, check.readFpsr());
    check.writeFpsr(sticky | check.inexact);
    try std.testing.expect(prepare(task));
    b[n * ldb] = signaling;
    try std.testing.expect(!prepare(task));
    try std.testing.expectEqual(sticky | check.inexact, check.readFpsr());
}
