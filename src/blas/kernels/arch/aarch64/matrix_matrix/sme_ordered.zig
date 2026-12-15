// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Bounded binary64 SME path for explicit NN with alpha=1 and beta=±0.
const std = @import("std");
const builtin = @import("builtin");
const features = @import("../features.zig");
const builders = @import("../asm/builders.zig");
const task_types = @import("../../../shared/matrix_matrix/task.zig");
const packing = @import("../../../shared/matrix_matrix/packing.zig");
const basic = @import("../../../shared/matrix_matrix/generic/basic.zig");

pub const enabled = builtin.target.os.tag == .macos and features.has_sme_f64f64;

const Task = task_types.Task(f64);
const max_k = 512;
const max_width = 8;
const magnitude_mask: u64 = 0x7fff_ffff_ffff_ffff;
const magnitude_low: u64 = (1023 - 112) << 52;
const magnitude_high: u64 = (1023 + 113) << 52;

// Keep the architecture kernels self-contained for the standalone BLAS
// registry. Only the inexact bit is needed, and the worker never clears it.
inline fn inexactSet() bool {
    const fpsr = asm volatile ("mrs %[word], fpsr"
        : [word] "=r" (-> u64),
        :
        : .{ .memory = true });
    return fpsr & (1 << 4) != 0;
}

fn normalRange(values: [*]const f64, count: usize) bool {
    const Bits = @Vector(8, u64);
    const zero: Bits = @splat(0);
    const yes: @Vector(8, bool) = @splat(true);
    const low: Bits = @splat(magnitude_low);
    const interval: Bits = @splat(magnitude_high - magnitude_low);
    const mask: Bits = @splat(magnitude_mask);
    var i: usize = 0;
    while (i + 8 <= count) : (i += 8) {
        const words = @as(*align(@alignOf(f64)) const Bits, @ptrCast(values + i)).*;
        const magnitude = words & mask;
        if (!@reduce(.And, @select(bool, magnitude == zero, yes, magnitude -% low < interval))) return false;
    }
    for (values[i..count]) |value| {
        const magnitude = @as(u64, @bitCast(value)) & magnitude_mask;
        if (magnitude != 0 and magnitude -% magnitude_low >= magnitude_high - magnitude_low) return false;
    }
    return true;
}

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
    if (task.m < 64 or task.n1 - task.n0 < 48 or task.k < 24 or task.k > max_k) return false;
    const lda = task_types.toUsize(task.lda);
    const ldb = task_types.toUsize(task.ldb);
    for (0..task.k) |k| if (!normalRange(task.a + k * lda, task.m)) return false;
    for (task.n0..task.n1) |j| if (!normalRange(task.b + j * ldb, task.k)) return false;

    if (inexactSet()) return true;
    // Streaming FMA need not report inexact. Evaluate one of the original
    // dots in its original order before selecting it. If the dot rounds,
    // the original worker would set the same sticky flag before returning.
    const b = task.b + task.n0 * ldb;
    var sum: f64 = 0;
    for (0..task.k) |k| sum = @mulAdd(f64, task.a[k * lda], b[k], sum);
    std.mem.doNotOptimizeAway(sum);
    return inexactSet();
}

// The ordinary caller owns this save record. Only base AAPCS64 low D8-D15
// words and the complete FPSR need preservation. The panel ends streaming
// before any normal Zig code, ABI call, or test instrumentation can run.
const SaveWords = [9]u64;

fn preservedPanelAsm(comptime body: []const u8) []const u8 {
    @setEvalBranchQuota(300_000);
    const terminal = std.mem.indexOf(u8, body, "\nret") orelse @compileError("SME panel needs a terminal return");
    if (std.mem.trim(u8, body[terminal + 4 ..], "\n\t ").len != 0 or
        std.mem.indexOf(u8, body, "\nbl") != null or std.mem.indexOf(u8, body, "sp") != null)
        @compileError("SME panel must have a single final return and no calls or stack edits");
    for (17..31) |register| {
        if (std.mem.indexOf(u8, body, std.fmt.comptimePrint("x{d}", .{register})) != null or
            std.mem.indexOf(u8, body, std.fmt.comptimePrint("w{d}", .{register})) != null)
            @compileError("SME panel touches a register reserved by the private envelope");
    }
    // x7 receives the save-record pointer and is used by the panel body.
    // Internal branches stay in this leaf. x17 survives until restoration.
    return
    \\mov x17, x7
    \\stp d8, d9, [x17, #0]
    \\stp d10, d11, [x17, #16]
    \\stp d12, d13, [x17, #32]
    \\stp d14, d15, [x17, #48]
    \\mrs x9, fpsr
    \\str x9, [x17, #64]
    \\smstart sm
    \\smstart za
    \\
    ++ body[0..terminal] ++
        \\
        \\smstop za
        \\smstop sm
        \\ldr x9, [x17, #64]
        \\msr fpsr, x9
        \\ldp d8, d9, [x17, #0]
        \\ldp d10, d11, [x17, #16]
        \\ldp d12, d13, [x17, #32]
        \\ldp d14, d15, [x17, #48]
        \\ret
    ;
}

const PanelKind = enum { one_by_one, four_by_one, eight_by_one, one_by_two, two_by_two, four_by_two };

fn Panel(comptime kind: PanelKind) type {
    return struct {
        noinline fn run(a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, lda: usize, ldc: usize, saved: *align(16) SaveWords) callconv(.naked) void {
            _ = a;
            _ = b;
            _ = c;
            _ = m;
            _ = k;
            _ = lda;
            _ = ldc;
            _ = saved;
            const body = comptime switch (kind) {
                .one_by_one => builders.smeGemmPanel1mAsm("d"),
                .four_by_one => builders.smeGemmPanel4mAsm("d"),
                .eight_by_one => builders.smeOrderedPanel8x1F64Asm(),
                .one_by_two => builders.smeGemmPanel1x2Asm("d"),
                .two_by_two => builders.smeGemmPanel2x2Asm("d"),
                .four_by_two => builders.smeGemmPanel4x2F64Asm(),
            };
            asm volatile (preservedPanelAsm(body) ::: .{ .memory = true });
        }
    };
}

inline fn callPanel(comptime kind: PanelKind, a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, lda: usize, ldc: usize) void {
    var saved: SaveWords align(16) = undefined;
    const Kernel = *const fn ([*]const f64, [*]const f64, [*]f64, usize, usize, usize, usize, *align(16) SaveWords) callconv(.c) void;
    @as(Kernel, @ptrCast(&Panel(kind).run))(a, b, c, m, k, lda * @sizeOf(f64), ldc * @sizeOf(f64), &saved);
}

fn freeSmeState(svcr: u64, tpidr2: u64) bool {
    return (svcr | tpidr2) == 0;
}

test "ordered SME declines any live mode or ABI TPIDR2 block" {
    try std.testing.expect(freeSmeState(0, 0));
    try std.testing.expect(!freeSmeState(1, 0));
    try std.testing.expect(!freeSmeState(2, 0));
    try std.testing.expect(!freeSmeState(0, 0x1000));
    try std.testing.expect(!freeSmeState(2, 0x1000));
}

/// The baseline worker first calls prepare. Refuse live SME state and any
/// ABI lazy-save block. Darwin permits reading TPIDR2_EL0 on SME-enabled
/// targets; this path never writes it or dereferences an ABI-owned block.
pub fn executeProven(task: Task) bool {
    if (comptime !enabled) return false;
    const mode = asm volatile ("mrs %[mode], svcr"
        : [mode] "=r" (-> u64),
    );
    const lazy_save = asm volatile ("mrs %[block], tpidr2_el0"
        : [block] "=r" (-> u64),
    );
    if (!freeSmeState(mode, lazy_save)) return false;
    const width = features.streamingVectorBytes() / @sizeOf(f64);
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
