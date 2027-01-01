// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Shared packed-B SIMD GEMM micro-kernel body.
//!
//! Architecture modules provide feature gates, lane/panel sizes, and fallback
//! policy. This file owns the reusable K loop, packed-B layout, row tails, and
//! alpha/beta write-back logic for fixed-width SIMD backends.

const std = @import("std");

const epilogue = @import("epilogue.zig");
const generic = @import("generic.zig");
const gemm_task = @import("task.zig");
const packing = @import("packing.zig");

const matIndex = gemm_task.matIndex;

pub const Config = struct {
    lane_count: comptime_int,
    tile_n: comptime_int,
    row_groups: comptime_int = 1,
    k_unroll: comptime_int = 4,
    tail_vector_lanes: comptime_int = 0,
    max_stack_pack_bytes: comptime_int = 0,
    pack_tail_columns: bool = false,
    special_low_k_pack: bool = false,
    // AArch64 f64: materialize B pairs only in the K remainder loop.
    paired_b_load: bool = false,
    pack_a: bool = false,
    k_block: comptime_int = 0,
    large_direct_k: comptime_int = 0,
    a_prefetch_k: comptime_int = 0,
};

fn checkConfig(comptime T: type, comptime cfg: Config) void {
    if (T != f32 and T != f64) @compileError("packed SIMD GEMM kernels support f32 and f64");
    if (cfg.lane_count == 0) @compileError("packed SIMD GEMM lane_count must be nonzero");
    if (cfg.tile_n == 0) @compileError("packed SIMD GEMM tile_n must be nonzero");
    if (cfg.row_groups == 0) @compileError("packed SIMD GEMM row_groups must be nonzero");
    if (cfg.k_unroll == 0) @compileError("packed SIMD GEMM k_unroll must be nonzero");
    if (cfg.tail_vector_lanes >= cfg.lane_count) @compileError("tail_vector_lanes must be smaller than lane_count");
}

fn withTile(comptime cfg: Config, comptime tile_n: comptime_int) Config {
    return .{
        .lane_count = cfg.lane_count,
        .tile_n = tile_n,
        .row_groups = cfg.row_groups,
        .k_unroll = cfg.k_unroll,
        .tail_vector_lanes = cfg.tail_vector_lanes,
        .max_stack_pack_bytes = cfg.max_stack_pack_bytes,
        .pack_tail_columns = cfg.pack_tail_columns,
        .special_low_k_pack = false,
        .pack_a = cfg.pack_a,
        .k_block = cfg.k_block,
    };
}

fn maxStackPackElems(comptime T: type, comptime cfg: Config) comptime_int {
    return cfg.max_stack_pack_bytes / @sizeOf(T);
}

fn plannedStackPackElems(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T)) usize {
    const planned_bytes = if (task.execution.pack.stack_bytes == 0) cfg.max_stack_pack_bytes else task.execution.pack.stack_bytes;
    return @min(@as(usize, maxStackPackElems(T, cfg)), planned_bytes / @sizeOf(T));
}

inline fn loadVec(comptime T: type, comptime lane_count: comptime_int, ptr: [*]const T, lda: gemm_task.BlasInt, row: usize, col: usize) @Vector(lane_count, T) {
    const V = @Vector(lane_count, T);
    const v: *align(1) const V = @ptrCast(ptr + matIndex(lda, row, col));
    return v.*;
}

inline fn storeVec(comptime T: type, comptime lane_count: comptime_int, ptr: [*]T, lda: gemm_task.BlasInt, row: usize, col: usize, value: @Vector(lane_count, T)) void {
    const V = @Vector(lane_count, T);
    const out: *align(1) V = @ptrCast(ptr + matIndex(lda, row, col));
    out.* = value;
}

inline fn oldVec(comptime T: type, comptime lane_count: comptime_int, task: gemm_task.Task(T), row: usize, col: usize) @Vector(lane_count, T) {
    if (task.beta == 0) return @splat(0);
    return loadVec(T, lane_count, task.c, task.ldc, row, col);
}

fn preparePanel(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T), j: usize, b_pack: []T) []const T {
    const panel = b_pack[0 .. task.k * cfg.tile_n];
    if (comptime cfg.special_low_k_pack and T == f32 and cfg.tile_n == 6) {
        if ((task.k == 31 or task.k == 32) and !packing.isTransposedB(T, task)) {
            packing.packBPanelF32x6NoTrans(task, j, panel);
            return panel;
        }
    }
    if (comptime cfg.special_low_k_pack and T == f64 and cfg.tile_n == 8) {
        if (task.k == 31 and !packing.isTransposedB(T, task)) {
            packing.packBPanelF64x8NoTrans(task, j, panel);
            return panel;
        }
    }
    packing.packBPanel(T, cfg.tile_n, task, j, panel);
    return panel;
}

inline fn writeVectorEpilogue(
    comptime T: type,
    comptime lane_count: comptime_int,
    task: gemm_task.Task(T),
    comptime direct_store: bool,
    row: usize,
    col: usize,
    acc: @Vector(lane_count, T),
) void {
    const out = if (comptime direct_store)
        acc
    else
        epilogue.applyVector(T, lane_count, task.alpha, task.beta, acc, oldVec(T, lane_count, task, row, col));
    storeVec(T, lane_count, task.c, task.ldc, row, col, out);
}

inline fn writeScalarEpilogue(comptime T: type, task: gemm_task.Task(T), comptime direct_store: bool, row: usize, col: usize, acc: T) void {
    task.c[matIndex(task.ldc, row, col)] = if (comptime direct_store) acc else epilogue.applyTaskScalar(T, task, acc, row, col);
}

fn fallbackRealImpl(comptime T: type, comptime direct_store: bool, task: gemm_task.Task(T)) void {
    if (!packing.isTransposedB(T, task)) {
        generic.noTransReal(T, task);
        return;
    }

    var j = task.n0;
    while (j < task.n1) : (j += 1) {
        var i: usize = 0;
        while (i < task.m) : (i += 1) {
            var acc: T = 0;
            for (0..task.k) |p| {
                acc = @mulAdd(T, task.a[matIndex(task.lda, i, p)], packing.bValue(T, task, p, j), acc);
            }
            writeScalarEpilogue(T, task, direct_store, i, j, acc);
        }
    }
}

fn fallbackReal(comptime T: type, task: gemm_task.Task(T)) void {
    if (task.alpha == 1 and task.beta == 0) return fallbackRealImpl(T, true, task);
    return fallbackRealImpl(T, false, task);
}

inline fn accumulatePackedP(
    comptime T: type,
    comptime cfg: Config,
    comptime groups: comptime_int,
    comptime paired_b_load: bool,
    task: gemm_task.Task(T),
    b_pack: []const T,
    i: usize,
    p: usize,
    acc: *[groups][cfg.tile_n]@Vector(cfg.lane_count, T),
) void {
    const V = @Vector(cfg.lane_count, T);
    const b_base = p * cfg.tile_n;
    var av: [groups]V = undefined;
    inline for (0..groups) |group| {
        av[group] = loadVec(T, cfg.lane_count, task.a, task.lda, i + group * cfg.lane_count, p);
    }
    if (comptime paired_b_load) {
        if (comptime T != f64 or cfg.lane_count != 2 or cfg.tile_n % 2 != 0) @compileError("paired B loads require f64 vector pairs");
        inline for (0..cfg.tile_n / 2) |pair| {
            const ptr: *align(1) const V = @ptrCast(b_pack.ptr + b_base + pair * 2);
            // Keep both coefficients in one vector for lane FMLA without
            // a memory barrier that forces task metadata to be reloaded.
            const values = asm (""
                : [value] "=w" (-> V),
                : [input] "0" (ptr.*),
            );
            inline for (0..2) |lane| {
                const bv: V = @splat(values[lane]);
                inline for (0..groups) |group| {
                    acc.*[group][pair * 2 + lane] = @mulAdd(V, av[group], bv, acc.*[group][pair * 2 + lane]);
                }
            }
        }
        return;
    }
    inline for (0..cfg.tile_n) |col| {
        const bv: V = @splat(b_pack[b_base + col]);
        inline for (0..groups) |group| {
            acc.*[group][col] = @mulAdd(V, av[group], bv, acc.*[group][col]);
        }
    }
}

fn kernelPacked(
    comptime T: type,
    comptime cfg: Config,
    comptime groups: comptime_int,
    comptime direct_store: bool,
    task: gemm_task.Task(T),
    b_pack: []const T,
    i: usize,
    j: usize,
    comptime continue_from_c: bool,
) void {
    const V = @Vector(cfg.lane_count, T);
    const zero: V = @splat(0);
    var acc: [groups][cfg.tile_n]V = undefined;
    inline for (0..groups) |group| {
        inline for (0..cfg.tile_n) |col| {
            acc[group][col] = if (comptime continue_from_c)
                loadVec(T, cfg.lane_count, task.c, task.ldc, i + group * cfg.lane_count, j + col)
            else
                zero;
        }
    }

    var p: usize = 0;
    if (comptime cfg.a_prefetch_k != 0 and groups == cfg.row_groups) {
        const bound = task.k -| cfg.a_prefetch_k;
        while (p + cfg.k_unroll <= bound) : (p += cfg.k_unroll) {
            inline for (0..cfg.k_unroll) |u| {
                const ahead = p + u + cfg.a_prefetch_k;
                const a_row = task.a + matIndex(task.lda, i, ahead);
                inline for (0..groups) |group| {
                    @prefetch(a_row + group * cfg.lane_count, .{ .rw = .read, .locality = 3, .cache = .data });
                }
                // A split vector can touch the line after the last start.
                @prefetch(a_row + groups * cfg.lane_count - 1, .{ .rw = .read, .locality = 3, .cache = .data });
                accumulatePackedP(T, cfg, groups, false, task, b_pack, i, p + u, &acc);
            }
        }
    }
    // The ordinary loads schedule better in the four-step main loop;
    // paired vector materialization is useful for its remaining K steps.
    while (p + cfg.k_unroll <= task.k) : (p += cfg.k_unroll) {
        inline for (0..cfg.k_unroll) |u| {
            accumulatePackedP(T, cfg, groups, false, task, b_pack, i, p + u, &acc);
        }
    }
    while (p < task.k) : (p += 1) {
        accumulatePackedP(T, cfg, groups, cfg.paired_b_load, task, b_pack, i, p, &acc);
    }

    inline for (0..groups) |group| {
        inline for (0..cfg.tile_n) |col| {
            const row = i + group * cfg.lane_count;
            writeVectorEpilogue(T, cfg.lane_count, task, direct_store, row, j + col, acc[group][col]);
        }
    }
}

fn tailRowsScalarPacked(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), b_pack: []const T, row_start: usize, j: usize, comptime continue_from_c: bool) void {
    var i = row_start;
    while (i < task.m) : (i += 1) {
        var acc: [cfg.tile_n]T = @splat(@as(T, 0));
        if (comptime continue_from_c) {
            inline for (0..cfg.tile_n) |col| acc[col] = task.c[matIndex(task.ldc, i, j + col)];
        }
        for (0..task.k) |p| {
            const av = task.a[matIndex(task.lda, i, p)];
            const b_base = p * cfg.tile_n;
            inline for (0..cfg.tile_n) |col| {
                acc[col] = @mulAdd(T, av, b_pack[b_base + col], acc[col]);
            }
        }
        inline for (0..cfg.tile_n) |col| {
            writeScalarEpilogue(T, task, direct_store, i, j + col, acc[col]);
        }
    }
}

fn tailRowsPacked(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), b_pack: []const T, row_start: usize, j: usize, comptime continue_from_c: bool) void {
    var i = row_start;

    inline for (1..cfg.row_groups) |offset| {
        const groups = cfg.row_groups - offset;
        while (i + cfg.lane_count * groups <= task.m) : (i += cfg.lane_count * groups) {
            kernelPacked(T, cfg, groups, direct_store, task, b_pack, i, j, continue_from_c);
        }
    }

    if (comptime cfg.tail_vector_lanes != 0) {
        const tail_cfg = Config{
            .lane_count = cfg.tail_vector_lanes,
            .tile_n = cfg.tile_n,
            .row_groups = 1,
            .k_unroll = cfg.k_unroll,
        };
        while (i + cfg.tail_vector_lanes <= task.m) : (i += cfg.tail_vector_lanes) {
            kernelPacked(T, tail_cfg, 1, direct_store, task, b_pack, i, j, continue_from_c);
        }
    }

    tailRowsScalarPacked(T, cfg, direct_store, task, b_pack, i, j, continue_from_c);
}

fn runPreparedPanel(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), panel: []const T, j: usize, comptime continue_from_c: bool) void {
    var i: usize = 0;
    while (i + cfg.lane_count * cfg.row_groups <= task.m) : (i += cfg.lane_count * cfg.row_groups) {
        kernelPacked(T, cfg, cfg.row_groups, direct_store, task, panel, i, j, continue_from_c);
    }
    tailRowsPacked(T, cfg, direct_store, task, panel, i, j, continue_from_c);
}

fn runPanel(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), b_pack: []T, j: usize, comptime continue_from_c: bool) void {
    runPreparedPanel(T, cfg, direct_store, task, preparePanel(T, cfg, task, j, b_pack), j, continue_from_c);
}

fn tailColsPackedN(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), b_pack: []T, j: usize, comptime continue_from_c: bool) void {
    runPanel(T, cfg, direct_store, task, b_pack, j, continue_from_c);
}

fn tailColsPacked(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), b_pack: []T, j: usize, comptime continue_from_c: bool) void {
    const tile_n = task.n1 - j;
    if (tile_n == 0) return;
    inline for (1..cfg.tile_n) |tail_tile_n| {
        if (tile_n == tail_tile_n) {
            tailColsPackedN(T, withTile(cfg, tail_tile_n), direct_store, task, b_pack, j, continue_from_c);
            return;
        }
    }
    unreachable;
}

fn tailColsGeneric(comptime T: type, task: gemm_task.Task(T), j: usize) void {
    var tail = task;
    tail.n0 = j;
    fallbackReal(T, tail);
}

fn noTransRealWithPack(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), b_pack: []T, comptime continue_from_c: bool) void {
    var j = task.n0;
    while (j + cfg.tile_n <= task.n1) : (j += cfg.tile_n) {
        runPanel(T, cfg, direct_store, task, b_pack, j, continue_from_c);
    }

    if (j < task.n1) {
        if (comptime cfg.pack_tail_columns) {
            tailColsPacked(T, cfg, direct_store, task, b_pack, j, continue_from_c);
        } else {
            tailColsGeneric(T, task, j);
        }
    }
}

// Micro-panel A layout turns the K loop's strided column reads into a
// contiguous stream. Reuse each packed A panel across all assigned B columns.
fn withPackedA(comptime T: type, comptime cfg: Config, comptime direct_store: bool, task: gemm_task.Task(T), b_pack: []T) bool {
    const mr = cfg.lane_count * cfg.row_groups;
    const blocks = @divCeil(task.m, mr);
    const allocator = task.scratch_allocator orelse std.heap.c_allocator;
    const a_pack = allocator.alloc(T, blocks * mr * task.k) catch return false;
    defer allocator.free(a_pack);
    for (0..blocks) |block| {
        const row = block * mr;
        const count = @min(mr, task.m - row);
        for (0..task.k) |p| {
            @memcpy(a_pack[block * mr * task.k + p * mr ..][0..count], task.a[matIndex(task.lda, row, p)..][0..count]);
        }
    }
    var j = task.n0;
    while (j + cfg.tile_n <= task.n1) : (j += cfg.tile_n) {
        const panel = preparePanel(T, cfg, task, j, b_pack);
        for (0..blocks) |block| {
            var sub = task;
            sub.m = @min(mr, task.m - block * mr);
            sub.a = a_pack.ptr + block * mr * task.k;
            sub.lda = mr;
            sub.c = task.c + block * mr;
            runPreparedPanel(T, cfg, direct_store, sub, panel, j, false);
        }
    }
    if (j < task.n1) {
        inline for (1..cfg.tile_n) |width| {
            if (task.n1 - j == width) {
                const tail_cfg = comptime withTile(cfg, width);
                const panel = preparePanel(T, tail_cfg, task, j, b_pack);
                for (0..blocks) |block| {
                    var sub = task;
                    sub.m = @min(mr, task.m - block * mr);
                    sub.a = a_pack.ptr + block * mr * task.k;
                    sub.lda = mr;
                    sub.c = task.c + block * mr;
                    runPreparedPanel(T, tail_cfg, direct_store, sub, panel, j, false);
                }
                break;
            }
        }
    }
    return true;
}

fn noTransRealWithPackSelected(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T), b_pack: []T) void {
    if (comptime cfg.pack_a) {
        if (task.m >= 64 and task.k >= 256 and task.n1 - task.n0 >= 64) {
            if (task.alpha == 1 and task.beta == 0) {
                if (withPackedA(T, cfg, true, task, b_pack)) return;
            } else {
                if (withPackedA(T, cfg, false, task, b_pack)) return;
            }
        }
    }
    if (task.alpha == 1 and task.beta == 0) return noTransRealWithPack(T, cfg, true, task, b_pack, false);
    return noTransRealWithPack(T, cfg, false, task, b_pack, false);
}

fn noTransRealWithHeapPack(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T), pack_elems: usize) void {
    const allocator = task.scratch_allocator orelse std.heap.c_allocator;
    const b_pack = allocator.alloc(T, pack_elems) catch {
        fallbackReal(T, task);
        return;
    };
    defer allocator.free(b_pack);
    noTransRealWithPackSelected(T, cfg, task, b_pack);
}

inline fn withAPrefetch(comptime cfg: Config) Config {
    var tuned = cfg;
    tuned.a_prefetch_k = 8;
    return tuned;
}

noinline fn largeDirect(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T)) void {
    if (comptime T == f64 and @import("builtin").target.cpu.arch == .x86_64 and cfg.lane_count == 8 and cfg.row_groups == 3) {
        if (task.m >= 384 and task.k >= 384 and task.lda >= 384)
            return largeDirectBody(T, withAPrefetch(cfg), task);
    }
    return largeDirectBody(T, cfg, task);
}

// Store the exact native-width accumulator between K panels. Continuing
// from that value preserves the same FMA sequence for alpha=1 and beta=0.
inline fn largeDirectBody(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T)) void {
    const kc = cfg.large_direct_k;
    comptime std.debug.assert(kc * cfg.tile_n * @sizeOf(T) <= 8192);
    var b_pack: [kc * cfg.tile_n]T align(64) = undefined;
    var p: usize = 0;
    while (p < task.k) {
        var part = task;
        part.k = @min(kc, task.k - p);
        part.a = task.a + matIndex(task.lda, 0, p);
        part.b = task.b + p;
        if (p == 0) {
            noTransRealWithPack(T, cfg, true, part, &b_pack, false);
        } else {
            noTransRealWithPack(T, cfg, true, part, &b_pack, true);
        }
        p += part.k;
    }
}

// A complete output macro-tile stays resident across the ordered K slabs.
// Reuse the same pack, register tiles, tails and continuation as largeDirect.
// The row and column cuts preserve its 24x8 micro-tile boundaries. A small
// final row block is merged to retain the original prefetch variant.
noinline fn largeRotationBlocked(comptime cfg: Config, task: gemm_task.Task(f64)) void {
    const mc = 384;
    const nc = 192;
    comptime std.debug.assert(mc % (cfg.row_groups * cfg.lane_count) == 0 and nc % cfg.tile_n == 0);
    var col = task.n0;
    while (col < task.n1) {
        const end = col + @min(nc, task.n1 - col);
        var row: usize = 0;
        while (row < task.m) {
            const remaining = task.m - row;
            const rows = if (remaining < 2 * mc) remaining else mc;
            var part = task;
            part.n0 = col;
            part.n1 = end;
            part.m = rows;
            part.a += row;
            part.c += row;
            largeDirect(f64, cfg, part);
            row += rows;
        }
        col = end;
    }
}

// Three groups of eight columns keep 24 independent accumulators live.
// Limiting the unroll allows all of them to stay in AVX-512 registers.
fn registerTile(comptime cfg: Config, comptime kc: usize) Config {
    var tuned = cfg;
    tuned.tile_n = 8;
    tuned.row_groups = 3;
    tuned.k_unroll = 2;
    tuned.large_direct_k = kc;
    return tuned;
}

const checked_pack_bytes = 32 * 1024;

noinline fn runCheckedWholeF64(comptime cfg: Config, task: gemm_task.Task(f64)) void {
    var packed_b: [checked_pack_bytes / @sizeOf(f64)]f64 align(64) = undefined;
    if (task.alpha == 1 and task.beta == 0)
        return noTransRealWithPack(f64, cfg, true, task, &packed_b, false);
    return noTransRealWithPack(f64, cfg, false, task, &packed_b, false);
}

fn checkedTile(comptime cfg: Config) Config {
    if (cfg.lane_count == 8) return registerTile(cfg, 128);
    var selected = cfg;
    selected.large_direct_k = 128;
    return selected;
}

/// The public checked transpose owns the input lease. This worker packs only
/// B into fixed, plan-bounded stack storage. The direct epilogue alone can
/// carry an exact native accumulator through consecutive K panels in C.
pub fn checkedF64PackedB(comptime cfg: Config, task: gemm_task.Task(f64)) void {
    const selected = comptime checkedTile(cfg);
    const plan_elems = plannedStackPackElems(f64, selected, task);
    const direct = task.alpha == 1 and task.beta == 0;
    if (direct and task.m >= 128 and task.n1 - task.n0 >= 64 and task.k >= 320) {
        if (comptime cfg.lane_count == 8) {
            if (task.m >= 768 and task.k >= 768 and 96 * selected.tile_n <= plan_elems) {
                const tile = comptime registerTile(cfg, 96);
                if (task.ordered_f64 == .rotation_packed)
                    return largeRotationBlocked(tile, task);
                return largeDirect(f64, tile, task);
            }
        }
        if (selected.large_direct_k * selected.tile_n <= plan_elems)
            return largeDirect(f64, selected, task);
    }
    if (checked_pack_bytes / @sizeOf(f64) <= plan_elems and
        task.k <= checked_pack_bytes / (@sizeOf(f64) * selected.tile_n))
    {
        return runCheckedWholeF64(selected, task);
    }
    return generic.noTransRealF64(task);
}

pub fn noTransReal(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T)) void {
    if (comptime cfg.large_direct_k != 0) {
        if (task.b_layout == .no_trans and task.alpha == 1 and task.beta == 0 and
            task.m >= 128 and task.n1 - task.n0 >= 64 and task.k >= (if (T == f64) 320 else 640) and
            cfg.large_direct_k * cfg.tile_n <= plannedStackPackElems(T, cfg, task))
        {
            if (T == f64) {
                // Reduce the cache footprint of the active A panel when
                // rows and contraction length are both large.
                if (task.m >= 768 and task.k >= 768)
                    return largeDirect(T, registerTile(cfg, 96), task);
                return largeDirect(T, registerTile(cfg, cfg.large_direct_k), task);
            }
            // Three F32 groups help when every A and C column starts on a
            // cache line. Retain the wider original tile for split loads.
            if (task.lda & 15 == 0 and task.ldc & 15 == 0 and
                (@intFromPtr(task.a) | @intFromPtr(task.c)) & 63 == 0)
                return largeDirect(T, registerTile(cfg, cfg.large_direct_k), task);
            return largeDirect(T, cfg, task);
        }
    }
    if (comptime cfg.k_block != 0) {
        if (task.m >= 64 and task.n1 - task.n0 >= 24 and task.k > cfg.k_block) {
            var p: usize = 0;
            while (p < task.k) : (p += cfg.k_block) {
                var sub = task;
                sub.k = @min(cfg.k_block, task.k - p);
                sub.a = task.a + matIndex(task.lda, 0, p);
                sub.b = task.b + if (task.b_layout == .no_trans) p else matIndex(task.ldb, 0, p);
                sub.beta = if (p == 0) task.beta else 1;
                noTransRealUnblocked(T, cfg, sub);
            }
            return;
        }
    }
    noTransRealUnblocked(T, cfg, task);
}

fn noTransRealUnblocked(comptime T: type, comptime cfg: Config, task: gemm_task.Task(T)) void {
    comptime checkConfig(T, cfg);
    const pack_elems = task.k * cfg.tile_n;

    if (comptime cfg.max_stack_pack_bytes != 0) {
        if (pack_elems <= plannedStackPackElems(T, cfg, task)) {
            var stack_pack: [maxStackPackElems(T, cfg)]T = undefined;
            noTransRealWithPackSelected(T, cfg, task, stack_pack[0..pack_elems]);
            return;
        }
    }

    noTransRealWithHeapPack(T, cfg, task, pack_elems);
}

/// Exercise the bounded checked kernel's cache traversal on small fixtures.
pub const testing = if (@import("builtin").is_test) struct {
    pub const direct = largeDirect;
    pub const rotationBlocked = largeRotationBlocked;
} else struct {};
