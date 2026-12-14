// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Transactional batched small real LAPACK kernels for NVIDIA SM80.
const nvvm = @import("nvvm.zig");
const math = @import("arithmetic.zig");
const W = 32;
const warps = 4;
const threads = W * warps;
const size = W * W;
const full_mask = 0xffffffff;

fn tid() u32 {
    return nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
}

fn cta() u32 {
    return nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
}

fn blockValid() bool {
    return nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.x"() == threads and
        nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.y"() == 1 and
        nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.z"() == 1;
}

fn gridValid() bool {
    return nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"() == 0 and
        nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.z"() == 0;
}

fn barrier() void {
    nvvm.@"llvm.nvvm.barrier0"();
}

fn warpSync() void {
    nvvm.@"llvm.nvvm.bar.warp.sync"(full_mask);
}

fn ballot(predicate: bool) u32 {
    return nvvm.@"llvm.nvvm.vote.ballot.sync"(full_mask, predicate);
}

fn warpRead32(value: u32, source: u32) u32 {
    return nvvm.@"llvm.nvvm.shfl.sync.idx.i32"(full_mask, value, source, W - 1);
}

fn warpRead(comptime T: type, value: T, source: u32) T {
    if (T == f32) return @bitCast(warpRead32(@bitCast(value), source));
    const bits: u64 = @bitCast(value);
    const lo = warpRead32(@truncate(bits), source);
    const hi = warpRead32(@truncate(bits >> 32), source);
    return @bitCast((@as(u64, hi) << 32) | lo);
}

fn PotrfScratch(comptime T: type) type {
    return [warps][size]T;
}

var potrf64: PotrfScratch(f64) addrspace(.shared) = undefined;
var potrf32: PotrfScratch(f32) addrspace(.shared) = undefined;

inline fn potrf(comptime T: type, work: *addrspace(.shared) PotrfScratch(T), a: [*]const T, l: [*]T, info: [*]u32, n: u32, lda: u32, ldl: u32, a_stride: u64, l_stride: u64, batches: u32) void {
    @setFloatMode(.strict);
    if (!gridValid()) return;
    const block = @as(u64, cta()) * warps;
    const thread = tid();
    const warp = thread / W;
    const lane = thread % W;
    const batch = block + warp;
    if (!blockValid()) {
        if (thread == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.y"() == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.z"() == 0) {
            var row = block;
            while (row < @min(block + warps, batches)) : (row += 1) info[row] = math.status.shape;
        }
        return;
    }
    if (batch >= batches) return;

    if (n == 0 or n > math.max_order or !math.validExtent(T, n, lda, a_stride, batches) or
        !math.validExtent(T, n, ldl, l_stride, batches))
    {
        if (lane == 0) info[batch] = math.status.shape;
        return;
    }

    const input = a + batch * a_stride;
    const output = l + batch * l_stride;
    if (n == 1) {
        if (lane == 0) {
            const first = input[0];
            if (!math.finite(T, first)) {
                info[batch] = math.status.nonfinite;
            } else if (first <= 0) {
                info[batch] = 1;
            } else {
                output[0] = @sqrt(first);
                info[batch] = math.status.success;
            }
        }
        return;
    }
    const factor = &work[warp];
    var finite_input = true;
    var diagonal_input = true;
    if (lane < n) {
        for (0..lane + 1) |column| {
            const value = input[@as(u64, lda) * column + lane];
            factor[column * W + lane] = value;
            finite_input = finite_input and math.finite(T, value);
            diagonal_input = diagonal_input and (column == lane or math.sameBits(T, value, 0));
        }
    }
    if (ballot(!finite_input) != 0) {
        if (lane == 0) info[batch] = math.status.nonfinite;
        return;
    }
    if (ballot(!diagonal_input) == 0) {
        const diag = if (lane < n) factor[lane * W + lane] else 1;
        const failed = ballot(diag <= 0);
        if (failed != 0) {
            if (lane == 0) info[batch] = @as(u32, @ctz(failed)) + 1;
            return;
        }
        if (lane < n) {
            for (0..lane) |column| output[@as(u64, ldl) * column + lane] = 0;
            output[@as(u64, ldl) * lane + lane] = @sqrt(diag);
        }
        warpSync();
        if (lane == 0) info[batch] = math.status.success;
        return;
    }
    warpSync();

    for (0..n) |column| {
        var value: T = 0;
        if (lane >= column and lane < n) {
            value = factor[column * W + lane];
            for (0..column) |j| value = @mulAdd(T, -factor[j * W + lane], factor[j * W + column], value);
        }
        const diag = warpRead(T, value, @intCast(column));
        if (!math.finite(T, diag) or diag <= 0) {
            if (lane == 0) info[batch] = if (math.finite(T, diag)) @as(u32, @intCast(column + 1)) else math.status.arithmetic;
            return;
        }

        // A sqrt of a positive representable value has a finite reciprocal.
        const root = warpRead(T, if (lane == column) @sqrt(diag) else 0, @intCast(column));
        const inv = warpRead(T, if (lane == column) 1 / root else 0, @intCast(column));
        const committed = if (lane == column) root else value * inv;
        if (ballot(lane > column and lane < n and !math.finite(T, committed)) != 0) {
            if (lane == 0) info[batch] = math.status.arithmetic;
            return;
        }
        if (lane >= column and lane < n) factor[column * W + lane] = committed;
        warpSync();
    }

    if (lane < n) {
        for (0..lane + 1) |column| output[@as(u64, ldl) * column + lane] = factor[column * W + lane];
    }
    warpSync();
    if (lane == 0) info[batch] = math.status.success;
}

export fn zynum_gpu_potrf_f64(a: [*]const f64, l: [*]f64, info: [*]u32, n: u32, lda: u32, ldl: u32, a_stride: u64, l_stride: u64, batches: u32) callconv(.nvptx_kernel) void {
    potrf(f64, &potrf64, a, l, info, n, lda, ldl, a_stride, l_stride, batches);
}

export fn zynum_gpu_potrf_f32(a: [*]const f32, l: [*]f32, info: [*]u32, n: u32, lda: u32, ldl: u32, a_stride: u64, l_stride: u64, batches: u32) callconv(.nvptx_kernel) void {
    potrf(f32, &potrf32, a, l, info, n, lda, ldl, a_stride, l_stride, batches);
}

fn JacobiScratch(comptime T: type, comptime capacity: usize) type {
    const elements = capacity * capacity;
    return struct {
        matrix: extern union {
            jacobi: [elements]T,
            normalized: [elements]f64,
            planes: [2][if (capacity == W) math.order32_triangle else 0]T,
        },
        v: [elements]T,
        c: [capacity]T,
        s: [capacity]T,
        diagonal: [capacity]T,
        result: [capacity]T,
        lambda: [capacity]f64,
        partner: [if (capacity == W) W else 0]u32,
        order: [capacity]u32,
        reduce: [3][warps]f64,
    };
}
var eig64: JacobiScratch(f64, W) addrspace(.shared) = undefined;
var eig32: JacobiScratch(f32, W) addrspace(.shared) = undefined;
const small_capacity = 16;
var small64: [warps]JacobiScratch(f64, small_capacity) addrspace(.shared) = undefined;
var small32: [warps]JacobiScratch(f32, small_capacity) addrspace(.shared) = undefined;

inline fn scopeBarrier(comptime warp_scope: bool) void {
    if (warp_scope) warpSync() else barrier();
}

const Dimension = math.Dimension;

inline fn scopeFold(comptime maximum: bool, comptime warp_scope: bool, scratch: *addrspace(.shared) [warps]f64, value: f64, thread: u32) f64 {
    const lane = thread % W;
    var acc = value;
    inline for (.{ 16, 8, 4, 2, 1 }) |bit| {
        const other = warpRead(f64, acc, lane ^ bit);
        acc = if (maximum) @max(acc, other) else acc + other;
    }
    if (warp_scope) {
        const result = warpRead(f64, acc, 0);
        warpSync();
        return result;
    }
    if (lane == 0) scratch[thread / W] = acc;
    barrier();
    var result: f64 = 0;
    inline for (0..warps) |k| {
        result = if (maximum) @max(result, scratch[k]) else result + scratch[k];
    }
    barrier();
    return result;
}

inline fn foldTogether(comptime count: usize, comptime maximum: bool, comptime warp_scope: bool, scratch: *addrspace(.shared) [3][warps]f64, values: [count]f64, thread: u32) [count]f64 {
    const lane = thread % W;
    var acc = values;
    inline for (.{ 16, 8, 4, 2, 1 }) |bit| {
        inline for (&acc) |*value| {
            const other = warpRead(f64, value.*, lane ^ bit);
            value.* = if (maximum) @max(value.*, other) else value.* + other;
        }
    }
    if (warp_scope) {
        inline for (&acc) |*value| value.* = warpRead(f64, value.*, 0);
        warpSync();
        return acc;
    }

    if (lane == 0) {
        inline for (acc, 0..) |value, j| scratch[j][thread / W] = value;
    }
    barrier();
    var result: [count]f64 = @splat(0);
    inline for (&result, 0..) |*value, j| {
        inline for (0..warps) |k| {
            value.* = if (maximum) @max(value.*, scratch[j][k]) else value.* + scratch[j][k];
        }
    }
    barrier();
    return result;
}

fn index(row: u32, column: u32, n: u32) u32 {
    return column * n + row;
}

inline fn jacobiRound(comptime T: type, comptime capacity: usize, comptime warp_scope: bool, ws: *addrspace(.shared) JacobiScratch(T, capacity), dim: Dimension, thread: u32, round: u32, last: u32) void {
    @setFloatMode(.strict);
    const n = dim.n;
    const workers = if (warp_scope) W else threads;
    const pairs = (last + 1) / 2;
    if (thread < pairs) {
        const p_q = math.pair(last, round, thread);
        const p = p_q.p;
        const q = p_q.q;
        const a = ws.matrix.jacobi[index(p, p, n)];
        const r = if (q < n)
            math.rotation(T, a, ws.matrix.jacobi[index(p, q, n)], ws.matrix.jacobi[index(q, q, n)])
        else
            math.Rotation(T){ .c = 1, .s = 0, .dp = a, .dq = 0 };
        ws.c[p] = r.c;
        ws.s[p] = -r.s;
        ws.diagonal[p] = r.dp;
        if (q < n) {
            ws.c[q] = r.c;
            ws.s[q] = r.s;
            ws.diagonal[q] = r.dq;
        }
    }
    scopeBarrier(warp_scope);

    var vector_task = thread;
    while (vector_task < n * pairs) : (vector_task += workers) {
        const row, const pair_index = dim.rowColumn(vector_task);
        const pq = math.pair(last, round, pair_index);
        if (pq.q >= n) continue;
        const s = ws.s[pq.q];
        if (s == 0) continue;
        const c = ws.c[pq.p];
        const p = index(row, pq.p, n);
        const q = index(row, pq.q, n);
        const vp = ws.v[p];
        const vq = ws.v[q];
        ws.v[p] = @mulAdd(T, -s, vq, c * vp);
        ws.v[q] = @mulAdd(T, s, vp, c * vq);
    }

    // Assign one owner to each unordered pair-pair tile. Its four input
    // entries and their symmetric mirrors are disjoint from every other
    // tile, so the similarity can overwrite the old tile in place.
    const pair_dim = Dimension.init(pairs);
    var tile_task = thread;
    while (tile_task < pairs * pairs) : (tile_task += workers) {
        const row_pair, const col_pair = pair_dim.rowColumn(tile_task);
        if (row_pair < col_pair) continue;
        const rows = math.pair(last, round, row_pair);
        if (row_pair == col_pair) {
            ws.matrix.jacobi[index(rows.p, rows.p, n)] = ws.diagonal[rows.p];
            if (rows.q < n) {
                ws.matrix.jacobi[index(rows.q, rows.q, n)] = ws.diagonal[rows.q];
                if (ws.s[rows.q] != 0) {
                    ws.matrix.jacobi[index(rows.p, rows.q, n)] = 0;
                    ws.matrix.jacobi[index(rows.q, rows.p, n)] = 0;
                }
            }
            continue;
        }

        const columns = math.pair(last, round, col_pair);
        const r = [2]u32{ rows.p, rows.q };
        const c = [2]u32{ columns.p, columns.q };
        var input: [2][2]T = @splat(@splat(0));
        var row_angles: [2]math.Angle(T) = undefined;
        var col_angles: [2]math.Angle(T) = undefined;
        inline for (0..2) |axis| {
            row_angles[axis] = if (r[axis] < n) .{ .c = ws.c[r[axis]], .s = ws.s[r[axis]] } else .{ .c = 1, .s = 0 };
            col_angles[axis] = if (c[axis] < n) .{ .c = ws.c[c[axis]], .s = ws.s[c[axis]] } else .{ .c = 1, .s = 0 };
            inline for (0..2) |col| {
                if (r[axis] < n and c[col] < n) input[axis][col] = ws.matrix.jacobi[index(r[axis], c[col], n)];
            }
        }

        inline for (0..2) |row| {
            inline for (0..2) |col| {
                if (r[row] < n and c[col] < n) {
                    const value = math.rotatedEntry(T, row, col, input, row_angles, col_angles, r[row] > c[col]);
                    ws.matrix.jacobi[index(r[row], c[col], n)] = value;
                    ws.matrix.jacobi[index(c[col], r[row], n)] = value;
                }
            }
        }
    }
    scopeBarrier(warp_scope);
}

inline fn convergence(comptime T: type, comptime capacity: usize, comptime warp_scope: bool, ws: *addrspace(.shared) JacobiScratch(T, capacity), dim: Dimension, thread: u32) u32 {
    const n = dim.n;
    const workers = if (warp_scope) W else threads;
    var max: f64 = 0;
    var i = thread;
    while (i < n * n) : (i += workers) {
        const value = ws.matrix.jacobi[i];
        if (!math.finite(T, value)) {
            max = @bitCast(@as(u64, 0x7ff0000000000000));
            break;
        }
        const row, const column = dim.rowColumn(i);
        if (row != column) max = @max(max, @abs(value));
    }
    const largest = scopeFold(true, warp_scope, &ws.reduce[0], max, thread);
    if (!math.finite(f64, largest)) return math.status.arithmetic;
    return if (largest <= math.entryTolerance(T)) math.status.success else math.status.iteration_limit;
}

inline fn verifyEigen(comptime T: type, comptime capacity: usize, comptime warp_scope: bool, ws: *addrspace(.shared) JacobiScratch(T, capacity), a: [*]const T, lda: u32, scale: T, dim: Dimension, thread: u32) bool {
    @setFloatMode(.strict);
    const n = dim.n;
    const workers = if (warp_scope) W else threads;
    if (scale == 0) return true;
    // Reuse the similarity matrix for a normalized copy of the original
    // input after staging the rounded output spectrum.
    const denom: f64 = scale;
    if (thread < n) ws.lambda[thread] = @as(f64, ws.result[thread]) / denom;
    var i = thread;
    while (i < n * n) : (i += workers) {
        const row, const column = dim.rowColumn(i);
        ws.matrix.normalized[i] = @as(f64, a[@as(u64, lda) * column + row]) / denom;
    }
    scopeBarrier(warp_scope);

    // Check the values after final rounding in the original units.
    var residual: f64 = 0;
    var gram: f64 = 0;
    var norm: f64 = 0;
    i = thread;
    while (i < n * n) : (i += workers) {
        const row, const column = dim.rowColumn(i);
        var av: f64 = 0;
        var vv: f64 = 0;
        for (0..n) |k0| {
            const k: u32 = @intCast(k0);
            const v = ws.v[index(k, column, n)];
            av = @mulAdd(f64, ws.matrix.normalized[index(row, k, n)], v, av);
            vv = @mulAdd(f64, ws.v[index(k, row, n)], v, vv);
        }
        const r = @mulAdd(f64, -ws.lambda[column], ws.v[i], av);
        const g = vv - @as(f64, if (row == column) 1 else 0);
        const original = ws.matrix.normalized[i];
        residual = @mulAdd(f64, r, r, residual);
        gram = @mulAdd(f64, g, g, gram);
        norm = @mulAdd(f64, original, original, norm);
    }
    const r, const g, const scale_squared = foldTogether(3, false, warp_scope, &ws.reduce, .{ residual, gram, norm }, thread);
    const rtol = math.residualThreshold(T);
    const gtol = math.gramThreshold(T);
    return (r <= rtol * rtol * scale_squared) and (g <= gtol * gtol);
}

inline fn publishEigen(comptime T: type, comptime capacity: usize, comptime warp_scope: bool, ws: *addrspace(.shared) JacobiScratch(T, capacity), dim: Dimension, thread: u32, values: [*]T, vectors: [*]T, ldv: u32) void {
    const n = dim.n;
    const workers = if (warp_scope) W else threads;
    if (thread < n) {
        const value = ws.result[thread];
        var rank: u32 = 0;
        for (0..n) |j| {
            const other = ws.result[j];
            if (other < value or (other == value and j < thread)) rank += 1;
        }
        ws.order[rank] = thread;
        values[rank] = value;
    }
    scopeBarrier(warp_scope);
    var i = thread;
    while (i < n * n) : (i += workers) {
        const row, const column = dim.rowColumn(i);
        vectors[@as(u64, ldv) * column + row] = ws.v[index(row, ws.order[column], n)];
    }
    scopeBarrier(warp_scope);
}

// Each thread holds one row. Each warp handles one of four columns at
// once, and the next plane prevents inter-warp read/write overlap.
inline fn packedRound32(comptime T: type, ws: *addrspace(.shared) JacobiScratch(T, W), thread: u32, round: u32, plane: u1) void {
    @setFloatMode(.strict);
    const source = &ws.matrix.planes[plane];
    const target = &ws.matrix.planes[plane ^ 1];
    const row = thread & 31;
    const stripe = thread >> 5;
    if (thread < 16) {
        const pair = math.pair(31, round, thread);
        const p = pair.p;
        const q = pair.q;
        const r = math.rotation(T, source[math.packed32(p, p)], source[math.packed32(p, q)], source[math.packed32(q, q)]);
        ws.c[p] = r.c;
        ws.c[q] = r.c;
        ws.s[p] = -r.s;
        ws.s[q] = r.s;
        ws.diagonal[p] = r.dp;
        ws.diagonal[q] = r.dq;
        ws.partner[p] = q;
        ws.partner[q] = p;
    }
    barrier();

    var pair_index = stripe;
    while (pair_index < 16) : (pair_index += warps) {
        const pair = math.pair(31, round, pair_index);
        const s = ws.s[pair.q];
        if (s == 0) continue;
        const c = ws.c[pair.p];
        const p = (pair.p << 5) + row;
        const q = (pair.q << 5) + row;
        const vp = ws.v[p];
        const vq = ws.v[q];
        ws.v[p] = @mulAdd(T, -s, vq, c * vp);
        ws.v[q] = @mulAdd(T, s, vp, c * vq);
    }

    const left: math.Angle(T) = .{ .c = ws.c[row], .s = ws.s[row] };
    const partner_row = ws.partner[row];
    var column = stripe;
    while (column < row) : (column += warps) {
        const right: math.Angle(T) = .{ .c = ws.c[column], .s = ws.s[column] };
        target[math.packed32(row, column)] = if (column == partner_row and left.s != 0)
            0
        else
            math.lower32(T, source, row, column, partner_row, ws.partner[column], left, right);
    }
    if (column == row) target[math.packed32(row, row)] = ws.diagonal[row];
    barrier();
}

inline fn packedConvergence32(comptime T: type, ws: *addrspace(.shared) JacobiScratch(T, W), thread: u32, plane: u1) u32 {
    const source = &ws.matrix.planes[plane];
    const row = thread & 31;
    var max_abs: f64 = 0;
    var column = thread >> 5;
    while (column <= row) : (column += warps) {
        const value = source[math.packed32(row, column)];
        if (!math.finite(T, value)) {
            max_abs = @bitCast(@as(u64, 0x7ff0000000000000));
            break;
        }
        if (column != row) max_abs = @max(max_abs, @abs(value));
    }
    const largest = scopeFold(true, false, &ws.reduce[0], max_abs, thread);
    if (!math.finite(f64, largest)) return math.status.arithmetic;
    return if (largest <= math.entryTolerance(T)) math.status.success else math.status.iteration_limit;
}

inline fn solvePacked32(comptime T: type, ws: *addrspace(.shared) JacobiScratch(T, W), scale: T, thread: u32, max_sweeps: u32) u32 {
    @setFloatMode(.strict);
    const row = thread & 31;
    var column = thread >> 5;
    var loses_value: f64 = 0;
    while (column <= row) : (column += warps) {
        const pos = math.packed32(row, column);
        const old = ws.matrix.planes[0][pos];
        const scaled = old / scale;
        if (old != 0 and scaled == 0) loses_value = 1;
        ws.matrix.planes[0][pos] = scaled;
    }
    if (scopeFold(true, false, &ws.reduce[0], loses_value, thread) != 0) return math.status.accuracy;

    var plane: u1 = 0;
    var convergence_status = packedConvergence32(T, ws, thread, plane);
    var sweep: u32 = 0;
    while (convergence_status == math.status.iteration_limit and sweep < max_sweeps) : (sweep += 1) {
        for (0..31) |round| {
            packedRound32(T, ws, thread, @intCast(round), plane);
            plane ^= 1;
        }
        convergence_status = packedConvergence32(T, ws, thread, plane);
    }
    if (convergence_status != math.status.success) return convergence_status;

    var invalid: f64 = 0;
    if (thread < W) {
        const value = ws.matrix.planes[plane][math.packed32(thread, thread)] * scale;
        ws.result[thread] = value;
        invalid = if (math.finite(T, value)) 0 else 1;
    }
    return if (scopeFold(true, false, &ws.reduce[0], invalid, thread) == 0) math.status.success else math.status.arithmetic;
}

inline fn syev(comptime T: type, comptime capacity: usize, comptime warp_scope: bool, ws: *addrspace(.shared) JacobiScratch(T, capacity), a: [*]const T, w: [*]T, v: [*]T, info: [*]u32, n: u32, lda: u32, ldv: u32, a_stride: u64, w_stride: u64, v_stride: u64, batches: u32, max_sweeps: u32) void {
    @setFloatMode(.strict);
    const global_thread = tid();
    const workers = if (warp_scope) W else threads;
    const thread = global_thread % workers;
    const batch_block = @as(u64, cta()) * (if (warp_scope) @as(u64, warps) else 1);
    const batch = batch_block + global_thread / workers;
    if (!gridValid() or batch >= batches) return;
    if (!blockValid() or n == 0 or n > capacity or max_sweeps > math.max_sweeps_allowed or
        !math.validExtent(T, n, lda, a_stride, batches) or !math.validExtent(T, n, ldv, v_stride, batches) or
        (batches > 1 and (w_stride < n or w_stride > ((@as(u64, 0xffffffffffffffff) / @sizeOf(T)) - n) / (batches - 1))))
    {
        if (global_thread == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.y"() == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.z"() == 0) {
            var case = batch_block;
            while (case < @min(batch_block + (if (warp_scope) @as(u64, warps) else 1), batches)) : (case += 1) info[case] = math.status.shape;
        }
        return;
    }
    const input = a + batch * a_stride;
    if (n == 1) {
        if (thread == 0) {
            const first = input[0];
            if (!math.finite(T, first)) {
                info[batch] = math.status.nonfinite;
            } else {
                w[batch * w_stride] = first;
                v[batch * v_stride] = 1;
                info[batch] = math.status.success;
            }
        }
        return;
    }
    const dim = Dimension.init(n);
    const use_packed = T == f64 and capacity == W and !warp_scope and n == W;
    var local_max: f64 = 0;
    var invalid: f64 = 0;
    var i = thread;
    while (i < n * n) : (i += workers) {
        const row, const column = dim.rowColumn(i);
        const value = input[@as(u64, lda) * column + row];
        if (use_packed) {
            if (row >= column) ws.matrix.planes[0][math.packed32(row, column)] = value;
        } else {
            ws.matrix.jacobi[i] = value;
        }
        ws.v[i] = if (row == column) 1 else 0;
        if (!math.finite(T, value)) {
            invalid = 3;
        } else {
            local_max = @max(local_max, @abs(value));
            if (row != column and value != 0) invalid = @max(invalid, 1);
            if (row > column and !math.sameBits(T, value, input[@as(u64, lda) * row + column]))
                invalid = @max(invalid, 2);
        }
    }
    const input_error, const largest_input = foldTogether(2, true, warp_scope, &ws.reduce, .{ invalid, local_max }, thread);
    if (input_error >= 2) {
        if (thread == 0) info[batch] = if (input_error == 3) math.status.nonfinite else math.status.asymmetric;
        return;
    }
    const scale: T = @floatCast(largest_input);
    if (input_error == 0) {
        // The finite, symmetric input is diagonal. V already holds the
        // identity, so the exact diagonal and its permutation have zero
        // residual and Gram error. Normalizing by the largest magnitude
        // here could erase independent small but representable values.
        if (thread < n) ws.result[thread] = input[@as(u64, lda) * thread + thread];
        scopeBarrier(warp_scope);
        publishEigen(T, capacity, warp_scope, ws, dim, thread, w + batch * w_stride, v + batch * v_stride, ldv);
        if (thread == 0) info[batch] = math.status.success;
        return;
    }

    if (use_packed) {
        const result = solvePacked32(T, ws, scale, thread, max_sweeps);
        if (result != math.status.success) {
            if (thread == 0) info[batch] = result;
            return;
        }
    } else {
        var loses_value: f64 = 0;
        if (scale != 0) {
            i = thread;
            while (i < n * n) : (i += workers) {
                const old = ws.matrix.jacobi[i];
                const scaled = old / scale;
                if (old != 0 and scaled == 0) loses_value = 1;
                ws.matrix.jacobi[i] = scaled;
            }
        }
        if (scopeFold(true, warp_scope, &ws.reduce[0], loses_value, thread) != 0) {
            if (thread == 0) info[batch] = math.status.accuracy;
            return;
        }

        const last = (n + (n % 2)) - 1;
        var convergence_status = convergence(T, capacity, warp_scope, ws, dim, thread);
        var sweep: u32 = 0;
        while (convergence_status == math.status.iteration_limit and sweep < max_sweeps) : (sweep += 1) {
            for (0..last) |round| jacobiRound(T, capacity, warp_scope, ws, dim, thread, @intCast(round), last);
            convergence_status = convergence(T, capacity, warp_scope, ws, dim, thread);
        }
        if (convergence_status != math.status.success) {
            if (thread == 0) info[batch] = convergence_status;
            return;
        }

        var invalid_result: f64 = 0;
        if (thread < n) {
            const original_diagonal = ws.matrix.jacobi[index(thread, thread, n)];
            const value = if (scale == 0) original_diagonal else original_diagonal * scale;
            ws.result[thread] = value;
            invalid_result = if (math.finite(T, value)) 0 else 1;
            // Order by rounded values, keeping the initial index for ties.
            ws.order[thread] = 0;
        }
        if (scopeFold(true, warp_scope, &ws.reduce[0], invalid_result, thread) != 0) {
            if (thread == 0) info[batch] = math.status.arithmetic;
            return;
        }
    }
    if (!verifyEigen(T, capacity, warp_scope, ws, input, lda, scale, dim, thread)) {
        if (thread == 0) info[batch] = math.status.accuracy;
        return;
    }

    publishEigen(T, capacity, warp_scope, ws, dim, thread, w + batch * w_stride, v + batch * v_stride, ldv);
    if (thread == 0) info[batch] = math.status.success;
}

export fn zynum_gpu_syev_f64(a: [*]const f64, w: [*]f64, v: [*]f64, info: [*]u32, n: u32, lda: u32, ldv: u32, a_stride: u64, w_stride: u64, v_stride: u64, batches: u32, max_sweeps: u32) callconv(.nvptx_kernel) void {
    syev(f64, W, false, &eig64, a, w, v, info, n, lda, ldv, a_stride, w_stride, v_stride, batches, max_sweeps);
}

export fn zynum_gpu_syev_f32(a: [*]const f32, w: [*]f32, v: [*]f32, info: [*]u32, n: u32, lda: u32, ldv: u32, a_stride: u64, w_stride: u64, v_stride: u64, batches: u32, max_sweeps: u32) callconv(.nvptx_kernel) void {
    syev(f32, W, false, &eig32, a, w, v, info, n, lda, ldv, a_stride, w_stride, v_stride, batches, max_sweeps);
}

export fn zynum_gpu_syev_small_f64(a: [*]const f64, w: [*]f64, v: [*]f64, info: [*]u32, n: u32, lda: u32, ldv: u32, a_stride: u64, w_stride: u64, v_stride: u64, batches: u32, max_sweeps: u32) callconv(.nvptx_kernel) void {
    syev(f64, small_capacity, true, &small64[@min(tid() / W, warps - 1)], a, w, v, info, n, lda, ldv, a_stride, w_stride, v_stride, batches, max_sweeps);
}

export fn zynum_gpu_syev_small_f32(a: [*]const f32, w: [*]f32, v: [*]f32, info: [*]u32, n: u32, lda: u32, ldv: u32, a_stride: u64, w_stride: u64, v_stride: u64, batches: u32, max_sweeps: u32) callconv(.nvptx_kernel) void {
    syev(f32, small_capacity, true, &small32[@min(tid() / W, warps - 1)], a, w, v, info, n, lda, ldv, a_stride, w_stride, v_stride, batches, max_sweeps);
}
