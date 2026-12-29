// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Each thread follows one column through a disjoint stripe or interval of rows.
//! A second CTA per scalar completes a fixed sum tree. No atomic adds.
const nvvm = @import("../nvvm.zig");
const warp = @import("../warp.zig");
const policy = @import("../../plan/column_products.zig");
const threads = policy.threads;

// Four independent loads expose memory latency while each accumulation
// follows the original stripe order. Only the index after the final load
// may wrap; the caller admits the complete panel in the 32-bit extent.
inline fn orderedLongStripe(comptime triple: bool, a: [*]const f64, b: [*]const f64, c: [*]const f64, sums: [*]f64, at: u32, stride: u32, count: u32, weight: f64) void {
    @setFloatMode(.strict);
    var direct: f64 = 0;
    var cross: f64 = 0;
    var square: f64 = 0;
    var i = at;
    var remaining = count;
    while (remaining >= 4) : (remaining -= 4) {
        var xs: [4]f64 = undefined;
        var ys: [4]f64 = undefined;
        var zs: [4]f64 = undefined;
        inline for (0..4) |k| {
            const n = i + stride * @as(u32, @intCast(k));
            xs[k] = a[n];
            ys[k] = b[n];
            if (triple) zs[k] = c[n];
        }
        inline for (0..4) |k| {
            const x = ys[k];
            direct += (weight * xs[k]) * x;
            if (triple) {
                const scaled = weight * x;
                cross += scaled * zs[k];
                square += scaled * x;
            }
        }
        i +%= 4 * stride;
    }
    while (remaining != 0) : (remaining -= 1) {
        const x = b[i];
        direct += (weight * a[i]) * x;
        if (triple) {
            const scaled = weight * x;
            cross += scaled * c[i];
            square += scaled * x;
        }
        i +%= stride;
    }
    sums[at] = direct;
    if (triple) {
        sums[stride + at] = cross;
        sums[2 * stride + at] = square;
    }
}

fn partial(a: [*]const f64, b: [*]const f64, c: [*]const f64, sums: [*]f64, rows: u32, width: u32, fields: u32, parts: u32, weight: f64) callconv(.nvptx_kernel) void {
    @setFloatMode(.strict);
    const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    const at = block * threads + tid;
    const stride = parts * width;
    if (at >= stride) return;
    const end = @as(u64, rows) * width;
    var direct: f64 = 0;
    var cross: f64 = 0;
    var square: f64 = 0;
    var i: u64 = at;
    if (fields == 2) {
        const column = at % width;
        const half = width / 2;
        const opposite = if (column < half) column + half else column - half;
        var j: u64 = at - column + opposite;
        while (i < end) : ({
            i += stride;
            j += stride;
        }) {
            const scaled = weight * a[i];
            direct += scaled * b[j];
            cross += scaled * b[j ^ 1];
        }
        sums[at] = direct;
        sums[stride + at] = cross;
        return;
    }
    // Keep the generic loop for small stripes and larger panel extents.
    if (end <= 0xffffffff and rows / parts >= 32) {
        const count = (rows - 1 - at / width) / parts + 1;
        if (fields == 3) {
            orderedLongStripe(true, a, b, c, sums, at, stride, count, weight);
        } else {
            orderedLongStripe(false, a, b, c, sums, at, stride, count, weight);
        }
        return;
    }
    while (i < end) : (i += stride) {
        const x = b[i];
        direct += (weight * a[i]) * x;
        if (fields == 3) {
            const scaled = weight * x;
            cross += scaled * c[i];
            square += scaled * x;
        }
    }
    sums[at] = direct;
    if (fields == 3) {
        sums[stride + at] = cross;
        sums[2 * stride + at] = square;
    }
}

fn contiguous(a: [*]const f64, b: [*]const f64, c: [*]const f64, sums: [*]f64, rows: u32, width: u32, fields: u32, parts: u32, weight: f64) callconv(.nvptx_kernel) void {
    @setFloatMode(.strict);
    const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    const at = block * threads + tid;
    const stride = parts * width;
    if (at >= stride) return;
    const part = at / width;
    const column = at % width;
    const length = rows / parts;
    var i = @as(u64, part) * length * width + column;
    const end = i + @as(u64, length) * width;
    var direct: f64 = 0;
    var cross: f64 = 0;
    var square: f64 = 0;
    while (i < end) : (i += width) {
        const x = b[i];
        direct += (weight * a[i]) * x;
        if (fields == 3) {
            const scaled = weight * x;
            cross += scaled * c[i];
            square += scaled * x;
        }
    }
    sums[at] = direct;
    if (fields == 3) {
        sums[stride + at] = cross;
        sums[2 * stride + at] = square;
    }
}

fn hermitian(a: [*]const f64, b: [*]const f64, _: [*]const f64, sums: [*]f64, rows: u32, width: u32, _: u32, parts: u32, weight: f64) callconv(.nvptx_kernel) void {
    @setFloatMode(.strict);
    const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    const at = 2 * (block * threads + tid);
    const stride = parts * width;
    if (at >= stride) return;
    const end = @as(u64, rows) * width;
    var real: f64 = 0;
    var imag: f64 = 0;
    var i: u64 = at;
    while (i < end) : (i += stride) {
        const ar = weight * a[i];
        const ai = weight * a[i + 1];
        const br = b[i];
        const bi = b[i + 1];
        real += ar * br + ai * bi;
        imag += ar * bi - ai * br;
    }
    sums[at] = real;
    sums[at + 1] = imag;
}

var warp_sums: [threads / warp.width]f64 addrspace(.shared) = undefined;

fn finish(sums: [*]const f64, result: [*]f64, width: u32, parts: u32) callconv(.nvptx_kernel) void {
    @setFloatMode(.strict);
    const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const scalar = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    const start = (scalar / width) * (parts * width) + scalar % width;
    var sum: f64 = 0;
    var p = tid;
    while (p < parts) : (p += threads) sum += sums[start + p * width];
    inline for (.{ 16, 8, 4, 2, 1 }) |distance| sum += warp.readXor(f64, sum, distance);
    if (tid % warp.width == 0) warp_sums[tid / warp.width] = sum;
    nvvm.@"llvm.nvvm.barrier0"();
    if (tid == 0) {
        var total = warp_sums[0];
        inline for (1..threads / warp.width) |i| total += warp_sums[i];
        result[scalar] = total;
    }
}

comptime {
    @export(&partial, .{ .name = policy.partial });
    @export(&finish, .{ .name = policy.finish });
    @export(&contiguous, .{ .name = policy.contiguous });
    @export(&hermitian, .{ .name = policy.hermitian });
}
