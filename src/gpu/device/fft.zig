// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Out-of-place Stockham and warp FFTs. Kernel launch and extent checks
//! belong to the synchronous/asynchronous host consumer.
const nvvm = @import("nvvm.zig");
const std = @import("std");
const fft = @import("common.zig");

const small_block: u32 = 128;

inline fn butterflyShuffle(comptime T: type, x: T, distance: u32) T {
    // Every lane of each warp is active. XOR distance is smaller than the
    // power-of-two subgroup size and can never select a neighbouring group.
    if (T == f32) return @bitCast(nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @bitCast(x), distance, 31));
    const bits: u64 = @bitCast(x);
    const low = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(bits), distance, 31);
    const high = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(bits >> 32), distance, 31);
    return @bitCast((@as(u64, high) << 32) | low);
}

fn warpFft(comptime T: type, comptime n: u32, input: [*]const fft.Complex(T), output: [*]fft.Complex(T), roots: [*]const fft.Complex(T), batch: u32, inverse: bool, input_stride: u64, output_stride: u64, input_distance: u64, output_distance: u64) void {
    const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    const transform = small_block / n * block + tid / n;
    const lane = tid & (n - 1);
    const valid = transform < batch;
    // A partial final block uses zeros for absent transforms. Those CUDA
    // threads still reach every full-warp shuffle and never access I/O.
    var x: fft.Complex(T) = if (valid) input[@as(u64, transform) * input_distance + @as(u64, fft.bitReversed(n, lane)) * input_stride] else .{ .re = 0, .im = 0 };
    inline for (0..@ctz(n)) |stage| {
        const half = @as(u32, 1) << @as(u5, @intCast(stage));
        const upper = lane & half != 0;
        const other: fft.Complex(T) = .{
            .re = butterflyShuffle(T, x.re, half),
            .im = butterflyShuffle(T, x.im, half),
        };
        const a = if (upper) other else x;
        const b = if (upper) x else other;
        const root = (lane & (half - 1)) * (n / (2 * half));
        const rotated = fft.rotate(T, n, roots, root, inverse, b);
        x = if (upper) fft.sub(T, a, rotated) else fft.add(T, a, rotated);
    }
    if (valid) output[@as(u64, transform) * output_distance + @as(u64, lane) * output_stride] = x;
}

fn Module(comptime T: type, comptime n: u32) type {
    const C = fft.Complex(T);
    const block_size: u32 = @min(n / 2, 256);
    return struct {
        // NVPTX shared addresses are physically local to one CTA. Only
        // this specialization refers to the two unaliased arrays.
        var first: [n]C addrspace(.shared) = undefined;
        var second: [n]C addrspace(.shared) = undefined;

        fn blockFft(input: [*]const C, output: [*]C, roots: [*]const C, batch: u32, inverse: bool, input_stride: u64, output_stride: u64, input_distance: u64, output_distance: u64) void {
            const transform = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            // Uniform CTA exit. No divergent branch encloses a barrier.
            if (transform >= batch) return;
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const from = @as(u64, transform) * input_distance;
            const to = @as(u64, transform) * output_distance;
            // First Stockham stage reads both input halves in global memory.
            inline for (0..n / (2 * block_size)) |chunk| {
                const k = tid + @as(u32, @intCast(chunk)) * block_size;
                const a = input[from + @as(u64, k) * input_stride];
                const b = input[from + @as(u64, k + n / 2) * input_stride];
                first[2 * k] = fft.add(T, a, b);
                first[2 * k + 1] = fft.sub(T, a, b);
            }
            nvvm.@"llvm.nvvm.barrier0"();

            inline for (1..@ctz(n)) |stage| {
                const half = @as(u32, 1) << @as(u5, @intCast(stage));
                const src = if (stage % 2 == 1) &first else &second;
                const dst = if (stage % 2 == 1) &second else &first;
                inline for (0..n / (2 * block_size)) |chunk| {
                    const k = tid + @as(u32, @intCast(chunk)) * block_size;
                    const places = fft.stockhamIndex(n, half, k);
                    const a = src[k];
                    const b = fft.rotate(T, n, roots, places.root, inverse, src[k + n / 2]);
                    const plus = fft.add(T, a, b);
                    const minus = fft.sub(T, a, b);
                    if (half == n / 2) {
                        output[to + @as(u64, places.output) * output_stride] = plus;
                        output[to + @as(u64, places.output + half) * output_stride] = minus;
                    } else {
                        dst[places.output] = plus;
                        dst[places.output + half] = minus;
                    }
                }
                if (half != n / 2) nvvm.@"llvm.nvvm.barrier0"();
            }
        }

        fn entry(input_address: u64, output_address: u64, roots_address: u64, batch: u32, inverse_flag: u32, input_stride: u64, output_stride: u64, input_distance: u64, output_distance: u64) callconv(.nvptx_kernel) void {
            const input: [*]const C = @ptrFromInt(input_address);
            const output: [*]C = @ptrFromInt(output_address);
            if (n == 1) {
                const i = small_block * nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"() + nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
                // roots_address is unused and may be zero. Since each
                // row has one coordinate, element stride is unused here.
                if (i < batch) output[@as(u64, i) * output_distance] = input[@as(u64, i) * input_distance];
            } else {
                const roots: [*]const C = @ptrFromInt(roots_address);
                const inverse = inverse_flag != 0;
                if (n <= 32) {
                    warpFft(T, n, input, output, roots, batch, inverse, input_stride, output_stride, input_distance, output_distance);
                } else {
                    blockFft(input, output, roots, batch, inverse, input_stride, output_stride, input_distance, output_distance);
                }
            }
        }
    };
}

comptime {
    for (.{ f32, f64 }) |T| {
        const family = if (T == f32) "c2c" else "z2z";
        for (fft.lengths) |n| {
            @export(&Module(T, n).entry, .{ .name = std.fmt.comptimePrint("zynum_gpu_{s}_n{d}", .{ family, n }) });
        }
    }
}
