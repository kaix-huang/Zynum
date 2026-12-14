// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Mixed radix Stockham candidate. The suffix _r4 uses N/4 threads per CTA.
//! Each radix-four stage performs two radix-two stages before its CTA barrier.
const nvvm = @import("nvvm.zig");
const std = @import("std");
const fft = @import("common.zig");
const radix4 = @import("radix4_common.zig");

pub const lengths = [_]u32{ 64, 128, 256, 512, 1024 };

fn Module(comptime T: type, comptime n: u32) type {
    const C = fft.Complex(T);
    const log2 = @ctz(n);
    const first_radix_two = log2 % 2 == 1;
    const total_stages = log2 / 2 + @as(u6, @intFromBool(first_radix_two));
    return struct {
        var first: [n]C addrspace(.shared) = undefined;
        var second: [n]C addrspace(.shared) = undefined;

        fn entry(input_address: u64, output_address: u64, roots_address: u64, batch: u32, inverse_flag: u32, input_stride: u64, output_stride: u64, input_distance: u64, output_distance: u64) callconv(.nvptx_kernel) void {
            const transform = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            if (transform >= batch) return;
            const k = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const inverse = inverse_flag != 0;
            const input: [*]const C = @ptrFromInt(input_address);
            const output: [*]C = @ptrFromInt(output_address);
            const roots: [*]const C = @ptrFromInt(roots_address);
            const from = @as(u64, transform) * input_distance;
            const to = @as(u64, transform) * output_distance;

            if (first_radix_two) {
                inline for (0..2) |i| {
                    const j = k + i * (n / 4);
                    const a = input[from + @as(u64, j) * input_stride];
                    const b = input[from + @as(u64, j + n / 2) * input_stride];
                    first[2 * j] = fft.add(T, a, b);
                    first[2 * j + 1] = fft.sub(T, a, b);
                }
            } else {
                const a = input[from + @as(u64, k) * input_stride];
                const b = input[from + @as(u64, k + n / 4) * input_stride];
                const c = input[from + @as(u64, k + n / 2) * input_stride];
                const d = input[from + @as(u64, k + 3 * (n / 4)) * input_stride];
                const values = radix4.butterfly(T, a, b, c, d, inverse);
                inline for (0..4) |j| first[4 * k + j] = values[j];
            }

            nvvm.@"llvm.nvvm.barrier0"();
            inline for (1..total_stages) |stage| {
                const span = @as(u32, 1) << @as(u5, @intCast(2 * stage - @as(usize, @intFromBool(first_radix_two))));
                const src = if (stage % 2 == 1) &first else &second;
                const dst = if (stage % 2 == 1) &second else &first;
                const place = radix4.indices(n, span, k);
                const a = src[k];
                const b = radix4.rotate(T, n, roots, place.root, inverse, src[k + n / 4]);
                const c = radix4.rotate(T, n, roots, 2 * place.root, inverse, src[k + n / 2]);
                const d = radix4.rotate(T, n, roots, 3 * place.root, inverse, src[k + 3 * (n / 4)]);
                const values = radix4.butterfly(T, a, b, c, d, inverse);
                inline for (0..4) |j| {
                    const i = place.output + j * span;
                    if (span == n / 4) {
                        output[to + @as(u64, i) * output_stride] = values[j];
                    } else {
                        dst[i] = values[j];
                    }
                }
                if (span != n / 4) nvvm.@"llvm.nvvm.barrier0"();
            }
        }
    };
}

comptime {
    for (.{ f32, f64 }) |T| {
        const family = if (T == f32) "c2c" else "z2z";
        for (lengths) |n| {
            @export(&Module(T, n).entry, .{ .name = std.fmt.comptimePrint("zynum_gpu_{s}_n{d}_r4", .{ family, n }) });
        }
    }
}
