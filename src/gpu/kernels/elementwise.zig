// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Vector kernels fuse the recurrence and projection passes so an operator
//! composition can keep its input, intermediate states and result on device.
const std = @import("std");
const nvvm = @import("nvvm.zig");
const Complex = @import("fft/common.zig").Complex;

inline fn index() u64 {
    const lane = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    return @as(u64, block) * 256 + lane;
}
fn Module(comptime T: type) type {
    const C = Complex(T);
    return struct {
        // y = alpha*x + beta*y, with exact zero-coefficient no-read rules.
        fn axpby(x: [*]const T, y: [*]T, count: u64, alpha: T, beta: T) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const i = index();
            if (i >= count) return;
            if (alpha == 0) {
                if (beta != 1) y[i] = if (beta == 0) 0 else beta * y[i];
            } else if (beta == 0) y[i] = alpha * x[i] else y[i] = @mulAdd(T, alpha, x[i], beta * y[i]);
        }
        fn diagonal(d: [*]const T, x: [*]const T, y: [*]T, count: u64) callconv(.nvptx_kernel) void {
            const i = index();
            if (i < count) y[i] = d[i] * x[i];
        }
        // next = (scale*A + shift*I)*current - older + coefficient*input.
        // 'action' may be the same allocation as 'next'. Omit the older
        // term on the first iteration so scratch need not be zero-initialized.
        fn clenshaw(action: [*]const T, current: [*]const T, older: [*]const T, input: [*]const T, next: [*]T, count: u64, scale: T, shift: T, coefficient: T, subtract: u32) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const i = index();
            if (i >= count) return;
            const old = if (subtract == 0) @as(T, 0) else older[i];
            const x = if (coefficient == 0) @as(T, 0) else coefficient * input[i];
            const v = if (shift == 0) @as(T, 0) else shift * current[i];
            const mapped = if (scale == 0) v else @mulAdd(T, scale, action[i], v);
            next[i] = (mapped - old) + x;
        }
        fn pack(input: [*]const T, output: [*]C, count: u64) callconv(.nvptx_kernel) void {
            const i = index();
            if (i < count) output[i] = .{ .re = input[i], .im = 0 };
        }
        fn unpack(input: [*]const C, output: [*]T, count: u64, factor: T) callconv(.nvptx_kernel) void {
            const i = index();
            if (i < count) output[i] = factor * input[i].re;
        }
        // Spectrum of the positive, periodic second-difference stencil.
        // The singular mode is projected out explicitly. The inverse FFT
        // normalization is applied by the final real-output pass.
        fn poisson(data: [*]C, weights: [*]const T, nx: u32, ny: u32, nz: u32) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const i = index();
            if (i >= @as(u64, nx) * ny * nz) return;
            if (i == 0) {
                data[0] = .{ .re = 0, .im = 0 };
                return;
            }
            const k: u32 = @intCast(i);
            const kx = k % nx;
            const ky = k / nx % ny;
            const kz = k / (nx * ny);
            const lambda = weights[kx] + weights[nx + ky] + weights[nx + ny + kz];
            const z = data[i];
            data[i] = .{ .re = z.re / lambda, .im = z.im / lambda };
        }
    };
}
comptime {
    for (.{ f32, f64 }) |T| {
        for (.{ "axpby", "diagonal", "clenshaw", "pack", "unpack", "poisson" }) |name| {
            @export(&@field(Module(T), name), .{ .name = "zynum_gpu_" ++ name ++ "_" ++ @typeName(T) });
        }
    }
}
