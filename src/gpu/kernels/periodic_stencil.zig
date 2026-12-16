// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One thread per output column. Keep x, y, z taps and the final correction
//! in the CPU's evaluation order, including repeated neighbors on short axes.
const std = @import("std");
const nvvm = @import("nvvm.zig");
const plan = @import("../plan/periodic_stencil.zig");

inline fn add(comptime fused: bool, factor: f64, value: f64, sum: f64) f64 {
    @setFloatMode(.strict);
    return if (fused) @mulAdd(f64, factor, value, sum) else factor * value + sum;
}

fn Stencil(comptime kernel: plan.Kernel) type {
    const fast = kernel == .fused6;
    const Index = if (fast) u32 else u64;
    const mode = kernel.arithmetic();
    return struct {
        input: [*]const f64,
        coefficients: [*]const f64,
        origin: Index,
        order: u32,

        const Self = @This();

        inline fn pair(self: Self, sum: f64, weight: f64, dim: u32, coord: u32, stride: Index, step: u32) f64 {
            const direct = step * stride;
            const wrapped = (dim - step) * stride;
            const plus = if (step < dim - coord) self.origin + direct else self.origin - wrapped;
            const minus = if (step <= coord) self.origin - direct else self.origin + wrapped;
            const fused = mode != .separate;
            const next = add(fused, weight, self.input[plus], sum);
            return add(fused, weight, self.input[minus], next);
        }

        inline fn axis(self: Self, comptime id: u32, acc: f64, dim: u32, coord: u32, stride: Index) f64 {
            const c = self.coefficients + id * (self.order + 1);
            var sum = acc;
            if (fast) {
                inline for (1..plan.fast_order + 1) |d| sum = self.pair(sum, c[d], dim, coord, stride, d);
            } else {
                // Maintain distance modulo dim without a division per tap.
                var step: u32 = 0;
                for (1..self.order + 1) |d| {
                    step = if (step + 1 == dim) 0 else step + 1;
                    sum = self.pair(sum, c[d], dim, coord, stride, step);
                }
            }
            return sum;
        }

        inline fn evaluate(self: Self, diagonal: f64, correction: f64, divisor: f64, nx: u32, ny: u32, nz: u32, width: u32, x: u32, y: u32, z: u32) f64 {
            @setFloatMode(.strict);
            const center = self.input[self.origin];
            const line = @as(Index, nx) * width;
            var sum = self.axis(0, diagonal * center, nx, x, width);
            sum = self.axis(1, sum, ny, y, line);
            sum = self.axis(2, sum, nz, z, line * ny);
            return add(mode == .fused, correction / divisor, center, sum);
        }

        fn entry(input: [*]const f64, output: [*]f64, diagonal: [*]const f64, coefficients: [*]const f64, correction: [*]const f64, nx: u32, ny: u32, nz: u32, width: u32, order: u32, divisor: f64) callconv(.nvptx_kernel) void {
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const lane = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const start = @as(Index, block) * plan.threads + lane;
            if (fast) {
                const line = nx * width;
                if (start >= line) return;
                const x = start / width;
                const y = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"();
                const z = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.z"();
                const first = y + z * ny;
                const row = first * nx + x;
                const at = first * line + start;
                const op: Self = .{ .input = input, .coefficients = coefficients, .origin = at, .order = plan.fast_order };
                output[at] = op.evaluate(diagonal[row], correction[row], divisor, nx, ny, nz, width, x, y, z);
            } else {
                const total = @as(u64, nx) * ny * nz * width;
                var at = start;
                while (at < total) : (at += plan.max_blocks * plan.threads) {
                    const row = at / width;
                    const line = row / nx;
                    const op: Self = .{ .input = input, .coefficients = coefficients, .origin = at, .order = order };
                    output[at] = op.evaluate(diagonal[row], correction[row], divisor, nx, ny, nz, width, @intCast(row % nx), @intCast(line % ny), @intCast(line / ny));
                }
            }
        }
    };
}

comptime {
    for (std.enums.values(plan.Kernel)) |k| @export(&Stencil(k).entry, .{ .name = k.name() });
}
