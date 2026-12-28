// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Evaluate x, y, z taps and the final diagonal correction for each output
//! in the CPU's evaluation order, including repeated neighbors on short axes.
const std = @import("std");
const nvvm = @import("nvvm.zig");
const plan = @import("../plan/periodic_stencil.zig");

inline fn add(comptime fused: bool, factor: f64, value: f64, sum: f64) f64 {
    @setFloatMode(.strict);
    return if (fused) @mulAdd(f64, factor, value, sum) else factor * value + sum;
}

const strip_height = 16;

/// Keep nearby z planes in flight while their y bands still fit in cache.
/// For small planes the original x-fast launch already has ample locality.
/// The line plan proves that ny*nz and nx*ny*width fit u32.
inline fn useStrips(line: u32, ny: u32, width: u32) bool {
    const min_plane_values = 320 * 1024;
    return width >= 8 and width <= 32 and ny >= 2 * strip_height and line * ny >= min_plane_values;
}

inline fn lineCoordinates(line: u32, ny: u32, nz: u32, width: u32) [2]u32 {
    const by = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"();
    const bz = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.z"();
    if (!useStrips(line, ny, width)) return .{ by, bz };

    // Traverse full strips as [strip][z][local_y]. Map the last, shorter
    // strip as [y][z] so there are no padded or repeated output rows.
    const linear = by + bz * ny;
    const plane = linear / strip_height;
    const strip = plane / nz * strip_height;
    if (strip + strip_height <= ny)
        return .{ strip + linear % strip_height, plane % nz };
    return .{ linear / nz, linear % nz };
}

fn Stencil(comptime kernel: plan.Kernel) type {
    const fast = kernel.byLine();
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

        // For z and z+1, a tap loaded at distance d for one point
        // contributes at d+1 for its neighbor. Only two new input
        // values are needed per step. Both sums retain their tap order.
        inline fn evaluatePair(self: Self, diagonal: [*]const f64, correction: [*]const f64, divisor: f64, nx: u32, ny: u32, nz: u32, width: u32, x: u32, y: u32, z: u32, row: u32) [2]f64 {
            @setFloatMode(.strict);
            const line = nx * width;
            const stride = line * ny;
            const row_stride = nx * ny;
            const other: Self = .{ .input = self.input, .coefficients = self.coefficients, .origin = self.origin + stride, .order = self.order };
            const ca = self.input[self.origin];
            const cb = self.input[other.origin];
            var a = self.axis(0, diagonal[row] * ca, nx, x, width);
            var b = other.axis(0, diagonal[row + row_stride] * cb, nx, x, width);
            a = self.axis(1, a, ny, y, line);
            b = other.axis(1, b, ny, y, line);

            const c = self.coefficients + 2 * (plan.fast_order + 1);
            var upper = cb;
            var lower = ca;
            inline for (1..plan.fast_order + 1) |step| {
                const direct = step * stride;
                const wrapped = (nz - step) * stride;
                const lo = if (step <= z) self.origin - direct else self.origin + wrapped;
                const hi = if (step < nz - (z + 1)) other.origin + direct else other.origin - wrapped;
                const lo_value = self.input[lo];
                const hi_value = self.input[hi];
                const weight = c[step];
                a = add(mode != .separate, weight, upper, a);
                a = add(mode != .separate, weight, lo_value, a);
                b = add(mode != .separate, weight, hi_value, b);
                b = add(mode != .separate, weight, lower, b);
                upper = hi_value;
                lower = lo_value;
            }
            return .{
                add(mode == .fused, correction[row] / divisor, ca, a),
                add(mode == .fused, correction[row + row_stride] / divisor, cb, b),
            };
        }

        fn entry(input: [*]const f64, output: [*]f64, diagonal: [*]const f64, coefficients: [*]const f64, correction: [*]const f64, nx: u32, ny: u32, nz: u32, width: u32, order: u32, divisor: f64) callconv(.nvptx_kernel) void {
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const lane = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const start = @as(Index, block) * plan.threads + lane;
            if (fast) {
                const line = nx * width;
                if (start >= line) return;
                const x = start / width;
                const y, const z = lineCoordinates(line, ny, nz, width);
                const first = y + z * ny;
                const row = first * nx + x;
                const at = first * line + start;
                const op: Self = .{ .input = input, .coefficients = coefficients, .origin = at, .order = plan.fast_order };
                // Match the locality policy for large panels. Skip the odd
                // z CTAs only after mapping the existing launch coordinates.
                if (useStrips(line, ny, width)) {
                    if (z % 2 != 0) return;
                    if (z + 1 < nz) {
                        const a, const b = op.evaluatePair(diagonal, correction, divisor, nx, ny, nz, width, x, y, z, row);
                        output[at] = a;
                        output[at + line * ny] = b;
                        return;
                    }
                }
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
