// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Out-of-place unnormalized small batched FFT, one transform per warp.
//! The host supplies conventional forward roots and disjoint I/O views.
//! Input and output base addresses must be aligned to one complex element.
const nvvm = @import("nvvm.zig");
const std = @import("std");
const builtin = @import("builtin");
const fft = @import("common.zig");

pub const lengths = [_]u32{ 64, 128, 256 };
pub const threads: u32 = 128;
const lanes: u32 = 32;
const group: u32 = threads / lanes;

pub fn gridFor(batch: u32) u32 {
    return batch / group + @intFromBool(batch % group != 0);
}

inline fn shuffle(comptime T: type, x: T, distance: u32) T {
    if (T == f32) return @bitCast(nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @bitCast(x), distance, 31));
    const v: u64 = @bitCast(x);
    const lo = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(v), distance, 31);
    const hi = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(v >> 32), distance, 31);
    return @bitCast((@as(u64, hi) << 32) | lo);
}

inline fn shuffleComplex(comptime T: type, x: fft.Complex(T), distance: u32) fft.Complex(T) {
    return .{ .re = shuffle(T, x.re, distance), .im = shuffle(T, x.im, distance) };
}

inline fn rotateFull(comptime T: type, comptime n: u32, roots: [*]const fft.Complex(T), exponent: u32, inverse: bool, z: fft.Complex(T)) fft.Complex(T) {
    const y = fft.rotate(T, n, roots, exponent % (n / 2), inverse, z);
    return if (exponent >= n / 2) .{ .re = -y.re, .im = -y.im } else y;
}

fn Kernel(comptime T: type, comptime n: u32) type {
    const C = fft.Complex(T);
    const V = @Vector(2, T);
    const Packed = if (T == f32) u64 else u128;
    const radix: u32 = n / lanes;
    const Regs = [radix]C;
    return struct {
        inline fn inputIndex(lane: u32, reg: u32) u32 {
            return lane + lanes * reg;
        }

        inline fn outputIndex(lane: u32, reg: u32) u32 {
            const prev_lane = (lane & ~(radix - 1)) | reg;
            return (lane & (radix - 1)) + radix * fft.bitReversed(lanes, prev_lane);
        }

        inline fn registerFactor(roots: [*]const C, inverse: bool, regs: Regs) Regs {
            var x = regs;
            inline for (0..@ctz(radix)) |stage| {
                const half = radix >> @as(u5, stage + 1);
                inline for (0..radix / 2) |i| {
                    const j = i % half;
                    const lo = i / half * (2 * half) + j;
                    const hi = lo + half;
                    const a, const b = .{ x[lo], x[hi] };
                    x[lo] = fft.add(T, a, b);
                    x[hi] = fft.rotate(T, n, roots, j * (n / (2 * half)), inverse, fft.sub(T, a, b));
                }
            }
            var sorted: Regs = undefined;
            inline for (0..radix) |r| sorted[r] = x[fft.bitReversed(radix, r)];
            return sorted;
        }

        inline fn warpFactor(x: *Regs, lane: u32, roots: [*]const C, inverse: bool) void {
            inline for (0..5) |stage| {
                const half = lanes >> @as(u5, stage + 1);
                const upper = lane & half != 0;
                const exponent = (lane & (half - 1)) * (n / (2 * half));
                var peer: Regs = undefined;
                // Every lane reaches every shuffle, including invalid transforms
                // in the final block. Branch only after collecting all operands.
                inline for (0..radix) |q| peer[q] = shuffleComplex(T, x[q], half);
                if (upper) {
                    if (exponent == 0) {
                        inline for (0..radix) |q| x[q] = fft.sub(T, peer[q], x[q]);
                    } else if (exponent == n / 4) {
                        inline for (0..radix) |q| {
                            const z = fft.sub(T, peer[q], x[q]);
                            x[q] = if (inverse) .{ .re = -z.im, .im = z.re } else .{ .re = z.im, .im = -z.re };
                        }
                    } else {
                        const w = fft.rootAt(T, n, roots, exponent, inverse);
                        inline for (0..radix) |q| x[q] = fft.mul(T, fft.sub(T, peer[q], x[q]), w);
                    }
                } else {
                    inline for (0..radix) |q| x[q] = fft.add(T, x[q], peer[q]);
                }
            }
        }

        inline fn transposeRegisters(x: *Regs, lane: u32) void {
            inline for (0..@ctz(radix)) |bit| {
                const distance = @as(u32, 1) << @as(u5, bit);
                const upper = lane & distance != 0;
                inline for (0..radix / 2) |i| {
                    const lo = i / distance * (2 * distance) + i % distance;
                    const hi = lo + distance;
                    const peer = shuffleComplex(T, if (upper) x[lo] else x[hi], distance);
                    x[lo] = if (upper) peer else x[lo];
                    x[hi] = if (upper) x[hi] else peer;
                }
            }
        }

        fn entry(input_address: u64, output_address: u64, roots_address: u64, batch: u32, inverse_flag: u32, input_stride: u64, output_stride: u64, input_distance: u64, output_distance: u64) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            @setEvalBranchQuota(100_000);
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const lane = tid % lanes;
            const transform = @as(u64, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * group + tid / lanes;
            // Uniform within a whole warp. No named shuffle includes a lane
            // that exits here. Other warps have no dependency on this warp.
            if (transform >= batch) return;

            const input: [*]const V = @ptrFromInt(input_address);
            const output: [*]align(@sizeOf(C)) Packed = @ptrFromInt(output_address);
            const roots: [*]const C = @ptrFromInt(roots_address);
            const inverse = inverse_flag != 0;
            const from = transform * input_distance;
            const to = transform * output_distance;
            var x: Regs = undefined;
            inline for (0..radix) |r| {
                const z = input[from + @as(u64, inputIndex(lane, r)) * input_stride];
                x[r] = .{ .re = z[0], .im = z[1] };
            }
            x = registerFactor(roots, inverse, x);
            inline for (1..radix) |r| x[r] = rotateFull(T, n, roots, lane * @as(u32, r), inverse, x[r]);
            warpFactor(&x, lane, roots, inverse);
            transposeRegisters(&x, lane);
            inline for (0..radix) |r|
                output[to + @as(u64, outputIndex(lane, r)) * output_stride] =
                    @bitCast(@as(V, .{ x[r].re, x[r].im }));
        }
    };
}

comptime {
    if (builtin.target.cpu.arch == .nvptx64) {
        for (.{ f32, f64 }) |T| {
            const family = if (T == f32) "c2c" else "z2z";
            for (lengths) |n|
                @export(&Kernel(T, n).entry, .{ .name = std.fmt.comptimePrint("zynum_gpu_{s}_n{d}_reg", .{ family, n }) });
        }
    }
}
