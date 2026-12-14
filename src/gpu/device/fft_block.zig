// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Out-of-place unnormalized complex FFT, one transform per CTA.
//! Cooley–Tukey uses register-first FFTs on one axis and warp-first FFTs
//! on the other. A single shared exchange joins the two factors.
//! All three buffer bases must be aligned to the size of a complex value.
const std = @import("std");
const builtin = @import("builtin");
const fft = @import("common.zig");
const nvvm = @import("nvvm.zig");

const warp_width = 32;
pub const lengths = [_]u32{ 512, 1024 };

pub const threads: u32 = 128;
pub const narrow_threads: u32 = 64;

pub fn gridFor(batch: u32) u32 {
    return batch;
}

inline fn shuffle(comptime T: type, value: T, distance: u32) T {
    if (T == f32) {
        return @bitCast(nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @bitCast(value), distance, 31));
    }
    const bits: u64 = @bitCast(value);
    const lo = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(bits), distance, 31);
    const hi = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(bits >> 32), distance, 31);
    return @bitCast(@as(u64, lo) | (@as(u64, hi) << 32));
}

inline fn warpPeer(comptime T: type, value: fft.Complex(T), distance: u32) fft.Complex(T) {
    return .{ .re = shuffle(T, value.re, distance), .im = shuffle(T, value.im, distance) };
}

inline fn forwardTwist(comptime T: type, comptime n: u32, roots: [*]const fft.Complex(T), exponent: u32, z: fft.Complex(T)) fft.Complex(T) {
    const folded = exponent & (n / 2 - 1);
    const table: [*]const @Vector(2, T) = @ptrCast(@alignCast(roots));
    const w = table[folded];
    const product = fft.mul(T, z, .{ .re = w[0], .im = w[1] });
    const a: @Vector(2, T) = .{ product.re, product.im };
    const quarter: @Vector(2, T) = .{ z.im, -z.re };
    const identity: @Vector(2, T) = .{ z.re, z.im };
    // A compare and select avoids divergence across each warp. Keep exact
    // quarter turns and identity even when a discarded product is nonfinite.
    const is_identity: @Vector(2, bool) = @splat(folded == 0);
    const is_quarter: @Vector(2, bool) = @splat(folded == n / 4);
    const out = @select(T, is_identity, identity, @select(T, is_quarter, quarter, a));
    const rotated = fft.Complex(T){ .re = out[0], .im = out[1] };
    return if (exponent & (n / 2) != 0)
        .{ .re = -rotated.re, .im = -rotated.im }
    else
        rotated;
}

fn Transform(comptime T: type, comptime n: u32, comptime block_size: u32) type {
    const C = fft.Complex(T);
    const V = @Vector(2, T);
    const first_axis = n / 32;
    const second_axis = 32;
    const subgroup = block_size / second_axis;
    const interleave = warp_width / subgroup;
    const first_registers = first_axis / subgroup;
    const second_registers = second_axis / subgroup;
    const Packed = if (T == f32) u64 else u128;

    return struct {
        var shared_re: [n]T align(16) addrspace(.shared) = undefined;
        var shared_im: [n]T align(16) addrspace(.shared) = undefined;

        inline fn bankIndex(row: u32, col: u32) u32 {
            // Adjacent transforms occupy the low bank bits in both passes.
            // Double-precision instructions split a warp into half-warps.
            // For four-lane FFT32 first factors, move the first varying
            // frequency bit of each half-warp to the lowest free bank bit.
            const row_bank = if (comptime T == f32 and first_axis == 16)
                row ^ (if (subgroup == 2) ((row & 8) << 1) else ((row & 4) << 2))
            else if (comptime T == f64 and first_axis == 32)
                (row & 7) | ((row & 8) << 1) | ((row & 16) >> 1)
            else
                row;
            return row * second_axis + (col ^ row_bank);
        }

        inline fn put(row: u32, col: u32, x: C) void {
            const at = bankIndex(row, col);
            shared_re[at] = x.re;
            shared_im[at] = x.im;
        }

        inline fn get(row: u32, col: u32) C {
            const at = bankIndex(row, col);
            return .{ .re = shared_re[at], .im = shared_im[at] };
        }

        pub inline fn registerFFT(comptime count: u32, input: [count]C) [count]C {
            var vals = input;
            inline for (0..@ctz(count)) |stage| {
                const half = count >> @as(u5, stage + 1);
                inline for (0..count / 2) |p| {
                    const j = p % half;
                    const low = p / half * (2 * half) + j;
                    const high = low + half;
                    const a, const b = .{ vals[low], vals[high] };
                    vals[low] = fft.add(T, a, b);
                    const index = j * (n / (2 * half));
                    const diff = fft.sub(T, a, b);
                    vals[high] = if (index == 0)
                        diff
                    else if (index == n / 4)
                        .{ .re = diff.im, .im = -diff.re }
                    else special: {
                        // These are rotations of small, fixed-size butterflies.
                        // Direction is always forward inside the CTA.
                        const phase: f64 = -std.math.tau * @as(f64, index) / @as(f64, n);
                        const w: C = .{ .re = @floatCast(@cos(phase)), .im = @floatCast(@sin(phase)) };
                        break :special fft.mul(T, diff, w);
                    };
                }
            }
            var sorted: [count]C = undefined;
            inline for (0..count) |r| sorted[r] = vals[fft.bitReversed(count, r)];
            return sorted;
        }

        inline fn subgroupFFT(comptime count: u32, vals: *[count]C, lane: u32) void {
            inline for (0..@ctz(subgroup)) |stage| {
                const half = subgroup >> @as(u5, stage + 1);
                var peers: [count]C = undefined;
                // Collect operands before any divergent branch.
                inline for (0..count) |j| peers[j] = warpPeer(T, vals[j], half * interleave);
                inline for (0..count) |j| vals[j] = subgroupStep(half, lane, vals[j], peers[j]);
            }
        }

        inline fn subgroupStep(comptime half: u32, lane: u32, z: C, peer: C) C {
            if (lane & half == 0) return fft.add(T, z, peer);
            const diff = fft.sub(T, peer, z);
            return if (half == 2 and lane & 1 != 0)
                .{ .re = diff.im, .im = -diff.re }
            else
                diff;
        }

        fn entry(input_address: u64, output_address: u64, roots_address: u64, batch: u32, inverse_flag: u32, input_stride: u64, output_stride: u64, input_distance: u64, output_distance: u64) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            @setEvalBranchQuota(100_000);
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            if (block >= batch) return;
            const input: [*]const V = @ptrFromInt(input_address);
            const output: [*]align(@sizeOf(C)) Packed = @ptrFromInt(output_address);
            const roots: [*]const C = @ptrFromInt(roots_address);
            const inverse = inverse_flag != 0;
            const from = @as(u64, block) * input_distance;
            const to = @as(u64, block) * output_distance;
            if (input_stride == 1 and output_stride == 1)
                run(input + from, output + to, roots, inverse, 1, 1)
            else
                run(input + from, output + to, roots, inverse, input_stride, output_stride);
        }

        inline fn run(input: [*]const V, output: [*]align(@sizeOf(C)) Packed, roots: [*]const C, inverse_request: bool, input_stride: u64, output_stride: u64) void {
            @setFloatMode(.strict);
            // The inverse is conjugate(forward(conjugate(input))).
            const negate = inverse_request;
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const warp = tid / warp_width;
            const physical_lane = tid % warp_width;
            const lane = physical_lane / interleave;
            const item = warp * interleave + physical_lane % interleave;

            var values: [first_registers]C = undefined;
            inline for (0..first_registers) |j| {
                const src = item + second_axis * (lane + subgroup * j);
                const x = input[@as(u64, src) * input_stride];
                values[j] = .{ .re = x[0], .im = if (negate) -x[1] else x[1] };
            }
            values = registerFFT(first_registers, values);
            inline for (1..first_registers) |j| {
                values[j] = forwardTwist(T, n, roots, lane * @as(u32, j) * (n / first_axis), values[j]);
            }
            subgroupFFT(first_registers, &values, lane);
            const frequency = fft.bitReversed(subgroup, lane);
            inline for (0..first_registers) |j| {
                const row: u32 = frequency * first_registers + @as(u32, j);
                put(@as(u32, row), item, forwardTwist(T, n, roots, row * item, values[j]));
            }
            nvvm.@"llvm.nvvm.barrier0"();

            // Unused warps may leave only after the CTA-wide synchronization.
            if (item >= first_axis) return;
            var row_values: [second_registers]C = undefined;
            inline for (0..second_registers) |j| row_values[j] = get(item, @as(u32, j) + second_registers * lane);
            subgroupFFT(second_registers, &row_values, lane);
            inline for (1..second_registers) |j| {
                row_values[j] = forwardTwist(T, n, roots, frequency * @as(u32, j) * first_axis, row_values[j]);
            }
            row_values = registerFFT(second_registers, row_values);
            inline for (0..second_registers) |j| {
                const dest = item + first_axis * (frequency + subgroup * j);
                const x = row_values[j];
                output[@as(u64, dest) * output_stride] = @bitCast(@as(V, .{ x.re, if (negate) -x.im else x.im }));
            }
        }
    };
}

comptime {
    if (builtin.target.cpu.arch == .nvptx64) {
        @setEvalBranchQuota(100_000);
        for (.{ f32, f64 }) |T| {
            const family = if (T == f32) "c2c" else "z2z";
            for (lengths) |n| {
                @export(&Transform(T, n, threads).entry, .{
                    .name = std.fmt.comptimePrint("zynum_gpu_{s}_n{d}_block", .{ family, n }),
                });
            }
        }
        @export(&Transform(f32, 512, narrow_threads).entry, .{ .name = "zynum_gpu_c2c_n512_block_narrow" });
    }
}

fn emulateSubgroup(comptime T: type, comptime n: u32, comptime block_size: u32, comptime count: u32, comptime subgroup: u32, vals: *[subgroup][count]fft.Complex(T)) void {
    inline for (0..@ctz(subgroup)) |stage| {
        const half = subgroup >> @as(u5, stage + 1);
        const before = vals.*;
        for (0..subgroup) |l| for (0..count) |j| {
            vals[l][j] = Transform(T, n, block_size).subgroupStep(half, @intCast(l), before[l][j], before[l ^ half][j]);
        };
    }
}

fn emulate(comptime T: type, comptime n: u32, comptime block_size: u32, roots: [*]const fft.Complex(T), source: []const fft.Complex(T), result: []fft.Complex(T), inverse: bool) !void {
    const F = Transform(T, n, block_size);
    const C = fft.Complex(T);
    const W = 32;
    const L = block_size / W;
    const H = n / W;
    const R = H / L;
    const Q = W / L;
    var shared: [n]C = undefined;
    var published: [n]bool = @splat(false);
    var consumed: [n]bool = @splat(false);
    var seen: [n]bool = @splat(false);
    for (0..W) |p| {
        var vals: [L][R]C = undefined;
        for (0..L) |lane| {
            for (0..R) |j| {
                const v = source[p + W * (lane + L * j)];
                vals[lane][j] = .{ .re = v.re, .im = if (inverse) -v.im else v.im };
            }
            vals[lane] = F.registerFFT(R, vals[lane]);
            for (1..R) |j| vals[lane][j] = forwardTwist(T, n, roots, @intCast(lane * j * W), vals[lane][j]);
        }
        emulateSubgroup(T, n, block_size, R, L, &vals);
        for (0..L) |lane| for (0..R) |j| {
            const row = fft.bitReversed(L, @intCast(lane)) * R + @as(u32, @intCast(j));
            const at = F.bankIndex(row, @intCast(p));
            try std.testing.expect(!published[at]);
            published[at] = true;
            shared[at] = forwardTwist(T, n, roots, row * @as(u32, @intCast(p)), vals[lane][j]);
        };
    }
    for (0..H) |row| {
        var vals: [L][Q]C = undefined;
        for (0..L) |lane| for (0..Q) |j| {
            const at = F.bankIndex(@intCast(row), @intCast(j + Q * lane));
            try std.testing.expect(published[at] and !consumed[at]);
            consumed[at] = true;
            vals[lane][j] = shared[at];
        };
        emulateSubgroup(T, n, block_size, Q, L, &vals);
        for (0..L) |lane| {
            const frequency = fft.bitReversed(L, @intCast(lane));
            for (1..Q) |j| vals[lane][j] = forwardTwist(T, n, roots, @intCast(frequency * j * H), vals[lane][j]);
            vals[lane] = F.registerFFT(Q, vals[lane]);
            for (0..Q) |j| {
                const at = row + H * (frequency + L * j);
                try std.testing.expect(!seen[at]);
                seen[at] = true;
                const v = vals[lane][j];
                result[at] = .{ .re = v.re, .im = if (inverse) -v.im else v.im };
            }
        }
    }
    for (seen, consumed) |out, mid| try std.testing.expect(out and mid);
}

test "balanced phase indices are bijective and both directions match direct DFT" {
    @setEvalBranchQuota(100_000);
    inline for (.{ f32, f64 }) |T| {
        const C = fft.Complex(T);
        inline for (lengths) |n| {
            const tol: f64 = if (T == f32) 4e-7 else 3e-14;
            var roots: [n / 2]C align(16) = undefined;
            var source: [n]C = undefined;
            var oracle: [n]fft.Complex(f64) = undefined;
            var actual: [n]C = undefined;
            try fft.initializeForwardRoots(T, n, &roots);
            var generator = std.Random.DefaultPrng.init(42);
            var l1: f64 = 0;
            for (&source, 0..) |*x, i| {
                const scale: T = if (i & 1 == 0) 1 else 0x1p-7;
                x.* = .{ .re = scale * (generator.random().float(T) - 0.5), .im = scale * (generator.random().float(T) - 0.5) };
                l1 += @abs(x.re) + @abs(x.im);
            }
            for ([_]bool{ false, true }) |inverse| {
                for (&oracle, 0..) |*answer, k| {
                    answer.* = .{ .re = 0, .im = 0 };
                    for (source, 0..) |z, j| {
                        const theta = (if (inverse) @as(f64, std.math.tau) else -@as(f64, std.math.tau)) *
                            (@as(f64, @floatFromInt(k * j % n)) / @as(f64, n));
                        answer.re += @as(f64, z.re) * @cos(theta) - @as(f64, z.im) * @sin(theta);
                        answer.im += @as(f64, z.re) * @sin(theta) + @as(f64, z.im) * @cos(theta);
                    }
                }
                inline for (.{ threads, narrow_threads }) |block_size| {
                    if (block_size == threads or (T == f32 and n == 512))
                        try emulate(T, n, block_size, &roots, &source, &actual, inverse);
                    for (actual, oracle) |z, want| {
                        try std.testing.expect(@abs(@as(f64, z.re) - want.re) <= l1 * tol);
                        try std.testing.expect(@abs(@as(f64, z.im) - want.im) <= l1 * tol);
                    }
                }
            }
        }
    }
}
test "512-point f32 shared exchanges visit disjoint banks for each warp" {
    inline for (.{ threads, narrow_threads }) |block_size| {
        const n = 512;
        const F = Transform(f32, n, block_size);
        const subgroup = block_size / 32;
        const interleave = 32 / subgroup;
        for (0..block_size / 32) |warp| {
            for (0..16 / subgroup) |reg| {
                var banks: [32]bool = @splat(false);
                for (0..32) |physical_lane| {
                    const lane: u32 = @intCast(physical_lane / interleave);
                    const item: u32 = @intCast(warp * interleave + physical_lane % interleave);
                    const row: u32 = @intCast(fft.bitReversed(subgroup, lane) * (16 / subgroup) + reg);
                    const bank = F.bankIndex(row, item) % 32;
                    try std.testing.expect(!banks[bank]);
                    banks[bank] = true;
                }
            }
            if (warp * interleave >= 16) continue;
            for (0..32 / subgroup) |reg| {
                var banks: [32]bool = @splat(false);
                for (0..32) |physical_lane| {
                    const lane: u32 = @intCast(physical_lane / interleave);
                    const item: u32 = @intCast(warp * interleave + physical_lane % interleave);
                    const col: u32 = @intCast(reg + lane * (32 / subgroup));
                    const bank = F.bankIndex(item, col) % 32;
                    try std.testing.expect(!banks[bank]);
                    banks[bank] = true;
                }
            }
        }
    }
}

test "forward twists preserve exact axis rotations" {
    inline for (.{ f32, f64 }) |T| {
        const C = fft.Complex(T);
        var roots: [256]C align(16) = undefined;
        try fft.initializeForwardRoots(T, 512, &roots);
        const spec: C = .{ .re = -0.0, .im = std.math.inf(T) };
        const axis0 = forwardTwist(T, 512, &roots, 0, spec);
        try std.testing.expectEqual(std.math.inf(T), axis0.im);
        try std.testing.expectEqual(@as(T, -1.0), std.math.copysign(@as(T, 1.0), axis0.re));
        const axis90 = forwardTwist(T, 512, &roots, 128, spec);
        try std.testing.expectEqual(std.math.inf(T), axis90.re);
        try std.testing.expectEqual(@as(T, 1.0), std.math.copysign(@as(T, 1.0), axis90.im));
        const axis180 = forwardTwist(T, 512, &roots, 256, spec);
        try std.testing.expectEqual(-std.math.inf(T), axis180.im);
        try std.testing.expectEqual(@as(T, 1.0), std.math.copysign(@as(T, 1.0), axis180.re));
    }
}
