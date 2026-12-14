// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Register-resident Cholesky for orders 1–8 on NVIDIA SM80.
const nvvm = @import("nvvm.zig");
const math = @import("arithmetic.zig");
const subgroup_size = 8;
const threads = 128;
const matrices_per_block = threads / subgroup_size;

const Subgroup = struct {
    first: u32,
    mask: u32,

    fn init(thread: u32) Subgroup {
        const first = (thread % 32) & ~@as(u32, subgroup_size - 1);
        return .{ .first = first, .mask = @as(u32, 0xff) << @intCast(first) };
    }

    inline fn read(self: Subgroup, comptime T: type, value: T, comptime lane: usize) T {
        const source = self.first + @as(u32, @intCast(lane));
        if (T == f32) return @bitCast(nvvm.@"llvm.nvvm.shfl.sync.idx.i32"(self.mask, @bitCast(value), source, 31));
        const bits: u64 = @bitCast(value);
        const lo = nvvm.@"llvm.nvvm.shfl.sync.idx.i32"(self.mask, @truncate(bits), source, 31);
        const hi = nvvm.@"llvm.nvvm.shfl.sync.idx.i32"(self.mask, @truncate(bits >> 32), source, 31);
        return @bitCast((@as(u64, hi) << 32) | lo);
    }

    inline fn ballot(self: Subgroup, predicate: bool) u32 {
        const absolute = nvvm.@"llvm.nvvm.vote.ballot.sync"(self.mask, predicate) & self.mask;
        return absolute >> @as(u5, @intCast(self.first));
    }

    inline fn any(self: Subgroup, predicate: bool) bool {
        return self.ballot(predicate) != 0;
    }
};

fn launchValid() bool {
    return nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.x"() == threads and
        nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.y"() == 1 and
        nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.z"() == 1;
}

inline fn potrf(comptime T: type, a: [*]const T, l: [*]T, info: [*]u32, n: u32, lda: u32, ldl: u32, a_stride: u64, l_stride: u64, batches: u32) void {
    @setFloatMode(.strict);
    if (nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"() != 0 or nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.z"() != 0) return;
    const block = @as(u64, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * matrices_per_block;
    const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    if (!launchValid() or n == 0 or n > subgroup_size or !math.validExtent(T, n, lda, a_stride, batches) or
        !math.validExtent(T, n, ldl, l_stride, batches))
    {
        if (thread == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.y"() == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.z"() == 0) {
            var batch = block;
            while (batch < @min(block + matrices_per_block, batches)) : (batch += 1) info[batch] = math.status.shape;
        }
        return;
    }
    const batch = block + thread / subgroup_size;
    if (batch >= batches) return;
    const lane = thread % subgroup_size;
    const subgroup = Subgroup.init(thread);
    const input = a + batch * a_stride;
    const output = l + batch * l_stride;

    var row: [subgroup_size]T = @splat(0);
    var finite_input = true;
    var diagonal_input = true;
    var diagonal_value: T = 1;
    inline for (0..subgroup_size) |column| {
        if (lane >= column and lane < n) {
            row[column] = input[@as(u64, lda) * column + lane];
            finite_input = finite_input and math.finite(T, row[column]);
            if (lane == column) {
                diagonal_value = row[column];
            } else {
                diagonal_input = diagonal_input and math.sameBits(T, row[column], 0);
            }
        }
    }
    if (subgroup.any(!finite_input)) {
        if (lane == 0) info[batch] = math.status.nonfinite;
        return;
    }

    if (!subgroup.any(!diagonal_input)) {
        const failed = subgroup.ballot(diagonal_value <= 0);
        if (failed != 0) {
            if (lane == 0) info[batch] = @as(u32, @ctz(failed)) + 1;
            return;
        }
        inline for (0..subgroup_size) |column| {
            if (lane >= column and lane < n) {
                output[@as(u64, ldl) * column + lane] = if (lane == column) @sqrt(diagonal_value) else 0;
            }
        }
        nvvm.@"llvm.nvvm.bar.warp.sync"(subgroup.mask);
        if (lane == 0) info[batch] = math.status.success;
        return;
    }

    inline for (0..subgroup_size) |pivot| {
        if (pivot < n) {
            const diagonal = subgroup.read(T, row[pivot], pivot);
            if (!math.finite(T, diagonal) or diagonal <= 0) {
                if (lane == 0) {
                    info[batch] = if (math.finite(T, diagonal)) pivot + 1 else math.status.arithmetic;
                }
                return;
            }
            const root = if (lane == pivot) @sqrt(diagonal) else 0;
            const reciprocal = subgroup.read(T, if (lane == pivot) 1 / root else 0, pivot);
            if (lane == pivot) {
                row[pivot] = root;
            } else if (lane > pivot and lane < n) {
                row[pivot] *= reciprocal;
            }
            if (subgroup.any(lane > pivot and lane < n and !math.finite(T, row[pivot]))) {
                if (lane == 0) info[batch] = math.status.arithmetic;
                return;
            }

            // Apply each finalized rank-one term to the remaining row
            // entries. Each later pivot receives the same ordered FMA
            // operations as the left-looking implementation.
            inline for (pivot + 1..subgroup_size) |column| {
                if (column < n) {
                    const pivot_term = subgroup.read(T, row[pivot], column);
                    if (lane >= column and lane < n) row[column] = @mulAdd(T, -row[pivot], pivot_term, row[column]);
                }
            }
        }
    }

    inline for (0..subgroup_size) |column| {
        if (lane >= column and lane < n) output[@as(u64, ldl) * column + lane] = row[column];
    }
    nvvm.@"llvm.nvvm.bar.warp.sync"(subgroup.mask);
    if (lane == 0) info[batch] = math.status.success;
}

export fn zynum_gpu_potrf_small_f64(a: [*]const f64, l: [*]f64, info: [*]u32, n: u32, lda: u32, ldl: u32, a_stride: u64, l_stride: u64, batches: u32) callconv(.nvptx_kernel) void {
    potrf(f64, a, l, info, n, lda, ldl, a_stride, l_stride, batches);
}

export fn zynum_gpu_potrf_small_f32(a: [*]const f32, l: [*]f32, info: [*]u32, n: u32, lda: u32, ldl: u32, a_stride: u64, l_stride: u64, batches: u32) callconv(.nvptx_kernel) void {
    potrf(f32, a, l, info, n, lda, ldl, a_stride, l_stride, batches);
}
