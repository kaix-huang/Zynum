// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Allocation-free implicit shifted QL for real symmetric tridiagonal matrices.
//! Frontends own argument/storage/alias checks and operation admission. Dimensions
//! and optional eigenvectors use the common native-width dense descriptor.
const std = @import("std");
const dense = @import("../../numerics/dense.zig");

pub const Contract = enum { checked_finite, stev_ieee_v1 };

pub const Status = enum { converged, iteration_limit, nonfinite_input, range_limit };
/// Native, zero-based half-open interval of the active unresolved block.
/// This is numerical outcome data; signed vendor INFO encoding belongs outside
/// the numerical core.
pub const UnconvergedBlock = struct { first: usize, limit: usize };
pub const Result = struct {
    status: Status,
    iterations: usize = 0,
    unconverged: usize = 0,
    failed_block: ?UnconvergedBlock = null,
};
pub const Options = struct { max_iterations: ?usize = null };

fn remaining(comptime T: type, e: []const T) usize {
    var count: usize = 0;
    for (e) |x| if (x != 0) {
        count += 1;
    };
    return count;
}

fn arithmeticType(comptime T: type) type {
    return if (T == f128) f128 else f64;
}

fn rotateColumns(comptime T: type, z: dense.Matrix(T), i: usize, c: anytype, s: @TypeOf(c)) void {
    const W = @TypeOf(c);
    for (0..z.row_count) |k| {
        const first = k + i * z.leading_dimension;
        const second = first + z.leading_dimension;
        const x: W = z.values[first];
        const y: W = z.values[second];
        z.values[first] = @floatCast(c * x - s * y);
        z.values[second] = @floatCast(s * x + c * y);
    }
}

const Rotation = struct { c: f64, s: f64 };
const rotation_capacity = 8;
const rotation_lanes = @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 2));
const RotationVec = @Vector(rotation_lanes, f64);

// Reuse each rotation's two broadcasts across a contiguous row strip.
// The shared column prefix still travels in registers in descending column
// order. Four independent vectors hide multiply/add latency on x86 FMA
// tiers. These updates use the original, unfused operation order.
const rotation_groups = if (@import("builtin").target.cpu.arch == .x86_64 and rotation_lanes >= 4) 4 else @max(2, 16 / rotation_lanes);
const rotation_strip = rotation_groups * rotation_lanes;
const default_rotation_controls = @import("../../numerics/floating_point.zig").defaultControls;

fn replayRotationStripWidth(comptime lanes: usize, comptime groups: usize, comptime alignment: usize, z: dense.Matrix(f64), highest: usize, rotations: []const Rotation, row: usize) void {
    @setFloatMode(.strict);
    const V = @Vector(lanes, f64);
    const ld = z.leading_dimension;
    var next: [groups]V = undefined;
    const highest_base = (highest + 1) * ld + row;
    inline for (0..groups) |g| {
        next[g] = @as(*align(alignment) const [lanes]f64, @alignCast(z.values[highest_base + g * lanes ..][0..lanes])).*;
    }
    var base = highest_base;
    for (rotations) |rotation| {
        base -= ld;
        const c: V = @splat(rotation.c);
        const s: V = @splat(rotation.s);
        inline for (0..groups) |g| {
            const first: V = @as(*align(alignment) [lanes]f64, @alignCast(z.values[base + g * lanes ..][0..lanes])).*;
            const second = s * first + c * next[g];
            next[g] = c * first - s * next[g];
            @as(*align(alignment) V, @ptrCast(@alignCast(z.values[base + ld + g * lanes ..][0..lanes]))).* = second;
        }
    }
    inline for (0..groups) |g| {
        @as(*align(alignment) V, @ptrCast(@alignCast(z.values[base + g * lanes ..][0..lanes]))).* = next[g];
    }
}

inline fn replayRotationStrip(z: dense.Matrix(f64), highest: usize, rotations: []const Rotation, row: usize) void {
    replayRotationStripWidth(rotation_lanes, rotation_groups, @alignOf(f64), z, highest, rotations, row);
}

// Honor the selected private ISA tier. The generic width suggestion can
// prefer 256-bit vectors even when the target admits AVX-512F.
const builtin = @import("builtin");
const buffered_lanes = if (builtin.target.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.target.cpu.features, .avx512f)) 8 else rotation_lanes;
const buffered_strip = rotation_groups * buffered_lanes;
// A full tile row strip and each vector within it are aligned when the
// private AVX-512 path starts its tile at an aligned scratch address.
const buffered_alignment = if (builtin.target.cpu.arch == .x86_64 and buffered_lanes == 8) 64 else @alignOf(f64);

fn replayRotations(z: dense.Matrix(f64), highest: usize, rotations: []const Rotation) void {
    @setFloatMode(.strict);
    const ld = z.leading_dimension;
    var row: usize = 0;
    if (comptime @import("builtin").target.cpu.arch == .aarch64 or
        (@import("builtin").target.cpu.arch == .x86_64 and rotation_lanes >= 4))
    {
        if (rotations.len >= 4 and z.row_count >= 2 * rotation_strip and default_rotation_controls()) {
            while (z.row_count - row >= rotation_strip) : (row += rotation_strip)
                replayRotationStrip(z, highest, rotations, row);
        }
    }
    while (row + rotation_lanes <= z.row_count) : (row += rotation_lanes) {
        var next: RotationVec = z.values[(highest + 1) * ld + row ..][0..rotation_lanes].*;
        for (rotations, 0..) |rotation, index| {
            const column = highest - index;
            const first: RotationVec = z.values[column * ld + row ..][0..rotation_lanes].*;
            const c: RotationVec = @splat(rotation.c);
            const s: RotationVec = @splat(rotation.s);
            const second = s * first + c * next;
            next = c * first - s * next;
            z.values[(column + 1) * ld + row ..][0..rotation_lanes].* = second;
        }
        z.values[(highest + 1 - rotations.len) * ld + row ..][0..rotation_lanes].* = next;
    }
    for (row..z.row_count) |i| {
        var next = z.values[(highest + 1) * ld + i];
        for (rotations, 0..) |rotation, index| {
            const column = highest - index;
            const first = z.values[column * ld + i];
            const second = rotation.s * first + rotation.c * next;
            next = rotation.c * first - rotation.s * next;
            z.values[(column + 1) * ld + i] = second;
        }
        z.values[(highest + 1 - rotations.len) * ld + i] = next;
    }
}

/// Private choices for the original-Core real QL owner. The buffered paths
/// need caller-owned workspace and default floating-point controls.
pub const ReplayPolicy = enum { original, long_sweep, tiled_sweeps };

// Private owner hook. The owner retains a checked synchronous batch and
// submits each callback exactly once with indices [0, task_count). The
// callback and its stack descriptor remain live until submission returns.
// No task waits on another task. A false return stops all future work and
// the owner reports the original resource/control error without publication.
pub const ReplayTask = *const fn (*const anyopaque, usize) void;
pub const ReplayExecutor = struct {
    context: *anyopaque,
    task_count: usize,
    submit_fn: *const fn (*anyopaque, ReplayTask, *const anyopaque) bool,
    failed: bool = false,

    pub fn submit(self: *ReplayExecutor, callback: ReplayTask, data: *const anyopaque) bool {
        if (self.failed) return false;
        self.failed = !self.submit_fn(self.context, callback, data);
        return !self.failed;
    }
};

// Small independent blocks remain on the caller. An individual buffered
// sweep also needs enough work per admitted callback to justify dispatch.
pub const parallel_replay_min_order = 256;

pub fn replayPart(groups: usize, count: usize, index: usize) struct { first: usize, limit: usize } {
    const quotient = groups / count;
    const remainder = groups % count;
    const first = index * quotient + @min(index, remainder);
    return .{ .first = first, .limit = first + quotient + @intFromBool(index < remainder) };
}

const ReplayChain = struct {
    highest: usize,
    first: usize,
    count: usize,
};

// The QL scalar recurrence does not read eigenvectors. Store complete
// descending chains (including successful prefixes of interrupted sweeps).
// A row is independent of every other row, but its chain order cannot change.
const BufferedReplay = struct {
    const chain_capacity = 16;
    const direct_chunk = 32;
    policy: ReplayPolicy,
    records: []Rotation,
    tile: []f64,
    tile_words: usize = 0,
    tile_count: usize = 0,
    executor: ?*ReplayExecutor = null,
    chains: [chain_capacity]ReplayChain = undefined,
    chain_count: usize = 0,
    used: usize = 0,
    first: usize = 0,
    highest: usize = 0,

    fn init(work: []f64, n: usize, policy: ReplayPolicy) ?BufferedReplay {
        return initWithExecutor(work, n, policy, null);
    }

    fn initWithExecutor(work: []f64, n: usize, policy: ReplayPolicy, candidate: ?*ReplayExecutor) ?BufferedReplay {
        if (policy == .original or n < 16 or !default_rotation_controls()) return null;
        const executor = if (candidate != null and n >= parallel_replay_min_order and candidate.?.task_count > 1) candidate else null;
        if (policy == .tiled_sweeps) {
            const tile_words = std.math.mul(usize, n, buffered_strip) catch return null;
            // The original operation lease promises only its scalar/quad
            // alignment. Consume at most seven spare scalar words to align
            // this internal tile, without changing the lease or reading
            // bytes outside its admitted span.
            const skip = (@as(usize, 0) -% @intFromPtr(work.ptr)) % buffered_alignment / @sizeOf(f64);
            if (work.len >= skip) {
                const aligned_work = work[skip..];
                if (executor) |owner| {
                    // Retain the complete rotation buffer before assigning
                    // one aligned tile to each participating task. If the
                    // matrix workspace is too small, replay disjoint row
                    // strips directly with no additional scratch.
                    const record_words = 2 * @min(aligned_work.len / 2, n *| chain_capacity);
                    const groups = @divCeil(n, buffered_lanes);
                    const slots = @min(owner.task_count, groups, (aligned_work.len - record_words) / tile_words);
                    const tile_count = if (slots >= 2) slots else 0;
                    const tile_size = tile_count * tile_words;
                    const capacity = @min((aligned_work.len - tile_size) / 2, n *| chain_capacity);
                    if (capacity >= n - 1) {
                        return .{
                            .policy = policy,
                            .tile = aligned_work[0..tile_size],
                            .tile_words = tile_words,
                            .tile_count = tile_count,
                            .executor = executor,
                            .records = std.mem.bytesAsSlice(Rotation, std.mem.sliceAsBytes(aligned_work[tile_size..][0 .. 2 * capacity])),
                        };
                    }
                } else if (aligned_work.len >= tile_words and (aligned_work.len - tile_words) / 2 >= n - 1) {
                    const capacity = @min((aligned_work.len - tile_words) / 2, n *| chain_capacity);
                    return .{
                        .policy = policy,
                        .tile = aligned_work[0..tile_words],
                        .tile_words = tile_words,
                        .tile_count = 1,
                        .records = std.mem.bytesAsSlice(Rotation, std.mem.sliceAsBytes(aligned_work[tile_words..][0 .. 2 * capacity])),
                    };
                }
            }
        }
        if (work.len / 2 < n - 1) return null;
        return .{
            .policy = .long_sweep,
            .tile = work[0..0],
            .executor = executor,
            .records = std.mem.bytesAsSlice(Rotation, std.mem.sliceAsBytes(work[0 .. 2 * (n - 1)])),
        };
    }

    fn begin(self: *BufferedReplay, z: dense.Matrix(f64), highest: usize, maximum: usize) void {
        if (self.chain_count == chain_capacity or self.records.len - self.used < maximum)
            self.flush(z);
        self.first = self.used;
        self.highest = highest;
    }

    fn append(self: *BufferedReplay, rotation: Rotation) void {
        self.records[self.used] = rotation;
        self.used += 1;
    }

    fn finish(self: *BufferedReplay, z: dense.Matrix(f64)) void {
        if (self.used != self.first) {
            self.chains[self.chain_count] = .{
                .highest = self.highest,
                .first = self.first,
                .count = self.used - self.first,
            };
            self.chain_count += 1;
        }
        if (self.policy == .long_sweep) self.flush(z);
    }

    fn chainRotations(self: *const BufferedReplay, chain: ReplayChain) []const Rotation {
        return self.records[chain.first..][0..chain.count];
    }

    // Limit the number of concurrently touched columns in the strided
    // fallback. Keep each adjacent column in a register within a chunk.
    fn replayDirect(self: *const BufferedReplay, z: dense.Matrix(f64)) void {
        for (self.chains[0..self.chain_count]) |chain| {
            const rotations = self.chainRotations(chain);
            var first: usize = 0;
            while (first < rotations.len) : (first += direct_chunk) {
                const count = @min(rotations.len - first, direct_chunk);
                replayRotations(z, chain.highest - first, rotations[first..][0..count]);
            }
        }
    }

    fn replayTile(self: *const BufferedReplay, tile: []f64, z: dense.Matrix(f64), low: usize, high: usize, first_row: usize, rows: usize) void {
        const columns = high - low;
        const panel: dense.Matrix(f64) = .{
            .values = tile[0 .. columns * buffered_strip],
            .row_count = rows,
            .column_count = columns,
            .leading_dimension = buffered_strip,
        };
        for (0..columns) |j| {
            @memcpy(panel.values[j * buffered_strip ..][0..rows], z.values[(low + j) * z.leading_dimension + first_row ..][0..rows]);
        }
        for (self.chains[0..self.chain_count]) |chain| {
            const rotations = self.chainRotations(chain);
            if (comptime @import("builtin").target.cpu.arch == .aarch64 or
                (@import("builtin").target.cpu.arch == .x86_64 and rotation_lanes >= 4))
            {
                if (rows >= buffered_lanes and rotations.len >= 4) {
                    // A balanced task may finish on any native vector
                    // boundary. Keep complete aligned vector groups in
                    // registers; only the final partial vector uses the
                    // original unaligned/scalar path.
                    const complete = rows / buffered_lanes;
                    inline for (1..rotation_groups + 1) |groups| {
                        if (complete == groups) replayRotationStripWidth(buffered_lanes, groups, buffered_alignment, panel, chain.highest - low, rotations, 0);
                    }
                    const tail = complete * buffered_lanes;
                    if (tail != rows) {
                        var rest = panel;
                        rest.values = panel.values[tail..];
                        rest.row_count = rows - tail;
                        replayRotations(rest, chain.highest - low, rotations);
                    }
                    continue;
                }
            }
            replayRotations(panel, chain.highest - low, rotations);
        }
        for (0..columns) |j| {
            @memcpy(z.values[(low + j) * z.leading_dimension + first_row ..][0..rows], panel.values[j * buffered_strip ..][0..rows]);
        }
    }

    const ReplayJob = struct {
        buffer: *const BufferedReplay,
        vectors: dense.Matrix(f64),
        low: usize,
        high: usize,
        groups: usize,
        group_rows: usize,
        participants: usize,
        tiled: bool,

        fn run(raw: *const anyopaque, index: usize) void {
            const job: *const ReplayJob = @ptrCast(@alignCast(raw));
            if (index >= job.participants) return;
            const range = replayPart(job.groups, job.participants, index);
            if (range.first == range.limit) return;

            const first = range.first * job.group_rows;
            const end = @min(job.vectors.row_count, range.limit * job.group_rows);
            if (job.tiled) {
                const tile = job.buffer.tile[index * job.buffer.tile_words ..][0..job.buffer.tile_words];
                var row = first;
                while (row < end) : (row += buffered_strip) {
                    job.buffer.replayTile(tile, job.vectors, job.low, job.high, row, @min(end - row, buffered_strip));
                }
            } else {
                var panel = job.vectors;
                panel.values = panel.values[first..];
                panel.row_count = end - first;
                job.buffer.replayDirect(panel);
            }
        }
    };

    fn failed(self: *const BufferedReplay) bool {
        return if (self.executor) |owner| owner.failed else false;
    }

    fn flush(self: *BufferedReplay, z: dense.Matrix(f64)) void {
        if (self.chain_count == 0) return;
        defer {
            self.chain_count = 0;
            self.used = 0;
        }
        if (self.failed()) return;
        var low = z.column_count;
        var high: usize = 0;
        for (self.chains[0..self.chain_count]) |chain| {
            low = @min(low, chain.highest + 1 - chain.count);
            high = @max(high, chain.highest + 2);
        }
        // Packing a sparsely touched range costs more than a single
        // traversal. Use a compact tile only across substantial overlap.
        const tiled = self.policy == .tiled_sweeps and self.tile_count != 0 and self.used >= 2 * (high - low - 1);
        const groups = @divCeil(z.row_count, buffered_strip);
        var job: ReplayJob = .{
            .buffer = self,
            .vectors = z,
            .low = low,
            .high = high,
            .groups = groups,
            .group_rows = buffered_strip,
            .participants = 1,
            .tiled = tiled,
        };
        if (self.executor) |owner| {
            const fine_groups = @divCeil(z.row_count, buffered_lanes);
            const participants = @min(fine_groups, if (tiled) self.tile_count else owner.task_count);
            if (participants > 1 and self.used *| z.row_count >= 4096 *| owner.task_count) {
                job.groups = fine_groups;
                job.group_rows = buffered_lanes;
                job.participants = participants;
                _ = owner.submit(ReplayJob.run, &job);
                return;
            }
        }
        ReplayJob.run(&job, 0);
    }
};

fn powerScale(comptime T: type, value: T, exponent: i32) T {
    // Keep exact zero, including its sign, independent of exponent handling.
    return if (value == 0) value else std.math.ldexp(value, exponent);
}

/// A power-of-two normalization must not erase small matrix entries.
/// A value that rounds up to the first normal also needs a round trip.
pub inline fn scaleExact(value: f64, exponent: i32) ?f64 {
    const out = powerScale(f64, value, exponent);
    if (@abs(out) <= std.math.floatMin(f64) and powerScale(f64, out, -exponent) != value) return null;
    return out;
}

/// A subnormal radius has too few significant bits to form a unit pair.
/// Scaling both components by the same power of two preserves their ratio.
pub inline fn unitPair(x: f64, y: f64, radius: f64) [2]f64 {
    if (radius >= std.math.floatMin(f64)) return .{ x / radius, y / radius };
    const a = x * 0x1p600;
    const b = y * 0x1p600;
    const r = trialHypot(a, b);
    return .{ a / r, b / r };
}

fn restore(comptime T: type, d: []T, e: []T, exponent: i32, comptime require_nonzero_diagonal: bool) bool {
    var finite = true;
    for (d) |*x| {
        const before = x.*;
        x.* = powerScale(T, before, exponent);
        finite = finite and std.math.isFinite(x.*) and (!require_nonzero_diagonal or before == 0 or x.* != 0);
    }
    for (e) |*x| {
        x.* = powerScale(T, x.*, exponent);
        finite = finite and std.math.isFinite(x.*);
    }
    return finite;
}

/// d and the first max(0,n-1) entries of e are overwritten. On success d ascends,
/// e is zero, and optional z holds matching orthonormal eigenvectors. z is n*n
/// column-major, initialized to identity; its padding is never written. null z
/// requires no vector storage. All used spans must be valid and disjoint.
///
/// Exact disconnected blocks are scaled separately by powers of two. Iterations
/// normally use f64 intermediates for f32/f64 storage and f128 for f128
/// storage. Finite, highly graded binary64 components use f128 intermediates
/// under default floating-point controls to retain their dynamic range. Each
/// updated d/e/vector entry rounds to T. This is a normwise solver; it does
/// not promise relative accuracy for tiny eigenvalues.
/// Nonfinite input is rejected before mutation. On iteration_limit, d/e and z
/// retain the unfinished orthogonal iteration in original units; unconverged
/// counts unresolved off-diagonals before rescaling, which can round a tiny
/// unresolved coupling to zero. range_limit denotes unrepresentable rescaling,
/// distinct from ordinary nonconvergence. No allocation, execution admission,
/// adapter configuration, signed index model or vendor ABI is introduced here.
pub fn solve(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options) Result {
    return solveWithContract(T, d, off_diagonal, vectors, options, .checked_finite);
}

/// The standard driver policy permits IEEE nonfinite operands after its own
/// optional NaN scan. Iterations remain bounded and INFO derives only from
/// unconverged off-diagonals, not the checked API's finite-range status.
pub fn solveWithContract(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options, comptime contract: Contract) Result {
    if (T == f64 and d.len > 1 and default_rotation_controls()) {
        const e = off_diagonal[0..d.len -| 1];
        switch (classifyGrading(d, e)) {
            .extreme => return solveImpl(T, d, off_diagonal, vectors, options, contract, .wide_graded),
            .ordinary => {
                if (contract == .stev_ieee_v1 and vectors == null and options.max_iterations == null)
                    return solveSquaredValues(d, e);
            },
            .nonfinite => {},
        }
    }
    return solveImpl(T, d, off_diagonal, vectors, options, contract, .scalar);
}

/// Eigenvalues-only implicit shifted QL with squared off-diagonals.
/// Consider QR on the reversed active block of T - shift*I. The next
/// diagonal of R has squared magnitude p+b², where p is the current
/// squared pivot. The Givens coefficients satisfy c²=p/(p+b²) and
/// s²=b²/(p+b²). If gamma is the pivot times the preceding cosine,
/// gamma' = c²*(a-shift) - s²*gamma, and the off-diagonal square is
/// s_previous² * (p+b²). Carry the unshifted diagonal h separately:
/// an orthogonal similarity gives c²*h + s²*a + 2*s²*gamma and
/// s²*h + c²*a - 2*s²*gamma. In particular, this avoids recovering a
/// tiny eigenvalue by subtracting two nearly equal shifted values.
/// The sweep needs neither square roots nor signed Givens coefficients.
fn solveSquaredValues(d: []f64, e: []f64) Result {
    @setFloatMode(.strict);
    const eps2 = (std.math.floatEps(f64) / 2) * (std.math.floatEps(f64) / 2);
    const limit = d.len *| 30;
    var iterations: usize = 0;
    var start: usize = 0;
    while (start < d.len) {
        var end = start;
        var largest = @abs(d[start]);
        while (end < e.len and e[end] != 0) : (end += 1) {
            largest = @max(largest, @abs(e[end]), @abs(d[end + 1]));
        }
        if (end == start) {
            start += 1;
            continue;
        }
        const exponent = std.math.frexp(largest).exponent;
        for (d[start .. end + 1]) |*x| x.* = powerScale(f64, x.*, -exponent);
        for (e[start..end]) |*x| {
            const scaled = powerScale(f64, x.*, -exponent);
            x.* = scaled * scaled;
        }
        var l = start;
        while (l <= end) {
            var m = l;
            while (m < end) : (m += 1) {
                const threshold = @max(std.math.floatMin(f64), eps2 * @abs(d[m]) * @abs(d[m + 1]));
                if (e[m] <= threshold) {
                    e[m] = 0;
                    break;
                }
            }
            if (m == l) {
                l += 1;
                continue;
            }
            if (iterations == limit) {
                // The E storage contains edge squares only in this block.
                // Restore ordinary tridiagonal units even on failure.
                const unconverged = remaining(f64, e);
                for (e[start..end]) |*x| x.* = @sqrt(x.*);
                _ = restore(f64, d[start .. end + 1], e[start..end], exponent, false);
                return .{
                    .status = .iteration_limit,
                    .iterations = iterations,
                    .unconverged = unconverged,
                    .failed_block = .{ .first = l, .limit = m + 1 },
                };
            }
            iterations += 1;
            const center = d[l];
            const delta = 0.5 * (d[l + 1] - center);
            const radius = @sqrt(delta * delta + e[l]);
            const shift_correction = e[l] / (delta + (if (delta < 0) -radius else radius));
            var gamma = (d[m] - center) + shift_correction;
            var carried_diagonal = d[m];
            var pivot2 = gamma * gamma;
            var cosine2: f64 = 1;
            var sine2: f64 = 0;
            var i = m;
            while (i > l) {
                i -= 1;
                const edge2 = e[i];
                const radius2 = pivot2 + edge2;
                if (i + 1 < m) e[i + 1] = sine2 * radius2;
                const previous_cosine2 = cosine2;
                cosine2 = pivot2 / radius2;
                sine2 = edge2 / radius2;
                const next_diag = d[i];
                const shifted_next = (next_diag - center) + shift_correction;
                const next_gamma = cosine2 * shifted_next - sine2 * gamma;
                // The cross term is 2*c*s*c_previous*edge =
                // 2*s²*gamma. Keep the diagonal update unshifted so a
                // large shift cannot erase a tiny diagonal correction.
                const cross = 2 * sine2 * gamma;
                d[i + 1] = cosine2 * carried_diagonal + (sine2 * next_diag + cross);
                carried_diagonal = sine2 * carried_diagonal + (cosine2 * next_diag - cross);
                if (cosine2 >= 0x1p-450 and pivot2 >= 0x1p-900) {
                    // gamma' = x_next*c. Divide before the product
                    // so a small gamma' does not lose its square.
                    pivot2 = (next_gamma / cosine2) * next_gamma;
                } else {
                    // A subnormal squared pivot can have large relative
                    // error; dividing gamma'² by a tiny cosine would
                    // amplify it. Form the underlying Givens step
                    // x_next = c*(a-shift) - s*c_previous*b instead.
                    // The product of cosines has the sign of gamma.
                    const term = @sqrt(sine2) * @sqrt(previous_cosine2) * @sqrt(edge2);
                    const next_pivot = @sqrt(cosine2) * shifted_next - (if (gamma < 0) -term else term);
                    pivot2 = next_pivot * next_pivot;
                }
                gamma = next_gamma;
            }
            d[l] = carried_diagonal;
            e[l] = sine2 * pivot2;
        }
        _ = restore(f64, d[start .. end + 1], e[start..end], exponent, false);
        start = end + 1;
    }
    std.mem.sort(f64, d, {}, comptime std.sort.asc(f64));
    return .{ .status = .converged, .iterations = iterations };
}

const Grading = enum { ordinary, extreme, nonfinite };

/// Classify exact connected components before any mutation. The ordinary
/// range keeps every initially scaled edge square comfortably normal.
/// Extreme finite grading uses wider intermediates, while nonfinite
/// operands retain their original IEEE route.
fn classifyGrading(d: []const f64, e: []const f64) Grading {
    var grading: Grading = .ordinary;
    var first: usize = 0;
    while (first < d.len) {
        var last = first;
        var largest: f64 = 0;
        var smallest: f64 = std.math.inf(f64);
        while (true) {
            const diag = @abs(d[last]);
            if (!std.math.isFinite(diag)) return .nonfinite;
            largest = @max(largest, diag);
            if (diag != 0) smallest = @min(smallest, diag);
            if (last == e.len or e[last] == 0) break;
            const edge = @abs(e[last]);
            if (!std.math.isFinite(edge)) return .nonfinite;
            largest = @max(largest, edge);
            smallest = @min(smallest, edge);
            last += 1;
        }
        if (first != last and smallest / largest < 0x1p-450) grading = .extreme;
        first = last + 1;
    }
    return grading;
}

/// Private binary64 trial for a caller that independently certifies results.
pub fn solveNativeTrial(d: []f64, e: []f64, z: dense.Matrix(f64), options: Options) Result {
    return solveImpl(f64, d, e, z, options, .checked_finite, .certified_trial);
}

/// A native standard problem uses the same QL path with or without the
/// basis. Its already-normalized tridiagonal can still have extreme
/// grading, and must retain the same range-aware scalar treatment.
/// Its owner unscales binary64 eigenvalues later, so a wide diagonal that
/// cannot be stored without underflow is a range failure, not a zero root.
/// The checked generalized trial remains independently certified.
pub fn solveNativeStandard(d: []f64, e: []f64, z: ?dense.Matrix(f64), options: Options) Result {
    if (d.len > 1 and default_rotation_controls() and classifyGrading(d, e[0 .. d.len - 1]) == .extreme)
        return solveImpl(f64, d, e, z, options, .checked_finite, .wide_native);
    return solveImpl(f64, d, e, z, options, .checked_finite, .native_standard);
}

/// Skip compensated hypot within a range where the dominant square is
/// normal and two squares cannot overflow. A small secondary square may
/// underflow, but contributes less than roundoff in this range.
pub inline fn trialHypot(x: f64, y: f64) f64 {
    @setFloatMode(.strict);
    const major = @max(@abs(x), @abs(y));
    if (major >= 0x1p-480 and major <= 0x1p480) return @sqrt(x * x + y * y);
    return std.math.hypot(x, y);
}

/// Private checked F64 path for callers that validated the floating-point
/// environment. Defer a short chain of adjacent rotations and replay each
/// lane in their original order, retaining the shared column in a register.
pub fn solveRealBatched(d: []f64, e: []f64, z: dense.Matrix(f64), options: Options) Result {
    return solveImpl(f64, d, e, z, options, .checked_finite, .batched);
}

/// One explicit workspace span for the private buffered F64 owner. If it
/// cannot admit the complete chain or default controls, use the old path.
/// This span must be disjoint from the live diagonal, off-diagonal and
/// eigenvector storage, including any used inter-column padding.
pub fn solveRealBuffered(d: []f64, e: []f64, z: dense.Matrix(f64), options: Options, work: []f64, policy: ReplayPolicy) Result {
    return solveRealBufferedWithExecutor(d, e, z, options, work, policy, null);
}

pub fn solveRealBufferedWithExecutor(d: []f64, e: []f64, z: dense.Matrix(f64), options: Options, work: []f64, policy: ReplayPolicy, executor: ?*ReplayExecutor) Result {
    var buffer = BufferedReplay.initWithExecutor(work, d.len, policy, executor) orelse
        return solveRealBatched(d, e, z, options);
    return solveImplWithReplay(f64, d, e, z, options, .checked_finite, .batched, &buffer);
}

const Kernel = enum { scalar, wide_graded, wide_native, batched, certified_trial, native_standard };

/// The native Hermitian owner later restores the original matrix scale.
/// Reject a lost nonzero diagonal in its normalized, binary64 workspace.
/// The ordinary and IEEE paths keep their existing normwise semantics.
inline fn storeDiagonal(comptime T: type, output: *T, value: anytype, comptime require_nonzero: bool) bool {
    output.* = @floatCast(value);
    return !require_nonzero or (std.math.isFinite(output.*) and (value == 0 or output.* != 0));
}

fn solveImpl(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options, comptime contract: Contract, comptime kernel: Kernel) Result {
    return solveImplWithReplay(T, d, off_diagonal, vectors, options, contract, kernel, null);
}

fn solveImplWithReplay(comptime T: type, d: []T, off_diagonal: []T, vectors: ?dense.Matrix(T), options: Options, comptime contract: Contract, comptime kernel: Kernel, buffer: anytype) Result {
    const buffered = @TypeOf(buffer) != @TypeOf(null);
    // The original caller path keeps generated rotations on every exit.
    // The parallel owner publishes only fully verified results, so after
    // a failed iteration it must not submit newly deferred work.
    defer if (buffered) {
        if (buffer.executor == null) buffer.flush(vectors.?);
    };
    if (T != f32 and T != f64 and T != f128)
        @compileError("tridiagonal eigen supports f32/f64 and checked f128");
    if (T == f128 and contract != .checked_finite)
        @compileError("f128 tridiagonal eigen requires the checked contract");
    const wide_native = kernel == .wide_native;
    const wide_graded = kernel == .wide_graded or wide_native;
    const W = if (wide_graded) f128 else arithmeticType(T);
    const standard_native = kernel == .native_standard;
    const trial = standard_native or kernel == .certified_trial;
    const batched = standard_native or kernel == .batched;
    const n = d.len;
    const e = off_diagonal[0..n -| 1];
    if (comptime contract == .checked_finite) {
        for (d) |x| if (!std.math.isFinite(x)) return .{ .status = .nonfinite_input };
        for (e) |x| if (!std.math.isFinite(x)) return .{ .status = .nonfinite_input };
    }
    if (vectors) |z| for (0..n) |j| for (0..n) |i| {
        z.values[i + j * z.leading_dimension] = if (i == j) 1 else 0;
    };
    const limit = options.max_iterations orelse n *| 30;
    const eps: W = @as(W, std.math.floatEps(T)) * 0.5;
    var iterations: usize = 0;
    var start: usize = 0;
    while (start < n) {
        var end = start;
        while (end + 1 < n and e[end] != 0) : (end += 1) {}
        if (end == start) {
            start += 1;
            continue;
        }
        var largest: T = 0;
        for (d[start .. end + 1]) |x| largest = @max(largest, @abs(x));
        for (e[start..end]) |x| largest = @max(largest, @abs(x));
        const exponent = if (wide_graded) wide_exponent: {
            var smallest: f64 = std.math.inf(f64);
            var row_bound: f128 = 0;
            for (start..end + 1) |k| {
                if (d[k] != 0) smallest = @min(smallest, @abs(d[k]));
                if (k < end) smallest = @min(smallest, @abs(e[k]));
                var row: f128 = @abs(d[k]);
                if (k > start) row += @abs(e[k - 1]);
                if (k < end) row += @abs(e[k]);
                row_bound = @max(row_bound, row);
            }
            // Uniformly scaled subblocks benefit from the ordinary exact
            // power-of-two normalization. A graded component retains its
            // units so a tiny entry is not lost to the scale of another
            // row. Binary128 can represent products of binary64 inputs.
            // Only an overflowing row bound requires a minimal scale.
            break :wide_exponent if (smallest / largest < 0x1p-450)
                (if (row_bound > std.math.floatMax(f64)) @as(i32, 2) else 0)
            else
                std.math.frexp(largest).exponent;
        } else std.math.frexp(largest).exponent;
        for ([_][]T{ d[start .. end + 1], e[start..end] }) |part| {
            for (part) |*x| {
                x.* = if (standard_native or wide_native)
                    scaleExact(x.*, -exponent) orelse return .{ .status = .range_limit, .iterations = iterations }
                else
                    powerScale(T, x.*, -exponent);
            }
        }
        var l = start;
        var renormalize = false;
        var range_lost = false;
        while (l <= end) {
            var m = l;
            while (m < end) : (m += 1) {
                const threshold = eps * @sqrt(@abs(@as(W, d[m]))) * @sqrt(@abs(@as(W, d[m + 1])));
                // Each connected block is normalized. If the relative
                // criterion vanishes, stop when squaring the coupling
                // would no longer give a normal binary64 number.
                const cutoff = if (standard_native) @max(threshold, @sqrt(std.math.floatMin(f64))) else threshold;
                if (@abs(@as(W, e[m])) <= cutoff) {
                    e[m] = 0;
                    // A newly disconnected grading-sensitive component
                    // deserves its own exponent before another sweep.
                    renormalize = wide_graded;
                    break;
                }
            }
            if (renormalize) break;
            if (m == l) {
                l += 1;
                continue;
            }
            if (iterations == limit) {
                const unconverged = remaining(T, e);
                const finite = restore(T, d[start .. end + 1], e[start..end], exponent, wide_native);
                return .{
                    .status = if (finite or contract == .stev_ieee_v1) .iteration_limit else .range_limit,
                    .iterations = iterations,
                    .unconverged = unconverged,
                    .failed_block = .{ .first = l, .limit = m + 1 },
                };
            }
            iterations += 1;
            const edge: W = e[l];
            const delta = 0.5 * (@as(W, d[l + 1]) - @as(W, d[l]));
            const radius = if (trial) trialHypot(delta, edge) else std.math.hypot(delta, edge);
            const denominator = delta + (if (delta < 0) -radius else radius);
            const shift_correction = edge * (edge / denominator);
            var g = @as(W, d[m]) - @as(W, d[l]) + shift_correction;
            var s: W = 1;
            var c: W = 1;
            var correction: W = 0;
            var i = m;
            var restart = false;
            var rotations: [rotation_capacity]Rotation = undefined;
            var pending: usize = 0;
            var highest: usize = undefined;
            if (buffered) {
                buffer.begin(vectors.?, m - 1, m - l);
                if (buffer.failed()) return .{ .status = .range_limit, .iterations = iterations };
            }
            while (i > l) {
                i -= 1;
                const f = s * @as(W, e[i]);
                const b = c * @as(W, e[i]);
                const radius_step = if (trial) trialHypot(f, g) else std.math.hypot(f, g);
                // The discarded bulge at m is not part of the n-1 input array.
                if (i + 1 < m) e[i + 1] = @floatCast(radius_step);
                if (radius_step == 0) {
                    range_lost = !storeDiagonal(T, &d[i + 1], @as(W, d[i + 1]) - correction, wide_native);
                    if (i + 1 < m) e[i + 1] = 0;
                    restart = true;
                    break;
                }
                // For a subnormal binary64 radius, rounding the norm
                // before division can make s²+c² differ substantially
                // from one. Renormalize the pair before either scalar
                // or vector arithmetic. f32 also uses binary64 here.
                if (W == f64 and (standard_native or radius_step < std.math.floatMin(f64))) {
                    const pair = unitPair(f, g, radius_step);
                    s = pair[0];
                    c = pair[1];
                } else {
                    s = f / radius_step;
                    c = g / radius_step;
                }
                g = @as(W, d[i + 1]) - correction;
                const step = (@as(W, d[i]) - g) * s + 2 * c * b;
                correction = s * step;
                range_lost = !storeDiagonal(T, &d[i + 1], g + correction, wide_native);
                if (range_lost) break;
                g = c * step - b;
                if (vectors) |z| {
                    if (buffered) {
                        buffer.append(.{ .c = c, .s = s });
                    } else if (batched) {
                        if (pending == 0) highest = i;
                        rotations[pending] = .{ .c = c, .s = s };
                        pending += 1;
                        if (pending == rotations.len) {
                            replayRotations(z, highest, &rotations);
                            pending = 0;
                        }
                    } else rotateColumns(T, z, i, c, s);
                }
            }
            if (buffered) {
                buffer.finish(vectors.?);
                if (buffer.failed()) return .{ .status = .range_limit, .iterations = iterations };
            } else if (batched and pending != 0)
                replayRotations(vectors.?, highest, rotations[0..pending]);
            if (range_lost) break;
            if (restart) continue;
            range_lost = !storeDiagonal(T, &d[l], @as(W, d[l]) - correction, wide_native);
            if (range_lost) break;
            e[l] = @floatCast(g);
        }
        const finite = restore(T, d[start .. end + 1], e[start..end], exponent, wide_native);
        if ((!finite or range_lost) and contract == .checked_finite) return .{ .status = .range_limit, .iterations = iterations, .unconverged = remaining(T, e) };
        start = if (renormalize) l else end + 1;
    }
    if (buffered) {
        buffer.flush(vectors.?);
        if (buffer.failed()) return .{ .status = .range_limit, .iterations = iterations };
    }
    for (0..n) |i| {
        var smallest = i;
        for (i + 1..n) |j| if (d[j] < d[smallest]) {
            smallest = j;
        };
        if (smallest != i) {
            std.mem.swap(T, &d[i], &d[smallest]);
            if (vectors) |z| for (0..n) |k| {
                std.mem.swap(T, &z.values[k + i * z.leading_dimension], &z.values[k + smallest * z.leading_dimension]);
            };
        }
    }
    return .{ .status = .converged, .iterations = iterations };
}

/// Internal fixture for the neutral resource-port correctness suite.
pub fn checkBufferedGivensChainsForTest() !void {
    if (!@import("builtin").is_test) @compileError("Buffered Givens fixture is test-only");
    @setFloatMode(.strict);
    if (!default_rotation_controls()) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const n = 65;
    const ld = n + 3;
    const original = try alloc.alloc(f64, ld * n);
    defer alloc.free(original);
    const buffered = try alloc.alloc(f64, original.len);
    defer alloc.free(buffered);
    const work = try alloc.alloc(f64, n * n);
    defer alloc.free(work);
    const guard = -731.25;
    @memset(original, guard);
    @memset(work, guard);
    const values = [_]f64{ 0.0, -0.0, 0x1p-1074, -0x1p-1074, 0x1p-1022, -0x1p-1022, 1, -2, 0x1p-500, -0x1p+500 };
    for (0..n) |j| for (0..n) |i| {
        original[j * ld + i] = values[(i * 3 + j * 7) % values.len];
    };
    @memcpy(buffered, original);
    const a: dense.Matrix(f64) = .{ .values = original, .row_count = n, .column_count = n, .leading_dimension = ld };
    const b: dense.Matrix(f64) = .{ .values = buffered, .row_count = n, .column_count = n, .leading_dimension = ld };
    var batch = BufferedReplay.init(work, n, .tiled_sweeps) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(ReplayPolicy.tiled_sweeps, batch.policy);
    const coefficients = [_]Rotation{ .{ .c = 1, .s = 0 }, .{ .c = -1, .s = -0.0 }, .{ .c = 0, .s = -1 }, .{ .c = 0.6, .s = 0.8 }, .{ .c = 0.8, .s = -0.6 } };
    // Unequal chains and a deliberately incomplete accepted sweep.
    // Their total length forces the packed path, including a partial row strip.
    const highest = [_]usize{ 62, 63, 59, 61, 58 };
    const counts = [_]usize{ 57, 49, 53, 17, 5 };
    const status = @import("../../numerics/floating_point.zig").Status.capture();
    defer status.restore();
    for (highest, counts, 0..) |column, count, chain| {
        for (0..count) |j| {
            const rotation = coefficients[(j + chain) % coefficients.len];
            rotateColumns(f64, a, column - j, rotation.c, rotation.s);
        }
    }
    const old_flags = @import("../../numerics/floating_point.zig").Status.capture().bits;
    status.restore();
    for (highest, counts, 0..) |column, count, chain| {
        batch.begin(b, column, count + 1);
        for (0..count) |j| batch.append(coefficients[(j + chain) % coefficients.len]);
        batch.finish(b);
    }
    try std.testing.expectEqual(@as(usize, 5), batch.chain_count);
    batch.flush(b);
    const new_flags = @import("../../numerics/floating_point.zig").Status.capture().bits;
    try std.testing.expectEqual(old_flags, new_flags);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(original), std.mem.sliceAsBytes(buffered));
    // A real pack occurred, not a serial fallback.
    try std.testing.expect(!std.mem.allEqual(f64, batch.tile, guard));
}
