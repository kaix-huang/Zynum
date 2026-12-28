// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered three-axis periodic stencil over packed f64 rows (x fastest).
//! The caller owns the geometry, storage and scheduling.
const std = @import("std");
const cpu = @import("builtin").target.cpu;
const x86_fma = cpu.arch == .x86_64 and std.Target.x86.featureSetHas(cpu.features, .fma);
const avx512 = x86_fma and std.Target.x86.featureSetHas(cpu.features, .avx512f);
const apple_neon = cpu.arch == .aarch64 and
    @import("builtin").target.os.tag == .macos;

pub const Spec = struct {
    shape: [3]usize,
    order: usize,
    /// Signed row offsets, indexed by coordinate, distance, then +/−.
    offsets: [3][]const i64,
    diagonal: []const f64,
    /// Axis-major coefficients. Slot zero of each axis is unused.
    coefficients: []const f64,
    correction: []const f64,
    divisor: f64,
};

/// Controls contraction for stencil neighbors and the final correction.
pub const Arithmetic = enum {
    separate,
    fused_neighbors,
    fused,
};
const ValidationError = error{ InvalidArgument, ExtentOverflow, Aliasing };

const max_order = 9;
const fixed_order = 6;
const fixed_taps = 2 * fixed_order;
const max_tile_x = 64;
const vector_lanes = 4;
const short_line = 1536;
const XHeads = [max_tile_x][fixed_taps]usize;

// Base element of a neighboring x line with its axis coefficient.
const Neighbor = struct { line_start: usize, coefficient: f64 };

fn mul(a: usize, b: usize) ValidationError!usize {
    return std.math.mul(usize, a, b) catch error.ExtentOverflow;
}

/// Check geometry and extents after the common panel storage checks.
pub fn validate(spec: Spec, width: usize, input: []const f64, output: []f64) ValidationError!void {
    // The caller may flush subnormals. Arithmetic runs on checked workers.
    const divisor: u64 = @bitCast(spec.divisor);
    if (spec.order == 0 or spec.order > max_order or width == 0 or
        divisor == 0 or divisor >= @as(u64, @bitCast(std.math.inf(f64))))
        return error.InvalidArgument;
    const taps = 2 * spec.order;
    for (spec.shape) |dim| if (dim == 0) return error.InvalidArgument;
    const plane = try mul(spec.shape[0], spec.shape[1]);
    const rows = try mul(plane, spec.shape[2]);
    if (rows > std.math.maxInt(i64)) return error.ExtentOverflow;
    const elements = try mul(rows, width);
    _ = try mul(elements, @sizeOf(f64));
    if (input.len != elements or output.len != elements or
        spec.diagonal.len != rows or spec.correction.len != rows or
        spec.coefficients.len != 3 * (spec.order + 1)) return error.InvalidArgument;

    const strides = [3]usize{ 1, spec.shape[0], plane };
    for (0..3) |axis| {
        const dim = spec.shape[axis];
        const offsets = spec.offsets[axis];
        const count = try mul(dim, taps);
        if (offsets.len != count) return error.InvalidArgument;
        const stride: i64 = @intCast(strides[axis]);
        for (0..dim) |coordinate| {
            for (1..spec.order + 1) |distance| {
                const step = distance % dim;
                const positive = if (step < dim - coordinate) coordinate + step else step - (dim - coordinate);
                const negative = if (step <= coordinate) coordinate - step else dim - (step - coordinate);
                const plus = @as(i64, @intCast(positive)) - @as(i64, @intCast(coordinate));
                const minus = @as(i64, @intCast(negative)) - @as(i64, @intCast(coordinate));
                const i = coordinate * taps + 2 * (distance - 1);
                if (offsets[i] != plus * stride or offsets[i + 1] != minus * stride)
                    return error.InvalidArgument;
            }
        }
    }
}

// A contiguous span of x lines contains at most two partial xy planes
// plus one rectangular run of whole planes. Keep row ownership disjoint
// even for very thin grids or when ny is not a multiple of the team size.
const Region = struct { y0: usize, y1: usize, z0: usize, z1: usize };

/// Process x lines [begin,end) in storage order (line = z*ny + y).
/// Validation precedes partitioning and proves the products fit in usize.
pub fn applyValidated(spec: Spec, width: usize, input: []const f64, output: []f64, arithmetic: Arithmetic, begin: usize, end: usize) void {
    const ny = spec.shape[1];
    if (begin >= end or end > ny * spec.shape[2]) return;
    var z = begin / ny;
    const head = begin % ny;
    if (head != 0) {
        applyRegion(spec, width, input, output, arithmetic, .{ .y0 = head, .y1 = head + @min(ny - head, end - begin), .z0 = z, .z1 = z + 1 });
        z += 1;
    }
    const stop = end / ny;
    if (z > stop) return;
    if (z < stop) applyRegion(spec, width, input, output, arithmetic, .{ .y0 = 0, .y1 = ny, .z0 = z, .z1 = stop });
    if (end % ny != 0) applyRegion(spec, width, input, output, arithmetic, .{ .y0 = 0, .y1 = end % ny, .z0 = stop, .z1 = stop + 1 });
}

pub const StripSpan = struct { begin: usize, end: usize };

/// A work-order interval maps to storage-order x-line spans. Every span
/// has one owner, including when a worker's interval cuts across a strip.
pub const StripSpans = struct {
    ny: usize,
    nz: usize,
    base: usize,
    extra: usize,
    strip_major: bool,
    cursor: usize,
    end: usize,
    strip: usize = 0,
    y0: usize = 0,
    first: usize = 0,

    pub fn next(self: *StripSpans) ?StripSpan {
        if (self.cursor >= self.end) return null;
        if (!self.strip_major) {
            const span: StripSpan = .{ .begin = self.cursor, .end = self.end };
            self.cursor = self.end;
            return span;
        }
        while (true) {
            // Balance short tails across strips so each work item still
            // represents exactly one x line.
            const size = self.base + @as(usize, @intFromBool(self.strip < self.extra));
            const stop = self.first + size * self.nz;
            if (self.cursor >= stop) {
                self.first = stop;
                self.y0 += size;
                self.strip += 1;
                continue;
            }
            const item = self.cursor - self.first;
            const z = item / size;
            const y = item % size;
            const count = @min(size - y, self.end - self.cursor);
            const start = z * self.ny + self.y0 + y;
            self.cursor += count;
            return .{ .begin = start, .end = start + count };
        }
    }
};

// Keep the active strip, lateral halo and its neighboring z planes
// within a bounded private-cache working set. Use geometry only so all
// workers map logical intervals identically, even on heterogeneous CPUs.
fn stripWidth(spec: Spec, width: usize) usize {
    const ny = spec.shape[1];
    const nz = spec.shape[2];
    if (ny == 0 or nz == 0 or width == 0) return 1;
    const target_bytes = 7 * 256 * 1024;
    const elements = mul(spec.shape[0], width) catch return 1;
    const bytes = mul(elements, @sizeOf(f64)) catch return 1;
    if (bytes > target_bytes) return 1;
    const line_bytes = std.mem.alignForward(usize, bytes, 64);
    const planes = @min(nz, 2 * fixed_order + 1);
    for ([_]usize{ 8, 4, 2 }) |candidate| {
        const active = @min(ny, candidate);
        const lateral = @min(ny - active, 2 * fixed_order);
        const lines = (planes + 1) * active + lateral;
        if (line_bytes <= target_bytes / lines) return candidate;
    }
    return 1;
}

// A narrow panel packs consecutive x rows into one vector. Both dispatch
// paths must leave room for a complete vector between the periodic seams.
fn useAvxLine(spec: Spec, width: usize) bool {
    const minimum: usize = switch (width) {
        1, 2, 4 => 8 / width,
        8, 16, 32 => 2,
        else => return false,
    };
    return avx512 and spec.order == fixed_order and spec.shape[0] >= 2 * fixed_order + minimum;
}

fn useStrips(spec: Spec, width: usize, desired: usize) bool {
    return useAvxLine(spec, width) and spec.shape[1] > desired and spec.shape[2] > 1;
}

/// Validation precedes partitioning. The number of work items remains
/// ny*nz, but on large fixed-order AVX512 panels the iterator groups y
/// strips across the z direction to reuse neighboring planes in cache.
pub fn stripSpans(spec: Spec, width: usize, begin: usize, end: usize) StripSpans {
    const ny = spec.shape[1];
    const nz = spec.shape[2];
    const total = mul(ny, nz) catch 0;
    const valid = begin < end and end <= total;
    const desired = stripWidth(spec, width);
    const strip_major = valid and useStrips(spec, width, desired);
    const strips = if (strip_major) 1 + (ny - 1) / desired else 1;
    const base = ny / strips;
    const extra = ny % strips;
    // Seek directly to the strip containing begin. Products for actual
    // strips and their prefixes fit in the already checked ny*nz. When
    // extra is zero, avoid forming a nonexistent wider strip's size.
    const wide_items = if (strip_major and extra != 0) (base + 1) * nz else 0;
    const threshold = extra * wide_items;
    const strip = if (!strip_major)
        0
    else if (begin < threshold)
        begin / wide_items
    else
        extra + (begin - threshold) / (base * nz);
    const y0 = base * strip + @min(strip, extra);
    return .{
        .ny = ny,
        .nz = nz,
        .base = base,
        .extra = extra,
        .strip_major = strip_major,
        .cursor = begin,
        .end = if (valid) end else begin,
        .strip = strip,
        .y0 = y0,
        .first = y0 * nz,
    };
}

/// Process disjoint work-order x lines using the same strip mapping that
/// a fused operator can use for its contiguous per-span updates.
pub fn applyStripValidated(spec: Spec, width: usize, input: []const f64, output: []f64, arithmetic: Arithmetic, begin: usize, end: usize) void {
    var spans = stripSpans(spec, width, begin, end);
    if (!spans.strip_major)
        return applyValidated(spec, width, input, output, arithmetic, begin, end);
    const panel = Panel{
        .spec = spec,
        .width = width,
        .input = input.ptr,
        .output = output.ptr,
        .fuse_correction = arithmetic == .fused,
    };
    switch (width) {
        inline 1, 2, 4, 8, 16, 32 => |w| switch (arithmetic) {
            inline else => |mode| return panel.applyStrips(w, mode, &spans),
        },
        else => unreachable,
    }
}

fn applyRegion(spec: Spec, width: usize, input: []const f64, output: []f64, arithmetic: Arithmetic, region: Region) void {
    const panel = Panel{
        .spec = spec,
        .width = width,
        .input = input.ptr,
        .output = output.ptr,
        .fuse_correction = arithmetic == .fused,
    };
    if (useAvxLine(spec, width)) {
        switch (width) {
            inline 1, 2, 4, 8, 16, 32 => |w| switch (arithmetic) {
                inline else => |mode| return panel.avxLineApply(w, mode, region),
            },
            else => {},
        }
    }
    // Short W16 lines fit in the existing tiled traversal. Keep the
    // larger W16 working set on the original row kernel.
    if (apple_neon and spec.order == fixed_order and spec.shape[0] > 2 * fixed_order and arithmetic != .separate and
        (width == 8 or (width == 16 and spec.shape[0] <= short_line / 16)))
    {
        switch (width) {
            inline 8, 16 => |w| switch (arithmetic) {
                inline .fused_neighbors, .fused => |mode| return panel.apply(mode, .{ .neon_pair = w }, region),
                else => unreachable,
            },
            else => {},
        }
    }
    // Specialize both the register count and the rounding policy once
    // per rectangle. Testing the final contraction inside the hot row
    // loop costs throughput on AVX-512.
    if (x86_fma and spec.order == fixed_order and
        spec.shape[0] <= max_tile_x and spec.shape[0] * width <= short_line and width >= vector_lanes)
    {
        switch (1 + (width - 1) / vector_lanes) {
            inline 1...12 => |count| switch (arithmetic) {
                inline else => |mode| return panel.apply(mode, .{ .x86_blocks = count }, region),
            },
            else => {},
        }
    }
    // The general row path shares its neighbor loop and takes the final
    // correction policy from the panel, including for fused_neighbors.
    if (arithmetic == .separate) {
        panel.apply(.separate, .generic, region);
    } else {
        panel.apply(.fused, .generic, region);
    }
}

inline fn shifted(row: usize, offset: i64, width: usize) usize {
    return @as(usize, @intCast(@as(i64, @intCast(row)) + offset)) * width;
}

const blocks = @import("../numerics/row_block.zig");

fn LineRow(comptime fuse_neighbors: bool) type {
    return struct {
        input: [*]const f64,
        output: [*]f64,
        width: usize,
        index: usize,
        along_line: usize,
        diagonal: f64,
        correction: f64,
        fuse_correction: bool,
        x_coeffs: [*]const f64,
        x_offsets: []const i64,
        neighbors: []const Neighbor,

        inline fn tap(self: @This(), index: usize, first: usize) [*]const f64 {
            return self.input + shifted(self.index, self.x_offsets[index], self.width) + first;
        }

        pub fn block(self: @This(), comptime Fragment: type, first: usize, size: usize) void {
            const values = self.input + first;
            const start = self.index * self.width;
            const center = values + start;
            var sum = Fragment.load(center, size);
            sum.scale(self.diagonal);
            for (self.x_offsets, 0..) |offset, i| {
                const source = values + shifted(self.index, offset, self.width);
                sum.add(fuse_neighbors, self.x_coeffs[i / 2], source);
            }
            for (self.neighbors) |neighbor| {
                const source = values + neighbor.line_start + self.along_line;
                sum.add(fuse_neighbors, neighbor.coefficient, source);
            }
            sum.add(self.fuse_correction, self.correction, center);
            sum.store(self.output + start + first);
        }
    };
}

// When two rows fit, the +d term for x+1 is also the +(d+1) term
// for x. Advance x one step ahead to preserve both summation orders.
fn PairedRows(comptime fuse_neighbors: bool) type {
    return struct {
        left: LineRow(fuse_neighbors),
        right: LineRow(fuse_neighbors),

        pub fn block(self: @This(), comptime Fragment: type, first: usize, size: usize) void {
            const a = self.left;
            const b = self.right;
            const start = a.index * a.width + first;
            const center = a.input + start;
            var sums = [2]Fragment{ Fragment.load(center, size), Fragment.load(center + a.width, size) };
            sums[0].scale(a.diagonal);
            sums[1].scale(b.diagonal);

            const last = a.x_offsets.len / 2 - 1;
            const c = a.x_coeffs;
            sums[0].add(fuse_neighbors, c[0], a.tap(0, first));
            sums[0].add(fuse_neighbors, c[0], a.tap(1, first));
            for (0..last) |i| {
                Fragment.addShared(&sums, fuse_neighbors, .{ c[i + 1], c[i] }, b.tap(2 * i, first));
                sums[0].add(fuse_neighbors, c[i + 1], a.tap(2 * i + 3, first));
                sums[1].add(fuse_neighbors, c[i], b.tap(2 * i + 1, first));
            }
            sums[1].add(fuse_neighbors, c[last], b.tap(2 * last, first));
            sums[1].add(fuse_neighbors, c[last], b.tap(2 * last + 1, first));

            const along = a.input + a.along_line + first;
            for (a.neighbors) |neighbor| {
                const source = along + neighbor.line_start;
                sums[0].add(fuse_neighbors, neighbor.coefficient, source);
                sums[1].add(fuse_neighbors, neighbor.coefficient, source + a.width);
            }
            sums[0].add(a.fuse_correction, a.correction, center);
            sums[1].add(b.fuse_correction, b.correction, center + a.width);
            sums[0].store(a.output + start);
            sums[1].store(a.output + start + a.width);
        }
    };
}

const Panel = struct {
    spec: Spec,
    input: [*]const f64,
    output: [*]f64,
    width: usize,
    fuse_correction: bool,

    inline fn row(self: Panel, comptime fused: bool, first: usize, x: usize, neighbors: []const Neighbor) LineRow(fused) {
        const index = first + x;
        const taps = 2 * self.spec.order;
        return .{
            .input = self.input,
            .output = self.output,
            .width = self.width,
            .index = index,
            .along_line = x * self.width,
            .diagonal = self.spec.diagonal[index],
            .correction = self.spec.correction[index] / self.spec.divisor,
            .fuse_correction = self.fuse_correction,
            .x_coeffs = self.spec.coefficients.ptr + 1,
            .x_offsets = self.spec.offsets[0].ptr[x * taps ..][0..taps],
            .neighbors = neighbors,
        };
    }

    // Keep offsets and coefficients separate. Each axis uses one weight
    // for both directions and every x position shares the y/z offsets.
    inline fn packedLine(self: Panel, comptime mode: Arithmetic, comptime count: usize, first: usize, heads: *const XHeads, outer: *const [2 * fixed_taps]usize) void {
        @setFloatMode(.strict);
        const fused = mode != .separate;
        const Fragment = blocks.Fragment(vector_lanes, count);
        const spec = self.spec;
        const in_line = self.input + first * self.width;
        const out_line = self.output + first * self.width;
        const coefficients = spec.coefficients.ptr + 1;
        for (0..spec.shape[0]) |x| {
            const along = x * self.width;
            const center = in_line + along;
            var sum = Fragment.load(center, self.width);
            sum.scale(spec.diagonal[first + x]);
            for (0..fixed_order) |d| {
                const pair = heads[x][2 * d ..][0..2];
                sum.add(fused, coefficients[d], in_line + pair[0]);
                sum.add(fused, coefficients[d], in_line + pair[1]);
            }
            inline for (1..3) |axis| {
                for (0..fixed_order) |d| {
                    const i = (axis - 1) * fixed_taps + 2 * d;
                    const c = coefficients[axis * (fixed_order + 1) + d];
                    sum.add(fused, c, self.input + outer[i] + along);
                    sum.add(fused, c, self.input + outer[i + 1] + along);
                }
            }
            sum.add(mode == .fused, spec.correction[first + x] / spec.divisor, center);
            sum.store(out_line + along);
        }
    }

    inline fn line(self: Panel, comptime mode: Arithmetic, comptime vectors: ?usize, heads: *const XHeads, y: usize, z: usize) void {
        @setFloatMode(.strict);
        const spec = self.spec;
        const nx = spec.shape[0];
        const fused = mode != .separate;
        const first = (z * spec.shape[1] + y) * nx;
        const width = self.width;
        const packed_heads = vectors != null;
        const order = if (packed_heads) fixed_order else spec.order;
        const taps = 2 * order;
        var storage: if (packed_heads) [2 * fixed_taps]usize else [4 * max_order]Neighbor = undefined;
        for ([_]usize{ y, z }, 1..) |coordinate, axis| {
            const offsets = spec.offsets[axis].ptr + coordinate * taps;
            const coeffs = spec.coefficients.ptr + axis * (order + 1) + 1;
            for (0..taps) |i| {
                const index = (axis - 1) * taps + i;
                const at = shifted(first, offsets[i], width);
                storage[index] = if (packed_heads) at else .{ .line_start = at, .coefficient = coeffs[i / 2] };
            }
        }

        if (vectors) |count|
            return self.packedLine(mode, count, first, heads, &storage);

        const neighbors = storage[0 .. 2 * taps];
        // Two sets of twelve NEON vectors leave room for the shared load.
        var x: usize = 0;
        if (apple_neon and fused and spec.order >= 6 and self.width <= 24 and self.width % 2 == 0) {
            while (nx - x >= 2) : (x += 2) {
                blocks.visitShared(2, self.width, PairedRows(fused){
                    .left = self.row(fused, first, x, neighbors),
                    .right = self.row(fused, first, x + 1, neighbors),
                });
            }
        }
        for (x..nx) |i| blocks.visit(.stencil, self.width, self.row(fused, first, i, neighbors));
    }

    // Two complete rows stay in registers through all three axes. An odd
    // last x position follows the same scalar-addressed path as other widths.
    fn neonLine(self: Panel, comptime width: usize, comptime mode: Arithmetic, y: usize, z: usize) void {
        @setFloatMode(.strict);
        const spec = self.spec;
        const nx = spec.shape[0];
        const first = (z * spec.shape[1] + y) * nx;
        const fuse = mode != .separate;
        var outer: [2 * fixed_taps]usize = undefined;
        inline for (1..3) |axis| {
            const coordinate = if (axis == 1) y else z;
            for (0..fixed_taps) |j| outer[(axis - 1) * fixed_taps + j] =
                shifted(first, spec.offsets[axis][coordinate * fixed_taps + j], width);
        }
        var x: usize = 0;
        while (x + 1 < nx) : (x += 2) {
            const row0 = first + x;
            const along = x * width;
            const xp = spec.offsets[0][x * fixed_taps ..][0..fixed_taps];
            const xq = spec.offsets[0][(x + 1) * fixed_taps ..][0..fixed_taps];
            // Interior taps have immediate address offsets, while the
            // seam consumes the validated periodic offsets.
            if (x >= fixed_order and x + 1 + fixed_order < nx)
                self.neonPair(width, mode, true, row0, along, xp, xq, &outer)
            else
                self.neonPair(width, mode, false, row0, along, xp, xq, &outer);
        }
        if (x < nx) {
            var neighbors: [2 * fixed_taps]Neighbor = undefined;
            inline for (1..3) |axis| for (0..fixed_taps) |j| {
                neighbors[(axis - 1) * fixed_taps + j] = .{
                    .line_start = outer[(axis - 1) * fixed_taps + j],
                    .coefficient = spec.coefficients[axis * (fixed_order + 1) + 1 + j / 2],
                };
            };
            blocks.visit(.stencil, width, self.row(fuse, first, x, &neighbors));
        }
    }

    fn neonPair(self: Panel, comptime width: usize, comptime mode: Arithmetic, comptime interior: bool, first: usize, along: usize, xp: *const [fixed_taps]i64, xq: *const [fixed_taps]i64, outer: *const [2 * fixed_taps]usize) void {
        @setFloatMode(.strict);
        const spec = self.spec;
        const fuse = mode != .separate;
        @setEvalBranchQuota(5000);
        const Fragment = blocks.Fragment(2, width / 2);
        const c = spec.coefficients.ptr + 1;
        const sources = self.input + (first * width - along);
        const correction0 = spec.correction[first] / spec.divisor;
        const correction1 = spec.correction[first + 1] / spec.divisor;
        const center = sources + along;
        var sums = [2]Fragment{ Fragment.load(center, width), Fragment.load(center + width, width) };
        sums[0].scale(spec.diagonal[first]);
        sums[1].scale(spec.diagonal[first + 1]);
        sums[0].add(fuse, c[0], if (interior) center + width else sources + shifted(along / width, xp[0], width));
        sums[0].add(fuse, c[0], if (interior) center - width else sources + shifted(along / width, xp[1], width));
        // Row x's +(i+2) tap is row x+1's +(i+1) tap, including
        // across the seam. Preserve each row's +d, -d accumulation order.
        inline for (0..fixed_order - 1) |i| {
            Fragment.addShared(&sums, fuse, .{ c[i + 1], c[i] }, if (interior) center + (i + 2) * width else sources + shifted(along / width + 1, xq[2 * i], width));
            sums[0].add(fuse, c[i + 1], if (interior) center - (i + 2) * width else sources + shifted(along / width, xp[2 * i + 3], width));
            sums[1].add(fuse, c[i], if (interior) center - i * width else sources + shifted(along / width + 1, xq[2 * i + 1], width));
        }
        sums[1].add(fuse, c[fixed_order - 1], if (interior) center + (fixed_order + 1) * width else sources + shifted(along / width + 1, xq[fixed_taps - 2], width));
        sums[1].add(fuse, c[fixed_order - 1], if (interior) center - (fixed_order - 1) * width else sources + shifted(along / width + 1, xq[fixed_taps - 1], width));
        inline for (1..3) |axis| {
            for (0..fixed_order) |d| {
                const coefficient = c[axis * (fixed_order + 1) + d];
                const i = (axis - 1) * fixed_taps + 2 * d;
                const plus = self.input + outer[i] + along;
                const minus = self.input + outer[i + 1] + along;
                sums[0].add(fuse, coefficient, plus);
                sums[1].add(fuse, coefficient, plus + width);
                sums[0].add(fuse, coefficient, minus);
                sums[1].add(fuse, coefficient, minus + width);
            }
        }
        sums[0].add(mode == .fused, correction0, center);
        sums[1].add(mode == .fused, correction1, center + width);
        const out = self.output + first * width;
        sums[0].store(out);
        sums[1].store(out + width);
    }

    /// Replicate each per-row multiplier across its panel columns.
    inline fn avxMultiplier(comptime width: usize, comptime start: usize, values: anytype) @Vector(8, f64) {
        if (width >= 8) return @splat(values[start]);
        const mask = comptime blk: {
            var lanes: @Vector(8, i32) = undefined;
            for (0..8) |j| lanes[j] = @intCast(start + j / width);
            break :blk lanes;
        };
        return @shuffle(f64, values, undefined, mask);
    }

    // Interior rows are contiguous for every stencil tap. Hold a block of
    // AVX512 vectors in registers, updating every lane in the specified order.
    fn avxBlock(self: Panel, comptime width: usize, comptime mode: Arithmetic, comptime count: usize, first: usize, x: usize, outer: *const [2 * fixed_taps]usize) void {
        @setFloatMode(.strict);
        const Vec = @Vector(8, f64);
        const fused = mode != .separate;
        const center = self.input + (first + x) * width;
        const out = self.output + (first + x) * width;
        const coef = self.spec.coefficients.ptr;
        const diag = self.spec.diagonal.ptr + first + x;
        const correction = self.spec.correction.ptr + first + x;
        var sums: [count]Vec = undefined;
        inline for (0..count) |i| {
            const at = i * 8 / width;
            const rows = @max(1, 8 / width);
            const d = avxMultiplier(width, 0, @as(@Vector(rows, f64), diag[at..][0..rows].*));
            sums[i] = d * @as(Vec, center[i * 8 ..][0..8].*);
        }
        inline for (1..fixed_order + 1) |d| {
            const c: Vec = @splat(coef[d]);
            const plus = center + d * width;
            const minus = center - d * width;
            inline for (0..count) |i| {
                const pos: Vec = plus[i * 8 ..][0..8].*;
                sums[i] = if (fused) @mulAdd(Vec, c, pos, sums[i]) else c * pos + sums[i];
            }
            inline for (0..count) |i| {
                const neg: Vec = minus[i * 8 ..][0..8].*;
                sums[i] = if (fused) @mulAdd(Vec, c, neg, sums[i]) else c * neg + sums[i];
            }
        }
        inline for (1..3) |axis| {
            inline for (1..fixed_order + 1) |d| {
                const c: Vec = @splat(coef[axis * (fixed_order + 1) + d]);
                const at = (axis - 1) * fixed_taps + 2 * (d - 1);
                const plus = self.input + outer[at] + x * width;
                const minus = self.input + outer[at + 1] + x * width;
                inline for (0..count) |i| {
                    const pos: Vec = plus[i * 8 ..][0..8].*;
                    sums[i] = if (fused) @mulAdd(Vec, c, pos, sums[i]) else c * pos + sums[i];
                }
                inline for (0..count) |i| {
                    const neg: Vec = minus[i * 8 ..][0..8].*;
                    sums[i] = if (fused) @mulAdd(Vec, c, neg, sums[i]) else c * neg + sums[i];
                }
            }
        }
        const rows = count * 8 / width;
        const Div = @Vector(rows, f64);
        const scaled = @as(Div, correction[0..rows].*) / @as(Div, @splat(self.spec.divisor));
        inline for (0..count) |i| {
            const at = i * 8 / width;
            const c = avxMultiplier(width, at, scaled);
            const v: Vec = center[i * 8 ..][0..8].*;
            sums[i] = if (mode == .fused) @mulAdd(Vec, c, v, sums[i]) else c * v + sums[i];
            out[i * 8 ..][0..8].* = sums[i];
        }
    }

    // Edge points are independent dependency chains. Limit the number of
    // fragments to avoid spilling registers as the panel width grows.
    fn avxSeam(self: Panel, comptime width: usize, comptime mode: Arithmetic, comptime right: bool, comptime begin: usize, comptime count: usize, first: usize, outer: *const [2 * fixed_taps]usize) void {
        @setEvalBranchQuota(20000);
        @setFloatMode(.strict);
        const lanes = @min(8, width);
        const Fragment = blocks.Fragment(lanes, width / lanes);
        const fused = mode != .separate;
        const n = self.spec.shape[0];
        const x = if (right) n - fixed_order else 0;
        const first_at = first + x;
        const center = self.input + first_at * width;
        const coeffs = self.spec.coefficients.ptr;
        var acc: [count]Fragment = undefined;
        inline for (begin..begin + count) |i| {
            acc[i - begin] = Fragment.load(center + i * width, width);
            acc[i - begin].scale(self.spec.diagonal.ptr[first_at + i]);
        }
        inline for (1..fixed_order + 1) |d| {
            const c = coeffs[d];
            inline for (begin..begin + count) |i| {
                const at = if (right and i + d >= fixed_order)
                    first + (i + d - fixed_order)
                else
                    first_at + (i + d);
                acc[i - begin].add(fused, c, self.input + at * width);
            }
            inline for (begin..begin + count) |i| {
                const at = if (!right and i < d)
                    first + n - (d - i)
                else
                    first_at + i - d;
                acc[i - begin].add(fused, c, self.input + at * width);
            }
        }
        inline for (1..3) |axis| {
            inline for (0..fixed_taps) |i| {
                const c = coeffs[axis * (fixed_order + 1) + 1 + i / 2];
                const src = self.input + outer[(axis - 1) * fixed_taps + i] + x * width;
                inline for (begin..begin + count) |j| acc[j - begin].add(fused, c, src + j * width);
            }
        }
        const correction = self.spec.correction.ptr + first_at + begin;
        const Div = @Vector(count, f64);
        const scaled = @as(Div, correction[0..count].*) / @as(Div, @splat(self.spec.divisor));
        inline for (begin..begin + count) |i| {
            acc[i - begin].add(mode == .fused, scaled[i - begin], center + i * width);
            acc[i - begin].store(self.output + (first_at + i) * width);
        }
    }

    fn avxSeamApply(self: Panel, comptime width: usize, comptime mode: Arithmetic, comptime right: bool, first: usize, outer: *const [2 * fixed_taps]usize) void {
        const count = if (width <= 8) fixed_order else if (width == 16) 3 else 2;
        inline for (0..fixed_order / count) |block| {
            self.avxSeam(width, mode, right, block * count, count, first, outer);
        }
    }

    fn avxLine(self: Panel, comptime width: usize, comptime mode: Arithmetic, y: usize, z: usize) void {
        const nx = self.spec.shape[0];
        const first = (z * self.spec.shape[1] + y) * nx;
        var outer: [2 * fixed_taps]usize = undefined;
        for ([_]usize{ y, z }, 1..) |coordinate, axis| {
            const offsets = self.spec.offsets[axis].ptr + coordinate * fixed_taps;
            for (0..fixed_taps) |i| {
                const index = (axis - 1) * fixed_taps + i;
                const at = shifted(first, offsets[i], width);
                outer[index] = at;
            }
        }
        const count = 8;
        const block_rows = count * 8 / width;
        const small_count: usize = @max(1, width / 8);
        const small_rows = small_count * 8 / width;
        self.avxSeamApply(width, mode, false, first, &outer);
        var x: usize = fixed_order;
        while (x + block_rows <= nx - fixed_order) : (x += block_rows)
            self.avxBlock(width, mode, count, first, x, &outer);
        // Limit the number of independent short blocks. A one-row tail
        // exposes the full arithmetic dependency chain of the stencil.
        if (width <= 16) {
            const tail_count = 4;
            const tail_rows = tail_count * 8 / width;
            if (x < nx - fixed_order and nx - 2 * fixed_order >= tail_rows) {
                // The final tile may overlap an earlier interior row.
                // Its operation order and exclusive line ownership agree.
                while (x + tail_rows <= nx - fixed_order) : (x += tail_rows)
                    self.avxBlock(width, mode, tail_count, first, x, &outer);
                if (x < nx - fixed_order) {
                    self.avxBlock(width, mode, tail_count, first, nx - fixed_order - tail_rows, &outer);
                    x = nx - fixed_order;
                }
            }
        }
        while (x + small_rows <= nx - fixed_order) : (x += small_rows)
            self.avxBlock(width, mode, small_count, first, x, &outer);
        // Right-align any partial vector. This can only recompute owned
        // interior rows and retains exactly the same operation order.
        if (small_rows > 1 and x < nx - fixed_order)
            self.avxBlock(width, mode, small_count, first, nx - fixed_order - small_rows, &outer);
        self.avxSeamApply(width, mode, true, first, &outer);
    }

    // Adjacent y lines read the same x-aligned neighbors with shifted
    // distances. Reuse their addresses and vector values while each
    // destination retains the original order of its recurrence.
    fn avxPairedBlock(self: Panel, comptime width: usize, comptime mode: Arithmetic, comptime count: usize, firsts: [2]usize, x: usize, outer: *const [2][2 * fixed_taps]usize) void {
        @setEvalBranchQuota(20000);
        @setFloatMode(.strict);
        const Vec = @Vector(8, f64);
        const fused = mode != .separate;
        const centers = [2][*]const f64{
            self.input + (firsts[0] + x) * width,
            self.input + (firsts[1] + x) * width,
        };
        const coef = self.spec.coefficients.ptr;
        var sums: [2][count]Vec = undefined;
        inline for (0..2) |j| {
            const diag = self.spec.diagonal.ptr + firsts[j] + x;
            const center = centers[j];
            inline for (0..count) |i| {
                sums[j][i] = @as(Vec, @splat(diag[i * 8 / width])) * @as(Vec, center[i * 8 ..][0..8].*);
            }
            inline for (1..fixed_order + 1) |d| {
                const c: Vec = @splat(coef[d]);
                avxAdd(fused, count, &sums[j], c, center + d * width);
                avxAdd(fused, count, &sums[j], c, center - d * width);
            }
        }
        inline for (1..3) |axis| {
            inline for (1..fixed_order + 1) |d| {
                const c: Vec = @splat(coef[axis * (fixed_order + 1) + d]);
                const at = (axis - 1) * fixed_taps + 2 * (d - 1);
                const plus0 = self.input + outer[0][at] + x * width;
                const minus0 = self.input + outer[0][at + 1] + x * width;
                const plus1 = if (axis == 1 and d != fixed_order)
                    self.input + outer[0][at + 2] + x * width
                else
                    self.input + outer[1][at] + x * width;
                const minus1 = if (axis == 1)
                    (if (d == 1) centers[0] else self.input + outer[0][at - 1] + x * width)
                else
                    self.input + outer[1][at + 1] + x * width;
                avxAdd(fused, count, &sums[0], c, plus0);
                avxAdd(fused, count, &sums[0], c, minus0);
                avxAdd(fused, count, &sums[1], c, plus1);
                avxAdd(fused, count, &sums[1], c, minus1);
            }
        }
        inline for (0..2) |j| {
            const center = centers[j];
            const first = firsts[j] + x;
            const out = self.output + first * width;
            const correction = self.spec.correction.ptr + first;
            const rows = count * 8 / width;
            const Div = @Vector(rows, f64);
            const scaled = @as(Div, correction[0..rows].*) / @as(Div, @splat(self.spec.divisor));
            inline for (0..count) |i| {
                const c: Vec = @splat(scaled[i * 8 / width]);
                const v: Vec = center[i * 8 ..][0..8].*;
                sums[j][i] = if (mode == .fused) @mulAdd(Vec, c, v, sums[j][i]) else c * v + sums[j][i];
                out[i * 8 ..][0..8].* = sums[j][i];
            }
        }
    }

    inline fn avxAdd(comptime fused: bool, comptime count: usize, sums: *[count]@Vector(8, f64), c: @Vector(8, f64), source: [*]const f64) void {
        @setFloatMode(.strict);
        inline for (0..count) |i| {
            const v: @Vector(8, f64) = source[i * 8 ..][0..8].*;
            sums[i] = if (fused) @mulAdd(@Vector(8, f64), c, v, sums[i]) else c * v + sums[i];
        }
    }

    fn avxPairedLine(self: Panel, comptime width: usize, comptime mode: Arithmetic, y: usize, z: usize) void {
        const nx = self.spec.shape[0];
        const ny = self.spec.shape[1];
        const firsts = [2]usize{ (z * ny + y) * nx, (z * ny + y + 1) * nx };
        var outer: [2][2 * fixed_taps]usize = undefined;
        for (firsts, &outer, 0..) |first, *line_outer, j| {
            for ([_]usize{ y + j, z }, 1..) |coordinate, axis| {
                const offsets = self.spec.offsets[axis].ptr + coordinate * fixed_taps;
                for (0..fixed_taps) |i| {
                    const index = (axis - 1) * fixed_taps + i;
                    line_outer[index] = shifted(first, offsets[i], width);
                }
            }
            self.avxSeamApply(width, mode, false, first, line_outer);
        }
        const count = 4;
        const block_rows = count * 8 / width;
        const end = nx - fixed_order;
        var x: usize = fixed_order;
        while (x + block_rows <= end) : (x += block_rows)
            self.avxPairedBlock(width, mode, count, firsts, x, &outer);
        // The pair path only selects lines with a full interior block.
        if (x < end)
            self.avxPairedBlock(width, mode, count, firsts, end - block_rows, &outer);
        for (firsts, &outer) |first, *line_outer| self.avxSeamApply(width, mode, true, first, line_outer);
    }

    fn applyStrips(self: Panel, comptime width: usize, comptime mode: Arithmetic, spans: *StripSpans) void {
        const ny = self.spec.shape[1];
        while (spans.next()) |span| {
            const z = span.begin / ny;
            var y = span.begin % ny;
            const stop = y + span.end - span.begin;
            if ((width == 8 or width == 16) and self.spec.shape[0] >= 2 * fixed_order + 4 * 8 / width) {
                while (y + 2 <= stop) : (y += 2)
                    self.avxPairedLine(width, mode, y, z);
            }
            for (y..stop) |line_y| self.avxLine(width, mode, line_y, z);
        }
    }

    fn avxLineApply(self: Panel, comptime width: usize, comptime mode: Arithmetic, region: Region) void {
        var y0 = region.y0;
        while (y0 < region.y1) {
            const y1 = y0 + @min(region.y1 - y0, 8);
            var z0 = region.z0;
            while (z0 < region.z1) {
                const z1 = z0 + @min(region.z1 - z0, 4);
                for (y0..y1) |y| {
                    for (z0..z1) |z| self.avxLine(width, mode, y, z);
                }
                z0 = z1;
            }
            y0 = y1;
        }
    }

    const LineKernel = union(enum) {
        generic,
        x86_blocks: usize,
        neon_pair: usize,
    };

    fn apply(self: Panel, comptime mode: Arithmetic, comptime kernel: LineKernel, region: Region) void {
        @setFloatMode(.strict);
        const vectors: ?usize = if (kernel == .x86_blocks) kernel.x86_blocks else null;
        var heads: XHeads = undefined;
        if (vectors != null) {
            // Positions within the x line repeat for every y/z coordinate.
            const width = self.width;
            for (heads[0..self.spec.shape[0]], 0..) |*line_heads, x| {
                for (line_heads, self.spec.offsets[0][x * fixed_taps ..][0..fixed_taps]) |*at, offset|
                    at.* = shifted(x, offset, width);
            }
        }
        // Interleave short x lines across nearby y rows and z planes.
        const tile = vectors != null or ((apple_neon or x86_fma) and self.spec.order >= 4 and
            self.spec.shape[0] * self.width <= short_line);
        const y_step = if (tile) 4 else region.y1 - region.y0;
        const z_step = if (tile) 8 else region.z1 - region.z0;
        var z0 = region.z0;
        while (z0 < region.z1) {
            const z1 = z0 + @min(region.z1 - z0, z_step);
            var y0 = region.y0;
            while (y0 < region.y1) {
                const y1 = y0 + @min(region.y1 - y0, y_step);
                for (z0..z1) |z| {
                    for (y0..y1) |y| {
                        if (kernel == .neon_pair)
                            self.neonLine(kernel.neon_pair, mode, y, z)
                        else
                            self.line(mode, vectors, &heads, y, z);
                    }
                }
                y0 = y1;
            }
            z0 = z1;
        }
    }
};

test "order six panels preserve arithmetic and partition limits across periodic seams" {
    const allocator = std.testing.allocator;
    // Include the boundary of the interior path, an odd x length, and
    // production grid lengths. A short y/z axis repeats periodic neighbors.
    for ([_]usize{ 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 27, 28, 29, 43, 44, 45, 52, 65, 75, 76, 77, 96, 97, 104, 130, 192, 193 }) |nx| {
        const ny: usize = if (nx == 52) 11 else 5;
        const shape = [3]usize{ nx, ny, 3 };
        const rows = nx * ny * 3;
        var offset_storage: [3][193 * 12]i64 = undefined;
        var offsets: [3][]const i64 = undefined;
        var stride: usize = 1;
        for (shape, 0..) |dim, axis| {
            const values = offset_storage[axis][0 .. dim * 12];
            for (0..dim) |i| {
                for (1..7) |d| {
                    const pos = (i + d) % dim;
                    const neg = (i + dim - d % dim) % dim;
                    const p = @as(i64, @intCast(pos)) - @as(i64, @intCast(i));
                    const m = @as(i64, @intCast(neg)) - @as(i64, @intCast(i));
                    values[i * 12 + 2 * (d - 1)] = p * @as(i64, @intCast(stride));
                    values[i * 12 + 2 * (d - 1) + 1] = m * @as(i64, @intCast(stride));
                }
            }
            offsets[axis] = values;
            stride *= dim;
        }
        const diagonal = try allocator.alloc(f64, rows);
        defer allocator.free(diagonal);
        const correction = try allocator.alloc(f64, rows);
        defer allocator.free(correction);
        for (diagonal, correction, 0..) |*d, *c, i| {
            d.* = @as(f64, @floatFromInt((i * 31) % 149)) / 139.7;
            c.* = @as(f64, @floatFromInt((i * 17) % 83)) / 97.9;
        }
        var coefficients: [21]f64 = undefined;
        // Distinct weights also detect swapped axes.
        for (&coefficients, 0..) |*value, i| value.* = @as(f64, @floatFromInt(i)) / 21.13 - 0.314;
        const spec = Spec{ .shape = shape, .order = 6, .offsets = offsets, .diagonal = diagonal, .coefficients = &coefficients, .correction = correction, .divisor = 7.7182 };
        for ([_]usize{ 1, 2, 4, 8, 16, 32 }) |width| {
            const input = try allocator.alloc(f64, rows * width);
            defer allocator.free(input);
            const output = try allocator.alloc(f64, rows * width);
            defer allocator.free(output);
            for (input, 0..) |*value, i| value.* = @as(f64, @floatFromInt((i * 151) % 189)) - 91.22;
            try validate(spec, width, input, output);
            for ([_]Arithmetic{ .separate, .fused_neighbors, .fused }) |mode| {
                // The scalar reference computes the indices independently.
                @setFloatMode(.strict);
                @memset(output, -919.7);
                // Start and end within a plane, cross whole planes, and
                // leave guard rows untouched before and after the span.
                applyValidated(spec, width, input, output, mode, 1, 3);
                applyValidated(spec, width, input, output, mode, 3, 14);
                for (0..rows) |row| {
                    const coordinate = [3]usize{ row % nx, row / nx % ny, row / (nx * ny) };
                    for (0..width) |lane| {
                        const at = row * width + lane;
                        var expected: f64 = -919.7;
                        if (row / nx >= 1 and row / nx < 14) {
                            expected = input[at] * diagonal[row];
                            var step: usize = 1;
                            for (shape, coordinate, 0..) |dim, coord, axis| {
                                const origin = row - coord * step;
                                for (1..7) |d| {
                                    const coefficient = coefficients[axis * 7 + d];
                                    for ([_]usize{ (coord + d) % dim, (coord + dim - d % dim) % dim }) |point| {
                                        const value = input[(origin + point * step) * width + lane];
                                        expected = if (mode == .separate) coefficient * value + expected else @mulAdd(f64, coefficient, value, expected);
                                    }
                                }
                                step *= dim;
                            }
                            const c = correction[row] / spec.divisor;
                            expected = if (mode == .fused) @mulAdd(f64, c, input[at], expected) else c * input[at] + expected;
                        }
                        try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(output[at])));
                    }
                }
                if (nx == 52) {
                    applyValidated(spec, width, input, output, mode, 0, ny * 3);
                    const reference = try allocator.dupe(f64, output);
                    defer allocator.free(reference);
                    @memset(output, -919.7);
                    applyStripValidated(spec, width, input, output, mode, 0, 7);
                    applyStripValidated(spec, width, input, output, mode, 7, 18);
                    applyStripValidated(spec, width, input, output, mode, 18, ny * 3);
                    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(reference), std.mem.sliceAsBytes(output));
                }
            }
        }
    }
}

test "strip-major task spans cover arbitrary partitions without overlap" {
    var hits: [17 * 7]u8 = undefined;
    for (1..18) |ny| {
        for (1..8) |nz| {
            const spec: Spec = .{ .shape = .{ 52, ny, nz }, .order = 6, .offsets = undefined, .diagonal = &.{}, .coefficients = &.{}, .correction = &.{}, .divisor = 1 };
            const total = ny * nz;
            for ([_]usize{ 1, 2, 4, 8, 16, 32 }) |width| {
                for (1..total + 1) |chunk| {
                    @memset(hits[0..total], 0);
                    var begin: usize = 0;
                    while (begin < total) {
                        const end = @min(begin + chunk, total);
                        var it = stripSpans(spec, width, begin, end);
                        var count: usize = 0;
                        while (it.next()) |span| {
                            try std.testing.expect(span.begin < span.end and span.end <= total);
                            if (it.strip_major)
                                try std.testing.expectEqual(span.begin / ny, (span.end - 1) / ny);
                            for (hits[span.begin..span.end]) |*hit| hit.* += 1;
                            count += span.end - span.begin;
                        }
                        try std.testing.expectEqual(end - begin, count);
                        begin = end;
                    }
                    for (hits[0..total]) |hit| try std.testing.expectEqual(@as(u8, 1), hit);
                }
            }
        }
    }
}

test "strip width limits halo bytes for wide and rectangular grids" {
    const shapes = [_][3]usize{
        .{ 52, 52, 52 },    .{ 104, 104, 104 },
        .{ 130, 130, 130 }, .{ 260, 37, 55 },
        .{ 260, 5, 3 },     .{ 128, 64, 32 },
    };
    const expected = [_][4]usize{
        .{ 8, 8, 8, 8 }, .{ 8, 8, 8, 4 },
        .{ 8, 8, 4, 2 }, .{ 8, 4, 2, 1 },
        .{ 8, 8, 8, 8 }, .{ 8, 8, 4, 2 },
    };
    for (shapes, expected) |shape, widths| {
        const spec: Spec = .{
            .shape = shape,
            .order = 6,
            .offsets = .{ &.{}, &.{}, &.{} },
            .diagonal = &.{},
            .coefficients = &.{},
            .correction = &.{},
            .divisor = 1,
        };
        for ([_]usize{ 4, 8, 16, 32 }, widths) |width, want|
            try std.testing.expectEqual(want, stripWidth(spec, width));
    }
}

test "strip iterator seeks directly to high work offsets" {
    // Many strips make an initial scan prohibitively expensive. Check the
    // cursor state before next(), including the boundary between sizes
    // base+1 and base and the case with no wider strips.
    for ([_]usize{ 1_000_000, 1_000_003 }) |ny| {
        const nz = 5;
        const spec: Spec = .{
            .shape = .{ 52, ny, nz },
            .order = 6,
            .offsets = .{ &.{}, &.{}, &.{} },
            .diagonal = &.{},
            .coefficients = &.{},
            .correction = &.{},
            .divisor = 1,
        };
        const width = 8;
        const desired = stripWidth(spec, width);
        const strips = 1 + (ny - 1) / desired;
        const base = ny / strips;
        const extra = ny % strips;
        const threshold = extra * (base + 1) * nz;
        const total = ny * nz;
        for ([_]usize{ 0, threshold -| 1, threshold, total - 1 }) |begin| {
            if (begin >= total) continue;
            var it = stripSpans(spec, width, begin, begin + 1);
            if (it.strip_major) {
                const size = it.base + @as(usize, @intFromBool(it.strip < it.extra));
                try std.testing.expect(it.first <= begin and begin - it.first < size * nz);
                try std.testing.expectEqual(it.y0 * nz, it.first);
                if (begin == total - 1)
                    try std.testing.expectEqual(strips - 1, it.strip);
                if (extra != 0 and begin == threshold - 1)
                    try std.testing.expectEqual(extra - 1, it.strip);
                if (begin == threshold)
                    try std.testing.expectEqual(extra, it.strip);
                const local = begin - it.first;
                const at = local / size * ny + it.y0 + local % size;
                const span = it.next().?;
                try std.testing.expectEqual(at, span.begin);
                try std.testing.expectEqual(at + 1, span.end);
            } else {
                const span = it.next().?;
                try std.testing.expectEqual(begin, span.begin);
                try std.testing.expectEqual(begin + 1, span.end);
            }
            try std.testing.expect(it.next() == null);
        }
    }

    // The valid extent can approach usize's maximum. Seeking a one-line
    // strip must not form a product for an imaginary wider strip or scan.
    const nz = 3;
    const ny = std.math.maxInt(usize) / nz;
    const spec: Spec = .{
        .shape = .{ 4096, ny, nz },
        .order = 6,
        .offsets = .{ &.{}, &.{}, &.{} },
        .diagonal = &.{},
        .coefficients = &.{},
        .correction = &.{},
        .divisor = 1,
    };
    const end = ny * nz;
    var it = stripSpans(spec, 32, end - 1, end);
    if (it.strip_major) {
        try std.testing.expectEqual(ny - 1, it.strip);
        try std.testing.expectEqual((ny - 1) * nz, it.first);
    }
    const last = it.next().?;
    try std.testing.expectEqual(end - 1, last.begin);
    try std.testing.expectEqual(end, last.end);
    try std.testing.expect(it.next() == null);

    var invalid = spec;
    invalid.shape[1] = std.math.maxInt(usize);
    var empty = stripSpans(invalid, 32, 1, 2);
    try std.testing.expect(empty.next() == null);
}
