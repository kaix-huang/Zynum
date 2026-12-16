// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered three-axis periodic stencil over packed f64 rows (x fastest).
//! The caller owns the geometry, storage and scheduling.
const std = @import("std");
const cpu = @import("builtin").target.cpu;
const x86_fma = cpu.arch == .x86_64 and std.Target.x86.featureSetHas(cpu.features, .fma);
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

/// Applies a validated spec over all z and y in [first_y, last_y). Validate
/// once with the full slices and keep all read data immutable. Concurrent
/// callers must use disjoint y ranges and keep the full output storage live.
pub fn applyValidated(spec: Spec, width: usize, input: []const f64, output: []f64, arithmetic: Arithmetic, first_y: usize, last_y: usize) void {
    if (first_y >= last_y or last_y > spec.shape[1]) return;
    const panel = Panel{
        .spec = spec,
        .width = width,
        .input = input.ptr,
        .output = output.ptr,
        .fuse_correction = arithmetic == .fused,
    };
    // Specialize both the register count and the rounding policy once
    // per y partition. Testing the final contraction inside the hot row
    // loop costs throughput on AVX-512.
    if (x86_fma and spec.order == fixed_order and
        spec.shape[0] <= max_tile_x and spec.shape[0] * width <= short_line and width >= vector_lanes)
    {
        switch (1 + (width - 1) / vector_lanes) {
            inline 1...12 => |count| switch (arithmetic) {
                inline else => |mode| return panel.apply(mode, count, first_y, last_y),
            },
            else => {},
        }
    }
    // The general row path shares its neighbor loop and takes the final
    // correction policy from the panel, including for fused_neighbors.
    if (arithmetic == .separate) {
        panel.apply(.separate, null, first_y, last_y);
    } else {
        panel.apply(.fused, null, first_y, last_y);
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

    fn apply(self: Panel, comptime mode: Arithmetic, comptime vectors: ?usize, first_y: usize, last_y: usize) void {
        @setFloatMode(.strict);
        var heads: XHeads = undefined;
        if (vectors != null) {
            // Positions within the x line repeat for every y/z coordinate.
            const width = self.width;
            for (heads[0..self.spec.shape[0]], 0..) |*line_heads, x| {
                for (line_heads, self.spec.offsets[0][x * fixed_taps ..][0..fixed_taps]) |*at, offset|
                    at.* = shifted(x, offset, width);
            }
        }
        const nz = self.spec.shape[2];
        // Interleave short x lines across nearby y rows and z planes.
        const tile = vectors != null or ((apple_neon or x86_fma) and self.spec.order >= 4 and
            self.spec.shape[0] * self.width <= short_line);
        const y_step = if (tile) 4 else last_y - first_y;
        const z_step = if (tile) 8 else nz;
        var z0: usize = 0;
        while (z0 < nz) {
            const z1 = z0 + @min(nz - z0, z_step);
            var y0 = first_y;
            while (y0 < last_y) {
                const y1 = y0 + @min(last_y - y0, y_step);
                for (z0..z1) |z| {
                    for (y0..y1) |y| self.line(mode, vectors, &heads, y, z);
                }
                y0 = y1;
            }
            z0 = z1;
        }
    }
};
