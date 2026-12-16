// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered three-axis periodic stencil over packed f64 rows (x fastest).
//! The caller owns the geometry, storage and scheduling.
const std = @import("std");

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
    if (arithmetic == .separate) {
        apply(false, false, spec, width, input.ptr, output.ptr, first_y, last_y);
    } else {
        apply(true, arithmetic == .fused, spec, width, input.ptr, output.ptr, first_y, last_y);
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

fn apply(comptime fuse_neighbors: bool, fuse_correction: bool, spec: Spec, width: usize, input_data: [*]const f64, output_data: [*]f64, first_y: usize, last_y: usize) void {
    @setFloatMode(.strict);
    const nx = spec.shape[0];
    const plane = nx * spec.shape[1];
    const taps = 2 * spec.order;
    const coeffs = spec.coefficients.ptr;
    for (0..spec.shape[2]) |z| {
        for (first_y..last_y) |y| {
            const first_row = z * plane + y * nx;
            var line_neighbors: [4 * max_order]Neighbor = undefined;
            for ([_]usize{ y, z }, 1..) |coordinate, axis| {
                const offsets = spec.offsets[axis].ptr + coordinate * taps;
                for (0..taps) |i| {
                    line_neighbors[(axis - 1) * taps + i] = .{
                        .line_start = shifted(first_row, offsets[i], width),
                        .coefficient = coeffs[axis * (spec.order + 1) + 1 + i / 2],
                    };
                }
            }
            const neighbors = line_neighbors[0 .. 2 * taps];
            for (0..nx) |x| {
                const index = first_row + x;
                blocks.visit(.stencil, width, LineRow(fuse_neighbors){
                    .input = input_data,
                    .output = output_data,
                    .width = width,
                    .index = index,
                    .fuse_correction = fuse_correction,
                    .along_line = x * width,
                    .diagonal = spec.diagonal[index],
                    .x_coeffs = coeffs + 1,
                    .x_offsets = spec.offsets[0].ptr[x * taps ..][0..taps],
                    .neighbors = neighbors,
                    .correction = spec.correction[index] / spec.divisor,
                });
            }
        }
    }
}
