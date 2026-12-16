// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Direct, serial, binary64 solve of the periodic seven-point operator.
//! A real Hartley basis diagonalizes each symmetric periodic difference.
//! Two independent real lines share one complex FFT. The second pass uses
//! the same transform because H H = n I. The zero mode sets the mean gauge.
const std = @import("std");
const execution = @import("zynum-execution");
const native = @import("../fft/native.zig");
const hartley_axis = @import("../fft/hartley_axis.zig");
const storage = @import("../numerics/storage.zig");
const floating_point = @import("../numerics/floating_point.zig");
const requireGradualUnderflow = floating_point.requireGradualUnderflow;
const stencil = @import("periodic_laplacian.zig");
const C = @import("../blas/types.zig").ComplexF64;
const Transform = native.Plan(C);
const column_width = native.columnWidth(C);
const bounds = std.math.maxInt(isize);

const Sum = struct {
    value: f64 = 0,
    correction: f64 = 0,

    fn add(self: *Sum, x: f64) void {
        const s = self.value + x;
        const value_is_larger = @abs(self.value) >= @abs(x);
        const large = if (value_is_larger) self.value else x;
        const small = if (value_is_larger) x else self.value;
        self.correction += (large - s) + small;
        self.value = s;
    }
};

// A cell defect has at most ten terms. Each weight times a binary64
// grid value has at most 106 significant bits and fits exactly in f128.
// A non-overlapping expansion retains small terms through cancellation,
// even when two directions differ by more than 113 bits. Subtracting one
// complete cell defect from another takes at most twenty components.
const Defect = struct {
    parts: [20]f128 = undefined,
    len: usize = 0,

    fn add(self: *Defect, term: f128) void {
        var x = term;
        var count: usize = 0;
        for (self.parts[0..self.len]) |part| {
            var y = part;
            if (@abs(x) < @abs(y)) std.mem.swap(f128, &x, &y);
            const sum = x + y;
            // FastTwoSum, with |x| >= |y|. No finite binary64 product
            // can overflow or underflow the binary128 accumulator.
            const low = y - (sum - x);
            if (low != 0) {
                self.parts[count] = low;
                count += 1;
            }
            x = sum;
        }
        if (x != 0) {
            self.parts[count] = x;
            count += 1;
        }
        self.len = count;
    }

    inline fn addAxis(self: *Defect, weight: f128, value: f128, left: f64, right: f64) void {
        self.add(2 * weight * value);
        self.add(-weight * left);
        self.add(-weight * right);
    }

    fn difference(self: *Defect, origin: *const Defect) f128 {
        for (origin.parts[0..origin.len]) |part| self.add(-part);
        var result: f128 = 0;
        for (self.parts[0..self.len]) |part| result += part;
        return result;
    }
};

const LinearDefect = struct {
    value: f128 = 0,

    inline fn add(self: *LinearDefect, term: f128) void {
        self.value += term;
    }

    inline fn addAxis(self: *LinearDefect, weight: f128, value: f128, left: f64, right: f64) void {
        // The range check also covers this grouping. Removing the nonzero
        // weight cannot increase the exponent span of the grid sum.
        self.add(weight * (2 * value - left - right));
    }

    inline fn difference(self: *LinearDefect, origin: *const LinearDefect) f128 {
        const value = self.value - origin.value;
        // The expansion discards zero components and starts from +0.
        return if (value == 0) 0 else value;
    }
};

const Exponents = struct {
    quantum: i32 = std.math.maxInt(i32),
    limit: i32 = std.math.minInt(i32),

    inline fn include(self: *Exponents, lowest: i32, highest: i32) void {
        self.quantum = @min(self.quantum, lowest);
        self.limit = @max(self.limit, highest);
    }

    inline fn add(self: *Exponents, value: f64) bool {
        const raw = @as(u64, @bitCast(value)) & 0x7fff_ffff_ffff_ffff;
        if (raw == 0) return true;
        const exponent: u11 = @intCast(raw >> 52);
        if (exponent == 0x7ff) return false;
        const fraction = raw & 0x000f_ffff_ffff_ffff;
        const significand = fraction | if (exponent == 0) @as(u64, 0) else 0x0010_0000_0000_0000;
        const least_bit: i32 = @intCast(@ctz(significand));
        if (exponent == 0) {
            self.include(-1074 + least_bit, -1021);
        } else {
            const unbiased = @as(i32, exponent) - 1023;
            self.include(unbiased - 52 + least_bit, unbiased + 1);
        }
        return true;
    }

    noinline fn measure(values: []const f64) ?Exponents {
        var range = Exponents{};
        for (values) |value| if (!range.add(value)) return null;
        return range;
    }

    inline fn nonzero(self: Exponents) bool {
        return self.quantum <= self.limit;
    }
};

fn canUseLinearDefect(shape: [3]usize, weights: [3]f64, grid: []const f64, rhs: []const f64) bool {
    const grid_range = Exponents.measure(grid) orelse return false;
    var terms = Exponents.measure(rhs) orelse return false;
    if (grid_range.nonzero()) {
        for (shape, weights) |n, weight| {
            if (n <= 1) continue;
            var scale = Exponents{};
            if (!scale.add(weight)) return false;
            // The doubled diagonal term can add one upper exponent bit,
            // while its quantum is no coarser than needed for either neighbor.
            terms.include(grid_range.quantum + scale.quantum, grid_range.limit + scale.limit + 1);
        }
    }

    // Each term is an integer multiple of 2^quantum with magnitude
    // below 2^limit. Any partial sum of the two cell defects has at
    // most 20 terms, requiring at most five more bits. If these fit
    // the binary128 significand, every accumulation and subtraction
    // is exact and the expansion yields the same scalar difference.
    return !terms.nonzero() or terms.limit - terms.quantum + 5 <= 113;
}

// Only the external report rounds the mean to one f64. Keep the low part
// through both projection and verification. This is important for a small
// variation on top of a large DC offset.
const Center = struct {
    high: f64,
    low: f64,

    inline fn project(self: Center, x: f64) f64 {
        return (x - self.high) - self.low;
    }
};

const Mean = struct {
    first: f64,
    sum: Sum = .{},
    constant: bool = true,

    inline fn add(self: *Mean, x: f64) void {
        self.constant = self.constant and x == self.first;
        self.sum.add(x);
    }

    fn finish(self: Mean, values: []const f64) error{NonFiniteResult}!Center {
        // An exact constant must not acquire a remainder during projection.
        if (self.constant and std.math.isFinite(self.first)) return .{ .high = self.first, .low = 0 };
        const total: f128 = if (std.math.isFinite(self.sum.value) and std.math.isFinite(self.sum.correction))
            @as(f128, self.sum.value) + self.sum.correction
        else total: {
            var wide: f128 = 0;
            for (values) |x| wide += x;
            break :total wide;
        };
        const center = total / @as(f128, @floatFromInt(values.len));
        const high: f64 = @floatCast(center);
        if (!std.math.isFinite(high)) return error.NonFiniteResult;
        return .{ .high = high, .low = @floatCast(center - high) };
    }
};

fn mean(comptime check_input: bool, values: []const f64) error{ NonFiniteInput, NonFiniteResult }!Center {
    var accumulator: Mean = .{ .first = values[0] };
    var index: usize = 0;
    // Keep testing equality only until the first different value.
    while (index < values.len and accumulator.constant) {
        const x = values[index];
        if (check_input and !std.math.isFinite(x)) return error.NonFiniteInput;
        accumulator.add(x);
        index += 1;
    }
    for (values[index..]) |x| {
        if (check_input and !std.math.isFinite(x)) return error.NonFiniteInput;
        accumulator.sum.add(x);
    }
    return accumulator.finish(values);
}

fn recenter(values: []f64, gauge: Center) error{NonFiniteResult}!Center {
    var accumulator: Mean = .{ .first = gauge.project(values[0]) };
    var index: usize = 0;
    while (index < values.len and accumulator.constant) {
        values[index] = gauge.project(values[index]);
        accumulator.add(values[index]);
        index += 1;
    }
    for (values[index..]) |*v| {
        v.* = gauge.project(v.*);
        accumulator.sum.add(v.*);
    }
    return accumulator.finish(values);
}

// Scaled sum of squares keeps small residuals measurable and does not square
// a large unscaled sample. Non-finite data is always a numerical failure.
const Norm = struct {
    scale: f64 = 0,
    squares: f64 = 0,

    fn add(self: *Norm, x: f64) error{NonFiniteResult}!void {
        const mag = @abs(x);
        if (!std.math.isFinite(mag)) return error.NonFiniteResult;
        if (mag == 0) return;
        if (mag > self.scale) {
            const ratio = self.scale / mag;
            self.squares = 1 + self.squares * ratio * ratio;
            self.scale = mag;
        } else {
            const ratio = mag / self.scale;
            self.squares += ratio * ratio;
        }
    }

    fn addPair(self: *Norm, values: ResidualPair) error{NonFiniteResult}!void {
        const magnitudes = @abs(values);
        const scale: ResidualPair = @splat(self.scale);
        if (self.scale != 0 and @reduce(.And, magnitudes <= scale)) {
            const ratios = magnitudes / scale;
            const squares = ratios * ratios;
            // The norm's summation remains in increasing grid order.
            self.squares += squares[0];
            self.squares += squares[1];
        } else {
            try self.add(values[0]);
            try self.add(values[1]);
        }
    }

    fn finish(self: Norm) error{NonFiniteResult}!f64 {
        const result = self.scale * @sqrt(self.squares);
        if (!std.math.isFinite(result)) return error.NonFiniteResult;
        return result;
    }
};

const ResidualPair = @Vector(2, f64);

inline fn loadPair(row: []const f64, z: usize) ResidualPair {
    return row[z..][0..2].*;
}

fn disjoint(ranges: []const storage.ByteRange) error{AliasingNotAllowed}!void {
    for (ranges, 0..) |a, i| {
        for (ranges[0..i]) |b| if (storage.overlaps(a, b)) return error.AliasingNotAllowed;
    }
}

fn checkWeights(h: [3]f64) !void {
    for (h) |w| if (!std.math.isFinite(w) or w <= 0) return error.InvalidCoefficient;
}

/// All quantities refer to a contiguous [nx, ny, nz] grid with z varying
/// fastest. The plan borrows the initialized tables. Keep the shape, spacing
/// and tables immutable until all synchronous uses of the plan have ended.
pub const Plan = struct {
    shape: [3]usize,
    inv_h2: [3]f64,
    roots: []const C,
    inverse: []const f64,

    pub const Requirements = struct {
        points: usize,
        /// Persistent ComplexF64 and f64 elements respectively.
        table_elements: usize,
        multiplier_elements: usize,
        /// Per-call f64 and ComplexF64 elements respectively.
        grid_elements: usize,
        line_elements: usize,
    };
    pub const Workspace = struct { grid: []f64, lines: []C };
    pub const Tolerance = struct { absolute_l2: f64, relative: f64 };
    pub const Report = struct {
        status: enum { converged, residual_rejected },
        rhs_mean: f64,
        projected_rhs_l2: f64,
        solution_mean: f64,
        residual_l2: f64,
        tolerance_l2: f64,
    };

    /// No padding is required. Each axis must be positive and have no
    /// prime factor larger than 13. A singleton axis is allowed.
    pub fn requirements(shape: [3]usize) !Requirements {
        var points: usize = 1;
        var tables: usize = 0;
        var longest: usize = 1;
        for (shape) |n| {
            tables = std.math.add(usize, tables, try Transform.tableLength(n)) catch return error.SizeOverflow;
            points = std.math.mul(usize, points, n) catch return error.SizeOverflow;
            longest = @max(longest, n);
        }
        if (points > bounds / @sizeOf(f64) or tables > bounds / @sizeOf(C) or
            longest > bounds / (2 * @sizeOf(C))) return error.SizeOverflow;
        // Only axes with enough adjacent real columns can use the wider
        // batch. A 1-D grid still needs just the two scalar FFT lines.
        var line_elements = 2 * longest;
        var stride = points;
        for (shape) |n| {
            stride /= n;
            if (n > 1 and stride >= 2 * column_width) {
                if (n > bounds / (@sizeOf(C) * column_width)) return error.SizeOverflow;
                line_elements = @max(line_elements, column_width * n);
            }
        }
        return .{ .points = points, .table_elements = tables, .multiplier_elements = points, .grid_elements = points, .line_elements = line_elements };
    }

    /// inv_h2 contains the three positive inverse squared spacings. Table
    /// prefixes may change on construction failure. Excess elements are not
    /// used. No external numerical library, allocation or plan cache is used.
    pub fn init(shape: [3]usize, inv_h2: [3]f64, tables: []C, multipliers: []f64) !Plan {
        const s = try requirements(shape);
        try requireGradualUnderflow();
        try checkWeights(inv_h2);
        if (tables.len < s.table_elements or multipliers.len < s.points) return error.BufferTooSmall;
        try disjoint(&.{ try native.bytes(C, tables), try native.bytes(f64, multipliers) });
        const roots = tables[0..s.table_elements];
        const diagonal = multipliers[0..s.points];
        @memset(diagonal, 0);
        var offset: usize = 0;
        var stride = s.points;
        for (shape, inv_h2) |n, weight| {
            _ = try Transform.init(n, roots[offset..]);
            offset += n - 1;
            stride /= n;
            for (1..n) |k| {
                const angle = std.math.pi * @as(f64, @floatFromInt(@min(k, n - k))) / @as(f64, @floatFromInt(n));
                const sine = @sin(angle);
                const lambda = weight * (4 * sine * sine);
                if (!std.math.isFinite(lambda) or lambda == 0) return error.InvalidCoefficient;
                var base = k * stride;
                while (base < s.points) : (base += n * stride) {
                    for (diagonal[base..][0..stride]) |*v| v.* += lambda;
                }
            }
        }
        const scale = 1.0 / @as(f64, @floatFromInt(s.points));
        for (diagonal[1..]) |*v| {
            v.* = scale / v.*;
            if (!std.math.isFinite(v.*) or v.* == 0) return error.InvalidCoefficient;
        }
        return .{ .shape = shape, .inv_h2 = inv_h2, .roots = roots, .inverse = diagonal };
    }

    /// Solve -L u = rhs - mean(rhs), with mean(u) = 0 to working precision.
    /// The direct transform is followed by a real-space residual check,
    /// independent of the Fourier multipliers. Only a converged call publishes
    /// output. The buffers, plan storage and context must be pairwise disjoint.
    /// Flushing small values can erase the projected RHS or residual.
    /// The calling thread must retain gradual underflow throughout the call.
    pub fn solve(self: *const Plan, context: *execution.Context, rhs: []const f64, output: []f64, workspace: Workspace, tolerance: Tolerance) !Report {
        const s = try requirements(self.shape);
        try requireGradualUnderflow();
        try checkWeights(self.inv_h2);
        if (!std.math.isFinite(tolerance.absolute_l2) or tolerance.absolute_l2 < 0 or
            !std.math.isFinite(tolerance.relative) or tolerance.relative < 0) return error.InvalidTolerance;
        if (self.roots.len != s.table_elements or self.inverse.len != s.points) return error.InvalidPlan;
        if (rhs.len < s.points or output.len < s.points or workspace.grid.len < s.grid_elements or
            workspace.lines.len < s.line_elements) return error.BufferTooSmall;
        try disjoint(&.{
            try native.bytes(f64, rhs),                                              try native.bytes(f64, output),
            try native.bytes(f64, workspace.grid),                                   try native.bytes(C, workspace.lines),
            try native.bytes(C, self.roots),                                         try native.bytes(f64, self.inverse),
            try storage.byteRange(@intFromPtr(context), @sizeOf(execution.Context)), try storage.byteRange(@intFromPtr(self), @sizeOf(Plan)),
        });
        var op = try context.begin();
        defer op.end();
        try requireGradualUnderflow();
        const input = rhs[0..s.points];
        const grid = workspace.grid[0..s.points];
        const center = try mean(true, input);
        var norm = Norm{};
        var index: usize = 0;
        const high: ResidualPair = @splat(center.high);
        const low: ResidualPair = @splat(center.low);
        while (index + 2 <= input.len) : (index += 2) {
            const pair = (loadPair(input, index) - high) - low;
            if (!std.math.isFinite(pair[0]) or !std.math.isFinite(pair[1])) {
                // Preserve the ordered failure point and scratch writes.
                grid[index] = pair[0];
                try norm.add(pair[0]);
                grid[index + 1] = pair[1];
                try norm.add(pair[1]);
            } else {
                grid[index..][0..2].* = pair;
                try norm.addPair(pair);
            }
        }
        if (index < input.len) {
            grid[index] = center.project(input[index]);
            try norm.add(grid[index]);
        }
        const projected = try norm.finish();
        const limit = @max(tolerance.absolute_l2, tolerance.relative * projected);
        if (!std.math.isFinite(limit)) return error.InvalidTolerance;
        if (projected == 0) {
            // Norm stays zero only when every projected entry is a signed
            // zero. The periodic stencil and source then give zero defect.
            // Keep the established mean and output sign bits.
            @memcpy(output[0..s.points], grid);
            return .{
                .status = .converged,
                .rhs_mean = center.high,
                .projected_rhs_l2 = projected,
                .solution_mean = grid[0],
                .residual_l2 = 0,
                .tolerance_l2 = limit,
            };
        }
        const lines = workspace.lines[0..s.line_elements];
        if (floating_point.defaultControls()) {
            self.transform(grid, lines, self.inverse);
        } else {
            self.transform(grid, lines, {});
            for (grid, self.inverse) |*v, factor| v.* *= factor;
        }
        self.transform(grid, lines, {});
        const gauge = try mean(false, grid);
        const solution_mean = (try recenter(grid, gauge)).high;
        const result = try self.verify(grid, input, center, solution_mean, tolerance, projected, limit);
        if (result.status == .converged) @memcpy(output[0..s.points], grid);
        return result;
    }

    fn verify(self: Plan, grid: []const f64, rhs: []const f64, center: Center, gauge: f64, tol: Tolerance, projected: f64, limit: f64) !Report {
        // Do not decide convergence from a rounded-away residual or from
        // a relative limit rounded upward by a large fraction of its value.
        // Close decisions and requests near machine precision also get an
        // independent widened check. Ordinary well-resolved solves keep
        // the linear-time binary64 stencil.
        if (projected < 0x1p-900 or limit < 0x1p-900 or limit <= 0x1p-46 * projected)
            return self.verifyWide(grid, rhs, center, gauge, tol);
        const residual = try self.residualNorm(grid, rhs, center);
        if (residual > 0 and residual >= 0.5 * limit)
            return self.verifyWide(grid, rhs, center, gauge, tol);
        return .{
            .status = .converged,
            .rhs_mean = center.high,
            .projected_rhs_l2 = projected,
            .solution_mean = gauge,
            .residual_l2 = residual,
            .tolerance_l2 = limit,
        };
    }

    fn reportMagnitude(x: f128) error{NonFiniteResult}!f64 {
        const rounded: f64 = @floatCast(x);
        if (!std.math.isFinite(rounded)) return error.NonFiniteResult;
        return if (x > 0 and rounded == 0) std.math.floatTrueMin(f64) else rounded;
    }

    // Binary128 covers products and sums of squares over the full range
    // of binary64 grids, weights and tolerances. Compare squared norms
    // before any square root or narrowing for the external report.
    noinline fn verifyWide(self: Plan, grid: []const f64, rhs: []const f64, center: Center, gauge: f64, tol: Tolerance) !Report {
        if (canUseLinearDefect(self.shape, self.inv_h2, grid, rhs))
            return self.verifyWideWith(LinearDefect, grid, rhs, center, gauge, tol);
        return self.verifyWideWith(Defect, grid, rhs, center, gauge, tol);
    }

    noinline fn verifyWideWith(self: Plan, comptime Accumulator: type, grid: []const f64, rhs: []const f64, center: Center, gauge: f64, tol: Tolerance) !Report {
        var residual_sq: f128 = 0;
        var projected_sq: f128 = 0;
        var origin = Accumulator{};
        var running_mean: f128 = 0;
        var source_mean: f128 = 0;
        for (rhs, grid, 0..) |b, u, i| {
            var defect = Accumulator{};
            defect.add(-@as(f128, b));
            var stride: usize = 1;
            inline for (.{ 2, 1, 0 }) |axis| {
                const n = self.shape[axis];
                if (n > 1) {
                    const pos = i / stride % n;
                    const jump = (n - 1) * stride;
                    const left = if (pos == 0) i + jump else i - stride;
                    const right = if (pos + 1 == n) i - jump else i + stride;
                    defect.addAxis(self.inv_h2[axis], u, grid[left], grid[right]);
                }
                stride *= n;
            }
            // The periodic stencil sums to zero. Subtracting the mean of
            // (A u - b) therefore applies the exact DC projection to b.
            // Shift by the first defect before rounding and accumulate
            // the centered sum of squares with Welford's recurrence.
            if (i == 0) {
                origin = defect;
            } else {
                const change = defect.difference(&origin) - running_mean;
                const count: f128 = @floatFromInt(i + 1);
                residual_sq += change * change * (count - 1) / count;
                running_mean += change / count;
                // Use the same origin and recurrence for the projected
                // source. A constant solution has exactly the source norm
                // as its residual, including a relative tolerance of one.
                const source_change = (@as(f128, b) - rhs[0]) - source_mean;
                projected_sq += source_change * source_change * (count - 1) / count;
                source_mean += source_change / count;
            }
        }
        const absolute: f128 = tol.absolute_l2;
        const relative: f128 = tol.relative;
        const limit_sq = @max(absolute * absolute, relative * relative * projected_sq);
        return .{
            .status = if (residual_sq <= limit_sq) .converged else .residual_rejected,
            .rhs_mean = center.high,
            .projected_rhs_l2 = try reportMagnitude(@sqrt(projected_sq)),
            .solution_mean = gauge,
            .residual_l2 = try reportMagnitude(@sqrt(residual_sq)),
            .tolerance_l2 = reportMagnitude(@sqrt(limit_sq)) catch return error.InvalidTolerance,
        };
    }

    const ResidualRow = struct {
        row: []const f64,
        prev_x: []const f64,
        next_x: []const f64,
        prev_y: []const f64,
        next_y: []const f64,
        rhs: []const f64,
    };

    inline fn residualAt(row: ResidualRow, weights: [3]f64, center: Center, z: usize) f64 {
        const left = if (z == 0) row.row.len - 1 else z - 1;
        const right = if (z + 1 == row.row.len) 0 else z + 1;
        const value = row.row[z];
        const a = stencil.accumulateAxis(0, weights[0], row.prev_x[z], value, row.next_x[z]);
        const b = stencil.accumulateAxis(a, weights[1], row.prev_y[z], value, row.next_y[z]);
        const c = stencil.accumulateAxis(b, weights[2], row.row[left], value, row.row[right]);
        return -c - center.project(row.rhs[z]);
    }

    inline fn residualPair(row: ResidualRow, weights: [3]f64, center: Center, z: usize) ResidualPair {
        const two: ResidualPair = @splat(2);
        const x_weight: ResidualPair = @splat(weights[0]);
        const y_weight: ResidualPair = @splat(weights[1]);
        const z_weight: ResidualPair = @splat(weights[2]);
        const high: ResidualPair = @splat(center.high);
        const low: ResidualPair = @splat(center.low);
        const zero: ResidualPair = @splat(0);
        const doubled = two * loadPair(row.row, z);
        const a = zero + x_weight * (loadPair(row.prev_x, z) - doubled + loadPair(row.next_x, z));
        const b = a + y_weight * (loadPair(row.prev_y, z) - doubled + loadPair(row.next_y, z));
        const c = b + z_weight * (loadPair(row.row, z - 1) - doubled + loadPair(row.row, z + 1));
        return -c - ((loadPair(row.rhs, z) - high) - low);
    }

    fn residualNorm(self: Plan, grid: []const f64, rhs: []const f64, center: Center) !f64 {
        const nx, const ny, const nz = self.shape;
        const plane = ny * nz;
        var residual = Norm{};
        for (0..nx) |x| {
            const prev_x = if (x == 0) nx - 1 else x - 1;
            const next_x = if (x + 1 == nx) 0 else x + 1;
            for (0..ny) |y| {
                const prev_y = if (y == 0) ny - 1 else y - 1;
                const next_y = if (y + 1 == ny) 0 else y + 1;
                const base = x * plane + y * nz;
                const row = ResidualRow{
                    .row = grid[base..][0..nz],
                    .prev_x = grid[prev_x * plane + y * nz ..][0..nz],
                    .next_x = grid[next_x * plane + y * nz ..][0..nz],
                    .prev_y = grid[x * plane + prev_y * nz ..][0..nz],
                    .next_y = grid[x * plane + next_y * nz ..][0..nz],
                    .rhs = rhs[base..][0..nz],
                };
                try residual.add(residualAt(row, self.inv_h2, center, 0));
                var z: usize = 1;
                while (z + 2 < nz) : (z += 2) {
                    try residual.addPair(residualPair(row, self.inv_h2, center, z));
                }
                while (z < nz) : (z += 1) {
                    try residual.add(residualAt(row, self.inv_h2, center, z));
                }
            }
        }
        return residual.finish();
    }

    fn transform(self: Plan, grid: []f64, lines: []C, factors: anytype) void {
        var offset: usize = 0;
        var stride = grid.len;
        for (self.shape) |n| {
            stride /= n;
            if (n == 1) continue;
            const table = self.roots[offset..][0 .. n - 1];
            offset += n - 1;
            if (comptime @TypeOf(factors) != void) {
                if (stride == 1) {
                    hartley_axis.runContiguousScaled(grid, lines, table, factors);
                    return;
                }
            }
            if (comptime @import("builtin").target.cpu.arch == .x86_64 and @import("zynum-build-options").dynamic_dispatch) {
                const client = @import("../blas/kernels/multiversion/client.zig");
                if (stride >= 4 and n >= 24 and client.callX86Fma(.transform_hartleyAxis, void, .{ grid, lines, table, stride }))
                    continue;
            }
            hartley_axis.run(grid, lines, table, stride);
        }
        if (comptime @TypeOf(factors) != void) {
            for (grid, factors) |*v, factor| v.* *= factor;
        }
    }
};
