// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Composable matrix-free actions. An action implements
//! apply(device, x, y) !void, reads x and writes all of y on the same
//! stream. Keep the action's private storage disjoint from every live
//! operand, including the scratch of any enclosing action. Operator errors
//! propagate without a write to the final result.
const std = @import("std");
const mem = @import("../standalone/device.zig");
const blas = @import("blas.zig");
const sparse = @import("sparse.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;

pub fn Diagonal(comptime T: type) type {
    return struct {
        values: Buffer(T),

        fn checkPatternBuffers(self: @This(), d: *const Device, n: usize, outer: anytype) Error!void {
            if (self.values.len != n) return error.DimensionMismatch;
            const diag = try d.region(T, self.values, n);
            for (outer) |r| try diag.disjoint(r);
        }

        pub fn apply(self: @This(), d: *Device, x: Buffer(T), y: Buffer(T)) Error!void {
            try blas.diagonal(T, d, self.values, x, y);
        }
    };
}

/// A square, column-major device matrix acting on contiguous vectors.
/// Keep the matrix and optional split-reduction workspace alive until the
/// stream completes. The default preserves the ordered GEMV dot products.
pub fn Dense(comptime T: type) type {
    comptime mem.real(T);
    return struct {
        matrix: Buffer(T),
        order: u32,
        lda: u32,
        transpose: @FieldType(blas.Gemv, "transpose") = .no_transpose,
        reduction: @FieldType(blas.Gemv, "reduction") = .ordered_fma,
        split: ?struct { parts: blas.GemvSplitParts, workspace: Buffer(T) } = null,

        fn parameters(self: @This()) blas.Gemv {
            return .{
                .m = self.order,
                .n = self.order,
                .lda = self.lda,
                .transpose = self.transpose,
                .reduction = self.reduction,
            };
        }

        fn checkPatternBuffers(self: @This(), d: *const Device, n: usize, outer: anytype) Error!void {
            if (n != self.order) return error.DimensionMismatch;
            const a = try d.region(T, self.matrix, try mem.extent(self.order, self.order, self.lda));
            for (outer) |r| try a.disjoint(r);
            if (self.split) |s| {
                const temp = try d.region(T, s.workspace, try blas.gemvSplitWorkspaceLen(self.order, s.parts));
                try a.disjoint(temp);
                for (outer) |r| try temp.disjoint(r);
            }
            // Preserve the original buffer error when the mode is also invalid.
            if (!self.parameters().supportsReduction(self.split != null)) return error.UnsupportedMode;
        }

        pub fn apply(self: @This(), d: *Device, x: Buffer(T), y: Buffer(T)) Error!void {
            if (x.len != self.order or y.len != self.order) return error.DimensionMismatch;
            const g = self.parameters();
            if (self.split) |s| return blas.gemvSplit(T, d, g, s.parts, 1, self.matrix, x, 0, y, s.workspace);
            return blas.gemv(T, d, g, 1, self.matrix, x, 0, y);
        }
    };
}

pub fn Affine(comptime T: type) type {
    return struct { scale: T = 1, shift: T = 0 };
}

// Check all enclosing scratch before the first write. At each nested call
// only two of these buffers would be visible to the leaf's own validator.
fn checkActionBuffers(comptime T: type, d: *const Device, action: anytype, n: usize, outer: anytype) Error!void {
    const A = switch (@typeInfo(@TypeOf(action))) {
        .pointer => |p| p.child,
        else => @TypeOf(action),
    };
    // Match library-owned types only. A custom callback has no additional
    // method requirements and remains responsible for its private memory.
    const nested = comptime blk: {
        if (@typeInfo(A) != .@"struct" or !@hasField(A, "action")) break :blk false;
        const Inner = @FieldType(A, "action");
        break :blk A == Chebyshev(T, Inner) or A == Horner(T, Inner) or A == Power(T, Inner);
    };
    if (comptime A == sparse.Plan(T)) {
        // The plan owns a separate immutable allocation, never a vector
        // view. Its token and both dimensions still have to be valid.
        const shape = try action.shape(d);
        if (shape.rows != n or shape.columns != n) return error.DimensionMismatch;
    } else if (comptime A == Diagonal(T) or A == Dense(T) or nested) {
        try action.checkPatternBuffers(d, n, outer);
    }
}

// Every level contributes its scratch to the set of live buffers. A leaf
// must also be disjoint from the original input and the final destination.
fn checkNested(comptime T: type, d: *const Device, action: anytype, active: bool, n: usize, scratch: anytype, outer: anytype) Error!void {
    var inner: [scratch.len]mem.Region = undefined;
    for (scratch, &inner) |buffer, *r| {
        if (buffer.len != n) return error.DimensionMismatch;
        r.* = try d.region(T, buffer, n);
        for (outer) |live| try r.disjoint(live);
    }
    try mem.mutuallyDisjoint(&inner);
    if (active) try checkActionBuffers(T, d, action, n, outer ++ inner);
}

fn validate(comptime T: type, d: *Device, action: anytype, active: bool, x: Buffer(T), y: Buffer(T), scratch: anytype) Error!void {
    comptime mem.real(T);
    if (x.len != y.len) return error.DimensionMismatch;
    var ranges: [scratch.len + 2]mem.Region = undefined;
    ranges[0] = try d.region(T, x, x.len);
    ranges[1] = try d.region(T, y, y.len);
    for (scratch, 2..) |tmp, i| {
        if (tmp.len != x.len) return error.DimensionMismatch;
        ranges[i] = try d.region(T, tmp, x.len);
    }
    try mem.mutuallyDisjoint(&ranges);
    if (active and x.len != 0) try checkActionBuffers(T, d, action, x.len, ranges);
}

fn validatePolynomial(comptime T: type, c: []const T) Error!void {
    if (c.len == 0) return error.EmptyCoefficients;
    for (c) |v| if (!std.math.isFinite(v)) return error.InvalidCoefficient;
}

// Exactly double a finite coefficient without a host FP operation. This
// keeps the recurrence consistent with a device that accepts subnormals
// even if the calling thread has enabled flush-to-zero or DAZ.
fn twice(comptime T: type, value: T) Error!T {
    const U = if (T == f32) u32 else u64;
    const inf: U = @bitCast(std.math.inf(T));
    const step: U = @bitCast(std.math.floatMin(T));
    const sign: U = 1 << (@bitSizeOf(T) - 1);
    const bits: U = @bitCast(value);
    const mag = bits & ~sign;
    if (mag >= inf - step) return error.InvalidCoefficient;
    const doubled = if (mag < step) mag << 1 else mag + step;
    return @bitCast((bits & sign) | doubled);
}

fn recurrenceMap(comptime T: type, c: []const T, map: Affine(T)) Error!Affine(T) {
    try validatePolynomial(T, c);
    if (!std.math.isFinite(map.scale) or !std.math.isFinite(map.shift)) return error.InvalidCoefficient;
    if (c.len <= 2) return map;
    return .{ .scale = try twice(T, map.scale), .shift = try twice(T, map.shift) };
}

/// Sum c[k] T_k(scale A + shift I) x. c[0] is the full constant term.
/// The recurrence uses three explicit temporary vectors. No initialization
/// of the scratch or y is needed. The final step writes y directly.
pub fn chebyshev(comptime T: type, d: *Device, action: anytype, c: []const T, map: Affine(T), x: Buffer(T), y: Buffer(T), scratch: [3]Buffer(T)) !void {
    const doubled = try recurrenceMap(T, c, map);
    try validate(T, d, action, c.len > 1 and !mem.isZero(map.scale), x, y, scratch);
    if (x.len == 0) return;
    if (c.len == 1) return blas.axpby(T, d, c[0], x, 0, y);
    const count: u64 = x.len;
    const blocks = try mem.blocks(x.len);
    var current = scratch[0];
    var older = scratch[1];
    var next = scratch[2];
    var i = c.len - 1;
    try blas.axpby(T, d, c[i], x, 0, current);
    var subtract: u32 = 0;
    while (i > 0) {
        i -= 1;
        if (!mem.isZero(map.scale)) try action.apply(d, current, next);
        const recurrence = if (i == 0) map else doubled;
        const result = if (i == 0) y else next;
        // Revalidate tokens after arbitrary user code. A callback can fail
        // or release memory, and a saved raw address is not a capability.
        const a = try d.region(T, next, count);
        const b = try d.region(T, current, count);
        const prev = try d.region(T, older, count);
        const input = try d.region(T, x, count);
        const out = try d.region(T, result, count);
        try mem.launch(d, "zynum_gpu_clenshaw_" ++ @typeName(T), .{ blocks, 1, 1 }, 256, .{
            a.address, b.address, prev.address, input.address, out.address, count, recurrence.scale, recurrence.shift, c[i], subtract,
        });
        const spare = older;
        older = current;
        current = next;
        next = spare;
        subtract = 1;
    }
}

/// A Chebyshev action is itself an action, so different bases, power
/// series or user callbacks can be nested without an operator registry.
pub fn Chebyshev(comptime T: type, comptime Action: type) type {
    return struct {
        action: Action,
        coefficients: []const T,
        map: Affine(T) = .{},
        scratch: [3]Buffer(T),

        fn checkPatternBuffers(self: @This(), d: *const Device, n: usize, outer: anytype) Error!void {
            _ = try recurrenceMap(T, self.coefficients, self.map);
            const active = self.coefficients.len > 1 and !mem.isZero(self.map.scale);
            try checkNested(T, d, self.action, active, n, self.scratch, outer);
        }

        pub fn apply(self: @This(), d: *Device, x: Buffer(T), y: Buffer(T)) !void {
            return chebyshev(T, d, self.action, self.coefficients, self.map, x, y, self.scratch);
        }
    };
}

/// Evaluate a power-basis polynomial as a reusable action. Coefficients
/// are borrowed on the host. Both temporary vectors stay on the device.
pub fn Horner(comptime T: type, comptime Action: type) type {
    return struct {
        action: Action,
        coefficients: []const T,
        scratch: [2]Buffer(T),

        fn checkPatternBuffers(self: @This(), d: *const Device, n: usize, outer: anytype) Error!void {
            try validatePolynomial(T, self.coefficients);
            try checkNested(T, d, self.action, self.coefficients.len > 1, n, self.scratch, outer);
        }

        pub inline fn apply(self: @This(), d: *Device, x: Buffer(T), y: Buffer(T)) !void {
            return horner(T, d, self.action, self.coefficients, x, y, self.scratch);
        }
    };
}

/// Repeated application as an action. Exponent zero evaluates the identity
/// through AXPBY without inspecting or invoking the wrapped action.
pub fn Power(comptime T: type, comptime Action: type) type {
    return struct {
        action: Action,
        exponent: usize,
        scratch: [2]Buffer(T),

        fn checkPatternBuffers(self: @This(), d: *const Device, n: usize, outer: anytype) Error!void {
            try checkNested(T, d, self.action, self.exponent != 0, n, self.scratch, outer);
        }

        pub inline fn apply(self: @This(), d: *Device, x: Buffer(T), y: Buffer(T)) !void {
            return power(T, d, self.action, self.exponent, x, y, self.scratch);
        }
    };
}

/// Sum c[k] A^k x with increasing powers in coefficient order.
pub fn horner(comptime T: type, d: *Device, action: anytype, c: []const T, x: Buffer(T), y: Buffer(T), scratch: [2]Buffer(T)) !void {
    try validatePolynomial(T, c);
    try validate(T, d, action, c.len > 1, x, y, scratch);
    if (x.len == 0) return;
    if (c.len == 1) return blas.axpby(T, d, c[0], x, 0, y);
    var i = c.len - 1;
    var current: u1 = 0;
    try blas.axpby(T, d, c[i], x, 0, scratch[current]);
    while (i > 0) {
        i -= 1;
        try action.apply(d, scratch[current], scratch[current ^ 1]);
        current ^= 1;
        if (!mem.isZero(c[i])) try blas.axpby(T, d, c[i], x, 1, scratch[current]);
    }
    try blas.axpby(T, d, 1, scratch[current], 0, y);
}

pub fn power(comptime T: type, d: *Device, action: anytype, exponent: usize, x: Buffer(T), y: Buffer(T), scratch: [2]Buffer(T)) !void {
    try validate(T, d, action, exponent != 0, x, y, scratch);
    if (x.len == 0) return;
    var current = x;
    for (0..exponent) |i| {
        const target = scratch[i & 1];
        try action.apply(d, current, target);
        current = target;
    }
    try blas.axpby(T, d, 1, current, 0, y);
}

test "nested dense patterns reject a collision with outer buffers before the first launch" {
    const t = std.testing;
    var slots = [_]mem.Slot{.{ .address = 4096, .bytes = 64 * @sizeOf(f32), .generation = 1, .kind = .scalar32 }};
    var d: Device = .{ .session = 1, .slots = &slots };
    d.owner = &d;
    const arena = Buffer(f32){ .token = .{ .owner = &d, .session = 1, .index = 0, .generation = 1 }, .offset = 0, .len = 64 };
    const x = try arena.slice(0, 2);
    const y = try arena.slice(2, 4);
    const pair = [2]Buffer(f32){ try arena.slice(4, 6), try arena.slice(6, 8) };
    const matrix = Dense(f32){
        .matrix = try arena.slice(20, 25),
        .order = 2,
        .lda = 3,
        .reduction = .tile_tree,
        .split = .{ .parts = .four, .workspace = try arena.slice(32, 40) },
    };
    const series = Chebyshev(f32, Dense(f32)){
        .action = matrix,
        .coefficients = &.{ 1, 2 },
        .scratch = .{ try arena.slice(8, 10), try arena.slice(10, 12), try arena.slice(12, 14) },
    };
    // Only validation errors and a direct preflight use this synthetic slot.
    try validate(f32, &d, &series, true, x, y, pair);
    try t.expectError(error.AliasingNotAllowed, validate(f32, &d, &series, true, x, try arena.slice(23, 25), pair));
    try t.expectError(error.AliasingNotAllowed, validate(f32, &d, series, true, x, y, [2]Buffer(f32){ pair[0], try arena.slice(39, 41) }));
    try t.expectError(error.AliasingNotAllowed, validate(f32, &d, &series, true, x, y, [2]Buffer(f32){ pair[0], series.scratch[2] }));
    try t.expectError(error.DimensionMismatch, matrix.apply(&d, try arena.slice(0, 1), y));
    var short = matrix;
    short.split.?.workspace = try arena.slice(32, 39);
    try t.expectError(error.BufferTooSmall, validate(f32, &d, short, true, x, y, pair));
    try validate(f32, &d, short, false, x, y, pair);

    const poly = Horner(f32, @TypeOf(&series)){
        .action = &series,
        .coefficients = &.{ -1, 0, 2 },
        .scratch = .{ try arena.slice(14, 16), try arena.slice(16, 18) },
    };
    var repeated = Power(f32, @TypeOf(poly)){
        .action = poly,
        .exponent = 2,
        .scratch = .{ try arena.slice(26, 28), try arena.slice(28, 30) },
    };
    try validate(f32, &d, repeated, true, x, y, pair);
    try t.expectError(error.AliasingNotAllowed, repeated.apply(&d, x, series.scratch[2]));
    try t.expectError(error.AliasingNotAllowed, poly.apply(&d, x, try arena.slice(39, 41)));
    var invalid = repeated;
    invalid.action.coefficients = &.{};
    try t.expectError(error.EmptyCoefficients, invalid.apply(&d, x, y));
    invalid.action.coefficients = &.{ 1, std.math.nan(f32) };
    try t.expectError(error.InvalidCoefficient, invalid.apply(&d, x, y));
    var invalid_series = series;
    invalid_series.coefficients = &.{ 1, 2, 3 };
    invalid_series.map.shift = std.math.floatMax(f32);
    try t.expectError(error.InvalidCoefficient, horner(f32, &d, &invalid_series, &.{ 1, 1 }, x, y, pair));
    invalid_series.map.shift = 0;
    invalid_series.action.transpose = .transpose;
    try t.expectError(error.UnsupportedMode, horner(f32, &d, &invalid_series, &.{ 1, 1 }, x, y, pair));
    try t.expectError(error.AliasingNotAllowed, horner(f32, &d, &invalid_series, &.{ 1, 1 }, x, try arena.slice(32, 34), pair));
    invalid_series.map.scale = -0.0;
    try validate(f32, &d, invalid_series, true, x, y, pair);
    repeated.action.scratch[1] = repeated.scratch[1];
    try t.expectError(error.AliasingNotAllowed, validate(f32, &d, &repeated, true, x, y, pair));
    repeated.exponent = 0;
    try validate(f32, &d, &repeated, true, x, y, pair);
    repeated.scratch[0] = pair[1];
    try t.expectError(error.AliasingNotAllowed, validate(f32, &d, repeated, true, x, y, pair));
}

test "an active CSR leaf must be live and square before its parent starts" {
    const t = std.testing;
    var slots = [_]mem.Slot{
        .{ .address = 4096, .bytes = 16 * @sizeOf(f64), .generation = 1, .kind = .scalar64 },
        .{ .address = 8192, .bytes = 48, .generation = 2, .kind = .csr64, .geometry = .{ .sizes = .{ 2, 2, 2 } } },
    };
    var d: Device = .{ .session = 1, .slots = &slots };
    d.owner = &d;
    const arena = Buffer(f64){ .token = .{ .owner = &d, .session = 1, .index = 0, .generation = 1 }, .offset = 0, .len = 16 };
    const x = try arena.slice(0, 2);
    const y = try arena.slice(2, 4);
    const pair = [2]Buffer(f64){ try arena.slice(4, 6), try arena.slice(6, 8) };
    const csr = sparse.Plan(f64){ .token = .{ .owner = &d, .session = 1, .index = 1, .generation = 2 } };
    try validate(f64, &d, &csr, true, x, y, pair);
    slots[1].geometry.sizes[1] = 3;
    try t.expectError(error.DimensionMismatch, horner(f64, &d, csr, &.{ 1, 2 }, x, y, pair));
    slots[1].generation += 1;
    try t.expectError(error.StaleBuffer, horner(f64, &d, &csr, &.{ 1, 2 }, x, y, pair));
    try validate(f64, &d, csr, false, x, y, pair);
}

test "a user action may have its own action field and fail before committing a power" {
    const UserAction = struct {
        action: usize = 0,
        pub fn apply(self: *@This(), _: *Device, _: Buffer(f64), _: Buffer(f64)) error{Stopped}!void {
            self.action += 1;
            return error.Stopped;
        }
    };
    var slots = [_]mem.Slot{.{ .address = 4096, .bytes = 8 * @sizeOf(f64), .generation = 1, .kind = .scalar64 }};
    var d: Device = .{ .session = 1, .slots = &slots };
    d.owner = &d;
    const arena = Buffer(f64){ .token = .{ .owner = &d, .session = 1, .index = 0, .generation = 1 }, .offset = 0, .len = 8 };
    var user = UserAction{};
    const repeated = Power(f64, *UserAction){
        .action = &user,
        .exponent = 3,
        .scratch = .{ try arena.slice(4, 6), try arena.slice(6, 8) },
    };
    try std.testing.expectError(error.Stopped, repeated.apply(&d, try arena.slice(0, 2), try arena.slice(2, 4)));
    try std.testing.expectEqual(@as(usize, 1), user.action);
}

test "coefficient predicates and doubling preserve tiny nonzero inputs and signed zero" {
    const t = std.testing;
    inline for (.{ f32, f64 }) |T| {
        const U = if (T == f32) u32 else u64;
        const limit: U = @bitCast(std.math.floatMin(T));
        for ([_]U{ 0, 1, limit - 1, limit, limit + 1, @bitCast(@as(T, 1.5)) }) |v| {
            const x: T = @bitCast(v);
            try t.expectEqual(v == 0, mem.isZero(x));
            try t.expectEqual(v == 0, mem.isZero(-x));
            try t.expectEqual(@as(U, @bitCast(2 * x)), @as(U, @bitCast(try twice(T, x))));
            try t.expectEqual(@as(U, @bitCast(-2 * x)), @as(U, @bitCast(try twice(T, -x))));
        }
        try t.expectError(error.InvalidCoefficient, twice(T, std.math.floatMax(T)));
    }
}
