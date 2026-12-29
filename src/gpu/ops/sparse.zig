// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Immutable, zero-based CSR. Device plans own a snapshot of the source,
//! including its values. Dense operands are column-major.
const std = @import("std");
const mem = @import("../standalone/device.zig");
const policy = @import("../plan/csr.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;

pub const Product = struct {
    rhs: u32 = 1,
    ldx: ?u32 = null,
    ldy: ?u32 = null,
    /// Parallel row reductions have a different rounding order from a
    /// serial dot product. Choose explicitly when column order matters.
    reduction: enum { parallel, column_order } = .parallel,
};
pub const Shape = struct { rows: u32, columns: u32, nonzeros: u32 };

pub fn Csr(comptime T: type) type {
    comptime mem.real(T);
    return struct {
        columns: u32,
        row_offsets: []const u32,
        column_indices: []const u32,
        values: []const T,

        fn inspect(a: @This()) Error!mem.Geometry {
            if (a.columns == 0 or a.row_offsets.len < 2 or a.row_offsets[0] != 0) return error.InvalidCsr;
            const rows = std.math.cast(u32, a.row_offsets.len - 1) orelse return error.SizeOverflow;
            const nnz = std.math.cast(u32, a.values.len) orelse return error.SizeOverflow;
            if (nnz != a.column_indices.len or a.row_offsets[rows] != nnz) return error.InvalidCsr;
            var longest: u32 = 0;
            var lo: u32 = 0;
            for (a.row_offsets[1..]) |hi| {
                if (hi < lo or hi > nnz) return error.InvalidCsr;
                longest = @max(longest, hi - lo);
                for (a.column_indices[lo..hi], lo..) |col, i| {
                    if (col >= a.columns or (i > lo and col <= a.column_indices[i - 1])) return error.InvalidCsr;
                }
                lo = hi;
            }
            const rp = try mem.mul(nnz, @sizeOf(T));
            const cp = try mem.add(rp, try mem.mul(a.row_offsets.len, @sizeOf(u32)));
            return .{ .sizes = .{ rows, a.columns, nnz }, .offsets = .{ rp, cp }, .nonuniform = policy.isIrregular(rows, nnz, longest) };
        }
    };
}

pub fn Plan(comptime T: type) type {
    comptime mem.real(T);
    return struct {
        token: mem.Token,
        const Self = @This();
        pub fn init(d: *Device, a: Csr(T)) Error!Self {
            const geometry = try a.inspect();
            const token = try mem.uploadPlan(d, T, .csr, geometry, &.{
                std.mem.sliceAsBytes(a.values), std.mem.sliceAsBytes(a.row_offsets), std.mem.sliceAsBytes(a.column_indices),
            });
            return .{ .token = token };
        }
        pub fn deinit(p: Self, d: *Device) Error!void {
            try mem.releasePlan(d, T, .csr, p.token);
        }
        pub fn shape(p: Self, d: *const Device) Error!Shape {
            const s = (try mem.plan(d, T, .csr, p.token)).geometry.sizes;
            return .{ .rows = s[0], .columns = s[1], .nonzeros = s[2] };
        }
        /// Apply as a single-vector operator, including use from a pattern.
        pub fn apply(p: Self, d: *Device, x: Buffer(T), y: Buffer(T)) Error!void {
            const dims = try p.shape(d);
            if (x.len != dims.columns or y.len != dims.rows) return error.DimensionMismatch;
            try p.multiply(d, .{}, 1, x, 0, y);
        }

        /// Y = alpha * A * X + beta * Y. Works for one or many RHS.
        pub fn multiply(p: Self, d: *Device, op: Product, alpha: T, x: Buffer(T), beta: T, y: Buffer(T)) Error!void {
            const slot = try mem.plan(d, T, .csr, p.token);
            const shape_info = slot.geometry;
            const m, const n, const nnz = shape_info.sizes;
            const ldx = op.ldx orelse n;
            const ldy = op.ldy orelse m;
            const active = !mem.isZero(alpha) and nnz != 0;
            const xv = try d.region(T, x, if (active) try mem.extent(n, op.rhs, ldx) else 0);
            const yv = try d.region(T, y, try mem.extent(m, op.rhs, ldy));
            try xv.disjoint(yv);
            if (op.rhs == 0 or (mem.isZero(alpha) and mem.isOne(beta))) return;
            const variant = if (op.reduction == .column_order) policy.Variant.scalar else policy.select(T, mem.ceil(nnz, m), shape_info.nonuniform, op.rhs);
            const rows: u64 = try mem.add(slot.address, shape_info.offsets[0]);
            const columns: u64 = try mem.add(slot.address, shape_info.offsets[1]);
            switch (variant) {
                inline else => |v| {
                    const lanes = comptime v.lanes();
                    const tile = comptime v.tile();
                    const gx = mem.ceil(m, policy.threads / lanes);
                    var first: u32 = 0;
                    while (first < op.rhs) {
                        const rhs: u32 = @min(op.rhs - first, 65535 * tile);
                        const xptr = if (active) xv.address + @as(u64, first) * ldx * @sizeOf(T) else xv.address;
                        const yptr = yv.address + @as(u64, first) * ldy * @sizeOf(T);
                        try mem.launch(d, comptime v.name(T), .{ gx, mem.ceil(rhs, tile), 1 }, policy.threads, .{
                            rows, columns, slot.address, xptr, yptr, m, rhs, ldx, ldy, alpha, beta,
                        });
                        first += rhs;
                    }
                },
            }
        }
    };
}

fn checkHostValidationBatches() !void {
    // One u32 of padding makes each borrowed slice unaligned to typical
    // vector widths. Invalid sentinels outside the slice must be ignored.
    var index_storage: [99]u32 align(64) = @splat(std.math.maxInt(u32));
    var offset_storage: [100]u32 align(64) = @splat(std.math.maxInt(u32));
    for (1..97) |count| {
        const row_offsets = offset_storage[1..][0 .. count + 1];
        const indices = index_storage[1..][0..count];
        for (row_offsets, 0..) |*v, i| v.* = @intCast(i);
        for (indices, 0..) |*v, i| v.* = @intCast(i % 5);
        inline for (.{
            policy.PanelShape{ .rows = 1, .columns = 5, .entries = 1, .width = 32, .group_rows = 1, .operation = .chebyshev },
            policy.PanelShape{ .rows = 8, .columns = 5, .entries = 1, .width = 4, .group_rows = 8, .operation = .scaled },
            policy.PanelShape{ .rows = 1, .columns = 47, .entries = 1, .width = 32, .group_rows = 1, .operation = .chebyshev, .block_columns = 8 },
        }) |template| {
            var shape = template;
            shape.entries = @intCast(count);
            shape.rows = @as(u32, @intCast(count)) * template.group_rows;
            const launch = try shape.plan(row_offsets, indices);
            try std.testing.expectEqual(@as(u64, count) * 4, launch.bytes[1]);
            for (indices) |*column| {
                const saved = column.*;
                for ([_]u32{ 5, std.math.maxInt(u32) }) |bad_column| {
                    column.* = bad_column;
                    try std.testing.expectError(error.InvalidCsr, shape.plan(row_offsets, indices));
                }
                column.* = saved;
            }
            for (row_offsets[1..count]) |*offset| {
                const saved = offset.*;
                offset.* = std.math.maxInt(u32);
                try std.testing.expectError(error.InvalidCsr, shape.plan(row_offsets, indices));
                offset.* = saved;
            }
            if (count > 1) {
                row_offsets[1] = 0;
                _ = try shape.plan(row_offsets, indices); // An empty row is legal.
                row_offsets[1] = 1;
            }
            try std.testing.expectError(error.InvalidCsr, shape.plan(row_offsets[1..], indices));
            try std.testing.expectError(error.InvalidCsr, shape.plan(row_offsets, indices[1..]));
        }
        @memset(offset_storage[1..][0 .. count + 1], std.math.maxInt(u32));
        @memset(index_storage[1..][0..count], std.math.maxInt(u32));
    }
}

fn checkHostStructuralErrorPrecedence() !void {
    const row_offsets = [_]u32{ 0, 1 };
    var indices = [_]u32{std.math.maxInt(u32) - 1};
    var shape = policy.PanelShape{
        .rows = 1,
        .columns = std.math.maxInt(u32),
        .entries = 1,
        .width = 1,
        .group_rows = 1,
        .operation = .product,
    };
    _ = try shape.plan(&row_offsets, &indices);
    indices[0] = std.math.maxInt(u32);
    try std.testing.expectError(error.InvalidCsr, shape.plan(&row_offsets, &indices));
    shape.width = 33;
    try std.testing.expectError(error.Unsupported, shape.plan(&.{}, &indices));
    shape.rows = 0;
    try std.testing.expectError(error.InvalidShape, shape.plan(&.{}, &indices));
}

fn checkHostUnsignedBatchBounds() !void {
    const size = 128;
    var row_offsets: [size + 1]u32 = undefined;
    var indices: [size]u32 = undefined;
    for (&row_offsets, 0..) |*offset, i| offset.* = @intCast(i);
    for ([_]u32{ 1, 0x8000_0000, 0x8000_0001, std.math.maxInt(u32) }) |bound| {
        const shape = policy.PanelShape{
            .rows = size,
            .columns = bound,
            .entries = size,
            .width = 1,
            .group_rows = 1,
            .operation = .product,
        };
        @memset(&indices, bound - 1);
        _ = try shape.plan(&row_offsets, &indices);
        for (&indices) |*index| {
            index.* = bound;
            try std.testing.expectError(error.InvalidCsr, shape.plan(&row_offsets, &indices));
            index.* = bound - 1;
        }
    }
    var blocked = policy.PanelShape{
        .rows = size,
        .columns = std.math.maxInt(u32),
        .entries = size,
        .width = 8,
        .group_rows = 1,
        .operation = .add,
        .block_columns = 8,
    };
    const largest_block_count = blocked.columns / 8;
    @memset(&indices, largest_block_count - 1);
    _ = try blocked.plan(&row_offsets, &indices);
    for (&indices) |*index| {
        index.* = largest_block_count;
        try std.testing.expectError(error.InvalidCsr, blocked.plan(&row_offsets, &indices));
        index.* = largest_block_count - 1;
    }
    blocked.columns = 7;
    @memset(&indices, 0);
    try std.testing.expectError(error.InvalidCsr, blocked.plan(&row_offsets, &indices));
}

test "prepared CSR validates every row before any upload" {
    // The shared resident-panel planner uses the same host CSR admission
    // boundary, including grouped rows and compressed complete columns.
    try checkHostValidationBatches();
    try checkHostStructuralErrorPrecedence();
    try checkHostUnsignedBatchBounds();
    const t = std.testing;
    var a = Csr(f64){ .columns = 4, .row_offsets = &.{ 0, 0, 2, 2 }, .column_indices = &.{ 1, 3 }, .values = &.{ 1, 2 } };
    const g = try a.inspect();
    try t.expectEqual([3]u32{ 3, 4, 2 }, g.sizes);
    try t.expectEqual([2]usize{ 16, 32 }, g.offsets);
    a.row_offsets = &.{ 0, 3, 2 };
    try t.expectError(error.InvalidCsr, a.inspect());
    a.row_offsets = &.{ 0, 2 };
    a.column_indices = &.{ 1, 1 };
    try t.expectError(error.InvalidCsr, a.inspect());
    a.column_indices = &.{ 2, 1 };
    try t.expectError(error.InvalidCsr, a.inspect());
    a.column_indices = &.{ 1, 4 };
    try t.expectError(error.InvalidCsr, a.inspect());
}
