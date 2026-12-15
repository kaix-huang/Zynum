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

test "prepared CSR validates every row before any upload" {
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
