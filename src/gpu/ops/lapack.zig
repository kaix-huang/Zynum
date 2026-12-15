// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Batched lower Cholesky, triangular solves and real symmetric eigensystems.
//! Each input and output matrix is column-major. All strides count elements.
//! The host checks layouts before submitting work. Numerical status is per
//! matrix, so a bad input does not prevent other batches from committing.
const mem = @import("../standalone/device.zig");
const solve = @import("../plan/solve.zig");
const batch = @import("../plan/batch.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;
pub const status = batch.status;
pub const max_order = batch.max_order;
pub const max_rhs = solve.max_rhs;

pub const MatrixBatch = struct {
    n: u32,
    count: u32 = 1,
    /// Leading dimensions default to n. Matrix distances default to ld*n.
    input_ld: ?u32 = null,
    output_ld: ?u32 = null,
    input_distance: ?usize = null,
    output_distance: ?usize = null,
};
pub const CholeskySolve = struct {
    n: u32,
    count: u32 = 1,
    nrhs: u32 = 1,
    /// Leading dimensions default to n. Distances default to ld times the
    /// operand's column count (n for the factor, nrhs for RHS and solution).
    factor_ld: ?u32 = null,
    rhs_ld: ?u32 = null,
    solution_ld: ?u32 = null,
    factor_distance: ?usize = null,
    rhs_distance: ?usize = null,
    solution_distance: ?usize = null,
    /// Optional read-only POTRF status from the same stream. The first count
    /// entries must be disjoint from every other operand including info.
    factor_info: ?Buffer(u32) = null,
};
pub const SymmetricEigen = struct {
    matrix: MatrixBatch,
    value_distance: ?usize = null,
    max_sweeps: u32 = batch.default_max_sweeps,
};

const Layout = struct {
    ld: u32,
    stride: u64,
    span: usize,
    fn square(g: MatrixBatch, leading: ?u32, distance: ?usize) Error!Layout {
        return rect(g.n, g.n, g.count, leading, distance);
    }

    fn rect(rows: u32, columns: u32, count: u32, leading: ?u32, distance: ?usize) Error!Layout {
        if (rows == 0 or rows > max_order or count == 0) return error.InvalidShape;
        const ld = leading orelse rows;
        const stride = distance orelse try mem.mul(ld, columns);
        const extent = try mem.extent(rows, columns, ld);
        return .{ .ld = ld, .stride = stride, .span = try mem.batched(extent, stride, count) };
    }
};

/// A = L Lᵀ. Only the lower triangle of A is read and only the lower
/// triangle of L is written. A positive info ≤ n is the one-based failing
/// pivot. A failed matrix leaves its output untouched.
pub fn potrf(comptime T: type, d: *Device, g: MatrixBatch, a: Buffer(T), l: Buffer(T), info: Buffer(u32)) Error!void {
    comptime mem.real(T);
    const left = try Layout.square(g, g.input_ld, g.input_distance);
    const out = try Layout.square(g, g.output_ld, g.output_distance);
    const ar = try d.region(T, a, left.span);
    const lr = try d.region(T, l, out.span);
    const ir = try d.region(u32, info, g.count);
    try mem.mutuallyDisjoint(&.{ ar, lr, ir });
    const args = .{ ar.address, lr.address, ir.address, g.n, left.ld, out.ld, left.stride, out.stride, g.count };
    inline for (batch.order_groups) |lanes| {
        if (g.n <= lanes) {
            const blocks = mem.ceil(g.count, batch.systemsPerBlock(lanes));
            return mem.launch(d, comptime batch.factorName(T, lanes), .{ blocks, 1, 1 }, batch.threads, args);
        }
    }
    return error.InvalidShape;
}

/// Solve L Lᵀ X = B for 1…max_rhs RHS per matrix. Only the lower triangle of L
/// is read. Every operand must be disjoint. A nonzero input factor status is
/// copied to info without reading that matrix or RHS. Otherwise a nonfinite
/// input, first nonpositive diagonal (one-based), or nonfinite substitution
/// gives nonzero info and leaves the whole corresponding solution unchanged.
pub fn potrs(comptime T: type, d: *Device, g: CholeskySolve, l: Buffer(T), rhs: Buffer(T), solution: Buffer(T), info: Buffer(u32)) Error!void {
    comptime mem.real(T);
    if (g.nrhs == 0 or g.nrhs > max_rhs) return error.InvalidShape;
    const lf = try Layout.rect(g.n, g.n, g.count, g.factor_ld, g.factor_distance);
    const rb = try Layout.rect(g.n, g.nrhs, g.count, g.rhs_ld, g.rhs_distance);
    const sx = try Layout.rect(g.n, g.nrhs, g.count, g.solution_ld, g.solution_distance);
    const lr = try d.region(T, l, lf.span);
    const br = try d.region(T, rhs, rb.span);
    const xr = try d.region(T, solution, sx.span);
    const ir = try d.region(u32, info, g.count);
    const fr = if (g.factor_info) |source| try d.region(u32, source, g.count) else mem.Region{ .address = 0, .bytes = 0 };
    try mem.mutuallyDisjoint(&.{ lr, br, xr, ir, fr });
    const args = .{
        lr.address, br.address, xr.address, ir.address, fr.address,
        g.n,        g.nrhs,     lf.ld,      rb.ld,      sx.ld,
        lf.stride,  rb.stride,  sx.stride,  g.count,
    };
    inline for (solve.tiles) |tile| {
        if (tile.fits(g.n, g.nrhs)) {
            const blocks = mem.ceil(g.count, tile.systemsPerBlock());
            return mem.launch(d, comptime tile.name(T), .{ blocks, 1, 1 }, batch.threads, args);
        }
    }
    return error.InvalidShape;
}

/// A V = V diag(w). A must be finite and bitwise symmetric. Success means
/// ascending eigenvalues and column eigenvectors passed the residual and
/// orthogonality checks. If info is nonzero, neither w nor V was published.
pub fn syev(comptime T: type, d: *Device, options: SymmetricEigen, a: Buffer(T), w: Buffer(T), v: Buffer(T), info: Buffer(u32)) Error!void {
    comptime mem.real(T);
    const g = options.matrix;
    if (options.max_sweeps > batch.max_sweeps_allowed) return error.InvalidShape;
    const left = try Layout.square(g, g.input_ld, g.input_distance);
    const out = try Layout.square(g, g.output_ld, g.output_distance);
    const wd = options.value_distance orelse g.n;
    const ar = try d.region(T, a, left.span);
    const vr = try d.region(T, v, out.span);
    const wr = try d.region(T, w, try mem.batched(g.n, wd, g.count));
    const ir = try d.region(u32, info, g.count);
    try mem.mutuallyDisjoint(&.{ ar, vr, wr, ir });
    const args = .{ ar.address, wr.address, vr.address, ir.address, g.n, left.ld, out.ld, left.stride, @as(u64, wd), out.stride, g.count, options.max_sweeps };
    if (g.n <= 16)
        return mem.launch(d, "zynum_gpu_syev_small_" ++ @typeName(T), .{ mem.ceil(g.count, batch.systemsPerBlock(32)), 1, 1 }, batch.threads, args);
    return mem.launch(d, "zynum_gpu_syev_" ++ @typeName(T), .{ g.count, 1, 1 }, batch.threads, args);
}

test "strided batches exclude only trailing padding" {
    const t = @import("std").testing;
    const g: MatrixBatch = .{ .n = 5, .count = 3 };
    const l = try Layout.square(g, 7, 35);
    try t.expectEqual(103, l.span);
    try t.expectError(error.InvalidStride, Layout.square(g, 7, 32));
    try t.expectError(error.InvalidStride, Layout.square(g, 4, null));
    try t.expectError(error.InvalidShape, Layout.square(.{ .n = 33 }, null, null));
}

test "Cholesky solve validates independent rectangular layouts" {
    const std = @import("std");
    const t = std.testing;
    const rhs = try Layout.rect(5, 3, 2, 7, 21);
    const sol = try Layout.rect(5, 3, 2, 9, null);
    try t.expectEqual(40, rhs.span);
    try t.expectEqual(50, sol.span);
    try t.expectError(error.InvalidStride, Layout.rect(5, 3, 2, 7, 18));
    try t.expectError(error.InvalidStride, Layout.rect(5, 3, 2, 4, null));
    try t.expectError(error.SizeOverflow, Layout.rect(5, 3, 2, 7, std.math.maxInt(usize)));
}
