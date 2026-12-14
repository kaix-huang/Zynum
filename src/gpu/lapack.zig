// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Batched lower Cholesky and real symmetric eigensystems, orders 1…32.
//! Each input and output matrix is column-major. All strides count elements.
//! The host checks layouts before submitting work. Numerical status is per
//! matrix, so a bad input does not prevent other batches from committing.
const mem = @import("memory.zig");
const math = @import("device/arithmetic.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;
pub const status = math.status;
pub const max_order = math.max_order;

pub const MatrixBatch = struct {
    n: u32,
    count: u32 = 1,
    /// Leading dimensions default to n. Matrix distances default to ld*n.
    input_ld: ?u32 = null,
    output_ld: ?u32 = null,
    input_distance: ?usize = null,
    output_distance: ?usize = null,
};
pub const SymmetricEigen = struct {
    matrix: MatrixBatch,
    value_distance: ?usize = null,
    max_sweeps: u32 = math.default_max_sweeps,
};

const Layout = struct {
    ld: u32,
    stride: u64,
    span: usize,
    fn square(g: MatrixBatch, leading: ?u32, distance: ?usize) Error!Layout {
        if (g.n == 0 or g.n > max_order or g.count == 0) return error.InvalidShape;
        const ld = leading orelse g.n;
        const stride = distance orelse try mem.mul(ld, g.n);
        const extent = try mem.extent(g.n, g.n, ld);
        return .{ .ld = ld, .stride = stride, .span = try mem.batched(extent, stride, g.count) };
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
    if (g.n <= 8)
        return mem.launch(d, "zynum_gpu_potrf_small_" ++ @typeName(T), .{ mem.ceil(g.count, 16), 1, 1 }, 128, args);
    return mem.launch(d, "zynum_gpu_potrf_" ++ @typeName(T), .{ mem.ceil(g.count, 4), 1, 1 }, 128, args);
}

/// A V = V diag(w). A must be finite and bitwise symmetric. Success means
/// ascending eigenvalues and column eigenvectors passed the residual and
/// orthogonality checks. If info is nonzero, neither w nor V was published.
pub fn syev(comptime T: type, d: *Device, options: SymmetricEigen, a: Buffer(T), w: Buffer(T), v: Buffer(T), info: Buffer(u32)) Error!void {
    comptime mem.real(T);
    const g = options.matrix;
    if (options.max_sweeps > math.max_sweeps_allowed) return error.InvalidShape;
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
        return mem.launch(d, "zynum_gpu_syev_small_" ++ @typeName(T), .{ mem.ceil(g.count, 4), 1, 1 }, 128, args);
    return mem.launch(d, "zynum_gpu_syev_" ++ @typeName(T), .{ g.count, 1, 1 }, 128, args);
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
