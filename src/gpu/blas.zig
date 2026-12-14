// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Column-major real BLAS. All dimensions and strides count elements.
//! Operations enqueue on the explicit session stream. No implicit copies.
const mem = @import("memory.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;

pub const Accumulation = enum {
    /// Ascending K, scalar FMA in the operand precision.
    ordered_fma,
    /// Binary64 matrix instructions with a hardware-defined four-term order.
    /// This never enables TF32 or substitutes a lower-precision operand.
    fp64_mma,
};
pub const Gemm = struct {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    accumulation: Accumulation = .ordered_fma,
};

pub fn axpby(comptime T: type, d: *Device, alpha: T, x: Buffer(T), beta: T, y: Buffer(T)) Error!void {
    comptime mem.real(T);
    if (x.len != y.len) return error.DimensionMismatch;
    const a = try d.region(T, x, x.len);
    const b = try d.region(T, y, y.len);
    if (a.address != b.address) try a.disjoint(b);
    if (x.len == 0 or (mem.isZero(alpha) and mem.isOne(beta))) return;
    try mem.launch(d, "zynum_gpu_axpby_" ++ @typeName(T), .{ try mem.blocks(y.len), 1, 1 }, 256, .{ a.address, b.address, @as(u64, x.len), alpha, beta });
}
pub fn diagonal(comptime T: type, d: *Device, diag: Buffer(T), x: Buffer(T), y: Buffer(T)) Error!void {
    comptime mem.real(T);
    if (x.len != y.len or diag.len != x.len) return error.DimensionMismatch;
    const a = try d.region(T, diag, x.len);
    const b = try d.region(T, x, x.len);
    const c = try d.region(T, y, y.len);
    try a.disjoint(c);
    if (b.address != c.address) try b.disjoint(c);
    if (x.len == 0) return;
    try mem.launch(d, "zynum_gpu_diagonal_" ++ @typeName(T), .{ try mem.blocks(x.len), 1, 1 }, 256, .{ a.address, b.address, c.address, @as(u64, x.len) });
}
const Tile = struct {
    name: [:0]const u8,
    rows: u32,
    cols: u32,
    threads: u32,
};
const Kind = enum {
    simt32,
    simt64,
    f32_aligned,
    tensor,
    small,
    medium,
    large,
    fn tile(comptime k: Kind) Tile {
        return switch (k) {
            .simt32 => .{ .name = "zynum_gemm_nn_f32", .rows = 128, .cols = 64, .threads = 256 },
            .simt64 => .{ .name = "zynum_gemm_nn_f64", .rows = 64, .cols = 64, .threads = 256 },
            .f32_aligned => .{ .name = "zynum_gemm_nn_f32_async_64_32", .rows = 64, .cols = 32, .threads = 128 },
            .tensor => .{ .name = "zynum_gemm_nn_f64_tensor", .rows = 64, .cols = 64, .threads = 128 },
            .small => .{ .name = "zynum_gemm_nn_f64_mma_32_16", .rows = 32, .cols = 16, .threads = 128 },
            .medium => .{ .name = "zynum_gemm_nn_f64_mma_32_32", .rows = 32, .cols = 32, .threads = 128 },
            .large => .{ .name = "zynum_gemm_nn_f64_mma_64_64", .rows = 64, .cols = 64, .threads = 256 },
        };
    }
};
fn select(comptime T: type, g: Gemm, a: u64, b: u64) Error!Kind {
    const alignment = 16 / @sizeOf(T);
    const aligned = (a | b) % 16 == 0 and g.lda % alignment == 0 and g.ldb % alignment == 0 and g.k % 16 == 0;
    if (g.accumulation == .ordered_fma) {
        if (T == f64) return .simt64;
        if (aligned and g.m % 64 == 0 and g.n % 32 == 0) return .f32_aligned;
        return .simt32;
    }
    if (T != f64) return error.UnsupportedPrecision;
    if (!aligned or g.m % 32 != 0 or g.n % 16 != 0) return .tensor;
    const area = @as(u64, g.m) * g.n;
    if (area >= 2048 * 1024 and g.m % 64 == 0 and g.n % 64 == 0) return .large;
    if (area > 256 * 256 and g.n % 32 == 0) return .medium;
    return .small;
}
/// C = alpha*A*B + beta*C. Input buffers may be shared. A and B are
/// not read when alpha or K is zero. beta=0 never reads the old C.
pub fn gemm(comptime T: type, d: *Device, g: Gemm, alpha: T, a: Buffer(T), b: Buffer(T), beta: T, c: Buffer(T)) Error!void {
    comptime mem.real(T);
    const active = !mem.isZero(alpha) and g.k != 0 and g.m != 0 and g.n != 0;
    const left = try d.region(T, a, if (active) try mem.extent(g.m, g.k, g.lda) else 0);
    const right = try d.region(T, b, if (active) try mem.extent(g.k, g.n, g.ldb) else 0);
    const result = try d.region(T, c, try mem.extent(g.m, g.n, g.ldc));
    try left.disjoint(result);
    try right.disjoint(result);
    const kind = try select(T, g, left.address, right.address);
    if (g.m == 0 or g.n == 0 or (!active and mem.isOne(beta))) return;
    switch (kind) {
        inline else => |variant| {
            const tile = comptime variant.tile();
            var first: u32 = 0;
            while (first < g.n) {
                // Each complete slice starts on a tile boundary. No partial
                // launch is needed to cover the CUDA Y dimension limit.
                const cols: u32 = @min(g.n - first, 65535 * tile.cols);
                const b_addr = if (active) right.address + @as(u64, first) * g.ldb * @sizeOf(T) else right.address;
                const c_addr = result.address + @as(u64, first) * g.ldc * @sizeOf(T);
                try mem.launch(d, tile.name, .{ mem.ceil(g.m, tile.rows), mem.ceil(cols, tile.cols), 1 }, tile.threads, .{ left.address, b_addr, c_addr, g.m, cols, g.k, g.lda, g.ldb, g.ldc, alpha, beta });
                first += cols;
            }
        },
    }
}
