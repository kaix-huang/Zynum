// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Column-major real BLAS. All dimensions and strides count elements.
//! Operations enqueue on the explicit session stream. No implicit copies.
const mem = @import("../standalone/device.zig");
const gemm_plan = @import("../plan/gemm.zig");
const Kind = gemm_plan.Variant;
const gemv_plan = @import("../plan/gemv.zig");
const Device = mem.Device;
const Buffer = mem.Buffer;
const Error = mem.Error;

pub const Accumulation = gemm_plan.Accumulation;
pub const Gemm = gemm_plan.Gemm;

pub const Gemv = struct {
    /// Physical shape of column-major A, regardless of the transpose mode.
    m: u32,
    n: u32,
    lda: u32,
    incx: u32 = 1,
    incy: u32 = 1,
    transpose: enum { no_transpose, transpose } = .no_transpose,
    reduction: enum {
        /// Ascending reduction index, scalar FMA in the operand precision.
        ordered_fma,
        /// Transposed A only. One warp per column, with a fixed lane-local
        /// FMA order and binary tree. Rounding can differ from ordered_fma.
        warp_tree,
        /// Non-transposed A only. Output tiles use a fixed reduction tree
        /// across the participating lanes, in the operand precision.
        tile_tree,
        /// Transposed A only. Four warps per column, with a fixed
        /// warp-local tree and warp partials added in warp order.
        block_tree,
    } = .ordered_fma,

    /// Check a reduction before composing or launching a matrix action.
    /// Only the non-transposed tile tree can partition the columns.
    pub fn supportsReduction(self: Gemv, split: bool) bool {
        return switch (self.reduction) {
            .ordered_fma => !split,
            .tile_tree => self.transpose == .no_transpose,
            .warp_tree, .block_tree => !split and self.transpose == .transpose,
        };
    }
};

pub const GemvSplitParts = gemv_plan.SplitParts;

/// Element count of the caller-owned workspace for an active split GEMV.
pub fn gemvSplitWorkspaceLen(m: u32, parts: GemvSplitParts) Error!usize {
    return mem.mul(m, @backingInt(parts));
}

fn vectorExtent(len: u32, increment: u32) Error!usize {
    if (len == 0) return 0;
    if (increment == 0) return error.InvalidStride;
    return mem.add(try mem.mul(len - 1, increment), 1);
}

/// y = alpha*op(A)*x + beta*y. The N mode takes n inputs and writes m
/// outputs, while T takes m inputs and writes n outputs. Nonempty vectors
/// require positive increments; matrix padding and skipped slots are untouched.
/// A and x may overlap each other. Their used spans must be disjoint from y,
/// including any padding within those spans.
/// If alpha or the reduction length is zero, A and x may be valid empty views.
/// A zero beta skips reading y. With no product and beta=1, nothing is enqueued.
pub fn gemv(comptime T: type, d: *Device, g: Gemv, alpha: T, a: Buffer(T), x: Buffer(T), beta: T, y: Buffer(T)) Error!void {
    return gemvImpl(T, d, g, alpha, a, x, beta, y, null);
}

/// Non-transposed tile-tree GEMV with column partitions. Each partition
/// writes one partial per row into workspace. A second kernel sums those
/// partials in partition order and applies alpha and beta to y.
/// The used workspace span must be disjoint from A, x and y.
/// When the product is inactive, workspace may be a valid empty view.
pub fn gemvSplit(comptime T: type, d: *Device, g: Gemv, parts: GemvSplitParts, alpha: T, a: Buffer(T), x: Buffer(T), beta: T, y: Buffer(T), workspace: Buffer(T)) Error!void {
    return gemvImpl(T, d, g, alpha, a, x, beta, y, .{ .parts = parts, .workspace = workspace });
}

fn gemvImpl(comptime T: type, d: *Device, g: Gemv, alpha: T, a: Buffer(T), x: Buffer(T), beta: T, y: Buffer(T), split: ?struct { parts: GemvSplitParts, workspace: Buffer(T) }) Error!void {
    comptime mem.real(T);
    const transposed = g.transpose == .transpose;
    if (!g.supportsReduction(split != null)) return error.UnsupportedMode;
    const output_len = if (transposed) g.n else g.m;
    const reduction_len = if (transposed) g.m else g.n;
    const active = output_len != 0 and reduction_len != 0 and !mem.isZero(alpha);
    const matrix_span = if (active) try mem.extent(g.m, g.n, g.lda) else 0;
    const x_span = if (active) try vectorExtent(reduction_len, g.incx) else 0;
    const y_span = try vectorExtent(output_len, g.incy);
    const matrix = try d.region(T, a, matrix_span);
    const input = try d.region(T, x, x_span);
    const output = try d.region(T, y, y_span);
    try matrix.disjoint(output);
    try input.disjoint(output);
    const split_view: ?struct { parts: GemvSplitParts, workspace: mem.Region } = if (split) |s| .{
        .parts = s.parts,
        .workspace = try d.region(T, s.workspace, if (active) try gemvSplitWorkspaceLen(output_len, s.parts) else 0),
    } else null;
    if (split_view) |s| {
        try matrix.disjoint(s.workspace);
        try input.disjoint(s.workspace);
        try output.disjoint(s.workspace);
    }
    if (output_len == 0 or (!active and mem.isOne(beta))) return;

    if (!active) {
        const scale_threads = 256;
        return mem.launch(d, gemv_plan.name(T, .scale), .{ mem.ceil(output_len, scale_threads), 1, 1 }, scale_threads, .{ output.address, output_len, g.incy, beta });
    }
    if (split_view) |s| {
        switch (s.parts) {
            inline else => |parts| {
                const count = @backingInt(parts);
                const plan = comptime gemv_plan.splitPlan(T, parts);
                const threads = 256;
                try mem.launch(d, plan.partial, .{ mem.ceil(output_len, plan.tile.blockRows()), count, 1 }, plan.tile.threads, .{ matrix.address, input.address, s.workspace.address, output_len, reduction_len, g.lda, g.incx });
                return mem.launch(d, plan.finish, .{ mem.ceil(output_len, threads), 1, 1 }, threads, .{ s.workspace.address, output.address, output_len, g.incy, alpha, beta });
            },
        }
    }
    const args = .{ matrix.address, input.address, output.address, output_len, reduction_len, g.lda, g.incx, g.incy, alpha, beta };
    if (g.reduction == .tile_tree) {
        const Tree = gemv_plan.RegisterTree;
        if (Tree.choose(T, output_len, reduction_len, matrix_span, x_span)) |selected| {
            inline for (comptime Tree.variants(T)) |tree| {
                if (selected == tree) return mem.launch(d, tree.symbol(T), .{ mem.ceil(output_len, tree.blockRows()), 1, 1 }, tree.threads(), args);
            }
            unreachable;
        }
        if (usePackedTile(T, g, matrix.address, matrix_span, x_span)) {
            const tile = comptime gemv_plan.packedTile(T);
            return mem.launch(d, gemv_plan.name(T, .n_packed), .{ mem.ceil(output_len, tile.blockRows()), 1, 1 }, tile.threads, args);
        }
        const tile = comptime gemv_plan.normalTile(T);
        const grid: [3]u32 = .{ mem.ceil(output_len, tile.blockRows()), 1, 1 };
        if (comptime T == f32) {
            if (useShortIndices(T, output_len, reduction_len, matrix_span, x_span))
                return mem.launch(d, gemv_plan.name(T, .n_tile32), grid, tile.threads, args);
        }
        return mem.launch(d, gemv_plan.name(T, .n_tile), grid, tile.threads, args);
    }
    const scalar_threads = 64;
    const scalar_grid: [3]u32 = .{ mem.ceil(output_len, scalar_threads), 1, 1 };
    if (!transposed) return mem.launch(d, gemv_plan.name(T, .n), scalar_grid, scalar_threads, args);
    if (g.reduction == .ordered_fma) return mem.launch(d, gemv_plan.name(T, .t), scalar_grid, scalar_threads, args);
    if (g.reduction == .block_tree) {
        const grid_width = gemv_plan.transpose_grid_width;
        const grid: [3]u32 = .{ @min(output_len, grid_width), mem.ceil(output_len, grid_width), 1 };
        return mem.launch(d, gemv_plan.name(T, .t_block), grid, gemv_plan.transpose_block_threads, args);
    }
    const warp_grid: [3]u32 = .{ mem.ceil(output_len, gemv_plan.transpose_warp_columns), 1, 1 };
    return mem.launch(d, gemv_plan.name(T, .t_warp), warp_grid, gemv_plan.transpose_warp_threads, args);
}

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
const RunRegions = struct {
    left: mem.Region,
    right: mem.Region,
    result: mem.Region,
};

fn regions(comptime T: type, d: *Device, g: Gemm, active: bool, a: Buffer(T), b: Buffer(T), c: Buffer(T)) Error!RunRegions {
    const lhs = g.layout.left(g.m, g.k);
    const rhs = g.layout.right(g.n, g.k);
    const left = try d.region(T, a, if (active) try mem.extent(lhs.rows, lhs.columns, g.lda) else 0);
    const right = try d.region(T, b, if (active) try mem.extent(rhs.rows, rhs.columns, g.ldb) else 0);
    const result = try d.region(T, c, try mem.extent(g.m, g.n, g.ldc));
    try left.disjoint(result);
    try right.disjoint(result);
    return .{ .left = left, .right = right, .result = result };
}

const Split = gemm_plan.Split;
fn splitPlan(g: Gemm) Error!Split {
    if (g.layout != .nt or g.accumulation != .fp64_split) return error.UnsupportedMode;
    return Split.init(g.m, g.n, g.k) orelse error.UnsupportedLength;
}

/// Required number of f64 elements for an explicitly split NT product.
pub fn gemmSplitWorkspaceLen(g: Gemm) Error!usize {
    return (try splitPlan(g)).workspace_len;
}

/// Compute C = alpha*A*Bᵀ + beta*C using FP64 MMA and a fixed reduction
/// tree. Supply active inputs and a distinct workspace. All four buffers
/// remain live on the device until the stream completes. This also applies
/// after a launch error because an earlier stage may already be queued.
pub fn gemmSplit(d: *Device, g: Gemm, alpha: f64, a: Buffer(f64), b: Buffer(f64), beta: f64, c: Buffer(f64), workspace: Buffer(f64)) Error!void {
    const config = try splitPlan(g);
    if (mem.isZero(alpha)) return error.UnsupportedMode;
    const buffers = try regions(f64, d, g, true, a, b, c);
    const tmp = try d.region(f64, workspace, config.workspace_len);
    try tmp.disjoint(buffers.left);
    try tmp.disjoint(buffers.right);
    try tmp.disjoint(buffers.result);
    switch (config.width) {
        inline else => |width| try mem.sequence(d, &.{ width.name(), Split.merge }, .{
            .{ .grid = config.partial_grid, .threads = Split.threads },
            .{ .grid = config.merge_grid, .threads = Split.merge_threads },
        }, .{
            .{ buffers.left.address, buffers.right.address, tmp.address, g.m, g.n, g.k, g.lda, g.ldb, config.parts },
            .{ tmp.address, buffers.result.address, g.m, g.n, g.ldc, config.parts, alpha, beta },
        }),
    }
}

/// C = alpha*op(A)*op(B) + beta*C. Input buffers may be shared. A and B are
/// not read when alpha or K is zero. beta=0 never reads the old C.
pub fn gemm(comptime T: type, d: *Device, g: Gemm, alpha: T, a: Buffer(T), b: Buffer(T), beta: T, c: Buffer(T)) Error!void {
    comptime mem.real(T);
    const active = !mem.isZero(alpha) and g.k != 0 and g.m != 0 and g.n != 0;
    if (g.accumulation == .fp64_split) return error.UnsupportedMode;
    const buffers = try regions(T, d, g, active, a, b, c);
    const left = buffers.left;
    const right = buffers.right;
    const result = buffers.result;
    const requested = try gemm_plan.select(T, g, left.address, right.address, d.binding.limits.multiprocessors);
    if (g.m == 0 or g.n == 0 or (!active and mem.isOne(beta))) return;
    const kind = switch (requested) {
        inline else => |variant| blk: {
            const kernel = comptime variant.kernel();
            if (comptime kernel.legacy) |prior| {
                if (!try mem.optionalKernelAvailable(d, kernel.name)) break :blk prior;
            }
            break :blk variant;
        },
    };
    switch (kind) {
        inline else => |variant| {
            const kernel = comptime variant.kernel();
            if (comptime kernel.scalar != T) return error.UnsupportedPrecision;
            const tile = kernel.tile;
            for (0..tile.sliceCount(g.n)) |i| {
                const part = tile.slice(g.m, g.n, @intCast(i));
                const b_addr = if (active) right.address + part.byteOffset(T, g.layout.rightStep(g.ldb)) else right.address;
                const c_addr = result.address + part.byteOffset(T, g.ldc);
                try mem.launch(d, kernel.name, part.grid, tile.threads, .{
                    left.address, b_addr, c_addr, g.m, part.columns, g.k, g.lda, g.ldb, g.ldc, alpha, beta,
                });
            }
        },
    }
}

fn usePackedTile(comptime T: type, g: Gemv, address: u64, matrix_span: u64, x_span: u64) bool {
    const tile = comptime gemv_plan.packedTile(T);
    // A 16-byte load must stay inside one column, including the final
    // column of a sliced buffer. x and y may each have an arbitrary stride.
    if (address % 16 != 0 or g.lda % tile.width != 0 or g.m % tile.width != 0) return false;
    // Wider loads reduce the number of blocks. Keep scalar lanes when the
    // output is too short to sustain enough independent column chains.
    if (g.m < 2048 or (T == f32 and g.m < 6144 and g.n > 768)) return false;
    return tile.fits(g.n, matrix_span, x_span);
}

fn useShortIndices(comptime T: type, rows: u32, depth: u32, matrix_span: u64, x_span: u64) bool {
    const tile = comptime gemv_plan.shortTile();
    // The two entries have identical lane mapping, FMA order and stores.
    // Shorter offsets help FP32 until the grid has enough rows to hide
    // the address arithmetic. Large and strided inputs retain full reach.
    return T == f32 and rows <= 8192 and tile.fits(depth, matrix_span, x_span);
}

test "GEMV checks both input spans and the last unrolled guard before narrowing" {
    const t = @import("std").testing;
    const span: u64 = 1 << 32;
    const last_depth: u32 = (1 << 32) - 256;
    try t.expect(useShortIndices(f32, 1, last_depth, span, span));
    try t.expect(!useShortIndices(f32, 1, last_depth + 1, span, span));
    try t.expect(!useShortIndices(f32, 1, 2, span + 1, 2));
    try t.expect(!useShortIndices(f32, 1, 2, 2, span + 1));
    try t.expect(!useShortIndices(f32, 1, 2, 0, 2));
    try t.expect(!useShortIndices(f32, 1, 2, 2, 0));
    try t.expect(useShortIndices(f32, 8192, 2048, 8192 * 2048, 2048));
    try t.expect(!useShortIndices(f32, 8193, 2048, 8193 * 2048, 2048));
    try t.expect(!useShortIndices(f64, 128, 128, 128 * 128, 128));

    const Tree = gemv_plan.RegisterTree;
    try t.expect(Tree.choose(f32, 8192, 16, span, span) == .row);
    try t.expect(Tree.choose(f32, 32767, 17, span, span) == .quad);
    try t.expect(Tree.choose(f32, 32768, 32, span, span) == .pair);
    try t.expect(Tree.choose(f32, 1, 16, span + 1, 16) == null);
    try t.expect(Tree.choose(f32, 1, 17, span, span + 1) == null);
    try t.expect(Tree.choose(f64, 1, 8, span + 1, span + 1) == .row);
    try t.expect(Tree.choose(f64, 16383, 9, span, span) == .quad);
    try t.expect(Tree.choose(f64, 16384, 16, span, span) == .row);
    try t.expect(Tree.choose(f64, 16384, 17, span + 1, span) == null);
    try t.expect(Tree.choose(f64, 1, 33, 33, 33) == null);
    try t.expect(Tree.choose(f64, 1, 0, 0, 0) == null);
    inline for (.{ f32, f64 }) |T| {
        inline for (comptime Tree.variants(T)) |tree| {
            try t.expectEqual(tree.threads(), tree.blockRows() * @backingInt(tree));
            try t.expectEqual(0, tree.threads() % 32);
        }
    }
}

test "packed GEMV requires aligned complete rows and a representable last element" {
    const t = @import("std").testing;
    const span: u64 = 1 << 32;
    var g = Gemv{ .m = 2048, .n = 768, .lda = 2052, .incx = 3, .incy = 2 };
    try t.expect(usePackedTile(f32, g, 16, span, span));
    try t.expect(!usePackedTile(f32, g, 20, span, span));
    try t.expect(!usePackedTile(f32, g, 16, span + 1, span));
    try t.expect(!usePackedTile(f32, g, 16, span, span + 1));
    try t.expect(usePackedTile(f64, g, 16, span + 1, span + 1));
    try t.expect(!usePackedTile(f64, g, 24, span, span));
    g.lda = 2050;
    try t.expect(!usePackedTile(f32, g, 16, span, span));
    try t.expect(usePackedTile(f64, g, 16, span, span));
    g.m = 2049;
    try t.expect(!usePackedTile(f64, g, 16, span, span));
    g.lda = 8192;
    g.m = 2050;
    try t.expect(!usePackedTile(f32, g, 16, span, span));
    g.m = 4096;
    g.n = 769;
    try t.expect(!usePackedTile(f32, g, 16, span, span));
    g.m = 6144;
    try t.expect(usePackedTile(f32, g, 16, span, span));
}

test "GEMV validates view spans and no-op tokens without a CUDA context" {
    const t = @import("std").testing;
    var slots = [_]mem.Slot{.{ .address = 4096, .bytes = 32 * @sizeOf(f32), .generation = 1, .kind = .scalar32 }};
    var d: Device = .{ .session = 1, .slots = &slots };
    d.owner = &d;
    // Test only rejected calls and no-ops. No view may reach a CUDA launch.
    const arena = Buffer(f32){ .token = .{ .owner = &d, .session = 1, .index = 0, .generation = 1 }, .offset = 0, .len = 32 };
    const a = try arena.slice(0, 6);
    const x = try arena.slice(12, 14);
    const y = try arena.slice(16, 18);
    const empty = try arena.slice(0, 0);
    const g = Gemv{ .m = 2, .n = 3, .lda = 2 };
    try t.expectError(error.BufferTooSmall, gemv(f32, &d, g, 1, a, x, 0, y));
    var transposed = g;
    transposed.transpose = .transpose;
    try t.expectError(error.BufferTooSmall, gemv(f32, &d, transposed, 1, a, x, 0, y));
    transposed.incx = 0;
    try t.expectError(error.InvalidStride, gemv(f32, &d, transposed, 1, a, x, 0, y));
    try t.expectError(error.AliasingNotAllowed, gemv(f32, &d, g, 1, a, try arena.slice(12, 15), 0, try arena.slice(5, 7)));
    try gemv(f32, &d, .{ .m = 2, .n = 3, .lda = 0, .incx = 0 }, -0.0, empty, empty, 1, y);
    var stale = empty;
    stale.token.generation = 0;
    try t.expectError(error.StaleBuffer, gemv(f32, &d, g, 0, stale, empty, 1, y));
    transposed.reduction = .tile_tree;
    try t.expectError(error.UnsupportedMode, gemv(f32, &d, transposed, 1, a, x, 0, y));
    try gemv(f32, &d, .{ .m = 2, .n = 3, .lda = 0, .incx = 0, .reduction = .tile_tree }, -0.0, empty, empty, 1, y);
    var tiled = g;
    tiled.reduction = .tile_tree;
    const wide_x = try arena.slice(12, 15);
    try t.expectEqual(16, try gemvSplitWorkspaceLen(g.m, .eight));
    try t.expectEqual(32, try gemvSplitWorkspaceLen(g.m, .sixteen));
    var invalid_n = g;
    invalid_n.reduction = .block_tree;
    try t.expectError(error.UnsupportedMode, gemv(f32, &d, invalid_n, 1, a, wide_x, 0, y));
    try t.expectError(error.UnsupportedMode, gemvSplit(f32, &d, g, .eight, 1, a, wide_x, 0, y, empty));
    try t.expectError(error.BufferTooSmall, gemvSplit(f32, &d, tiled, .eight, 1, a, wide_x, 0, y, empty));
    try t.expectError(error.AliasingNotAllowed, gemvSplit(f32, &d, tiled, .eight, 1, a, wide_x, 0, y, try arena.slice(0, 16)));
    try gemvSplit(f32, &d, tiled, .eight, 0, empty, empty, 1, y, empty);
    try t.expectEqual(5, try vectorExtent(3, 2));
    try t.expectEqual(0, try vectorExtent(0, 0));
    if (@sizeOf(usize) == 8) {
        try t.expectEqual(0x1_0000_0001, try vectorExtent(3, 0x8000_0000));
    } else {
        try t.expectError(error.SizeOverflow, vectorExtent(3, 0x8000_0000));
    }
}
