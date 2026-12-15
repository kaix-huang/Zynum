// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Explicitly owned reusable CSR execution for normal real SpMV.
const std = @import("std");
const execution = @import("zynum-execution");
const views = @import("views.zig");
const product = @import("core/product.zig");
const patterns = @import("../patterns/root.zig");
const storage = @import("../numerics/storage.zig");

const InitError = views.Error || std.mem.Allocator.Error;
const ExecuteError = views.Error || execution.AdmissionError;

fn range(comptime T: type, values: []const T) views.Error!storage.ByteRange {
    return storage.byteRange(@intFromPtr(values.ptr), try storage.byteLength(values.len, @sizeOf(T)));
}

fn rejectOverlap(a: storage.ByteRange, b: storage.ByteRange) views.Error!void {
    if (storage.overlaps(a, b)) return error.AliasingNotAllowed;
}

fn checkedAdd(a: usize, b: usize) views.Error!usize {
    return std.math.add(usize, a, b) catch error.SizeOverflow;
}

fn checkedAlign(at: usize, alignment: usize) views.Error!usize {
    const remainder = at & (alignment - 1);
    return if (remainder == 0) at else checkedAdd(at, alignment - remainder);
}

const Part = struct { offset: usize, bytes: usize };
const Layout = struct {
    bytes: usize = 0,

    fn reserve(self: *Layout, comptime U: type, count: usize) views.Error!Part {
        const offset = try checkedAlign(self.bytes, @alignOf(U));
        const len = try storage.byteLength(count, @sizeOf(U));
        self.bytes = try checkedAdd(offset, len);
        return .{ .offset = offset, .bytes = len };
    }
};

fn region(comptime U: type, payload: []u8, part: Part) []U {
    const bytes: []align(@alignOf(U)) u8 = @alignCast(payload[part.offset..][0..part.bytes]);
    return std.mem.bytesAsSlice(U, bytes);
}

const canInterleave = @import("../numerics/floating_point.zig").defaultControls;

/// Copy a checked real CSR matrix into an immutable opaque snapshot using
/// an explicit allocator. The original CSR must stay stable for create.
/// Callers may then change or release any original buffer. Snapshot state
/// is never exposed as a mutable slice. Execute borrows both the snapshot
/// and context synchronously and allocates nothing. The allocator and the
/// snapshot must stay alive through all executions. Destroy exactly once
/// after the final call has returned.
pub fn PreparedCsrVector(comptime T: type, comptime I: type) type {
    if (T != f32 and T != f64) @compileError("Prepared CSR SpMV requires f32 or f64");
    comptime @import("pattern.zig").expectIndexType(I);
    const lane_count = 16 / @sizeOf(T);
    const V = @Vector(lane_count, T);
    const Block = struct {
        begin: usize,
        common: usize,
        tails: [lane_count]usize,
    };
    const State = struct {
        allocator: std.mem.Allocator,
        allocation: []u8,
        rows: usize,
        columns: usize,
        blocks: []const Block,
        ordinals: []const I,
        values: []const T,

        fn addScalar(s: *const @This(), input: []const T, initial: T, first: usize, count: usize, stride: usize) T {
            @setFloatMode(.strict);
            var sum = initial;
            var entry = first;
            for (0..count) |_| {
                const column: usize = @intCast(s.ordinals.ptr[entry]);
                sum += s.values.ptr[entry] * input.ptr[column];
                entry += stride;
            }
            return sum;
        }

        fn executeBlocks(s: *const @This(), input: []const T, output: []T, alpha: T, beta: T) void {
            @setFloatMode(.strict);
            const vectorize = s.rows >= lane_count and canInterleave();
            for (s.blocks, 0..) |block, index| {
                const row = index * lane_count;
                const n = @min(lane_count, s.rows - row);
                var partial: [lane_count]T = @splat(0);
                if (vectorize and block.common != 0) {
                    var sums: V = @splat(0);
                    var entry = block.begin;
                    for (0..block.common) |_| {
                        const a: V = s.values.ptr[entry..][0..lane_count].*;
                        var x: V = undefined;
                        inline for (0..lane_count) |lane| {
                            const col: usize = @intCast(s.ordinals.ptr[entry + lane]);
                            x[lane] = input.ptr[col];
                        }
                        sums += a * x;
                        entry += lane_count;
                    }
                    partial = sums;
                }
                var tail = block.begin + block.common * lane_count;
                for (0..n) |lane| {
                    var sum = partial[lane];
                    if (!vectorize and block.common != 0) {
                        sum = s.addScalar(input, 0, block.begin + lane, block.common, lane_count);
                    }
                    sum = s.addScalar(input, sum, tail, block.tails[lane], 1);
                    product.storeProduct(T, &output.ptr[row + lane], alpha * sum, beta);
                    tail += block.tails[lane];
                }
            }
        }

        fn applyOperator(s: *const @This(), input: []const T, output: []T, _: []T) error{DimensionMismatch}!void {
            // The public operator is a value. Recheck its advertised length
            // against the immutable plan before entering the raw block loop.
            if (input.len != s.columns or output.len != s.rows) return error.DimensionMismatch;
            if (s.values.len == 0) {
                @memset(output, 0);
                return;
            }
            s.executeBlocks(input, output, 1, 0);
        }
    };

    return opaque {
        const Self = @This();
        pub const Source = views.ConstCsrMatrix(T, I);

        pub fn SourceWithOffsets(comptime O: type) type {
            return views.ConstCsrMatrixWithIndexTypes(T, O, I);
        }

        /// Accepts a checked CSR view with scalar T and ordinal type I.
        /// This initial API prepares normal SpMV only.
        pub fn create(allocator: std.mem.Allocator, matrix: anytype) InitError!*const Self {
            const View = @TypeOf(matrix);
            comptime if (View != SourceWithOffsets(View.Offset)) @compileError("Prepared CSR requires a typed Zynum CSR view");
            const source_values = try range(T, matrix.values);
            const source_ordinals = try range(I, matrix.column_indices);
            const source_offsets = try range(View.Offset, matrix.row_offsets);
            // Recheck on every setup, even when constructed by a checked view
            // builder. No unvalidated metadata reaches the packing loop.
            try matrix.check();
            if (matrix.operation != .normal) return error.UnsupportedTransform;
            const count = matrix.values.len;
            const block_count = if (count == 0) 0 else std.math.divCeil(usize, matrix.row_count, lane_count) catch return error.SizeOverflow;

            // Allocate at byte alignment even when a fixed-buffer allocator
            // starts unaligned or already holds an odd-size prefix. Align the
            // payload inside the allocation and retain the exact returned
            // base and length so LIFO allocators can reclaim every byte.
            const alignment = @max(@alignOf(State), @alignOf(Block), @alignOf(I), @alignOf(T));
            var layout: Layout = .{};
            const owner_part = try layout.reserve(State, 1);
            const blocks_part = try layout.reserve(Block, block_count);
            const ordinals_part = try layout.reserve(I, count);
            const values_part = try layout.reserve(T, count);
            // Check an allocator result against the source views before any
            // library write. Allocator.alloc and Allocator.free can poison a
            // byte span, so keep the raw ownership pair until destruction.
            const allocation_bytes = try checkedAdd(layout.bytes, alignment - 1);
            const raw = allocator.rawAlloc(allocation_bytes, .of(u8), @returnAddress()) orelse return error.OutOfMemory;
            const allocation = raw[0..allocation_bytes];
            errdefer allocator.rawFree(allocation, .of(u8), @returnAddress());
            const owned = try range(u8, allocation);
            try rejectOverlap(owned, source_values);
            try rejectOverlap(owned, source_ordinals);
            try rejectOverlap(owned, source_offsets);

            const start = (try checkedAlign(owned.start, alignment)) - owned.start;
            const payload = allocation[start..][0..layout.bytes];
            const owner = &region(State, payload, owner_part)[0];
            const blocks = region(Block, payload, blocks_part);
            const ordinals = region(I, payload, ordinals_part);
            const values = region(T, payload, values_part);
            var cursor: usize = 0;
            for (blocks, 0..) |*block, index| {
                const row = index * lane_count;
                const n = @min(lane_count, matrix.row_count - row);
                var starts: [lane_count]usize = @splat(0);
                var lengths: [lane_count]usize = @splat(0);
                var shared: usize = if (n == lane_count) count else 0;
                for (0..n) |lane| {
                    starts[lane] = @intCast(matrix.row_offsets[row + lane]);
                    lengths[lane] = @as(usize, @intCast(matrix.row_offsets[row + lane + 1])) - starts[lane];
                    shared = @min(shared, lengths[lane]);
                }
                block.* = .{ .begin = cursor, .common = shared, .tails = @splat(0) };
                for (0..shared) |entry| {
                    for (0..n) |lane| {
                        const at = starts[lane] + entry;
                        ordinals[cursor] = matrix.column_indices[at];
                        values[cursor] = matrix.values[at];
                        cursor += 1;
                    }
                }
                for (0..n) |lane| {
                    const size = lengths[lane] - shared;
                    const from = starts[lane] + shared;
                    @memcpy(ordinals[cursor..][0..size], matrix.column_indices[from..][0..size]);
                    @memcpy(values[cursor..][0..size], matrix.values[from..][0..size]);
                    block.tails[lane] = size;
                    cursor += size;
                }
            }
            owner.* = .{
                .allocator = allocator,
                .allocation = allocation,
                .rows = matrix.row_count,
                .columns = matrix.column_count,
                .blocks = blocks,
                .ordinals = ordinals,
                .values = values,
            };
            return @ptrCast(owner);
        }

        fn state(self: *const Self) *const State {
            return @ptrCast(@alignCast(self));
        }

        pub fn destroy(self: *const Self) void {
            const owned = self.state();
            owned.allocator.rawFree(owned.allocation, .of(u8), @returnAddress());
        }

        /// Borrow a square plan as a vector action for generic patterns. Keep
        /// the plan alive through every use of the returned operator and any
        /// composition that references it. The action needs no private
        /// workspace and runs under the invoking pattern's admission.
        pub fn asOperator(self: *const Self) error{DimensionMismatch}!patterns.Operator(T) {
            const s = self.state();
            if (s.rows != s.columns) return error.DimensionMismatch;
            return patterns.Operator(T).fromCallbackWithStorage(State, s, s.rows, 0, s.allocation, State.applyOperator);
        }

        /// Validate fresh spans and admit one operation on the supplied context.
        /// Results are published in row order, and each row's reduction order
        /// and alpha/beta expression remain the checked CSR contract.
        pub fn execute(self: *const Self, context: *execution.Context, input: []const T, output: []T, alpha: T, beta: T) ExecuteError!void {
            const s = self.state();
            if (input.len != s.columns or output.len != s.rows) return error.DimensionMismatch;
            const out = try range(T, output);
            const in = try range(T, input);
            const ctx = try storage.byteRange(@intFromPtr(context), @sizeOf(execution.Context));
            // Protect the header, typed data, alignment padding and
            // leading/trailing slack as one owned range.
            const owned = try range(u8, s.allocation);
            try rejectOverlap(out, in);
            try rejectOverlap(ctx, in);
            try rejectOverlap(ctx, out);
            try rejectOverlap(out, owned);
            try rejectOverlap(in, owned);
            try rejectOverlap(ctx, owned);

            var operation = try context.begin();
            defer operation.end();
            if (alpha == 0 or s.values.len == 0) {
                product.scaleOutput(T, output, beta);
                return;
            }
            s.executeBlocks(input, output, alpha, beta);
        }
    };
}
