// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Contiguous f64 row fragments for ordered sums. Each vector accumulates
//! independent columns. The last vector ends exactly at the fragment end.
const std = @import("std");
const cpu = @import("builtin").target.cpu;
const wide = cpu.arch == .x86_64 and std.Target.x86.featureSetHas(cpu.features, .avx512f);
const native = @min(8, std.simd.suggestVectorLength(f64) orelse 1);

pub const Operation = enum { gather, accumulate, stencil };

/// Wide contiguous updates amortize the index load. Gather and irregular
/// stencil tails favor smaller vectors that fetch fewer duplicate lanes.
/// Keep one register block for a complete row whenever it fits.
pub inline fn visit(comptime op: Operation, width: usize, row: anytype) void {
    if (wide) {
        switch (op) {
            .accumulate => return visitBlocks(8, 10, width, row),
            .stencil => if (width <= 24 and width % 8 == 0)
                return visitBlocks(8, 3, width, row),
            .gather => {},
        }
        return visitBlocks(4, 17, width, row);
    }
    visitBlocks(native, if (cpu.arch == .x86_64) 12 else 17, width, row);
}

// Disjoint channel weights can share one indirect load. Leave room
// for the source fragment and broadcasts alongside the accumulators.
pub const many_registers = wide or cpu.arch == .aarch64;
pub const pair_updates = cpu.arch == .aarch64 or
    (cpu.arch == .x86_64 and std.Target.x86.featureSetHas(cpu.features, .fma));
pub const wide_group = 8;
pub const group_rows = if (wide) wide_group else 4;
pub const prefetch_distance = if (wide) 8 else 16;

pub inline fn visitShared(comptime channels: usize, width: usize, row: anytype) void {
    const registers = if (many_registers) 24 else 12;
    visitBlocks(if (wide) 8 else native, registers / channels, width, row);
}

fn visitBlocks(comptime lanes: usize, comptime capacity: usize, width: usize, row: anytype) void {
    const limit = capacity * lanes;
    var first: usize = 0;
    while (width - first > limit) : (first += limit) {
        row.block(Fragment(lanes, capacity), first, limit);
    }
    const size = width - first;
    if (size >= lanes) {
        const n = 1 + (size - 1) / lanes;
        switch (n) {
            inline 1...capacity => |count| row.block(Fragment(lanes, count), first, size),
            else => unreachable,
        }
    } else {
        while (first < width) : (first += 1) row.block(Fragment(1, 1), first, 1);
    }
}

/// For kernels that select a register count once before traversing a grid.
/// The last vector ends at the logical row boundary, even for an odd width.
pub fn Fragment(comptime n: usize, comptime count: usize) type {
    const Vec = @Vector(n, f64);
    return struct {
        values: [count]Vec,
        last: usize,

        // For a partial tail the last vector overlaps its predecessor.
        // All accumulators read before any store, so the shared columns
        // receive identical values and never accumulate a term twice.
        inline fn at(self: *const @This(), comptime i: usize) usize {
            return if (i + 1 == count) self.last else i * n;
        }

        pub inline fn zero(size: usize) @This() {
            return .{ .values = @splat(@splat(0)), .last = size - n };
        }

        pub inline fn load(source: [*]const f64, size: usize) @This() {
            var self: @This() = .{ .values = undefined, .last = size - n };
            inline for (0..count) |i| self.values[i] = source[self.at(i)..][0..n].*;
            return self;
        }

        pub inline fn scale(self: *@This(), factor: f64) void {
            @setFloatMode(.strict);
            const alpha: Vec = @splat(factor);
            inline for (&self.values) |*v| v.* = alpha * v.*;
        }

        inline fn update(self: *@This(), comptime i: usize, fused: bool, factor: f64, value: Vec) void {
            @setFloatMode(.strict);
            const alpha: Vec = @splat(factor);
            const acc = self.values[i];
            self.values[i] = if (fused) @mulAdd(Vec, alpha, value, acc) else alpha * value + acc;
        }

        pub inline fn add(self: *@This(), fused: bool, factor: f64, source: [*]const f64) void {
            inline for (0..count) |i|
                self.update(i, fused, factor, source[self.at(i)..][0..n].*);
        }

        /// Consume each loaded vector across all destinations before
        /// fetching the next. Only one source vector needs to stay live.
        pub inline fn addShared(sums: anytype, fused: bool, factors: [sums.len]f64, source: [*]const f64) void {
            inline for (0..count) |i| {
                const value: Vec = source[sums[0].at(i)..][0..n].*;
                inline for (sums, factors) |*sum, factor| sum.update(i, fused, factor, value);
            }
        }

        pub inline fn store(self: *const @This(), target: [*]f64) void {
            inline for (0..count) |i| target[self.at(i)..][0..n].* = self.values[i];
        }
    };
}
