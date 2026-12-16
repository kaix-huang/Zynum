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

fn Fragment(comptime n: usize, comptime count: usize) type {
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

        pub inline fn add(self: *@This(), fused: bool, factor: f64, source: [*]const f64) void {
            @setFloatMode(.strict);
            const alpha: Vec = @splat(factor);
            inline for (0..count) |i| {
                const value: Vec = source[self.at(i)..][0..n].*;
                const acc = self.values[i];
                self.values[i] = if (fused) @mulAdd(Vec, alpha, value, acc) else alpha * value + acc;
            }
        }

        pub inline fn store(self: *const @This(), target: [*]f64) void {
            inline for (0..count) |i| target[self.at(i)..][0..n].* = self.values[i];
        }
    };
}
