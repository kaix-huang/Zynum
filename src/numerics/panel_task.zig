// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One immutable task format for baseline and ISA-specific kernels in the
//! same build. All SIMD values stay local to the kernel. A task owns no
//! provider state and may write only the output rows mapped by its assigned task range.
const cpu = @import("builtin").target.cpu;
const avx512 = cpu.arch == .x86_64 and @import("std").Target.x86.featureSetHas(cpu.features, .avx512f);
const rows = @import("../sparse/indexed_rows.zig");
const stencil = @import("../poisson/periodic_stencil.zig");

pub const IndexedRow = rows.Row;
pub const Entry = rows.Entry;
pub const Compressed = rows.Compressed;
pub const Stencil = stencil.Spec;
pub const Arithmetic = stencil.Arithmetic;

pub const Action = union(enum) {
    /// Overwrite output rows, accumulating contributions from positive zero.
    gather: []const IndexedRow,
    /// Continue from existing output in the stored order of each row.
    accumulate: Compressed,
    /// Neighbor order is x, y, z and then increasing distance, positive first.
    stencil: Stencil,
};

// Only the admission layer can resolve a plan to a trusted snapshot.
// Neither task path carries a context or a provider lease.
pub const Step = struct {
    previous: []const f64,
    // Empty keeps only the recurrent state. A nonempty destination either
    // receives a copy or accumulates a weighted term.
    series: []f64 = &.{},
    weight: ?f64 = null,

    fn finish(self: Step, panel: Panel, first: usize, last: usize) void {
        const start = first * panel.width;
        const end = last * panel.width;
        const state = panel.output[start..end];
        const old = self.previous[start..end];
        if (self.series.len == 0) {
            advanceState(panel.width, state, old);
        } else if (self.weight) |w| {
            update(state, old, self.series[start..end], w, .weighted);
        } else {
            update(state, old, self.series[start..end], 0, .copy);
        }
    }

    // Only the state changes here. A 16-column row consists of two
    // independent vectors even when a worker receives an unaligned slice.
    inline fn advanceState(width: usize, noalias state: []f64, noalias old: []const f64) void {
        if (avx512 and @import("builtin").target.os.tag == .linux and width == 16)
            return advanceState16(state, old);
        update(state, old, &.{}, 0, .none);
    }

    noinline fn advanceState16(noalias state: []f64, noalias old: []const f64) void {
        @setFloatMode(.strict);
        const V = @Vector(8, f64);
        const lanes = @typeInfo(V).vector.len;
        const two: V = @splat(2);
        var i: usize = 0;
        while (state.len - i >= lanes) : (i += lanes) {
            const h: V = state[i..][0..lanes].*;
            const previous: V = old[i..][0..lanes].*;
            state[i..][0..lanes].* = two * h - previous;
        }
        update(state[i..], old[i..], &.{}, 0, .none);
    }

    const Mode = enum { none, copy, weighted };

    // The sparse kernel consumes all of the ordered terms before this
    // post-operation sees the completed fragment. At admitted W8,
    // four NEON vectors or one ZMM fill the row without overlapping.
    fn Continuation(comptime mode: Mode) type {
        return struct {
            step: Step,

            pub inline fn store(self: @This(), sum: anytype, output: [*]f64, start: usize) void {
                @import("std").debug.assert(sum.values.len == 4 and sum.last == 6);
                inline for (sum.values, 0..) |h, j| {
                    const offset = 2 * j;
                    self.storeVector(h, output + offset, start + offset);
                }
            }

            pub inline fn storeVector(self: @This(), h: anytype, output: [*]f64, start: usize) void {
                self.step.finishVector(mode, h, output, start);
            }

            pub inline fn empty(self: @This(), output: []f64, start: usize) void {
                const end = start + output.len;
                update(output, self.step.previous[start..end], if (mode == .none) &.{} else self.step.series[start..end], if (mode == .weighted) self.step.weight.? else 0, mode);
            }
        };
    }

    inline fn finishVector(self: Step, mode: Mode, h: anytype, output: [*]f64, start: usize) void {
        @setFloatMode(.strict);
        const V = @TypeOf(h);
        const lanes = @typeInfo(V).vector.len;
        const old: V = self.previous[start..][0..lanes].*;
        const value = @as(V, @splat(2)) * h - old;
        output[0..lanes].* = value;
        switch (mode) {
            .none => {},
            .copy => self.series[start..][0..lanes].* = value,
            .weighted => {
                const dest = self.series[start..][0..lanes];
                const weight: V = @splat(self.weight.?);
                dest.* = @as(V, dest.*) + weight * value;
            },
        }
    }

    // One wide instantiation of the sparse loop covers all ordinary step
    // modes. Only the final publication needs to select a destination.
    const WideContinuation = struct {
        step: Step,
        mode: Mode,

        pub inline fn store(self: @This(), sum: anytype, output: [*]f64, start: usize) void {
            @import("std").debug.assert(sum.values.len == 1 and sum.last == 0);
            self.storeVector(sum.values[0], output, start);
        }

        pub inline fn storeVector(self: @This(), h: anytype, output: [*]f64, start: usize) void {
            self.step.finishVector(self.mode, h, output, start);
        }

        pub inline fn empty(self: @This(), output: []f64, start: usize) void {
            const end = start + output.len;
            switch (self.mode) {
                inline else => |mode| update(output, self.step.previous[start..end], if (mode == .none) &.{} else self.step.series[start..end], if (mode == .weighted) self.step.weight.? else 0, mode),
            }
        }
    };

    fn scatterWith(self: Step, comptime mode: Mode, snapshot: anytype, coefficients: []const f64, panel: Panel, first: usize, last: usize) void {
        const post = Continuation(mode){ .step = self };
        if (panel.arithmetic == .fused)
            snapshot.applyContinuedW8(true, coefficients, panel.output, first, last, post)
        else
            snapshot.applyContinuedW8(false, coefficients, panel.output, first, last, post);
    }

    fn tryScatter(self: Step, snapshot: anytype, coefficients: []const f64, panel: Panel, first: usize, last: usize) bool {
        const os = @import("builtin").target.os.tag;
        const wide = os == .linux and avx512;
        if (comptime !(cpu.arch == .aarch64 and os == .macos or wide)) return false;
        if (panel.width != 8) return false;
        if (comptime wide) {
            const mode: Mode = if (self.series.len == 0) .none else if (self.weight != null) .weighted else .copy;
            const post = WideContinuation{ .step = self, .mode = mode };
            if (panel.arithmetic == .fused)
                snapshot.applyContinuedW8(true, coefficients, panel.output, first, last, post)
            else
                snapshot.applyContinuedW8(false, coefficients, panel.output, first, last, post);
            return true;
        }
        if (self.series.len == 0) {
            self.scatterWith(.none, snapshot, coefficients, panel, first, last);
        } else if (self.weight != null) {
            self.scatterWith(.weighted, snapshot, coefficients, panel, first, last);
        } else {
            self.scatterWith(.copy, snapshot, coefficients, panel, first, last);
        }
        return true;
    }

    fn update(noalias state: []f64, noalias old: []const f64, noalias dest: []f64, weight: f64, comptime mode: Mode) void {
        @setFloatMode(.strict);
        for (state, old, 0..) |*y, p, i| {
            const value = 2.0 * y.* - p;
            y.* = value;
            switch (mode) {
                .none => {},
                .copy => dest[i] = value,
                // Summation is independent of the stencil contraction policy.
                .weighted => dest[i] += weight * value,
            }
        }
    }
};

pub const SeriesTerm = struct {
    output: []f64,
    weight: f64,
    imaginary: bool,

    const std = @import("std");
    const vector_lanes = if (avx512) 8 else @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 1));
    const V = @Vector(vector_lanes, f64);
    const vector_count = 8;
    const block = vector_lanes * vector_count;
    const swap: @Vector(vector_lanes, i32) = blk: {
        var mask: @Vector(vector_lanes, i32) = undefined;
        for (0..vector_lanes) |j| mask[j] = @intCast(j ^ 1);
        break :blk mask;
    };
    const even: @Vector(vector_lanes, bool) = blk: {
        var mask: @Vector(vector_lanes, bool) = undefined;
        for (0..vector_lanes) |j| mask[j] = j % 2 == 0;
        break :blk mask;
    };

    inline fn finishAll(step: Step, panel: Panel, first: usize, last: usize, terms: []const SeriesTerm) void {
        // Keep the original traversals for tiny spans and CPU tiers with
        // fewer vector registers. The admitted paths use eight vectors.
        if ((avx512 or cpu.arch == .aarch64) and (last - first) * panel.width >= @max(256, 2 * block)) {
            advance(step, panel, first, last, terms);
        } else {
            step.finish(panel, first, last);
            for (terms) |term| term.finish(panel, first, last);
        }
    }

    // Process at most two independent streams per traversal. The first
    // traversal also advances the recurrence; later pairs consume the
    // already rounded state without rereading the old panel.
    noinline fn advance(step: Step, panel: Panel, first: usize, last: usize, terms: []const SeriesTerm) void {
        const start = first * panel.width;
        const end = last * panel.width;
        const state = panel.output[start..end];
        const old = step.previous[start..end];
        if (terms.len == 1) {
            applyGroup(1, true, state, old, start, terms[0..1]);
            return;
        }
        applyGroup(2, true, state, old, start, terms[0..2]);
        var i: usize = 2;
        while (terms.len - i >= 2) : (i += 2)
            applyGroup(2, false, state, &.{}, start, terms[i..][0..2]);
        if (i != terms.len)
            applyGroup(1, false, state, &.{}, start, terms[i..][0..1]);
    }

    fn applyGroup(comptime count: usize, comptime update: bool, noalias state: []f64, noalias old: []const f64, first: usize, terms: *const [count]SeriesTerm) void {
        var flags: usize = 0;
        inline for (0..count) |j|
            flags |= @as(usize, @intFromBool(terms[j].imaginary)) << j;
        switch (flags) {
            inline 0...((1 << count) - 1) => |mask| return applyGroupMode(count, update, mask, state, old, first, terms),
            else => unreachable,
        }
    }

    fn applyGroupMode(comptime count: usize, comptime update: bool, comptime mask: usize, noalias state: []f64, noalias old: []const f64, first: usize, terms: *const [count]SeriesTerm) void {
        @setFloatMode(.strict);
        var dst: [count][*]f64 = undefined;
        var weights: [count]V = undefined;
        inline for (0..count) |j| {
            dst[j] = terms[j].output.ptr + first;
            const w: V = @splat(terms[j].weight);
            weights[j] = if ((mask >> j) & 1 != 0) @select(f64, even, -w, w) else w;
        }
        const two: V = @splat(2);
        var i: usize = 0;
        while (state.len - i >= block) : (i += block) {
            var wave: [vector_count]V = undefined;
            inline for (0..vector_count) |v| {
                const pos = i + v * vector_lanes;
                const x: V = state[pos..][0..vector_lanes].*;
                const y = if (update) two * x - @as(V, old[pos..][0..vector_lanes].*) else x;
                if (update) state[pos..][0..vector_lanes].* = y;
                wave[v] = y;
            }
            inline for (0..count) |j| {
                inline for (0..vector_count) |v| {
                    const pos = i + v * vector_lanes;
                    const value = if ((mask >> j) & 1 != 0) @shuffle(f64, wave[v], undefined, swap) else wave[v];
                    const dest = dst[j][pos..][0..vector_lanes];
                    const before: V = dest.*;
                    dest.* = before + weights[j] * value;
                }
            }
        }
        // A span may end at any complex pair, independently of vector width.
        // Only this short suffix uses the existing scalar/portable loops.
        if (i < state.len) {
            const tail = state[i..];
            if (update) Step.update(tail, old[i..], &.{}, 0, .none);
            inline for (0..count) |j| {
                const dest = dst[j][i..][0..tail.len];
                if ((mask >> j) & 1 != 0) {
                    rotated(tail, dest, terms[j].weight);
                } else {
                    weighted(tail, dest, terms[j].weight);
                }
            }
        }
    }

    fn finish(self: SeriesTerm, panel: Panel, first: usize, last: usize) void {
        const start = first * panel.width;
        const end = last * panel.width;
        if (self.imaginary) {
            rotated(panel.output[start..end], self.output[start..end], self.weight);
        } else {
            weighted(panel.output[start..end], self.output[start..end], self.weight);
        }
    }

    fn weighted(noalias state: []const f64, noalias output: []f64, weight: f64) void {
        @setFloatMode(.strict);
        for (state, output) |value, *dest| dest.* += weight * value;
    }

    fn rotated(noalias state: []const f64, noalias output: []f64, weight: f64) void {
        @setFloatMode(.strict);
        var i: usize = 0;
        while (i < state.len) : (i += 2) {
            output[i] += -weight * state[i + 1];
            output[i + 1] += weight * state[i];
        }
    }
};

/// One writer for a short, ordered sum over (previous, input, next).
/// Missing coefficients must not turn into a multiply by zero: a skipped
/// state can contain nonfinite values and the destination can be signed zero.
pub const WindowTerm = struct {
    output: []f64,
    weights: [3]f64,
    active: u3,
    imaginary: u3,

    pub fn valid(self: WindowTerm) bool {
        if (self.active == 0 or self.imaginary & ~self.active != 0) return false;
        for (self.weights) |w| if (!@import("std").math.isFinite(w)) return false;
        return true;
    }

    fn finishAll(step: Step, panel: Panel, first: usize, last: usize, terms: []const WindowTerm) void {
        const start = first * panel.width;
        const end = last * panel.width;
        var i = start;
        while (i < end) {
            // Keep all three real/imaginary streams in the private cache
            // across destinations. A tile always ends on a complex pair.
            const j = i + @min(end - i, 1024);
            const next = panel.output[i..j];
            const old = step.previous[i..j];
            Step.update(next, old, &.{}, 0, .none);
            const src: [3][]const f64 = .{ old, panel.input[i..j], next };
            for (terms) |term| {
                const dst = term.output[i..j];
                if (term.active == 7 and term.imaginary == 5)
                    accumulateThree(true, dst, src, term.weights)
                else if (term.active == 7 and term.imaginary == 2)
                    accumulateThree(false, dst, src, term.weights)
                else
                    term.remainder(dst, src);
            }
            i = j;
        }
    }

    // Each lane sees exactly three separate multiplies and additions, in
    // the same order as three independent one-state calls.
    noinline fn accumulateThree(comptime odd: bool, noalias dst: []f64, src: [3][]const f64, weights: [3]f64) void {
        @setFloatMode(.strict);
        const lanes = SeriesTerm.vector_lanes;
        const V = SeriesTerm.V;
        var w: [3]V = undefined;
        inline for (0..3) |m| {
            const factor: V = @splat(weights[m]);
            w[m] = if (odd == (m != 1)) @select(f64, SeriesTerm.even, -factor, factor) else factor;
        }
        var i: usize = 0;
        while (dst.len - i >= lanes) : (i += lanes) {
            var y: V = dst[i..][0..lanes].*;
            inline for (0..3) |m| {
                const x: V = src[m][i..][0..lanes].*;
                const value = if (odd == (m != 1)) @shuffle(f64, x, undefined, SeriesTerm.swap) else x;
                y = y + w[m] * value;
            }
            dst[i..][0..lanes].* = y;
        }
        if (i < dst.len) {
            inline for (0..3) |m| {
                if (odd == (m != 1))
                    SeriesTerm.rotated(src[m][i..], dst[i..], weights[m])
                else
                    SeriesTerm.weighted(src[m][i..], dst[i..], weights[m]);
            }
        }
    }

    fn remainder(self: WindowTerm, dst: []f64, src: [3][]const f64) void {
        inline for (0..3) |m| {
            const bit: u3 = 1 << m;
            if (self.active & bit != 0) {
                if (self.imaginary & bit != 0)
                    SeriesTerm.rotated(src[m], dst, self.weights[m])
                else
                    SeriesTerm.weighted(src[m], dst, self.weights[m]);
            }
        }
    }
};

pub const Products = struct {
    seed: []const f64,
    weight: f64,
    result: []f64,
    partials: []f64 = &.{},
    // One partial per physical x-line or one per task. Line indices remain
    // disjoint even if stencil cache blocking changes the traversal order.
    by_line: bool = false,

    fn partial(self: Products, index: usize) []f64 {
        return self.partials[index * self.result.len ..][0..self.result.len];
    }

    fn addSpan(self: Products, step: Step, task_index: usize, panel: Panel, first: usize, last: usize) void {
        switch (panel.width) {
            inline 4, 8, 16, 32 => |w| {
                if (self.result.len == w) {
                    self.accumulate(w, false, step, task_index, panel, first, last);
                } else {
                    self.accumulate(w, true, step, task_index, panel, first, last);
                }
            },
            else => unreachable,
        }
    }

    // Each field follows the physical row order within a strip. Form
    // short sums before merging into the task's single-writer partial.
    fn accumulate(self: Products, comptime width: usize, comptime coupled: bool, step: Step, task_index: usize, panel: Panel, first: usize, last: usize) void {
        @setFloatMode(.strict);
        const std = @import("std");
        const lanes = @min(width, @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 1)));
        const V = @Vector(lanes, f64);
        const blocks = width / lanes;
        const fields = if (coupled) 3 else 1;
        var local = @as([fields * blocks]V, @splat(@splat(0)));
        const scale: V = @splat(self.weight);
        const two: V = @splat(2.0);
        // Bound the four panels once per span. A fixed-size row gives
        // every vector lane a compile-time bound even in safe builds.
        const begin = first * width;
        const end = last * width;
        const states: [][width]f64 = @ptrCast(panel.output[begin..end]);
        const previous: []const [width]f64 = @ptrCast(step.previous[begin..end]);
        const seeds: []const [width]f64 = @ptrCast(self.seed[begin..end]);
        const inputs: []const [width]f64 = @ptrCast(panel.input[begin..end]);
        for (states, previous, seeds, inputs) |*output, *prior, *seed, *input| {
            inline for (0..blocks) |j| {
                const i = j * lanes;
                const state = output[i..][0..lanes];
                const h: V = state.*;
                const old: V = prior[i..][0..lanes].*;
                const y = two * h - old;
                state.* = y;
                const r: V = seed[i..][0..lanes].*;
                local[j] += (scale * r) * y;
                if (coupled) {
                    const x: V = input[i..][0..lanes].*;
                    const wy = scale * y;
                    local[blocks + j] += wy * x;
                    local[2 * blocks + j] += wy * y;
                }
            }
        }
        const dest = self.partial(task_index);
        if (self.by_line) {
            inline for (0..local.len) |j| dest[j * lanes ..][0..lanes].* = local[j];
        } else {
            inline for (0..local.len) |j| {
                const old: V = dest[j * lanes ..][0..lanes].*;
                dest[j * lanes ..][0..lanes].* = old + local[j];
            }
        }
    }

    // Match the contiguous device product policy. Only one group of
    // 32 logical lanes is live at a time (at most 24 KiB). Specialize
    // the admitted result widths so each contiguous stripe of the
    // part scratch can use elementwise CPU vector additions.
    fn finishLines(self: Products, count: usize) void {
        switch (self.result.len) {
            inline 4, 8, 12, 16, 24, 32, 48, 96 => |n| self.finishLinesWidth(n, count),
            else => unreachable,
        }
    }

    fn finishLinesWidth(self: Products, comptime n: usize, count: usize) void {
        @setFloatMode(.strict);
        const std = @import("std");
        const preferred = @min(n, @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 1)));
        const lanes = if (n % preferred == 0) preferred else if (preferred >= 4) 4 else 2;
        const V = @Vector(lanes, f64);
        const columns = n / lanes;
        var sums: [32 * columns]V = undefined;
        // Arrays keep the scratch/result's f64 alignment; do not
        // impose the stronger alignment of a CPU vector on a lease.
        const partials: []const [lanes]f64 = @ptrCast(self.partials);
        const result: [][lanes]f64 = @ptrCast(self.result);
        for (0..8) |group| {
            @memset(&sums, @splat(0));
            var start = group * 32;
            while (start < count) : (start += 256) {
                const active = @min(32, count - start) * columns;
                for (sums[0..active], partials[start * columns ..][0..active]) |*dst, src| dst.* += @as(V, src);
            }
            // Each vector holds adjacent result columns. Combining
            // whole logical lanes preserves the lane-zero dependency
            // tree, without horizontal reassociation of any column.
            inline for (.{ 16, 8, 4, 2, 1 }) |dist| {
                for (sums[0 .. dist * columns], sums[dist * columns ..][0 .. dist * columns]) |*dst, src| dst.* += src;
            }
            if (group == 0) {
                for (result, sums[0..columns]) |*dst, src| dst.* = src;
            } else {
                for (result, sums[0..columns]) |*dst, src| dst.* = @as(V, dst.*) + src;
            }
        }
    }

    pub fn finish(self: Products, count: usize) void {
        @setFloatMode(.strict);
        if (self.by_line) return self.finishLines(count);
        @memset(self.result, 0);
        for (0..count) |i| {
            const part = self.partial(i);
            for (self.result, 0..) |*v, j| v.* += part[j];
        }
    }
};

pub const Work = union(enum) {
    stencil_accumulate: struct {
        spec: Stencil,
        snapshot: *const @import("../sparse/prepared_rows.zig").Snapshot,
        coefficients: []const f64,
        step: ?Step,
        terms: []const SeriesTerm = &.{},
        window: []const WindowTerm = &.{},
        products: ?Products = null,
    },
    borrowed: *const Action,
    prepared: *const @import("../sparse/prepared_rows.zig").Snapshot,
    prepared_gather: struct {
        snapshot: *const @import("../sparse/prepared_gather.zig").Snapshot,
        scale: ?[]const f64,
    },
};

pub const Panel = struct {
    width: usize,
    input: []const f64,
    output: []f64,
    arithmetic: Arithmetic,
};

// A lease gives each partition its own initially unclaimed byte. A
// nonconforming provider cannot run an accumulating partition twice.
pub const Claim = enum(u8) { pending, claimed, unsupported, duplicate };

fn admissible() bool {
    return switch (@import("builtin").target.cpu.arch) {
        .x86_64, .aarch64, .aarch64_be => @import("floating_point.zig").defaultControls(),
        else => true, // Other providers must supply the default environment.
    };
}

pub const Task = extern struct {
    claim: *Claim,
    panel: *const Panel,
    work: *const Work,
    begin: usize,
    end: usize,

    pub fn execute(raw: *const anyopaque, index: usize) void {
        const tasks: [*]const Task = @ptrCast(@alignCast(raw));
        const t = tasks[index];
        const state: Claim = if (admissible()) .claimed else .unsupported;
        if (@cmpxchgStrong(Claim, t.claim, .pending, state, .monotonic, .monotonic) != null) {
            @atomicStore(Claim, t.claim, .duplicate, .monotonic);
            return;
        }
        if (state != .claimed) return;
        const p = t.panel.*;
        switch (t.work.*) {
            .borrowed => |action| switch (action.*) {
                .stencil => |spec| stencil.applyStripValidated(spec, p.width, p.input, p.output, p.arithmetic, t.begin, t.end),
                .gather => |list| t.runRows(.{ .gather = list }),
                .accumulate => |csr| t.runRows(.{ .accumulate = csr }),
            },
            .stencil_accumulate => |op| {
                // Finish consecutive lines while the stencil destination is
                // still resident. Both stages use the same unique writer.
                const nx = op.spec.shape[0];
                const lines = @max(1, (128 * 1024 / @sizeOf(f64)) / (nx * p.width));
                if (op.products) |projection| {
                    if (!projection.by_line) @memset(projection.partial(index), 0);
                }
                var first = t.begin;
                while (first < t.end) {
                    const last = first + @min(t.end - first, lines);
                    stencil.applyStripValidated(op.spec, p.width, p.input, p.output, p.arithmetic, first, last);
                    var spans = stencil.stripSpans(op.spec, p.width, first, last);
                    while (spans.next()) |span| {
                        if (op.products == null and op.terms.len == 0 and op.window.len == 0) {
                            if (op.step) |step| {
                                if (step.tryScatter(op.snapshot, op.coefficients, p, span.begin * nx, span.end * nx)) continue;
                            }
                        }
                        if (p.arithmetic == .fused) {
                            op.snapshot.applyValidated(true, p.width, op.coefficients, p.output, span.begin * nx, span.end * nx);
                        } else {
                            op.snapshot.applyValidated(false, p.width, op.coefficients, p.output, span.begin * nx, span.end * nx);
                        }
                        if (op.window.len != 0) {
                            WindowTerm.finishAll(op.step.?, p, span.begin * nx, span.end * nx, op.window);
                        } else if (op.terms.len != 0) {
                            SeriesTerm.finishAll(op.step.?, p, span.begin * nx, span.end * nx, op.terms);
                        } else if (op.step) |step| {
                            if (op.products) |projection| {
                                if (projection.by_line) {
                                    for (span.begin..span.end) |line| projection.addSpan(step, line, p, line * nx, (line + 1) * nx);
                                } else {
                                    projection.addSpan(step, index, p, span.begin * nx, span.end * nx);
                                }
                            } else {
                                step.finish(p, span.begin * nx, span.end * nx);
                            }
                        }
                    }
                    first = last;
                }
            },
            .prepared => |snapshot| t.runPrepared(snapshot),
            .prepared_gather => |op| {
                if (op.scale != null and op.snapshot.useSpatialOrder(p.width)) {
                    const scale = op.scale.?;
                    const used_spatial = if (p.arithmetic == .fused)
                        op.snapshot.tryApplySpatialScaled(true, p.width, p.input, p.output, scale, t.begin, t.end)
                    else
                        op.snapshot.tryApplySpatialScaled(false, p.width, p.input, p.output, scale, t.begin, t.end);
                    if (used_spatial) return;
                }
                t.runPrepared(op.snapshot);
                if (op.scale) |scale| {
                    const first = op.snapshot.rowBoundary(t.begin);
                    const last = op.snapshot.rowBoundary(t.end);
                    scaleRows(p.output[first * p.width .. last * p.width], scale[first..last], p.width);
                }
            },
        }
    }

    fn runPrepared(self: Task, snapshot: anytype) void {
        const p = self.panel.*;
        if (p.arithmetic == .fused) {
            snapshot.applyValidated(true, p.width, p.input, p.output, self.begin, self.end);
        } else {
            snapshot.applyValidated(false, p.width, p.input, p.output, self.begin, self.end);
        }
    }

    // This same worker owns both operations. Keep the explicit +0 reduction
    // of a single partial before scaling, including the sign of zero.
    fn scaleRows(noalias values: []f64, noalias scale: []const f64, width: usize) void {
        @setFloatMode(.strict);
        for (scale, 0..) |alpha, i| {
            for (values[i * width ..][0..width]) |*value| value.* = (0.0 + value.*) * alpha;
        }
    }

    fn runRows(self: Task, source: rows.Rows) void {
        const p = self.panel.*;
        if (p.arithmetic == .fused) {
            rows.applyValidated(true, source, p.width, p.input, p.output, self.begin, self.end);
        } else {
            rows.applyValidated(false, source, p.width, p.input, p.output, self.begin, self.end);
        }
    }
};

test "paired series traversals preserve individual real and imaginary products" {
    @setFloatMode(.strict);
    const std = @import("std");
    const allocator = std.testing.allocator;
    for ([_]usize{ 2, 8, 16, 32 }) |width| {
        for ([_]usize{ 1, 7, 31, 32, 33, 129 }) |rows_count| {
            const size = width * (rows_count + 2);
            const first = width;
            const end = size - width;
            const state = try allocator.alloc(f64, size);
            defer allocator.free(state);
            const old = try allocator.alloc(f64, size);
            defer allocator.free(old);
            const ref_state = try allocator.alloc(f64, size);
            defer allocator.free(ref_state);
            const outputs = try allocator.alloc(f64, 16 * size);
            defer allocator.free(outputs);
            const ref_outputs = try allocator.alloc(f64, outputs.len);
            defer allocator.free(ref_outputs);
            var terms: [16]SeriesTerm = undefined;
            for (1..17) |count| {
                for ([_]usize{ 0, 1, 2 }) |pattern| {
                    for (state, old, 0..) |*y, *p, j| {
                        y.* = (@as(f64, @floatFromInt((j * 17 + pattern * 11) % 71)) - 35) / 29;
                        p.* = (@as(f64, @floatFromInt((j * 13 + pattern * 7) % 79)) - 39) / 31;
                    }
                    // A separately rounded weighted contribution cancels,
                    // whereas contraction with the destination does not.
                    state[first] = (1.0 - 0x1p-27) / 2.0;
                    state[first + 1] = state[first];
                    old[first] = 0;
                    old[first + 1] = 0;
                    if (end - first >= 4) {
                        state[first + 2] = -0.0;
                        state[first + 3] = 0.0;
                        old[first + 2] = 0.0;
                        old[first + 3] = -0.0;
                    }
                    @memcpy(ref_state, state);
                    for (terms[0..count], 0..) |*term, t| {
                        const output = outputs[t * size ..][0..size];
                        for (output, 0..) |*value, j|
                            value.* = (@as(f64, @floatFromInt((t * 11 + j * 7) % 53)) - 26) / 23;
                        const imaginary = pattern == 1 or (pattern == 2 and t % 2 == 1);
                        const weight: f64 = switch (t % 5) {
                            0 => 1.0 + 0x1p-27,
                            1 => -0.0,
                            2 => 0.0,
                            3 => -0.75,
                            else => 0.375,
                        };
                        if (t == 0) {
                            output[first] = if (imaginary) 1 else -1;
                            output[first + 1] = -1;
                        }
                        term.* = .{ .output = output, .weight = weight, .imaginary = imaginary };
                    }
                    @memcpy(ref_outputs[0 .. count * size], outputs[0 .. count * size]);
                    const panel: Panel = .{ .width = width, .input = &.{}, .output = state, .arithmetic = .separate };
                    const step: Step = .{ .previous = old };
                    for (0..2) |_| {
                        for (first..end) |j| ref_state[j] = 2 * ref_state[j] - old[j];
                        for (terms[0..count], 0..) |term, t| {
                            const destination = ref_outputs[t * size ..][0..size];
                            if (term.imaginary) {
                                var j = first;
                                while (j < end) : (j += 2) {
                                    destination[j] += -term.weight * ref_state[j + 1];
                                    destination[j + 1] += term.weight * ref_state[j];
                                }
                            } else {
                                for (first..end) |j| destination[j] += term.weight * ref_state[j];
                            }
                        }
                        SeriesTerm.finishAll(step, panel, 1, rows_count + 1, terms[0..count]);
                        for (ref_state, state) |want, got|
                            try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(got)));
                        for (ref_outputs[0 .. count * size], outputs[0 .. count * size]) |want, got|
                            try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(got)));
                    }
                }
            }
        }
    }
}

test "combined ordinary continuation respects mixed empty rows and split groups" {
    @setFloatMode(.strict);
    const std = @import("std");
    const prepared = @import("../sparse/prepared_rows.zig");
    const nx = 5;
    const ny = 4;
    const nz = 3;
    const n = nx * ny * nz;
    const coeff_rows = 16;
    var offsets: [3][]const i64 = undefined;
    var offset_storage: [3][2 * nx]i64 = undefined;
    var stride: usize = 1;
    for ([_]usize{ nx, ny, nz }, 0..) |dim, a| {
        offsets[a] = offset_storage[a][0 .. 2 * dim];
        for (0..dim) |i| {
            const plus = (i + 1) % dim;
            const minus = (i + dim - 1) % dim;
            offset_storage[a][2 * i] = (@as(i64, @intCast(plus)) - @as(i64, @intCast(i))) * @as(i64, @intCast(stride));
            offset_storage[a][2 * i + 1] = (@as(i64, @intCast(minus)) - @as(i64, @intCast(i))) * @as(i64, @intCast(stride));
        }
        stride *= dim;
    }
    var diag: [n]f64 = undefined;
    var corr: [n]f64 = undefined;
    for (&diag, &corr, 0..) |*d, *c, i| {
        d.* = (@as(f64, @floatFromInt(i % 31)) - 12) / 13;
        c.* = (@as(f64, @floatFromInt((i * 3) % 29)) - 15) / 19;
    }
    const c = [_]f64{ 0, -0.37, 0, 0.25, 0, -0.19 };
    const spec: stencil.Spec = .{ .shape = .{ nx, ny, nz }, .order = 1, .offsets = offsets, .diagonal = &diag, .coefficients = &c, .correction = &corr, .divisor = 0.91 };

    for ([_]bool{ true, false }) |all_empty| {
        var ptr: [n + 1]u64 = undefined;
        var entries: [n * 8]Entry = undefined;
        var nnz: usize = 0;
        ptr[0] = 0;
        for (0..n) |r| {
            const group = r / 7;
            if (!all_empty and group % 4 != 1) {
                // Both blocked-eight and irregular sequences, many equal
                // index groups, duplicate indices and varying weights.
                const ids = if (group % 4 == 0) [_]u64{ 0, 1, 2, 3, 4, 5, 6, 7 } else [_]u64{ 5, 3, 5, 11, 1, 7, 3, 15 };
                for (ids, 0..) |idx, k| {
                    entries[nnz] = .{ .index = idx, .weight = (@as(f64, @floatFromInt((r + k * 3) % 19)) - 8) / 11 };
                    nnz += 1;
                }
            }
            ptr[r + 1] = nnz;
        }
        const csr: Compressed = .{ .offsets = &ptr, .entries = entries[0..nnz] };
        const layout = try prepared.measure(csr, coeff_rows, n);
        const storage = try std.testing.allocator.alignedAlloc(u8, .@"8", layout.bytes);
        defer std.testing.allocator.free(storage);
        const snapshot = try prepared.pack(layout, csr, storage);
        for ([_]usize{ 7, 8, 16 }) |width| {
            var input_raw: [n * 16 + 2]f64 align(16) = undefined;
            var coeff_raw: [coeff_rows * 16 + 2]f64 align(16) = undefined;
            var previous_raw: [n * 16 + 2]f64 align(16) = undefined;
            var output_raw: [n * 16 + 2]f64 align(16) = undefined;
            var series_raw: [n * 16 + 2]f64 align(16) = undefined;
            var expected_raw: [n * 16 + 2]f64 align(16) = undefined;
            var expected_series_raw: [n * 16 + 2]f64 align(16) = undefined;
            const input = input_raw[1..][0 .. n * width];
            const coeff = coeff_raw[1..][0 .. coeff_rows * width];
            const previous = previous_raw[1..][0 .. n * width];
            const output = output_raw[1..][0 .. n * width];
            const series = series_raw[1..][0 .. n * width];
            const expected = expected_raw[1..][0 .. n * width];
            const expected_series = expected_series_raw[1..][0 .. n * width];
            for (input, previous, 0..) |*v, *p, i| {
                v.* = if (i % 13 == 0) -0.0 else if (i % 17 == 0) 0x1p-1074 else (@as(f64, @floatFromInt(i % 23)) - 13) / 21;
                p.* = if (i % 19 == 0) -0.0 else if (i % 31 == 0) -0x1p-1074 else (@as(f64, @floatFromInt((3 * i) % 29)) - 16) / 22;
            }
            for (coeff, 0..) |*v, i| v.* = if (i % 11 == 0) -0.0 else (@as(f64, @floatFromInt(i % 31)) - 17) / 15;
            try stencil.validate(spec, width, input, output);
            for ([_]stencil.Arithmetic{ .separate, .fused_neighbors, .fused }) |arithmetic| {
                for ([_]?f64{ null, null, -0.0, -0.43, 0.137 }, 0..) |weight, mode| {
                    @memset(&output_raw, -7.0);
                    @memset(&series_raw, 11.0);
                    @memset(&expected_raw, -7.0);
                    @memset(&expected_series_raw, 11.0);
                    // Cut existing groups, leave first and last y-lines
                    // unowned. Split the caller's interval between tasks.
                    const p: Panel = .{ .width = width, .input = input, .output = output, .arithmetic = arithmetic };
                    const step: Step = .{ .previous = previous, .series = if (mode == 0) &.{} else series, .weight = if (mode <= 1) null else weight };
                    const work: Work = .{ .stencil_accumulate = .{ .spec = spec, .snapshot = &snapshot, .coefficients = coeff, .step = step } };
                    var claims: [2]Claim = .{ .pending, .pending };
                    var tasks = [_]Task{
                        .{ .claim = &claims[0], .panel = &p, .work = &work, .begin = 1, .end = 6 },
                        .{ .claim = &claims[1], .panel = &p, .work = &work, .begin = 6, .end = 10 },
                    };
                    for (0..tasks.len) |i| Task.execute(@ptrCast(&tasks), i);
                    try std.testing.expectEqualSlices(Claim, &.{ .claimed, .claimed }, &claims);
                    stencil.applyStripValidated(spec, width, input, expected, arithmetic, 1, 10);
                    for (nx..10 * nx) |r| {
                        for (0..width) |lane| {
                            const at = r * width + lane;
                            var h = expected[at];
                            for (entries[ptr[r]..ptr[r + 1]]) |entry| {
                                const x = coeff[entry.index * width + lane];
                                h = if (arithmetic == .fused) @mulAdd(f64, entry.weight, x, h) else h + entry.weight * x;
                            }
                            const value = 2.0 * h - previous[at];
                            expected[at] = value;
                            if (mode == 1) {
                                expected_series[at] = value;
                            } else if (mode > 1) {
                                expected_series[at] += weight.? * value;
                            }
                        }
                    }
                    for (expected_raw, output_raw) |want, got| try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(got)));
                    for (expected_series_raw, series_raw) |want, got| try std.testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(got)));
                }
            }
        }
    }
}

test "plain state advancement preserves unaligned edges and independent tails" {
    const std = @import("std");
    @setFloatMode(.strict);
    var current: [1027]f64 align(64) = undefined;
    var previous: [1027]f64 align(64) = undefined;
    for (&previous, 0..) |*value, i| value.* = if (i % 7 == 0) 0.0 else @as(f64, @floatFromInt(i)) / 13.0;
    for ([_]usize{ 4, 8, 16, 32 }) |width| {
        for ([_]usize{ 0, 1, 7, 8, 9, 16, 31, 32, 128, 1024, 1025 }) |n| {
            for (&current, 0..) |*value, i| value.* = if (i % 7 == 0) -0.0 else @as(f64, @floatFromInt(i)) / 17.0;
            const before = current;
            Step.advanceState(width, current[1..][0..n], previous[1..][0..n]);
            for (before, current, previous, 0..) |h, actual, old, i| {
                const expected = if (i > 0 and i <= n) 2.0 * h - old else h;
                try std.testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
            }
        }
    }
}

test "ordered windows match independent complex updates for every activity and rotation mask" {
    @setFloatMode(.strict);
    const std = @import("std");
    // Nonzero offset, full 8-lane vectors, two complete tiles and a tail.
    const size = 2062;
    var old: [size]f64 = undefined;
    var current: [size]f64 = undefined;
    var next: [size]f64 = undefined;
    var reference: [size]f64 = undefined;
    var result: [size]f64 = undefined;
    var expected: [size]f64 = undefined;
    const weights = [3]f64{ 1.0 + 0x1p-27, -0.37, 0.81 };
    const step: Step = .{ .previous = &old };
    const panel: Panel = .{ .width = 2, .input = &current, .output = &next, .arithmetic = .separate };
    for (1..8) |mask| {
        for (0..8) |imag| {
            if ((imag & ~mask) != 0) continue;
            const term: WindowTerm = .{ .output = &result, .weights = weights, .active = @intCast(mask), .imaginary = @intCast(imag) };
            try std.testing.expect(term.valid());
            for (0..size) |i| {
                old[i] = (@as(f64, @floatFromInt(i % 23)) - 11) / 17;
                current[i] = if (mask & 2 == 0) std.math.nan(f64) else (@as(f64, @floatFromInt(i % 29)) - 16) / 19;
                next[i] = (@as(f64, @floatFromInt(i % 31)) - 8) / 37;
                result[i] = -0.0625 * @as(f64, @floatFromInt(i % 7));
            }
            old[2] = 1.0 - 0x1p-27;
            old[3] = old[2];
            result[2] = if (imag & 1 == 0) -1 else 1;
            result[3] = -1;
            @memcpy(&expected, &result);
            @memcpy(&reference, &next);
            for (2..size - 2) |i| reference[i] = 2 * next[i] - old[i];
            const states = [3][]const f64{ &old, &current, &reference };
            for (states, 0..) |values, m| {
                const bit = @as(usize, 1) << @intCast(m);
                if (mask & bit == 0) continue;
                for (2..size - 2) |i| {
                    const rotated = imag & bit != 0;
                    const x = values[if (rotated) i ^ 1 else i];
                    const factor = if (rotated and i % 2 == 0) -weights[m] else weights[m];
                    expected[i] += factor * x;
                }
            }
            WindowTerm.finishAll(step, panel, 1, size / 2 - 1, &.{term});
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&reference), std.mem.asBytes(&next));
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&result));
        }
    }
}
