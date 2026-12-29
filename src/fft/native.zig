// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Reusable, native-precision, out-of-place decimation in time. An n-point
//! butterfly over r subtransforms of length m uses (r-1)*m roots immediately
//! after the m-1 roots shared by all of its children. Both directions use
//! the same read-only table. Construction is the only trigonometric work.
const std = @import("std");
const target = @import("builtin").target;
const fused = target.cpu.arch != .x86_64 or std.Target.x86.featureSetHas(target.cpu.features, .fma);
const complex = @import("../numerics/complex.zig");
const storage = @import("../numerics/storage.zig");
const types = @import("types.zig");
const Direction = types.Direction;
pub const Error = types.Error || error{UnsupportedFactor};

fn factor(n: usize) usize {
    // For 8 * 4^k, finish at a size-four leaf rather than two.
    if (n == 8) return 2;
    if (n % 4 == 0) return 4;
    if (n % 2 == 0) return 2;
    if (n % 3 == 0) return 3;
    if (n % 5 == 0) return 5;
    if (n % 7 == 0) return 7;
    if (n % 11 == 0) return 11;
    if (n % 13 == 0) return 13;
    return 0;
}

fn checkLength(comptime C: type, n: usize) Error!void {
    if (n == 0) return error.InvalidLength;
    if (n > std.math.maxInt(isize) / @sizeOf(C)) return error.SizeOverflow;
    if (n & (n - 1) == 0) return;
    var left = n >> @intCast(@ctz(n));
    inline for (.{ 3, 5, 7, 11, 13 }) |prime| {
        while (left % prime == 0) left /= prime;
    }
    if (left != 1) return error.UnsupportedFactor;
}

pub fn bytes(comptime T: type, slice: []const T) Error!storage.ByteRange {
    const count = try storage.byteLength(slice.len, @sizeOf(T));
    if (count > std.math.maxInt(isize)) return error.SizeOverflow;
    return storage.byteRange(@intFromPtr(slice.ptr), count);
}

fn fill(comptime C: type, length: usize, roots: []C) void {
    var n = length;
    while (n > 1) {
        const r = factor(n);
        const m = n / r;
        for (1..r) |q| {
            for (0..m) |j| {
                const k = j * q;
                const angle = (-2 * std.math.pi) * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
                // Exact quadrant roots also avoid spurious orthogonal components.
                roots[q * m - 1 + j] = if (k == 0)
                    .{ .re = 1, .im = 0 }
                else if (4 * k == n)
                    .{ .re = 0, .im = -1 }
                else if (2 * k == n)
                    .{ .re = -1, .im = 0 }
                else if (4 * k == 3 * n)
                    .{ .re = 0, .im = 1 }
                else
                    .{ .re = @floatCast(@cos(angle)), .im = @floatCast(@sin(angle)) };
            }
        }
        n = m;
    }
}

pub const allFinite = @import("../numerics/floating_point.zig").allFinite;

/// A native-width complex FFT for positive lengths with prime factors up to
/// 13. C is ComplexF32 or ComplexF64. Choose ComplexPlan explicitly for
/// widened arithmetic or other positive lengths. No implicit change of mode.
pub fn Plan(comptime C: type) type {
    comptime complex.expectComplex(C);
    return struct {
        const Self = @This();
        roots: []const C,

        /// Persistent storage in C elements. Keep it alive and immutable
        /// while this plan or any of its copies is in use.
        pub fn tableLength(n: usize) Error!usize {
            try checkLength(C, n);
            return n - 1;
        }

        pub fn init(n: usize, table: []C) Error!Self {
            const required = try tableLength(n);
            if (table.len < required) return error.BufferTooSmall;
            _ = try bytes(C, table[0..required]);
            fill(C, n, table[0..required]);
            return .{ .roots = table[0..required] };
        }

        /// Number of C elements used by a checked execution, also the length
        /// of each input and output. The IEEE path needs no workspace.
        pub fn workspaceLength(self: Self) Error!usize {
            const n = std.math.add(usize, self.roots.len, 1) catch return error.SizeOverflow;
            try checkLength(C, n);
            return n;
        }

        fn validate(self: Self, input: []const C, output: []C, workspace: ?[]C) Error!usize {
            const n = try self.workspaceLength();
            if (input.len < n or output.len < n) return error.BufferTooSmall;
            const table = try bytes(C, self.roots);
            // A destination or workspace must not overwrite any part of
            // another borrowed slice, including its unused tail.
            const ir = try bytes(C, input);
            const out = try bytes(C, output);
            if (storage.overlaps(table, out)) return error.AliasingNotAllowed;
            if (storage.overlaps(ir, out) and (workspace == null or ir.start != out.start or ir.end != out.end))
                return error.AliasingNotAllowed;
            if (workspace) |work| {
                if (work.len < n) return error.BufferTooSmall;
                const scratch = try bytes(C, work);
                if (storage.overlaps(ir, scratch) or storage.overlaps(out, scratch) or
                    storage.overlaps(table, scratch)) return error.AliasingNotAllowed;
            }
            return n;
        }

        /// Publish the unnormalized transform only when all input and result
        /// values are finite. Exact in-place use is allowed. A failed call
        /// preserves the destination. Writable workspace must be disjoint.
        pub fn execute(self: Self, direction: Direction, input: []const C, output: []C, workspace: []C) Error!void {
            const n = try self.validate(input, output, workspace);
            if (!allFinite(C, input[0..n])) return error.NonFiniteInput;
            run(C, direction, input[0..n], workspace[0..n], self.roots);
            if (!allFinite(C, workspace[0..n])) return error.NonFiniteResult;
            @memcpy(output[0..n], workspace[0..n]);
        }

        /// Direct, out-of-place transform with IEEE arithmetic. Inputs need
        /// not be finite. Non-finite results are returned in the destination.
        /// Shape and storage are still checked before any writes.
        pub fn executeIeee(self: Self, direction: Direction, input: []const C, output: []C) Error!void {
            const n = try self.validate(input, output, null);
            run(C, direction, input[0..n], output[0..n], self.roots);
        }
    };
}

/// Callers have already validated lengths, extents and disjoint buffers.
pub fn run(comptime C: type, direction: Direction, noalias input: []const C, noalias output: []C, roots: []const C) void {
    if (comptime target.cpu.arch == .x86_64 and @import("zynum-build-options").dynamic_dispatch) {
        const client = @import("../blas/kernels/multiversion/client.zig");
        if (output.len >= 24 and client.callX86Fma(.transform_lineComplex, C, .{ direction == .backward, input, output, roots }))
            return;
    }
    switch (direction) {
        inline else => |dir| Kernel(C, dir, 1).whole(input.ptr, output, roots),
    }
}

// Halving first rounds away small subnormal components. Add first except
// near the exponent limit, where the sum could overflow before scaling.
inline fn halfSum(x: anytype, y: @TypeOf(x)) @TypeOf(x) {
    if (@typeInfo(@TypeOf(x)) == .vector) {
        const V = @TypeOf(x);
        const R = @typeInfo(V).vector.child;
        const half: V = @splat(0.5);
        const limit: V = @splat(std.math.floatMax(R) * 0.5);
        if (!@reduce(.Or, @max(@abs(x), @abs(y)) > limit)) return (x + y) * half;
        var result: V = undefined;
        inline for (0..@typeInfo(V).vector.len) |i| result[i] = halfSumScalar(x[i], y[i]);
        return result;
    }
    return halfSumScalar(x, y);
}

inline fn halfSumScalar(x: anytype, y: @TypeOf(x)) @TypeOf(x) {
    const limit = std.math.floatMax(@TypeOf(x)) * 0.5;
    if (@max(@abs(x), @abs(y)) > limit) return x * 0.5 + y * 0.5;
    return (x + y) * 0.5;
}

/// Recover the two real-input spectra from a packed transform at k and -k.
pub inline fn unpackReal(comptime C: type, a: C, b: C) [2]C {
    return .{
        .{ .re = halfSum(a.re, b.re), .im = halfSum(a.im, -b.im) },
        .{ .re = halfSum(a.im, b.im), .im = halfSum(b.re, -a.re) },
    };
}

// Scalar and SIMD butterflies share one arithmetic order. In a SIMD
// butterfly each plane holds the same part of adjacent complex values.
fn Butterfly(comptime C: type, comptime dir: Direction) type {
    return struct {
        const Real = @FieldType(C, "re");

        inline fn add(x: C, y: C) C {
            return .{ .re = x.re + y.re, .im = x.im + y.im };
        }
        inline fn sub(x: C, y: C) C {
            return .{ .re = x.re - y.re, .im = x.im - y.im };
        }
        inline fn scale(x: C, comptime coefficient: comptime_float) C {
            const y: Real = if (@typeInfo(Real) == .vector) @splat(coefficient) else coefficient;
            return .{ .re = x.re * y, .im = x.im * y };
        }
        inline fn turn(x: C) C {
            return if (dir == .forward) .{ .re = x.im, .im = -x.re } else .{ .re = -x.im, .im = x.re };
        }
        inline fn timesRoot(x: C, w: C) C {
            const v = if (dir == .forward) w.im else -w.im;
            // On x86 without FMA, vector mulAdd lowers to one software
            // fused operation per lane. Use native-width products instead.
            if (comptime !fused) return .{
                .re = x.re * w.re - x.im * v,
                .im = x.im * w.re + x.re * v,
            };
            return .{
                .re = @mulAdd(Real, x.re, w.re, -x.im * v),
                .im = @mulAdd(Real, x.im, w.re, x.re * v),
            };
        }
        // Pair opposite indices before the short odd DFT. One set of real
        // weights gives both k and -k. All angles are compile-time constants.
        fn oddRadix(comptime r: usize, a: [r]C) [r]C {
            @setEvalBranchQuota(10000);
            const half = r / 2;
            var sums: [half]C = undefined;
            var differences: [half]C = undefined;
            var result: [r]C = undefined;
            result[0] = a[0];
            inline for (1..half + 1) |j| {
                sums[j - 1] = add(a[j], a[r - j]);
                differences[j - 1] = sub(a[j], a[r - j]);
                result[0] = add(result[0], sums[j - 1]);
            }
            inline for (1..half + 1) |k| {
                var even = a[0];
                var odd: C = undefined;
                inline for (1..half + 1) |j| {
                    const angle = 2.0 * std.math.pi * @as(comptime_float, (j * k) % r) / @as(comptime_float, r);
                    even = add(even, scale(sums[j - 1], @cos(angle)));
                    const term = scale(differences[j - 1], @sin(angle));
                    odd = if (j == 1) term else add(odd, term);
                }
                result[k] = add(even, turn(odd));
                result[r - k] = sub(even, turn(odd));
            }
            return result;
        }

        inline fn butterfly(comptime r: usize, a: [r]C) [r]C {
            switch (r) {
                2 => return .{ add(a[0], a[1]), sub(a[0], a[1]) },
                3 => {
                    const sum = add(a[1], a[2]);
                    const even = sub(a[0], scale(sum, 0.5));
                    const odd = turn(scale(sub(a[1], a[2]), @sqrt(3.0) / 2.0));
                    return .{ add(a[0], sum), add(even, odd), sub(even, odd) };
                },
                4 => {
                    const s = add(a[0], a[2]);
                    const t = sub(a[0], a[2]);
                    const u = add(a[1], a[3]);
                    const v = turn(sub(a[1], a[3]));
                    return .{ add(s, u), add(t, v), sub(s, u), sub(t, v) };
                },
                5 => {
                    const c1 = (@sqrt(5.0) - 1.0) / 4.0;
                    const c2 = -(@sqrt(5.0) + 1.0) / 4.0;
                    const s1 = @sqrt(10.0 + 2.0 * @sqrt(5.0)) / 4.0;
                    const s2 = @sqrt(10.0 - 2.0 * @sqrt(5.0)) / 4.0;
                    const s = add(a[1], a[4]);
                    const u = add(a[2], a[3]);
                    const t = sub(a[1], a[4]);
                    const v = sub(a[2], a[3]);
                    const even1 = add(a[0], add(scale(s, c1), scale(u, c2)));
                    const even2 = add(a[0], add(scale(s, c2), scale(u, c1)));
                    const odd1 = turn(add(scale(t, s1), scale(v, s2)));
                    const odd2 = turn(sub(scale(t, s2), scale(v, s1)));
                    return .{ add(a[0], add(s, u)), add(even1, odd1), add(even2, odd2), sub(even2, odd2), sub(even1, odd1) };
                },
                7, 11, 13 => return oddRadix(r, a),
                else => @compileError("invalid FFT radix"),
            }
        }
    };
}

/// Maximum parallel outer-axis columns for the selected target. Two
/// complex columns always fit the original pair of line buffers.
pub fn columnWidth(comptime C: type) usize {
    const lanes = std.simd.suggestVectorLength(complex.scalar.Real(C)) orelse 1;
    return if (lanes >= 8) 8 else if (lanes >= 4) 4 else 2;
}

/// Transform independent columns with shared roots. Groups contain
/// `width` complex numbers, or twice as many packed real samples.
pub fn Columns(comptime C: type, comptime width: usize) type {
    const R = complex.scalar.Real(C);
    const V = @Vector(width, R);
    return struct {
        pub const Pair = struct { re: V, im: V };
        // Some backends store short vectors in a padded register slot.
        // In that case the caller's tightly sized lines cannot hold them.
        pub const fits_lines = @sizeOf(Pair) == width * @sizeOf(C);
        const Buffer = []align(@alignOf(C)) Pair;

        pub inline fn load(ptr: [*]const R) Pair {
            const p: *align(@alignOf(R)) const @Vector(width * 2, R) = @ptrCast(ptr);
            comptime var re: [width]i32 = undefined;
            comptime var im: [width]i32 = undefined;
            inline for (0..width) |i| {
                re[i] = 2 * i;
                im[i] = 2 * i + 1;
            }
            return .{
                .re = @shuffle(R, p.*, undefined, re),
                .im = @shuffle(R, p.*, undefined, im),
            };
        }
        pub inline fn store(ptr: [*]R, x: Pair) void {
            const p: *align(@alignOf(R)) @Vector(2 * width, R) = @ptrCast(ptr);
            comptime var mask: [width * 2]i32 = undefined;
            inline for (0..width) |i| {
                mask[2 * i] = i;
                mask[2 * i + 1] = ~@as(i32, i);
            }
            p.* = @shuffle(R, x.re, x.im, mask);
        }
        pub fn run(direction: Direction, input: [*]const R, stride: usize, lines: []C, roots: []const C) Buffer {
            comptime std.debug.assert(fits_lines);
            const dst: [*]align(@alignOf(C)) Pair = @ptrCast(lines.ptr);
            const n = roots.len + 1;
            std.debug.assert(lines.len >= width * n);
            switch (direction) {
                inline else => |dir| Kernel(C, dir, width).transform(input, stride, dst[0..n], roots),
            }
            return dst[0..n];
        }
    };
}

fn Kernel(comptime C: type, comptime dir: Direction, comptime width: usize) type {
    const paired = width > 1;
    return struct {
        const Item = if (paired) Columns(C, width).Pair else C;
        const Input = if (paired) [*]const R else [*]const C;
        const Output = []align(@alignOf(C)) Item;
        const Scalar = Butterfly(Item, dir);
        const butterfly = Scalar.butterfly;
        const turn = Scalar.turn;
        const timesRoot = Scalar.timesRoot;
        const R = complex.scalar.Real(C);
        const lanes = std.simd.suggestVectorLength(R) orelse 1;
        const V = @Vector(lanes, R);
        const Block = struct { re: V, im: V };
        const Simd = Butterfly(Block, dir);

        fn planeMask(comptime part: usize) @Vector(lanes, i32) {
            var mask: [lanes]i32 = undefined;
            for (0..lanes) |i| mask[i] = @intCast(i * 2 + part);
            return mask;
        }

        fn interleaveMask() @Vector(2 * lanes, i32) {
            var mask: [2 * lanes]i32 = undefined;
            for (0..lanes) |i| {
                mask[2 * i] = @intCast(i);
                mask[2 * i + 1] = ~@as(i32, @intCast(i));
            }
            return mask;
        }

        inline fn load(ptr: [*]const C) Block {
            const p: *align(@alignOf(C)) const @Vector(2 * lanes, R) = @ptrCast(ptr);
            return .{
                .re = @shuffle(R, p.*, undefined, planeMask(0)),
                .im = @shuffle(R, p.*, undefined, planeMask(1)),
            };
        }

        inline fn store(ptr: [*]C, x: Block) void {
            const p: *align(@alignOf(C)) @Vector(2 * lanes, R) = @ptrCast(ptr);
            p.* = @shuffle(R, x.re, x.im, interleaveMask());
        }

        inline fn sample(input: Input, index: usize) Item {
            return if (paired) Columns(C, width).load(input + index) else input[index];
        }

        inline fn root(w: C) Item {
            return if (paired) .{ .re = @splat(w.re), .im = @splat(w.im) } else w;
        }

        inline fn leaf(comptime r: usize, input: Input, stride: usize, output: Output) void {
            var a: [r]Item = undefined;
            inline for (0..r) |q| a[q] = sample(input, q * stride);
            output[0..r].* = butterfly(r, a);
        }

        // Keep complex components adjacent in the long odd leaf. Splitting
        // its even and odd halves bounds the live set to six packed samples
        // and one accumulator, instead of keeping all twelve paired inputs
        // live across a large unrolled butterfly. Each component follows
        // exactly the additions, products and constants of oddRadix.
        const Packed13 = @Vector(2 * width, R);
        const packed13 = target.cpu.arch == .aarch64 and target.os.tag == .macos and
            lanes >= 2 and width <= lanes;

        inline fn packedSample13(input: Input, index: usize) Packed13 {
            const ptr: *align(@alignOf(R)) const Packed13 = @ptrCast(input + index);
            return ptr.*;
        }

        inline fn unpack13(value: Packed13) Item {
            if (!paired) return .{ .re = value[0], .im = value[1] };
            comptime var re: [width]i32 = undefined;
            comptime var im: [width]i32 = undefined;
            inline for (0..width) |i| {
                re[i] = 2 * i;
                im[i] = 2 * i + 1;
            }
            return .{
                .re = @shuffle(R, value, undefined, re),
                .im = @shuffle(R, value, undefined, im),
            };
        }

        // As in Butterfly.scale, round the twiddle to R only after
        // evaluating the trigonometric function at comptime precision.
        noinline fn even13(input: Input, stride: usize, output: Output) void {
            @setEvalBranchQuota(10000);
            const origin = packedSample13(input, 0);
            var sums: [6]Packed13 = undefined;
            var dc = origin;
            inline for (1..7) |j| {
                sums[j - 1] = packedSample13(input, j * stride) + packedSample13(input, (13 - j) * stride);
                dc = dc + sums[j - 1];
            }
            output[0] = unpack13(dc);
            inline for (1..7) |k| {
                var even = origin;
                inline for (1..7) |j| {
                    const angle = 2.0 * std.math.pi * @as(comptime_float, (j * k) % 13) / 13.0;
                    const coefficient_wide: comptime_float = @cos(angle);
                    const coefficient: Packed13 = @splat(coefficient_wide);
                    even = even + sums[j - 1] * coefficient;
                }
                output[k] = unpack13(even);
            }
        }

        noinline fn odd13(input: Input, stride: usize, output: Output) void {
            @setEvalBranchQuota(10000);
            var differences: [6]Packed13 = undefined;
            inline for (1..7) |j| {
                differences[j - 1] = packedSample13(input, j * stride) - packedSample13(input, (13 - j) * stride);
            }
            inline for (1..7) |k| {
                var odd: Packed13 = undefined;
                inline for (1..7) |j| {
                    const angle = 2.0 * std.math.pi * @as(comptime_float, (j * k) % 13) / 13.0;
                    const coefficient_wide: comptime_float = @sin(angle);
                    const coefficient: Packed13 = @splat(coefficient_wide);
                    const term = differences[j - 1] * coefficient;
                    odd = if (j == 1) term else odd + term;
                }
                const even = output[k];
                const turned = turn(unpack13(odd));
                output[k] = Scalar.add(even, turned);
                output[13 - k] = Scalar.sub(even, turned);
            }
        }

        // Keep both layers in registers. This also removes the many tiny
        // recursive calls and avoids table lookups for exact quarter turns.
        fn pair(comptime n: usize, input: Input, stride: usize, output: Output, roots: []const C) void {
            @setEvalBranchQuota(8000);
            const r = comptime factor(n);
            const m = n / r;
            var b: [r][m]Item = undefined;
            inline for (0..r) |q| {
                var a: [m]Item = undefined;
                inline for (0..m) |j| a[j] = sample(input, (q + j * r) * stride);
                b[q] = butterfly(m, a);
            }
            inline for (0..m) |j| {
                var a: [r]Item = undefined;
                inline for (0..r) |q| {
                    const angle = 4 * q * j;
                    a[q] = switch (angle) {
                        0 => b[q][j],
                        n => turn(b[q][j]),
                        2 * n => .{ .re = -b[q][j].re, .im = -b[q][j].im },
                        else => timesRoot(b[q][j], root(roots[q * m - 1 + j])),
                    };
                }
                const result = butterfly(r, a);
                inline for (0..r) |q| output[q * m + j] = result[q];
            }
        }

        // A vector contains alternating real and imaginary components.
        // The lane-local swaps avoid crossing the 128-bit shuffle domains.
        inline fn adjacent(comptime op: enum { re, im, swap }, a: V) V {
            comptime var mask: [lanes]i32 = undefined;
            inline for (0..lanes) |i| mask[i] = switch (op) {
                .re => @intCast(i - i % 2),
                .im => @intCast(i - i % 2 + 1),
                .swap => @intCast(i ^ 1),
            };
            return @shuffle(R, a, undefined, mask);
        }

        inline fn signEven(a: V) V {
            comptime var flip: [lanes]bool = undefined;
            inline for (0..lanes) |i| flip[i] = (i % 2 == 0) == (dir == .forward);
            return @select(R, flip, -a, a);
        }

        inline fn interleaved(x: V, w: V) V {
            const product = signEven(adjacent(.swap, x)) * adjacent(.im, w);
            return if (fused) @mulAdd(V, x, adjacent(.re, w), product) else x * adjacent(.re, w) + product;
        }

        inline fn readPair(ptr: [*]const C) V {
            const raw: *align(@alignOf(C)) const V = @ptrCast(ptr);
            return raw.*;
        }

        inline fn writePair(ptr: [*]C, value: V) void {
            const raw: *align(@alignOf(C)) V = @ptrCast(ptr);
            raw.* = value;
        }

        inline fn interleavedStage(comptime r: usize, m: usize, output: []C, roots: []const C) usize {
            var start: usize = 0;
            const step = lanes / 2;
            while (start + step <= m) : (start += step) {
                const y = output.ptr + start;
                const w = roots.ptr + (m + start - 1);
                const a = readPair(y);
                const b = interleaved(readPair(y + m), readPair(w));
                if (r == 2) {
                    writePair(y, a + b);
                    writePair(y + m, a - b);
                } else {
                    const c = interleaved(readPair(y + 2 * m), readPair(w + m));
                    const d = interleaved(readPair(y + 3 * m), readPair(w + 2 * m));
                    const s = a + c;
                    const t = a - c;
                    const u = b + d;
                    const v = -signEven(adjacent(.swap, b - d));
                    writePair(y, s + u);
                    writePair(y + m, t + v);
                    writePair(y + 2 * m, s - u);
                    writePair(y + 3 * m, t - v);
                }
            }
            return start;
        }

        inline fn merge(comptime r: usize, m: usize, output: Output, roots: []const C) void {
            @setEvalBranchQuota(10000);
            var start: usize = 0;
            if (comptime !paired and target.cpu.arch == .x86_64 and fused and lanes >= 4 and (r == 2 or r == 4)) {
                start = interleavedStage(r, m, output, roots);
            } else if (!paired and lanes > 1) {
                // r non-overlapping blocks of length m and r-1 matching
                // twiddle blocks. Unaligned loads never cross a block end.
                while (start + lanes <= m) : (start += lanes) {
                    var a: [r]Block = undefined;
                    a[0] = load(output.ptr + start);
                    inline for (1..r) |q| {
                        const index = q * m + start;
                        a[q] = Simd.timesRoot(load(output.ptr + index), load(roots.ptr + (index - 1)));
                    }
                    const result = Simd.butterfly(r, a);
                    inline for (0..r) |q| store(output.ptr + q * m + start, result[q]);
                }
            }
            for (start..m) |j| {
                var a: [r]Item = undefined;
                a[0] = output[j];
                inline for (1..r) |q| a[q] = timesRoot(output[q * m + j], root(roots[q * m - 1 + j]));
                const result = butterfly(r, a);
                inline for (0..r) |q| output[q * m + j] = result[q];
            }
        }

        inline fn transpose4(x: @Vector(4, R), y: @Vector(4, R), z: @Vector(4, R), u: @Vector(4, R)) [4]@Vector(4, R) {
            const even = @Vector(4, i32){ 0, -1, 2, -3 };
            const odd = @Vector(4, i32){ 1, -2, 3, -4 };
            const low = @Vector(4, i32){ 0, 1, -1, -2 };
            const high = @Vector(4, i32){ 2, 3, -3, -4 };
            const a = @shuffle(R, x, y, even);
            const b = @shuffle(R, x, y, odd);
            const c = @shuffle(R, z, u, even);
            const d = @shuffle(R, z, u, odd);
            return .{ @shuffle(R, a, c, low), @shuffle(R, b, d, low), @shuffle(R, a, c, high), @shuffle(R, b, d, high) };
        }
        // Start four sibling transforms together. Each short leaf reads
        // consecutive complex samples, then transposes its register tile
        // back to the four contiguous subtransforms expected by merge.
        fn leaves4(input: [*]const C, stride: usize, first: [*]C, pitch: usize, n: usize, roots: []const C) void {
            const Quad = Columns(C, 4);
            switch (n) {
                inline 6, 8, 9, 10, 12, 15, 16, 20, 25 => |len| {
                    var values: [len]Quad.Pair = undefined;
                    Kernel(C, dir, 4).pair(len, @ptrCast(input), 2 * stride, &values, roots);
                    var j: usize = 0;
                    while (j + 4 <= len) : (j += 4) {
                        const x = values[j];
                        const y = values[j + 1];
                        const z = values[j + 2];
                        const u = values[j + 3];
                        const re = transpose4(x.re, y.re, z.re, u.re);
                        const im = transpose4(x.im, y.im, z.im, u.im);
                        inline for (0..4) |i| {
                            Quad.store(@ptrCast(first + i * pitch + j), .{ .re = re[i], .im = im[i] });
                        }
                    }

                    while (j < len) : (j += 1) {
                        const tile = values[j];
                        inline for (0..4) |i| first[i * pitch + j] = .{ .re = tile.re[i], .im = tile.im[i] };
                    }
                },
                else => switch (factor(n)) {
                    inline 2, 3, 4, 5 => |r| {
                        const m = n / r;
                        for (0..r) |q| leaves4(input + q * stride, stride * r, first + q * m, pitch, m, roots[0 .. m - 1]);
                        for (0..4) |i| merge(r, m, first[i * pitch ..][0..n], roots);
                    },
                    else => unreachable,
                },
            }
        }
        // Only use the fused leaves when every remaining radix is in the
        // short-kernel set. Other shapes use the general recursive pass.
        inline fn groupable(n: usize) bool {
            if (n < 24 or n % 4 != 0) return false;
            var nz = n >> @intCast(@ctz(n));
            if (nz == 1) return true;
            inline for (.{ 3, 5 }) |f| while (nz % f == 0) {
                nz /= f;
            };
            return nz == 1;
        }
        fn Planar(comptime len: usize) type {
            return struct {
                const b: usize = @min(len, @max(4, lanes));
                const Plane = @Vector(b, R);
                const XY = struct { re: Plane, im: Plane };
                const Ops = Butterfly(XY, dir);
                const Q = @Vector(4, R);

                inline fn read(ptr: [*]const C) XY {
                    const x: [*]align(@alignOf(R)) const Plane = @ptrCast(ptr);
                    return .{ .re = x[0], .im = x[1] };
                }
                inline fn write(ptr: [*]C, z: XY) void {
                    const x: [*]align(@alignOf(R)) Plane = @ptrCast(ptr);
                    x[0] = z.re;
                    x[1] = z.im;
                }
                inline fn unpack(ptr: [*]const C) XY {
                    const x: *align(@alignOf(R)) const @Vector(2 * b, R) = @ptrCast(ptr);
                    comptime var re: [b]i32 = undefined;
                    comptime var im: [b]i32 = undefined;
                    inline for (0..b) |i| {
                        re[i] = @intCast(2 * i);
                        im[i] = @intCast(2 * i + 1);
                    }
                    return .{ .re = @shuffle(R, x.*, undefined, re), .im = @shuffle(R, x.*, undefined, im) };
                }
                inline fn publish(ptr: [*]C, z: XY) void {
                    const x: *align(@alignOf(R)) @Vector(2 * b, R) = @ptrCast(ptr);
                    comptime var indices: [2 * b]i32 = undefined;
                    inline for (0..b) |i| {
                        indices[2 * i] = @intCast(i);
                        indices[2 * i + 1] = ~@as(i32, @intCast(i));
                    }
                    x.* = @shuffle(R, z.re, z.im, indices);
                }
                inline fn fold(comptime final: bool, m: usize, first: [*]C, roots: []const C) void {
                    @setEvalBranchQuota(16000);
                    var offset: usize = 0;
                    while (offset < m) : (offset += b) {
                        const p = first + offset;
                        var a: [4]XY = undefined;
                        a[0] = read(p);
                        inline for (1..4) |q| a[q] = Ops.timesRoot(read(p + q * m), unpack(roots.ptr + (q * m + offset - 1)));
                        const result = Ops.butterfly(4, a);
                        inline for (0..4) |q| {
                            if (final) publish(p + q * m, result[q]) else write(p + q * m, result[q]);
                        }
                    }
                }
                fn leaves(input: [*]const C, stride: usize, first: [*]C, pitch: usize, n: usize, roots: []const C) void {
                    if (n != len) {
                        const m = n / 4;
                        for (0..4) |q| leaves(input + q * stride, stride * 4, first + q * m, pitch, m, roots[0 .. m - 1]);
                        for (0..4) |i| fold(false, m, first + i * pitch, roots);
                        return;
                    }
                    const Quad = Columns(C, 4);
                    var values: [len]Quad.Pair = undefined;
                    Kernel(C, dir, 4).pair(len, @ptrCast(input), 2 * stride, &values, roots);
                    inline for (0..len / 4) |tile| {
                        const j = 4 * tile;
                        const x = values[j];
                        const y = values[j + 1];
                        const z = values[j + 2];
                        const u = values[j + 3];
                        const re = transpose4(x.re, y.re, z.re, u.re);
                        const im = transpose4(x.im, y.im, z.im, u.im);
                        inline for (0..4) |i| {
                            const p: [*]align(@alignOf(R)) Q = @ptrCast(first + i * pitch + (j / b) * b);
                            p[(j % b) / 4] = re[i];
                            p[(j % b) / 4 + b / 4] = im[i];
                        }
                    }
                }
                fn execute(input: [*]const C, output: []C, roots: []const C) void {
                    const m = output.len / 4;
                    leaves(input, 4, output.ptr, m, m, roots[0 .. m - 1]);
                    fold(true, m, output.ptr, roots);
                }
            };
        }
        fn whole(input: [*]const C, output: []C, roots: []const C) void {
            const n = output.len;
            if ((target.cpu.arch == .aarch64 or (target.cpu.arch == .x86_64 and fused and lanes >= 4)) and n >= @as(usize, if (target.cpu.arch == .x86_64 and R == f32) 128 else 32) and std.math.isPowerOfTwo(n)) {
                if (@ctz(n) % 2 == 0) return Planar(16).execute(input, output, roots);
                return Planar(8).execute(input, output, roots);
            }
            if (groupable(n)) {
                const m = n / 4;
                leaves4(input, 4, output.ptr, m, m, roots[0 .. m - 1]);
                merge(4, m, output, roots);
            } else transform(input, 1, output, roots);
        }
        // Keep the larger, less common radices out of the hot recursion.
        noinline fn largePass(comptime r: usize, input: Input, stride: usize, output: Output, roots: []const C) void {
            if (output.len == r) return leaf(r, input, stride, output);
            const m = output.len / r;
            for (0..r) |q| {
                transform(input + q * stride, stride * r, output[q * m ..][0..m], roots[0 .. m - 1]);
            }
            merge(r, m, output, roots);
        }

        fn transform(input: Input, stride: usize, output: Output, roots: []const C) void {
            switch (output.len) {
                1 => output[0] = sample(input, 0),
                inline 2, 3, 4, 5 => |len| leaf(len, input, stride, output),
                13 => if (comptime packed13) {
                    even13(input, stride, output);
                    odd13(input, stride, output);
                } else leaf(13, input, stride, output),
                inline 6, 8, 9, 10, 12, 15, 16, 20, 25 => |len| pair(len, input, stride, output, roots),
                else => switch (factor(output.len)) {
                    inline 2, 3, 4, 5 => |r| {
                        const m = output.len / r;
                        inline for (0..r) |q| {
                            transform(input + q * stride, stride * r, output[q * m ..][0..m], roots[0 .. m - 1]);
                        }
                        merge(r, m, output, roots);
                    },
                    inline 7, 11, 13 => |r| largePass(r, input, stride, output, roots),
                    else => unreachable, // checked by checkLength
                },
            }
        }
    };
}
