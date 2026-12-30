// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Internal serial compressed sparse product. No allocation, backend or cache.
//! The caller must validate the complete Operand on every call (or perform
//! equivalent checked-frontend validation), check exact vector dimensions and
//! all required output/input/metadata disjointness, and hold truthful borrowed
//! storage alive and stable through execution. This is not a checked API or a
//! persistent validation certificate. Numerical NaN/Inf inputs are permitted.
//!
//! Major coordinates and their physical entries are visited in stored order;
//! gaps are never values, and overlapping ranges contribute once per reference.
//! Row-major N and column-major T/H gather a sum before applying alpha; the
//! other paths scatter alpha * (value * input). No sorting or coalescing occurs.
//! Empty products only scale output. A zero alpha reads no numerical input and
//! a zero beta reads no old output. An empty major within a nonempty gathered
//! product still stores alpha * zero, retaining the checked CSR behavior.

const builtin = @import("builtin");
const pattern = @import("../pattern.zig");
const scalar = @import("../scalar.zig");
const dense = @import("../../numerics/dense.zig");

pub fn scaleOutput(comptime T: type, output: []T, scale: T) void {
    if (scalar.isZero(T, scale)) {
        // In particular, do not propagate NaNs from an unused old output.
        @memset(output, scalar.zero(T));
    } else if (!scalar.isOne(T, scale)) {
        for (output) |*value| value.* = scalar.multiply(T, value.*, scale);
    }
}

pub fn storeProduct(comptime T: type, destination: *T, product: T, result_scale: T) void {
    // Keep the baseline's addition order and beta=0 nonread, including its
    // signed-zero behavior. No result is read when beta compares equal to zero.
    if (scalar.isZero(T, result_scale)) {
        destination.* = scalar.add(T, scalar.zero(T), product);
    } else if (scalar.isOne(T, result_scale)) {
        destination.* = scalar.add(T, destination.*, product);
    } else {
        destination.* = scalar.add(T, scalar.multiply(T, result_scale, destination.*), product);
    }
}

// Normalize before converting to usize: a one-based encoded endpoint may be
// wider than usize even when the decoded physical position is representable.
fn decoded(comptime I: type, value: I, base: pattern.IndexBase) usize {
    return @intCast(value - @as(I, if (base == .one) 1 else 0));
}

fn majorRange(comptime O: type, comptime I: type, p: pattern.Pattern(O, I), major: usize) pattern.EntryRange {
    const pair = switch (p.ranges) {
        .contiguous => |offsets| .{ offsets[major], offsets[major + 1] },
        .split => |split| .{ split.starts[major], split.ends[major] },
    };
    return .{ .begin = decoded(O, pair[0], p.index_base), .end = decoded(O, pair[1], p.index_base) };
}

fn hasEntries(comptime O: type, comptime I: type, p: pattern.Pattern(O, I)) bool {
    switch (p.ranges) {
        .contiguous => return p.ordinals.len != 0,
        .split => |split| {
            for (split.starts, split.ends) |first, last| {
                if (first != last) return true;
            }
            return false;
        },
    }
}

/// Preconditions are documented at file scope. Extents, ordinals and arithmetic
/// positions remain native-width; O and I only encode borrowed sparse storage.
/// Split empty intervals can lie beyond values.len: no numerical slice is ever
/// formed from an interval, so only actually referenced values are accessed.
pub fn executeValidated(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), input: []const T, output: []T, scale: T, result_scale: T) void {
    if (tryInterleavedRealCsrVector(T, O, I, operand, input, output, scale, result_scale)) return;
    executeLanes(T, O, I, 1, operand, .general, .{.{ .values = input, .length = input.len, .stride = 1 }}, .{.{ .values = output, .length = output.len, .stride = 1 }}, scale, result_scale);
}

/// Real zero-based contiguous CSR. The caller validates the sparse view and
/// exact disjoint vector extents, and handles empty products and zero alpha.
/// Normal gathers and transformed scatters preserve stored entry order at
/// each result coordinate.
pub fn executeRealCsrVectorValidated(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), input: []const T, output: []T, scale: T, result_scale: T) void {
    @setFloatMode(.strict);
    if (operand.operation != .normal) {
        return scatterRealCsrVector(T, O, I, operand, input, output, scale, result_scale);
    }
    if (comptime T == f64 and builtin.target.cpu.arch == .x86_64) {
        if (output.len >= 32 and canInterleaveSparseRows())
            return interleavedRealCsrRows(O, I, operand, input, output, scale, result_scale);
    }
    const offsets = operand.pattern.ranges.contiguous;
    const columns = operand.pattern.ordinals.ptr;
    const values = operand.values.ptr;
    var row: usize = 0;
    // x86 packed f32 arithmetic has four lanes. Keep its scalar path
    // here so unused lanes cannot raise floating-point exception flags.
    const two_lane_supported = builtin.target.cpu.arch != .x86_64 or T == f64;
    if (two_lane_supported and output.len >= 32 and canInterleaveSparseRows()) {
        while (output.len - row >= 2) : (row += 2) {
            const first: usize = @intCast(offsets[row]);
            const middle: usize = @intCast(offsets[row + 1]);
            const end: usize = @intCast(offsets[row + 2]);
            const shared = @min(middle - first, end - middle);
            const V = @Vector(2, T);
            var sums: V = @splat(0);
            for (0..shared) |i| {
                const coefficients: V = .{ values[first + i], values[middle + i] };
                const samples: V = .{ input[@as(usize, @intCast(columns[first + i]))], input[@as(usize, @intCast(columns[middle + i]))] };
                sums += coefficients * samples;
            }
            const first_sum = sparseRowTail(T, I, values, columns, input.ptr, 0, first + shared, middle, sums[0]);
            const second_sum = sparseRowTail(T, I, values, columns, input.ptr, 0, middle + shared, end, sums[1]);
            storeProduct(T, &output[row], scale * first_sum, result_scale);
            storeProduct(T, &output[row + 1], scale * second_sum, result_scale);
        }
    }
    while (row < output.len) : (row += 1) {
        const first: usize = @intCast(offsets[row]);
        const end: usize = @intCast(offsets[row + 1]);
        const sum = sparseRowTail(T, I, values, columns, input.ptr, 0, first, end, 0);
        storeProduct(T, &output[row], scale * sum, result_scale);
    }
}

// Keep scatter separate from the normal gather so its temporaries stay local.
noinline fn scatterRealCsrVector(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), input: []const T, output: []T, scale: T, result_scale: T) void {
    @setFloatMode(.strict);
    scaleOutput(T, output, result_scale);
    const columns = operand.pattern.ordinals.ptr;
    const values = operand.values.ptr;
    const results = output.ptr;
    const grouped = canInterleaveSparseRows();
    var entry: usize = 0;
    for (operand.pattern.ranges.contiguous[1..], 0..) |end, row| {
        const limit: usize = @intCast(end);
        if (entry == limit) continue;
        const sample = input.ptr[row];
        // Compute four independent products under default controls, then
        // scatter in stored order. Repeated columns must see prior updates.
        while (grouped and limit - entry >= 4) : (entry += 4) {
            const ordinals: [4]I = columns[entry..][0..4].*;
            const V = @Vector(4, T);
            const coefficients: V = values[entry..][0..4].*;
            const deltas = @as(V, @splat(scale)) * (coefficients * @as(V, @splat(sample)));
            inline for (0..4) |lane| {
                const column: usize = @intCast(ordinals[lane]);
                results[column] += deltas[lane];
            }
        }
        while (entry < limit) : (entry += 1) {
            const column: usize = @intCast(columns[entry]);
            results[column] += scale * (values[entry] * sample);
        }
    }
}

inline fn sparseRowTail(comptime T: type, comptime I: type, values: [*]const T, columns: [*]const I, input: [*]const T, base: I, first: usize, end: usize, initial: T) T {
    @setFloatMode(.strict);
    var sum = initial;
    for (first..end) |entry| {
        const col: usize = @intCast(columns[entry] - base);
        sum += values[entry] * input[col];
    }
    return sum;
}

inline fn tryInterleavedRealCsrVector(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), input: []const T, output: []T, scale: T, result_scale: T) bool {
    if (comptime T == f64 and builtin.target.cpu.arch == .x86_64) {
        const p = operand.pattern;
        if (p.major_axis == .row and operand.operation == .normal and output.len >= 32 and
            canInterleaveSparseRows() and !scalar.isZero(T, scale) and hasEntries(O, I, p))
        {
            interleavedRealCsrRows(O, I, operand, input, output, scale, result_scale);
            return true;
        }
    }
    return false;
}

// Independent row reductions overlap multiplication and addition latency.
// Evaluate only a common live prefix together and then finish each row's
// actual remaining entries. Default thread controls permit reordering
// work between independent rows, not within a stored CSR row.
noinline fn interleavedRealCsrRows(comptime O: type, comptime I: type, operand: pattern.Operand(f64, O, I), input: []const f64, output: []f64, scale: f64, result_scale: f64) void {
    @setFloatMode(.strict);
    const count = 4;
    const p = operand.pattern;
    const base: I = if (p.index_base == .one) 1 else 0;
    const offset_base: O = if (p.index_base == .one) 1 else 0;
    const starts, const ends = switch (p.ranges) {
        .contiguous => |offsets| .{ offsets.ptr, offsets[1..].ptr },
        .split => |split| .{ split.starts.ptr, split.ends.ptr },
    };
    const columns = p.ordinals.ptr;
    const values = operand.values.ptr;
    const x = input.ptr;
    var row: usize = 0;
    while (output.len - row >= count) : (row += count) {
        var ranges: [count]pattern.EntryRange = undefined;
        var common: usize = ~@as(usize, 0);
        inline for (0..count) |i| {
            ranges[i] = .{
                .begin = @intCast(starts[row + i] - offset_base),
                .end = @intCast(ends[row + i] - offset_base),
            };
            common = @min(common, ranges[i].end - ranges[i].begin);
        }
        var sums: [count]f64 = @splat(0);
        for (0..common) |step| {
            inline for (0..count) |i| {
                const entry = ranges[i].begin + step;
                const column: usize = @intCast(columns[entry] - base);
                sums[i] += values[entry] * x[column];
            }
        }
        inline for (0..count) |i| {
            if (ranges[i].begin + common < ranges[i].end) {
                sums[i] = realSparseRowTail(I, values, columns, x, base, ranges[i].begin + common, ranges[i].end, sums[i]);
            }
            storeProduct(f64, &output[row + i], scale * sums[i], result_scale);
        }
    }
    while (row < output.len) : (row += 1) {
        const first: usize = @intCast(starts[row] - offset_base);
        const end: usize = @intCast(ends[row] - offset_base);
        const sum = realSparseRowTail(I, values, columns, x, base, first, end, 0);
        storeProduct(f64, &output[row], scale * sum, result_scale);
    }
}

noinline fn realSparseRowTail(comptime I: type, values: [*]const f64, columns: [*]const I, input: [*]const f64, base: I, first: usize, end: usize, initial: f64) f64 {
    return sparseRowTail(f64, I, values, columns, input, base, first, end, initial);
}

const canInterleaveSparseRows = @import("../../numerics/floating_point.zig").defaultControls;

/// Interpretation of the original coordinates, independent of compressed storage.
/// All non-general interpretations currently require a square matrix. FULL/block
/// semantics are not represented; this is an internal contract, not a vendor enum.
pub const StoredTriangle = enum { lower, upper };
pub const Diagonal = enum { stored, unit };
pub const Half = struct { triangle: StoredTriangle, diagonal: Diagonal };
pub const MatrixSemantics = union(enum) {
    general,
    symmetric: Half,
    hermitian: Half,
    triangular: Half,
    diagonal: Diagonal,
};

pub fn acceptsShape(semantics: MatrixSemantics, rows: usize, columns: usize) bool {
    return switch (semantics) {
        .general => true,
        else => rows == columns,
    };
}

/// In addition to executeValidated's preconditions, acceptsShape must be true.
/// General delegates without changing its gather/scatter expressions. Structured
/// execution scales output once, emits implicit diagonal identities in logical
/// order, then visits stored majors/physical references, direct then mirror.
/// Duplicates are never coalesced. Opposite-half and unit-diagonal values are not
/// numerically read, but the caller still validates all referenced metadata and
/// capacities and retains its full output-alias restrictions.
///
/// Hermitian stored diagonal uses only .re, synthesizing an imaginary +0 before
/// the requested transform. Unit diagonal adds alpha*x without a synthetic 1*x.
/// Stored contributions use alpha*(value*x), without zero-value/input skipping.
/// These IEEE expression choices are not a vendor bit-pattern guarantee. Empty
/// storage with unit diagonal is an identity, not an empty product. Empty split
/// intervals may end beyond values.len; only referenced entries access values.
pub fn executeStructuredValidated(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), semantics: MatrixSemantics, input: []const T, output: []T, scale: T, result_scale: T) void {
    if (semantics == .general and tryInterleavedRealCsrVector(T, O, I, operand, input, output, scale, result_scale)) return;
    executeLanes(T, O, I, 1, operand, semantics, .{.{ .values = input, .length = input.len, .stride = 1 }}, .{.{ .values = output, .length = output.len, .stride = 1 }}, scale, result_scale);
}

/// Same operand/semantics and no-alias preconditions as the vector entry, plus
/// checked input/output panel geometry: input is K x R, output is M x R for
/// op(A) of shape M x K. B/C layouts may differ internally. Only logical values
/// are accessed; capacity tails and padding remain untouched. There is no
/// admission, allocation, validation certificate or hidden resource state.
/// A sufficiently wide row-major CSR panel uses contiguous RHS tiles.
/// Other paths share sparse loads across two RHS lanes and an odd tail.
pub fn executePanelValidated(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), semantics: MatrixSemantics, input: dense.ConstPanel(T), output: dense.Panel(T), scale: T, result_scale: T) void {
    if (output.shape.row_count == 0 or output.shape.column_count == 0) return;
    // This branch must precede B column formation: K=0 may permit an arbitrary
    // stride with no B storage. Empty unit-structured storage is not empty work.
    const empty_general = switch (semantics) {
        .general => !hasEntries(O, I, operand.pattern),
        else => false,
    };
    if (scalar.isZero(T, scale) or empty_general) {
        for (0..output.shape.column_count) |column| scaleColumn(T, output.column(column), result_scale);
        return;
    }
    if (comptime builtin.target.cpu.arch == .x86_64 and
        (T == f64 or (T == scalar.ComplexF64 and builtin.zig_backend == .stage2_llvm and @import("std").Target.x86.featureSetHas(builtin.target.cpu.features, .avx2))))
    {
        // Interleaving helps short rows. With longer rows independent
        // streams can compete for cache. Use backing capacity as a cheap
        // footprint estimate, not a count of live entries: split ranges
        // can have gaps or overlap. Neither path reads unused entries.
        if (output.shape.column_count == 1 and output.shape.row_count >= 32 and
            operand.values.len <= output.shape.row_count *| 48 and
            semantics == .general and operand.pattern.major_axis == .row and operand.operation == .normal)
        {
            const x = input.column(0);
            const y = output.column(0);
            const unit_stride = x.stride == 1 and y.stride == 1;
            // Real packed vectors reuse the established MV path. Complex
            // packed vectors already use it through executeLanes below.
            if (comptime T == f64) {
                if (unit_stride and canInterleaveSparseRows())
                    return interleavedRealCsrRows(O, I, operand, x.values[0..x.length], y.values[0..y.length], scale, result_scale);
            } else if (!unit_stride and canInterleaveSparseRows()) {
                const strides: PanelStrides = .{ .input = x.stride, .output = y.stride };
                return complexNormalVector(O, I, true, operand, x.values, y.values, strides, scale, result_scale);
            }
        }
    }
    if (semantics == .general and operand.pattern.major_axis == .row and operand.operation == .normal and
        input.shape.layout == .row_major and output.shape.layout == .row_major and
        output.shape.column_count >= (if (builtin.target.cpu.arch == .x86_64) @as(usize, 4) else 8) and canInterleaveSparseRows())
    {
        return rowMajorCsrPanel(T, O, I, operand, input, output, scale, result_scale);
    }
    var first: usize = 0;
    while (output.shape.column_count - first >= 2) : (first += 2) {
        executeLanes(T, O, I, 2, operand, semantics, .{ input.column(first), input.column(first + 1) }, .{ output.column(first), output.column(first + 1) }, scale, result_scale);
    }
    if (first < output.shape.column_count) {
        executeLanes(T, O, I, 1, operand, semantics, .{input.column(first)}, .{output.column(first)}, scale, result_scale);
    }
}

// Contiguous RHS lanes share each CSR index/value load. The row and each
// lane's terms are still traversed in stored order; the tile never spans
// a row's logical width or touches dense padding. Default controls permit
// interleaving the independent dot products without observable trap order.
fn rowMajorCsrPanel(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), input: dense.ConstPanel(T), output: dense.Panel(T), scale: T, result_scale: T) void {
    const cpu = builtin.target.cpu;
    const avx512 = comptime cpu.arch == .x86_64 and @import("std").Target.x86.featureSetHas(cpu.features, .avx512f);
    const width = comptime if (avx512)
        (if (scalar.isComplex(T)) 16 else 32)
    else if (!scalar.isComplex(T) and cpu.arch.isAarch64()) 16 else 8;
    const p = operand.pattern;
    const columns = output.shape.column_count;
    if (comptime avx512 and T == f64) {
        // Keep the register block power-of-two sized. Accumulate
        // just the live tail beside a full group of vector registers.
        inline for (.{ 16, 32 }) |main| {
            if (columns > main and columns <= main + 3) switch (columns - main) {
                inline 1, 2, 3 => |tail| return rowMajorCsrRemainder(T, O, I, main, tail, operand, input, output, scale, result_scale),
                else => unreachable,
            };
        }
    }
    for (0..p.majorCount()) |row| {
        const range = majorRange(O, I, p, row);
        const result = output.values[row * output.shape.leading_dimension ..][0..columns];
        var first: usize = 0;
        while (columns - first >= width) : (first += width) {
            rowMajorCsrTile(T, I, width, operand, range, input, result[first..][0..width], first, scale, result_scale);
        }
        inline for (.{ 16, 8, 4 }) |part| {
            if (width > part and columns - first >= part) {
                rowMajorCsrTile(T, I, part, operand, range, input, result[first..][0..part], first, scale, result_scale);
                first += part;
            }
        }
        // Keep the last two or three live columns on one sparse traversal.
        if (comptime builtin.target.cpu.arch == .x86_64) {
            switch (columns - first) {
                inline 1, 2, 3 => |tail| rowMajorCsrTile(T, I, tail, operand, range, input, result[first..][0..tail], first, scale, result_scale),
                else => {},
            }
        } else {
            while (first < columns) : (first += 1) {
                rowMajorCsrTile(T, I, 1, operand, range, input, result[first..][0..1], first, scale, result_scale);
            }
        }
    }
}

inline fn rowMajorCsrTile(comptime T: type, comptime I: type, comptime width: usize, operand: anytype, range: pattern.EntryRange, input: dense.ConstPanel(T), result: *[width]T, first: usize, scale: T, result_scale: T) void {
    @setFloatMode(.strict);
    const stride = input.shape.leading_dimension;
    const base: I = if (operand.pattern.index_base == .one) 1 else 0;
    if (comptime width == 1) {
        var sum = scalar.zero(T);
        for (range.begin..range.end) |entry| {
            const column: usize = @intCast(operand.pattern.ordinals[entry] - base);
            sum = scalar.add(T, sum, scalar.multiply(T, operand.values[entry], input.values[column * stride + first]));
        }
        storeProduct(T, &result[0], scalar.multiply(T, scale, sum), result_scale);
    } else if (comptime scalar.isComplex(T)) {
        const R = @TypeOf(scale.re);
        const V = @Vector(width, R);
        const contiguous = comptime width >= 4 and builtin.target.cpu.arch == .x86_64 and
            @import("std").Target.x86.featureSetHas(builtin.target.cpu.features, .avx2);
        var sum_re: V = @splat(0);
        var sum_im: V = @splat(0);
        for (range.begin..range.end) |entry| {
            const column: usize = @intCast(operand.pattern.ordinals[entry] - base);
            const samples = input.values[column * stride + first ..][0..width];
            var xr: V = undefined;
            var xi: V = undefined;
            if (contiguous) {
                xr, xi = complexComponents(T, width, samples);
            } else {
                inline for (0..width) |lane| {
                    xr[lane] = samples[lane].re;
                    xi[lane] = samples[lane].im;
                }
            }
            const value = operand.values[entry];
            const ar: V = @splat(value.re);
            const ai: V = @splat(value.im);
            sum_re += ar * xr - ai * xi;
            sum_im += ar * xi + ai * xr;
        }
        const ar: V = @splat(scale.re);
        const ai: V = @splat(scale.im);
        const re = ar * sum_re - ai * sum_im;
        const im = ar * sum_im + ai * sum_re;
        if (contiguous) {
            const old = if (scalar.isZero(T, result_scale))
                [2]V{ @splat(0), @splat(0) }
            else if (scalar.isOne(T, result_scale))
                complexComponents(T, width, result)
            else old: {
                const old_re, const old_im = complexComponents(T, width, result);
                const br: V = @splat(result_scale.re);
                const bi: V = @splat(result_scale.im);
                break :old .{ br * old_re - bi * old_im, br * old_im + bi * old_re };
            };
            storeComplexComponents(T, width, result, .{ old[0] + re, old[1] + im });
        } else {
            inline for (0..width) |lane| storeProduct(T, &result[lane], .{ .re = re[lane], .im = im[lane] }, result_scale);
        }
    } else {
        rowMajorCsrReal(T, I, width, 0, operand, range, input, result, first, scale, result_scale);
    }
}

noinline fn rowMajorCsrRemainder(comptime T: type, comptime O: type, comptime I: type, comptime main: usize, comptime tail: usize, operand: pattern.Operand(T, O, I), input: dense.ConstPanel(T), output: dense.Panel(T), scale: T, result_scale: T) void {
    const p = operand.pattern;
    for (0..p.majorCount()) |row| {
        const range = majorRange(O, I, p, row);
        const result = output.values[row * output.shape.leading_dimension ..][0 .. main + tail];
        rowMajorCsrReal(T, I, main, tail, operand, range, input, result, 0, scale, result_scale);
    }
}

inline fn rowMajorCsrReal(comptime T: type, comptime I: type, comptime width: usize, comptime tail: usize, operand: anytype, range: pattern.EntryRange, input: dense.ConstPanel(T), result: *[width + tail]T, first: usize, scale: T, result_scale: T) void {
    @setFloatMode(.strict);
    const stride = input.shape.leading_dimension;
    const base: I = if (operand.pattern.index_base == .one) 1 else 0;
    const V = @Vector(width, T);
    var sums: V = @splat(0);
    var extras: [tail]T = @splat(0);
    for (range.begin..range.end) |entry| {
        const column: usize = @intCast(operand.pattern.ordinals[entry] - base);
        const samples = input.values[column * stride + first ..][0 .. width + tail];
        const value = operand.values[entry];
        sums += @as(V, @splat(value)) * @as(V, samples[0..width].*);
        inline for (0..tail) |j| extras[j] += value * samples[width + j];
    }
    const products = @as(V, @splat(scale)) * sums;
    // Same arithmetic and beta=0 nonread as storeProduct, in real lanes.
    const main = result[0..width];
    main.* = if (scalar.isZero(T, result_scale))
        @as(V, @splat(0)) + products
    else if (scalar.isOne(T, result_scale))
        @as(V, main.*) + products
    else
        @as(V, @splat(result_scale)) * @as(V, main.*) + products;
    inline for (0..tail) |j| storeProduct(T, &result[width + j], scale * extras[j], result_scale);
}

// Interleave the two loaded half-blocks within each native 128-bit lane.
// Both accumulators retain that same order until the inverse output shuffle.
// For eight f64 RHS, the order is 0,4,1,5,2,6,3,7. This permits lane-local
// x86 permutations and preserves every RHS's sum.
fn complexLaneOrder(comptime R: type, comptime lanes: usize) [lanes]usize {
    const chunk = @min(lanes, if (@import("std").Target.x86.featureSetHas(builtin.target.cpu.features, .avx512f)) 64 / @sizeOf(R) else 32 / @sizeOf(R));
    const pairs_per_lane = 16 / (2 * @sizeOf(R));
    var order: [lanes]usize = undefined;
    for (0..lanes) |i| {
        const offset = i % chunk;
        const half = (offset / pairs_per_lane) % 2;
        const group = offset / (2 * pairs_per_lane);
        const pair = offset % pairs_per_lane;
        order[i] = i - offset + half * (chunk / 2) + group * pairs_per_lane + pair;
    }
    return order;
}

// Contiguous complex loads and stores avoid gathering scalar components.
// Explicit permutations split the AoS into two vectors, so no inactive
// arithmetic is evaluated and the real subtraction stays a subtraction.
inline fn complexComponents(comptime T: type, comptime lanes: usize, samples: *const [lanes]T) [2]@Vector(lanes, @TypeOf(@as(T, undefined).re)) {
    const R = @TypeOf(@as(T, undefined).re);
    const parts: *const [2 * lanes]R = @ptrCast(samples);
    const interleaved: @Vector(2 * lanes, R) = parts.*;
    const masks = comptime masks: {
        var re: [lanes]i32 = undefined;
        var im: [lanes]i32 = undefined;
        for (complexLaneOrder(R, lanes), 0..) |sample, lane| {
            re[lane] = @intCast(2 * sample);
            im[lane] = @intCast(2 * sample + 1);
        }
        break :masks .{ re, im };
    };
    return .{
        @shuffle(R, interleaved, undefined, masks[0]),
        @shuffle(R, interleaved, undefined, masks[1]),
    };
}

inline fn storeComplexComponents(comptime T: type, comptime lanes: usize, result: *[lanes]T, components: [2]@Vector(lanes, @TypeOf(@as(T, undefined).re))) void {
    const R = @TypeOf(@as(T, undefined).re);
    const parts: *[2 * lanes]R = @ptrCast(result);
    const mask = comptime mask: {
        var indices: [2 * lanes]i32 = undefined;
        for (complexLaneOrder(R, lanes), 0..) |sample, lane| {
            indices[2 * sample] = @intCast(lane);
            indices[2 * sample + 1] = ~@as(i32, @intCast(lane));
        }
        break :mask indices;
    };
    parts.* = @shuffle(R, components[0], components[1], mask);
}

/// Checked CSR frontend only. In addition to executePanelValidated's checks,
/// the caller guarantees zero-based contiguous CSR, real scalars, nonempty
/// values, nonzero alpha, and nonempty column-major panels. Keep each dot
/// product or scatter in its original storage order while sharing index and
/// value reads across RHS columns with known unit row strides.
pub fn executeRealCsrPanelValidated(comptime T: type, comptime O: type, comptime I: type, operand: pattern.Operand(T, O, I), input: dense.ConstPanel(T), output: dense.Panel(T), scale: T, result_scale: T) void {
    if (operand.operation == .normal) {
        realCsrPanel(T, O, I, false, operand, input, output, scale, result_scale);
    } else {
        realCsrPanel(T, O, I, true, operand, input, output, scale, result_scale);
    }
}

fn realCsrPanel(comptime T: type, comptime O: type, comptime I: type, comptime transpose: bool, operand: pattern.Operand(T, O, I), input: dense.ConstPanel(T), output: dense.Panel(T), scale: T, result_scale: T) void {
    const columns = output.shape.column_count;
    var first: usize = 0;
    // Amortize index loads across small scatter destinations. Eight f64
    // streams cost more than four on the measured x86-64 native path.
    const wide = switch (builtin.target.cpu.arch) {
        .aarch64 => true,
        .x86_64 => T == f32,
        else => false,
    };
    const tile_budget_bytes = 16 * 1024;
    if (transpose and wide and columns >= 8 and
        output.shape.row_count <= tile_budget_bytes / (8 * @sizeOf(T)) and canInterleaveSparseRows())
    {
        while (columns - first >= 8) : (first += 8) {
            realCsrColumns(T, O, I, transpose, 8, operand, input, output, first, scale, result_scale);
        }
    }
    while (columns - first >= 4) : (first += 4) {
        realCsrColumns(T, O, I, transpose, 4, operand, input, output, first, scale, result_scale);
    }
    if (columns - first >= 2) {
        realCsrColumns(T, O, I, transpose, 2, operand, input, output, first, scale, result_scale);
        first += 2;
    }
    if (first != columns) realCsrColumns(T, O, I, transpose, 1, operand, input, output, first, scale, result_scale);
}

inline fn csrPairTerm(comptime T: type, comptime width: usize, operand: anytype, sources: [2][*]const T, entry: usize) @Vector(width, T) {
    @setFloatMode(.strict);
    const V = @Vector(width, T);
    const column: usize = @intCast(operand.pattern.ordinals[entry]);
    const x0 = sources[0][column];
    const x1 = sources[1][column];
    const pair: V = if (width == 4) .{ x0, x1, x0, x1 } else .{ x0, x1 };
    // Make the duplicated inputs explicit to the optimizer. Discarding
    // either pair before the multiplication can change floating-point flags.
    const samples = if (width == 4) asm (""
        : [out] "=x" (-> V),
        : [in] "0" (pair),
    ) else pair;
    return @as(V, @splat(operand.values[entry])) * samples;
}

fn realCsrColumns(comptime T: type, comptime O: type, comptime I: type, comptime transpose: bool, comptime lanes: usize, operand: pattern.Operand(T, O, I), input: dense.ConstPanel(T), output: dense.Panel(T), first: usize, scale: T, result_scale: T) void {
    @setFloatMode(.strict);
    var sources: [lanes][*]const T = undefined;
    var destinations: [lanes][*]T = undefined;
    inline for (0..lanes) |lane| {
        sources[lane] = input.column(first + lane).values.ptr;
        const result = output.column(first + lane);
        destinations[lane] = result.values.ptr;
        if (transpose) scaleOutput(T, result.values[0..result.length], result_scale);
    }
    var entry: usize = 0;
    for (operand.pattern.ranges.contiguous[1..], 0..) |end, row| {
        const limit: usize = @intCast(end);
        if (transpose) {
            if (entry == limit) continue;
            var samples: [lanes]T = undefined;
            inline for (0..lanes) |lane| samples[lane] = sources[lane][row];
            while (entry < limit) : (entry += 1) {
                const column: usize = @intCast(operand.pattern.ordinals[entry]);
                const value = operand.values[entry];
                if (lanes == 8) {
                    const V = @Vector(lanes, T);
                    const changes = @as(V, @splat(scale)) * (@as(V, @splat(value)) * @as(V, samples));
                    inline for (0..lanes) |lane| destinations[lane][column] += changes[lane];
                } else {
                    inline for (0..lanes) |lane| destinations[lane][column] += scale * (value * samples[lane]);
                }
            }
        } else if (lanes == 2) {
            // x86 multiplies all four f32 lanes. Duplicate the two samples
            // so spare lanes cannot turn an infinite coefficient into Inf * 0.
            const width = if (builtin.target.cpu.arch == .x86_64 and T == f32) 4 else 2;
            var sum: @Vector(width, T) = @splat(0);
            if (width == 4) {
                while (limit - entry >= 4) : (entry += 4) {
                    inline for (0..4) |j| sum += csrPairTerm(T, width, operand, sources, entry + j);
                }
            }
            while (entry < limit) : (entry += 1) {
                sum += csrPairTerm(T, width, operand, sources, entry);
            }
            // Keep the high lanes live across the loop without a memory spill.
            if (width == 4) asm volatile (""
                :
                : [lanes] "x" (sum),
            );
            inline for (0..2) |lane| storeProduct(T, &destinations[lane][row], scale * sum[lane], result_scale);
        } else {
            var sums: [lanes]T = @splat(0);
            while (entry < limit) : (entry += 1) {
                const column: usize = @intCast(operand.pattern.ordinals[entry]);
                const value = operand.values[entry];
                inline for (0..lanes) |lane| sums[lane] += value * sources[lane][column];
            }
            inline for (0..lanes) |lane| storeProduct(T, &destinations[lane][row], scale * sums[lane], result_scale);
        }
    }
}

fn scaleColumn(comptime T: type, output: dense.Column(T), scale: T) void {
    if (output.stride == 1) return scaleOutput(T, output.values[0..output.length], scale);
    if (scalar.isZero(T, scale)) {
        for (0..output.length) |row| output.at(row).* = scalar.zero(T);
    } else if (!scalar.isOne(T, scale)) {
        for (0..output.length) |row| output.at(row).* = scalar.multiply(T, output.at(row).*, scale);
    }
}

fn contribution(comptime T: type, comptime lanes: usize, operation: pattern.Operation, row: usize, column: usize, value: T, inputs: [lanes]dense.ConstColumn(T), outputs: [lanes]dense.Column(T), scale: T) void {
    const destination = if (operation == .normal) row else column;
    const source = if (operation == .normal) column else row;
    const v = scalar.maybeConjugate(T, value, operation == .adjoint);
    inline for (0..lanes) |lane| outputs[lane].at(destination).* = scalar.add(T, outputs[lane].at(destination).*, scalar.multiply(T, scale, scalar.multiply(T, v, inputs[lane].at(source))));
}

fn executeLanes(comptime T: type, comptime O: type, comptime I: type, comptime lanes: usize, operand: pattern.Operand(T, O, I), semantics: MatrixSemantics, inputs: [lanes]dense.ConstColumn(T), outputs: [lanes]dense.Column(T), scale: T, result_scale: T) void {
    comptime {
        if (lanes != 1 and lanes != 2) @compileError("Sparse product uses one or two RHS lanes");
    }
    switch (semantics) {
        .general => return generalLanes(T, O, I, lanes, operand, inputs, outputs, scale, result_scale),
        else => {},
    }
    inline for (0..lanes) |lane| scaleColumn(T, outputs[lane], result_scale);
    if (scalar.isZero(T, scale) or outputs[0].length == 0) return;
    const diagonal = switch (semantics) {
        .symmetric, .hermitian, .triangular => |half| half.diagonal,
        .diagonal => |d| d,
        .general => unreachable,
    };
    if (diagonal == .unit) {
        for (0..outputs[0].length) |row| {
            inline for (0..lanes) |lane| outputs[lane].at(row).* = scalar.add(T, outputs[lane].at(row).*, scalar.multiply(T, scale, inputs[lane].at(row)));
        }
    }
    const hermitian = switch (semantics) {
        .hermitian => true,
        else => false,
    };
    const mirror = switch (semantics) {
        .symmetric, .hermitian => true,
        else => false,
    };
    const p = operand.pattern;
    for (0..p.majorCount()) |major| {
        const range = majorRange(O, I, p, major);
        for (range.begin..range.end) |entry| {
            const minor = decoded(I, p.ordinals[entry], p.index_base);
            const row = if (p.major_axis == .row) major else minor;
            const column = if (p.major_axis == .row) minor else major;
            if (row == column) {
                if (diagonal == .unit) continue;
                const value = if (comptime scalar.isComplex(T))
                    if (hermitian) T{ .re = operand.values[entry].re, .im = 0 } else operand.values[entry]
                else
                    operand.values[entry];
                contribution(T, lanes, operand.operation, row, column, value, inputs, outputs, scale);
                continue;
            }
            const selected = switch (semantics) {
                .symmetric, .hermitian, .triangular => |half| if (half.triangle == .lower) row > column else row < column,
                .diagonal => false,
                .general => unreachable,
            };
            if (!selected) continue;
            const value = operand.values[entry];
            contribution(T, lanes, operand.operation, row, column, value, inputs, outputs, scale);
            if (mirror) contribution(T, lanes, operand.operation, column, row, scalar.maybeConjugate(T, value, hermitian), inputs, outputs, scale);
        }
    }
}

const PanelStrides = struct { input: usize, output: usize };

// Independent rows have no reduction dependencies. Interleave two complete
// complex products under default controls while preserving each row's original
// entry order. Both ranges remain independent for unequal lengths and gaps.
noinline fn complexNormalVector(comptime O: type, comptime I: type, comptime strided: bool, operand: pattern.Operand(scalar.ComplexF64, O, I), input: []const scalar.ComplexF64, output: []scalar.ComplexF64, strides: if (strided) PanelStrides else void, scale: scalar.ComplexF64, result_scale: scalar.ComplexF64) void {
    @setFloatMode(.strict);
    const T = scalar.ComplexF64;
    const p = operand.pattern;
    const rows = if (strided) p.row_count else output.len;
    const input_stride = if (strided) strides.input else 1;
    const output_stride = if (strided) strides.output else 1;
    const values = operand.values.ptr;
    const columns = p.ordinals.ptr;
    const ranges: struct { starts: []const O, ends: []const O } = switch (p.ranges) {
        .contiguous => |offsets| .{ .starts = offsets[0..rows], .ends = offsets[1..] },
        .split => |split| .{ .starts = split.starts, .ends = split.ends },
    };
    var row: usize = 0;
    while (rows - row >= 2) : (row += 2) {
        const r0: pattern.EntryRange = .{ .begin = decoded(O, ranges.starts[row], p.index_base), .end = decoded(O, ranges.ends[row], p.index_base) };
        const r1: pattern.EntryRange = .{ .begin = decoded(O, ranges.starts[row + 1], p.index_base), .end = decoded(O, ranges.ends[row + 1], p.index_base) };
        // Very short shared prefixes cannot amortize the interleaved loop.
        const common = @min(r0.end - r0.begin, r1.end - r1.begin);
        const shared = if (common >= 4) common else 0;
        const V = @Vector(4, f64);
        var sums: V = @splat(0);
        for (0..shared) |i| {
            const e0 = r0.begin + i;
            const e1 = r1.begin + i;
            const x0 = input.ptr[decoded(I, columns[e0], p.index_base) * input_stride];
            const x1 = input.ptr[decoded(I, columns[e1], p.index_base) * input_stride];
            const term0 = scalar.multiply(T, values[e0], x0);
            const term1 = scalar.multiply(T, values[e1], x1);
            sums += @as(V, .{ term0.re, term0.im, term1.re, term1.im });
        }
        const sum0 = complexVectorTail(I, p.index_base, values, columns, input.ptr, input_stride, r0.begin + shared, r0.end, .{ .re = sums[0], .im = sums[1] });
        const sum1 = complexVectorTail(I, p.index_base, values, columns, input.ptr, input_stride, r1.begin + shared, r1.end, .{ .re = sums[2], .im = sums[3] });
        storeProduct(T, &output[row * output_stride], scalar.multiply(T, scale, sum0), result_scale);
        storeProduct(T, &output[(row + 1) * output_stride], scalar.multiply(T, scale, sum1), result_scale);
    }
    while (row < rows) : (row += 1) {
        const range: pattern.EntryRange = .{ .begin = decoded(O, ranges.starts[row], p.index_base), .end = decoded(O, ranges.ends[row], p.index_base) };
        const sum = complexVectorTail(I, p.index_base, values, columns, input.ptr, input_stride, range.begin, range.end, scalar.zero(T));
        storeProduct(T, &output[row * output_stride], scalar.multiply(T, scale, sum), result_scale);
    }
}

inline fn complexVectorTail(comptime I: type, base: pattern.IndexBase, values: [*]const scalar.ComplexF64, columns: [*]const I, input: [*]const scalar.ComplexF64, stride: usize, begin: usize, end: usize, initial: scalar.ComplexF64) scalar.ComplexF64 {
    @setFloatMode(.strict);
    const T = scalar.ComplexF64;
    var sum = initial;
    for (begin..end) |entry| {
        const x = input[decoded(I, columns[entry], base) * stride];
        sum = scalar.add(T, sum, scalar.multiply(T, values[entry], x));
    }
    return sum;
}

fn generalLanes(comptime T: type, comptime O: type, comptime I: type, comptime lanes: usize, operand: pattern.Operand(T, O, I), inputs: [lanes]dense.ConstColumn(T), outputs: [lanes]dense.Column(T), scale: T, result_scale: T) void {
    const p = operand.pattern;
    if (scalar.isZero(T, scale) or outputs[0].length == 0 or !hasEntries(O, I, p)) {
        inline for (0..lanes) |lane| scaleColumn(T, outputs[lane], result_scale);
        return;
    }
    if (comptime T == scalar.ComplexF64 and lanes == 1 and builtin.target.cpu.arch == .x86_64 and
        builtin.zig_backend == .stage2_llvm and @import("std").Target.x86.featureSetHas(builtin.target.cpu.features, .avx2))
    {
        if (p.major_axis == .row and operand.operation == .normal and
            inputs[0].stride == 1 and outputs[0].stride == 1 and
            outputs[0].length >= 32 and canInterleaveSparseRows())
        {
            return complexNormalVector(O, I, false, operand, inputs[0].values[0..inputs[0].length], outputs[0].values[0..outputs[0].length], {}, scale, result_scale);
        }
    }
    const gather = (p.major_axis == .row) == (operand.operation == .normal);
    if (gather) {
        for (0..p.majorCount()) |major| {
            const range = majorRange(O, I, p, major);
            var sums: [lanes]T = @splat(scalar.zero(T));
            for (range.begin..range.end) |entry| {
                const minor = decoded(I, p.ordinals[entry], p.index_base);
                const value = scalar.maybeConjugate(T, operand.values[entry], operand.operation == .adjoint);
                inline for (0..lanes) |lane| sums[lane] = scalar.add(T, sums[lane], scalar.multiply(T, value, inputs[lane].at(minor)));
            }
            inline for (0..lanes) |lane| storeProduct(T, outputs[lane].at(major), scalar.multiply(T, scale, sums[lane]), result_scale);
        }
    } else {
        inline for (0..lanes) |lane| scaleColumn(T, outputs[lane], result_scale);
        for (0..p.majorCount()) |major| {
            const range = majorRange(O, I, p, major);
            // Preserve the existing two-column scatter's nonempty-major input
            // loads; the one-lane path retains its per-reference input read.
            var inputs_at_major: [lanes]T = undefined;
            if (comptime lanes == 2) {
                if (range.begin == range.end) continue;
                inline for (0..lanes) |lane| inputs_at_major[lane] = inputs[lane].at(major);
            }
            for (range.begin..range.end) |entry| {
                const minor = decoded(I, p.ordinals[entry], p.index_base);
                const value = scalar.maybeConjugate(T, operand.values[entry], operand.operation == .adjoint);
                inline for (0..lanes) |lane| {
                    const input_value = if (lanes == 2) inputs_at_major[lane] else inputs[lane].at(major);
                    outputs[lane].at(minor).* = scalar.add(T, outputs[lane].at(minor).*, scalar.multiply(T, scale, scalar.multiply(T, value, input_value)));
                }
            }
        }
    }
}
