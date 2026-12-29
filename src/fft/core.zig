// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Borrowed-workspace finite FFT leaves. No allocator, executor or handle owner.
//! Forward uses the negative exponential; both directions are unnormalized.
const std = @import("std");
const CompensatedFFT = @import("compensated.zig");
const complex = @import("../numerics/complex.zig");
const storage = @import("../numerics/storage.zig");
pub const Direction = enum { forward, backward };
/// Neutral signed element-stride layout. Origins are supplied with bounded
/// physical views at execution, rather than encoded as external raw pointers.
pub const StridedComplexPlan = struct {
    shape: []const usize,
    input_strides: []const isize,
    output_strides: []const isize,
    batch_shape: []const usize,
    input_batch_strides: []const isize,
    output_batch_strides: []const isize,
    direction: Direction,
    pub const Bounds = struct {
        lower: isize = 0,
        upper: isize = 0,
        empty: bool = false,
        pub fn origin(self: Bounds) Error!usize {
            if (self.lower >= 0) return 0;
            return @intCast(std.math.negate(self.lower) catch return error.SizeOverflow);
        }
        pub fn length(self: Bounds) Error!usize {
            if (self.empty) return 0;
            const span = std.math.add(usize, try self.origin(), @as(usize, @intCast(self.upper))) catch return error.SizeOverflow;
            return std.math.add(usize, span, 1) catch error.SizeOverflow;
        }
    };
    pub fn init(self: StridedComplexPlan) Error!StridedComplexPlan {
        if (self.shape.len != self.input_strides.len or self.shape.len != self.output_strides.len or self.batch_shape.len != self.input_batch_strides.len or self.batch_shape.len != self.output_batch_strides.len) return error.InvalidLength;
        _ = try TensorPlan.init(self.shape);
        _ = try self.totalCount();
        _ = try self.inputBounds();
        _ = try self.outputBounds();
        if (!try self.outputInjective()) return error.AliasingNotAllowed;
        return self;
    }
    pub fn count(self: StridedComplexPlan) Error!usize {
        return (try TensorPlan.init(self.shape)).count();
    }
    pub fn batchCount(self: StridedComplexPlan) Error!usize {
        var n: usize = 1;
        for (self.batch_shape) |d| n = std.math.mul(usize, n, d) catch return error.SizeOverflow;
        return n;
    }
    pub fn totalCount(self: StridedComplexPlan) Error!usize {
        return std.math.mul(usize, try self.count(), try self.batchCount()) catch error.SizeOverflow;
    }
    fn addBounds(b: *Bounds, shape: []const usize, strides: []const isize) Error!void {
        if (shape.len != strides.len) return error.InvalidLength;
        for (shape, strides) |n, stride| {
            if (n == 0) {
                b.empty = true;
                continue;
            }
            const size = std.math.cast(isize, n - 1) orelse return error.SizeOverflow;
            const delta = std.math.mul(isize, size, stride) catch return error.SizeOverflow;
            if (delta < 0) b.lower = std.math.add(isize, b.lower, delta) catch return error.SizeOverflow else b.upper = std.math.add(isize, b.upper, delta) catch return error.SizeOverflow;
        }
    }
    fn bounds(self: StridedComplexPlan, output: bool) Error!Bounds {
        var b: Bounds = .{};
        if (try self.batchCount() == 0) return .{ .empty = true };
        try addBounds(&b, self.shape, if (output) self.output_strides else self.input_strides);
        try addBounds(&b, self.batch_shape, if (output) self.output_batch_strides else self.input_batch_strides);
        _ = try b.length();
        return b;
    }
    pub fn inputBounds(self: StridedComplexPlan) Error!Bounds {
        return self.bounds(false);
    }
    pub fn outputBounds(self: StridedComplexPlan) Error!Bounds {
        return self.bounds(true);
    }
    fn coordinates(index: usize, shape: []const usize, strides: []const isize) Error!isize {
        if (shape.len != strides.len) return error.InvalidLength;
        var rest = index;
        var sum_offset: isize = 0;
        var axis = shape.len;
        while (axis > 0) {
            axis -= 1;
            if (shape[axis] == 0) return error.InvalidLength;
            const coord = std.math.cast(isize, rest % shape[axis]) orelse return error.SizeOverflow;
            rest /= shape[axis];
            sum_offset = std.math.add(isize, sum_offset, std.math.mul(isize, coord, strides[axis]) catch return error.SizeOverflow) catch return error.SizeOverflow;
        }
        return sum_offset;
    }
    pub fn offset(self: StridedComplexPlan, logical: usize, output: bool) Error!isize {
        const n = try self.count();
        if (logical >= try self.totalCount()) return error.BufferTooSmall;
        const a = try coordinates(logical % n, self.shape, if (output) self.output_strides else self.input_strides);
        const b = try coordinates(logical / n, self.batch_shape, if (output) self.output_batch_strides else self.input_batch_strides);
        return std.math.add(isize, a, b) catch error.SizeOverflow;
    }
    /// Prove nonoverlap for ordinary layouts by ordering nontrivial axes by
    /// absolute stride. If a later stride exceeds the full span of its
    /// preceding axes, no change in the latter can cancel its displacement.
    /// Keep exact validation for uncommon legal layouts without this proof.
    pub fn outputInjective(self: StridedComplexPlan) Error!bool {
        const total = try self.totalCount();
        if (total <= 1) return true;
        _ = self.outputBounds() catch return self.outputInjectiveExact(total);

        var previous: usize = 0;
        var span: usize = 0;
        while (true) {
            var next: usize = 0;
            var extent: usize = 0;
            var repeated = false;
            inline for (.{ self.shape, self.batch_shape }, .{ self.output_strides, self.output_batch_strides }) |shape, strides| {
                for (shape, strides) |length, signed_stride| {
                    if (length <= 1) continue;
                    const stride = @abs(signed_stride);
                    if (stride == 0) return false;
                    if (stride <= previous) continue;
                    if (next == 0 or stride < next) {
                        next = stride;
                        extent = length;
                        repeated = false;
                    } else if (stride == next) repeated = true;
                }
            }
            if (next == 0) return true;
            // Two active axes with identical stride magnitudes share a cell,
            // even if their directions have different signs.
            if (repeated) return false;
            if (next <= span) break;
            const axis_span = std.math.mul(usize, next, extent - 1) catch return error.SizeOverflow;
            span = std.math.add(usize, span, axis_span) catch return error.SizeOverflow;
            previous = next;
        }
        return self.outputInjectiveExact(total);
    }
    fn outputInjectiveExact(self: StridedComplexPlan, total: usize) Error!bool {
        for (0..total) |i| for (0..i) |j| {
            if (try self.offset(i, true) == try self.offset(j, true)) return false;
        };
        return true;
    }
    pub fn workspaceLength(self: StridedComplexPlan, comptime C: type) Error!usize {
        const total = try self.totalCount();
        if (total == 0) return 0;
        const unit = try (try TensorPlan.init(self.shape)).workspaceLength(C);
        const used = std.math.add(usize, total, unit) catch return error.SizeOverflow;
        _ = try storage.byteLength(used, @sizeOf(WorkspaceScalar(C)));
        return used;
    }
    fn position(origin: usize, offset_value: isize) Error!usize {
        if (offset_value < 0) return std.math.sub(usize, origin, @as(usize, @intCast(std.math.negate(offset_value) catch return error.SizeOverflow))) catch error.BufferTooSmall;
        return std.math.add(usize, origin, @as(usize, @intCast(offset_value))) catch error.SizeOverflow;
    }
    fn capacity(b: Bounds, origin: usize, length: usize) Error!void {
        if (b.empty) return;
        _ = try position(origin, b.lower);
        if (try position(origin, b.upper) >= length) return error.BufferTooSmall;
    }
    fn metadataGuard(self: StridedComplexPlan, comptime T: type, input: []const T, comptime C: type, output: []C, work: []WorkspaceScalar(C)) Error!void {
        inline for (.{ self.shape, self.batch_shape, self.input_strides, self.output_strides, self.input_batch_strides, self.output_batch_strides }) |meta| {
            const M = @typeInfo(@TypeOf(meta)).pointer.child;
            try noOverlap(M, meta, T, input);
            try noOverlap(M, meta, C, output);
            try noOverlap(M, meta, WorkspaceScalar(C), work);
        }
    }
    pub fn execute(self: StridedComplexPlan, comptime C: type, input: []const C, input_origin: usize, output: []C, output_origin: usize, work: []WorkspaceScalar(C)) Error!void {
        return self.executePolicy(C, input, input_origin, output, output_origin, work, .checked);
    }
    pub fn executePolicy(self: StridedComplexPlan, comptime C: type, input: []const C, input_origin: usize, output: []C, output_origin: usize, work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        _ = try self.init();
        const total = try self.totalCount();
        const used = try self.workspaceLength(C);
        try capacity(try self.inputBounds(), input_origin, input.len);
        try capacity(try self.outputBounds(), output_origin, output.len);
        if (work.len < used) return error.BufferTooSmall;
        try self.metadataGuard(C, input, C, output, work[0..used]);
        try noOverlap(C, input, WorkspaceScalar(C), work[0..used]);
        try noOverlap(C, output, WorkspaceScalar(C), work[0..used]);
        if (total == 0) return;
        const data = work[0..total];
        for (data, 0..) |*d, i| {
            const x = input[try position(input_origin, try self.offset(i, false))];
            if (comptime policy == .checked) if (!complex.finite(C, x)) return error.NonFiniteInput;
            d.* = complex.widen(C, x);
        }
        const p = try TensorPlan.init(self.shape);
        const n = try self.count();
        const unit = work[total..used];
        for (0..try self.batchCount()) |batch| {
            @memcpy(unit[0..n], data[batch * n ..][0..n]);
            try p.run(C, unit, self.direction);
            @memcpy(data[batch * n ..][0..n], unit[0..n]);
        }
        if (comptime policy == .checked) for (data) |x| if (complex.narrow(C, x) == null) return error.NonFiniteResult;
        for (data, 0..) |x, i| output[try position(output_origin, try self.offset(i, true))] = narrowResult(C, x, policy);
    }
};
/// Independent scalar planes over the existing signed complex layout. Origins
/// belong to bounded views, so overlapping interleaved planes remain representable.
pub fn ConstPlane(comptime C: type) type {
    return struct { values: []const complex.scalar.Real(C), origin: usize = 0 };
}
pub fn Plane(comptime C: type) type {
    return struct { values: []complex.scalar.Real(C), origin: usize = 0 };
}
pub const SplitComplexPlan = struct {
    layout: StridedComplexPlan,
    pub fn init(layout: StridedComplexPlan) Error!SplitComplexPlan {
        return .{ .layout = try layout.init() };
    }
    pub fn workspaceLength(self: SplitComplexPlan, comptime C: type) Error!usize {
        return self.layout.workspaceLength(C);
    }
    fn address(comptime R: type, values: []R, origin: usize, offset: isize) Error!usize {
        const index = try StridedComplexPlan.position(origin, offset);
        const shift = try storage.byteLength(index, @sizeOf(R));
        return std.math.add(usize, @intFromPtr(values.ptr), shift) catch error.SizeOverflow;
    }
    pub fn outputGuard(self: SplitComplexPlan, comptime C: type, re: Plane(C), im: Plane(C)) Error!void {
        const R = complex.scalar.Real(C);
        const a = try byteRange(R, re.values);
        const b = try byteRange(R, im.values);
        if (!storage.overlaps(a, b)) return;
        // Byte spans may overlap for valid interleaved planes. Only touched
        // scalar cells are forbidden from colliding across the two outputs.
        const total = try self.layout.totalCount();
        for (0..total) |i| {
            const x = try address(R, re.values, re.origin, try self.layout.offset(i, true));
            for (0..total) |j| {
                const y = try address(R, im.values, im.origin, try self.layout.offset(j, true));
                if (x == y) return error.AliasingNotAllowed;
            }
        }
    }
    pub fn executePolicy(self: SplitComplexPlan, comptime C: type, ri: ConstPlane(C), ii: ConstPlane(C), ro: Plane(C), io: Plane(C), work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        const p = try self.layout.init();
        const R = complex.scalar.Real(C);
        const total = try p.totalCount();
        const used = try p.workspaceLength(C);
        try StridedComplexPlan.capacity(try p.inputBounds(), ri.origin, ri.values.len);
        try StridedComplexPlan.capacity(try p.inputBounds(), ii.origin, ii.values.len);
        try StridedComplexPlan.capacity(try p.outputBounds(), ro.origin, ro.values.len);
        try StridedComplexPlan.capacity(try p.outputBounds(), io.origin, io.values.len);
        if (work.len < used) return error.BufferTooSmall;
        try self.outputGuard(C, ro, io);
        inline for (.{ ri.values, ii.values, ro.values, io.values }) |values| {
            try noOverlap(R, values, WorkspaceScalar(C), work[0..used]);
            inline for (.{ p.shape, p.input_strides, p.output_strides, p.batch_shape, p.input_batch_strides, p.output_batch_strides }) |meta| {
                const M = @typeInfo(@TypeOf(meta)).pointer.child;
                try noOverlap(M, meta, R, values);
                try noOverlap(M, meta, WorkspaceScalar(C), work[0..used]);
            }
        }
        if (total == 0) return;
        const data = work[0..total];
        for (data, 0..) |*d, index| {
            const offset = try p.offset(index, false);
            const x: C = .{ .re = ri.values[try StridedComplexPlan.position(ri.origin, offset)], .im = ii.values[try StridedComplexPlan.position(ii.origin, offset)] };
            if (comptime policy == .checked) if (!complex.finite(C, x)) return error.NonFiniteInput;
            d.* = complex.widen(C, x);
        }
        const tensor = try TensorPlan.init(p.shape);
        const n = try p.count();
        const unit = work[total..used];
        for (0..try p.batchCount()) |batch| {
            @memcpy(unit[0..n], data[batch * n ..][0..n]);
            try tensor.run(C, unit, p.direction);
            @memcpy(data[batch * n ..][0..n], unit[0..n]);
        }
        if (comptime policy == .checked) for (data) |x| if (complex.narrow(C, x) == null) return error.NonFiniteResult;
        for (data, 0..) |x, index| {
            const result = narrowResult(C, x, policy);
            const offset = try p.offset(index, true);
            ro.values[try StridedComplexPlan.position(ro.origin, offset)] = result.re;
            io.values[try StridedComplexPlan.position(io.origin, offset)] = result.im;
        }
    }
};

/// Batched signed real/half-spectrum transforms and separable real transforms.
/// All layouts are neutral element strides; half_shape is immutable caller
/// metadata, independently checked against shape. No storage owner is created.
pub const StridedRealPlan = struct {
    pub const Mode = enum { forward, backward, transform };
    mode: Mode,
    shape: []const usize,
    half_shape: []const usize = &.{},
    kinds: []const RealTransform = &.{},
    input_strides: []const isize,
    output_strides: []const isize,
    batch_shape: []const usize,
    input_batch_strides: []const isize,
    output_batch_strides: []const isize,

    pub fn geometry(self: StridedRealPlan, output: bool) StridedComplexPlan {
        const half = (self.mode == .forward and output) or (self.mode == .backward and !output);
        const strides = if (output) self.output_strides else self.input_strides;
        const batches = if (output) self.output_batch_strides else self.input_batch_strides;
        return .{ .shape = if (half) self.half_shape else self.shape, .input_strides = strides, .output_strides = strides, .batch_shape = self.batch_shape, .input_batch_strides = batches, .output_batch_strides = batches, .direction = .forward };
    }
    pub fn init(self: StridedRealPlan) Error!StridedRealPlan {
        if (self.shape.len != self.input_strides.len or self.shape.len != self.output_strides.len or self.batch_shape.len != self.input_batch_strides.len or self.batch_shape.len != self.output_batch_strides.len) return error.InvalidLength;
        const tensor = try TensorPlan.init(self.shape);
        if (self.mode == .transform) {
            if (self.half_shape.len != 0) return error.InvalidLength;
            _ = try TensorRealTransformPlan.init(self.shape, self.kinds);
        } else {
            if (self.kinds.len != 0 or self.half_shape.len != self.shape.len) return error.InvalidLength;
            for (self.shape, self.half_shape, 0..) |full, half, axis| {
                const expected = if (axis + 1 == self.shape.len) full / 2 + 1 else full;
                if (half != expected) return error.InvalidLength;
            }
            if (try self.geometry(self.mode == .forward).count() != try tensor.spectrumLength()) return error.InvalidLength;
        }
        const input = self.geometry(false);
        _ = try input.totalCount();
        _ = try input.inputBounds();
        _ = try self.geometry(true).init();
        return self;
    }
    fn inputType(comptime C: type, comptime mode: Mode) type {
        return if (mode == .backward) C else complex.scalar.Real(C);
    }
    fn outputType(comptime C: type, comptime mode: Mode) type {
        return if (mode == .forward) C else complex.scalar.Real(C);
    }
    fn reserved(self: StridedRealPlan, comptime C: type) Error!usize {
        const R = complex.scalar.Real(C);
        const input_size: usize = if (self.mode == .backward) @sizeOf(C) else @sizeOf(R);
        const output_size: usize = if (self.mode == .forward) @sizeOf(C) else @sizeOf(R);
        const i = try storage.byteLength(try self.geometry(false).totalCount(), input_size);
        const o = try storage.byteLength(try self.geometry(true).totalCount(), output_size);
        const total = std.math.add(usize, i, o) catch return error.SizeOverflow;
        return (std.math.add(usize, total, @sizeOf(WorkspaceScalar(C)) - 1) catch return error.SizeOverflow) / @sizeOf(WorkspaceScalar(C));
    }
    pub fn workspaceLength(self: StridedRealPlan, comptime C: type) Error!usize {
        _ = try self.init();
        if (try self.geometry(false).batchCount() == 0) return 0;
        const unit = if (self.mode == .transform)
            try (try TensorRealTransformPlan.init(self.shape, self.kinds)).workspaceLength(C)
        else
            try (try TensorPlan.init(self.shape)).workspaceLength(C);
        const n = std.math.add(usize, try self.reserved(C), unit) catch return error.SizeOverflow;
        _ = try storage.byteLength(n, @sizeOf(WorkspaceScalar(C)));
        return n;
    }
    pub fn executePolicy(self: StridedRealPlan, comptime C: type, comptime mode: Mode, input: []const inputType(C, mode), input_origin: usize, output: []outputType(C, mode), output_origin: usize, work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        if (self.mode != mode) return error.InvalidLength;
        _ = try self.init();
        const I = inputType(C, mode);
        const O = outputType(C, mode);
        const ig = self.geometry(false);
        const og = self.geometry(true);
        const ni = try ig.totalCount();
        const no = try og.totalCount();
        const used = try self.workspaceLength(C);
        try StridedComplexPlan.capacity(try ig.inputBounds(), input_origin, input.len);
        try StridedComplexPlan.capacity(try og.outputBounds(), output_origin, output.len);
        if (work.len < used) return error.BufferTooSmall;
        inline for (.{ self.shape, self.half_shape, self.kinds, self.input_strides, self.output_strides, self.batch_shape, self.input_batch_strides, self.output_batch_strides }) |meta| {
            const M = @typeInfo(@TypeOf(meta)).pointer.child;
            try noOverlap(M, meta, I, input);
            try noOverlap(M, meta, O, output);
            try noOverlap(M, meta, WorkspaceScalar(C), work[0..used]);
        }
        try noOverlap(I, input, WorkspaceScalar(C), work[0..used]);
        try noOverlap(O, output, WorkspaceScalar(C), work[0..used]);
        if (ni == 0) return;
        const prefix = try self.reserved(C);
        if (comptime C == NativeComplex and mode == .transform and policy == .ieee) {
            if (tryNativeHartley(self, input, input_origin, output, output_origin, work[0..used], prefix)) return;
        }
        const raw = std.mem.sliceAsBytes(work[0..prefix]);
        const ib = try storage.byteLength(ni, @sizeOf(I));
        const ob = try storage.byteLength(no, @sizeOf(O));
        const gathered = std.mem.bytesAsSlice(I, @as([]align(@alignOf(I)) u8, @alignCast(raw[0..ib])));
        const staged = std.mem.bytesAsSlice(O, @as([]align(@alignOf(O)) u8, @alignCast(raw[ib..][0..ob])));
        for (gathered, 0..) |*d, index| {
            const x = input[try StridedComplexPlan.position(input_origin, try ig.offset(index, false))];
            if (comptime policy == .checked) {
                if (comptime mode == .backward) {
                    if (!complex.finite(C, x)) return error.NonFiniteInput;
                } else if (!std.math.isFinite(x)) return error.NonFiniteInput;
            }
            d.* = x;
        }
        const ci = try ig.count();
        const co = try og.count();
        for (0..try ig.batchCount()) |batch| {
            const in = gathered[batch * ci ..][0..ci];
            const out = staged[batch * co ..][0..co];
            if (comptime mode == .forward) {
                try (try TensorPlan.init(self.shape)).forwardRealPolicy(C, in, out, work[prefix..used], policy);
            } else if (comptime mode == .backward) {
                try (try TensorPlan.init(self.shape)).backwardRealPolicy(C, in, out, work[prefix..used], policy);
            } else {
                try (try TensorRealTransformPlan.init(self.shape, self.kinds)).executePolicy(C, in, out, work[prefix..used], policy);
            }
        }
        for (staged, 0..) |x, index| output[try StridedComplexPlan.position(output_origin, try og.offset(index, true))] = x;
    }
};

/// Real/half-spectrum transforms over scalar planes; numerical policies and
/// geometry are shared with the existing strided real plan.
pub const SplitRealPlan = struct {
    layout: StridedRealPlan,
    pub fn init(layout: StridedRealPlan) Error!SplitRealPlan {
        if (layout.mode == .transform) return error.InvalidLength;
        return .{ .layout = try layout.init() };
    }
    pub fn workspaceLength(self: SplitRealPlan, comptime C: type) Error!usize {
        return self.layout.workspaceLength(C);
    }
    fn guard(self: SplitRealPlan, comptime C: type, values: []const complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!void {
        const p = self.layout;
        const R = complex.scalar.Real(C);
        try noOverlap(R, values, WorkspaceScalar(C), work);
        inline for (.{ p.shape, p.half_shape, p.input_strides, p.output_strides, p.batch_shape, p.input_batch_strides, p.output_batch_strides }) |meta| {
            const M = @typeInfo(@TypeOf(meta)).pointer.child;
            try noOverlap(M, meta, R, values);
            try noOverlap(M, meta, WorkspaceScalar(C), work);
        }
    }
    /// Forward uses ri/ro/io; backward uses ri/ii/ro. Unused planes are ignored.
    pub fn executePolicy(self: SplitRealPlan, comptime C: type, comptime mode: StridedRealPlan.Mode, ri: ConstPlane(C), ii: ConstPlane(C), ro: Plane(C), io: Plane(C), work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        if (mode == .transform or self.layout.mode != mode) return error.InvalidLength;
        _ = try SplitRealPlan.init(self.layout);
        const p = self.layout;
        const R = complex.scalar.Real(C);
        const ig = p.geometry(false);
        const og = p.geometry(true);
        const ni = try ig.totalCount();
        const no = try og.totalCount();
        const used = try p.workspaceLength(C);
        try StridedComplexPlan.capacity(try ig.inputBounds(), ri.origin, ri.values.len);
        try StridedComplexPlan.capacity(try og.outputBounds(), ro.origin, ro.values.len);
        if (comptime mode == .backward) try StridedComplexPlan.capacity(try ig.inputBounds(), ii.origin, ii.values.len) else try StridedComplexPlan.capacity(try og.outputBounds(), io.origin, io.values.len);
        if (work.len < used) return error.BufferTooSmall;
        if (comptime mode == .forward) try (SplitComplexPlan{ .layout = og }).outputGuard(C, ro, io);
        try self.guard(C, ri.values, work[0..used]);
        try self.guard(C, ro.values, work[0..used]);
        if (comptime mode == .backward) try self.guard(C, ii.values, work[0..used]) else try self.guard(C, io.values, work[0..used]);
        if (ni == 0) return;
        const I = if (mode == .backward) C else R;
        const O = if (mode == .forward) C else R;
        const prefix = try p.reserved(C);
        const raw = std.mem.sliceAsBytes(work[0..prefix]);
        const ib = try storage.byteLength(ni, @sizeOf(I));
        const ob = try storage.byteLength(no, @sizeOf(O));
        const gathered = std.mem.bytesAsSlice(I, @as([]align(@alignOf(I)) u8, @alignCast(raw[0..ib])));
        const staged = std.mem.bytesAsSlice(O, @as([]align(@alignOf(O)) u8, @alignCast(raw[ib..][0..ob])));
        for (gathered, 0..) |*d, index| {
            const off = try ig.offset(index, false);
            const re = ri.values[try StridedComplexPlan.position(ri.origin, off)];
            if (comptime mode == .backward) {
                const im = ii.values[try StridedComplexPlan.position(ii.origin, off)];
                const x: C = .{ .re = re, .im = im };
                if (comptime policy == .checked) if (!complex.finite(C, x)) return error.NonFiniteInput;
                d.* = x;
            } else {
                if (comptime policy == .checked) if (!std.math.isFinite(re)) return error.NonFiniteInput;
                d.* = re;
            }
        }
        const ci = try ig.count();
        const co = try og.count();
        const tensor = try TensorPlan.init(p.shape);
        for (0..try ig.batchCount()) |batch| {
            if (comptime mode == .forward) try tensor.forwardRealPolicy(C, gathered[batch * ci ..][0..ci], staged[batch * co ..][0..co], work[prefix..used], policy) else try tensor.backwardRealPolicy(C, gathered[batch * ci ..][0..ci], staged[batch * co ..][0..co], work[prefix..used], policy);
        }
        for (staged, 0..) |x, index| {
            const off = try og.offset(index, true);
            if (comptime mode == .forward) {
                ro.values[try StridedComplexPlan.position(ro.origin, off)] = x.re;
                io.values[try StridedComplexPlan.position(io.origin, off)] = x.im;
            } else ro.values[try StridedComplexPlan.position(ro.origin, off)] = x;
        }
    }
};

/// Separable real transforms with a neutral kind per axis. Descriptor metadata
/// remains borrowed and immutable; all mutable execution storage is supplied.
pub const TensorRealTransformPlan = struct {
    shape: []const usize,
    kinds: []const RealTransform,
    pub fn init(shape: []const usize, kinds: []const RealTransform) Error!TensorRealTransformPlan {
        if (shape.len != kinds.len) return error.InvalidLength;
        const p = TensorRealTransformPlan{ .shape = shape, .kinds = kinds };
        _ = try p.count();
        _ = try p.logicalLength();
        return p;
    }
    pub fn count(self: TensorRealTransformPlan) Error!usize {
        return (try TensorPlan.init(self.shape)).count();
    }
    pub fn logicalLength(self: TensorRealTransformPlan) Error!usize {
        if (self.shape.len != self.kinds.len) return error.InvalidLength;
        var total: usize = 1;
        for (self.shape, self.kinds) |n, kind| {
            const p = try RealTransformPlan.init(n, kind);
            total = std.math.mul(usize, total, try p.logicalLength()) catch return error.SizeOverflow;
        }
        return total;
    }
    fn longest(self: TensorRealTransformPlan) usize {
        var n: usize = 1;
        for (self.shape) |d| n = @max(n, d);
        return n;
    }
    fn reserved(self: TensorRealTransformPlan) Error!usize {
        const lines = std.math.mul(usize, self.longest(), 2) catch return error.SizeOverflow;
        return std.math.add(usize, try self.count(), lines) catch error.SizeOverflow;
    }
    pub fn workspaceLength(self: TensorRealTransformPlan, comptime C: type) Error!usize {
        _ = try self.logicalLength();
        var unit: usize = 0;
        for (self.shape, self.kinds) |n, kind| unit = @max(unit, try (try RealTransformPlan.init(n, kind)).workspaceLength(C));
        const n = std.math.add(usize, try self.reserved(), unit) catch return error.SizeOverflow;
        _ = try storage.byteLength(n, @sizeOf(WorkspaceScalar(C)));
        return n;
    }
    pub fn execute(self: TensorRealTransformPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!void {
        return self.executePolicy(C, input, output, work, .checked);
    }
    pub fn executePolicy(self: TensorRealTransformPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []complex.scalar.Real(C), work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = try self.count();
        const used = try self.workspaceLength(C);
        if (input.len < n or output.len < n or work.len < used) return error.BufferTooSmall;
        const ir = try byteRange(R, input[0..n]);
        const orng = try byteRange(R, output[0..n]);
        if (storage.overlaps(ir, orng) and (ir.start != orng.start or ir.end != orng.end)) return error.AliasingNotAllowed;
        try noOverlap(R, input[0..n], WorkspaceScalar(C), work[0..used]);
        try noOverlap(R, output[0..n], WorkspaceScalar(C), work[0..used]);
        try noOverlap(usize, self.shape, R, input[0..n]);
        try noOverlap(usize, self.shape, R, output[0..n]);
        try noOverlap(usize, self.shape, WorkspaceScalar(C), work[0..used]);
        try noOverlap(RealTransform, self.kinds, R, input[0..n]);
        try noOverlap(RealTransform, self.kinds, R, output[0..n]);
        try noOverlap(RealTransform, self.kinds, WorkspaceScalar(C), work[0..used]);
        if (comptime policy == .checked) for (input[0..n]) |x| if (!std.math.isFinite(x)) return error.NonFiniteInput;
        const prefix = try self.reserved();
        const raw = std.mem.sliceAsBytes(work[0..prefix]);
        const reals = std.mem.bytesAsSlice(R, @as([]align(@alignOf(R)) u8, @alignCast(raw)));
        const data = reals[0..n];
        const length = self.longest();
        const row_in = reals[n..][0..length];
        const row_out = reals[n + length ..][0..length];
        @memcpy(data, input[0..n]);
        var axis = self.shape.len;
        var stride: usize = 1;
        while (axis > 0) {
            axis -= 1;
            const d = self.shape[axis];
            const block = d * stride;
            const unit = try RealTransformPlan.init(d, self.kinds[axis]);
            for (0..n / block) |outer| for (0..stride) |inner| {
                const offset = outer * block + inner;
                for (0..d) |j| row_in[j] = data[offset + j * stride];
                try unit.executePolicy(C, row_in[0..d], row_out[0..d], work[prefix..used], policy);
                for (0..d) |j| data[offset + j * stride] = row_out[j];
            };
            stride = block;
        }
        @memcpy(output[0..n], data);
    }
};
/// Borrowed neutral dimensions, including a zero-rank scalar identity. The
/// caller retains immutable dimensions for the lifetime of this descriptor.
pub const TensorPlan = struct {
    shape: []const usize,
    pub fn init(shape: []const usize) Error!TensorPlan {
        const p = TensorPlan{ .shape = shape };
        _ = try p.count();
        for (shape) |n| _ = try scratchLength(n);
        return p;
    }
    pub fn count(self: TensorPlan) Error!usize {
        var n: usize = 1;
        for (self.shape) |d| {
            if (d == 0) return error.InvalidLength;
            n = std.math.mul(usize, n, d) catch return error.SizeOverflow;
        }
        return n;
    }
    pub fn rowWidth(self: TensorPlan) usize {
        return if (self.shape.len == 0) 1 else self.shape[self.shape.len - 1];
    }
    pub fn spectrumLength(self: TensorPlan) Error!usize {
        return std.math.mul(usize, (try self.count()) / self.rowWidth(), self.rowWidth() / 2 + 1) catch error.SizeOverflow;
    }
    pub fn workspaceLength(self: TensorPlan, comptime C: type) Error!usize {
        comptime complex.expectComplex(C);
        var line: usize = 1;
        var scratch: usize = 0;
        for (self.shape) |d| {
            line = @max(line, d);
            scratch = @max(scratch, try scratchLength(d));
        }
        const extra = std.math.add(usize, line, scratch) catch return error.SizeOverflow;
        const n = std.math.add(usize, try self.count(), extra) catch return error.SizeOverflow;
        _ = try storage.byteLength(n, @sizeOf(WorkspaceScalar(C)));
        return n;
    }
    fn run(self: TensorPlan, comptime C: type, work: []WorkspaceScalar(C), direction: Direction) Error!void {
        const n = try self.count();
        var longest: usize = 1;
        for (self.shape) |d| longest = @max(longest, d);
        const data = work[0..n];
        const line = work[n..][0..longest];
        var line_fft: LineTransform(C) = .{ .direction = direction, .scratch = work[n + longest ..] };
        var axis = self.shape.len;
        var stride: usize = 1;
        while (axis > 0) {
            axis -= 1;
            const d = self.shape[axis];
            const block = d * stride; // count() checked the complete product.
            try line_fft.selectLength(d);
            for (0..n / block) |outer| for (0..stride) |inner| {
                const offset = outer * block + inner;
                for (0..d) |i| line[i] = data[offset + i * stride];
                line_fft.execute(line[0..d]);
                for (0..d) |i| data[offset + i * stride] = line[i];
            };
            stride = block;
        }
    }
    fn shapeGuard(self: TensorPlan, comptime I: type, input: []const I, comptime O: type, output: []O, comptime C: type, work: []WorkspaceScalar(C)) Error!void {
        try noOverlap(usize, self.shape, I, input);
        try noOverlap(usize, self.shape, O, output);
        try noOverlap(usize, self.shape, WorkspaceScalar(C), work);
    }
    pub fn executePolicy(self: TensorPlan, comptime C: type, input: []const C, output: []C, work: []WorkspaceScalar(C), direction: Direction, comptime policy: ValuePolicy) Error!void {
        const n = try self.count();
        const used = try self.workspaceLength(C);
        if (input.len < n or output.len < n or work.len < used) return error.BufferTooSmall;
        try self.shapeGuard(C, input, C, output, C, work);
        const ir = try byteRange(C, input);
        const orng = try byteRange(C, output);
        if (storage.overlaps(ir, orng) and (ir.start != orng.start or ir.end != orng.end)) return error.AliasingNotAllowed;
        try noOverlap(C, input, WorkspaceScalar(C), work);
        try noOverlap(C, output, WorkspaceScalar(C), work);
        if (comptime policy == .checked) for (input[0..n]) |x| if (!complex.finite(C, x)) return error.NonFiniteInput;
        for (work[0..n], input[0..n]) |*d, x| d.* = complex.widen(C, x);
        try self.run(C, work[0..used], direction);
        if (comptime policy == .checked) for (work[0..n]) |x| if (complex.narrow(C, x) == null) return error.NonFiniteResult;
        for (output[0..n], work[0..n]) |*d, x| d.* = narrowResult(C, x, policy);
    }
    pub fn execute(self: TensorPlan, comptime C: type, input: []const C, output: []C, work: []WorkspaceScalar(C), direction: Direction) Error!void {
        return self.executePolicy(C, input, output, work, direction, .checked);
    }
    pub fn forwardRealPolicy(self: TensorPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []C, work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = try self.count();
        const k = try self.spectrumLength();
        const used = try self.workspaceLength(C);
        if (input.len < n or output.len < k or work.len < used) return error.BufferTooSmall;
        try self.shapeGuard(R, input, C, output, C, work);
        try noOverlap(R, input, C, output);
        try noOverlap(R, input, WorkspaceScalar(C), work);
        try noOverlap(C, output, WorkspaceScalar(C), work);
        if (comptime policy == .checked) for (input[0..n]) |x| if (!std.math.isFinite(x)) return error.NonFiniteInput;
        for (work[0..n], input[0..n]) |*d, x| d.* = .{ .re = x, .im = 0 };
        try self.run(C, work[0..used], .forward);
        const width = self.rowWidth();
        const half = width / 2 + 1;
        if (comptime policy == .checked) for (0..n / width) |row| for (work[row * width ..][0..half]) |x| {
            if (complex.narrow(C, x) == null) return error.NonFiniteResult;
        };
        for (0..n / width) |row| {
            for (output[row * half ..][0..half], work[row * width ..][0..half]) |*d, x| d.* = narrowResult(C, x, policy);
        }
    }
    pub fn forwardReal(self: TensorPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []C, work: []WorkspaceScalar(C)) Error!void {
        return self.forwardRealPolicy(C, input, output, work, .checked);
    }
    pub fn backwardRealPolicy(self: TensorPlan, comptime C: type, input: []const C, output: []complex.scalar.Real(C), work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = try self.count();
        const k = try self.spectrumLength();
        const used = try self.workspaceLength(C);
        if (input.len < k or output.len < n or work.len < used) return error.BufferTooSmall;
        try self.shapeGuard(C, input, R, output, C, work);
        // A 1D real inverse ignores the imaginary DC/Nyquist slots. Reuse
        // the exact existing numerical policy rather than multiplying them.
        if (self.shape.len <= 1) return (RealPlan{ .length = n }).backwardPolicy(C, input, output, work, policy);
        try noOverlap(C, input, R, output);
        try noOverlap(C, input, WorkspaceScalar(C), work);
        try noOverlap(R, output, WorkspaceScalar(C), work);
        if (comptime policy == .checked) for (input[0..k]) |x| if (!complex.finite(C, x)) return error.NonFiniteInput;
        const width = self.rowWidth();
        const half = width / 2 + 1;
        for (work[0..n], 0..) |*d, i| {
            if (i % width < half) {
                d.* = complex.widen(C, input[(i / width) * half + i % width]);
            } else {
                var remaining = i;
                var index: usize = 0;
                var stride: usize = 1;
                var axis = self.shape.len;
                while (axis > 0) {
                    axis -= 1;
                    const dim = self.shape[axis];
                    const coord = remaining % dim;
                    remaining /= dim;
                    index += (if (coord == 0) 0 else dim - coord) * stride;
                    stride *= if (axis == self.shape.len - 1) half else dim;
                }
                const x = complex.widen(C, input[index]);
                d.* = .{ .re = x.re, .im = -x.im };
            }
            if (selfConjugateFrequency(self.shape, i)) d.im = 0;
        }
        try self.run(C, work[0..used], .backward);
        if (comptime policy == .checked) for (work[0..n]) |x| if (!std.math.isFinite(@as(R, @floatCast(x.re)))) return error.NonFiniteResult;
        for (output[0..n], work[0..n]) |*d, x| d.* = @floatCast(x.re);
    }
    pub fn backwardReal(self: TensorPlan, comptime C: type, input: []const C, output: []complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!void {
        return self.backwardRealPolicy(C, input, output, work, .checked);
    }
};
/// Checked callers retain transactional finite-input/result validation. IEEE
/// frontends share the same algorithms while allowing NaN/infinity and final
/// narrowing overflow, because their void execution ABI has no validation INFO.
pub const ValuePolicy = enum { checked, ieee };
fn selfConjugateFrequency(shape: []const usize, index: usize) bool {
    var remaining = index;
    var axis = shape.len;
    while (axis > 0) {
        axis -= 1;
        const dim = shape[axis];
        const coord = remaining % dim;
        remaining /= dim;
        if (coord != 0 and (dim % 2 != 0 or coord != dim / 2)) return false;
    }
    return true;
}
fn narrowResult(comptime C: type, x: WorkspaceScalar(C), comptime policy: ValuePolicy) C {
    if (comptime policy == .checked) return complex.narrow(C, x).?;
    return .{ .re = @floatCast(x.re), .im = @floatCast(x.im) };
}
pub const Error = storage.Error || error{ InvalidLength, BufferTooSmall, AliasingNotAllowed, NonFiniteInput, NonFiniteResult };
pub const WorkspaceScalar = complex.WideComplex;
fn add(comptime C: type, a: WorkspaceScalar(C), b: WorkspaceScalar(C)) WorkspaceScalar(C) {
    return .{ .re = a.re + b.re, .im = a.im + b.im };
}
fn sub(comptime C: type, a: WorkspaceScalar(C), b: WorkspaceScalar(C)) WorkspaceScalar(C) {
    return .{ .re = a.re - b.re, .im = a.im - b.im };
}
fn mul(comptime C: type, a: WorkspaceScalar(C), b: WorkspaceScalar(C)) WorkspaceScalar(C) {
    return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
}
fn phase(comptime C: type, angle: f64) WorkspaceScalar(C) {
    return .{ .re = @cos(angle), .im = @sin(angle) };
}
fn powerOfTwo(n: usize) bool {
    return n != 0 and n & (n - 1) == 0;
}
fn convolutionLength(n: usize) Error!usize {
    if (n == 0) return error.InvalidLength;
    if (powerOfTwo(n)) return 0;
    const twice = std.math.mul(usize, n, 2) catch return error.SizeOverflow;
    var m: usize = 1;
    while (m < twice - 1) m = std.math.mul(usize, m, 2) catch return error.SizeOverflow;
    return m;
}
fn scratchLength(n: usize) Error!usize {
    return std.math.mul(usize, try convolutionLength(n), 2) catch error.SizeOverflow;
}
fn byteRange(comptime T: type, s: []const T) Error!storage.ByteRange {
    return storage.byteRange(@intFromPtr(s.ptr), try storage.byteLength(s.len, @sizeOf(T)));
}
fn noOverlap(comptime A: type, a: []const A, comptime B: type, b: []const B) Error!void {
    if (storage.overlaps(try byteRange(A, a), try byteRange(B, b))) return error.AliasingNotAllowed;
}
fn radix(comptime C: type, data: []WorkspaceScalar(C), direction: Direction) void {
    radixPhase(C, data, direction, .binary64, &.{});
}

// A table holds the first half-period of the parent transform. All
// subtransforms select roots by an exact integer stride.
const RadixRoots = enum { binary64, rational, table };
fn radixPhase(
    comptime C: type,
    data: []WorkspaceScalar(C),
    direction: Direction,
    comptime mode: RadixRoots,
    roots: []const WorkspaceScalar(C),
) void {
    const n = data.len;
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while (j & bit != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) std.mem.swap(WorkspaceScalar(C), &data[i], &data[j]);
    }
    var len: usize = 2;
    while (len <= n) {
        const half = len / 2;
        for (0..half) |k| {
            const sign: f64 = if (direction == .forward) -1 else 1;
            const w = switch (mode) {
                .binary64 => phase(C, sign * 2 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(len))),
                .rational => wideRationalPhase(C, k, len, direction),
                .table => roots[k * (2 * roots.len / len)],
            };
            var base: usize = 0;
            while (base < n) : (base += len) {
                const u = data[base + k];
                const v = mul(C, data[base + k + half], w);
                data[base + k] = add(C, u, v);
                data[base + k + half] = sub(C, u, v);
            }
        }
        if (len == n) break;
        len *= 2;
    }
}
fn chirp(comptime C: type, j: usize, n: usize, direction: Direction) WorkspaceScalar(C) {
    const square = @as(u128, j) * j % (@as(u128, n) * 2);
    const sign: f64 = if (direction == .forward) -1 else 1;
    return phase(C, sign * std.math.pi * @as(f64, @floatFromInt(square)) / @as(f64, @floatFromInt(n)));
}

// Smooth lengths need no Bluestein convolution. Keep the same widened
// arithmetic and reuse a reduced rational root table across every line of
// one axis. The existing non-power-of-two scratch has room for both table
// and output, with no additional workspace.
fn wideFactor(n: usize) usize {
    if (n % 4 == 0) return 4;
    if (n % 2 == 0) return 2;
    if (n % 3 == 0) return 3;
    if (n % 5 == 0) return 5;
    return 0;
}
fn smoothWideLength(n: usize) bool {
    var left = n;
    while (left > 1) {
        const factor = wideFactor(left);
        if (factor == 0) return false;
        left /= factor;
    }
    return true;
}
// Integer argument reduction gives exact axial roots and avoids the
// loss of angular accuracy from a large binary64 phase.
fn wideRationalPhase(comptime C: type, numerator: usize, denominator: usize, direction: Direction) WorkspaceScalar(C) {
    const R = complex.Wide(C);
    const quarter = (4 * numerator + denominator / 2) / denominator;
    const residue = @as(i64, @intCast(4 * numerator)) - @as(i64, @intCast(quarter * denominator));
    const angle = (@as(R, std.math.pi) / 2) * @as(R, @floatFromInt(residue)) / @as(R, @floatFromInt(denominator));
    const co: R = @cos(angle);
    const si: R = @sin(angle);
    var root: WorkspaceScalar(C) = switch (quarter % 4) {
        0 => .{ .re = co, .im = si },
        1 => .{ .re = -si, .im = co },
        2 => .{ .re = -co, .im = -si },
        3 => .{ .re = si, .im = -co },
        else => unreachable,
    };
    if (direction == .forward) root.im = -root.im;
    return root;
}
fn wideRoots(comptime C: type, roots: []WorkspaceScalar(C), direction: Direction) void {
    for (roots, 0..) |*root, k| root.* = wideRationalPhase(C, k, roots.len, direction);
}

inline fn wideScale(comptime C: type, x: WorkspaceScalar(C), value: complex.Wide(C)) WorkspaceScalar(C) {
    return .{ .re = x.re * value, .im = x.im * value };
}
inline fn wideImagScale(comptime C: type, x: WorkspaceScalar(C), value: complex.Wide(C)) WorkspaceScalar(C) {
    return .{ .re = -x.im * value, .im = x.re * value };
}
fn wideMixed(comptime C: type, input: [*]const WorkspaceScalar(C), stride: usize, output: []WorkspaceScalar(C), roots: []const WorkspaceScalar(C), direction: Direction) void {
    const n = output.len;
    if (n == 1) {
        output[0] = input[0];
        return;
    }
    const r = wideFactor(n);
    const m = n / r;
    for (0..r) |q| wideMixed(C, input + q * stride, stride * r, output[q * m ..][0..m], roots, direction);
    const step = roots.len / n;
    for (0..m) |j| {
        var values: [5]WorkspaceScalar(C) = undefined;
        values[0] = output[j];
        for (1..r) |q| values[q] = if (j == 0) output[q * m + j] else mul(C, output[q * m + j], roots[j * q * step]);
        switch (r) {
            2 => {
                output[j] = add(C, values[0], values[1]);
                output[m + j] = sub(C, values[0], values[1]);
            },
            4 => {
                const a = add(C, values[0], values[2]);
                const b = sub(C, values[0], values[2]);
                const c = add(C, values[1], values[3]);
                const d = sub(C, values[1], values[3]);
                const rotated: WorkspaceScalar(C) = if (direction == .forward) .{ .re = d.im, .im = -d.re } else .{ .re = -d.im, .im = d.re };
                output[j] = add(C, a, c);
                output[m + j] = add(C, b, rotated);
                output[2 * m + j] = sub(C, a, c);
                output[3 * m + j] = sub(C, b, rotated);
            },
            3 => {
                const even = add(C, values[1], values[2]);
                const odd = sub(C, values[1], values[2]);
                const root = roots[roots.len / 3];
                const base = add(C, values[0], wideScale(C, even, -0.5));
                const rotated = wideImagScale(C, odd, root.im);
                output[j] = add(C, values[0], even);
                output[m + j] = add(C, base, rotated);
                output[2 * m + j] = sub(C, base, rotated);
            },
            5 => {
                const s1 = add(C, values[1], values[4]);
                const s2 = add(C, values[2], values[3]);
                const d1 = sub(C, values[1], values[4]);
                const d2 = sub(C, values[2], values[3]);
                const w1 = roots[roots.len / 5];
                const w2 = roots[2 * (roots.len / 5)];
                const e1 = add(C, values[0], add(C, wideScale(C, s1, w1.re), wideScale(C, s2, w2.re)));
                const e2 = add(C, values[0], add(C, wideScale(C, s1, w2.re), wideScale(C, s2, w1.re)));
                const o1 = add(C, wideImagScale(C, d1, w1.im), wideImagScale(C, d2, w2.im));
                const o2 = sub(C, wideImagScale(C, d1, w2.im), wideImagScale(C, d2, w1.im));
                output[j] = add(C, values[0], add(C, s1, s2));
                output[m + j] = add(C, e1, o1);
                output[4 * m + j] = sub(C, e1, o1);
                output[2 * m + j] = add(C, e2, o2);
                output[3 * m + j] = sub(C, e2, o2);
            },
            else => unreachable,
        }
    }
}

// For a short unsmooth axis, a cached direct DFT avoids the chirp and
// three padded radix transforms. All weights and products remain widened.
fn wideShortDft(comptime C: type, input: []const WorkspaceScalar(C), output: []WorkspaceScalar(C), roots: []const WorkspaceScalar(C)) void {
    const n = input.len;
    for (output, 0..) |*value, k| {
        var sum: WorkspaceScalar(C) = input[0];
        var index = k;
        for (input[1..]) |x| {
            sum = add(C, sum, if (index == 0) x else mul(C, x, roots[index]));
            index += k;
            if (index >= n) index -= n;
        }
        value.* = sum;
    }
}

/// The second half of Bluestein scratch holds the transformed chirp for
/// every line of the selected length and direction. The first line fills
/// both halves with the same chirp evaluations. Later lines overwrite only
/// the first half. Both the scratch borrow and the reuse are local to one
/// public transform invocation.
fn LineTransform(comptime C: type) type {
    return struct {
        const Self = @This();
        direction: Direction,
        scratch: []WorkspaceScalar(C),
        length: usize = 0,
        convolution: usize = 0,
        kernel_ready: bool = false,
        smooth: bool = false,

        fn selectLength(self: *Self, length: usize) Error!void {
            if (length != 0 and self.length == length) return;
            self.convolution = try convolutionLength(length);
            self.length = length;
            self.smooth = self.convolution != 0 and length <= (1 << 20) and smoothWideLength(length);
            self.kernel_ready = false;
        }

        fn execute(self: *Self, data: []WorkspaceScalar(C)) void {
            self.executeImpl(data, false);
        }

        fn executeRational(self: *Self, data: []WorkspaceScalar(C)) void {
            self.executeImpl(data, true);
        }

        fn rootsRadix(data: []WorkspaceScalar(C), direction: Direction, comptime rational: bool) void {
            if (rational) radixPhase(C, data, direction, .rational, &.{}) else radix(C, data, direction);
        }

        fn chirpPhase(j: usize, n: usize, direction: Direction, comptime rational: bool) WorkspaceScalar(C) {
            if (!rational) return chirp(C, j, n, direction);
            const square = @as(u128, j) * j % (@as(u128, n) * 2);
            return wideRationalPhase(C, @intCast(square), 2 * n, direction);
        }

        fn executeImpl(self: *Self, data: []WorkspaceScalar(C), comptime rational: bool) void {
            const n = data.len;
            std.debug.assert(n == self.length);
            const m = self.convolution;
            const direction = self.direction;
            const short_dft = m != 0 and !self.smooth and n <= 17;
            if (self.smooth or short_dft) {
                var finite = true;
                for (data) |value| finite = finite and std.math.isFinite(value.re) and std.math.isFinite(value.im);
                if (finite) {
                    const roots = self.scratch[0..n];
                    const trial = self.scratch[n..][0..n];
                    if (!self.kernel_ready) {
                        wideRoots(C, roots, direction);
                        self.kernel_ready = true;
                    }
                    if (short_dft)
                        wideShortDft(C, data, trial, roots)
                    else
                        wideMixed(C, data.ptr, 1, trial, roots, direction);
                    @memcpy(data, trial);
                    return;
                }
                // The Bluestein fallback overwrites the shared scratch.
                // Its cached kernel and the smooth roots are distinct.
                self.kernel_ready = false;
            }
            if (m == 0) {
                rootsRadix(data, direction, rational);
                return;
            }
            const a = self.scratch[0..m];
            const b = self.scratch[m..][0..m];
            @memset(a[n..], .{ .re = 0, .im = 0 });
            if (self.kernel_ready) {
                for (data, 0..) |x, j| a[j] = mul(C, x, chirpPhase(j, n, direction, rational));
                rootsRadix(a, .forward, rational);
            } else {
                @memset(b, .{ .re = 0, .im = 0 });
                for (data, 0..) |x, j| {
                    const c = chirpPhase(j, n, direction, rational);
                    a[j] = mul(C, x, c);
                    b[j] = .{ .re = c.re, .im = -c.im };
                    if (j != 0) b[m - j] = b[j];
                }
                rootsRadix(a, .forward, rational);
                rootsRadix(b, .forward, rational);
                self.kernel_ready = true;
            }
            for (a, b) |*x, y| x.* = mul(C, x.*, y);
            rootsRadix(a, .backward, rational);
            const scale: complex.Wide(C) = @floatFromInt(m);
            for (data, 0..) |*x, j| {
                const v = mul(C, a[j], chirpPhase(j, n, direction, rational));
                x.* = .{ .re = v.re / scale, .im = v.im / scale };
            }
            if (self.smooth or short_dft) self.kernel_ready = false;
        }
    };
}

fn transform(comptime C: type, data: []WorkspaceScalar(C), direction: Direction, scratch: []WorkspaceScalar(C)) Error!void {
    var line_fft: LineTransform(C) = .{ .direction = direction, .scratch = scratch };
    try line_fft.selectLength(data.len);
    line_fft.execute(data);
}

// FFTW's complex-double compatibility execute accepts IEEE FP64 results.
// Preserve the checked widened algorithm and use it for exceptionally
// scaled or severely cancelling transforms. This trial uses only the
// caller's existing workspace and commits no output until admission and
// numerical guards have passed.
const NativeComplex = complex.scalar.ComplexF64;
fn nativeProduct(a: NativeComplex, b: NativeComplex) NativeComplex {
    const target = @import("builtin").target;
    // The baseline x86_64 target has no FMA instruction. A fused builtin
    // there calls software fma for every butterfly; match the native FFT
    // butterfly policy and use hardware binary64 products and sums.
    if (comptime target.cpu.arch == .x86_64 and
        !std.Target.x86.featureSetHas(target.cpu.features, .fma))
        return .{
            .re = a.re * b.re - a.im * b.im,
            .im = a.re * b.im + a.im * b.re,
        };
    return .{
        .re = @mulAdd(f64, a.re, b.re, -a.im * b.im),
        .im = @mulAdd(f64, a.re, b.im, a.im * b.re),
    };
}

// Reduce the rational phase to within pi/4 of a quadrant before evaluating
// trigonometric functions. Integer arithmetic keeps the axial roots exact
// and avoids argument reduction of inaccurately rounded large angles.
fn nativePhase(numerator: usize, denominator: usize, direction: Direction) NativeComplex {
    const quarter = (4 * numerator + denominator / 2) / denominator;
    const residual = @as(i64, @intCast(4 * numerator)) - @as(i64, @intCast(quarter * denominator));
    const angle = (@as(f64, std.math.pi) / 2) * @as(f64, @floatFromInt(residual)) / @as(f64, @floatFromInt(denominator));
    const c = @cos(angle);
    const s = @sin(angle);
    var result: NativeComplex = switch (quarter % 4) {
        0 => .{ .re = c, .im = s },
        1 => .{ .re = -s, .im = c },
        2 => .{ .re = -c, .im = -s },
        3 => .{ .re = s, .im = -c },
        else => unreachable,
    };
    if (direction == .forward) result.im = -result.im;
    return result;
}

// The native kernels need n-1 roots for a supported mixed-radix length.
// Other lengths use Bluestein. The two possible padded transforms share
// chirps, but each needs its own radix tree and convolution spectrum.
fn nativePadding(n: usize) Error!usize {
    _ = @import("native.zig").Plan(NativeComplex).tableLength(n) catch |err| switch (err) {
        error.UnsupportedFactor => return convolutionLength(n),
        else => |other| return other,
    };
    return 0;
}

pub const PhaseStorage = struct {
    retained: usize = 0,
    temporary: usize = 0,
};

pub fn phaseStorage(plan: ComplexPlan) Error!PhaseStorage {
    const n = plan.length;
    if (n < 16 or n > 1 << 20) return .{};
    const m = try nativePadding(n);
    // At each grid size g, store g-1 roots followed by g weights.
    return .{ .retained = if (m == 0) n - 1 else 3 * m - 2 + n, .temporary = m };
}

fn fillChirp(chirps: []NativeComplex, direction: Direction) void {
    const n = chirps.len;
    for (chirps, 0..) |*c, k| {
        const squared = @as(u64, @intCast(k)) * @as(u64, @intCast(k)) % (2 * @as(u64, @intCast(n)));
        c.* = nativePhase(@intCast(squared), 2 * n, direction);
    }
}

fn fillRoots(n: usize, table: []NativeComplex) Error![]const NativeComplex {
    const plan = @import("native.zig").Plan(NativeComplex).init(n, table) catch |err| switch (err) {
        error.UnsupportedFactor => return error.InvalidLength,
        else => |other| return other,
    };
    return plan.roots;
}

// A length-m circular convolution needs precisely offsets -(a-1)..n-1
// when only the first a samples can be nonzero. All smaller supports use
// a subset. Fill each negative tail up to the largest valid a for this m.
fn buildKernel(block: []NativeComplex, chirps: []const NativeComplex, work: []NativeComplex) Error!void {
    const m = work.len;
    const n = chirps.len;
    const roots = try fillRoots(m, block[0 .. m - 1]);
    const support = @min(n, m - n + 1);
    for (work[0..n], chirps) |*w, c| w.* = .{ .re = c.re, .im = -c.im };
    @memset(work[n .. m - support + 1], .{ .re = 0, .im = 0 });
    for (1..support) |k| work[m - k] = work[k];
    @import("native.zig").run(NativeComplex, .forward, work, block[m - 1 ..], roots);
}

pub fn fillPhases(plan: ComplexPlan, phases: []NativeComplex, work: []NativeComplex) Error!void {
    const size = try phaseStorage(plan);
    const count = size.retained;
    const m = size.temporary;
    if (count == 0 or phases.len != count or work.len != m) return error.BufferTooSmall;
    try noOverlap(NativeComplex, phases, NativeComplex, work);
    if (m == 0) {
        _ = try fillRoots(plan.length, phases);
    } else {
        const chirps = phases[count - plan.length ..];
        fillChirp(chirps, plan.direction);
        try buildKernel(phases[0 .. 2 * m - 1], chirps, work);
        try buildKernel(phases[2 * m - 1 .. count - plan.length], chirps, work[0 .. m / 2]);
    }
}

fn nativeTransform(input: []const NativeComplex, direction: Direction, scratch: []NativeComplex, prepared: ?[]const NativeComplex) Error![]NativeComplex {
    const native = @import("native.zig");
    const n = input.len;
    const full = try nativePadding(n);
    if (full == 0) {
        const data = scratch[0..n];
        const roots = prepared orelse try fillRoots(n, scratch[n..][0 .. n - 1]);
        native.run(NativeComplex, direction, input, data, roots);
        return data;
    }

    // Each execution selects the padded length from its current input.
    var active = n;
    while (active > 1 and input[active - 1].re == 0 and input[active - 1].im == 0) active -= 1;
    const m = if (full / 2 >= n + active - 1) full / 2 else full;
    const data = scratch[0..m];
    const spectrum = scratch[m..][0..m];
    const offset = if (m == full) 0 else 2 * full - 1;
    const roots = if (prepared) |table|
        table[offset..][0 .. m - 1]
    else
        try fillRoots(m, scratch[3 * m ..][0 .. m - 1]);
    const chirps = if (prepared) |table| table[table.len - n ..] else blk: {
        const table = scratch[4 * m ..][0..n];
        fillChirp(table, direction);
        break :blk table;
    };
    @memset(data[active..], .{ .re = 0, .im = 0 });
    for (data[0..active], input[0..active], chirps[0..active]) |*dest, value, c| dest.* = nativeProduct(value, c);
    native.run(NativeComplex, .forward, data, spectrum, roots);
    const weights: []const NativeComplex = if (prepared) |table|
        table[offset + m - 1 ..][0..m]
    else blk: {
        const kernel = scratch[2 * m ..][0..m];
        for (kernel[0..n], chirps) |*weight, c| weight.* = .{ .re = c.re, .im = -c.im };
        @memset(kernel[n .. m - active + 1], .{ .re = 0, .im = 0 });
        for (1..active) |k| kernel[m - k] = kernel[k];
        native.run(NativeComplex, .forward, kernel, data, roots);
        break :blk data;
    };
    for (spectrum, weights) |*value, weight| value.* = nativeProduct(value.*, weight);
    native.run(NativeComplex, .backward, spectrum, data, roots);
    const scale = 1 / @as(f64, @floatFromInt(m));
    for (data[0..n], chirps) |*value, c| {
        const v = nativeProduct(value.*, c);
        value.* = .{ .re = v.re * scale, .im = v.im * scale };
    }
    return data[0..n];
}

// Collect the exact axial coefficients before an in-place transform can
// overwrite its input. Keep them even when the interior needs wider arithmetic.
const ComplexAdmission = struct {
    dc: NativeComplex,
    nyquist: NativeComplex,
    quarter: ?[2]NativeComplex,
    norm: f64,
    range_admitted: bool,
    native: bool,

    fn apply(self: ComplexAdmission, output: []NativeComplex) void {
        const n = output.len;
        output[0] = self.dc;
        if (n % 2 == 0) output[n / 2] = self.nyquist;
        if (self.quarter) |q| {
            output[n / 4] = q[0];
            output[3 * n / 4] = q[1];
        }
    }

    fn inspect(input: []const NativeComplex, direction: Direction) ?ComplexAdmission {
        const n = input.len;
        if (n < 16 or n > 1 << 20) return null;
        const mask: usize = if (n % 4 == 0) 3 else 1;
        var re: [4]RealEndpointSum = @splat(.{});
        var im: [4]RealEndpointSum = @splat(.{});
        var norm: NativeComplex = .{ .re = 0, .im = 0 };
        var largest: f64 = 0;
        var smallest: f64 = std.math.inf(f64);
        var admissible = true;
        for (input, 0..) |value, j| {
            if (!complex.finite(NativeComplex, value)) return null;
            const real = @abs(value.re);
            const imag = @abs(value.im);
            const magnitude = @max(real, imag);
            if (magnitude == 0) continue;
            if (magnitude > 0x1p400) return null;
            if ((real != 0 and real < 0x1p-400) or (imag != 0 and imag < 0x1p-400)) admissible = false;
            largest = @max(largest, magnitude);
            smallest = @min(smallest, magnitude);
            norm.re += real;
            norm.im += imag;
            re[j & mask].add(value.re);
            im[j & mask].add(value.im);
        }
        if (largest == 0) return null;
        if (smallest < largest * 0x1p-48) admissible = false;

        var er = re[0].total();
        var ei = im[0].total();
        var orr = re[1].total();
        var oi = im[1].total();
        var quarter: ?[2]NativeComplex = null;
        if (mask == 3) {
            const r2 = re[2].total();
            const im2 = im[2].total();
            const r3 = re[3].total();
            const im3 = im[3].total();
            const dr = er - r2;
            const di = ei - im2;
            const ur = orr - r3;
            const ui = oi - im3;
            const neg = axial(dr + ui, di - ur);
            const pos = axial(dr - ui, di + ur);
            quarter = if (direction == .forward) .{ neg, pos } else .{ pos, neg };
            er += r2;
            ei += im2;
            orr += r3;
            oi += im3;
        }
        const dc = axial(er + orr, ei + oi);
        const nyquist = axial(er - orr, ei - oi);
        const range_admitted = admissible;
        if (cancels(dc, norm) or (n % 2 == 0 and cancels(nyquist, norm))) admissible = false;
        return .{ .dc = dc, .nyquist = nyquist, .quarter = quarter, .norm = norm.re + norm.im, .range_admitted = range_admitted, .native = admissible };
    }

    fn axial(real: RealEndpointSum.Total, imag: RealEndpointSum.Total) NativeComplex {
        return .{ .re = RealEndpointSum.rounded(real), .im = RealEndpointSum.rounded(imag) };
    }
    fn cancels(value: NativeComplex, norm: NativeComplex) bool {
        return @abs(value.re) < norm.re * 0x1p-40 or @abs(value.im) < norm.im * 0x1p-40;
    }
};

fn tryNativeComplex(input: []const NativeComplex, output: []NativeComplex, direction: Direction, work: []WorkspaceScalar(NativeComplex), prepared: ?[]const NativeComplex, admission: ComplexAdmission, comptime real_spectrum: bool) Error!bool {
    const n = input.len;
    const scratch = std.mem.bytesAsSlice(NativeComplex, std.mem.sliceAsBytes(work));
    const candidate = try nativeTransform(input, direction, scratch, prepared);
    // Retain the widened algorithm for severe cancellation of a complete
    // complex result or an exceptionally small component. The latter guard
    // is relevant to callers that consume only real or imaginary spectra.
    // The exact axial weights were handled separately above.
    const total = admission.norm;
    const cancellation_floor = total * 0x1p-30;
    const component_floor = total * 0x1p-40;
    for (candidate, 0..) |value, k| {
        if (!complex.finite(NativeComplex, value)) return false;
        if (k == 0 or (n % 2 == 0 and k == n / 2)) continue;
        const real = @abs(value.re);
        if (comptime real_spectrum) {
            // Exact reflection proves the imaginary spectrum zero, but
            // the real coefficient can still be ill-conditioned. Restrict
            // native evaluation to strongly noncancelling coefficients:
            // the radix depth is at most 20 and roots are evaluated
            // directly without a floating-point recurrence.
            if (k % (n / 4) != 0 and real < total * 0x1p-6) return false;
        } else {
            const imag = @abs(value.im);
            if (@max(real, imag) < cancellation_floor or @min(real, imag) < component_floor) return false;
        }
    }
    if (comptime real_spectrum) for (candidate) |*value| {
        value.im = 0;
    };
    admission.apply(candidate);
    @memcpy(output, candidate);
    return true;
}

// Exactly conjugate-symmetric input has a real Fourier transform. Pack
// the even and odd output sequences into one half-length compensated FFT.
// Exact reflection, including the endpoints, is required: a small mismatch
// can carry a meaningful imaginary spectrum.
fn exactHermitian(input: []const NativeComplex) bool {
    return hermitianStride(input, false) != null;
}

fn hermitianStride(input: []const NativeComplex, comptime find_support: bool) ?usize {
    const n = input.len;
    if (n < 16 or n > 1 << 20 or !powerOfTwo(n)) return null;
    const m = n / 2;
    if (input[0].im != 0 or input[m].im != 0) return null;
    var stride = if (find_support and input[m].re != 0) m else n;
    for (1..m) |j| {
        if (input[j].re != input[n - j].re or input[j].im != -input[n - j].im) return null;
        if (find_support and stride > 1 and (input[j].re != 0 or input[j].im != 0)) stride = @min(stride, @as(usize, 1) << @intCast(@ctz(j)));
    }
    return if (@import("../numerics/floating_point.zig").defaultWideControls()) stride else null;
}

inline fn scaledComplex(z: NativeComplex, exponent: i32) NativeComplex {
    return .{
        .re = if (z.re == 0) z.re else std.math.ldexp(z.re, exponent),
        .im = if (z.im == 0) z.im else std.math.ldexp(z.im, exponent),
    };
}

fn tryScaledHermitian(input: []const NativeComplex, output: []NativeComplex, direction: Direction, work: []WorkspaceScalar(NativeComplex)) bool {
    const stride = hermitianStride(input, true) orelse return false;
    const period = input.len / stride;
    var largest: f64 = 0;
    for (input) |z| {
        if (!complex.finite(NativeComplex, z)) return false;
        largest = @max(largest, @abs(z.re), @abs(z.im));
    }
    if (largest == 0) return false;
    const exponent = std.math.frexp(largest).exponent;
    var octants: HermitianOctants = .{};
    var norm: f64 = 0;
    // Verify reversible scaling and accumulate all exact octant weights
    // on the original binary64 values in the same pass.
    for (input, 0..) |original, j| {
        const value = scaledComplex(original, -exponent);
        const restored = scaledComplex(value, exponent);
        if (restored.re != original.re or restored.im != original.im) return false;
        norm += @abs(value.re) + @abs(value.im);
        octants.add(j / stride, original);
    }
    const correction = octants.rounded(direction, true);
    const admission: ComplexAdmission = .{
        .dc = .{ .re = correction[0].?, .im = 0 },
        .nyquist = .{ .re = correction[8 * ((input.len / 2) % period) / period].?, .im = 0 },
        .quarter = .{
            .{ .re = correction[8 * ((input.len / 4) % period) / period].?, .im = 0 },
            .{ .re = correction[8 * ((3 * input.len / 4) % period) / period].?, .im = 0 },
        },
        .norm = norm,
        .range_admitted = false,
        .native = false,
    };
    // The original input may alias output. Compute exact octant
    // coefficients first, apply them only after the trial succeeds.
    if (!tryCompensatedHermitian(input, output, direction, work, admission, true, true, exponent)) return false;
    for (correction, 0..) |value, octant| if (value) |v| {
        if (octant * period % 8 != 0) continue;
        var k = octant * period / 8;
        while (k < input.len) : (k += period) output[k] = .{ .re = v, .im = 0 };
    };
    return true;
}

fn tryCompensatedHermitian(input: []const NativeComplex, output: []NativeComplex, direction: Direction, work: []WorkspaceScalar(NativeComplex), admission: ComplexAdmission, comptime extended: bool, comptime scaled: bool, exponent: i32) bool {
    const n = input.len;
    const m = n / 2;
    // For k < m, transform E_k = x_k + x_(k+m) and
    // O_k = (x_k - x_(k+m)) exp(-2*pi*i*k/n). Their respective
    // m-point spectra are the even and odd outputs of the n-point FFT.
    // Both spectra are real by exact reflection, so transform E + i O.
    const F = if (extended) CompensatedFFT.Extended else CompensatedFFT;
    const rootPhase = if (extended) F.root else compensatedRoot;
    const addInput = if (extended) F.addInput else F.twoSum;
    const data = std.mem.bytesAsSlice(F.Complex, std.mem.sliceAsBytes(work)[0 .. m * @sizeOf(F.Complex)]);
    const step = rootPhase(1, n);
    var root: F.Complex = .{ .re = .{ .hi = 1 }, .im = .{ .hi = 0 } };
    for (data, 0..) |*z, k| {
        if (k == n / 4) root = .{ .re = .{ .hi = 0 }, .im = .{ .hi = -1 } } else if (!extended and k % 64 == 0) root = rootPhase(k, n);
        const a = if (scaled) scaledComplex(input[k], -exponent) else input[k];
        const b = if (scaled) scaledComplex(input[m + k], -exponent) else input[m + k];
        const even: F.Complex = .{ .re = addInput(a.re, b.re), .im = addInput(a.im, b.im) };
        const odd: F.Complex = .{ .re = addInput(a.re, -b.re), .im = addInput(a.im, -b.im) };
        const shifted = F.complexProduct(root, odd);
        z.* = .{ .re = F.scalarSub(even.re, shifted.im), .im = F.scalarAdd(even.im, shifted.re) };
        root = F.complexProduct(root, step);
    }
    F.radix(data, rootPhase);
    // The compensated transform has a normwise error bound far below
    // native binary64. The admitted upper norm bounds the intermediate
    // magnitudes, and its lower bound keeps accumulated underflow errors
    // far below these floors even with subnormal inputs. Require a
    // substantially stronger coefficient floor for two-term arithmetic,
    // and retain the widened fallback for exact or deeper cancellation.
    const floor = admission.norm * if (extended) 0x1p-80 else 0x1p-55;
    for (data, 0..) |z, j| {
        if (j % (m / 4) != 0 and @abs(z.re.hi) < floor) return false;
        if (@abs(z.im.hi) < floor or !std.math.isFinite(z.re.hi) or !std.math.isFinite(z.im.hi)) return false;
        // Restoring a near-overflow coefficient through binary128 can
        // round across the binary64 midpoint. Leave such ambiguous bins
        // to the original widened transform; exact octants are corrected
        // after that fallback. This makes admission transactional.
        if (scaled and exponent >= 1002 and (nearOverflowMidpoint(z.re, exponent) or nearOverflowMidpoint(z.im, exponent))) return false;
    }
    for (data, 0..) |z, j| {
        const k = 2 * j;
        const even = if (direction == .forward or k == 0) k else n - k;
        const odd = if (direction == .forward) k + 1 else n - k - 1;
        output[even] = .{ .re = if (scaled) unscaleExpansion(z.re, exponent) else z.re.hi + if (extended) z.re.mid + z.re.lo else z.re.lo, .im = 0 };
        output[odd] = .{ .re = if (scaled) unscaleExpansion(z.im, exponent) else z.im.hi + if (extended) z.im.mid + z.im.lo else z.im.lo, .im = 0 };
    }
    admission.apply(output);
    return true;
}

inline fn restoredExpansion(z: CompensatedFFT.Extended.Scalar, exponent: i32) f128 {
    const value = @as(f128, z.hi) + (@as(f128, z.mid) + z.lo);
    return if (value == 0) value else std.math.ldexp(value, exponent);
}

inline fn unscaleExpansion(z: CompensatedFFT.Extended.Scalar, exponent: i32) f64 {
    return @floatCast(restoredExpansion(z, exponent));
}

inline fn nearOverflowMidpoint(z: CompensatedFFT.Extended.Scalar, exponent: i32) bool {
    // Near 2^1024, binary128's spacing is 2^911. Leave a margin
    // beyond this rounding and the bounded compensated recurrence.
    const midpoint = @as(f128, std.math.floatMax(f64)) + 0x1p970;
    return @abs(@abs(restoredExpansion(z, exponent)) - midpoint) <= 0x1p916;
}

// At the eight octant bins, exact Hermitian input has real weights
// 0, ±1 and ±sqrt(1/2). Collect the integer coefficients of both groups
// in binary64's smallest units, before evaluating any irrational term.
const HermitianOctants = struct {
    const Sum = FullHartleyEndpointSum;
    const Integer = Sum.Total;
    const Square = i4352;
    re: [8]Sum = @splat(.{}),
    im: [8]Sum = @splat(.{}),

    fn add(self: *HermitianOctants, j: usize, z: NativeComplex) void {
        self.re[j & 7].add(z.re);
        self.im[j & 7].add(z.im);
    }

    fn rounded(self: *const HermitianOctants, direction: Direction, broad: bool) [8]?f64 {
        var real: [8]Integer = undefined;
        var imag: [8]Integer = undefined;
        for (0..8) |j| {
            real[j] = self.re[j].total();
            imag[j] = if (direction == .forward) self.im[j].total() else -self.im[j].total();
        }
        var result: [8]?f64 = @splat(null);
        for (0..8) |octant| {
            var axial: Integer = 0;
            var diagonal: Integer = 0;
            for (real, imag, 0..) |r, i, j| {
                switch ((j * octant) & 7) {
                    0 => axial += r,
                    1 => diagonal += r + i,
                    2 => axial += i,
                    3 => diagonal += i - r,
                    4 => axial -= r,
                    5 => diagonal -= r + i,
                    6 => axial -= i,
                    7 => diagonal += r - i,
                    else => unreachable,
                }
            }
            if (diagonal == 0) result[octant] = Sum.rounded(axial) else if (broad) result[octant] = roundMixed(axial, diagonal);
        }
        return result;
    }

    // Keep the exact wide product in one bounded limb loop rather
    // than expanding a multi-thousand-bit multiply at each call site.
    noinline fn square(value: Integer) Square {
        const limb_count = @bitSizeOf(Integer) / 64;
        const magnitude = @abs(value);
        var limbs: [limb_count]u64 = @bitCast(magnitude);
        if (comptime @import("builtin").target.cpu.arch.endian() == .big) std.mem.reverse(u64, &limbs);
        const active = limbs[0 .. (@bitSizeOf(Integer) - @clz(magnitude) + 63) / 64];
        var product: [2 * limb_count]u64 = @splat(0);
        for (active, 0..) |a, i| {
            var carry: u128 = 0;
            for (active, 0..) |b, j| {
                // The two limb-sized addends and product fit in u128.
                const sum = @as(u128, a) * b + product[i + j] + carry;
                product[i + j] = @truncate(sum);
                carry = sum >> 64;
            }
            product[i + active.len] = @intCast(carry);
        }
        if (comptime @import("builtin").target.cpu.arch.endian() == .big) std.mem.reverse(u64, &product);
        return @bitCast(product);
    }

    // Convert only the correctly rounded leading 113 integer bits;
    // the LLVM backend does not convert multi-thousand-bit integers
    // directly to binary128.
    fn wideInteger(value: anytype) f128 {
        const magnitude = @abs(value);
        if (magnitude == 0) return 0;
        const U = @TypeOf(magnitude);
        const bits = @bitSizeOf(U) - @as(usize, @clz(magnitude));
        const shift = bits -| 113;
        var leading: u128 = @intCast(magnitude >> @intCast(shift));
        if (shift != 0) {
            const discarded = magnitude - (@as(U, leading) << @intCast(shift));
            const midpoint = @as(U, 1) << @intCast(shift - 1);
            if (discarded > midpoint or (discarded == midpoint and leading & 1 != 0)) leading += 1;
        }
        const wide = std.math.ldexp(@as(f128, @floatFromInt(leading)), @intCast(shift));
        return if (value < 0) -wide else wide;
    }

    // A + B/sqrt(2). Opposite signs can nearly cancel, so rationalize
    // the numerator in exact integer arithmetic before wide division.
    // The denominator 2A - sqrt(2)B then has no cancellation.
    fn roundMixed(axial: Integer, diagonal: Integer) f64 {
        const a = wideInteger(axial);
        const b = wideInteger(diagonal);
        const sqrt_two = @sqrt(@as(f128, 2));
        const value = if ((axial < 0 and diagonal > 0) or (axial > 0 and diagonal < 0))
            wideInteger(2 * square(axial) - square(diagonal)) / (2 * a - sqrt_two * b)
        else
            a + b / sqrt_two;
        const candidate: f64 = @floatCast(std.math.ldexp(value, -1074));
        // The binary128 result may round a near-midpoint coefficient to
        // the wrong side of the finite/overflow boundary. Compare the
        // algebraic value to that midpoint using exact integer squares.
        if (@abs(candidate) == std.math.floatMax(f64) or std.math.isInf(candidate)) {
            const negative = value < 0;
            const ar = if (negative) -axial else axial;
            const br = if (negative) -diagonal else diagonal;
            const twice_midpoint: Integer = (@as(Integer, 1) << 2098) + (@as(Integer, (1 << 53) - 1) << 2045);
            const delta = twice_midpoint - 2 * ar;
            const overflow = if (br > 0 and delta <= 0)
                true
            else if (br < 0 and delta >= 0)
                false
            else if (br > 0)
                2 * square(br) > square(delta)
            else
                2 * square(br) < square(delta);
            const magnitude = if (overflow) std.math.inf(f64) else std.math.floatMax(f64);
            return if (negative) -magnitude else magnitude;
        }
        return candidate;
    }
};

fn correctHermitianOctants(input: []const NativeComplex, data: []WorkspaceScalar(NativeComplex), direction: Direction, broad: bool) void {
    const stride = hermitianStride(input, true) orelse return;
    const period = input.len / stride;
    var octants: HermitianOctants = .{};
    for (input, 0..) |z, j| {
        if (!complex.finite(NativeComplex, z)) return;
        octants.add(j / stride, z);
    }
    for (octants.rounded(direction, broad), 0..) |value, octant| if (value) |v| {
        if (octant * period % 8 != 0) continue;
        var k = octant * period / 8;
        while (k < input.len) : (k += period) {
            const bin = &data[k];
            // Preserve existing signed zeros when no correction is needed.
            if (@as(f64, @floatCast(bin.re)) != v or @as(f64, @floatCast(bin.im)) != 0) bin.* = .{ .re = v, .im = 0 };
        }
    };
}

pub fn executePreparedComplex(plan: ComplexPlan, input: []const NativeComplex, output: []NativeComplex, work: []WorkspaceScalar(NativeComplex), phases: []const NativeComplex) Error!void {
    if (phases.len == 0 or phases.len != (try phaseStorage(plan)).retained) return error.BufferTooSmall;
    try noOverlap(NativeComplex, phases, NativeComplex, input);
    try noOverlap(NativeComplex, phases, NativeComplex, output);
    try noOverlap(NativeComplex, phases, WorkspaceScalar(NativeComplex), work);
    return plan.executeImpl(NativeComplex, input, output, work, .ieee, phases);
}

pub const ComplexPlan = struct {
    length: usize,
    direction: Direction,
    pub fn init(length: usize, direction: Direction) Error!ComplexPlan {
        _ = try scratchLength(length);
        return .{ .length = length, .direction = direction };
    }
    pub fn workspaceLength(self: ComplexPlan, comptime C: type) Error!usize {
        comptime complex.expectComplex(C);
        const count = std.math.add(usize, self.length, try scratchLength(self.length)) catch return error.SizeOverflow;
        _ = try storage.byteLength(count, @sizeOf(WorkspaceScalar(C)));
        return count;
    }
    /// Only identical full slices are supported for in-place operation.
    /// Output and all tails are preserved on validation/numerical failure.
    pub fn execute(self: ComplexPlan, comptime C: type, input: []const C, output: []C, workspace: []WorkspaceScalar(C)) Error!void {
        return self.executePolicy(C, input, output, workspace, .checked);
    }
    pub fn executePolicy(self: ComplexPlan, comptime C: type, input: []const C, output: []C, workspace: []WorkspaceScalar(C), comptime value_policy: ValuePolicy) Error!void {
        return self.executeImpl(C, input, output, workspace, value_policy, null);
    }
    fn executeImpl(self: ComplexPlan, comptime C: type, input: []const C, output: []C, workspace: []WorkspaceScalar(C), comptime value_policy: ValuePolicy, prepared: ?[]const NativeComplex) Error!void {
        const used = try self.workspaceLength(C);
        const n = self.length;
        if (input.len < n or output.len < n or workspace.len < used) return error.BufferTooSmall;
        const ir = try byteRange(C, input);
        const orng = try byteRange(C, output);
        if (storage.overlaps(ir, orng) and (ir.start != orng.start or ir.end != orng.end)) return error.AliasingNotAllowed;
        try noOverlap(C, input, WorkspaceScalar(C), workspace);
        try noOverlap(C, output, WorkspaceScalar(C), workspace);
        if (comptime value_policy == .checked) for (input[0..n]) |x| if (!complex.finite(C, x)) return error.NonFiniteInput;
        // Both policies retain exact axial weights. Only the IEEE binding
        // may evaluate the remaining bins in native precision.
        const admission = if (C == NativeComplex) ComplexAdmission.inspect(input[0..n], self.direction) else null;
        if (value_policy == .ieee and C == NativeComplex) {
            if (admission) |a| {
                if (a.norm >= 0x1p-400 and exactHermitian(input[0..n])) {
                    if (a.range_admitted) {
                        if (try tryNativeComplex(input[0..n], output[0..n], self.direction, workspace[0..used], prepared, a, true)) return;
                        if (tryCompensatedHermitian(input[0..n], output[0..n], self.direction, workspace[0..used], a, false, false, 0)) return;
                    }
                    if (tryCompensatedHermitian(input[0..n], output[0..n], self.direction, workspace[0..used], a, true, false, 0)) return;
                } else if (a.native and try tryNativeComplex(input[0..n], output[0..n], self.direction, workspace[0..used], prepared, a, false)) return;
            }
            if (admission == null or admission.?.norm < 0x1p-400) {
                if (tryScaledHermitian(input[0..n], output[0..n], self.direction, workspace[0..used])) return;
            }
        }
        const data = workspace[0..n];
        for (data, input[0..n]) |*d, x| d.* = complex.widen(C, x);
        try transform(C, data, self.direction, workspace[n..used]);
        if (comptime value_policy == .ieee and C == NativeComplex) correctHermitianOctants(input[0..n], data, self.direction, admission == null or admission.?.norm < 0x1p-400);
        if (comptime value_policy == .checked) for (data) |x| if (complex.narrow(C, x) == null) return error.NonFiniteResult;
        for (output[0..n], data) |*o, x| o.* = narrowResult(C, x, value_policy);
        if (admission) |a| a.apply(output[0..n]);
    }
};

// A small isolated component can lose meaningful digits even when the
// rest of the spectrum is large. Limit native cancellation against the
// input one-norm and retry with two-term components before committing.
const native_component_floor = 0x1p-16;

// An ordinary real transform needs only one half-length complex FFT.
// Stage the packed input and all candidate bins in the caller's wide
// scratch. The checked interface and difficult IEEE inputs retain the
// original widened arithmetic.
fn tryNativeReal(input: []const f64, output: []NativeComplex, work: []WorkspaceScalar(NativeComplex)) bool {
    const n = input.len;
    if (n < 16 or n > (1 << 20) or !powerOfTwo(n)) return false;
    if (!@import("../numerics/floating_point.zig").defaultControls()) return false;
    var largest: f64 = 0;
    var norm: f64 = 0;
    var even_norm: f64 = 0;
    var odd_norm: f64 = 0;
    var symmetric = true;
    for (input, 0..) |value, j| {
        if (!std.math.isFinite(value) or @abs(value) > 0x1p400) return false;
        largest = @max(largest, @abs(value));
        norm += @abs(value);
        const mirror = input[if (j == 0) 0 else n - j];
        even_norm += @abs(value + mirror);
        odd_norm += @abs(value - mirror);
        if (value != mirror) symmetric = false;
    }
    // Near-reflection symmetry can make one whole Fourier component
    // much smaller than the other. A native mixed FFT then loses
    // relative accuracy even if its largest bins look well conditioned.
    // Let the separated compensated stage handle that case.
    if (!symmetric and (@min(even_norm, odd_norm) < norm * 0x1p-8)) return false;
    // Subnormal tails are benign at an ordinary input scale. A deeply
    // cancelling result, including one affected by such tails, rejects
    // the trial below. All-small transforms retain gradual wide arithmetic.
    if (largest < 0x1p-400) return false;

    const m = n / 2;
    const scratch = std.mem.bytesAsSlice(NativeComplex, std.mem.sliceAsBytes(work));
    const packed_input = scratch[0..m];
    const data = scratch[m..][0..m];
    const roots = scratch[2 * m ..][0 .. m - 1];
    const candidate = scratch[3 * m - 1 ..][0 .. m + 1];
    for (packed_input, 0..) |*z, j| z.* = .{ .re = input[2 * j], .im = input[2 * j + 1] };
    const native = @import("native.zig");
    const plan = native.Plan(NativeComplex).init(m, roots) catch return false;
    native.run(NativeComplex, .forward, packed_input, data, plan.roots);

    // For Y=FFT(x_even + i*x_odd), E=(Y_k+conj(Y_-k))/2
    // and O=(Y_k-conj(Y_-k))/(2i). X_k=E+W_k O.
    candidate[0] = .{ .re = data[0].re + data[0].im, .im = 0 };
    candidate[m] = .{ .re = data[0].re - data[0].im, .im = 0 };
    for (1..m) |k| {
        const a = data[k];
        const b = data[m - k];
        const even: NativeComplex = .{ .re = (a.re + b.re) * 0.5, .im = (a.im - b.im) * 0.5 };
        const odd: NativeComplex = .{ .re = (a.im + b.im) * 0.5, .im = (b.re - a.re) * 0.5 };
        const shifted = nativeProduct(nativePhase(k, n, .forward), odd);
        candidate[k] = .{ .re = even.re + shifted.re, .im = if (symmetric) 0 else even.im + shifted.im };
    }
    // A real even sequence has exactly zero imaginary spectrum. For other
    // inputs guard both components, not merely their complex magnitude.
    const floor = norm * native_component_floor;
    for (candidate, 0..) |z, k| {
        if (!complex.finite(NativeComplex, z) or @abs(z.re) < floor) return false;
        if (!symmetric and k != 0 and k != m and @abs(z.im) < floor) return false;
    }
    @memcpy(output, candidate);
    return true;
}

inline fn compensatedRoot(numerator: usize, denominator: usize) CompensatedFFT.Complex {
    const r = wideRationalPhase(NativeComplex, numerator, denominator, .forward);
    return .{ .re = CompensatedFFT.fromWide(r.re), .im = CompensatedFFT.fromWide(r.im) };
}

// Compute real and imaginary components from independently conditioned
// symmetric and antisymmetric real sequences. This avoids subtracting
// two large nearly equal FFT values to recover a small, meaningful
// imaginary spectrum. A constant center contributes only to the DC bin.
const RealComponent = enum { real, imag };

fn splitRealSample(comptime component: RealComponent, input: []const f64, offset: f64, j: usize) CompensatedFFT.Scalar {
    const F = CompensatedFFT;
    const mirror = input[if (j == 0) 0 else input.len - j];
    if (comptime component == .imag) return F.twoSum(input[j], -mirror);
    return F.scalarAdd(F.twoSum(input[j], -offset), F.twoSum(mirror, -offset));
}

fn fillCompensatedReal(comptime component: RealComponent, input: []const f64, offset: f64, data: []CompensatedFFT.Complex, candidate: []NativeComplex) ?f64 {
    const F = CompensatedFFT;
    const m = data.len;
    const n = 2 * m;
    var norm: f64 = 0;
    for (data, 0..) |*value, j| {
        const a = splitRealSample(component, input, offset, 2 * j);
        const b = splitRealSample(component, input, offset, 2 * j + 1);
        value.* = .{ .re = a, .im = b };
        norm += @abs(a.hi + a.lo) + @abs(b.hi + b.lo);
    }
    norm *= 0.5;
    if (norm == 0) return 0;
    if (norm < 0x1p-400 or !std.math.isFinite(norm)) return null;
    F.radix(data, compensatedRoot);
    const step = compensatedRoot(1, n);
    const block_len = 64;
    var first: usize = 1;
    while (first <= m / 2) : (first += block_len) {
        const span = @min(block_len, m / 2 + 1 - first);
        var root = compensatedRoot(first, n);
        for (first..first + span) |k| {
            const values = F.pairedReal(data, k, root);
            if (comptime component == .real) {
                candidate[k].re = 0.5 * (values[0].re.hi + values[0].re.lo);
                if (k != m / 2) candidate[m - k].re = 0.5 * (values[1].re.hi + values[1].re.lo);
            } else {
                candidate[k].im = 0.5 * (values[0].im.hi + values[0].im.lo);
                if (k != m / 2) candidate[m - k].im = 0.5 * (values[1].im.hi + values[1].im.lo);
            }
            root = F.complexProduct(root, step);
        }
    }
    return norm;
}

// Rare remaining small coefficients use a direct widened sum with the
// same reduced rational phase, independently of the compensated FFT.
// Bounded corrections keep repeated transforms O(n log n).
fn refineCompensatedReal(comptime component: RealComponent, input: []const f64, offset: f64, k: usize) f64 {
    const n = input.len;
    const m = n / 2;
    var sum: HartleyWideSum = .{};
    if (comptime component == .real) {
        sum.add(@as(f128, input[0]) - offset);
        const endpoint = @as(f128, input[m]) - offset;
        sum.add(if (k % 2 == 0) endpoint else -endpoint);
    }
    const step = wideRationalPhase(NativeComplex, k, n, .forward);
    const block_len = 64;
    var first: usize = 1;
    while (first < m) : (first += block_len) {
        const span = @min(block_len, m - first);
        const numerator: usize = @intCast(@as(u64, k) * first % n);
        var root = wideRationalPhase(NativeComplex, numerator, n, .forward);
        for (first..first + span) |j| {
            const a: f128 = input[j];
            const b: f128 = input[n - j];
            const sample = if (component == .real) (a - offset) + (b - offset) else a - b;
            sum.add(sample * if (component == .real) root.re else root.im);
            root = mul(NativeComplex, root, step);
        }
    }
    return sum.rounded();
}

fn tryCompensatedReal(input: []const f64, output: []NativeComplex, work: []WorkspaceScalar(NativeComplex)) bool {
    const n = input.len;
    if (n < 16 or n > (1 << 20) or !powerOfTwo(n)) return false;
    if (!@import("../numerics/floating_point.zig").defaultWideControls()) return false;
    var low = std.math.inf(f64);
    var high = -std.math.inf(f64);
    var smallest = std.math.inf(f64);
    for (input) |x| {
        const magnitude = @abs(x);
        if (!std.math.isFinite(x) or magnitude > 0x1p400) return false;
        if (magnitude != 0) smallest = @min(smallest, magnitude);
        low = @min(low, x);
        high = @max(high, x);
    }
    const largest = @max(@abs(low), @abs(high));
    // The original widened zero transform retains its IEEE zero signs.
    if (largest == 0 or smallest < 0x1p-400 or smallest < largest * 0x1p-120) return false;
    if (low == high) {
        const dc: f64 = @floatCast(@as(f128, @floatFromInt(n)) * input[0]);
        @memset(output, .{ .re = 0, .im = 0 });
        output[0].re = dc;
        return true;
    }
    const offset = (low + high) * 0.5;
    const m = n / 2;
    const F = CompensatedFFT;
    const scratch = std.mem.bytesAsSlice(F.Complex, std.mem.sliceAsBytes(work));
    const data = scratch[0..m];
    const candidate = std.mem.bytesAsSlice(NativeComplex, std.mem.sliceAsBytes(scratch[m..]))[0 .. m + 1];
    @memset(candidate, .{ .re = 0, .im = 0 });
    const real_norm = fillCompensatedReal(.real, input, offset, data, candidate) orelse return false;
    const imag_norm = fillCompensatedReal(.imag, input, 0, data, candidate) orelse return false;
    const endpoints = realEndpoints(input);
    candidate[0].re = endpoints.dc;
    candidate[m].re = endpoints.nyquist;
    if (!complex.finite(NativeComplex, candidate[0]) or !complex.finite(NativeComplex, candidate[m])) return false;

    var corrections: usize = 0;
    for (candidate[1..m], 1..) |*value, k| {
        if (!complex.finite(NativeComplex, value.*)) return false;
        inline for (.{ RealComponent.real, RealComponent.imag }) |component| {
            const part = if (component == .real) &value.re else &value.im;
            const norm = if (component == .real) real_norm else imag_norm;
            if (norm != 0 and @abs(part.*) < norm * 0x1p-80) {
                corrections += 1;
                if (corrections > 8) return false;
                part.* = refineCompensatedReal(component, input, offset, k);
                if (!std.math.isFinite(part.*) or (k != m / 2 and @abs(part.*) < norm * 0x1p-100)) return false;
            }
        }
    }
    @memcpy(output, candidate);
    return true;
}

// A strictly even real input has a purely real Fourier spectrum. For
// samples outside the native/compensated envelope, retain the original
// binary128 width but transform only half as many complex values; recover
// symmetric frequency pairs before narrowing. Tiny finite samples are
// widened directly, not discarded.
fn tryWideEvenReal(input: []const f64, output: []NativeComplex, work: []WorkspaceScalar(NativeComplex)) bool {
    const n = input.len;
    if (n < 16 or n > (1 << 20) or !powerOfTwo(n)) return false;
    if (!@import("../numerics/floating_point.zig").defaultWideControls()) return false;
    var largest: f64 = 0;
    const m = n / 2;
    for (input[0 .. m + 1], 0..) |x, j| {
        if (!std.math.isFinite(x) or (j != 0 and x != input[n - j])) return false;
        largest = @max(largest, @abs(x));
    }
    if (largest < 0x1p-400 or largest > 0x1p400) return false;
    const data = work[0..m];
    const roots = work[m..n];
    // Re-anchor periodically in full binary128. Roots are shared by the
    // half-length radix stages and the subsequent real projection.
    const step = wideRationalPhase(NativeComplex, 1, n, .forward);
    const anchor_interval = 32;
    for (roots, 0..) |*root, k| {
        root.* = if (k % anchor_interval == 0 or k == n / 4)
            wideRationalPhase(NativeComplex, k, n, .forward)
        else
            mul(NativeComplex, roots[k - 1], step);
    }
    for (data, 0..) |*z, j| z.* = .{ .re = input[2 * j], .im = input[2 * j + 1] };
    radixPhase(NativeComplex, data, .forward, .table, roots);
    const endpoints = realEndpoints(input);
    // Z[k] = E[k] + i O[k] for the even and odd samples. Recover
    // E and O from the conjugate pair before overwriting either slot.
    for (1..m / 2 + 1) |k| {
        const a = data[k];
        const b = data[m - k];
        const even = (a.re + b.re) * 0.5;
        const odd_re = (a.im + b.im) * 0.5;
        const odd_im = (b.re - a.re) * 0.5;
        const w = roots[k];
        const shifted = odd_re * w.re - odd_im * w.im;
        data[k].re = even + shifted;
        if (k != m / 2) data[m - k].re = even - shifted;
    }
    for (data[1..]) |x| if (!std.math.isFinite(x.re)) return false;
    output[0] = .{ .re = endpoints.dc, .im = 0 };
    for (output[1..m], data[1..]) |*z, x| z.* = .{ .re = @floatCast(x.re), .im = 0 };
    output[m] = .{ .re = endpoints.nyquist, .im = 0 };
    return true;
}

pub const RealPlan = struct {
    length: usize,
    pub fn init(length: usize) Error!RealPlan {
        _ = try ComplexPlan.init(length, .forward);
        return .{ .length = length };
    }
    pub fn spectrumLength(self: RealPlan) usize {
        return self.length / 2 + 1;
    }
    pub fn workspaceLength(self: RealPlan, comptime C: type) Error!usize {
        return (ComplexPlan{ .length = self.length, .direction = .forward }).workspaceLength(C);
    }
    pub fn forward(self: RealPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []C, work: []WorkspaceScalar(C)) Error!void {
        return self.forwardPolicy(C, input, output, work, .checked);
    }
    pub fn forwardPolicy(self: RealPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []C, work: []WorkspaceScalar(C), comptime value_policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = self.length;
        const k = self.spectrumLength();
        const used = try self.workspaceLength(C);
        if (input.len < n or output.len < k or work.len < used) return error.BufferTooSmall;
        try noOverlap(R, input, C, output);
        try noOverlap(R, input, WorkspaceScalar(C), work);
        try noOverlap(C, output, WorkspaceScalar(C), work);
        if (comptime value_policy == .checked) for (input[0..n]) |x| if (!std.math.isFinite(x)) return error.NonFiniteInput;
        if (comptime C == NativeComplex and value_policy == .ieee) {
            if (tryNativeReal(input[0..n], output[0..k], work[0..used])) return;
            if (tryCompensatedReal(input[0..n], output[0..k], work[0..used])) return;
            if (tryWideEvenReal(input[0..n], output[0..k], work[0..used])) return;
        }
        const data = work[0..n];
        for (data, input[0..n]) |*d, x| d.* = .{ .re = x, .im = 0 };
        try transform(C, data, .forward, work[n..used]);
        if (comptime value_policy == .checked) for (data[0..k]) |x| if (complex.narrow(C, x) == null) return error.NonFiniteResult;
        for (output[0..k], data[0..k]) |*o, x| o.* = narrowResult(C, x, value_policy);
    }
    pub fn backward(self: RealPlan, comptime C: type, input: []const C, output: []complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!void {
        return self.backwardPolicy(C, input, output, work, .checked);
    }
    pub fn backwardPolicy(self: RealPlan, comptime C: type, input: []const C, output: []complex.scalar.Real(C), work: []WorkspaceScalar(C), comptime value_policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = self.length;
        const k = self.spectrumLength();
        const used = try self.workspaceLength(C);
        if (input.len < k or output.len < n or work.len < used) return error.BufferTooSmall;
        try noOverlap(C, input, R, output);
        try noOverlap(C, input, WorkspaceScalar(C), work);
        try noOverlap(R, output, WorkspaceScalar(C), work);
        if (comptime value_policy == .checked) for (input[0..k]) |x| if (!complex.finite(C, x)) return error.NonFiniteInput;
        const data = work[0..n];
        for (0..n) |j| {
            const x = input[if (j < k) j else n - j];
            data[j] = .{ .re = x.re, .im = if (j < k) x.im else -x.im };
        }
        data[0].im = 0;
        if (n % 2 == 0) data[n / 2].im = 0;
        try transform(C, data, .backward, work[n..used]);
        if (comptime value_policy == .checked) for (data) |x| if (!std.math.isFinite(@as(R, @floatCast(x.re)))) return error.NonFiniteResult;
        for (output[0..n], data) |*o, x| o.* = @floatCast(x.re);
    }
};

/// DCT-I (REDFT00) via an even extension of length 2*(n-1).
pub const CosinePlan = struct {
    length: usize,
    fn extendedLength(self: CosinePlan) Error!usize {
        if (self.length < 2) return error.InvalidLength;
        return std.math.mul(usize, self.length - 1, 2) catch error.SizeOverflow;
    }
    pub fn init(length: usize) Error!CosinePlan {
        const p = CosinePlan{ .length = length };
        _ = try ComplexPlan.init(try p.extendedLength(), .forward);
        return p;
    }
    pub fn workspaceLength(self: CosinePlan, comptime C: type) Error!usize {
        return (ComplexPlan{ .length = try self.extendedLength(), .direction = .forward }).workspaceLength(C);
    }
    pub fn execute(self: CosinePlan, comptime C: type, input: []const complex.scalar.Real(C), output: []complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!void {
        return self.executePolicy(C, input, output, work, .checked);
    }
    pub fn executePolicy(self: CosinePlan, comptime C: type, input: []const complex.scalar.Real(C), output: []complex.scalar.Real(C), work: []WorkspaceScalar(C), comptime value_policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = self.length;
        const m = try self.extendedLength();
        const used = try self.workspaceLength(C);
        if (input.len < n or output.len < n or work.len < used) return error.BufferTooSmall;
        const ir = try byteRange(R, input[0..n]);
        const orng = try byteRange(R, output[0..n]);
        if (storage.overlaps(ir, orng) and (ir.start != orng.start or ir.end != orng.end)) return error.AliasingNotAllowed;
        try noOverlap(R, input[0..n], WorkspaceScalar(C), work[0..used]);
        try noOverlap(R, output[0..n], WorkspaceScalar(C), work[0..used]);
        if (comptime value_policy == .checked) for (input[0..n]) |x| if (!std.math.isFinite(x)) return error.NonFiniteInput;
        const data = work[0..m];
        for (0..m) |j| data[j] = .{ .re = input[if (j < n) j else m - j], .im = 0 };
        try transform(C, data, .forward, work[m..used]);
        if (comptime value_policy == .checked) for (data[0..n]) |x| if (!std.math.isFinite(@as(R, @floatCast(x.re)))) return error.NonFiniteResult;
        for (output[0..n], data[0..n]) |*o, x| o.* = @floatCast(x.re);
    }
};

/// Contiguous (z,y,x) volumes; x varies fastest. No hidden normalization.
pub const VolumePlan = struct {
    shape: [3]usize,
    pub fn init(shape: [3]usize) Error!VolumePlan {
        const p = VolumePlan{ .shape = shape };
        _ = try p.count();
        for (shape) |n| _ = try scratchLength(n);
        return p;
    }
    pub fn count(self: VolumePlan) Error!usize {
        var total: usize = 1;
        for (self.shape) |n| {
            if (n == 0) return error.InvalidLength;
            total = std.math.mul(usize, total, n) catch return error.SizeOverflow;
        }
        return total;
    }
    pub fn spectrumLength(self: VolumePlan) Error!usize {
        _ = try self.count();
        return std.math.mul(usize, self.shape[0] * self.shape[1], self.shape[2] / 2 + 1) catch error.SizeOverflow;
    }
    pub fn workspaceLength(self: VolumePlan, comptime C: type) Error!usize {
        comptime complex.expectComplex(C);
        var line: usize = 0;
        var scratch: usize = 0;
        for (self.shape) |n| {
            line = @max(line, n);
            scratch = @max(scratch, try scratchLength(n));
        }
        const extra = std.math.add(usize, line, scratch) catch return error.SizeOverflow;
        const total = std.math.add(usize, try self.count(), extra) catch return error.SizeOverflow;
        _ = try storage.byteLength(total, @sizeOf(WorkspaceScalar(C)));
        return total;
    }
    fn run(self: VolumePlan, comptime C: type, work: []WorkspaceScalar(C), direction: Direction) Error!void {
        const nz = self.shape[0];
        const ny = self.shape[1];
        const nx = self.shape[2];
        const total = try self.count();
        const longest = @max(nz, @max(ny, nx));
        const data = work[0..total];
        const line = work[total..][0..longest];
        var line_fft: LineTransform(C) = .{ .direction = direction, .scratch = work[total + longest ..] };
        try line_fft.selectLength(nx);
        for (0..nz) |z| for (0..ny) |y| {
            const start = nx * (y + ny * z);
            line_fft.execute(data[start..][0..nx]);
        };
        try line_fft.selectLength(ny);
        for (0..nz) |z| for (0..nx) |x| {
            for (0..ny) |y| line[y] = data[x + nx * (y + ny * z)];
            line_fft.execute(line[0..ny]);
            for (0..ny) |y| data[x + nx * (y + ny * z)] = line[y];
        };
        try line_fft.selectLength(nz);
        for (0..ny) |y| for (0..nx) |x| {
            for (0..nz) |z| line[z] = data[x + nx * (y + ny * z)];
            line_fft.execute(line[0..nz]);
            for (0..nz) |z| data[x + nx * (y + ny * z)] = line[z];
        };
    }
    pub fn execute(self: VolumePlan, comptime C: type, input: []const C, output: []C, work: []WorkspaceScalar(C), direction: Direction) Error!void {
        return self.executePolicy(C, input, output, work, direction, .checked);
    }
    pub fn executePolicy(self: VolumePlan, comptime C: type, input: []const C, output: []C, work: []WorkspaceScalar(C), direction: Direction, comptime value_policy: ValuePolicy) Error!void {
        const n = try self.count();
        const used = try self.workspaceLength(C);
        if (input.len < n or output.len < n or work.len < used) return error.BufferTooSmall;
        const ir = try byteRange(C, input);
        const orng = try byteRange(C, output);
        if (storage.overlaps(ir, orng) and (ir.start != orng.start or ir.end != orng.end)) return error.AliasingNotAllowed;
        try noOverlap(C, input, WorkspaceScalar(C), work);
        try noOverlap(C, output, WorkspaceScalar(C), work);
        if (comptime value_policy == .checked) for (input[0..n]) |x| if (!complex.finite(C, x)) return error.NonFiniteInput;
        for (work[0..n], input[0..n]) |*d, x| d.* = complex.widen(C, x);
        try self.run(C, work[0..used], direction);
        if (comptime value_policy == .checked) for (work[0..n]) |x| if (complex.narrow(C, x) == null) return error.NonFiniteResult;
        for (output[0..n], work[0..n]) |*o, x| o.* = narrowResult(C, x, value_policy);
    }
    pub fn forwardReal(self: VolumePlan, comptime C: type, input: []const complex.scalar.Real(C), output: []C, work: []WorkspaceScalar(C)) Error!void {
        return self.forwardRealPolicy(C, input, output, work, .checked);
    }
    pub fn forwardRealPolicy(self: VolumePlan, comptime C: type, input: []const complex.scalar.Real(C), output: []C, work: []WorkspaceScalar(C), comptime value_policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = try self.count();
        const k = try self.spectrumLength();
        const used = try self.workspaceLength(C);
        const nx = self.shape[2];
        const hx = nx / 2 + 1;
        if (input.len < n or output.len < k or work.len < used) return error.BufferTooSmall;
        try noOverlap(R, input, C, output);
        try noOverlap(R, input, WorkspaceScalar(C), work);
        try noOverlap(C, output, WorkspaceScalar(C), work);
        if (comptime value_policy == .checked) for (input[0..n]) |x| if (!std.math.isFinite(x)) return error.NonFiniteInput;
        for (work[0..n], input[0..n]) |*d, x| d.* = .{ .re = x, .im = 0 };
        try self.run(C, work[0..used], .forward);
        if (comptime value_policy == .checked) for (0..k) |i| if (complex.narrow(C, work[i / hx * nx + i % hx]) == null) return error.NonFiniteResult;
        for (output[0..k], 0..) |*o, i| o.* = narrowResult(C, work[i / hx * nx + i % hx], value_policy);
    }
    /// Real half spectrum; missing modes use conjugate of all negated axes.
    pub fn backwardReal(self: VolumePlan, comptime C: type, input: []const C, output: []complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!void {
        return self.backwardRealPolicy(C, input, output, work, .checked);
    }
    pub fn backwardRealPolicy(self: VolumePlan, comptime C: type, input: []const C, output: []complex.scalar.Real(C), work: []WorkspaceScalar(C), comptime value_policy: ValuePolicy) Error!void {
        const R = complex.scalar.Real(C);
        const n = try self.count();
        const k = try self.spectrumLength();
        const used = try self.workspaceLength(C);
        const nz = self.shape[0];
        const ny = self.shape[1];
        const nx = self.shape[2];
        const hx = nx / 2 + 1;
        if (input.len < k or output.len < n or work.len < used) return error.BufferTooSmall;
        try noOverlap(C, input, R, output);
        try noOverlap(C, input, WorkspaceScalar(C), work);
        try noOverlap(R, output, WorkspaceScalar(C), work);
        if (comptime value_policy == .checked) for (input[0..k]) |x| if (!complex.finite(C, x)) return error.NonFiniteInput;
        for (0..nz) |z| for (0..ny) |y| for (0..nx) |x| {
            const mirror = x >= hx;
            const iz = if (mirror) (nz - z) % nz else z;
            const iy = if (mirror) (ny - y) % ny else y;
            const ix = if (mirror) nx - x else x;
            const v = input[ix + hx * (iy + ny * iz)];
            work[x + nx * (y + ny * z)] = .{ .re = v.re, .im = if (mirror) -v.im else v.im };
            if (selfConjugateFrequency(&self.shape, x + nx * (y + ny * z))) work[x + nx * (y + ny * z)].im = 0;
        };
        try self.run(C, work[0..used], .backward);
        if (comptime value_policy == .checked) for (work[0..n]) |x| if (!std.math.isFinite(@as(R, @floatCast(x.re)))) return error.NonFiniteResult;
        for (output[0..n], work[0..n]) |*o, x| o.* = @floatCast(x.re);
    }
};

/// Internal real transform identity. External adapters translate their enum;
/// the leaf owns no handle, allocator, admission or interface profile.
pub const RealTransform = enum(u8) {
    halfcomplex_forward,
    halfcomplex_backward,
    hartley,
    cosine_i,
    cosine_iii,
    cosine_ii,
    cosine_iv,
    sine_i,
    sine_iii,
    sine_ii,
    sine_iv,
};
fn hartleyWeight(j: f64, k: f64, n: f64) f64 {
    const angle = 2 * std.math.pi * j * k / n;
    return @cos(angle) + @sin(angle);
}

fn widenedHartleyElement(input: []const f64, origin: usize, stride: usize, n: usize, k: usize) f64 {
    const nf: f64 = @floatFromInt(n);
    const kf: f64 = @floatFromInt(k);
    var sum: f128 = 0;
    for (0..n) |j| {
        const weight = hartleyWeight(@floatFromInt(j), kf, nf);
        sum += @as(f128, input[origin + j * stride]) * weight;
    }
    return @floatCast(sum);
}

// Accurate roots shared by the rare near-cancellation corrections. Reduce
// arguments modulo the length and keep axial and zero cas weights exact.
// For an even length, opposite roots are exact negatives of each other.
fn fillHartleyCorrectionWeights(weights: []f64) void {
    const n = weights.len;
    const limit = if (n % 2 == 0) n / 2 else n;
    for (0..limit) |r| {
        const root = nativePhase(r, n, .backward);
        const weight = if (8 * r == 3 * n or 8 * r == 7 * n) 0 else root.re + root.im;
        weights[r] = weight;
        if (n % 2 == 0) weights[r + limit] = -weight;
    }
}

const HartleyWideSum = struct {
    sum: f128 = 0,
    correction: f128 = 0,

    fn add(self: *HartleyWideSum, term: f128) void {
        const next = self.sum + term;
        self.correction += if (@abs(self.sum) >= @abs(term)) (self.sum - next) + term else (term - next) + self.sum;
        self.sum = next;
    }

    fn rounded(self: HartleyWideSum) f64 {
        return @floatCast(self.sum + self.correction);
    }
};

// Round the magnitude to at most 53 significant bits, ties to even.
// A carry out of the highest retained bit is intentionally preserved.
const RoundedMagnitude = struct { high: u64, shift: usize };
fn roundedMagnitude(magnitude: anytype) RoundedMagnitude {
    return roundedMagnitudeBits(magnitude, 53);
}

fn roundedMagnitudeBits(magnitude: anytype, comptime precision: usize) RoundedMagnitude {
    return roundedMagnitudeAtLeast(magnitude, precision, 0);
}

fn roundedMagnitudeAtLeast(magnitude: anytype, comptime precision: usize, min_shift: usize) RoundedMagnitude {
    const Unsigned = @TypeOf(magnitude);
    const bits = @bitSizeOf(Unsigned) - @as(usize, @clz(magnitude));
    const shift = @max(bits -| precision, min_shift);
    var high: u64 = @intCast(magnitude >> @intCast(shift));
    if (shift != 0) {
        const discarded = magnitude - (@as(Unsigned, high) << @intCast(shift));
        const midpoint = @as(Unsigned, 1) << @intCast(shift - 1);
        if (discarded > midpoint or (discarded == midpoint and high & 1 != 0)) high += 1;
    }
    return .{ .high = high, .shift = shift };
}

// Axial coefficients have only unit real or imaginary weights. Accumulate
// each component exactly in units of the smallest value of its scalar type.
// Each 48-bit exponent bin needs at most 53 + 47 + 20 magnitude bits for at
// most 2^20 terms. Only the final reduction and rounding need a wide integer.
fn ExactRealEndpointSum(comptime R: type, comptime Integer: type, comptime bin_count: usize) type {
    return struct {
        const Self = @This();
        const Total = Integer;
        const Scalar = R;
        const Bits = if (R == f64) u64 else u32;
        const fraction_bits = if (R == f64) 52 else 23;
        const exponent_mask = if (R == f64) 0x7ff else 0xff;
        const width = 48;
        bins: [bin_count]i128 = @splat(0),

        fn add(self: *Self, value: R) void {
            const bits: Bits = @bitCast(value);
            const exponent = (bits >> fraction_bits) & exponent_mask;
            const implicit: Bits = if (exponent == 0) 0 else 1 << fraction_bits;
            const mantissa = (bits & ((1 << fraction_bits) - 1)) | implicit;
            const shift = exponent -| 1;
            const term = @as(i128, mantissa) << @intCast(shift % width);
            self.bins[@intCast(shift / width)] += if (bits >> (@bitSizeOf(Bits) - 1) != 0) -term else term;
        }

        fn total(self: *const Self) Total {
            var result: Total = 0;
            for (self.bins, 0..) |bin, i| result += @as(Total, bin) << @intCast(i * width);
            return result;
        }

        fn rounded(value: Total) R {
            const part = roundedMagnitudeBits(@abs(value), fraction_bits + 1);
            // The implicit bit supplies the first exponent unit. When the
            // result is subnormal, shift is zero and there is no implicit bit.
            const magnitude = (@as(u64, part.shift) << fraction_bits) + part.high;
            const infinity: Bits = @bitCast(std.math.inf(R));
            const sign: Bits = if (value < 0) 1 << (@bitSizeOf(Bits) - 1) else 0;
            return @bitCast(sign | @as(Bits, @intCast(@min(magnitude, infinity))));
        }
    };
}

// Ordinary native transforms admit magnitudes through 2^400. A Hartley
// widened fallback also admits the entire finite binary64 range; its rare
// exact endpoints need bins through exponent 2046 and room for 2^20 terms.
const RealEndpointSum = ExactRealEndpointSum(f64, i1536, 30);
const FullHartleyEndpointSum = ExactRealEndpointSum(f64, i2176, 43);
const FloatHartleyEndpointSum = ExactRealEndpointSum(f32, i320, 6);

fn realEndpoints(input: []const f64) struct { dc: f64, nyquist: f64 } {
    var sums: [2]RealEndpointSum = .{ .{}, .{} };
    for (input, 0..) |x, j| sums[j & 1].add(x);
    const even = sums[0].total();
    const odd = sums[1].total();
    return .{ .dc = RealEndpointSum.rounded(even + odd), .nyquist = RealEndpointSum.rounded(even - odd) };
}

// A finite binary64 product is an integer times a power of two. The
// admitted input exponents and modulo-reduced cas weights fit this fixed
// binary-point accumulator, including up to 2^20 terms. Use it to round the
// short exact expansion or when that expansion exhausts its storage.
const HartleyIntegerSum = struct {
    const Signed = i1152;
    const Unsigned = u1152;
    const base_exponent = -600;
    const fraction_mask: u64 = (1 << 52) - 1;
    const exponent_mask: u64 = 0x7ff;
    total: Signed = 0,

    fn addProduct(self: *HartleyIntegerSum, x: f64, y: f64) bool {
        const xb: u64 = @bitCast(x);
        const yb: u64 = @bitCast(y);
        const xexp: i32 = @intCast((xb >> 52) & exponent_mask);
        const yexp: i32 = @intCast((yb >> 52) & exponent_mask);
        if (xb << 1 == 0 or yb << 1 == 0) return true;
        if (xexp == 0 or yexp == 0 or xexp == 2047 or yexp == 2047) return false;
        const xm = (xb & fraction_mask) | (1 << 52);
        const ym = (yb & fraction_mask) | (1 << 52);
        var product: u128 = @as(u128, xm) * ym;
        var shift = xexp + yexp - 2 * (1023 + 52) - base_exponent;
        if (shift < 0) {
            // An expansion component can have a small nominal exponent but
            // trailing significand zeros still make its product representable.
            const right: usize = @intCast(-shift);
            if (right >= 128 or right > @ctz(product)) return false;
            product >>= @intCast(right);
            shift = 0;
        }
        if (shift > @bitSizeOf(Signed) - 107) return false;
        const magnitude: Unsigned = @as(Unsigned, product) << @intCast(shift);
        const term: Signed = @intCast(magnitude);
        const signed = if ((xb ^ yb) >> 63 != 0) -term else term;
        const result = @addWithOverflow(self.total, signed);
        if (result[1] != 0) return false;
        self.total = result[0];
        return true;
    }

    fn rounded(self: HartleyIntegerSum) f64 {
        const magnitude = @abs(self.total);
        if (magnitude == 0) return 0;
        const part = roundedMagnitude(magnitude);
        const high = part.high;
        const shift = part.shift;
        // Round once to binary64, then apply an exactly representable power
        // of two. The admitted sum bounds keep the output normal.
        const exponent = @as(i32, @intCast(shift)) + base_exponent;
        const biased: u64 = @intCast(exponent + 1023);
        const scale: f64 = @bitCast(biased << 52);
        const result = @as(f64, @floatFromInt(high)) * scale;
        return if (self.total < 0) -result else result;
    }
};

// Error-free binary64 addition under the default FP controls tested before
// native dispatch. Keep a tiny expansion and reject rather than discard any
// nonzero residual that would exceed its storage.
const HartleyExactSum = struct {
    terms: [4]f64 = @splat(0),

    inline fn add(self: *HartleyExactSum, term: f64) bool {
        @setFloatMode(.strict);
        var carry = term;
        inline for (&self.terms) |*partial| {
            if (carry == 0) return true;
            const next = partial.* + carry;
            const b = next - partial.*;
            carry = (partial.* - (next - b)) + (carry - b);
            partial.* = next;
        }
        return carry == 0;
    }

    fn rounded(self: HartleyExactSum) ?f64 {
        var integer: HartleyIntegerSum = .{};
        for (self.terms) |term| {
            if (!integer.addProduct(term, 1)) return null;
        }
        return integer.rounded();
    }
};

fn tryExactHartleyElement(input: []const f64, origin: usize, stride: usize, weights: []const f64, k: usize) ?f64 {
    @setFloatMode(.strict);
    var total: HartleyExactSum = .{};
    var residue: usize = 0;
    for (0..weights.len) |j| {
        const x = input[origin + j * stride];
        const y = weights[residue];
        const high = x * y;
        const low = CompensatedFFT.productTail(x, y, high);
        if (!total.add(high) or !total.add(low)) return null;
        residue += k;
        if (residue >= weights.len) residue -= weights.len;
    }
    return total.rounded();
}

fn tryIntegerHartleyElement(input: []const f64, origin: usize, stride: usize, weights: []const f64, k: usize) ?f64 {
    var integer: HartleyIntegerSum = .{};
    var residue: usize = 0;
    for (0..weights.len) |j| {
        if (!integer.addProduct(input[origin + j * stride], weights[residue])) return null;
        residue += k;
        if (residue >= weights.len) residue -= weights.len;
    }
    return integer.rounded();
}

fn correctedHartleyElement(input: []const f64, origin: usize, stride: usize, weights: []const f64, k: usize) f64 {
    if (tryExactHartleyElement(input, origin, stride, weights, k)) |value| return value;
    // A short expansion may exhaust its storage when many separated
    // exponent bands cancel. Try exact integer accumulation directly.
    if (tryIntegerHartleyElement(input, origin, stride, weights, k)) |value| return value;
    var total: HartleyWideSum = .{};
    var residue: usize = 0;
    for (0..weights.len) |j| {
        total.add(@as(f128, input[origin + j * stride]) * weights[residue]);
        residue += k;
        if (residue >= weights.len) residue -= weights.len;
    }
    return total.rounded();
}

// Reuse the existing packed native Hartley axis for ordinary rank-one
// FFTW batches. Each tile is staged in the caller's existing borrowed
// workspace. Leave the input untouched until every output has been staged,
// including for overlapping or in-place input/output views.
fn tryNativeHartley(self: StridedRealPlan, input: []const f64, input_origin: usize, output: []f64, output_origin: usize, work: []WorkspaceScalar(NativeComplex), prefix: usize) bool {
    if (self.shape.len != 1 or self.kinds[0] != .hartley or self.batch_shape.len != 1) return false;
    const n = self.shape[0];
    const columns = self.batch_shape[0];
    if (n < 2 or n > (1 << 20) or self.input_batch_strides[0] != 1 or self.output_batch_strides[0] != 1) return false;
    if (self.input_strides[0] <= 0 or self.output_strides[0] <= 0) return false;
    const input_stride: usize = @intCast(self.input_strides[0]);
    const output_stride: usize = @intCast(self.output_strides[0]);
    if (input_stride < columns or output_stride < columns) return false;
    if (!@import("../numerics/floating_point.zig").defaultControls()) return false;

    const native = @import("native.zig");
    const axis = @import("hartley_axis.zig");
    const count = native.Plan(NativeComplex).tableLength(n) catch return false;
    // The original one-axis tensor borrow was four widened lines.
    // Keep its tile width/dispatch independent of the longer scalar FFT
    // workspace that is available when this specialized batch falls back.
    const legacy_end = prefix + 4 * n;
    if (work.len < legacy_end) return false;
    const scratch = std.mem.bytesAsSlice(NativeComplex, std.mem.sliceAsBytes(work[prefix..legacy_end]));
    const correction_count = (n + 1) / 2;
    if (scratch.len < count + 2 * n + correction_count) return false;
    const plan = native.Plan(NativeComplex).init(n, scratch[0..count]) catch return false;
    const lines = scratch[count .. scratch.len - correction_count];
    const correction_weights = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(scratch[scratch.len - correction_count ..]))[0..n];
    var correction_ready = false;
    const staging = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(work[0..prefix]))[0 .. n * columns];

    const tile_width = 64;
    var first: usize = 0;
    while (first < columns) {
        const width = @min(tile_width, columns - first);
        const tile = staging[first * n ..][0 .. n * width];
        var norm: [tile_width]f64 = @splat(0);
        var safe: [tile_width]bool = @splat(true);
        var constant_mask: u64 = if (width == tile_width) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(width)) - 1;
        const first_row = input[input_origin + first ..][0..width];
        for (0..n) |j| {
            const source = input[input_origin + j * input_stride + first ..][0..width];
            // Ordinary random columns cease being constant after a few
            // rows. Do not recheck them at every subsequent input element.
            if (j != 0) {
                var remaining = constant_mask;
                while (remaining != 0) {
                    const c: usize = @intCast(@ctz(remaining));
                    const bit = @as(u64, 1) << @intCast(c);
                    if (source[c] != first_row[c]) constant_mask &= ~bit;
                    remaining &= remaining - 1;
                }
            }
            for (source, 0..) |value, c| {
                const magnitude = @abs(value);
                if (!std.math.isFinite(value) or magnitude > 0x1p400 or (magnitude != 0 and magnitude < 0x1p-400)) {
                    safe[c] = false;
                    continue;
                }
                norm[c] += magnitude;
            }
        }

        // The packed complex FFT carries two independent real columns.
        // Normalize each column by its own L1 exponent before packing so
        // unrelated large and small columns cannot obscure one another.
        // These powers of two are exact, and exponent bounds above ensure
        // normalization and ordinary convolution remain within FP64 range.
        var scale: [tile_width]f64 = undefined;
        var restore: [tile_width]f64 = undefined;
        var any_safe = false;
        var constant: [tile_width]bool = @splat(false);
        for (0..width) |c| {
            constant[c] = safe[c] and (constant_mask & (@as(u64, 1) << @intCast(c))) != 0;
            // All finite ordinary constant columns, including mixed signed
            // zeros, have only a DC component. Keep them out of the packed
            // transform and the quadratic cancellation corrections.
            if (constant[c] or norm[c] == 0) safe[c] = false;
            if (!safe[c]) continue;
            const exponent = (@as(u64, @bitCast(norm[c])) >> 52) & 0x7ff;
            scale[c] = @bitCast((2046 - exponent) << 52);
            restore[c] = @bitCast(exponent << 52);
            norm[c] *= scale[c];
            any_safe = true;
        }
        if (any_safe) {
            for (0..n) |j| {
                const source = input[input_origin + j * input_stride + first ..][0..width];
                const dest = tile[j * width ..][0..width];
                for (dest, source, 0..) |*value, x, c| value.* = if (safe[c]) x * scale[c] else 0;
            }
            axis.run(tile, lines, plan.roots, width);
        }
        // Keep the legacy IEEE leaf for exceptional absolute ranges and
        // non-finite inputs. Ordinary columns may contain very small terms:
        // their native trial is acceptable unless an output approaches
        // cancellation. Correct those individual outputs in widened,
        // compensated arithmetic with reduced-phase weights. This avoids
        // spreading spurious axial residuals into subsequent Hartley axes.
        for (0..n) |k| for (tile[k * width ..][0..width], 0..) |*value, c| {
            const origin = input_origin + first + c;
            if (constant[c]) {
                // The widened zero-column sum starts at positive zero under
                // the required default FP controls. Keep that sign at DC
                // even when the original constant consists of negative zeros.
                value.* = if (k == 0 and first_row[c] != 0) @as(f64, @floatFromInt(n)) * first_row[c] else 0;
            } else if (!safe[c]) {
                value.* = widenedHartleyElement(input, origin, input_stride, n, k);
            } else if (std.math.isFinite(value.*) and @abs(value.*) >= norm[c] * 0x1p-40) {
                value.* *= restore[c];
            } else {
                if (!correction_ready) {
                    fillHartleyCorrectionWeights(correction_weights);
                    correction_ready = true;
                }
                value.* = correctedHartleyElement(input, origin, input_stride, correction_weights, k);
            }
        };
        first += width;
    }
    first = 0;
    while (first < columns) {
        const width = @min(tile_width, columns - first);
        const tile = staging[first * n ..][0 .. n * width];
        for (0..n) |k|
            @memcpy(output[output_origin + k * output_stride + first ..][0..width], tile[k * width ..][0..width]);
        first += width;
    }
    return true;
}

// The standard IEEE interface returns binary64 values. Ordinary transforms
// can use native arithmetic, but cache no plan or resource and never publish
// a trial until its magnitude and cancellation checks have succeeded.
const CosineInput = struct {
    largest: f64 = 0,
    smallest: f64 = std.math.inf(f64),
    norm: f64 = 0,
    symmetric: bool = true,
    antisymmetric: bool = true,
    constant: bool = true,

    fn inspect(input: []const f64) ?CosineInput {
        var info: CosineInput = .{};
        for (input, 0..) |value, j| {
            const magnitude = @abs(value);
            if (!std.math.isFinite(value) or magnitude > 0x1p400) return null;
            if (magnitude != 0) info.smallest = @min(info.smallest, magnitude);
            info.largest = @max(info.largest, magnitude);
            info.norm += magnitude;
            info.symmetric = info.symmetric and value == input[input.len - 1 - j];
            info.antisymmetric = info.antisymmetric and value == -input[input.len - 1 - j];
            info.constant = info.constant and value == input[0];
        }
        if (info.largest != 0 and (info.smallest < 0x1p-400 or info.smallest < info.largest * 0x1p-120)) return null;
        return info;
    }

    inline fn exactZero(info: CosineInput, k: usize) bool {
        return (info.symmetric and k % 2 == 1) or (info.antisymmetric and k % 2 == 0);
    }
};

fn tryNativeCosineII(input: []const f64, output: []f64, work: []WorkspaceScalar(NativeComplex), info: CosineInput) bool {
    const n = input.len;
    // Very small input components can dominate a cancelling coefficient.
    // Keep them in the compensated or widened stage instead.
    if (info.smallest < info.largest * 0x1p-48) return false;
    const m = n / 2;
    const scratch = std.mem.bytesAsSlice(NativeComplex, std.mem.sliceAsBytes(work));
    const packed_input = scratch[0..m];
    const data = scratch[m..][0..m];
    const roots = scratch[2 * m ..][0 .. m - 1];
    const candidate = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(scratch[3 * m - 1 ..]))[0..n];
    for (0..m / 2) |j| {
        packed_input[j] = .{ .re = input[4 * j], .im = input[4 * j + 2] };
        packed_input[m - 1 - j] = .{ .re = input[4 * j + 3], .im = input[4 * j + 1] };
    }
    const native = @import("native.zig");
    const plan = native.Plan(NativeComplex).init(m, roots) catch return false;
    native.run(NativeComplex, .forward, packed_input, data, plan.roots);

    // A half-length Fourier transform of the reordered real input.
    // One phase projection gives both DCT modes k and n-k.
    candidate[0] = 2 * (data[0].re + data[0].im);
    candidate[m] = @sqrt(@as(f64, 2)) * (data[0].re - data[0].im);
    for (1..m) |k| {
        const a = data[k];
        const b = data[m - k];
        const even: NativeComplex = .{ .re = (a.re + b.re) * 0.5, .im = (a.im - b.im) * 0.5 };
        const odd: NativeComplex = .{ .re = (a.im + b.im) * 0.5, .im = (b.re - a.re) * 0.5 };
        const shifted = nativeProduct(nativePhase(k, n, .forward), odd);
        const real = even.re + shifted.re;
        const imag = even.im + shifted.im;
        const rotation = nativePhase(k, 4 * n, .forward);
        candidate[k] = 2 * @mulAdd(f64, real, rotation.re, -imag * rotation.im);
        candidate[n - k] = 2 * @mulAdd(f64, -real, rotation.im, -imag * rotation.re);
    }
    const floor = info.norm * native_component_floor;
    for (candidate, 0..) |*value, k| {
        if (info.exactZero(k)) {
            value.* = 0;
        } else if (!std.math.isFinite(value.*) or @abs(value.*) < floor) return false;
    }
    // These two frequencies have exact signed weights up to a common
    // scale. Retain compensated widened summation at those boundaries.
    var dc: HartleyWideSum = .{};
    var midpoint: HartleyWideSum = .{};
    for (input, 0..) |x, j| {
        dc.add(x);
        midpoint.add(if (j % 4 == 0 or j % 4 == 3) x else -x);
    }
    candidate[0] = if (info.exactZero(0)) 0 else @floatCast(2 * (dc.sum + dc.correction));
    candidate[m] = if (info.exactZero(m)) 0 else @floatCast((midpoint.sum + midpoint.correction) * @sqrt(@as(f128, 2)));
    for ([_]usize{ 0, m }) |k| {
        if (!info.exactZero(k) and @abs(candidate[k]) < floor) return false;
    }
    @memcpy(output, candidate);
    return true;
}

// The same half-length packing used by the native transform; compensated
// components and anchors preserve the deeply cancelling spectral tail.
fn tryCompensatedCosineII(input: []const f64, output: []f64, work: []WorkspaceScalar(NativeComplex), info: CosineInput) bool {
    const F = CompensatedFFT;
    const n = input.len;
    comptime {
        std.debug.assert(@sizeOf(F.Complex) == @sizeOf(WorkspaceScalar(NativeComplex)));
        std.debug.assert(@alignOf(F.Complex) <= @alignOf(WorkspaceScalar(NativeComplex)));
    }
    const m = n / 2;
    const scratch = std.mem.bytesAsSlice(F.Complex, std.mem.sliceAsBytes(work));
    const data = scratch[0..m];
    const candidate = std.mem.bytesAsSlice(F.Scalar, std.mem.sliceAsBytes(scratch[m..]))[0..n];
    for (0..m / 2) |j| {
        data[j] = .{ .re = .{ .hi = input[4 * j] }, .im = .{ .hi = input[4 * j + 2] } };
        data[m - 1 - j] = .{ .re = .{ .hi = input[4 * j + 3] }, .im = .{ .hi = input[4 * j + 1] } };
    }
    F.radix(data, compensatedRoot);
    candidate[0] = F.scalarAdd(data[0].re, data[0].im);
    candidate[m] = F.product(F.scalarSub(data[0].re, data[0].im), F.fromWide(@sqrt(@as(f128, 0.5))));
    const step = compensatedRoot(1, n);
    const rotation_step = compensatedRoot(1, 4 * n);
    const quarter = compensatedRoot(1, 8);
    const block_len = 64;
    var first: usize = 1;
    while (first <= m / 2) : (first += block_len) {
        const span = @min(block_len, m / 2 + 1 - first);
        var root = compensatedRoot(first, n);
        var rotation = compensatedRoot(first, 4 * n);
        for (first..first + span) |k| {
            const values = F.pairedReal(data, k, root);
            const pair = F.projectDct(values[0], rotation);
            candidate[k] = pair[0];
            candidate[n - k] = pair[1];
            if (k != m / 2) {
                const other_rotation = F.complexProduct(quarter, .{ .re = rotation.re, .im = F.neg(rotation.im) });
                const other_pair = F.projectDct(values[1], other_rotation);
                candidate[m - k] = other_pair[0];
                candidate[m + k] = other_pair[1];
            }
            root = F.complexProduct(root, step);
            rotation = F.complexProduct(rotation, rotation_step);
        }
    }
    // The compensated butterflies retain more than binary64 precision, but
    // less than binary128. Use the widened path for deeper cancellation.
    const cancellation_floor = info.norm * 0x1p-80;
    for (candidate, 0..) |*value, k| {
        const y = if (info.exactZero(k)) 0 else 2 * (value.hi + value.lo);
        if (!std.math.isFinite(y) or (!info.exactZero(k) and @abs(y) < cancellation_floor)) return false;
        value.hi = y;
    }
    for (output, candidate) |*y, d| y.* = d.hi;
    return true;
}

fn tryIeeeCosineII(input: []const f64, output: []f64, work: []WorkspaceScalar(NativeComplex)) bool {
    const n = input.len;
    if (n < 16 or n > (1 << 20) or !powerOfTwo(n)) return false;
    if (!@import("../numerics/floating_point.zig").defaultWideControls()) return false;
    const info = CosineInput.inspect(input) orelse return false;
    if (info.largest == 0) return false; // Retain the original IEEE zero signs.
    if (info.constant) {
        const dc: f64 = @floatCast(2 * @as(f128, @floatFromInt(n)) * input[0]);
        @memset(output, 0);
        output[0] = dc;
        return true;
    }
    if (tryNativeCosineII(input, output, work, info)) return true;
    return tryCompensatedCosineII(input, output, work, info);
}

// DCT-II from an n-point DFT of the even-indexed samples followed by
// the odd-indexed samples in reverse order. The phase projection restores
// the midpoint cosine basis: 2 Re(DFT(v)[k] exp(-pi*i*k/(2*n))).
// The caller's existing n-element widened work is sufficient.
fn wideCosineII(comptime C: type, input: []const complex.scalar.Real(C), work: []WorkspaceScalar(C)) bool {
    const n = input.len;
    if (!std.math.isPowerOfTwo(n) or n > (1 << 20)) return false;
    for (input) |x| if (!std.math.isFinite(x)) return false;
    for (0..n / 2) |j| {
        work[j] = .{ .re = input[2 * j], .im = 0 };
        work[n - 1 - j] = .{ .re = input[2 * j + 1], .im = 0 };
    }
    if (n == 1) work[0] = .{ .re = input[0], .im = 0 };
    radixPhase(C, work, .forward, .rational, &.{});
    for (work, 0..) |*value, k| {
        const rotation = wideRationalPhase(C, k, 4 * n, .forward);
        value.re = 2 * (value.re * rotation.re - value.im * rotation.im);
    }
    return true;
}

// Keep the short direct leaves (including the existing packed Hartley
// axis) and bound all integer phase arithmetic and native FFT workspace.
const hartley_fft_min: usize = 64;
const hartley_fft_max: usize = 1 << 20;

fn longHartley(n: usize) bool {
    return n >= hartley_fft_min and n <= hartley_fft_max;
}

fn hartleyFftLength(n: usize) usize {
    return if (n % 2 == 0) n / 2 else n;
}

fn hartleyWorkspaceLength(n: usize, comptime C: type) Error!usize {
    const wide = try (ComplexPlan{ .length = n, .direction = .forward }).workspaceLength(C);
    if (C != NativeComplex) return wide;
    const length = hartleyFftLength(n);
    const m = try nativePadding(length);
    // Native input plus the same explicit convolution scratch used by the
    // complex trial. For smooth axes, the trial needs a destination and roots.
    const native_count = if (m == 0) 3 * length - 1 else 4 * m + 2 * length;
    const native_wide = (native_count + 1) / 2;
    const count = @max(wide, native_wide);
    _ = try storage.byteLength(count, @sizeOf(WorkspaceScalar(C)));
    return count;
}

const HartleyAdmission = struct {
    norm: f64 = 0,
    largest: f64 = 0,
    smallest: f64 = std.math.inf(f64),
    constant: bool = true,

    fn inspect(input: []const f64) ?HartleyAdmission {
        const lanes = @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 2));
        const V = @Vector(lanes, f64);
        const upper: V = @splat(0x1p400);
        const lower: V = @splat(0x1p-400);
        const zero: V = @splat(0);
        const infinity: V = @splat(std.math.inf(f64));
        const first: V = @splat(input[0]);
        var sums: [4]V = @splat(zero);
        var maxima: V = zero;
        var minima: V = infinity;
        var a: HartleyAdmission = .{};
        var i: usize = 0;
        while (i + 4 * lanes <= input.len) : (i += 4 * lanes) {
            inline for (0..4) |group| {
                const values: V = input[i + group * lanes ..][0..lanes].*;
                const magnitude = @abs(values);
                const is_zero = magnitude == zero;
                // A NaN or infinite lane fails the finite upper bound.
                if (!@reduce(.And, (magnitude <= upper) & (is_zero | (magnitude >= lower)))) return null;
                sums[group] += magnitude;
                maxima = @max(maxima, magnitude);
                minima = @min(minima, @select(f64, is_zero, infinity, magnitude));
                a.constant = a.constant and @reduce(.And, values == first);
            }
        }
        a.norm = @reduce(.Add, (sums[0] + sums[1]) + (sums[2] + sums[3]));
        a.largest = @reduce(.Max, maxima);
        a.smallest = @reduce(.Min, minima);
        for (input[i..]) |x| {
            const magnitude = @abs(x);
            if (!std.math.isFinite(x) or magnitude > 0x1p400 or (magnitude != 0 and magnitude < 0x1p-400)) return null;
            a.norm += magnitude;
            a.largest = @max(a.largest, magnitude);
            if (magnitude != 0) a.smallest = @min(a.smallest, magnitude);
            a.constant = a.constant and x == input[0];
        }
        return a;
    }
};

fn hartleyAxial(n: usize, k: usize) bool {
    return k == 0 or (n % 2 == 0 and k == n / 2) or (n % 4 == 0 and (k == n / 4 or k == 3 * (n / 4)));
}

// Exact signed weights at these four frequencies can be accumulated with
// the same fixed-bin binary64 sum used by the ordinary complex transforms.
// A common exact integer scale is enough for ordinary exponent bands.
// 53 significand bits + at most 48 exponent bits + 20 terms' count bits
// fit a signed i128, including the four-way reduction.
fn hartleySmallTerm(x: f64, origin: u64) i128 {
    if (x == 0) return 0;
    const bits: u64 = @bitCast(x);
    const exponent = (bits >> 52) & 0x7ff;
    const mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    // The caller admits an exponent span of at most 48 bits.
    const shift: u6 = @intCast(exponent - origin);
    // Split the 128-bit shift explicitly. The upper limb shift is
    // (64 - shift), including the all-zero upper limb at shift zero.
    const high = (mantissa >> 1) >> ~shift;
    const term: i128 = @intCast((@as(u128, high) << 64) | (mantissa << shift));
    return if (bits >> 63 != 0) -term else term;
}

fn hartleyRoundSmall(value: i128, origin: u64) f64 {
    const part = roundedMagnitude(@abs(value));
    // Admission bounds are ordinary binary64 magnitudes. The scale
    // 2^(origin-1075 + shift) is itself normal and exactly representable.
    const exponent = @as(i32, @intCast(origin)) - 52 + @as(i32, @intCast(part.shift));
    const scale: f64 = @bitCast(@as(u64, @intCast(exponent)) << 52);
    const rounded = @as(f64, @floatFromInt(part.high)) * scale;
    return if (value < 0) -rounded else rounded;
}

fn hartleyEndpoints(input: []const f64, admission: HartleyAdmission) [4]f64 {
    const low = (@as(u64, @bitCast(admission.smallest)) >> 52) & 0x7ff;
    const high = (@as(u64, @bitCast(admission.largest)) >> 52) & 0x7ff;
    if (admission.largest == 0) return @splat(0);
    if (high - low <= 48) {
        var sums: [4]i128 = @splat(0);
        var j: usize = 0;
        while (j + 4 <= input.len) : (j += 4) {
            inline for (0..4) |k| sums[k] += hartleySmallTerm(input[j + k], low);
        }
        for (input[j..], 0..) |x, k| sums[k] += hartleySmallTerm(x, low);
        const a = sums[0];
        const b = sums[1];
        const c = sums[2];
        const d = sums[3];
        return .{
            hartleyRoundSmall(a + b + c + d, low),
            hartleyRoundSmall(a - b + c - d, low),
            hartleyRoundSmall(a + b - c - d, low),
            hartleyRoundSmall(a - b - c + d, low),
        };
    }
    return hartleyWideEndpoints(RealEndpointSum, input);
}

// Keep the large fixed-bin accumulators out of the ordinary-band stack.
noinline fn hartleyWideEndpoints(comptime Sum: type, input: []const Sum.Scalar) [4]Sum.Scalar {
    var parts: [4]Sum = .{ .{}, .{}, .{}, .{} };
    for (input, 0..) |x, j| parts[j & 3].add(x);
    const a = parts[0].total();
    const b = parts[1].total();
    const c = parts[2].total();
    const d = parts[3].total();
    return .{
        Sum.rounded(a + b + c + d),
        Sum.rounded(a - b + c - d),
        Sum.rounded(a + b - c - d),
        Sum.rounded(a - b - c + d),
    };
}

fn tryIeeeHartley(input: []const f64, output: []f64, work: []WorkspaceScalar(NativeComplex), prepared: ?[]const NativeComplex) Error!bool {
    if (!@import("../numerics/floating_point.zig").defaultControls()) return false;
    const info = HartleyAdmission.inspect(input) orelse return false;
    const n = input.len;
    if (info.constant) {
        const first = input[0];
        const dc: f64 = if (first == 0) 0 else @as(f64, @floatFromInt(n)) * first;
        @memset(output, 0);
        output[0] = dc;
        return true;
    }
    const scratch = std.mem.bytesAsSlice(NativeComplex, std.mem.sliceAsBytes(work));
    const length = hartleyFftLength(n);
    const packed_input = scratch[0..length];
    const even_length = length != n;
    if (even_length) {
        for (packed_input, 0..) |*z, j| z.* = .{ .re = input[2 * j], .im = input[2 * j + 1] };
    } else {
        for (packed_input, input) |*z, x| z.* = .{ .re = x, .im = 0 };
    }
    const projections = if (even_length) (length + 1) / 2 else 0;
    const fft_phases = if (prepared) |table| table[0 .. table.len - projections] else null;
    const spectrum = try nativeTransform(packed_input, .forward, scratch[length..], fft_phases);
    // The input staging is dead. It holds every real Hartley output, while
    // the complex result remains disjoint until the paired frequencies
    // have been projected.
    const candidate = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(packed_input))[0..n];
    if (even_length) {
        candidate[0] = spectrum[0].re + spectrum[0].im;
        candidate[length] = spectrum[0].re - spectrum[0].im;
        const rotations = if (prepared) |table| table[table.len - projections ..] else null;
        // X[k]=E+W*O and X[k+length]=E-W*O. Their conjugates give
        // the other two frequencies. Admission keeps all packed values
        // well below overflow, so the ordinary half-sums are safe.
        for (1..projections) |k| {
            const a = spectrum[k];
            const b = spectrum[length - k];
            const e: NativeComplex = .{ .re = (a.re + b.re) * 0.5, .im = (a.im - b.im) * 0.5 };
            const o: NativeComplex = .{ .re = (a.im + b.im) * 0.5, .im = (b.re - a.re) * 0.5 };
            const shifted = nativeProduct(if (rotations) |roots| roots[k] else nativePhase(k, n, .forward), o);
            const plus_real = e.re + shifted.re;
            const plus_imag = e.im + shifted.im;
            const minus_real = e.re - shifted.re;
            const minus_imag = e.im - shifted.im;
            candidate[k] = plus_real - plus_imag;
            candidate[n - k] = plus_real + plus_imag;
            candidate[length - k] = minus_real + minus_imag;
            candidate[length + k] = minus_real - minus_imag;
        }
        if (length % 2 == 0) {
            // Both exact quarter-period sums are replaced below.
            candidate[length / 2] = 0;
            candidate[3 * (length / 2)] = 0;
        }
    } else {
        candidate[0] = spectrum[0].re;
        for (1..(n + 1) / 2) |k| {
            const z = spectrum[k];
            candidate[k] = z.re - z.im;
            candidate[n - k] = z.re + z.im;
        }
    }
    const floor = info.norm * 0x1p-40;
    const lanes = @max(2, @min(8, std.simd.suggestVectorLength(f64) orelse 2));
    const V = @Vector(lanes, f64);
    const threshold: V = @splat(floor);
    const maximum: V = @splat(std.math.floatMax(f64));
    var small: @Vector(lanes, usize) = @splat(0);
    var scan: usize = 0;
    while (scan + lanes <= n) : (scan += lanes) {
        const values: V = candidate[scan..][0..lanes].*;
        const magnitude = @abs(values);
        if (!@reduce(.And, magnitude <= maximum)) return false;
        small += @intFromBool(magnitude < threshold);
    }
    var corrections: usize = @reduce(.Add, small);
    for (candidate[scan..]) |h| {
        if (!std.math.isFinite(h)) return false;
        corrections += @intFromBool(@abs(h) < floor);
    }
    // The four exact endpoints are accumulated separately regardless of
    // whether their provisional native FFT output falls below the floor.
    corrections -= @intFromBool(@abs(candidate[0]) < floor);
    if (even_length) corrections -= @intFromBool(@abs(candidate[length]) < floor);
    if (n % 4 == 0) {
        corrections -= @intFromBool(@abs(candidate[n / 4]) < floor);
        corrections -= @intFromBool(@abs(candidate[3 * (n / 4)]) < floor);
    }
    // Most finite lines have no near-cancelling bins. For dense cancellation
    // at an ordinary dynamic range a widened O(n log n) transform is more
    // efficient than many independent sums. The highly graded case retains
    // the existing exact-weight correction to preserve isolated tiny terms.
    if (corrections > 16 and info.smallest >= info.largest * 0x1p-80) return false;
    if (corrections != 0) {
        // The complex FFT result is now dead and stores reduced cas weights.
        const weights = std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(spectrum))[0..n];
        fillHartleyCorrectionWeights(weights);
        for (candidate, 0..) |*h, k| {
            if (!hartleyAxial(n, k) and @abs(h.*) < floor)
                h.* = correctedHartleyElement(input, 0, 1, weights, k);
        }
    }
    const endpoints = hartleyEndpoints(input, info);
    candidate[0] = endpoints[0];
    if (even_length) candidate[length] = endpoints[1];
    if (n % 4 == 0) {
        candidate[n / 4] = endpoints[2];
        candidate[3 * (n / 4)] = endpoints[3];
    }
    @memcpy(output, candidate);
    return true;
}

// A reduced cas weight is at most sqrt(2), and a nonzero weight at one
// of at most 2^20 rational phases has magnitude greater than 2^-22. In the
// rare overflow-borderline case, accumulate the binary products exactly so
// rounding the widened sum cannot change a finite destination into infinity.
// The integer scale leaves room for the full input range and 2^20 terms.
fn OverflowHartleySum(comptime C: type) type {
    const R = complex.scalar.Real(C);
    const W = complex.Wide(C);
    return struct {
        const Self = @This();
        const XBits = if (R == f64) u64 else u32;
        const WBits = if (R == f64) u128 else u64;
        const Product = if (R == f64) u192 else u128;
        const Signed = if (R == f64) i2432 else i448;
        const Unsigned = if (R == f64) u2432 else u448;
        const x_fraction = if (R == f64) 52 else 23;
        const w_fraction = if (R == f64) 112 else 52;
        const x_bias = if (R == f64) 1023 else 127;
        const w_bias = if (R == f64) 16383 else 1023;
        const x_mask = if (R == f64) 0x7ff else 0xff;
        const w_mask = if (R == f64) 0x7fff else 0x7ff;
        const base: i32 = if (R == f64) -1300 else -256;
        const min_shift: usize = @intCast(1 - @as(i32, x_bias) - @as(i32, x_fraction) - base);
        total: Signed = 0,

        fn add(self: *Self, x: R, w: W) bool {
            if (x == 0 or w == 0) return true;
            const xb: XBits = @bitCast(x);
            const wb: WBits = @bitCast(w);
            const xe: i32 = @intCast((xb >> x_fraction) & x_mask);
            const we: i32 = @intCast((wb >> w_fraction) & w_mask);
            const xm = (xb & ((1 << x_fraction) - 1)) | @as(XBits, if (xe == 0) 0 else 1 << x_fraction);
            const wm = (wb & ((1 << w_fraction) - 1)) | @as(WBits, if (we == 0) 0 else 1 << w_fraction);
            const offset: i32 = x_bias + w_bias + x_fraction + w_fraction + base;
            const shift = @as(i32, @max(xe, 1)) + @as(i32, @max(we, 1)) - offset;
            if (shift < 0 or shift > @bitSizeOf(Signed) - x_fraction - w_fraction - 3) return false;
            const product = @as(Product, xm) * wm;
            const magnitude: Unsigned = @as(Unsigned, product) << @intCast(shift);
            const term: Signed = @intCast(magnitude);
            const negative = (xb >> (@bitSizeOf(XBits) - 1) != 0) != (wb >> (@bitSizeOf(WBits) - 1) != 0);
            self.total += if (negative) -term else term;
            return true;
        }

        fn rounded(self: Self) R {
            const part = roundedMagnitudeAtLeast(@abs(self.total), x_fraction + 1, min_shift);
            const magnitude = (@as(u64, part.shift - min_shift) << x_fraction) + part.high;
            const infinity: XBits = @bitCast(std.math.inf(R));
            const sign: XBits = if (self.total < 0) 1 << (@bitSizeOf(XBits) - 1) else 0;
            return @bitCast(sign | @as(XBits, @intCast(@min(magnitude, infinity))));
        }
    };
}

// Use accurate reduced phases for rare full-range inputs that threaten
// overflow. Reuse the imaginary members of the output scratch for a single
// phase table. Exact axial coefficients and exact rounding near the finite
// boundary are independent of FFT roundoff or destination double rounding.
fn overflowHartley(comptime C: type, input: []const complex.scalar.Real(C), data: []WorkspaceScalar(C)) void {
    const R = complex.scalar.Real(C);
    const W = complex.Wide(C);
    const n = input.len;
    const limit = if (n % 2 == 0) n / 2 else n;
    for (0..limit) |r| {
        const root = wideRationalPhase(C, r, n, .backward);
        const weight = if (8 * r == 3 * n or 8 * r == 7 * n) 0 else root.re + root.im;
        data[r].im = weight;
        if (n % 2 == 0) data[r + limit].im = -weight;
    }
    const midpoint = @as(W, std.math.floatMax(R)) + (if (R == f64) 0x1p970 else 0x1p103);
    // Wide phase and sum roundoff in at most 2^20 terms is comfortably
    // below this band. Re-evaluate it with exact products and one rounding.
    const guard = midpoint * (if (R == f64) 0x1p-86 else 0x1p-26);
    for (0..n) |k| {
        var sum: W = 0;
        var correction: W = 0;
        var axial = true;
        var residue: usize = 0;
        for (input) |x| {
            const weight = data[residue].im;
            const term = @as(W, x) * weight;
            const next = sum + term;
            correction += if (@abs(sum) >= @abs(term)) (sum - next) + term else (term - next) + sum;
            sum = next;
            axial = axial and (x == 0 or weight == 0 or @abs(weight) == 1);
            residue += k;
            if (residue >= n) residue -= n;
        }
        const estimate = sum + correction;
        data[k].re = estimate;
        if (axial) {
            // Exact signed sums independently preserve all exponent bands,
            // including non-endpoint bins with only signed axial weights.
            const Sum = if (R == f64) FullHartleyEndpointSum else FloatHartleyEndpointSum;
            var exact: Sum = .{};
            residue = 0;
            for (input) |x| {
                const weight = data[residue].im;
                if (weight == 1) exact.add(x) else if (weight == -1) exact.add(-x);
                residue += k;
                if (residue >= n) residue -= n;
            }
            data[k].re = Sum.rounded(exact.total());
            continue;
        }
        if (@abs(@abs(estimate) - midpoint) > guard) continue;
        var exact: OverflowHartleySum(C) = .{};
        residue = 0;
        for (input) |x| {
            if (!exact.add(x, data[residue].im)) break;
            residue += k;
            if (residue >= n) residue -= n;
        } else {
            data[k].re = exact.rounded();
        }
    }
}

fn wideHartley(comptime C: type, input: []const complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!bool {
    const R = complex.scalar.Real(C);
    const n = input.len;
    var constant = true;
    var largest: R = 0;
    for (input) |x| {
        if (!std.math.isFinite(x)) return false;
        constant = constant and x == input[0];
        largest = @max(largest, @abs(x));
    }
    const data = work[0..n];
    if (constant) {
        @memset(data, .{ .re = 0, .im = 0 });
        if (input[0] != 0) data[0].re = @as(complex.Wide(C), @floatFromInt(n)) * input[0];
        return true;
    }
    // FFT roundoff near the destination overflow limit can turn a
    // just-finite frequency into infinity. Keep a rare direct reduced path.
    const near_overflow = largest > std.math.floatMax(R) / @as(R, @floatFromInt(2 * n));
    if (near_overflow) {
        if (!@import("../numerics/floating_point.zig").defaultControls()) return false;
        overflowHartley(C, input, data);
    } else {
        for (data, input) |*z, x| z.* = .{ .re = x, .im = 0 };
        var fft: LineTransform(C) = .{ .direction = .forward, .scratch = work[n..] };
        try fft.selectLength(n);
        fft.executeRational(data);
        for (data) |*z| z.re -= z.im;
    }
    if (@import("../numerics/floating_point.zig").defaultControls()) {
        const endpoints = if (C == NativeComplex)
            if (HartleyAdmission.inspect(input)) |info|
                hartleyEndpoints(input, info)
            else
                hartleyWideEndpoints(FullHartleyEndpointSum, input)
        else
            hartleyWideEndpoints(FloatHartleyEndpointSum, input);
        data[0].re = endpoints[0];
        if (n % 2 == 0) data[n / 2].re = endpoints[1];
        if (n % 4 == 0) {
            data[n / 4].re = endpoints[2];
            data[3 * (n / 4)].re = endpoints[3];
        }
    }
    return true;
}

/// Execute the immutable phase table borrowed by a 1D FFTW Hartley plan.
pub fn executePreparedHartley(plan: RealTransformPlan, input: []const f64, output: []f64, work: []WorkspaceScalar(NativeComplex), phases: []const NativeComplex) Error!void {
    const size = try hartleyPhaseStorage(plan);
    if (phases.len == 0 or phases.len != size.retained) return error.BufferTooSmall;
    try noOverlap(NativeComplex, phases, f64, input);
    try noOverlap(NativeComplex, phases, f64, output);
    try noOverlap(NativeComplex, phases, WorkspaceScalar(NativeComplex), work);
    return plan.executeImpl(NativeComplex, input, output, work, .ieee, phases);
}

pub fn hartleyPhaseStorage(plan: RealTransformPlan) Error!PhaseStorage {
    const fft_plan = plan.hartleyPhasePlan() orelse return .{};
    const size = try phaseStorage(fft_plan);
    const extra = if (fft_plan.length != plan.length) (fft_plan.length + 1) / 2 else 0;
    return .{ .retained = size.retained + extra, .temporary = size.temporary };
}

pub fn fillHartleyPhases(plan: RealTransformPlan, phases: []NativeComplex, work: []NativeComplex) Error!void {
    const fft_plan = plan.hartleyPhasePlan() orelse return error.InvalidLength;
    const size = try hartleyPhaseStorage(plan);
    if (phases.len != size.retained or work.len != size.temporary) return error.BufferTooSmall;
    try noOverlap(NativeComplex, phases, NativeComplex, work);
    const base = (try phaseStorage(fft_plan)).retained;
    try fillPhases(fft_plan, phases[0..base], work);
    // A packed real transform also needs W_n[k] for its final projection.
    for (phases[base..], 0..) |*root, k| root.* = nativePhase(k, plan.length, .forward);
}

pub const RealTransformPlan = struct {
    length: usize,
    transform_kind: RealTransform,
    pub fn init(length: usize, kind: RealTransform) Error!RealTransformPlan {
        if (length == 0) return error.InvalidLength;
        const p = RealTransformPlan{ .length = length, .transform_kind = kind };
        _ = try p.logicalLength();
        if (kind == .cosine_i) _ = try CosinePlan.init(length);
        return p;
    }
    pub fn logicalLength(self: RealTransformPlan) Error!usize {
        return switch (self.transform_kind) {
            .halfcomplex_forward, .halfcomplex_backward, .hartley => self.length,
            .cosine_i => if (self.length < 2) error.InvalidLength else std.math.mul(usize, self.length - 1, 2) catch error.SizeOverflow,
            .sine_i => std.math.mul(usize, std.math.add(usize, self.length, 1) catch return error.SizeOverflow, 2) catch error.SizeOverflow,
            else => std.math.mul(usize, self.length, 2) catch error.SizeOverflow,
        };
    }
    pub fn hartleyPhasePlan(self: RealTransformPlan) ?ComplexPlan {
        if (self.transform_kind != .hartley or !longHartley(self.length)) return null;
        return .{ .length = hartleyFftLength(self.length), .direction = .forward };
    }
    pub fn workspaceLength(self: RealTransformPlan, comptime C: type) Error!usize {
        if (self.transform_kind == .cosine_i) return (try CosinePlan.init(self.length)).workspaceLength(C);
        if (self.transform_kind == .hartley and longHartley(self.length)) return hartleyWorkspaceLength(self.length, C);
        _ = try storage.byteLength(self.length, @sizeOf(WorkspaceScalar(C)));
        return self.length;
    }
    pub fn execute(self: RealTransformPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []complex.scalar.Real(C), work: []WorkspaceScalar(C)) Error!void {
        return self.executePolicy(C, input, output, work, .checked);
    }
    pub fn executePolicy(self: RealTransformPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []complex.scalar.Real(C), work: []WorkspaceScalar(C), comptime policy: ValuePolicy) Error!void {
        return self.executeImpl(C, input, output, work, policy, null);
    }
    fn executeImpl(self: RealTransformPlan, comptime C: type, input: []const complex.scalar.Real(C), output: []complex.scalar.Real(C), work: []WorkspaceScalar(C), comptime policy: ValuePolicy, prepared: ?[]const NativeComplex) Error!void {
        if (self.transform_kind == .cosine_i) return (try CosinePlan.init(self.length)).executePolicy(C, input, output, work, policy);
        const R = complex.scalar.Real(C);
        const n = self.length;
        _ = try self.logicalLength();
        const used = try self.workspaceLength(C);
        if (n == 0) return error.InvalidLength;
        if (input.len < n or output.len < n or work.len < used) return error.BufferTooSmall;
        const ir = try byteRange(R, input[0..n]);
        const out_range = try byteRange(R, output[0..n]);
        if (storage.overlaps(ir, out_range) and (ir.start != out_range.start or ir.end != out_range.end)) return error.AliasingNotAllowed;
        try noOverlap(R, input[0..n], WorkspaceScalar(C), work[0..used]);
        try noOverlap(R, output[0..n], WorkspaceScalar(C), work[0..used]);
        if (comptime policy == .checked) for (input[0..n]) |x| if (!std.math.isFinite(x)) return error.NonFiniteInput;
        if (comptime C == NativeComplex and policy == .ieee) {
            if (self.transform_kind == .cosine_ii and tryIeeeCosineII(input[0..n], output[0..n], work[0..n])) return;
            if (self.transform_kind == .hartley and longHartley(n) and try tryIeeeHartley(input[0..n], output[0..n], work[0..used], prepared)) return;
        }
        if (self.transform_kind == .hartley and longHartley(n) and
            (policy == .checked or @import("../numerics/floating_point.zig").defaultControls()) and
            try wideHartley(C, input[0..n], work[0..used]))
        {
            if (comptime policy == .checked) for (work[0..n]) |x| if (!std.math.isFinite(@as(R, @floatCast(x.re)))) return error.NonFiniteResult;
            for (output[0..n], work[0..n]) |*out, x| out.* = @floatCast(x.re);
            return;
        }
        if (self.transform_kind == .cosine_ii and wideCosineII(C, input[0..n], work[0..n])) {
            if (comptime policy == .checked) for (work[0..n]) |x| if (!std.math.isFinite(@as(R, @floatCast(x.re)))) return error.NonFiniteResult;
            for (output[0..n], work[0..n]) |*out, x| out.* = @floatCast(x.re);
            return;
        }
        const nf: f64 = @floatFromInt(n);
        for (0..n) |k| {
            const kf: f64 = @floatFromInt(k);
            var sum: complex.Wide(C) = 0;
            switch (self.transform_kind) {
                .halfcomplex_backward => {
                    sum = input[0];
                    if (n % 2 == 0) sum += @as(complex.Wide(C), input[n / 2]) * @as(f64, if (k % 2 == 0) 1 else -1);
                    for (1..(n + 1) / 2) |j| {
                        const angle = 2 * std.math.pi * kf * @as(f64, @floatFromInt(j)) / nf;
                        sum += 2 * (@as(complex.Wide(C), input[j]) * @cos(angle) - @as(complex.Wide(C), input[n - j]) * @sin(angle));
                    }
                },
                else => for (input[0..n], 0..) |x, j| {
                    const jf: f64 = @floatFromInt(j);
                    const weight: f64 = switch (self.transform_kind) {
                        .halfcomplex_forward => if (k <= n / 2) @cos(2 * std.math.pi * jf * kf / nf) else -@sin(2 * std.math.pi * jf * @as(f64, @floatFromInt(n - k)) / nf),
                        .hartley => hartleyWeight(jf, kf, nf),
                        .cosine_iii => if (j == 0) 1 else 2 * @cos(std.math.pi * jf * (kf + 0.5) / nf),
                        .cosine_ii => 2 * @cos(std.math.pi * (jf + 0.5) * kf / nf),
                        .cosine_iv => 2 * @cos(std.math.pi * (jf + 0.5) * (kf + 0.5) / nf),
                        .sine_i => 2 * @sin(std.math.pi * (jf + 1) * (kf + 1) / (nf + 1)),
                        .sine_iii => if (j == n - 1) (if (k % 2 == 0) 1 else -1) else 2 * @sin(std.math.pi * (jf + 1) * (kf + 0.5) / nf),
                        .sine_ii => 2 * @sin(std.math.pi * (jf + 0.5) * (kf + 1) / nf),
                        .sine_iv => 2 * @sin(std.math.pi * (jf + 0.5) * (kf + 0.5) / nf),
                        else => unreachable,
                    };
                    sum += @as(complex.Wide(C), x) * weight;
                },
            }
            work[k] = .{ .re = sum, .im = 0 };
        }
        if (comptime policy == .checked) for (work[0..n]) |x| if (!std.math.isFinite(@as(R, @floatCast(x.re)))) return error.NonFiniteResult;
        for (output[0..n], work[0..n]) |*out, x| out.* = @floatCast(x.re);
    }
};
