// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Row-major, native-precision tensor FFTs. The contiguous final axis is
//! transformed directly and reduced first for real input. Two adjacent rows
//! can share a complex FFT. Other axes operate on that smaller spectrum.
const std = @import("std");
const complex = @import("../numerics/complex.zig");
const storage = @import("../numerics/storage.zig");
const core = @import("core.zig");
const native = @import("native.zig");
const Direction = core.Direction;
const Error = native.Error;

fn disjoint(a: storage.ByteRange, b: storage.ByteRange) Error!void {
    if (storage.overlaps(a, b)) return error.AliasingNotAllowed;
}

/// Any nonempty rank. C is ComplexF32 or ComplexF64. The fastest-varying
/// dimension has unit stride. Forward and backward are both unnormalized.
pub fn Plan(comptime C: type) type {
    comptime complex.expectComplex(C);
    const R = complex.scalar.Real(C);
    const Line = native.Plan(C);
    return struct {
        const Self = @This();
        shape: []const usize,
        roots: []const C,

        pub const Requirements = struct {
            points: usize,
            /// Complex elements for real-to-complex and complex-to-real.
            spectrum_elements: usize,
            /// Persistent C elements borrowed by the plan.
            table_elements: usize,
            /// Per-call C elements for any checked operation.
            workspace_elements: usize,
            /// Per-call C elements for executeIeee.
            ieee_workspace_elements: usize,
        };

        pub fn requirements(shape: []const usize) Error!Requirements {
            if (shape.len == 0) return error.InvalidLength;
            _ = try native.bytes(usize, shape);
            var total: usize = 1;
            var longest: usize = 1;
            var tables: usize = 0;
            for (shape) |n| {
                tables = std.math.add(usize, tables, try Line.tableLength(n)) catch return error.SizeOverflow;
                total = std.math.mul(usize, total, n) catch return error.SizeOverflow;
                longest = @max(n, longest);
            }
            const max_elements = std.math.maxInt(isize) / @sizeOf(C);
            if (tables > max_elements or longest > max_elements / 2 or total > max_elements - 2 * longest)
                return error.SizeOverflow;
            const width = shape[shape.len - 1];
            return .{
                .points = total,
                .spectrum_elements = (total / width) * (width / 2 + 1),
                .table_elements = tables,
                .workspace_elements = total + 2 * longest,
                .ieee_workspace_elements = 2 * longest,
            };
        }

        /// Keep the shape and the initialized table prefix alive and
        /// immutable until the last use of this plan and any copies.
        pub fn init(shape: []const usize, table: []C) Error!Self {
            const s = try requirements(shape);
            if (table.len < s.table_elements) return error.BufferTooSmall;
            try disjoint(try native.bytes(usize, shape), try native.bytes(C, table));
            var offset: usize = 0;
            for (shape) |n| {
                _ = try Line.init(n, table[offset..]);
                offset += n - 1;
            }
            return .{ .shape = shape, .roots = table[0..offset] };
        }

        fn validate(self: Self, comptime In: type, input: []const In, comptime Out: type, output: []Out, work: []C, comptime checked: bool) Error!Requirements {
            const s = try requirements(self.shape);
            if (self.roots.len != s.table_elements) return error.InvalidLength;
            const in_count = if (Out == R) s.spectrum_elements else s.points;
            const out_count = if (In == R) s.spectrum_elements else s.points;
            const needed = if (checked) s.workspace_elements else s.ieee_workspace_elements;
            if (input.len < in_count or output.len < out_count or work.len < needed)
                return error.BufferTooSmall;
            const ir = try native.bytes(In, input);
            const dest = try native.bytes(Out, output);
            const scratch = try native.bytes(C, work);
            if (!checked or In != Out or ir.start != dest.start or ir.end != dest.end)
                try disjoint(ir, dest);
            try disjoint(ir, scratch);
            try disjoint(dest, scratch);
            for ([_]storage.ByteRange{ try native.bytes(usize, self.shape), try native.bytes(C, self.roots) }) |borrowed| {
                try disjoint(borrowed, dest);
                try disjoint(borrowed, scratch);
            }
            if (checked) {
                for (input[0..in_count]) |x| {
                    const valid = if (In == R) std.math.isFinite(x) else complex.finite(C, x);
                    if (!valid) return error.NonFiniteInput;
                }
            }
            return s;
        }

        fn publish(grid: []const C, output: []C) Error!void {
            for (grid) |x| if (!complex.finite(C, x)) return error.NonFiniteResult;
            @memcpy(output[0..grid.len], grid);
        }

        /// Exact in-place and disjoint transforms are supported. A failed
        /// checked call leaves the entire output and all unused tails intact.
        pub fn execute(self: Self, direction: Direction, input: []const C, output: []C, work: []C) Error!void {
            const s = try self.validate(C, input, C, output, work, true);
            const grid = work[0..s.points];
            self.runComplex(direction, input[0..s.points], grid, work[s.points..s.workspace_elements]);
            try publish(grid, output);
        }

        /// Out-of-place only. All extents and aliases are checked. No finite
        /// scans, staged output or numerical rollback are requested.
        pub fn executeIeee(self: Self, direction: Direction, input: []const C, output: []C, work: []C) Error!void {
            const s = try self.validate(C, input, C, output, work, false);
            self.runComplex(direction, input[0..s.points], output[0..s.points], work[0..s.ieee_workspace_elements]);
        }

        fn runComplex(self: Self, direction: Direction, input: []const C, grid: []C, lines: []C) void {
            const n = self.shape[self.shape.len - 1];
            const roots = self.roots[self.roots.len - (n - 1) ..];
            var start: usize = 0;
            while (start < grid.len) : (start += n) {
                native.run(C, direction, input[start..][0..n], grid[start..][0..n], roots);
            }
            self.outerAxes(direction, grid, lines);
        }

        // Transform the preceding axes of a contiguous full or half spectrum.
        // Adjacent lines share a SIMD transform. The last unpaired line
        // uses the contiguous kernel with the same scratch allocation.
        fn outerAxes(self: Self, direction: Direction, grid: []C, lines: []C) void {
            var stride = grid.len;
            var offset: usize = 0;
            for (self.shape[0 .. self.shape.len - 1]) |n| {
                stride /= n;
                if (n == 1) continue;
                const table = self.roots[offset..][0 .. n - 1];
                offset += n - 1;
                const src = lines[0..n];
                const dst = lines[n..][0..n];
                var block: usize = 0;
                while (block < grid.len) : (block += n * stride) {
                    const Columns = native.Columns(C, 2);
                    var j: usize = 0;
                    const width = comptime native.columnWidth(C);
                    const Wide = native.Columns(C, width);
                    if (width > 2 and Wide.fits_lines and n <= lines.len / width) {
                        while (j + width <= stride) : (j += width) {
                            const start = grid.ptr + block + j;
                            const result = Wide.run(direction, @ptrCast(start), 2 * stride, lines, table);
                            for (result, 0..) |v, k| Wide.store(@ptrCast(start + k * stride), v);
                        }
                    }
                    if (comptime Columns.fits_lines) {
                        while (j + 2 <= stride) : (j += 2) {
                            const start = grid.ptr + block + j;
                            const result = Columns.run(direction, @ptrCast(start), 2 * stride, lines, table);
                            for (result, 0..) |v, k| Columns.store(@ptrCast(start + k * stride), v);
                        }
                    }
                    while (j < stride) : (j += 1) {
                        const i = block + j;
                        for (src, 0..) |*x, k| x.* = grid[i + k * stride];
                        native.run(C, direction, src, dst, table);
                        for (dst, 0..) |x, k| grid[i + k * stride] = x;
                    }
                }
            }
        }

        /// Checked real transform. Output shape is [..., floor(n/2) + 1].
        pub fn forwardReal(self: Self, input: []const R, output: []C, work: []C) Error!void {
            const s = try self.validate(R, input, C, output, work, true);
            const grid = work[0..s.spectrum_elements];
            const lines = work[s.points..s.workspace_elements];
            const n = self.shape[self.shape.len - 1];
            const rows = s.points / n;
            const half = n / 2 + 1;
            const table = self.roots[self.roots.len - (n - 1) ..];
            const src = lines[0..n];
            const dst = lines[n..][0..n];
            var row: usize = 0;
            while (row < rows) : (row += 2) {
                const pair = row + 1 < rows;
                for (src, 0..) |*x, k| {
                    x.* = .{ .re = input[row * n + k], .im = if (pair) input[(row + 1) * n + k] else 0 };
                }
                native.run(C, .forward, src, dst, table);
                const a = grid[row * half ..][0..half];
                const b = if (pair) grid[(row + 1) * half ..][0..half] else null;
                a[0] = .{ .re = dst[0].re, .im = 0 };
                if (b) |second| second[0] = .{ .re = dst[0].im, .im = 0 };
                for (1..(n + 1) / 2) |k| {
                    const split = native.unpackReal(C, dst[k], dst[n - k]);
                    a[k] = split[0];
                    if (b) |second| second[k] = split[1];
                }
                if (n % 2 == 0) {
                    a[n / 2] = .{ .re = dst[n / 2].re, .im = 0 };
                    if (b) |second| second[n / 2] = .{ .re = dst[n / 2].im, .im = 0 };
                }
            }
            // A reduced real spectrum leaves part of the caller's grid
            // available for wider outer-axis batches. Keep all tails intact.
            self.outerAxes(.forward, grid, work[s.spectrum_elements..s.workspace_elements]);
            try publish(grid, output);
        }

        /// Inverse of a Hermitian spectrum stored along the reduced last
        /// axis. Provide finite input respecting the usual Hermitian symmetry.
        /// After the outer inverse transforms the DC and any Nyquist value
        /// of each row are interpreted as real.
        pub fn backwardReal(self: Self, input: []const C, output: []R, work: []C) Error!void {
            const s = try self.validate(C, input, R, output, work, true);
            const spectrum = work[0..s.spectrum_elements];
            const lines = work[s.points..s.workspace_elements];
            const n = self.shape[self.shape.len - 1];
            const rows = s.points / n;
            const half = n / 2 + 1;
            const table = self.roots[self.roots.len - (n - 1) ..];
            const src = lines[0..n];
            @memcpy(spectrum, input[0..s.spectrum_elements]);
            self.outerAxes(.backward, spectrum, work[s.spectrum_elements..s.workspace_elements]);
            // Traverse from the end so packed row results cannot overwrite
            // unread half spectra, including a final unpaired row.
            var remaining = rows;
            while (remaining > 0) {
                const pair = remaining % 2 == 0;
                const row = remaining - @as(usize, if (pair) 2 else 1);
                const a = spectrum[row * half ..][0..half];
                const b = if (pair) spectrum[(row + 1) * half ..][0..half] else null;
                // The real inverse ignores these imaginary components, but
                // overflow of an outer transform must still reject the call.
                for (0..(if (pair) @as(usize, 2) else 1)) |r| {
                    const spec = spectrum[(row + r) * half ..][0..half];
                    if (!std.math.isFinite(spec[0].im) or
                        (n % 2 == 0 and !std.math.isFinite(spec[n / 2].im))) return error.NonFiniteResult;
                }
                src[0] = .{ .re = a[0].re, .im = if (b) |second| second[0].re else 0 };
                for (1..(n + 1) / 2) |k| {
                    const x = a[k];
                    const y = if (b) |second| second[k] else C{ .re = 0, .im = 0 };
                    src[k] = .{ .re = x.re - y.im, .im = x.im + y.re };
                    src[n - k] = .{ .re = x.re + y.im, .im = y.re - x.im };
                }
                if (n % 2 == 0) src[n / 2] = .{ .re = a[n / 2].re, .im = if (b) |second| second[n / 2].re else 0 };
                const result = work[row * n ..][0..n];
                native.run(C, .backward, src, result, table);
                for (result) |x| if (!complex.finite(C, x)) return error.NonFiniteResult;
                remaining = row;
            }
            var row: usize = 0;
            while (row < rows) : (row += 2) {
                for (work[row * n ..][0..n], 0..) |x, k| {
                    output[row * n + k] = x.re;
                    if (row + 1 < rows) output[(row + 1) * n + k] = x.im;
                }
            }
        }
    };
}
