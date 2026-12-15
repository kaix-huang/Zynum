// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Synchronous numerical patterns over caller-defined square vector actions.
const std = @import("std");
const requireGradualUnderflow = @import("../numerics/floating_point.zig").requireGradualUnderflow;
const execution = @import("zynum-execution");
const scalar = @import("../blas/scalar.zig");
const storage = @import("../numerics/storage.zig");
const recurrence = @import("chebyshev.zig");
const arithmetic = @import("../numerics/recurrence_arithmetic.zig");
const operators = @import("operator.zig");
const lanczos_core = @import("lanczos.zig");
const bicgstab_core = @import("bicgstab.zig");

/// Interval-scaled F64 Chebyshev series and moments over column-major panels.
pub const chebyshev = @import("spectral/explicit.zig");

/// Layout and borrowing errors returned by the vector patterns.
pub const LayoutError = storage.Error || error{
    DimensionMismatch,
    WorkspaceTooSmall,
    AliasingNotAllowed,
    EmptyCoefficients,
    NonFiniteInput,
    PlanTooLarge,
};

// Bound validation and recursion even for cyclic or heavily shared plans.
// Shared children count once for each position at which they are used.
const max_depth = 64;
const max_nodes = 65_536;

const Writable = struct {
    output: storage.ByteRange,
    workspace: storage.ByteRange,
    context: storage.ByteRange,

    fn init(context: *execution.Context, output: storage.ByteRange, workspace: storage.ByteRange) LayoutError!Writable {
        const owner = try storage.byteRange(@intFromPtr(context), @sizeOf(execution.Context));
        if (storage.overlaps(output, workspace) or storage.overlaps(output, owner) or
            storage.overlaps(workspace, owner)) return error.AliasingNotAllowed;
        return .{ .output = output, .workspace = workspace, .context = owner };
    }

    fn protect(self: Writable, borrowed: storage.ByteRange) LayoutError!void {
        if (storage.overlaps(self.output, borrowed) or
            storage.overlaps(self.workspace, borrowed) or
            storage.overlaps(self.context, borrowed))
            return error.AliasingNotAllowed;
    }
};

const Validation = struct {
    nodes: usize = 0,
    writable: ?Writable = null,

    fn protect(self: *const Validation, borrowed: storage.ByteRange) LayoutError!void {
        if (self.writable) |writable| try writable.protect(borrowed);
    }
};

fn byteLength(comptime T: type, count: usize) storage.Error!usize {
    const bytes = try storage.byteLength(count, @sizeOf(T));
    if (bytes > std.math.maxInt(isize)) return error.SizeOverflow;
    return bytes;
}

fn range(comptime T: type, values: []const T) storage.Error!storage.ByteRange {
    return storage.byteRange(@intFromPtr(values.ptr), try byteLength(T, values.len));
}

const finite = @import("../numerics/floating_point.zig").allFinite;

fn unwritten(comptime T: type) T {
    const n = std.math.nan(scalar.Real(T));
    return if (comptime scalar.isComplex(T)) .{ .re = n, .im = n } else n;
}

// Sizing and execution must visit the same children even if a callback
// changes floating-point controls.
const exactZero = scalar.isZeroEncoding;

/// A borrowed action for f32, f64, ComplexF32 or ComplexF64 vectors.
///
/// The action and its borrowed children, coefficients, callback code and
/// state stay live through apply. Keep descriptors and coefficients unchanged
/// during the call. Mutable callback state can be reached through explicit
/// pointers stored in State. Data reached through those pointers must stay
/// disjoint from input, output and workspace, except for the slices passed
/// directly to the callback. The caller coordinates simultaneous invocations.
pub fn Operator(comptime T: type) type {
    if (T != f32 and T != f64 and !scalar.isComplex(T))
        @compileError("patterns support f32, f64, ComplexF32 and ComplexF64");

    return struct {
        const Self = @This();
        const Real = scalar.Real(T);
        const Action = operators.Operator(T);
        const Callback = struct {
            state: *const anyopaque,
            state_bytes: usize,
            borrowed_storage: []const u8 = &.{},
            workspace_elements: usize,
            invoke: *const fn (*const anyopaque, []const T, []T, []T) anyerror!void,
        };
        const Polynomial = struct {
            action: *const Self,
            coefficients: []const T,
        };
        const Affine = struct {
            action: *const Self,
            scale: T,
            shift: T,
        };
        const Combination = struct {
            left: *const Self,
            right: *const Self,
            left_scale: T,
            right_scale: T,
        };
        const Power = struct {
            action: *const Self,
            exponent: usize,
        };
        const Sequence = union(enum) {
            ordered: []const Self,
            repeated: Power,

            fn count(self: Sequence) usize {
                return switch (self) {
                    .ordered => |actions| actions.len,
                    .repeated => |power_spec| power_spec.exponent,
                };
            }

            fn at(self: Sequence, index: usize) Self {
                return switch (self) {
                    .ordered => |actions| actions[index],
                    .repeated => |power_spec| power_spec.action.*,
                };
            }

            fn buffers(self: Sequence) usize {
                return switch (self.count()) {
                    0, 1 => 0,
                    2 => 1,
                    else => 2,
                };
            }
        };

        vector_length: usize,
        implementation: union(enum) {
            callback: Callback,
            sequence: Sequence,
            affine: Affine,
            combination: Combination,
            chebyshev_series: Polynomial,
            power_series: Polynomial,
        },

        /// Wrap a typed callback of the form
        /// fn (*const State, []const T, []T, []T) !void. It runs synchronously
        /// with nonoverlapping input, output and exactly the requested scratch
        /// length. It must write every output component before returning
        /// success and may return an application-specific error. Callback side
        /// effects and scratch are outside the final output transaction.
        pub fn fromCallback(
            comptime State: type,
            state: *const State,
            vector_length: usize,
            workspace_elements: usize,
            comptime callback: anytype,
        ) Self {
            return fromCallbackWithStorage(State, state, vector_length, workspace_elements, &.{}, callback);
        }

        /// Like fromCallback, with one additional immutable byte span that
        /// stays alive and stable through each use of the operator. Active
        /// callbacks cannot borrow storage that overlaps the supplied
        /// context, output or workspace, including inside composed actions.
        pub fn fromCallbackWithStorage(
            comptime State: type,
            state: *const State,
            vector_length: usize,
            workspace_elements: usize,
            borrowed_storage: []const u8,
            comptime callback: anytype,
        ) Self {
            const Bridge = struct {
                fn invoke(raw: *const anyopaque, input: []const T, output: []T, work: []T) anyerror!void {
                    const typed: *const State = @ptrCast(@alignCast(raw));
                    return callback(typed, input, output, work);
                }
            };
            return .{
                .vector_length = vector_length,
                .implementation = .{ .callback = .{
                    .state = @ptrCast(state),
                    .state_bytes = @sizeOf(State),
                    .borrowed_storage = borrowed_storage,
                    .workspace_elements = workspace_elements,
                    .invoke = Bridge.invoke,
                } },
            };
        }

        /// Apply the actions in array order. An empty sequence is the identity.
        pub fn compose(vector_length: usize, actions: []const Self) Self {
            return .{
                .vector_length = vector_length,
                .implementation = .{ .sequence = .{ .ordered = actions } },
            };
        }

        /// Apply the action exponent times. Zero gives the identity. Workspace
        /// uses at most two intermediate vectors, independent of the exponent.
        pub fn power(action: *const Self, exponent: usize) Self {
            return .{
                .vector_length = action.vector_length,
                .implementation = .{ .sequence = .{ .repeated = .{ .action = action, .exponent = exponent } } },
            };
        }

        /// Return x -> scale * action(x) + shift * x. This can map a known
        /// spectral interval to [-1, 1] before applying a polynomial.
        /// Zero scale uses the identity term alone without invoking action.
        pub fn affine(action: *const Self, scale: T, shift: T) Self {
            return .{
                .vector_length = action.vector_length,
                .implementation = .{ .affine = .{ .action = action, .scale = scale, .shift = shift } },
            };
        }

        /// Apply left_scale * left(x) + right_scale * right(x). The left
        /// action determines the vector length and runs first. An exactly
        /// zero scale skips its action, including sizing and validation.
        pub fn linearCombination(left: *const Self, left_scale: T, right: *const Self, right_scale: T) Self {
            return .{
                .vector_length = left.vector_length,
                .implementation = .{ .combination = .{
                    .left = left,
                    .right = right,
                    .left_scale = left_scale,
                    .right_scale = right_scale,
                } },
            };
        }

        /// Evaluate sum(k) coefficients[k] * action^k(x) for a fixed linear
        /// action by Horner's method. Coefficients start at order zero.
        /// Trailing zeros do not raise the effective degree. After the
        /// transactional output, degree two and higher need one temporary
        /// vector in addition to the action's workspace.
        pub fn polynomial(action: *const Self, coefficients: []const T) Self {
            return .{
                .vector_length = action.vector_length,
                .implementation = .{ .power_series = .{ .action = action, .coefficients = coefficients } },
            };
        }

        /// Apply sum(k) coefficients[k] T_k(action) to a vector with
        /// T_0(x) = 1 and T_1(x) = x. Supply a fixed linear action with its
        /// scaling already applied, commonly with spectrum in [-1, 1].
        /// Coefficients start at order zero and no endpoint coefficient
        /// is halved. A constant series
        /// uses only its coefficient and the input.
        pub fn scaledChebyshev(action: *const Self, coefficients: []const T) Self {
            return .{
                .vector_length = action.vector_length,
                .implementation = .{ .chebyshev_series = .{ .action = action, .coefficients = coefficients } },
            };
        }

        /// Required caller-owned workspace in T elements, including the
        /// transactional output. Validates lengths, size arithmetic, and the
        /// active plan structure. The traversal accepts up to 64 levels and
        /// 65,536 visited nodes, counting every use of a shared descriptor.
        pub fn workspaceElements(self: Self) LayoutError!usize {
            var validation: Validation = .{};
            return self.requirements(&validation);
        }

        /// Evaluate with one admission to context. Vector lengths must match
        /// the operator length. Context, input, output and workspace occupy
        /// disjoint ranges. Descriptors, coefficients, callback state and
        /// registered callback storage must be disjoint from writable storage.
        /// Output and unused workspace remain untouched on failure. The used
        /// workspace may change.
        pub fn apply(self: *const Self, context: *execution.Context, input: []const T, output: []T, workspace: []T) anyerror!void {
            if (input.len != self.vector_length or output.len != self.vector_length)
                return error.DimensionMismatch;
            const writable = try Writable.init(context, try range(T, output), try range(T, workspace));
            try writable.protect(try storage.byteRange(@intFromPtr(self), @sizeOf(Self)));
            try writable.protect(try range(T, input));

            var validation: Validation = .{ .writable = writable };
            const used = try self.requirements(&validation);
            if (workspace.len < used) return error.WorkspaceTooSmall;
            if (!finite(T, input)) return error.NonFiniteInput;
            try requireGradualUnderflow();

            var operation = try context.begin();
            defer operation.end();
            const result = workspace[0..self.vector_length];
            try self.run(&operation, input, result, workspace[self.vector_length..used]);
            @memcpy(output, result);
        }

        // The iterative algorithms own staging and already hold one admission.
        // Expose only the nested scratch, never an additional publication vector.
        fn admittedAction(self: *const Self, elements: usize) Action {
            return .{
                .context = self,
                .rows = self.vector_length,
                .columns = self.vector_length,
                .workspace_elements = elements,
                .apply_fn = runChild,
            };
        }

        fn prepareAction(self: *const Self, writable: ?Writable) !Action {
            if (self.vector_length == 0) return error.InvalidOptions;
            var validation: Validation = .{ .writable = writable };
            try validation.protect(try storage.byteRange(@intFromPtr(self), @sizeOf(Self)));
            return self.admittedAction(try self.internalWorkspace(&validation, 1));
        }

        pub const LanczosOptions = struct {
            max_order: usize,
            ritz_tolerance: Real,
            hermitian_tolerance: Real = 64 * std.math.floatEps(Real),
        };
        pub const LanczosWorkspace = lanczos_core.Workspace(T);
        pub const LanczosResult = lanczos_core.Result(T);

        /// Two disjoint caller buffers, in T and real-component elements.
        pub fn lanczosWorkspace(self: *const Self, max_order: usize) !lanczos_core.Lengths {
            const sizes = try lanczos_core.workspaceLength(T, try self.prepareAction(null), max_order);
            _ = try byteLength(T, sizes.vectors);
            _ = try byteLength(Real, sizes.real);
            return sizes;
        }

        /// Estimate the extremal Ritz values of a fixed Hermitian action.
        /// Supply the starting vector. An invariant starting subspace can miss
        /// eigenvalues. Even converged estimates are not spectral bounds.
        pub fn lanczos(self: *const Self, context: *execution.Context, initial: []const T, options: LanczosOptions, work: LanczosWorkspace) anyerror!LanczosResult {
            const writable = try Writable.init(context, try range(Real, work.real), try range(T, work.vectors));
            try writable.protect(try range(T, initial));
            const action = try self.prepareAction(writable);
            try requireGradualUnderflow();
            var operation = try context.begin();
            defer operation.end();
            return lanczos_core.runAdmitted(T, &operation, .{
                .action = action,
                .global_dimension = self.vector_length,
                .initial = initial,
                .max_order = options.max_order,
                .ritz_tolerance = options.ritz_tolerance,
                .hermitian_tolerance = options.hermitian_tolerance,
            }, work);
        }

        pub const BiCGStabOptions = struct {
            max_iterations: usize,
            relative_tolerance: Real,
            absolute_tolerance: Real = 0,
            initial: ?[]const T = null,
            /// A fixed right preconditioner applying an approximate inverse.
            preconditioner: ?*const Self = null,
        };
        pub const BiCGStabResult = bicgstab_core.Result(T);

        fn prepareRight(self: *const Self, right: ?*const Self, writable: ?Writable) !?Action {
            const p = right orelse return null;
            if (p.vector_length != self.vector_length) return error.DimensionMismatch;
            return try p.prepareAction(writable);
        }

        /// Total T elements, including the larger of the two action workspaces.
        pub fn bicgstabWorkspace(self: *const Self, preconditioner: ?*const Self) !usize {
            const action = try self.prepareAction(null);
            const right = try self.prepareRight(preconditioner, null);
            const elements = try bicgstab_core.workspaceLength(T, action, right);
            _ = try byteLength(T, elements);
            return elements;
        }

        /// Solve A x = rhs for a fixed linear action. Errors keep output
        /// untouched. A controlled stop publishes the iterate after checking
        /// its true residual. Check the returned status before using it.
        pub fn bicgstab(self: *const Self, context: *execution.Context, rhs: []const T, output: []T, options: BiCGStabOptions, work: []T) anyerror!BiCGStabResult {
            if (output.len != self.vector_length) return error.DimensionMismatch;
            const writable = try Writable.init(context, try range(T, output), try range(T, work));
            try writable.protect(try range(T, rhs));
            if (options.initial) |initial| try writable.protect(try range(T, initial));
            const action = try self.prepareAction(writable);
            const right = try self.prepareRight(options.preconditioner, writable);
            try requireGradualUnderflow();
            var operation = try context.begin();
            defer operation.end();
            return bicgstab_core.runAdmitted(T, &operation, .{
                .action = action,
                .preconditioner = right,
                .global_dimension = self.vector_length,
                .rhs = rhs,
                .initial = options.initial,
                .output = output,
                .max_iterations = options.max_iterations,
                .relative_tolerance = options.relative_tolerance,
                .absolute_tolerance = options.absolute_tolerance,
            }, work);
        }

        fn requirements(self: Self, validation: *Validation) LayoutError!usize {
            const internal = try self.internalWorkspace(validation, 1);
            const used = std.math.add(usize, self.vector_length, internal) catch return error.SizeOverflow;
            _ = try byteLength(T, used);
            return used;
        }

        fn nestedWorkspace(self: Self, action: *const Self, validation: *Validation, depth: usize) LayoutError!usize {
            try validation.protect(try storage.byteRange(@intFromPtr(action), @sizeOf(Self)));
            if (action.vector_length != self.vector_length) return error.DimensionMismatch;
            return action.internalWorkspace(validation, depth + 1);
        }

        fn internalWorkspace(self: Self, validation: *Validation, depth: usize) LayoutError!usize {
            if (depth > max_depth or validation.nodes == max_nodes) return error.PlanTooLarge;
            validation.nodes += 1;
            return switch (self.implementation) {
                .callback => |entry| blk: {
                    try validation.protect(try storage.byteRange(@intFromPtr(entry.state), entry.state_bytes));
                    if (entry.borrowed_storage.len != 0) try validation.protect(try range(u8, entry.borrowed_storage));
                    break :blk entry.workspace_elements;
                },
                .sequence => |sequence| blk: {
                    var largest: usize = 0;
                    switch (sequence) {
                        .ordered => |actions| {
                            try validation.protect(try range(Self, actions));
                            for (actions) |*action| {
                                if (action.vector_length != self.vector_length) return error.DimensionMismatch;
                                largest = @max(largest, try action.internalWorkspace(validation, depth + 1));
                            }
                        },
                        .repeated => |repeat| if (repeat.exponent != 0) {
                            largest = try self.nestedWorkspace(repeat.action, validation, depth);
                        },
                    }
                    const buffers = std.math.mul(usize, sequence.buffers(), self.vector_length) catch return error.SizeOverflow;
                    break :blk std.math.add(usize, buffers, largest) catch return error.SizeOverflow;
                },
                .affine => |a| blk: {
                    if (!arithmetic.finite(T, a.scale) or !arithmetic.finite(T, a.shift)) return error.NonFiniteInput;
                    if (exactZero(T, a.scale)) break :blk 0;
                    break :blk try self.nestedWorkspace(a.action, validation, depth);
                },
                .combination => |sum| blk: {
                    if (!arithmetic.finite(T, sum.left_scale) or !arithmetic.finite(T, sum.right_scale)) return error.NonFiniteInput;
                    const left_active = !exactZero(T, sum.left_scale);
                    const right_active = !exactZero(T, sum.right_scale);
                    const left = if (left_active) try self.nestedWorkspace(sum.left, validation, depth) else 0;
                    const right = if (right_active) try self.nestedWorkspace(sum.right, validation, depth) else 0;
                    const shared = @max(left, right);
                    if (!left_active or !right_active) break :blk shared;
                    break :blk std.math.add(usize, self.vector_length, shared) catch return error.SizeOverflow;
                },
                inline .chebyshev_series, .power_series => |poly, basis| blk: {
                    const coefficients = poly.coefficients;
                    if (coefficients.len == 0) return error.EmptyCoefficients;
                    try validation.protect(try range(T, coefficients));
                    if (!finite(T, coefficients)) return error.NonFiniteInput;
                    const count = if (basis == .power_series) powerTerms(coefficients) else coefficients.len;
                    if (count == 1) break :blk 0;
                    const child = try self.nestedWorkspace(poly.action, validation, depth);
                    const buffer_count: usize = if (basis == .chebyshev_series) 4 else if (count > 2) 1 else 0;
                    const vectors = std.math.mul(usize, buffer_count, self.vector_length) catch return error.SizeOverflow;
                    break :blk std.math.add(usize, vectors, child) catch return error.SizeOverflow;
                },
            };
        }

        fn run(self: Self, operation: *const execution.context.Operation, input: []const T, output: []T, workspace: []T) anyerror!void {
            switch (self.implementation) {
                .callback => |entry| {
                    @memset(output, unwritten(T));
                    try entry.invoke(entry.state, input, output, workspace[0..entry.workspace_elements]);
                    try requireGradualUnderflow();
                    if (!finite(T, output)) return error.NonFiniteResult;
                },
                .sequence => |sequence| try self.runSequence(sequence, operation, input, output, workspace),
                .affine => |a| {
                    if (exactZero(T, a.scale)) {
                        for (input, output) |x, *y| y.* = try arithmetic.linear(T, a.shift, x, scalar.zero(T), scalar.zero(T));
                    } else {
                        try a.action.run(operation, input, output, workspace);
                        for (input, output) |x, *y| y.* = try arithmetic.linear(T, a.scale, y.*, a.shift, x);
                    }
                },
                .combination => |sum| try self.runCombination(sum, operation, input, output, workspace),
                .power_series => |poly| try self.runPowerSeries(poly, operation, input, output, workspace),
                .chebyshev_series => |poly| {
                    if (poly.coefficients.len == 1) {
                        const coefficient = poly.coefficients[0];
                        try scaleVector(coefficient, input, output);
                        return;
                    }
                    const vectors = 4 * self.vector_length;
                    try recurrence.seriesAdmitted(T, operation, .{
                        .action = poly.action.admittedAction(workspace.len - vectors),
                        .input = input,
                        .output = output,
                        .coefficients = poly.coefficients,
                    }, workspace);
                },
            }
        }

        fn powerTerms(coefficients: []const T) usize {
            var count = coefficients.len;
            while (count > 1 and exactZero(T, coefficients[count - 1])) count -= 1;
            return count;
        }

        fn scaleVector(scale: T, input: []const T, output: []T) !void {
            const zero = scalar.zero(T);
            for (input, output) |x, *y| y.* = try arithmetic.linear(T, scale, x, zero, zero);
        }

        fn runPowerSeries(self: Self, poly: Polynomial, operation: *const execution.context.Operation, input: []const T, output: []T, workspace: []T) anyerror!void {
            const count = powerTerms(poly.coefficients);
            if (count == 1) return scaleVector(poly.coefficients[0], input, output);

            const extra = if (count > 2) self.vector_length else 0;
            const next = workspace[0..extra];
            const scratch = workspace[extra..];
            const one = scalar.one(T);
            var order = count - 2;
            try poly.action.run(operation, input, output, scratch);
            for (input, output) |x, *y|
                y.* = try arithmetic.linear(T, poly.coefficients[order + 1], y.*, poly.coefficients[order], x);
            while (order != 0) {
                order -= 1;
                try poly.action.run(operation, output, next, scratch);
                for (next, input, output) |product, x, *y|
                    y.* = try arithmetic.linear(T, one, product, poly.coefficients[order], x);
            }
        }

        fn runCombination(self: Self, sum: Combination, operation: *const execution.context.Operation, input: []const T, output: []T, workspace: []T) anyerror!void {
            const left_active = !exactZero(T, sum.left_scale);
            const right_active = !exactZero(T, sum.right_scale);
            if (left_active and right_active) {
                const right_result = workspace[0..self.vector_length];
                const scratch = workspace[self.vector_length..];
                try sum.left.run(operation, input, output, scratch);
                try sum.right.run(operation, input, right_result, scratch);
                for (output, right_result) |*l, r| l.* = try arithmetic.linear(T, sum.left_scale, l.*, sum.right_scale, r);
            } else if (left_active or right_active) {
                const action = if (left_active) sum.left else sum.right;
                const scale = if (left_active) sum.left_scale else sum.right_scale;
                try action.run(operation, input, output, workspace);
                for (output) |*y| y.* = try arithmetic.linear(T, scale, y.*, scalar.zero(T), scalar.zero(T));
            } else {
                @memset(output, scalar.zero(T));
            }
        }

        fn runChild(context: *const anyopaque, operation: *const execution.context.Operation, input: []const T, output: []T, workspace: []T) anyerror!void {
            const action: *const Self = @ptrCast(@alignCast(context));
            return action.run(operation, input, output, workspace);
        }

        fn runSequence(self: Self, sequence: Sequence, operation: *const execution.context.Operation, input: []const T, output: []T, workspace: []T) anyerror!void {
            const count = sequence.count();
            if (count == 0) {
                @memcpy(output, input);
                return;
            }
            const n = self.vector_length;
            const scratch = workspace[sequence.buffers() * n ..];
            var src = input;
            for (0..count) |i| {
                const destination = if (i == count - 1) output else workspace[(i % 2) * n ..][0..n];
                try sequence.at(i).run(operation, src, destination, scratch);
                src = destination;
            }
        }
    };
}
