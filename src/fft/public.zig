// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Unnormalized discrete Fourier transforms. Forward uses the negative
//! exponential. Inverting a forward transform therefore produces N * x.
//! Plans borrow immutable dimensions or tables. Each simultaneous execution
//! needs its own writable storage. No allocator or thread pool is required.
const core = @import("core.zig");
pub const Direction = core.Direction;
pub const Error = @import("native.zig").Error;

/// Checked transforms using widened intermediate arithmetic. Sizes returned
/// by workspaceLength count WorkspaceScalar(C) elements, not input elements.
pub const WorkspaceScalar = core.WorkspaceScalar;
pub const ComplexPlan = core.ComplexPlan;
pub const RealPlan = core.RealPlan;
pub const TensorPlan = core.TensorPlan;
pub const VolumePlan = core.VolumePlan;

/// Precomputed, native-width transforms for repeated use.
pub const NativePlan = @import("native.zig").Plan;
pub const NativeTensorPlan = @import("native_tensor.zig").Plan;
