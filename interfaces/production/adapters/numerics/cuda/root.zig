// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Optional host-only planner archive for the Heteris device ABI.
const std = @import("std");

// The public functions return status codes. Internal traps do not require
// a Zig diagnostic runtime in a C or C++ consumer.
pub const panic = std.debug.no_panic;

comptime {
    _ = @import("csr.zig");
    _ = @import("panel.zig");
    _ = @import("products.zig");
    _ = @import("vector.zig");
    _ = @import("gemm.zig");
    _ = @import("stencil.zig");
}
