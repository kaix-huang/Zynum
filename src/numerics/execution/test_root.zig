// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Tests the owner and legacy-backed Context with their private fixture policy.

comptime {
    _ = @import("owner.zig");
    _ = @import("context_test.zig");
    _ = @import("context_scratch_test.zig");
}
