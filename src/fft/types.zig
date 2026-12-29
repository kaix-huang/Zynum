// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Shared transform direction and finite transform errors.
const storage = @import("../numerics/storage.zig");

pub const Direction = enum { forward, backward };
pub const Error = storage.Error || error{ InvalidLength, BufferTooSmall, AliasingNotAllowed, NonFiniteInput, NonFiniteResult };
