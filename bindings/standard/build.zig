// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

pub fn build(b: *std.Build) void {
    @import("zynum").standard_sdk.install(b, .standard);
}
