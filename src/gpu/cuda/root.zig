// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Explicit CUDA Driver loading and caller-owned Zynum kernel execution.
const driver = @import("driver.zig");
const submission = @import("submission.zig");
const entries = @import("../signature.zig");

pub const Api = driver.Api;
pub const Driver = driver.Driver;
pub const Error = driver.Error;
pub const Handle = driver.Handle;
pub const Address = driver.Address;
pub const Image = submission.Image;
pub const Launch = @import("../launch.zig").Launch;
pub const Borrowed = submission.Borrowed;
pub const loadModule = submission.loadModule;
pub const unloadModule = submission.unloadModule;
pub const moduleMarker = submission.moduleMarker;

/// Compile-time launch schema for a predefined entry in the Zynum image.
pub const Entry = entries.Entry;
pub const signature = entries.lookup;

test {
    _ = @import("../launch.zig");
    _ = submission;
}
