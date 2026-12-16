// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const execution = @import("zynum-core").explicit;

/// Owns the one pinned context used by a Zynum benchmark worker.
pub const SerialContext = struct {
    resources: execution.SerialResources,
    context: execution.Context,

    pub fn init(self: *SerialContext, allocator: std.mem.Allocator) *execution.Context {
        self.resources = execution.SerialResources.init(allocator, 0);
        self.context = self.resources.initContext();
        return &self.context;
    }

    pub fn close(self: *SerialContext) void {
        var report: execution.CallReport = .{};
        _ = self.context.requestClose();
        if (self.context.tryProgressClose(&report) != .closed) @panic("live benchmark execution resource");
    }
};
