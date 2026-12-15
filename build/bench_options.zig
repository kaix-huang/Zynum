// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Shared build arguments for BLAS probes and fresh-process reports.
const std = @import("std");

fn homebrewOpenBlas(io: std.Io) ?[]const u8 {
    const path = "/opt/homebrew/opt/openblas/lib/libopenblas.dylib";
    std.Io.Dir.accessAbsolute(io, path, .{}) catch return null;
    return path;
}

pub const Libraries = struct {
    openblas: ?[]const u8,
    accelerate: ?[]const u8,
    mkl: ?[]const u8,
    aocl_blis: ?[]const u8,

    pub fn withDefaults(options: Libraries, graph: *std.Build.Graph, target: std.Build.ResolvedTarget) Libraries {
        var paths = options;
        if (target.result.os.tag == .macos) {
            if (paths.openblas == null and graph.host.result.os.tag == .macos)
                paths.openblas = homebrewOpenBlas(graph.io);
            if (paths.accelerate == null)
                paths.accelerate = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
        }
        return paths;
    }

    pub fn addTo(paths: Libraries, run: *std.Build.Step.Run, kind: enum { probe, python }) void {
        const flags = [_][]const u8{ "--openblas", "--accelerate", "--mkl", "--aocl-blis" };
        for (flags, [_]?[]const u8{ paths.openblas, paths.accelerate, paths.mkl, paths.aocl_blis }) |flag, selected| {
            const path = selected orelse continue;
            // Python has its own defaults. Pass explicit disablement through.
            if (kind == .probe and (path.len == 0 or std.mem.eql(u8, path, "none"))) continue;
            run.addArgs(&.{ flag, path });
        }
    }
};

/// Put defaults under --prefix. Later passthrough arguments can override them.
pub fn addReportPath(graph: *std.Build.Graph, run: *std.Build.Step.Run, csv: []const u8) void {
    run.addArg("--csv");
    run.addFileArg2(graph.path(.install_prefix, csv), .{});
}
