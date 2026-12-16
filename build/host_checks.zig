// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host integration checks are opt-in. They do not add Python, a Fortran
//! compiler or third-party BLAS libraries to an ordinary Zig installation.
const std = @import("std");
const Build = std.Build;
const Step = Build.Step;

pub fn add(b: *Build, target: Build.ResolvedTarget, libraries: *Step, headers: bool, bench_tools: *Step) void {
    const python = b.option([]const u8, "host-python", "Python 3.11 or newer for the optional host checks") orelse "python3";
    const profiles = suite(b, python, "test/build", "test_build_profiles.py", "test-build-profiles", "Check valid and conflicting build profiles");
    const parity = suite(b, python, "test/abi/baseline", "test_abi_artifact_parity.py", "test-abi-artifact-parity-verifier", "Check the ABI parser and artifact verifier against fixtures");
    const observer = suite(b, python, "test/abi/baseline", "test_observe_abi_baseline.py", "test-abi-observer", "Check BLAS, CPU SDK and device declaration classification");
    const repack = suite(b, python, "test/build", "test_repack_darwin_archive.py", "test-archive-repack", "Test static library archive repacking");
    _ = suite(b, python, "test/abi/baseline", "test_package_archive.py", "test-package-archive", "Check archive creation and extraction on a clean tree");

    const tools = b.step("test-python-tooling", "Test CPU report, profile, archive and ABI tools");
    tools.dependOn(bench_tools);
    tools.dependOn(profiles);
    tools.dependOn(parity);
    tools.dependOn(observer);
    tools.dependOn(repack);

    const check = b.step("test-installed-blas", "Compile and run C11, C++20 and available Fortran consumers against the installed native BLAS");
    const smoke = b.step("test-host-tool-smoke", "Run host tool and installed native BLAS checks");
    smoke.dependOn(check);
    smoke.dependOn(tools);
    const host = b.graph.host.result;
    if (!headers or (host.os.tag != .linux and host.os.tag != .macos) or
        target.result.cpu.arch != host.cpu.arch or target.result.os.tag != host.os.tag or target.result.abi != host.abi)
    {
        check.dependOn(&b.addFail("test-installed-blas requires a native Linux or macOS build with compatibility headers").step);
        return;
    }
    const run = b.addSystemCommand(&.{ python, "-B" });
    run.addFileArg(b.path("test/headers/installed_blas.py"));
    run.addDirectoryArg2(b.graph.path(.install_prefix, "."), .{});
    run.step.dependOn(libraries);
    check.dependOn(&run.step);
}

fn suite(b: *Build, python: []const u8, directory: []const u8, pattern: []const u8, name: []const u8, description: []const u8) *Step {
    const run = b.addSystemCommand(&.{ python, "-B", "-m", "unittest", "discover", "-s" });
    run.addDirectoryArg2(b.path(directory), .{});
    run.addArgs(&.{ "-p", pattern });
    run.setEnvironmentVariable("PYTHONDONTWRITEBYTECODE", "1");
    const step = b.step(name, description);
    step.dependOn(&run.step);
    return step;
}
