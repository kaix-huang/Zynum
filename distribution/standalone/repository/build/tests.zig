// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const Compatibility = @import("modules.zig").Compatibility;

pub fn addContractSteps(b: *std.Build, module: *std.Build.Module, options: *std.Build.Module, execution: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) *std.Build.Step {
    const tests = b.addTest(.{
        .name = "zynum-explicit-contract",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/explicit.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zynum", .module = module },
                .{ .name = "zynum-build-options", .module = options },
                .{ .name = "zynum-execution", .module = execution },
            },
        }),
    });
    const test_step = b.step("test", "Run the standalone numerical API contract");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    const product_tests = b.addTest(.{
        .name = "zynum-binary128-product",
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/blas/binary128_product.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{
                .name = "binary128",
                .module = b.createModule(.{
                    .root_source_file = b.path("src/numerics/binary128.zig"),
                    .target = target,
                    .optimize = optimize,
                }),
            }},
        }),
    });
    test_step.dependOn(&b.addRunArtifact(product_tests).step);
    const proof_tests = b.addTest(.{
        .name = "zynum-eigen-proof",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/lapack/eigen_proof.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{
                .name = "eigen-proof",
                .module = b.createModule(.{
                    .root_source_file = b.path("src/lapack/core/eigen_proof.zig"),
                    .target = target,
                    .optimize = optimize,
                }),
            }},
        }),
    });
    test_step.dependOn(&b.addRunArtifact(proof_tests).step);

    return test_step;
}

pub fn addCompatibilityTests(b: *std.Build, test_step: *std.Build.Step, compat: Compatibility, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const test_module = b.createModule(.{
        .root_source_file = b.path("test/abi/compatibility.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zynum", .module = module }},
    });
    test_module.addImport("zynum-blas", compat.blas);
    test_module.addImport("zynum-lapack", compat.lapack);
    test_module.addImport("zynum-sparse", compat.sparse);
    const tests = b.addTest(.{ .name = "zynum-compatibility", .root_module = test_module });
    test_step.dependOn(&b.addRunArtifact(tests).step);
}

pub fn addPublicCompatibilityTests(b: *std.Build, test_step: *std.Build.Step, compat: Compatibility, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const step = b.step("test-public-compat", "Run public Zig, CBLAS and Fortran compatibility regressions");
    test_step.dependOn(step);
    const blas = compat.blas;
    const abi = compat.abi;
    const translated_headers = b.addTranslateC(.{
        .root_source_file = b.path("test/headers/compat_headers.h"),
        .target = target,
        .optimize = optimize,
    });
    translated_headers.addIncludePath(b.path("include"));
    const tests = [_]struct {
        source_path: []const u8,
        import: std.Build.Module.Import,
    }{
        .{ .source_path = "test/api/zynum_test.zig", .import = .{ .name = "zynum", .module = module } },
        .{ .source_path = "test/api/zynum_blas_module_test.zig", .import = .{ .name = "zynum-blas", .module = blas } },
        .{ .source_path = "test/abi/cblas_compat_test.zig", .import = .{ .name = "zynum-blas-abi", .module = abi } },
        .{ .source_path = "test/abi/fortran_compat_test.zig", .import = .{ .name = "zynum-blas-abi", .module = abi } },
        .{ .source_path = "test/headers/compat_headers_smoke.zig", .import = .{ .name = "compat-headers", .module = translated_headers.createModule() } },
    };
    for (tests) |test_case| {
        const test_compile = b.addTest(.{
            .name = std.fs.path.stem(test_case.source_path),
            .root_module = b.createModule(.{
                .root_source_file = b.path(test_case.source_path),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{test_case.import},
            }),
        });
        step.dependOn(&b.addRunArtifact(test_compile).step);
    }
}

pub fn addPublicSurfaceTests(b: *std.Build, module: *std.Build.Module, blas: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const step = b.step("test-public-surface", "Run the exact public Zig compatibility surface regressions");
    b.step("test-public-api-contract", "Check the top-level and typed BLAS surfaces").dependOn(step);
    for ([_]bool{ true, false }) |top| {
        const options = b.addOptions();
        options.addOption(bool, "is_top_level", top);
        const tests = b.addTest(.{
            .name = if (top) "zynum-surface" else "zynum-blas-surface",
            .root_module = b.createModule(.{
                .root_source_file = b.path("test/api/public_surface_contract_test.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "public-surface", .module = if (top) module else blas },
                    .{ .name = "public-surface-contract-options", .module = options.createModule() },
                    .{ .name = "public-blas-module", .module = blas },
                },
            }),
        });
        step.dependOn(&b.addRunArtifact(tests).step);
    }
}

pub fn addPublicKernelTests(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const root = b.createModule(.{
        .root_source_file = b.path("src/public_blas_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        // Keep line traces in Debug. The large optimized test root incurs
        // substantial LLVM debug-variable history processing on Mach-O.
        .strip = if (optimize == .debug) null else true,
    });
    var imports = core.import_table.iterator();
    while (imports.next()) |entry| root.addImport(entry.key_ptr.*, entry.value_ptr.*);
    for (core.link_objects.items) |object| root.addObject(object.other_step);
    const tests = b.addTest(.{ .name = "zynum-public-kernel-tests", .root_module = root });
    const step = b.step("test-public-kernels", "Run standalone BLAS kernel correctness regressions");
    step.dependOn(&b.addRunArtifact(tests).step);
    for ([_][]const u8{ "test-gemm-registry", "test-level1-registry", "test-level2-fused-registry", "test-level2-compact-registry", "test-structured-blocked" }) |name|
        b.step(name, "Run the BLAS kernel regression suite including this family").dependOn(step);
    const owner = b.createModule(.{
        .root_source_file = b.path("src/numerics/execution/test_root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zynum-build-options", .module = core.import_table.get("zynum-build-options").? },
            .{ .name = "zynum-numerics-resources", .module = core.import_table.get("zynum-numerics-resources").? },
        },
    });
    const owner_tests = b.addTest(.{ .name = "zynum-public-executor-tests", .root_module = owner });
    step.dependOn(&b.addRunArtifact(owner_tests).step);
}

pub fn addAdditionalPublicBlasTests(b: *std.Build, abi: *std.Build.Module, facade: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const step = b.step("test-public-blas-edge", "Run public strided vector and right triangular BLAS regressions");
    const tests = b.addTest(.{
        .name = "zynum-public-blas-edge",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/blas/edge/root.zig"),
            .target = target,
            .optimize = optimize,
            .strip = if (optimize == .debug) null else true,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zynum", .module = facade },
                .{ .name = "zynum-blas-abi", .module = abi },
            },
        }),
    });
    step.dependOn(&b.addRunArtifact(tests).step);
}
