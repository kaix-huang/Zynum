// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

pub fn buildKernelTiers(
    b: *std.Build,
    baseline: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    apple_amx: bool,
    level1_sve: bool,
    level1_fixed: bool,
    level2_fixed: bool,
    level2_width: bool,
) []const *std.Build.Step.Compile {
    const names: []const []const u8 = switch (baseline.result.cpu.arch) {
        .aarch64 => &.{ "baseline", "aarch64_sve2", "aarch64_sme", "aarch64_sme2", "aarch64_sme2p1" },
        .x86_64 => &.{ "baseline", "x86_avx", "x86_avx2_fma", "x86_avx512" },
        else => &.{"baseline"},
    };
    const libraries = b.allocator.alloc(*std.Build.Step.Compile, names.len) catch @panic("out of memory");
    for (names, 0..) |name, index| {
        var query = baseline.query;
        if (index != 0) {
            query.cpu_model = .baseline;
            query.cpu_features_add = switch (baseline.result.cpu.arch) {
                .aarch64 => switch (index) {
                    1 => std.Target.aarch64.featureSet(&.{.sve2}),
                    2 => std.Target.aarch64.featureSet(&.{.sme}),
                    3 => std.Target.aarch64.featureSet(&.{ .sme2, .sme_f64f64 }),
                    4 => std.Target.aarch64.featureSet(&.{ .sme2p1, .sme_f64f64 }),
                    else => unreachable,
                },
                .x86_64 => switch (index) {
                    1 => std.Target.x86.featureSet(&.{.avx}),
                    2 => std.Target.x86.featureSet(&.{ .avx2, .fma }),
                    3 => std.Target.x86.featureSet(&.{ .avx512f, .avx512dq, .avx512bw, .avx512vl, .fma }),
                    else => unreachable,
                },
                else => unreachable,
            };
        }
        const options = b.addOptions();
        options.addOption(bool, "dynamic_dispatch", false);
        options.addOption(bool, "apple_amx", apple_amx);
        options.addOption(usize, "thread_limit", 0);
        options.addOption([]const u8, "kernel_entry", b.fmt("zynum_internal_kernel_{s}", .{name}));
        options.addOption(bool, "level1_sve_candidates", level1_sve);
        options.addOption(bool, "level1_fixed_candidates", level1_fixed);
        options.addOption(bool, "level2_fixed_candidates", level2_fixed);
        options.addOption(bool, "level2_width_candidates", level2_width);
        const module = b.createModule(.{
            .root_source_file = b.path("src/kernel_object_root.zig"),
            .target = b.resolveTargetQuery(query),
            .optimize = optimize,
            .link_libc = true,
            .pic = true,
        });
        module.addOptions("zynum-build-options", options);
        libraries[index] = b.addObject(.{
            .name = b.fmt("zynum-kernel-{s}-{s}", .{ name, @tagName(optimize) }),
            .root_module = module,
            // Zig 0.17's self-hosted debug backend cannot assemble vmovntdq.
            .use_llvm = if (baseline.result.cpu.arch == .x86_64 and index == 2 and optimize == .debug) true else null,
        });
        // ISA objects must remain separate code-generation units. Never LTO
        // target-specific instructions into the baseline resolver or scheduler.
        libraries[index].lto = .none;
    }
    return libraries;
}
