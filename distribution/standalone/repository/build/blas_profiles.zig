// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Opt-in BLAS experiments. The matching control and candidate link the
//! same call site, and differ only in the selected isolated object.
const std = @import("std");
const Build = std.Build;
const Target = Build.ResolvedTarget;
const Compile = Build.Step.Compile;
const Optimize = std.lang.Optimize;

pub const Profiles = struct {
    level1_fixed: bool,
    level1_sve: bool,
    level2_fixed: bool,
    level2_width: bool,
    structured: bool,
    structured_control: bool,
    compact_control: bool,

    pub fn read(b: *Build, compatibility: bool) Profiles {
        const opt = Profiles{
            .level1_fixed = b.option(bool, "level1-fixed-candidates", "Enable fixed-width BLAS Level 1 candidates") orelse false,
            .level1_sve = b.option(bool, "level1-sve-candidates", "Enable SVE BLAS Level 1 candidates") orelse false,
            .level2_fixed = b.option(bool, "level2-fixed-candidates", "Enable fixed-width BLAS Level 2 candidates") orelse false,
            .level2_width = b.option(bool, "level2-width-candidates", "Enable narrow SIMD choices for x86 Level 2") orelse false,
            .structured = b.option(bool, "structured-object-candidates", "Enable isolated x86 symmetric and triangular kernels") orelse false,
            .structured_control = b.option(bool, "structured-object-baseline", "Link the disabled structured control with the same ABI") orelse false,
            .compact_control = b.option(bool, "level2-compact-triangular-baseline", "Link the disabled compact-triangular control") orelse false,
        };
        if (opt.structured and opt.structured_control)
            std.process.fatal("structured-object-candidates and structured-object-baseline are mutually exclusive", .{});
        var count: usize = 0;
        for ([_]bool{ opt.level1_fixed, opt.level1_sve, opt.level2_fixed, opt.level2_width, opt.structured, opt.structured_control }) |enabled|
            count += @intFromBool(enabled);
        if (count > 1)
            std.process.fatal("experimental profile flags are mutually exclusive: select at most one of " ++
                "-Dstructured-object-candidates, -Dstructured-object-baseline, -Dlevel1-sve-candidates, " ++
                "-Dlevel1-fixed-candidates, -Dlevel2-fixed-candidates, -Dlevel2-width-candidates", .{});
        if (!compatibility and (count != 0 or opt.compact_control))
            std.process.fatal("BLAS experiment flags require -Dcompatibility=true", .{});
        return opt;
    }

    pub fn root(self: Profiles) []const u8 {
        if (self.structured or self.structured_control) return "src/blas/compat_structured_object_candidates.zig";
        if (self.level1_sve) return "src/blas/compat_level1_sve_candidates.zig";
        if (self.level1_fixed) return "src/blas/compat_level1_fixed_candidates.zig";
        if (self.level2_fixed) return "src/blas/compat_level2_fixed_candidates.zig";
        if (self.level2_width) return "src/blas/compat_level2_width_candidates.zig";
        return "src/blas/compat.zig";
    }

    pub fn addX86(self: Profiles, b: *Build, core: *Build.Module, target: Target, optimize: Optimize, compatibility: bool) void {
        const width = object(b, target, optimize, "zynum-level2-x86-width-isolated", if (self.level2_width)
            "src/blas/level2_width_object_root.zig"
        else
            "src/blas/level2_width_stub_root.zig");
        core.addObject(width);
        core.addObject(object(b, target, optimize, "zynum-level2-x86-compact-triangular-isolated", if (self.compact_control)
            "src/blas/level2_compact_triangular_stub_root.zig"
        else
            "src/blas/level2_compact_triangular_object_root.zig"));
        if (!compatibility) return;
        const stride = object(b, target, optimize, "zynum-level1-x86-stride2-isolated", "src/blas/level1_stride2_object_root.zig");
        stride.root_module.addImport("zynum-build-options", core.import_table.get("zynum-build-options").?);
        core.addObject(stride);
        const candidate = object(b, target, optimize, "zynum-level3-x86-structured-isolated", "src/blas/structured_object_root.zig");
        if (self.structured) core.addObject(candidate);
        const control = if (self.structured_control)
            object(b, target, optimize, "zynum-level3-x86-structured-control", "src/blas/structured_object_stub_root.zig")
        else
            null;
        if (control) |obj| core.addObject(obj);

        // Link each test to the production objects. The standalone structured
        // regression always exercises the actual implementation, even when
        // the library is configured to use the disabled comparison object.
        for ([_]struct { step: []const u8, file: []const u8, structured: bool }{
            .{ .step = "test-level1-stride2-isolated", .file = "src/blas/vector_stride2_parallel_test.zig", .structured = false },
            .{ .step = "test-structured-object", .file = "src/blas/structured_object_test.zig", .structured = true },
        }) |test_case| {
            const m = b.createModule(.{
                .root_source_file = b.path(test_case.file),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            });
            var imports = core.import_table.iterator();
            while (imports.next()) |entry| m.addImport(entry.key_ptr.*, entry.value_ptr.*);
            for (core.link_objects.items) |link| {
                const obj = link.other_step;
                if (test_case.structured and control == obj) continue;
                m.addObject(obj);
            }
            if (test_case.structured and !self.structured) m.addObject(candidate);
            const check = b.addTest(.{ .name = test_case.step, .root_module = m });
            b.step(test_case.step, "Check the isolated x86 BLAS kernel and its calling convention").dependOn(&b.addRunArtifact(check).step);
        }
        addWidthProbes(b, target, optimize, width, self.level2_width);
    }
};

fn object(b: *Build, target: Target, optimize: Optimize, name: []const u8, path: []const u8) *Compile {
    return b.addObject(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(path),
            .target = target,
            .optimize = optimize,
            .pic = true,
            .link_libc = true,
        }),
    });
}

fn addWidthProbes(b: *Build, target: Target, optimize: Optimize, width: *Compile, enabled: bool) void {
    const control = b.step("test-level2-width-default-artifact", "Verify that the production Level 2 control declines requests without writes");
    const build = b.step("build-level2-width-enabled-artifact", "Compile the AVX-512 Level 2 width verification program");
    const run = b.step("test-level2-width-enabled-artifact", "Verify the Level 2 candidate on an AVX-512 host");
    const avx512 = std.Target.x86.featureSetHas(target.result.cpu.features, .avx512f);
    if (enabled) control.dependOn(&b.addFail("the control requires -Dlevel2-width-candidates=false").step);
    if (!enabled or !avx512) {
        const missing = b.addFail("the enabled Level 2 width probe requires AVX-512 and -Dlevel2-width-candidates=true");
        build.dependOn(&missing.step);
        run.dependOn(&missing.step);
        if (enabled) return;
    }
    const m = b.createModule(.{
        .root_source_file = b.path(if (enabled) "test/build/level2_width_enabled_artifact_probe.zig" else "test/build/level2_width_default_artifact_probe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    m.addObject(width);
    const probe = b.addExecutable(.{ .name = "zynum-level2-width-probe", .root_module = m });
    if (enabled) build.dependOn(&probe.step);
    const check = if (enabled) run else control;
    check.dependOn(&b.addRunArtifact(probe).step);
}
