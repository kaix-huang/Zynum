#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Select the source-reviewed LAPACKE forwarding functions for a portable SDK."""

import argparse
import hashlib
import json
from pathlib import Path
import re

BASE = "interface_subset/mkl2026.lp64/potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-complex-gelsd-gesvd-ordinary-lp64-v1"
EVD = "interface_components/mkl2026.lp64/evd-v1"
INPUTS = {
    f"{BASE}/exports.zig": "4d679aa8c6fbf251ed88638c46c812ebf238688974ca31130741c79f1306be48",
    f"{BASE}/subset.h": "f620b8f35da866d6aa48ad6d616c7b47b3ba20771fb8f74973bb21b2ac3ab2f4",
    f"{EVD}/exports.zig": "9af828670a4032bbe94a27b18dc8a058fa094c493e70b1f116913e08fff178a9",
    f"{EVD}/lapacke_evd.h": "a9ea0c6f1c63320a04320511c411eaac0091ec92abba854a2ff07d255a671c49",
}

BASE_ROUTINES = (
    "dgesv", "dstev", "dgelsd", "dgesvd", "zheev",
    "dgetrf", "zgetrf", "dgetrs", "zgetrs", "dpotrf", "zpotrf", "dpotrs", "zpotrs",
)
EVD_ROUTINES = ("dsyevd",)
TARGETS = {
    "apple-arm64-default-c-v1": (".aarch64", ".macos", ".macho"),
    "linux-x86_64-sysv-lp64-v1": (".x86_64", ".linux", ".elf"),
}
OLD_GATE = {
    "base": 'if (builtin.is_test or builtin.target.cpu.arch != .aarch64 or builtin.target.os.tag != .macos)\n        @compileError("wire probe requires a non-test native Apple arm64 product");',
    "evd": 'if (builtin.is_test or builtin.target.cpu.arch != .aarch64 or builtin.target.os.tag != .macos) @compileError("component requires a non-test Apple arm64 product");',
}
EXPORT = re.compile(r'^\s*@export\(&.*?, \.\{ \.name = "(LAPACKE_\w+)" \}\);$')


def names(routines):
    return {f"LAPACKE_{routine}{suffix}" for routine in routines for suffix in ("", "_work")}


def unique_replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one source contract occurrence: {old!r}")
    return source.replace(old, new)


def target_gate(target):
    arch, os, object_format = TARGETS[target]
    abi_guard = " or builtin.target.abi != .gnu" if object_format == ".elf" else ""
    return f'''if (builtin.is_test or builtin.target.cpu.arch != {arch} or
        builtin.target.os.tag != {os} or builtin.target.ofmt != {object_format}{abi_guard})
        @compileError("unexpected LAPACKE SDK target");
    if (@sizeOf(usize) != 8 or @sizeOf(c_long) != 8 or @sizeOf(c_int) != 4 or
        @sizeOf(c_char) != 1 or @typeInfo(c_char).int.signedness != .signed or @sizeOf(f64) != 8 or @alignOf(f64) != 8 or
        builtin.target.cpu.arch.endian() != .little)
        @compileError("unsupported LAPACKE LP64 wire layout");'''


def render_exports(source, profile, target, expected):
    source = unique_replace(source, OLD_GATE[profile], target_gate(target))
    # The SDK uses private Zig diagnostics, independent of vendor symbols.
    for declaration in (
        "extern fn LAPACKE_xerbla(name: [*:0]const u8, info: WireInt) callconv(.c) void;",
        "extern fn xerbla_(name: [*]const u8, info: *const WireInt) callconv(.c) void;",
    ):
        source = unique_replace(source, declaration + "\n", "")
    handlers = "DiagnosticHandlers" if profile == "base" else "Handlers"
    first = source.index(f"const {handlers} = struct {{")
    last = source.index("\n};", first) + len("\n};")
    source = source[:first] + f'const {handlers} = @import("lapacke-diagnostics").Handlers;' + source[last:]
    source = source.replace("Generated finite native-arm64 interface subset",
                            "Selected portable LP64 SDK forwarding subset")
    # The standard C API reports unrepresentable workspace requests as
    # LAPACK_WORK_MEMORY_ERROR. Keep internal invariant faults distinct.
    # Adapt only the reviewed call boundary, after managed cleanup.
    if profile == "base":
        failure = ".admission_fault => |err| terminal(@errorName(err)),"
        if source.count(failure) != 4:
            raise ValueError("unexpected LAPACKE admission boundary")
        source = source.replace(failure,
            '.admission_fault => |err| @import("lapacke-diagnostics").workspaceInfo(err) orelse terminal(@errorName(err)),')
    else:
        source = unique_replace(source, "}, defaults(context)) catch |err| terminal(@errorName(err));",
            '}, defaults(context)) catch |err| return @import("lapacke-diagnostics").workspaceInfo(err) orelse terminal(@errorName(err));')
    found = set()
    # Keep Standard's native Fortran entry points bound to the same typed
    # drivers as the C work routines without resolving public symbols.
    work = {}
    output = []
    for line in source.splitlines():
        export = EXPORT.fullmatch(line)
        if "@export(" in line and not export:
            raise ValueError(f"unexpected export syntax: {line!r}")
        if export:
            name = export.group(1)
            if name not in expected:
                continue
            if name in found:
                raise ValueError(f"duplicate export: {name}")
            found.add(name)
            if name.endswith("_work"):
                driver = name.removeprefix("LAPACKE_").removesuffix("_work")
                target_call = line.split("@export(&", 1)[1].split(", .{ .name", 1)[0]
                if not re.fullmatch(r"[A-Za-z]+\((?:f64|Z), \.work\)\.call", target_call):
                    raise ValueError(f"unexpected work routine: {target_call!r}")
                work[driver] = target_call
        output.append(line)
    if found != expected:
        raise ValueError(f"source exports changed: {sorted(found ^ expected)}")
    output.extend(f"pub const {key} = {target};" for key, target in sorted(work.items()))
    return "\n".join(output) + "\n"


def declarations(source, expected):
    result = {}
    for line in source.splitlines():
        line = line.strip()
        match = re.fullmatch(r"(int|lapack_int) (LAPACKE_\w+)\s*\(\s*(.*?)\s*\);", line)
        if match and match.group(2) in expected:
            name, args = match.group(2, 3)
            if name in result:
                raise ValueError(f"duplicate declaration: {name}")
            args = re.sub(r"\bint\b(?! matrix_layout)", "lapack_int", args)
            result[name] = f"lapack_int {name}({args});"
    if result.keys() != expected:
        raise ValueError(f"source declarations changed: {sorted(result.keys() ^ expected)}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("base_source", type=Path)
    parser.add_argument("base_header", type=Path)
    parser.add_argument("evd_source", type=Path)
    parser.add_argument("evd_header", type=Path)
    parser.add_argument("header_template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs = {}
    for relative, path in zip(INPUTS, (args.base_source, args.base_header,
                                      args.evd_source, args.evd_header)):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != INPUTS[relative]:
            raise ValueError(f"forwarder input changed; review the SDK contract: {relative}")
        inputs[relative] = data.decode("utf-8")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    expected_base, expected_evd = names(BASE_ROUTINES), names(EVD_ROUTINES)
    base = render_exports(inputs[f"{BASE}/exports.zig"], "base", args.target, expected_base)
    evd = render_exports(inputs[f"{EVD}/exports.zig"], "evd", args.target, expected_evd)
    (output / "base.zig").write_text(base)
    (output / "evd.zig").write_text(evd)
    local_work = "".join(
        f'    pub const {name} = @import("{file}.zig").{name};\n'
        for file, drivers in (("base", BASE_ROUTINES), ("evd", EVD_ROUTINES))
        for name in drivers
    )
    (output / "root.zig").write_text(
        "// Generated LP64 SDK entry point.\npub const Work = struct {\n" + local_work + "};\n" +
        """comptime {
    _ = @import("base.zig");
    _ = @import("evd.zig");
}
// C99 double complex and a homogeneous pair of doubles have the same return
// convention on the two accepted target ABIs. The C consumer checks the
// standard function by linking object files compiled against both headers.
const WireComplex = extern struct { real: f64, imag: f64 };
comptime {
    if (@sizeOf(WireComplex) != 16 or @alignOf(WireComplex) != 8 or
        @offsetOf(WireComplex, "real") != 0 or @offsetOf(WireComplex, "imag") != 8)
        @compileError("complex constructor representation");
}
export fn lapack_make_complex_double(real: f64, imag: f64) callconv(.c) WireComplex {
    return .{ .real = real, .imag = imag };
}
"""
    )
    declarations_by_name = declarations(inputs[f"{BASE}/subset.h"], expected_base)
    declarations_by_name.update(declarations(inputs[f"{EVD}/lapacke_evd.h"], expected_evd))
    driver_names = sorted(expected_base | expected_evd)
    expected = sorted(expected_base | expected_evd | {"lapack_make_complex_double"})
    header = unique_replace(args.header_template.read_text(), "@DECLARATIONS@",
                            "\n".join(declarations_by_name[name] for name in driver_names))
    (output / "lapacke.h").write_text(header)
    (output / "exports.map").write_text("{\n global:\n" +
                                        "".join(f"  {name};\n" for name in expected) +
                                        " local: *;\n};\n")
    (output / "exports.macho").write_text("".join(f"_{name}\n" for name in expected))
    (output / "abi_manifest.json").write_text(json.dumps({
        "schema": "zynum-lapacke-sdk-v1",
        "target": args.target,
        "abi": {"pointer_bits": 64, "integer_bits": 32, "char": "signed",
                "endianness": "little", "complex_double": {"size": 16, "alignment": 8,
                                                            "real_offset": 0, "imag_offset": 8}},
        "scope": "finite LAPACKE LP64 compatibility SDK; standalone reference execution",
        "forwarder_inputs": INPUTS,
        "public_exports": expected,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
