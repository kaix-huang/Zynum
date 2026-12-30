# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Project a reviewed LP64 or ILP64 sparse handle ABI onto the host SDK."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


APPLE = "apple-arm64-default-c-v1"
LINUX = "linux-x86_64-sysv-lp64-v1"
REVIEWED = {
    "exports.zig": "0e51e3ec8c7a34194a41444caa1c0ff10e01a8fd88aa2a9ec5ee7ee111ccec18",
    "subset.h": "961ac6faa187ac1012b3d4c84382108f98f5455e21cc6e67210fd4e92a37ae0a",
}
REVIEWED_ILP64 = {
    "exports.zig": "8fa24e9e6cf1f774660daf4bcdc6756435bb506e887489220ae31863d4291b0d",
    "subset.h": "8f86f08948f60dc784799ca7cb93086aa8db414a5554ad67bc1acad734c53f79",
}
SYMBOLS = sorted(
    ["mkl_sparse_destroy"] +
    [f"mkl_sparse_{scalar}_{op}" for scalar in "sdcz"
     for op in ("create_csr", "create_csc", "export_csr", "export_csc", "mv", "mm")]
)


def project(source, header, target, integer_bits=32):
    """Preserve the reviewed ABI while adapting host and C++ header context."""
    if target == APPLE:
        arch, os, fmt, abi = ".aarch64", ".macos", ".macho", ""
        guard = "!defined(__APPLE__) || !defined(__aarch64__)"
    elif target == LINUX:
        arch, os, fmt = ".x86_64", ".linux", ".elf"
        abi = " or builtin.target.abi != .gnu"
        guard = "!defined(__linux__) || !defined(__x86_64__) || !defined(__LP64__) || !defined(__ELF__)"
    else:
        raise ValueError("Unsupported sparse SDK target")
    if integer_bits == 32:
        reviewed = REVIEWED
    elif integer_bits == 64:
        reviewed = REVIEWED_ILP64
    else:
        raise ValueError("Unsupported sparse integer width")
    payloads = {"exports.zig": source, "subset.h": header}
    if {key: sha256(data).hexdigest() for key, data in payloads.items()} != reviewed:
        raise ValueError("Sparse SDK forwarding inputs changed. Review the portable ABI.")
    zig = source.decode("utf-8")
    h = header.decode("utf-8")
    exports = re.findall(r'@export\([^\n]*\.name = "(\w+)"', zig)
    declarations = re.findall(r"^sparse_status_t (\w+)\(", h, re.M)
    if sorted(exports) != SYMBOLS or sorted(declarations) != SYMBOLS:
        raise ValueError("Sparse declarations and exports must match the reviewed operations")
    zig = zig.replace(
        'if (builtin.is_test or builtin.target.cpu.arch != .aarch64 or builtin.target.os.tag != .macos)\n'
        '        @compileError("finite Sparse profile requires native Apple arm64");',
        f'if (builtin.is_test or builtin.target.cpu.arch != {arch} or builtin.target.os.tag != {os} or\n'
        f'        builtin.target.ofmt != {fmt}{abi}) @compileError("wrong sparse SDK target");',
    ).replace("Frozen native Apple clang header probes identify both enums as unsigned int.",
              "The installed header checks the unsigned representation of all wire enums.")
    h = h.replace(
        '#if !defined(__APPLE__) || !defined(__aarch64__)\n'
        '#error "This finite declaration contract requires Apple arm64"',
        f'#define ZYNUM_SPARSE_ABI_VERSION 1\n#if {guard}\n#error "Wrong sparse SDK target"',
    )
    # Some C++ clients wrap foreign C headers in an outer extern "C".
    # Only the standard templates need C++ linkage, never the sparse API.
    h = h.replace('#include <type_traits>', 'extern "C++" {\n#include <type_traits>\n}')
    if zig.count("wrong sparse SDK target") != 1 or h.count("Wrong sparse SDK target") != 1:
        raise ValueError("Sparse ABI target gate drift")
    return zig, h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(APPLE, LINUX))
    parser.add_argument("--integer-bits", type=int, choices=(32, 64), default=32)
    parser.add_argument("source", type=Path)
    parser.add_argument("header", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    zig, h = project(
        args.source.read_bytes(), args.header.read_bytes(), args.target, args.integer_bits
    )
    wide = args.integer_bits == 64
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "exports.zig").write_text(zig)
    (out / "mkl_spblas.h").write_text(h)
    (out / "exports.macho").write_text("".join(f"_{s}\n" for s in SYMBOLS))
    (out / "exports.map").write_text(
        ("ZYNUM_SPARSE_ILP64_1" if wide else "ZYNUM_SPARSE_1") + " {\n    global:\n"
        + "".join(f"        {s};\n" for s in SYMBOLS)
        + "    local: *;\n};\n"
    )
    (out / "abi_manifest.json").write_text(json.dumps({
        "schema": "zynum-sparse-sdk-v1",
        "target": args.target,
        "integer_bits": args.integer_bits,
        "profile": "sparse.csr-csc.mv-mm.ilp64-v1" if wide else "sparse.csr-csc.mv-mm.lp64-v1",
        "thread_limit": 1,
        "symbols": SYMBOLS,
        "forwarder_inputs": REVIEWED_ILP64 if wide else REVIEWED,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
