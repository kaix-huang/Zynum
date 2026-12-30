# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Project reviewed ordinary and optional explicit-width Sparse ABIs onto the host SDK."""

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


def project_explicit64(header, source64, header64, target):
    """Use the reviewed ILP64 forwarding source with the explicit _64 names."""
    zig64, projected64 = project(source64, header64, target, 64)
    zig64, count = re.subn(
        r'(@export\([^\n]*\.name = ")(\w+)(")',
        lambda match: match[1] + match[2] + "_64" + match[3],
        zig64,
    )
    explicit_symbols = [name + "_64" for name in SYMBOLS]
    exports = re.findall(r'@export\([^\n]*\.name = "(\w+)"', zig64)
    if count != len(SYMBOLS) or sorted(exports) != explicit_symbols:
        raise ValueError("Explicit64 export projection drift")

    prototypes = re.findall(r"^sparse_status_t \w+\([^\n]*\);$", projected64, re.M)
    declarations = [
        re.sub(
            r"^(sparse_status_t )(\w+)(\()", r"\g<1>\g<2>_64\g<3>",
            re.sub(r"\bMKL_INT\b", "MKL_INT64", prototype),
        )
        for prototype in prototypes
    ]
    names = re.findall(r"^sparse_status_t (\w+)\(", "\n".join(declarations), re.M)
    if sorted(names) != explicit_symbols:
        raise ValueError("Explicit64 declaration projection drift")

    marker = "#define ZYNUM_SPARSE_ABI_VERSION 1\n"
    integer = "#ifndef MKL_INT\n#define MKL_INT int\n#endif\n"
    checks = "#undef ZYNUM_SPARSE_ASSERT\n"
    suffix = '#ifdef __cplusplus\n}\n#endif\n#endif\n'
    if any(header.count(anchor) != 1 for anchor in (marker, integer, checks, suffix)):
        raise ValueError("Explicit64 header insertion points changed")
    header = header.replace(marker, marker + "#define ZYNUM_SPARSE_EXPLICIT64 1\n")
    # This block is already inside the vendor-type guard; when vendor types
    # are available use their existing declaration and verify its exact ABI.
    header = header.replace(
        integer, integer + "#ifndef MKL_INT64\n#define MKL_INT64 long long int\n#endif\n"
    )
    header = header.replace(
        checks,
        'ZYNUM_SPARSE_ASSERT(sizeof(MKL_INT64) == 8 && ZYNUM_SPARSE_ALIGN(MKL_INT64) == 8 && '
        '((MKL_INT64)-1) < 0, "signed explicit64 integer layout");\n'
        '#ifdef __cplusplus\n'
        'ZYNUM_SPARSE_ASSERT((std::is_same<MKL_INT64, long long int>::value), "explicit64 integer type");\n'
        '#else\n'
        'ZYNUM_SPARSE_ASSERT(_Generic((MKL_INT64)0, long long int: 1, default: 0), "explicit64 integer type");\n'
        '#endif\n' + checks,
    )
    header = header.replace(suffix, "\n".join(declarations) + "\n" + suffix)
    return zig64, header, explicit_symbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(APPLE, LINUX))
    parser.add_argument("--integer-bits", type=int, choices=(32, 64), default=32)
    parser.add_argument("--explicit64", nargs=2, type=Path,
                        metavar=("ILP64_EXPORTS", "ILP64_HEADER"))
    parser.add_argument("source", type=Path)
    parser.add_argument("header", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.explicit64 and args.integer_bits != 32:
        parser.error("--explicit64 requires the ordinary LP64 interface")
    zig, h = project(
        args.source.read_bytes(), args.header.read_bytes(), args.target, args.integer_bits
    )
    wide = args.integer_bits == 64
    symbols = SYMBOLS
    version_map = (
        ("ZYNUM_SPARSE_ILP64_1" if wide else "ZYNUM_SPARSE_1") + " {\n    global:\n"
        + "".join(f"        {s};\n" for s in SYMBOLS)
        + "    local: *;\n};\n"
    )
    explicit_manifest = None
    if args.explicit64:
        source64, header64 = args.explicit64
        zig64, h, explicit_symbols = project_explicit64(
            h, source64.read_bytes(), header64.read_bytes(), args.target
        )
        zig += '\ncomptime {\n    _ = @import("explicit64.zig");\n}\n'
        symbols = sorted(SYMBOLS + explicit_symbols)
        version_map += (
            "ZYNUM_SPARSE_1.1 {\n    global:\n"
            + "".join(f"        {s};\n" for s in explicit_symbols)
            + "} ZYNUM_SPARSE_1;\n"
        )
        explicit_manifest = {
            "profile": "sparse.csr-csc.mv-mm.explicit64-v1",
            "integer_bits": 64,
            "symbols": explicit_symbols,
            "forwarder_inputs": REVIEWED_ILP64,
        }
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "exports.zig").write_text(zig)
    if explicit_manifest is not None:
        (out / "explicit64.zig").write_text(zig64)
    (out / "mkl_spblas.h").write_text(h)
    (out / "exports.macho").write_text("".join(f"_{s}\n" for s in symbols))
    (out / "exports.map").write_text(version_map)
    manifest = {
        "schema": "zynum-sparse-sdk-v1",
        "target": args.target,
        "integer_bits": args.integer_bits,
        "profile": "sparse.csr-csc.mv-mm.ilp64-v1" if wide else "sparse.csr-csc.mv-mm.lp64-v1",
        "thread_limit": 1,
        "symbols": symbols,
        "forwarder_inputs": REVIEWED_ILP64 if wide else REVIEWED,
    }
    if explicit_manifest is not None:
        manifest["explicit64"] = explicit_manifest
    (out / "abi_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
