# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare the installed BLAS symbols with the source ABI manifest."""

import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys

MANIFEST = Path("include/zynum/blas/abi_manifest.json")
COUNTS = {"fortran": 161, "cblas": 150}
PLATFORMS = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}
SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class CheckError(Exception):
    pass


def manifest_names(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["schema"] != 1 or data["blas_integer_abi"] != "LP64" or data["blas_integer_bits"] != 32:
            raise CheckError("expected an LP64 schema-1 BLAS manifest")
        names = set()
        for family, count in COUNTS.items():
            group = data[family]
            rows = group["exports"]
            if group["export_count"] != count or not isinstance(rows, list) or len(rows) != count:
                raise CheckError(f"expected {count} {family} manifest exports")
            for row in rows:
                name = row["name"]
                if not isinstance(name, str) or not SYMBOL.fullmatch(name) or name in names:
                    raise CheckError(f"invalid or duplicate {family} manifest export")
                if name.startswith("cblas_") != (family == "cblas"):
                    raise CheckError(f"invalid {family} manifest export family")
                names.add(name)
        return names
    except (OSError, KeyError, TypeError, ValueError):
        raise CheckError("cannot read a valid BLAS ABI manifest") from None


def read_file(path, limit=None):
    if not path.is_file():
        raise CheckError(f"missing library file {path.name}")
    try:
        with path.open("rb") as source:
            return source.read() if limit is None else source.read(limit)
    except OSError:
        raise CheckError(f"cannot read {path.name}") from None


def symbol_table(path, nm, *, macos, dynamic):
    head = read_file(path, 20)
    if not dynamic:
        # Thin archives retain paths to objects outside the installed prefix.
        if head[:8] != b"!<arch>\n":
            raise CheckError(f"expected a self-contained archive for {path.name}")
    elif macos:
        order = {b"\xcf\xfa\xed\xfe": "little", b"\xfe\xed\xfa\xcf": "big"}
        if head[:4] not in order or int.from_bytes(head[12:16], order[head[:4]]) != 6:
            raise CheckError(f"expected a 64-bit Mach-O dylib for {path.name}")
    else:
        order = {1: "little", 2: "big"}
        if (len(head) < 20 or head[:5] != b"\x7fELF\x02" or head[5] not in order
                or int.from_bytes(head[16:18], order[head[5]]) != 3):
            raise CheckError(f"expected a 64-bit ELF shared library for {path.name}")

    flags = ["-gU", "-P"] if macos else ["-g", "-P", "--defined-only"]
    if dynamic and not macos:
        flags.append("-D")
    try:
        result = subprocess.run([nm, *flags, str(path)], capture_output=True, check=True,
                                encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        raise CheckError(f"nm could not read {path.name}") from None
    entries = []
    for row in result.stdout.splitlines():
        line = row.strip()
        if not line or line.endswith(":"):
            continue
        fields = line.split()
        if len(fields) not in (3, 4) or len(fields[1]) != 1:
            raise CheckError(f"unexpected nm output for {path.name}")
        name, kind = fields[:2]
        if macos:
            if not name.startswith("_"):
                raise CheckError(f"unexpected Mach-O symbol for {path.name}")
            name = name[1:]
        entries.append((name, kind))
    return entries


def pe_exports(path):
    """Read the installed DLL's direct named exports without a Windows toolchain."""
    data = read_file(path)

    def unpack(fmt, offset):
        if offset < 0 or offset + struct.calcsize(fmt) > len(data):
            raise CheckError("truncated PE export data")
        return struct.unpack_from(fmt, data, offset)

    if data[:2] != b"MZ":
        raise CheckError("expected a PE DLL")
    pe, = unpack("<I", 0x3C)
    if data[pe:pe + 4] != b"PE\0\0":
        raise CheckError("invalid PE signature")
    _, count, _, _, _, optional_size, flags = unpack("<HHIIIHH", pe + 4)
    if flags & 0x2000 == 0 or not 1 <= count <= 96:
        raise CheckError("expected a PE DLL with a section table")
    optional = pe + 24
    magic, = unpack("<H", optional)
    directory_offset = {0x10B: 96, 0x20B: 112}.get(magic)
    if directory_offset is None or optional_size < directory_offset + 8:
        raise CheckError("missing PE export directory")
    directories, = unpack("<I", optional + directory_offset - 4)
    export_rva, export_size = unpack("<II", optional + directory_offset)
    if directories == 0 or export_rva == 0 or export_size < 40:
        raise CheckError("missing PE export directory")
    sections = []
    for i in range(count):
        section = optional + optional_size + i * 40
        _, virtual, size, raw = unpack("<IIII", section + 8)
        flags, = unpack("<I", section + 36)
        if size:
            if raw + size > len(data):
                raise CheckError("truncated PE section")
            sections.append((virtual, size, raw, flags))

    def locate(rva, length, *, code=False):
        for base, size, raw, flags in sections:
            offset = rva - base
            if 0 <= offset and offset + length <= size:
                if code and flags & 0x20000000 == 0:
                    raise CheckError("PE export target is not executable")
                return raw + offset, size - offset
        raise CheckError("PE export address lies outside file-backed sections")

    addr, _ = locate(export_rva, 40)
    values = unpack("<IIHHIIIIIII", addr)
    functions, names, functions_rva, names_rva, ordinals_rva = values[6:]
    if not 1 <= names == functions <= 65535:
        raise CheckError("PE export table has ordinal-only, aliased or missing names")
    name_addr, _ = locate(names_rva, names * 4)
    ordinal_addr, _ = locate(ordinals_rva, names * 2)
    function_addr, _ = locate(functions_rva, functions * 4)
    entries = []
    seen_ordinals = set()
    for index in range(names):
        ordinal, = unpack("<H", ordinal_addr + 2 * index)
        if ordinal >= functions or ordinal in seen_ordinals:
            raise CheckError("PE export has a bad or duplicated ordinal")
        seen_ordinals.add(ordinal)
        target, = unpack("<I", function_addr + 4 * ordinal)
        if target == 0 or export_rva <= target < export_rva + export_size:
            raise CheckError("expected a directly defined PE export")
        locate(target, 1, code=True)
        rva, = unpack("<I", name_addr + 4 * index)
        start, available = locate(rva, 1)
        end = data.find(b"\0", start, start + min(available, 4096))
        if end == -1:
            raise CheckError("unterminated PE export name")
        try:
            name = data[start:end].decode("ascii")
        except UnicodeError:
            raise CheckError("non-ASCII PE export name") from None
        if not SYMBOL.fullmatch(name):
            raise CheckError("malformed PE export name")
        entries.append((name, "T"))
    return entries


def private_helper(name):
    return (name in {"__dso_handle", "_mh_dylib_header"}
            or name.startswith(("zynum_internal_", "zynum_blas_amx_", "__zig_")))


def compare(expected, entries, label, *, allow_helpers=False):
    definitions = Counter(name for name, _ in entries)
    missing = expected - definitions.keys()
    extra = definitions.keys() - expected
    if allow_helpers:
        extra = {name for name in extra if not private_helper(name)}
    duplicate = {name for name in expected if definitions[name] > 1}
    noncode = {name for name, kind in entries if name in expected and kind not in {"T", "W"}}
    problems = []
    for problem, names in (("missing", missing), ("unexpected", extra),
                           ("duplicate", duplicate), ("non-code", noncode)):
        if names:
            printable = sorted(name for name in names if SYMBOL.fullmatch(name))
            sample = ", ".join(printable[:10])
            problems.append(f"{len(names)} {problem}" + (f" ({sample})" if sample else ""))
    if problems:
        raise CheckError(f"{label} has " + ", ".join(problems))


def check_loader(path, expected):
    try:
        library = ctypes.CDLL(str(path))
    except OSError:
        raise CheckError(f"native loader could not open {path.name}") from None
    missing = [name for name in sorted(expected) if getattr(library, name, None) is None]
    if missing:
        raise CheckError(f"native loader could not resolve {len(missing)} exports ({', '.join(missing[:10])})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True, help="relocated SDK installation")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="source ABI manifest")
    parser.add_argument("--nm", default="nm", help="system nm (or compatible llvm-nm)")
    parser.add_argument("--target", choices=tuple(PLATFORMS.values()),
                        help="inspect a different platform's table without loading it")
    args = parser.parse_args(argv)
    host = PLATFORMS.get(platform.system())
    target = args.target or host
    try:
        if target is None:
            raise CheckError("native ABI checks support Linux, macOS and Windows")
        expected = manifest_names(args.manifest)
        prefix = args.prefix.resolve()
        if target == "windows":
            shared = prefix / "bin/zynum_blas.dll"
            compare(expected, pe_exports(shared), shared.name)
        else:
            macos = target == "macos"
            shared = prefix / "lib" / ("libzynum_blas.dylib" if macos else "libzynum_blas.so")
            archive = prefix / "lib/libzynum_blas.a"
            compare(expected, symbol_table(shared, args.nm, macos=macos, dynamic=True), shared.name,
                    allow_helpers=macos)
            compare(expected, symbol_table(archive, args.nm, macos=macos, dynamic=False),
                    archive.name, allow_helpers=True)
        if target == host:
            check_loader(shared, expected)
        installed = "shared" if target == "windows" else "shared and static"
        mode = "native loader checked" if target == host else "cross-target symbol tables only"
        print(f"Verified {len(expected)} BLAS exports in {target} {installed} libraries ({mode})")
        return 0
    except CheckError as error:
        print(f"BLAS export check failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
