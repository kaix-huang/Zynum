#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Package an installed x86-64 Windows CPU SDK."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import re
import struct
import subprocess
import tempfile
import zipfile

from export_names import expected_exports
from package_linux import installed_file, installed_metadata, run, symbol_names

DLL = "bin/zynum_cpu.dll"
IMPORT = "lib/zynum_cpu.lib"
STATIC = "lib/static/zynum_cpu.lib"
AMD64 = b"\x64\x86"
BIG_COFF = b"\0\0\xff\xff"
LOCAL_PATH_PATTERN = re.compile(r"(?:[a-z]:[/\\][\w .+-]{1,40}[/\\]|/(?:home|users|tmp|root|mnt/[a-z])/|//wsl[^/]{0,12}/)", re.I)


def archive_records(path):
    data = path.read_bytes()
    if not data.startswith(b"!<arch>\n"):
        raise ValueError(f"expected a regular library archive in {path.name}")
    position = 8
    while position < len(data):
        header = data[position:position + 60]
        if len(header) != 60 or not header.endswith(b"\x60\n"):
            raise ValueError("invalid archive member header")
        tag = header[:16].rstrip()
        size = int(header[48:58])
        offset = position
        start = offset + 60
        end = start + size
        position = end + size % 2
        if size < 0 or position > len(data):
            raise ValueError("invalid archive member extent")
        yield offset, tag, data[start:end]


def archive_members(records, allow_dll=False):
    long_names = b""
    for member_offset, tag, content in records:
        if tag in (b"/", b"/SYM64/"):
            continue
        if tag == b"//":
            if long_names:
                raise ValueError("duplicate archive member name table")
            long_names = content
            continue
        if tag.startswith(b"/"):
            offset = int(tag[1:])
            if not 0 <= offset < len(long_names):
                raise ValueError("invalid archive member name offset")
            tag = re.split(rb"\0|\n", long_names[offset:], maxsplit=1)[0]
        name = PureWindowsPath(tag.removesuffix(b"/").decode("utf-8")).name
        suffix = "obj|o|dll" if allow_dll else "obj|o"
        if not re.fullmatch(rf"[A-Za-z0-9_][A-Za-z0-9_.+-]*\.(?:{suffix})", name, re.I):
            raise ValueError("invalid archive member name")
        yield member_offset, name, content


def normalize_archive(source, archive, scratch, zig, objcopy, objdump):
    names = []
    seen = set()
    raw = scratch / "raw.obj"
    objects = scratch / "objects"
    objects.mkdir()
    for _, name, content in archive_members(archive_records(source)):
        if name.lower() in seen:
            raise ValueError("duplicate normalized member basename")
        big = content.startswith(BIG_COFF) and content[4:6] != b"\0\0" and content[6:8] == AMD64
        if len(content) < 20 or not (content.startswith(AMD64) or big):
            raise ValueError("expected an AMD64 static object")
        raw.write_bytes(content)
        stripped = objects / name
        run(objcopy, "--strip-debug", raw, stripped)
        sections = run(objdump, "-h", stripped)
        if re.search(r"(?m)^\s*\d+\s+\.(?:z?debug|dwarf)", sections):
            raise ValueError("static object retains debug sections")
        stripped.chmod(0o644)
        names.append(name)
        seen.add(name.lower())
    if not names:
        raise ValueError("empty static archive")
    run(zig, "ar", "--format=coff", "rcsD", archive, *names, cwd=objects)
    actual = run(zig, "ar", "t", archive).splitlines()
    if actual != names:
        raise ValueError("canonical archive member order differs from input")
    return names


def check_dll(dll, objdump, expected):
    listing = run(objdump, "-p", dll)
    if "file format pei-x86-64" not in listing or "DLL" not in listing.split("Time/Date", 1)[0]:
        raise ValueError("expected an AMD64 Windows DLL")
    if "[Ordinal/Name Pointer] Table" not in listing:
        raise ValueError("missing DLL name pointer table")
    table = listing.split("[Ordinal/Name Pointer] Table", 1)[1].split("\n\n", 1)[0]
    exports = re.findall(r"(?m)^\s*\[\s*\d+\]\s+(?:\+base\[\s*\d+\]\s+)?(?:[0-9a-fA-F]{4}\s+)?(\w+)\s*$", table)
    count = re.search(r"(?m)^\s+Export Address Table\s+([0-9a-fA-F]+)\s*$", listing)
    if not count or int(count[1], 16) != len(expected) or "Forwarder RVA" in listing:
        raise ValueError("unexpected PE export address table")
    if len(exports) != len(expected) or set(exports) != expected:
        raise ValueError("DLL exports differ from the CPU SDK export definition")
    sections = run(objdump, "-h", dll)
    if "RSDS signature" in listing or re.search(r"(?m)^\s*\d+\s+\.(?:z?debug|dwarf)", sections):
        raise ValueError("DLL contains debug information; build with -Dstrip=true")


def check_import_indexes(records, indexed):
    if [tag for _, tag, _ in records[:2]] != [b"/", b"/"] or any(
        tag in (b"/", b"/SYM64/") for _, tag, _ in records[2:]
    ):
        raise ValueError("expected two leading COFF linker indexes")
    first, second = (content for _, _, content in records[:2])
    count = len(indexed)
    first_names = 4 + 4 * count
    if first[:4] != struct.pack(">I", count) or len(first) <= first_names:
        raise ValueError("invalid first COFF linker index size")
    offsets = struct.unpack_from(f">{count}I", first, 4)
    symbols = first[first_names:].split(b"\0")
    if (offsets != tuple(sorted(indexed.values())) or symbols[-1] != b""
            or len(symbols) != count + 1 or dict(zip(symbols[:-1], offsets)) != indexed):
        raise ValueError("invalid first COFF linker symbol mapping")

    # The second index lists object offsets once and uses one-based member indices.
    members = sorted(set(indexed.values()))
    names = sorted(indexed)
    member_indices = {offset: ordinal for ordinal, offset in enumerate(members, 1)}
    indices = [member_indices[indexed[name]] for name in names]
    directory = struct.pack(f"<{len(members) + 2}I{count}H", len(members), *members, count, *indices)
    if second != directory + b"\0".join(names) + b"\0":
        raise ValueError("invalid second COFF linker symbol mapping")


def check_import_library(path, expected, scratch, nm):
    records = list(archive_records(path))
    imports = []
    descriptors = []
    indexed = {}
    for offset, name, object_data in archive_members(records, allow_dll=True):
        if name.casefold() != "zynum_cpu.dll":
            raise ValueError("unexpected import library member name")
        if object_data.startswith(AMD64):
            descriptor = scratch / "import-descriptor.obj"
            descriptor.write_bytes(object_data)
            names = symbol_names(run(nm, "-g", "--defined-only", descriptor))
            if len(names) != 1:
                raise ValueError("unexpected AMD64 import descriptor")
            descriptors.extend(names)
            indexed[names.pop().encode("ascii")] = offset
            continue
        if len(object_data) < 20 or not object_data.startswith(BIG_COFF) or object_data[4:8] != b"\0\0" + AMD64:
            raise ValueError("expected an AMD64 short COFF import")
        _, length, _, type_info = struct.unpack_from("<IIHH", object_data, 8)
        fields = object_data[20:].split(b"\0")
        if len(object_data) != 20 + length or type_info != 4 or len(fields) != 3 or fields[1:] != [b"zynum_cpu.dll", b""]:
            raise ValueError("invalid named code import")
        imports.append(fields[0].decode("ascii"))
        indexed[fields[0]] = offset
        indexed[b"__imp_" + fields[0]] = offset
    descriptor_set = {
        "__IMPORT_DESCRIPTOR_zynum_cpu", "__NULL_IMPORT_DESCRIPTOR", "\x7fzynum_cpu_NULL_THUNK_DATA",
    }
    if len(descriptors) != len(descriptor_set) or set(descriptors) != descriptor_set:
        raise ValueError("unexpected CPU SDK import descriptor set")
    if len(imports) != len(expected) or set(imports) != expected:
        raise ValueError("import library symbols differ from the CPU SDK export definition")
    check_import_indexes(records, indexed)


def path_text(text):
    return text.replace("\\", "/").casefold()


def check_privacy(payload, reject_literals):
    needles = [path_text(literal) for literal in reject_literals]
    for path, content in payload.items():
        texts = (content.decode("utf-8", errors="replace"),
                 content.decode("utf-16-le", errors="replace"),
                 content[1:].decode("utf-16-le", errors="replace"))
        for text in map(path_text, texts):
            if LOCAL_PATH_PATTERN.search(text) or any(literal in text for literal in needles):
                raise ValueError(f"local or rejected text in {path}")


def write_zip(payload, output):
    with output.open("xb") as stream:
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, content in sorted(payload.items()):
                entry = zipfile.ZipInfo(f"zynum-cpu/{name}", date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def package(prefix, output, source_hash, reject_literals, zig="zig", objcopy="objcopy", objdump="objdump", nm="nm"):
    prefix = prefix.resolve(strict=True)
    output = output.parent.resolve(strict=True) / output.name
    if not prefix.is_dir() or output.is_relative_to(prefix):
        raise ValueError("select an installed prefix and an output outside it")
    if os.path.lexists(output):
        raise FileExistsError("release archive destination already exists")
    if not re.fullmatch(r"[0-9a-f]{64}", source_hash) or any(not value for value in reject_literals):
        raise ValueError("invalid source digest or rejected literal")
    zig_version = run(zig, "version").strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?", zig_version):
        raise ValueError("invalid Zig version output")
    if (prefix / "bin/zynum_cpu.pdb").exists():
        raise ValueError("build a fresh install with -Dstrip=true before packaging")
    expected = expected_exports()
    dll = installed_file(prefix, DLL)
    imports = installed_file(prefix, IMPORT)
    original = installed_file(prefix, STATIC)
    check_dll(dll, objdump, expected)
    payload = {name: installed_file(prefix, name).read_bytes() for name in (*installed_metadata(prefix), DLL, IMPORT)}
    with tempfile.TemporaryDirectory(prefix=".zynum-coff-", dir=output.parent) as directory:
        scratch = Path(directory)
        normalized = scratch / "zynum_cpu.lib"
        normalize_archive(original, normalized, scratch, zig, objcopy, objdump)
        check_import_library(imports, expected, scratch, nm)
        if not expected <= symbol_names(run(nm, "-g", "--defined-only", normalized)):
            raise ValueError("normalized library is missing CPU SDK exports")
        payload[STATIC] = normalized.read_bytes()
    check_privacy(payload, (str(prefix), *reject_literals))
    payload["SOURCE.json"] = (json.dumps({
        "abi_revision": 1, "build_input_manifest_sha256": source_hash,
        "target": "x86_64-windows-gnu", "zig_version": zig_version,
    }, sort_keys=True, indent=2) + "\n").encode()
    payload["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(payload.items())
    ).encode()
    with tempfile.TemporaryDirectory(prefix=".zynum-cpu-", dir=output.parent) as temporary:
        packed = Path(temporary) / "zynum-cpu.zip"
        write_zip(payload, packed)
        os.link(packed, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--reject-literal", action="append", default=[])
    parser.add_argument("--zig", default="zig")
    parser.add_argument("--objcopy", default="objcopy", help="GNU objcopy with AMD64 COFF support")
    parser.add_argument("--objdump", default="objdump", help="GNU objdump with AMD64 PE and COFF support")
    parser.add_argument("--nm", default="nm", help="GNU nm with AMD64 COFF support")
    args = parser.parse_args()
    try:
        package(args.prefix, args.output, args.source_sha256, args.reject_literal,
                args.zig, args.objcopy, args.objdump, args.nm)
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode("utf-8", errors="replace").strip()
        parser.exit(1, f"Package tool failed: {message or exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot package CPU SDK: {exc}\n")


if __name__ == "__main__":
    main()
