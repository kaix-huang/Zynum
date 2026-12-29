#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Package an installed x86-64 Linux CPU SDK with GNU binutils."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile

from export_names import expected_exports


LIB = "libzynum_cpu"
SHARED = f"lib/{LIB}.so.1.0.0"
STATIC = f"lib/{LIB}.a"
CMAKE_CONFIG = "lib/cmake/ZynumCPU/ZynumCPUConfig.cmake"
FILES = (
    "include/zynum/status.h",
    "include/zynum/views.h",
    "include/zynum/cpu.h",
    "include/zynum/dense.h",
    "include/zynum/grid.h",
    "include/zynum/sparse.h",
    "include/zynum/spectral.h",
    "include/zynum/fourier.h",
    "lib/pkgconfig/zynum_cpu.pc",
    "share/licenses/zynum/COPYING",
    "share/licenses/zynum/LICENSE",
    "share/licenses/zynum/ZIG-MIT",
)
LINKS = {
    f"lib/{LIB}.so": f"{LIB}.so.1",
    f"lib/{LIB}.so.1": f"{LIB}.so.1.0.0",
}
SYSTEM_ELF_LIBRARIES = {
    "ld-linux-x86-64.so.2",
    "libc.so.6",
    "libdl.so.2",
    "libgcc_s.so.1",
    "libm.so.6",
    "libpthread.so.0",
}


def run(*arguments, cwd=None, output=None):
    result = subprocess.run(
        arguments,
        cwd=cwd,
        stdout=subprocess.PIPE if output is None else output,
        stderr=subprocess.PIPE,
        check=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    return result.stdout.decode("utf-8") if output is None else ""


def installed_file(prefix, relative):
    path = prefix / relative
    if not stat.S_ISREG(path.lstat().st_mode) or not path.resolve().is_relative_to(prefix):
        raise ValueError(f"expected an installed regular file: {relative}")
    return path


def installed_metadata(prefix):
    if os.path.lexists(prefix / CMAKE_CONFIG):
        return (*FILES, CMAKE_CONFIG, "lib/cmake/ZynumCPU/ZynumCPUConfigVersion.cmake",
                "lib/cmake/ZynumCPU/ZynumSDKTargets.cmake")
    return FILES


def require_elf(path, kind):
    info = run("readelf", "-h", path)
    elf_class = re.search(r"(?m)^\s*Class:\s+ELF64\s*$", info)
    elf_machine = re.search(r"(?m)^\s*Machine:\s+Advanced Micro Devices X86-64\s*$", info)
    elf_kind = re.search(rf"(?m)^\s*Type:\s+{kind}\b", info)
    if not (elf_class and elf_machine and elf_kind):
        raise ValueError(f"expected an x86-64 ELF {kind} in {path.name}")


def normalize_local_labels(path, symbol_map):
    # Zig's anonymous labels can have different numeric IDs across builds.
    # Symbol and section table order gives the labels reproducible names.
    names = {}
    for row in run("readelf", "-Ws", path).splitlines():
        fields = row.split()
        if len(fields) == 8 and fields[4] == "LOCAL" and re.fullmatch(r"__anon_[0-9]+", fields[7]):
            names.setdefault(fields[7], f".Lzynum.anon.{len(names)}")

    arguments = []
    if names:
        symbol_map.write_text("".join(f"{old} {new}\n" for old, new in names.items()), encoding="ascii")
        arguments.append(f"--redefine-syms={symbol_map}")
    for row in run("readelf", "-WS", path).splitlines():
        section = re.match(r"\s*\[\s*([0-9]+)\]\s+(\S+)\s+(\S+)", row)
        if section is None:
            continue
        index, name, kind = section.groups()
        anonymous = re.fullmatch(r"([.\w]+\.)__anon_[0-9]+", name)
        if anonymous is not None and kind not in {"REL", "RELA"}:
            arguments.extend(("--rename-section", f"{name}={anonymous[1]}zynum.anon.{index}"))
    if arguments:
        run("objcopy", *arguments, path)


def normalize_archive(source, target, scratch):
    with source.open("rb") as stream:
        if stream.read(8) != b"!<arch>\n":
            raise ValueError("expected a regular static archive")
    objects = scratch / "objects"
    objects.mkdir()
    raw = scratch / "member.o"
    names = []
    seen = set()
    for member in run("ar", "t", source).splitlines():
        name = PurePosixPath(member).name
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*\.o", name) or name in seen:
            raise ValueError("invalid or duplicate static archive member basename")
        if member.startswith(("-", "@")) or any(c in member for c in ("\\", "\x00", "\r", "\t")):
            raise ValueError("invalid static archive member path")
        with raw.open("wb") as stream:
            run("ar", "pP", source, member, output=stream)
        require_elf(raw, "REL")
        stripped = objects / name
        run("objcopy", "--strip-debug", raw, stripped)
        normalize_local_labels(stripped, scratch / "anonymous-symbols.txt")
        stripped.chmod(0o644)
        names.append(name)
        seen.add(name)
    if not names:
        raise ValueError("empty static archive")
    run("ar", "rcsD", target, *names, cwd=objects)
    if run("ar", "t", target).splitlines() != names:
        raise ValueError("normalized static archive member order differs from input")


def symbol_names(listing):
    return {fields[-1] for line in listing.splitlines() if len(fields := line.split()) >= 3}


def check_artifacts(shared, archive, expected):
    require_elf(shared, "DYN")
    dynamic = run("readelf", "-d", shared)
    sonames = re.findall(r"\(SONAME\).*\[([^\]]+)\]", dynamic)
    dependencies = set(re.findall(r"\(NEEDED\).*\[([^\]]+)\]", dynamic))
    if sonames != [f"{LIB}.so.1"] or re.search(r"\((?:RUNPATH|RPATH)\)", dynamic):
        raise ValueError("unexpected shared library SONAME or search path")
    if "libc.so.6" not in dependencies or dependencies - SYSTEM_ELF_LIBRARIES:
        raise ValueError("unexpected shared library dependencies")

    if symbol_names(run("nm", "-D", "--defined-only", shared)) != expected:
        raise ValueError("shared library exports differ from the CPU SDK export definition")
    if symbol_names(run("nm", "-g", "--defined-only", archive)) != expected:
        raise ValueError("static archive exports differ from the CPU SDK export definition")
    if re.search(r"(?m)^\s*U\s+__[a-zA-Z0-9_]*tf[a-zA-Z0-9_]*$", run("nm", "-u", archive)):
        raise ValueError("static archive leaves binary128 compiler helpers unresolved")


def write_archive(stage, destination):
    with destination.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
                for path in sorted(stage.rglob("*")):
                    name = (Path("zynum-cpu") / path.relative_to(stage)).as_posix()
                    entry = tarfile.TarInfo(name)
                    if path.is_symlink():
                        entry.type = tarfile.SYMTYPE
                        entry.linkname = os.readlink(path)
                        entry.mode = 0o777
                        archive.addfile(entry)
                    elif path.is_dir():
                        entry.type = tarfile.DIRTYPE
                        entry.mode = 0o755
                        archive.addfile(entry)
                    else:
                        entry.size = path.stat().st_size
                        entry.mode = 0o644
                        with path.open("rb") as payload:
                            archive.addfile(entry, payload)


def package(prefix, output, source_hash, rejected_literals):
    # Resolve a specific install, never walk its unmanaged files.
    prefix = prefix.resolve(strict=True)
    destination = output.parent.resolve(strict=True) / output.name
    if not prefix.is_dir() or destination.is_relative_to(prefix):
        raise ValueError("select an install directory and an output outside it")
    if os.path.lexists(destination):
        raise FileExistsError("release archive destination already exists")
    if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise ValueError("--source-sha256 must be 64 lowercase hexadecimal digits")
    if any(not text for text in rejected_literals):
        raise ValueError("--reject-literal cannot be empty")
    rejected = [os.fsencode(prefix).lower(), *(text.encode("utf-8").lower() for text in rejected_literals)]

    expected = expected_exports()
    files = installed_metadata(prefix)
    with tempfile.TemporaryDirectory(prefix=".zynum-cpu-", dir=destination.parent) as temporary:
        scratch = Path(temporary)
        stage = scratch / "payload"
        for rel in (*files, SHARED, STATIC):
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        for rel in files:
            shutil.copyfile(installed_file(prefix, rel), stage / rel)
        # Local symbols can contain compiler-generated IDs that vary across clean builds.
        run("objcopy", "--strip-unneeded", installed_file(prefix, SHARED), stage / SHARED)
        normalize_archive(installed_file(prefix, STATIC), stage / STATIC, scratch)
        check_artifacts(stage / SHARED, stage / STATIC, expected)
        for rel, target in LINKS.items():
            (stage / rel).symlink_to(target)

        source_receipt = {"abi_revision": 1, "build_input_manifest_sha256": source_hash, "target": "x86_64-linux-gnu"}
        (stage / "SOURCE.json").write_text(json.dumps(source_receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        checksums = []
        for rel in sorted((*files, SHARED, STATIC, "SOURCE.json")):
            data = (stage / rel).read_bytes()
            searchable = data.lower()
            if any(literal in searchable for literal in rejected):
                raise ValueError(f"excluded metadata found in {rel}")
            checksums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}\n")
        (stage / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8")
        packed = scratch / "zynum-cpu.tar.gz"
        write_archive(stage, packed)
        # The destination is published only after success. link never overwrites.
        os.link(packed, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True, help="local CPU SDK install prefix")
    parser.add_argument("--output", type=Path, required=True, help="new .tar.gz path outside the install")
    parser.add_argument("--source-sha256", required=True, help="SHA-256 of the caller's build input manifest")
    parser.add_argument("--reject-literal", action="append", default=[], help="text to exclude from shipped files, ignoring ASCII case")
    args = parser.parse_args()
    try:
        package(args.prefix, args.output, args.source_sha256, args.reject_literal)
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode("utf-8", errors="replace").strip()
        parser.exit(1, f"Package tool failed: {message or exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot package CPU SDK: {exc}\n")


if __name__ == "__main__":
    main()
