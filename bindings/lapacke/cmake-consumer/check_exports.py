#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the installed SDK symbols against the expected finite C contract."""
import argparse
import json
from pathlib import Path
import subprocess

EXPECTED = {
    f"LAPACKE_{driver}{suffix}"
    for driver in ("dgesv", "dstev", "dgelsd", "dpotrf", "zpotrf", "dgesvd", "dsyevd", "zheev",
                   "dgetrf", "zgetrf", "dgetrs", "zgetrs", "dpotrs", "zpotrs")
    for suffix in ("", "_work")
} | {"lapack_make_complex_double"}


def symbols(nm, flags, library, macho):
    output = subprocess.check_output([nm, *flags, str(library)], text=True)
    names = set()
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 3 and len(fields[-2]) == 1:
            name = fields[-1]
            names.add(name.removeprefix("_") if macho else name)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nm", required=True)
    parser.add_argument("--format", choices=("macho", "elf"), required=True)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("shared", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    declared = manifest["public_exports"]
    if len(declared) != len(EXPECTED) or set(declared) != EXPECTED:
        raise ValueError("The manifest has an unexpected public export set")
    macho = args.format == "macho"
    actual = symbols(args.nm, ["-gU"] if macho else ["-g", "--dynamic", "--defined-only"],
                     args.shared, macho)
    if actual != EXPECTED:
        raise ValueError(f"Shared export mismatch: {sorted(actual ^ EXPECTED)}")
    archive = symbols(args.nm, ["-gU"] if macho else ["-g", "--defined-only"],
                      args.archive, macho)
    if archive != EXPECTED:
        raise ValueError(f"Static export mismatch: {sorted(archive ^ EXPECTED)}")
    print(f"SDK export contract passed ({len(EXPECTED)} symbols)")


if __name__ == "__main__":
    main()
