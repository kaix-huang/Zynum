# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Assemble a single, target-specific export list for the standard SDK."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def merge(blas, lapacke, fftw):
    if blas["blas_integer_abi"] != "LP64" or lapacke["abi"]["integer_bits"] != 32:
        raise ValueError("Expected 32-bit BLAS and LAPACKE integers")
    if fftw["target"] != lapacke["target"] or fftw["target"] not in {
        "linux-x86_64-sysv-lp64-v1", "apple-arm64-default-c-v1"
    }:
        raise ValueError("ABI target mismatch")
    interfaces = {
        "cblas": [item["name"] for item in blas["cblas"]["exports"]],
        "fortran_blas": [item["name"] for item in blas["fortran"]["exports"]],
        "lapacke": lapacke["public_exports"],
        "fortran_lapack": sorted(
            symbol.removeprefix("LAPACKE_").removesuffix("_work") + "_"
            for symbol in lapacke["public_exports"]
            if symbol.startswith("LAPACKE_") and symbol.endswith("_work")
        ),
        "fftw3": fftw["symbols"],
    }
    names = set()
    counts = {"cblas": 157, "fortran_blas": 161, "lapacke": 17, "fortran_lapack": 8, "fftw3": 48}
    if interfaces.keys() != counts.keys():
        raise ValueError("Unexpected standard interfaces")
    for name, group in interfaces.items():
        if len(group) != counts[name]:
            raise ValueError("Unexpected interface size")
        for symbol in group:
            if not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", symbol) or symbol in names:
                raise ValueError(f"Duplicate or invalid public name: {symbol!r}")
            names.add(symbol)
    return {
        "schema": "zynum-standard-sdk-v1",
        "target": fftw["target"],
        "integer_bits": 32,
        "cblas_index": "size_t",
        "owner": "standalone-compatibility",
        "thread_limit": 1,
        "interfaces": interfaces,
        "symbols": sorted(names),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs=3, type=Path, metavar="INPUT")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    inputs = [path.read_bytes() for path in args.manifests]
    profile = merge(*(json.loads(data) for data in inputs))
    profile["input_sha256"] = dict(zip(
        ("blas", "lapacke", "fftw"), [sha256(data).hexdigest() for data in inputs]
    ))
    out = args.destination
    out.mkdir(parents=True, exist_ok=True)
    names = profile["symbols"]
    (out / "exports.macho").write_text("".join(f"_{symbol}\n" for symbol in names))
    (out / "exports.map").write_text(
        "ZYNUM_STANDARD_1 {\n    global:\n"
        + "".join(f"        {symbol};\n" for symbol in names)
        + "    local: *;\n};\n"
    )
    (out / "abi_manifest.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    main()
