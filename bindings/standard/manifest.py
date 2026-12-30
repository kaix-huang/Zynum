# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Assemble a single, target-specific export list for the standard SDK."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def merge(blas, lapacke, fftw, sparse):
    if blas["blas_integer_abi"] != "LP64" or lapacke["abi"]["integer_bits"] != 32:
        raise ValueError("Expected 32-bit BLAS and LAPACKE integers")
    if fftw["target"] != lapacke["target"] or fftw["target"] not in {
        "linux-x86_64-sysv-lp64-v1", "apple-arm64-default-c-v1"
    }:
        raise ValueError("ABI target mismatch")
    if (sparse["schema"] != "zynum-sparse-sdk-v1" or sparse["target"] != fftw["target"]
            or sparse["thread_limit"] != 1 or sparse["integer_bits"] != 32
            or sparse["profile"] != "sparse.csr-csc.mv-mm.lp64-v1"):
        raise ValueError("Incompatible sparse SDK")
    wide = sparse["explicit64"]
    ordinary = [name for name in sparse["symbols"] if not name.endswith("_64")]
    if (wide["integer_bits"] != 64 or wide["profile"] != "sparse.csr-csc.mv-mm.explicit64-v1"
            or wide["symbols"] != sorted(name + "_64" for name in ordinary)
            or sparse["symbols"] != sorted(ordinary + wide["symbols"])):
        raise ValueError("Incompatible explicit 64-bit sparse interface")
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
        "sparse": ordinary,
        "sparse_explicit64": wide["symbols"],
    }
    names = set()
    counts = {
        "cblas": 157, "fortran_blas": 161, "lapacke": 29, "fortran_lapack": 14,
        "fftw3": 48, "sparse": 25, "sparse_explicit64": 25,
    }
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


def version_script(profile):
    """Preserve the base symbol versions of already linked LP64 clients."""
    sparse = set(profile["interfaces"]["sparse"])
    wide = set(profile["interfaces"]["sparse_explicit64"])
    # The factorization and solve entry points appeared together. Give both
    # the Fortran and LAPACKE forms the same minimum loader requirement.
    reuse = {
        symbol
        for scalar in ("d", "z")
        for op in ("getrf", "getrs", "potrs")
        for symbol in (f"{scalar}{op}_", f"LAPACKE_{scalar}{op}", f"LAPACKE_{scalar}{op}_work")
    }
    if not reuse.issubset(profile["symbols"]):
        raise ValueError("Incomplete LU and Cholesky entry points")
    base = sorted(set(profile["symbols"]) - sparse - wide - reuse)

    def exports(symbols):
        return "".join(f"        {symbol};\n" for symbol in symbols)

    # Each extension has a loader requirement even under lazy binding.
    # Plain objects retain unversioned references for provider selection.
    return (
        "ZYNUM_STANDARD_1 {\n    global:\n" + exports(base) +
        "    local: *;\n};\n"
        "ZYNUM_STANDARD_1.1 {\n    global:\n" + exports(sorted(sparse)) +
        "} ZYNUM_STANDARD_1;\n"
        "ZYNUM_STANDARD_1.2 {\n    global:\n" + exports(sorted(wide)) +
        "} ZYNUM_STANDARD_1.1;\n"
        "ZYNUM_STANDARD_1.3 {\n    global:\n" + exports(sorted(reuse)) +
        "} ZYNUM_STANDARD_1.2;\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs=4, type=Path, metavar="INPUT")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    inputs = [path.read_bytes() for path in args.manifests]
    profile = merge(*(json.loads(data) for data in inputs))
    profile["input_sha256"] = dict(zip(
        ("blas", "lapacke", "fftw", "sparse"), [sha256(data).hexdigest() for data in inputs]
    ))
    out = args.destination
    out.mkdir(parents=True, exist_ok=True)
    names = profile["symbols"]
    (out / "exports.macho").write_text("".join(f"_{symbol}\n" for symbol in names))
    (out / "exports.map").write_text(version_script(profile))
    (out / "abi_manifest.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    main()
