#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stage a local standalone source tree for build and release review."""

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile


TEMPLATE = Path("distribution/standalone")
TIER_HEADER = "\nfn buildKernelTiers(\n"
TIER_END = "\nfn translateProvider("
TIER_SHA256 = "d67cdfb4b9eb37747529576bd197f71fbf8d60296a51c55345219f001f78d12c"
CONTRACT_INPUT = "test/api/public_surface_contract_test.zig"
CONTRACT_START = "\nfn applyDiagonalF64("
CONTRACT_END = "\nfn expectExplicitContract("
CONTRACT_SHA256 = "7dedc7213472ed87d7dc2876509e6eece17102eeb671f0afaa023938f3fc8e5b"
REPOSITORY_FILES = (
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/workflows/ci.yml",
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "docs/README.md",
)
SPECTRAL_SOURCE = "src/numerics/spectral/interval_recurrence.zig"
SPECTRAL_PROVENANCE = (
    (
        "//! Extracted from integrations/heteris/src/spectral.zig at Zynum",
        "//! Extracted from an earlier adapter in Zynum at revision",
    ),
    (
        "//! the moments reduction is Scientific Platform bridge code.",
        "//! the moments reduction was developed in that adapter.",
    ),
)
PRIVATE = re.compile(
    r"heteris|abplas|scientific[ _-]platform|/home/[^/\s]+/|/mnt/[a-z]/(?:Users|Project)/|"
    r"[a-z]:[\\/](?:Users|Project)[\\/]",
    re.IGNORECASE,
)
PROVENANCE = {
    "src/numerics/periodic_laplacian.zig": {
        "// Copyright (C) 2026 Scientific Platform contributors",
    },
    SPECTRAL_SOURCE: {
        "// Copyright (C) 2026 Scientific Platform contributors",
        "//! Extracted from an earlier adapter in Zynum at revision",
        "//! 98b3a671ceea1c5c9c5d282d16c0dd98bb2e73b0. Its series was adapted from",
        "//! c5cb123e55eaae683de09b0c8030837f5600f140 src/numerics/chebyshev.zig;",
        "//! the moments reduction was developed in that adapter.",
    },
}


def read_input(root, name):
    relative = PurePosixPath(name)
    if (
        relative.is_absolute()
        or not relative.parts
        or relative.as_posix() != name
        or ".." in relative.parts
        or re.fullmatch(r"[A-Za-z0-9_.+/-]+", name) is None
    ):
        raise ValueError(f"invalid source path: {name}")
    path = root / relative
    # Never read unexpected private data through an input symlink.
    if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"expected a regular source file: {name}")
    return path.read_bytes()


def kernel_tier_source(data):
    source = data.decode("utf-8").replace("\r\n", "\n")
    if source.count(TIER_HEADER) != 1 or source.count(TIER_END) != 1:
        raise ValueError("could not isolate the reviewed CPU tier builder")
    _, tail = source.split(TIER_HEADER)
    if TIER_END not in tail:
        raise ValueError("CPU tier builder source boundaries changed")
    body, _ = tail.split(TIER_END)
    declaration = (TIER_HEADER.lstrip("\n") + body.rstrip() + "\n").encode()
    if hashlib.sha256(declaration).hexdigest() != TIER_SHA256:
        raise ValueError("CPU tier builder changed and needs source-closure review")
    return declaration


def public_contract_source(data):
    source = data.decode("utf-8").replace("\r\n", "\n")
    if source.count(CONTRACT_START) != 1 or source.count(CONTRACT_END) != 1:
        raise ValueError("could not isolate the reviewed public contract")
    _, tail = source.split(CONTRACT_START)
    if CONTRACT_END not in tail:
        raise ValueError("public contract source boundaries changed")
    body, _ = tail.split(CONTRACT_END)
    declaration = (CONTRACT_START.lstrip("\n") + body.rstrip() + "\n").encode()
    if hashlib.sha256(declaration).hexdigest() != CONTRACT_SHA256:
        raise ValueError("public contract changed and needs source-closure review")
    return declaration


def public_spectral_source(data):
    for development, portable in SPECTRAL_PROVENANCE:
        original = development.encode()
        if data.splitlines().count(original) != 1:
            raise ValueError("spectral attribution changed and needs source-closure review")
        data = data.replace(original, portable.encode(), 1)
    return data


def audit(name, data):
    if PRIVATE.search(name):
        raise ValueError(f"development name or machine path in {name}")
    permitted = PROVENANCE.get(name, set())
    lines = data.decode("utf-8").splitlines()
    if not permitted <= set(lines):
        raise ValueError(f"expected provenance missing: {name}")
    for number, line in enumerate(lines, 1):
        if PRIVATE.search(line) and line not in permitted:
            raise ValueError(f"development name or machine path in {name}:{number}")


def stage_source(root, parent):
    parent = parent.resolve(strict=True)
    if not parent.is_dir() or parent.is_relative_to(root):
        raise ValueError("use an existing output directory outside the checkout")

    receipt = (TEMPLATE / "source-files.txt").as_posix()
    listing = read_input(root, receipt).decode("utf-8").splitlines()
    if not listing or listing != sorted(set(listing)):
        raise ValueError("source allowlist must be a sorted list of unique paths")
    inputs = {name: read_input(root, name) for name in listing}
    for name in ("README.md", "build.zig.in", "build.zig.zon.in", "explicit_contract.zig.in", "binary128_product.zig.in"):
        relative = (TEMPLATE / name).as_posix()
        inputs[relative] = read_input(root, relative)
    inputs["build.zig"] = read_input(root, "build.zig")
    inputs[CONTRACT_INPUT] = read_input(root, CONTRACT_INPUT)

    repository_files = {}
    for name in REPOSITORY_FILES:
        relative = (TEMPLATE / "repository" / name).as_posix()
        inputs[relative] = read_input(root, relative)
        repository_files[name] = inputs[relative]

    outputs = {name: inputs[name] for name in listing}
    generated = {
        **repository_files,
        "README.md": inputs[(TEMPLATE / "README.md").as_posix()],
        "build.zig.zon": inputs[(TEMPLATE / "build.zig.zon.in").as_posix()],
        "build.zig": inputs[(TEMPLATE / "build.zig.in").as_posix()].rstrip()
        + b"\n\n"
        + kernel_tier_source(inputs["build.zig"]),
        "test/binary128_product.zig": inputs[(TEMPLATE / "binary128_product.zig.in").as_posix()],
        "test/explicit_contract.zig": inputs[(TEMPLATE / "explicit_contract.zig.in").as_posix()].rstrip()
        + b"\n\n"
        + public_contract_source(inputs[CONTRACT_INPUT]),
    }
    if (set(generated) | {"SOURCE-SHA256SUMS"}) & set(outputs):
        raise ValueError("the allowlist conflicts with a generated root file")
    outputs.update(generated)
    outputs[SPECTRAL_SOURCE] = public_spectral_source(outputs[SPECTRAL_SOURCE])
    for name, data in outputs.items():
        audit(name, data)

    with tempfile.TemporaryDirectory(prefix=".zynum-source-", dir=parent) as temporary:
        staging = Path(temporary) / "tree"
        checksums = []
        for name, data in sorted(outputs.items()):
            destination = staging / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            checksums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        (staging / "SOURCE-SHA256SUMS").write_text("".join(checksums), encoding="utf-8", newline="\n")

        # Compare the checkout again before handing off the isolated tree.
        if listing != read_input(root, receipt).decode("utf-8").splitlines():
            raise ValueError("source allowlist changed during staging")
        for name, data in inputs.items():
            if read_input(root, name) != data:
                raise ValueError(f"source changed during staging: {name}")
        reserved = Path(tempfile.mkdtemp(prefix="zynum-source-", dir=parent))
        destination = reserved / "source"
        try:
            os.replace(staging, destination)
        except OSError:
            reserved.rmdir()
            raise
        return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="existing parent for a new local source tree")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        print(stage_source(root, arguments.output_dir))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot stage standalone source: {error}\n")


if __name__ == "__main__":
    main()
