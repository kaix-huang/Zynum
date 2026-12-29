#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stage a local standalone source tree for build and release review."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile


TEMPLATE = Path("distribution/standalone")
TIER_HEADER = "\nfn buildKernelTiers(\n"
TIER_END = "\nfn translateProvider("
TIER_SHA256 = "f0c0178921965c3fc66880db69c07b29ca29abaa45d60ecca78dc08c566b1b49"
CONTRACT_INPUT = "test/api/public_surface_contract_test.zig"
CONTRACT_START = "\nfn applyDiagonalF64("
CONTRACT_END = "\nfn expectExplicitContract("
CONTRACT_SHA256 = "e08d0ddae6e6f6c54cc759e13aa20bd1e5fe8253032522b29e64d35aa6df35fa"
REPOSITORY_FILES = (
    ".clangd",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/ISSUE_TEMPLATE/question.yml",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/dependabot.yml",
    ".github/scripts/check_blas_exports.py",
    ".github/workflows/ci.yml",
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "SUPPORT.md",
    "bench/README.md",
    "bench/gpu/main.zig",
    "build/benchmarks.zig",
    "build/blas_profiles.zig",
    "build/compatibility.zig",
    "build/dispatch.zig",
    "build/gpu.zig",
    "build/host_checks.zig",
    "build/modules.zig",
    "build/tests.zig",
    "docs/README.md",
    "docs/architecture.md",
    "docs/contributors/README.md",
    "docs/contributors/release.md",
    "docs/internals/README.md",
    "docs/internals/gpu-kernels.md",
    "docs/performance/README.md",
    "docs/performance/apple-m5.md",
    "docs/performance/gpu.md",
    "docs/roadmap.md",
    "docs/users/README.md",
    "docs/users/c-interfaces.md",
    "docs/users/gpu.md",
    "docs/users/linear-algebra.md",
    "docs/users/patterns.md",
    "docs/users/transforms.md",
    "src/blas/explicit_c128_test.zig",
    "src/blas/symm_dense_gemm_test.zig",
    "src/blas/triangular_parallel_test.zig",
    "src/public_blas_tests.zig",
    "test/README.md",
    "test/abi/cblas_compat_test.zig",
    "test/abi/compatibility.zig",
    "test/abi/fortran_compat_test.zig",
    "test/api/public_surface_contract_test.zig",
    "test/api/public_surface_inventory.zig",
    "test/api/zynum_blas_module_test.zig",
    "test/api/zynum_test.zig",
    "test/blas/binary128_product.zig",
    "test/blas/edge/right_triangular_test.zig",
    "test/blas/edge/root.zig",
    "test/blas/edge/stride2_test.zig",
    "test/build/test_build_profiles.py",
    "test/execution/worker_controls.zig",
    "test/fft/fft_cpu.zig",
    "test/fft/transforms.zig",
    "test/headers/compat_headers_c_smoke.c",
    "test/headers/compat_headers_cpp_smoke.cpp",
    "test/headers/installed_blas.py",
    "test/lapack/cholesky_panel.zig",
    "test/lapack/eigen_proof.zig",
    "test/lapack/factorization.zig",
    "test/numerics/real_panels.zig",
    "test/patterns/patterns.zig",
    "test/poisson/fourier.zig",
    "test/sparse/csr_cpu.zig",
    "test/sparse/sparse_plan.zig",
    "tools/check_layout.py",
)
SPECTRAL_SOURCE = "src/patterns/spectral/interval_recurrence.zig"
SPECTRAL_PROVENANCE = (
    (
        "//! Extracted from integrations/heteris/src/spectral.zig at Zynum",
        "//! Adapted from the earlier Zynum spectral adapter and Chebyshev",
    ),
    (
        "//! 98b3a671ceea1c5c9c5d282d16c0dd98bb2e73b0. Its series was adapted from",
        "//! implementation. The series and moments share a recurrence,",
    ),
    (
        "//! c5cb123e55eaae683de09b0c8030837f5600f140 src/numerics/chebyshev.zig;",
        "//! with independent reduction and publication steps.",
    ),
    (
        "//! the moments reduction is Scientific Platform bridge code.",
        "//! Original attribution is preserved above.",
    ),
)
PRIVATE = re.compile(
    r"heteris|abplas|scientific[ _-]platform|/(?:home|Users)/[^/\s]+/|/mnt/[a-z]/(?:Users|Project)/|"
    r"\b[\w.-]+(?:-tailscale|\.ts\.net)\b|/hpai/[^/\s]+/|"
    r"[a-z]:[\\/](?:Users|Project)[\\/]",
    re.IGNORECASE,
)
PROVENANCE = {
    "src/poisson/periodic_laplacian.zig": {
        "// Copyright (C) 2026 Scientific Platform contributors",
    },
    SPECTRAL_SOURCE: {
        "// Copyright (C) 2026 Scientific Platform contributors",
        "//! Adapted from the earlier Zynum spectral adapter and Chebyshev",
        "//! implementation. The series and moments share a recurrence,",
        "//! with independent reduction and publication steps.",
        "//! Original attribution is preserved above.",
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
    for name in ("README.md", "build.zig.in", "build.zig.zon.in", "test/explicit.zig.in"):
        relative = (TEMPLATE / name).as_posix()
        inputs[relative] = read_input(root, relative)
    inputs["build.zig"] = read_input(root, "build.zig")
    inputs[CONTRACT_INPUT] = read_input(root, CONTRACT_INPUT)

    repository_files = {}
    for name in REPOSITORY_FILES:
        relative = (TEMPLATE / "repository" / name).as_posix()
        inputs[relative] = read_input(root, relative)
        # Preserve the public repository's existing case on all filesystems.
        dest = ".github/pull_request_template.md" if name == ".github/PULL_REQUEST_TEMPLATE.md" else name
        repository_files[dest] = inputs[relative]

    outputs = {name: inputs[name] for name in listing}
    # Share only the canonical declaration data. The public generator checks
    # this projection and its export template independently of the source tree.
    profile = "tools/fftw_profile.json"
    fields = ("functions", "r2r_kinds", "constants")
    source = json.loads(inputs[profile])
    outputs[profile] = (json.dumps({key: source[key] for key in fields}, indent=2) + "\n").encode()
    generated = {
        **repository_files,
        "README.md": inputs[(TEMPLATE / "README.md").as_posix()],
        "build.zig.zon": inputs[(TEMPLATE / "build.zig.zon.in").as_posix()],
        "build.zig": inputs[(TEMPLATE / "build.zig.in").as_posix()],
        "build/tiers.zig": (
            b"// Copyright (C) 2026 Zynum contributors\n"
            b"// SPDX-License-Identifier: LGPL-3.0-or-later\n\n"
            b'const std = @import("std");\n\npub '
            + kernel_tier_source(inputs["build.zig"])
        ),
        "test/explicit.zig": inputs[(TEMPLATE / "test/explicit.zig.in").as_posix()].rstrip()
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
