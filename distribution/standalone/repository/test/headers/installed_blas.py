# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Link and execute native consumers using only the installed BLAS headers and archive."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def check(prefix: Path, require_fortran: bool) -> None:
    include = prefix / "include"
    manifest = include / "zynum/blas/abi_manifest.json"
    api = json.loads(manifest.read_text(encoding="utf-8"))
    if api["schema"] != 1 or api["blas_integer_abi"] != "LP64":
        raise ValueError("Expected the Zynum LP64 BLAS manifest")
    for family, count in (("fortran", 161), ("cblas", 157)):
        entries = api[family]
        if entries["export_count"] != count or len({r["name"] for r in entries["exports"]}) != count:
            raise ValueError(f"Unexpected {family} export set")
    archive = prefix / "lib/libzynum_blas.a"
    suffix = "dylib" if sys.platform == "darwin" else "so"
    shared = prefix / f"lib/libzynum_blas.{suffix}"
    subprocess.run(
        [sys.executable, "-B", "--", ROOT / "tools/check_abi_manifest.py",
         "--manifest", manifest, "--static", archive, "--dynamic", shared],
        check=True,
    )
    tests = [
        ("c", ["cc", "-std=c11", ROOT / "test/headers/compat_headers_c_smoke.c"]),
        ("cpp", ["c++", "-std=c++20", ROOT / "test/headers/compat_headers_cpp_smoke.cpp"]),
        ("cpp-sdot", ["c++", "-std=c++20", ROOT / "test/abi/baseline/consumers/cpp_main.cpp"]),
    ]
    if compiler := shutil.which("gfortran"):
        tests.append(("fortran", [
            compiler, "-std=f2008", include / "zynum/blas/blas.f90",
            ROOT / "test/headers/fortran_module_smoke.f90",
        ]))
    elif require_fortran:
        raise RuntimeError("gfortran is required for this check")
    else:
        print("Skipped Fortran consumer because gfortran is unavailable")
    with tempfile.TemporaryDirectory(prefix="zynum-installed-") as directory:
        # An override that changes LP64 input widths or the C index result
        # must fail at compile time even when the platform registers coincide.
        for compiler, std, language in (("cc", "c11", "c"), ("c++", "c++20", "c++")):
            cases = [("-fshort-enums", "CBLAS enums", "#include <cblas.h>")]
            for macro in ("CBLAS_API64", "MKL_ILP64", "OPENBLAS_USE64BITINT", "LAPACK_ILP64"):
                for header in ("blas.h", "cblas.h"):
                    cases.append(("-D" + macro, "ILP64", f"#include <{header}>"))
            for first, second in (("blas.h", "cblas.h"), ("cblas.h", "blas.h")):
                # The shared typedef block must not suppress the second ABI check.
                source = f"#include <{first}>\n#define MKL_ILP64\n#include <{second}>"
                cases.append(("-Werror", "ILP64", source))
            for flag, reason, source in cases:
                probe = subprocess.run(
                    [compiler, "-std=" + std, "-x", language, "-fsyntax-only",
                     "-I", include / "zynum/blas", flag, "-"],
                    input=source + "\n", text=True, capture_output=True, cwd=directory,
                )
                if not probe.returncode or reason not in probe.stderr:
                    raise ValueError(f"{compiler} did not diagnose {flag} for {source}: {probe.stderr}")
            for macro, wrong in (("CBLAS_INT", "int64_t"), ("CBLAS_INT", "uint32_t"),
                                 ("CBLAS_INDEX", "uint32_t"), ("CBLAS_INDEX", "ptrdiff_t")):
                probe = subprocess.run(
                    [compiler, "-std=" + std, "-x", language, "-fsyntax-only",
                     "-I", include / "zynum/blas", "-D" + macro + "=" + wrong, "-"],
                    input="#include <cblas.h>\n", text=True, capture_output=True, cwd=directory,
                )
                if not probe.returncode or macro not in probe.stderr:
                    raise ValueError(f"{compiler} did not diagnose {macro}={wrong}: {probe.stderr}")
        for name, command in tests:
            exe = Path(directory) / name
            subprocess.run(
                [command[0], "-o", exe, *command[1:], "-I", include, archive, "-lm", "-pthread"],
                cwd=directory, check=True,
            )
            subprocess.run([exe], cwd=directory, check=True)
            print(f"Installed BLAS passed {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--require-fortran", action="store_true")
    args = parser.parse_args()
    check(args.prefix.resolve(strict=True), args.require_fortran)
