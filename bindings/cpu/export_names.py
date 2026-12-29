# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read the CPU SDK export contract shared by the Linux and Windows packagers."""

from pathlib import Path
import re


SYMBOL = re.compile(r"zynum_(?:dense|grid|spectral|fft|csr)_[a-z0-9_]+_v1")


def significant_lines(path, comment):
    return [
        line for raw in path.read_text(encoding="utf-8").splitlines()
        if (line := raw.strip()) and not line.startswith(comment)
    ]


def expected_exports():
    directory = Path(__file__).resolve().parent
    definition = significant_lines(directory.parents[1] / "src/cpu_exports.def", ";")
    names = definition[2:]
    if (definition[:2] != ["LIBRARY zynum_cpu", "EXPORTS"]
            or len(names) != 30 or len(set(names)) != len(names)
            or any(not SYMBOL.fullmatch(name) for name in names)):
        raise ValueError("invalid CPU SDK export definition")

    version_script = significant_lines(directory / "exports.map", "#")
    if version_script != ["{", "global:", *(f"{name};" for name in names), "local: *;", "};"]:
        raise ValueError("ELF export map differs from the CPU SDK export definition")
    return set(names)
