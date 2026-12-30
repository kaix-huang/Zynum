# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the installed CMake config to the declarations of one SDK build."""

import argparse
import re
from hashlib import sha256
from pathlib import Path


def configure(template, headers, macos_deployment_target=None):
    marker = "@ZYNUM_HEADER_DIGESTS@"
    if template.count(marker) != 1:
        raise ValueError("Expected one SDK header digest field")
    entries = {}
    for header in headers:
        data = header.read_bytes()
        if not data or header.name in entries:
            raise ValueError(f"Empty or duplicate SDK declaration: {header.name}")
        entries[header.name] = sha256(data).hexdigest()
    # Only emit digests and base names. Installation paths are relocatable.
    digests = "\n            ".join(f"{name}={digest}" for name, digest in sorted(entries.items()))
    version_marker = "@ZYNUM_MACOS_DEPLOYMENT_TARGET@"
    if template.count(version_marker) != 1:
        raise ValueError("Expected one SDK deployment version field")
    if macos_deployment_target is not None and not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", macos_deployment_target):
        raise ValueError("Invalid macOS deployment version")
    return template.replace(marker, digests).replace(
        version_marker, f"MACOS_DEPLOYMENT_TARGET {macos_deployment_target}" if macos_deployment_target is not None else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macos-deployment-target")
    parser.add_argument("template", type=Path)
    parser.add_argument("headers", type=Path, nargs="+")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(configure(args.template.read_text(), args.headers, args.macos_deployment_target))


if __name__ == "__main__":
    main()
