# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the comparison sources and observe Git only at the exact source root."""

import hashlib
import importlib.util
from pathlib import Path, PurePosixPath
import sys

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "_zynum_foundation_repository_git", _ROOT / "tools/repository_git.py"
)
repository_git = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = repository_git
_SPEC.loader.exec_module(repository_git)


def source_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
        raise ValueError("source manifest requires normalized repository-relative paths")
    path = root / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"source input must be a regular file beneath the exact root: {name}")
    return path


def observe_source(root, build_sources):
    repository = repository_git.open_repository(root)
    names = set(build_sources)
    git = None
    if repository is not None:
        git = repository.observe_identity(include_index=True)
        names.update(
            name for name in repository.snapshot_file_set().present
            if PurePosixPath(name).suffix in {".zig", ".zon", ".py", ".c", ".h", ".json"}
        )
    hashes = {}
    for name in sorted(names):
        with source_path(root, name).open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    if repository is not None:
        if git != repository.observe_identity(include_index=True):
            raise ValueError("source Git identity changed during inspection")
    elif repository_git.open_repository(root) is not None:
        raise ValueError("a Git marker appeared during archive inspection")
    return {
        "kind": "git" if git is not None else "archive",
        "head": git.revision if git is not None else None,
        "status_porcelain": git.status_bytes.decode() if git is not None else None,
        "index_sha256": git.index_sha256 if git is not None else None,
        "dirty": bool(git.status_bytes) if git is not None else None,
        "source_sha256": hashes,
    }
