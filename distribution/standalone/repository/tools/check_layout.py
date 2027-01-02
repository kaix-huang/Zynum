# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check standalone source boundaries and local Markdown links without a build."""

import graphlib
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ("src", "build", "bindings", "examples", "test", "bench", "tools")
WORKER_BUILD = Path("bench/modules/workers.zig")
PUBLIC_MODULES = {"zynum", "zynum-blas", "zynum-lapack", "zynum-sparse", "zynum-gpu"}
BUILTINS = {"std", "builtin"}
# Consume comments, multiline string lines and quoted strings before looking
# for imports. Keep offsets so a multiline import reports its opening line.
TOKEN = re.compile(
    r'//.*|\\\\.*|"(?:\\.|[^"\\\n])*"|'
    r'@import\b(?:\s*\(\s*"([^"\\\n]+)"\s*\))?'
)
LINK = re.compile(r'\]\(([^\s()]+)\)')

# CPU domains may use their own files, numerical primitives and these peers.
CPU = {
    "numerics": set(),
    "fft": set(),
    "patterns": set(),
    "sparse": {"patterns"},
    "lapack": {"patterns"},
    "eigensolver": {"patterns"},
    "poisson": {"fft", "patterns"},
}
# These primitives may only depend on scalar types and arithmetic. Higher
# numerical layers (reductions, recurrences and solvers) stay above BLAS.
PRIMITIVES = {"numerics/storage.zig", "numerics/floating_point.zig"}
SCALARS = {"blas/types.zig", "blas/scalar.zig", "blas/fp_environment.zig"}
DISPATCH = "blas/kernels/multiversion/client.zig"

# Processor detection has no upward dependencies. Checked panel entry points
# compose two leaf kernels, which share only row arithmetic.
CPU_DISPATCH = "blas/cpu/dispatch.zig"
PANEL = "numerics/real_panels.zig"
TASK = "numerics/panel_task.zig"
MEMORY = "numerics/panel_memory.zig"
PREPARE = "numerics/prepared_panel.zig"
PACKED = "sparse/prepared_rows.zig"
ROW16 = "sparse/row16.zig"
TILED = "sparse/tiled_scatter.zig"
PACKED_GATHER = "sparse/prepared_gather.zig"
STREAM_GATHER = "sparse/sme_gather.zig"
LEAVES = {"sparse/indexed_rows.zig", "poisson/periodic_stencil.zig"}
LOCAL_INPUTS = {
    "blas/cpu/features.zig": set(),
    CPU_DISPATCH: {"blas/cpu/features.zig"},
    "numerics/row_block.zig": set(),
    **{leaf: {"numerics/row_block.zig"} for leaf in LEAVES},
    MEMORY: {"numerics/storage.zig"},
    ROW16: {"sparse/indexed_rows.zig", "numerics/row_block.zig"},
    TILED: {"sparse/indexed_rows.zig", "numerics/storage.zig"},
    PACKED: {ROW16, TILED, "sparse/indexed_rows.zig", "numerics/row_block.zig", "numerics/storage.zig"},
    PACKED_GATHER: {"sparse/indexed_rows.zig", "numerics/storage.zig", STREAM_GATHER},
    STREAM_GATHER: {"blas/kernels/arch/aarch64/asm/streaming_panel.zig",
                    "blas/kernels/arch/aarch64/features.zig",
                    "blas/kernels/arch/aarch64/matrix_matrix/ordered_proof.zig",
                    "numerics/floating_point.zig"},
    PREPARE: {MEMORY, PACKED, ROW16, TILED, PACKED_GATHER, "sparse/indexed_rows.zig"},
    TASK: LEAVES | {PACKED, PACKED_GATHER, "numerics/floating_point.zig"},
    PANEL: LEAVES | PRIMITIVES | {TASK, MEMORY, PREPARE, PACKED, TILED, PACKED_GATHER, CPU_DISPATCH},
}

# Directed imports between GPU components. Each directory can also import itself.
GPU = {
    "root.zig": {"ops", "standalone", "cuda"},
    "ops": {"standalone", "plan"},
    "standalone": {"cuda", "launch.zig", "plan"},
    "cuda": {"launch.zig", "signature.zig"},
    "launch.zig": set(),
    "signature.zig": {"plan"},
    "image.zig": {"kernels"},
    "kernels": {"plan"},
    "plan": set(),
}


def allowed(src, dest, in_host_tests):
    if src == Path("build.zig"):
        return dest.parts[0] == "build" or dest == WORKER_BUILD
    if src.parts[0] != dest.parts[0]:
        return False
    if src.parts[0] != "src":
        return True
    src, dest = src.relative_to("src"), dest.relative_to("src")
    origin, target = src.parts[0], dest.parts[0]
    if "gpu" in (origin, target):
        if origin != target:
            return False
        owner, dependency = src.parts[1], dest.parts[1]
        if in_host_tests and dependency in {"kernels", "plan"}:
            return True
        return owner == dependency or dependency in GPU.get(owner, set())
    if "facades" in (origin, target):
        return origin == target
    if src.as_posix() in LOCAL_INPUTS:
        return dest.as_posix() in LOCAL_INPUTS[src.as_posix()]
    if dest.as_posix() in {PANEL, TASK, MEMORY, PREPARE, PACKED, PACKED_GATHER, STREAM_GATHER}:
        return (src.as_posix(), dest.as_posix()) in {
            ("zynum.zig", PANEL), ("panel_object_root.zig", TASK),
        }
    if dest.as_posix() == "blas/cpu/features.zig":
        return src.as_posix() == "zynum.zig"  # Core.testing.hardware
    if src.as_posix() in SCALARS:
        return dest.as_posix() == "blas/types.zig"
    if src.as_posix() in PRIMITIVES:
        return dest.as_posix() in SCALARS
    if origin == "blas":
        if src.as_posix() == "blas/kernels/dispatch/transform.zig":
            return target == "fft" or dest.parts[:2] == ("lapack", "core") or dest.as_posix() in SCALARS
        return target == "blas" or (
            src.parts[1] == "api" and dest.as_posix() == "numerics/storage.zig"
        )
    if origin in CPU:
        if target in {origin, "numerics"} or dest.as_posix() in SCALARS:
            return True
        if origin in {"patterns", "eigensolver"} and dest.parts[:2] == ("lapack", "core"):
            return True
        if origin == "lapack" and dest.as_posix() in {"blas/api/views.zig", "blas/core/shared/scalar.zig"}:
            return True
        if src.parts[:2] == ("lapack", "core"):
            return False
        if dest.as_posix() == DISPATCH:
            return origin in {"lapack", "fft", "poisson"}
        return target in CPU[origin]
    return target != "zynum.zig"


def source_files():
    yield Path("build.zig")
    for folder in COMPONENTS:
        for source in (ROOT / folder).rglob("*.zig"):
            path = source.relative_to(ROOT)
            if not any(part.startswith(".") or part == "zig-out" for part in path.parts):
                yield path


def imports(path):
    text = path.read_text(encoding="utf-8")
    line, offset = 1, 0
    for token in TOKEN.finditer(text):
        if token[0].startswith("@import"):
            line += text.count("\n", offset, token.start())
            offset = token.start()
            yield line, token[1]


def check_sources():
    paths = set(source_files())
    edges = {p: set() for p in paths}
    named = {p: set() for p in paths}
    for src in sorted(paths):
        gpu = src.parts[:2] == ("src", "gpu")
        local = src.relative_to("src").as_posix() if src.parts[0] == "src" else None
        restricted = gpu or local in SCALARS or local in LOCAL_INPUTS
        modules = BUILTINS
        if local in {PANEL, PREPARE, MEMORY}:
            modules = modules | {"zynum-execution"}
        if local == PANEL:
            modules = modules | {"zynum-build-options"}
        if gpu and src.parts[2] not in GPU:
            yield f"{src}: unassigned GPU component"
            continue
        host_test_lines = set()
        if src.as_posix() == "src/gpu/root.zig":
            in_test = False
            for n, line in enumerate((ROOT / src).read_text(encoding="utf-8").splitlines(), 1):
                if line in ("test {", "}"):
                    in_test = line == "test {"
                if in_test:
                    host_test_lines.add(n)
        for n, name in imports(ROOT / src):
            if not name:
                yield f"{src}:{n}: use a literal import path"
                continue
            if not name.endswith(".zig"):
                named[src].add(name)
                if restricted and name not in modules:
                    yield f"{src}:{n}: unexpected external module {name}"
                if src.parts[0] in {"examples", "bindings"} and name not in PUBLIC_MODULES | BUILTINS:
                    yield f"{src}:{n}: use a public module instead of {name}"
                continue
            path = (ROOT / src.parent / name).resolve()
            if not path.is_relative_to(ROOT) or path.relative_to(ROOT) not in paths:
                yield f"{src}:{n}: unresolved source import {name}"
                continue
            dest = path.relative_to(ROOT)
            if not allowed(src, dest, n in host_test_lines):
                yield f"{src}:{n}: forbidden dependency on {dest}"
            edges[src].add(dest)
    try:
        tuple(graphlib.TopologicalSorter(edges).static_order())
    except graphlib.CycleError as exc:
        yield "import cycle: " + " -> ".join(map(str, exc.args[1]))
    # A view or validation helper must not pull runtime ownership into a
    # factorization. Check indirect imports as well as the immediate edges.
    work = [p for p in paths if p.parts[:3] == ("src", "lapack", "core")]
    visited = set()
    while work:
        path = work.pop()
        if path in visited:
            continue
        visited.add(path)
        if modules := named[path] - BUILTINS:
            yield f"{path}: LAPACK core depends on {sorted(modules)}"
        work.extend(edges[path])
    print(f"{len(paths)} Zig sources, {sum(map(len, edges.values()))} local import edges")


def markdown(path):
    fenced = False
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        elif not fenced:
            yield n, line


def check_links():
    anchors, links = {}, []
    for path in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") or part == "zig-out" for part in path.relative_to(ROOT).parts):
            continue
        anchors[path] = set()
        for n, line in markdown(path):
            if match := re.match(r"^#{1,6} (.+)", line):
                slug = re.sub(r"[^\w -]", "", match[1].strip().lower()).replace(" ", "-")
                anchors[path].add(slug)
            for href in LINK.findall(line):
                url = urlsplit(href)
                if not url.scheme and not url.netloc:
                    target = (path.parent / unquote(url.path)).resolve() if url.path else path
                    links.append((path, n, href, target, unquote(url.fragment)))
    for path, n, href, target, fragment in links:
        if (not target.is_relative_to(ROOT) or not target.exists()
                or (fragment and target in anchors and fragment not in anchors[target])):
            yield f"{path.relative_to(ROOT)}:{n}: broken link {href}"
    print(f"{len(anchors)} Markdown files, {len(links)} local links")


if __name__ == "__main__":
    failures = [*check_sources(), *check_links()]
    if failures:
        raise SystemExit("\n".join(failures))
