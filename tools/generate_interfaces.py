# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compile-time interface entry point; renderers own declarations, Core owns math.

`check` verifies every committed selection without writing files. `generate`
forwards the selected renderer's original arguments, including its explicit
profile/target checks. Build-only components remain build-only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
RENDERERS = {
    "lapacke": "generate_checked_abi.py",
    "lapacke-component": "generate_lapacke_component.py",
    "sparse": "generate_checked_abi.py",
    "checked": "generate_checked_abi.py",
    "checked-cholesky": "generate_checked_cholesky.py",
    "checked-sparse": "generate_checked_sparse.py",
    "fftw": "generate_fftw.py",
    "fftw-f32": "generate_fftw_f32.py",
    "operator": "generate_operator_interface.py",
    "contour": "generate_contour_interface.py",
    "feast": "generate_feast.py",
}


REFERENCE_SCHEMA = "zynum-development-interface-reference-v1"
SUBSET_SCHEMA = "zynum-finite-interface-subset-v1"
COMPONENT_SCHEMA = "zynum-lapacke-component-v1"


def _development_identity(name):
    parts = Path(name).parts
    if (len(parts) != 4 or parts[3] != "abi_manifest.json" or
            parts[1] not in ("mkl2026.lp64", "mkl2026.ilp64")):
        return None
    family, profile, selection, _ = parts
    if family == "interface_components" and selection.endswith("-v1"):
        return "lapacke-component", profile, selection[:-3]
    if family == "interface_subset":
        return ("sparse" if selection.startswith("sparse-") else "lapacke"), profile, selection
    return None


def development_reference(name, full_text):
    """Render the repository's static identity for an already selected v1 manifest."""
    identity = _development_identity(name)
    if identity is None:
        raise ValueError("unsupported development manifest path: " + str(name))
    kind, profile, selection = identity
    value = json.loads(full_text)
    plan = value["plan"]
    component = kind == "lapacke-component"
    target = plan["target"]["id"]
    if (value["schema"] != (COMPONENT_SCHEMA if component else SUBSET_SCHEMA) or
            plan["profile"] != profile or
            plan["component" if component else "set"] != selection or
            (not component and Path(name).as_posix() not in plan["output_paths"])):
        raise ValueError("manifest selection does not match its path: " + str(name))

    # The selector has already authenticated the source envelope and its
    # acceptance. Keep bindings, declarations, target layout, owners,
    # templates, numerical policies and all other static facts in this digest.
    for key in ("source_dependencies", "source_envelope_sha256",
                "source_snapshot_sha256", "generation_acceptance"):
        plan.pop(key, None)
    # This is a digest of interface semantics, not the Python implementation
    # that materializes it. The installed v1 still records current inputs.
    value.pop("renderer_source_sha256", None)
    if kind == "sparse":
        value["renderer_sources"].pop("generate_checked_abi.py", None)
        value["renderer_sources"].pop("generate_sparse_abi.py", None)
    if component:
        plan["generator_inputs"].pop("tools/generate_lapacke_component.py", None)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps({
        "schema": REFERENCE_SCHEMA,
        "kind": kind,
        "profile": profile,
        "selection": selection,
        "target": target,
        "semantic_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }, indent=2) + "\n"


def development_outputs(generated):
    """Copy a complete rendered group, compacting only its registered manifest."""
    return {name: development_reference(name, content) if _development_identity(name) else content
            for name, content in generated.items()}


def _canonical_path(path):
    path = Path(path).absolute()
    current = Path(path.anchor)
    for part in path.parts[1:]:
        if part == "..":
            current = current.parent
            continue
        current /= part
        if current.is_symlink():
            # Darwin exposes its system temporary roots through these aliases.
            aliases = {Path("/tmp"): Path("/private/tmp"), Path("/var"): Path("/private/var")}
            target = aliases.get(current) if sys.platform == "darwin" else None
            if target is None or current.parent / current.readlink() != target or target.resolve() != target:
                raise ValueError("interface path crosses a symbolic link: " + str(path))
            current = target
        elif os.name == "nt" and current.resolve() != current:
            raise ValueError("interface path crosses a symbolic link: " + str(path))
    return current


def _matches(path, content):
    return path.is_file() and path.read_bytes() == content.encode("utf-8")


def check_outputs(root, generated, *, development=False):
    """Verify every member of one group against its expected representation."""
    root = _canonical_path(root)
    expected = development_outputs(generated) if development else generated
    drift = [name for name, content in expected.items()
             if not _matches(_canonical_path(root / name), content)]
    if drift:
        raise ValueError("generated interface drift: " + ", ".join(sorted(drift)))


def write_outputs(root, generated, *, development=False):
    """Write complete external outputs or canonical development references."""
    root = _canonical_path(root)
    expected = development_outputs(generated) if development else generated
    paths = {name: _canonical_path(root / name) for name in expected}
    for name, path in paths.items():
        if path.is_relative_to(ROOT) and not (development or _is_cache_output(path)):
            raise ValueError("external interface output must be outside the source tree: " + str(path))
        if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError("unsafe generated output destination: " + str(path))
    for name, content in expected.items():
        path = paths[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))


def _is_cache_output(path, explicit=None):
    if explicit is not None:
        if not explicit.is_absolute():
            raise ValueError("manifest cache directory must be absolute")
        cache = _canonical_path(explicit)
        if cache == ROOT or path == cache or not path.is_relative_to(cache):
            raise ValueError("manifest destination is outside the selected cache directory")
    if path.is_relative_to(ROOT):
        top = path.relative_to(ROOT).parts[:1]
        # Do not allow an explicit cache to relabel a real source tree.
        if top and top[0] in {
            "src", "tools", "include", "interfaces", "interface_subset",
            "interface_components", "interface_reviews", "distribution",
            "integrations", "bindings", "bench", "docs", "examples", "test",
        }:
            if explicit is not None:
                raise ValueError("manifest cache directory overlaps the source tree")
            return False
        if top in ((".zig-cache",), ("zig-cache",)):
            return True
    if explicit is not None:
        return True
    custom = os.environ.get("ZYNUM_MANIFEST_CACHE_DIR") or os.environ.get("ZIG_LOCAL_CACHE_DIR")
    if custom:
        cache = _canonical_path(custom)
        return cache != ROOT and path != cache and path.is_relative_to(cache)
    return False


def _manifest_entry(generated):
    entries = [(name, content) for name, content in generated.items()
               if Path(name).name == "abi_manifest.json"]
    if len(entries) != 1:
        raise ValueError("expected one full finite ABI manifest")
    return entries[0]


def _manifest_name(value):
    plan = value["plan"]
    if value["schema"] == SUBSET_SCHEMA:
        return Path("interface_subset") / plan["profile"] / plan["set"] / "abi_manifest.json"
    if value["schema"] == COMPONENT_SCHEMA:
        return Path("interface_components") / plan["profile"] / (plan["component"] + "-v1") / "abi_manifest.json"
    raise ValueError("expected a complete v1 manifest")


def _same_interface(previous, current):
    # A short identity or malformed manifest cannot claim a destination.
    # Require the complete structures and identical static interface
    # facts; only the separately revalidated dynamic data can be stale.
    if set(previous) != set(current) or set(previous["plan"]) != set(current["plan"]):
        return False
    name = _manifest_name(current)
    return (development_reference(name, json.dumps(previous)) ==
            development_reference(name, json.dumps(current)))


def _emit_json_manifest(path, content, *, can_replace, cache_dir=None):
    path = _canonical_path(path)
    cache = _is_cache_output(path, cache_dir)
    if path.is_relative_to(ROOT) and not cache:
        raise ValueError("full manifest destination is inside the source tree: " + str(path))
    encoded = content.encode("utf-8")
    if path.exists():
        if not path.is_file():
            raise ValueError("full manifest destination is not a regular file: " + str(path))
        previous = path.read_bytes()
        if previous == encoded:
            return
        try:
            accepted = can_replace(json.loads(previous)) if previous else cache
        except (ValueError, KeyError, TypeError, AttributeError):
            accepted = False
        if not accepted:
            raise ValueError("full manifest destination has unrelated content: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".manifest-", delete=False) as file:
            temporary = Path(file.name)
            file.write(encoded)
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def emit_full_manifest(path, generated, *, cache_dir=None):
    """Publish a verified v1 manifest without overwriting source outputs."""
    _, content = _manifest_entry(generated)
    current = json.loads(content)
    _manifest_name(current)  # Only complete v1 forms may be emitted.
    _emit_json_manifest(path, content, cache_dir=cache_dir,
                        can_replace=lambda previous: _same_interface(previous, current))


def emit_composed_manifest(path, value, *, cache_dir=None):
    """Publish a checked composition, rejecting unrelated destination contents."""
    def same_composition(previous):
        if (set(previous) != set(value) or
                any(previous[key] != value[key] for key in value if key not in ("base", "components", "plan")) or
                not _same_interface(previous["base"], value["base"]) or
                len(previous["components"]) != len(value["components"]) or
                not all(_same_interface(old, now)
                        for old, now in zip(previous["components"], value["components"]))):
            return False
        base = previous["base"]["plan"]
        symbols = list(base["symbols"])
        for component in previous["components"]:
            symbols.extend(component["plan"]["symbols"])
        return previous["plan"] == {
            **base, "set": value["plan"]["set"], "symbols": symbols,
            "composition_base_set": base["set"],
        }

    _emit_json_manifest(path, json.dumps(value, indent=2) + "\n",
                        can_replace=same_composition, cache_dir=cache_dir)



def resolve_manifest(path, zig="zig"):
    """Read installed v1 JSON or validate and materialize a development path."""
    path = _canonical_path(path)
    if path.is_relative_to(ROOT):
        relative = path.relative_to(ROOT)
        identity = _development_identity(relative)
        if identity is not None:
            kind, profile, selection = identity
            from standard_abi_bindings import TARGET_ID
            if kind == "lapacke-component":
                from generate_lapacke_component import outputs
                generated = outputs(profile, selection, TARGET_ID, zig)
                check_outputs(ROOT, {(relative.parent / name).as_posix(): content
                                     for name, content in generated.items()}, development=True)
            else:
                from generate_checked_abi import subset_outputs
                generated = subset_outputs(profile, selection, TARGET_ID, zig)
                check_outputs(ROOT, generated, development=True)
            return json.loads(_manifest_entry(generated)[1])
    value = json.loads(path.read_bytes())
    if isinstance(value, dict) and value.get("schema") == REFERENCE_SCHEMA:
        raise ValueError("development ABI reference is outside its source path: " + str(path))
    return value


def committed_outputs(families, zig):
    """Reuse accepted selections; never infer callable support from filenames."""
    from generate_checked_abi import subset_outputs
    if "checked" in families:
        from generate_checked_abi import outputs as checked_outputs
        from checked_cholesky_profile import candidate, PROFILE, TARGET
        from generate_checked_cholesky import render as cholesky_outputs
        import checked_sparse_profile
        from generate_checked_sparse import render_candidate as checked_sparse_outputs
        yield checked_outputs(zig)
        yield cholesky_outputs(candidate(PROFILE, TARGET), zig)
        yield checked_sparse_outputs(checked_sparse_profile.candidate(
            checked_sparse_profile.PROFILE_ID, checked_sparse_profile.SET_ID,
            checked_sparse_profile.TARGET_ID), zig)
    if "sparse" in families:
        import standard_sparse_bindings
        for selection in sorted(standard_sparse_bindings.GENERATION_ACCEPTANCES):
            yield subset_outputs(*selection, zig=zig)
    if "lapacke" in families:
        import standard_abi_bindings
        from generate_lapacke_component import outputs as component_outputs
        from lapacke_components import COMPONENTS, PROFILES, TARGET
        for selection in sorted(standard_abi_bindings.GENERATION_ACCEPTANCES):
            yield subset_outputs(*selection, zig=zig)
        for profile in PROFILES:
            for component in COMPONENTS:
                # Symmetric/driver components currently have an LP64 contract.
                if profile.endswith("ilp64") and component not in ("potri", "controls"):
                    continue
                folder = Path("interface_components") / profile / (component + "-v1")
                yield {str(folder / name): content for name, content in
                       component_outputs(profile, component, TARGET, zig).items()}
    if "fftw" in families:
        from generate_fftw import render as fftw_outputs
        paths = [ROOT / "tools" / name for name in
                 ("generate_fftw.py", "fftw_profile.json", "interface_templates/fftw_exports.zig.in")]
        profile = json.loads(paths[1].read_text())
        generated = fftw_outputs(profile, {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in paths}, paths[2].read_text())
        folder = Path("interface_subset/fftw3.f64/abplas-v1")
        yield {str(folder / name): content for name, content in generated.items()}


def check(families, zig):
    seen = {}
    selections = 0
    for generated in committed_outputs(families, zig):
        selections += 1
        for name, content in development_outputs(generated).items():
            if name in seen and seen[name] != content:
                raise ValueError("conflicting interface output: " + name)
            seen[name] = content
    drift = [name for name, content in seen.items()
             if not _matches(_canonical_path(ROOT / name), content)]
    if drift:
        raise ValueError("generated interface drift: " + ", ".join(sorted(drift)))
    return {"selections": selections, "files": len(seen), "drift": 0,
            "runtime_qualification": "separate numerical, ABI and lifecycle checks"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list explicit renderer entry points")
    checking = sub.add_parser("check", help="check all committed generated interfaces")
    checking.add_argument("--family", choices=("lapacke", "sparse", "checked", "fftw"), action="append")
    checking.add_argument("--zig", default="zig")
    generation = sub.add_parser("generate", help="run one renderer with its original options")
    generation.add_argument("interface", choices=tuple(RENDERERS))
    generation.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "list":
        print(json.dumps(RENDERERS, indent=2))
    elif args.command == "check":
        try:
            print(json.dumps(check(set(args.family or ("lapacke", "sparse", "checked", "fftw")), args.zig)))
        except ValueError as error:
            parser.exit(1, str(error) + "\n")
    else:
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        renderer = ROOT / "tools" / RENDERERS[args.interface]
        previous = sys.argv
        try:
            sys.argv = [str(renderer), *arguments]
            runpy.run_path(str(renderer), run_name="__main__")
        finally:
            sys.argv = previous


if __name__ == "__main__":
    main()
