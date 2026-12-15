# Contributing to Zynum

Start with the [architecture](docs/architecture.md). Find the public contract
that a change affects and include a regression test for it. Explain any
change in precision, aliasing, workspace, lifetime or failure behavior.
Follow the [Code of Conduct](CODE_OF_CONDUCT.md) and the
[security policy](SECURITY.md).

Use the [contributor checks](docs/contributors/README.md) for the affected
profiles, generators, installed consumers and device tests. State which checks
ran on hardware. For a performance change, include a reproducible fixture,
peer version and configuration, raw samples and an independent numerical
check. The [measurement guide](docs/performance/README.md) separates setup
costs from steady-state work.

## Inspect public declarations

The source classifier works from a checkout or an extracted archive.
It checks the BLAS declarations against the generated headers and export
lists, and records the CPU SDK and GPU declarations separately.

```sh
build_root=$(mktemp -d)
zig build test-abi-observer
python3 -B tools/observe_abi_baseline.py --source-only --root . \
  --policy tools/abi_baseline_observation.json --output "$build_root/declarations.json"
```

Use the installed-library checks for binary exports and linking. The
observer retains a historical Zig 0.16.0 artifact policy for reproducibility.
It rejects new binaries under that policy. A source report records no
binary or consumer results.

## Source manifest

Stage the intended source changes first. From the root of a Git checkout,
regenerate the manifest with LF line endings and check it before submitting.
Use an environment with zero-terminated `sort`, `xargs` and `sha256sum`.

```sh
git ls-files -z -- ':!SOURCE-SHA256SUMS' | LC_ALL=C sort -z |
  xargs -0 sha256sum > SOURCE-SHA256SUMS
sha256sum --check --strict SOURCE-SHA256SUMS
git add SOURCE-SHA256SUMS
```

The manifest covers tracked files including new tests, examples and docs.
Review the diff before committing. Keep builds, local measurements and
machine-specific configuration outside the tracked tree.
