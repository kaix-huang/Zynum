# Open source release checklist

Apply this to the exact candidate source, archives and reachable public
history. Use the [standalone release checklist source](../distribution/standalone/repository/docs/contributors/release.md)
for checks on the extracted package and its user documentation.

## Repository readiness

- Confirm the authorized public repository, target ref, package version
  and advertised compiler range. Review all public-facing notices,
  security/moderation channels, workflows, and contribution templates.
- Verify the source and package allowlists. Keep integration contracts,
  nonpublic application data, caches, local tooling, raw benchmark
  output and profiler captures outside the public source and history.
- Recheck intentional generated declarations against the export sources.
  Use the private inventory and public isolate to validate both sides of
  the source closure.
- Review the exact refs, tags and reachable history before publication.
  Reconcile existing public history without rewriting it merely to
  simplify publication.

## Required validation

Run the [full contributor check sequence](contributors/README.md#required-checks)
first. From the same sanitized development environment, add the strict
reviewed-state inventory gates.

```sh
env -i HOME="$HOME" PATH="$PATH" python3 -B tools/check_build_inventory.py --root . --require-current-only
env -i HOME="$HOME" PATH="$PATH" python3 -B tools/check_test_inventory.py --root . --structure-only --require-current-only
```

An in-progress inventory transition cannot qualify a release. Verify the
applicable native rows for every advertised mode. Enumeration evidence
identifies compiler test names. Correctness execution is a separate gate.
A foreign build, emulator or unrelated target cannot fill a pending native
row. The Linux release job requires native baseline certification for its
applicable inventory rows.
[Native inventory procedure](development_and_usage.md#test-inventory) · [Release workflow](../.github/workflows/release.yml)

Source archives and benchmark publication use an isolated workspace without
an untrusted writer sharing the same effective filesystem credentials.
Create the archive from a clean committed review checkout. The package tool
checks selected bytes against that committed tree and rejects staged,
modified or untracked input. Retain recovery material reported by the
tool and inspect it offline before treating it as safe to remove.
[Staging and archive commands](standalone.md#source-and-release-closure)

## Example smoke tests

Follow the staged Zig and operator examples and test the package as a
dependency from an independent consumer. Exercise the installed C11 and
C++20 consumers against relocated static and shared SDKs. Run the CBLAS
and GNU Fortran compatibility examples for the advertised platforms and
check their symbols and calling conventions. These are separate from
the optional benchmark and reference checks.
[Staged contributor checks](../distribution/standalone/repository/docs/contributors/README.md) · [C SDK and compatibility recipes](../distribution/standalone/repository/docs/users/c-interfaces.md)

## License and package contents

Ship one unmodified copy each of LGPL v3 in `LICENSE` and the GPL v3 text
incorporated by it in `COPYING`. Keep SPDX notices, upstream provenance
and any required source materials. Verify byte identity for both source
and binary distributions. Review linking and relinking obligations when
publishing a combined work or static archive. The root `build.zig.zon`
and selected source manifests control their respective input paths.
[Package-path checker](../tools/check_package_paths.py) · [LICENSE](../LICENSE) · [COPYING](../COPYING)

## Compatibility review

Review Zig module and descriptor changes, generated C/Fortran signatures,
calling conventions, status and workspace contracts, runtime variables,
installation paths and report formats. Check export signatures in installed
shared and static artifacts. Preserve conventional BLAS/CBLAS symbols.
Record migrations, limitations and affected package formats in the release
notes. Revalidate downstream adapters before removing a compatibility path.

## Native performance gates

Make claims only for the measured artifact, hardware capability, operating
system, operation and workload. Record compiler, dispatch and thread settings,
comparator identities, correctness and forced-route checks, focused boundary
tests, representative sweeps, raw samples, the selected kernel and rollback
condition. Cross-build and emulation do not establish native throughput.
Publish charts with their verified correctness, exact inputs, statistics
and an immutable dataset or checked-in curated artifacts.
[Benchmark methodology](performance/benchmarking.md) · [Performance evidence](performance/README.md)

## GitHub settings

Check the authorized owner and repository, public branch protection, CI
requirements, private vulnerability reporting, conduct channel and
maintainer contact details. Ensure issue and pull request templates match
the published repository. [Support](../SUPPORT.md) · [Security](../SECURITY.md)

## Release notes

Describe user-facing features and fixes, supported Zig version, API/ABI
and runtime changes, installed artifacts, beta limitations and links for
reproducing measured results. Qualify each advertised target against
its observed build and execution evidence.
