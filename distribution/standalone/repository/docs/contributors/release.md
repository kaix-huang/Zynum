# Open source release checklist

Use this checklist for a public source update or a beta release. Verify the
actual source archive and advertised binaries. The
[standalone workflow](../../.github/workflows/ci.yml) defines CI coverage for
the source tree.

## Repository readiness

- Confirm the public destination and release ref. Check the changelog,
  package version, Zig requirement and release notes against the candidate.
- Verify the [README](../../README.md), [documentation](../README.md),
  [contribution](../../CONTRIBUTING.md), [conduct](../../CODE_OF_CONDUCT.md),
  [security](../../SECURITY.md) and [support](../../SUPPORT.md) instructions.
  Confirm that issue and pull request templates route reports appropriately.
- Review the exact archive file list. Exclude caches, local build outputs,
  machine-specific configuration, temporary binaries and raw profiler or
  benchmark logs. Keep curated chart and reproduction data with published
  claims.
- Use a clean reviewed checkout for publication and keep release output
  outside it. Generate or verify `SOURCE-SHA256SUMS` using the
  [contribution instructions](../../CONTRIBUTING.md#source-manifest).
  Recheck the manifest from an independent extraction of the source
  package and after `zig fetch` filters the archive through `.paths`.
  The `cpu-tooling` CI job checks both copies with the pinned Zig version. Review paths and payload contents as well as hashes.
- Retain the LGPL v3 text in [`LICENSE`](../../LICENSE) and the companion
  GPL v3 text in [`COPYING`](../../COPYING), along with SPDX notices and
  third-party attributions. Review the corresponding licenses and
  linked-work terms before redistributing binaries.

## Verification

- Exercise the optimized and checked numerical modes and both public Zig
  profiles using the [contributor commands](README.md#required-checks).
  Run the examples from the extracted source as a caller would.
- On native Linux or macOS, use `test-host-tool-smoke` to exercise the
  installed archive and tooling. For a release that advertises GNU Fortran
  support, run with `gfortran` available. Run `test-package-archive`
  independently in a clean checkout or unpacked source package.
- Regenerate `cblas.h`, `blas.h`, `blas.f90` and `abi_manifest.json`
  with `zig build generate-headers`. Review the difference, compare
  installed declarations with the generator output and check the shared and
  static exports with the native platform tooling. Also check
  `docs/kernel_coverage.json` and run `zig build check-multiversion` when
  registry or dispatch inputs changed.
- Run the [C and Fortran examples](../users/c-interfaces.md#cblas-and-fortran-blas)
  with shared and static linkage after relocating the Linux BLAS prefix.
  Use the [Windows example](../users/c-interfaces.md#windows-cblas-example) and
  the corresponding [workflow](../../.github/workflows/ci.yml) for native DLL
  export and consumer coverage.
- For an advertised CPU C SDK, follow the
  [binary archive instructions](../users/c-interfaces.md#binary-archives).
  Test the advertised target's extracted SDK with
  [CMake consumers](../users/c-interfaces.md#cmake-consumers) and
  [C11 numerical workloads](../performance/README.md#cpu-reference-workloads). Check
  import-library and static-library placement on Windows. Record source,
  compiler and archive identities.
- For a GPU release claim, record which host contracts, device builds,
  native device tests and benchmark cases ran. Include the GPU capability,
  driver, precision and arithmetic mode. The [GPU guide](../users/gpu.md) gives
  the verification commands.

## Release compatibility

Review changes to Zig import names and types, C and Fortran signatures,
descriptor layout, workspace requirements, runtime controls, installation
paths and benchmark formats. Explain migration steps for affected
applications. Keep standard BLAS and CBLAS symbol names and their calling
conventions. Changes to the beta Zig interfaces and package layout belong in
the [changelog](../../CHANGELOG.md).

The public `build.zig.zon` controls the Zig package allowlist. Verify its
package contains the required sources, headers, tools, examples, docs and
notices. Compare separately built binary archives from distinct source
extraction paths when advertising reproducibility. Verify that retained
archive members, exported interfaces and checksums match the documented
distribution format.

## Performance claims

For each advertised CPU tier, record the exact source revision and binary,
target tuple, CPU and OS, Zig version, dispatch and optimization settings,
thread policy, comparator versions, and commands for correctness and
timing. Use independently checked output and fresh processes for comparator
runs. Publish the relevant CSV or link an immutable public artifact, including
measurement date and methodology. For a dispatch change, capture gate
boundaries, selected route and a rollback condition. Build and emulation
checks cannot establish native throughput. Label targets without measurements
accordingly. See the [CPU benchmark guide](../performance/README.md).

## Release notes

Record user-visible features and fixes, the minimum supported Zig version,
public API and ABI changes, installed artifacts, beta limitations, and how
to reproduce any published performance measurements. When publishing a
repository update, verify that the default branch, vulnerability reporting,
issue templates and required CI checks point to the intended public project.
