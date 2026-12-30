# Standalone package

Use this guide in the development checkout. For installation and API usage,
start at the [standalone documentation](../distribution/standalone/repository/docs/README.md).
[Architecture](architecture.md) explains what the two distributions share.

## Source and release closure

Stage from the full development checkout with Zig 0.17.1 and Python 3.11 or newer.
Select a newer installed interpreter explicitly if your system `python3` is older.
The stage tool takes an existing
external parent directory and prints the path to a newly prepared source
tree. The [allowlist](../distribution/standalone/source-files.txt) selects shared
sources. The [standalone repository files](../distribution/standalone/repository)
supply the public build helpers, tests, examples and guides. The stager
assembles the entry points and writes a manifest of the resulting files.
The full checkout and the staged tree each have a `build.zig.zon`. When
adding sources, verify that `.paths` in the full checkout includes the
staging inputs, and that `.paths` in the standalone template preserves
every file in `SOURCE-SHA256SUMS` after `zig fetch`.

```sh
build_root=$(mktemp -d)
source_tree=$(python3 -B tools/stage_standalone_source.py --output-dir "$build_root")
(cd "$source_tree" && shasum -a 256 -c SOURCE-SHA256SUMS && python3 -B tools/check_layout.py)
```

Run staged tests and examples from `$source_tree` with separate caches and
install prefixes. Follow the staged `docs/contributors/README.md` for the
public profile matrix. Use the sequence's `--verify-only` mode for
correctness-only closure.
[Public contributor checks](../distribution/standalone/repository/docs/contributors/README.md#required-checks) · [Sequence verification](../distribution/standalone/repository/docs/performance/README.md#numerical-sequence)

For a release, transfer the staged files to a clean public review checkout
and verify that the committed bytes match the manifest. Run the archive tool from the development
checkout with the clean reviewed source and an external output path.

```sh
python3 -B tools/check_package_paths.py --root "$review_checkout" \
  --archive "$build_root/zynum-source-review.tar.gz"
```

Review the allowlist and transitive build, generated-interface, test and
packaging inputs. Inspect installed headers, exports, dependencies and
embedded paths. Exclude private integration, application-specific data and
fixtures, proprietary inputs and machine-specific configuration. Use
synthetic public workloads.

Verify source archive contents and Git history as separate objects. Audit the
commits, trees, blobs, tags and refs that would reach the public remote.
Match the review bundle's tracked tree to the source archive and use an
approved public parent history. Bind source manifests, installed SDK
archives and verification results to the exact released source.
Keep private source mappings and review transcripts in the development
workspace. Retain SPDX notices and upstream attribution. Ship LICENSE and
COPYING with source and binary packages.

For a source dependency test, put `build.zig.zon` at the archive root alongside
its selected paths. Run `zig fetch` with a fresh cache, pin the returned
package hash in a separate Zig project and check the independent consumer.

## CPU C interface

Build [the CPU SDK](../bindings/cpu/build.zig) from the staged tree. Install
`zynum_cpu` and its versioned headers to a clean prefix. Verify C11 and C++20
clients with static and shared linkage after moving the prefix. On GNU/Linux
x86-64, check both link orders against an application that provides its own
compiler runtime for binary128 arithmetic.

[Installation and distribution](users/c-interfaces.md#cpu-sdk) · [CMake consumers](../bindings/cpu/cmake-consumer) · [Release checklist](open_source_release_checklist.md)

## Local beta milestone

These historical observations apply to an earlier 16-export CPU SDK before
the Fourier C API. They do not qualify the current SDK.

- The x86-64 WSL Linux and native Windows GNU runs used Zig 0.17.1 for both
  Zig profiles in Debug, ReleaseSafe and ReleaseFast. Matrix and sequence
  examples ran. A relocated Linux Zig package consumer ran offline.
- The C11 and C++20 fixtures passed with static and shared SDKs from
  relocated Linux and Windows GNU prefixes. The GNU libc 2.31 package
  passed static and shared consumers. Two isolated GNU/Linux archives
  matched bytewise. Both linkage modes agreed on 48 binary128-sensitive
  spectral cases. A mixed GCC consumer kept its own compiler runtime
  arithmetic in both link orders.
- Independent references covered GEMM, generalized eigensolves, Poisson and
  stencil, and Chebyshev. The stencil checks included 96 cases across four
  rounding modes. The Linux OpenBLAS 0.3.34 preflight checked 12 GEMM and
  12 eigenproblem cases with one thread. FFTW 3.3.10 and an OpenBLAS-based
  recurrence provided additional numerical references.
- The provider adapter rejected missing headers and passed a moved-prefix
  serial C11 consumer with source-pinned contract headers. Performance
  was outside the recorded acceptance. The finite LAPACKE and Sparse
  generators have [separate source approvals](interop/README.md#compile-time-generation).
