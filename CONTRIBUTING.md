# Contributing To Zynum

Use the development checkout for source changes. The Zig domain API groups
matrix operations under `dense`, periodic operators under `grid`, Chebyshev
algorithms under `spectral.chebyshev`, and caller-owned resources under
`execution`. The CPU C SDK uses `<zynum/cpu.h>` and `zynum_cpu`. BLAS Level 1–3
routines and the CBLAS and Fortran interfaces remain available through the
compatibility profile.

By contributing, you agree that your contribution may be distributed under the
project's GNU LGPL-3.0-or-later license. Follow `CODE_OF_CONDUCT.md`, and report
security issues through `SECURITY.md` rather than a public issue.

## Development Setup

Use Zig 0.17.1 for standalone builds and release verification, and Python
3.10 or newer for repository tooling. Stage a portable source tree for
consumer verification using the [standalone guide](docs/standalone.md#source-and-release-closure).
Keep development inventory runs and standalone consumer evidence separate.
Repository validation rejects inherited environment variables whose names start
with `GIT_`. Run the canonical sanitized validation sequence from the
[Contributor Guide](docs/contributors/README.md#required-checks). That is the
authoritative list for Python tooling, inventories, generated files, baseline
correctness modes, formatting, and the default build.

Use the [release checklist](docs/open_source_release_checklist.md#required-validation)
to read the current native inventory by target and optimization mode. Report
compiler enumeration, compile/link checks, and numerical correctness runs
separately.

Inventory-dependent tests require the exact `-Dcpu=baseline` query. Ordinary
`zig build` produces a baseline library with runtime dispatch and is unrestricted
by the inventory. For AArch64 performance work, build the feature tier being
tuned and run the separate native-feature correctness step on a matching host:

```sh
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  sh <<'ZYNUM_AARCH64_CHECKS'
set -eu
zig build -Dtarget=aarch64-macos -Dcpu=apple_m5 --release=fast --summary failures
zig build test -Dtarget=aarch64-macos -Dcpu=baseline -Dtest-optimize=fast --release=fast --summary failures
zig build test-native-feature -Dcpu=native -Dtest-optimize=safe --release=safe --summary failures
ZYNUM_AARCH64_CHECKS
```

Zig 0.17 recognizes Apple M5 through `-Dcpu=native`, including its SME feature
set. The explicit `apple_m5` build above is compile coverage; local specialized
builds can use `zig build -Dcpu=native --release=fast`.

`test-native-feature` reuses the official test bodies but is correctness-only;
it does not create or satisfy frozen inventory evidence. It rejects baseline,
foreign, and unsupported CPU profiles instead of falling back to emulation or
compile-only behavior.

## Test And Build Inventories

`tools/test_inventory.json` and the build inventory define the checked public
test and build surfaces. Official Zig test runners validate the applicable
inventory before executing test bodies. Native evidence is target-specific:
cross-compilation and emulation do not satisfy a native execution row, and a
missing target class cannot borrow observations from another OS, libc, object
format, or CPU profile.

The inventory checkers fail closed on malformed, unreviewed, or incomplete
inputs. Their code-pinned digests are review controls, not signatures or proof
of remote execution. Treat inventory refresh as a dedicated maintenance change:

- run the checker before and after the refresh;
- inspect the complete inventory and checker/runner changes together;
- keep generated evidence and local maintenance records outside the repository;
- do not hand-edit content-addressed identifiers or infer native results; and
- use the strict release checks from
  `docs/open_source_release_checklist.md` before publishing.

The supported source refresh entry point is:

```sh
python3 -B tools/check_build_inventory.py --refresh-source-derived
```

For exact schemas, bounds, exit statuses, and publication behavior, read the
authoritative implementations in `tools/check_build_inventory.py`,
`tools/check_test_inventory.py`, and the inventory runner sources. Do not copy
their internal state machines into a change description.

Publication and cleanup tools assume no untrusted writer shares the publisher's
effective filesystem credentials. Use an isolated workspace, preserve reported
recovery material for offline inspection, and never manually remove an
uncertain artifact merely because its pathname looks familiar.

## Contribution Rules

- Keep public BLAS ABI symbols compatible unless a breaking change is explicitly
  documented.
- Keep new numerical kernels behind capability-based dispatch; do not gate on
  marketing CPU names when an ISA feature expresses the requirement.
- Preserve the portable, whole-operation fallback and fail before caller-visible
  mutation when an optimized route cannot proceed.
- Add correctness tests for public behavior changes.
- Add reproducible benchmark evidence for dispatch, kernel, threading, packing,
  or workspace changes.
- Regenerate compatibility headers after changing exported ABI functions.
- Preserve unrelated work and keep raw reports, profiler output, disassembly,
  and host-local instructions out of the public tree.

## Kernel Changes

Kernel ownership flows from core semantics through operation-family dispatch,
catalog contracts, tuning, planning, and executors to architecture-specific
instruction bodies. Architecture files own feature checks and hardware state;
they do not own shape policy or independent worker pools.

Before adding a body, define or update its catalog contract: operation and
scalar domain, capability, lifecycle, layout and stride support, alignment and
aliasing, tails, output ownership, hardware state, workspace, and total
fallback. Use a stable semantic ID rather than a source filename, benchmark
revision, or CPU product name.

New or changed candidates need:

- forced-path differential correctness across boundary and tail cases;
- target-specific build proof and separate native execution proof;
- focused fresh-process candidate/control measurements around the proposed gate;
- the affected full Level 1, Level 2, or Level 3 sweep;
- external comparator data when making a comparator claim; and
- ABI/state restoration proof for SVE, SME, AMX, or other stateful code.

Cross-compilation proves that a tier builds; it does not establish native
correctness or performance. See `docs/architecture.md`,
`docs/performance/benchmarking.md`, and the appropriate architecture note.

## Pull Request Checklist

- `zig fmt --check build.zig build.zig.zon src test bench examples tools` passes.
- `python3 -m py_compile bench/tools/*.py tools/*.py` passes when Python tooling
  changes.
- `debug` baseline tests pass when checked API behavior changes:
  `zig build -Dcpu=baseline -Dtest-optimize=debug test --summary failures`.
- `safe` baseline tests pass when checked API behavior changes:
  `zig build --release=safe -Dcpu=baseline -Dtest-optimize=safe test --summary failures`.
- `fast` baseline tests pass when dispatch, kernels, or `fast`-only
  paths change:
  `zig build --release=fast -Dcpu=baseline -Dtest-optimize=fast test --summary failures`.
- `zig build generate-headers --summary failures` has been run after ABI export
  changes.
- `zig build generate-kernel-coverage --summary failures` has been run after a
  kernel descriptor, lifecycle, capability, or evidence-cell change.
- Public documentation describes user-visible changes.
- Standalone API changes include the applicable [package and installed consumer checks](docs/contributors/README.md#choose-a-checkout).
- Performance claims include enough command, artifact, target, thread, and
  comparator context to reproduce them.

## Contact

Use `SUPPORT.md` to route project questions and issue reports. Security issues
must follow `SECURITY.md`, and conduct concerns must follow
`CODE_OF_CONDUCT.md`.
