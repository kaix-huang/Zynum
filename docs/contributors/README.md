# Contributor Guide

This layer is for people changing Zynum itself. It collects the public
development workflow without mixing in host-local runbooks or raw benchmark
journals.

## Choose a checkout

Use the development checkout for source changes, build and test inventories,
generators, and architecture-specific validation. Use the staged standalone
source tree to test the package as an independent consumer. The
[source staging guide](../standalone.md#source-and-release-closure) gives the
staging command and manifest verification.

The standalone package requires Zig 0.17.1. Its default and
`-Dcompatibility=false` profiles share `dense`, `grid`, `spectral.chebyshev`,
and `execution`. The explicit-only profile excludes the historical facades
and compatibility install step. In the staged source root, run the Zig
contract and verify the numerical sequence without timing.

```sh
zig build test -Dcpu=baseline -Doptimize=ReleaseSafe
zig build test -Dcompatibility=false -Dcpu=baseline -Doptimize=ReleaseSafe
zig build bench-sequence -Dcompatibility=false -Doptimize=ReleaseFast -- --verify-only
```

The staged workflow also defines Debug and ReleaseFast Zig checks for x86-64
GNU/Linux and Windows GNU. Record the target, optimization mode, profile and
source manifest for each actual run. Report cross-compilation, emulator runs,
and native execution separately.

Changes to the CPU C SDK require the [installed consumer checks](../standalone.md#cpu-c-interface).
Use the installed `<zynum/cpu.h>` and `zynum_cpu` from a moved prefix and
exercise the C11 and C++20 consumers. Track shared and static linkage separately
on x86-64 GNU/Linux and Windows GNU.

## Required Checks

Check the applicable native enumeration rows in the
[release checklist](../open_source_release_checklist.md#required-validation)
before running the canonical baseline sequence. For pending targets, record
compile/link checks and any separate native-feature or dynamic-dispatch
correctness runs. Obtain native compiler enumeration to fill the pending rows.

Repository validation fails closed when any inherited environment name starts
with `GIT_`. If a change intentionally updates generated files, stage those
expected outputs before running this block. The generator rerun below then
rejects only additional working-tree drift or new untracked outputs. Run the
required checks in this sanitized subprocess:

```sh
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  bash <<'ZYNUM_VALIDATION'
set -euo pipefail
zig fmt --check build.zig build.zig.zon src test bench examples tools
PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile bench/tools/*.py tools/*.py
python3 -B tools/check_build_inventory.py --root .
python3 -B tools/check_test_inventory.py --root . --structure-only
python3 -B tools/generate_interfaces.py check --zig zig
zig build test-build-inventory --summary failures
zig build test-test-inventory --summary failures
zig build test-host-tool-smoke -Dcpu=baseline --summary failures
zig build -Dcpu=baseline -Dtest-optimize=debug -Dhost-tool-smoke=false test --summary failures
zig build --release=safe -Dcpu=baseline -Dtest-optimize=safe -Dhost-tool-smoke=false test --summary failures
zig build --release=fast -Dcpu=baseline -Dtest-optimize=fast -Dhost-tool-smoke=false test --summary failures
zig build generate-headers --summary failures
zig build generate-kernel-coverage --summary failures
if ! git --no-pager diff --exit-code -- include/zynum/blas docs/kernel_coverage.json; then
  echo "The generator produced additional unstaged changes."
  echo "Review them, then stage the intended generated outputs before retrying."
  exit 1
fi
untracked="$(git ls-files --others --exclude-standard -- include/zynum/blas docs/kernel_coverage.json)"
if [[ -n "$untracked" ]]; then
  echo "The generator produced untracked outputs. Review and stage them before retrying."
  printf '%s\n' "$untracked"
  exit 1
fi
zig build --summary failures
ZYNUM_VALIDATION
```

With explicit `-Dcpu=baseline`, the `test` step runs the test-inventory gate,
all applicable Zig correctness tests, and the `test-host-tool-smoke` aggregate.
Without `-Dcpu`, it runs dynamic-dispatch correctness, the LAPACK and Sparse
correctness suites, and host-tool smoke. Set
`-Dhost-tool-smoke=false` when that aggregate has already run; invoking
`zig build test-host-tool-smoke` explicitly always runs it. The aggregate
includes the inventory-declared Python tooling tests, ABI manifest, C/C++ header
smoke checks, the Fortran module smoke when `gfortran` is available, and ABI
baseline observer tests. It does not
include build-inventory security, test-inventory security, or ABI artifact parity.
Run the independent `test-build-inventory` and `test-test-inventory` steps
separately, as shown above.

Changes to the [checked C/Fortran interface](../interop/README.md) also require
its explicit supplemental checks:

```sh
zig build check-checked-abi -Dcpu=baseline --release=safe
zig build test-checked-abi -Dcpu=baseline -Dtest-optimize=safe --release=safe
zig build test-checked-fortran -Dcpu=baseline -Dtest-optimize=safe --release=safe
```

The Fortran check requires an installed GNU Fortran compiler. Modify the checked
schema or generator, regenerate all six outputs, and review the resulting diff.
These consumer checks do not create canonical Zig inventory observations. The
[isolated module comparison tools](../../bench/modules/README.md) build and
measure separately; do not run measurements alongside validation or compilation.

CI runs the inventory validators and representative fail-closed security cases
for each change. Native correctness runs on macOS and x86_64 Linux; the Linux
baseline inventory job is compile/link-only while native observations are
pending. ARM Linux receives compile/link checks. Windows adds installed DLL
export and representative-call smoke checks to its compile/link coverage.
The release workflow runs both complete
inventory security suites. All CI jobs feed the final gate; a security-case
failure does not skip platform testing.

The canonical Python tooling gate reports and rejects unexpected skips, expected
failures, and unexpected successes. An allowed skip is bound to exact
`skip_kind`, reviewed `predicate_id`, and `predicate_ast_sha256`, the lowercase
SHA-256 of canonical
`ast.dump(predicate_expr, annotate_fields=True, include_attributes=False,
show_empty=True)` (or the equivalent default on Python 3.12 and earlier), as
well as its test identity and literal reason. Changing `unittest.skipIf` to
`unittest.skipUnless`, changing the predicate, or substituting unconditional
`unittest.skip` fails closed.

When ABI exports or kernel registrations change, regenerate the corresponding
files and check that `include/zynum/blas/` and `docs/kernel_coverage.json` have
no unexpected drift.

## Change Paths

| Change type | Read first | Validate with |
| --- | --- | --- |
| Public Zig API | [API guide](../development_and_usage.md), [Standalone guide](../standalone.md) | Zig contract, both standalone profiles, and examples |
| CPU C SDK | [CPU installation and consumers](../standalone.md#cpu-c-interface) | Relocated C11 and C++20 consumers, shared and static ABI |
| BLAS ABI export | [`../fortran_compatibility.md`](../fortran_compatibility.md), [`../architecture.md`](../architecture.md) | ABI tests, generated headers |
| Core BLAS semantics | [`../architecture.md`](../architecture.md) | API and ABI tests |
| Kernel dispatch or tuning | [`../performance/README.md`](../performance/README.md), [`../common/benchmarking.md`](../common/benchmarking.md) | Correctness, focused probes, sweep evidence |
| Release prep | [`../open_source_release_checklist.md`](../open_source_release_checklist.md) | Full validation checklist |

## Repository Hygiene

- Keep public docs in English.
- Keep benchmark claims tied to commands, CSV paths, target details, comparator
  libraries, and thread policy.
- Keep host-local notes, profiler transcripts, raw CSVs, and private runbooks
  out of the repository.
- Keep local planning artifacts outside the repository; they are not package,
  CI, or release inputs.
- Do not add new `ZYNUM_*` environment variables without changing the documented
  runtime contract.
