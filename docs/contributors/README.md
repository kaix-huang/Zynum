# Contributor guide

## Choose a checkout

Use the full checkout for implementation, inventories, generated interfaces
and native capability checks. Stage a standalone tree for independent
consumer and packaging tests. The public guides own Zig examples, standalone
profile commands and SDK build recipes. [Source staging](../standalone.md#source-and-release-closure) · [Standalone contributors guide source](../../distribution/standalone/repository/docs/contributors/README.md)

## Required checks

Run the private checkers from the component root. They reject inherited
`GIT_*` variables. Use separate caches and an output prefix. Select a reviewed
native target and exact `-Dcpu=baseline` for the inventory-certified tests.
For pending targets use the [test inventory procedure](../development_and_usage.md#test-inventory).

If a change intentionally updates generated files, first review the expected
generated output in the index. The drift checks below compare the worktree
to that reviewed state and flag new untracked outputs.

```bash
out=$(mktemp -d)
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  ZYNUM_VERIFICATION_ROOT="$out" ZIG_LOCAL_CACHE_DIR="$out/zig" \
  ZIG_GLOBAL_CACHE_DIR="$out/global" PYTHONPYCACHEPREFIX="$out/python" \
  bash <<'ZYNUM_VALIDATION'
set -euo pipefail
zig fmt --check build.zig build.zig.zon src test bench examples tools
python3 -m py_compile bench/tools/*.py tools/*.py test/bench/*.py
python3 -B tools/check_build_inventory.py --root .
python3 -B tools/check_test_inventory.py --root . --structure-only
python3 -B tools/generate_interfaces.py check --family fftw --zig zig
zig build test-build-inventory --summary failures
zig build test-test-inventory --summary failures
zig build test-host-tool-smoke -Dcpu=baseline --summary failures
zig build -Dcpu=baseline -Dtest-optimize=debug -Dhost-tool-smoke=false test --summary failures
zig build --release=safe -Dcpu=baseline -Dtest-optimize=safe -Dhost-tool-smoke=false test --summary failures
zig build --release=fast -Dcpu=baseline -Dtest-optimize=fast -Dhost-tool-smoke=false test --summary failures
zig build generate-headers generate-kernel-coverage --summary failures
git --no-pager diff --exit-code -- include/zynum/blas docs/kernel_coverage.json
untracked=$(git ls-files --others --exclude-standard -- include/zynum/blas docs/kernel_coverage.json)
if [[ -n "$untracked" ]]; then
  printf '%s\n' "$untracked"
  exit 1
fi
zig build --summary failures --prefix "$ZYNUM_VERIFICATION_ROOT/install"
ZYNUM_VALIDATION
```

For a release or a change to shared numerical sources, run the
[full interface check](../interop/README.md#compile-time-generation).
Review changes to the selected symbols, argument contracts and source
dependencies before regenerating. Use [profile replay](../interop/checkpoints.md#replay-a-profile)
to reproduce an earlier review.

The explicit host-tool smoke covers the reviewed Python tests, ABI manifest,
C/C++ headers, GNU Fortran smoke when the compiler is available, and ABI
observer tests. Inventory security checks and ABI artifact parity have their
own steps. Keep them separate. With no `-Dcpu`, `test` selects the dynamic
dispatch route and foundation suites. With `-Dcpu=baseline`, it includes
the applicable inventory-gated tests. `-Dhost-tool-smoke=false` only omits
the aggregate from the default test step.

Python test results also check unexpected skips, expected failures and
unexpected successes. An allowed skip binds the literal reason and test
identity to the reviewed `skip_kind`, `predicate_id` and SHA-256 of the
canonical predicate AST. Changing the decorator or its predicate requires
a reviewed inventory change. [Inventory checker](../../tools/check_test_inventory.py)

## Change paths

| Change | Verify |
| --- | --- |
| Public Zig module, view or workspace | Both staged profiles, invalid ranges, aliasing and lifetime, including ReleaseFast. [User guide](../users/README.md) |
| CPU C SDK | Relocated C11 and C++20 consumers with static and shared linkage. [SDK guide](../standalone.md#cpu-c-interface) |
| CBLAS or Fortran exports | Generated declarations, installed signatures and foreign consumers. [ABI reference](../users/fortran.md) |
| Checked or finite generated interface | Regenerate its reviewed outputs and run targeted ABI and native consumer checks. [Interop](../interop/README.md) |
| Kernel or dispatch policy | Correctness and selected-path evidence on the affected hardware. [Tuning](../performance/tuning.md) |
| External resource provider | Missing-SDK rejection, installed consumer, admission and lifetime checks. [Native provider](../native_runtime_provider.md) |
| Packaging or public release | Strict inventory, archive audits and relocated installation. [Release checklist](../open_source_release_checklist.md) |

The separate checked interface requires the following supplemental checks.
Use GNU Fortran for the Fortran consumer. These checks leave canonical Zig
test enumeration unchanged.

```sh
zig build check-checked-abi -Dcpu=baseline --release=safe
zig build test-checked-abi -Dcpu=baseline -Dtest-optimize=safe --release=safe
zig build test-checked-fortran -Dcpu=baseline -Dtest-optimize=safe --release=safe
```

## Repository hygiene

Keep host-local paths, private runbooks, transient benchmark output, compiler
caches and binaries out of the tracked tree. Review new environment controls
with their runtime contract. Describe changes to layout, aliasing, precision,
workspace and error behavior at the interface that owns them.
