# Contributing

Contributions are distributed under the project's GNU LGPL-3.0-or-later
license. Preserve SPDX notices, copyright lines, and source attribution when
moving or adapting code. Use synthetic inputs for examples and test fixtures.

Use Zig 0.17.1. Exercise the baseline numerical contract in all three modes
and run the standalone consumer from an external build prefix.

```sh
build_root=$(mktemp -d)
export ZIG_LOCAL_CACHE_DIR="$build_root/zig-local"
export ZIG_GLOBAL_CACHE_DIR="$build_root/zig-global"
for mode in Debug ReleaseSafe ReleaseFast; do
  for profile in true false; do
    zig build test -Dcpu=baseline -Ddispatch=dynamic \
      -Dcompatibility="$profile" -Doptimize="$mode"
  done
done
zig build example-patterns -Dcompatibility=false --release=fast
zig build --build-file examples/zig/build.zig run -Doptimize=ReleaseFast
```

For compatibility changes, run the Linux CI compatibility step with a C11
compiler, GNU Fortran and pkg-config. It compares all four installed
declaration files with the generator output and checks the matrix result
from both examples using each linkage after moving the install prefix.
The default Zig tests also exercise BLAS, LAPACK and sparse operations
through the combined module and the individual modules.

For CPU SDK changes, run the [C11 reference suite](README.md#cpu-reference-workloads)
against a relocated installation. The OpenBLAS preflight is optional.

Discuss an interface's data layout, aliasing, workspace, lifetime, and
failure behavior when it changes. Performance submissions should report the
fixture, compiler, CPU, thread policy, raw samples, and independent numerical
check. Follow the [Code of Conduct](CODE_OF_CONDUCT.md) and the
[security policy](SECURITY.md).

Compare like operations. Record whether plan creation, validation,
normalization, input preservation and residual verification are timed.
For a transform, report the direction, precision, shape and layout. For
an iterative solve, include the achieved residual and stopping criterion.
Keep correctness failures visible and exclude them from speed claims.

## GPU changes

Run `zig build test-gpu-host test-gpu-bench gpu-check gpu-bench-check`
on a Linux host. Cross-compilation and host models verify parts of the
implementation. Record device-test results separately. Include the
driver version, GPU, layout, math mode and whether timings include host
transfers or device synchronization. See the [GPU guide](docs/gpu.md).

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
