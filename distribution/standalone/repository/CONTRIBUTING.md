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
  zig build test -Dcpu=baseline -Doptimize="$mode"
done
zig build --build-file examples/zig/build.zig run -Doptimize=ReleaseFast
```

For CPU SDK changes, run the [C11 reference suite](README.md#cpu-reference-workloads)
against a relocated installation. The OpenBLAS preflight is optional.

Discuss an interface's data layout, aliasing, workspace, lifetime, and
failure behavior when it changes. Performance submissions should report the
fixture, compiler, CPU, thread policy, raw samples, and independent numerical
check. Follow the [Code of Conduct](CODE_OF_CONDUCT.md) and the
[security policy](SECURITY.md).
