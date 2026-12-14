# Zig matrix multiplication

The example creates column-major views with `zynum.dense.constMatrix` and
`zynum.dense.matrix`, then calls `zynum.dense.matrixMultiplyF64NN`. It supplies
a caller-owned `zynum.execution.SerialResources` backed by a fixed scratch
buffer.

For `matrixMultiplyF64TN`, call `.transposed()` on the left view. The view
retains its physical dimensions and leading dimension.

Requires Zig 0.17.1. From the repository root, run the example with the default
profile:

```sh
zig build --build-file examples/zig/build.zig run
```

The standalone source package also supports the explicit-only profile with
the same domain API and example:

```sh
zig build example -Dcompatibility=false --release=fast
```

To specialize the default build for the local CPU:

```sh
zig build --build-file examples/zig/build.zig run -Dcpu=native --release=fast
```
