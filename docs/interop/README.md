# Generated numerical interfaces

Each profile selects a finite set of foreign operations. Start with the
[capability map](../scientific.md) for scope and the [interface contracts](contracts.md)
for argument order, workspace queries, lifetime and error behavior.

## Ownership

The combined `zynum_abplas_lp64` library shares one
[configured core](../architecture.md#development-module-boundary).
Keep opaque handles and allocation registries with the artifact that
created them.

| Change | Owner |
| --- | --- |
| Selected symbols, wire layouts or forwarding | [Binding definitions](../../tools) and [templates](../../tools/interface_templates) |
| Validation, index conversion, INFO or callbacks | [Adapters](../../src/interop) and [checked operations](../../src/checked/implementation.zig) |
| Linked interface set | [Build graph](../../build.zig) and composition roots such as [LAPACKE](../../src/lapacke_composed.zig) |

## Compile-time generation

The [finite interface review](../../interface_reviews/finite-generation-v2.json)
binds each LAPACKE and standard Sparse selection to one target, one plan
and its source files. Both families share the Core source list. A change to
a listed file requires a fresh review before those interfaces can be emitted.
Checked Sparse has its own [entry source list](../../tools/checked_sparse_sources.py).

For these families, each `abi_manifest.json` under `interface_subset/` or
`interface_components/` records the selection, target and interface digest.
The build checks that reference and installs the complete v1 manifest,
including the current source and review records. Use the installed manifest
for consumers. The build cache holds intermediate expansions.

Use the [generator](../../tools/generate_interfaces.py) from the full checkout.
Select one family to check it independently, or omit `--family` to verify
every committed output.

```sh
python3 -B tools/generate_interfaces.py list
python3 -B tools/generate_interfaces.py check --zig zig
python3 -B tools/generate_interfaces.py check --family lapacke
python3 -B tools/generate_interfaces.py generate fftw -- \
  --profile fftw3.f64.abplas-v1 --output /absolute/output/fftw
python3 -B tools/generate_interfaces.py generate fftw-f32 -- \
  --profile fftw3.f32.abplas-v1 --output /absolute/output/fftw-f32
```

`check` compares committed selections without writing files. Edit the
profile, schema or template and regenerate. `generate` accepts each
renderer’s own options. The selected build produces optional f32 FFTW,
operator, contour and FEAST outputs on demand.

## Installation

The combined example below requires the selected profiles to pass their
source checks first. For the standalone C API, follow the [CPU SDK guide](../standalone.md#cpu-c-interface).

The default BLAS package and the combined example below use LP64.
Some separate finite LAPACKE and Sparse profiles also offer ILP64.
Select the matching declarations and library when compiling and linking.
Changing a preprocessor macro cannot change the integer width of a binary.

```sh
zig build install-abplas-lp64 -Dcpu=baseline -Doptimize=ReleaseFast \
  -Dblas-interface=lp64 -Dfft-interface=fftw3 -Dfft-f32=true \
  -Dlapacke-qr=true -Dlapacke-complex-gelsd=true -Dlapacke-svd=true \
  -Dlapacke-posv=true -Dlapacke-trtrs=true -Dlapacke-trtri=true \
  -Dlapacke-getri=true -Dlapacke-potri=true -Dsparse-solves=true \
  -Dlapacke-controls=true -Dlapacke-syev=true -Dlapacke-sygv=true \
  -Dlapacke-evd=true -Dlapacke-gvd=true \
  -Dlapacke-gels=true -Dlapacke-gelss=true \
  -Doperator-interface=zynum_v1 -Doperator-phase-agreement=true \
  -Dcontour-interface=zynum_v1 -Dfeast-interface=feast4_lp64_abplas \
  -Dchecked-complex-cholesky=true --prefix /absolute/empty/prefix
```

Use `pkg-config zynum_abplas_lp64` from that prefix. `-Dsparse-solves=true`
adds the finite standard Sparse create/export/product/solve surface to the
combined artifact, alongside checked mixed-index products. Standalone steps
are `install-lapacke-lp64`, `install-lapacke-ilp64`, `install-sparse-lp64`,
`install-sparse-ilp64`, `install-checked-abi` and `install-checked-sparse`.
Use a fresh prefix when changing selections. Ordinary finite vendor layouts
are currently admitted for `apple-arm64-default-c-v1`.

## Verification boundaries

Exercise original foreign declarations and generated headers against the
installed library. Verify symbols, residuals, boundaries, cleanup and the
loaded image. Keep numerical results distinct from declaration checks.
See the [contributor checks](../contributors/README.md) and
[historical checkpoints](checkpoints.md).
