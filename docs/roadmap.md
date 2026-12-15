# Scientific roadmap

The [coverage map](scientific.md) lists implemented operations. Use the
[standalone roadmap](../distribution/standalone/repository/docs/roadmap.md)
for public release goals and [development history](development_history.md)
for dated results.

## Integration priorities

1. Keep one configured numerical core across the selected Zig and ABI
   profiles. Verify lifetime, argument precedence, aliasing, workspace and
   partial-result behavior with native and installed consumers.
2. Preserve the ABPLaS path through LP64 `dgesv`, `zpotrf`, `dstev` and
   `dgelsd`, complex CSR SpMV and SpMM, mixed indices and operator callbacks.
   Qualify the application separately on its selected Heteris provider.
3. Extend finite FFTW, LAPACK, sparse solver and eigensolver selections
   behind the [interface contracts](interop/contracts.md). Keep numerical
   implementations in the corresponding algorithm modules.
4. Compare matched workloads on each native CPU and GPU. Record accuracy,
   workspace, timing scope and the reference build before selecting defaults.

## Open coverage

Native compiler enumeration requires the corresponding target. Full LAPACK,
Sparse, FFTW and FEAST compatibility, broader preconditioners, vendor failure
payload equivalence and integrated GPU execution remain open. Materials
TimeEvolution and statistical convergence require application-level evidence.
