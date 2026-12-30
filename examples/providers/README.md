# Select a numerical library in CMake

This C11 application solves two equations with `LAPACKE_dgesv` and
checks the solution with `cblas_dgemv`. The solver and residual check
are identical for every build. The provider choice is local to one
CMake interface target. Each build needs only its selected installation.

From the repository root, set the prefix of the
[installed Standard SDK](../../bindings/standard/README.md#install-and-link)
and run the example with CMake 3.22 or later.

```sh
cmake -S examples/providers -B ../solve-z \
  -DSOLVE_PROVIDER=zynum-shared -DCMAKE_PREFIX_PATH="$prefix"
cmake --build ../solve-z
ctest --test-dir ../solve-z -V
```

The expected solution is `x = [1, 2]` with both residuals zero. The
first pivot must exchange the two rows. To change providers, repeat the
three steps in a fresh build directory with one of these configurations.

| Provider | Configure arguments |
| --- | --- |
| Zynum archive | `-DSOLVE_PROVIDER=zynum-static -DCMAKE_PREFIX_PATH="$prefix"` |
| OpenBLAS with LAPACKE | `-DSOLVE_PROVIDER=openblas -DOpenBLAS_ROOT=/path/to/openblas` |
| Linux oneMKL with the [Intel CMake package](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2025-2/cmake-config-for-onemkl.html) | `-DSOLVE_PROVIDER=mkl -DMKL_DIR="$MKLROOT/lib/cmake/mkl"` |

Use LP64 throughout. OpenBLAS needs `cblas.h` and `lapacke.h` together
under `include` or `include/openblas`, with a shared library under
`lib` or `lib64`. The oneMKL configuration uses sequential execution.
The example keeps vendor-specific declarations at the top of
[solve.c](solve.c) and checks integer widths at compile time.

### Adapting an existing build

Keep the application target linked to `numerics` and change the selected
provider in [CMakeLists.txt](CMakeLists.txt). Use a distinct build directory
for each provider to avoid inheriting discovery results. Check the final
link command with `cmake --build <build-dir> --verbose`.

A search prefix alone does not select a provider. CMake's
[FindBLAS](https://cmake.org/cmake/help/latest/module/FindBLAS.html)
and [FindLAPACK](https://cmake.org/cmake/help/latest/module/FindLAPACK.html)
can choose a different installation. Their success does not establish
the CBLAS or LAPACKE header location, integer width or the availability
of every driver. Zynum deliberately keeps its own package names.

To reuse an existing object file, first check its integer and complex
types, calling convention and required symbols against both providers.
See [relinking the same object](../../bindings/standard/README.md#verify-a-consumer).
