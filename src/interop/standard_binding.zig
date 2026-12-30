// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! The compatibility profiles share exactly one math core and serial owner.
//! Keep this root out of the explicit execution-provider library.
const Core = @import("zynum-core");
const BLAS = @import("zynum-blas-abi");
const LAPACK = @import("lapacke-interface-owner");
const FFT = @import("fftw-interface-owner");
const Sparse = @import("sparse-interface-owner");

comptime {
    if (BLAS.OwnerIdentity != Core or LAPACK.Provider.OwnerIdentity != Core or
        FFT.Provider.OwnerIdentity != Core or Sparse.Provider.OwnerIdentity != Core)
        @compileError("all standard interfaces must share one Zynum Core");
    _ = BLAS.cblas;
    _ = BLAS.fortran;
    _ = @import("lapacke-exports");
    _ = @import("lapack_fortran.zig");
    _ = @import("fftw-exports");
    _ = @import("sparse-exports");
}
