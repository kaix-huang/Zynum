// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

pub const headers = [_][]const u8{
    "include/zynum/blas/abi_manifest.json",
    "include/zynum/blas/blas.f90",
    "include/zynum/blas/blas.h",
    "include/zynum/blas/cblas.h",
};
pub const linux_pc = @embedFile("../pkgconfig/zynum_blas.pc") ++ "Libs.private: -lm -pthread\n";
