// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Traditional GNU Fortran LP64 entry points for the Standard library.
//! The generated Work table names the local column-major drivers directly.
//! A call cannot resolve an unrelated provider's public LAPACKE symbol.
//! GNU Fortran passes scalar inputs by reference and CHARACTER lengths
//! by value after INFO. These single-character selectors use the first byte.
const Work = @import("lapacke-exports").Work;
const Z = @import("zynum-core").ComplexF64;
const Int = *align(1) const i32;
const Flag = *const i8;
const Info = *align(1) i32;
const Real = ?[*]align(1) f64;
const ConstReal = ?[*]align(1) const f64;
const Complex = ?[*]align(1) Z;
const ConstComplex = ?[*]align(1) const Z;
const Indices = ?[*]align(1) i32;
const ConstIndices = ?[*]align(1) const i32;
const column_major = 102;

/// The C work routine has an extra leading layout argument. Restore the
/// Fortran argument number and leave numerical or resource results intact.
fn result(info: i32) i32 {
    return if (info < -1 and info > -1000) info + 1 else info;
}

export fn dgesv_(n: Int, nrhs: Int, a: Real, lda: Int, ipiv: Indices, b: Real, ldb: Int, info: Info) callconv(.c) void {
    info.* = result(Work.dgesv(column_major, n.*, nrhs.*, a, lda.*, ipiv, b, ldb.*));
}

export fn dpotrf_(uplo: Flag, n: Int, a: Real, lda: Int, info: Info, _: usize) callconv(.c) void {
    info.* = result(Work.dpotrf(column_major, uplo.*, n.*, a, lda.*));
}

export fn zpotrf_(uplo: Flag, n: Int, a: Complex, lda: Int, info: Info, _: usize) callconv(.c) void {
    info.* = result(Work.zpotrf(column_major, uplo.*, n.*, a, lda.*));
}

export fn dgetrf_(m: Int, n: Int, a: Real, lda: Int, ipiv: Indices, info: Info) callconv(.c) void {
    info.* = result(Work.dgetrf(column_major, m.*, n.*, a, lda.*, ipiv));
}

export fn zgetrf_(m: Int, n: Int, a: Complex, lda: Int, ipiv: Indices, info: Info) callconv(.c) void {
    info.* = result(Work.zgetrf(column_major, m.*, n.*, a, lda.*, ipiv));
}

export fn dgetrs_(trans: Flag, n: Int, nrhs: Int, a: ConstReal, lda: Int, ipiv: ConstIndices, b: Real, ldb: Int, info: Info, _: usize) callconv(.c) void {
    info.* = result(Work.dgetrs(column_major, trans.*, n.*, nrhs.*, a, lda.*, ipiv, b, ldb.*));
}

export fn zgetrs_(trans: Flag, n: Int, nrhs: Int, a: ConstComplex, lda: Int, ipiv: ConstIndices, b: Complex, ldb: Int, info: Info, _: usize) callconv(.c) void {
    info.* = result(Work.zgetrs(column_major, trans.*, n.*, nrhs.*, a, lda.*, ipiv, b, ldb.*));
}

export fn dpotrs_(uplo: Flag, n: Int, nrhs: Int, a: ConstReal, lda: Int, b: Real, ldb: Int, info: Info, _: usize) callconv(.c) void {
    info.* = result(Work.dpotrs(column_major, uplo.*, n.*, nrhs.*, a, lda.*, b, ldb.*));
}

export fn zpotrs_(uplo: Flag, n: Int, nrhs: Int, a: ConstComplex, lda: Int, b: Complex, ldb: Int, info: Info, _: usize) callconv(.c) void {
    info.* = result(Work.zpotrs(column_major, uplo.*, n.*, nrhs.*, a, lda.*, b, ldb.*));
}

export fn dstev_(jobz: Flag, n: Int, d: Real, e: Real, z: Real, ldz: Int, work: Real, info: Info, _: usize) callconv(.c) void {
    info.* = result(Work.dstev(column_major, jobz.*, n.*, d, e, z, ldz.*, work));
}

export fn dgesvd_(
    jobu: Flag,
    jobvt: Flag,
    m: Int,
    n: Int,
    a: Real,
    lda: Int,
    s: Real,
    u: Real,
    ldu: Int,
    vt: Real,
    ldvt: Int,
    work: Real,
    lwork: Int,
    info: Info,
    _: usize,
    _: usize,
) callconv(.c) void {
    info.* = result(Work.dgesvd(column_major, jobu.*, jobvt.*, m.*, n.*, a, lda.*, s, u, ldu.*, vt, ldvt.*, work, lwork.*));
}

export fn dgelsd_(
    m: Int,
    n: Int,
    nrhs: Int,
    a: Real,
    lda: Int,
    b: Real,
    ldb: Int,
    s: Real,
    rcond: *align(1) const f64,
    rank: Indices,
    work: Real,
    lwork: Int,
    iwork: Indices,
    info: Info,
) callconv(.c) void {
    info.* = result(Work.dgelsd(column_major, m.*, n.*, nrhs.*, a, lda.*, b, ldb.*, s, rcond.*, rank, work, lwork.*, iwork));
}

export fn dsyevd_(
    jobz: Flag,
    uplo: Flag,
    n: Int,
    a: Real,
    lda: Int,
    w: Real,
    work: Real,
    lwork: Int,
    iwork: Indices,
    liwork: Int,
    info: Info,
    _: usize,
    _: usize,
) callconv(.c) void {
    info.* = result(Work.dsyevd(column_major, jobz.*, uplo.*, n.*, a, lda.*, w, work, lwork.*, iwork, liwork.*));
}

export fn zheev_(
    jobz: Flag,
    uplo: Flag,
    n: Int,
    a: Complex,
    lda: Int,
    w: Real,
    work: Complex,
    lwork: Int,
    rwork: Real,
    info: Info,
    _: usize,
    _: usize,
) callconv(.c) void {
    info.* = result(Work.zheev(column_major, jobz.*, uplo.*, n.*, a, lda.*, w, work, lwork.*, rwork));
}
