/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */
#ifdef ZYNUM_TEST_CUSTOM_COMPLEX
#define LAPACK_COMPLEX_CUSTOM
typedef struct { double real, imag; } lapack_complex_double;
typedef lapack_complex_double caller_complex;
#define lapack_complex_double_real(z) ((z).real)
#define lapack_complex_double_imag(z) ((z).imag)
#endif
/* Legacy C++ callers may wrap C library includes. */
#ifdef __cplusplus
extern "C" {
#endif
#include <lapacke.h>
#ifdef __cplusplus
}
#endif
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
#include <type_traits>
#define ABI_TYPE(fn, type) static_assert(std::is_same_v<decltype(&fn), type>, #fn " signature")
#else
#define ABI_TYPE(fn, type) _Static_assert(_Generic(&fn, type: 1, default: 0), #fn " signature")
#endif

typedef lapack_int (*gesv_sig)(int, lapack_int, lapack_int, double*, lapack_int, lapack_int*, double*, lapack_int);
typedef lapack_int (*stev_sig)(int,char,lapack_int,double*,double*,double*,lapack_int);
typedef lapack_int (*stev_work_sig)(int,char,lapack_int,double*,double*,double*,lapack_int,double*);
typedef lapack_int (*gelsd_sig)(int,lapack_int,lapack_int,lapack_int,double*,lapack_int,double*,lapack_int,double*,double,lapack_int*);
typedef lapack_int (*gelsd_work_sig)(int,lapack_int,lapack_int,lapack_int,double*,lapack_int,double*,lapack_int,double*,double,lapack_int*,double*,lapack_int,lapack_int*);
typedef lapack_int (*potrf_sig)(int,char,lapack_int,double*,lapack_int);
typedef lapack_int (*zpotrf_sig)(int,char,lapack_int,lapack_complex_double*,lapack_int);
typedef lapack_int (*getrf_sig)(int,lapack_int,lapack_int,double*,lapack_int,lapack_int*);
typedef lapack_int (*zgetrf_sig)(int,lapack_int,lapack_int,lapack_complex_double*,lapack_int,lapack_int*);
typedef lapack_int (*getrs_sig)(int,char,lapack_int,lapack_int,const double*,lapack_int,const lapack_int*,double*,lapack_int);
typedef lapack_int (*zgetrs_sig)(int,char,lapack_int,lapack_int,const lapack_complex_double*,lapack_int,const lapack_int*,lapack_complex_double*,lapack_int);
typedef lapack_int (*potrs_sig)(int,char,lapack_int,lapack_int,const double*,lapack_int,double*,lapack_int);
typedef lapack_int (*zpotrs_sig)(int,char,lapack_int,lapack_int,const lapack_complex_double*,lapack_int,lapack_complex_double*,lapack_int);
#ifdef ZYNUM_TEST_CUSTOM_COMPLEX
typedef lapack_int (*caller_zpotrf_sig)(int,char,lapack_int,caller_complex*,lapack_int);
ABI_TYPE(LAPACKE_zpotrf,caller_zpotrf_sig);
#elif defined(__cplusplus) && defined(LAPACK_COMPLEX_C99)
__extension__ typedef __complex__ double caller_complex;
typedef lapack_int (*caller_zpotrf_sig)(int,char,lapack_int,caller_complex*,lapack_int);
ABI_TYPE(LAPACKE_zpotrf,caller_zpotrf_sig);
#endif
typedef lapack_int (*gesvd_sig)(int,char,char,lapack_int,lapack_int,double*,lapack_int,double*,double*,lapack_int,double*,lapack_int,double*);
typedef lapack_int (*gesvd_work_sig)(int,char,char,lapack_int,lapack_int,double*,lapack_int,double*,double*,lapack_int,double*,lapack_int,double*,lapack_int);
typedef lapack_int (*heev_sig)(int,char,char,lapack_int,lapack_complex_double*,lapack_int,double*);
typedef lapack_int (*heev_work_sig)(int,char,char,lapack_int,lapack_complex_double*,lapack_int,double*,lapack_complex_double*,lapack_int,double*);
typedef lapack_int (*syevd_sig)(int,char,char,lapack_int,double*,lapack_int,double*);
typedef lapack_int (*syevd_work_sig)(int,char,char,lapack_int,double*,lapack_int,double*,double*,lapack_int,lapack_int*,lapack_int);
ABI_TYPE(LAPACKE_dgesv,gesv_sig);
ABI_TYPE(LAPACKE_dgesv_work,gesv_sig);
ABI_TYPE(LAPACKE_dstev,stev_sig);
ABI_TYPE(LAPACKE_dstev_work,stev_work_sig);
ABI_TYPE(LAPACKE_dgelsd,gelsd_sig);
ABI_TYPE(LAPACKE_dgelsd_work,gelsd_work_sig);
ABI_TYPE(LAPACKE_dpotrf,potrf_sig);
ABI_TYPE(LAPACKE_dpotrf_work,potrf_sig);
ABI_TYPE(LAPACKE_zpotrf,zpotrf_sig);
ABI_TYPE(LAPACKE_zpotrf_work,zpotrf_sig);
ABI_TYPE(LAPACKE_dgetrf,getrf_sig);
ABI_TYPE(LAPACKE_dgetrf_work,getrf_sig);
ABI_TYPE(LAPACKE_zgetrf,zgetrf_sig);
ABI_TYPE(LAPACKE_zgetrf_work,zgetrf_sig);
ABI_TYPE(LAPACKE_dgetrs,getrs_sig);
ABI_TYPE(LAPACKE_dgetrs_work,getrs_sig);
ABI_TYPE(LAPACKE_zgetrs,zgetrs_sig);
ABI_TYPE(LAPACKE_zgetrs_work,zgetrs_sig);
ABI_TYPE(LAPACKE_dpotrs,potrs_sig);
ABI_TYPE(LAPACKE_dpotrs_work,potrs_sig);
ABI_TYPE(LAPACKE_zpotrs,zpotrs_sig);
ABI_TYPE(LAPACKE_zpotrs_work,zpotrs_sig);
ABI_TYPE(LAPACKE_dgesvd,gesvd_sig);
ABI_TYPE(LAPACKE_dgesvd_work,gesvd_work_sig);
ABI_TYPE(LAPACKE_zheev,heev_sig);
ABI_TYPE(LAPACKE_zheev_work,heev_work_sig);
ABI_TYPE(LAPACKE_dsyevd,syevd_sig);
ABI_TYPE(LAPACKE_dsyevd_work,syevd_work_sig);

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); exit(EXIT_FAILURE); } } while (0)
enum { padded_capacity = 64 };
static const double canary = -918273.5;
static size_t index_at(int layout, int ld, int row, int col) {
    return (size_t)(layout == LAPACK_ROW_MAJOR ? row * ld + col : col * ld + row);
}
static void near(double actual, double expected) {
    CHECK(isfinite(actual));
    if (fabs(actual - expected) > 2e-10 * (1 + fabs(expected))) {
        fprintf(stderr,"%.17g != %.17g\n",actual,expected);
        exit(EXIT_FAILURE);
    }
}
static int padded_ld(int layout, int rows, int cols) {
    return (layout == LAPACK_ROW_MAJOR ? cols : rows) + 2;
}
static void fill(double* out, int layout, int ld, int rows, int cols, const double* row_major) {
    for (size_t i=0; i<padded_capacity; ++i) out[i]=canary;
    for (int i=0; i<rows; ++i) for (int j=0; j<cols; ++j)
        out[index_at(layout,ld,i,j)] = row_major[i*cols+j];
}
static void padding_unchanged(const double* out, int layout, int ld, int rows, int cols) {
    int used[padded_capacity] = {0};
    for (int i=0; i<rows; ++i) for (int j=0; j<cols; ++j) used[index_at(layout,ld,i,j)]=1;
    for (size_t k=0; k<padded_capacity; ++k) if (!used[k]) CHECK(out[k]==canary);
}
static double at(const double* m,int layout,int ld,int i,int j) {
    return m[index_at(layout,ld,i,j)];
}
static double* work_buffer(double query,lapack_int* length) {
    CHECK(isfinite(query) && query >= 1 && query < INT32_MAX);
    *length=(lapack_int)ceil(query);
    double* data=(double*)malloc((size_t)*length*sizeof(double));
    CHECK(data);
    return data;
}

static void test_gesv(int layout, int work) {
    const double a[] = {0,2,1, 2,3,4, 5,1,2};
    const double b[] = {3,0, 9,1, 8,2};
    const int n=3,nrhs=2,lda=padded_ld(layout,n,n),ldb=padded_ld(layout,n,nrhs);
    double aw[padded_capacity], bw[padded_capacity];
    lapack_int pivots[3]={0,0,0};
    fill(aw,layout,lda,n,n,a);
    fill(bw,layout,ldb,n,nrhs,b);
    gesv_sig solve=work?LAPACKE_dgesv_work:LAPACKE_dgesv;
    CHECK(solve(layout,n,nrhs,aw,lda,pivots,bw,ldb)==0);
    for(int i=0;i<n;++i) {
        CHECK(pivots[i]>=i+1 && pivots[i]<=n);
        for(int j=0;j<nrhs;++j) {
            double sum=0;
            for(int k=0;k<n;++k) sum+=a[i*n+k]*at(bw,layout,ldb,k,j);
            near(sum,b[i*nrhs+j]);
        }
    }
    CHECK(pivots[0]!=1);
    padding_unchanged(aw,layout,lda,n,n);
    padding_unchanged(bw,layout,ldb,n,nrhs);
    const double singular[] = {1,2,3, 2,4,6, 1,2,3};
    fill(aw,layout,lda,n,n,singular);
    fill(bw,layout,ldb,n,nrhs,b);
    CHECK(solve(layout,n,nrhs,aw,lda,pivots,bw,ldb)>0);
}

/* Reuse a factor for different right sides and a transposed solve. */
static void test_getrf_getrs(int layout, int work) {
    const double a[]={0,2,1, 2,3,4, 5,1,2};
    const double rhs[2][6]={{3,0,9,1,8,2}, {1,-2,4,3,2,7}};
    const int n=3,nrhs=2,lda=padded_ld(layout,n,n),ldb=padded_ld(layout,n,nrhs);
    double aw[padded_capacity],saved[padded_capacity],bw[padded_capacity];
    lapack_int pivots[3], saved_pivots[3];
    getrf_sig factor=work?LAPACKE_dgetrf_work:LAPACKE_dgetrf;
    getrs_sig solve=work?LAPACKE_dgetrs_work:LAPACKE_dgetrs;
    fill(aw,layout,lda,n,n,a);
    CHECK(factor(layout,n,n,aw,lda,pivots)==0);
    CHECK(pivots[0]==3);
    for(int i=0;i<n;++i) CHECK(pivots[i]>=i+1 && pivots[i]<=n);
    memcpy(saved,aw,sizeof(saved));
    memcpy(saved_pivots,pivots,sizeof(saved_pivots));
    padding_unchanged(aw,layout,lda,n,n);
    for(int pass=0;pass<2;++pass) {
        fill(bw,layout,ldb,n,nrhs,rhs[pass]);
        CHECK(solve(layout,pass?'T':'N',n,nrhs,aw,lda,pivots,bw,ldb)==0);
        for(int i=0;i<n;++i) for(int j=0;j<nrhs;++j) {
            double sum=0;
            for(int k=0;k<n;++k)
                sum+=a[pass?k*n+i:i*n+k]*at(bw,layout,ldb,k,j);
            near(sum,rhs[pass][i*nrhs+j]);
        }
        CHECK(memcmp(aw,saved,sizeof(saved))==0);
        CHECK(memcmp(pivots,saved_pivots,sizeof(pivots))==0);
        padding_unchanged(bw,layout,ldb,n,nrhs);
    }
    const double singular[]={1,0,0, 0,0,0, 0,0,2};
    fill(aw,layout,lda,n,n,singular);
    CHECK(factor(layout,n,n,aw,lda,pivots)==2);
    padding_unchanged(aw,layout,lda,n,n);
}

/* A and B occupy disjoint elements of the same padded parent. Their
 * bounding spans overlap in either layout; no active matrix entry aliases. */
static void test_split_rhs(int layout,int work) {
    const double matrices[2][4]={{0,2,1,3}, {4,1,1,3}};
    const double solution[]={1,-2,3,4};
    const int n=2,ld=5;
    for(int method=0;method<3;++method) {
        const double* a=matrices[method==2];
        double parent[padded_capacity],rhs[4],factor[4];
        double* b=parent+2;
        lapack_int pivots[2];
        fill(parent,layout,ld,n,n,a);
        for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
            double sum=0;
            for(int k=0;k<n;++k) sum+=a[i*n+k]*solution[k*n+j];
            rhs[i*n+j]=sum;
            b[index_at(layout,ld,i,j)]=sum;
        }
        if(method==0) {
            gesv_sig solve=work?LAPACKE_dgesv_work:LAPACKE_dgesv;
            CHECK(solve(layout,n,n,parent,ld,pivots,b,ld)==0);
        } else {
            if(method==1) {
                getrf_sig decompose=work?LAPACKE_dgetrf_work:LAPACKE_dgetrf;
                CHECK(decompose(layout,n,n,parent,ld,pivots)==0);
            } else {
                potrf_sig decompose=work?LAPACKE_dpotrf_work:LAPACKE_dpotrf;
                CHECK(decompose(layout,'L',n,parent,ld)==0);
            }
            for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
                CHECK(at(b,layout,ld,i,j)==rhs[i*n+j]);
                factor[i*n+j]=at(parent,layout,ld,i,j);
            }
            if(method==1) {
                getrs_sig solve=work?LAPACKE_dgetrs_work:LAPACKE_dgetrs;
                CHECK(solve(layout,'N',n,n,parent,ld,pivots,b,ld)==0);
            } else {
                potrs_sig solve=work?LAPACKE_dpotrs_work:LAPACKE_dpotrs;
                CHECK(solve(layout,'L',n,n,parent,ld,b,ld)==0);
            }
            for(int i=0;i<n;++i) for(int j=0;j<n;++j)
                CHECK(at(parent,layout,ld,i,j)==factor[i*n+j]);
        }
        for(int i=0;i<n;++i) for(int j=0;j<n;++j)
            near(at(b,layout,ld,i,j),solution[i*n+j]);
        for(size_t k=0;k<padded_capacity;++k)
            if(k>=4 && (k<5 || k>=9)) CHECK(parent[k]==canary);
    }
}

static void test_potrf(int layout,int work,char uplo) {
    const double a[] = {4,2,-2, 2,10,5, -2,5,9};
    const int n=3,ld=padded_ld(layout,n,n);
    double aw[padded_capacity];
    fill(aw,layout,ld,n,n,a);
    potrf_sig chol=work?LAPACKE_dpotrf_work:LAPACKE_dpotrf;
    CHECK(chol(layout,uplo,n,aw,ld)==0);
    for(int i=0;i<n;++i) {
        CHECK(at(aw,layout,ld,i,i)>0);
        for(int j=0;j<n;++j) {
            double sum=0;
            for(int k=0;k<=i && k<=j;++k) {
                if(uplo=='L') sum+=at(aw,layout,ld,i,k)*at(aw,layout,ld,j,k);
                else sum+=at(aw,layout,ld,k,i)*at(aw,layout,ld,k,j);
            }
            near(sum,a[i*n+j]);
        }
    }
    padding_unchanged(aw,layout,ld,n,n);
    const double rhs[2][6]={{2,1,5,-3,8,2}, {-1,2,3,4,-5,6}};
    const int nrhs=2,ldb=padded_ld(layout,n,nrhs);
    double saved[padded_capacity],bw[padded_capacity];
    memcpy(saved,aw,sizeof(saved));
    potrs_sig solve=work?LAPACKE_dpotrs_work:LAPACKE_dpotrs;
    for(int pass=0;pass<2;++pass) {
        fill(bw,layout,ldb,n,nrhs,rhs[pass]);
        CHECK(solve(layout,uplo,n,nrhs,aw,ld,bw,ldb)==0);
        for(int i=0;i<n;++i) for(int j=0;j<nrhs;++j) {
            double sum=0;
            for(int k=0;k<n;++k) sum+=a[i*n+k]*at(bw,layout,ldb,k,j);
            near(sum,rhs[pass][i*nrhs+j]);
        }
        CHECK(memcmp(aw,saved,sizeof(saved))==0);
        padding_unchanged(bw,layout,ldb,n,nrhs);
    }
    const double indefinite[]= {-1,0,0, 0,1,0, 0,0,1};
    fill(aw,layout,ld,n,n,indefinite);
    CHECK(chol(layout,uplo,n,aw,ld)==1);
}

typedef struct {double re,im;} pair;
static pair zadd(pair a,pair b) { pair z={a.re+b.re,a.im+b.im}; return z; }
static pair zconj(pair a) { pair z={a.re,-a.im}; return z; }
static pair zmul(pair a,pair b) { pair z={a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re}; return z; }
static lapack_complex_double zwire(pair a) {
    return lapack_make_complex_double(a.re,a.im);
}
static pair zread(lapack_complex_double a) {
    pair result;
    memcpy(&result,&a,sizeof(result));
    return result;
}
static pair zat(const lapack_complex_double* a,int layout,int ld,int i,int j) {
    return zread(a[index_at(layout,ld,i,j)]);
}
static void zfill(lapack_complex_double* out,int layout,int ld,int rows,int cols,const pair* row_major) {
    const pair pad={canary,canary};
    for(size_t k=0;k<padded_capacity;++k) out[k]=zwire(pad);
    for(int i=0;i<rows;++i) for(int j=0;j<cols;++j)
        out[index_at(layout,ld,i,j)]=zwire(row_major[i*cols+j]);
}
static void zpadding_unchanged(const lapack_complex_double* out,int layout,int ld,int rows,int cols) {
    int used[padded_capacity]={0};
    for(int i=0;i<rows;++i) for(int j=0;j<cols;++j) used[index_at(layout,ld,i,j)]=1;
    for(size_t k=0;k<padded_capacity;++k) if(!used[k]) {
        pair value=zread(out[k]);
        CHECK(value.re==canary && value.im==canary);
    }
}
static void znear(pair actual,pair expected) {
    near(actual.re,expected.re);
    near(actual.im,expected.im);
}
static void test_zsplit_rhs(int layout,int work) {
    const int n=2,ld=5;
    const pair a[4]={{4,0},{1,1},{1,-1},{3,0}};
    const pair solution[4]={{1,2},{-2,1},{3,-1},{4,3}};
    lapack_complex_double parent[padded_capacity],saved[4];
    lapack_complex_double* b=parent+2;
    pair rhs[4];
    zfill(parent,layout,ld,n,n,a);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        pair sum={0,0};
        for(int k=0;k<n;++k) sum=zadd(sum,zmul(a[i*n+k],solution[k*n+j]));
        rhs[i*n+j]=sum;
        b[index_at(layout,ld,i,j)]=zwire(sum);
    }
    zpotrf_sig decompose=work?LAPACKE_zpotrf_work:LAPACKE_zpotrf;
    zpotrs_sig solve=work?LAPACKE_zpotrs_work:LAPACKE_zpotrs;
    CHECK(decompose(layout,'L',n,parent,ld)==0);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        znear(zat(b,layout,ld,i,j),rhs[i*n+j]);
        saved[i*n+j]=parent[index_at(layout,ld,i,j)];
    }
    CHECK(solve(layout,'L',n,n,parent,ld,b,ld)==0);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        znear(zat(b,layout,ld,i,j),solution[i*n+j]);
        CHECK(memcmp(&parent[index_at(layout,ld,i,j)],&saved[i*n+j],sizeof(saved[0]))==0);
    }
    for(size_t k=0;k<padded_capacity;++k) if(k>=4 && (k<5 || k>=9)) {
        pair value=zread(parent[k]);
        CHECK(value.re==canary && value.im==canary);
    }
}

static void test_zgetrf_zgetrs(int layout,int work) {
    const pair a[9]={{0,0},{2,1},{1,-2},{2,1},{3,0},{4,1},{5,-1},{1,2},{2,0}};
    const pair rhs[2][6]={
        {{3,1},{0,-1},{9,2},{1,3},{8,-2},{2,1}},
        {{1,2},{-2,1},{4,-3},{3,2},{2,1},{7,4}}
    };
    const int n=3,nrhs=2,lda=padded_ld(layout,n,n),ldb=padded_ld(layout,n,nrhs);
    lapack_complex_double aw[padded_capacity],saved[padded_capacity],bw[padded_capacity];
    lapack_int pivots[3],saved_pivots[3];
    zgetrf_sig factor=work?LAPACKE_zgetrf_work:LAPACKE_zgetrf;
    zgetrs_sig solve=work?LAPACKE_zgetrs_work:LAPACKE_zgetrs;
    zfill(aw,layout,lda,n,n,a);
    CHECK(factor(layout,n,n,aw,lda,pivots)==0);
    CHECK(pivots[0]==3);
    for(int i=0;i<n;++i) CHECK(pivots[i]>=i+1 && pivots[i]<=n);
    memcpy(saved,aw,sizeof(saved));
    memcpy(saved_pivots,pivots,sizeof(saved_pivots));
    zpadding_unchanged(aw,layout,lda,n,n);
    for(int pass=0;pass<2;++pass) {
        zfill(bw,layout,ldb,n,nrhs,rhs[pass]);
        CHECK(solve(layout,pass?'C':'N',n,nrhs,aw,lda,pivots,bw,ldb)==0);
        for(int i=0;i<n;++i) for(int j=0;j<nrhs;++j) {
            pair sum={0,0};
            for(int k=0;k<n;++k) {
                pair coefficient=pass?zconj(a[k*n+i]):a[i*n+k];
                sum=zadd(sum,zmul(coefficient,zat(bw,layout,ldb,k,j)));
            }
            znear(sum,rhs[pass][i*nrhs+j]);
        }
        CHECK(memcmp(aw,saved,sizeof(saved))==0);
        CHECK(memcmp(pivots,saved_pivots,sizeof(pivots))==0);
        zpadding_unchanged(bw,layout,ldb,n,nrhs);
    }
    const pair singular[9]={{1,1},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{2,-1}};
    zfill(aw,layout,lda,n,n,singular);
    CHECK(factor(layout,n,n,aw,lda,pivots)==2);
    zpadding_unchanged(aw,layout,lda,n,n);
}

static void test_zpotrf(int layout,int work,char uplo) {
    const int n=3,ld=padded_ld(layout,n,n);
    const pair l[9]={{2,0},{0,0},{0,0},{1,1},{3,0},{0,0},{2,-1},{-1,2},{2,0}};
    const pair pad={canary,canary};
    pair original[9];
    lapack_complex_double aw[padded_capacity];
    int used[padded_capacity]={0};
    for(size_t k=0;k<padded_capacity;++k) aw[k]=zwire(pad);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        pair value={0,0};
        for(int k=0;k<n;++k) value=zadd(value,zmul(l[i*n+k],zconj(l[j*n+k])));
        original[i*n+j]=value;
        size_t k=index_at(layout,ld,i,j);
        used[k]=1;
        aw[k]=zwire(value);
    }
    zpotrf_sig chol=work?LAPACKE_zpotrf_work:LAPACKE_zpotrf;
    CHECK(chol(layout,uplo,n,aw,ld)==0);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        pair value={0,0};
        for(int k=0;k<=i && k<=j;++k) {
            if(uplo=='L') value=zadd(value,zmul(zat(aw,layout,ld,i,k),zconj(zat(aw,layout,ld,j,k))));
            else value=zadd(value,zmul(zconj(zat(aw,layout,ld,k,i)),zat(aw,layout,ld,k,j)));
        }
        near(value.re,original[i*n+j].re);
        near(value.im,original[i*n+j].im);
    }
    for(size_t k=0;k<padded_capacity;++k) if(!used[k]) {
        pair value=zread(aw[k]);
        CHECK(value.re==pad.re && value.im==pad.im);
    }
    const pair rhs[2][6]={
        {{2,1},{1,-2},{5,2},{-3,1},{8,-1},{2,3}},
        {{-1,2},{2,3},{3,-1},{4,2},{-5,-2},{6,1}}
    };
    const int nrhs=2,ldb=padded_ld(layout,n,nrhs);
    lapack_complex_double saved[padded_capacity],bw[padded_capacity];
    memcpy(saved,aw,sizeof(saved));
    zpotrs_sig solve=work?LAPACKE_zpotrs_work:LAPACKE_zpotrs;
    for(int pass=0;pass<2;++pass) {
        zfill(bw,layout,ldb,n,nrhs,rhs[pass]);
        CHECK(solve(layout,uplo,n,nrhs,aw,ld,bw,ldb)==0);
        for(int i=0;i<n;++i) for(int j=0;j<nrhs;++j) {
            pair sum={0,0};
            for(int k=0;k<n;++k)
                sum=zadd(sum,zmul(original[i*n+k],zat(bw,layout,ldb,k,j)));
            znear(sum,rhs[pass][i*nrhs+j]);
        }
        CHECK(memcmp(aw,saved,sizeof(saved))==0);
        zpadding_unchanged(bw,layout,ldb,n,nrhs);
    }
}

static void check_eigen(const double* a,int n,const double* eig,const double* z,int layout,int ld,int vectors) {
    double sum=0,trace=0;
    for(int i=0;i<n;++i) {
        if(i) CHECK(eig[i]>=eig[i-1]);
        sum+=eig[i]; trace+=a[i*n+i];
        if(!vectors) continue;
        for(int j=0;j<n;++j) {
            double residual=0,inner=0;
            for(int k=0;k<n;++k) {
                residual+=a[j*n+k]*at(z,layout,ld,k,i);
                inner+=at(z,layout,ld,k,i)*at(z,layout,ld,k,j);
            }
            near(residual,eig[i]*at(z,layout,ld,j,i));
            near(inner,i==j?1:0);
        }
    }
    near(sum,trace);
}
static void test_stev(int layout,int work,char jobz) {
    const double a[]={4,1,0, 1,3,0.5, 0,0.5,2};
    const int n=3,ld=padded_ld(layout,n,n);
    double d[]={4,3,2},e[]={1,0.5},z[padded_capacity],workspace[8];
    for(size_t k=0;k<padded_capacity;++k) z[k]=canary;
    lapack_int info=work?LAPACKE_dstev_work(layout,jobz,n,d,e,z,ld,workspace):
                         LAPACKE_dstev(layout,jobz,n,d,e,z,ld);
    CHECK(info==0);
    check_eigen(a,n,d,z,layout,ld,jobz=='V');
    if(jobz=='V') padding_unchanged(z,layout,ld,n,n);
}
static void test_zheev(int layout,int work,char jobz,char uplo) {
    const lapack_complex_double sample[] = { lapack_make_complex_double(7.75, -31.5) };
    int query_index = 0;
    CHECK(LAPACK_Z2INT(sample[query_index++]) == 7);
    CHECK(query_index == 1);
    CHECK(LAPACK_Z2INT(lapack_make_complex_double(6.75 + query_index++, -31.5)) == 7);
    CHECK(query_index == 2);
#if defined(ZYNUM_TEST_CUSTOM_COMPLEX) || (defined(__cplusplus) && defined(LAPACK_COMPLEX_C99))
    query_index = 0;
    CHECK(lapack_complex_double_real(sample[query_index++]) == 7.75);
    CHECK(query_index == 1);
    query_index = 0;
    CHECK(lapack_complex_double_imag(sample[query_index++]) == -31.5);
    CHECK(query_index == 1);
    CHECK(lapack_complex_double_real(lapack_make_complex_double(2.0, 3.0)) == 2.0);
    CHECK(lapack_complex_double_imag(lapack_make_complex_double(2.0, 3.0)) == 3.0);
#endif
    const int n=2,ld=padded_ld(layout,n,n);
    const pair h[4]={{2,0},{1,2},{1,-2},{4,0}};
    const pair pad={canary,-canary};
    lapack_complex_double a[padded_capacity];
    int used[padded_capacity]={0};
    for(size_t k=0;k<padded_capacity;++k) a[k]=zwire(pad);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        size_t k=index_at(layout,ld,i,j);
        used[k]=1;
        if(uplo=='U'?i<=j:i>=j) a[k]=zwire(h[i*n+j]);
    }
    double w[2]={canary,canary};
    if(work) {
        lapack_complex_double query;
        double rwork[3*2-2];
        CHECK(LAPACKE_zheev_work(layout,jobz,uplo,n,a,ld,w,&query,-1,rwork)==0);
        double len=zread(query).re;
        CHECK(isfinite(len) && len>=2*n-1 && len<INT32_MAX);
        lapack_int lwork=LAPACK_Z2INT(query);
        CHECK((double)lwork==len);
        lapack_complex_double* ws=(lapack_complex_double*)LAPACKE_malloc((size_t)lwork*sizeof(*ws));
        CHECK(ws);
        CHECK(LAPACKE_zheev_work(layout,jobz,uplo,n,a,ld,w,ws,lwork,rwork)==0);
        LAPACKE_free(ws);
    } else {
        CHECK(LAPACKE_zheev(layout,jobz,uplo,n,a,ld,w)==0);
    }
    near(w[0],3-sqrt(6.0));
    near(w[1],3+sqrt(6.0));
    if(jobz=='V') for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        pair hz={0,0},inner={0,0};
        for(int k=0;k<n;++k) {
            pair v=zat(a,layout,ld,k,j);
            hz=zadd(hz,zmul(h[i*n+k],v));
            inner=zadd(inner,zmul(zconj(zat(a,layout,ld,k,i)),v));
        }
        pair v=zat(a,layout,ld,i,j);
        near(hz.re,w[j]*v.re);
        near(hz.im,w[j]*v.im);
        near(inner.re,i==j?1:0);
        near(inner.im,0);
    }
    for(size_t k=0;k<padded_capacity;++k) if(!used[k]) {
        pair v=zread(a[k]);
        CHECK(v.re==pad.re && v.im==pad.im);
    }
}

static void test_syevd(int layout,int work,char jobz,char uplo,int repeated) {
    const double distinct[]={4,1,0.25, 1,3,0.5, 0.25,0.5,2};
    const double degenerate[]={3,1,1, 1,3,1, 1,1,3};
    const double* a=repeated?degenerate:distinct;
    const int n=3,ld=padded_ld(layout,n,n);
    double aw[padded_capacity],eig[3]={0,0,0};
    fill(aw,layout,ld,n,n,a);
    if(work) {
        double query=0;
        lapack_int iq=0,len=0;
        CHECK(LAPACKE_dsyevd_work(layout,jobz,uplo,n,aw,ld,eig,&query,-1,&iq,-1)==0);
        CHECK(iq>=1 && iq<1000000);
        double* ws=work_buffer(query,&len);
        lapack_int* iws=(lapack_int*)malloc((size_t)iq*sizeof(lapack_int));
        CHECK(iws);
        CHECK(LAPACKE_dsyevd_work(layout,jobz,uplo,n,aw,ld,eig,ws,len,iws,iq)==0);
        free(iws); free(ws);
    } else CHECK(LAPACKE_dsyevd(layout,jobz,uplo,n,aw,ld,eig)==0);
    check_eigen(a,n,eig,aw,layout,ld,jobz=='V');
    if (repeated) {
        near(eig[0],2); near(eig[1],2); near(eig[2],5);
        /* For 2I + 11^T the first two columns span the plane normal to
           (1,1,1). Its projector is invariant under rotations and sign flips. */
        if (jobz=='V') for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
            double projection=0;
            for (int k=0;k<2;++k)
                projection+=at(aw,layout,ld,i,k)*at(aw,layout,ld,j,k);
            near(projection,(i==j?1.0:0.0)-1.0/3.0);
        }
    }
    padding_unchanged(aw,layout,ld,n,n);
}

static void check_gelsd_fit(int layout, int work, int m, int n,
                            const double *a, const double *b,
                            const double *solution, const double *singular,
                            int expected_rank, double residual_squared) {
    const int nrhs=1,lda=padded_ld(layout,m,n),ldb=padded_ld(layout,m,nrhs);
    double aw[padded_capacity],bw[padded_capacity],s[3];
    CHECK(n<=3 && n<m);
    lapack_int rank=-123;
    fill(aw,layout,lda,m,n,a);
    fill(bw,layout,ldb,m,nrhs,b);
    if(work) {
        double query=0;
        lapack_int iwork[1024]={0},len=0;
        CHECK(LAPACKE_dgelsd_work(layout,m,n,nrhs,aw,lda,bw,ldb,s,1e-10,&rank,&query,-1,iwork)==0);
        double* ws=work_buffer(query,&len);
        CHECK(LAPACKE_dgelsd_work(layout,m,n,nrhs,aw,lda,bw,ldb,s,1e-10,&rank,ws,len,iwork)==0);
        free(ws);
    } else CHECK(LAPACKE_dgelsd(layout,m,n,nrhs,aw,lda,bw,ldb,s,1e-10,&rank)==0);
    CHECK(rank==expected_rank);
    for(int i=0;i<n;++i) {
        near(s[i],singular[i]);
        near(at(bw,layout,ldb,i,0),solution[i]);
    }
    double error=0;
    for(int i=0;i<m;++i) {
        double sum=0;
        for(int j=0;j<n;++j) sum+=a[i*n+j]*at(bw,layout,ldb,j,0);
        error+=(sum-b[i])*(sum-b[i]);
    }
    near(error,residual_squared);
    if(rank==n) {
        /* Only the norm of the transformed residual is portable. */
        double tail=0;
        for(int i=n;i<m;++i) {
            const double value=at(bw,layout,ldb,i,0);
            tail+=value*value;
        }
        near(tail,residual_squared);
    }
    padding_unchanged(aw,layout,lda,m,n);
    padding_unchanged(bw,layout,ldb,m,nrhs);
}

static void test_gelsd(int layout,int work) {
    const double a[]={1,0,1, 0,1,1, 1,0,1, 0,1,1, 0,0,0};
    const double b[]={4,5,4,5,1};
    const double x[]={1,2,3}, s[]={sqrt(6.0),sqrt(2.0),0};
    check_gelsd_fit(layout,work,5,3,a,b,x,s,2,1);
}

static void test_dense_tall_gelsd(int layout,int work) {
    /* The Gram matrix has diagonal 200 and off-diagonal 136.
       The centered quadratic residual is orthogonal to both columns. */
    double a[16],b[8];
    for(int i=0;i<8;++i) {
        const double t=2*i-7;
        a[2*i]=t+2; a[2*i+1]=t-2;
        b[i]=t+6+(t*t-21)/4;
    }
    const double x[]={2,-1}, s[]={sqrt(336.0),8};
    check_gelsd_fit(layout,work,8,2,a,b,x,s,2,168);
}

static void test_gesvd(int layout,int work,int m,int n) {
    const double a[]={2,1,0, -1,4,2, 1,2,3, 0,3,2};
    const int k=m<n?m:n,lda=padded_ld(layout,m,n),ldu=padded_ld(layout,m,k),ldvt=padded_ld(layout,k,n);
    double aw[padded_capacity],u[padded_capacity],vt[padded_capacity],s[3],superb[3];
    fill(aw,layout,lda,m,n,a);
    for(size_t i=0;i<padded_capacity;++i) u[i]=vt[i]=canary;
    if(work) {
        double query=0;
        lapack_int length=0;
        CHECK(LAPACKE_dgesvd_work(layout,'S','S',m,n,aw,lda,s,u,ldu,vt,ldvt,&query,-1)==0);
        double* ws=work_buffer(query,&length);
        CHECK(LAPACKE_dgesvd_work(layout,'S','S',m,n,aw,lda,s,u,ldu,vt,ldvt,ws,length)==0);
        free(ws);
    } else CHECK(LAPACKE_dgesvd(layout,'S','S',m,n,aw,lda,s,u,ldu,vt,ldvt,superb)==0);
    for(int i=0;i<k;++i) {
        CHECK(s[i]>=0);
        if(i) CHECK(s[i]<=s[i-1]);
        for(int j=0;j<k;++j) {
            double iu=0,iv=0;
            for(int l=0;l<m;++l) iu+=at(u,layout,ldu,l,i)*at(u,layout,ldu,l,j);
            for(int l=0;l<n;++l) iv+=at(vt,layout,ldvt,i,l)*at(vt,layout,ldvt,j,l);
            near(iu,i==j?1:0); near(iv,i==j?1:0);
        }
    }
    for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
        double value=0;
        for(int l=0;l<k;++l) value+=at(u,layout,ldu,i,l)*s[l]*at(vt,layout,ldvt,l,j);
        near(value,a[i*n+j]);
    }
    padding_unchanged(aw,layout,lda,m,n);
    padding_unchanged(u,layout,ldu,m,k);
    padding_unchanged(vt,layout,ldvt,k,n);
}

static void test_invalid(void) {
    double a[4]={1,2,3,4},saved[4],b[]={1,2},s[4],z[4],work[8];
    lapack_int pivots[2],rank=0,iq[1]={0};
    memcpy(saved,a,sizeof(a));
    lapack_complex_double c[4];
    for(int i=0;i<4;++i) { pair value={a[i],0}; c[i]=zwire(value); }
    CHECK(LAPACKE_dgesv(0,2,1,a,2,pivots,b,2)==-1);
    CHECK(LAPACKE_dgesv_work(0,2,1,a,2,pivots,b,2)==-1);
    CHECK(LAPACKE_dgetrf(0,2,2,a,2,pivots)==-1);
    CHECK(LAPACKE_dgetrf_work(0,2,2,a,2,pivots)==-1);
    CHECK(LAPACKE_zgetrf(0,2,2,c,2,pivots)==-1);
    CHECK(LAPACKE_zgetrf_work(0,2,2,c,2,pivots)==-1);
    CHECK(LAPACKE_dgetrs(0,'N',2,1,a,2,pivots,b,2)==-1);
    CHECK(LAPACKE_dgetrs_work(0,'N',2,1,a,2,pivots,b,2)==-1);
    CHECK(LAPACKE_zgetrs(0,'C',2,1,c,2,pivots,c,2)==-1);
    CHECK(LAPACKE_zgetrs_work(0,'C',2,1,c,2,pivots,c,2)==-1);
    CHECK(LAPACKE_dpotrs(0,'L',2,1,a,2,b,2)==-1);
    CHECK(LAPACKE_dpotrs_work(0,'L',2,1,a,2,b,2)==-1);
    CHECK(LAPACKE_zpotrs(0,'L',2,1,c,2,c,2)==-1);
    CHECK(LAPACKE_zpotrs_work(0,'L',2,1,c,2,c,2)==-1);
    CHECK(LAPACKE_dpotrf(0,'L',2,a,2)==-1);
    CHECK(LAPACKE_dpotrf_work(0,'L',2,a,2)==-1);
    CHECK(LAPACKE_zpotrf(0,'L',2,c,2)==-1);
    CHECK(LAPACKE_zheev(0,'V','U',2,c,2,a)==-1);
    CHECK(LAPACKE_zheev_work(0,'V','U',2,c,2,a,c,4,b)==-1);
    CHECK(LAPACKE_zpotrf_work(0,'L',2,c,2)==-1);
    CHECK(LAPACKE_dstev(0,'V',2,a,b,z,2)==-1);
    CHECK(LAPACKE_dstev_work(0,'V',2,a,b,z,2,work)==-1);
    CHECK(LAPACKE_dgelsd(0,2,2,1,a,2,b,2,s,-1,&rank)==-1);
    CHECK(LAPACKE_dgelsd_work(0,2,2,1,a,2,b,2,s,-1,&rank,work,8,pivots)==-1);
    CHECK(LAPACKE_dgesvd(0,'N','N',2,2,a,2,s,z,2,z,2,work)==-1);
    CHECK(LAPACKE_dgesvd_work(0,'N','N',2,2,a,2,s,z,2,z,2,work,8)==-1);
    CHECK(LAPACKE_dsyevd(0,'V','L',2,a,2,s)==-1);
    CHECK(LAPACKE_dsyevd_work(0,'V','L',2,a,2,s,work,8,iq,1)==-1);
    CHECK(memcmp(a,saved,sizeof(a))==0);
    a[0]=NAN;
    CHECK(LAPACKE_dpotrf(LAPACK_COL_MAJOR,'L',2,a,2)==-4);
    CHECK(isnan(a[0]) && a[1]==saved[1] && a[2]==saved[2] && a[3]==saved[3]);
}
/* Regression for LP64 queries that used to build an m-by-m singular basis.
 * The matrix has seven orthogonal columns and a known residual of length 3. */
static void test_tall_gelsd(int layout, int use_work, int check_query_outputs) {
    const int rows = 32768, cols = 7;
    const int lda = layout == LAPACK_ROW_MAJOR ? cols : rows;
    const int ldb = layout == LAPACK_ROW_MAJOR ? 1 : rows;
    double *a = (double *)calloc((size_t)rows * cols, sizeof(double));
    double *b = (double *)calloc(rows, sizeof(double));
    CHECK(a && b);
    double s[7], query = -1;
    lapack_int rank = -1, iw = -1;
    for (int j = 0; j < cols; ++j) {
        a[index_at(layout, lda, j, j)] = cols - j;
        b[j] = (cols - j) * (j + 1);
        s[j] = canary;
    }
    b[rows - 1] = -3;
    CHECK(LAPACKE_dgelsd_work(layout, rows, cols, 1, a, lda, b, ldb, s, -1,
                              &rank, &query, -1, &iw) == 0);
    /* A workspace query supplies lengths, not a numerical rank. Some
     * providers initialize output scalars before returning from the query.
     * Zynum additionally promises to preserve the numerical outputs. */
    if (check_query_outputs) {
        CHECK(rank == -1);
        for (int j = 0; j < cols; ++j) CHECK(s[j] == canary);
    }
    for (int i = 0; i < rows; ++i) {
        CHECK(b[i] == (i < cols ? (cols - i) * (i + 1) : (i == rows - 1 ? -3 : 0)));
        for (int j = 0; j < cols; ++j)
            CHECK(a[index_at(layout, lda, i, j)] == (i == j ? cols - j : 0));
    }
    rank = -1;
    CHECK(query >= 1 && query <= 32.0 * rows * cols && iw > 0);
    if (use_work) {
        const lapack_int lwork = (lapack_int)query;
        double *work = (double *)malloc((size_t)lwork * sizeof(double));
        lapack_int *iwork = (lapack_int *)malloc((size_t)iw * sizeof(lapack_int));
        CHECK(work && iwork);
        CHECK(LAPACKE_dgelsd_work(layout, rows, cols, 1, a, lda, b, ldb, s, -1,
                                 &rank, work, lwork, iwork) == 0);
        free(work);
        free(iwork);
    } else {
        CHECK(LAPACKE_dgelsd(layout, rows, cols, 1, a, lda, b, ldb, s, -1, &rank) == 0);
    }
    CHECK(rank == cols);
    for (int j = 0; j < cols; ++j) {
        near(s[j], cols - j);
        near(b[j], j + 1);
    }
    double sum = 0;
    for (int i = cols; i < rows; ++i) sum += b[i] * b[i];
    near(sum, 9);
    free(b);
    free(a);
}

static void test_workspace_overflow(void) {
    /* Queries take no data and must not overwrite partial recommendations. */
    double work = canary;
    lapack_int iwork = -41;
    CHECK(LAPACKE_dgelsd_work(LAPACK_COL_MAJOR, INT32_MAX, 7, 1, NULL, INT32_MAX,
                              NULL, INT32_MAX, NULL, -1, NULL, &work, -1, &iwork)
          == LAPACK_WORK_MEMORY_ERROR);
    CHECK(work == canary && iwork == -41);
}

int main(int argc, char **argv) {
    if (argc == 2 && (!strcmp(argv[1], "--tall") || !strcmp(argv[1], "--tall-outputs"))) {
        for (int layout = LAPACK_ROW_MAJOR; layout <= LAPACK_COL_MAJOR; ++layout)
            for (int work = 0; work <= 1; ++work) {
                test_tall_gelsd(layout, work, !strcmp(argv[1], "--tall-outputs"));
                test_dense_tall_gelsd(layout, work);
            }
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--overflow") == 0) {
        test_workspace_overflow();
        return 0;
    }
    CHECK(argc == 1);
    for(int layout=LAPACK_ROW_MAJOR;layout<=LAPACK_COL_MAJOR;++layout) for(int work=0;work<=1;++work) {
        test_gesv(layout,work);
        test_split_rhs(layout,work);
        test_zsplit_rhs(layout,work);
        test_getrf_getrs(layout,work);
        test_zgetrf_zgetrs(layout,work);
        test_gelsd(layout,work);
        test_gesvd(layout,work,4,3);
        test_gesvd(layout,work,2,4);
        for(int upper=0;upper<2;++upper) {
            char uplo=upper?'U':'L';
            test_potrf(layout,work,uplo);
            test_zpotrf(layout,work,uplo);
            test_zheev(layout,work,'V',uplo);
            test_zheev(layout,work,'N',uplo);
            for (int repeated=0;repeated<=1;++repeated) {
                test_syevd(layout,work,'V',uplo,repeated);
                test_syevd(layout,work,'N',uplo,repeated);
            }
        }
        test_stev(layout,work,'V');
        test_stev(layout,work,'N');
    }
    test_invalid();
    puts("LAPACKE LP64 fourteen drivers and work entries passed");
    return 0;
}
