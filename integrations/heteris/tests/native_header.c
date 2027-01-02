/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include <stddef.h>
#ifdef ZYNUM_NATIVE_SPECTRAL_FIRST
#include <zynum_native_spectral.h>
#include <zynum_native.h>
#else
#include <zynum_native.h>
#include <zynum_native_spectral.h>
#endif
#include <zynum_native_spectral.h>
#include <zynum_native.h>
_Static_assert(sizeof(zynum_native_status)==4, "fixed i32 status");
_Static_assert(sizeof(zynum_native_report_v1)==72, "report v1 layout");
_Static_assert(offsetof(zynum_native_report_v1, callbacks_started)==40, "report count offset");
_Static_assert(sizeof(zynum_native_policy_v1)==32, "policy v1 layout");
_Static_assert(sizeof(zynum_native_context_requirements_v1)==40, "requirements v1 layout");
_Static_assert(sizeof(zynum_native_generalized_symmetric_eigen_report_v1)==120, "generalized eigen report v1 layout");
_Static_assert(offsetof(zynum_native_generalized_symmetric_eigen_report_v1,failing_pivot)==16, "generalized eigen pivot offset");
_Static_assert(offsetof(zynum_native_generalized_symmetric_eigen_report_v1,native)==32, "generalized eigen native diagnostics offset");
_Static_assert(ZYNUM_NATIVE_PARALLEL_EIGEN_QL_F64_V2==1, "parallel QL capability");
_Static_assert(sizeof(zynum_native_generalized_symmetric_eigen_ql_report_v1)==120, "QL report v1 layout");
_Static_assert(offsetof(zynum_native_generalized_symmetric_eigen_ql_report_v1,iterations)==24, "QL iteration offset");
_Static_assert(offsetof(zynum_native_generalized_symmetric_eigen_ql_report_v1,native)==32, "QL native diagnostics offset");
_Static_assert(sizeof(zynum_native_generalized_hermitian_eigen_report_v1)==120, "Hermitian eigen report v1 layout");
_Static_assert(offsetof(zynum_native_generalized_hermitian_eigen_report_v1,failing_pivot)==16, "Hermitian eigen pivot offset");
_Static_assert(offsetof(zynum_native_generalized_hermitian_eigen_report_v1,sweeps)==24, "Hermitian eigen sweep offset");
_Static_assert(offsetof(zynum_native_generalized_hermitian_eigen_report_v1,native)==32, "Hermitian eigen native diagnostics offset");
void zynum_native_header_type_check(void) {
 zynum_native_status (*query)(zynum_native_context_requirements_v1*)=zynum_native_context_query_v1;
 zynum_native_status (*init)(void*,uint64_t,const heteris_runtime_provider_v1*,const zynum_native_policy_v1*,zynum_native_report_v1*)=zynum_native_context_init_v1;
 zynum_native_status (*gemm)(void*,uint64_t,uint64_t,uint64_t,double,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double*,uint64_t,uint64_t,zynum_native_report_v1*)=zynum_native_gemm_f64_nn_v1;
 zynum_native_status (*gemm_tn)(void*,uint64_t,uint64_t,uint64_t,double,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double*,uint64_t,uint64_t,zynum_native_report_v1*)=zynum_native_gemm_f64_tn_v1;
 zynum_native_status (*gemm_cn)(void*,uint64_t,uint64_t,uint64_t,double,double,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double,double*,uint64_t,uint64_t,zynum_native_report_v1*)=zynum_native_gemm_c128_row_major_cn_v1;
 zynum_native_status (*gemm_row_tn)(void*,uint64_t,uint64_t,uint64_t,double,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double*,uint64_t,uint64_t,zynum_native_report_v1*)=zynum_native_gemm_f64_row_major_tn_v1;
 zynum_native_status (*generalized_eigen)(void*,uint64_t,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double*,uint64_t,double*,uint64_t,uint64_t,zynum_native_generalized_symmetric_eigen_report_v1*)=zynum_native_generalized_symmetric_eigen_f64_v1;
 zynum_native_status (*generalized_eigen_ql)(void*,uint64_t,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double*,uint64_t,double*,uint64_t,uint64_t,zynum_native_generalized_symmetric_eigen_ql_report_v1*)=zynum_native_generalized_symmetric_eigen_ql_f64_v1;
 zynum_native_status (*parallel_generalized_eigen_ql)(void*,uint64_t,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double*,uint64_t,double*,uint64_t,uint64_t,zynum_native_generalized_symmetric_eigen_ql_report_v1*)=zynum_native_generalized_symmetric_eigen_ql_f64_v2;
 zynum_native_status (*gemm_c128_tn)(void*,uint64_t,uint64_t,uint64_t,double,double,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double,double*,uint64_t,uint64_t,zynum_native_report_v1*)=zynum_native_gemm_c128_tn_v1;
 zynum_native_status (*hermitian_eigen)(void*,uint64_t,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double*,uint64_t,double*,uint64_t,uint64_t,zynum_native_generalized_hermitian_eigen_report_v1*)=zynum_native_generalized_hermitian_eigen_c128_v1;
 (void)query;(void)init;(void)gemm;(void)gemm_tn;(void)gemm_cn;(void)gemm_row_tn;(void)generalized_eigen;(void)generalized_eigen_ql;
 (void)parallel_generalized_eigen_ql;
 (void)gemm_c128_tn;(void)hermitian_eigen;
}

_Static_assert(sizeof(zynum_native_spectral_status)==4,"spectral fixed i32 status");
_Static_assert(sizeof(zynum_native_spectral_report_v1)==80,"spectral report x86-64 layout");
_Static_assert(offsetof(zynum_native_spectral_report_v1,order)==40,"spectral order offset");
_Static_assert(offsetof(zynum_native_spectral_report_v1,callback_status)==36,"spectral callback offset");
_Static_assert(offsetof(zynum_native_spectral_report_v1,reserved)==64,"spectral reserved offset");
_Static_assert(ZYNUM_NATIVE_SPECTRAL_NUMERICAL_FAILURE==10,"spectral status extent");
_Static_assert(ZYNUM_NATIVE_SPECTRAL_COMPLETE==7,"spectral phase extent");
void zynum_native_spectral_header_type_check(void) {
 zynum_native_spectral_status (*guard_query)(uint64_t*,uint64_t*)=zynum_native_spectral_guard_query_v1;
 zynum_native_spectral_status (*guard_init)(void*,uint64_t)=zynum_native_spectral_guard_init_v1;
 zynum_native_spectral_status (*work_query)(uint32_t,uint64_t,uint64_t,uint64_t,uint64_t*)=zynum_native_spectral_workspace_elements_v1;
 zynum_native_spectral_status (*series)(void*,zynum_native_spectral_apply_f64_v1,void*,uint64_t,uint64_t,uint64_t,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double,double*,uint64_t,uint64_t,double*,uint64_t,void*,uint64_t,zynum_native_spectral_report_v1*)=zynum_native_chebyshev_series_f64_v1;
 zynum_native_spectral_status (*moments)(void*,zynum_native_spectral_apply_f64_v1,void*,uint64_t,uint64_t,uint64_t,const double*,uint64_t,uint64_t,uint64_t,double,double,double*,uint64_t,uint64_t,double*,uint64_t,void*,uint64_t,zynum_native_spectral_report_v1*)=zynum_native_chebyshev_moments_f64_v1;
 (void)guard_query;(void)guard_init;(void)work_query;(void)series;(void)moments;
}

#if ZYNUM_NATIVE_BORROWED_CSR_RUN8_U32_F64_V1 != 1
#error "The run8 CSR capability is missing"
#endif
typedef zynum_native_status (*run8_preparer)(void*,uint64_t,const uint64_t*,
 const uint64_t*,uint64_t,const uint32_t*,uint64_t,const double*,uint64_t,
 zynum_native_prepared_rows_f64_v1**,zynum_native_report_v1*);
_Static_assert(_Generic(&zynum_native_prepare_borrowed_csr_run8_u32_f64_v1,
                       run8_preparer:1,default:0),"run8 CSR exact C type");

#if ZYNUM_NATIVE_BORROWED_CSR_ROW16_F64_V1 != 1
#error "The row16 CSR capability is missing"
#endif
typedef zynum_native_status (*row16_preparer)(void*,uint64_t,const uint64_t*,
 uint64_t,const uint16_t*,const double*,uint64_t,
 zynum_native_prepared_rows_f64_v1**,zynum_native_report_v1*);
_Static_assert(_Generic(&zynum_native_prepare_borrowed_csr_row16_f64_v1,
                       row16_preparer:1,default:0),"row16 CSR exact C type");

#if ZYNUM_NATIVE_BORROWED_TILED_SCATTER_F64_V1 != 1
#error "The tiled scatter capability is missing"
#endif
typedef zynum_native_status (*tiled_preparer)(void*,uint64_t,uint64_t,uint64_t,
 const uint64_t*,uint64_t,const uint32_t*,uint64_t,const uint16_t*,uint64_t,
 const uint64_t*,uint64_t,const double*,uint64_t,zynum_native_prepared_rows_f64_v1**,zynum_native_report_v1*);
_Static_assert(_Generic(&zynum_native_prepare_borrowed_tiled_scatter_f64_v1,
                       tiled_preparer:1,default:0),"tiled scatter exact C type");

typedef int32_t (*spectral_expected_callback)(void*,void*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double*,uint64_t,uint64_t);
_Static_assert(_Generic((zynum_native_spectral_apply_f64_v1)0,spectral_expected_callback:1,default:0),"spectral callback exact C type");
