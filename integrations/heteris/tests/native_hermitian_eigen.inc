/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include <complex.h>
#include <float.h>

static void hermitian_eigen_death_cases(void) {
 death_operation=DEATH_HERMITIAN_EIGEN;
 expect_tn_death(DEATH_RELEASE,0,1,1);
 death_operation=DEATH_TN;
 printf("native Hermitian eigen scratch release fail-stop passed\n");
}

static double complex complex_entry(const double *a,size_t i,size_t j,size_t ld) {
 return a[2*(i+j*ld)]+I*a[2*(i+j*ld)+1];
}

static void check_hermitian_pair(const double *h,const double *s,const double *c,const double *lambda) {
 for(size_t j=0;j<2;++j){
  double complex sc[2]={0,0};
  for(size_t i=0;i<2;++i){
   double complex hc=0;
   for(size_t k=0;k<2;++k){
    hc+=complex_entry(h,i,k,3)*complex_entry(c,k,j,3);
    sc[i]+=complex_entry(s,i,k,3)*complex_entry(c,k,j,3);
   }
   assert(cabs(hc-lambda[j]*sc[i])<1e-12);
  }
  for(size_t i=0;i<2;++i){
   double complex product=0;
   for(size_t k=0;k<2;++k)product+=conj(complex_entry(c,k,i,3))*sc[k];
   assert(cabs(product-(double)(i==j))<1e-12);
  }
 }
}

static void hermitian_eigen_cases(void *context) {
 zynum_native_generalized_hermitian_eigen_report_v1 report;
 /* S=L L^H, H=L [[2,i],[-i,2]] L^H for L=[[2,0],[1+i,1]].
    This yields eigenvalues 1 and 3 in a nontrivial complex metric. */
 const double h[12]={8,0,4,2,NAN,NAN,4,-2,4,-0.0,NAN,NAN};
 const double s[12]={4,-0.0,2,2,NAN,NAN,2,-2,3,0,NAN,NAN};
 const double indefinite[8]={1,0,0,1,0,-1,-1,0};
 double values[3]={81,82,83};
 _Alignas(16) double coefficients[64],saved[64];
 for(size_t i=0;i<64;++i)coefficients[i]=93;
 const unsigned before=atomic_load(&bulk_calls);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,6,3,s,6,3,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_OK);
 assert(report.abi_version==1&&report.struct_size==sizeof report);
 assert(report.native.abi_version==1&&report.native.struct_size==sizeof report.native);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_CONVERGED&&report.failing_pivot==0&&report.sweeps>0);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(report.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(fabs(values[0]-1)<1e-12&&fabs(values[1]-3)<1e-12&&values[2]==83);
 check_hermitian_pair(h,s,coefficients,values);
 for(size_t i=4;i<6;++i)assert(coefficients[i]==93);
 for(size_t i=10;i<64;++i)assert(coefficients[i]==93);

 /* Coincident readonly inputs give a degenerate spectrum. */
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,s,6,3,s,6,3,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_OK);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_CONVERGED&&report.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(fabs(values[0]-1)<1e-12&&fabs(values[1]-1)<1e-12&&values[2]==83);
 check_hermitian_pair(s,s,coefficients,values);

 double saved_values[3];
 memcpy(saved_values,values,sizeof values);
 memcpy(saved,coefficients,sizeof coefficients);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,6,3,indefinite,4,2,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_OK);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NOT_POSITIVE_DEFINITE&&report.failing_pivot==2);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);

 const double tiny[2]={DBL_TRUE_MIN,0},huge[2]={DBL_MAX,0};
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,1,huge,1,1,tiny,1,1,values,3,coefficients,32,1,&report)==ZYNUM_NATIVE_OK);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NONFINITE_ARITHMETIC&&report.failing_pivot==0);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,1,tiny,1,1,huge,1,1,values,3,coefficients,32,1,&report)==ZYNUM_NATIVE_OK);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_ACCURACY_NOT_MET&&report.failing_pivot==0);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);

 double bad[12];
 memcpy(bad,h,sizeof h);
 bad[7]=2; /* transpose instead of adjoint */
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,bad,6,3,s,6,3,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 bad[7]=h[7];bad[1]=1;
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,bad,6,3,s,6,3,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 bad[1]=NAN;
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,bad,6,3,s,6,3,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NONE&&report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,4,3,s,6,3,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,6,3,s,6,3,values,3,coefficients,32,1,&report)==ZYNUM_NATIVE_VIEW_INVALID);

 /* Complete-range alias and checked byte extent failures preserve report. */
 memset(&report,0x5a,sizeof report);
 unsigned char report_snapshot[sizeof report];
 memcpy(report_snapshot,&report,sizeof report);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,6,3,s,6,3,coefficients+8,3,coefficients,32,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,UINT64_MAX,3,s,6,3,values,3,coefficients,32,3,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,6,3,s,6,3,values,3,(double*)(void*)&report,6,3,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(report_snapshot,&report,sizeof report)==0);

 /* Reject a provider lease overlapping unused declared coefficient backing. */
 _Alignas(16) double oversized[128];
 for(size_t i=0;i<128;++i)oversized[i]=94;
 const unsigned prior_allocations=aliased_scratch.allocations,prior_releases=aliased_scratch.releases;
 aliased_scratch.address=oversized+12;
 aliased_scratch.capacity=sizeof oversized-12*sizeof(double);
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,2,h,6,3,s,6,3,values,3,oversized,64,3,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
 aliased_scratch.address=NULL;
 assert(aliased_scratch.allocations==prior_allocations+1&&aliased_scratch.releases==prior_releases+1);
 assert(report.native.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NONE&&report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 for(size_t i=0;i<128;++i)assert(oversized[i]==94);

 assert(memcmp(saved,coefficients,sizeof saved)==0&&memcmp(values,saved_values,sizeof values)==0);
 assert(atomic_load(&bulk_calls)==before);
 printf("native Hermitian eigen spectrum, original residual, metric, numerical rejection and scratch alias passed\n");
}

static void hermitian_eigen_closed_case(void *context) {
 const double h[2]={4,0},s[2]={2,0};
 double value=91,coefficients[2]={92,93};
 zynum_native_generalized_hermitian_eigen_report_v1 report;
 assert(zynum_native_generalized_hermitian_eigen_c128_v1(context,1,h,1,1,s,1,1,&value,1,coefficients,1,1,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NONE&&report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(value==91&&coefficients[0]==92&&coefficients[1]==93);
}
