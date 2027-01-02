/* SPDX-License-Identifier: LGPL-3.0-or-later */
#define ZYNUM_NATIVE_IDENTITY_TESTING 1
#include <zynum_native.h>
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#if ZYNUM_NATIVE_BORROWED_ROWS_F64_V1 != 1
#error "The native C consumer requires prepared borrowed rows"
#endif
#if ZYNUM_NATIVE_BORROWED_GATHER_F64_V1 != 1
#error "The native C consumer requires prepared borrowed gathers"
#endif
#if ZYNUM_NATIVE_PARALLEL_EIGEN_QL_F64_V2 != 1
#error "The native C consumer requires parallel QL v2"
#endif
#ifdef ZYNUM_NATIVE_DSO_CLIENT_TESTS
#include <dlfcn.h>
#endif
#if ZYNUM_NATIVE_GEMM_F64_ORDERED_WORK_V1 != 1
#error "The native C consumer requires the borrowed ordered Gram workspace entry"
#endif
static heteris_runtime_provider_api_v1 real_api;
static pthread_t caller;
static _Atomic unsigned bulk_calls, callback_calls, caller_callbacks;
static struct {
 void *address;
 uint64_t capacity;
 heteris_rp_token lease;
 unsigned allocations, releases;
} aliased_scratch;
static struct {
 unsigned enabled, allocations, releases;
 uint64_t charge;
} tn_trace;
static heteris_status alias_scratch_allocate(heteris_rp_token p,uint64_t bytes,uint64_t alignment,heteris_rp_scratch_v1 *out) {
 const heteris_status status=real_api.scratch_allocate(p,bytes,alignment,out);
 if(tn_trace.enabled){
  ++tn_trace.allocations;
  if(status==HETERIS_OK)tn_trace.charge=out->accounted_bytes;
 }
 if(status==HETERIS_OK&&aliased_scratch.address){
  assert(bytes<=aliased_scratch.capacity);
  assert((uintptr_t)aliased_scratch.address%alignment==0);
  aliased_scratch.lease=out->lease;
  aliased_scratch.allocations++;
  out->data=aliased_scratch.address;
 }
 return status;
}
static heteris_status alias_scratch_release(heteris_rp_token lease) {
 const heteris_status status=real_api.scratch_release(lease);
 if(status==HETERIS_OK&&tn_trace.enabled)++tn_trace.releases;
 if(status==HETERIS_OK&&aliased_scratch.address&&lease.serial==aliased_scratch.lease.serial)
  aliased_scratch.releases++;
 return status;
}
enum death_fault { DEATH_NONE, DEATH_MALFORMED, DEATH_NONQUIESCENT, DEATH_RELEASE, DEATH_FALSE_REJECTION };
static enum death_fault death_fault;
enum death_operation { DEATH_TN, DEATH_LAPLACIAN, DEATH_PERIODIC_SOLVE, DEATH_C128, DEATH_ROW_TN, DEATH_GENERALIZED_EIGEN, DEATH_C128_TN, DEATH_HERMITIAN_EIGEN, DEATH_ORDERED_ROW_TN, DEATH_SMALL_TN, DEATH_PANEL, DEATH_GEP_QL };
static enum death_operation death_operation;
static const char *const death_labels[] = { "TN", "LAPLACIAN", "PERIODIC_SOLVE", "C128_CN", "F64_ROW_TN", "GENERALIZED_EIGEN", "C128_TN", "HERMITIAN_EIGEN", "F64_ORDERED_ROW_TN", "F64_SMALL_TN", "PREPARED_PANEL", "GEP_QL" };
static unsigned death_phase, death_allocations, death_release_site;
static heteris_rp_token death_leases[6];
static heteris_status death_allocate(heteris_rp_token p,uint64_t bytes,uint64_t alignment,heteris_rp_scratch_v1 *out) {
 heteris_status status=real_api.scratch_allocate(p,bytes,alignment,out);
 if(status==HETERIS_OK){assert(death_allocations<6);death_leases[death_allocations++]=out->lease;}return status;
}
static heteris_status death_release(heteris_rp_token lease) {
 /* A contradicted rejection provides no valid quiescence proof. */
 if(death_fault==DEATH_FALSE_REJECTION)_exit(98);
 if(death_fault==DEATH_RELEASE&&death_allocations>=death_release_site&&lease.serial==death_leases[death_release_site-1].serial){
  if(death_operation==DEATH_GENERALIZED_EIGEN||death_operation==DEATH_GEP_QL||death_operation==DEATH_HERMITIAN_EIGEN||
     death_operation==DEATH_TN||death_operation==DEATH_ROW_TN||death_operation==DEATH_ORDERED_ROW_TN||
     death_operation==DEATH_SMALL_TN||death_operation==DEATH_LAPLACIAN||death_operation==DEATH_C128||death_operation==DEATH_C128_TN)assert(death_allocations==1);
  if(death_operation==DEATH_TN||death_operation==DEATH_ROW_TN)assert(atomic_load(&bulk_calls)==2);
  if(death_operation==DEATH_SMALL_TN||death_operation==DEATH_LAPLACIAN||death_operation==DEATH_C128||death_operation==DEATH_C128_TN)assert(atomic_load(&bulk_calls)==1);
  if(death_operation==DEATH_PERIODIC_SOLVE)assert(death_allocations==death_release_site&&atomic_load(&bulk_calls)==death_release_site);
  fprintf(stderr,"%s_DEATH release_site=%u\n",death_labels[death_operation],death_release_site);
  return -1942;
 }
 return real_api.scratch_release(lease);
}
static int fail_after_callback;
static unsigned fail_on_bulk_call;
static unsigned panel_fault_on_bulk_call;
enum panel_worker_fault { PANEL_WORKER_OK, PANEL_WORKER_FLUSH, PANEL_WORKER_DUPLICATE };
static _Atomic enum panel_worker_fault panel_fault;
static _Atomic unsigned panel_fault_calls;

#if defined(__x86_64__)
#define PANEL_TEST_FP_CONTROLS 1
typedef uint32_t panel_fp_controls;
static const panel_fp_controls panel_flush = 0x8040u; /* FTZ and DAZ */
static const panel_fp_controls panel_control_mask = 0xffc0u; /* Exclude sticky flags. */
static panel_fp_controls panel_read_controls(void) {
 panel_fp_controls value;
 __asm__ volatile("stmxcsr %0" : "=m"(value) : : "memory");
 return value;
}
static void panel_write_controls(panel_fp_controls value) {
 __asm__ volatile("ldmxcsr %0" : : "m"(value) : "memory");
}
#elif defined(__aarch64__) || defined(__arm64__)
#define PANEL_TEST_FP_CONTROLS 1
typedef uint64_t panel_fp_controls;
static const panel_fp_controls panel_flush = UINT64_C(1)<<24; /* FPCR.FZ */
static const panel_fp_controls panel_control_mask = UINT64_MAX; /* Flags are in FPSR. */
static panel_fp_controls panel_read_controls(void) {
 panel_fp_controls value;
 __asm__ volatile("mrs %0, fpcr" : "=r"(value) : : "memory");
 return value;
}
static void panel_write_controls(panel_fp_controls value) {
 __asm__ volatile("msr fpcr, %0\n\tisb" : : "r"(value) : "memory");
}
#endif

#if defined(PANEL_TEST_FP_CONTROLS)
static int flush_caller_after_bulk, flush_caller_after_release;
static unsigned flush_caller_on_bulk_call;
static heteris_status fp_scratch_release(heteris_rp_token lease) {
 const heteris_status status=alias_scratch_release(lease);
 if(flush_caller_after_release)panel_write_controls(panel_read_controls()|panel_flush);
 return status;
}
#endif

/* Only the partition probe limits the real provider to one worker. This
   lets us inspect one completed task before the other writes any rows. */
static struct csr_probe {
 const double *output;
 double *partial;
 size_t bytes;
 uint64_t first;
} csr_probe;
struct invocation {
 heteris_rp_cpu_range_fn callback;
 void *data;
 int fail_after_callback;
 enum panel_worker_fault panel_fault;
};
static heteris_status range(void *raw,uint64_t begin,uint64_t end) {
 const struct invocation *call=raw;atomic_fetch_add(&callback_calls,1);
 if(pthread_equal(caller,pthread_self()))atomic_fetch_add(&caller_callbacks,1);
 if(call->panel_fault==PANEL_WORKER_DUPLICATE&&begin==1){
  /* Keep two reported callbacks, but send task zero to Core twice. */
  assert(end==2);
  atomic_fetch_add(&panel_fault_calls,1);
  begin=0;end=1;
 }
 heteris_status status;
#if defined(PANEL_TEST_FP_CONTROLS)
 if(call->panel_fault==PANEL_WORKER_FLUSH&&begin==0){
  assert(end==1&&!pthread_equal(caller,pthread_self()));
  const panel_fp_controls saved=panel_read_controls(), changed=saved|panel_flush;
  assert((saved&panel_flush)==0);
  panel_write_controls(changed);
  assert((panel_read_controls()&panel_control_mask)==(changed&panel_control_mask));
  status=call->callback(call->data,begin,end);
  const panel_fp_controls after=panel_read_controls();
  panel_write_controls(saved);
  assert((after&panel_control_mask)==(changed&panel_control_mask));
  assert(panel_read_controls()==saved);
  atomic_fetch_add(&panel_fault_calls,1);
 }else
#endif
  status=call->callback(call->data,begin,end);
 if(csr_probe.partial&&csr_probe.first==2){
  assert(begin<2&&end==begin+1);
  csr_probe.first=begin;
  memcpy(csr_probe.partial,csr_probe.output,csr_probe.bytes);
 }
 return status==HETERIS_OK&&call->fail_after_callback?HETERIS_INVALID_ARGUMENT:status;
}
static heteris_status traced_bulk(heteris_rp_token p,uint64_t count,uint64_t grain,uint64_t scratch,uint32_t cap,heteris_rp_cpu_range_fn callback,void *data,heteris_rp_bulk_result_v1 *out) {
 const unsigned ordinal=atomic_fetch_add(&bulk_calls,1)+1;
 const enum panel_worker_fault fault=(!panel_fault_on_bulk_call||panel_fault_on_bulk_call==ordinal)
   ?atomic_load(&panel_fault):PANEL_WORKER_OK;
 struct invocation call={callback,data,fail_after_callback||fail_on_bulk_call==ordinal,fault};
 if(csr_probe.partial)cap=1;
 heteris_status status=real_api.cpu_bulk_sync(p,count,grain,scratch,cap,range,&call,out);
#if defined(PANEL_TEST_FP_CONTROLS)
 if(flush_caller_after_bulk||flush_caller_on_bulk_call==ordinal)panel_write_controls(panel_read_controls()|panel_flush);
#endif
 if(death_fault!=DEATH_NONE&&atomic_load(&bulk_calls)==death_phase){
  fprintf(stderr,"%s_DEATH phase=%u fault=%u\n",death_labels[death_operation],death_phase,(unsigned)death_fault);
  if(death_fault==DEATH_MALFORMED)out->reserved=1;
  if(death_fault==DEATH_NONQUIESCENT){assert(out->callbacks_started>0);out->callbacks_completed=out->callbacks_started-1;}
 }return status;
}
/* Exercise real callbacks, then simulate a contradictory rejection. Keep
   its prefix internally consistent so the panel claim is the witness. */
static heteris_status falsely_rejected_bulk(heteris_rp_token p,uint64_t begin,uint64_t end,uint64_t grain,uint32_t cap,heteris_rp_cpu_range_fn callback,void *data,heteris_rp_bulk_result_v1 *out) {
 heteris_status status=traced_bulk(p,begin,end,grain,cap,callback,data,out);
 assert(status==HETERIS_OK&&out->state==HETERIS_RP_QUIESCENT);
 assert(out->callbacks_started>0&&out->callbacks_started==out->callbacks_completed);
 assert(death_allocations==2); /* prepared snapshot and transient batch */
 out->state=HETERIS_RP_REJECTED;
 out->execution_status=HETERIS_BUSY;
 out->callback_status=HETERIS_OK;
 out->callbacks_started=0;
 out->callbacks_completed=0;
 return HETERIS_BUSY;
}
typedef zynum_native_status (*gemm_fn)(void*,uint64_t,uint64_t,uint64_t,double,const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double*,uint64_t,uint64_t,zynum_native_report_v1*);
static void allocate(heteris_rp_token provider,uint64_t bytes,uint64_t alignment,heteris_rp_scratch_v1 *out) { assert(real_api.scratch_allocate(provider,bytes,alignment,out)==HETERIS_OK); }
static void equals(const double *a,const double *b,size_t n) { for(size_t i=0;i<n;++i)assert(fabs(a[i]-b[i])<1e-12); }
/* Each child creates its own real Runtime after fork. Only the test proxy
   corrupts a quiescent completion or refuses a valid lease release. No worker
   remains live when the proxy reports malformed/nonquiescent completion. */
static void tn_death_case(enum death_fault fault,unsigned phase,unsigned release_site,uint32_t limit) {
 struct rlimit core_limit={0,0};assert(setrlimit(RLIMIT_CORE,&core_limit)==0);alarm(15);
 death_fault=fault;death_phase=phase;death_release_site=release_site;death_allocations=0;
 caller=pthread_self();atomic_store(&bulk_calls,0);
 heteris_rp_cpu_create_desc_v1 desc={0};desc.abi_version=1;desc.struct_size=sizeof desc;
 desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;desc.host_bytes_limit=1u<<20;
 heteris_rp_token runtime;assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 real_api=*provider.api;heteris_runtime_provider_api_v1 proxy=real_api;
 proxy.cpu_bulk_sync=fault==DEATH_FALSE_REJECTION?falsely_rejected_bulk:traced_bulk;
 proxy.scratch_allocate=death_allocate;proxy.scratch_release=death_release;provider.api=&proxy;
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 heteris_rp_scratch_v1 context;assert(real_api.scratch_allocate(provider.provider,req.bytes,req.alignment,&context)==HETERIS_OK);
 zynum_native_policy_v1 policy={1,sizeof policy,1,limit,{0,0}};zynum_native_report_v1 report;
 assert(zynum_native_context_init_v1(context.data,req.bytes,&provider,&policy,&report)==ZYNUM_NATIVE_OK);
 const double a[4]={1,2,3,4};double output[4]={7,7,7,7};
 if(death_operation==DEATH_PERIODIC_SOLVE){
  const zynum_native_periodic_neg_laplacian_problem_v1 problem={1,sizeof problem,{1,2,2},{2,3,4},4,0,1e-12,0,{0,0}};
  const double rhs[4]={12,12,-12,-12};double work[48];
  zynum_native_periodic_neg_laplacian_report_v1 solve_report;
  (void)zynum_native_periodic_neg_laplacian_solve_f64_v1(context.data,&problem,rhs,4,output,4,work,48,&solve_report);
 }
 else if(death_operation==DEATH_GEP_QL){
  const double h[4]={4,1,1,8},s[4]={2,0,0,2};
  double eigenvalues[2]={7,7};
  zynum_native_generalized_symmetric_eigen_ql_report_v1 solve_report;
  (void)zynum_native_generalized_symmetric_eigen_ql_f64_v1(context.data,2,h,4,2,s,4,2,eigenvalues,2,output,4,2,&solve_report);
 }
 else if(death_operation==DEATH_GENERALIZED_EIGEN){
  const double h[4]={4,0,0,8},s[4]={2,0,0,2};
  double eigenvalues[2]={7,7};
  zynum_native_generalized_symmetric_eigen_report_v1 solve_report;
  (void)zynum_native_generalized_symmetric_eigen_f64_v1(context.data,2,h,4,2,s,4,2,eigenvalues,2,output,4,2,&solve_report);
 }
 else if(death_operation==DEATH_C128_TN)(void)zynum_native_gemm_c128_tn_v1(context.data,1,2,1,1,0,a,1,1,a,2,1,0,0,output,2,1,&report);
 else if(death_operation==DEATH_HERMITIAN_EIGEN){
  const double h[2]={4,0},s[2]={2,0};
  double eigenvalue=7;
  zynum_native_generalized_hermitian_eigen_report_v1 solve_report;
  (void)zynum_native_generalized_hermitian_eigen_c128_v1(context.data,1,h,1,1,s,1,1,&eigenvalue,1,output,2,1,&solve_report);
 }
 else if(death_operation==DEATH_PANEL){
  const int64_t indices[]={0,1};const double weights[]={1,2},scale[]={1,3};
  const zynum_native_indexed_row_f64_v1 rows[]={{indices,weights,2},{indices,weights,2}};
  zynum_native_prepared_rows_f64_v1 *handle=NULL;
  assert(zynum_native_prepare_gather_f64_v1(context.data,2,rows,2,&handle,&report)==ZYNUM_NATIVE_OK&&handle);
  const zynum_native_panel_f64_v1 panel={1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,2,a,4,output,4};
  (void)zynum_native_gather_scaled_prepared_f64_v1(context.data,&panel,handle,scale,2,&report);
 }
 else if(death_operation==DEATH_ORDERED_ROW_TN)(void)zynum_native_gemm_f64_row_major_tn_ordered_v1(context.data,2,2,2,1,a,4,2,a,4,2,1,output,4,2,&report);
 else if(death_operation==DEATH_ROW_TN)(void)zynum_native_gemm_f64_row_major_tn_v1(context.data,2,2,2,1,a,4,2,a,4,2,1,output,4,2,&report);
 else if(death_operation==DEATH_C128)(void)zynum_native_gemm_c128_row_major_cn_v1(context.data,1,2,1,1,0,a,1,1,a,2,2,0,0,output,2,2,&report);
 else if(death_operation==DEATH_LAPLACIAN)(void)zynum_native_laplacian_periodic_3d_f64_v1(context.data,1,2,2,a,4,output,4,2,3,4,&report);
 else if(death_operation==DEATH_TN){
  /* Logical A has 258 elements, keeping the two submission boundaries. */
  const double long_a[258]={1,2,[129]=3,[130]=4};
  (void)zynum_native_gemm_f64_tn_v1(context.data,2,2,129,1,long_a,258,129,long_a,258,129,1,output,4,2,&report);
 }
 else (void)zynum_native_gemm_f64_tn_v1(context.data,2,2,2,1,a,4,2,a,4,2,1,output,4,2,&report);
 _exit(99); /* A returning API is never accepted as fail-stop evidence. */
}
static void expect_tn_death(enum death_fault fault,unsigned phase,unsigned release_site,uint32_t limit) {
 int channel[2];assert(pipe(channel)==0);pid_t child=fork();assert(child>=0);
 if(child==0){close(channel[0]);assert(dup2(channel[1],STDERR_FILENO)>=0);close(channel[1]);tn_death_case(fault,phase,release_site,limit);}
 close(channel[1]);char output[16384];size_t used=0;char discard[1024];ssize_t amount;
 while((amount=read(channel[0],used<sizeof output-1?output+used:discard,used<sizeof output-1?sizeof output-1-used:sizeof discard))>0){if(used<sizeof output-1)used+=(size_t)amount;}
 assert(amount==0);close(channel[0]);output[used]=0;int status;assert(waitpid(child,&status,0)==child);
 if(!WIFSIGNALED(status)||WTERMSIG(status)!=SIGABRT){
  fprintf(stderr,"Unexpected %s termination: fault=%u phase=%u release_site=%u limit=%u status=%d signal=%d\n%s\n",
          death_labels[death_operation],(unsigned)fault,phase,release_site,limit,status,
          WIFSIGNALED(status)?WTERMSIG(status):0,output);
 }
 assert(WIFSIGNALED(status));assert(WTERMSIG(status)==SIGABRT);
 char marker[96];
 if(fault==DEATH_RELEASE)snprintf(marker,sizeof marker,"%s_DEATH release_site=%u",death_labels[death_operation],release_site);
 else snprintf(marker,sizeof marker,"%s_DEATH phase=%u fault=%u",death_labels[death_operation],phase,(unsigned)fault);
 assert(strstr(output,marker)!=NULL);
 assert(strstr(output,fault==DEATH_FALSE_REJECTION?"ZYNUM_PANEL_PROVIDER_CONTRACT_FAILURE":"HETERIS_PROVIDER_CONTRACT_FAILURE")!=NULL);
 const char *reason=fault==DEATH_MALFORMED?"malformed bulk completion prefix/counts":
  fault==DEATH_NONQUIESCENT?"bulk returned before all callbacks completed":
  fault==DEATH_FALSE_REJECTION?"provider reported no access after a panel task ran":"valid scratch release failed";
 assert(strstr(output,reason)!=NULL);
}
static void panel_false_rejection_death_cases(void) {
 death_operation=DEATH_PANEL;
 for(uint32_t limit=1;limit<=2;++limit)expect_tn_death(DEATH_FALSE_REJECTION,1,0,limit);
 death_operation=DEATH_TN;
 printf("native prepared panel rejected contradictory provider reports without freeing leases\n");
}
static void tn_death_cases(void) {
 for(uint32_t limit=1;limit<=2;++limit){
  for(unsigned phase=1;phase<=2;++phase){expect_tn_death(DEATH_MALFORMED,phase,0,limit);expect_tn_death(DEATH_NONQUIESCENT,phase,0,limit);}
  /* The packing and compute descriptors share one lease until both bulks drain. */
  expect_tn_death(DEATH_RELEASE,0,1,limit);
 }
 death_operation=DEATH_SMALL_TN;
 for(uint32_t limit=1;limit<=2;++limit){
  expect_tn_death(DEATH_MALFORMED,1,0,limit);
  expect_tn_death(DEATH_NONQUIESCENT,1,0,limit);
  expect_tn_death(DEATH_RELEASE,0,1,limit);
 }
 death_operation=DEATH_TN;
 printf("native TN fail-stop cases passed: 16 real-Runtime child processes\n");
}
static void laplacian_death_cases(void) {
 death_operation=DEATH_LAPLACIAN;
 for(uint32_t limit=1;limit<=2;++limit){
  expect_tn_death(DEATH_MALFORMED,1,0,limit);
  expect_tn_death(DEATH_NONQUIESCENT,1,0,limit);
  expect_tn_death(DEATH_RELEASE,0,1,limit);
 }
 death_operation=DEATH_TN;
 printf("native periodic Laplacian fail-stop cases passed: 6 real-Runtime child processes\n");
}

static void periodic_solve_death_cases(void) {
 death_operation=DEATH_PERIODIC_SOLVE;
 for(uint32_t limit=1;limit<=2;++limit){
  /* One eigenmode has two solver applications, then final verification. */
  expect_tn_death(DEATH_MALFORMED,2,0,limit);
  expect_tn_death(DEATH_NONQUIESCENT,3,0,limit);
  for(unsigned site=1;site<=3;++site)expect_tn_death(DEATH_RELEASE,0,site,limit);
 }
 death_operation=DEATH_TN;
 printf("native projected periodic solve fail-stop cases passed: 10 real-Runtime child processes\n");
}

static void complex_gemm_cases(void *context);
static void complex_death_cases(void) {
 death_operation=DEATH_C128;
 for(uint32_t limit=1;limit<=2;++limit){
  expect_tn_death(DEATH_MALFORMED,1,0,limit);
  expect_tn_death(DEATH_NONQUIESCENT,1,0,limit);
  expect_tn_death(DEATH_RELEASE,0,1,limit);
 }
 death_operation=DEATH_TN;
 printf("native complex128 CN fail-stop cases passed: 6 real-Runtime child processes\n");
}
static void f64_summary_cases(void);
static void row_tn_cases(void *context,gemm_fn multiply);
static void ordered_row_tn_budget_cases(void);
static void line_products_partition_cases(void);
static void gemm_worker_case(int transposed);
static void column_tn_boundary_cases(heteris_rp_token provider,void *context,uint64_t budget,uint64_t used);
static void row_tn_death_cases(void) {
 death_operation=DEATH_ROW_TN;
 for(uint32_t limit=1;limit<=2;++limit){
  for(unsigned phase=1;phase<=2;++phase){expect_tn_death(DEATH_MALFORMED,phase,0,limit);expect_tn_death(DEATH_NONQUIESCENT,phase,0,limit);}
  expect_tn_death(DEATH_RELEASE,0,1,limit);
 }
 death_operation=DEATH_TN;
 printf("native F64 row TN fail-stop cases passed: 10 real-Runtime child processes\n");
}
static void ordered_row_tn_death_cases(void) {
 death_operation=DEATH_ORDERED_ROW_TN;
 for(uint32_t limit=1;limit<=2;++limit){
  expect_tn_death(DEATH_MALFORMED,1,0,limit);
  expect_tn_death(DEATH_NONQUIESCENT,1,0,limit);
  expect_tn_death(DEATH_RELEASE,0,1,limit);
 }
 death_operation=DEATH_TN;
 printf("native ordered F64 row TN fail-stop cases passed: 6 real-Runtime child processes\n");
}
static void generalized_eigen_death_cases(void) {
 death_operation=DEATH_GENERALIZED_EIGEN;
 expect_tn_death(DEATH_RELEASE,0,1,1);
 death_operation=DEATH_GEP_QL;
 expect_tn_death(DEATH_RELEASE,0,1,1);
 death_operation=DEATH_TN;
 printf("native generalized eigen scratch release fail-stop passed\n");
}

static void generalized_eigen_cases(void *context) {
 const double h[6]={8,0,NAN,0,6,NAN},s[6]={2,0,NAN,0,3,NAN};
 const double indefinite[4]={2,0,0,-3},asymmetric[4]={2,0,-0.0,3};
 const double overflow_during_factorization[4]={1e-308,1e308,1e308,1};
 const double identity[4]={1,0,0,1},singular[4]={2,2,2,2};
 double eigenvalues[3]={92,92,92},coefficients[6]={93,93,93,93,93,93};
 zynum_native_generalized_symmetric_eigen_report_v1 report;
 const unsigned before=atomic_load(&bulk_calls);
 assert(zynum_native_generalized_symmetric_eigen_f64_v1(context,2,h,6,3,s,6,3,eigenvalues,3,coefficients,6,3,&report)==ZYNUM_NATIVE_OK);
 assert(report.abi_version==1&&report.struct_size==sizeof report);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED&&report.failing_pivot==0);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(report.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 const double expected_values[3]={2,4,92};
 const double expected_magnitudes[6]={0,1/sqrt(3),93,1/sqrt(2),0,93};
 double actual_magnitudes[6];
 for(size_t i=0;i<6;++i)actual_magnitudes[i]=fabs(coefficients[i]);
 equals(eigenvalues,expected_values,3);
 equals(actual_magnitudes,expected_magnitudes,6);

 double saved_values[3],saved_coefficients[6];
 memcpy(saved_values,eigenvalues,sizeof eigenvalues);
 memcpy(saved_coefficients,coefficients,sizeof coefficients);
 assert(zynum_native_generalized_symmetric_eigen_f64_v1(context,2,h,6,3,indefinite,4,2,eigenvalues,3,coefficients,6,3,&report)==ZYNUM_NATIVE_OK);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NOT_POSITIVE_DEFINITE&&report.failing_pivot==2);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_generalized_symmetric_eigen_f64_v1(context,2,h,6,3,overflow_during_factorization,4,2,eigenvalues,3,coefficients,6,3,&report)==ZYNUM_NATIVE_OK);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONFINITE_ARITHMETIC&&report.failing_pivot==0);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_generalized_symmetric_eigen_f64_v1(context,2,identity,4,2,singular,4,2,eigenvalues,3,coefficients,6,3,&report)==ZYNUM_NATIVE_OK);
 assert((report.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_ACCURACY_NOT_MET&&report.failing_pivot==0)||
        (report.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NOT_POSITIVE_DEFINITE&&report.failing_pivot==2));
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_generalized_symmetric_eigen_f64_v1(context,2,h,6,3,asymmetric,4,2,eigenvalues,3,coefficients,6,3,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(report.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(memcmp(saved_values,eigenvalues,sizeof eigenvalues)==0);
 assert(memcmp(saved_coefficients,coefficients,sizeof coefficients)==0);
 assert(atomic_load(&bulk_calls)==before);
 printf("native generalized eigen spectrum, padding, numerical diagnostics, and no submission passed\n");
}

static void generalized_eigen_ql_cases(void *context) {
 /* H = D (2I + vv') D, S = D^2. The rank-one update has norm one.
    Exercise batched reduction, a multiple eigenvalue and padded views. */
 enum { n=17, ld=n+2 };
 double h[ld*n],s[ld*n],c[ld*n],w[n+1],saved_h[ld*n],saved_s[ld*n];
 for(size_t j=0;j<n;++j)for(size_t i=0;i<ld;++i) {
  const double scale=(double)((1+i%3)*(1+j%3));
  h[i+j*ld]=i<n ? scale*((i==j?2.:0.)+1./n) : 12.;
  s[i+j*ld]=i<n ? (i==j?scale:0.) : 13.;
  c[i+j*ld]=17.;
 }
 w[n]=19.;
 memcpy(saved_h,h,sizeof h);
 memcpy(saved_s,s,sizeof s);
 const unsigned before=atomic_load(&bulk_calls);
 zynum_native_generalized_symmetric_eigen_ql_report_v1 r;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v1(
   context,n,h,ld*n,ld,s,ld*n,ld,w,n+1,c,ld*n,ld,&r)==ZYNUM_NATIVE_OK);
 assert(r.abi_version==1&&r.struct_size==sizeof r&&r.failing_pivot==0);
 assert(!r.reserved0&&!r.reserved[0]&&!r.reserved[1]);
 assert(r.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED);
 assert(r.iterations>0&&r.iterations<=30*n);
 assert(r.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(r.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(!r.native.callbacks_started&&!r.native.callbacks_completed&&!r.native.cleanup_status);
 assert(!memcmp(h,saved_h,sizeof h)&&!memcmp(s,saved_s,sizeof s)&&w[n]==19.);
 for(size_t j=0;j<n;++j) {
  assert(fabs(w[j]-(j==n-1?3.:2.))<1e-12&&(!j||w[j-1]<=w[j]));
  assert(c[n+j*ld]==17.&&c[n+1+j*ld]==17.);
  for(size_t i=0;i<n;++i) {
   double residual=0.,gram=0.;
   for(size_t k=0;k<n;++k) {
    residual+=(h[i+k*ld]-w[j]*s[i+k*ld])*c[k+j*ld];
    gram+=c[k+i*ld]*s[k+k*ld]*c[k+j*ld];
   }
   assert(fabs(residual)<1e-11&&fabs(gram-(i==j))<1e-12);
  }
 }

 /* No publication or algorithm change on range loss. The original
    Jacobi entry remains independent of the explicit QL choice. */
 const double extreme[4]={0x1p1000,0x1p-101,0x1p-101,0x1p-100};
 const double identity[4]={1,0,0,1},indefinite[4]={1,0,0,-1};
 double out[2]={23,29},columns[4]={31,37,41,43};
 const double expected[4]={31,37,41,43};
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v1(
   context,2,extreme,4,2,identity,4,2,out,2,columns,4,2,&r)==ZYNUM_NATIVE_OK);
 assert(r.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONFINITE_ARITHMETIC);
 assert(r.iterations==0&&r.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v1(
   context,2,identity,4,2,indefinite,4,2,out,2,columns,4,2,&r)==ZYNUM_NATIVE_OK);
 assert(r.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NOT_POSITIVE_DEFINITE);
 assert(r.failing_pivot==2&&r.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v1(
   context,2,identity,4,2,identity,4,2,columns+1,2,columns,4,2,&r)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(out[0]==23&&out[1]==29&&!memcmp(columns,expected,sizeof columns));
 zynum_native_generalized_symmetric_eigen_report_v1 original;
 assert(zynum_native_generalized_symmetric_eigen_f64_v1(
   context,2,extreme,4,2,identity,4,2,out,2,columns,4,2,&original)==ZYNUM_NATIVE_OK);
 assert(original.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED);
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v1(
   context,2,identity,4,2,identity,4,2,out,2,columns,4,2,&r)==ZYNUM_NATIVE_OK);
 assert(r.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED&&r.iterations==0);
 assert(out[0]==1&&out[1]==1&&atomic_load(&bulk_calls)==before);
 /* Below the parallel threshold the new public entry still solves QL
    through the same caller-lane path. */
 double small_values[2]={0,0},small_vectors[4]={0,0,0,0};
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,2,identity,4,2,identity,4,2,small_values,2,small_vectors,4,2,&r)==ZYNUM_NATIVE_OK);
 assert(r.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED&&r.iterations==0);
 assert(r.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(r.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(!memcmp(small_values,out,sizeof out)&&!memcmp(small_vectors,columns,sizeof columns));
 assert(atomic_load(&bulk_calls)==before);
 printf("native generalized symmetric QL checked publication and range cases passed\n");
}

/* The existing provider has two workers. Use the smallest parallel
   order, with a dense symmetric pencil, distinct eigenvalues, moderate
   entries and exact dyadic metric scaling. Padding and backing tails
   are deliberately nonzero. */
static void generalized_eigen_ql_parallel_cases(void *context) {
 enum { n=65, ld=n+2, capacity=ld*n+3 };
 double h[capacity],s[capacity],saved_h[capacity],saved_s[capacity];
 double c0[capacity],c1[capacity],sentinel_c[capacity];
 double w0[n+3],w1[n+3],sentinel_w[n+3];
 const double scales[]={1.,2.,.5};
 for(size_t index=0;index<capacity;++index){
  h[index]=11.;s[index]=13.;sentinel_c[index]=17.;
 }
 for(size_t j=0;j<n;++j)for(size_t i=0;i<n;++i){
  const double scale=scales[i%3]*scales[j%3];
  h[i+j*ld]=scale*((i==j?2.+(double)i/16.:0.)+1./128.);
  s[i+j*ld]=i==j?scale:0.;
 }
 for(size_t i=0;i<n+3;++i)sentinel_w[i]=19.;
 memcpy(saved_h,h,sizeof h);memcpy(saved_s,s,sizeof s);
 memcpy(c0,sentinel_c,sizeof c0);memcpy(c1,sentinel_c,sizeof c1);
 memcpy(w0,sentinel_w,sizeof w0);memcpy(w1,sentinel_w,sizeof w1);
 const unsigned before=atomic_load(&bulk_calls),callbacks_before=atomic_load(&callback_calls);
 const unsigned caller_before=atomic_load(&caller_callbacks);
 zynum_native_generalized_symmetric_eigen_ql_report_v1 r0,r1;
 tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v1(
   context,n,h,capacity,ld,s,capacity,ld,w0,n+3,c0,capacity,ld,&r0)==ZYNUM_NATIVE_OK);
 assert(r0.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED);
 assert(r0.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&r0.iterations>0);
 assert(r0.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(!r0.native.callbacks_started&&!r0.native.callbacks_completed&&!r0.native.cleanup_status);
 assert(tn_trace.allocations==1&&tn_trace.releases==1);
 assert(atomic_load(&bulk_calls)==before&&atomic_load(&callback_calls)==callbacks_before);

 tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1)==ZYNUM_NATIVE_OK);
 assert(r1.abi_version==1&&r1.struct_size==sizeof r1&&!r1.failing_pivot);
 assert(!r1.reserved0&&!r1.reserved[0]&&!r1.reserved[1]);
 assert(r1.outcome==r0.outcome&&r1.iterations==r0.iterations);
 assert(r1.native.abi_version==1&&r1.native.struct_size==sizeof r1.native);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 /* Both workers execute the three triangular solves and the certificate. */
 assert(r1.native.callbacks_started==8);
 assert(r1.native.callbacks_completed==r1.native.callbacks_started);
 assert(!r1.native.provider_status&&!r1.native.execution_status&&!r1.native.callback_status&&!r1.native.cleanup_status);
 assert(tn_trace.allocations==1&&tn_trace.releases==1);
 assert(atomic_load(&bulk_calls)==before+4&&atomic_load(&callback_calls)==callbacks_before+r1.native.callbacks_completed);
 assert(atomic_load(&caller_callbacks)==caller_before);
 assert(!memcmp(c0,c1,sizeof c0)&&!memcmp(w0,w1,sizeof w0));
 /* A direct original-coordinate check guards against matching incorrect
    answers. Compare the complete backing above, including all padding. */
 for(size_t j=0;j<n;++j){
  assert(isfinite(w1[j])&&(!j||w1[j-1]<w1[j]));
  for(size_t i=0;i<n;++i){
   double residual=0.,metric=0.;
   for(size_t k=0;k<n;++k){
    residual+=(h[i+k*ld]-w1[j]*s[i+k*ld])*c1[k+j*ld];
    metric+=c1[k+i*ld]*s[k+k*ld]*c1[k+j*ld];
   }
   assert(fabs(residual)<1e-10&&fabs(metric-(i==j))<1e-10);
  }
  assert(c1[n+j*ld]==17.&&c1[n+1+j*ld]==17.);
 }
 for(size_t i=ld*n;i<capacity;++i)assert(c1[i]==17.);
 for(size_t i=n;i<n+3;++i)assert(w1[i]==19.);
 assert(!memcmp(h,saved_h,sizeof h)&&!memcmp(s,saved_s,sizeof s));

 /* A nonpositive factor fails before the first phase submission. */
 memcpy(c1,sentinel_c,sizeof c1);memcpy(w1,sentinel_w,sizeof w1);
 s[n-1+(n-1)*ld]=-s[n-1+(n-1)*ld];
 tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1)==ZYNUM_NATIVE_OK);
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NOT_POSITIVE_DEFINITE&&r1.failing_pivot==n);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&!r1.native.callbacks_started&&!r1.native.callbacks_completed);
 assert(tn_trace.allocations==1&&tn_trace.releases==1&&atomic_load(&bulk_calls)==before+4);
 assert(!memcmp(c1,sentinel_c,sizeof c1)&&!memcmp(w1,sentinel_w,sizeof w1));
 memcpy(s,saved_s,sizeof s);
 tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,n-1,&r1)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE&&r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(!tn_trace.allocations&&!tn_trace.releases&&atomic_load(&bulk_calls)==before+4);
 assert(!memcmp(c1,sentinel_c,sizeof c1)&&!memcmp(w1,sentinel_w,sizeof w1));

 /* Inject failure after an actual worker callback. The verified
    candidates live in the lease; the public outputs must survive and
    a subsequent operation must be admitted normally. */
 tn_trace.allocations=tn_trace.releases=0;
 fail_after_callback=1;
 const zynum_native_status failure=zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1);
 fail_after_callback=0;
 assert(failure==ZYNUM_NATIVE_CALLBACK_FAILURE);
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(r1.native.callbacks_started>0&&r1.native.callbacks_completed==r1.native.callbacks_started);
 assert(r1.native.callback_status==HETERIS_INVALID_ARGUMENT&&!r1.native.cleanup_status);
 assert(tn_trace.allocations==1&&tn_trace.releases==1&&atomic_load(&bulk_calls)==before+5);
 assert(!memcmp(c1,sentinel_c,sizeof c1)&&!memcmp(w1,sentinel_w,sizeof w1));

 /* Fail in the third phase after two complete two-worker submissions.
    The operation report retains their counts and diagnoses this failure. */
 fail_on_bulk_call=before+8;
 tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1)==ZYNUM_NATIVE_CALLBACK_FAILURE);
 fail_on_bulk_call=0;
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(r1.native.callbacks_started>4&&r1.native.callbacks_started<=6);
 assert(r1.native.callbacks_completed==r1.native.callbacks_started);
 assert(r1.native.callback_status==HETERIS_INVALID_ARGUMENT&&!r1.native.cleanup_status);
 assert(tn_trace.allocations==1&&tn_trace.releases==1&&atomic_load(&bulk_calls)==before+8);
 assert(!memcmp(c1,sentinel_c,sizeof c1)&&!memcmp(w1,sentinel_w,sizeof w1));

 unsigned expected_bulk=before+8;
#if defined(PANEL_TEST_FP_CONTROLS)
 /* Even with successful worker arithmetic, the caller must still have
    default controls before folding the proof and publishing. */
 const panel_fp_controls saved_controls=panel_read_controls();
 assert((saved_controls&panel_flush)==0);
 tn_trace.allocations=tn_trace.releases=0;
 atomic_store(&panel_fault_calls,0);
 atomic_store(&panel_fault,PANEL_WORKER_FLUSH);
 const zynum_native_status worker_fp_failure=zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1);
 atomic_store(&panel_fault,PANEL_WORKER_OK);
 assert(atomic_load(&panel_fault_calls)==1&&panel_read_controls()==saved_controls);
 assert(worker_fp_failure==ZYNUM_NATIVE_UNSUPPORTED);
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(r1.native.callbacks_started==2&&r1.native.callbacks_completed==2);
 assert(!r1.native.cleanup_status&&tn_trace.allocations==1&&tn_trace.releases==1);
 assert(atomic_load(&bulk_calls)==++expected_bulk);
 assert(!memcmp(c1,sentinel_c,sizeof c1)&&!memcmp(w1,sentinel_w,sizeof w1));
 tn_trace.allocations=tn_trace.releases=0;
 flush_caller_after_bulk=1;
 const zynum_native_status fp_failure=zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1);
 flush_caller_after_bulk=0;
 const panel_fp_controls changed_controls=panel_read_controls();
 panel_write_controls(saved_controls);
 assert((changed_controls&panel_control_mask)==((saved_controls|panel_flush)&panel_control_mask));
 assert(panel_read_controls()==saved_controls);
 assert(fp_failure==ZYNUM_NATIVE_UNSUPPORTED);
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(r1.native.callbacks_started>0&&r1.native.callbacks_completed==r1.native.callbacks_started);
 assert(!r1.native.cleanup_status&&tn_trace.allocations==1&&tn_trace.releases==1);
 assert(atomic_load(&bulk_calls)==++expected_bulk);
 assert(!memcmp(c1,sentinel_c,sizeof c1)&&!memcmp(w1,sentinel_w,sizeof w1));

 /* The release happens after staged computation and may follow output
    writes. Report invalid and never consume those eigenpair values. */
 tn_trace.allocations=tn_trace.releases=0;
 flush_caller_after_release=1;
 const zynum_native_status release_failure=zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1);
 flush_caller_after_release=0;
 const panel_fp_controls release_controls=panel_read_controls();
 panel_write_controls(saved_controls);
 assert((release_controls&panel_control_mask)==((saved_controls|panel_flush)&panel_control_mask));
 assert(panel_read_controls()==saved_controls);
 assert(release_failure==ZYNUM_NATIVE_UNSUPPORTED);
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(r1.native.callbacks_started>0&&r1.native.callbacks_completed==r1.native.callbacks_started);
 assert(!r1.native.cleanup_status&&tn_trace.allocations==1&&tn_trace.releases==1);
 expected_bulk+=4;
 assert(atomic_load(&bulk_calls)==expected_bulk);
 assert(!memcmp(h,saved_h,sizeof h)&&!memcmp(s,saved_s,sizeof s));
 memcpy(c1,sentinel_c,sizeof c1);memcpy(w1,sentinel_w,sizeof w1);
#endif
 tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context,n,h,capacity,ld,s,capacity,ld,w1,n+3,c1,capacity,ld,&r1)==ZYNUM_NATIVE_OK);
 assert(r1.outcome==r0.outcome&&r1.iterations==r0.iterations);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(r1.native.callbacks_started==8&&r1.native.callbacks_completed==8);
 expected_bulk+=4;
 assert(tn_trace.allocations==1&&tn_trace.releases==1&&atomic_load(&bulk_calls)==expected_bulk);
 assert(!memcmp(c0,c1,sizeof c0)&&!memcmp(w0,w1,sizeof w0));
 assert(!memcmp(h,saved_h,sizeof h)&&!memcmp(s,saved_s,sizeof s));
 assert(atomic_load(&caller_callbacks)==caller_before);
 tn_trace.enabled=0;
 printf("native parallel generalized symmetric QL matched serial bits, padding, publication and retry\n");
}

/* A separate Runtime grants enough space for the original n^2 staging
   lease, using the same two real worker callbacks for every replay phase. */
static void generalized_eigen_ql_replay_cases(void) {
 enum { n=257,ld=n+3,capacity=ld*n+3,square=n*n };
 heteris_rp_cpu_create_desc_v1 desc={0};desc.abi_version=1;desc.struct_size=sizeof desc;
 desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;
 desc.host_bytes_limit=8u<<20;desc.task_scratch_bytes_limit=1u<<16;
 heteris_rp_token runtime;assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 caller=pthread_self();
 real_api=*provider.api;heteris_runtime_provider_api_v1 traced=real_api;
 traced.cpu_bulk_sync=traced_bulk;traced.scratch_allocate=alias_scratch_allocate;traced.scratch_release=alias_scratch_release;
 provider.api=&traced;
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 heteris_rp_scratch_v1 context;
 allocate(provider.provider,req.bytes,req.alignment<16?16:req.alignment,&context);
 zynum_native_policy_v1 policy={1,sizeof policy,1,0,{0,0}};zynum_native_report_v1 report;
 assert(zynum_native_context_init_v1(context.data,req.bytes,&provider,&policy,&report)==ZYNUM_NATIVE_OK);

 double *h=malloc(square*sizeof(double)),*s=malloc(square*sizeof(double));
 double *c0=malloc(capacity*sizeof(double)),*c1=malloc(capacity*sizeof(double));
 double w0[n+3],w1[n+3];
 assert(h&&s&&c0&&c1);
 for(size_t j=0;j<n;++j)for(size_t i=0;i<n;++i){
  h[i+j*n]=0x1p-8+(i==j?1.+(double)i*0x1p-5:0.);
  s[i+j*n]=i==j?1.:0.;
 }
 for(size_t i=0;i<capacity;++i)c0[i]=c1[i]=17.;
 for(size_t i=0;i<n+3;++i)w0[i]=w1[i]=19.;
 const unsigned initial=atomic_load(&bulk_calls),caller_initial=atomic_load(&caller_callbacks);
 zynum_native_generalized_symmetric_eigen_ql_report_v1 r0,r1;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v1(
   context.data,n,h,square,n,s,square,n,w0,n+3,c0,capacity,ld,&r0)==ZYNUM_NATIVE_OK);
 assert(r0.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED);
 assert(r0.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(!r0.native.callbacks_started&&!r0.native.callbacks_completed&&atomic_load(&bulk_calls)==initial);

 tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context.data,n,h,square,n,s,square,n,w1,n+3,c1,capacity,ld,&r1)==ZYNUM_NATIVE_OK);
 assert(r1.outcome==r0.outcome&&r1.iterations==r0.iterations);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 const unsigned phases=atomic_load(&bulk_calls)-initial;
 assert(phases>4&&r1.native.callbacks_started==2u*phases);
 assert(r1.native.callbacks_started==r1.native.callbacks_completed);
 assert(r1.iterations<=30*n&&r1.native.callbacks_started<=2*(4+r1.iterations+n));
 assert(tn_trace.allocations==1&&tn_trace.releases==1);
 assert(!memcmp(c0,c1,capacity*sizeof(double))&&!memcmp(w0,w1,sizeof w0));

 /* The third phase is the first deferred Givens replay. Preserve the
    two completed triangular batches and reject further replay/verification. */
 unsigned before=atomic_load(&bulk_calls);
 for(size_t i=0;i<capacity;++i)c1[i]=17.;
 for(size_t i=0;i<n+3;++i)w1[i]=19.;
 fail_on_bulk_call=before+3;
 tn_trace.allocations=tn_trace.releases=0;
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context.data,n,h,square,n,s,square,n,w1,n+3,c1,capacity,ld,&r1)==ZYNUM_NATIVE_CALLBACK_FAILURE);
 fail_on_bulk_call=0;
 assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
 assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(r1.native.callbacks_started>4&&r1.native.callbacks_started<=6&&r1.native.callbacks_started==r1.native.callbacks_completed);
 assert(r1.native.callback_status==HETERIS_INVALID_ARGUMENT&&atomic_load(&bulk_calls)==before+3);
 assert(tn_trace.allocations==1&&tn_trace.releases==1);
 for(size_t i=0;i<capacity;++i)assert(c1[i]==17.);
 for(size_t i=0;i<n+3;++i)assert(w1[i]==19.);

#if defined(PANEL_TEST_FP_CONTROLS)
 for(unsigned caller_fault=0;caller_fault<2;++caller_fault){
  before=atomic_load(&bulk_calls);
  const unsigned fault_before=atomic_load(&panel_fault_calls);
  const panel_fp_controls saved=panel_read_controls();
  if(caller_fault)flush_caller_on_bulk_call=before+3;
  else {panel_fault_on_bulk_call=before+3;atomic_store(&panel_fault,PANEL_WORKER_FLUSH);}
  tn_trace.allocations=tn_trace.releases=0;
  const zynum_native_status status=zynum_native_generalized_symmetric_eigen_ql_f64_v2(
    context.data,n,h,square,n,s,square,n,w1,n+3,c1,capacity,ld,&r1);
  const panel_fp_controls after=panel_read_controls();
  panel_write_controls(saved);
  flush_caller_on_bulk_call=0;panel_fault_on_bulk_call=0;atomic_store(&panel_fault,PANEL_WORKER_OK);
  assert(status==ZYNUM_NATIVE_UNSUPPORTED);
  assert((after&panel_control_mask)==((saved|(caller_fault?panel_flush:0))&panel_control_mask));
  assert(atomic_load(&panel_fault_calls)==fault_before+(caller_fault?0:1));
  assert(r1.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
  assert(r1.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&r1.native.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
  assert(r1.native.callbacks_started==6&&r1.native.callbacks_completed==6&&atomic_load(&bulk_calls)==before+3);
  assert(tn_trace.allocations==1&&tn_trace.releases==1);
  for(size_t i=0;i<capacity;++i)assert(c1[i]==17.);
  for(size_t i=0;i<n+3;++i)assert(w1[i]==19.);
 }
#endif
 tn_trace.allocations=tn_trace.releases=0;before=atomic_load(&bulk_calls);
 assert(zynum_native_generalized_symmetric_eigen_ql_f64_v2(
   context.data,n,h,square,n,s,square,n,w1,n+3,c1,capacity,ld,&r1)==ZYNUM_NATIVE_OK);
 assert(r1.outcome==r0.outcome&&r1.iterations==r0.iterations&&atomic_load(&bulk_calls)==before+phases);
 assert(!memcmp(c0,c1,capacity*sizeof(double))&&!memcmp(w0,w1,sizeof w0));
 assert(tn_trace.allocations==1&&tn_trace.releases==1);
 assert(atomic_load(&caller_callbacks)==caller_initial);
 tn_trace.enabled=0;
 for(size_t j=0;j<n;++j)for(size_t i=0;i<n;++i){
  assert(h[i+j*n]==0x1p-8+(i==j?1.+(double)i*0x1p-5:0.));
  assert(s[i+j*n]==(i==j?1.:0.));
 }
 free(h);free(s);free(c0);free(c1);
 assert(zynum_native_context_request_close_v1(context.data,&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_context_progress_close_v1(context.data,&report)==ZYNUM_NATIVE_OK);
 assert(real_api.scratch_release(context.lease)==HETERIS_OK);
 heteris_rp_scratch_v1 reclaimed;allocate(provider.provider,desc.host_bytes_limit,1,&reclaimed);
 assert(real_api.scratch_release(reclaimed.lease)==HETERIS_OK);
 assert(real_api.provider_release(provider.provider)==HETERIS_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_OK);
 printf("native parallel generalized symmetric QL replay matched bits, callbacks, FP and resource recovery\n");
}

static void generalized_eigen_scratch_alias_cases(void *context,uint64_t context_bytes) {
 const double h[4]={4,0,0,8},s[4]={2,0,0,2};
 double eigenvalues[2]={7,7},saved_coefficients[64];
 _Alignas(16) double coefficients[64];
 for(size_t i=0;i<64;++i)coefficients[i]=13;
 memcpy(saved_coefficients,coefficients,sizeof coefficients);
 _Alignas(16) struct {
  zynum_native_generalized_symmetric_eigen_report_v1 report;
  unsigned char tail[256];
 } control;
 memset(control.tail,0x5a,sizeof control.tail);
 const struct { void *address; uint64_t capacity; } fixtures[]={
  {context,context_bytes},{&control.report,sizeof control},{&coefficients[8],sizeof coefficients-8*sizeof(double)},
 };
 for(size_t i=0;i<sizeof fixtures/sizeof fixtures[0];++i){
  aliased_scratch.address=fixtures[i].address;
  aliased_scratch.capacity=fixtures[i].capacity;
  assert(zynum_native_generalized_symmetric_eigen_f64_v1(context,2,h,4,2,s,4,2,eigenvalues,2,coefficients,64,2,&control.report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  aliased_scratch.address=NULL;
  assert(control.report.outcome==ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE);
  assert(control.report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
  assert(control.report.native.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
  assert(aliased_scratch.allocations==i+1&&aliased_scratch.releases==i+1);
  assert(eigenvalues[0]==7&&eigenvalues[1]==7);
  assert(memcmp(saved_coefficients,coefficients,sizeof coefficients)==0);
  for(size_t j=0;j<sizeof control.tail;++j)assert(control.tail[j]==0x5a);
 }
 printf("native generalized eigen rejected aliased scratch and released each lease\n");
}

static void periodic_solve_cases(void *context,double *rhs,double *solution,double *workspace);
static void laplacian_runtime_cases(void);
static void spectral_runtime_cases(void);
#include "native_gemm_c128_tn.inc"
#include "native_hermitian_eigen.inc"
int main(int argc,char **argv) {
 /* Forked failure probes must not flush inherited copies of earlier summaries. */
 assert(setvbuf(stdout,NULL,_IONBF,0)==0);
 panel_false_rejection_death_cases();
 row_tn_death_cases();
 ordered_row_tn_death_cases();
 complex_death_cases();
 c128_tn_death_cases();
 hermitian_eigen_death_cases();
 tn_death_cases();
 laplacian_death_cases();
 periodic_solve_death_cases();
 generalized_eigen_death_cases();
 f64_summary_cases();
 gemm_fn call_gemm=zynum_native_gemm_f64_nn_v1;
#ifdef ZYNUM_NATIVE_DSO_CLIENT_TESTS
 assert(argc==3);void *clients[2];
 for(int i=0;i<2;++i){clients[i]=dlopen(argv[i+1],RTLD_NOW|RTLD_LOCAL);if(!clients[i]){fprintf(stderr,"%s\n",dlerror());return 2;}
  const void *(*core_id)(void)=dlsym(clients[i],"zynum_client_core_identity");
  const void *(*execution_id)(void)=dlsym(clients[i],"zynum_client_execution_identity");
  assert(core_id&&execution_id);assert(core_id()==zynum_native_core_identity_v1());assert(execution_id()==zynum_native_execution_identity_v1());
 }
 call_gemm=(gemm_fn)dlsym(clients[0],"zynum_client_gemm");assert(call_gemm);
#else
 (void)argc;(void)argv;
#endif
 caller=pthread_self();
 heteris_rp_cpu_create_desc_v1 desc={0};desc.abi_version=1;desc.struct_size=sizeof desc;
 desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;
 desc.host_bytes_limit=1u<<20;desc.task_scratch_bytes_limit=1u<<16;
 heteris_rp_token runtime;assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 real_api=*provider.api;heteris_runtime_provider_api_v1 traced=real_api;traced.cpu_bulk_sync=traced_bulk;
 traced.scratch_allocate=alias_scratch_allocate;traced.scratch_release=alias_scratch_release;
#if defined(PANEL_TEST_FP_CONTROLS)
 traced.scratch_release=fp_scratch_release;
#endif
 provider.api=&traced;
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 heteris_rp_scratch_v1 contexts[2],matrices[3];
 for(int i=0;i<2;++i)allocate(provider.provider,req.bytes,req.alignment<16?16:req.alignment,&contexts[i]);
 for(int i=0;i<3;++i)allocate(provider.provider,128,8,&matrices[i]);
 double *a=matrices[0].data,*b=matrices[1].data,*c=matrices[2].data;
 const double av[4]={1,2,3,4},bv[4]={5,6,7,8},expected[4]={23.5,34.5,31.5,46.5};
 memcpy(a,av,sizeof av);memcpy(b,bv,sizeof bv);for(int i=0;i<4;++i)c[i]=1;
 zynum_native_policy_v1 policy={1,sizeof policy,1,0,{0,0}};zynum_native_report_v1 report;
 for(int i=0;i<2;++i)assert(zynum_native_context_init_v1(contexts[i].data,req.bytes,&provider,&policy,&report)==ZYNUM_NATIVE_OK);
 complex_gemm_cases(contexts[1].data);
 const unsigned c128_tn_before=atomic_load(&bulk_calls);
 test_c128_tn(contexts[1].data);
 const unsigned c128_tn_submissions=atomic_load(&bulk_calls)-c128_tn_before;
 assert(c128_tn_submissions==4);
 const unsigned row_tn_before=atomic_load(&bulk_calls);
 row_tn_cases(contexts[1].data,zynum_native_gemm_f64_row_major_tn_v1);
 const unsigned row_tn_submissions=atomic_load(&bulk_calls)-row_tn_before;
 assert(row_tn_submissions==6);
 const unsigned ordered_row_tn_before=atomic_load(&bulk_calls);
 row_tn_cases(contexts[1].data,zynum_native_gemm_f64_row_major_tn_ordered_v1);
 const unsigned ordered_row_tn_submissions=atomic_load(&bulk_calls)-ordered_row_tn_before;
 assert(ordered_row_tn_submissions==4);
 generalized_eigen_scratch_alias_cases(contexts[1].data,req.bytes);
 generalized_eigen_cases(contexts[1].data);
 generalized_eigen_ql_cases(contexts[1].data);
 const unsigned parallel_ql_before=atomic_load(&bulk_calls);
 generalized_eigen_ql_parallel_cases(contexts[1].data);
 const unsigned parallel_ql_submissions=atomic_load(&bulk_calls)-parallel_ql_before;
#if defined(PANEL_TEST_FP_CONTROLS)
 assert(parallel_ql_submissions==18);
#else
 assert(parallel_ql_submissions==12);
#endif
 hermitian_eigen_cases(contexts[1].data);
 const unsigned boundary_before=atomic_load(&bulk_calls);
 uint64_t used=0;
 for(int i=0;i<2;++i)used+=contexts[i].accounted_bytes;
 for(int i=0;i<3;++i)used+=matrices[i].accounted_bytes;
 column_tn_boundary_cases(provider.provider,contexts[1].data,desc.host_bytes_limit,used);
 const unsigned column_tn_boundary_submissions=atomic_load(&bulk_calls)-boundary_before;
 assert(column_tn_boundary_submissions==22);
 assert(real_api.provider_release(provider.provider)==HETERIS_OK);memset(&provider,0,sizeof provider);memset(&traced,0,sizeof traced);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_BUSY);
 assert(call_gemm(contexts[0].data,2,2,2,1,a,4,2,b,4,2,0.5,c,4,2,&report)==ZYNUM_NATIVE_OK);equals(c,expected,4);
 assert(report.output_state==1&&report.submission_state==2&&report.callbacks_completed>0&&report.callbacks_started==report.callbacks_completed);
 unsigned submitted=atomic_load(&bulk_calls);double saved[4];memcpy(saved,c,sizeof saved);
 assert(call_gemm(contexts[0].data,UINT64_MAX,2,2,1,a,4,2,b,4,2,0,c,4,2,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(call_gemm(contexts[0].data,2,2,2,1,a,3,2,b,4,2,0,c,4,2,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(call_gemm(contexts[0].data,2,2,2,1,NULL,4,2,b,4,2,0,c,4,2,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(call_gemm(contexts[0].data,2,2,2,1,(const double*)((uintptr_t)a+1),4,2,b,4,2,0,c,4,2,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(call_gemm(contexts[0].data,2,2,2,1,(const double*)(UINTPTR_MAX-7),4,2,b,4,2,0,c,4,2,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(call_gemm(contexts[0].data,2,2,2,1,a,4,2,b,4,2,0,a,4,2,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(call_gemm(contexts[0].data,2,2,2,1,a,4,2,b,4,2,0,c,4,2,(zynum_native_report_v1*)c)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 equals(c,saved,4);assert(atomic_load(&bulk_calls)==submitted);
 for(int i=0;i<4;++i)a[i]=b[i]=NAN;
 assert(call_gemm(contexts[0].data,2,2,2,0,a,4,2,b,4,2,2,c,4,2,&report)==ZYNUM_NATIVE_OK);
 for(int i=0;i<4;++i)assert(c[i]==saved[i]*2);
 assert(call_gemm(contexts[0].data,2,2,0,1,NULL,0,0,NULL,0,0,0.5,c,4,2,&report)==ZYNUM_NATIVE_OK);equals(c,saved,4);
 submitted=atomic_load(&bulk_calls);
 assert(call_gemm(contexts[0].data,0,2,0,1,NULL,0,0,NULL,0,0,0,NULL,0,0,&report)==ZYNUM_NATIVE_OK&&report.output_state==0);
 assert(atomic_load(&bulk_calls)==submitted);
 assert(zynum_native_context_request_close_v1(contexts[0].data,&report)==ZYNUM_NATIVE_OK);
 assert(call_gemm(contexts[0].data,2,2,0,1,NULL,0,0,NULL,0,0,1,c,4,2,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(zynum_native_context_progress_close_v1(contexts[0].data,&report)==ZYNUM_NATIVE_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_BUSY);
#ifdef ZYNUM_NATIVE_DSO_CLIENT_TESTS
 call_gemm=(gemm_fn)dlsym(clients[1],"zynum_client_gemm");assert(call_gemm);
#endif
 assert(call_gemm(contexts[1].data,2,2,0,1,NULL,0,0,NULL,0,0,1,c,4,2,&report)==ZYNUM_NATIVE_OK);equals(c,saved,4);
 /* Rectangular physical A(k,m), padded buffers and a terminal C-only report. */
 for(int i=0;i<16;++i)a[i]=b[i]=c[i]=77;
 a[0]=1;a[1]=2;a[2]=3;a[5]=4;a[6]=5;a[7]=6;
 b[0]=7;b[1]=8;b[2]=9;b[4]=10;b[5]=11;b[6]=12;
 c[0]=c[1]=c[3]=c[4]=1;
 submitted=atomic_load(&bulk_calls);double tn_saved[6];memcpy(tn_saved,c,sizeof tn_saved);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,7,5,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,0,a,8,2,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,UINT64_MAX,2,3,1,a,8,5,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,NULL,8,5,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,(const double*)((uintptr_t)a+1),8,5,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,(const double*)(UINTPTR_MAX-7),8,5,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,8,5,b,7,4,0.5,a,8,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,8,5,b,7,4,0.5,b,7,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,8,5,b,7,4,0.5,c,6,3,(zynum_native_report_v1*)c)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,INFINITY,a,8,5,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,8,5,b,7,4,NAN,c,6,3,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,UINT64_MAX,5,b,7,4,0,c,6,3,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,8,5,b,7,4,0,c,6,3,(zynum_native_report_v1*)a)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,1,1,0,1,NULL,0,0,NULL,0,0,0,(double*)contexts[1].data,1,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,0,2,3,1,NULL,0,3,b,6,4,0,NULL,0,0,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 equals(c,tn_saved,6);assert(atomic_load(&bulk_calls)==submitted);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,0,2,0,1,NULL,0,0,NULL,0,0,0,NULL,0,0,&report)==ZYNUM_NATIVE_OK);
 assert(report.output_state==0&&atomic_load(&bulk_calls)==submitted);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,8,5,b,7,4,0.5,c,6,3,&report)==ZYNUM_NATIVE_OK);
 const double tn_expected[6]={50.5,122.5,77,68.5,167.5,77};equals(c,tn_expected,6);
 assert(report.output_state==1&&report.submission_state==2&&report.callbacks_completed==2&&report.callbacks_started==2);
 assert(report.reserved[0]==0&&report.reserved[1]==0&&atomic_load(&bulk_calls)==submitted+1);
 assert(zynum_native_context_request_close_v1(contexts[1].data,&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,0,2,0,1,NULL,0,0,NULL,0,0,0,NULL,0,0,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(zynum_native_gemm_f64_tn_v1(contexts[1].data,2,2,3,1,a,7,5,b,7,4,0,c,6,3,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 hermitian_eigen_closed_case(contexts[1].data);
 assert(zynum_native_context_progress_close_v1(contexts[1].data,&report)==ZYNUM_NATIVE_OK);
 /* New product paths and their independent submission counts are above. */
 const unsigned expected_bulk=9+row_tn_submissions+ordered_row_tn_submissions+c128_tn_submissions+column_tn_boundary_submissions+parallel_ql_submissions;
 assert(atomic_load(&bulk_calls)==expected_bulk&&atomic_load(&callback_calls)>=expected_bulk&&atomic_load(&caller_callbacks)==0);
 for(int i=0;i<3;++i)assert(real_api.scratch_release(matrices[i].lease)==HETERIS_OK);
 for(int i=0;i<2;++i)assert(real_api.scratch_release(contexts[i].lease)==HETERIS_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_OK);
#ifdef ZYNUM_NATIVE_DSO_CLIENT_TESTS
 for(int i=0;i<2;++i)assert(dlclose(clients[i])==0);
#endif
 laplacian_runtime_cases();
 spectral_runtime_cases();
 ordered_row_tn_budget_cases();
 line_products_partition_cases();
 gemm_worker_case(1);
 gemm_worker_case(0);
 generalized_eigen_ql_replay_cases();
 printf("native Runtime C consumer passed; bulk=%u callbacks=%u caller_callbacks=%u\n",atomic_load(&bulk_calls),atomic_load(&callback_calls),atomic_load(&caller_callbacks));return 0;
}

/* Defensive numeric range cases below do not attest live double objects at
   fabricated/control addresses. No such address is dereferenced by the API. */
/* Substitute an address while retaining the original real-Runtime lease.
   The entire returned region must be checked before task/control writes. */
static void grid_scratch_alias_cases(void *context,uint64_t context_capacity) {
 _Alignas(64) double x[128],y[128],w[128];
 _Alignas(64) struct {zynum_native_report_v1 value;unsigned char tail[512];} stencil_report;
 _Alignas(64) struct {zynum_native_periodic_neg_laplacian_report_v1 value;unsigned char tail[512];} solve_report;
 _Alignas(64) struct {zynum_native_periodic_neg_laplacian_problem_v1 value;unsigned char tail[512];} problem={
  .value={1,sizeof(zynum_native_periodic_neg_laplacian_problem_v1),{1,2,2},{2,3,4},4,0,1e-12,0,{0,0}}
 };
 for(unsigned i=0;i<128;++i){x[i]=i<2?12:-12;y[i]=7;w[i]=991;}
 double saved_x[128],saved_y[128];memcpy(saved_x,x,sizeof x);memcpy(saved_y,y,sizeof y);
 const struct {void *address;uint64_t capacity;} aliases[]={
  {x,sizeof x},{y,sizeof y},{x+16,sizeof x-16*sizeof(double)},
  {y+16,sizeof y-16*sizeof(double)},{context,context_capacity},
  {&stencil_report,sizeof stencil_report},
 };
 const unsigned begin=atomic_load(&bulk_calls),allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
 for(unsigned i=0;i<sizeof aliases/sizeof aliases[0];++i){
  memset(stencil_report.tail,0x5a,sizeof stencil_report.tail);
  aliased_scratch.address=aliases[i].address;aliased_scratch.capacity=aliases[i].capacity;
  const zynum_native_status status=zynum_native_laplacian_periodic_3d_f64_v1(
   context,1,2,2,x,128,y,128,2,3,4,&stencil_report.value);
  aliased_scratch.address=NULL;
  assert(status==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  assert(stencil_report.value.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
  assert(stencil_report.value.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
  assert(stencil_report.value.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(memcmp(x,saved_x,sizeof x)==0&&memcmp(y,saved_y,sizeof y)==0);
  for(unsigned k=0;k<sizeof stencil_report.tail;++k)assert(stencil_report.tail[k]==0x5a);
  assert(aliased_scratch.allocations==allocations+i+1&&aliased_scratch.releases==releases+i+1);
  assert(atomic_load(&bulk_calls)==begin);
 }
 const unsigned solve_alloc=aliased_scratch.allocations,solve_release=aliased_scratch.releases;
 const struct {void *address;uint64_t capacity;} solve_aliases[]={
  {x+16,sizeof x-16*sizeof(double)},{y+16,sizeof y-16*sizeof(double)},
  {w,sizeof w},{w+64,sizeof w-64*sizeof(double)},
  {context,context_capacity},{&problem,sizeof problem},{&solve_report,sizeof solve_report},
 };
 const zynum_native_periodic_neg_laplacian_problem_v1 saved_problem=problem.value;
 for(unsigned i=0;i<sizeof solve_aliases/sizeof solve_aliases[0];++i){
  memset(solve_report.tail,0x5a,sizeof solve_report.tail);
  aliased_scratch.address=solve_aliases[i].address;aliased_scratch.capacity=solve_aliases[i].capacity;
  const zynum_native_status status=zynum_native_periodic_neg_laplacian_solve_f64_v1(
   context,&problem.value,x,128,y,128,w,128,&solve_report.value);
  aliased_scratch.address=NULL;
  assert(status==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  assert(solve_report.value.native.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
  assert(solve_report.value.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
  assert(solve_report.value.native.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(memcmp(x,saved_x,sizeof x)==0&&memcmp(y,saved_y,sizeof y)==0);
  assert(memcmp(&problem.value,&saved_problem,sizeof saved_problem)==0);
  for(unsigned k=0;k<sizeof solve_report.tail;++k)assert(solve_report.tail[k]==0x5a);
  for(unsigned k=48;k<128;++k)assert(w[k]==991);
  assert(aliased_scratch.allocations==solve_alloc+i+1&&aliased_scratch.releases==solve_release+i+1);
  assert(atomic_load(&bulk_calls)==begin);
 }
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context,1,2,2,x,128,y,128,2,3,4,&stencil_report.value)==ZYNUM_NATIVE_OK);
 assert(atomic_load(&bulk_calls)==begin+1);
 printf("native Laplacian and Poisson scratch overlap rejection passed\n");
}

static void laplacian_runtime_cases(void) {
 caller=pthread_self();
 heteris_rp_cpu_create_desc_v1 desc={0};desc.abi_version=1;desc.struct_size=sizeof desc;
 desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;desc.host_bytes_limit=1u<<20;
 heteris_rp_token runtime;assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 real_api=*provider.api;heteris_runtime_provider_api_v1 proxy=real_api;proxy.cpu_bulk_sync=traced_bulk;proxy.scratch_allocate=alias_scratch_allocate;proxy.scratch_release=alias_scratch_release;provider.api=&proxy;
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 heteris_rp_scratch_v1 context,data[3];allocate(provider.provider,req.bytes+512,req.alignment,&context);
 for(unsigned i=0;i<2;++i)allocate(provider.provider,64,8,&data[i]);
 allocate(provider.provider,73*sizeof(double),_Alignof(double),&data[2]);
 double *x=data[0].data,*y=data[1].data;
 for(unsigned i=0;i<8;++i){x[i]=i<6?(double)i:991;y[i]=773;}
 zynum_native_policy_v1 policy={1,sizeof policy,1,2,{0,0}};zynum_native_report_v1 report,sentinel;
 assert(zynum_native_context_init_v1(context.data,req.bytes,&provider,&policy,&report)==ZYNUM_NATIVE_OK);
 assert(real_api.provider_release(provider.provider)==HETERIS_OK);memset(&provider,0,sizeof provider);
 grid_scratch_alias_cases(context.data,req.bytes+512);
 periodic_solve_cases(context.data,x,y,data[2].data);
 for(unsigned i=0;i<8;++i){x[i]=i<6?(double)i:991;y[i]=773;}
 unsigned before=atomic_load(&bulk_calls);
 memset(&report,0x5a,sizeof report);sentinel=report;
 assert(zynum_native_laplacian_periodic_3d_f64_v1(NULL,1,2,3,x,8,y,8,2,3,4,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&sentinel,sizeof report)==0);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,1,2,3,x,8,y,8,2,3,4,NULL)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&sentinel,sizeof report)==0);
 assert(zynum_native_laplacian_periodic_3d_f64_v1((void*)((uintptr_t)context.data+1),1,2,3,x,8,y,8,2,3,4,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&sentinel,sizeof report)==0);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,x,UINT64_MAX,y,8,2,3,4,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&sentinel,sizeof report)==0);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,(const double*)(UINTPTR_MAX-7),2,y,8,2,3,4,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&sentinel,sizeof report)==0);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,(const double*)&report,sizeof report/sizeof(double),y,8,2,3,4,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&sentinel,sizeof report)==0);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,(const double*)context.data,1,y,8,2,3,4,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&sentinel,sizeof report)==0);
 unsigned char context_prefix[sizeof report];size_t prefix_bytes=req.bytes<sizeof context_prefix?(size_t)req.bytes:sizeof context_prefix;memcpy(context_prefix,context.data,prefix_bytes);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,NULL,0,NULL,0,2,3,4,(zynum_native_report_v1*)context.data)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(context_prefix,context.data,prefix_bytes)==0);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,UINT64_MAX,2,1,x,8,y,8,NAN,3,4,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,UINT64_MAX,1,1,x,8,y,8,2,3,4,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,NULL,1,y,8,2,3,4,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,(const double*)((uintptr_t)x+1),0,y,8,2,3,4,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,1,2,3,x,5,y,8,NAN,3,4,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,1,2,3,x,8,y,5,2,3,4,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 const double invalid_h[5]={0,-0.0,-1,NAN,INFINITY};
 for(unsigned axis=0;axis<3;++axis)for(unsigned i=0;i<5;++i){
  double h[3]={2,3,4};h[axis]=invalid_h[i];
  assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,x,8,y,8,h[0],h[1],h[2],&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 }
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,x,8,x+7,1,2,3,4,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(atomic_load(&bulk_calls)==before);
 for(unsigned i=0;i<8;++i)assert(y[i]==773);
 for(unsigned mask=0;mask<7;++mask){
  assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,mask&1?1:0,mask&2?1:0,mask&4?1:0,NULL,0,NULL,0,2,3,4,&report)==ZYNUM_NATIVE_OK);
  assert(report.output_state==0&&report.submission_state==0&&report.callbacks_started==0&&report.callbacks_completed==0);
 }
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,UINT64_MAX,0,UINT64_MAX,NULL,0,NULL,0,2,3,4,&report)==ZYNUM_NATIVE_OK);
 assert(atomic_load(&bulk_calls)==before);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,1,2,3,x,8,y,8,2,3,4,&report)==ZYNUM_NATIVE_OK);
 const double expected[6]={30,18,6,-6,-18,-30};equals(y,expected,6);
 assert(y[6]==773&&y[7]==773&&x[6]==991&&x[7]==991);
 assert(report.output_state==1&&report.submission_state==2&&report.callbacks_started==report.callbacks_completed&&report.callbacks_completed>0);
 assert(report.reserved[0]==0&&report.reserved[1]==0&&atomic_load(&bulk_calls)==before+1);
 x[0]=INFINITY;
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,1,1,1,x,8,y,8,2,3,4,&report)==ZYNUM_NATIVE_OK);
 assert(isnan(y[0])&&report.output_state==1&&atomic_load(&bulk_calls)==before+2);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_BUSY);
 assert(zynum_native_context_request_close_v1(context.data,&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,NULL,0,NULL,0,-1,3,4,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_laplacian_periodic_3d_f64_v1(context.data,0,1,1,NULL,0,NULL,0,2,3,4,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING);
 const zynum_native_periodic_neg_laplacian_problem_v1 problem={1,sizeof problem,{1,1,1},{2,3,4},0,0,0,0,{0,0}};
 zynum_native_periodic_neg_laplacian_report_v1 solve_report;
 x[0]=0;
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context.data,&problem,x,8,y,8,data[2].data,73,&solve_report)==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(solve_report.phase==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_ADMISSION&&solve_report.stop_reason==0);
 assert(solve_report.valid_flags==0&&solve_report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(zynum_native_context_progress_close_v1(context.data,&report)==ZYNUM_NATIVE_OK);
 for(unsigned i=0;i<3;++i)assert(real_api.scratch_release(data[i].lease)==HETERIS_OK);
 assert(real_api.scratch_release(context.lease)==HETERIS_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_OK);
 printf("native periodic Laplacian C validation and direct output cases passed\n");
}


static void periodic_solve_cases(void *context,double *rhs,double *solution,double *workspace) {
 zynum_native_periodic_neg_laplacian_problem_v1 problem={1,sizeof problem,{2,1,3},{2,3,4},4,0,1e-12,0,{0,0}};
 zynum_native_periodic_neg_laplacian_requirements_v1 sizes,saved_sizes;
 memset(&sizes,0xa5,sizeof sizes);saved_sizes=sizes;
 assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&problem,(zynum_native_periodic_neg_laplacian_requirements_v1*)&problem)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 problem.reserved[1]=1;
 assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&problem,&sizes)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 problem.reserved[1]=0;
 problem.shape[1]=0;
 assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&problem,&sizes)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 problem.shape[1]=1;
 problem.shape[0]=UINT64_MAX;
 assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&problem,&sizes)==ZYNUM_NATIVE_OVERFLOW);
 problem.shape[0]=UINT64_MAX/96+1;problem.shape[2]=1;
 assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&problem,&sizes)==ZYNUM_NATIVE_OVERFLOW);
 assert(memcmp(&sizes,&saved_sizes,sizeof sizes)==0);
 problem.shape[0]=2;problem.shape[2]=3;
 assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&problem,&sizes)==ZYNUM_NATIVE_OK);
 assert(sizes.abi_version==1&&sizes.struct_size==sizeof sizes&&sizes.points==6&&sizes.workspace_elements==72);
 assert(sizes.workspace_bytes==576&&sizes.workspace_alignment==_Alignof(double)&&sizes.reserved[0]==0&&sizes.reserved[1]==0);
 for(size_t i=0;i<8;++i){rhs[i]=i<3?8:i<6?-8:991;solution[i]=773;}
 workspace[72]=881;
 zynum_native_periodic_neg_laplacian_report_v1 report,saved;
 memset(&report,0x5a,sizeof report);saved=report;
 const unsigned before=atomic_load(&bulk_calls);
 struct {
  zynum_native_periodic_neg_laplacian_problem_v1 problem;
  union {
   zynum_native_periodic_neg_laplacian_requirements_v1 requirements;
   zynum_native_periodic_neg_laplacian_report_v1 report;
  } tail;
 } extended;
 memset(&extended,0x5a,sizeof extended);
 extended.problem=problem;
 extended.problem.struct_size=sizeof extended;
 unsigned char saved_extended[sizeof extended];
 memcpy(saved_extended,&extended,sizeof extended);
 assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&extended.problem,&extended.tail.requirements)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&extended.problem,rhs,8,solution,8,workspace,73,&extended.tail.report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&extended,saved_extended,sizeof extended)==0);
 saved_sizes=sizes;
 const uint32_t invalid_sizes[2]={sizeof problem-1,sizeof problem+1};
 for(size_t i=0;i<2;++i){
  problem.struct_size=invalid_sizes[i];
  assert(zynum_native_periodic_neg_laplacian_query_f64_v1(&problem,&sizes)==ZYNUM_NATIVE_INVALID_ARGUMENT);
  assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,73,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
  assert(memcmp(&sizes,&saved_sizes,sizeof sizes)==0&&memcmp(&report,&saved,sizeof report)==0);
 }
 problem.struct_size=sizeof problem;
 assert(atomic_load(&bulk_calls)==before);
 for(size_t i=0;i<8;++i)assert(solution[i]==773);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,UINT64_MAX,solution,8,workspace,73,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,(const double*)(UINTPTR_MAX-7),2,solution,8,workspace,73,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,(const double*)context,6,solution,8,workspace,73,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,(double*)&problem,73,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,(double*)&report,73,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,73,(zynum_native_periodic_neg_laplacian_report_v1*)((uintptr_t)&report+1))==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&saved,sizeof report)==0);
 /* The solution prefix fits inside this local array, but its first element
    lies in the RHS's declared tail, outside the RHS's six used values. */
 double overlapping[14]={0};
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,overlapping,8,overlapping+7,7,workspace,73,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(memcmp(&report,&saved,sizeof report)==0);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,71,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 assert(report.phase==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_PREFLIGHT&&report.valid_flags==0);
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,(const double*)((uintptr_t)rhs+1),6,solution,8,workspace,73,&report)==ZYNUM_NATIVE_VIEW_INVALID);
 rhs[0]=NAN;
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,73,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(report.phase==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_PREFLIGHT&&report.stop_reason==0&&report.valid_flags==0);
 rhs[0]=8;
 problem.max_iterations=0;
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,73,&report)==ZYNUM_NATIVE_OK);
 assert(report.phase==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_ITERATION);
 assert(report.stop_reason==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_ITERATION_LIMIT);
 assert(report.valid_flags==(ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_RHS_VALID|ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_SOLVER_VALID));
 assert(report.iterations==0&&report.solver_actions==0&&report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(atomic_load(&bulk_calls)==before);
 for(size_t i=0;i<8;++i)assert(solution[i]==773);
 for(size_t i=0;i<6;++i)rhs[i]=2;
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,73,&report)==ZYNUM_NATIVE_OK);
 assert(report.phase==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_FINAL_VERIFICATION);
 assert(report.stop_reason==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_FINAL_RESIDUAL_REJECTED&&report.valid_flags==7);
 assert(report.rhs_mean==2&&report.projected_rhs_l2==0&&report.residual_l2==report.rhs_l2&&report.rhs_l2>4);
 assert(report.native.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&atomic_load(&bulk_calls)==before+1);
 for(size_t i=0;i<8;++i)assert(solution[i]==773);
 for(size_t i=0;i<6;++i)rhs[i]=i<3?8:-8;
 problem.max_iterations=4;
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,73,&report)==ZYNUM_NATIVE_OK);
 assert(report.abi_version==1&&report.struct_size==sizeof report&&report.native.abi_version==1&&report.native.struct_size==sizeof report.native);
 assert(report.reserved0==0&&report.reserved[0]==0&&report.reserved[1]==0);
 assert(report.phase==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_PUBLISHED&&report.valid_flags==7);
 assert(report.stop_reason==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_CONVERGED&&report.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(report.native.callbacks_completed==2&&report.solver_actions==2&&atomic_load(&bulk_calls)==before+4);
 assert(report.residual_l2<1e-12&&fabs(report.solution_mean)<1e-15);
 const double expected[8]={1,1,1,-1,-1,-1,773,773};equals(solution,expected,8);
 for(size_t i=0;i<8;++i)assert(rhs[i]==(i<3?8:i<6?-8:991));
 assert(workspace[72]==881);
 const double retained=solution[1];
 problem.shape[0]=1;problem.shape[2]=1;problem.max_iterations=0;rhs[0]=0;
 assert(zynum_native_periodic_neg_laplacian_solve_f64_v1(context,&problem,rhs,8,solution,8,workspace,73,&report)==ZYNUM_NATIVE_OK);
 assert(report.stop_reason==ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_CONVERGED&&report.native.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(report.native.callbacks_completed==1&&report.solver_actions==0&&report.residual_l2==0&&solution[0]==0&&solution[1]==retained);
 printf("native projected periodic solve C validation, stopping and publication cases passed\n");
}

static void f64_summary_cases(void) {
 const double exact[4]={0x1p100,1,-0x1p100,NAN};
 zynum_native_f64_sum_summary_report_v1 report,saved;
 memset(&report,0x5a,sizeof report);saved=report;
 assert(zynum_native_f64_sum_summary_v1(exact,4,0,1,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_f64_sum_summary_v1(NULL,4,3,1,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_f64_sum_summary_v1(exact,4,3,1,1,NULL)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_f64_sum_summary_v1(exact,4,3,-0.0,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_f64_sum_summary_v1(exact,4,4,1,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_f64_sum_summary_v1(exact,UINT64_MAX,3,1,1,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(zynum_native_f64_sum_summary_v1(exact,4,3,0,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_f64_sum_summary_v1(exact,4,3,0x1p1023,1,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(memcmp(&report,&saved,sizeof report)==0);
 union {
  double backing[2+sizeof report/sizeof(double)];
  struct { double prefix[2];zynum_native_f64_sum_summary_report_v1 output; } control;
 } alias={0};
 assert(zynum_native_f64_sum_summary_v1(alias.backing,sizeof alias.backing/sizeof(double),2,1,1,&alias.control.output)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(alias.control.output.abi_version==0);
 assert(zynum_native_f64_sum_summary_v1(exact,4,3,0.5,0.5,&report)==ZYNUM_NATIVE_OK);
 assert(report.abi_version==1&&report.struct_size==sizeof report&&report.count==3&&report.sum_sign==1);
 assert(report.flags==(ZYNUM_NATIVE_F64_SUM_QUANTIZATION_ZERO_INTERIOR|ZYNUM_NATIVE_F64_SUM_SCALED_ABS_WITHIN_LIMIT));
 assert(report.scaled_sum_lower==0.5&&report.scaled_sum_upper==0.5&&report.maximum_absolute==0x1p100);
 assert(report.mean_lower==1.0/3.0&&report.mean_upper==nextafter(1.0/3.0,INFINITY));
 assert(report.reserved[0]==0&&report.reserved[1]==0);
 const double negative_zero[1]={-0.0};
 assert(zynum_native_f64_sum_summary_v1(negative_zero,1,1,1,-0.0,&report)==ZYNUM_NATIVE_OK);
 assert(report.sum_sign==0&&report.flags==7&&report.mean_lower==0&&!signbit(report.mean_lower));
 printf("native F64 exact summary C validation and bound cases passed\n");
}


/* Spectral cases use the actual formal provider for Context, passive guard,
   payload and workspace storage. Invalid numeric-address probes return before
   dereference and do not attest provenance/lifetime of fabricated objects. */
struct spectral_case;
struct spectral_state {
 unsigned calls,fail_at,nan_at,close_at,reenter,nested,child;
 int32_t code;
 void *guard,*nested_guard,*expected_context;uint64_t guard_bytes;
 double *work,*nested_work;
 zynum_native_report_v1 child_report;
 int32_t child_status;
 unsigned close_busy,after_child,hold;
 _Atomic unsigned hold_entered,hold_release;
};
static int32_t spectral_identity(void *raw,void *context,uint64_t n,uint64_t w,const double *x,uint64_t xb,uint64_t ldx,double *y,uint64_t yb,uint64_t ldy) {
 (void)raw;(void)context;assert(ldx==n&&ldy==n&&xb==n*w&&yb==n*w);
 if(n==0||w==0){assert(x==NULL&&y==NULL&&xb==0&&yb==0);return 0;}
 for(uint64_t j=0;j<w;++j)for(uint64_t i=0;i<n;++i)y[j*ldy+i]=x[j*ldx+i];
 return 0;
}
static int32_t spectral_apply(void *raw,void *context,uint64_t n,uint64_t w,const double *x,uint64_t xb,uint64_t ldx,double *y,uint64_t yb,uint64_t ldy) {
 struct spectral_state *state=raw;++state->calls;assert(context==state->expected_context);
 assert(ldx==n&&ldy==n&&xb==n*w&&yb==n*w);
 if(state->hold){atomic_store_explicit(&state->hold_entered,1,memory_order_release);while(!atomic_load_explicit(&state->hold_release,memory_order_acquire)){} }
 if(state->reenter){
  zynum_native_spectral_report_v1 nested_report;const double c0=1;double nested_output=773;
  assert(zynum_native_chebyshev_series_f64_v1(context,spectral_identity,NULL,0,0,0,NULL,0,UINT64_MAX,&c0,1,1,-1,1,&nested_output,1,UINT64_MAX,state->work,0,state->guard,state->guard_bytes,&nested_report)==ZYNUM_NATIVE_SPECTRAL_BUSY);
  assert(nested_report.phase==0&&nested_report.admission_attempted==0&&nested_report.callback_returned==0&&nested_output==773);
 }
 if(state->nested){
  zynum_native_spectral_report_v1 nested_report;const double c0=2,input=3;double output=773;
  assert(zynum_native_chebyshev_series_f64_v1(context,spectral_identity,NULL,0,1,1,&input,1,1,&c0,1,1,-1,1,&output,1,1,state->nested_work,4,state->nested_guard,state->guard_bytes,&nested_report)==ZYNUM_NATIVE_SPECTRAL_OK);
  assert(output==6&&nested_report.admission_succeeded==1&&nested_report.callbacks_returned==0);
 }
 if(!state->after_child&&state->close_at==state->calls){
  assert(zynum_native_context_request_close_v1(context,&state->child_report)==ZYNUM_NATIVE_OK);
  assert(zynum_native_context_progress_close_v1(context,&state->child_report)==ZYNUM_NATIVE_BUSY);
  state->close_busy=1;
 }
 if(state->child){
  const double factor=1;
  state->child_status=zynum_native_gemm_f64_nn_v1(context,n,w,1,1,x,xb,ldx,&factor,1,1,0,y,yb,ldy,&state->child_report);
  if(state->after_child&&state->child_status==ZYNUM_NATIVE_OK&&state->close_at==state->calls){
   assert(zynum_native_context_request_close_v1(context,&state->child_report)==ZYNUM_NATIVE_OK);
   assert(zynum_native_context_progress_close_v1(context,&state->child_report)==ZYNUM_NATIVE_BUSY);state->close_busy=1;
  }
  return state->child_status;
 }
 if(state->calls==state->fail_at)return state->code;
 if(n==0||w==0){assert(x==NULL&&y==NULL&&xb==0&&yb==0);return 0;}
 for(uint64_t j=0;j<w;++j)for(uint64_t i=0;i<n;++i)y[j*ldy+i]=x[j*ldx+i];
 if(state->calls==state->nan_at)y[0]=NAN;
 return 0;
}
struct spectral_case {
 void *context,*guard;uint64_t guard_bytes;
 struct spectral_state *state;
 uint64_t n,w,q,xb,ldx,cb,yb,ldy,wb;
 const double *x,*coeff;double *y,*work;
 double lower,upper;
 zynum_native_spectral_apply_f64_v1 apply;
};
static int32_t spectral_series(struct spectral_case *a,zynum_native_spectral_report_v1 *report) {
 return zynum_native_chebyshev_series_f64_v1(a->context,a->apply,a->state,a->state?sizeof *a->state:0,a->n,a->w,a->x,a->xb,a->ldx,a->coeff,a->cb,a->q,a->lower,a->upper,a->y,a->yb,a->ldy,a->work,a->wb,a->guard,a->guard_bytes,report);
}
static int32_t spectral_moments(struct spectral_case *a,zynum_native_spectral_report_v1 *report) {
 return zynum_native_chebyshev_moments_f64_v1(a->context,a->apply,a->state,a->state?sizeof *a->state:0,a->n,a->w,a->x,a->xb,a->ldx,a->q,a->lower,a->upper,a->y,a->yb,a->ldy,a->work,a->wb,a->guard,a->guard_bytes,report);
}
static void spectral_bad(struct spectral_case *a,int32_t expected) {
 zynum_native_spectral_report_v1 report,saved;memset(&report,0x5a,sizeof report);saved=report;
 assert(spectral_series(a,&report)==expected);
 if(expected==ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL)assert(memcmp(&report,&saved,sizeof report)==0);
 else {
  assert(report.abi_version==1&&report.struct_size==sizeof report&&report.phase==ZYNUM_NATIVE_SPECTRAL_VALIDATION&&report.output_state==0);
  assert(report.admission_attempted==0&&report.admission_succeeded==0&&report.order_valid==0&&report.callback_returned==0&&report.callbacks_returned==0);
  assert(report.admission_status==0&&report.callback_status==0&&report.order==0&&report.callback_order==0&&report.reserved[0]==0&&report.reserved[1]==0);
 }
}
struct spectral_worker { struct spectral_case args; int32_t q1,q2; zynum_native_spectral_report_v1 report; pthread_t owner; };
static int32_t spectral_worker_run(void *raw,uint64_t begin,uint64_t end) {
 struct spectral_worker *w=raw;assert(begin==0&&end==1);assert(!pthread_equal(pthread_self(),w->owner));
 w->args.q=1;w->q1=spectral_series(&w->args,&w->report);
 w->args.q=2;w->args.state->child=1;w->q2=spectral_series(&w->args,&w->report);
 return 0;
}
struct spectral_thread {struct spectral_case args;zynum_native_spectral_report_v1 report;int32_t status;};
static void *spectral_thread_run(void *raw){struct spectral_thread *t=raw;t->status=spectral_series(&t->args,&t->report);return NULL;}
static void spectral_runtime_cases(void) {
 uint64_t gb=777,ga=777,required=777;
 assert(zynum_native_spectral_guard_query_v1(NULL,&ga)==ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL&&ga==777);
 assert(zynum_native_spectral_guard_query_v1(&gb,&gb)==ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL&&gb==777);
 assert(zynum_native_spectral_guard_query_v1(&gb,&ga)==ZYNUM_NATIVE_SPECTRAL_OK&&gb>0&&ga>0&&gb+16<=64);
 assert(zynum_native_spectral_workspace_elements_v1(0,1,1,1,&required)==ZYNUM_NATIVE_SPECTRAL_INVALID_ARGUMENT&&required==777);
 assert(zynum_native_spectral_workspace_elements_v1(1,1,1,0,&required)==ZYNUM_NATIVE_SPECTRAL_INVALID_ARGUMENT&&required==777);
 assert(zynum_native_spectral_workspace_elements_v1(1,0,UINT64_MAX,1,&required)==ZYNUM_NATIVE_SPECTRAL_OVERFLOW&&required==777);
 assert(zynum_native_spectral_workspace_elements_v1(1,UINT64_MAX,0,1,&required)==ZYNUM_NATIVE_SPECTRAL_OVERFLOW&&required==777);
 assert(zynum_native_spectral_workspace_elements_v1(2,0,0,UINT64_MAX,&required)==ZYNUM_NATIVE_SPECTRAL_OVERFLOW&&required==777);
 assert(zynum_native_spectral_workspace_elements_v1(1,3,2,3,&required)==ZYNUM_NATIVE_SPECTRAL_OK&&required==24);
 assert(zynum_native_spectral_workspace_elements_v1(2,3,2,3,&required)==ZYNUM_NATIVE_SPECTRAL_OK&&required==24);
 heteris_rp_cpu_create_desc_v1 desc={0};desc.abi_version=1;desc.struct_size=sizeof desc;desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;desc.host_bytes_limit=1u<<20;
 heteris_rp_token runtime;assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 heteris_runtime_provider_api_v1 api=*provider.api;
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 heteris_rp_scratch_v1 memory[8];
 assert(api.scratch_allocate(provider.provider,req.bytes,req.alignment,&memory[0])==HETERIS_OK);
 for(unsigned i=1;i<=2;++i)assert(api.scratch_allocate(provider.provider,gb+16,ga,&memory[i])==HETERIS_OK);
 for(unsigned i=3;i<8;++i)assert(api.scratch_allocate(provider.provider,128*sizeof(double),8,&memory[i])==HETERIS_OK);
 void *context=memory[0].data;double *x=memory[3].data,*co=memory[4].data,*y=memory[5].data,*work=memory[6].data,*nested_work=memory[7].data;
 unsigned char guard_before[64];
 for(unsigned i=1;i<=2;++i){
  memset(memory[i].data,0xa5,(size_t)gb+16);memcpy(guard_before,memory[i].data,(size_t)gb+16);
  assert(zynum_native_spectral_guard_init_v1(memory[i].data,gb-1)==ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
  assert(memcmp(guard_before,memory[i].data,(size_t)gb+16)==0);
  assert(zynum_native_spectral_guard_init_v1(memory[i].data,gb+16)==ZYNUM_NATIVE_SPECTRAL_OK);
  for(uint64_t k=gb;k<gb+16;++k)assert(((unsigned char*)memory[i].data)[k]==0xa5);
 }
 zynum_native_policy_v1 policy={1,sizeof policy,1,1,{0,0}};zynum_native_report_v1 child_report;
 assert(zynum_native_context_init_v1(context,req.bytes,&provider,&policy,&child_report)==ZYNUM_NATIVE_OK);
 assert(api.provider_release(provider.provider)==HETERIS_OK);
 for(unsigned i=0;i<128;++i){x[i]=NAN;co[i]=NAN;y[i]=773;work[i]=991;nested_work[i]=991;}
 x[0]=1;x[1]=2;x[4]=3;x[5]=4;co[0]=1;co[1]=2;co[2]=3;
 struct spectral_state state={0};state.expected_context=context;state.guard=memory[1].data;state.nested_guard=memory[2].data;state.guard_bytes=gb+16;state.work=work;state.nested_work=nested_work;
 const struct spectral_case base={context,memory[1].data,gb+16,&state,2,2,3,6,4,3,7,4,128,x,co,y,work,-1,1,spectral_apply};
 struct spectral_case a=base;zynum_native_spectral_report_v1 report;
 /* Strict preflight wins over logical overflow, invalid callback and BUSY. */
 a.context=NULL;a.q=UINT64_MAX;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 a=base;a.x=NULL;a.xb=1;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 a=base;a.xb=UINT64_MAX;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 a=base;a.x=(const double*)(UINTPTR_MAX-7);a.xb=2;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 a=base;a.x=(const double*)&state;a.xb=sizeof state/8;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 a=base;a.guard_bytes=gb-1;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 a=base;a.guard=(void*)((uintptr_t)memory[1].data+1);spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 a=base;a.guard_bytes=UINT64_MAX;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 memset(&report,0x5a,sizeof report);zynum_native_spectral_report_v1 saved_report=report;
 assert(zynum_native_chebyshev_series_f64_v1(context,spectral_apply,&state,0,2,2,x,6,4,co,3,3,-1,1,y,7,4,work,128,memory[1].data,gb+16,&report)==ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 assert(memcmp(&report,&saved_report,sizeof report)==0);
 a=base;a.apply=NULL;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_ARGUMENT);
 a=base;a.q=0;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_ARGUMENT);
 a=base;a.lower=NAN;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_ARGUMENT);
 a=base;a.upper=INFINITY;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_ARGUMENT);
 a=base;a.lower=1;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_INVALID_ARGUMENT);
 a=base;a.n=UINT64_MAX;a.w=0;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_OVERFLOW);
 a=base;a.n=0;a.w=UINT64_MAX;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_OVERFLOW);
 a=base;a.q=UINT64_MAX;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_OVERFLOW);
 a=base;a.ldx=UINT64_MAX;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_OVERFLOW);
 a=base;a.ldx=1;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_VIEW_INVALID);
 a=base;a.xb=5;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_VIEW_INVALID);
 a=base;a.yb=5;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_VIEW_INVALID);
 a=base;a.cb=2;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_VIEW_INVALID);
 a=base;a.wb=15;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_VIEW_INVALID);
 a=base;a.x=(const double*)((uintptr_t)x+1);spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_VIEW_INVALID);
 a=base;a.n=0;a.w=0;a.x=(const double*)((uintptr_t)x+1);a.xb=0;a.y=NULL;a.yb=0;a.work=NULL;a.wb=0;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_VIEW_INVALID);
 a=base;a.n=0;a.w=0;a.xb=128;a.work=x+127;a.wb=1;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_ALIASING);
 a=base;a.work=x;a.wb=128;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_ALIASING);
 a=base;a.y=(double*)co;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_ALIASING);
 co[0]=NAN;a=base;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_NONFINITE_INPUT);co[0]=1;
 x[0]=INFINITY;spectral_bad(&a,ZYNUM_NATIVE_SPECTRAL_NONFINITE_INPUT);x[0]=1;
 assert(state.calls==0);for(unsigned i=0;i<128;++i){assert(y[i]==773);assert(work[i]==991);}
 /* Identity H, [-1,1]: every T_k(H) is I; independent expected sum=6. */
 a=base;state.reenter=1;state.nested=1;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK);
 assert(y[0]==6&&y[1]==12&&y[4]==18&&y[5]==24&&y[2]==773&&y[3]==773&&y[6]==773);
 assert(state.calls==2&&report.phase==7&&report.order==2&&report.callback_order==2&&report.callbacks_returned==2&&report.callback_status==0&&report.output_state==1);
 state.calls=0;state.reenter=0;state.nested=0;
 assert(spectral_moments(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK);
 assert(y[0]==5&&y[1]==5&&y[2]==5&&y[4]==25&&y[5]==25&&y[6]==25&&y[3]==773&&y[7]==773);
 assert(state.calls==2&&report.phase==7&&report.output_state==1);
 for(unsigned i=18;i<128;++i)assert(work[i]==991);
 /* Staging permits partial X/output overlap and readonly coefficient/X sharing. */
 double saved_x[128];memcpy(saved_x,x,sizeof saved_x);a=base;a.y=x+1;a.yb=127;
 state.calls=0;assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK);
 assert(x[0]==1&&x[1]==6&&x[2]==12&&x[5]==18&&x[6]==24);memcpy(x,saved_x,sizeof saved_x);
 a=base;a.y=x;a.yb=128;state.calls=0;
 assert(spectral_moments(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK);
 assert(x[0]==5&&x[1]==5&&x[2]==5&&x[4]==25&&x[5]==25&&x[6]==25);memcpy(x,saved_x,sizeof saved_x);
 a=base;x[2]=3;a.coeff=x;state.calls=0;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK&&y[0]==6&&y[1]==12&&y[4]==18&&y[5]==24);
 memcpy(x,saved_x,sizeof saved_x);a=base;
 double saved_y[128];memcpy(saved_y,y,sizeof saved_y);
 const int32_t codes[]={INT32_MIN,-1,1,8,10,INT32_MAX};
 for(unsigned i=0;i<sizeof codes/sizeof codes[0];++i){
  state.calls=0;state.fail_at=2;state.code=codes[i];
  assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_CALLBACK_FAILURE);
  assert(report.phase==ZYNUM_NATIVE_SPECTRAL_APPLY&&report.order==2&&report.callback_order==2&&report.callback_status==codes[i]&&report.callbacks_returned==2&&report.admission_status==0&&report.output_state==0);
  assert(memcmp(saved_y,y,sizeof saved_y)==0);
 }
 state.calls=0;state.fail_at=0;state.nan_at=1;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_NUMERICAL_FAILURE);
 assert(report.phase==ZYNUM_NATIVE_SPECTRAL_RECURRENCE&&report.callback_returned==1&&report.callback_status==0&&report.callbacks_returned==1);
 assert(memcmp(saved_y,y,sizeof saved_y)==0);state.nan_at=0;
 a=base;a.n=1;a.w=1;a.xb=1;a.yb=1;a.ldx=UINT64_MAX;a.ldy=UINT64_MAX;a.q=1;
 state.calls=0;co[0]=2;x[0]=3;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK&&y[0]==6&&state.calls==0&&report.order_valid==1&&report.order==0&&report.callback_returned==0);
 x[0]=2;co[0]=0x1.fffffffffffffp1023;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_NUMERICAL_FAILURE&&report.phase==ZYNUM_NATIVE_SPECTRAL_INITIALIZE&&report.order==0&&report.callback_returned==0&&y[0]==6);
 co[0]=1;x[0]=0x1.fffffffffffffp1023;
 assert(spectral_moments(&a,&report)==ZYNUM_NATIVE_SPECTRAL_NUMERICAL_FAILURE&&report.phase==ZYNUM_NATIVE_SPECTRAL_MOMENT&&report.callback_returned==0&&y[0]==6);
 /* A genuinely concurrent same-guard call is BUSY, while malformed control
    still wins before CAS. The first callback is held on its API caller thread. */
 a=base;x[0]=1;co[0]=1;state.calls=0;state.hold=1;
 atomic_store(&state.hold_entered,0);atomic_store(&state.hold_release,0);
 struct spectral_thread active={0};active.args=a;pthread_t thread;assert(pthread_create(&thread,NULL,spectral_thread_run,&active)==0);
 while(!atomic_load_explicit(&state.hold_entered,memory_order_acquire)){}
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_BUSY&&report.admission_attempted==0&&report.callback_returned==0);
 struct spectral_case malformed=a;malformed.apply=NULL;malformed.q=0;malformed.upper=NAN;
 spectral_bad(&malformed,ZYNUM_NATIVE_SPECTRAL_BUSY);
 malformed=a;malformed.context=NULL;spectral_bad(&malformed,ZYNUM_NATIVE_SPECTRAL_INVALID_CONTROL);
 atomic_store_explicit(&state.hold_release,1,memory_order_release);assert(pthread_join(thread,NULL)==0);
 assert(active.status==ZYNUM_NATIVE_SPECTRAL_OK);state.hold=0;state.calls=0;
 /* Fully validated empty schedules and their report validity differ by kind. */
 a=base;a.n=0;a.w=2;a.x=NULL;a.xb=0;a.ldx=UINT64_MAX;a.yb=7;a.q=3;state.calls=0;
 assert(spectral_moments(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK&&state.calls==2&&report.order==2&&report.output_state==1);
 assert(y[0]==0&&y[1]==0&&y[2]==0&&y[4]==0&&y[5]==0&&y[6]==0);
 a.y=NULL;a.yb=0;a.ldy=UINT64_MAX;state.calls=0;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK&&state.calls==2&&report.output_state==0&&report.order==2);
 a=base;a.w=0;a.x=NULL;a.xb=0;a.y=NULL;a.yb=0;a.ldx=UINT64_MAX;a.ldy=UINT64_MAX;a.work=NULL;a.wb=0;state.calls=0;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK&&state.calls==2&&report.callback_order==2&&report.output_state==0);
 state.calls=0;
 assert(spectral_moments(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK&&state.calls==0&&report.order_valid==0&&report.callback_returned==0&&report.phase==7&&report.output_state==0);
 state.calls=0;state.fail_at=1;state.code=INT32_MIN;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_CALLBACK_FAILURE&&state.calls==1&&report.callback_status==INT32_MIN&&report.callbacks_returned==1&&report.output_state==0);
 state.fail_at=0;
 /* Real Runtime worker: Q1 is permitted; actual nested bulk is rejected. */
 a=base;a.n=1;a.w=1;a.q=1;a.xb=1;a.yb=1;a.ldx=1;a.ldy=1;x[0]=1;co[0]=1;co[1]=1;state.calls=0;
 struct spectral_worker worker={0};worker.args=a;worker.owner=pthread_self();heteris_rp_bulk_result_v1 outcome;
 assert(api.cpu_bulk_sync(provider.provider,0,1,1,1,spectral_worker_run,&worker,&outcome)==HETERIS_OK);
 assert(worker.q1==ZYNUM_NATIVE_SPECTRAL_OK&&worker.q2==ZYNUM_NATIVE_SPECTRAL_CALLBACK_FAILURE);
 assert(state.child_status==ZYNUM_NATIVE_WOULD_DEADLOCK&&state.child_report.provider_status==HETERIS_WOULD_DEADLOCK);
 assert(worker.report.admission_succeeded==1&&worker.report.callback_status==ZYNUM_NATIVE_WOULD_DEADLOCK&&worker.report.phase==ZYNUM_NATIVE_SPECTRAL_APPLY);
 /* Closing after the first successful child invalidates the next child's
    independent admission, while the successful outer admission stays valid. */
 heteris_rp_scratch_v1 extra_context;assert(api.scratch_allocate(provider.provider,req.bytes,req.alignment,&extra_context)==HETERIS_OK);
 assert(zynum_native_context_init_v1(extra_context.data,req.bytes,&provider,&policy,&child_report)==ZYNUM_NATIVE_OK);
 struct spectral_case between=base;between.context=extra_context.data;between.n=1;between.w=1;between.xb=1;between.yb=1;between.ldx=1;between.ldy=1;
 state.expected_context=extra_context.data;state.calls=0;state.child=1;state.close_at=1;state.after_child=1;state.close_busy=0;
 assert(spectral_series(&between,&report)==ZYNUM_NATIVE_SPECTRAL_CALLBACK_FAILURE&&state.calls==2&&state.close_busy==1);
 assert(report.admission_succeeded==1&&report.admission_status==0&&report.order==2&&report.callback_order==2&&report.callbacks_returned==2&&report.callback_status==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(state.child_status==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(zynum_native_context_progress_close_v1(extra_context.data,&child_report)==ZYNUM_NATIVE_OK);
 assert(api.scratch_release(extra_context.lease)==HETERIS_OK);state.after_child=0;
 state.expected_context=context;state.child=0;state.calls=0;state.close_at=2;a=base;a.q=3;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_OK&&state.close_busy&&report.phase==7&&report.admission_succeeded==1);
 state.calls=0;
 assert(spectral_series(&a,&report)==ZYNUM_NATIVE_SPECTRAL_CONTEXT_FAILURE&&report.phase==ZYNUM_NATIVE_SPECTRAL_ADMISSION&&report.admission_attempted==1&&report.admission_succeeded==0&&report.admission_status==ZYNUM_NATIVE_CONTEXT_CLOSING&&report.callback_returned==0);
 assert(zynum_native_context_progress_close_v1(context,&child_report)==ZYNUM_NATIVE_OK);
 for(unsigned i=1;i<=2;++i)for(uint64_t k=gb;k<gb+16;++k)assert(((unsigned char*)memory[i].data)[k]==0xa5);
 for(unsigned i=0;i<8;++i)assert(api.scratch_release(memory[i].lease)==HETERIS_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_OK);
 printf("native spectral C controls, guard, reports, empty, worker and close cases passed\n");
}


static void complex_gemm_cases(void *context) {
 /* Primitive interleaved C ABI, independent scalar oracle, non-square CN. */
 double a[40],b[48],output[40],expected[40];
 for(unsigned i=0;i<40;++i)a[i]=(double)(i%7)-2;
 for(unsigned i=0;i<48;++i)b[i]=(double)(i%5)-1;
 for(unsigned i=0;i<40;++i)output[i]=expected[i]=773;
 const uint64_t m=2,n=3,k=4,lda=4,ldb=5,ldc=5;
 for(uint64_t i=0;i<m;++i)for(uint64_t j=0;j<n;++j){
  double sr=0,si=0;
  for(uint64_t q=0;q<k;++q){
   const double ar=a[2*(q*lda+i)],ai=a[2*(q*lda+i)+1];
   const double br=b[2*(q*ldb+j)],bi=b[2*(q*ldb+j)+1];
   sr+=ar*br+ai*bi;si+=ar*bi-ai*br;
  }
  expected[2*(i*ldc+j)]=1.25*sr+0.75*si-0.5*773-0.25*773;
  expected[2*(i*ldc+j)+1]=1.25*si-0.75*sr-0.5*773+0.25*773;
 }
 zynum_native_report_v1 report;
 assert(zynum_native_gemm_c128_row_major_cn_v1(context,m,n,k,1.25,-0.75,a,20,lda,b,24,ldb,-0.5,0.25,output,20,ldc,&report)==ZYNUM_NATIVE_OK);
 equals(output,expected,40);assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.callbacks_completed>0);
 const unsigned submitted=atomic_load(&bulk_calls);double saved[40],saved_a[40],saved_b[48];memcpy(saved,output,sizeof saved);memcpy(saved_a,a,sizeof a);memcpy(saved_b,b,sizeof b);
 #define C128_REJECT(code,call) do { memset(&report,0xa5,sizeof report);zynum_native_report_v1 keep=report;assert((call)==(code));assert(memcmp(&report,&keep,sizeof report)==0); } while(0)
 #define C128_CALL(ctx,aa,ac,al,bb,bc,bl,cc,cap,cl,rr) zynum_native_gemm_c128_row_major_cn_v1(ctx,m,n,k,1.25,-0.75,aa,ac,al,bb,bc,bl,-0.5,0.25,cc,cap,cl,rr)
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,C128_CALL(context,NULL,20,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,C128_CALL(context,a,13,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,C128_CALL(context,a,20,1,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,C128_CALL(context,(const double*)((uintptr_t)a+1),20,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,C128_CALL(context,a,20,lda,b,24,ldb,a+20,10,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,a,UINT64_MAX,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,(const double*)(UINTPTR_MAX-7),20,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(NULL,a,20,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL((void*)((uintptr_t)context+1),a,20,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,(const double*)&report,20,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,(const double*)context,20,lda,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,a,20,lda,b,24,ldb,output,20,ldc,(zynum_native_report_v1*)(output+2)));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,a,20,lda,b,24,ldb,output,20,ldc,(zynum_native_report_v1*)((uintptr_t)&report+1)));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,a,20,lda,b,24,ldb,output,20,ldc,NULL));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,C128_CALL(context,a,20,lda,b,24,ldb,output,20,ldc,(zynum_native_report_v1*)(a+30)));
 /* Full declared A padding overlaps C although the active 1x1 views do not. */
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,zynum_native_gemm_c128_row_major_cn_v1(context,1,1,1,1,0,a,20,1,b,24,1,0,0,a+20,10,1,&report));
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,zynum_native_gemm_c128_row_major_cn_v1(context,m,n,k,0,0,a,13,lda,b,24,ldb,0,0,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_VIEW_INVALID,zynum_native_gemm_c128_row_major_cn_v1(context,0,n,k,1,0,NULL,0,0,NULL,0,0,0,0,NULL,0,0,&report));
 C128_REJECT(ZYNUM_NATIVE_OVERFLOW,zynum_native_gemm_c128_row_major_cn_v1(context,UINT64_MAX,n,k,1,0,a,20,lda,b,24,ldb,0,0,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_OVERFLOW,C128_CALL(context,a,20,UINT64_MAX,b,24,ldb,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,zynum_native_gemm_c128_row_major_cn_v1(context,m,n,k,INFINITY,0,a,20,lda,b,24,ldb,0,0,output,20,ldc,&report));
 C128_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,zynum_native_gemm_c128_row_major_cn_v1(context,m,n,k,1,0,a,20,lda,b,24,ldb,0,NAN,output,20,ldc,&report));
 equals(output,saved,40);equals(a,saved_a,40);equals(b,saved_b,48);assert(atomic_load(&bulk_calls)==submitted);
 #undef C128_CALL
 #undef C128_REJECT
 for(unsigned i=0;i<40;++i)a[i]=NAN;
 for(unsigned i=0;i<48;++i)b[i]=NAN;
 for(unsigned i=0;i<40;++i)output[i]=NAN;
 assert(zynum_native_gemm_c128_row_major_cn_v1(context,m,n,k,0,0,a,20,lda,b,24,ldb,0,0,output,20,ldc,&report)==ZYNUM_NATIVE_OK);
 for(uint64_t i=0;i<m;++i)for(uint64_t j=0;j<n;++j){assert(output[2*(i*ldc+j)]==0);assert(output[2*(i*ldc+j)+1]==0);}
 assert(isnan(output[6])&&isnan(output[7]));
 output[0]=2;output[1]=-3;
 assert(zynum_native_gemm_c128_row_major_cn_v1(context,1,1,0,1,2,NULL,0,0,NULL,0,0,2,-1,output,20,ldc,&report)==ZYNUM_NATIVE_OK);
 assert(output[0]==1&&output[1]==-8);
 /* A/B sharing is permitted; beta zero ignores NaN output. */
 a[0]=2;a[1]=3;output[0]=output[1]=NAN;
 assert(zynum_native_gemm_c128_row_major_cn_v1(context,1,1,1,1,0,a,1,1,a,1,1,0,0,output,20,ldc,&report)==ZYNUM_NATIVE_OK);
 assert(output[0]==13&&output[1]==0);
 unsigned before_zero=atomic_load(&bulk_calls);
 assert(zynum_native_gemm_c128_row_major_cn_v1(context,0,3,0,1,0,NULL,0,0,NULL,0,0,0,0,NULL,0,0,&report)==ZYNUM_NATIVE_OK);
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&atomic_load(&bulk_calls)==before_zero);
 printf("native complex128 CN primitive C ABI and metadata cases passed\n");
}

static void row_tn_cases(void *context,gemm_fn multiply) {
 double a[12]={1,2,91,3,-1,92,2,4,93,-2,5,94};
 const double b[20]={2,-3,1,81,82,4,2,-2,83,84,-1,5,3,85,86,3,-4,2,87,88};
 double output[8]={7,7,7,123,7,7,7,123};
 long double expected[6];
 for(unsigned i=0;i<2;++i)for(unsigned j=0;j<3;++j){
  long double sum=0;for(unsigned q=0;q<4;++q)sum+=(long double)a[q*3+i]*b[q*5+j];
  expected[i*3+j]=1.25L*sum-0.5L*output[i*4+j];
 }
 zynum_native_report_v1 report;
 assert(multiply(context,2,3,4,1.25,a,11,3,b,18,5,-0.5,output,7,4,&report)==ZYNUM_NATIVE_OK);
 for(unsigned i=0;i<2;++i)for(unsigned j=0;j<3;++j)assert(fabsl((long double)output[i*4+j]-expected[i*3+j])<1e-12L);
 assert(output[3]==123&&output[7]==123&&report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(report.callbacks_started==report.callbacks_completed&&report.callbacks_completed>0);
 const unsigned before_invalid=atomic_load(&bulk_calls);
#define EXPECT_ROW_ERROR(expr,code) do { \
 memset(&report,0xa5,sizeof report);zynum_native_report_v1 saved_report=report; \
 double saved_output[8];memcpy(saved_output,output,sizeof output); \
 assert((expr)==(code));assert(memcmp(&report,&saved_report,sizeof report)==0); \
 assert(memcmp(output,saved_output,sizeof output)==0);assert(atomic_load(&bulk_calls)==before_invalid); \
} while(0)
 EXPECT_ROW_ERROR(multiply(context,UINT64_MAX,3,4,1,a,12,3,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_OVERFLOW);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,1,a,10,3,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,1,a,12,1,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,1,a,UINT64_MAX,3,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,1,(const double*)(uintptr_t)(UINTPTR_MAX-7),1,3,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,NAN,a,12,3,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,1,a,12,3,b,20,5,INFINITY,output,8,4,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,0,NULL,0,3,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_ROW_ERROR(multiply(context,2,3,4,1,(const double*)((const char*)a+1),11,3,b,20,5,0,output,8,4,&report),ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_ROW_ERROR(multiply(context,0,3,4,1,NULL,0,0,NULL,0,3,0,NULL,0,0,&report),ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_ROW_ERROR(multiply(context,0,0,0,1,(const double*)context,1,0,NULL,0,0,0,NULL,0,0,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 double shared[40]={0};
 EXPECT_ROW_ERROR(multiply(context,2,3,4,0,shared,24,3,b,20,5,0,shared+20,8,4,&report),ZYNUM_NATIVE_VIEW_INVALID);
 double saved_a[12];memcpy(saved_a,a,sizeof a);
 assert(multiply(context,2,3,4,1,a,12,3,b,20,5,0,output,8,4,(zynum_native_report_v1*)(void*)a)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(a,saved_a,sizeof a)==0&&atomic_load(&bulk_calls)==before_invalid);
#undef EXPECT_ROW_ERROR
 // A/B may overlap each other. They remain physically validated even when
 // alpha=0, but are never read in the scale-only provider operation.
 double same[20];for(unsigned i=0;i<20;++i)same[i]=NAN;
 for(unsigned i=0;i<8;++i)output[i]=NAN;
 const unsigned before_scale=atomic_load(&bulk_calls);
 assert(multiply(context,2,3,4,-0.0,same,20,5,same,20,5,0,output,8,4,&report)==ZYNUM_NATIVE_OK);
 for(unsigned i=0;i<2;++i)for(unsigned j=0;j<3;++j)assert(output[i*4+j]==0);
 assert(isnan(output[3])&&isnan(output[7]));
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&atomic_load(&bulk_calls)==before_scale+1);
 const unsigned before_empty=atomic_load(&bulk_calls);
 assert(multiply(context,0,3,0,1,NULL,0,0,NULL,0,0,0,NULL,0,0,&report)==ZYNUM_NATIVE_OK);
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&atomic_load(&bulk_calls)==before_empty);
 assert(multiply(context,2,3,0,1,NULL,0,0,NULL,0,0,0,output,8,4,&report)==ZYNUM_NATIVE_OK);
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&atomic_load(&bulk_calls)==before_empty+1);
 for(unsigned i=0;i<2;++i)for(unsigned j=0;j<3;++j)assert(output[i*4+j]==0);
 assert(multiply(context,2,3,4,1,a,12,3,b,20,5,0,output,8,4,&report)==ZYNUM_NATIVE_OK);
 for(unsigned i=0;i<2;++i)for(unsigned j=0;j<3;++j){long double sum=0;for(unsigned q=0;q<4;++q)sum+=(long double)a[q*3+i]*b[q*5+j];assert(fabsl((long double)output[i*4+j]-sum)<1e-12L);}
 printf("native %sF64 row TN rectangular long-double oracle and metadata cases passed\n",
        multiply==zynum_native_gemm_f64_row_major_tn_ordered_v1?"ordered ":"");
}

struct nested_ordered_row_tn {
 void *context;
 double output;
 zynum_native_status status;
 zynum_native_report_v1 report;
};

static heteris_status nested_ordered_row_tn(void *raw,uint64_t begin,uint64_t end) {
 struct nested_ordered_row_tn *test=raw;
 assert(begin==0&&end==1);
 const double sample=2;
 test->status=zynum_native_gemm_f64_row_major_tn_ordered_v1(test->context,1,1,1,1,
                                                        &sample,1,1,&sample,1,1,0,&test->output,1,1,&test->report);
 return HETERIS_OK;
}

static void f64_gemm_lease_cases(heteris_rp_token provider,heteris_rp_scratch_v1 owned_context,
                                 uint64_t context_bytes,uint64_t budget) {
 void *context=owned_context.data;
 const uint64_t context_capacity=owned_context.logical_bytes;
 enum { M=3,N=2,K=3,LD=4,CAPACITY=128,TAIL_ELEMENT=16 };
 _Alignas(64) double a[CAPACITY],b[CAPACITY],c[CAPACITY];
 for(size_t i=0;i<CAPACITY;++i){
  a[i]=1.;
  b[i]=2.;
  c[i]=91+(double)i;
 }
 double saved_a[CAPACITY],saved_b[CAPACITY],saved_c[CAPACITY];
 memcpy(saved_a,a,sizeof a);memcpy(saved_b,b,sizeof b);memcpy(saved_c,c,sizeof c);
 _Alignas(64) struct {
  zynum_native_report_v1 report;
  unsigned char tail[1024];
 } control;
 memset(control.tail,0x5a,sizeof control.tail);
 unsigned char *context_tail=(unsigned char*)context+context_bytes;
 const size_t tail_bytes=(size_t)(context_capacity-context_bytes);
 memset(context_tail,0xa5,tail_bytes);

 /* The offset fixtures overlap only unused elements of each declared span.
    The proxy swaps the scratch address while retaining the real lease. */
 const struct { const char *name; void *address; uint64_t capacity; } fixtures[]={
  {"A values",a,sizeof a},{"B values",b,sizeof b},{"C values",c,sizeof c},
  {"A declared tail",a+TAIL_ELEMENT,sizeof a-TAIL_ELEMENT*sizeof(double)},
  {"B declared tail",b+TAIL_ELEMENT,sizeof b-TAIL_ELEMENT*sizeof(double)},
  {"C declared tail",c+TAIL_ELEMENT,sizeof c-TAIL_ELEMENT*sizeof(double)},
  {"report",&control.report,sizeof control},{"context",context,context_capacity},
 };
 const struct {const char *name; gemm_fn call; unsigned bulks; int row_major;} plans[]={
  {"NN",zynum_native_gemm_f64_nn_v1,1,0},
  {"column TN",zynum_native_gemm_f64_tn_v1,1,0},
  {"row TN",zynum_native_gemm_f64_row_major_tn_v1,2,1},
  {"ordered row TN",zynum_native_gemm_f64_row_major_tn_ordered_v1,1,1},
 };
 for(unsigned op=0;op<sizeof plans/sizeof plans[0];++op){
  const unsigned before=atomic_load(&bulk_calls);
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  unsigned tested=0;
  for(size_t i=0;i<sizeof fixtures/sizeof fixtures[0];++i){
   memset(&control.report,0xcd,sizeof control.report);
   aliased_scratch.address=fixtures[i].address;
   aliased_scratch.capacity=fixtures[i].capacity;
   const zynum_native_status status=plans[op].call(
    context,M,N,K,1,a,CAPACITY,LD,b,CAPACITY,LD,-0.0,c,CAPACITY,LD,&control.report);
   aliased_scratch.address=NULL;
   if(status!=ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE)
    fprintf(stderr,"%s scratch overlap with %s returned %d\n",plans[op].name,fixtures[i].name,(int)status);
   assert(status==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
   assert(control.report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
   assert(control.report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
   assert(control.report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
   assert(control.report.callbacks_started==0&&control.report.callbacks_completed==0);
   assert(control.report.cleanup_status==HETERIS_OK&&atomic_load(&bulk_calls)==before);
   ++tested;
   assert(aliased_scratch.allocations==allocations+tested&&aliased_scratch.releases==releases+tested);
   assert(memcmp(a,saved_a,sizeof a)==0&&memcmp(b,saved_b,sizeof b)==0&&memcmp(c,saved_c,sizeof c)==0);
   for(size_t j=0;j<sizeof control.tail;++j)assert(control.tail[j]==0x5a);
   for(size_t j=0;j<tail_bytes;++j)assert(context_tail[j]==0xa5);
  }
  const unsigned before_success=atomic_load(&bulk_calls);
  tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
  assert(plans[op].call(context,M,N,K,1,a,CAPACITY,LD,b,CAPACITY,LD,-0.0,
                        c,CAPACITY,LD,&control.report)==ZYNUM_NATIVE_OK);
  assert(tn_trace.allocations==1&&tn_trace.releases==1);
  assert(atomic_load(&bulk_calls)==before_success+plans[op].bulks);
  assert(control.report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
  assert(control.report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
  double expected[CAPACITY];memcpy(expected,saved_c,sizeof expected);
  for(unsigned j=0;j<N;++j)for(unsigned i=0;i<M;++i)
   expected[plans[op].row_major?i*LD+j:j*LD+i]=2.*K;
  assert(memcmp(c,expected,sizeof c)==0);
  assert(memcmp(a,saved_a,sizeof a)==0&&memcmp(b,saved_b,sizeof b)==0);

  /* Isolate one byte less than the successful request's provider charge. */
  const uint64_t need=tn_trace.charge;
  assert(need>1&&budget>owned_context.accounted_bytes+need);
  heteris_rp_scratch_v1 occupied;
  allocate(provider,budget-owned_context.accounted_bytes-need+1,1,&occupied);
  memcpy(c,saved_c,sizeof c);
  assert(plans[op].call(context,M,N,K,1,a,CAPACITY,LD,b,CAPACITY,LD,-0.0,
                        c,CAPACITY,LD,&control.report)==ZYNUM_NATIVE_BUDGET_EXCEEDED);
  assert(tn_trace.allocations==2&&tn_trace.releases==1);
  assert(control.report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
  assert(control.report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(control.report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
  assert(control.report.provider_status==HETERIS_BUDGET_EXCEEDED);
  assert(control.report.callbacks_started==0&&control.report.callbacks_completed==0);
  assert(atomic_load(&bulk_calls)==before_success+plans[op].bulks&&memcmp(c,saved_c,sizeof c)==0);
  assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);
  allocate(provider,budget-owned_context.accounted_bytes-need,1,&occupied);
  assert(plans[op].call(context,M,N,K,1,a,CAPACITY,LD,b,CAPACITY,LD,-0.0,
                        c,CAPACITY,LD,&control.report)==ZYNUM_NATIVE_OK);
  assert(tn_trace.allocations==3&&tn_trace.releases==2);
  assert(tn_trace.charge==need&&atomic_load(&bulk_calls)==before_success+2*plans[op].bulks);
  assert(memcmp(c,expected,sizeof c)==0);
  assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);
  memcpy(c,saved_c,sizeof c);
  tn_trace.enabled=0;
 }
 printf("native F64 GEMM modes passed unified lease, exact budget and scratch overlap checks\n");
}

static void small_column_tn_cases(heteris_rp_token provider,heteris_rp_scratch_v1 context,
                                  uint64_t context_bytes,uint64_t budget) {
 enum { M=8,N=1024,K=8,LDA=9,LDB=10,LDC=11,A_COUNT=256,B_COUNT=N*LDB,C_COUNT=N*LDC };
 _Alignas(64) double a[A_COUNT],expected_a[A_COUNT];
 double *b=malloc(B_COUNT*sizeof *b),*saved_b=malloc(B_COUNT*sizeof *saved_b);
 double *c=malloc(C_COUNT*sizeof *c);
 double *initial=malloc(C_COUNT*sizeof *initial),*expected=malloc(C_COUNT*sizeof *expected);
 assert(b&&saved_b&&c&&initial&&expected);
 for(unsigned i=0;i<A_COUNT;++i)a[i]=NAN;
 for(unsigned i=0;i<M;++i)for(unsigned q=0;q<K;++q)a[i*LDA+q]=((double)i-(double)q)/7.;
 for(unsigned j=0;j<N;++j){
  for(unsigned q=0;q<LDB;++q)b[j*LDB+q]=q<K?((double)(j%29)-(double)q)/11.:NAN;
  for(unsigned i=0;i<LDC;++i)initial[j*LDC+i]=i<M?NAN:-77.;
 }
 memcpy(expected_a,a,sizeof a);
 memcpy(saved_b,b,B_COUNT*sizeof *b);
 memcpy(expected,initial,C_COUNT*sizeof *expected);
 for(unsigned j=0;j<N;++j)for(unsigned i=0;i<M;++i){
  double sum=0;
  for(unsigned q=0;q<K;++q)sum=fma(a[i*LDA+q],b[j*LDB+q],sum);
  expected[j*LDC+i]=sum;
 }
 _Alignas(64) struct { zynum_native_report_v1 report; unsigned char tail[1024]; } control;
 memset(control.tail,0x5a,sizeof control.tail);
 unsigned char *context_tail=(unsigned char*)context.data+context_bytes;
 const size_t tail_size=(size_t)(context.logical_bytes-context_bytes);
 memset(context_tail,0xa5,tail_size);
 const unsigned before=atomic_load(&bulk_calls), before_caller=atomic_load(&caller_callbacks);
 memcpy(c,initial,C_COUNT*sizeof *c);
 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 assert(zynum_native_gemm_f64_tn_v1(context.data,M,N,K,1,a,A_COUNT,LDA,b,B_COUNT,LDB,-0.0,
                                   c,C_COUNT,LDC,&control.report)==ZYNUM_NATIVE_OK);
 assert(tn_trace.allocations==1&&tn_trace.releases==1&&atomic_load(&bulk_calls)==before+1);
 assert(control.report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
 assert(control.report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(control.report.callbacks_started==2&&control.report.callbacks_completed==2);
 assert(atomic_load(&caller_callbacks)==before_caller);
 assert(memcmp(c,expected,C_COUNT*sizeof *c)==0&&memcmp(a,expected_a,sizeof a)==0);

 /* Leave one byte less than the exact measured provider charge. */
 const uint64_t need=tn_trace.charge;
 assert(need>1&&budget>context.accounted_bytes+need);
 heteris_rp_scratch_v1 occupied;
 allocate(provider,budget-context.accounted_bytes-need+1,1,&occupied);
 memcpy(c,initial,C_COUNT*sizeof *c);
 assert(zynum_native_gemm_f64_tn_v1(context.data,M,N,K,1,a,A_COUNT,LDA,b,B_COUNT,LDB,-0.0,
                                   c,C_COUNT,LDC,&control.report)==ZYNUM_NATIVE_BUDGET_EXCEEDED);
 assert(tn_trace.allocations==2&&tn_trace.releases==1&&atomic_load(&bulk_calls)==before+1);
 assert(control.report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(control.report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(control.report.provider_status==HETERIS_BUDGET_EXCEEDED&&memcmp(c,initial,C_COUNT*sizeof *c)==0);
 assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);

 /* Redirect only the returned address. The real lease must still be released. */
 void *b_base=(void*)(((uintptr_t)b+63)&~(uintptr_t)63);
 void *c_base=(void*)(((uintptr_t)c+63)&~(uintptr_t)63);
 void *context_edge=(unsigned char *)context.data+((context_bytes-1)&~UINT64_C(63));
 const struct { void *address; size_t capacity; } aliases[]={
  {a,sizeof a},{a+16,sizeof a-16*sizeof(double)},
  {b_base,B_COUNT*sizeof *b-64},{c_base,C_COUNT*sizeof *c-64},
  {&control.report,sizeof control},{context.data,context.logical_bytes},
  {context_edge,context.logical_bytes-(size_t)((unsigned char*)context_edge-(unsigned char*)context.data)},
 };
 const unsigned aliases_before=aliased_scratch.allocations,releases_before=aliased_scratch.releases;
 for(unsigned i=0;i<sizeof aliases/sizeof aliases[0];++i){
  aliased_scratch.address=aliases[i].address;aliased_scratch.capacity=aliases[i].capacity;
  assert(zynum_native_gemm_f64_tn_v1(context.data,M,N,K,1,a,A_COUNT,LDA,b,B_COUNT,LDB,-0.0,
                                    c,C_COUNT,LDC,&control.report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==aliases_before+i+1&&aliased_scratch.releases==releases_before+i+1);
  assert(control.report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
  assert(control.report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(control.report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
  assert(control.report.cleanup_status==HETERIS_OK);
  assert(control.report.callbacks_started==0&&control.report.callbacks_completed==0);
  assert(atomic_load(&bulk_calls)==before+1&&memcmp(c,initial,C_COUNT*sizeof *c)==0);
  assert(memcmp(a,expected_a,sizeof a)==0&&memcmp(b,saved_b,B_COUNT*sizeof *b)==0);
  for(size_t j=0;j<tail_size;++j)assert(context_tail[j]==0xa5);
  for(unsigned j=0;j<sizeof control.tail;++j)assert(control.tail[j]==0x5a);
 }
 assert(tn_trace.allocations==2+sizeof aliases/sizeof aliases[0]);
 assert(tn_trace.releases==1+sizeof aliases/sizeof aliases[0]);
 /* The recovery request fits exactly while the rest of the budget is held. */
 allocate(provider,budget-context.accounted_bytes-need,1,&occupied);
 assert(zynum_native_gemm_f64_tn_v1(context.data,M,N,K,1,a,A_COUNT,LDA,b,B_COUNT,LDB,-0.0,
                                   c,C_COUNT,LDC,&control.report)==ZYNUM_NATIVE_OK);
 assert(tn_trace.charge==need&&tn_trace.allocations==3+sizeof aliases/sizeof aliases[0]);
 assert(tn_trace.releases==2+sizeof aliases/sizeof aliases[0]);
 assert(atomic_load(&bulk_calls)==before+2&&memcmp(c,expected,C_COUNT*sizeof *c)==0);
 assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);
 tn_trace.enabled=0;
 free(expected);free(initial);free(c);free(saved_b);free(b);
 printf("native small F64 column TN passed one batch, exact budget and scratch overlap checks\n");
}

static void column_tn_boundary_cases(heteris_rp_token provider,void *context,uint64_t budget,uint64_t used) {
 static const struct {unsigned m,n,k,bulks;} shapes[]={
  {64,1024,64,1},{65,1024,64,2},{64,1023,64,2},{64,1024,65,2},
  {15,3,17,1},{16,5,16,1},{1,3,257,2},
 };
 enum { MAX_A=65*68, MAX_B=1024*68, MAX_C=1024*68 };
 double *a=malloc(MAX_A*sizeof *a),*b=malloc(MAX_B*sizeof *b),*c=malloc(MAX_C*sizeof *c);
 double *initial=malloc(MAX_C*sizeof *initial),*expected=malloc(MAX_C*sizeof *expected);
 assert(a&&b&&c&&initial&&expected);
 for(unsigned i=0;i<sizeof shapes/sizeof shapes[0];++i){
  const unsigned m=shapes[i].m,n=shapes[i].n,k=shapes[i].k,bulks=shapes[i].bulks;
  const unsigned lda=k+3,ldb=k+3,ldc=m+3,an=lda*m,bn=ldb*n,cn=ldc*n;
  for(unsigned row=0;row<m;++row)for(unsigned q=0;q<lda;++q)
   a[row*lda+q]=q<k?((int)((row+3*q)%31)-15)/16.:NAN;
  for(unsigned col=0;col<n;++col)for(unsigned q=0;q<ldb;++q)
   b[col*ldb+q]=q<k?((int)((col+5*q)%37)-18)/32.:NAN;
  for(unsigned col=0;col<n;++col)for(unsigned row=0;row<ldc;++row)
   initial[col*ldc+row]=row<m?NAN:-123.;
  memcpy(expected,initial,cn*sizeof *expected);
  for(unsigned col=0;col<n;++col)for(unsigned row=0;row<m;++row){
   double sum=0;
   for(unsigned q=0;q<k;++q)sum=fma(a[row*lda+q],b[col*ldb+q],sum);
   expected[col*ldc+row]=sum;
  }

  zynum_native_report_v1 report;
  const unsigned before=atomic_load(&bulk_calls);
  tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
  uint64_t need=0;
  for(unsigned trial=0;trial<3;++trial){
   /* First measure the exact real lease charge. Repeat one byte short and
      then with exactly enough budget, through the same context. */
   heteris_rp_scratch_v1 occupied;
   if(trial)allocate(provider,budget-used-need+(trial==1),1,&occupied);
   memcpy(c,initial,cn*sizeof *c);
   const zynum_native_status status=zynum_native_gemm_f64_tn_v1(
    context,m,n,k,1,a,an,lda,b,bn,ldb,-0.0,c,cn,ldc,&report);
   assert(tn_trace.allocations==trial+1);
   if(trial==1){
    assert(status==ZYNUM_NATIVE_BUDGET_EXCEEDED);
    assert(report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
    assert(report.provider_status==HETERIS_BUDGET_EXCEEDED&&report.cleanup_status==HETERIS_OK);
    assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
    assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
    assert(report.callbacks_started==0&&report.callbacks_completed==0);
    assert(tn_trace.releases==1&&atomic_load(&bulk_calls)==before+bulks);
    assert(memcmp(c,initial,cn*sizeof *c)==0);
   }else{
    assert(status==ZYNUM_NATIVE_OK);
    assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
    assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
    assert(report.callbacks_started==2&&report.callbacks_completed==2);
    const unsigned successes=trial?2:1;
    assert(tn_trace.releases==successes&&atomic_load(&bulk_calls)==before+bulks*successes);
    assert(memcmp(c,expected,cn*sizeof *c)==0);
    if(!trial){need=tn_trace.charge;assert(need>1&&budget>used+need);}
    else assert(tn_trace.charge==need);
   }
   if(trial)assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);
  }
  tn_trace.enabled=0;
 }
 free(expected);free(initial);free(c);free(b);free(a);
 printf("native F64 column TN shape and exact scratch budget boundaries passed\n");
}

static void panel_scratch_alias_cases(heteris_rp_scratch_v1 storage) {
 /* Each location is independently aligned and large enough for a real
    scratch request. Only the leased address is replaced by the proxy. */
 enum { CAPACITY=4096, GATHER=1, ACCUMULATE=2, STENCIL=4, ALL=7 };
#define PANEL_SLOT(type,name,extent) \
 union { _Alignas(64) unsigned char backing[CAPACITY]; type value extent; } name
 struct {
  PANEL_SLOT(double,input,[8]);
  PANEL_SLOT(double,output,[8]);
  PANEL_SLOT(zynum_native_report_v1,report,);
  PANEL_SLOT(zynum_native_panel_f64_v1,panel,);
  PANEL_SLOT(zynum_native_indexed_row_f64_v1,rows,[4]);
  PANEL_SLOT(int64_t,indices,[2]);
  PANEL_SLOT(double,weights,[2]);
  PANEL_SLOT(uint64_t,offsets,[5]);
  PANEL_SLOT(zynum_native_row_term_f64_v1,terms,[2]);
  PANEL_SLOT(zynum_native_stencil_f64_v1,stencil,);
  PANEL_SLOT(int64_t,sx,[4]);
  PANEL_SLOT(int64_t,sy,[4]);
  PANEL_SLOT(int64_t,sz,[2]);
  PANEL_SLOT(double,diagonal,[4]);
  PANEL_SLOT(double,coefficients,[6]);
  PANEL_SLOT(double,correction,[4]);
 } slots;
#undef PANEL_SLOT
 memset(&slots,0x5a,sizeof slots);
 memcpy(slots.input.value,(double[]){1,2,3,4,5,6,7,8},sizeof slots.input.value);
 memcpy(slots.output.value,(double[]){11,12,13,14,15,16,17,18},sizeof slots.output.value);
 slots.panel.value=(zynum_native_panel_f64_v1){
  1,sizeof slots.panel.value,ZYNUM_NATIVE_PANEL_SEPARATE,0,2,
  slots.input.value,8,slots.output.value,8
 };
 memcpy(slots.indices.value,(int64_t[]){1,1},sizeof slots.indices.value);
 memcpy(slots.weights.value,(double[]){1,2},sizeof slots.weights.value);
 slots.rows.value[0]=(zynum_native_indexed_row_f64_v1){slots.indices.value,slots.weights.value,2};
 for(unsigned r=1;r<4;++r)slots.rows.value[r]=(zynum_native_indexed_row_f64_v1){NULL,NULL,0};
 memcpy(slots.offsets.value,(uint64_t[]){0,2,2,2,2},sizeof slots.offsets.value);
 memcpy(slots.terms.value,(zynum_native_row_term_f64_v1[]){{1,1},{1,2}},sizeof slots.terms.value);
 memcpy(slots.sx.value,(int64_t[]){1,1,-1,-1},sizeof slots.sx.value);
 memcpy(slots.sy.value,(int64_t[]){2,2,-2,-2},sizeof slots.sy.value);
 memcpy(slots.sz.value,(int64_t[]){0,0},sizeof slots.sz.value);
 memcpy(slots.diagonal.value,(double[]){4,4,4,4},sizeof slots.diagonal.value);
 memcpy(slots.coefficients.value,(double[]){0,1,0,2,0,3},sizeof slots.coefficients.value);
 memcpy(slots.correction.value,(double[]){1,2,3,4},sizeof slots.correction.value);
 slots.stencil.value=(zynum_native_stencil_f64_v1){
  1,sizeof slots.stencil.value,{2,2,1},1,
  {slots.sx.value,slots.sy.value,slots.sz.value},{4,4,2},
  slots.diagonal.value,slots.coefficients.value,slots.correction.value,4,6,4,2
 };

#define SLOT_FIXTURE(name,mask) {#name,&slots.name,sizeof slots.name,mask}
 const struct {const char *name;void *address;uint64_t capacity;unsigned mask;} fixtures[]={
  {"context",storage.data,storage.logical_bytes,ALL},
  SLOT_FIXTURE(report,ALL),SLOT_FIXTURE(panel,ALL),
  SLOT_FIXTURE(input,ALL),SLOT_FIXTURE(output,ALL),
  SLOT_FIXTURE(rows,GATHER),SLOT_FIXTURE(indices,GATHER),SLOT_FIXTURE(weights,GATHER),
  SLOT_FIXTURE(offsets,ACCUMULATE),SLOT_FIXTURE(terms,ACCUMULATE),
  SLOT_FIXTURE(stencil,STENCIL),SLOT_FIXTURE(sx,STENCIL),SLOT_FIXTURE(sy,STENCIL),
  SLOT_FIXTURE(sz,STENCIL),SLOT_FIXTURE(diagonal,STENCIL),
  SLOT_FIXTURE(coefficients,STENCIL),SLOT_FIXTURE(correction,STENCIL),
 };
#undef SLOT_FIXTURE
 assert(storage.logical_bytes>=CAPACITY);
 unsigned char *saved_context=malloc((size_t)storage.logical_bytes);
 assert(saved_context);
 memcpy(saved_context,storage.data,(size_t)storage.logical_bytes);
 unsigned char saved_slots[sizeof slots];
 memcpy(saved_slots,&slots,sizeof slots);
 const size_t report_offset=(unsigned char*)&slots.report.value-(unsigned char*)&slots;
 zynum_native_report_v1 *report=&slots.report.value;
 const unsigned before_bulk=atomic_load(&bulk_calls),before_callbacks=atomic_load(&callback_calls);

 for(unsigned op=GATHER;op<=STENCIL;op*=2){
  for(unsigned i=0;i<sizeof fixtures/sizeof fixtures[0];++i){
   if(!(fixtures[i].mask&op))continue;
   memset(report,0xcd,sizeof *report);
   const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
   aliased_scratch.address=fixtures[i].address;
   aliased_scratch.capacity=fixtures[i].capacity;
   zynum_native_status status;
   switch(op){
    case GATHER:
     status=zynum_native_gather_rows_f64_v1(storage.data,&slots.panel.value,slots.rows.value,4,report);
     break;
    case ACCUMULATE:
     status=zynum_native_accumulate_rows_f64_v1(
      storage.data,&slots.panel.value,slots.offsets.value,5,slots.terms.value,2,report);
     break;
    default:
     status=zynum_native_periodic_stencil_f64_v1(storage.data,&slots.panel.value,&slots.stencil.value,report);
     break;
   }
   aliased_scratch.address=NULL;
   if(status!=ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE)
    fprintf(stderr,"panel %u scratch overlap with %s returned %d\n",op,fixtures[i].name,(int)status);
   assert(status==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
   assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
   assert(atomic_load(&bulk_calls)==before_bulk&&atomic_load(&callback_calls)==before_callbacks);
   assert(report->resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
   assert(report->submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
   assert(report->output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report->cleanup_status==HETERIS_OK);
   assert(report->callbacks_started==0&&report->callbacks_completed==0);
   /* The failure report is the only change allowed in caller storage. */
   memcpy(saved_slots+report_offset,report,sizeof *report);
   assert(memcmp(saved_slots,&slots,sizeof slots)==0);
   assert(memcmp(saved_context,storage.data,(size_t)storage.logical_bytes)==0);
  }
 }
 free(saved_context);
 printf("native ordered F64 panels rejected aliased provider scratch and released every lease\n");
}

static void panel_cases(heteris_rp_token provider,heteris_rp_scratch_v1 storage,
                        uint64_t context_bytes,uint64_t budget) {
 void *context=storage.data;
 const double input[]={0x1p53,2,1,4,6,8,10,12};
 const double gather_expected[]={0,4,0,0,-91,-91,-91,-91};
 const double sum_expected[]={0,9,-0.0,7,-91,-91,-91,-91};
 const double initial[]={0,5,-0.0,7,-91,-91,-91,-91};
 double out[8];memcpy(out,initial,sizeof out);
 zynum_native_report_v1 report;
 zynum_native_panel_f64_v1 panel={
  1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,2,input,8,out,4
 };
 int64_t index[]={0,1,0};
 const double weights[]={1,1,-1};
 zynum_native_indexed_row_f64_v1 rows[]={{index,weights,3},{NULL,NULL,0}};
 uint64_t offsets[]={0,3,3};
 zynum_native_row_term_f64_v1 terms[]={{0,1},{1,1},{0,-1}};
 const int64_t sx[]={1,1,-1,-1},sy[]={2,2,-2,-2},sz[]={0,0};
 const double diagonal[]={4,4,4,4},coeff[]={NAN,2,NAN,3,NAN,-1},correction[]={2,2,2,2};
 const double stencil_input[]={1,2,3,4,5,6,7,8};
 const zynum_native_stencil_f64_v1 stencil={
  1,sizeof stencil,{2,2,1},1,{sx,sy,sz},{4,4,2},
  diagonal,coeff,correction,4,6,4,2
 };
 const unsigned before=atomic_load(&bulk_calls),callbacks_before=atomic_load(&callback_calls);
 unsigned char untouched[sizeof report];
 memset(untouched,0xa6,sizeof untouched);memcpy(&report,untouched,sizeof report);
 unsigned char *saved_context=malloc((size_t)context_bytes);assert(saved_context);
 memcpy(saved_context,context,(size_t)context_bytes);

 /* All defensive addresses below must be rejected before dereferencing.
    The output includes mapped, undeclared guard elements. */
#define PANEL_REJECT(expected, call) do { \
  unsigned char saved_panel[sizeof panel],saved_rows[sizeof rows]; \
  memcpy(saved_panel,&panel,sizeof panel);memcpy(saved_rows,rows,sizeof rows); \
  assert((call)==(expected)); \
  assert(memcmp(&panel,saved_panel,sizeof panel)==0&&memcmp(rows,saved_rows,sizeof rows)==0); \
  assert(memcmp(&report,untouched,sizeof report)==0); \
  assert(memcmp(out,initial,sizeof out)==0); \
  assert(memcmp(context,saved_context,(size_t)context_bytes)==0); \
  assert(atomic_load(&bulk_calls)==before&&atomic_load(&callback_calls)==callbacks_before); \
 } while(0)
#define GATHER() zynum_native_gather_rows_f64_v1(context,&panel,rows,2,&report)
#define ACCUMULATE() zynum_native_accumulate_rows_f64_v1(context,&panel,offsets,3,terms,3,&report)
#define STENCIL(spec) zynum_native_periodic_stencil_f64_v1(context,&panel,(spec),&report)
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT,overflow=ZYNUM_NATIVE_OVERFLOW;
 zynum_native_panel_f64_v1 bad=panel;
 bad.reserved=1;
 PANEL_REJECT(invalid,zynum_native_gather_rows_f64_v1(context,&bad,rows,2,&report));
 bad=panel;bad.struct_size--;
 PANEL_REJECT(invalid,zynum_native_gather_rows_f64_v1(context,&bad,rows,2,&report));
 bad=panel;bad.arithmetic=ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS;
 PANEL_REJECT(invalid,zynum_native_gather_rows_f64_v1(context,&bad,rows,2,&report));
 bad=panel;bad.input_elements=UINT64_MAX;
 PANEL_REJECT(overflow,zynum_native_gather_rows_f64_v1(context,&bad,rows,2,&report));
 PANEL_REJECT(invalid,zynum_native_gather_rows_f64_v1(context,
  (const zynum_native_panel_f64_v1*)((uintptr_t)&panel+1),rows,2,&report));
 PANEL_REJECT(invalid,zynum_native_gather_rows_f64_v1(context,&panel,rows,2,
  (zynum_native_report_v1*)((uintptr_t)&report+1)));

 index[2]=-1;PANEL_REJECT(invalid,GATHER());
 index[2]=4;PANEL_REJECT(invalid,GATHER());index[2]=0;
 const void *overlap[]={&report,context,out};
 for(unsigned i=0;i<sizeof overlap/sizeof overlap[0];++i){
  rows[0].indices=overlap[i];PANEL_REJECT(invalid,GATHER());
  rows[0].indices=index;rows[0].weights=overlap[i];PANEL_REJECT(invalid,GATHER());
  rows[0].weights=weights;
 }
 rows[0].indices=(const int64_t*)((uintptr_t)index+1);PANEL_REJECT(invalid,GATHER());
 rows[0].indices=index;rows[0].count=UINT64_MAX;PANEL_REJECT(overflow,GATHER());rows[0].count=3;
 offsets[1]=4;PANEL_REJECT(invalid,ACCUMULATE());offsets[1]=3;
 terms[2].index=UINT64_MAX;PANEL_REJECT(invalid,ACCUMULATE());terms[2].index=0;
 PANEL_REJECT(invalid,zynum_native_accumulate_rows_f64_v1(context,&panel,
  (const void*)&report,3,terms,3,&report));

 panel.input=stencil_input;panel.output_elements=8;
 zynum_native_stencil_f64_v1 s=stencil;
 s.order=0;PANEL_REJECT(invalid,STENCIL(&s));
 s=stencil;s.shape[0]=UINT64_MAX;PANEL_REJECT(overflow,STENCIL(&s));
 const double bad_divisors[]={0.0,-0.0,-0x1p-1074,-1.0,INFINITY,-INFINITY,NAN};
 for(size_t i=0;i<sizeof bad_divisors/sizeof *bad_divisors;++i){
  s=stencil;s.divisor=bad_divisors[i];PANEL_REJECT(invalid,STENCIL(&s));
 }
 const int64_t wrong[]={1,0,-1,-1};
 s=stencil;s.offsets[0]=wrong;PANEL_REJECT(invalid,STENCIL(&s));
 s=stencil;s.correction=out;PANEL_REJECT(invalid,STENCIL(&s));
 s=stencil;s.offsets[0]=(const void*)context;PANEL_REJECT(invalid,STENCIL(&s));
 s=stencil;s.coefficients=(const void*)&report;PANEL_REJECT(invalid,STENCIL(&s));

 free(saved_context);
#undef PANEL_REJECT

 /* The one provider control lease must fail admission at a full budget,
    before any output is touched. Releasing pressure permits all retries. */
 heteris_rp_scratch_v1 occupied;
 allocate(provider,budget-storage.accounted_bytes,1,&occupied);
#define PANEL_BUDGET(call) do { \
  assert((call)==ZYNUM_NATIVE_BUDGET_EXCEEDED); \
  assert(report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE); \
  assert(report.provider_status==HETERIS_BUDGET_EXCEEDED&&report.cleanup_status==HETERIS_OK); \
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED); \
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED); \
  assert(report.callbacks_started==0&&report.callbacks_completed==0); \
  assert(memcmp(out,initial,sizeof out)==0&&atomic_load(&bulk_calls)==before); \
 } while(0)
 PANEL_BUDGET(STENCIL(&stencil));
 panel.input=input;panel.output_elements=4;
 PANEL_BUDGET(GATHER());PANEL_BUDGET(ACCUMULATE());
 assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);
#undef PANEL_BUDGET
 panel_scratch_alias_cases(storage);
 unsigned successes=0;
#define PANEL_OK(call) do { \
  assert((call)==ZYNUM_NATIVE_OK); \
  assert(report.abi_version==1&&report.struct_size==sizeof report); \
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE); \
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT); \
  assert(report.callbacks_started>0&&report.callbacks_started==report.callbacks_completed); \
  assert(report.cleanup_status==HETERIS_OK&&atomic_load(&bulk_calls)==before+(++successes)); \
 } while(0)
 panel.input=input;panel.output_elements=4;
 PANEL_OK(GATHER());assert(memcmp(out,gather_expected,sizeof out)==0);
 memcpy(out,initial,sizeof out);
 PANEL_OK(ACCUMULATE());assert(memcmp(out,sum_expected,sizeof out)==0);

 /* Fused correction rounds differently from both other stencil policies.
    Diagonal gives -1; there are zero-valued neighbor coefficients. */
 const double one_input[]={1-0x1p-27},one_diag[]={-0x1.0000002p0};
 const double one_corr[]={1+0x1p-27},zero_coeff[]={NAN,0,NAN,0,NAN,0};
 s=stencil;
 s.shape[0]=1;s.shape[1]=1;
 s.offsets[0]=sz;s.offsets[1]=sz;s.offset_counts[0]=2;s.offset_counts[1]=2;
 s.diagonal=one_diag;s.diagonal_count=1;s.correction=one_corr;s.correction_count=1;
 s.coefficients=zero_coeff;s.divisor=1;
 panel.input=one_input;panel.input_elements=1;panel.output_elements=1;panel.width=1;
 for(unsigned mode=ZYNUM_NATIVE_PANEL_SEPARATE;mode<=ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS;++mode){
  panel.arithmetic=mode;
  PANEL_OK(STENCIL(&s));
  assert(out[0]==(mode==ZYNUM_NATIVE_PANEL_FUSED?-0x1p-54:0));
  assert(memcmp(out+1,sum_expected+1,7*sizeof *out)==0);
 }
 panel.input=stencil_input;panel.input_elements=8;panel.output_elements=8;panel.width=2;
 panel.arithmetic=ZYNUM_NATIVE_PANEL_SEPARATE;
 PANEL_OK(STENCIL(&stencil));
#if defined(PANEL_TEST_FP_CONTROLS)
 /* Only workers perform arithmetic. The submitting thread may flush inputs,
    and must still admit a positive subnormal divisor without changing mode. */
 const double tiny[]={0x1p-1074,0x1p-1074,0x1p-1074,0x1p-1074};
 s=stencil;s.divisor=tiny[0];s.correction=tiny;
 double expected[8];memcpy(expected,out,sizeof expected);
 memset(out,0,8*sizeof *out);
 const panel_fp_controls saved=panel_read_controls();
 panel_write_controls(saved|panel_flush);
 PANEL_OK(STENCIL(&s));
 const panel_fp_controls after=panel_read_controls();
 panel_write_controls(saved);
 assert((after&panel_control_mask)==((saved|panel_flush)&panel_control_mask));
 assert(memcmp(out,expected,sizeof expected)==0);
#endif
 for(unsigned r=0;r<4;++r)for(unsigned i=0;i<2;++i)
  assert(out[2*r+i]==3*stencil_input[2*r+i]+4*stencil_input[2*(r^1)+i]+6*stencil_input[2*(r^2)+i]);
#undef PANEL_OK
#undef STENCIL
#undef ACCUMULATE
#undef GATHER
 printf("native ordered F64 panels passed conformance, alias rejection, and provider budget retry\n");
}

static void panel_worker_result(const zynum_native_report_v1 *report,
                                unsigned output_state,unsigned before_bulk,
                                unsigned before_callbacks,unsigned before_caller,
                                unsigned expected_faults) {
 assert(report->abi_version==1&&report->struct_size==sizeof *report);
 assert(report->output_state==output_state);
 assert(report->resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SUBMIT);
 assert(report->submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 assert(report->provider_status==HETERIS_OK&&report->execution_status==HETERIS_OK);
 assert(report->callback_status==HETERIS_OK&&report->cleanup_status==HETERIS_OK);
 assert(report->callbacks_started==2&&report->callbacks_completed==2);
 assert(atomic_load(&bulk_calls)==before_bulk+1);
 assert(atomic_load(&callback_calls)==before_callbacks+2&&atomic_load(&caller_callbacks)==before_caller);
 assert(atomic_load(&panel_fault_calls)==expected_faults);
 assert(tn_trace.allocations==1&&tn_trace.releases==1);
 tn_trace.enabled=0;
}

/* Use the same live two-task Context for normal, hostile and recovery calls.
   The provider reports successful synchronous callbacks in all three cases. */
static void panel_worker_cases(void *context) {
 zynum_native_report_v1 report;
 const unsigned before_caller=atomic_load(&caller_callbacks);
#if defined(PANEL_TEST_FP_CONTROLS)
 const double input[]={0x1p-1022},half[]={0.5};
 const int64_t index[]={0};
 const zynum_native_indexed_row_f64_v1 rows[]={{index,half,1},{index,half,1}};
 const double gradual[]={0x1p-1023,0x1p-1023},skipped[]={17,0x1p-1023};
 double output[2];
 const zynum_native_panel_f64_v1 gather={
  1,sizeof gather,ZYNUM_NATIVE_PANEL_FUSED,0,1,input,1,output,2
 };
 const panel_fp_controls caller_controls=panel_read_controls()&panel_control_mask;
 for(unsigned trial=0;trial<3;++trial){
  const int hostile=trial==1;
  output[0]=17;output[1]=19;
  tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
  const unsigned before_bulk=atomic_load(&bulk_calls), before_callbacks=atomic_load(&callback_calls);
  atomic_store(&panel_fault_calls,0);
  atomic_store(&panel_fault,hostile?PANEL_WORKER_FLUSH:PANEL_WORKER_OK);
  const zynum_native_status status=zynum_native_gather_rows_f64_v1(context,&gather,rows,2,&report);
  atomic_store(&panel_fault,PANEL_WORKER_OK);
  assert(status==(hostile?ZYNUM_NATIVE_UNSUPPORTED:ZYNUM_NATIVE_OK));
  panel_worker_result(&report,hostile?ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID:ZYNUM_NATIVE_OUTPUT_COMPLETE,
                      before_bulk,before_callbacks,before_caller,hostile);
  assert(memcmp(output,hostile?skipped:gradual,sizeof output)==0);
  assert((panel_read_controls()&panel_control_mask)==caller_controls);
 }
#endif

 const double source[]={2,4}, initial[]={10,20}, once[]={12,24}, duplicate[]={12,20};
 double target[2];
 const uint64_t offsets[]={0,1,2};
 const zynum_native_row_term_f64_v1 terms[]={{0,1},{1,1}};
 const zynum_native_panel_f64_v1 sum={
  1,sizeof sum,ZYNUM_NATIVE_PANEL_SEPARATE,0,1,source,2,target,2
 };
 for(unsigned trial=0;trial<3;++trial){
  const int hostile=trial==1;
  memcpy(target,initial,sizeof target);
  tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
  const unsigned before_bulk=atomic_load(&bulk_calls), before_callbacks=atomic_load(&callback_calls);
  atomic_store(&panel_fault_calls,0);
  atomic_store(&panel_fault,hostile?PANEL_WORKER_DUPLICATE:PANEL_WORKER_OK);
  const zynum_native_status status=zynum_native_accumulate_rows_f64_v1(context,&sum,offsets,3,terms,2,&report);
  atomic_store(&panel_fault,PANEL_WORKER_OK);
  assert(status==(hostile?ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE:ZYNUM_NATIVE_OK));
  panel_worker_result(&report,hostile?ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID:ZYNUM_NATIVE_OUTPUT_COMPLETE,
                      before_bulk,before_callbacks,before_caller,hostile);
  assert(memcmp(target,hostile?duplicate:once,sizeof target)==0);
 }
#if defined(PANEL_TEST_FP_CONTROLS)
 printf("native panels validated hostile worker control rejection and recovery\n");
#endif
 printf("native panels validated duplicate task rejection and recovery\n");
}

/* A long TN uses the bounded overlap path when admitted, and the ordinary
   column-major path otherwise. Both compute paths split 64 columns into
   two tasks. The legacy TN packing submission has one callback and is not
   affected by the task-one substitution. NN uses beta=1 to witness a
   second write to task zero numerically. */
static void gemm_worker_case(int transposed) {
 caller=pthread_self();
 heteris_rp_cpu_create_desc_v1 desc={0};desc.abi_version=1;desc.struct_size=sizeof desc;
 desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;
 desc.host_bytes_limit=4u<<20;
 heteris_rp_token runtime;assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 real_api=*provider.api;
 heteris_runtime_provider_api_v1 traced=real_api;traced.cpu_bulk_sync=traced_bulk;
 traced.scratch_allocate=alias_scratch_allocate;traced.scratch_release=alias_scratch_release;provider.api=&traced;
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 heteris_rp_scratch_v1 context;allocate(provider.provider,req.bytes,req.alignment<64?64:req.alignment,&context);
 const zynum_native_policy_v1 policy={1,sizeof policy,ZYNUM_NATIVE_ALGORITHM_PORTABLE_GENERIC,2,{0,0}};
 zynum_native_report_v1 report;
 assert(zynum_native_context_init_v1(context.data,req.bytes,&provider,&policy,&report)==ZYNUM_NATIVE_OK);
 enum { M=16,N=64,K=4096,LDC=20,A_COUNT=M*K,B_COUNT=K*N,C_COUNT=LDC*N };
 double *a=malloc(A_COUNT*sizeof *a),*b=malloc(B_COUNT*sizeof *b),c[C_COUNT];
 assert(a&&b);
 for(size_t i=0;i<A_COUNT;++i)a[i]=1;
 for(size_t i=0;i<B_COUNT;++i)b[i]=1;
 const gemm_fn call=transposed?zynum_native_gemm_f64_tn_v1:zynum_native_gemm_f64_nn_v1;
 const char *name=transposed?"long column TN":"column NN";
 const double beta=transposed?0.:1.,expected=K-beta;
 unsigned submissions=0;
 for(unsigned trial=0;trial<3;++trial){
  const int hostile=trial==1;
  for(size_t i=0;i<C_COUNT;++i)c[i]=-1;
  tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
  const unsigned before_bulk=atomic_load(&bulk_calls),before_callbacks=atomic_load(&callback_calls);
  const unsigned before_caller=atomic_load(&caller_callbacks);
  atomic_store(&panel_fault_calls,0);
  atomic_store(&panel_fault,hostile?PANEL_WORKER_DUPLICATE:PANEL_WORKER_OK);
  const zynum_native_status status=call(context.data,M,N,K,1,a,A_COUNT,transposed?K:M,b,B_COUNT,K,beta,c,C_COUNT,LDC,&report);
  atomic_store(&panel_fault,PANEL_WORKER_OK);
  const unsigned actual_submissions=atomic_load(&bulk_calls)-before_bulk;
  if(trial==0)submissions=actual_submissions;
  if(status!=(hostile?ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE:ZYNUM_NATIVE_OK))
   fprintf(stderr,"%s duplicate trial=%u status=%d output=%u raw=%d callbacks=%llu/%llu first=%g tail=%g\n",
     name,trial,(int)status,report.output_state,report.provider_status,
     (unsigned long long)report.callbacks_started,(unsigned long long)report.callbacks_completed,c[0],c[(N/2)*LDC]);
  assert(status==(hostile?ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE:ZYNUM_NATIVE_OK));
  assert(submissions==1||(transposed&&submissions==2));
  assert(actual_submissions==submissions);
  /* The report describes the final submission; the proxy counts both
     submissions if the admitted TN path packs first. */
  panel_worker_result(&report,hostile?ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID:ZYNUM_NATIVE_OUTPUT_COMPLETE,
                      before_bulk+submissions-1,before_callbacks+submissions-1,before_caller,hostile);
  for(size_t j=0;j<N;++j)for(size_t i=0;i<LDC;++i)
   assert(c[j*LDC+i]==(i>=M||(hostile&&j>=N/2)?-1.:expected));
 }
 free(a);free(b);
 assert(zynum_native_context_request_close_v1(context.data,&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_context_progress_close_v1(context.data,&report)==ZYNUM_NATIVE_OK);
 assert(real_api.scratch_release(context.lease)==HETERIS_OK);
 assert(real_api.provider_release(provider.provider)==HETERIS_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_OK);
 printf("native %s validated duplicate task rejection and recovery\n",name);
}

/* Both C128 layouts use the same guarded batch. Exercise full declared
   ranges even when the alias touches only padding or an unused suffix. */
static void c128_gemm_lease_cases(heteris_rp_scratch_v1 owned_context) {
 void *context=owned_context.data;
 enum { M=2,N=2,K=2,LD=3,CAPACITY=128,TAIL=64 };
 _Alignas(64) double a[2*CAPACITY],b[2*CAPACITY],output[2*CAPACITY];
 double saved_a[2*CAPACITY],saved_b[2*CAPACITY],initial[2*CAPACITY],once[2*CAPACITY],partial[2*CAPACITY];
 for(unsigned i=0;i<2*CAPACITY;i+=2){
  a[i]=b[i]=1;a[i+1]=b[i+1]=0;
  initial[i]=-1;initial[i+1]=-2;
 }
 memcpy(saved_a,a,sizeof a);memcpy(saved_b,b,sizeof b);
 memcpy(once,initial,sizeof once);memcpy(partial,initial,sizeof partial);
 for(unsigned j=0;j<N;++j)for(unsigned i=0;i<M;++i){
  once[2*(j*LD+i)]=1;
  if(j==0)partial[2*(j*LD+i)]=1;
 }
 _Alignas(64) struct { zynum_native_report_v1 report; unsigned char tail[1024]; } control;
 memset(control.tail,0x5a,sizeof control.tail);
 const struct { void *address;size_t capacity; } aliases[]={
  {a,sizeof a},{a+TAIL,sizeof a-TAIL*sizeof(double)},
  {b,sizeof b},{b+TAIL,sizeof b-TAIL*sizeof(double)},
  {output,sizeof output},{output+TAIL,sizeof output-TAIL*sizeof(double)},
  {&control.report,sizeof control},{context,owned_context.logical_bytes},
 };
 typedef zynum_native_status (*c128_gemm_fn)(void*,uint64_t,uint64_t,uint64_t,double,double,
  const double*,uint64_t,uint64_t,const double*,uint64_t,uint64_t,double,double,double*,uint64_t,uint64_t,zynum_native_report_v1*);
 const c128_gemm_fn calls[]={zynum_native_gemm_c128_tn_v1,zynum_native_gemm_c128_row_major_cn_v1};
 for(unsigned op=0;op<sizeof calls/sizeof calls[0];++op){
  const c128_gemm_fn call=calls[op];
  const unsigned before_caller=atomic_load(&caller_callbacks);
  for(unsigned trial=0;trial<3;++trial){
   const int hostile=trial==1;
   memcpy(output,initial,sizeof output);
   tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
   if(hostile){
    const unsigned before_bulk=atomic_load(&bulk_calls),before_callbacks=atomic_load(&callback_calls);
    for(unsigned i=0;i<sizeof aliases/sizeof aliases[0];++i){
     aliased_scratch.address=aliases[i].address;
     aliased_scratch.capacity=aliases[i].capacity;
     const zynum_native_status status=call(context,M,N,K,1,0,a,CAPACITY,LD,b,CAPACITY,LD,1,0,output,CAPACITY,LD,&control.report);
     aliased_scratch.address=NULL;
     assert(status==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
     assert(control.report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
     assert(control.report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&control.report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
     assert(control.report.callbacks_started==0&&control.report.callbacks_completed==0&&control.report.cleanup_status==HETERIS_OK);
     assert(tn_trace.allocations==i+1&&tn_trace.releases==i+1);
     assert(atomic_load(&bulk_calls)==before_bulk&&atomic_load(&callback_calls)==before_callbacks);
     assert(memcmp(a,saved_a,sizeof a)==0&&memcmp(b,saved_b,sizeof b)==0&&memcmp(output,initial,sizeof output)==0);
     for(unsigned j=0;j<sizeof control.tail;++j)assert(control.tail[j]==0x5a);
    }
    tn_trace.allocations=0;tn_trace.releases=0;
   }
   const unsigned before_bulk=atomic_load(&bulk_calls),before_callbacks=atomic_load(&callback_calls);
   atomic_store(&panel_fault_calls,0);
   atomic_store(&panel_fault,hostile?PANEL_WORKER_DUPLICATE:PANEL_WORKER_OK);
   const zynum_native_status status=call(context,M,N,K,1,0,a,CAPACITY,LD,b,CAPACITY,LD,1,0,output,CAPACITY,LD,&control.report);
   atomic_store(&panel_fault,PANEL_WORKER_OK);
   assert(status==(hostile?ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE:ZYNUM_NATIVE_OK));
   panel_worker_result(&control.report,hostile?ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID:ZYNUM_NATIVE_OUTPUT_COMPLETE,
      before_bulk,before_callbacks,before_caller,hostile);
   assert(memcmp(a,saved_a,sizeof a)==0&&memcmp(b,saved_b,sizeof b)==0);
   assert(memcmp(output,hostile?partial:once,sizeof output)==0);
   for(unsigned j=0;j<sizeof control.tail;++j)assert(control.tail[j]==0x5a);
  }
 }
 printf("native C128 GEMM validated aliased lease and duplicate task rejection, unchanged suffixes and recovery\n");
}

typedef zynum_native_status (*prepare_rows_fn)(void *,uint64_t,const uint64_t *,
 uint64_t,const zynum_native_row_term_f64_v1 *,uint64_t,
 zynum_native_prepared_rows_f64_v1 **,zynum_native_report_v1 *);

static uint64_t prepared_rows_grouped_case(void *context,prepare_rows_fn prepare) {
 /* Two seven-row partitions split the first shared index sequence.
    The first partition has a four-row group, a pair and a single row.
    The second starts mid-group, skips an empty row and uses a new order. */
 enum { WIDTH=33, INPUT_ROWS=4, OUTPUT_ROWS=14, EMPTY_ROW=11, TERMS_PER_ROW=5,
        INPUT_COUNT=INPUT_ROWS*WIDTH, OUTPUT_COUNT=OUTPUT_ROWS*WIDTH,
        TERM_COUNT=(OUTPUT_ROWS-1)*TERMS_PER_ROW };
 const uint64_t indices[]={2,0,2,1,3},reordered[]={2,2,0,1,3};
 uint64_t offsets[OUTPUT_ROWS+1]={0};
 zynum_native_row_term_f64_v1 terms[TERM_COUNT];
 unsigned next=0;
 for(unsigned row=0;row<OUTPUT_ROWS;++row){
  const uint64_t *order=row<EMPTY_ROW?indices:reordered;
  if(row!=EMPTY_ROW)for(unsigned j=0;j<TERMS_PER_ROW;++j){
   const double weight=((int)((row*13+j*7)%31)-15)/9.0;
   terms[next++]=(zynum_native_row_term_f64_v1){order[j],weight};
  }
  offsets[row+1]=next;
 }
 assert(next==TERM_COUNT);
 double input[INPUT_COUNT],initial[OUTPUT_COUNT],expected[OUTPUT_COUNT],actual[OUTPUT_COUNT];
 for(unsigned i=0;i<INPUT_COUNT;++i)input[i]=((int)((i*19)%39)-19)/11.0;
 for(unsigned i=0;i<OUTPUT_COUNT;++i)
  initial[i]=i/WIDTH==EMPTY_ROW?-0.0:((int)((i*11)%37)-18)/7.0;

 zynum_native_prepared_rows_f64_v1 *handle=NULL;
 zynum_native_report_v1 report;
 const unsigned initial_bulk=atomic_load(&bulk_calls),initial_callbacks=atomic_load(&callback_calls);
 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 assert(prepare(context,INPUT_ROWS,offsets,OUTPUT_ROWS+1,
  terms,TERM_COUNT,&handle,&report)==ZYNUM_NATIVE_OK);
 assert(handle&&tn_trace.allocations==1&&tn_trace.releases==0);
 const uint64_t charge=tn_trace.charge;
 zynum_native_prepared_rows_f64_v1 *const original=handle;
 unsigned char untouched[sizeof report];
 memset(untouched,0xa6,sizeof untouched);memcpy(&report,untouched,sizeof report);
 assert(prepare(context,INPUT_ROWS,offsets,OUTPUT_ROWS+1,
  terms,TERM_COUNT,&handle,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(handle==original&&memcmp(&report,untouched,sizeof report)==0);
 assert(tn_trace.allocations==1&&tn_trace.releases==0);
 assert(atomic_load(&bulk_calls)==initial_bulk&&atomic_load(&callback_calls)==initial_callbacks);
 tn_trace.enabled=0;

 for(unsigned mode=ZYNUM_NATIVE_PANEL_SEPARATE;mode<=ZYNUM_NATIVE_PANEL_FUSED;++mode){
  memcpy(expected,initial,sizeof expected);memcpy(actual,initial,sizeof actual);
  zynum_native_panel_f64_v1 panel={1,sizeof panel,mode,0,WIDTH,input,INPUT_COUNT,expected,OUTPUT_COUNT};
  assert(zynum_native_accumulate_rows_f64_v1(context,&panel,offsets,OUTPUT_ROWS+1,
   terms,TERM_COUNT,&report)==ZYNUM_NATIVE_OK);
  panel.output=actual;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,handle,&report)==ZYNUM_NATIVE_OK);
  assert(report.callbacks_started==2&&report.callbacks_completed==2);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
  assert(memcmp(actual,expected,sizeof actual)==0);
  assert(memcmp(actual+EMPTY_ROW*WIDTH,initial+EMPTY_ROW*WIDTH,WIDTH*sizeof *actual)==0);
 }
 assert(zynum_native_release_rows_f64_v1(context,&handle,&report)==ZYNUM_NATIVE_OK&&handle==NULL);
 assert(prepare(context,INPUT_ROWS,offsets,OUTPUT_ROWS+1,
  terms,TERM_COUNT,&handle,&report)==ZYNUM_NATIVE_OK&&handle);
 assert(zynum_native_release_rows_f64_v1(context,&handle,&report)==ZYNUM_NATIVE_OK&&handle==NULL);
 printf("native prepared F64 rows matched ordinary accumulation across a split group\n");
 return charge;
}

static void borrowed_rows_contract_case(void *context) {
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 union { _Alignas(64) unsigned char backing[4096]; uint64_t values[5]; } offsets;
 union { _Alignas(64) unsigned char backing[4096]; zynum_native_row_term_f64_v1 values[4]; } entries;
 memset(&offsets,0x52,sizeof offsets);memset(&entries,0x53,sizeof entries);
 memcpy(offsets.values,(uint64_t[]){0,2,2,3,4},sizeof offsets.values);
 memcpy(entries.values,(zynum_native_row_term_f64_v1[]){{1,2},{0,.5},{1,-1},{0,7}},sizeof entries.values);
 unsigned char saved_offsets[sizeof offsets],saved_entries[sizeof entries];
 memcpy(saved_offsets,&offsets,sizeof offsets);memcpy(saved_entries,&entries,sizeof entries);
 zynum_native_report_v1 report;
 memset(&report,0xa6,sizeof report);
 const zynum_native_report_v1 unchanged=report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
#define PREPARE() zynum_native_prepare_borrowed_rows_f64_v1( \
 context,2,offsets.values,5,entries.values,4,&plan,&report)
 const unsigned before=atomic_load(&bulk_calls),callbacks=atomic_load(&callback_calls);
 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 offsets.values[2]=1;assert(PREPARE()==invalid);offsets.values[2]=2;
 entries.values[3].index=2;assert(PREPARE()==invalid);entries.values[3].index=0;
 assert(zynum_native_prepare_borrowed_rows_f64_v1(context,2,offsets.values,0,
  entries.values,4,&plan,&report)==invalid);
 assert(zynum_native_prepare_borrowed_rows_f64_v1(context,2,offsets.values,5,
  entries.values,4,(zynum_native_prepared_rows_f64_v1 **)(void*)offsets.values,&report)==invalid);
 assert(zynum_native_prepare_borrowed_rows_f64_v1(context,2,offsets.values,5,
  entries.values,4,&plan,(zynum_native_report_v1 *)(void*)entries.values)==invalid);
 assert(!plan&&!memcmp(&report,&unchanged,sizeof report)&&tn_trace.allocations==0);
 assert(!memcmp(&offsets,saved_offsets,sizeof offsets)&&!memcmp(&entries,saved_entries,sizeof entries));
 tn_trace.enabled=0;

 void *aliases[]={offsets.backing,entries.backing};
 for(unsigned i=0;i<2;++i){
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(PREPARE()==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE&&!plan);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.cleanup_status==HETERIS_OK);
  assert(!memcmp(&offsets,saved_offsets,sizeof offsets)&&!memcmp(&entries,saved_entries,sizeof entries));
 }
 assert(PREPARE()==ZYNUM_NATIVE_OK&&plan);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.callbacks_started==0);
 const double input[]={2,3};
 double output[]={11,12,13,14},initial[4];memcpy(initial,output,sizeof output);
 zynum_native_panel_f64_v1 panel={1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,1,input,2,output,4};
 const zynum_native_panel_f64_v1 original_panel=panel;
 memset(&report,0xa6,sizeof report);
 for(unsigned i=0;i<2;++i){
  panel.output=aliases[i];
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==invalid);
  panel=original_panel;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,
    (zynum_native_report_v1*)aliases[i])==invalid);
  assert(zynum_native_release_rows_f64_v1(context,&plan,
    (zynum_native_report_v1*)aliases[i])==invalid&&plan);
  assert(!memcmp(&report,&unchanged,sizeof report));
  assert(!memcmp(output,initial,sizeof output));
  assert(!memcmp(&offsets,saved_offsets,sizeof offsets)&&!memcmp(&entries,saved_entries,sizeof entries));
 }
 assert(zynum_native_gather_prepared_f64_v1(context,&panel,plan,&report)==invalid);
 assert(!memcmp(&report,&unchanged,sizeof report));
 assert(atomic_load(&bulk_calls)==before&&atomic_load(&callback_calls)==callbacks);

 for(unsigned i=0;i<2;++i){
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.cleanup_status==HETERIS_OK);
  assert(!memcmp(output,initial,sizeof output));
  assert(!memcmp(&offsets,saved_offsets,sizeof offsets)&&!memcmp(&entries,saved_entries,sizeof entries));
 }
 assert(atomic_load(&bulk_calls)==before&&atomic_load(&callback_calls)==callbacks);
 const int64_t sx[]={1,1,-1,-1},sy[]={2,2,-2,-2},sz[]={0,0};
 const double diagonal[]={1,1,2,3},weights[]={0,.125,0,.25,0,-.5},correction[]={0,0,0,0};
 const zynum_native_stencil_f64_v1 spec={
  1,sizeof spec,{2,2,1},1,{sx,sy,sz},{4,4,2},diagonal,weights,correction,4,6,4,1
 };
 const double grid[]={2,3,4,5};
 panel.input=grid;panel.input_elements=4;
 for(unsigned i=0;i<2;++i){
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  /* The combined task also reads the long-lived arrays. A scratch lease
     that overlaps either must fail before any stencil output is computed. */
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(zynum_native_periodic_stencil_accumulate_prepared_f64_v1(context,&panel,&spec,plan,
   input,2,NULL,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.cleanup_status==HETERIS_OK);
  assert(!memcmp(output,initial,sizeof output));
  assert(!memcmp(&offsets,saved_offsets,sizeof offsets)&&!memcmp(&entries,saved_entries,sizeof entries));
 }
 assert(atomic_load(&bulk_calls)==before&&atomic_load(&callback_calls)==callbacks);
 panel=original_panel;
 assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
 assert(!memcmp(output,(double[]){18,12,10,28},sizeof output));
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 assert(!memcmp(&offsets,saved_offsets,sizeof offsets)&&!memcmp(&entries,saved_entries,sizeof entries));
#undef PREPARE
 printf("native borrowed F64 rows passed single validation, alias rejection, provider rollback and release\n");
}

/* Keep coefficient positions independent from the column stream. Exercise
   repeated run bases, unaligned first columns, mixed rows and empty tails. */
static void borrowed_run8_csr_case(void *context) {
 uint64_t ptr[]={0,16,16,19,27,27};
 union { _Alignas(64) unsigned char bytes[4096]; uint64_t v[6]; } pos;
 memset(&pos,0x2c,sizeof pos);
 memcpy(pos.v,(uint64_t[]){0,2,2,5,6,6},sizeof pos.v);
 uint32_t col[]={1,1,10,2,2,3};
 double w[27];
 for(unsigned i=0;i<27;i++)w[i]=((int)(i%5)-2)*.25;
 zynum_native_report_v1 report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
 memset(&report,0xb1,sizeof report);
 const zynum_native_report_v1 saved=report;
#define PREPARE_RUNS(in,io,count,n,out,rep) \
 zynum_native_prepare_borrowed_csr_run8_u32_f64_v1( \
 context,in,ptr,io,count,col,n,w,27,out,rep)
#define RUN8() PREPARE_RUNS(11,pos.v,6,6,&plan,&report)
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 assert(PREPARE_RUNS(11,NULL,6,6,&plan,&report)==invalid);
 assert(PREPARE_RUNS(11,pos.v,6,5,&plan,&report)==invalid);
 assert(PREPARE_RUNS(11,pos.v,6,6,(zynum_native_prepared_rows_f64_v1**)pos.bytes,&report)==invalid);
 assert(PREPARE_RUNS(11,pos.v,6,6,&plan,(zynum_native_report_v1*)pos.bytes)==invalid);
 pos.v[2]=1;assert(RUN8()==invalid);pos.v[2]=2;
 pos.v[3]=4;assert(RUN8()==invalid);pos.v[3]=5;
 col[5]=4;assert(RUN8()==invalid);
 col[5]=UINT32_MAX;assert(PREPARE_RUNS(UINT64_C(1)<<32,pos.v,6,6,&plan,&report)==invalid);
 col[5]=3;assert(!plan&&!memcmp(&saved,&report,sizeof report));
 unsigned char before[sizeof pos.bytes];
 memcpy(before,pos.bytes,sizeof before);
 aliased_scratch.address=pos.bytes;aliased_scratch.capacity=sizeof pos.bytes;
 assert(RUN8()==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE&&!plan);
 aliased_scratch.address=NULL;
 assert(!memcmp(before,pos.bytes,sizeof before));
 assert(RUN8()==ZYNUM_NATIVE_OK&&plan);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&!report.callbacks_started);
 for(unsigned width=1;width<=9;width++){
  double x[11*9],y[5*9],expect[5*9];
  for(unsigned i=0;i<11*width;i++)x[i]=((int)(i%13)-6)*.5;
  for(unsigned i=0;i<5*width;i++)expect[i]=y[i]=(i+1)*.125;
  const unsigned scalar_col[]={1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8,10,2,2,3,4,5,6,7,8,9,10};
  for(unsigned r=0;r<5;r++)for(unsigned t=ptr[r];t<ptr[r+1];t++)
   for(unsigned j=0;j<width;j++)expect[r*width+j]+=w[t]*x[scalar_col[t]*width+j];
  zynum_native_panel_f64_v1 panel={1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,width,x,11*width,y,5*width};
  panel.output=(double*)pos.bytes;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==invalid);
  panel.output=y;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,(zynum_native_report_v1*)pos.bytes)==invalid);
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
  assert(!memcmp(y,expect,5*width*sizeof(double)));
 }
 assert(zynum_native_release_rows_f64_v1(context,&plan,(zynum_native_report_v1*)pos.bytes)==invalid&&plan);
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 assert(!memcmp(before,pos.bytes,sizeof before));
#undef RUN8
#undef PREPARE_RUNS
 printf("native borrowed run8 CSR passed mixed-width, range, alias and rollback checks\n");
}

/* Tile boundaries count groups, points and weights independently. Check
   repeated destinations, the final short tile and the borrowed lease. */
static void borrowed_tiled_scatter_case(void *context, int pooled) {
 enum { INPUT=4, ROWS=7, TILE=4, BWORDS=9, GWORDS=9, POINTS=6, TERMS=13 };
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 union { _Alignas(64) unsigned char bytes[4096]; uint64_t v[BWORDS]; } boundaries;
 union { _Alignas(64) unsigned char bytes[4096]; uint32_t v[GWORDS]; } groups;
 union { _Alignas(64) unsigned char bytes[4096]; uint16_t v[POINTS]; } points;
 union { _Alignas(64) unsigned char bytes[4096]; double v[TERMS]; } weights;
 union { _Alignas(64) unsigned char bytes[4096]; uint64_t v[3]; } offsets;
 memset(&boundaries,0x22,sizeof boundaries);memset(&groups,0x33,sizeof groups);
 memset(&points,0x44,sizeof points);memset(&weights,0x55,sizeof weights);memset(&offsets,0x66,sizeof offsets);
 const uint64_t b[]={0,0,0,2,4,7,3,6,13};
 const uint32_t g[]={0,2,3,2,1,1,1,3,2};
 const uint16_t p[]={0,2,0,1,2,0};
 double w[]={1,-2,.5,-.25,3,1,-0.,-1,2,1,.125,-3,4};
 if(pooled) memcpy(w+7,w,6*sizeof(double));
 memcpy(offsets.v,(uint64_t[]){0,6,0},sizeof offsets.v);
 const uint64_t *pool_offsets=pooled?offsets.v:NULL;
 const uint64_t offset_count=pooled?3:0,weight_count=pooled?7:TERMS;
 memcpy(boundaries.v,b,sizeof b);memcpy(groups.v,g,sizeof g);
 memcpy(points.v,p,sizeof p);memcpy(weights.v,w,sizeof w);
 void *aliases[]={boundaries.bytes,groups.bytes,points.bytes,weights.bytes,offsets.bytes};
 const unsigned alias_count=pooled?5:4;
 unsigned char saved[5][4096];
 for(unsigned i=0;i<alias_count;++i)memcpy(saved[i],aliases[i],4096);
 zynum_native_report_v1 report;
 memset(&report,0xa1,sizeof report);const zynum_native_report_v1 unchanged=report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
#define TILED(in,out,tile,bd,nb,gr,ng,pt,np,wt,nw,slot,rep) \
 zynum_native_prepare_borrowed_tiled_scatter_f64_v1(context,in,out,tile,bd,nb,gr,ng,pt,np,pool_offsets,offset_count,wt,nw,slot,rep)
#define PREPARE_TILE(slot,rep) TILED(INPUT,ROWS,TILE,boundaries.v,BWORDS,groups.v,GWORDS,points.v,POINTS,weights.v,weight_count,slot,rep)
 assert(TILED(INPUT,ROWS,0,boundaries.v,BWORDS,groups.v,GWORDS,points.v,POINTS,weights.v,weight_count,&plan,&report)==invalid);
 assert(TILED(INPUT,ROWS,65537,boundaries.v,BWORDS,groups.v,GWORDS,points.v,POINTS,weights.v,weight_count,&plan,&report)==invalid);
 assert(TILED(INPUT,ROWS,TILE,boundaries.v,BWORDS-1,groups.v,GWORDS,points.v,POINTS,weights.v,weight_count,&plan,&report)==invalid);
 assert(TILED(INPUT,ROWS,TILE,boundaries.v,BWORDS,groups.v,GWORDS-1,points.v,POINTS,weights.v,weight_count,&plan,&report)==invalid);
 assert(TILED(INPUT,ROWS,TILE,NULL,BWORDS,groups.v,GWORDS,points.v,POINTS,weights.v,weight_count,&plan,&report)==invalid);
 assert(TILED(INPUT,ROWS,TILE,boundaries.v,BWORDS,groups.v,GWORDS,NULL,POINTS,weights.v,weight_count,&plan,&report)==invalid);
 assert(TILED(INPUT,ROWS,TILE,boundaries.v,BWORDS,groups.v,GWORDS,points.v,POINTS,weights.v,UINT64_MAX,&plan,&report)==ZYNUM_NATIVE_OVERFLOW);
 assert(TILED(INPUT,ROWS,TILE,boundaries.v,BWORDS,(const uint32_t*)boundaries.bytes,GWORDS,points.v,POINTS,weights.v,weight_count,&plan,&report)==invalid);
 if(pooled){
  assert(zynum_native_prepare_borrowed_tiled_scatter_f64_v1(context,INPUT,ROWS,TILE,boundaries.v,BWORDS,
   groups.v,GWORDS,points.v,POINTS,NULL,3,weights.v,weight_count,&plan,&report)==invalid);
  assert(zynum_native_prepare_borrowed_tiled_scatter_f64_v1(context,INPUT,ROWS,TILE,boundaries.v,BWORDS,
   groups.v,GWORDS,points.v,POINTS,offsets.v,2,weights.v,weight_count,&plan,&report)==invalid);
  assert(zynum_native_prepare_borrowed_tiled_scatter_f64_v1(context,INPUT,ROWS,TILE,boundaries.v,BWORDS,
   groups.v,GWORDS,points.v,POINTS,offsets.v,UINT64_MAX,weights.v,weight_count,&plan,&report)==ZYNUM_NATIVE_OVERFLOW);
  assert(zynum_native_prepare_borrowed_tiled_scatter_f64_v1(context,INPUT,ROWS,TILE,boundaries.v,BWORDS,
   groups.v,GWORDS,points.v,POINTS,(const uint64_t*)weights.bytes,3,weights.v,weight_count,&plan,&report)==invalid);
  offsets.v[2]=UINT64_MAX;assert(PREPARE_TILE(&plan,&report)==invalid);offsets.v[2]=0;
  offsets.v[2]=2;assert(PREPARE_TILE(&plan,&report)==invalid);offsets.v[2]=0;
 }
 boundaries.v[0]=1;assert(PREPARE_TILE(&plan,&report)==invalid);boundaries.v[0]=0;
 boundaries.v[4]=UINT64_MAX;assert(PREPARE_TILE(&plan,&report)==invalid);boundaries.v[4]=4;
 boundaries.v[5]=8;assert(PREPARE_TILE(&plan,&report)==invalid);boundaries.v[5]=7;
 boundaries.v[7]=5;assert(PREPARE_TILE(&plan,&report)==invalid);boundaries.v[7]=6;
 groups.v[1]=9;assert(PREPARE_TILE(&plan,&report)==invalid);groups.v[1]=2;
 groups.v[2]=0;assert(PREPARE_TILE(&plan,&report)==invalid);groups.v[2]=3;
 groups.v[6]=2;assert(PREPARE_TILE(&plan,&report)==invalid);groups.v[6]=1;
 points.v[4]=3;assert(PREPARE_TILE(&plan,&report)==invalid);points.v[4]=2;
 weights.v[0]=NAN;assert(PREPARE_TILE(&plan,&report)==invalid);weights.v[0]=1;
 for(unsigned i=0;i<alias_count;++i){
  assert(PREPARE_TILE((zynum_native_prepared_rows_f64_v1**)aliases[i],&report)==invalid);
  assert(PREPARE_TILE(&plan,(zynum_native_report_v1*)aliases[i])==invalid);
  assert(!memcmp(saved[i],aliases[i],4096));
 }
 assert(!plan&&!memcmp(&report,&unchanged,sizeof report));
 for(unsigned i=0;i<alias_count;++i){
  const unsigned allocs=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(PREPARE_TILE(&plan,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE&&!plan);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocs+1&&aliased_scratch.releases==releases+1);
  assert(!memcmp(saved[i],aliases[i],4096));
 }
 assert(PREPARE_TILE(&plan,&report)==ZYNUM_NATIVE_OK&&plan);
 const zynum_native_prepared_rows_f64_v1 *original=plan;
 assert(PREPARE_TILE(&plan,&report)==invalid&&plan==original);
 const unsigned target[]={0,0,2,2,0,0,1,6,6,6,4,4,4};
 const unsigned source[]={0,1,0,1,0,1,2,1,2,3,1,2,3};
 double x[INPUT*17],y[ROWS*17],expected[ROWS*17];
 const unsigned widths[]={1,2,3,4,8,17};
 for(unsigned k=0;k<sizeof widths/sizeof widths[0];++k){
  const unsigned width=widths[k];
  for(unsigned mode=0;mode<2;++mode){
   for(unsigned j=0;j<INPUT*width;++j)x[j]=((int)(j%29)-14)*0x1.0000000000001p-4;
   for(unsigned j=0;j<ROWS*width;++j)expected[j]=y[j]=j%5?(j+1)*.125:-0.;
   zynum_native_panel_f64_v1 panel={1,sizeof panel,mode?ZYNUM_NATIVE_PANEL_FUSED:ZYNUM_NATIVE_PANEL_SEPARATE,0,width,x,INPUT*width,y,ROWS*width};
   if(width==1&&!mode)for(unsigned i=0;i<alias_count;++i){
    panel.output=aliases[i];
    assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==invalid);
    panel.output=y;
    assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,(zynum_native_report_v1*)aliases[i])==invalid);
    const unsigned allocs=aliased_scratch.allocations,releases=aliased_scratch.releases;
    aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
    assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
    aliased_scratch.address=NULL;
    assert(aliased_scratch.allocations==allocs+1&&aliased_scratch.releases==releases+1);
    assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
    assert(!memcmp(y,expected,ROWS*sizeof(double))&&!memcmp(saved[i],aliases[i],4096));
   }
   for(unsigned pass=0;pass<2;++pass){
    for(unsigned t=0;t<TERMS;++t)for(unsigned j=0;j<width;++j){
     double *dst=&expected[target[t]*width+j];const double v=x[source[t]*width+j];
     if(mode)*dst=fma(w[t],v,*dst);
     else {volatile double product=w[t]*v;*dst+=product;}
    }
    assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
    assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&!memcmp(y,expected,ROWS*width*sizeof(double)));
    for(unsigned j=0;j<INPUT*width;++j)x[j]=-x[j];
   }
  }
 }
 for(unsigned i=0;i<alias_count;++i)
  assert(zynum_native_release_rows_f64_v1(context,&plan,(zynum_native_report_v1*)aliases[i])==invalid&&plan==original);
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 for(unsigned i=0;i<alias_count;++i)assert(!memcmp(saved[i],aliases[i],4096));
#undef PREPARE_TILE
#undef TILED
 printf("native borrowed tiled scatter (%s) passed ordered contributions and borrowed provider rollback\n",pooled?"pooled":"stream");
}

/* Row16 retains original order within either page and for arbitrary base
   rows. Check actual decoding and the borrowed lifetime under the C ABI. */
static void borrowed_row16_csr_case(void *context) {
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 enum { INPUT_ROWS=65538, TERMS=9, ROWS=4 };
 const uint64_t tag=UINT64_C(1)<<31;
 union { _Alignas(64) unsigned char bytes[4096]; uint64_t v[ROWS+1]; } headers;
 union { _Alignas(64) unsigned char bytes[4096]; uint16_t v[TERMS]; } lows;
 union { _Alignas(64) unsigned char bytes[4096]; double v[TERMS]; } weights;
 memset(&headers,0x22,sizeof headers);memset(&lows,0x33,sizeof lows);memset(&weights,0x44,sizeof weights);
 const uint64_t h[]={UINT64_C(65535)<<32,(UINT64_C(2)<<32)|tag|3,7,7,9};
 memcpy(headers.v,h,sizeof h);
 memcpy(lows.v,(uint16_t[]){1,0,2,2,1,1,0,1,1},sizeof lows.v);
 memcpy(weights.v,(double[]){1,-.25,2,.5,-1,2,0,-3,.125},sizeof weights.v);
 void *aliases[]={headers.bytes,lows.bytes,weights.bytes};
 unsigned char saved[3][4096];
 for(unsigned i=0;i<3;++i)memcpy(saved[i],aliases[i],4096);
 zynum_native_report_v1 report;
 memset(&report,0xa1,sizeof report);const zynum_native_report_v1 unchanged=report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
#define ROW16(rows,ptr,n,idx,val,terms,out,rep) zynum_native_prepare_borrowed_csr_row16_f64_v1( \
 context,rows,ptr,n,idx,val,terms,out,rep)
#define PREPARE_ROW16() ROW16(INPUT_ROWS,headers.v,ROWS+1,lows.v,weights.v,TERMS,&plan,&report)
 assert(ROW16(INPUT_ROWS,headers.v,0,lows.v,weights.v,TERMS,&plan,&report)==invalid);
 assert(ROW16(INPUT_ROWS,headers.v,ROWS+1,NULL,weights.v,TERMS,&plan,&report)==invalid);
 assert(ROW16(INPUT_ROWS,headers.v,ROWS+1,lows.v,NULL,TERMS,&plan,&report)==invalid);
 assert(ROW16(INPUT_ROWS,headers.v,ROWS+1,(const uint16_t *)(void *)(lows.bytes+1),weights.v,TERMS,&plan,&report)==invalid);
 assert(ROW16(INPUT_ROWS,headers.v,ROWS+1,(const uint16_t *)(void *)headers.bytes,weights.v,TERMS,&plan,&report)==invalid);
 assert(ROW16(INPUT_ROWS,headers.v,ROWS+1,lows.v,weights.v,UINT64_MAX,&plan,&report)==ZYNUM_NATIVE_OVERFLOW);
 headers.v[0]=h[0]|1;assert(PREPARE_ROW16()==invalid);headers.v[0]=h[0];
 headers.v[1]=tag|3;assert(PREPARE_ROW16()==invalid);
 headers.v[1]=(UINT64_C(4)<<32)|tag|3;assert(PREPARE_ROW16()==invalid);headers.v[1]=h[1];
 headers.v[2]=2;assert(PREPARE_ROW16()==invalid);
 headers.v[2]=(UINT64_C(1)<<32)|7;assert(PREPARE_ROW16()==invalid);
 headers.v[2]=tag|7;assert(PREPARE_ROW16()==invalid);headers.v[2]=h[2];
 headers.v[4]=tag|9;assert(PREPARE_ROW16()==invalid);headers.v[4]=h[4];
 lows.v[0]=UINT16_MAX;assert(PREPARE_ROW16()==invalid);lows.v[0]=1;
 weights.v[0]=NAN;assert(PREPARE_ROW16()==invalid);
 weights.v[0]=INFINITY;assert(PREPARE_ROW16()==invalid);weights.v[0]=1;
 if(sizeof(size_t)>4)
  assert(ROW16((UINT64_C(1)<<32)+1,headers.v,ROWS+1,lows.v,weights.v,TERMS,&plan,&report)==invalid);
 for(unsigned i=0;i<3;++i){
  assert(ROW16(INPUT_ROWS,headers.v,ROWS+1,lows.v,weights.v,TERMS,(zynum_native_prepared_rows_f64_v1**)aliases[i],&report)==invalid);
  assert(ROW16(INPUT_ROWS,headers.v,ROWS+1,lows.v,weights.v,TERMS,&plan,(zynum_native_report_v1*)aliases[i])==invalid);
  assert(!memcmp(saved[i],aliases[i],4096));
 }
 assert(!plan&&!memcmp(&report,&unchanged,sizeof report));
 for(unsigned i=0;i<3;++i){
  const unsigned allocs=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(PREPARE_ROW16()==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE&&!plan);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocs+1&&aliased_scratch.releases==releases+1);
  assert(!memcmp(saved[i],aliases[i],4096));
 }
 assert(PREPARE_ROW16()==ZYNUM_NATIVE_OK&&plan);
 const zynum_native_prepared_rows_f64_v1 *original=plan;
 assert(PREPARE_ROW16()==invalid&&plan==original);
 const unsigned actual_columns[]={65536,65535,65537,2,1,65537,65536,1,1};
 const unsigned ptr[]={0,3,7,7,9};
 double *x=malloc(INPUT_ROWS*8*sizeof(double));assert(x);
 for(unsigned width=1;width<=8;++width){
  double y[ROWS*8],expected[ROWS*8];
  for(unsigned j=0;j<INPUT_ROWS*width;++j)x[j]=((int)(j%29)-14)*0x1.0000000000001p-4;
  for(unsigned mode=0;mode<2;++mode){
   for(unsigned j=0;j<ROWS*width;++j)expected[j]=y[j]=(j+1)*.125;
   for(unsigned r=0;r<ROWS;++r)for(unsigned t=ptr[r];t<ptr[r+1];++t)
    for(unsigned j=0;j<width;++j){
     const double v=x[actual_columns[t]*width+j];
     if(mode)expected[r*width+j]=fma(weights.v[t],v,expected[r*width+j]);
     else {volatile double product=weights.v[t]*v;expected[r*width+j]+=product;}
    }
   zynum_native_panel_f64_v1 panel={1,sizeof panel,mode?ZYNUM_NATIVE_PANEL_FUSED:ZYNUM_NATIVE_PANEL_SEPARATE,0,width,x,INPUT_ROWS*width,y,ROWS*width};
   for(unsigned i=0;i<3;++i){
    panel.output=aliases[i];
    assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==invalid);
    panel.output=y;
    assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,(zynum_native_report_v1*)aliases[i])==invalid);
    if(width==1&&mode==0){
     const unsigned allocs=aliased_scratch.allocations,releases=aliased_scratch.releases;
     aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
     assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
     aliased_scratch.address=NULL;
     assert(aliased_scratch.allocations==allocs+1&&aliased_scratch.releases==releases+1);
     assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
     assert(!memcmp(y,(double[]){.125,.25,.375,.5},sizeof(double)*ROWS));
     assert(!memcmp(saved[i],aliases[i],4096));
    }
   }
   assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
   assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&!memcmp(y,expected,ROWS*width*sizeof(double)));
  }
 }
 free(x);
 for(unsigned i=0;i<3;++i)
  assert(zynum_native_release_rows_f64_v1(context,&plan,(zynum_native_report_v1*)aliases[i])==invalid&&plan==original);
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 for(unsigned i=0;i<3;++i)assert(!memcmp(saved[i],aliases[i],4096));
 if(sizeof(size_t)>4){
  const uint64_t max_header[]={UINT64_C(0xffffffff)<<32,1};
  const uint16_t max_index[]={0};const double value[]={1};
  assert(ROW16(UINT64_C(1)<<32,max_header,2,max_index,value,1,&plan,&report)==ZYNUM_NATIVE_OK&&plan);
  assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
  const uint16_t beyond[]={1};
  assert(ROW16(UINT64_C(1)<<32,max_header,2,beyond,value,1,&plan,&report)==invalid);
 }
 const uint64_t empty_offsets[]={0,0,0};
 assert(ROW16(0,empty_offsets,3,NULL,NULL,0,&plan,&report)==ZYNUM_NATIVE_OK&&plan);
 double empty_output[]={-0.,0.};
 zynum_native_panel_f64_v1 empty_panel={1,sizeof empty_panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,1,NULL,0,empty_output,2};
 assert(zynum_native_accumulate_prepared_f64_v1(context,&empty_panel,plan,&report)==ZYNUM_NATIVE_OK);
 assert(!memcmp(empty_output,(double[]){-0.,0.},sizeof empty_output));
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
#undef PREPARE_ROW16
#undef ROW16
 printf("native borrowed row16 CSR passed ordered pages, mixed widths, validation and provider rollback\n");
}

static void borrowed_compact_csr_case(void *context) {
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 union { _Alignas(64) unsigned char backing[4096]; uint64_t values[5]; } offsets;
 union { _Alignas(64) unsigned char backing[4096]; uint32_t values[4]; } columns;
 union { _Alignas(64) unsigned char backing[4096]; double values[4]; } weights;
 memset(&offsets,0x52,sizeof offsets);memset(&columns,0x53,sizeof columns);
 memset(&weights,0x54,sizeof weights);
 memcpy(offsets.values,(uint64_t[]){0,2,2,3,4},sizeof offsets.values);
 memcpy(columns.values,(uint32_t[]){1,0,1,0},sizeof columns.values);
 memcpy(weights.values,(double[]){2,.5,-1,7},sizeof weights.values);
 unsigned char saved[3][4096];
 void *aliases[]={offsets.backing,columns.backing,weights.backing};
 for(unsigned i=0;i<3;++i)memcpy(saved[i],aliases[i],4096);
 zynum_native_report_v1 report;
 memset(&report,0xa6,sizeof report);
 const zynum_native_report_v1 unchanged=report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
#define COMPACT(rows,ptr,n,idx,val,terms,out,rep) zynum_native_prepare_borrowed_csr_u32_f64_v1( \
 context,rows,ptr,n,idx,val,terms,out,rep)
#define PREPARE_COMPACT() COMPACT(2,offsets.values,5,columns.values,weights.values,4,&plan,&report)
 offsets.values[2]=1;assert(PREPARE_COMPACT()==invalid);offsets.values[2]=2;
 columns.values[3]=2;assert(PREPARE_COMPACT()==invalid);columns.values[3]=0;
 assert(COMPACT(2,offsets.values,0,columns.values,weights.values,4,&plan,&report)==invalid);
 assert(COMPACT(2,offsets.values,5,NULL,weights.values,4,&plan,&report)==invalid);
 assert(COMPACT(2,offsets.values,5,columns.values,NULL,4,&plan,&report)==invalid);
 assert(COMPACT(2,offsets.values,5,(const uint32_t *)(void *)(columns.backing+1),
  weights.values,4,&plan,&report)==invalid);
 assert(COMPACT(2,offsets.values,5,columns.values,
  (const double *)(void *)(weights.backing+1),4,&plan,&report)==invalid);
 assert(COMPACT(2,offsets.values,5,columns.values,weights.values,UINT64_MAX,&plan,&report)==ZYNUM_NATIVE_OVERFLOW);
 if(sizeof(size_t)>4)
  assert(COMPACT(UINT64_C(4294967297),offsets.values,5,columns.values,weights.values,4,&plan,&report)==invalid);
 for(unsigned i=0;i<3;++i){
  assert(COMPACT(2,offsets.values,5,columns.values,weights.values,4,
   (zynum_native_prepared_rows_f64_v1 **)aliases[i],&report)==invalid);
  assert(COMPACT(2,offsets.values,5,columns.values,weights.values,4,
   &plan,(zynum_native_report_v1 *)aliases[i])==invalid);
  assert(!memcmp(saved[i],aliases[i],4096));
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(PREPARE_COMPACT()==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE&&!plan);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
  assert(!memcmp(saved[i],aliases[i],4096));
 }
 assert(!plan);
 memset(&report,0xa6,sizeof report);
 assert(PREPARE_COMPACT()==ZYNUM_NATIVE_OK&&plan);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.callbacks_started==0);
 const zynum_native_prepared_rows_f64_v1 *original_plan=plan;
 assert(PREPARE_COMPACT()==invalid&&plan==original_plan);
 const double input[]={2,3};
 double output[]={11,12,13,14},initial[4];memcpy(initial,output,sizeof output);
 zynum_native_panel_f64_v1 panel={1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,1,input,2,output,4};
 memset(&report,0xa6,sizeof report);
 for(unsigned i=0;i<3;++i){
  panel.output=aliases[i];
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==invalid);
  panel.output=output;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,
    (zynum_native_report_v1*)aliases[i])==invalid);
  assert(zynum_native_release_rows_f64_v1(context,&plan,
    (zynum_native_report_v1*)aliases[i])==invalid&&plan==original_plan);
  assert(!memcmp(&report,&unchanged,sizeof report));
  assert(!memcmp(output,initial,sizeof output)&&!memcmp(saved[i],aliases[i],4096));
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
  assert(!memcmp(output,initial,sizeof output)&&!memcmp(saved[i],aliases[i],4096));
  memset(&report,0xa6,sizeof report);
 }
 assert(zynum_native_gather_prepared_f64_v1(context,&panel,plan,&report)==invalid);
 assert(!memcmp(&report,&unchanged,sizeof report));
 assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
 assert(!memcmp(output,(double[]){18,12,10,28},sizeof output));
 assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
 assert(!memcmp(output,(double[]){25,12,7,42},sizeof output));
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 for(unsigned i=0;i<3;++i)assert(!memcmp(saved[i],aliases[i],4096));
 const uint64_t empty_offsets[]={0,0,0};
 assert(COMPACT(0,empty_offsets,3,NULL,NULL,0,&plan,&report)==ZYNUM_NATIVE_OK&&plan);
 double empty_output[]={-0.,0.};
 panel.input=NULL;panel.input_elements=0;panel.output=empty_output;panel.output_elements=2;
 assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
 assert(!memcmp(empty_output,(double[]){-0.,0.},sizeof empty_output));
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
#undef PREPARE_COMPACT
#undef COMPACT
 printf("native borrowed u32 CSR passed validation, alias rejection, provider rollback and release\n");
}

/* Keep a nonzero accumulator and a mix of disjoint, repeated and empty
   rows. The two-worker team must leave no holes when a dense prefix shifts
   the prepared partition far from the equal-row cut. */
static void borrowed_skewed_csr_case(void *context) {
 enum { N=256,K=13,W=4,MAX_TERMS=32*19+N };
 uint64_t offsets[N+1]={0},headers[N+1]={0};
 uint32_t indices[MAX_TERMS];uint16_t lows[MAX_TERMS];
 double beta[MAX_TERMS],input[K*W],output[N*W],reference[N*W];
 zynum_native_row_term_f64_v1 terms[MAX_TERMS];
 unsigned nnz=0;
 for(unsigned row=0;row<N;++row){
  const unsigned count=row<32?19:(row%3==0);
  for(unsigned j=0;j<count;++j){
   indices[nnz]=(row+5*j)%K;
   beta[nnz]=((int)(nnz%23)-11)/13.;
   terms[nnz]=(zynum_native_row_term_f64_v1){indices[nnz],beta[nnz]};
   ++nnz;
  }
  offsets[row+1]=nnz;
  uint32_t base=count?indices[offsets[row]]:0;
  for(uint64_t j=offsets[row];j<nnz;++j)if(indices[j]<base)base=indices[j];
  headers[row]=((uint64_t)base<<32)|offsets[row];
  for(uint64_t j=offsets[row];j<nnz;++j)lows[j]=(uint16_t)(indices[j]-base);
 }
 headers[N]=nnz;
 for(unsigned i=0;i<K*W;++i)input[i]=((int)(i%17)-8)/7.;
 zynum_native_report_v1 report;
 zynum_native_prepared_rows_f64_v1 *plans[3]={NULL,NULL,NULL};
 assert(zynum_native_prepare_borrowed_rows_f64_v1(
   context,K,offsets,N+1,terms,nnz,&plans[0],&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_prepare_borrowed_csr_u32_f64_v1(
   context,K,offsets,N+1,indices,beta,nnz,&plans[1],&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_prepare_borrowed_csr_row16_f64_v1(
   context,K,headers,N+1,lows,beta,nnz,&plans[2],&report)==ZYNUM_NATIVE_OK);
 const unsigned modes[]={ZYNUM_NATIVE_PANEL_SEPARATE,ZYNUM_NATIVE_PANEL_FUSED};
 for(unsigned mode=0;mode<2;++mode){
  zynum_native_panel_f64_v1 panel={1,sizeof panel,modes[mode],0,W,input,K*W,output,N*W};
  for(unsigned row=0;row<N;++row)for(unsigned col=0;col<W;++col){
   double sum=(row*W+col+1)/11.;
   for(uint64_t j=offsets[row];j<offsets[row+1];++j){
    const double x=input[indices[j]*W+col];
    if(mode)sum=fma(beta[j],x,sum);
    else {volatile double product=beta[j]*x;sum+=product;}
   }
   reference[row*W+col]=sum;
  }
  for(unsigned kind=0;kind<3;++kind){
   for(unsigned i=0;i<N*W;++i)output[i]=(i+1)/11.;
   assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plans[kind],&report)==ZYNUM_NATIVE_OK);
   assert(report.callbacks_started==2&&report.callbacks_completed==2);
   assert(!memcmp(output,reference,sizeof output));
  }
 }
 /* Equal-row partitioning also computes the correct answer. Bound the
    peak work (rows + terms) for every split consistent with the nonzero
    rows. Even the least favorable cut must save at least one eighth. */
 const uint64_t total=N+offsets[N],half=N/2+offsets[N/2];
 const uint64_t peak=half>total-half?half:total-half;
 zynum_native_panel_f64_v1 panel={1,sizeof panel,modes[0],0,W,input,K*W,output,N*W};
 for(unsigned kind=0;kind<3;++kind){
  memset(output,0,sizeof output);
  csr_probe=(struct csr_probe){output,reference,sizeof output,2};
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,plans[kind],&report)==ZYNUM_NATIVE_OK);
  csr_probe.partial=NULL;
  assert(csr_probe.first<2&&report.callbacks_completed==2);
  unsigned lo=0,hi=N;
  const double zero[W]={0};
  for(unsigned row=0;row<N;++row){
   const unsigned j=row*W;
   if(!memcmp(output+j,zero,sizeof zero))continue;
   const int done=!memcmp(reference+j,output+j,sizeof zero);
   assert(done||!memcmp(reference+j,zero,sizeof zero));
   if(done==(csr_probe.first==0))lo=row+1;
   else if(hi==N)hi=row;
  }
  assert(lo<=hi&&8*(hi+offsets[hi])<=7*peak&&8*(total-lo-offsets[lo])<=7*peak);
 }
 for(unsigned i=0;i<3;++i)
  assert(zynum_native_release_rows_f64_v1(context,&plans[i],&report)==ZYNUM_NATIVE_OK&&!plans[i]);
}

static void borrowed_rows_w8_case(void *context) {
 enum { N=4,W=8,SIZE=N*W };
 const int64_t sx[]={1,1,-1,-1},sy[]={2,2,-2,-2},sz[]={0,0};
 const double diag[]={1.25,-.5,3.,2.5},weights[]={0,.25,0,.5,0,-.75},corr[]={.5,2.,1.,-1.};
 const zynum_native_stencil_f64_v1 spec={
  1,sizeof spec,{2,2,1},1,{sx,sy,sz},{4,4,2},diag,weights,corr,4,6,4,2
 };
 const uint64_t offsets[]={0,4,8,8,12};
 const zynum_native_row_term_f64_v1 terms[]={
  {1,1},{0,-.25},{1,-1},{2,0},
  {1,.25},{0,2},{1,0},{2,-1},
  {0,2},{2,-.5},{1,1},{0,-1}
 };
 uint32_t indices[12];uint16_t lows[12];double beta[12];
 for(unsigned i=0;i<12;++i){indices[i]=(uint32_t)terms[i].index;lows[i]=(uint16_t)terms[i].index;beta[i]=terms[i].weight;}
 double input[SIZE],coef[3*W],previous[SIZE],reference[SIZE],output[5][SIZE],series[5][SIZE];
 for(unsigned i=0;i<SIZE;++i){
  input[i]=((int)(i%17)-8)/7.;previous[i]=((int)(i%19)-9)/11.;
 }
 for(unsigned i=0;i<3*W;++i)coef[i]=((int)(i%13)-6)/3.;
 zynum_native_report_v1 report;
 zynum_native_prepared_rows_f64_v1 *plans[5]={NULL,NULL,NULL,NULL,NULL};
 assert(zynum_native_prepare_rows_f64_v1(context,3,offsets,N+1,terms,12,&plans[0],&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_prepare_borrowed_rows_f64_v1(context,3,offsets,N+1,terms,12,&plans[1],&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_prepare_borrowed_csr_u32_f64_v1(context,3,offsets,N+1,indices,beta,12,&plans[2],&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_prepare_borrowed_csr_row16_f64_v1(context,3,offsets,N+1,lows,beta,12,&plans[3],&report)==ZYNUM_NATIVE_OK);
 /* Three rows in the first tile and one in the last. A two-way stencil
    partition may split the first tile; the empty third row must still finish. */
 const uint64_t tile_boundaries[]={0,0,0,8,8,8,12,12,12};
 uint32_t tile_groups[36];uint16_t tile_points[12];uint64_t tile_weights[12];
 for(unsigned row=0;row<N;++row)for(uint64_t t=offsets[row];t<offsets[row+1];++t){
  tile_groups[3*t]=indices[t];tile_groups[3*t+1]=1;tile_groups[3*t+2]=1;
  tile_points[t]=(uint16_t)(row%3);tile_weights[t]=t;
 }
 assert(zynum_native_prepare_borrowed_tiled_scatter_f64_v1(context,3,N,3,
   tile_boundaries,9,tile_groups,36,tile_points,12,tile_weights,12,beta,12,&plans[4],&report)==ZYNUM_NATIVE_OK);
 const unsigned modes[]={ZYNUM_NATIVE_PANEL_SEPARATE,ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS,ZYNUM_NATIVE_PANEL_FUSED};
 for(unsigned arithmetic=0;arithmetic<3;++arithmetic){
  zynum_native_panel_f64_v1 panel={1,sizeof panel,modes[arithmetic],0,W,input,SIZE,reference,SIZE};
  assert(zynum_native_periodic_stencil_f64_v1(context,&panel,&spec,&report)==ZYNUM_NATIVE_OK);
  panel.input=coef;panel.input_elements=3*W;
  if(panel.arithmetic==ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS)panel.arithmetic=ZYNUM_NATIVE_PANEL_SEPARATE;
  assert(zynum_native_accumulate_rows_f64_v1(context,&panel,offsets,N+1,terms,12,&report)==ZYNUM_NATIVE_OK);
  panel.input=input;panel.input_elements=SIZE;panel.arithmetic=modes[arithmetic];
  for(unsigned mode=0;mode<3;++mode){
   for(unsigned kind=0;kind<5;++kind){
    panel.output=output[kind];
    for(unsigned j=0;j<SIZE;++j)series[kind][j]=-1.25;
    const zynum_native_panel_step_f64_v1 step={
     1,sizeof step,mode==2,0,previous,SIZE,mode?series[kind]:NULL,mode?SIZE:0,mode==2?1.+0x1p-27:0.
    };
    assert(zynum_native_periodic_stencil_accumulate_prepared_f64_v1(
      context,&panel,&spec,plans[kind],coef,3*W,&step,&report)==ZYNUM_NATIVE_OK);
    assert(report.callbacks_started==report.callbacks_completed&&report.callbacks_started>0);
    for(unsigned j=0;j<SIZE;++j){
     volatile double twice=2.*reference[j];
     const double expected=twice-previous[j];
     assert(output[kind][j]==expected);
     volatile double weighted=(1.+0x1p-27)*expected;
     assert(series[kind][j]==(mode==2?-1.25+weighted:mode?expected:-1.25));
    }
   }
   assert(!memcmp(output[0],output[1],sizeof output[0]));
   assert(!memcmp(series[0],series[1],sizeof series[0]));
   assert(!memcmp(output[0],output[2],sizeof output[0]));
   assert(!memcmp(series[0],series[2],sizeof series[0]));
   assert(!memcmp(output[0],output[3],sizeof output[0]));
   assert(!memcmp(series[0],series[3],sizeof series[0]));
   assert(!memcmp(output[0],output[4],sizeof output[0]));
   assert(!memcmp(series[0],series[4],sizeof series[0]));
  }
 }
 for(unsigned i=0;i<5;++i)
  assert(zynum_native_release_rows_f64_v1(context,&plans[i],&report)==ZYNUM_NATIVE_OK&&!plans[i]);
 printf("native borrowed F64 W8 recurrence and empty rows matched copied and ordered scalar paths\n");
}

static void prepared_gather_case(void *context,int borrowed) {
 zynum_native_status (*prepare)(void*,uint64_t,const zynum_native_indexed_row_f64_v1*,
  uint64_t,zynum_native_prepared_rows_f64_v1**,zynum_native_report_v1*)=borrowed?
  zynum_native_prepare_borrowed_gather_f64_v1:zynum_native_prepare_gather_f64_v1;
 enum { N = 11, M = 3, STRIDE = 17 };
 int64_t idx[3]={2,1,2};
 double weights[N][3];
 zynum_native_indexed_row_f64_v1 rows[N];
 for(int i=0;i<N;i++){
  weights[i][0]=1+0x1p-27;
  weights[i][1]=(i-5)*0.25;
  weights[i][2]=-1.;
  rows[i]=(zynum_native_indexed_row_f64_v1){idx,weights[i],i<8?3:i-8};
 }
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 zynum_native_report_v1 report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
 const unsigned before=atomic_load(&bulk_calls);
 idx[0]=-1;
 assert(prepare(context,M,rows,N,&plan,&report)==invalid&&!plan);
 idx[0]=M;
 assert(prepare(context,M,rows,N,&plan,&report)==invalid&&!plan);
 idx[0]=2;
 assert(prepare(context,M,rows,N,
     (zynum_native_prepared_rows_f64_v1**)(void*)idx,&report)==invalid&&!plan&&idx[0]==2);
 assert(prepare(context,M,rows,N,&plan,&report)==ZYNUM_NATIVE_OK&&plan);
 assert(report.callbacks_completed==0&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
 assert(prepare(context,M,rows,N,&plan,&report)==invalid&&plan);
 assert(atomic_load(&bulk_calls)==before);
 double input[M*STRIDE],expected[N*STRIDE],out[N*STRIDE];
 for(int j=0;j<M*STRIDE;++j)input[j]=(j%13-6)*0.345;
 zynum_native_panel_f64_v1 p={ZYNUM_NATIVE_ABI_VERSION,sizeof p,ZYNUM_NATIVE_PANEL_FUSED,0,
     STRIDE,input,M*STRIDE,out,N*STRIDE};
 assert(zynum_native_accumulate_prepared_f64_v1(context,&p,plan,&report)==invalid);
 assert(atomic_load(&bulk_calls)==before);
 for(int i=0;i<2;++i){
  p.arithmetic=i?ZYNUM_NATIVE_PANEL_FUSED:ZYNUM_NATIVE_PANEL_SEPARATE;
  p.width=i?STRIDE:4;
  p.input_elements=M*p.width;
  p.output_elements=N*p.width;
  p.output=expected;
  assert(zynum_native_gather_rows_f64_v1(context,&p,rows,N,&report)==ZYNUM_NATIVE_OK);
  p.output=out;
  if(i&&!borrowed){idx[0]=999;memset(weights,0,sizeof weights);memset(rows,0,sizeof rows);}
  memset(out,0xa3,sizeof out);
  assert(zynum_native_gather_prepared_f64_v1(context,&p,plan,&report)==ZYNUM_NATIVE_OK);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.callbacks_started>0);
  assert(report.callbacks_started==report.callbacks_completed);
  assert(!memcmp(out,expected,p.output_elements*sizeof(double)));
  double factors[N];
  const unsigned n=atomic_load(&bulk_calls);
  for(unsigned k=0;k<N;k++) factors[k]=k%2?(k+1)*.3:-1.;
  assert(zynum_native_gather_scaled_prepared_f64_v1(context,&p,plan,factors,N-1,&report)==invalid);
  assert(zynum_native_gather_scaled_prepared_f64_v1(context,&p,plan,out,N,&report)==invalid);
  assert(zynum_native_gather_scaled_prepared_f64_v1(context,&p,plan,NULL,N,&report)==invalid);
  assert(atomic_load(&bulk_calls)==n&&!memcmp(out,expected,p.output_elements*sizeof(double)));
  for(unsigned r=1;r<=2;r++){
   factors[0]=r==1?0.:-1.5;
   assert(zynum_native_gather_scaled_prepared_f64_v1(context,&p,plan,factors,N,&report)==ZYNUM_NATIVE_OK);
   assert(atomic_load(&bulk_calls)==n+r);
   for(unsigned k=0;k<p.output_elements;k++){
    const double scaled=(0.+expected[k])*factors[k/p.width];
    assert(!memcmp(&out[k],&scaled,sizeof scaled));
   }
  }
  p.input_elements-=p.width;
  assert(zynum_native_gather_prepared_f64_v1(context,&p,plan,&report)==invalid);
 }
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 assert(prepare(context,0,NULL,0,&plan,&report)==ZYNUM_NATIVE_OK&&plan);
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 printf("native %s F64 gather passed immutable replay, width changes and kind checks\n",borrowed?"borrowed":"prepared");
}

static void borrowed_gather_contract_case(void *context,unsigned tasks) {
 enum { N=11,M=4,MAX_W=33,T=128 };
 /* Distinct storage spans in an otherwise contiguous allocation, with a
    writable gap between them. No false-positive bounding-box alias. */
 union {
  _Alignas(64) unsigned char backing[8192];
  struct { int64_t indices[T]; double gap[N*MAX_W]; _Alignas(64) double weight[T]; } values;
 } source;
 union { _Alignas(64) unsigned char backing[4096]; zynum_native_indexed_row_f64_v1 rows[N]; } table;
 memset(&source,0x51,sizeof source);memset(&table,0x52,sizeof table);
 for(unsigned i=0;i<T;i++){source.values.indices[i]=i%M;source.values.weight[i]=((int)i%7-3)*0.125;}
 for(unsigned i=0;i<N;i++)table.rows[i]=(zynum_native_indexed_row_f64_v1){
  source.values.indices+(i>=8?2:0),source.values.weight, i==10?0:T-2
 };
 /* Partial overlapping prefixes, shifted weight ranges, empty row. */
 table.rows[8].weights=source.values.weight+1;
 table.rows[9].count=3;
 table.rows[10]=(zynum_native_indexed_row_f64_v1){NULL,NULL,0};
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
 zynum_native_report_v1 report;memset(&report,0xa6,sizeof report);
 const zynum_native_report_v1 unchanged=report;
#define PREPARE_GATHER() zynum_native_prepare_borrowed_gather_f64_v1( \
 context,M,table.rows,N,&plan,&report)
 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 source.values.indices[T-1]=M;
 assert(PREPARE_GATHER()==invalid&&!plan);
 source.values.indices[T-1]=(T-1)%M;
 table.rows[9].weights=NULL;
 assert(PREPARE_GATHER()==invalid&&!plan);
 table.rows[9].weights=source.values.weight;
 assert(zynum_native_prepare_borrowed_gather_f64_v1(context,M,table.rows,N,
  &plan,(zynum_native_report_v1*)(void*)source.values.weight)==invalid&&!plan);
 assert(zynum_native_prepare_borrowed_gather_f64_v1(context,M,table.rows,N,
  (zynum_native_prepared_rows_f64_v1**)(void*)table.rows,&report)==invalid);
 assert(!memcmp(&report,&unchanged,sizeof report)&&tn_trace.allocations==0);
 tn_trace.enabled=0;
 unsigned char saved_table[sizeof table];memcpy(saved_table,&table,sizeof table);
 int64_t saved_idx[T];memcpy(saved_idx,source.values.indices,sizeof saved_idx);
 double saved_weight[T];memcpy(saved_weight,source.values.weight,sizeof saved_weight);
 void *aliases[]={table.backing,source.values.indices,source.values.weight};
 for(unsigned i=0;i<3;i++){
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(PREPARE_GATHER()==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE&&!plan);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.cleanup_status==HETERIS_OK);
 }
 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 assert(PREPARE_GATHER()==ZYNUM_NATIVE_OK&&plan);
 const uint64_t borrowed_charge=tn_trace.charge;
 assert(tn_trace.allocations==1&&tn_trace.releases==0);
 tn_trace.enabled=0;
 /* Charge depends on row count, not the number of weights. */
 zynum_native_prepared_rows_f64_v1 *copy=NULL;
 tn_trace.enabled=1;
 assert(zynum_native_prepare_gather_f64_v1(context,M,table.rows,N,&copy,&report)==ZYNUM_NATIVE_OK&&copy);
 const uint64_t copied_charge=tn_trace.charge;
 tn_trace.enabled=0;
 assert(borrowed_charge<copied_charge);
 assert(zynum_native_release_rows_f64_v1(context,&copy,&report)==ZYNUM_NATIVE_OK);
 double input[M*MAX_W],output[N*MAX_W],expected[N*MAX_W],scale[N];
 for(unsigned i=0;i<M*MAX_W;i++)input[i]=((int)i%17-8)*0.33;
 for(unsigned i=0;i<N;i++)scale[i]=((int)i-5)*0.25;
 const zynum_native_panel_f64_v1 base={1,sizeof base,ZYNUM_NATIVE_PANEL_SEPARATE,0,1,input,M,output,N};
 zynum_native_panel_f64_v1 panel=base;
 memset(output,0x53,sizeof output);
 unsigned char saved_output[sizeof output];memcpy(saved_output,output,sizeof output);
 memset(&report,0xa6,sizeof report);
 const unsigned before=atomic_load(&bulk_calls);
 for(unsigned i=0;i<3;i++){
  panel.output=aliases[i];
  assert(zynum_native_gather_prepared_f64_v1(context,&panel,plan,&report)==invalid);
  panel=base;
  assert(zynum_native_gather_scaled_prepared_f64_v1(context,&panel,plan,scale,N,
   (zynum_native_report_v1*)aliases[i])==invalid);
  assert(zynum_native_release_rows_f64_v1(context,&plan,(zynum_native_report_v1*)aliases[i])==invalid&&plan);
  assert(!memcmp(&report,&unchanged,sizeof report));
  const unsigned allocations=aliased_scratch.allocations,releases=aliased_scratch.releases;
  aliased_scratch.address=aliases[i];aliased_scratch.capacity=4096;
  assert(zynum_native_gather_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
  aliased_scratch.address=NULL;
  assert(aliased_scratch.allocations==allocations+1&&aliased_scratch.releases==releases+1);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.cleanup_status==HETERIS_OK);
  memset(&report,0xa6,sizeof report);
  assert(!memcmp(output,saved_output,sizeof output));
 }
 assert(atomic_load(&bulk_calls)==before);
 const unsigned widths[]={1,4,8,16,32,MAX_W};
 for(unsigned mode=0;mode<2;mode++){
  for(unsigned w=0;w<sizeof widths/sizeof widths[0];w++){
   panel=base;panel.arithmetic=mode?ZYNUM_NATIVE_PANEL_FUSED:ZYNUM_NATIVE_PANEL_SEPARATE;
   panel.width=widths[w];panel.input_elements=M*panel.width;panel.output_elements=N*panel.width;
   panel.output=expected;
   assert(zynum_native_gather_rows_f64_v1(context,&panel,table.rows,N,&report)==ZYNUM_NATIVE_OK);
   panel.output=source.values.gap;
   assert(zynum_native_gather_prepared_f64_v1(context,&panel,plan,&report)==ZYNUM_NATIVE_OK);
   assert(report.callbacks_completed==tasks&&!memcmp(panel.output,expected,panel.output_elements*sizeof(double)));
   panel.output=output;
   assert(zynum_native_gather_scaled_prepared_f64_v1(context,&panel,plan,scale,N,&report)==ZYNUM_NATIVE_OK);
   for(unsigned i=0;i<panel.output_elements;i++){
    const double want=(0.+expected[i])*scale[i/panel.width];
    assert(!memcmp(&output[i],&want,sizeof want));
   }
  }
 }
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 assert(!memcmp(saved_table,&table,sizeof table)&&!memcmp(saved_idx,source.values.indices,sizeof saved_idx));
 assert(!memcmp(saved_weight,source.values.weight,sizeof saved_weight));
 printf("native borrowed F64 gather exact ranges, gap writes, provider rollback and charges: copied=%llu borrowed=%llu bytes\n",
  (unsigned long long)copied_charge,(unsigned long long)borrowed_charge);
#undef PREPARE_GATHER
}

static void combined_stencil_window_case(void *context,
 const zynum_native_stencil_f64_v1 *spec,const zynum_native_prepared_rows_f64_v1 *plan) {
 enum { MAX_W=34, SIZE=4*MAX_W, SLOTS=16 };
 double input[SIZE],previous[SIZE],coef[2*MAX_W],next[SIZE],expected[SIZE];
 double sums[SLOTS][SIZE],want[SLOTS][SIZE];
 zynum_native_window_term_f64_v1 terms[SLOTS];
 const unsigned modes[]={ZYNUM_NATIVE_PANEL_SEPARATE,ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS,ZYNUM_NATIVE_PANEL_FUSED};
 for(unsigned j=0;j<SIZE;j++){
  input[j]=1.+(j%17)/13.;
  previous[j]=1.+(j%5)/19.;
 }
 for(unsigned j=0;j<2*MAX_W;j++)coef[j]=((int)(j%11)-5)/23.;
 zynum_native_report_v1 report;
 zynum_native_panel_f64_v1 panel={1,sizeof panel,modes[0],0,2,input,8,next,8};
 zynum_native_panel_step_f64_v1 step={1,sizeof step,0,0,previous,8,NULL,0,-0.};
#define WINDOW_CALL(count) zynum_native_periodic_stencil_accumulate_window_f64_v1( \
      context,&panel,spec,plan,coef,2*panel.width,&step,terms,(count),&report)
 const unsigned widths[]={2,6,16,MAX_W};
 for(unsigned a=0;a<sizeof widths/sizeof widths[0];a++){
  const unsigned w=widths[a],n=4*w;
  panel.width=w;panel.input_elements=panel.output_elements=step.previous_elements=n;
  for(unsigned mode=0;mode<3;mode++){
   panel.arithmetic=modes[mode];
   zynum_native_panel_f64_v1 ref=panel;ref.output=expected;
   assert(zynum_native_periodic_stencil_f64_v1(context,&ref,spec,&report)==ZYNUM_NATIVE_OK);
   ref.input=coef;ref.input_elements=2*w;
   if(ref.arithmetic==ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS)ref.arithmetic=ZYNUM_NATIVE_PANEL_SEPARATE;
   assert(zynum_native_accumulate_prepared_f64_v1(context,&ref,plan,&report)==ZYNUM_NATIVE_OK);
   for(unsigned j=0;j<n;j++)expected[j]=2.*expected[j]-previous[j];
   for(unsigned j=n;j<SIZE;j++)expected[j]=next[j]=123.;
   const double *states[]={previous,input,expected};
   /* Every nonempty state mask and every legal phase subset, including
      both specialized alternating-phase paths at mask 7. */
   for(unsigned active=1;active<8;active++){
    for(unsigned k=0;k<SLOTS;k++){
     terms[k]=(zynum_native_window_term_f64_v1){sums[k],n,
       {1.+0x1p-27,-.375,.625},active,k&active};
     /* A skipped +0 product would erase this negative zero. */
     if(k==SLOTS-1)terms[k]=(zynum_native_window_term_f64_v1){sums[k],n,{-0.,0.,0.},1,0};
     for(unsigned j=0;j<SIZE;j++){
      sums[k][j]=want[k][j]=j>=n?456.:k==SLOTS-1?-0.:j%3==0?-0.:-(double)(j+1);
      if(j>=n)continue;
      for(unsigned m=0;m<3;m++){
       const unsigned bit=1u<<m;
       if(!(terms[k].active&bit))continue;
       const unsigned rotate=(terms[k].imaginary&bit)!=0;
       const double factor=rotate&&!(j&1)?-terms[k].weights[m]:terms[k].weights[m];
       volatile double product=factor*states[m][j^rotate];
       want[k][j]+=product;
      }
     }
    }
    /* Poison the recurrence and ensure exactly one provider admission. */
    for(unsigned j=0;j<n;j++)next[j]=NAN;
    const unsigned before=atomic_load(&bulk_calls);
    assert(WINDOW_CALL(SLOTS)==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==before+1);
    assert(report.callbacks_started>0&&report.callbacks_started==report.callbacks_completed);
    assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
    assert(!memcmp(next,expected,sizeof next)&&!memcmp(sums,want,sizeof sums));
   }
  }
 }
 /* Missing states must not contribute even when they are nonfinite.
    An active first term also tests separately rounded cancellation. */
 previous[0]=NAN;previous[1]=1.-0x1p-27;
 memset(sums,0,sizeof sums);
 sums[1][1]=sums[2][1]=-1.;sums[3][0]=1.;
 terms[0]=(zynum_native_window_term_f64_v1){sums[0],SIZE,{0.,.5,0.},2,0};
 terms[1]=(zynum_native_window_term_f64_v1){sums[1],SIZE,{1.+0x1p-27,0.,0.},1,0};
 terms[2]=(zynum_native_window_term_f64_v1){sums[2],SIZE,{1.+0x1p-27,0.,0.},7,2};
 terms[3]=(zynum_native_window_term_f64_v1){sums[3],SIZE,{1.+0x1p-27,0.,0.},7,5};
 assert(WINDOW_CALL(4)==ZYNUM_NATIVE_OK);
 assert(isnan(next[0])&&isnan(sums[1][0])&&sums[1][1]==0.);
 /* Exercise the rounding-sensitive cancellation in both accelerated
    alternating-phase paths with an active, zero-weight later term. */
 assert(sums[2][1]==0.&&sums[3][0]==0.);
 for(unsigned j=0;j<SIZE;j++)assert(sums[0][j]==.5*input[j]);
 previous[0]=previous[1]=1.;
 /* All invalid calls preserve both output buffers, the report, and
    provider admission. Use byte comparison even with nonfinite lanes. */
 memcpy(expected,next,sizeof next);memcpy(want,sums,sizeof sums);
 memset(&report,0xa6,sizeof report);
 unsigned char saved_report[sizeof report];memcpy(saved_report,&report,sizeof report);
 const unsigned before=atomic_load(&bulk_calls),callbacks=atomic_load(&callback_calls);
 const zynum_native_window_term_f64_v1 saved=terms[0];
 const zynum_native_panel_step_f64_v1 saved_step=step;
 const zynum_native_panel_f64_v1 saved_panel=panel;
#define REJECT_WINDOW(change,count) do { \
  terms[0]=saved;step=saved_step;panel=saved_panel;change; \
  assert(WINDOW_CALL(count)==ZYNUM_NATIVE_INVALID_ARGUMENT); \
  assert(atomic_load(&bulk_calls)==before&&atomic_load(&callback_calls)==callbacks); \
  assert(!memcmp(&report,saved_report,sizeof report)&&!memcmp(next,expected,sizeof next)); \
  assert(!memcmp(sums,want,sizeof sums)); \
 } while(0)
 REJECT_WINDOW((void)0,0);
 REJECT_WINDOW((void)0,17);
 REJECT_WINDOW(terms[0].active=0,1);
 REJECT_WINDOW(terms[0].active=8,1);
 REJECT_WINDOW(terms[0].imaginary=8,1);
 REJECT_WINDOW(terms[0].imaginary=1,1);
 REJECT_WINDOW(terms[0].weights[0]=NAN,1); /* inactive still requires finite */
 REJECT_WINDOW(terms[0].weights[1]=INFINITY,1);
 const double tail_weight=terms[SLOTS-1].weights[2];
 REJECT_WINDOW(terms[SLOTS-1].weights[2]=NAN,SLOTS);
 terms[SLOTS-1].weights[2]=tail_weight;
 REJECT_WINDOW(terms[0].elements=SIZE-1,1);
 REJECT_WINDOW(terms[0].output=NULL,1);
 REJECT_WINDOW(terms[0].output=next,1);
 REJECT_WINDOW(terms[0].output=sums[1]+1,2);
 REJECT_WINDOW(terms[0].output=input,1);
 REJECT_WINDOW(terms[0].output=previous,1);
 REJECT_WINDOW(terms[0].output=coef,1);
 REJECT_WINDOW(terms[0].output=(double*)(void*)plan,1);
 REJECT_WINDOW(terms[0].output=(double*)context,1);
 REJECT_WINDOW(terms[0].output=(double*)(void*)&report,1);
 REJECT_WINDOW(terms[0].output=(double*)(void*)&panel,1);
 REJECT_WINDOW(terms[0].output=(double*)(void*)&step,1);
 REJECT_WINDOW(terms[0].output=(double*)(void*)spec,1);
 REJECT_WINDOW(terms[0].output=(double*)(void*)&terms[1],2);
 REJECT_WINDOW(step.series=sums[2];step.series_elements=SIZE,1);
 REJECT_WINDOW(step.accumulate=1,1);
 REJECT_WINDOW(step.previous=sums[0],1);
 REJECT_WINDOW(panel.width=1,1);
#undef REJECT_WINDOW
 terms[0]=saved;step=saved_step;panel=saved_panel;
 assert(zynum_native_periodic_stencil_accumulate_window_f64_v1(
   context,&panel,spec,plan,coef,2*panel.width,NULL,terms,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(zynum_native_periodic_stencil_accumulate_window_f64_v1(
   context,&panel,spec,plan,coef,2*panel.width,&step,NULL,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(atomic_load(&bulk_calls)==before&&atomic_load(&callback_calls)==callbacks);
 assert(!memcmp(&report,saved_report,sizeof report)&&!memcmp(next,expected,sizeof next)&&!memcmp(sums,want,sizeof sums));
 /* A provider failure after one callback invalidates all destinations.
    Resubmission is safe after resetting them. */
 fail_after_callback=1;
 assert(WINDOW_CALL(2)==ZYNUM_NATIVE_CALLBACK_FAILURE);
 fail_after_callback=0;
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
 assert(report.callback_status==HETERIS_INVALID_ARGUMENT&&report.cleanup_status==HETERIS_OK);
 memset(sums,0,sizeof sums);
 assert(WINDOW_CALL(2)==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==before+2);
 for(unsigned j=0;j<SIZE;j++){
  assert(sums[0][j]==.5*input[j]);
  volatile double scaled=terms[1].weights[0]*previous[j];
  assert(sums[1][j]==scaled);
 }
 printf("native consecutive-state window passed masks, ordered arithmetic, disjointness, and failure recovery\n");
#undef WINDOW_CALL
}

static void combined_stencil_rows_case(void *context,prepare_rows_fn prepare) {
 const int64_t sx[]={1,1,-1,-1},sy[]={2,2,-2,-2},sz[]={0,0};
 const double diag[]={4,4,4,4},weights[]={NAN,2,NAN,3,NAN,-1},corr[]={2,2,2,2};
 const zynum_native_stencil_f64_v1 spec={
  1,sizeof spec,{2,2,1},1,{sx,sy,sz},{4,4,2},diag,weights,corr,4,6,4,2
 };
 const uint64_t offsets[]={0,2,2,3,5};
 const zynum_native_row_term_f64_v1 terms[]={{1,1},{0,-2},{1,.5},{0,1},{1,1}};
 const zynum_native_indexed_row_f64_v1 empty={NULL,NULL,0};
 const double grid[]={1,2,3,4,5,6,7,8},coef[]={7,5,2,-3};
 zynum_native_report_v1 report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL,*gather=NULL;
 assert(prepare(context,2,offsets,5,terms,5,&plan,&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_prepare_gather_f64_v1(context,2,&empty,1,&gather,&report)==ZYNUM_NATIVE_OK);
 double output[8],reference[8];
 zynum_native_panel_f64_v1 panel={1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,2,grid,8,output,8};
 const unsigned modes[]={ZYNUM_NATIVE_PANEL_SEPARATE,ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS,ZYNUM_NATIVE_PANEL_FUSED};
 for(unsigned int i=0;i<3;i++){
  panel.arithmetic=modes[i];
  zynum_native_panel_f64_v1 ref=panel;
  ref.output=reference;
  assert(zynum_native_periodic_stencil_f64_v1(context,&ref,&spec,&report)==ZYNUM_NATIVE_OK);
  ref.input=coef;ref.input_elements=4;
  if(ref.arithmetic==ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS)ref.arithmetic=ZYNUM_NATIVE_PANEL_SEPARATE;
  assert(zynum_native_accumulate_prepared_f64_v1(context,&ref,plan,&report)==ZYNUM_NATIVE_OK);
  const unsigned before=atomic_load(&bulk_calls);
  for(size_t k=0;k<8;k++)output[k]=NAN;
  assert(zynum_native_periodic_stencil_accumulate_prepared_f64_v1(
      context,&panel,&spec,plan,coef,4,NULL,&report)==ZYNUM_NATIVE_OK);
  assert(report.callbacks_started==report.callbacks_completed&&report.callbacks_started>0);
  assert(atomic_load(&bulk_calls)==before+1&&memcmp(output,reference,sizeof output)==0);
 }
 /* Both recurrence lanes and the optional series use this submission. */
 const double prev[]={3,1,2,1,2,4,-2,-3};
 double series[8];
 zynum_native_panel_step_f64_v1 step={1,sizeof step,0,0,prev,8,NULL,0,0};
#define STEP_CALL() zynum_native_periodic_stencil_accumulate_prepared_f64_v1( \
      context,&panel,&spec,plan,coef,4,&step,&report)
 for(unsigned mode=0;mode<3;mode++) {
  step.series=mode?series:NULL;step.series_elements=mode?8:0;
  step.accumulate=mode==2;step.weight=mode==2?.125:0.;
  for(unsigned j=0;j<8;j++)series[j]=7;
  const unsigned count=atomic_load(&bulk_calls);
  assert(STEP_CALL()==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==count+1);
  for(unsigned j=0;j<8;j++) {
   const double x=2*reference[j]-prev[j];
   assert(output[j]==x);
   assert(series[j]==(mode==2?7.+.125*x:mode?x:7.));
  }
 }
 /* A one-round multiply-add gives -2^-54 here, instead of zero. */
 double cancellation[8];
 for(unsigned j=0;j<8;j++) {
  cancellation[j]=2*reference[j]-(1.-0x1p-27);
  series[j]=-1.;
 }
 step.previous=cancellation;step.weight=1.+0x1p-27;
 for(unsigned m=0;m<3;m++) {
  panel.arithmetic=modes[m];
  for(unsigned j=0;j<8;j++) series[j]=-1.;
  assert(STEP_CALL()==ZYNUM_NATIVE_OK);
  for(unsigned j=0;j<8;j++) assert(output[j]==1.-0x1p-27&&series[j]==0.);
 }
 step.previous=prev;step.weight=-0.;step.accumulate=0;
 assert(STEP_CALL()==ZYNUM_NATIVE_OK);
 step.accumulate=1;step.weight=.125;
 memcpy(output,reference,sizeof output);
 double kept_series[8];memcpy(kept_series,series,sizeof series);
 zynum_native_panel_step_f64_v1 saved=step;
#define REJECT_STEP(change) do { \
  step=saved;change; \
  const unsigned count=atomic_load(&bulk_calls); \
  assert(STEP_CALL()==ZYNUM_NATIVE_INVALID_ARGUMENT&&atomic_load(&bulk_calls)==count); \
  assert(memcmp(kept_series,series,sizeof series)==0&&memcmp(output,reference,sizeof output)==0); \
 } while(0)
 REJECT_STEP(step.weight=NAN);
 REJECT_STEP(step.weight=INFINITY);
 REJECT_STEP(step.accumulate=0;step.weight=0x1p-1074);
 REJECT_STEP(step.accumulate=0;step.weight=-0x1p-1074);
 REJECT_STEP(step.series=(double*)(void*)grid);
 REJECT_STEP(step.series=(double*)(void*)coef);
 REJECT_STEP(step.series=(double*)(void*)plan);
 REJECT_STEP(step.series=(double*)context);
 REJECT_STEP(step.abi_version=2);
 REJECT_STEP(step.previous_elements=7);
 REJECT_STEP(step.previous=output);
 REJECT_STEP(step.series=output);
 REJECT_STEP(step.series=(double*)(void*)&step);
 REJECT_STEP(step.series=series;step.previous=series);
 REJECT_STEP(step.series=NULL);
 REJECT_STEP(step.series_elements=6);
 REJECT_STEP(step.series=(double*)(void*)&spec);
 if(prepare==zynum_native_prepare_borrowed_rows_f64_v1){
  REJECT_STEP(step.series=(double*)(void*)terms);
 }
#undef REJECT_STEP
#undef STEP_CALL
 /* Multiple weighted destinations share one recurrence and one submission. */
 {
  double sums[16][8], expect[16][8];
  zynum_native_series_term_f64_v1 series_terms[16];
  step=(zynum_native_panel_step_f64_v1){1,sizeof step,0,0,prev,8,NULL,0,-0.};
#define SERIES_CALL(count) zynum_native_periodic_stencil_accumulate_series_f64_v1( \
      context,&panel,&spec,plan,coef,4,&step,series_terms,(count),&report)
  for(unsigned m=0;m<3;m++) {
   panel.arithmetic=modes[m];
   for(unsigned k=0;k<16;k++) {
    const double weight=k%3==0?1.+0x1p-27:k%3==1?-.125:-0.;
    series_terms[k]=(zynum_native_series_term_f64_v1){sums[k],8,weight,k%2,0};
    for(unsigned j=0;j<8;j++) {
     const unsigned source=k%2?(j^1):j;
     const double x=2*reference[source]-prev[source];
     const double factor=k%2&&j%2==0?-weight:weight;
     volatile double product=factor*x;
     sums[k][j]=(j==0?-0.:j%2?-1.:7.);
     expect[k][j]=sums[k][j]+product;
    }
   }
   const unsigned count=atomic_load(&bulk_calls);
   assert(SERIES_CALL(16)==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==count+1);
   assert(report.callbacks_started==report.callbacks_completed&&report.callbacks_started>0);
   for(unsigned j=0;j<8;j++)assert(output[j]==2*reference[j]-prev[j]);
   assert(memcmp(sums,expect,sizeof sums)==0);
  }
  /* The required split product rounds a cancellation to zero in each
     destination, even with fused stencil and sparse row arithmetic. */
  step.previous=cancellation;
  for(unsigned k=0;k<2;k++) {
   series_terms[k].weight=1.+0x1p-27;
   for(unsigned j=0;j<8;j++)sums[k][j]=k==1&&j%2==0?1.:-1.;
  }
  assert(SERIES_CALL(2)==ZYNUM_NATIVE_OK);
  for(unsigned k=0;k<2;k++)for(unsigned j=0;j<8;j++)assert(sums[k][j]==0.);
  /* Validation preserves every output, report and provider admission. */
  step.previous=prev;
  double retained_output[8],retained_sums[16][8];
  memcpy(retained_output,output,sizeof output);memcpy(retained_sums,sums,sizeof sums);
  memset(&report,0xa6,sizeof report);
  unsigned char retained_report[sizeof report];memcpy(retained_report,&report,sizeof report);
  const unsigned count=atomic_load(&bulk_calls);
  const zynum_native_series_term_f64_v1 saved_term=series_terms[0];
  const zynum_native_panel_step_f64_v1 saved_step=step;
  const zynum_native_panel_f64_v1 saved_panel=panel;
#define REJECT_SERIES(change,n) do { \
   series_terms[0]=saved_term;step=saved_step;panel=saved_panel;change; \
   assert(SERIES_CALL(n)==ZYNUM_NATIVE_INVALID_ARGUMENT); \
   assert(atomic_load(&bulk_calls)==count&&!memcmp(&report,retained_report,sizeof report)); \
   assert(!memcmp(output,retained_output,sizeof output)&&!memcmp(sums,retained_sums,sizeof sums)); \
  } while(0)
  REJECT_SERIES((void)0,0);
  REJECT_SERIES((void)0,17);
  REJECT_SERIES(series_terms[0].weight=NAN,1);
  const double saved_tail_weight=series_terms[15].weight;
  REJECT_SERIES(series_terms[15].weight=NAN,16);
  series_terms[15].weight=saved_tail_weight;
  REJECT_SERIES(series_terms[0].weight=INFINITY,1);
  REJECT_SERIES(series_terms[0].imaginary=2,1);
  REJECT_SERIES(series_terms[0].reserved=1,1);
  REJECT_SERIES(series_terms[0].elements=7,1);
  REJECT_SERIES(series_terms[0].output=NULL,1);
  REJECT_SERIES(series_terms[0].output=output,1);
  REJECT_SERIES(series_terms[0].output=sums[1],2);
  REJECT_SERIES(series_terms[0].output=sums[1]+1,2);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)prev,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)grid,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)coef,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)weights,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)plan,1);
  REJECT_SERIES(series_terms[0].output=(double*)context,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)&report,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)&panel,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)&step,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)&spec,1);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)&series_terms[1],2);
  REJECT_SERIES(series_terms[0].output=(double*)(void*)series_terms,2);
  if(prepare==zynum_native_prepare_borrowed_rows_f64_v1){
   REJECT_SERIES(series_terms[0].output=(double*)(void*)terms,1);
  }
  REJECT_SERIES(step.series=series;step.series_elements=8,1);
  REJECT_SERIES(step.accumulate=1,1);
  REJECT_SERIES(step.previous=sums[0],1);
  REJECT_SERIES(panel.width=1,1);
#undef REJECT_SERIES
  series_terms[0]=saved_term;step=saved_step;panel=saved_panel;
  assert(zynum_native_periodic_stencil_accumulate_series_f64_v1(context,&panel,&spec,plan,coef,4,NULL,series_terms,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
  assert(zynum_native_periodic_stencil_accumulate_series_f64_v1(context,&panel,&spec,plan,coef,4,&step,NULL,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
  assert(atomic_load(&bulk_calls)==count&&!memcmp(&report,retained_report,sizeof report));
  assert(SERIES_CALL(1)==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==count+1);
  /* Partial completion invalidates every destination. Only a reset after
     quiescence makes another application of the series meaningful. */
  fail_after_callback=1;
  assert(SERIES_CALL(2)==ZYNUM_NATIVE_CALLBACK_FAILURE);
  fail_after_callback=0;
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
  assert(report.callback_status==HETERIS_INVALID_ARGUMENT&&report.cleanup_status==HETERIS_OK);
  assert(report.callbacks_started>0&&report.callbacks_started==report.callbacks_completed);
  assert(atomic_load(&bulk_calls)==count+2);
  memset(output,0,sizeof output);
  memset(sums,0,sizeof sums);
  assert(SERIES_CALL(2)==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==count+3);
  for(unsigned j=0;j<8;j++) {
   assert(output[j]==2*reference[j]-prev[j]);
   assert(sums[0][j]==series_terms[0].weight*output[j]);
   const double weight=(j&1)?series_terms[1].weight:-series_terms[1].weight;
   assert(sums[1][j]==weight*output[j^1]);
  }
  printf("native multi-series recurrence passed weighted and imaginary terms, disjointness, and single submission\n");
  memcpy(output,reference,sizeof output);
#undef SERIES_CALL
 }
 combined_stencil_window_case(context,&spec,plan);
 /* All readers, including external coefficient values, precede admission. */
 const unsigned before=atomic_load(&bulk_calls);
 memset(&report,0xa6,sizeof report);
 unsigned char kept[sizeof report];memcpy(kept,&report,sizeof kept);
#define COMBINED_BAD(h,c,n) do { \
  assert(zynum_native_periodic_stencil_accumulate_prepared_f64_v1( \
      context,&panel,&spec,(h),(c),(n),NULL,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT); \
  assert(memcmp(output,reference,sizeof output)==0&&memcmp(&report,kept,sizeof kept)==0); \
  assert(atomic_load(&bulk_calls)==before); \
 } while(0)
 COMBINED_BAD(NULL,coef,4);
 COMBINED_BAD(gather,coef,4);
 COMBINED_BAD(plan,NULL,4);
 COMBINED_BAD(plan,coef,2);
 COMBINED_BAD(plan,coef,3);
 COMBINED_BAD(plan,output+3,4);
 COMBINED_BAD(plan,(const double *)(const void *)&report,4);
 COMBINED_BAD(plan,(const double *)context,4);
 panel.output_elements=6;
 COMBINED_BAD(plan,coef,4);
#undef COMBINED_BAD
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 assert(zynum_native_release_rows_f64_v1(context,&gather,&report)==ZYNUM_NATIVE_OK&&!gather);
 printf("native F64 stencil and prepared accumulation passed single-batch and validation checks\n");
}

/* Scalar oracle for the contiguous device-product policy. A full XOR
   shuffle is emulated independently, including lanes unused by lane zero.
   Volatile intermediates prohibit contraction in the C reference. */
static void line_products_reference(size_t nx,size_t lines,unsigned w,unsigned fields,
 const double *seed,const double *next,const double *current,double weight,double *out)
{
 for(unsigned field=0;field<fields;++field)
  for(unsigned col=0;col<w;++col){
   double lane[256]={0},shuffled[256];
   for(size_t line=0;line<lines;++line){
    double partial=0;
    for(size_t x=0;x<nx;++x){
     const size_t i=(line*nx+x)*w+col;
     volatile double scaled=weight*(field?next[i]:seed[i]);
     volatile double term=scaled*(field==1?current[i]:next[i]);
     partial+=term;
    }
    lane[line%256]+=partial;
   }
   for(unsigned distance=16;distance;distance/=2){
    for(unsigned t=0;t<256;++t)shuffled[t]=lane[t]+lane[t^distance];
    memcpy(lane,shuffled,sizeof lane);
   }
   double result=lane[0];
   for(unsigned t=32;t<256;t+=32)result+=lane[t];
   out[field*w+col]=result;
  }
}

typedef zynum_native_status (*line_products_fn)(void *,const zynum_native_panel_f64_v1 *,
 const zynum_native_stencil_f64_v1 *,const zynum_native_prepared_rows_f64_v1 *,
 const double *,uint64_t,const zynum_native_panel_step_f64_v1 *,const double *,uint64_t,
 double,double *,uint64_t,zynum_native_report_v1 *);

static void combined_stencil_products_case(void *context,int by_line,prepare_rows_fn prepare) {
 const line_products_fn product_call=by_line?zynum_native_periodic_stencil_accumulate_line_products_f64_v1:
  zynum_native_periodic_stencil_accumulate_products_f64_v1;
 enum { NX=3, NY=3, NZ=2, N=NX*NY*NZ, MAX_W=32 };
 const int64_t sx[]={1,2,1,-1,-2,-1},sy[]={3,6,3,-3,-6,-3},sz[]={9,9,-9,-9};
 const double weights[]={0,.25,0,-.375,0,.5};
 double diag[N],corr[N];
 uint64_t offsets[3*MAX_W]={0};
 zynum_native_row_term_f64_v1 entries[3*MAX_W];
 for(unsigned row=0;row<N;row++){
  diag[row]=.75+(row%3)*.125;corr[row]=.25;
  offsets[row+1]=2*(row+1);
  entries[2*row]=(zynum_native_row_term_f64_v1){row%3,.125*(row+1)};
  entries[2*row+1]=(zynum_native_row_term_f64_v1){(row+1)%3,-.25};
 }
 const zynum_native_stencil_f64_v1 spec={
  1,sizeof spec,{NX,NY,NZ},1,{sx,sy,sz},{6,6,4},diag,weights,corr,N,6,N,1.5
 };
 zynum_native_report_v1 report;
 zynum_native_prepared_rows_f64_v1 *plan=NULL;
 assert(prepare(context,3,offsets,N+1,entries,2*N,&plan,&report)==ZYNUM_NATIVE_OK);
 double input[N*MAX_W],previous[N*MAX_W],seed[N*MAX_W],coef[3*MAX_W];
 double expected[N*MAX_W],output[N*MAX_W],series[N*MAX_W];
 for(unsigned i=0;i<N*MAX_W;i++){
  input[i]=((int)(i%57)-28)/23.;
  previous[i]=((int)(i%89)-44)/67.;
  seed[i]=((int)(i%101)-50)/43.;
 }
 for(unsigned i=0;i<3*MAX_W;i++)coef[i]=((int)(i%17)-8)/13.;
 const double weight=1.+0x1p-27;
 for(unsigned w=4;w<=MAX_W;w*=2){
  zynum_native_panel_f64_v1 panel={
   1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,w,input,N*w,expected,N*w
  };
  const zynum_native_panel_step_f64_v1 state_only={
   1,sizeof state_only,0,0,previous,N*w,NULL,0,0
  };
  zynum_native_panel_step_f64_v1 step=state_only;
  /* Ordinary calls keep one lease with the original state-only workspace. */
  uint64_t ordinary_charge=0;
  for(unsigned recurrence=0;recurrence<2;recurrence++){
   tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
   const unsigned before=atomic_load(&bulk_calls);
   assert(zynum_native_periodic_stencil_accumulate_prepared_f64_v1(
    context,&panel,&spec,plan,coef,3*w,recurrence?&step:NULL,&report)==ZYNUM_NATIVE_OK);
   assert(tn_trace.allocations==1&&tn_trace.releases==1&&atomic_load(&bulk_calls)==before+1);
   if(recurrence==0)ordinary_charge=tn_trace.charge;
   else assert(tn_trace.charge==ordinary_charge);
   tn_trace.enabled=0;
  }
  panel.output=output;
  double sums[3*MAX_W],first[3*MAX_W],reference[3*MAX_W]={0};
  for(unsigned i=0;i<N*w;i++){
   const unsigned lane=i%w;
   /* Keep the scale multiplication separately rounded for the reference. */
   volatile double weighted_seed=weight*seed[i],weighted_next=weight*expected[i];
   reference[lane]+=weighted_seed*expected[i];
   reference[w+lane]+=weighted_next*input[i];
   reference[2*w+lane]+=weighted_next*expected[i];
  }
  double line_reference[3*MAX_W];
  line_products_reference(NX,NY*NZ,w,3,seed,expected,input,weight,line_reference);
#define PRODUCTS(seed_ptr,seed_count,scale,result,count,step_ptr) \
  product_call(context,&panel,&spec,plan,coef,3*w,step_ptr,seed_ptr,seed_count,scale,result,count,&report)
  for(unsigned fields=1;fields<=3;fields+=2){
   const unsigned count=fields*w;
   for(unsigned repeat=0;repeat<2;repeat++){
    tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
    const unsigned before=atomic_load(&bulk_calls);
    assert(PRODUCTS(seed,N*w,weight,sums,count,&step)==ZYNUM_NATIVE_OK);
    assert(tn_trace.allocations==1&&tn_trace.releases==1&&atomic_load(&bulk_calls)==before+1);
    tn_trace.enabled=0;
    assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.callbacks_completed==2);
    assert(!memcmp(expected,output,N*w*sizeof *output));
    if(repeat==0)memcpy(first,sums,count*sizeof *sums);
    else assert(!memcmp(first,sums,count*sizeof *sums));
    if(by_line)assert(!memcmp(sums,line_reference,count*sizeof *sums));
    else for(unsigned j=0;j<count;j++)
     assert(fabs(sums[j]-reference[j])<1e-12*fmax(1.,fabs(reference[j])));
   }
   /* Reject partial aliases and incompatible descriptors before admission,
      preserving both destinations and the caller's report. */
   double unchanged[3*MAX_W];
   for(unsigned j=0;j<3*MAX_W;j++)sums[j]=unchanged[j]=-(double)(j+1);
   memset(&report,0xa6,sizeof report);
   const zynum_native_report_v1 kept=report;
   const unsigned before=atomic_load(&bulk_calls);
#define REJECT_PRODUCTS(call) do { \
   assert((call)==ZYNUM_NATIVE_INVALID_ARGUMENT); \
   assert(!memcmp(&report,&kept,sizeof report)&&!memcmp(sums,unchanged,sizeof sums)); \
   assert(!memcmp(expected,output,N*w*sizeof *output)&&atomic_load(&bulk_calls)==before); \
  } while(0)
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,sums,count+1,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w-1,weight,sums,count,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,NAN,sums,count,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,INFINITY,sums,count,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,output+1,count,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,seed+1,count,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,input+1,count,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,previous+1,count,&step));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,sums,count,NULL));
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,sums,2*w,&step));
   if(prepare==zynum_native_prepare_borrowed_rows_f64_v1){
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double*)(void*)offsets,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double*)(void*)entries,count,&step));
   }
   if(by_line){
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double *)(void *)&panel,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double *)(void *)&step,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double *)(void *)&spec,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double *)(void *)&report,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double *)(void *)plan,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,(double *)context,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,coef,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,diag,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,corr,count,&step));
    REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,NULL,count,&step));
   }
   step.series=series;step.series_elements=N*w;
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,sums,count,&step));
   step.accumulate=1;step.weight=.5;
   REJECT_PRODUCTS(PRODUCTS(seed,N*w,weight,sums,count,&step));
   step=state_only;
#undef REJECT_PRODUCTS
#if defined(PANEL_TEST_FP_CONTROLS)
   const panel_fp_controls caller_controls=panel_read_controls();
   panel_write_controls(caller_controls|panel_flush);
   assert(PRODUCTS(seed,N*w,weight,sums,count,&step)==ZYNUM_NATIVE_UNSUPPORTED);
   panel_write_controls(caller_controls);
   assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&atomic_load(&bulk_calls)==before);
   assert(!memcmp(expected,output,N*w*sizeof *output)&&!memcmp(sums,unchanged,sizeof sums));
   flush_caller_after_bulk=1;
   assert(PRODUCTS(seed,N*w,weight,sums,count,&step)==ZYNUM_NATIVE_UNSUPPORTED);
   flush_caller_after_bulk=0;
   panel_write_controls(caller_controls);
   assert(report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
   assert(!memcmp(sums,unchanged,sizeof sums));
#endif
   /* Quiescent callback failure leaves sums unpublished, even if workers
      completed some or all recurrence entries before reporting failure. */
   fail_after_callback=1;
   assert(PRODUCTS(seed,N*w,weight,sums,count,&step)==ZYNUM_NATIVE_CALLBACK_FAILURE);
   fail_after_callback=0;
   assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
   assert(report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
   assert(!memcmp(sums,unchanged,sizeof sums));
   assert(PRODUCTS(seed,N*w,weight,sums,count,&step)==ZYNUM_NATIVE_OK);
   assert(!memcmp(sums,first,count*sizeof *sums));
   assert(!memcmp(expected,output,N*w*sizeof *output));
  }
#undef PRODUCTS
 }
 assert(zynum_native_release_rows_f64_v1(context,&plan,&report)==ZYNUM_NATIVE_OK&&!plan);
 printf("native recurrence %s products passed reductions, replay, one lease, alias and callback rejection\n",by_line?"line":"task");
}

/* Run the installed line-product entry against a state-only native H step
   and an independent scalar reduction. The order-6 shape is large enough
   for the x86 strip-major traversal when its optimized kernel is enabled. */
static void line_products_grid_case(heteris_rp_token provider,void *contexts[2],
 uint64_t permanent,uint64_t budget,size_t nx,size_t ny,size_t nz,unsigned order,int witness,prepare_rows_fn prepare)
{
 const size_t lines=ny*nz,rows=nx*lines;
 const unsigned max_width=witness?4:32;
 const size_t capacity=rows*max_width;
 const double sentinel=-0x1.5p40;
 const uint32_t modes[]={ZYNUM_NATIVE_PANEL_SEPARATE,ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS,ZYNUM_NATIVE_PANEL_FUSED};
 const size_t dims[]={nx,ny,nz},strides[]={1,nx,nx*ny};
 int64_t *axes[3]={0};
 uint64_t counts[3]={0};
 for(unsigned a=0;a<3;++a){
  counts[a]=dims[a]*2*order;
  axes[a]=malloc(counts[a]*sizeof *axes[a]);assert(axes[a]);
  for(size_t j=0;j<dims[a];++j)
   for(unsigned d=1;d<=order;++d){
    const size_t forward=(j+d%dims[a])%dims[a],backward=(j+dims[a]-d%dims[a])%dims[a];
    const size_t i=j*2*order+2*(d-1);
    axes[a][i]=((int64_t)forward-(int64_t)j)*(int64_t)strides[a];
    axes[a][i+1]=((int64_t)backward-(int64_t)j)*(int64_t)strides[a];
   }
 }
 double *diag=malloc(rows*sizeof *diag),*corr=malloc(rows*sizeof *corr);
 uint64_t *offsets=malloc((rows+1)*sizeof *offsets);
 zynum_native_row_term_f64_v1 *terms=malloc(rows*sizeof *terms);
 double *input=malloc(capacity*sizeof *input),*previous=malloc(capacity*sizeof *previous);
 double *seed=malloc(capacity*sizeof *seed),*expected=malloc(capacity*sizeof *expected);
 double *out=malloc((capacity+2)*sizeof *out);
 assert(diag&&corr&&offsets&&terms&&input&&previous&&seed&&expected&&out);
 double weights[3*7]={0},coef[3*32];
 for(unsigned a=0;a<3;++a)
  for(unsigned d=1;d<=order;++d)
   weights[a*(order+1)+d]=witness?0.:((a+d)%2?1.:-1.)/(double)(32*(d+1));
 offsets[0]=0;
 for(size_t row=0;row<rows;++row){
  diag[row]=witness?.5:.75+.03125*(row%7);
  corr[row]=witness?0.:-.03125*(row%3);
  terms[row]=(zynum_native_row_term_f64_v1){row%3,(double)((int)(row%7)-3)*.0625};
  offsets[row+1]=row+1;
 }
 const zynum_native_stencil_f64_v1 spec={
  1,sizeof spec,{nx,ny,nz},order,{axes[0],axes[1],axes[2]},{counts[0],counts[1],counts[2]},
  diag,weights,corr,rows,3*(order+1),rows,1.
 };
 zynum_native_report_v1 report;
 zynum_native_prepared_rows_f64_v1 *plans[2]={0};
 uint64_t used=permanent;
 for(unsigned p=0;p<2;++p){
  tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
  assert(prepare(contexts[p],3,offsets,rows+1,terms,rows,&plans[p],&report)==ZYNUM_NATIVE_OK);
  assert(tn_trace.allocations==1&&tn_trace.releases==0);
  used+=tn_trace.charge;tn_trace.enabled=0;
 }
 unsigned successes=0;
 for(unsigned w=4;w<=max_width;w*=2){
  const size_t n=rows*w;
  for(size_t i=0;i<n;++i){
   const size_t row=i/w,line=row/nx,x=row%nx;
   if(witness){
    input[i]=1.;previous[i]=0.;
    seed[i]=(x!=0)?0.:line==0?0x1p53:line==1?1.:line==16?-0x1p53:0.;
   }else{
    input[i]=((int)((i*13+row)%173)-86)/71.;
    previous[i]=((int)((i*37+row)%211)-105)/117.;
    const unsigned k=(unsigned)((row*7+i)%13);
    seed[i]=k==0?0x1p32:k==1?-0x1p32:k==2?0x1p-27:((int)(i%101)-50)/43.;
   }
  }
  for(unsigned i=0;i<3*w;++i)coef[i]=witness?0.:((int)(i%17)-8)/13.;
  zynum_native_panel_f64_v1 panel={1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,w,input,n,expected,n};
  const zynum_native_panel_step_f64_v1 step={1,sizeof step,0,0,previous,n,NULL,0,0};
  const double weight=witness?1.:1.+0x1p-27;
  for(unsigned mode=0;mode<(witness?1u:3u);++mode){
   panel.arithmetic=modes[mode];panel.output=expected;
   if(lines<=65536){
    assert(zynum_native_periodic_stencil_accumulate_prepared_f64_v1(
     contexts[0],&panel,&spec,plans[0],coef,3*w,&step,&report)==ZYNUM_NATIVE_OK);
    if(witness)for(size_t i=0;i<n;++i)assert(expected[i]==1.);
   }
   double reference[3*32];
   if(lines<=65536)line_products_reference(nx,lines,w,3,seed,expected,input,weight,reference);
   if(witness&&lines>16&&lines<=65536){
    /* The first XOR combines the +2^53 and -2^53 lanes, retaining the
       unit lane. A flat row-order fold loses that unit. */
    double sequential=0.;
    for(size_t i=0;i<n;i+=w){volatile double term=seed[i]*expected[i];sequential+=term;}
    assert(sequential==0.&&reference[0]==1.);
   }
   for(unsigned fields=1;fields<=3;fields+=2){
    const unsigned count=w*fields;
    for(unsigned p=0;p<2;++p){
     panel.output=out+1;
     for(size_t i=0;i<=n+1;++i)out[i]=sentinel;
     double sums[3*32+2];
     for(unsigned i=0;i<3*32+2;++i)sums[i]=sentinel;
     const unsigned before=atomic_load(&bulk_calls);
     tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
     const zynum_native_status status=zynum_native_periodic_stencil_accumulate_line_products_f64_v1(
      contexts[p],&panel,&spec,plans[p],coef,3*w,&step,seed,n,weight,sums+1,count,&report);
     if(lines>65536){
      assert(status==ZYNUM_NATIVE_UNSUPPORTED);
      assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
      assert(tn_trace.allocations==0&&tn_trace.releases==0&&atomic_load(&bulk_calls)==before);
      assert(report.callbacks_started==0&&report.callbacks_completed==0);
      for(size_t i=0;i<=n+1;++i)assert(out[i]==sentinel);
      for(unsigned i=0;i<3*32+2;++i)assert(sums[i]==sentinel);
      tn_trace.enabled=0;continue;
     }
     assert(status==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==before+1);
     assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
     assert(report.callbacks_started==report.callbacks_completed&&report.callbacks_completed==(lines==1?1:p+1));
     assert(tn_trace.allocations==1&&tn_trace.releases==1);
     const uint64_t need=tn_trace.charge;
     tn_trace.enabled=0;
     assert(need>=lines*count*sizeof(double));
     assert(!memcmp(sums+1,reference,count*sizeof *sums)&&!memcmp(out+1,expected,n*sizeof *out));
     assert(sums[0]==sentinel&&out[0]==sentinel&&out[n+1]==sentinel);
     for(unsigned i=count+1;i<3*32+2;++i)assert(sums[i]==sentinel);
     ++successes;

     if(!witness&&mode==0&&w==32&&fields==3&&p==1){
      /* Measure this exact provider charge, then admit one byte less and
         exactly that amount while both contexts and plans remain live. */
      assert(need>1&&budget>used+need);
      for(unsigned shortfall=1;;--shortfall){
       heteris_rp_scratch_v1 occupied;
       allocate(provider,budget-used-need+shortfall,1,&occupied);
       for(size_t i=0;i<=n+1;++i)out[i]=sentinel;
       for(unsigned i=0;i<3*32+2;++i)sums[i]=sentinel;
       const unsigned before_budget=atomic_load(&bulk_calls);
       tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
       const zynum_native_status admitted=zynum_native_periodic_stencil_accumulate_line_products_f64_v1(
        contexts[p],&panel,&spec,plans[p],coef,3*w,&step,seed,n,weight,sums+1,count,&report);
       assert(tn_trace.allocations==1&&tn_trace.releases==(shortfall?0:1));
       tn_trace.enabled=0;
       if(shortfall){
        assert(admitted==ZYNUM_NATIVE_BUDGET_EXCEEDED&&report.provider_status==HETERIS_BUDGET_EXCEEDED);
        assert(report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
        assert(report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE&&atomic_load(&bulk_calls)==before_budget);
        for(size_t i=0;i<=n+1;++i)assert(out[i]==sentinel);
        for(unsigned i=0;i<3*32+2;++i)assert(sums[i]==sentinel);
       }else{
        assert(admitted==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==before_budget+1);
        assert(!memcmp(out+1,expected,n*sizeof *out)&&!memcmp(sums+1,reference,count*sizeof *sums));
       }
       assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);
       if(!shortfall)break;
      }
     }
    }
   }
  }
 }
 for(unsigned p=0;p<2;++p)assert(zynum_native_release_rows_f64_v1(contexts[p],&plans[p],&report)==ZYNUM_NATIVE_OK&&!plans[p]);
 free(out);free(expected);free(seed);free(previous);free(input);free(terms);free(offsets);free(corr);free(diag);
 for(unsigned a=0;a<3;++a)free(axes[a]);
 printf("native line products grid %zux%zux%zu order=%u successful=%u\n",nx,ny,nz,order,successes);
}

static void line_products_partition_cases(void)
{
 const uint64_t budget=32u<<20;
 heteris_rp_cpu_create_desc_v1 desc={0};
 desc.abi_version=1;desc.struct_size=sizeof desc;
 desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;
 desc.host_bytes_limit=budget;
 heteris_rp_token runtime;
 assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;
 assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 real_api=*provider.api;
 heteris_runtime_provider_api_v1 traced=real_api;
 traced.cpu_bulk_sync=traced_bulk;
 traced.scratch_allocate=alias_scratch_allocate;traced.scratch_release=alias_scratch_release;
 provider.api=&traced;
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 heteris_rp_scratch_v1 storage[2];
 void *contexts[2];uint64_t permanent=0;
 zynum_native_report_v1 report;
 for(unsigned p=0;p<2;++p){
  allocate(provider.provider,req.bytes,req.alignment,&storage[p]);contexts[p]=storage[p].data;
  permanent+=storage[p].accounted_bytes;
  const zynum_native_policy_v1 policy={1,sizeof policy,ZYNUM_NATIVE_ALGORITHM_PORTABLE_GENERIC,p+1,{0,0}};
  assert(zynum_native_context_init_v1(contexts[p],req.bytes,&provider,&policy,&report)==ZYNUM_NATIVE_OK);
 }
 line_products_grid_case(provider.provider,contexts,permanent,budget,27,17,17,6,0,zynum_native_prepare_rows_f64_v1);
 line_products_grid_case(provider.provider,contexts,permanent,budget,27,17,17,6,0,zynum_native_prepare_borrowed_rows_f64_v1);
 const size_t boundaries[]={1,31,32,33,255,256,257};
 for(unsigned i=0;i<sizeof boundaries/sizeof boundaries[0];++i)
  line_products_grid_case(provider.provider,contexts,permanent,budget,3,1,boundaries[i],1,1,zynum_native_prepare_rows_f64_v1);
 line_products_grid_case(provider.provider,contexts,permanent,budget,1,256,256,1,1,zynum_native_prepare_rows_f64_v1);
 line_products_grid_case(provider.provider,contexts,permanent,budget,1,1,65537,1,1,zynum_native_prepare_rows_f64_v1);
 for(unsigned p=0;p<2;++p){
  assert(zynum_native_context_request_close_v1(contexts[p],&report)==ZYNUM_NATIVE_OK);
  assert(zynum_native_context_progress_close_v1(contexts[p],&report)==ZYNUM_NATIVE_OK);
  assert(real_api.scratch_release(storage[p].lease)==HETERIS_OK);
 }
 heteris_rp_scratch_v1 all_scratch;
 allocate(provider.provider,budget,1,&all_scratch);
 assert(real_api.scratch_release(all_scratch.lease)==HETERIS_OK);
 assert(real_api.provider_release(provider.provider)==HETERIS_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_OK);
 printf("native line products passed worker partitions, fixed tree cancellation, exact budget and part boundaries\n");
}

static void prepared_rows_close_case(void *context) {
 const zynum_native_status invalid=ZYNUM_NATIVE_INVALID_ARGUMENT;
 const uint64_t original_offsets[]={0,2,2};
 const zynum_native_row_term_f64_v1 original_terms[]={{1,1+0x1p-27},{0,2}};
 uint64_t offsets[]={0,2,2};
 zynum_native_row_term_f64_v1 terms[]={{2,1+0x1p-27},{0,2}};
 zynum_native_prepared_rows_f64_v1 *handle=NULL;
 zynum_native_report_v1 report;
 union {
  zynum_native_report_v1 report;
  zynum_native_prepared_rows_f64_v1 *handle;
  unsigned char bytes[sizeof(zynum_native_report_v1)+1];
 } alias;
 unsigned char untouched[sizeof report], untouched_alias[sizeof alias];
 memset(untouched,0xa6,sizeof untouched);
 memcpy(&report,untouched,sizeof report);
 memset(&alias,0x7d,sizeof alias);
 memcpy(untouched_alias,&alias,sizeof alias);
 const unsigned initial_bulk=atomic_load(&bulk_calls),initial_callbacks=atomic_load(&callback_calls);

 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 assert(zynum_native_prepare_rows_f64_v1(context,2,offsets,3,terms,2,&handle,&report)==invalid);
 terms[0]=original_terms[0];
 assert(zynum_native_prepare_rows_f64_v1(context,2,offsets,3,terms,2,&alias.handle,&alias.report)==invalid);
 assert(zynum_native_prepare_rows_f64_v1(context,2,offsets,3,terms,2,
  (zynum_native_prepared_rows_f64_v1 **)((uintptr_t)&alias+1),&report)==invalid);
 assert(handle==NULL&&memcmp(&report,untouched,sizeof report)==0);
 assert(memcmp(&alias,untouched_alias,sizeof alias)==0);
 assert(tn_trace.allocations==0&&tn_trace.releases==0);
 assert(zynum_native_prepare_rows_f64_v1(context,2,offsets,3,terms,2,&handle,&report)==ZYNUM_NATIVE_OK);
 assert(handle&&tn_trace.allocations==1&&tn_trace.releases==0);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(report.callbacks_started==0&&report.callbacks_completed==0);
 assert(atomic_load(&bulk_calls)==initial_bulk&&atomic_load(&callback_calls)==initial_callbacks);
 tn_trace.enabled=0;

 /* Replace the caller's CSR before the first apply. The second output row
    of the prepared scatter is still empty. */
 offsets[1]=0;
 terms[0]=(zynum_native_row_term_f64_v1){0,7};
 terms[1]=(zynum_native_row_term_f64_v1){1,6};
 const double input[]={0,1-0x1p-27};
 const double initial[]={-1,-7,90,91};
 double out[4];memcpy(out,initial,sizeof out);
 zynum_native_panel_f64_v1 panel={1,sizeof panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,1,input,2,out,2};
 zynum_native_panel_f64_v1 bad=panel;
 memcpy(&report,untouched,sizeof report);
 bad.input_elements--;
 assert(zynum_native_accumulate_prepared_f64_v1(context,&bad,handle,&report)==invalid);
 bad=panel;bad.output_elements--;
 assert(zynum_native_accumulate_prepared_f64_v1(context,&bad,handle,&report)==invalid);
 bad=panel;bad.arithmetic=ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS;
 assert(zynum_native_accumulate_prepared_f64_v1(context,&bad,handle,&report)==invalid);
 bad=panel;bad.output=(double *)(void *)handle;
 assert(zynum_native_accumulate_prepared_f64_v1(context,&bad,handle,&report)==invalid);
 assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,handle,
  (zynum_native_report_v1 *)((uintptr_t)&alias+1))==invalid);
 assert(memcmp(&report,untouched,sizeof report)==0&&memcmp(out,initial,sizeof out)==0);
 assert(memcmp(&alias,untouched_alias,sizeof alias)==0);
 assert(atomic_load(&bulk_calls)==initial_bulk&&atomic_load(&callback_calls)==initial_callbacks);

 const double wider[]={0,3,1-0x1p-27,4};
 for(unsigned trial=0;trial<2;++trial){
  if(trial){
   panel.width=2;panel.arithmetic=ZYNUM_NATIVE_PANEL_FUSED;
   panel.input=wider;panel.input_elements=4;panel.output_elements=4;
   out[1]=-2;
  }
  double expected[4];memcpy(expected,out,sizeof expected);
  zynum_native_panel_f64_v1 reference=panel;reference.output=expected;
  zynum_native_report_v1 reference_report;
  assert(zynum_native_accumulate_rows_f64_v1(context,&reference,original_offsets,3,
   original_terms,2,&reference_report)==ZYNUM_NATIVE_OK);
  const unsigned before_bulk=atomic_load(&bulk_calls),before_callbacks=atomic_load(&callback_calls);
  assert(zynum_native_accumulate_prepared_f64_v1(context,&panel,handle,&report)==ZYNUM_NATIVE_OK);
  assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
  assert(report.callbacks_started==reference_report.callbacks_started&&report.callbacks_started>0);
  assert(report.callbacks_completed==report.callbacks_started);
  assert(atomic_load(&bulk_calls)==before_bulk+1&&atomic_load(&callback_calls)==before_callbacks+report.callbacks_completed);
  assert(memcmp(out,expected,sizeof out)==0);
  if(trial)assert(out[0]==-0x1p-54&&out[1]==8+0x1p-25&&out[2]==90&&out[3]==91);
  else assert(out[0]==0&&out[1]==-7&&out[2]==90&&out[3]==91);
  memcpy(out,initial,sizeof out);
 }

 zynum_native_prepared_rows_f64_v1 *borrowed=NULL;
 assert(zynum_native_prepare_borrowed_rows_f64_v1(context,2,original_offsets,3,original_terms,2,
  &borrowed,&report)==ZYNUM_NATIVE_OK&&borrowed);
 const int64_t gather_index[]={0};
 const double gather_weight[]={1.};
 const zynum_native_indexed_row_f64_v1 gather_row={gather_index,gather_weight,1};
 zynum_native_prepared_rows_f64_v1 *gather=NULL;
 assert(zynum_native_prepare_borrowed_gather_f64_v1(context,1,&gather_row,1,&gather,&report)==ZYNUM_NATIVE_OK&&gather);
 const unsigned before_close_bulk=atomic_load(&bulk_calls),before_close_callbacks=atomic_load(&callback_calls);
 assert(zynum_native_context_request_close_v1(context,&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_context_progress_close_v1(context,&report)==ZYNUM_NATIVE_BUSY);
 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 zynum_native_prepared_rows_f64_v1 *extra=NULL;
 assert(zynum_native_prepare_rows_f64_v1(context,2,original_offsets,3,original_terms,2,
  &extra,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(extra==NULL);
 assert(zynum_native_prepare_borrowed_rows_f64_v1(context,2,original_offsets,3,original_terms,2,
  &extra,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING&&!extra);
 assert(zynum_native_prepare_borrowed_gather_f64_v1(context,1,&gather_row,1,
  &extra,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING&&!extra);
 const double gather_input=1.;
 double gather_output=9.;
 const zynum_native_panel_f64_v1 gather_panel={1,sizeof gather_panel,ZYNUM_NATIVE_PANEL_SEPARATE,0,1,
  &gather_input,1,&gather_output,1};
 assert(zynum_native_gather_prepared_f64_v1(context,&gather_panel,gather,&report)==ZYNUM_NATIVE_CONTEXT_CLOSING);
 assert(gather_output==9.);
 alias.handle=handle;
 memcpy(untouched_alias,&alias,sizeof alias);
 assert(zynum_native_release_rows_f64_v1(context,&alias.handle,&alias.report)==invalid);
 assert(memcmp(&alias,untouched_alias,sizeof alias)==0&&tn_trace.releases==0);
 assert(zynum_native_release_rows_f64_v1(context,&handle,&report)==ZYNUM_NATIVE_OK);
 assert(handle==NULL&&tn_trace.allocations==0&&tn_trace.releases==1);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(report.callbacks_started==0&&report.callbacks_completed==0);
 assert(zynum_native_context_progress_close_v1(context,&report)==ZYNUM_NATIVE_BUSY);
 assert(zynum_native_release_rows_f64_v1(context,&borrowed,&report)==ZYNUM_NATIVE_OK&&!borrowed);
 assert(tn_trace.allocations==0&&tn_trace.releases==2);
 assert(zynum_native_context_progress_close_v1(context,&report)==ZYNUM_NATIVE_BUSY);
 assert(zynum_native_release_rows_f64_v1(context,&gather,&report)==ZYNUM_NATIVE_OK&&!gather);
 assert(tn_trace.allocations==0&&tn_trace.releases==3);
 assert(atomic_load(&bulk_calls)==before_close_bulk&&atomic_load(&callback_calls)==before_close_callbacks);
 tn_trace.enabled=0;
 assert(zynum_native_context_progress_close_v1(context,&report)==ZYNUM_NATIVE_OK&&report.close_state==ZYNUM_NATIVE_CLOSE_CLOSED);
 printf("native prepared F64 rows passed replay, validation, and close pinning\n");
}

/* Independent ordered column-major NN oracle. Volatile intermediate keeps
   the separate product and the accumulator update separately rounded. */
static void nn_accumulate_reference(size_t m,size_t n,size_t k,const double *a,size_t lda,
 const double *b,size_t ldb,double beta,double *c,size_t ldc,uint32_t arithmetic)
{
 for(size_t j=0;j<n;++j)for(size_t i=0;i<m;++i){
  double sum=beta==0.?0.:c[j*ldc+i];
  for(size_t q=0;q<k;++q){
   if(arithmetic==ZYNUM_NATIVE_PANEL_FUSED)sum=fma(a[q*lda+i],b[j*ldb+q],sum);
   else {volatile double term=a[q*lda+i]*b[j*ldb+q];sum+=term;}
  }
  c[j*ldc+i]=sum;
 }
}

static void nn_accumulate_cases(heteris_rp_token provider,heteris_rp_scratch_v1 context,uint64_t budget)
{
 enum { M=65,N=15,K=16,LDA=71,LDB=19,LDC=73,AS=LDA*K+8,BS=LDB*N+8,CS=LDC*N+8 };
 double a[AS],b[BS],c[CS],initial[CS],expected[CS],saved_a[AS],saved_b[BS];
 zynum_native_report_v1 report;
 const unsigned ms[]={1,4,8,17,31,65},ns[]={1,5,15},ks[]={1,4,8,16};
 const uint32_t modes[]={ZYNUM_NATIVE_PANEL_SEPARATE,ZYNUM_NATIVE_PANEL_FUSED};
 for(unsigned i=0;i<AS;++i)a[i]=((int)((i*13)%127)-63)/83.;
 for(unsigned i=0;i<BS;++i)b[i]=((int)((i*17)%103)-51)/67.;
 memcpy(saved_a,a,sizeof a);memcpy(saved_b,b,sizeof b);
 for(unsigned i=0;i<CS;++i)initial[i]=((int)((i*11)%101)-50)/59.;
 const unsigned before_caller=atomic_load(&caller_callbacks);
 unsigned successes=0;
 for(unsigned mi=0;mi<sizeof ms/sizeof ms[0];++mi)
  for(unsigned ni=0;ni<sizeof ns/sizeof ns[0];++ni)
   for(unsigned ki=0;ki<sizeof ks/sizeof ks[0];++ki)
    for(unsigned mode=0;mode<2;++mode)for(unsigned beta=0;beta<2;++beta){
     const size_t m=ms[mi],n=ns[ni],k=ks[ki];
     memcpy(c,initial,sizeof c);
     if(!beta)for(size_t j=0;j<n;++j)for(size_t i=0;i<m;++i)c[j*LDC+i]=NAN;
     memcpy(expected,c,sizeof expected);
     nn_accumulate_reference(m,n,k,a,LDA,b,LDB,beta,expected,LDC,modes[mode]);
     const unsigned before=atomic_load(&bulk_calls);
     tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
     assert(zynum_native_gemm_f64_nn_accumulate_v1(context.data,m,n,k,1,a,AS,LDA,b,BS,LDB,
      beta,c,CS,LDC,modes[mode],&report)==ZYNUM_NATIVE_OK);
     assert(report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
     assert(report.callbacks_started==report.callbacks_completed&&report.callbacks_completed>0);
     assert(atomic_load(&bulk_calls)==before+1&&tn_trace.allocations==1&&tn_trace.releases==1);
     tn_trace.enabled=0;
     assert(!memcmp(c,expected,sizeof c)&&!memcmp(a,saved_a,sizeof a)&&!memcmp(b,saved_b,sizeof b));
     ++successes;
    }
 assert(atomic_load(&caller_callbacks)==before_caller);
 /* Cross row partitions with padded tall matrices and a late vector tail. */
 {
  const size_t m=16387,n=15,k=16,lda=m+3,ldb=k+3,ldc=m+5;
  const size_t ac=lda*k,bc=ldb*n,cc=ldc*n;
  double *ta=malloc(ac*sizeof *ta),*tb=malloc(bc*sizeof *tb),*tc=malloc(cc*sizeof *tc),*ref=malloc(cc*sizeof *ref);
  assert(ta&&tb&&tc&&ref);
  for(size_t i=0;i<ac;++i)ta[i]=((int)((i*7)%151)-75)/97.;
  for(size_t i=0;i<bc;++i)tb[i]=((int)((i*13)%137)-68)/89.;
  for(unsigned mode=0;mode<2;++mode)for(unsigned beta=0;beta<2;++beta){
   for(size_t i=0;i<cc;++i)tc[i]=((int)((i*3)%127)-63)/73.;
   memcpy(ref,tc,cc*sizeof *ref);
   nn_accumulate_reference(m,n,k,ta,lda,tb,ldb,beta,ref,ldc,modes[mode]);
   assert(zynum_native_gemm_f64_nn_accumulate_v1(context.data,m,n,k,1,ta,ac,lda,tb,bc,ldb,beta,
    tc,cc,ldc,modes[mode],&report)==ZYNUM_NATIVE_OK);
   assert(report.callbacks_started==2&&report.callbacks_completed==2);
   assert(!memcmp(tc,ref,cc*sizeof *tc));++successes;
  }
  free(ref);free(tc);free(tb);free(ta);
 }
 /* Fused cancellation and prior-C recurrence witnesses. */
 double wa[]={1.+0x1p-27,1.,-0x1p53,0.},wb[]={1.-0x1p-27,1.,1.,1.},wc=-1.;
 assert(zynum_native_gemm_f64_nn_accumulate_v1(context.data,1,1,1,1,wa,4,1,wb,4,1,1,&wc,1,1,
  ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_OK&&wc==0.);
 wc=-1.;
 assert(zynum_native_gemm_f64_nn_accumulate_v1(context.data,1,1,1,1,wa,4,1,wb,4,1,1,&wc,1,1,
  ZYNUM_NATIVE_PANEL_FUSED,&report)==ZYNUM_NATIVE_OK&&wc==-0x1p-54);
 wa[0]=1.;wa[1]=-0x1p53;wa[2]=0.;wa[3]=0.;wb[0]=wb[1]=1.;
 wc=0x1p53;
 assert(zynum_native_gemm_f64_nn_accumulate_v1(context.data,1,1,4,1,wa,4,1,wb,4,4,1,&wc,1,1,
  ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_OK&&wc==0.);
 /* k=0 does not read A or B. beta=1 preserves even signed zeros;
    beta=0 writes positive zero. */
 double none[4]={-0.,NAN,7.,-4.},none_initial[4];memcpy(none_initial,none,sizeof none);
 assert(zynum_native_gemm_f64_nn_accumulate_v1(context.data,2,2,0,1,NULL,0,0,NULL,0,0,1,none,4,2,
  ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_OK&&!memcmp(none,none_initial,sizeof none));
 const double zeros[4]={0};
 assert(zynum_native_gemm_f64_nn_accumulate_v1(context.data,2,2,0,1,NULL,0,0,NULL,0,0,0,none,4,2,
  ZYNUM_NATIVE_PANEL_FUSED,&report)==ZYNUM_NATIVE_OK&&!memcmp(none,zeros,sizeof none));
 memcpy(c,initial,sizeof c);memcpy(expected,c,sizeof expected);
 nn_accumulate_reference(M,N,K,a,LDA,b,LDB,1,expected,LDC,ZYNUM_NATIVE_PANEL_SEPARATE);
 tn_trace.enabled=1;tn_trace.allocations=tn_trace.releases=0;
#define NN_ACC(alpha,beta,a_ptr,a_cap,a_ld,b_ptr,b_cap,b_ld,c_ptr,c_cap,c_ld,mode,r) \
 zynum_native_gemm_f64_nn_accumulate_v1(context.data,M,N,K,alpha,a_ptr,a_cap,a_ld,b_ptr,b_cap,b_ld,beta,c_ptr,c_cap,c_ld,mode,r)
 assert(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_OK);
 assert(tn_trace.allocations==1&&tn_trace.releases==1&&!memcmp(c,expected,sizeof c));
 const uint64_t charge=tn_trace.charge;tn_trace.enabled=0;
 assert(charge>1&&budget>context.accounted_bytes+charge);
 heteris_rp_scratch_v1 held;
 for(unsigned shortfall=1;;--shortfall){
  allocate(provider,budget-context.accounted_bytes-charge+shortfall,1,&held);
  memcpy(c,initial,sizeof c);
  const unsigned before=atomic_load(&bulk_calls);
  const zynum_native_status status=NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report);
  if(shortfall){
   assert(status==ZYNUM_NATIVE_BUDGET_EXCEEDED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
   assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&atomic_load(&bulk_calls)==before);
   assert(!memcmp(c,initial,sizeof c));
  }else assert(status==ZYNUM_NATIVE_OK&&atomic_load(&bulk_calls)==before+1&&!memcmp(c,expected,sizeof c));
  assert(real_api.scratch_release(held.lease)==HETERIS_OK);
  if(!shortfall)break;
 }
 memcpy(c,initial,sizeof c);
 const unsigned before=atomic_load(&bulk_calls);
#define NN_REJECT(call,status) do { \
  memset(&report,0xa6,sizeof report); \
  assert((call)==(status)); \
  assert(!memcmp(c,initial,sizeof c)&&!memcmp(a,saved_a,sizeof a)&&!memcmp(b,saved_b,sizeof b)); \
  assert(atomic_load(&bulk_calls)==before); \
 } while(0)
 NN_REJECT(NN_ACC(0,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 NN_REJECT(NN_ACC(2,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 NN_REJECT(NN_ACC(NAN,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 NN_REJECT(NN_ACC(1,.5,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 NN_REJECT(NN_ACC(1,INFINITY,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,99,&report),ZYNUM_NATIVE_INVALID_ARGUMENT);
 NN_REJECT(NN_ACC(1,1,NULL,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,2,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,b,2,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,2,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,AS,M-1,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,b,BS,K-1,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,M-1,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,c,CS,M,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,c,CS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report),ZYNUM_NATIVE_VIEW_INVALID);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,(zynum_native_report_v1 *)c),ZYNUM_NATIVE_INVALID_ARGUMENT);
 NN_REJECT(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,(zynum_native_report_v1 *)a),ZYNUM_NATIVE_INVALID_ARGUMENT);
#undef NN_REJECT
 /* A/B may share read-only storage; declared output aliasing reaches even
    padding outside the logical A rectangle. */
 {
  double *shared=malloc((AS+CS)*sizeof *shared),*saved=malloc((AS+CS)*sizeof *saved);
  assert(shared&&saved);
  for(unsigned i=0;i<AS+CS;++i)shared[i]=((int)(i%43)-21)/47.;
  memcpy(saved,shared,(AS+CS)*sizeof *saved);
  assert(NN_ACC(1,1,shared,AS,LDA,b,BS,LDB,shared+AS-4,CS,LDC,
   ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_VIEW_INVALID);
  assert(!memcmp(shared,saved,(AS+CS)*sizeof *shared)&&atomic_load(&bulk_calls)==before);
  memcpy(c,initial,sizeof c);double shared_ref[CS];memcpy(shared_ref,c,sizeof c);
  nn_accumulate_reference(M,N,K,shared,LDA,shared,LDB,1,shared_ref,LDC,ZYNUM_NATIVE_PANEL_SEPARATE);
  assert(NN_ACC(1,1,shared,AS,LDA,shared,AS,LDB,c,CS,LDC,
   ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_OK);
  assert(!memcmp(c,shared_ref,sizeof c)&&!memcmp(shared,saved,(AS+CS)*sizeof *shared));
  free(saved);free(shared);
  memcpy(c,initial,sizeof c);
 }
#if defined(PANEL_TEST_FP_CONTROLS)
 {
  const panel_fp_controls saved=panel_read_controls();
  const unsigned old_bulk=atomic_load(&bulk_calls);
  panel_write_controls(saved|panel_flush);
  const zynum_native_status invalid_fp=NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report);
  panel_write_controls(saved);
  assert(invalid_fp==ZYNUM_NATIVE_UNSUPPORTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
  assert(!memcmp(c,initial,sizeof c)&&atomic_load(&bulk_calls)==old_bulk);
  atomic_store(&panel_fault_calls,0);atomic_store(&panel_fault,PANEL_WORKER_FLUSH);
  const zynum_native_status worker_fp=NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report);
  atomic_store(&panel_fault,PANEL_WORKER_OK);
  assert(worker_fp==ZYNUM_NATIVE_UNSUPPORTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.callbacks_started==report.callbacks_completed);
  assert(atomic_load(&panel_fault_calls)==1&&atomic_load(&bulk_calls)==old_bulk+1);
  /* Partition zero saw incompatible controls before accessing its first lane. */
  assert(!memcmp(c,initial,sizeof *c));
  memcpy(c,initial,sizeof c);
  flush_caller_after_bulk=1;
  const zynum_native_status post_fp=NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_FUSED,&report);
  flush_caller_after_bulk=0;
  panel_write_controls(saved);
  assert(post_fp==ZYNUM_NATIVE_UNSUPPORTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.callbacks_started==report.callbacks_completed);
  memcpy(c,initial,sizeof c);
  flush_caller_after_release=1;
  const zynum_native_status release_fp=NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report);
  flush_caller_after_release=0;
  panel_write_controls(saved);
  assert(release_fp==ZYNUM_NATIVE_UNSUPPORTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.callbacks_started==report.callbacks_completed);
  memcpy(c,initial,sizeof c);
 }
#endif
 fail_after_callback=1;
 assert(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_CALLBACK_FAILURE);
 fail_after_callback=0;
 assert(report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID&&report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
 memcpy(c,initial,sizeof c);
 assert(NN_ACC(1,1,a,AS,LDA,b,BS,LDB,c,CS,LDC,ZYNUM_NATIVE_PANEL_SEPARATE,&report)==ZYNUM_NATIVE_OK);
 assert(!memcmp(c,expected,sizeof c));
#undef NN_ACC
 printf("native ordered NN accumulation passed %u shape/mode/beta cases, cancellation, aliases and exact budget\n",successes);
}

/* The long reduction is intentionally narrow so this always exercises the
   public borrowed-workspace contract without turning the normal test suite
   into a large GEMM benchmark. The wide AVX512 pack path needs a separate
   architecture/shape-specific integration test. */
static void ordered_row_tn_work_cases(heteris_rp_token provider,
                                       heteris_rp_scratch_v1 context,
                                       uint64_t budget) {
 enum { M=5,N=7,K=4097,LDA=9,LDB=11,LDC=10,
        A_CAP=K*LDA+16,B_CAP=K*LDB+16,C_CAP=M*LDC+8,WORK_CAP=8192 };
 double *arena=malloc((A_CAP+32)*sizeof *arena),*b=malloc(B_CAP*sizeof *b);
 double *saved_a=malloc(A_CAP*sizeof *saved_a),*saved_b=malloc(B_CAP*sizeof *saved_b);
 assert(arena&&b&&saved_a&&saved_b);
 double *a=arena+32;
 for(unsigned i=0;i<32;++i)arena[i]=-91.;
 for(unsigned i=0;i<A_CAP;++i)a[i]=NAN;
 for(unsigned i=0;i<B_CAP;++i)b[i]=NAN;
 for(unsigned q=0;q<K;++q){
  for(unsigned i=0;i<M;++i)a[q*LDA+i]=((int)((q*13+i*17)%97)-48)/71.125;
  for(unsigned j=0;j<N;++j)b[q*LDB+j]=((int)((q*19+j*11)%89)-44)/39.5;
  a[q*LDA]=0.;b[q*LDB]=1.;
 }
 /* Do not round per K slab: +1 must be lost between +2^53 and -2^53. */
 a[0]=0x1p53;a[64*LDA]=1.;a[128*LDA]=-0x1p53;
 memcpy(saved_a,a,A_CAP*sizeof *a);memcpy(saved_b,b,B_CAP*sizeof *b);
 double output[C_CAP],initial[C_CAP],expected[C_CAP];
 for(unsigned i=0;i<C_CAP;++i)initial[i]=i<M*LDC&&i%LDC<N?NAN:-(double)(i+1);
 memcpy(expected,initial,sizeof expected);
 for(unsigned i=0;i<M;++i)for(unsigned j=0;j<N;++j){
  double sum=0.;
  /* Row-major TN maps to column NT with the two operands exchanged. */
  for(unsigned k=0;k<K;++k)sum=fma(b[k*LDB+j],a[k*LDA+i],sum);
  expected[i*LDC+j]=sum;
 }
 assert(expected[0]==0.);

 /* Align the borrowed span for the adversarial provider lease probe below.
    The caller owns all of this storage; the provider budget is only 16KiB. */
 _Alignas(64) double work_storage[WORK_CAP+16];
 double *work=work_storage+8;
 const double guard=-0x1p20;
 for(unsigned i=0;i<WORK_CAP+16;++i)work_storage[i]=guard;
 _Alignas(64) zynum_native_report_v1 report;
#define WORK_CALL(ptr,capacity) zynum_native_gemm_f64_row_major_tn_ordered_work_v1( \
 context.data,M,N,K,1,a,A_CAP,LDA,b,B_CAP,LDB,-0.0,output,C_CAP,LDC,ptr,capacity,&report)
#define CHECK_WORK_GUARDS() do { \
 for(unsigned i=0;i<8;++i)assert(work_storage[i]==guard&&work[WORK_CAP+i]==guard); \
} while(0)
 const unsigned before_invalid=atomic_load(&bulk_calls);
 tn_trace.enabled=1;tn_trace.allocations=0;tn_trace.releases=0;
 memcpy(output,initial,sizeof output);
#define EXPECT_WORK_REJECTION(ptr,capacity,code) do { \
 memset(&report,0xa5,sizeof report);zynum_native_report_v1 saved=report; \
 assert(WORK_CALL(ptr,capacity)==(code)); \
 assert(memcmp(&report,&saved,sizeof report)==0); \
 assert(memcmp(output,initial,sizeof output)==0&&atomic_load(&bulk_calls)==before_invalid); \
 assert(tn_trace.allocations==0&&tn_trace.releases==0); \
} while(0)
 EXPECT_WORK_REJECTION(NULL,1,ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_WORK_REJECTION(work,UINT64_MAX,ZYNUM_NATIVE_INVALID_ARGUMENT);
 EXPECT_WORK_REJECTION((double*)(uintptr_t)(UINTPTR_MAX-7),1,ZYNUM_NATIVE_INVALID_ARGUMENT);
 EXPECT_WORK_REJECTION((double*)((unsigned char*)work+1),1,ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_WORK_REJECTION((double*)context.data,1,ZYNUM_NATIVE_INVALID_ARGUMENT);
 EXPECT_WORK_REJECTION((double*)(void*)&report,1,ZYNUM_NATIVE_INVALID_ARGUMENT);
 /* Check the entire spans, including unused matrix and workspace tails. */
 EXPECT_WORK_REJECTION(a+A_CAP-1,1,ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_WORK_REJECTION(b+B_CAP-1,1,ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_WORK_REJECTION(output+C_CAP-1,1,ZYNUM_NATIVE_VIEW_INVALID);
 EXPECT_WORK_REJECTION(arena,33,ZYNUM_NATIVE_VIEW_INVALID);
#undef EXPECT_WORK_REJECTION
 assert(memcmp(a,saved_a,A_CAP*sizeof *a)==0&&memcmp(b,saved_b,B_CAP*sizeof *b)==0);
 for(unsigned i=0;i<32;++i)assert(arena[i]==-91.);
 CHECK_WORK_GUARDS();
 /* Zero output still validates the complete borrowed workspace, but never
    acquires a provider lease or starts a numerical callback. */
 const unsigned empty_before=atomic_load(&bulk_calls);
 memset(&report,0x5a,sizeof report);zynum_native_report_v1 saved_empty=report;
 assert(zynum_native_gemm_f64_row_major_tn_ordered_work_v1(context.data,0,3,0,1,
   NULL,0,0,NULL,0,0,0,NULL,0,0,(double*)context.data,1,&report)==ZYNUM_NATIVE_INVALID_ARGUMENT);
 assert(memcmp(&report,&saved_empty,sizeof report)==0);
 assert(zynum_native_gemm_f64_row_major_tn_ordered_work_v1(context.data,0,3,0,1,
   NULL,0,0,NULL,0,0,0,NULL,0,0,work,WORK_CAP,&report)==ZYNUM_NATIVE_OK);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(report.callbacks_started==0&&report.callbacks_completed==0&&atomic_load(&bulk_calls)==empty_before);
 assert(tn_trace.allocations==0&&tn_trace.releases==0);

 /* Even a metadata-only provider lease may not overlap the borrowed
    workspace, including the unused portion of its declared capacity. */
 const unsigned alias_alloc=aliased_scratch.allocations,alias_release=aliased_scratch.releases;
 aliased_scratch.address=work+WORK_CAP/2;
 aliased_scratch.capacity=WORK_CAP/2*sizeof(double);
 assert(WORK_CALL(work,WORK_CAP)==ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE);
 aliased_scratch.address=NULL;
 assert(aliased_scratch.allocations==alias_alloc+1&&aliased_scratch.releases==alias_release+1);
 assert(tn_trace.allocations==1&&tn_trace.releases==1);
 assert(report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(report.callbacks_started==0&&report.callbacks_completed==0&&report.cleanup_status==HETERIS_OK);
 assert(atomic_load(&bulk_calls)==before_invalid&&memcmp(output,initial,sizeof output)==0);
 for(unsigned i=0;i<WORK_CAP;++i)assert(work[i]==guard);
 CHECK_WORK_GUARDS();

 const struct { double *ptr; uint64_t capacity; } cases[]={
  {NULL,0},{work,0},{work,1},{work,WORK_CAP}
 };
 uint64_t need=0,small_need=0;
 for(unsigned i=0;i<sizeof cases/sizeof cases[0];++i){
  const unsigned before=atomic_load(&bulk_calls),allocations=tn_trace.allocations,releases=tn_trace.releases;
  memcpy(output,initial,sizeof output);
  assert(WORK_CALL(cases[i].ptr,cases[i].capacity)==ZYNUM_NATIVE_OK);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
  assert(report.callbacks_started>0&&report.callbacks_started==report.callbacks_completed);
  assert(atomic_load(&bulk_calls)==before+1&&tn_trace.allocations==allocations+1&&tn_trace.releases==releases+1);
  assert(memcmp(output,expected,sizeof output)==0);
  assert(memcmp(a,saved_a,A_CAP*sizeof *a)==0&&memcmp(b,saved_b,B_CAP*sizeof *b)==0);
  CHECK_WORK_GUARDS();
  need=tn_trace.charge;
  if(cases[i].capacity==1)small_need=need;
  if(cases[i].capacity==WORK_CAP)assert(need==small_need);
 }
 /* A and B remain read-only and may be the same allocation. */
 {
  double overlap_output[M*M],overlap_expected[M*M];
  for(unsigned i=0;i<M;++i)for(unsigned j=0;j<M;++j){
   double sum=0.;
   for(unsigned k=0;k<129;++k)sum=fma(a[k*LDA+j],a[k*LDA+i],sum);
   overlap_expected[i*M+j]=sum;
  }
  const unsigned before=atomic_load(&bulk_calls),before_alloc=tn_trace.allocations,before_release=tn_trace.releases;
  assert(zynum_native_gemm_f64_row_major_tn_ordered_work_v1(context.data,M,M,129,1,
    a,A_CAP,LDA,a,A_CAP,LDA,-0.0,overlap_output,M*M,M,work,WORK_CAP,&report)==ZYNUM_NATIVE_OK);
  assert(memcmp(overlap_output,overlap_expected,sizeof overlap_output)==0);
  assert(atomic_load(&bulk_calls)==before+1&&tn_trace.allocations==before_alloc+1&&tn_trace.releases==before_release+1);
  assert(memcmp(a,saved_a,A_CAP*sizeof *a)==0);
  CHECK_WORK_GUARDS();
 }
 /* Large borrowed storage must not enlarge the provider allocation.
    Verify the exact charge with the original provider's live budget. */
 assert(need>1&&budget>context.accounted_bytes+need&&need<WORK_CAP*sizeof(double));
 const unsigned before_budget=atomic_load(&bulk_calls),allocations=tn_trace.allocations,releases=tn_trace.releases;
 heteris_rp_scratch_v1 occupied;
 allocate(provider,budget-context.accounted_bytes-need+1,1,&occupied);
 memcpy(output,initial,sizeof output);
 assert(WORK_CALL(work,WORK_CAP)==ZYNUM_NATIVE_BUDGET_EXCEEDED);
 assert(report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE&&report.provider_status==HETERIS_BUDGET_EXCEEDED);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(report.callbacks_started==0&&report.callbacks_completed==0&&atomic_load(&bulk_calls)==before_budget);
 assert(tn_trace.allocations==allocations+1&&tn_trace.releases==releases&&memcmp(output,initial,sizeof output)==0);
 assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);
 allocate(provider,budget-context.accounted_bytes-need,1,&occupied);
 assert(WORK_CALL(work,WORK_CAP)==ZYNUM_NATIVE_OK);
 assert(tn_trace.charge==need&&tn_trace.allocations==allocations+2&&tn_trace.releases==releases+1);
 assert(atomic_load(&bulk_calls)==before_budget+1&&memcmp(output,expected,sizeof output)==0);
 assert(real_api.scratch_release(occupied.lease)==HETERIS_OK);

 /* Provider callback failure occurs after possible output writes. The
    original operation is quiescent but its candidate output is invalid. */
 const unsigned before_failure=atomic_load(&bulk_calls),fail_alloc=tn_trace.allocations,fail_release=tn_trace.releases;
 fail_after_callback=1;
 assert(WORK_CALL(work,WORK_CAP)==ZYNUM_NATIVE_CALLBACK_FAILURE);
 fail_after_callback=0;
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
 assert(report.callback_status==HETERIS_INVALID_ARGUMENT&&report.callbacks_started==report.callbacks_completed&&report.callbacks_completed>0);
 assert(report.cleanup_status==HETERIS_OK&&atomic_load(&bulk_calls)==before_failure+1);
 assert(tn_trace.allocations==fail_alloc+1&&tn_trace.releases==fail_release+1);
 assert(memcmp(a,saved_a,A_CAP*sizeof *a)==0&&memcmp(b,saved_b,B_CAP*sizeof *b)==0);
 CHECK_WORK_GUARDS();
 tn_trace.enabled=0;
#undef CHECK_WORK_GUARDS
#undef WORK_CALL
 free(arena);free(b);free(saved_a);free(saved_b);
 printf("native borrowed ordered F64 workspace range, exact budget and one-submit FMA cases passed\n");
}

static void ordered_row_tn_budget_cases(void) {
 heteris_rp_cpu_create_desc_v1 desc={0};desc.abi_version=1;desc.struct_size=sizeof desc;
 desc.compute_workers=2;desc.managed_thread_limit=3;desc.max_tasks=8;desc.max_dependencies=8;
 desc.host_bytes_limit=16u<<10;
 heteris_rp_token runtime;assert(heteris_cpu_runtime_create_v1(&desc,&runtime)==HETERIS_OK);
 heteris_runtime_provider_v1 provider;assert(heteris_cpu_runtime_export_provider_v1(runtime,&provider)==HETERIS_OK);
 real_api=*provider.api;
 heteris_runtime_provider_api_v1 traced=real_api;traced.cpu_bulk_sync=traced_bulk;
 traced.scratch_allocate=alias_scratch_allocate;traced.scratch_release=alias_scratch_release;provider.api=&traced;
#if defined(PANEL_TEST_FP_CONTROLS)
 traced.scratch_release=fp_scratch_release;
#endif
 zynum_native_context_requirements_v1 req;assert(zynum_native_context_query_v1(&req)==ZYNUM_NATIVE_OK);
 const uint64_t context_capacity=req.bytes+4096;
 heteris_rp_scratch_v1 context;
 allocate(provider.provider,context_capacity,req.alignment<64?64:req.alignment,&context);
 const zynum_native_policy_v1 policy={1,sizeof policy,ZYNUM_NATIVE_ALGORITHM_PORTABLE_GENERIC,2,{0,0}};
 zynum_native_report_v1 report;
 assert(zynum_native_context_init_v1(context.data,req.bytes,&provider,&policy,&report)==ZYNUM_NATIVE_OK);
 panel_cases(provider.provider,context,req.bytes,desc.host_bytes_limit);
 panel_worker_cases(context.data);
 c128_gemm_lease_cases(context);
 f64_gemm_lease_cases(provider.provider,context,req.bytes,desc.host_bytes_limit);
 small_column_tn_cases(provider.provider,context,req.bytes,desc.host_bytes_limit);
 nn_accumulate_cases(provider.provider,context,desc.host_bytes_limit);

 /* Two logical inputs share the same caller-owned backing and overlap.
    Physical row strides include poison. C includes padding and guard cells. */
 enum { M=31,N=33,K=521,LD=37,LDC=36,SPAN=K*LD };
 double *input=malloc(sizeof(double)*SPAN),*saved_input=malloc(sizeof(double)*SPAN);
 assert(input&&saved_input);
 for(unsigned q=0;q<K;++q){
  for(unsigned i=0;i<LD;++i)input[q*LD+i]=i<=N?((int)((q*13+i*37)%97)-48)/71.125:NAN;
 }
 /* Dot (0,0) must retain the value produced by ascending K. */
 for(unsigned q=0;q<K;++q){input[q*LD]=0;input[q*LD+1]=1;}
 input[0]=0x1p53;input[LD]=1;input[2*LD]=-0x1p53;
 memcpy(saved_input,input,sizeof(double)*SPAN);
 double output[M*LDC],expected[M*LDC],initial[M*LDC];
 for(unsigned i=0;i<M*LDC;++i)initial[i]=i%LDC<N?NAN:-(double)(i+1);
 memcpy(output,initial,sizeof output);
 const unsigned before=atomic_load(&bulk_calls);
 assert(zynum_native_gemm_f64_row_major_tn_v1(context.data,M,N,K,1,input,SPAN,LD,input+1,SPAN-1,LD,-0.0,
                                            output,M*LDC,LDC,&report)==ZYNUM_NATIVE_BUDGET_EXCEEDED);
 assert(report.provider_status==HETERIS_BUDGET_EXCEEDED&&report.resource_stage==ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE);
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED&&report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(atomic_load(&bulk_calls)==before&&memcmp(output,initial,sizeof output)==0);

 for(unsigned trial=0;trial<2;++trial){
  const double alpha=trial?-0.796133:1,beta=trial?0.543213:-0.0;
  if(trial)for(unsigned i=0;i<M*LDC;++i)if(i%LDC<N)initial[i]=(double)(i+1)/37.6;
  memcpy(output,initial,sizeof output);memcpy(expected,initial,sizeof expected);
  for(unsigned i=0;i<M;++i)for(unsigned j=0;j<N;++j){
   double sum=0;
   for(unsigned q=0;q<K;++q)sum=fma(input[q*LD+1+j],input[q*LD+i],sum);
   const unsigned at=i*LDC+j;
   expected[at]=trial?fma(alpha,sum,beta*initial[at]):sum;
  }
  assert(zynum_native_gemm_f64_row_major_tn_ordered_v1(context.data,M,N,K,alpha,input,SPAN,LD,input+1,SPAN-1,LD,beta,
                                                     output,M*LDC,LDC,&report)==ZYNUM_NATIVE_OK);
  assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.output_state==ZYNUM_NATIVE_OUTPUT_COMPLETE);
  assert(report.callbacks_started==report.callbacks_completed&&report.callbacks_completed>0);
  assert(atomic_load(&bulk_calls)==before+trial+1);
  assert(memcmp(output,expected,sizeof output)==0);
  assert(memcmp(input,saved_input,sizeof(double)*SPAN)==0);
 }

 /* A call from a real worker reaches provider admission, which rejects its
    nested bulk. No numerical callback may observe the inner buffers. */
 struct nested_ordered_row_tn nested={.context=context.data,.output=71};
 heteris_rp_bulk_result_v1 outer;
 assert(real_api.cpu_bulk_sync(provider.provider,0,1,1,1,nested_ordered_row_tn,&nested,&outer)==HETERIS_OK);
 assert(nested.status==ZYNUM_NATIVE_WOULD_DEADLOCK&&nested.report.provider_status==HETERIS_WOULD_DEADLOCK);
 assert(nested.report.submission_state==ZYNUM_NATIVE_SUBMISSION_REJECTED&&nested.report.output_state==ZYNUM_NATIVE_OUTPUT_UNCHANGED);
 assert(nested.output==71&&nested.report.callbacks_started==0&&nested.report.callbacks_completed==0);
 assert(atomic_load(&bulk_calls)==before+3);

 /* The proxy lets real callbacks execute, then returns a callback error
    through the Runtime. A quiescent failure must invalidate the output. */
 fail_after_callback=1;
 assert(zynum_native_gemm_f64_row_major_tn_ordered_v1(context.data,M,N,K,1,input,SPAN,LD,input+1,SPAN-1,LD,0,
                                                    output,M*LDC,LDC,&report)==ZYNUM_NATIVE_CALLBACK_FAILURE);
 fail_after_callback=0;
 assert(report.submission_state==ZYNUM_NATIVE_SUBMISSION_QUIESCENT&&report.output_state==ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID);
 assert(report.callback_status==HETERIS_INVALID_ARGUMENT&&report.callbacks_started==report.callbacks_completed&&report.callbacks_completed>0);
 assert(report.cleanup_status==HETERIS_OK&&atomic_load(&bulk_calls)==before+4);
 assert(memcmp(input,saved_input,sizeof(double)*SPAN)==0);
 for(unsigned i=0;i<M*LDC;++i)if(i%LDC>=N)assert(output[i]==initial[i]);

 free(input);free(saved_input);
 ordered_row_tn_work_cases(provider.provider,context,desc.host_bytes_limit);
 const uint64_t copied_charge=prepared_rows_grouped_case(context.data,zynum_native_prepare_rows_f64_v1);
 const uint64_t borrowed_charge=prepared_rows_grouped_case(context.data,zynum_native_prepare_borrowed_rows_f64_v1);
 assert(borrowed_charge<copied_charge);
 printf("native prepared F64 row provider charges: copied=%llu bytes, borrowed=%llu bytes\n",
  (unsigned long long)copied_charge,(unsigned long long)borrowed_charge);
 borrowed_rows_contract_case(context.data);
 borrowed_compact_csr_case(context.data);
 borrowed_run8_csr_case(context.data);
 borrowed_row16_csr_case(context.data);
 borrowed_tiled_scatter_case(context.data,0);
 borrowed_tiled_scatter_case(context.data,1);
 borrowed_skewed_csr_case(context.data);
 borrowed_rows_w8_case(context.data);
 prepared_gather_case(context.data,0);
 prepared_gather_case(context.data,1);
 borrowed_gather_contract_case(context.data,2);
 const prepare_rows_fn preparation[]={zynum_native_prepare_rows_f64_v1,zynum_native_prepare_borrowed_rows_f64_v1};
 for(unsigned i=0;i<sizeof preparation/sizeof preparation[0];++i){
  combined_stencil_rows_case(context.data,preparation[i]);
  combined_stencil_products_case(context.data,0,preparation[i]);
  combined_stencil_products_case(context.data,1,preparation[i]);
 }
 prepared_rows_close_case(context.data);
 assert(real_api.scratch_release(context.lease)==HETERIS_OK);
 /* Re-run borrowed gather with a single task using fresh context storage. */
 heteris_rp_scratch_v1 single;
 allocate(provider.provider,context_capacity,req.alignment<64?64:req.alignment,&single);
 zynum_native_policy_v1 single_policy=policy;
 single_policy.max_parallel_tasks=1;
 assert(zynum_native_context_init_v1(single.data,req.bytes,&provider,&single_policy,&report)==ZYNUM_NATIVE_OK);
 prepared_gather_case(single.data,1);
 borrowed_gather_contract_case(single.data,1);
 assert(zynum_native_context_request_close_v1(single.data,&report)==ZYNUM_NATIVE_OK);
 assert(zynum_native_context_progress_close_v1(single.data,&report)==ZYNUM_NATIVE_OK);
 assert(real_api.scratch_release(single.lease)==HETERIS_OK);
 /* Reclaim the complete budget after success, rejection and failure. */
 heteris_rp_scratch_v1 all_scratch;allocate(provider.provider,desc.host_bytes_limit,1,&all_scratch);
 assert(real_api.scratch_release(all_scratch.lease)==HETERIS_OK);
 assert(real_api.provider_release(provider.provider)==HETERIS_OK);
 assert(heteris_cpu_runtime_destroy_v1(runtime)==HETERIS_OK);
 printf("native ordered F64 row TN passed fused arithmetic, bounded scratch, rejection and quiescent failure\n");
}
