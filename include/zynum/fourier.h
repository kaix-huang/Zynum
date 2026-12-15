/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_FOURIER_H
#define ZYNUM_FOURIER_H

#include <zynum/views.h>

/* Reusable, synchronous native-precision transforms. Each dimension must
 * be positive with no prime factor larger than 13. Use {1,1,n} for a line
 * and {1,m,n} for a matrix. The last dimension varies fastest.
 *
 * All counts below are in elements. Supply naturally aligned storage. A
 * successful plan borrows the initialized tables. Keep both the plan and
 * its tables unchanged for the lifetime of every copy. Concurrent calls
 * can share a plan with separate output and per-call scratch. Plans are
 * local to the library build that created them. No destroy call is needed.
 * Check status on every query, construction and execution. Use only plans
 * returned by successful init calls or their unchanged copies. Execution
 * checks buffer extents and overlap but cannot authenticate table contents
 * or the precision and shape for which the tables were prepared.
 */
typedef struct {
    int64_t nx, ny, nz;
} zynum_fourier_shape_v1;

typedef struct {
    float re, im;
} zynum_complex_f32_v1;

#define ZYNUM_FFT_C64  UINT32_C(1) /* zynum_complex_f32_v1, real float */
#define ZYNUM_FFT_C128 UINT32_C(2) /* zynum_complex_f64_v1, real double */

#define ZYNUM_FFT_FORWARD       UINT32_C(1)
#define ZYNUM_FFT_BACKWARD      UINT32_C(2)
#define ZYNUM_FFT_REAL_FORWARD  UINT32_C(3)
#define ZYNUM_FFT_REAL_BACKWARD UINT32_C(4)
#define ZYNUM_FFT_IEEE_FORWARD  UINT32_C(5)
#define ZYNUM_FFT_IEEE_BACKWARD UINT32_C(6)

typedef struct {
    zynum_status_v1 status;
    int64_t points, spectrum_elements, table_elements;
    int64_t complex_workspace_elements, real_workspace_elements, ieee_workspace_elements;
} zynum_fft_size_v1;

typedef struct {
    zynum_status_v1 status;
    uint32_t precision;
    zynum_fourier_shape_v1 shape;
    zynum_const_buffer_view_v1 table;
} zynum_fft_plan_v1;

typedef struct {
    zynum_status_v1 status;
    int64_t points, table_elements, line_elements;
} zynum_grid_fourier_size_f64_v1;

typedef struct {
    zynum_status_v1 status;
    zynum_fourier_shape_v1 shape;
    double inv_hx2, inv_hy2, inv_hz2;
    zynum_const_buffer_view_v1 table, multipliers;
} zynum_grid_fourier_plan_f64_v1;

typedef struct {
    zynum_status_v1 status;
    uint32_t has_residual;
    double rhs_mean, projected_rhs_l2, solution_mean, residual_l2, tolerance_l2;
} zynum_grid_fourier_report_f64_v1;

#ifdef __cplusplus
#define ZYNUM_LAYOUT_ASSERT static_assert
#define ZYNUM_LAYOUT_ALIGNOF alignof
#else
#define ZYNUM_LAYOUT_ASSERT _Static_assert
#define ZYNUM_LAYOUT_ALIGNOF _Alignof
#endif

ZYNUM_LAYOUT_ASSERT(sizeof(zynum_complex_f32_v1) == 8 && ZYNUM_LAYOUT_ALIGNOF(zynum_complex_f32_v1) == 4 &&
    offsetof(zynum_complex_f32_v1, re) == 0 && offsetof(zynum_complex_f32_v1, im) == 4,
    "zynum_complex_f32_v1 layout");
ZYNUM_LAYOUT_ASSERT(sizeof(zynum_fourier_shape_v1) == 24 && ZYNUM_LAYOUT_ALIGNOF(zynum_fourier_shape_v1) == 8 &&
    offsetof(zynum_fourier_shape_v1, nx) == 0 && offsetof(zynum_fourier_shape_v1, ny) == 8 &&
    offsetof(zynum_fourier_shape_v1, nz) == 16, "zynum_fourier_shape_v1 layout");
ZYNUM_LAYOUT_ASSERT(sizeof(zynum_fft_size_v1) == 56 && ZYNUM_LAYOUT_ALIGNOF(zynum_fft_size_v1) == 8 &&
    offsetof(zynum_fft_size_v1, status) == 0 && offsetof(zynum_fft_size_v1, points) == 8 &&
    offsetof(zynum_fft_size_v1, spectrum_elements) == 16 && offsetof(zynum_fft_size_v1, table_elements) == 24 &&
    offsetof(zynum_fft_size_v1, complex_workspace_elements) == 32 &&
    offsetof(zynum_fft_size_v1, real_workspace_elements) == 40 &&
    offsetof(zynum_fft_size_v1, ieee_workspace_elements) == 48, "zynum_fft_size_v1 layout");
ZYNUM_LAYOUT_ASSERT(sizeof(zynum_fft_plan_v1) == 48 && ZYNUM_LAYOUT_ALIGNOF(zynum_fft_plan_v1) == 8 &&
    offsetof(zynum_fft_plan_v1, status) == 0 && offsetof(zynum_fft_plan_v1, precision) == 4 &&
    offsetof(zynum_fft_plan_v1, shape) == 8 && offsetof(zynum_fft_plan_v1, table) == 32,
    "zynum_fft_plan_v1 layout");
ZYNUM_LAYOUT_ASSERT(sizeof(zynum_grid_fourier_size_f64_v1) == 32 &&
    ZYNUM_LAYOUT_ALIGNOF(zynum_grid_fourier_size_f64_v1) == 8 &&
    offsetof(zynum_grid_fourier_size_f64_v1, status) == 0 && offsetof(zynum_grid_fourier_size_f64_v1, points) == 8 &&
    offsetof(zynum_grid_fourier_size_f64_v1, table_elements) == 16 &&
    offsetof(zynum_grid_fourier_size_f64_v1, line_elements) == 24, "zynum_grid_fourier_size_f64_v1 layout");
ZYNUM_LAYOUT_ASSERT(sizeof(zynum_grid_fourier_plan_f64_v1) == 88 &&
    ZYNUM_LAYOUT_ALIGNOF(zynum_grid_fourier_plan_f64_v1) == 8 &&
    offsetof(zynum_grid_fourier_plan_f64_v1, status) == 0 && offsetof(zynum_grid_fourier_plan_f64_v1, shape) == 8 &&
    offsetof(zynum_grid_fourier_plan_f64_v1, inv_hx2) == 32 && offsetof(zynum_grid_fourier_plan_f64_v1, inv_hy2) == 40 &&
    offsetof(zynum_grid_fourier_plan_f64_v1, inv_hz2) == 48 && offsetof(zynum_grid_fourier_plan_f64_v1, table) == 56 &&
    offsetof(zynum_grid_fourier_plan_f64_v1, multipliers) == 72, "zynum_grid_fourier_plan_f64_v1 layout");
ZYNUM_LAYOUT_ASSERT(sizeof(zynum_grid_fourier_report_f64_v1) == 48 &&
    ZYNUM_LAYOUT_ALIGNOF(zynum_grid_fourier_report_f64_v1) == 8 &&
    offsetof(zynum_grid_fourier_report_f64_v1, status) == 0 &&
    offsetof(zynum_grid_fourier_report_f64_v1, has_residual) == 4 &&
    offsetof(zynum_grid_fourier_report_f64_v1, rhs_mean) == 8 &&
    offsetof(zynum_grid_fourier_report_f64_v1, projected_rhs_l2) == 16 &&
    offsetof(zynum_grid_fourier_report_f64_v1, solution_mean) == 24 &&
    offsetof(zynum_grid_fourier_report_f64_v1, residual_l2) == 32 &&
    offsetof(zynum_grid_fourier_report_f64_v1, tolerance_l2) == 40, "zynum_grid_fourier_report_f64_v1 layout");

#undef ZYNUM_LAYOUT_ASSERT
#undef ZYNUM_LAYOUT_ALIGNOF

#ifdef __cplusplus
extern "C" {
#endif

/* Table and all three workspace sizes count complex elements of precision.
 * Both directions are unnormalized. Forward uses the negative exponential.
 * A round trip scales by points. The complex transforms read and write
 * points elements. The real pair maps between points real samples and
 * nx * ny * (nz/2 + 1) complex bins. Supply a Hermitian spectrum on real
 * backward. DC and Nyquist terms of each spatial row are treated as real
 * after the inverse transforms of the outer dimensions.
 *
 * Checked calls reject nonfinite input or results and preserve output on
 * error. Only checked complex calls support in-place use, with identical
 * input and output ranges. The two IEEE operations write complex output
 * directly, without finite checks or rollback. Writable buffers must be
 * disjoint from each other and read-only buffers, including unused tails,
 * except for the stated in-place case.
 */
zynum_fft_size_v1 zynum_fft_requirements_v1(zynum_fourier_shape_v1 shape, uint32_t precision);
zynum_fft_plan_v1 zynum_fft_init_v1(zynum_fourier_shape_v1 shape, uint32_t precision, zynum_buffer_view_v1 table);
zynum_status_v1 zynum_fft_execute_v1(zynum_fft_plan_v1 plan, uint32_t operation,
    zynum_const_buffer_view_v1 input, zynum_buffer_view_v1 output, zynum_buffer_view_v1 workspace);

/* Solve -L u = rhs - mean(rhs) for the periodic seven-point Laplacian,
 * choosing mean(u) = 0 to working precision. Spacings are positive finite
 * inverse squares. Enable gradual underflow. Both tolerances are finite
 * and nonnegative. The direct solver verifies the residual in real space
 * against max(absolute_tolerance_l2, relative_tolerance * projected_rhs_l2).
 * It publishes output only on success. A rejected residual returns
 * ZYNUM_STATUS_NUMERICAL_FAILURE and has_residual = 1.
 *
 * The persistent table and the per-call lines count complex F64 elements.
 * The multipliers, rhs, solution and scratch grid each take points doubles.
 * All six declared buffers must be disjoint. A failed init may have
 * modified the table and multiplier prefixes.
 */
zynum_grid_fourier_size_f64_v1 zynum_grid_fourier_requirements_f64_v1(zynum_fourier_shape_v1 shape);
zynum_grid_fourier_plan_f64_v1 zynum_grid_fourier_init_f64_v1(zynum_fourier_shape_v1 shape,
    double inv_hx2, double inv_hy2, double inv_hz2, zynum_buffer_view_v1 table, zynum_buffer_view_v1 multipliers);
zynum_grid_fourier_report_f64_v1 zynum_grid_fourier_poisson_f64_v1(zynum_grid_fourier_plan_f64_v1 plan,
    zynum_const_buffer_view_v1 rhs, zynum_buffer_view_v1 solution, zynum_buffer_view_v1 grid,
    zynum_buffer_view_v1 lines, double absolute_tolerance_l2, double relative_tolerance);

#ifdef __cplusplus
}
#endif

#endif
