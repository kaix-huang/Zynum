/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_GRID_H
#define ZYNUM_GRID_H

#include <zynum/views.h>

#define ZYNUM_GRID_PERIODIC_POISSON_NONE UINT32_C(0)
#define ZYNUM_GRID_PERIODIC_POISSON_CONVERGED UINT32_C(1)
#define ZYNUM_GRID_PERIODIC_POISSON_ITERATION_LIMIT UINT32_C(2)
#define ZYNUM_GRID_PERIODIC_POISSON_RHO_BREAKDOWN UINT32_C(3)
#define ZYNUM_GRID_PERIODIC_POISSON_ALPHA_BREAKDOWN UINT32_C(4)
#define ZYNUM_GRID_PERIODIC_POISSON_OMEGA_BREAKDOWN UINT32_C(5)
#define ZYNUM_GRID_PERIODIC_POISSON_FINAL_RESIDUAL_REJECTED UINT32_C(6)
#define ZYNUM_GRID_PERIODIC_POISSON_NUMERICAL_FAILURE UINT32_C(7)

typedef struct {
    int64_t nx, ny, nz;
    double inv_hx2, inv_hy2, inv_hz2;
    double absolute_tolerance_l2, relative_tolerance;
    uint32_t max_iterations;
} zynum_grid_periodic_poisson_options_f64_v1;

typedef struct {
    zynum_status_v1 status;
    int64_t points, workspace_bytes;
} zynum_grid_periodic_poisson_size_f64_v1;

typedef struct {
    zynum_status_v1 status;
    uint32_t termination_reason;
    uint64_t iterations, action_count;
    double residual_l2, solution_mean;
    uint32_t has_final;
} zynum_grid_periodic_poisson_report_f64_v1;

#ifdef __cplusplus
#define ZYNUM_LAYOUT_ASSERT static_assert
#define ZYNUM_LAYOUT_ALIGNOF alignof
#else
#define ZYNUM_LAYOUT_ASSERT _Static_assert
#define ZYNUM_LAYOUT_ALIGNOF _Alignof
#endif

ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_grid_periodic_poisson_options_f64_v1) == 72 && ZYNUM_LAYOUT_ALIGNOF(zynum_grid_periodic_poisson_options_f64_v1) == 8 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, nx) == 0 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, ny) == 8 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, nz) == 16 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, inv_hx2) == 24 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, inv_hy2) == 32 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, inv_hz2) == 40 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, absolute_tolerance_l2) == 48 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, relative_tolerance) == 56 &&
    offsetof(zynum_grid_periodic_poisson_options_f64_v1, max_iterations) == 64,
    "zynum_grid_periodic_poisson_options_f64_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_grid_periodic_poisson_size_f64_v1) == 24 && ZYNUM_LAYOUT_ALIGNOF(zynum_grid_periodic_poisson_size_f64_v1) == 8 &&
    offsetof(zynum_grid_periodic_poisson_size_f64_v1, status) == 0 &&
    offsetof(zynum_grid_periodic_poisson_size_f64_v1, points) == 8 &&
    offsetof(zynum_grid_periodic_poisson_size_f64_v1, workspace_bytes) == 16,
    "zynum_grid_periodic_poisson_size_f64_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_grid_periodic_poisson_report_f64_v1) == 48 && ZYNUM_LAYOUT_ALIGNOF(zynum_grid_periodic_poisson_report_f64_v1) == 8 &&
    offsetof(zynum_grid_periodic_poisson_report_f64_v1, status) == 0 &&
    offsetof(zynum_grid_periodic_poisson_report_f64_v1, termination_reason) == 4 &&
    offsetof(zynum_grid_periodic_poisson_report_f64_v1, iterations) == 8 &&
    offsetof(zynum_grid_periodic_poisson_report_f64_v1, action_count) == 16 &&
    offsetof(zynum_grid_periodic_poisson_report_f64_v1, residual_l2) == 24 &&
    offsetof(zynum_grid_periodic_poisson_report_f64_v1, solution_mean) == 32 &&
    offsetof(zynum_grid_periodic_poisson_report_f64_v1, has_final) == 40,
    "zynum_grid_periodic_poisson_report_f64_v1 layout");

#undef ZYNUM_LAYOUT_ALIGNOF
#undef ZYNUM_LAYOUT_ASSERT

#ifdef __cplusplus
extern "C" {
#endif

/* Apply the periodic Laplacian to a contiguous grid with nz as the fastest
 * axis. Dimensions are nonnegative, and each buffer holds at least
 * nx * ny * nz elements. The declared input and output ranges must be
 * disjoint. The three inverse squared spacings must be positive and finite.
 */
zynum_status_v1 zynum_grid_periodic_laplacian_f64_v1(
    zynum_const_buffer_view_v1 input, zynum_buffer_view_v1 output,
    int64_t nx, int64_t ny, int64_t nz, double inv_hx2, double inv_hy2, double inv_hz2,
    zynum_workspace_v1 workspace);

/* The Poisson operations require positive dimensions, positive finite
 * inverse squared spacings, and finite nonnegative tolerances. A zero
 * iteration cap is valid. On success the query reports the number of doubles
 * per grid and sufficient workspace bytes for an arbitrary byte address.
 *
 * The solve uses the negative periodic Laplacian and computes a zero-mean
 * solution. Grid storage uses nz as the fastest axis. The full declared RHS,
 * solution and workspace ranges must be pairwise disjoint, including unused
 * capacity and padding. Only a converged solution is published, after checking
 * its residual against the original RHS.
 *
 * Numerical stops that leave the solution unpublished return
 * ZYNUM_STATUS_NUMERICAL_FAILURE with a termination reason. Read residual_l2
 * and solution_mean only when has_final == 1. iterations and action_count
 * describe the iterative solver and exclude final verification.
 */
zynum_grid_periodic_poisson_size_f64_v1 zynum_grid_periodic_poisson_requirements_f64_v1(
    zynum_grid_periodic_poisson_options_f64_v1 options);

zynum_grid_periodic_poisson_report_f64_v1 zynum_grid_periodic_poisson_f64_v1(
    zynum_const_buffer_view_v1 rhs, zynum_buffer_view_v1 solution,
    zynum_grid_periodic_poisson_options_f64_v1 options, zynum_workspace_v1 workspace);

/* Supply a finite initial value for each grid point. The solver removes the
 * initial grid's mean and uses the same workspace query and final residual
 * check. The RHS and initial views may overlap because both are read-only.
 * The initial and solution views may declare the same range to update the
 * initial grid in place. Other overlap between them is rejected. Workspace
 * must be disjoint from the full declared initial range, including unused
 * capacity.
 */
zynum_grid_periodic_poisson_report_f64_v1 zynum_grid_periodic_poisson_with_initial_f64_v1(
    zynum_const_buffer_view_v1 rhs, zynum_const_buffer_view_v1 initial, zynum_buffer_view_v1 solution,
    zynum_grid_periodic_poisson_options_f64_v1 options, zynum_workspace_v1 workspace);

#ifdef __cplusplus
}
#endif

#endif
