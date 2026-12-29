/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#include <zynum/cpu.h>

#include <math.h>
#include <stdio.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "Sparse consumer check failed at line %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static int real_products(void) {
    const int32_t offsets32[] = {0, 2, 4};
    const int64_t offsets64[] = {0, 2, 4};
    const int32_t indices32[] = {2, 0, 1, 1};
    const int64_t indices64[] = {2, 0, 1, 1};
    const double values[] = {2, 1, 3, 4};
    const float values32[] = {2, 1, 3, 4};
    const double input[] = {2, 3, 4};
    const float input32[] = {2, 3, 4};
    zynum_const_csr_view_v1 a = {
        {offsets64, 3}, {indices32, 4}, {values, 4}, 2, 3, 64, 32
    };

    for (int offsets = 32; offsets <= 64; offsets += 32) {
        for (int indices = 32; indices <= 64; indices += 32) {
            a.row_offset_bits = offsets;
            a.column_index_bits = indices;
            a.row_offsets.data = offsets == 32 ? (const void *)offsets32 : (const void *)offsets64;
            a.column_indices.data = indices == 32 ? (const void *)indices32 : (const void *)indices64;
            double output[] = {NAN, NAN};
            CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 1,
                (zynum_const_buffer_view_v1){input, 3}, 0, (zynum_buffer_view_v1){output, 2}) == ZYNUM_STATUS_OK);
            CHECK(output[0] == 10 && output[1] == 21);
        }
    }

    const double adjoint_input[] = {2, 3};
    double transposed[] = {NAN, NAN, NAN};
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_TRANSPOSE, 1,
        (zynum_const_buffer_view_v1){adjoint_input, 2}, 0,
        (zynum_buffer_view_v1){transposed, 3}) == ZYNUM_STATUS_OK);
    CHECK(transposed[0] == 2 && transposed[1] == 21 && transposed[2] == 4);

    const double panel_input[] = {2, 1, 99, 3, 2, 99, 4, 3};
    double panel_output[] = {NAN, NAN, 77, NAN, NAN, 88};
    const zynum_const_panel_v1 x = {{panel_input, 8}, 3, 2, 3, ZYNUM_ROW_MAJOR, 0};
    const zynum_panel_v1 y = {{panel_output, 6}, 2, 2, 3, ZYNUM_COLUMN_MAJOR, 0};
    CHECK(zynum_csr_spmm_f64_v1(a, ZYNUM_NO_TRANSPOSE, 1, x, 0, y) == ZYNUM_STATUS_OK);
    CHECK(panel_output[0] == 10 && panel_output[1] == 21 &&
        panel_output[2] == 77 && panel_output[3] == 7 &&
        panel_output[4] == 14 && panel_output[5] == 88);

    a.values.data = values32;
    a.row_offsets.data = offsets32;
    a.row_offset_bits = 32;
    a.column_indices.data = indices64;
    a.column_index_bits = 64;
    float output32[] = {NAN, NAN};
    CHECK(zynum_csr_spmv_f32_v1(a, ZYNUM_NO_TRANSPOSE, 1,
        (zynum_const_buffer_view_v1){input32, 3}, 0, (zynum_buffer_view_v1){output32, 2}) == ZYNUM_STATUS_OK);
    CHECK(output32[0] == 10 && output32[1] == 21);
    const float panel32[] = {2, 3, 4, 99, 1, 2, 3};
    float results32[] = {NAN, NAN, 77, NAN, NAN};
    CHECK(zynum_csr_spmm_f32_v1(a, ZYNUM_NO_TRANSPOSE, 1,
        (zynum_const_panel_v1){{panel32, 7}, 3, 2, 4, ZYNUM_COLUMN_MAJOR, 0}, 0,
        (zynum_panel_v1){{results32, 5}, 2, 2, 3, ZYNUM_ROW_MAJOR, 0}) == ZYNUM_STATUS_OK);
    CHECK(results32[0] == 10 && results32[1] == 7 && results32[2] == 77 &&
        results32[3] == 21 && results32[4] == 14);
    return 0;
}

static int complex_products(void) {
    const int32_t offsets[] = {0, 2};
    const int64_t indices[] = {0, 1};
    const zynum_complex_f64_v1 values[] = {{1, 2}, {3, -1}};
    const zynum_complex_f64_v1 x[] = {{2, 1}, {-1, 2}};
    const zynum_complex_f64_v1 one = {1, 0}, zero = {0, 0};
    const zynum_const_csr_view_v1 a = {{offsets, 2}, {indices, 2}, {values, 2}, 1, 2, 32, 64};
    zynum_complex_f64_v1 y[] = {{NAN, NAN}, {89, 98}};
    CHECK(zynum_csr_spmv_c128_v1(a, ZYNUM_NO_TRANSPOSE, one,
        (zynum_const_buffer_view_v1){x, 2}, zero, (zynum_buffer_view_v1){y, 1}) == ZYNUM_STATUS_OK);
    CHECK(y[0].re == -1 && y[0].im == 12 && y[1].re == 89 && y[1].im == 98);
    CHECK(zynum_csr_spmm_c128_v1(a, ZYNUM_CONJ_TRANSPOSE, one,
        (zynum_const_panel_v1){{x, 1}, 1, 1, 1, ZYNUM_ROW_MAJOR, 0}, zero,
        (zynum_panel_v1){{y, 2}, 2, 1, 2, ZYNUM_COLUMN_MAJOR, 0}) == ZYNUM_STATUS_OK);
    CHECK(y[0].re == 4 && y[0].im == -3 && y[1].re == 5 && y[1].im == 5);
    return 0;
}

static int invalid_inputs(void) {
    const int32_t offsets[] = {0, 1};
    const int32_t invalid_offsets[] = {1, 1};
    const int64_t columns[] = {0};
    const int64_t invalid_columns[] = {-1};
    const double values[] = {NAN};
    double buffer[] = {NAN, 7, 99};
    const zynum_const_buffer_view_v1 x = {buffer, 1};
    const zynum_buffer_view_v1 y = {buffer + 1, 1};
    zynum_const_csr_view_v1 a = {{offsets, 2}, {columns, 1}, {values, 1}, 1, 1, 32, 64};
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0, x, 2, y) == ZYNUM_STATUS_OK);
    CHECK(buffer[1] == 14);
    a.row_offsets.data = invalid_offsets;
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0, x, 0, y) == ZYNUM_STATUS_INVALID_ROW_OFFSETS);
    CHECK(buffer[1] == 14);
    a.row_offsets.data = offsets;
    a.column_indices.data = invalid_columns;
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0, x, 0, y) == ZYNUM_STATUS_INVALID_COLUMN_INDEX);
    CHECK(buffer[1] == 14);
    a.column_indices.data = columns;
    CHECK(zynum_csr_spmv_f64_v1(a, 0, 0, x, 0, y) == ZYNUM_STATUS_INVALID_FLAG);
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0, x, 0,
        (zynum_buffer_view_v1){buffer, 1}) == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    CHECK(isnan(buffer[0]) && buffer[1] == 14);
    CHECK(zynum_csr_spmm_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0,
        (zynum_const_panel_v1){{buffer, 3}, 1, 1, 1, ZYNUM_COLUMN_MAJOR, 0}, 0,
        (zynum_panel_v1){{buffer + 2, 1}, 1, 1, 1, ZYNUM_COLUMN_MAJOR, 0}) == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    CHECK(buffer[2] == 99);
    a.row_offset_bits = 16;
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0, x, 0, y) == ZYNUM_STATUS_INVALID_FLAG);
    a.row_offset_bits = 32;
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0,
        (zynum_const_buffer_view_v1){buffer, INT64_MAX}, 0, y) == ZYNUM_STATUS_SIZE_OVERFLOW);
    CHECK(zynum_csr_spmm_f64_v1(a, ZYNUM_NO_TRANSPOSE, 0,
        (zynum_const_panel_v1){{buffer, 1}, 1, 1, 0, ZYNUM_COLUMN_MAJOR, 0}, 0,
        (zynum_panel_v1){{buffer + 1, 1}, 1, 1, 1, ZYNUM_COLUMN_MAJOR, 0}) == ZYNUM_STATUS_INVALID_LEADING_DIMENSION);
    CHECK(buffer[1] == 14);
    return 0;
}

static int empty_products(void) {
    const int64_t offsets[] = {0, 0, 0};
    const zynum_const_csr_view_v1 a = {{offsets, 3}, {NULL, 0}, {NULL, 0}, 2, 0, 64, 32};
    double y[] = {NAN, NAN, 97, NAN, NAN};
    CHECK(zynum_csr_spmv_f64_v1(a, ZYNUM_NO_TRANSPOSE, 1,
        (zynum_const_buffer_view_v1){NULL, 0}, 0,
        (zynum_buffer_view_v1){y, 2}) == ZYNUM_STATUS_OK);
    CHECK(y[0] == 0 && y[1] == 0);
    CHECK(zynum_csr_spmm_f64_v1(a, ZYNUM_NO_TRANSPOSE, 1,
        (zynum_const_panel_v1){{NULL, 0}, 0, 2, INT64_MAX, ZYNUM_COLUMN_MAJOR, 0}, 0,
        (zynum_panel_v1){{y, 5}, 2, 2, 3, ZYNUM_COLUMN_MAJOR, 0}) == ZYNUM_STATUS_OK);
    CHECK(y[0] == 0 && y[1] == 0 && y[2] == 97 && y[3] == 0 && y[4] == 0);
    return 0;
}

int main(void) {
    if (real_products() || complex_products() || invalid_inputs() || empty_products()) return 1;
    puts("Stand-alone CPU CSR products passed.");
    return 0;
}
