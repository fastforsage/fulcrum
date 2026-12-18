/*
 * Поддельная librocblas.so для тестов без GPU.
 *
 * Зачем: проверить нашу обвязку (dlopen, символы, хэндл, sgemv, поток) и то,
 * что числа через rocBLAS совпадают с CPU — на машине без AMD.
 *
 * Память «устройства» в HIP-заглушке — обычный malloc, поэтому здесь указатели
 * можно читать напрямую. Реализованы ровно те шесть функций, которые зовёт
 * fulcrum; всё остальное — не наша забота.
 */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int rocblas_status;
typedef void *rocblas_handle;
typedef int rocblas_operation;
typedef int rocblas_int;

#define ROCBLAS_STATUS_SUCCESS 0
#define ROCBLAS_STATUS_INVALID_VALUE 3
#define ROCBLAS_OP_N 111
#define ROCBLAS_OP_T 112

/* тесты проверят, что считал именно rocBLAS */
int fulcrum_rocblas_sgemv_calls = 0;
int fulcrum_rocblas_last_m = 0;
int fulcrum_rocblas_last_n = 0;

struct handle_tag {
    void *stream;
};

rocblas_status rocblas_create_handle(rocblas_handle *out) {
    if (!out) return ROCBLAS_STATUS_INVALID_VALUE;
    struct handle_tag *h = (struct handle_tag *)calloc(1, sizeof(*h));
    if (!h) return ROCBLAS_STATUS_INVALID_VALUE;
    *out = (rocblas_handle)h;
    return ROCBLAS_STATUS_SUCCESS;
}

rocblas_status rocblas_destroy_handle(rocblas_handle h) {
    free(h);
    return ROCBLAS_STATUS_SUCCESS;
}

rocblas_status rocblas_set_stream(rocblas_handle h, void *stream) {
    if (!h) return ROCBLAS_STATUS_INVALID_VALUE;
    ((struct handle_tag *)h)->stream = stream;
    return ROCBLAS_STATUS_SUCCESS;
}

rocblas_status rocblas_get_version_string(char *buf, size_t len) {
    if (!buf || len == 0) return ROCBLAS_STATUS_INVALID_VALUE;
    snprintf(buf, len, "rocblas-stub 0.1 (тест, не ROCm)");
    return ROCBLAS_STATUS_SUCCESS;
}

const char *rocblas_status_to_string(rocblas_status s) {
    return s == ROCBLAS_STATUS_SUCCESS ? "success" : "invalid value";
}

/*
 * y = alpha·op(A)·x + beta·y, всё в «памяти устройства» (то есть в malloc).
 * incx/incy поддержаны (у нас всегда 1), lda — как в BLAS.
 */
rocblas_status rocblas_sgemv(rocblas_handle h, rocblas_operation trans,
                             rocblas_int m, rocblas_int n, const float *alpha,
                             const float *a, rocblas_int lda, const float *x,
                             rocblas_int incx, const float *beta, float *y,
                             rocblas_int incy) {
    if (!h || !alpha || !beta || !a || !x || !y) return ROCBLAS_STATUS_INVALID_VALUE;
    if (m <= 0 || n <= 0 || lda < m) return ROCBLAS_STATUS_INVALID_VALUE;
    if (incx == 0 || incy == 0) return ROCBLAS_STATUS_INVALID_VALUE;

    if (trans == ROCBLAS_OP_N) {
        /* y[i] = sum_j A[i + j*lda] · x[j] */
        for (rocblas_int i = 0; i < m; i++) {
            double sum = 0.0;
            for (rocblas_int j = 0; j < n; j++) {
                sum += (double)a[(size_t)i + (size_t)j * (size_t)lda] * (double)x[(size_t)j * (size_t)incx];
            }
            y[(size_t)i * (size_t)incy] =
                (float)((double)(*alpha) * sum + (double)(*beta) * (double)y[(size_t)i * (size_t)incy]);
        }
    } else {
        /* y[j] = sum_i A[i + j*lda] · x[i] — это и есть «A^T·x» для построчной A */
        for (rocblas_int j = 0; j < n; j++) {
            double sum = 0.0;
            for (rocblas_int i = 0; i < m; i++) {
                sum += (double)a[(size_t)i + (size_t)j * (size_t)lda] * (double)x[(size_t)i * (size_t)incx];
            }
            y[(size_t)j * (size_t)incy] =
                (float)((double)(*alpha) * sum + (double)(*beta) * (double)y[(size_t)j * (size_t)incy]);
        }
    }
    fulcrum_rocblas_sgemv_calls++;
    fulcrum_rocblas_last_m = m;
    fulcrum_rocblas_last_n = n;
    return ROCBLAS_STATUS_SUCCESS;
}
