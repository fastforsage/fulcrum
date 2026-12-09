// GEMV f32 для gfx906 (RDNA3 / CDNA): y = W · x
//
// Контракт (совпадает с заглушкой crates/fulcrum-testkit/src/hip_stub.c и с
// HipBackend в crates/fulcrum-runtime/src/hip.rs):
//   w     — n_out × n_in, row-major, f32;
//   x     — n_in, f32;
//   y     — n_out, f32;
//   сетка  grid = ceil(n_out / block), block = 64 (одна волна на строку).
//
// Версия намеренно скалярная: она нужна как эталон на железе — если HIP-путь
// расходится с CPU, причина должна быть в проводке, а не в хитростях ядра.
// Следующий шаг (после подтверждения паритета) — строка на CU + reduction в
// LDS, затем WMMA/ассемблер: см. docs/HIP.md §7.

#include <hip/hip_runtime.h>

extern "C" __global__ void gemv_f32(const float* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   int n_in,
                                   int n_out) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_out) {
        return;
    }
    const float* r = w + (long long)row * n_in;
    float acc = 0.0f;
    for (int i = 0; i < n_in; ++i) {
        acc += r[i] * x[i];
    }
    y[row] = acc;
}
