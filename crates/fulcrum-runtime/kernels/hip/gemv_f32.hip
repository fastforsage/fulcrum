// GEMV f32 для gfx906 (MI50/MI60): y = W · x
//
// Контракт (совпадает с заглушкой crates/fulcrum-testkit/src/hip_stub.c и с
// HipBackend в crates/fulcrum-runtime/src/hip.rs):
//   w     — n_out × n_in, row-major, f32;
//   x     — n_in, f32;
//   y     — n_out, f32;
//   блок  — 256 потоков = 4 волны по 64 → 4 строки на блок;
//   сетка — ceil(n_out / 4).
//
// Почему так, а не «строка на поток»
// ----------------------------------
// Первая версия была совсем наивной: один поток на строку, скалярные чтения,
// сетка ceil(n_out/64). На MI50 это давало 1.9 ток/с на Llama-3.2-1B, потому что
// поток t читает строку t: соседние потоки сидят в разных кэш-линиях (адреса
// расходятся на n_in·4 байт), и каждый скалярный `r[i]` — отдельная транзакция
// на 4 полезных байта. Плюс потоков всего n_out, а на карте 60 CU × 64 лейна.
//
// Здесь:
//   * одна волна (64 потока) ведёт одну строку — данные по волне читаются
//     подряд, float4 (16 Б на лейн, 1024 Б на волну за шаг) — полная укладка;
//   * внутри волны шаг 64 лейна, то есть линейный проход по строке;
//   * сумма сводится через __shfl_down, запись в y делает лейн 0;
//   * на блок 4 строки: 2048 выходов → 512 блоков, карта загружается целиком.
//
// Формула не менялась: y = Σ w[row][i]·x[i]. Это по-прежнему эталон по математике,
// менялся только порядок чтения памяти.

#include <hip/hip_runtime.h>

#define WAVE 64

extern "C" __global__ void gemv_f32(const float* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   int n_in,
                                   int n_out) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wave = threadIdx.x / WAVE;
    const int row  = blockIdx.x * (blockDim.x / WAVE) + wave;
    if (row >= n_out) {
        return;
    }

    const float* __restrict__ r = w + (long long)row * n_in;
    float acc = 0.0f;

    if ((n_in & 3) == 0) {
        // 16-байтовые чтения: строка выровнена, потому что n_in кратно 4
        const float4* __restrict__ r4 = (const float4*)r;
        const float4* __restrict__ x4 = (const float4*)x;
        const int n4 = n_in >> 2;
        #pragma unroll 4
        for (int i = lane; i < n4; i += WAVE) {
            const float4 a = __ldg(&r4[i]);
            const float4 b = __ldg(&x4[i]);
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
    } else {
        for (int i = lane; i < n_in; i += WAVE) {
            acc = fmaf(r[i], x[i], acc);
        }
    }

    #pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) {
        acc += __shfl_down(acc, off, WAVE);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}
