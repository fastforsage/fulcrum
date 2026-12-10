#!/usr/bin/env bash
# Раскладка int8-ядра (`dp4a`) по форматам — без карты и без hipcc.
#
# Зачем отдельный тест. Заглушка HIP (`hip_stub.c`) считает int8-GEMV «в лоб»:
# деквант строки × q8_1. Это проверяет проводку (что хост упаковал `x`, выбрал
# ядро и позвал его с правильными аргументами), но **не** раскладку лейнов:
# какие 4-битки в каком байте и какой сдвиг берёт лейн — самое хрупкое место в
# ядре, и на заглушке оно не выполняется вовсе.
#
# Здесь `gemv_f32.hip` компилируется g++ с минимальными шимами, и для каждого
# формата (Q4_K, Q5_K, Q6_K, IQ4_XS) сравниваются два пути на одних данных:
#   * float `quant_row_dot` — эталон, он сверен с CPU на карте (`bench --quant`);
#   * int8 `quant_i8_row_dot` — то, что считается на gfx906 через `v_dot4_i32_i8`.
# Расхождение — это шум 8-битной активации (порядка 1e-3). Ошибка в раскладке
# даёт единицы и видна сразу.
set -euo pipefail
cd "$(dirname "$0")/../.."

if ! command -v g++ >/dev/null 2>&1; then
    echo "пропуск: нет g++"
    exit 0
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/hip"

cat > "$work/hip/hip_runtime.h" <<'SHIM'
#pragma once
#define __global__
#define __device__
#define __host__
#define __shared__
#define __forceinline__ inline
struct float4 { float x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
struct uint2 { unsigned x, y; };
struct ThreadIdx { unsigned x, y, z; };
extern ThreadIdx threadIdx, blockIdx, blockDim;
inline float __shfl_down(float v, int, int) { return v; }
inline int __shfl_down(int v, int, int) { return v; }
inline float __shfl(float v, int, int) { return v; }
/* Настоящий бит-каст: в ядре `h2f` собирает биты f32 и зовёт именно его —
 * заглушка «return 0» превратила бы все шкалы в ноль и тест был бы пустым. */
inline float __int_as_float(int x) { union { int i; float f; } u; u.i = x; return u.f; }
inline int __float_as_int(float x) { union { int i; float f; } u; u.f = x; return u.i; }
inline float4 __ldg(const float4* p) { return *p; }
inline float __ldg(const float* p) { return *p; }
inline void __syncthreads() {}
#include <math.h>
extern "C" int printf(const char*, ...);
SHIM

cat > "$work/harness.cpp" <<'CPP'
#include "hip/hip_runtime.h"
ThreadIdx threadIdx, blockIdx, blockDim;
/* `extern __shared__ float xs[]` в ядрах: на хосте это просто массив. */
float xs[1 << 16];

#include <cmath>
#include <cstdio>
#include "gemv_f32.hip"
#include <cstdlib>
#include <vector>

static unsigned long long rng_state = 0x9E3779B97F4A7C15ull;
static unsigned next_byte() {
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    return (unsigned)(rng_state >> 33) & 0xFF;
}
static float next_unit() { return (float)next_byte() / 128.0f - 1.0f; }

static unsigned short f16_of(float v) {
    if (v == 0.0f) return 0;
    const unsigned bits = *(unsigned*)&v;
    const unsigned sign = (bits >> 16) & 0x8000u;
    const int exp = (int)((bits >> 23) & 0xFF) - 127 + 15;
    const unsigned mant = (bits >> 13) & 0x3FFu;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7C00u);
    return (unsigned short)(sign | ((unsigned)exp << 10) | mant);
}

/* Блок формата: осмысленные шкалы (d = 0.01, sc = 1, min = 0), коды из LCG. */
static void make_block(int dtype, std::vector<unsigned char> &blk) {
    const int bytes = dtype == 12 ? 144 : dtype == 13 ? 176 : dtype == 14 ? 210 : 136;
    blk.assign(bytes, 0);
    for (auto &b : blk) b = (unsigned char)next_byte();
    const unsigned short d = f16_of(0.01f);
    const unsigned short zero = 0;
    switch (dtype) {
        case 12:
        case 13:
            *(unsigned short*)&blk[0] = d;
            *(unsigned short*)&blk[2] = zero;
            blk[4] = blk[5] = blk[6] = blk[7] = 1;  /* sc = 1, m = 0 */
            break;
        case 14:
            for (int i = 192; i < 208; ++i) blk[i] = 1;  /* 16 шкал = 1 */
            *(unsigned short*)&blk[208] = d;
            break;
        default:  /* IQ4_XS: шкала подблока 33 → d·1, старшие 2 бита = 2 */
            *(unsigned short*)&blk[0] = d;
            *(unsigned short*)&blk[2] = 0xAAAA;
            blk[4] = blk[5] = blk[6] = blk[7] = 0x11;
            break;
    }
}

/* q8_1 для int8-ядра: [int8 q[n]] [f32 d[n/32]] [f32 s[n/32]]. */
static std::vector<unsigned char> pack_q8_1(const std::vector<float> &x) {
    const int n = (int)x.size();
    const int nb = n / 32;
    std::vector<unsigned char> out((size_t)n + (size_t)nb * 8, 0);
    signed char *q = (signed char *)out.data();
    float *d = (float *)(out.data() + n);
    float *s = d + nb;
    for (int b = 0; b < nb; ++b) {
        float mx = 0.0f, sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = x[b * 32 + i];
            mx = fmaxf(mx, fabsf(v));
            sum += v;
        }
        const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
        for (int i = 0; i < 32; ++i) {
            float v = roundf(x[b * 32 + i] / scale);
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            q[b * 32 + i] = (signed char)v;
        }
        d[b] = scale;
        s[b] = sum;
    }
    return out;
}

/* Один прогон: `const_x` — активации одинаковые (тогда 8-битное квантование
 * точное, и любой остаток — это ошибка раскладки, а не шум). */
static int run_once(int dtype, const char *name, bool const_x, float tol) {
    const int n_in = 1024;  /* четыре супер-блока: видно и чётность, и шаг */
    std::vector<unsigned char> row;
    for (int b = 0; b < n_in / 256; ++b) {
        std::vector<unsigned char> blk;
        make_block(dtype, blk);
        row.insert(row.end(), blk.begin(), blk.end());
    }
    std::vector<float> x(n_in);
    for (auto &v : x) v = const_x ? 0.5f : next_unit() * 0.5f;
    const std::vector<unsigned char> xq = pack_q8_1(x);

    float exact = 0.0f, quant = 0.0f;
    for (int lane = 0; lane < 64; ++lane) {
        exact += quant_row_dot(row.data(), x.data(), lane, n_in, dtype);
        quant += quant_i8_row_dot(row.data(), xq.data(), lane, n_in, dtype);
    }
    const float den = fmaxf(fabsf(exact), 1e-6f);
    const float rel = fabsf(exact - quant) / den;
    printf("%-8s %-12s float %10.6f · int8 %10.6f · откл. %.2e%s\n", name,
           const_x ? "(x = const)" : "(x случайный)", exact, quant, rel,
           rel < tol ? "" : "   ← РАСКЛАДКА");
    return rel < tol ? 0 : 1;
}

static int check(int dtype, const char *name) {
    int bad = 0;
    /* x одинаковый: шум квантования нулевой, видна только раскладка */
    bad += run_once(dtype, name, true, 1e-4f);
    /* x случайный: допустим шум 8-битной активации */
    bad += run_once(dtype, name, false, 2e-2f);
    return bad;
}

int main() {
    int bad = 0;
    bad += check(12, "Q4_K");
    bad += check(13, "Q5_K");
    bad += check(14, "Q6_K");
    bad += check(23, "IQ4_XS");
    if (bad) {
        printf("провал: %d формат(ов) считаются не как float-путь\n", bad);
        return 1;
    }
    printf("ok   int8-раскладка совпадает с float-путём на всех четырёх форматах\n");
    return 0;
}
CPP

g++ -std=c++17 -O2 -I"$work" -I crates/fulcrum-runtime/kernels/hip \
    -o "$work/i8" "$work/harness.cpp" -lm
"$work/i8"
