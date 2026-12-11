#!/usr/bin/env bash
# Синтаксис HIP-ядер без hipcc и без ROCm.
#
# Зачем: `.hsaco` собирается только на машине с ROCm (и на железе пользователя),
# в CI же компилятора ядер нет вовсе. Из-за этого правка ядра ехала в
# продакшн-образ непроверенной — вплоть до опечатки в имени переменной.
#
# Здесь `gemv_f32.hip` компилируется обычным g++ с крошечной заглушкой
# `hip/hip_runtime.h`: проверяются баланс скобок, типы, имена функций и
# сигнатуры. Семантику (и раскладку памяти) это не заменяет — её проверяет
# паритет на заглушке HIP (`--test backends`) и замер на карте.
set -euo pipefail
cd "$(dirname "$0")/../.."

if ! command -v g++ >/dev/null 2>&1; then
    echo "пропуск: нет g++"
    exit 0
fi

shim=$(mktemp -d)
trap 'rm -rf "$shim"' EXIT
mkdir -p "$shim/hip"
cat > "$shim/hip/hip_runtime.h" <<'SHIM'
// Минимальная заглушка HIP: ядра проверяются на синтаксис, не на кодоген.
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
inline float __shfl(float v, int, int) { return v; }
inline int __shfl_down(int v, int, int) { return v; }
inline float __int_as_float(int) { return 0.f; }
inline float4 __ldg(const float4* p) { return *p; }
inline float fmaf(float a, float b, float c) { return a * b + c; }
inline float expf(float a) { return __builtin_expf(a); }
inline float fmaxf(float a, float b) { return a > b ? a : b; }
#define INFINITY 1e30f
void __syncthreads();
SHIM

for f in crates/*/kernels/hip/*.hip; do
    [ -e "$f" ] || continue
    if g++ -std=c++17 -x c++ -fsyntax-only -I"$shim" -Wall -Wno-unused-variable \
        -Wno-unknown-pragmas "$f"; then
        echo "ok   синтаксис $f"
    else
        echo "ОШИБКА: $f не компилируется" >&2
        exit 1
    fi
done

# Обратная проверка: под волну 32 ядро обязано отказать на сборке, а не
# собраться и посчитать неверно (см. `#error` в шапке `gemv_f32.hip`). Без этой
# проверки защиту можно случайно снять правкой комментария, и никто не заметит:
# на gfx906 всё зелено, а на RDNA сумма по строке теряет половину слагаемых.
for f in crates/*/kernels/hip/*.hip; do
    [ -e "$f" ] || continue
    if g++ -std=c++17 -x c++ -fsyntax-only -I"$shim" -Wno-unknown-pragmas \
        -D__AMDGCN_WAVEFRONT_SIZE=32 "$f" 2>/dev/null; then
        echo "ОШИБКА: $f собрался под волну 32 — защита от RDNA не сработала" >&2
        exit 1
    else
        echo "ok   волна 32 отвергнута $f"
    fi
done
