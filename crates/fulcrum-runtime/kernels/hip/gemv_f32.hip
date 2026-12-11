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

// Волна 64 — это свойство GFX9, а не настройка. У gfx906 (Vega 20: MI50/MI60,
// Radeon Pro VII) волна всегда 64 лейна, wave32 появился только в GFX10 (RDNA),
// и для gfx9 такой цели у компилятора нет вовсе.
//
// Ядро на 64 завязано в трёх местах: `lane >> 5` делит волну на два супер-блока
// (int8-путь), `__shfl_down(..., WAVE)` шириной 64 сшивает сумму по всей волне,
// а хост считает `wave = threadIdx.x / 64` (BLOCK / WAVE строк на блок). На
// карте с волной 32 результат не «медленнее», а неверный: shuffle не выходит за
// свою волну, поэтому вторая половина лейнов посчитает слагаемые и не отдаст их
// никому — сумма по строке потеряет половину вкладов, без единого сообщения.
// Поэтому отказ на сборке hsaco, а не тихая порча чисел.
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 64
#error "gemv_f32.hip написан под волну 64 лейна (GFX9). Для GFX10+ нужен порт: WAVE=32, lane>>5 -> lane>>4, ширина shuffle 32, ROWS_PER_BLOCK в hip.rs."
#endif

#define WAVE 64

// Редукция суммы по волне: у каждой строки — своя волна, пишет лейн 0.
__device__ __forceinline__ void row_epilogue(float acc, int lane, float *__restrict__ y,
                                             int row);

// Скалярное произведение одной строки квантованной матрицы на `x`.
// Объявлено заранее: ядра идут выше математики (она общая для всех форматов).
__device__ __forceinline__ float quant_row_dot(const unsigned char *__restrict__ r,
                                               const float *__restrict__ x,
                                               int lane,
                                               int n_in,
                                               int dtype);

__device__ __forceinline__ void row_epilogue(float acc, int lane, float *__restrict__ y,
                                             int row) {
    #pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) {
        acc += __shfl_down(acc, off, WAVE);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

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

    row_epilogue(acc, lane, y, row);
}

// --- Квантованные веса: вариант 1, `x` в глобальной памяти (как было) --------
extern "C" __global__ void gemv_quant(const unsigned char *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ y,
                                      int n_in,
                                      int n_out,
                                      int dtype,
                                      int row_bytes) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wave = threadIdx.x / WAVE;
    const int row = blockIdx.x * (blockDim.x / WAVE) + wave;
    if (row >= n_out) {
        return;
    }
    const unsigned char *r = w + (long long)row * row_bytes;
    row_epilogue(quant_row_dot(r, x, lane, n_in, dtype), lane, y, row);
}

// --- Пакет матриц за один запуск -------------------------------------------
//
// Зачем: на MoE-модели за токен 1321 GEMV (`QKV`, `gate`/`up` каждого из 8
// экспертов, `down`, роутер, `wo`…), и каждый — отдельный запуск с отдельной
// точкой синхронизации. Здесь независимые GEMV одного слоя идут одним ядром:
// блок знает, к какой матрице относится (по `first_block`), кладёт её `x` в
// LDS и считает свои 4 строки.
//
// Матрицы в пакете: одинаковые `n_in`, `row_bytes` и формат; разное `n_out`.
// Так устроены QKV (n_heads*dh против n_kv*dh), gate/up экспертов и down.
//
// Числа не меняются: та же `quant_row_dot`, тот же порядок суммирования —
// пакет влияет только на то, сколько ядер запущено, а не на арифметику.
#define MAX_SET 16

struct QuantSet {
    const unsigned char *w[MAX_SET];
    const float *x[MAX_SET];
    float *y[MAX_SET];
    int n_out[MAX_SET];
    int first_block[MAX_SET + 1];
};

extern "C" __global__ void gemv_quant_set(QuantSet s, int n_mat, int n_in, int dtype,
                                          int row_bytes) {
    extern __shared__ float xs[];
    // Лишние блоки (сетка шире, чем сумма строк) не должны ничего читать:
    // без этой проверки они бы искали матрицу за пределами `first_block`.
    if (int(blockIdx.x) >= s.first_block[n_mat]) {
        return;
    }
    // К какой матрице относится этот блок: `first_block` — накопительные
    // номера блоков, поэтому поиск линейный, но по ≤16 элементам.
    int m = 0;
    while (m + 1 < n_mat && int(blockIdx.x) >= s.first_block[m + 1]) {
        ++m;
    }
    const float *xm = s.x[m];
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        xs[i] = xm[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & (WAVE - 1);
    const int wave = threadIdx.x / WAVE;
    const int row = (int(blockIdx.x) - s.first_block[m]) * (int(blockDim.x) / WAVE) + wave;
    if (row >= s.n_out[m]) {
        return;
    }
    const unsigned char *r = s.w[m] + (long long)row * row_bytes;
    row_epilogue(quant_row_dot(r, xs, lane, n_in, dtype), lane, s.y[m], row);
}

// Тот же пакет, но `x` читается из глобальной памяти: нужен, когда `x` не
// влезает в LDS (широкие матрицы) или когда LDS выключен в `FULCRUM_GEMV_LDS=0`
// для честного A/B. Пакетирование при этом сохраняется.
extern "C" __global__ void gemv_quant_set_g(QuantSet s, int n_mat, int n_in, int dtype,
                                            int row_bytes) {
    if (int(blockIdx.x) >= s.first_block[n_mat]) {
        return;
    }
    int m = 0;
    while (m + 1 < n_mat && int(blockIdx.x) >= s.first_block[m + 1]) {
        ++m;
    }
    const int lane = threadIdx.x & (WAVE - 1);
    const int wave = threadIdx.x / WAVE;
    const int row = (int(blockIdx.x) - s.first_block[m]) * (int(blockDim.x) / WAVE) + wave;
    if (row >= s.n_out[m]) {
        return;
    }
    const unsigned char *r = s.w[m] + (long long)row * row_bytes;
    row_epilogue(quant_row_dot(r, s.x[m], lane, n_in, dtype), lane, s.y[m], row);
}

// --- Квантованные веса: вариант 2, `x` сначала в LDS -------------------------
//
// Зачем: на каждую строку матрицы приходится n_in чтений `x`, а сама строка
// Q4_K весит n_in/2 байт — то есть глобального трафика по `x` в 7 раз больше,
// чем по весам. `x` при этом не влезает в 16 КБ кэша L1V на CU и весь идёт в
// L2: для матрицы 5120×2048 это ~40 МБ чтений L2 на один GEMV против 5 МБ
// полезных весов. Отсюда и «26 ГБ/с» при ~800 ГБ/с у HBM.
//
// Здесь `x` один раз кладётся в LDS всем блоком, и все 4 строки блока читают
// его оттуда (LDS gfx906 — 64 КБ на CU, ~128 Б/такт). Арифметика и порядок
// суммирования не меняются, поэтому результат совпадает с вариантом 1
// бит-в-бит — этот вариант не может «посчитать другое», только быстрее.
//
// Ограничение: n_in·4 байт должны влезть в LDS блока; хост зовёт это ядро,
// только когда влезает (см. `lds_bytes` в hip.rs), иначе — вариант 1.
extern "C" __global__ void gemv_quant_lds(const unsigned char *__restrict__ w,
                                          const float *__restrict__ x,
                                          float *__restrict__ y,
                                          int n_in,
                                          int n_out,
                                          int dtype,
                                          int row_bytes) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        xs[i] = x[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & (WAVE - 1);
    const int wave = threadIdx.x / WAVE;
    const int row = blockIdx.x * (blockDim.x / WAVE) + wave;
    if (row >= n_out) {
        return;
    }
    const unsigned char *r = w + (long long)row * row_bytes;
    row_epilogue(quant_row_dot(r, xs, lane, n_in, dtype), lane, y, row);
}


// ----------------------------------------------------------------------------
// Квантованные веса: деквант в момент чтения, без промежуточной копии в f32.
// Раскладки блоков сверены с dequant_q8_0/dequant_q6_k в
// crates/fulcrum-kernels/src/quant.rs и лежат байт-в-байт как в файле GGUF.
// ----------------------------------------------------------------------------
#define QK8_0 32
#define QK_K 256

__device__ __forceinline__ float h2f(const unsigned short h) {
    // f16 → f32 без инструкций половинной точности: gfx906 их не любит
    const unsigned int sign = (h >> 15) & 1u;
    const unsigned int exp = (h >> 10) & 0x1Fu;
    const unsigned int mant = h & 0x3FFu;
    if (exp == 0) {
        const float v = (float)mant * (1.0f / (1u << 24));
        return sign ? -v : v;
    }
    if (exp == 31) {
        return sign ? -INFINITY : INFINITY;
    }
    const unsigned int bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    return __int_as_float((int)bits);
}

// --- Q8_0: строка разбита на блоки по 32 значения; в блоке 34 байта ---
// Половина волны (32 лейна) ведёт один блок: blk[2+l] — подряд идущие int8,
// x[l] — подряд идущие float. Лейны 32..63 берут следующий блок (см. цикл).
__device__ __forceinline__ float q8_0_half_dot(const unsigned char *blk,
                                               const float *__restrict__ x,
                                               int l) {
    const float d = h2f(*(const unsigned short *)blk);
    const signed char q = (signed char)blk[2 + l];
    return d * (float)q * x[l];
}

// --- Q6_K: блок 256 значений, лейн забирает четыре: l, l+32, l+64, l+96 ---
// Повторяет dequant_q6_k построчно: ql[0..64) и ql[64..128) — две половины по
// 128 значений; qh[0..32) и qh[32..64); шкалы sc[0..8) и sc[8..16).
__device__ __forceinline__ float q6_k_block_dot(const unsigned char *blk,
                                                const float *__restrict__ x,
                                                int lane) {
    const int half = lane >> 5;        // 0 или 1: какая половина блока
    const int l = lane & 31;           // 0..31
    const unsigned char *ql = blk + half * 64;
    const unsigned char *qh = blk + 128 + half * 32;
    const signed char *sc = (const signed char *)(blk + 192 + half * 8);

    const int is = l / 16;
    const float d = h2f(*(const unsigned short *)(blk + 208));

    const int q1 = (int)(ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
    const int q2 = (int)(ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
    const int q3 = (int)(ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
    const int q4 = (int)(ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);

    const int base = half * 128;
    const int i0 = base + l;
    float acc = d * (float)sc[is] * (float)(q1 - 32) * x[i0];
    acc += d * (float)sc[is + 2] * (float)(q2 - 32) * x[i0 + 32];
    acc += d * (float)sc[is + 4] * (float)(q3 - 32) * x[i0 + 64];
    acc += d * (float)sc[is + 6] * (float)(q4 - 32) * x[i0 + 96];
    return acc;
}

// --- Q4_K / Q5_K: 256 значений на блок, 4-битные кванты со сдвигом ---
// y = d·sc·q − dmin·m. 12 байт шкал упакованы шестибитками: для j < 4 это
// прямые байты, для j ≥ 4 — старшие два бита берутся из q[j−4].
__device__ __forceinline__ void k_scale_min(const int j, const unsigned char *q,
                                            float *sc, float *m) {
    if (j < 4) {
        *sc = (float)(q[j] & 63);
        *m = (float)(q[j + 4] & 63);
    } else {
        *sc = (float)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Один подблок (32 значения) Q4_K/Q5_K: лейн берёт значение `l` из двух
// подблоков пары — младшие и старшие 4 бита одного и того же байта qs.
__device__ __forceinline__ float k4_pair_dot(const unsigned char *qs,
                                             const unsigned char *qh,
                                             int bit, int l, int base,
                                             float d1, float m1, float d2,
                                             float m2,
                                             const float *__restrict__ x,
                                             bool five_bit) {
    const unsigned char byte = qs[l];
    const float lo = (float)(byte & 0x0F) + (five_bit ? 16.0f * (float)((qh[l] >> bit) & 1) : 0.0f);
    const float hi = (float)(byte >> 4) + (five_bit ? 16.0f * (float)((qh[l] >> (bit + 1)) & 1) : 0.0f);
    return (d1 * lo - m1) * x[base + l] + (d2 * hi - m2) * x[base + l + 32];
}

__device__ __forceinline__ float q45_k_block_dot(const unsigned char *blk,
                                                 const float *__restrict__ x,
                                                 int lane, bool five_bit) {
    const float d = h2f(*(const unsigned short *)blk);
    const float dmin = h2f(*(const unsigned short *)(blk + 2));
    const unsigned char *scales = blk + 4;
    // у Q5_K старшие биты (qh[32]) лежат ДО qs[128] — как в ggml
    const unsigned char *qh = blk + 16;
    const unsigned char *qs = five_bit ? blk + 48 : blk + 16;

    const int half = lane >> 5;  // 0 или 1: какая половина блока (128 значений)
    const int l = lane & 31;
    float acc = 0.0f;
    for (int k = 0; k < 2; ++k) {
        const int is = 4 * half + 2 * k;
        float s1, m1, s2, m2;
        k_scale_min(is, scales, &s1, &m1);
        k_scale_min(is + 1, scales, &s2, &m2);
        acc += k4_pair_dot(qs + (2 * half + k) * 32, qh, 2 * (2 * half + k), l,
                           half * 128 + k * 64, d * s1, dmin * m1, d * s2,
                           dmin * m2, x, five_bit);
    }
    return acc;
}

// --- IQ4_XS: 136 байт на 256 значений, шкала подблока — 6-битка минус 32,
// сами значения — по таблице IQ4_NL (нелинейной).
__device__ __forceinline__ float iq4_xs_block_dot(const unsigned char *blk,
                                                  const float *__restrict__ x,
                                                  int lane) {
    const float KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                          1,    13,   25,  38,  53,  69,  89,  113};
    const float d = h2f(*(const unsigned short *)blk);
    const unsigned int sh =
        (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);  // scales_h
    const unsigned char *sl = blk + 4;                       // scales_l[4]
    const unsigned char *qs = blk + 8;                       // 128 байт 4-биток

    const int half = lane >> 5;  // 0 или 1: 128 значений
    const int l = lane & 31;
    const int j = l & 15;        // внутри подблока: младшая или старшая 4-битка
    const bool high = (l >> 4) != 0;
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const int ib = 4 * half + k;
        const int lo = (sl[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
        const int hi = (int)((sh >> (2 * ib)) & 3);
        const float dl = d * (float)((lo | (hi << 4)) - 32);
        const unsigned char byte = qs[ib * 16 + j];
        const int nib = high ? (byte >> 4) : (byte & 0x0F);
        acc += dl * KV[nib] * x[half * 128 + k * 32 + l];
    }
    return acc;
}

// Одна строка матрицы: `x` — тот же вектор для всех строк (глобальный или
// заранее положенный в LDS — см. gemv_quant_lds ниже).
__device__ __forceinline__ float quant_row_dot(const unsigned char *__restrict__ r,
                                               const float *__restrict__ x,
                                               int lane,
                                               int n_in,
                                               int dtype) {
    float acc = 0.0f;

    if (dtype == 8) { // Q8_0: 32 значения на блок, две полуволны = два блока
        const int half = lane >> 5;
        const int l = lane & 31;
        const int nb = n_in / QK8_0;
        for (int b = half; b < nb; b += 2) {
            acc += q8_0_half_dot(r + b * 34, x + b * QK8_0, l);
        }
    } else if (dtype == 14) { // Q6_K: 256 значений на блок, волна = блок
        // (half внутри q6_k_block_dot: 64 лейна × 4 значения = 256)
        for (int b = 0; b < n_in / QK_K; ++b) {
            acc += q6_k_block_dot(r + b * 210, x + b * QK_K, lane);
        }
    } else if (dtype == 12 || dtype == 13) { // Q4_K / Q5_K: 144 / 176 байт
        const int rb = (dtype == 12) ? 144 : 176;
        const bool five = (dtype == 13);
        for (int b = 0; b < n_in / QK_K; ++b) {
            acc += q45_k_block_dot(r + b * rb, x + b * QK_K, lane, five);
        }
    } else if (dtype == 23) { // IQ4_XS: 136 байт на 256 значений
        for (int b = 0; b < n_in / QK_K; ++b) {
            acc += iq4_xs_block_dot(r + b * 136, x + b * QK_K, lane);
        }
    }

    return acc;
}

// --- Квантованные веса × q8_1: целочисленные ядра (dp4a) ---------------------
//
// Форматы: Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23). Все четыре
// раскладываются так, что код значения помещается в int8, поэтому скалярное
// произведение становится целочисленным и `v_dot4_i32_i8` (`dp4a`) считает
// четыре умножения со сложением за одну инструкцию:
//
//   Q4_K    код 0..15                       × d·sc, минимум −dmin·m
//   Q5_K    код 0..31 (5-й бит в qh)        × d·sc, минимум −dmin·m
//   Q6_K    код q−32 ∈ −32..31              × d·sc (шкала на 16 значений)
//   IQ4_XS  код — таблица IQ4_NL ∈ −127..113 × d·(sc−32), без минимума
//
// Раскладка лейнов у всех одна: 32 лейна ведут один супер-блок (256 значений),
// лейн делает два `dp4a` (по 4 значения), вторая половина волны берёт
// следующий супер-блок (шаг 2). Единообразие не косметика: пакетное ядро
// выбирает функцию по `dtype` в рантайме, и любая своя раскладка ломала бы
// общий цикл.
//
// Умножение на шкалы — в float: `(d·sc)·d_a·(int)dot`. Это не «полу-float»:
// целочисленным остаётся то, что и было целым (коды × активация), а шкала
// формата — единственное, что в GGUF не целое.
// --- Q4_K × q8_1: целочисленное ядро (dp4a) ----------------------------------
//
// Зачем. У Q4_K веса уже 4-битные, а поток `x` в f32 — 4 байта на значение, то
// есть по объёму в 8 раз больше самих весов; на строку выходит `n_in/2` байт
// весов против `n_in·4` байт `x`. Плюс математика float: два умножения со
// сложением на каждое значение. Если свести и активацию к 8 битам, скалярное
// произведение становится целочисленным, а `v_dot4_i32_i8` считает четыре
// умножения со сложением за одну инструкцию (на gfx906 эта инструкция есть).
//
// `x` приходит упакованным (готовит хост, `pack_q8_1` в hip.rs):
//   [int8 q[n_in]] [float d[n_in/32]] [float s[n_in/32]]
// q[i] = clamp(round(x[i] / d[i/32]), -127, 127), d — шкала подблока из 32
// значений, s — сумма исходных x по нему (нужна члену `dmin·m` у Q4_K, иначе
// пришлось бы складывать x по подблоку внутри ядра).
//
// Раскладка. Супер-блок Q4_K — 256 значений и 8 подблоков по 32. В `qs` байт j
// хранит младшей 4-биткой значение j, старшей — значение j+32: четыре подряд
// идущих байта дают сразу 4 «низких» и 4 «высоких» значения, по одному `dp4a`
// на четвёрку. Значит 8 лейнов закрывают 64-значную группу, 32 лейна —
// супер-блок, а вторая половина волны берёт следующий супер-блок (шаг 2).
//
// Умножение на шкалы делается по подблоку и в float: `(d·sc)·d_a·(int)dot`, а
// член минимума `dmin·m` со знаком минус добавляет один лейн из восьми (t == 0)
// уже по готовой сумме `s` — сумма всё равно сводится по всей волне, поэтому
// распределение слагаемых по лейнам на результат не влияет.

// 4 умножения int8 со сложением в int32. На gfx906 это `v_dot4_i32_i8`.
__device__ __forceinline__ int dot4_i8(int a, int b, int c) {
#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
#endif
    // Переносимый путь: он же нужен заглушке HIP в тестах (g++).
    const signed char a0 = (signed char)(a & 0xFF), a1 = (signed char)((a >> 8) & 0xFF);
    const signed char a2 = (signed char)((a >> 16) & 0xFF), a3 = (signed char)((a >> 24) & 0xFF);
    const signed char b0 = (signed char)(b & 0xFF), b1 = (signed char)((b >> 8) & 0xFF);
    const signed char b2 = (signed char)((b >> 16) & 0xFF), b3 = (signed char)((b >> 24) & 0xFF);
    return c + (int)a0 * (int)b0 + (int)a1 * (int)b1 + (int)a2 * (int)b2 + (int)a3 * (int)b3;
}

// Одна строка Q4_K на упакованном q8_1. Возвращает вклад лейна в `y[row]`.
__device__ __forceinline__ float q4k_i8_row_dot(const unsigned char *__restrict__ r,
                                                const unsigned char *__restrict__ xq,
                                                int lane,
                                                int n_in) {
    const signed char *qa = (const signed char *)xq;
    const float *xd = (const float *)(xq + n_in);            // шкалы подблоков
    const float *xs = (const float *)(xq + n_in) + n_in / 32; // суммы подблоков

    const int half = lane >> 5;        // 0/1: чётные или нечётные супер-блоки
    const int g = (lane & 31) >> 3;    // 64-значная группа внутри супер-блока
    const int t = lane & 7;            // четвёрка байт (= 8 значений) внутри группы

    float acc = 0.0f;
    const int nb = n_in / QK_K;
    for (int b = half; b < nb; b += 2) {
        const unsigned char *blk = r + b * 144;
        const float d = h2f(*(const unsigned short *)blk);
        const float dmin = h2f(*(const unsigned short *)(blk + 2));
        const unsigned char *scales = blk + 4;
        const unsigned char *p = blk + 16 + g * 32 + t * 4;

        // 4 младших и 4 старших 4-битки — в две упаковки по 4 int8.
        const int lo = (int)(p[0] & 0x0F) | ((int)(p[1] & 0x0F) << 8) |
                       ((int)(p[2] & 0x0F) << 16) | ((int)(p[3] & 0x0F) << 24);
        const int hi = (int)(p[0] >> 4) | ((int)(p[1] >> 4) << 8) |
                       ((int)(p[2] >> 4) << 16) | ((int)(p[3] >> 4) << 24);

        const int base = b * QK_K + g * 64;
        const int qlo = *(const int *)(qa + base + 4 * t);
        const int qhi = *(const int *)(qa + base + 32 + 4 * t);

        float s0, m0, s1, m1;
        k_scale_min(2 * g, scales, &s0, &m0);
        k_scale_min(2 * g + 1, scales, &s1, &m1);
        const int sub0 = b * 8 + 2 * g;

        acc += (d * s0) * xd[sub0] * (float)dot4_i8(lo, qlo, 0);
        acc += (d * s1) * xd[sub0 + 1] * (float)dot4_i8(hi, qhi, 0);
        if (t == 0) {
            // `s` — сумма настоящего x по подблоку: член минимума считается
            // безошибочно, квантование его не портит.
            acc -= (dmin * m0) * xs[sub0];
            acc -= (dmin * m1) * xs[sub0 + 1];
        }
    }
    return acc;
}

// --- Q5_K: тот же скелет, что у Q4_K, плюс пятый бит из `qh[32]` ---------------
// Пятый бит значения `v` лежит в `qh[v & 31]`, бит `v >> 5`: для группы `g`
// (64 значения) это биты `2g` и `2g+1` — та же пара, что у шкал Q4_K.
__device__ __forceinline__ float q5k_i8_row_dot(const unsigned char *__restrict__ r,
                                                const unsigned char *__restrict__ xq,
                                                int lane,
                                                int n_in) {
    const signed char *qa = (const signed char *)xq;
    const float *xd = (const float *)(xq + n_in);
    const float *xs = xd + n_in / 32;

    const int half = lane >> 5;
    const int g = (lane & 31) >> 3;
    const int t = lane & 7;
    const int bit = 2 * g;

    float acc = 0.0f;
    for (int b = half; b < n_in / QK_K; b += 2) {
        const unsigned char *blk = r + b * 176;
        const float d = h2f(*(const unsigned short *)blk);
        const float dmin = h2f(*(const unsigned short *)(blk + 2));
        const unsigned char *scales = blk + 4;
        const unsigned char *qh = blk + 16 + 4 * t;
        const unsigned char *p = blk + 48 + g * 32 + 4 * t;

        int lo = 0, hi = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b_lo = (int)(p[i] & 0x0F) | (((int)(qh[i] >> bit) & 1) << 4);
            const int b_hi = (int)(p[i] >> 4) | (((int)(qh[i] >> (bit + 1)) & 1) << 4);
            lo |= b_lo << (8 * i);
            hi |= b_hi << (8 * i);
        }

        const int base = b * QK_K + g * 64;
        const int qlo = *(const int *)(qa + base + 4 * t);
        const int qhi = *(const int *)(qa + base + 32 + 4 * t);

        float s0, m0, s1, m1;
        k_scale_min(2 * g, scales, &s0, &m0);
        k_scale_min(2 * g + 1, scales, &s1, &m1);
        const int sub0 = b * 8 + 2 * g;

        acc += (d * s0) * xd[sub0] * (float)dot4_i8(lo, qlo, 0);
        acc += (d * s1) * xd[sub0 + 1] * (float)dot4_i8(hi, qhi, 0);
        if (t == 0) {
            acc -= (dmin * m0) * xs[sub0];
            acc -= (dmin * m1) * xs[sub0 + 1];
        }
    }
    return acc;
}

// --- Q6_K: 210 байт на 256 значений, код `q−32`, шкала на 16 значений ----------
// Блок — две половины по 128 значений, в каждой четыре 32-значных куска; кусок
// `c` берёт байты `ql + (c&1)·32 + 4t`, старшие два бита — `qh[c]` со сдвигом
// `2c`, а младшая/старшая 4-битка выбирается по `c >= 2`. Один лейн ведёт кусок
// `c` в обеих половинах: байты те же, сдвиг тот же, отличаются лишь база (+64 у
// `ql`, +32 у `qh`) и номер шкалы (+8).
__device__ __forceinline__ float q6k_i8_row_dot(const unsigned char *__restrict__ r,
                                                const unsigned char *__restrict__ xq,
                                                int lane,
                                                int n_in) {
    const signed char *qa = (const signed char *)xq;
    const float *xd = (const float *)(xq + n_in);

    const int half = lane >> 5;
    const int c = (lane & 31) >> 3;   // 0..3: номер 32-значного куска в половине
    const int t = lane & 7;
    const int shift = 2 * c;
    const bool high = c >= 2;
    const int ql_off = (c & 1) * 32;

    float acc = 0.0f;
    for (int b = half; b < n_in / QK_K; b += 2) {
        const unsigned char *blk = r + b * 210;
        const float d = h2f(*(const unsigned short *)(blk + 208));
        const signed char *sc = (const signed char *)(blk + 192);

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned char *ql = blk + h * 64 + ql_off + 4 * t;
            const unsigned char *qh = blk + 128 + h * 32 + 4 * t;
            // Накопитель — `unsigned`: `q - 32` бывает отрицательным, и
            // `((q-32) & 0xFF) << 24` как знаковый `int` — переполнение, то есть
            // UB. На g++ (тест `hip-kernel-i8.sh`) это работало, на clang под
            // gfx906 — нет: ровно Q6_K и IQ4_XS (единственные два формата с
            // отрицательными кодами) расходились с float-путём на карте.
            unsigned int codes = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int nib = high ? (int)(ql[i] >> 4) : (int)(ql[i] & 0x0F);
                const int q = nib | (((int)(qh[i] >> shift) & 3) << 4);
                codes |= ((unsigned int)(q - 32) & 0xFFu) << (8 * i);
            }
            const int idx = b * QK_K + h * 128 + c * 32 + 4 * t;
            const int qq = *(const int *)(qa + idx);
            // шкала веса — на 16 значений, то есть две на кусок
            const int sci = h * 8 + 2 * c + (t >> 2);
            const int ai = b * 8 + h * 4 + c;
            acc += d * (float)sc[sci] * xd[ai] * (float)dot4_i8((int)codes, qq, 0);
        }
    }
    return acc;
}

// --- IQ4_XS: 136 байт на 256 значений, значения — по таблице IQ4_NL ------------
// Таблица нелинейная, но целиком помещается в int8 (−127…113), поэтому годится
// прямо как операнд `dp4a`. Один лейн берёт четыре байта подблока (младшие
// 4-битки — значения 4t..4t+3, старшие — 16+4t..16+4t+3), то есть 8 значений и
// два `dp4a`; четыре лейна закрывают подблок, 32 лейна — супер-блок.
__device__ __forceinline__ float iq4xs_i8_row_dot(const unsigned char *__restrict__ r,
                                                  const unsigned char *__restrict__ xq,
                                                  int lane,
                                                  int n_in) {
    const float KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                          1,    13,   25,  38,  53,  69,  89,  113};
    const signed char *qa = (const signed char *)xq;
    const float *xd = (const float *)(xq + n_in);

    const int half = lane >> 5;
    const int sb = (lane & 31) >> 2;  // 0..7: подблок (32 значения)
    const int t = lane & 3;

    float acc = 0.0f;
    for (int b = half; b < n_in / QK_K; b += 2) {
        const unsigned char *blk = r + b * 136;
        const float d = h2f(*(const unsigned short *)blk);
        const unsigned int sh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
        const unsigned char *sl = blk + 4;
        const unsigned char *p = blk + 8 + sb * 16 + 4 * t;

        const int lo = (sl[sb >> 1] >> (4 * (sb & 1))) & 0x0F;
        const int hi = (int)((sh >> (2 * sb)) & 3);
        const float dl = d * (float)((lo | (hi << 4)) - 32);

        // Таблица IQ4_NL уходит в отрицательные значения (−127…113), поэтому
        // байты собираются в `unsigned`: `<< 24` у байта со старшим битом — это
        // переполнение знакового `int`, то есть UB (см. комментарий в Q6_K).
        unsigned int cl = 0, ch = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            cl |= ((unsigned int)(int)KV[p[i] & 0x0F] & 0xFFu) << (8 * i);
            ch |= ((unsigned int)(int)KV[p[i] >> 4] & 0xFFu) << (8 * i);
        }
        const int base = b * QK_K + sb * 32 + 4 * t;
        const int qlo = *(const int *)(qa + base);
        const int qhi = *(const int *)(qa + base + 16);
        acc += dl * xd[b * 8 + sb] *
               (float)(dot4_i8((int)cl, qlo, 0) + dot4_i8((int)ch, qhi, 0));
    }
    return acc;
}

// Одна строка матрицы в int8: выбор раскладки по формату. Неизвестный формат
// сюда не попадает (хост проверяет его до запуска), но честнее вернуть ноль,
// чем читать память по чужой раскладке.
__device__ __forceinline__ float quant_i8_row_dot(const unsigned char *__restrict__ r,
                                                  const unsigned char *__restrict__ xq,
                                                  int lane,
                                                  int n_in,
                                                  int dtype) {
    switch (dtype) {
        case 12: return q4k_i8_row_dot(r, xq, lane, n_in);
        case 13: return q5k_i8_row_dot(r, xq, lane, n_in);
        case 14: return q6k_i8_row_dot(r, xq, lane, n_in);
        case 23: return iq4xs_i8_row_dot(r, xq, lane, n_in);
        default: return 0.0f;
    }
}

// Аргументы — как у `gemv_quant`: формат и ширина строки приходят с хоста, так
// что одно ядро закрывает все форматы (раньше формат был зашит в имя ядра).
extern "C" __global__ void gemv_quant_i8(const unsigned char *__restrict__ w,
                                         const unsigned char *__restrict__ xq,
                                         float *__restrict__ y,
                                         int n_in,
                                         int n_out,
                                         int dtype,
                                         int row_bytes) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wave = threadIdx.x / WAVE;
    const int row = blockIdx.x * (blockDim.x / WAVE) + wave;
    if (row >= n_out) {
        return;
    }
    const unsigned char *r = w + (long long)row * row_bytes;
    row_epilogue(quant_i8_row_dot(r, xq, lane, n_in, dtype), lane, y, row);
}

// Тот же счёт, но для пачки матриц: блок находит свою матрицу по `first_block`.
extern "C" __global__ void gemv_quant_i8_set(QuantSet s, int n_mat, int n_in,
                                             int dtype, int row_bytes) {
    if (int(blockIdx.x) >= s.first_block[n_mat]) {
        return;
    }
    int m = 0;
    while (m + 1 < n_mat && int(blockIdx.x) >= s.first_block[m + 1]) {
        ++m;
    }
    const int lane = threadIdx.x & (WAVE - 1);
    const int wave = threadIdx.x / WAVE;
    const int row = (int(blockIdx.x) - s.first_block[m]) * (int(blockDim.x) / WAVE) + wave;
    if (row >= s.n_out[m]) {
        return;
    }
    const unsigned char *r = (const unsigned char *)s.w[m] + (long long)row * row_bytes;
    row_epilogue(quant_i8_row_dot(r, (const unsigned char *)s.x[m], lane, n_in, dtype),
                 lane, s.y[m], row);
}

// --- Внимание одного токена (decode) по KV-кэшу в VRAM ------------------------
//
// После GEMV на хосте дороже всего был именно этот цикл: на каждый токен
// перебираются все прошлые позиции, и на каждую голову заново. Здесь то же
// делает один блок на голову: волна (64 лейна) держит аккумулятор по своей
// части `head_dim`, скалярное произведение сводится через `__shfl`.
//
// Softmax — онлайн, как в flash-attention: по ходу перебора держим максимум `m`
// и сумму `l`, аккумулятор масштабируется на `exp(m_old − m_new)`. Второй проход
// по кэшу не нужен, а результат совпадает с обычным softmax с точностью до
// порядка округления (это и проверяет тест на заглушке).
//
// Гейт (`sigmoid(gate)`) применяет хост: он всё равно считается на одну голову.
extern "C" __global__ void attn_decode(const float *__restrict__ q,
                                       const float *__restrict__ kcache,
                                       const float *__restrict__ vcache,
                                       float *__restrict__ y,
                                       int n_heads, int n_kv, int dh, int n_pos,
                                       float scale) {
    const int hd = blockIdx.x;
    if (hd >= n_heads || n_pos <= 0) {
        return;
    }
    const int group = (n_kv > 0) ? (n_heads / n_kv) : 1;
    const int kvh = hd / (group > 0 ? group : 1);
    const int lane = threadIdx.x;
    const int kv_dim = (n_kv > 0 ? n_kv : 1) * dh;
    const float *qh = q + hd * dh;
    // до четырёх значений на лейн: dh ≤ 4·WAVE = 256
    const int nv = (dh + WAVE - 1) / WAVE;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx = -3.0e38f;
    float l = 0.0f;

    for (int t = 0; t < n_pos; ++t) {
        const float *kt = kcache + (long long)t * kv_dim + kvh * dh;
        const float *vt = vcache + (long long)t * kv_dim + kvh * dh;
        float part = 0.0f;
        for (int v = 0; v < nv; ++v) {
            const int i = lane + v * WAVE;
            if (i < dh) {
                part += qh[i] * kt[i];
            }
        }
        // сумма по волне и рассылка всем лейнам
        #pragma unroll
        for (int off = WAVE / 2; off > 0; off >>= 1) {
            part += __shfl_down(part, off, WAVE);
        }
        const float s = __shfl(part, 0, WAVE) * scale;

        const float m_new = fmaxf(mx, s);
        const float corr = expf(mx - m_new);   // mx = −∞ на первом шаге → 0
        const float p = expf(s - m_new);
        l = l * corr + p;
        for (int v = 0; v < nv; ++v) {
            const int i = lane + v * WAVE;
            if (i < dh) {
                acc[v] = acc[v] * corr + p * vt[i];
            }
        }
        mx = m_new;
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int v = 0; v < nv; ++v) {
        const int i = lane + v * WAVE;
        if (i < dh) {
            y[hd * dh + i] = acc[v] * inv;
        }
    }
}
