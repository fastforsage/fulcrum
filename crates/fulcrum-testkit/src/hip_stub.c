/*
 * Поддельная libamdhip64.so для тестов без GPU.
 *
 * Собирается gcc на лету (см. tests/stub.rs) и подсовывается через
 * FULCRUM_HIP_LIB. Зачем: проверить всю нашу обвязку — dlopen, dlsym, probe,
 * hipMalloc/hipMemcpy, загрузку модуля и запуск ядра — на машине без AMD.
 *
 * Что делает «драйвер»: память устройства = malloc, memcpy = memcpy,
 * а hipModuleLaunchKernel для ядра `gemv_f32` честно считает y = W·x на хосте.
 * Так паритетный тест HIP-пути против CPU становится настоящим.
 */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef int hipError_t;
typedef void *hipModule_t;
typedef void *hipFunction_t;
typedef void *hipStream_t;

#define HIP_SUCCESS 0
#define HIP_ERROR_NOT_FOUND 500
#define FULCRUM_STUB_MARKER 0xF0C1

static hipError_t last_error = HIP_SUCCESS;

/* поэкспортируем счётчик запусков ядер — тест проверит, что ядро звали */
int fulcrum_stub_launch_count = 0;
int fulcrum_stub_last_grid = 0;

const char *hipGetErrorName(hipError_t e) { return e == 0 ? "hipSuccess" : "hipErrorNotFound"; }

const char *hipGetErrorString(hipError_t e) {
    switch (e) {
        case 0: return "hipSuccess";
        case HIP_ERROR_NOT_FOUND: return "hipErrorNotFound";
        default: return "hipErrorUnknown";
    }
}

hipError_t hipGetLastError(void) {
    hipError_t e = last_error;
    last_error = HIP_SUCCESS;
    return e;
}

hipError_t hipInit(unsigned int flags) { (void)flags; return HIP_SUCCESS; }

hipError_t hipRuntimeGetVersion(int *version) {
    if (!version) return 1;
    *version = 60053112; /* 6.0.53112 */
    return HIP_SUCCESS;
}

hipError_t hipGetDeviceCount(int *count) {
    if (!count) return 1;
    *count = 2;
    return HIP_SUCCESS;
}

hipError_t hipDeviceGetName(char *name, int len, int device) {
    const char *n = device == 0 ? "AMD Instinct MI50 (stub)" : "AMD Instinct MI60 (stub)";
    if (!name || len <= 0) return 1;
    if (device < 0 || device > 1) return 2;
    strncpy(name, n, (size_t)len - 1);
    name[len - 1] = 0;
    return HIP_SUCCESS;
}

hipError_t hipDeviceGetAttribute(int *value, int attr, int device) {
    (void)device;
    if (!value) return 1;
    switch (attr) {
        case 1: *value = 1024; break;        /* maxThreadsPerBlock */
        case 10: *value = 64; break;         /* warpSize */
        case 13: *value = 1725000; break;    /* clockRate, кГц */
        case 16: *value = 60; break;         /* multiProcessorCount */
        default: *value = 0;
    }
    return HIP_SUCCESS;
}

hipError_t hipMemGetInfo(size_t *free_bytes, size_t *total) {
    if (!free_bytes || !total) return 1;
    *total = (size_t)32 << 30;
    *free_bytes = (size_t)30 << 30;
    return HIP_SUCCESS;
}

hipError_t hipMalloc(void **ptr, size_t size) {
    if (!ptr) return 1;
    *ptr = malloc(size ? size : 1);
    return *ptr ? HIP_SUCCESS : 2;
}

hipError_t hipFree(void *ptr) {
    free(ptr);
    return HIP_SUCCESS;
}

hipError_t hipMemcpy(void *dst, const void *src, size_t bytes, int kind) {
    (void)kind;
    if (!dst || !src) return 1;
    memcpy(dst, src, bytes);
    return HIP_SUCCESS;
}

hipError_t hipDeviceSynchronize(void) { return HIP_SUCCESS; }

/* ---- быстрый транспорт: закреплённая память, асинхронные копии, поток ----
 * Заглушка обязана их отдавать: иначе быстрый путь в HipBackend никогда не
 * включится в тестах, и он окажется непроверенным ровно там, где ломается —
 * на железе. «Закреплённая» память здесь = malloc, копия = memcpy, поток =
 * счётчик, который видно из теста. */
int fulcrum_stub_pinned_allocs = 0;
int fulcrum_stub_async_copies = 0;
int fulcrum_stub_stream_syncs = 0;

hipError_t hipHostMalloc(void **ptr, size_t size, unsigned int flags) {
    if (!ptr) return 1;
    (void)flags;
    *ptr = malloc(size ? size : 1);
    fulcrum_stub_pinned_allocs++;
    return *ptr ? HIP_SUCCESS : 2;
}

hipError_t hipHostFree(void *ptr) {
    free(ptr);
    return HIP_SUCCESS;
}

hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, int kind,
                          hipStream_t stream) {
    (void)kind; (void)stream;
    if (!dst || !src) return 1;
    /* Настоящий HIP отдаёт управление сразу, но у нас копия мгновенная —
     * проверяется проводка, а не тайминги. */
    memcpy(dst, src, bytes);
    fulcrum_stub_async_copies++;
    return HIP_SUCCESS;
}

hipError_t hipStreamCreate(hipStream_t *stream) {
    if (!stream) return 1;
    *stream = malloc(8);
    return *stream ? HIP_SUCCESS : 2;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
    if (!stream) return 1;
    fulcrum_stub_stream_syncs++;
    return HIP_SUCCESS;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
    free(stream);
    return HIP_SUCCESS;
}

hipError_t hipModuleLoadData(hipModule_t *module, const void *image) {
    if (!module || !image) return 1;
    *module = malloc(8);
    *(int *)*module = FULCRUM_STUB_MARKER;
    return *module ? HIP_SUCCESS : 2;
}

hipError_t hipModuleUnload(hipModule_t module) {
    free(module);
    return HIP_SUCCESS;
}

hipError_t hipModuleGetFunction(hipFunction_t *fn, hipModule_t module, const char *name) {
    if (!fn || !module || !name) return 1;
    if (strcmp(name, "gemv_f32") == 0) {
        *fn = (hipFunction_t)1;
        return HIP_SUCCESS;
    }
    if (strcmp(name, "gemv_quant") == 0) {
        *fn = (hipFunction_t)2;
        return HIP_SUCCESS;
    }
    if (strcmp(name, "gemv_quant_set") == 0) {
        *fn = (hipFunction_t)4;
        return HIP_SUCCESS;
    }
    if (strcmp(name, "gemv_quant_set_g") == 0) {
        *fn = (hipFunction_t)5;
        return HIP_SUCCESS;
    }
    if (strcmp(name, "gemv_quant_i8") == 0) {
        *fn = (hipFunction_t)6;
        return HIP_SUCCESS;
    }
    if (strcmp(name, "gemv_quant_i8_set") == 0) {
        *fn = (hipFunction_t)7;
        return HIP_SUCCESS;
    }
    if (strcmp(name, "attn_decode") == 0) {
        *fn = (hipFunction_t)8;
        return HIP_SUCCESS;
    }
    if (strcmp(name, "gemv_quant_lds") == 0) {
        /* LDS-вариант считает то же самое: копию x в LDS делает само ядро,
         * заглушка получает уже готовый указатель на x. */
        *fn = (hipFunction_t)3;
        return HIP_SUCCESS;
    }
    last_error = HIP_ERROR_NOT_FOUND;
    return HIP_ERROR_NOT_FOUND;
}

/*
 * ABI нашего ядра gemv_f32:
 *   (const float *w, const float *x, float *y, int n_in, int n_out)
 * params[i] — указатель на аргумент, то есть адрес значения (float** или int*).
 */
/* ---- квантованные строки: те же формулы, что в quant.rs (F32/Q8_0/Q6_K) ---- */
static float h2f_stub(unsigned short h) {
    unsigned int sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
    if (exp == 0) {
        float v = (float)mant * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31) return sign ? -1e30f : 1e30f;
    {
        unsigned int bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
}

static void dq_q8_0(const unsigned char *src, float *dst, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const unsigned char *blk = src + b * 34;
        float d = h2f_stub(*(const unsigned short *)blk);
        for (int i = 0; i < 32; i++) dst[b * 32 + i] = d * (float)(signed char)blk[2 + i];
    }
}

static void dq_q6_k(const unsigned char *src, float *dst, int n) {
    int nb = n / 256;
    for (int b = 0; b < nb; b++) {
        const unsigned char *blk = src + b * 210;
        float d = h2f_stub(*(const unsigned short *)(blk + 208));
        for (int half = 0; half < 2; half++) {
            const unsigned char *ql = blk + half * 64;
            const unsigned char *qh = blk + 128 + half * 32;
            const signed char *sc = (const signed char *)(blk + 192 + half * 8);
            int base = b * 256 + half * 128;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
                int q2 = (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
                int q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                int q4 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                dst[base + l] = d * (float)sc[is] * (float)(q1 - 32);
                dst[base + l + 32] = d * (float)sc[is + 2] * (float)(q2 - 32);
                dst[base + l + 64] = d * (float)sc[is + 4] * (float)(q3 - 32);
                dst[base + l + 96] = d * (float)sc[is + 6] * (float)(q4 - 32);
            }
        }
    }
}

static void dq_q4_k(const unsigned char *src, float *dst, int n) {
    for (int b = 0; b < n / 256; b++) {
        const unsigned char *blk = src + b * 144;
        float d = h2f_stub(*(const unsigned short *)blk);
        float dmin = h2f_stub(*(const unsigned short *)(blk + 2));
        const unsigned char *scales = blk + 4;
        const unsigned char *qs = blk + 16;
        float *y = dst + b * 256;
        int is = 0, qo = 0, yo = 0;
        for (int i = 0; i < 4; i++) {
            int sc, m;
            if (is < 4) { sc = scales[is] & 63; m = scales[is + 4] & 63; }
            else { sc = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
                   m = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4); }
            float d1 = d * (float)sc, m1 = dmin * (float)m;
            int is2 = is + 1;
            if (is2 < 4) { sc = scales[is2] & 63; m = scales[is2 + 4] & 63; }
            else { sc = (scales[is2 + 4] & 0xF) | ((scales[is2 - 4] >> 6) << 4);
                   m = (scales[is2 + 4] >> 4) | ((scales[is2] >> 6) << 4); }
            float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) y[yo + l] = d1 * (float)(qs[qo + l] & 0xF) - m1;
            yo += 32;
            for (int l = 0; l < 32; l++) y[yo + l] = d2 * (float)(qs[qo + l] >> 4) - m2;
            yo += 32;
            qo += 32;
            is += 2;
        }
    }
}

static void dq_q5_k(const unsigned char *src, float *dst, int n) {
    for (int b = 0; b < n / 256; b++) {
        const unsigned char *blk = src + b * 176;
        float d = h2f_stub(*(const unsigned short *)blk);
        float dmin = h2f_stub(*(const unsigned short *)(blk + 2));
        const unsigned char *scales = blk + 4;
        const unsigned char *qh = blk + 16;
        const unsigned char *ql = blk + 48;
        float *y = dst + b * 256;
        int is = 0, qo = 0, yo = 0;
        unsigned char u1 = 1, u2 = 2;
        for (int i = 0; i < 4; i++) {
            int sc, m;
            if (is < 4) { sc = scales[is] & 63; m = scales[is + 4] & 63; }
            else { sc = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
                   m = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4); }
            float d1 = d * (float)sc, m1 = dmin * (float)m;
            int is2 = is + 1;
            if (is2 < 4) { sc = scales[is2] & 63; m = scales[is2 + 4] & 63; }
            else { sc = (scales[is2 + 4] & 0xF) | ((scales[is2 - 4] >> 6) << 4);
                   m = (scales[is2 + 4] >> 4) | ((scales[is2] >> 6) << 4); }
            float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) {
                int hi = (qh[l] & u1) ? 16 : 0;
                y[yo + l] = d1 * (float)((ql[qo + l] & 0xF) + hi) - m1;
            }
            yo += 32;
            for (int l = 0; l < 32; l++) {
                int hi = (qh[l] & u2) ? 16 : 0;
                y[yo + l] = d2 * (float)((ql[qo + l] >> 4) + hi) - m2;
            }
            yo += 32;
            qo += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static const float KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113};

static void dq_iq4_xs(const unsigned char *src, float *dst, int n) {
    for (int b = 0; b < n / 256; b++) {
        const unsigned char *blk = src + b * 136;
        float d = h2f_stub(*(const unsigned short *)blk);
        unsigned int sh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
        const unsigned char *sl = blk + 4;
        const unsigned char *qs = blk + 8;
        float *y = dst + b * 256;
        for (int ib = 0; ib < 8; ib++) {
            int lo = (sl[ib / 2] >> (4 * (ib % 2))) & 0xF;
            int hi = (int)((sh >> (2 * ib)) & 3);
            float dl = d * (float)((lo | (hi << 4)) - 32);
            const unsigned char *q = qs + ib * 16;
            for (int j = 0; j < 16; j++) {
                y[ib * 32 + j] = dl * KV_IQ4NL[q[j] & 0xF];
                y[ib * 32 + j + 16] = dl * KV_IQ4NL[q[j] >> 4];
            }
        }
    }
}

/* Q4_K: 6-битные шкалы и минимумы — как k_scale_min в gemv_f32.hip */
/* Контракт аргумента-структуры `QuantSet` (см. gemv_quant_set в gemv_f32.hip).
 *
 * Заглушка получает `kernelParams` — массив указателей на значения аргументов.
 * Для аргумента-структуры `params[0]` указывает на саму структуру (по значению),
 * а не на указатель на неё: здесь раньше читали лишний уровень косвенности,
 * повторяя ту же ошибку, что и хост, — и оба «соглашались» друг с другом.
 *
 * Заодно проверяем поля: мусор в них означает, что аргумент передан не по
 * контракту, и лучше вернуть ошибку запуска, чем уронить карту. */
static int quant_set_of(void *const *params, const char **base_out, int *n_mat_out,
                        int *n_in_out, int *dtype_out, int *row_bytes_out) {
    const char *base = (const char *)params[0];
    const int n_mat = *(volatile const int *)params[1];
    const int n_in = *(volatile const int *)params[2];
    const int dtype = *(volatile const int *)params[3];
    const int row_bytes = *(volatile const int *)params[4];
    if (!base || n_mat <= 0 || n_mat > 16) return 6;
    if (n_in <= 0 || n_in > (1 << 20) || row_bytes <= 0 || row_bytes > (1 << 20)) return 6;
    const unsigned char *const *w = (const unsigned char *const *)base;
    const float *const *x = (const float *const *)(base + 16 * sizeof(void *));
    float *const *y = (float *const *)(base + 32 * sizeof(void *));
    const int *n_out = (const int *)(base + 48 * sizeof(void *));
    const int *first = n_out + 16;
    int total = 0;
    for (int m = 0; m < n_mat; m++) {
        if (!w[m] || !x[m] || !y[m]) return 6;
        if (n_out[m] <= 0 || n_out[m] > (1 << 20)) return 6;
        if (first[m] != total) return 6; /* first_block — накопительный */
        total += (n_out[m] + 3) / 4;
    }
    if (first[n_mat] != total) return 6;
    if (base_out) *base_out = base;
    if (n_mat_out) *n_mat_out = n_mat;
    if (n_in_out) *n_in_out = n_in;
    if (dtype_out) *dtype_out = dtype;
    if (row_bytes_out) *row_bytes_out = row_bytes;
    return HIP_SUCCESS;
}

/* Целочисленное ядро `gemv_quant_i8`: эталон считается «в лоб» — строка
 * деквантуется покомпонентно (`dq_*`), затем скалярное произведение с
 * распакованными 8-битными активациями:
 *   `xq` = [int8 q[n_in]] [f32 d[n/32]] [f32 s[n/32]].
 *
 * Почему не так, как в ядре: ядро читает коды четвёрками и раскладывает их по
 * лейнам (`dp4a`), и ровно эта раскладка — самое хрупкое место (сдвиги, какие
 * 4-битки в каком байте). Если бы заглушка повторяла раскладку, обе стороны
 * могли бы ошибиться одинаково и «согласиться» — так уже было с ABI `QuantSet`.
 * Здесь раскладки нет вовсе, поэтому расхождение видно в тесте.
 *
 * Член `−dmin·m` у Q4_K/Q5_K в ядре считается по точной сумме `x` (`xs`), здесь
 * — по восстановленному x; разница на два порядка меньше шума активации. */
static void i8_row_stub(const unsigned char *r, const unsigned char *xq, int n_in,
                        int dtype, float *y, int row) {
    const signed char *qa = (const signed char *)xq;
    float *row_vals = (float *)malloc(sizeof(float) * (size_t)(n_in > 0 ? n_in : 1));
    if (!row_vals) {
        y[row] = NAN;
        return;
    }
    switch (dtype) {
        case 8: dq_q8_0(r, row_vals, n_in); break;
        case 12: dq_q4_k(r, row_vals, n_in); break;
        case 13: dq_q5_k(r, row_vals, n_in); break;
        case 14: dq_q6_k(r, row_vals, n_in); break;
        case 23: dq_iq4_xs(r, row_vals, n_in); break;
        default:
            free(row_vals);
            y[row] = NAN;
            return;
    }
    // Активация в ядре — целые `qa` со шкалой `xd` на каждые 32 значения (плюс
    // точная сумма `xs` для члена `−dmin·m`); здесь то же самое, но поэлементно
    // и без раскладки по лейнам: сначала восстанавливаем x, потом умножаем.
    const float *xd = (const float *)(xq + n_in);
    float acc = 0.0f;
    for (int i = 0; i < n_in; i++) {
        const float x = (float)qa[i] * xd[i / 32];
        acc += row_vals[i] * x;
    }
    free(row_vals);
    y[row] = acc;
}

hipError_t hipModuleLaunchKernel(hipFunction_t fn, unsigned int gx, unsigned int gy,
                                 unsigned int gz, unsigned int bx, unsigned int by,
                                 unsigned int bz, unsigned int shared, hipStream_t stream,
                                 void **params, void **extra) {
    (void)fn; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)shared; (void)stream; (void)extra;
    if (!params) return 1;

    if ((long)fn == 4 || (long)fn == 5) {
        /* gemv_quant_set(QuantSet s, n_mat, n_in, dtype, row_bytes):
         * пакет матриц одним запуском. LDS заглушка не эмулирует (копию в
         * разделяемую память делает само ядро), поэтому считает по тем же
         * указателям напрямую — арифметика ровно та, что у одиночного ядра. */
        const char *base = NULL;
        int n_mat = 0, n_in = 0, dtype = 0, row_bytes = 0;
        int rc = quant_set_of(params, &base, &n_mat, &n_in, &dtype, &row_bytes);
        if (rc != HIP_SUCCESS) return rc;
        /* раскладка struct QuantSet: w[16], x[16], y[16], n_out[16], first_block[17] */
        const unsigned char *const *w = (const unsigned char *const *)base;
        const float *const *x = (const float *const *)(base + 16 * sizeof(void *));
        float *const *y = (float *const *)(base + 32 * sizeof(void *));
        const int *n_out = (const int *)(base + 48 * sizeof(void *));
        fulcrum_stub_launch_count++;
        fulcrum_stub_last_grid = (int)gx;
        float *row = (float *)malloc(sizeof(float) * (size_t)n_in);
        if (!row) return 4;
        for (int m = 0; m < n_mat; m++) {
            for (int r = 0; r < n_out[m]; r++) {
                const unsigned char *src = w[m] + (size_t)r * row_bytes;
                switch (dtype) {
                    case 8: dq_q8_0(src, row, n_in); break;
                    case 12: dq_q4_k(src, row, n_in); break;
                    case 13: dq_q5_k(src, row, n_in); break;
                    case 14: dq_q6_k(src, row, n_in); break;
                    case 23: dq_iq4_xs(src, row, n_in); break;
                    default:
                        free(row);
                        return 5;
                }
                float acc = 0.0f;
                for (int i = 0; i < n_in; i++) acc += row[i] * x[m][i];
                y[m][r] = acc;
            }
        }
        free(row);
        return HIP_SUCCESS;
    }

    if ((long)fn == 8) {
        /* attn_decode(q, kcache, vcache, y, n_heads, n_kv, dh, n_pos, scale).
         * Считаем обычным softmax (онлайн-версия ядра даёт то же с точностью до
         * порядка округления), чтобы тест сравнивал именно математику. */
        const float *q = *(const float **)params[0];
        const float *kc = *(const float **)params[1];
        const float *vc = *(const float **)params[2];
        float *y = *(float **)params[3];
        const int n_heads = *(const int *)params[4];
        const int n_kv = *(const int *)params[5];
        const int dh = *(const int *)params[6];
        const int n_pos = *(const int *)params[7];
        const float scale = *(const float *)params[8];
        if (n_pos < 0 || n_heads <= 0 || dh <= 0) return 6;
        const int group = n_kv > 0 ? n_heads / n_kv : 1;
        const int kv_dim = (n_kv > 0 ? n_kv : 1) * dh;
        float *sc = (float *)malloc(sizeof(float) * (size_t)(n_pos > 0 ? n_pos : 1));
        if (!sc) return 4;
        fulcrum_stub_launch_count++;
        fulcrum_stub_last_grid = (int)gx;
        for (int h = 0; h < n_heads; h++) {
            const int kvh = h / (group > 0 ? group : 1);
            const float *qh = q + (size_t)h * dh;
            float mx = -3.0e38f;
            for (int t = 0; t < n_pos; t++) {
                const float *kt = kc + (size_t)t * kv_dim + (size_t)kvh * dh;
                float acc = 0.0f;
                for (int i = 0; i < dh; i++) acc += qh[i] * kt[i];
                acc *= scale;
                sc[t] = acc;
                if (acc > mx) mx = acc;
            }
            float sum = 0.0f;
            for (int t = 0; t < n_pos; t++) {
                sc[t] = expf(sc[t] - mx);
                sum += sc[t];
            }
            const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int i = 0; i < dh; i++) {
                const float *vt = vc + (size_t)kvh * dh + i;
                float acc = 0.0f;
                for (int t = 0; t < n_pos; t++) acc += sc[t] * vt[(size_t)t * kv_dim];
                y[(size_t)h * dh + i] = acc * inv;
            }
        }
        free(sc);
        return HIP_SUCCESS;
    }

    if ((long)fn == 6) {
        /* gemv_quant_i8(w, xq, y, n_in, n_out, dtype, row_bytes) */
        const unsigned char *w = *(const unsigned char **)params[0];
        const unsigned char *xq = *(const unsigned char **)params[1];
        float *y = *(float **)params[2];
        const int n_in = *(const int *)params[3];
        const int n_out = *(const int *)params[4];
        const int dtype = *(const int *)params[5];
        const int row_bytes = *(const int *)params[6];
        const unsigned long rows_per_block = bx >= 64 ? bx / 64 : 1;
        if ((unsigned long)gx * rows_per_block < (unsigned long)n_out) return 3;
        if (row_bytes <= 0 || n_in <= 0) return 6;
        fulcrum_stub_launch_count++;
        fulcrum_stub_last_grid = (int)gx;
        for (int r = 0; r < n_out; r++) {
            i8_row_stub(w + (size_t)r * (size_t)row_bytes, xq, n_in, dtype, y, r);
        }
        return HIP_SUCCESS;
    }

    if ((long)fn == 7) {
        /* gemv_quant_i8_set(QuantSet s, n_mat, n_in, dtype, row_bytes) */
        const char *base = NULL;
        int n_mat = 0, n_in = 0, dtype = 0, row_bytes = 0;
        int rc = quant_set_of(params, &base, &n_mat, &n_in, &dtype, &row_bytes);
        if (rc != HIP_SUCCESS) return rc;
        const unsigned char *const *w = (const unsigned char *const *)base;
        const unsigned char *const *x = (const unsigned char *const *)(base + 16 * sizeof(void *));
        float *const *y = (float *const *)(base + 32 * sizeof(void *));
        const int *n_out = (const int *)(base + 48 * sizeof(void *));
        fulcrum_stub_launch_count++;
        fulcrum_stub_last_grid = (int)gx;
        for (int m = 0; m < n_mat; m++) {
            for (int r = 0; r < n_out[m]; r++) {
                i8_row_stub(w[m] + (size_t)r * (size_t)row_bytes, x[m], n_in, dtype, y[m], r);
            }
        }
        return HIP_SUCCESS;
    }

    if ((long)fn == 2 || (long)fn == 3) {
        /* gemv_quant / gemv_quant_lds: (w, x, y, n_in, n_out, dtype, row_bytes) */
        const unsigned char *w = *(const unsigned char **)params[0];
        const float *x = *(const float **)params[1];
        float *y = *(float **)params[2];
        int n_in = *(const int *)params[3];
        int n_out = *(const int *)params[4];
        int dtype = *(const int *)params[5];
        int row_bytes = *(const int *)params[6];
        unsigned long rows_per_block = bx >= 64 ? bx / 64 : 1;
        if ((unsigned long)gx * rows_per_block < (unsigned long)n_out) return 3;
        float *row = (float *)malloc(sizeof(float) * (size_t)n_in);
        if (!row) return 4;
        fulcrum_stub_launch_count++;
        fulcrum_stub_last_grid = (int)gx;
        for (int r = 0; r < n_out; r++) {
            const unsigned char *src = w + (size_t)r * row_bytes;
            switch (dtype) {
                case 8: dq_q8_0(src, row, n_in); break;
                case 12: dq_q4_k(src, row, n_in); break;
                case 13: dq_q5_k(src, row, n_in); break;
                case 14: dq_q6_k(src, row, n_in); break;
                case 23: dq_iq4_xs(src, row, n_in); break;
                default:
                    free(row);
                    /* заглушка знает не все форматы: пусть тест упадёт явно */
                    return 5;
            }
            float acc = 0.0f;
            for (int i = 0; i < n_in; i++) acc += row[i] * x[i];
            y[r] = acc;
        }
        free(row);
        return HIP_SUCCESS;
    }

    const float *w = *(const float **)params[0];
    const float *x = *(const float **)params[1];
    float *y = *(float **)params[2];
    int n_in = *(const int *)params[3];
    int n_out = *(const int *)params[4];

    fulcrum_stub_launch_count++;
    fulcrum_stub_last_grid = (int)gx;
    /* Сетка считается по волнам: одна волна (64 потока) — одна строка.
     * Раньше проверка была «gx*bx >= n_out» (строка на поток) и разошлась бы с
     * ядром, где на блок 4 строки. */
    {
        /* bx<64 — вырожденный запуск (так проверяют саму заглушку): считаем,
         * что блок тянет одну строку. Заглушка всё равно считает все строки. */
        unsigned long rows_per_block = bx >= 64 ? bx / 64 : 1;
        if ((unsigned long)gx * rows_per_block < (unsigned long)n_out) return 3;
    }

    for (int r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (int i = 0; i < n_in; i++) acc += w[r * n_in + i] * x[i];
        y[r] = acc;
    }
    return HIP_SUCCESS;
}
