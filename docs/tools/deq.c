/* Эталонный деквант из ggml для «золотых» фикстур (docs/tools/gen_quant_fixtures.py).
 *
 * Собирается из исходников llama.cpp — это единственный способ получить
 * эталон, не тащя весь проект в зависимости:
 *
 *   git clone --depth 1 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp
 *   cd llama.cpp && git sparse-checkout set ggml/src ggml/include
 *   cc -O2 -I ggml/include -I ggml/src -I ggml/src/ggml-cpu \
 *      ../fulcrum/docs/tools/deq.c ggml/src/ggml-quants.c -o /tmp/deq -lm
 *
 *   /tmp/deq q4_k.bin 12 144 256 q4_k.f32
 *   (bin, type_id GGUF, байт на блок, значений на блок, выход.f32)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-quants.h"
#include <stdarg.h>

/* заглушки для того, что тянет ggml-quants.c помимо декванта */
void ggml_abort(const char *file, int line, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "ggml_abort %s:%d: ", file, line); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); abort();
}
size_t ggml_row_size(enum ggml_type type, int64_t ne) { (void)type; return (size_t)ne; }
size_t ggml_type_size(enum ggml_type type) { (void)type; return 1; }
const char * ggml_type_name(enum ggml_type type) { (void)type; return "?"; }

/* deq <blocks.bin> <type_id> <bytes_per_block> <values_per_block> <out.f32> */
int main(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "usage: deq in.bin type_id block_bytes n_vals out.f32\n"); return 2; }
    const char *path = argv[1];
    int type = atoi(argv[2]);
    int block = atoi(argv[3]);
    int per   = atoi(argv[4]);
    const char *out = argv[5];

    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz % block) { fprintf(stderr, "size %ld not multiple of %d\n", sz, block); return 1; }
    int nb = sz / block;
    unsigned char *buf = malloc(sz);
    if (fread(buf, 1, sz, f) != (size_t)sz) { return 1; }
    fclose(f);

    float *y = malloc(sizeof(float) * per * nb);
    for (int i = 0; i < nb; i++) {
        const void *b = buf + (size_t)i * block;
        switch (type) {
            case 2:  dequantize_row_q4_0(b, y + i*per, per); break;
            case 3:  dequantize_row_q4_1(b, y + i*per, per); break;
            case 6:  dequantize_row_q5_0(b, y + i*per, per); break;
            case 7:  dequantize_row_q5_1(b, y + i*per, per); break;
            case 8:  dequantize_row_q8_0(b, y + i*per, per); break;
            case 10: dequantize_row_q2_K(b, y + i*per, per); break;
            case 11: dequantize_row_q3_K(b, y + i*per, per); break;
            case 12: dequantize_row_q4_K(b, y + i*per, per); break;
            case 13: dequantize_row_q5_K(b, y + i*per, per); break;
            case 14: dequantize_row_q6_K(b, y + i*per, per); break;
            case 15: dequantize_row_q8_K(b, y + i*per, per); break;
            case 20: dequantize_row_iq4_nl((const block_iq4_nl *)b, y + i*per, per); break;
            case 23: dequantize_row_iq4_xs((const block_iq4_xs *)b, y + i*per, per); break;
            default: fprintf(stderr, "type %d not wired\n", type); return 1;
        }
    }
    FILE *o = fopen(out, "wb");
    fwrite(y, sizeof(float), per * nb, o);
    fclose(o);
    printf("wrote %d blocks x %d values -> %s\n", nb, per, out);
    return 0;
}
