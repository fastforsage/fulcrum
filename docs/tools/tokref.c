// Эталонный токенизатор: печатает id для каждой строки stdin (llama.cpp).
// Строки во входе — с экранированием: \n, \t, \\.
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: tokref model.gguf [add_special]\n"); return 2; }
    int add_special = argc > 2 ? atoi(argv[2]) : 0;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 1; }
    const struct llama_vocab * v = llama_model_get_vocab(m);
    char * line = NULL; size_t cap = 0; ssize_t n;
    while ((n = getline(&line, &cap, stdin)) >= 0) {
        if (n && line[n-1] == '\n') line[--n] = 0;
        char buf[8192]; size_t k = 0;
        for (ssize_t i = 0; i < n && k + 2 < sizeof buf; i++) {
            if (line[i] == '\\' && i + 1 < n) {
                char c = line[++i];
                if (c == 'n') buf[k++] = '\n';
                else if (c == 't') buf[k++] = '\t';
                else if (c == '\\') buf[k++] = '\\';
                else { buf[k++] = '\\'; buf[k++] = c; }
            } else buf[k++] = line[i];
        }
        buf[k] = 0;
        int32_t toks[4096];
        int32_t cnt = llama_tokenize(v, buf, (int32_t)k, toks, 4096, add_special, true);
        if (cnt < 0) { printf("ERR\n"); continue; }
        for (int32_t i = 0; i < cnt; i++) printf("%d%s", toks[i], i + 1 < cnt ? " " : "");
        printf("\n");
    }
    free(line);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
