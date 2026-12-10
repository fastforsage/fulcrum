# syntax=docker/dockerfile:1
#
# Fulcrum — образ для gfx906 (MI50/MI60/Radeon Pro VII). Одна цель, один образ:
#
#   docker build -t fulcrum:gfx906 .
#   docker compose up -d          # docker-compose.yml — тот же стек
#
# Почему именно так
# ----------------
# * ROCm лежит ВНУТРИ образа. На gfx906 свежие ROCm собраны без кернелов под
#   MI50, а `libamdhip64.so` проверяет версию драйвера и ядра `amdgpu` — «своя»
#   ROCm на хосте чаще всего не сходится. Поэтому база — готовая сборка под
#   gfx906, и всё, что нужно движку (HIP runtime + компилятор), уже в ней.
# * Ядро `gemv_f32.hip` собирается тем же hipcc здесь же, под `--offload-arch=
#   gfx906`: пользователю не нужен ни hipcc, ни `./scripts/build-hip.sh`.
# * Бинарь динамический (glibc): `--backend hip` грузит `libamdhip64.so` через
#   `dlopen`, а статическая musl-сборка этого не умеет в принципе.
# * Никаких `RUN --mount=type=cache`: на хостах бывает старый docker с
#   legacy-билдером, и такая инструкция падает на первом шаге. Внешних
#   зависимостей у проекта нет, полная пересборка — минуты.
# * Модель в образ не входит — она монтируется в `/models`.
#
# Своя база вместо готовой: `docker build --build-arg ROCM_BASE=<образ> .`
# (обязательно glibc-based: ubuntu/debian/rocm, не alpine).

ARG ROCM_BASE=mixa3607/rocm-gfx906:10.1-complete

# ---------- сборка бинаря ----------
FROM rust:1-slim-bookworm AS builder

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked \
 && cp target/release/fulcrum /usr/local/bin/fulcrum \
 && strip /usr/local/bin/fulcrum || true

# ---------- образ: ROCm + бинарь + ядро под gfx906 ----------
FROM ${ROCM_BASE}

# Хеш коммита, из которого собран образ: печатается в логе старта и на странице,
# поэтому «пересобрался ли образ» перестаёт быть догадкой (и `generate` называет
# его, если файл не прошёл контракт).
ARG GIT_SHA=local
ENV FULCRUM_BUILD=${GIT_SHA}

LABEL org.opencontainers.image.title="fulcrum-gfx906" \
      org.opencontainers.image.description="Fulcrum с ROCm под gfx906 (MI50/MI60) внутри образа" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

# Бинарь динамический, значит база обязана быть glibc-based. Проверяем здесь,
# чтобы ошибка была внятной на сборке, а не «not found» при запуске.
RUN if [ ! -e /lib64/ld-linux-x86-64.so.2 ] && [ ! -e /lib/x86_64-linux-gnu/libc.so.6 ]; then \
        echo "база $ROCM_BASE не glibc-based — нужен ubuntu/debian/rocm, не alpine" >&2; \
        exit 1; \
    fi

COPY crates/fulcrum-runtime/kernels/hip/gemv_f32.hip /tmp/gemv_f32.hip
COPY --from=builder /usr/local/bin/fulcrum /usr/local/bin/fulcrum

# ROCm-образы бывают на ubuntu:22.04 (glibc 2.35) и старее — проверяем, что
# бинарь в них вообще запускается, до того как собирать ядро.
RUN /usr/local/bin/fulcrum --help >/dev/null || { \
        echo "база $ROCM_BASE не запускает бинарь (старая glibc?)" >&2; \
        exit 1; \
    }

# Ядро — тем компилятором, что есть в базе. Нет компилятора — не падаем: образ
# останется рабочим, а в лог уйдёт, что задать в FULCRUM_HSACO.
RUN set -eu; \
    mkdir -p /usr/local/lib/fulcrum; \
    CC=""; \
    for c in hipcc amdclang++ clang++; do \
        if command -v "$c" >/dev/null 2>&1; then CC="$c"; break; fi; \
    done; \
    if [ -n "$CC" ]; then \
        "$CC" --genco -O3 --offload-arch=gfx906 \
            -o /usr/local/lib/fulcrum/gemv_f32.hsaco /tmp/gemv_f32.hip; \
        echo "hsaco собран: $(wc -c < /usr/local/lib/fulcrum/gemv_f32.hsaco) Б ($CC, gfx906)"; \
    else \
        echo "ВНИМАНИЕ: HIP-компилятора в базе нет — ядро не собрано." >&2; \
        echo "          соберите его на хосте (./scripts/build-hip.sh) и задайте FULCRUM_HSACO." >&2; \
    fi; \
    chmod 0644 /usr/local/lib/fulcrum/gemv_f32.hsaco 2>/dev/null || true

# curl — для страницы «Скачать модель». В базах ROCm он обычно уже есть; если
# есть — не трогаем apt (в таких образах `apt-get update` тянет сторонние
# репозитории и висит минутами).
RUN set -eu; \
    if command -v curl >/dev/null 2>&1; then \
        echo "curl уже в базе: $(curl --version | head -1)"; \
    elif [ "$(id -u)" != "0" ]; then \
        echo "база не root — curl не ставим; поставьте его в базу сами" >&2; \
    elif command -v apt-get >/dev/null 2>&1; then \
        apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
        && rm -rf /var/lib/apt/lists/*; \
    elif command -v apk >/dev/null 2>&1; then apk add --no-cache curl ca-certificates; \
    elif command -v dnf >/dev/null 2>&1; then dnf install -y curl ca-certificates && dnf clean all; \
    else echo "пакетного менеджера нет — curl не поставлен" >&2; fi; \
    command -v curl >/dev/null 2>&1 || echo "ВНИМАНИЕ: curl нет — скачивание моделей недоступно" >&2

# GPU-only: ROCm внутри, CPU-путь не нужен. Если HIP не поднялся, сервер падает
# с причиной, а не «работает на CPU».
ENV FULCRUM_BIND=0.0.0.0:8090 \
    FULCRUM_BACKEND=hip \
    FULCRUM_REQUIRE_GPU=1 \
    FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so \
    FULCRUM_HSACO=/usr/local/lib/fulcrum/gemv_f32.hsaco \
    HOME=/tmp \
    LD_LIBRARY_PATH=/opt/rocm/lib

USER 10001:10001
WORKDIR /models
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/fulcrum", "health"]

ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve"]
