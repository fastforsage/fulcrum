# syntax=docker/dockerfile:1
#
# Fulcrum в докере. Две цели сборки — с разными свойствами:
#
#   docker build -t fulcrum:dev .              # цель по умолчанию: runtime
#   docker build -t fulcrum:tiny --target tiny .   # 9 МБ, только монитор/CPU
#
# `runtime` — Debian 12 (glibc, **динамическая** линковка). Это важно:
#   * `fulcrum serve --backend hip` грузит `libamdhip64.so` через `dlopen`,
#     а статический бинарь (musl/scratch) этого не умеет в принципе;
#   * поэтому GPU требует именно динамического образа, а не «самого маленького».
#   Для ROCm в образ ставим библиотеки, от которых зависит `libamdhip64.so`
#   (libstdc++, libelf, libnuma, libdrm); саму ROCm монтируют с хоста, чтобы
#   версия совпадала с драйвером:
#     docker run --device=/dev/kfd --device=/dev/dri --group-add video \
#       -v /opt/rocm:/opt/rocm:ro -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so ...
#
# `tiny` — alpine + статический musl-бинарь: ~9 МБ, годится как монитор и для
#   CPU-инференса, но **без GPU** (у статического бинаря нет загрузчика
#   библиотек). Если нужно «просто метрики» на роутере — берите его.
#
# Модель в образ не входит: монтируйте её на чтение в `/models`
# (`-v $PWD/models:/models:ro`), иначе образ весил бы гигабайты.
#
#   docker run --rm -p 8090:8090 -v /sys/class/drm:/sys/class/drm:ro \
#     -v $PWD/models:/models:ro -e FULCRUM_MODEL=/models/model.gguf fulcrum:dev

# ---------- цель по умолчанию: динамическая glibc, GPU возможен ----------

FROM rust:1-slim-bookworm AS builder

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked \
 && cp target/release/fulcrum /usr/local/bin/fulcrum \
 && strip /usr/local/bin/fulcrum || true

FROM debian:12-slim AS runtime

LABEL org.opencontainers.image.title="fulcrum" \
      org.opencontainers.image.description="Инференс-движок Fulcrum: GGUF, токенизатор, llama-рантайм, веб-монитор и HTTP-API" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

# libstdc++/libelf/libnuma/libdrm — зависимости `libamdhip64.so`, которую
# монтируют с хоста для `--backend hip`. Без них `dlopen` падает на «cannot
# open shared object file», и это выглядит как поломка движка, а не образа.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libstdc++6 libelf1 libnuma1 libdrm2 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd -g 10001 fulcrum \
 && useradd -u 10001 -g fulcrum -M -d /tmp -s /usr/sbin/nologin fulcrum \
 && mkdir -p /models \
 && chown fulcrum:fulcrum /models

COPY --from=builder /usr/local/bin/fulcrum /usr/local/bin/fulcrum

# Переменные окружения движка (все — необязательные):
#   FULCRUM_MODEL     путь к .gguf внутри контейнера → включает HTTP-API
#   FULCRUM_BACKEND   cpu | hip | auto
#   FULCRUM_THREADS   число потоков (пусто = все ядра)
#   FULCRUM_CTX       ограничение контекста
#   FULCRUM_HSACO     путь к собранному ядру gemv (для GPU)
#   FULCRUM_VRAM_MB   бюджет VRAM для кэша весов
ENV FULCRUM_BIND=0.0.0.0:8090

USER fulcrum
WORKDIR /models

EXPOSE 8090

# Проверка живости без shell и без curl: сам бинарь умеет `health`
# (в alpine-цели ниже — по той же причине).
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/fulcrum", "health"]

# Точки входа-скрипта нет намеренно: `serve` сам читает FULCRUM_* из
# окружения, поэтому образ работает и без shell (и годится для scratch).
ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve"]

# ---------- tiny: статический musl, только CPU (dlelf/dlopen нет) ----------

FROM rust:1-alpine AS builder-tiny

WORKDIR /src
RUN apk add --no-cache musl-dev

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked \
 && cp target/release/fulcrum /usr/local/bin/fulcrum \
 && strip /usr/local/bin/fulcrum || true

FROM alpine:3.21 AS tiny

LABEL org.opencontainers.image.title="fulcrum-tiny" \
      org.opencontainers.image.description="Fulcrum: монитор и CPU-инференс, без GPU (статический musl)" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

RUN adduser -D -H -h /tmp -u 10001 fulcrum \
 && mkdir -p /models \
 && chown fulcrum:fulcrum /models

COPY --from=builder-tiny /usr/local/bin/fulcrum /usr/local/bin/fulcrum

ENV FULCRUM_BIND=0.0.0.0:8090

USER fulcrum
WORKDIR /models
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/fulcrum", "health"]

# Точки входа-скрипта нет намеренно: `serve` сам читает FULCRUM_* из
# окружения, поэтому образ работает и без shell (и годится для scratch).
ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve"]
