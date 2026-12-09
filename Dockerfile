# syntax=docker/dockerfile:1
#
# Fulcrum в докере. Три цели сборки:
#
#   docker build -t fulcrum:dev .                  # цель по умолчанию: runtime
#   docker build -t fulcrum:tiny --target tiny .   # 9 МБ, только монитор/CPU
#   docker build -t fulcrum:gpu --target ext \
#       --build-arg RUNTIME_BASE=rocm/dev-ubuntu-22.04 .   # ROCm внутри образа
#
# Почему стадий три, а не одна
# ----------------------------
# * `runtime` (по умолчанию) — Debian 12, **динамическая** glibc. Ровно этого
#   требует GPU: `--backend hip` грузит `libamdhip64.so` через `dlopen`, а
#   статический бинарь (musl/scratch) этого не умеет в принципе. ROCm при этом
#   **не** кладётся в образ, а монтируется с хоста: `libamdhip64.so` проверяет
#   версию драйвера `amdgpu`, и своя копия ROCm чаще всего с хостом не сходится.
#   В образе лежат только её зависимости (libstdc++, libelf, libnuma, libdrm).
# * `tiny` — alpine + статический musl: ~9 МБ, годится как монитор и для
#   CPU-инференса, но **без GPU** (у статического бинаря нет загрузчика).
# * `ext` — тот же движок поверх ЛЮБОГО базового образа, который вы дали
#   (`RUNTIME_BASE`). Нужен, когда ROCm на хосте ставить не хочется, а готовый
#   образ с ROCm уже есть:
#     docker build --target ext \
#       --build-arg RUNTIME_BASE=rocm/dev-ubuntu-22.04 -t fulcrum:gpu .
#   База должна быть glibc-based (ubuntu/debian/rocm) — у alpine другая libc.
#
# Модель в образ не входит: монтируйте её на чтение в `/models`
# (`-v $PWD/models:/models:ro`), иначе образ весил бы гигабайты.
#
#   docker run --rm -p 8090:8090 -v /sys/class/drm:/sys/class/drm:ro \
#     -v $PWD/models:/models:ro -e FULCRUM_MODEL=/models/model.gguf fulcrum:dev

ARG RUNTIME_BASE=rocm/dev-ubuntu-22.04

# ---------- сборка (Debian, glibc: годится и для runtime, и для ext) ----------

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

# ---------- сборка для tiny (musl) ----------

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

# ---------- tiny: статический musl, только CPU (dlopen нет) ----------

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

# Проверка живости без shell и без curl: сам бинарь умеет `health`.
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/fulcrum", "health"]

# Точки входа-скрипта нет намеренно: `serve` сам читает FULCRUM_* из
# окружения, поэтому образ работает и без shell.
ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve"]

# ---------- ext: свой базовый образ (например, с ROCm внутри) ----------

FROM ${RUNTIME_BASE} AS ext

LABEL org.opencontainers.image.title="fulcrum-ext" \
      org.opencontainers.image.description="Fulcrum поверх выбранного базового образа (ROCm и т.п.)" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

# Базу не трогаем: она может быть минимальной. Нужны только каталог под модели
# и $HOME на запись — ROCm кладёт кэш ядер именно туда.
RUN mkdir -p /models && chmod 1777 /models

COPY --from=builder /usr/local/bin/fulcrum /usr/local/bin/fulcrum

ENV FULCRUM_BIND=0.0.0.0:8090 \
    HOME=/tmp

USER 10001:10001
WORKDIR /models
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/fulcrum", "health"]

ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve"]

# ---------- runtime: цель по умолчанию (glibc, GPU через ROCm с хоста) ----------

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
#   FULCRUM_HIP_LIB   путь к libamdhip64.so, если ROCm не в стандартном месте
ENV FULCRUM_BIND=0.0.0.0:8090

USER fulcrum
WORKDIR /models

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/fulcrum", "health"]

ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve"]
