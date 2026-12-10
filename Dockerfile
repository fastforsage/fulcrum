# syntax=docker/dockerfile:1
#
# ВАЖНО: ни одного `RUN --mount=type=cache` — он требует BuildKit, а на многих
# хостах стоит старый docker с legacy-билдером, и сборка падает на первом же
# шаге («the --mount option requires BuildKit»). И не жалко: внешних
# зависимостей у проекта нет (только std и path-крейты), `cargo build` не
# ходит в сеть, а полная пересборка — минуты. Кому нужны инкрементальные
# пересборки — buildx; `scripts/build-image.sh` включает его, если он есть.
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
# База для цели gfx906: ROCm под gfx906 (MI50/MI60). По умолчанию — готовая
# чужая сборка: быстрый путь, «поднять карту сейчас».
# Хотите свою, без чужих образов и без 15 ГБ лишних библиотек?
#   ./scripts/build-rocm-src.sh                  # HIP/ROCM из исходников
#   ./scripts/gfx906-up.sh --rocm-from-source    # соберёт gfx906 поверх неё
# Тогда здесь будет ROCM_BASE=fulcrum/rocm-hip-src:rocm-7.2.4 (~1.5–2 ГБ).
ARG ROCM_BASE=mixa3607/rocm-gfx906:10.1-complete

# ---------- сборка (Debian, glibc: годится и для runtime, и для ext) ----------

FROM rust:1-slim-bookworm AS builder

WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked \
 && cp target/release/fulcrum /usr/local/bin/fulcrum \
 && strip /usr/local/bin/fulcrum || true

# ---------- сборка для tiny (musl) ----------

FROM rust:1-alpine AS builder-tiny

WORKDIR /src
RUN apk add --no-cache musl-dev

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked \
 && cp target/release/fulcrum /usr/local/bin/fulcrum \
 && strip /usr/local/bin/fulcrum || true

# ---------- tiny: статический musl, только CPU (dlopen нет) ----------

FROM alpine:3.21 AS tiny
# Хеш коммита, из которого собран образ: печатается в логе старта и на странице,
# чтобы больше не гадать «пересобрался ли образ». `scripts/build-image.sh`
# передаёт его сам; при ручной сборке — `--build-arg GIT_SHA=$(git rev-parse --short HEAD)`.
ARG GIT_SHA=local
ENV FULCRUM_BUILD=${GIT_SHA}

LABEL org.opencontainers.image.title="fulcrum-tiny" \
      org.opencontainers.image.description="Fulcrum: монитор и CPU-инференс, без GPU (статический musl)" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

# curl нужен странице «Скачать модель» (бинарь статический, но HTTPS тянет curl).
RUN apk add --no-cache curl ca-certificates \
 && adduser -D -H -h /tmp -u 10001 fulcrum \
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
# Хеш коммита, из которого собран образ: печатается в логе старта и на странице,
# чтобы больше не гадать «пересобрался ли образ». `scripts/build-image.sh`
# передаёт его сам; при ручной сборке — `--build-arg GIT_SHA=$(git rev-parse --short HEAD)`.
ARG GIT_SHA=local
ENV FULCRUM_BUILD=${GIT_SHA}

LABEL org.opencontainers.image.title="fulcrum-ext" \
      org.opencontainers.image.description="Fulcrum поверх выбранного базового образа (ROCm и т.п.)" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

# Базу не трогаем: она может быть минимальной. Нужны только каталог под модели
# и $HOME на запись — ROCm кладёт кэш ядер именно туда.
RUN mkdir -p /models && chmod 1777 /models

# curl ставим best-effort: база может быть любой (debian, ubuntu, alpine, rhel…).
# Не поставилось — образ работает, но «Скачать модель» честно ответит 503.
RUN set -eu; \
    if command -v curl >/dev/null 2>&1; then \
        echo "curl уже в базе: $(curl --version | head -1)"; \
    elif [ "$(id -u)" != "0" ]; then \
        echo "база запускается не от root — curl не ставим; поставьте его в базу сами" >&2; \
    elif command -v apt-get >/dev/null 2>&1; then \
        apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
        && rm -rf /var/lib/apt/lists/*; \
    elif command -v apk >/dev/null 2>&1; then apk add --no-cache curl ca-certificates; \
    elif command -v dnf >/dev/null 2>&1; then dnf install -y curl ca-certificates && dnf clean all; \
    elif command -v microdnf >/dev/null 2>&1; then microdnf install -y curl ca-certificates; \
    elif command -v yum >/dev/null 2>&1; then yum install -y curl ca-certificates; \
    else echo "в базе нет пакетного менеджера — curl не поставлен" >&2; fi; \
    if command -v curl >/dev/null 2>&1; then echo "curl: $(curl --version | head -1)"; \
    else echo "ВНИМАНИЕ: curl нет — скачивание моделей со страницы будет недоступно" >&2; fi

COPY --from=builder /usr/local/bin/fulcrum /usr/local/bin/fulcrum

# Бинарь собран на glibc 2.36 (bookworm). На старой базе (ubuntu:20.04 и т.п.)
# он не запустится — лучше узнать это на сборке, чем при первом запросе.
RUN /usr/local/bin/fulcrum --help >/dev/null || { \
        echo "база не может запустить бинарь (старая glibc?) — нужен ubuntu 22.04+/debian 12+" >&2; \
        exit 1; \
    }

ENV FULCRUM_BIND=0.0.0.0:8090 \
    HOME=/tmp

USER 10001:10001
WORKDIR /models
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/usr/local/bin/fulcrum", "health"]

ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve"]

# ---------- gfx906: ROCm внутри образа + ядро gemv, собранное под карту ----------
#
# Нужен, когда ROCm на хосте «поганый»: драйвер работает, а библиотеки собраны
# без gfx906 (rocBLAS/Tensile без кернелов под MI50). Нам rocBLAS не нужен —
# движок зовёт только HIP runtime и грузит СВОЁ ядро, — но взять полный ROCm из
# готового образа проще, чем спорить с версиями.
#
#   docker build --target gfx906 -t fulcrum:gfx906 .
#   docker build --target gfx906 --build-arg ROCM_BASE=rocm/dev-ubuntu-22.04 ...
#   docker build --target gfx906 --build-arg ROCM_BASE=fulcrum/rocm-hip-src:rocm-7.2.4 .
#       ↑ свой ROCm из исходников, см. docker/rocm-hip-src.Dockerfile
#
# Внутри: бинарь + .hsaco, собранный hipcc'ом этой же ROCm под gfx906, поэтому
# пользователю не нужен ни hipcc, ни ./scripts/build-hip.sh на хосте.

FROM ${ROCM_BASE} AS gfx906
# Хеш коммита, из которого собран образ: печатается в логе старта и на странице,
# чтобы больше не гадать «пересобрался ли образ». `scripts/build-image.sh`
# передаёт его сам; при ручной сборке — `--build-arg GIT_SHA=$(git rev-parse --short HEAD)`.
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

# Ядро собираем тем компилятором, что есть в базе. Нет компилятора — не падаем:
# образ останется рабочим для CPU, а в лог уйдёт, что задать в FULCRUM_HSACO.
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

# curl — для страницы «Скачать модель»; в базах ROCm его обычно нет.
# curl обычно уже есть в ROCm-базах. Если есть — не трогаем apt: `apt-get update`
# в таких образах тянет сторонние репозитории (rocm/apt-gfx906) и на плохой сети
# висит минутами, а нам нужен один бинарь.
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

# GPU-only: ROCm внутри образа, CPU-путь здесь не нужен. Если HIP не поднялся,
# сервер падает с причиной, а не «работает на CPU».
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

# ---------- runtime: цель по умолчанию (glibc, GPU через ROCm с хоста) ----------

FROM debian:12-slim AS runtime
# Хеш коммита, из которого собран образ: печатается в логе старта и на странице,
# чтобы больше не гадать «пересобрался ли образ». `scripts/build-image.sh`
# передаёт его сам; при ручной сборке — `--build-arg GIT_SHA=$(git rev-parse --short HEAD)`.
ARG GIT_SHA=local
ENV FULCRUM_BUILD=${GIT_SHA}

LABEL org.opencontainers.image.title="fulcrum" \
      org.opencontainers.image.description="Инференс-движок Fulcrum: GGUF, токенизатор, llama-рантайм, веб-монитор и HTTP-API" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

# libstdc++/libelf/libnuma/libdrm — зависимости `libamdhip64.so`, которую
# монтируют с хоста для `--backend hip`. Без них `dlopen` падает на «cannot
# open shared object file», и это выглядит как поломка движка, а не образа.
# curl + ca-certificates — для страницы «Скачать модель»: TLS делает curl,
# своих HTTP-крейтов у сервера нет (см. crates/fulcrum-server/src/downloads.rs).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libstdc++6 libelf1 libnuma1 libdrm2 curl ca-certificates \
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
