# syntax=docker/dockerfile:1
#
# Fulcrum в докере: двухступенчатая сборка.
#   builder — rust:1-alpine (musl) → полностью статический бинарь, без libc в рантайме;
#   runtime — alpine:3.21 (~8 МБ) ради busybox: есть shell и wget для HEALTHCHECK.
#
# Совсем без базового слоя: поменять последнюю стадию на `FROM scratch`,
# оставив только COPY бинаря (образ станет ~0.7 МБ, но не будет shell/healthcheck).
#
#   docker build -t fastforsage/fulcrum:dev .
#   docker run --rm -p 8090:8090 -v /sys/class/drm:/sys/class/drm:ro fastforsage/fulcrum:dev

# ---------- сборка ----------
FROM rust:1-alpine AS builder

WORKDIR /src

# musl-dev нужен линкеру для статической сборки
RUN apk add --no-cache musl-dev

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked \
 && cp target/release/fulcrum /usr/local/bin/fulcrum \
 && strip /usr/local/bin/fulcrum || true

# ---------- рантайм ----------
FROM alpine:3.21

LABEL org.opencontainers.image.title="fulcrum" \
      org.opencontainers.image.description="Инференс-движок Fulcrum: GGUF, токенизатор, llama-рантайм, веб-монитор" \
      org.opencontainers.image.source="https://github.com/fastforsage/fulcrum" \
      org.opencontainers.image.licenses="MIT"

RUN adduser -D -H -u 10001 fulcrum

COPY --from=builder /usr/local/bin/fulcrum /usr/local/bin/fulcrum

USER fulcrum
WORKDIR /models

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD wget -q -O /dev/null http://127.0.0.1:8090/health || exit 1

ENTRYPOINT ["/usr/local/bin/fulcrum"]
CMD ["serve", "0.0.0.0:8090"]
