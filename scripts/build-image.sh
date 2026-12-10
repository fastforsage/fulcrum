#!/usr/bin/env bash
# Собрать образ Fulcrum (gfx906, ROCm внутри) и, если нужно, отдать его файлом.
#
#   ./scripts/build-image.sh                         # fulcrum:gfx906
#   ./scripts/build-image.sh --tag fulcrum:0.1.0-e5 --save
#   ./scripts/build-image.sh --check                 # собрать и прогнать smoke
#   ./scripts/build-image.sh --build-arg ROCM_BASE=rocm/dev-ubuntu-22.04
#   ./scripts/build-image.sh --push                  # залить в Docker Hub
#
# Зачем --save: на железе часто нет доступа к Docker Hub (или он не нужен).
# Тогда образ собирается там, где демон есть, и переносится файлом:
#   docker load -i fulcrum-gfx906.tar.gz
set -euo pipefail

cd "$(dirname "$0")/.."

TAG="fulcrum:gfx906"
SAVE=0
CHECK=0
OUT=""
BUILD_ARGS=()
PUSH=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --tag) TAG="${2:?--tag требует значение}"; shift 2 ;;
        --out) OUT="${2:?--out требует значение}"; shift 2 ;;
        --save) SAVE=1; shift ;;
        --check) CHECK=1; shift ;;
        --push) PUSH=1; shift ;;
        --build-arg) BUILD_ARGS+=(--build-arg "${2:?--build-arg требует K=V}"); shift 2 ;;
        -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "неизвестный аргумент: $1" >&2; exit 2 ;;
    esac
done

# Хеш коммита: попадает в образ (FULCRUM_BUILD) и печатается сервером при
# старте — «образ не пересобрался» перестаёт быть догадкой.
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo local)"
BUILD_ARGS+=(--build-arg "GIT_SHA=${GIT_SHA}")

command -v docker >/dev/null || {
    echo "docker не найден: образ собирается им же. Поставьте docker или соберите бинарь: cargo build --release" >&2
    exit 1
}

echo "сборка $TAG из Dockerfile (gfx906, ROCm внутри), коммит $GIT_SHA"
docker build "${BUILD_ARGS[@]}" -t "$TAG" .

if [ "$CHECK" = 1 ]; then
    echo "--- smoke: бинарь и dlopen-путь"
    docker run --rm "$TAG" --help | head -3
    docker run --rm "$TAG" devices 2>&1 | grep -q 'libamdhip64' \
        || { echo "в образе нет dlopen-пути" >&2; exit 1; }
    echo "smoke ok"
fi

if [ "$PUSH" = 1 ]; then
    echo "--- push $TAG"
    docker push "$TAG"
fi

if [ "$SAVE" = 1 ]; then
    OUT="${OUT:-fulcrum-$(echo "$TAG" | tr ':/' '--').tar.gz}"
    echo "--- save → $OUT"
    docker save "$TAG" | gzip -1 > "$OUT"
    sha256sum "$OUT" > "$OUT.sha256"
    ls -lh "$OUT" "$OUT.sha256"
fi
