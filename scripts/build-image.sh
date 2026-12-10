#!/usr/bin/env bash
# Собрать образ Fulcrum через docker и (по желанию) отдать его файлом.
#
#   ./scripts/build-image.sh                 # fulcrum:dev из Dockerfile (цель runtime)
#   ./scripts/build-image.sh --tag fulcrum:0.1.0-e5 --save
#   ./scripts/build-image.sh --target tiny   # alpine-вариант, только CPU
#   ./scripts/build-image.sh --target gfx906 --tag fulcrum:gfx906   # MI50: ROCm внутри
#   ./scripts/build-image.sh --target gfx906 --build-arg ROCM_BASE=rocm/dev-ubuntu-22.04
#   ./scripts/build-image.sh --check         # собрать и прогнать smoke
#
# Зачем --save: на железе часто нет доступа к Docker Hub (или он не нужен).
# Тогда образ собирается там, где демон есть, и переносится файлом:
#   docker load -i fulcrum-dev.tar.gz
#
# Требует docker; для сборки без демона (песочница/CI без Docker-in-Docker)
# есть scripts/mkimage.py — он пакует тот же rootfs в формат docker save сам.
set -euo pipefail

cd "$(dirname "$0")/.."

TAG="fulcrum:dev"
TARGET="runtime"
SAVE=0
CHECK=0
OUT=""
BUILD_ARGS=()
PUSH=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --tag) TAG="${2:?--tag требует значение}"; shift 2 ;;
        --target) TARGET="${2:?--target требует значение}"; shift 2 ;;
        --out) OUT="${2:?--out требует значение}"; shift 2 ;;
        --save) SAVE=1; shift ;;
        --check) CHECK=1; shift ;;
        --build-arg) BUILD_ARGS+=(--build-arg "${2:?--build-arg требует K=V}"); shift 2 ;;
        --push) PUSH=1; shift ;;
        -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "неизвестный аргумент: $1" >&2; exit 2 ;;
    esac
done

# Хеш коммита: попадает в образ (FULCRUM_BUILD) и печатается сервером при
# старте — «образ не пересобрался» перестаёт быть догадкой.
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo local)"
BUILD_ARGS+=(--build-arg "GIT_SHA=${GIT_SHA}")

command -v docker >/dev/null || {
    echo "docker не найден." >&2
    echo "Без демона образ собирается скриптом: cargo build --release && ./scripts/mkimage.py" >&2
    exit 1
}

# BuildKit даёт кэш и параллельные стадии; нет его (старый docker без buildx) —
# спокойно собираем legacy-билдером: в Dockerfile ни одной BuildKit-фичи не
# осталось (был `RUN --mount=type=cache`, из-за которого сборка падала).
#
# Но legacy-билдер исполняет стадии **по порядку до целевой** и не пропускает
# ненужные: `--target gfx906` тянул за собой musl-бинарь (`tiny`) и runtime-слой,
# которые стоят в файле раньше. Поэтому перед сборкой вырезаем стадии, не нужные
# цели (`scripts/dockerfile-prune.py`). BuildKit это делает сам, ему не мешаем.
BUILDKIT_NOTE="legacy-билдер"
DF_ARGS=()
PRUNED=""
if docker buildx version >/dev/null 2>&1; then
    export DOCKER_BUILDKIT=1
    BUILDKIT_NOTE="BuildKit"
elif command -v python3 >/dev/null 2>&1; then
    PRUNED="$(mktemp -t fulcrum-Dockerfile-XXXXXX)"
    if python3 scripts/dockerfile-prune.py Dockerfile "$TARGET" > "$PRUNED" 2>/tmp/fulcrum-prune.note; then
        DF_ARGS=(-f "$PRUNED")
        skipped="$(sed -n 's/^# пропущены стадии, не нужные для «[^»]*»: //p' /tmp/fulcrum-prune.note)"
        BUILDKIT_NOTE="legacy-билдер, пропущены стадии: ${skipped:-нет}"
    else
        echo "предупреждение: не удалось вырезать ненужные стадии, собираю весь Dockerfile" >&2
        rm -f "$PRUNED"; PRUNED=""
    fi
else
    BUILDKIT_NOTE="legacy-билдер, все стадии (python3 нет)"
fi
trap '[ -n "$PRUNED" ] && rm -f "$PRUNED"' EXIT

case "$TARGET" in
    runtime) BASE_NOTE="Debian 12, glibc, dlopen → GPU (--backend hip) возможен" ;;
    tiny)    BASE_NOTE="alpine, статический musl → только CPU и монитор (dlopen нет)" ;;
    gfx906)  BASE_NOTE="ROCm под gfx906 внутри образа (~15 ГБ база), ядро gemv собирается на месте" ;;
    ext)     BASE_NOTE="свой glibc-базовый образ (RUNTIME_BASE=...)" ;;
    *) echo "неизвестная цель: $TARGET (runtime|tiny|gfx906|ext)" >&2; exit 2 ;;
esac

echo "→ сборка $TAG (цель $TARGET: $BASE_NOTE; $BUILDKIT_NOTE)"
STARTED="$(date +%s)"
docker build --target "$TARGET" --tag "$TAG" \
    --label "org.opencontainers.image.version=${TAG#*:}" \
    ${DF_ARGS[@]+"${DF_ARGS[@]}"} \
    ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"} \
    .
echo "→ собиралось $(( $(date +%s) - STARTED )) с"

SIZE="$(docker image inspect "$TAG" --format '{{.Size}}')"
echo "→ образ готов: $TAG, $(( SIZE / 1000000 )) МБ"

if [ "$PUSH" -eq 1 ]; then
    echo "→ docker push $TAG"
    docker push "$TAG"
fi

if [ "$SAVE" -eq 1 ] || [ -n "$OUT" ]; then
    OUT="${OUT:-fulcrum-${TAG#*:}-image.tar.gz}"
    echo "→ docker save → $OUT"
    docker save "$TAG" | gzip -9 > "$OUT"
    echo "→ размер: $(du -h "$OUT" | cut -f1)"
    ( cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" | tee "$OUT.sha256" )
fi

if [ "$CHECK" -eq 1 ]; then
    echo "→ smoke: контейнер, /health, /api/stats, страница, devices, отказ на отсутствующем файле"
    name="fulcrum-check-$$"
    docker run -d --name "$name" -p 18090:8090 "$TAG" >/dev/null
    trap 'docker logs "$name" >/dev/null 2>&1 || true; docker rm -f "$name" >/dev/null 2>&1 || true' EXIT

    for _ in $(seq 1 30); do
        if docker exec "$name" /usr/local/bin/fulcrum health >/dev/null 2>&1; then break; fi
        sleep 1
    done

    docker exec "$name" /usr/local/bin/fulcrum health
    curl -fsS http://127.0.0.1:18090/api/stats | grep -q '"cpu"'
    curl -fsS http://127.0.0.1:18090/ | grep -q '<!doctype html>'
    # `devices` должен уметь искать libamdhip64.so → dlopen в образе работает
    docker run --rm "$TAG" devices 2>&1 | grep -q 'libamdhip64' \
        || { echo "dlopen-путь не отвечает: образ собран статически?" >&2; exit 1; }
    if docker run --rm "$TAG" inspect /nonexistent.gguf >/dev/null 2>&1; then
        echo "inspect на отсутствующем файле должен падать" >&2
        exit 1
    fi
    echo "→ smoke ok"
fi

cat <<EOF

Запуск (слева в -v — каталог НА ХОСТЕ с .gguf; :rw нужен для скачивания со страницы):
  MI50/gfx906:  ./scripts/gfx906-up.sh            # compose + проверки, см. --help
  CPU/монитор:  docker run --rm -p 8090:8090 -v /home/admin/models:/models:rw \\
                  -e FULCRUM_MODEL=/models/model.gguf $TAG
  GPU (MI50):   docker run --rm -p 8090:8090 --device=/dev/kfd --device=/dev/dri \\
                  --group-add video -v /opt/rocm:/opt/rocm:ro \\
                  -v /home/admin/models:/models:rw \\
                  -e FULCRUM_REQUIRE_GPU=1 -e FULCRUM_MODEL=/models/model.gguf \\
                  -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so $TAG

Подробности — docs/DEPLOY.md
EOF
