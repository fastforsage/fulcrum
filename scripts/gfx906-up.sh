#!/usr/bin/env bash
# Поднять Fulcrum на MI50/MI60 (gfx906) — одной командой, с проверками.
#
#   ./scripts/gfx906-up.sh                       # собрать образ и поднять монитор
#   ./scripts/gfx906-up.sh --model qwen3.gguf    # сразу с моделью (файл в ./models)
#   ./scripts/gfx906-up.sh --model /home/me/models/qwen3.gguf
#   ./scripts/gfx906-up.sh --rebuild              # пересобрать образ (после git pull)
#   ./scripts/gfx906-up.sh --no-build            # образ уже собран
#   ./scripts/gfx906-up.sh --vram-mb 12288       # бюджет VRAM (иначе 8192)
#   ./scripts/gfx906-up.sh --port 9000           # порт на хосте (иначе 8090)
#   ./scripts/gfx906-up.sh --rocm-from-source    # свой ROCm/HIP из исходников
#                                                # (вместо чужого образа; долго,
#                                                #  см. docs/ROCM-STACK.md §10)
#
# Что делает по порядку:
#   1. проверяет docker, /dev/kfd, /dev/dri и ядро amdgpu;
#   2. узнаёт gid групп video/render хоста → .env.gfx906 (образ не root);
#   3. если нужно — собирает образ `fulcrum:gfx906` (ROCm внутри, ~10–20 мин);
#   4. прогоняет `devices`: HIP должен увидеть карту;
#   5. `docker compose up -d` и печатает адрес монитора.
#
# Модель указывается именем файла или путём — каталог подставится в MODELS_DIR.
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL=""
BUILD=1
REBUILD=0
ROCM_FROM_SOURCE=0
ROCM_VERSION="${ROCM_VERSION:-rocm-7.2.4}"
ROCM_IMAGE="${ROCM_IMAGE:-fulcrum/rocm-hip-src}"
# База по умолчанию — готовая сборка ROCm под gfx906 (чужая, но быстрая).
ROCM_BASE_DEFAULT="mixa3607/rocm-gfx906:10.1-complete"
PORT="${PORT:-8090}"
VRAM_MB="${VRAM_MB:-8192}"
CTX="${CTX:-4096}"
THREADS="${THREADS:-8}"
COMPOSE="docker-compose.gfx906.yml"
ENVFILE=".env.gfx906"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --model)   MODEL="${2:?--model требует файл}"; shift 2 ;;
        --port)    PORT="${2:?--port требует число}"; shift 2 ;;
        --vram-mb) VRAM_MB="${2:?--vram-mb требует число}"; shift 2 ;;
        --ctx)     CTX="${2:?--ctx требует число}"; shift 2 ;;
        --threads) THREADS="${2:?--threads требует число}"; shift 2 ;;
        --rebuild)  REBUILD=1; shift ;;
        --no-build) BUILD=0; shift ;;
        --rocm-from-source) ROCM_FROM_SOURCE=1; shift ;;
        --rocm-version) ROCM_VERSION="${2:?--rocm-version требует тег}"; shift 2 ;;
        -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "неизвестный аргумент: $1 (см. --help)" >&2; exit 2 ;;
    esac
done

die() { echo "ошибка: $*" >&2; exit 1; }

# База для образа gfx906: либо чужой готовый ROCm (быстро), либо свой,
# собранный из исходников (--rocm-from-source; первый раз это часы).
rocm_base() {
    if [ "$ROCM_FROM_SOURCE" -eq 0 ]; then
        printf '%s' "${ROCM_BASE:-$ROCM_BASE_DEFAULT}"
        return 0
    fi
    local tag="${ROCM_IMAGE}:${ROCM_VERSION}"
    if ! docker image inspect "$tag" >/dev/null 2>&1; then
        echo "→ своего $tag нет — собираю ROCm/HIP из исходников" >&2
        echo "  (долго: LLVM ~1–3 ч; прервать можно, кэш сборки сохранится)" >&2
        ./scripts/build-rocm-src.sh --rocm-version "$ROCM_VERSION" --image "$ROCM_IMAGE" >&2 \
            || die "свой ROCm не собрался (см. вывод выше)"
    fi
    printf '%s' "$tag"
}

# ---------- 1. preflight ----------
command -v docker >/dev/null || die "docker не найден (нужен Docker 20.10+ с compose v2)"
docker info >/dev/null 2>&1 || die "docker-демон не отвечает (systemctl start docker; права на /var/run/docker.sock)"
docker compose version >/dev/null 2>&1 || die "нет `docker compose` (плагин compose v2)"

# проверки железа можно отключить (CI без GPU, отладка самого скрипта)
if [ "${FULCRUM_SKIP_PREFLIGHT:-0}" != "1" ]; then
[ -e /dev/kfd ] || die "нет /dev/kfd: загружен ли amdgpu и включён ли IOMMU?
  проверка: lsmod | grep amdgpu; dmesg | grep -i kfd"
[ -e /dev/dri ] || die "нет /dev/dri: драйвер amdgpu не поднялся"
ls /dev/dri/render* >/dev/null 2>&1 || die "нет /dev/dri/renderD*: нет прав/драйвера для вычислительной карты"

if ! lsmod 2>/dev/null | grep -q '^amdgpu'; then
    echo "предупреждение: модуль amdgpu не в списке lsmod — продолжаем, но HIP может не найти карту" >&2
fi
fi

# ---------- 2. gid групп хоста ----------
VIDEO_GID="$(getent group video | cut -d: -f3 || true)"
RENDER_GID="$(getent group render | cut -d: -f3 || true)"
[ -n "$VIDEO_GID" ] || VIDEO_GID=44
[ -n "$RENDER_GID" ] || RENDER_GID=109
echo "→ группы хоста: video=$VIDEO_GID render=$RENDER_GID"

# ---------- 3. каталог моделей и имя файла ----------
# Каталог моделей: если не задан явно — берём тот, где реально лежат *.gguf:
# ./models, затем ~/models (частая раскладка, когда репозиторий отдельно от
# моделей). Пустой каталог даёт пустую вкладку «анализ» — лучше найти самому.
if [ -z "${MODELS_DIR:-}" ]; then
    for cand in ./models "$HOME/models"; do
        if [ -d "$cand" ] && ls "$cand"/*.gguf >/dev/null 2>&1; then
            MODELS_DIR="$cand"
            break
        fi
    done
    MODELS_DIR="${MODELS_DIR:-./models}"
fi
MODEL_FILE=""
if [ -n "$MODEL" ]; then
    if [ -f "$MODEL" ]; then
        case "$MODEL" in
            "$MODELS_DIR"/*) MODELS_DIR="$(cd "$(dirname "$MODEL")" && pwd)" ;;
            *) MODELS_DIR="$(cd "$(dirname "$MODEL")" && pwd)" ;;
        esac
        MODEL_FILE="$(basename "$MODEL")"
    else
        MODEL_FILE="$(basename "$MODEL")"
        [ -f "$MODELS_DIR/$MODEL_FILE" ] || die "нет файла $MODEL_FILE в $MODELS_DIR"
    fi
fi
mkdir -p "$MODELS_DIR"
if ! ls "$MODELS_DIR"/*.gguf >/dev/null 2>&1; then
    cat >&2 <<TXT
предупреждение: в $MODELS_DIR нет ни одного *.gguf — вкладка «анализ» будет пустой.
  положите модели туда или задайте каталог явно:
    MODELS_DIR=$HOME/models ./scripts/gfx906-up.sh
TXT
fi

cat > "$ENVFILE" <<EOF
# создано scripts/gfx906-up.sh — правьте свободно
VIDEO_GID=$VIDEO_GID
RENDER_GID=$RENDER_GID
MODELS_DIR=$MODELS_DIR
MODEL_FILE=$MODEL_FILE
PORT=$PORT
VRAM_MB=$VRAM_MB
CTX=$CTX
THREADS=$THREADS
EOF
echo "→ $ENVFILE: модели из $MODELS_DIR${MODEL_FILE:+, модель $MODEL_FILE}"

# ---------- 4. образ ----------
if [ "$BUILD" -eq 1 ]; then
    if [ "$REBUILD" -eq 1 ]; then
        echo "→ пересборка fulcrum:gfx906 (--rebuild)"
        ROCM_BASE="$(rocm_base)"
        ./scripts/build-image.sh --target gfx906 --tag fulcrum:gfx906 --build-arg "ROCM_BASE=$ROCM_BASE"
    elif docker image inspect fulcrum:gfx906 >/dev/null 2>&1; then
        echo "→ образ fulcrum:gfx906 уже есть (пересобрать: --build принудительно)"
    else
        ROCM_BASE="$(rocm_base)"
        echo "→ база $ROCM_BASE"
        if ! docker image inspect "$ROCM_BASE" >/dev/null 2>&1 && ! docker pull "$ROCM_BASE" >/dev/null 2>&1; then
            cat >&2 <<TXT
предупреждение: не удалось скачать $ROCM_BASE.
  · нет сети до Docker Hub — скачайте базу отдельно (docker pull) и повторите;
  · тег переехал — варианты (TheRock, rocm/dev-ubuntu) разобраны в docs/ROCM-STACK.md;
  · своя база: ROCM_BASE=... ./scripts/gfx906-up.sh
  · свой ROCm из исходников (без чужого образа): --rocm-from-source
TXT
        fi
        echo "→ сборка fulcrum:gfx906 (10–20 мин; кэш первый раз не поможет)"
        if ! docker buildx version >/dev/null 2>&1; then
            echo "  (buildx нет — собираем legacy-билдером; это нормально, просто медленнее)"
        fi
        ./scripts/build-image.sh --target gfx906 --tag fulcrum:gfx906 --build-arg "ROCM_BASE=$ROCM_BASE"
    fi
fi
docker image inspect fulcrum:gfx906 >/dev/null 2>&1 || die "нет образа fulcrum:gfx906 (соберите: ./scripts/build-image.sh --target gfx906 --tag fulcrum:gfx906)"

# ---------- 5. видит ли HIP карту ----------
echo "→ проверка HIP внутри образа"
set +e
DEV_OUT="$(docker run --rm --device=/dev/kfd --device=/dev/dri \
    --group-add "$VIDEO_GID" --group-add "$RENDER_GID" \
    fulcrum:gfx906 devices 2>&1)"
DEV_RC=$?
set -e
echo "$DEV_OUT" | tail -15
if [ "$DEV_RC" -ne 0 ] || ! echo "$DEV_OUT" | grep -qi 'libamdhip64\|gfx906\|MI50\|MI60'; then
    cat >&2 <<'TXT'
предупреждение: карта не подтвердилась. Частое:
  · permission denied на /dev/kfd → добавьте в сервис `user: "0:0"` или свои gid;
  · «HSA_STATUS_ERROR» → в docs/DEPLOY.md §4.3 (ROCm без gfx906 в хостовой сборке
    нам не подходит — нужен именно образ с ROCm внутри, он у нас и есть);
  · карта занята другой программой (rocm-smi покажет процессы).
Контейнер всё равно поднимется: монитор и вкладка «анализ» работают без GPU.
TXT
fi

# ---------- 6. запуск ----------
# Контейнер с тем же именем мог остаться от ручного `docker run` — compose на
# этом падает («name "/fulcrum" is already in use»), а не пересоздаёт его.
CONTAINER_NAME_SH="${CONTAINER_NAME:-fulcrum}"
if docker container inspect "$CONTAINER_NAME_SH" >/dev/null 2>&1; then
    echo "→ под именем $CONTAINER_NAME_SH уже есть контейнер — пересоздаю"
    docker rm -f "$CONTAINER_NAME_SH" >/dev/null
fi

echo "→ docker compose up -d"
docker compose --env-file "$ENVFILE" -f "$COMPOSE" up -d

# контейнер должен ответить на health; если нет — показываем логи, а не молчим
for i in $(seq 1 20); do
    if docker compose --env-file "$ENVFILE" -f "$COMPOSE" exec -T fulcrum fulcrum health >/dev/null 2>&1; then
        echo "→ контейнер отвечает на health (попытка $i)"
        break
    fi
    if [ "$i" -eq 20 ]; then
        echo "предупреждение: health не ответил за 20 с — последние строки лога:" >&2
        docker compose --env-file "$ENVFILE" -f "$COMPOSE" logs --tail 30 >&2 || true
    fi
    sleep 1
done

# адрес хоста в локальной сети (link-local 169.254.* не показываем)
HOST_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{print $7; exit}')"
case "${HOST_IP:-}" in
    ""|169.254.*) HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')" ;;
esac
case "${HOST_IP:-}" in ""|169.254.*) HOST_IP=127.0.0.1 ;; esac

if [ -n "$MODEL_FILE" ]; then
    INSPECT="docker compose --env-file $ENVFILE -f $COMPOSE exec fulcrum fulcrum inspect /models/$MODEL_FILE --ctx $CTX"
else
    INSPECT="docker compose --env-file $ENVFILE -f $COMPOSE exec fulcrum ls -lh /models"
fi

echo
echo "готово:"
echo "  монитор + вкладка «анализ»:  http://$HOST_IP:$PORT/"
if [ -n "$MODEL_FILE" ]; then
    echo "  генерация:                   http://$HOST_IP:$PORT/v1/models  (модель $MODEL_FILE)"
else
    echo "  модель не задана: контейнер только монитор + «анализ» (запуск с моделью — --model ФАЙЛ)"
fi
echo "  посмотреть файл модели:  $INSPECT"
echo "  логи:                    docker compose --env-file $ENVFILE -f $COMPOSE logs -f --tail 50"
