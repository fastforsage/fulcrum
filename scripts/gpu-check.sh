#!/usr/bin/env bash
# Пересборка образа и проверка GPU одной командой — из любого каталога.
#
#   ./scripts/gpu-check.sh                          # собрать + doctor + три замера
#   ./scripts/gpu-check.sh --no-build               # не пересобирать, только проверки
#   ./scripts/gpu-check.sh /home/admin/models/x.gguf  # плюс профиль на этой модели
#
# Почему скрипт, а не список команд в чате: почти все ошибки на стенде — про
# пути. Здесь хост-путь к проекту определяется сам (от расположения скрипта),
# каталог моделей берётся из MODELS_DIR/.env, а внутрь контейнера всегда
# уходит `/models`. Путь с хоста (`/home/admin/models/…`, `/home/admin/projects/
# fulcrum/…`) в контейнере не существует — это была самая частая ошибка.
#
# Переменные:
#   MODELS_DIR     каталог с моделями на хосте (иначе — из .env, иначе /home/admin/models)
#   CONTAINER_NAME имя контейнера (по умолчанию fulcrum)
#   SUDO=1         если docker требует root (тогда весь набор идёт через sudo)
set -uo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ" || exit 1

BUILD=1
MODEL=""
SUDO="${SUDO:-0}"
for a in "$@"; do
    case "$a" in
        --no-build) BUILD=0 ;;
        -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "неизвестный флаг: $a" >&2; exit 2 ;;
        *) MODEL="$a" ;;
    esac
done

D="docker"
# `-E` обязателен: без него MODELS_DIR не долетит до compose через sudo
# (и compose возьмёт ./models вместо каталога с моделями).
[ "$SUDO" = 1 ] && D="sudo -E docker"

for c in docker; do
    command -v "$c" >/dev/null || { echo "нет docker — проверять нечего" >&2; exit 1; }
done
$D info >/dev/null 2>&1 || {
    echo "docker не отвечает. Если нужен root — запустите: SUDO=1 $0" >&2
    exit 1
}

# docker compose v2 или старый docker-compose
if $D compose version >/dev/null 2>&1; then
    DC="$D compose"
else
    command -v docker-compose >/dev/null || { echo "нет docker compose" >&2; exit 1; }
    DC="docker-compose"
fi

# MODELS_DIR: переменная окружения важнее .env, .env важнее умолчания.
MODELS="${MODELS_DIR:-}"
if [ -z "$MODELS" ] && [ -f "$PROJ/.env" ]; then
    MODELS="$(grep -E '^MODELS_DIR=' "$PROJ/.env" | tail -1 | cut -d= -f2- | tr -d '"'"'"' ')"
fi
MODELS="${MODELS:-/home/admin/models}"
CONTAINER="${CONTAINER_NAME:-}"
if [ -z "$CONTAINER" ] && [ -f "$PROJ/.env" ]; then
    CONTAINER="$(grep -E '^CONTAINER_NAME=' "$PROJ/.env" | tail -1 | cut -d= -f2- | tr -d '"'"'"' ')"
fi
CONTAINER="${CONTAINER:-fulcrum}"

FAIL=0
step() { printf '\n=== %s\n' "$*"; }
ok() { printf '  ok: %s\n' "$*"; }
bad() {
    printf '  FAIL: %s\n' "$*"
    FAIL=$((FAIL + 1))
}
# Выполнить и сказать ok/FAIL, сохранив лог шага.
try() {
    local what="$1"
    shift
    if "$@" > /tmp/fulcrum-check.log 2>&1; then
        ok "$what"
    else
        bad "$what (лог: /tmp/fulcrum-check.log)"
        tail -8 /tmp/fulcrum-check.log | sed 's/^/      /'
    fi
}

echo "Fulcrum — пересборка и проверка GPU"
echo "проект:  $PROJ"
echo "модели:  $MODELS  (в контейнере: /models)"
echo "контейнер: $CONTAINER"
echo "коммит:  $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

# ---------- 1. образ ----------
step "1. образ"
if [ "$BUILD" = 1 ]; then
    # build-image.sh сам подставляет GIT_SHA в FULCRUM_BUILD — по нему потом
    # видно, что образ собран из этого коммита, а не остался от прошлой сборки.
    try "сборка образа (GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo local))" \
        bash "$PROJ/scripts/build-image.sh"
else
    echo "  пропуск сборки (--no-build)"
fi
step "2. перезапуск контейнера"
try "compose up -d --force-recreate" \
    bash -c "cd '$PROJ' && MODELS_DIR='$MODELS' $DC up -d --force-recreate"

# healthcheck из Dockerfile: до 60 с, иначе шаги ниже упадут на «сервер не поднялся»
health=""
for _ in $(seq 1 30); do
    health="$($D inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' \
        "$CONTAINER" 2>/dev/null || echo missing)"
    [ "$health" = healthy ] && break
    sleep 2
done
case "$health" in
    healthy) ok "контейнер healthy" ;;
    starting|"") ok "контейнер поднимается (health: ${health:-?})" ;;
    missing) bad "контейнера $CONTAINER нет — смотрите compose up выше" ;;
    *) bad "контейнер в состоянии $health (docker logs $CONTAINER)" ;;
esac

# Отметку сборки читаем ПОСЛЕ пересоздания: раньше проверка стояла до
# `compose up` и показывала FULCRUM_BUILD прошлого контейнера («local» при
# только что собранном образе).
STAMP="$($D exec "$CONTAINER" printenv FULCRUM_BUILD 2>/dev/null || true)"
SHA="$(git rev-parse --short HEAD 2>/dev/null || echo '?')"
if [ -z "$STAMP" ]; then
    bad "в контейнере нет FULCRUM_BUILD — образ собран не через build-image.sh"
elif [ "$STAMP" = "$SHA" ]; then
    ok "образ из этого коммита: FULCRUM_BUILD=$STAMP"
elif [ "$BUILD" = 1 ]; then
    bad "образ от $STAMP, а репозиторий на $SHA — контейнер гоняет старый бинарь"
else
    # с --no-build образ и не должен обновиться: это не ошибка, а факт
    echo "  ⚠️  образ от $STAMP, репозиторий на $SHA (--no-build: пересборки не было)"
fi

# ---------- 3. железо ----------
step "3. doctor: карта, rocBLAS, hsaco"
if $D exec "$CONTAINER" fulcrum doctor > /tmp/fulcrum-doctor.log 2>&1; then
    sed 's/^/  /' /tmp/fulcrum-doctor.log
else
    bad "doctor (лог: /tmp/fulcrum-doctor.log)"
    sed 's/^/      /' /tmp/fulcrum-doctor.log | tail -10
fi
grep -qi 'rocBLAS' /tmp/fulcrum-doctor.log && ! grep -q 'rocBLAS не найден' /tmp/fulcrum-doctor.log \
    || bad "rocBLAS не найден: /opt/rocm/lib/librocblas.so отсутствует в образе"

# ---------- 4. замеры ----------
step "4. rocBLAS против нашего ядра (плотный f32)"
if $D exec "$CONTAINER" fulcrum bench --rocblas --size 4096 > /tmp/fulcrum-rocblas.log 2>&1; then
    sed 's/^/  /' /tmp/fulcrum-rocblas.log
else
    bad "bench --rocblas (лог: /tmp/fulcrum-rocblas.log)"
    tail -8 /tmp/fulcrum-rocblas.log | sed 's/^/      /'
fi

step "5. квант: int8 против float (то, чем модель считает)"
try "bench --quant all" \
    $D exec "$CONTAINER" fulcrum bench --quant all --size 4096
# Печатаем лог целиком: фильтр по 'Q4_K' отбрасывал строки Q5_K/Q6_K/IQ4_XS,
# и «все форматы» выглядели как один.
sed 's/^/  /' /tmp/fulcrum-check.log 2>/dev/null
# Код возврата bench не отражает «числа сошлись», а расхождение — это именно
# то, ради чего замер и делается: на живой карте Q6_K и IQ4_XS разошлись на
# 7.0 и 4.5, а шаг при этом зеленел.
if grep -q 'расходятся' /tmp/fulcrum-check.log 2>/dev/null; then
    bad "bench --quant: числа расходятся с CPU (см. строки выше)"
fi

step "6. PCIe"
try "bench --pcie --size 128" \
    $D exec "$CONTAINER" fulcrum bench --pcie --size 128

# ---------- 7. модель ----------
step "7. профиль на модели"
if [ -z "$MODEL" ]; then
    echo "  пропуск: путь к .gguf не передан (./scripts/gpu-check.sh /home/admin/models/x.gguf)"
else
    # Хост-путь → путь в контейнере. Всё, что лежит под MODELS_DIR, становится
    # /models/<остаток>; прочее монтировать некуда, поэтому сразу объясняем.
    case "$MODEL" in
        /models/*) CMODEL="$MODEL" ;;
        "$MODELS"/*) CMODEL="/models/${MODEL#"$MODELS"/}" ;;
        *) CMODEL="/models/$(basename "$MODEL")" ;;
    esac
    if ! $D exec "$CONTAINER" test -f "$CMODEL"; then
        bad "в контейнере нет $CMODEL"
        echo "      файлы в /models:"
        $D exec "$CONTAINER" sh -c 'ls -1 /models 2>/dev/null | head -10' | sed 's/^/        /' || true
        echo "      если модели лежат не в $MODELS — задайте MODELS_DIR=… (или строку в .env)"
    else
        echo "  модель: $MODEL → $CMODEL"
        if $D exec "$CONTAINER" fulcrum generate "$CMODEL" "Расскажи про Венеру" \
            -n 128 --backend hip > /tmp/fulcrum-gen.log 2>&1; then
            ok "generate 128 токенов"
            # В профиле важны две вещи: скорость и честная строка про rocBLAS.
            grep -E 'ток/с|кэш|загрузка|ядро|rocBLAS' /tmp/fulcrum-gen.log | sed 's/^/  /'
            if grep -q 'rocBLAS загружен, но GEMV через него 0' /tmp/fulcrum-gen.log; then
                ok "rocBLAS загружен и простаивает по делу (все веса квантованы)"
            elif grep -qE 'rocBLAS [0-9]+ GEMV' /tmp/fulcrum-gen.log; then
                ok "rocBLAS сработал: в модели есть плотные f32-матрицы"
            else
                bad "в профиле нет ни строки про rocBLAS — смотрите doctor (шаг 3)"
            fi
        else
            bad "generate (лог: /tmp/fulcrum-gen.log)"
            tail -10 /tmp/fulcrum-gen.log | sed 's/^/      /'
        fi
    fi
fi

printf '\n'
if [ "$FAIL" = 0 ]; then
    echo "итог: всё сошлось"
else
    echo "итог: $FAIL шаг(ов) с ошибкой — логи в /tmp/fulcrum-check.log, /tmp/fulcrum-doctor.log,"
    echo "      /tmp/fulcrum-rocblas.log, /tmp/fulcrum-gen.log"
    exit 1
fi
