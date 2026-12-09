#!/usr/bin/env bash
# Демо Fulcrum одной командой: модель → монитор → подсказки, что набрать дальше.
#
#   ./scripts/demo.sh                  # в Docker, если он есть; иначе локально
#   ./scripts/demo.sh --local          # без Docker (тот же бинарь и порт)
#   ./scripts/demo.sh --docker         # только Docker (ошибка, если его нет)
#   ./scripts/demo.sh --port 9000      # другой порт
#   ./scripts/demo.sh --model m.gguf   # своя модель вместо демо-модели
#   ./scripts/demo.sh --stop           # остановить и убрать
#
# Демо-модель (311 КБ) собирается из крейта fulcrum-testkit: веса синтетические,
# поэтому текст бессмысленный, а весь конвейер — настоящий. Свой GGUF кладите
# в ./models — скрипт сам возьмёт первый найденный.

set -euo pipefail

PORT="${FULCRUM_PORT:-8090}"
MODE="auto"
MODEL=""
STOP=0
IMAGE="${FULCRUM_IMAGE:-fastforsage/fulcrum:latest}"
NAME="fulcrum-demo"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="$ROOT/.demo"
cd "$ROOT"

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
ok()   { printf '  \033[32mok\033[0m  %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m   %s\n' "$*"; }
die()  { printf '\033[31mошибка:\033[0m %s\n' "$*" >&2; exit 1; }

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --local)  MODE="local" ;;
        --docker) MODE="docker" ;;
        --port)   PORT="${2:?--port требует значение}"; shift ;;
        --model)  MODEL="${2:?--model требует значение}"; shift ;;
        --stop)   STOP=1 ;;
        -h|--help) usage; exit 0 ;;
        *) die "неизвестный флаг: $1 (см. --help)" ;;
    esac
    shift
done

have() { command -v "$1" >/dev/null 2>&1; }
docker_ok() { have docker && docker info >/dev/null 2>&1; }

# ---------------------------------------------------------------- остановка
if [ "$STOP" -eq 1 ]; then
    say "Останавливаю"
    if have docker && docker inspect "$NAME" >/dev/null 2>&1; then
        docker rm -f "$NAME" >/dev/null && ok "контейнер $NAME удалён"
    fi
    if [ -f "$STATE/serve.pid" ]; then
        pid="$(cat "$STATE/serve.pid")"
        kill "$pid" 2>/dev/null && ok "локальный процесс $pid остановлен" || true
        rm -f "$STATE/serve.pid"
    fi
    rm -rf "$STATE"
    exit 0
fi

# ---------------------------------------------------------------- режим
if [ "$MODE" = "auto" ]; then
    if docker_ok; then MODE="docker"; else MODE="local"; fi
fi
say "Режим: $MODE (порт $PORT)"

if [ "$MODE" = "docker" ] && ! docker_ok; then
    die "Docker недоступен (нет демона). Запустите с --local — будет то же самое без контейнера."
fi

# ---------------------------------------------------------------- модель
if [ -z "$MODEL" ]; then
    MODEL="$(find models -maxdepth 1 -name '*.gguf' -print -quit 2>/dev/null || true)"
fi
if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
    MODEL="models/demo-tiny.gguf"
    if [ ! -f "$MODEL" ]; then
        if have cargo; then
            say "Собираю демо-модель (311 КБ, без скачивания весов)"
            cargo run -q --release --example demo_model -- "$MODEL" >/dev/null
            ok "$MODEL"
        else
            warn "нет cargo и нет ./models/*.gguf — поднимется только монитор"
            MODEL=""
        fi
    fi
fi
if [ -n "$MODEL" ]; then
    ok "модель: $MODEL ($(du -h "$MODEL" | cut -f1))"
    case "$MODEL" in
        models/*) ;;
        *) [ "$MODE" = "docker" ] && warn "в контейнер попадают только ./models/*.gguf — эта модель будет видна лишь локально" ;;
    esac
fi

# ---------------------------------------------------------------- запуск
case "$MODE" in
docker)
    if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
        docker rm -f "$NAME" >/dev/null
    fi
    if docker compose version >/dev/null 2>&1; then
        say "docker compose up --build"
        FULCRUM_PORT="$PORT" FULCRUM_NAME="$NAME" docker compose up -d --build
    else
        say "docker build + docker run (compose не установлен)"
        docker build -t "$IMAGE" .
        args=(-d --name "$NAME" -p "$PORT:8090"
              -v /sys/class/drm:/sys/class/drm:ro
              -v "$ROOT/models:/models:ro" --read-only --tmpfs /tmp)
        if [ -f "$ROOT/docker-compose.yml" ] && [ -n "$MODEL" ]; then
            args+=(-v "$ROOT/$MODEL:/models/model.gguf:ro")
        fi
        docker run "${args[@]}" "$IMAGE" serve 0.0.0.0:8090 >/dev/null
        ok "контейнер $NAME"
    fi
    ;;
local)
    say "Сборка release-бинаря"
    cargo build --release --locked -q
    ok "target/release/fulcrum"
    mkdir -p "$STATE"
    say "Запуск монитора"
    nohup ./target/release/fulcrum serve "0.0.0.0:$PORT" >"$STATE/serve.log" 2>&1 &
    echo $! >"$STATE/serve.pid"
    ok "pid $(cat "$STATE/serve.pid"), лог: .demo/serve.log"
    ;;
esac

# ---------------------------------------------------------------- health
say "Жду /health"
health=""
for _ in $(seq 1 40); do
    if health="$(curl -fsS "http://127.0.0.1:$PORT/health" 2>/dev/null)"; then break; fi
    health=""
    sleep 1
done
if [ -z "$health" ]; then
    warn "сервер не ответил за 40 с"
    if [ "$MODE" = "docker" ]; then docker logs --tail 30 "$NAME" 2>&1 || true; else tail -20 "$STATE/serve.log" || true; fi
    die "health-check не прошёл"
fi
ok "health: $health"
curl -fsS "http://127.0.0.1:$PORT/api/stats" >/dev/null && ok "/api/stats отвечает"

# ---------------------------------------------------------------- что дальше
if [ "$MODE" = "docker" ]; then
    exec_="docker exec $NAME fulcrum"
    inside="/models/$(basename "${MODEL:-model.gguf}")"
else
    exec_="./target/release/fulcrum"
    inside="${MODEL:-models/demo-tiny.gguf}"
fi

cat <<EOF

$(printf '\033[1mМонитор\033[0m')      http://localhost:$PORT/        (обновление раз в секунду)
$(printf '\033[1mМетрики\033[0m')      curl -s http://localhost:$PORT/api/stats

$(printf '\033[1mДвижок\033[0m'):
  $exec_ inspect $inside | head -8
  $exec_ tokenize $inside "Привет, мир"
  $exec_ generate $inside "Привет, мир" --n 16 --greedy
  $exec_ logits $inside 1,3,4
  $exec_ tensor $inside token_embd.weight 0

$(printf '\033[1mОстановить\033[0m')   ./scripts/demo.sh --stop
EOF

if [ "$MODE" = "local" ]; then
    cat <<'EOF'

Демо-модель (311 КБ) — про конвейер, а не про качество текста. Настоящая модель:
положите любой .gguf в ./models и перезапустите скрипт. TinyLlama 1.1B IQ2_XXS
(322 МБ) на двух ядрах даёт ~0.3 ток/с — генерация 12 токенов занимает ~45 с.
EOF
fi
