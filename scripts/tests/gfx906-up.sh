#!/usr/bin/env bash
# Проверка scripts/gfx906-up.sh без Docker и без GPU: подменяем `docker`
# заглушкой и смотрим, что скрипт собирает правильные команды и env-файл.
#
#   ./scripts/tests/gfx906-up.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT="$PWD"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/bin" "$TMP/models"
printf 'x' > "$TMP/models/model.gguf"

cat > "$TMP/bin/docker" <<'STUB'
#!/usr/bin/env bash
echo "docker $*" >> "$STUB_LOG"
case "$1" in
  info) exit 0 ;;
  compose)
    shift
    case "$1" in
      version) echo "Docker Compose version v2.29.1"; exit 0 ;;
      up) exit 0 ;;
      exec) echo "ok"; exit 0 ;;
      *) exit 0 ;;
    esac ;;
  image) [ -f "$STUB_IMAGE" ] && exit 0 || exit 1 ;;
  build) touch "$STUB_IMAGE"; exit 0 ;;
  run) echo "MI50 (gfx906) HIP libamdhip64.so"; exit 0 ;;
  *) exit 0 ;;
esac
STUB
chmod +x "$TMP/bin/docker"

export STUB_LOG="$TMP/calls.log"
export STUB_IMAGE="$TMP/image"
fail=0
check() { # имя, код проверки
    if [ "$2" -eq 0 ]; then echo "ok   $1"; else echo "FAIL $1" >&2; fail=1; fi
}

ENVFILE="$ROOT/.env.gfx906"
rm -f "$ENVFILE"

out="$(PATH="$TMP/bin:$PATH" FULCRUM_SKIP_PREFLIGHT=1 \
    MODELS_DIR="$TMP/models" "$ROOT/scripts/gfx906-up.sh" \
    --model "$TMP/models/model.gguf" --port 9123 --vram-mb 4096 2>&1)"
check "скрипт завершился успешно" $?

grep -q '^MODEL_FILE=model.gguf$' "$ENVFILE"; check "MODEL_FILE из --model" $?
grep -q '^MODELS_DIR='"$TMP"'/models$' "$ENVFILE"; check "MODELS_DIR из пути к модели" $?
grep -q '^PORT=9123$' "$ENVFILE"; check "PORT из --port" $?
grep -q '^VRAM_MB=4096$' "$ENVFILE"; check "VRAM_MB из --vram-mb" $?
grep -q '^RENDER_GID=[0-9][0-9]*$' "$ENVFILE"; check "gid групп выяснены" $?

grep -q -- '--target gfx906 --tag fulcrum:gfx906' "$STUB_LOG"; check "образ собирается целью gfx906" $?
grep -q -- 'group-add [0-9][0-9]*' "$STUB_LOG"; check "устройства отдаются с group-add" $?
grep -q 'compose --env-file .env.gfx906 -f docker-compose.gfx906.yml up -d' "$STUB_LOG"; \
    check "compose поднимается с env-файлом" $?
echo "$out" | grep -q 'вкладка «анализ»'; check "печатает адрес монитора" $?

# второй запуск не должен пересобирать уже готовый образ
: > "$STUB_LOG"
PATH="$TMP/bin:$PATH" FULCRUM_SKIP_PREFLIGHT=1 MODELS_DIR="$TMP/models" \
    "$ROOT/scripts/gfx906-up.sh" --port 9124 >/dev/null 2>&1
if grep -q 'docker build' "$STUB_LOG"; then
    echo "FAIL образ пересобирается при наличии" >&2; fail=1
else
    echo "ok   образ не пересобирается"
fi
grep -q '^MODEL_FILE=$' "$ENVFILE"; check "без --model MODEL_FILE пуст" $?

rm -f "$ENVFILE"
exit "$fail"
