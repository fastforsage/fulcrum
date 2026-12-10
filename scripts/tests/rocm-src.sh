#!/usr/bin/env bash
# Свой ROCm/HIP из исходников: проверки без Docker, GPU и без сети.
#
#   ./scripts/tests/rocm-src.sh
#
# Что проверяем:
#  1. docker/rocm-hip-src.Dockerfile совместим с legacy-билдером (старый docker);
#  2. `build-rocm-src.sh --check` отказывает, если тега нет в репозитории
#     (опечатка в версии не должна стоить часа сборки LLVM);
#  3. `--check` проходит при живых тегах и печатает план;
#  4. `gfx906-up.sh --rocm-from-source` подставляет свою базу в ROCM_BASE,
#     а не чужой образ;
#  5. без флага поведение прежнее (быстрый путь через готовую базу).
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT="$PWD"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail=0
check() { # имя, код
    if [ "$2" -eq 0 ]; then echo "ok   $1"; else echo "FAIL $1" >&2; fail=1; fi
}

# ---------- 1. legacy-билдер ----------
if "$ROOT/scripts/tests/dockerfile-legacy.sh" docker/rocm-hip-src.Dockerfile >/dev/null 2>&1; then
    check "Dockerfile из исходников совместим с legacy-билдером" 0
else
    "$ROOT/scripts/tests/dockerfile-legacy.sh" docker/rocm-hip-src.Dockerfile || true
    check "Dockerfile из исходников совместим с legacy-билдером" 1
fi

# всё, что нужно для сборки, реально упомянуто в Dockerfile
for needle in \
    "ROCm/llvm-project" "amd/device-libs" "amd/comgr" \
    "ROCm/ROCR-Runtime" "ROCm/HIP" "ROCm/clr" \
    "--offload-arch=gfx906" "CLR_BUILD_HIP=ON" "CLR_BUILD_OCL=OFF"; do
    if grep -qF -- "$needle" docker/rocm-hip-src.Dockerfile; then
        check "в Dockerfile есть $needle" 0
    else
        check "в Dockerfile есть $needle" 1
    fi
done

# ---------- 2-3. проверка тегов ----------
mkdir -p "$TMP/bin"
cat > "$TMP/bin/curl" <<'STUB'
#!/usr/bin/env bash
# отдаём код из $CURL_CODE (по умолчанию 200) и пишем, куда ходили
echo "$*" >> "$CURL_LOG"
printf '%s' "${CURL_CODE:-200}"
STUB
chmod +x "$TMP/bin/curl"
export CURL_LOG="$TMP/curl.log"
: > "$CURL_LOG"

rc=0
out="$(PATH="$TMP/bin:$PATH" CURL_CODE=200 "$ROOT/scripts/build-rocm-src.sh" --check 2>&1)" || rc=$?
check "--check проходит при живых тегах" "$rc"
echo "$out" | grep -q 'план сборки'; check "--check печатает план" $?
grep -q 'ROCm/llvm-project' "$CURL_LOG"; check "--check спрашивает тег LLVM у GitHub" $?
grep -q 'ROCm/clr' "$CURL_LOG"; check "--check спрашивает тег clr у GitHub" $?

rc=0
out="$(PATH="$TMP/bin:$PATH" CURL_CODE=404 "$ROOT/scripts/build-rocm-src.sh" --check 2>&1)" || rc=$?
[ "$rc" -ne 0 ]; check "--check падает, если тега нет" $?
echo "$out" | grep -qi 'тег'; check "сообщение объясняет причину" $?

# ---------- 4-5. выбор базы в gfx906-up.sh ----------
mkdir -p "$TMP/bin2" "$TMP/models"
printf 'x' > "$TMP/models/model.gguf"
cat > "$TMP/bin2/docker" <<'STUB'
#!/usr/bin/env bash
# Заглушка docker: запоминает команды и «собранные» образы в $STUB_IMAGES.
echo "docker $*" >> "$STUB_LOG"
case "$1" in
  info) exit 0 ;;
  compose)
    shift
    case "$1" in
      version) echo "Docker Compose version v2.29.1"; exit 0 ;;
      *) exit 0 ;;
    esac ;;
  image)
    grep -qxF "${3:-}" "$STUB_IMAGES" && exit 0
    exit 1 ;;
  build)
    tag=""; prev=""
    for a in "$@"; do
      [ "$prev" = "--tag" ] && tag="$a"
      prev="$a"
    done
    [ -n "$tag" ] && echo "$tag" >> "$STUB_IMAGES"
    exit 0 ;;
  pull) exit 0 ;;
  run) echo "MI50 (gfx906) HIP libamdhip64.so"; exit 0 ;;
  *) exit 0 ;;
esac
STUB
chmod +x "$TMP/bin2/docker"

export STUB_LOG="$TMP/calls.log"
export STUB_IMAGES="$TMP/images"
# «свой ROCm уже собран» — иначе тест пошёл бы собирать его по-настоящему
echo "fulcrum/rocm-hip-src:rocm-7.2.4" > "$STUB_IMAGES"
: > "$STUB_LOG"
PATH="$TMP/bin2:$PATH" FULCRUM_SKIP_PREFLIGHT=1 MODELS_DIR="$TMP/models" \
    "$ROOT/scripts/gfx906-up.sh" --rocm-from-source --port 9201 >/dev/null 2>&1
check "--rocm-from-source: запуск не падает" $?
grep -q -- '--build-arg ROCM_BASE=fulcrum/rocm-hip-src:rocm-7.2.4' "$STUB_LOG"
check "--rocm-from-source подставляет свой ROCm" $?
if grep -q 'mixa3607' "$STUB_LOG"; then
    check "чужой образ не упоминается" 1
else
    check "чужой образ не упоминается" 0
fi

# ---------- 5. старое поведение без флага ----------
rm -f "$ROOT/.env.gfx906"
: > "$STUB_LOG"
echo "fulcrum:gfx906" >> "$STUB_IMAGES"
PATH="$TMP/bin2:$PATH" FULCRUM_SKIP_PREFLIGHT=1 \
    MODELS_DIR="$TMP/models" "$ROOT/scripts/gfx906-up.sh" --port 9202 >/dev/null 2>&1
check "без флага запуск не падает" $?
if grep -q 'docker build' "$STUB_LOG"; then
    check "без флага готовый образ не пересобирается" 1
else
    check "без флага готовый образ не пересобирается" 0
fi

rm -f "$ROOT/.env.gfx906"
[ "$fail" -eq 0 ] && echo "→ свой ROCm из исходников: проверки пройдены"
exit "$fail"
