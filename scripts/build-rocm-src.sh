#!/usr/bin/env bash
# Собрать СВОЙ ROCm/HIP для gfx906 из исходников — без чужих образов.
#
#   ./scripts/build-rocm-src.sh                 # собрать образ-фундамент
#   ./scripts/build-rocm-src.sh --check         # только проверить теги и показать план
#   ./scripts/build-rocm-src.sh --force         # пересобрать, даже если образ есть
#   ./scripts/build-rocm-src.sh --jobs 8        # параллелизм сборки LLVM (по умолчанию nproc)
#   ./scripts/build-rocm-src.sh --rocm-version rocm-7.2.4
#
# Что собирается (всё из исходников, один тег на все компоненты):
#   ROCm/llvm-project (clang+lld, AMDGPU;X86) → amd/device-libs → amd/comgr
#   → ROCm/ROCR-Runtime (libhsa-runtime64) → ROCm/HIP (заголовки)
#   → ROCm/clr (libamdhip64, только HIP, без OpenCL).
#
# Чего в образе НЕТ и почему: rocBLAS/hipBLAS/MIOpen/rocFFT/RCCL — движок их не
# вызывает, он грузит собственное ядро через HIP (docs/ROCM-STACK.md §1).
#
# Сколько это стоит: LLVM — основной кусок. 8 ядер ≈ 60–90 мин, 4 ядра — 2–3 ч,
# 2 ядра — ночь. Место: ~25 ГБ кэша сборки, готовый образ ~1.5–2 ГБ.
# Результат — образ fulcrum/rocm-hip-src:<версия>; цель gfx906 основного
# Dockerfile берёт его как ROCM_BASE (см. scripts/gfx906-up.sh --rocm-from-source).
set -euo pipefail

cd "$(dirname "$0")/.."

ROCM_VERSION="${ROCM_VERSION:-rocm-7.2.4}"
IMAGE="${IMAGE:-fulcrum/rocm-hip-src}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
DOCKERFILE="docker/rocm-hip-src.Dockerfile"
CHECK=0
FORCE=0
NOCACHE=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --check)        CHECK=1; shift ;;
        --force)        FORCE=1; shift ;;
        --no-cache)     NOCACHE="--no-cache"; shift ;;
        --jobs)         JOBS="${2:?--jobs требует число}"; shift 2 ;;
        --rocm-version) ROCM_VERSION="${2:?--rocm-version требует тег}"; shift 2 ;;
        --image)        IMAGE="${2:?--image требует имя}"; shift 2 ;;
        -h|--help)      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "неизвестный аргумент: $1 (см. --help)" >&2; exit 2 ;;
    esac
done

TAG="${IMAGE}:${ROCM_VERSION}"
die() { echo "ошибка: $*" >&2; exit 1; }

[ -f "$DOCKERFILE" ] || die "нет $DOCKERFILE"

# ---------- 1. проверка: существуют ли теги во всех репозиториях ----------
# Дешёвая и полезная: опечатка в теге стоит часа сборки LLVM, если узнать о ней
# на шаге 4 из 6.
check_tag() { # репозиторий, тег
    local repo="$1" tag="$2" code
    code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 \
        "https://api.github.com/repos/${repo}/git/ref/tags/${tag}" 2>/dev/null || echo 000)"
    if [ "$code" = "200" ]; then
        printf '  ok   %-28s %s\n' "$repo" "$tag"
        return 0
    fi
    printf '  FAIL %-28s %s (HTTP %s)\n' "$repo" "$tag" "$code" >&2
    return 1
}

echo "→ ROCm ${ROCM_VERSION}: проверяю теги"
missing=0
for repo in ROCm/llvm-project ROCm/ROCR-Runtime ROCm/HIP ROCm/clr; do
    check_tag "$repo" "$ROCM_VERSION" || missing=1
done
[ "$missing" -eq 0 ] || die "тег ${ROCM_VERSION} есть не во всех репозиториях — сборка упадёт на git fetch"

echo "→ план сборки"
cat <<TXT
  1. LLVM (clang+lld, AMDGPU;X86)      — ~60–90 мин на 8 ядрах
  2. device-libs (биткод ocml/ockl)    — минуты
  3. comgr (libamd_comgr)              — минуты
  4. ROCR-Runtime (libhsa-runtime64)   — минуты
  5. HIP (заголовки)                   — секунды
  6. clr (libamdhip64, только HIP)     — ~10–20 мин
  ядер: ${JOBS}; образ: ${TAG}; место: ~25 ГБ кэша + ~2 ГБ образ
TXT

if [ "$CHECK" -eq 1 ]; then
    echo "→ проверка пройдена (сборка не запускалась: --check)"
    exit 0
fi

# ---------- 2. docker ----------
command -v docker >/dev/null || die "docker не найден"
docker info >/dev/null 2>&1 || die "docker-демон не отвечает"

if docker image inspect "$TAG" >/dev/null 2>&1; then
    if [ "$FORCE" -eq 0 ]; then
        echo "→ образ $TAG уже собран (пересобрать: --force)"
        docker image inspect -f '  размер: {{.Size}} Б, создан: {{.Created}}' "$TAG"
        exit 0
    fi
    echo "→ пересборка $TAG (--force)"
fi

# legacy-билдер (без buildx) сборку такого Dockerfile тоже тянет: никаких
# --mount, heredoc'ов и COPY --link в нём нет — это проверяет отдельный тест.
if ! docker buildx version >/dev/null 2>&1; then
    echo "  (buildx нет — собираем legacy-билдером; это нормально)"
fi

echo "→ docker build $TAG (долго: основной кусок — LLVM)"
started="$(date +%s)"
DOCKER_BUILDKIT="${DOCKER_BUILDKIT:-0}" docker build $NOCACHE \
    -f "$DOCKERFILE" \
    --build-arg "ROCM_VERSION=${ROCM_VERSION}" \
    --build-arg "JOBS=${JOBS}" \
    -t "$TAG" . || die "сборка не удалась (лог выше: последняя упавшая стадия и есть ответ)"
elapsed=$(( $(date +%s) - started ))

echo "→ готово за $(( elapsed / 60 )) мин $(( elapsed % 60 )) с: $TAG"
docker image inspect -f '  образ: {{.Size}} Б' "$TAG"
echo "→ что внутри (без rocBLAS/hipBLAS/MIOpen):"
docker run --rm "$TAG" sh -c 'ls /opt/rocm/lib/libamdhip64.so* /opt/rocm/lib/libhsa-runtime64.so* /opt/rocm/lib/libamd_comgr.so* 2>/dev/null; /opt/rocm/bin/amdclang++ --version | head -1'

cat <<TXT

Дальше — собрать fulcrum поверх своего фундамента (быстро, минуты):

  ./scripts/gfx906-up.sh --rocm-from-source

или вручную:

  ./scripts/build-image.sh --target gfx906 --tag fulcrum:gfx906 \\
      --build-arg ROCM_BASE=${TAG}
TXT
