#!/usr/bin/env bash
# Собрать HIP-ядра Fulcrum в HSACO под gfx906 (MI50/MI60, Radeon VII).
#
#   ./scripts/build-hip.sh                 # → target/hip/gemv_f32.hsaco
#   ./scripts/build-hip.sh gfx90a out.hsaco
#
# Нужен clang/hipcc из ROCm (на машине без ROCm скрипт просто скажет, что
# делать — сборка проекта от него не зависит).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${1:-gfx906}"
OUT="${2:-$ROOT/target/hip/gemv_f32.hsaco}"
SRC="$ROOT/crates/fulcrum-runtime/kernels/hip/gemv_f32.hip"

if [[ ! -f "$SRC" ]]; then
    echo "нет исходника ядра: $SRC" >&2
    exit 1
fi

CC=""
for c in hipcc amdclang++ clang++; do
    if command -v "$c" >/dev/null 2>&1; then
        CC="$c"
        break
    fi
done

if [[ -z "$CC" ]]; then
    cat >&2 <<'MSG'
HIP-компилятор не найден (нужен hipcc или amdclang++/clang++ из ROCm).

CPU-путь Fulcrum работает без ROCm — этот скрипт нужен только для GPU.
Поставить ROCm: https://rocm.docs.amd.com/projects/install-on-linux/
Проверить, что видно:  fulcrum devices
MSG
    exit 1
fi

mkdir -p "$(dirname "$OUT")"

# hipcc/clang собирают оффлоад-код в HSACO через --genco.
"$CC" --genco -O3 --offload-arch="$ARCH" -o "$OUT" "$SRC"

SIZE=$(wc -c <"$OUT")
if [[ "$SIZE" -lt 64 ]]; then
    echo "похоже, HSACO пустой ($SIZE Б): $OUT" >&2
    exit 1
fi

echo "готово: $OUT ($SIZE Б, $ARCH)"
echo "запуск:  fulcrum generate model.gguf \"prompt\" --backend hip --hsaco $OUT"
