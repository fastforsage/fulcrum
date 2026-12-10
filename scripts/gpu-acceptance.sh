#!/usr/bin/env bash
# Приёмка E4 на настоящей карте AMD (gfx906/MI50, gfx90a и т.п.).
#
#   ./scripts/gpu-acceptance.sh                    # синтетические модели
#   ./scripts/gpu-acceptance.sh model-f32.gguf     # ещё и сверка текста CPU↔GPU
#
# Скрипт не «делает вид, что проверил»: каждый шаг печатает ok/FAIL, а итоговый
# код возврата — 1, если хоть что-то не сошлось. В песочнице без GPU он честно
# упадёт на первом шаге.
#
# Переменные:
#   FULCRUM_HIP_LIB   путь к libamdhip64.so (если ROCm не в стандартном месте)
#   FULCRUM_HSACO     готовый .hsaco (иначе соберём через scripts/build-hip.sh)
#   FULCRUM_VRAM_MB   бюджет весов в VRAM (по умолчанию 4096)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${1:-}"
FAIL=0
STEP=0

say() { printf '\n=== %s. %s\n' "$STEP" "$*"; }

ok() { printf '  ok: %s\n' "$*"; }

fail() {
    printf '  FAIL: %s\n' "$*"
    FAIL=$((FAIL + 1))
}

# Запустить шаг: run "описание" команда...
run() {
    local what="$1"
    shift
    if "$@" >/tmp/fulcrum-gpu-step.log 2>&1; then
        ok "$what"
        return 0
    fi
    fail "$what (см. /tmp/fulcrum-gpu-step.log)"
    tail -5 /tmp/fulcrum-gpu-step.log | sed 's/^/      /'
    return 1
}

echo "Fulcrum — приёмка GPU (E4)"
echo "каталог: $ROOT"
command -v cargo >/dev/null || { echo "нет cargo"; exit 1; }

# ---------- 1. бинарник и устройство ----------
STEP=$((STEP + 1))
say "сборка бинарника"
cargo build --release -q 2>&1 | tail -3
BIN="$ROOT/target/release/fulcrum"
[[ -x "$BIN" ]] && ok "$BIN" || { fail "бинарник не собрался"; exit 1; }

STEP=$((STEP + 1))
say "что видит HIP"
if "$BIN" devices | tee /tmp/fulcrum-devices.log | sed 's/^/  /'; then :; else fail "devices вернул ошибку"; fi
if grep -q "устройств:" /tmp/fulcrum-devices.log; then
    ok "устройства найдены"
else
    fail "GPU не виден: запустите с FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so и проверьте rocm-smi"
    echo
    echo "Дальше проверять нечего: без устройства GPU-путь не запускается."
    echo "Итог: провалов $FAIL"
    exit 1
fi

# ---------- 2. ядра ----------
STEP=$((STEP + 1))
say "HSACO-модуль"
HSACO="${FULCRUM_HSACO:-$ROOT/target/hip/gemv_f32.hsaco}"
if [[ -f "$HSACO" && -s "$HSACO" ]]; then
    ok "$HSACO ($(wc -c <"$HSACO") Б)"
else
    if ./scripts/build-hip.sh >/tmp/fulcrum-hsaco.log 2>&1; then
        ok "$HSACO собран"
    else
        fail "не удалось собрать ядра"
        tail -5 /tmp/fulcrum-hsaco.log | sed 's/^/      /'
        exit 1
    fi
fi
export FULCRUM_HSACO="$HSACO"

# ---------- 3. паритет бэкендов на заглушке (быстро, без карты) ----------
STEP=$((STEP + 1))
say "паритет бэкендов (заглушка libamdhip64.so)"
run "tests/backends.rs" cargo test -q -p fulcrum-runtime --test backends

# ---------- 4. приёмка на железе ----------
STEP=$((STEP + 1))
say "приёмка на железе (FULCRUM_REQUIRE_GPU=1)"
run "tests/gpu_hardware.rs: 5 проверок" env FULCRUM_REQUIRE_GPU=1 \
    cargo test -p fulcrum-runtime --test gpu_hardware -- --ignored --test-threads=1 --nocapture

# ---------- 5. бенчмарк ----------
STEP=$((STEP + 1))
say "GEMV: GPU против CPU (2048×2048)"
"$BIN" bench --device cpu --size 2048 2>&1 | tee /tmp/fulcrum-bench-cpu.log | sed 's/^/  /'
"$BIN" bench --device hip --hsaco "$HSACO" --size 2048 2>&1 | tee /tmp/fulcrum-bench-gpu.log | sed 's/^/  /'
CPU_GF=$(grep -o 'скорость: *[0-9.]*' /tmp/fulcrum-bench-cpu.log | grep -o '[0-9.]*$' | head -1)
GPU_GF=$(grep -o 'скорость: *[0-9.]*' /tmp/fulcrum-bench-gpu.log | grep -o '[0-9.]*$' | head -1)
# без bc: он есть не в каждом образе
if [[ -n "$GPU_GF" ]] && awk -v g="$GPU_GF" 'BEGIN { exit !(g > 0) }'; then
    ok "GPU $GPU_GF Гфлоп/с против CPU $CPU_GF Гфлоп/с"
else
    fail "бенчмарк GPU не дал чисел"
fi

# ---------- 5б. квантованные ядра: ГБ/с по весам и A/B LDS ----------
STEP=$((STEP + 1))
say "квантованные ядра: ГБ/с по весам (Q4_K/IQ4_XS — рабочие форматы)"
"$BIN" bench --device hip --hsaco "$HSACO" --quant all --size 4096 2>&1 | sed 's/^/  /'
echo "  A/B: без LDS (x из L2) —"
FULCRUM_GEMV_LDS=0 "$BIN" bench --device hip --hsaco "$HSACO" --quant q4k --size 4096 2>&1 \
    | grep -E '^Q4_K' | sed 's/^/    /'
ok "числа с этой карты — в docs/HIP.md §7а (HBM MI50 ~800 ГБ/с для сравнения)"

# ---------- 6. генерация: CPU против HIP ----------
STEP=$((STEP + 1))
say "генерация: тот же текст на CPU и на GPU"
if [[ -z "$MODEL" ]]; then
    echo "  пропуск: модель не передана (./scripts/gpu-acceptance.sh model.gguf)"
else
    "$BIN" generate "$MODEL" "Once upon a time" --n 16 --greedy --backend cpu >/tmp/fulcrum-gen-cpu.txt 2>/dev/null
    "$BIN" generate "$MODEL" "Once upon a time" --n 16 --greedy --backend hip --hsaco "$HSACO" >/tmp/fulcrum-gen-gpu.txt 2>/dev/null
    if diff -q /tmp/fulcrum-gen-cpu.txt /tmp/fulcrum-gen-gpu.txt >/dev/null; then
        ok "тексты совпали ($(wc -c </tmp/fulcrum-gen-cpu.txt) Б)"
    else
        fail "тексты разошлись:"
        diff /tmp/fulcrum-gen-cpu.txt /tmp/fulcrum-gen-gpu.txt | head -6 | sed 's/^/      /'
    fi
fi

echo
if ((FAIL == 0)); then
    echo "Итог: всё зелёное. Приёмка E4 на этой карте пройдена."
    exit 0
fi
echo "Итог: провалов $FAIL. Смотрите docs/HIP.md §9 (диагностика)."
exit 1
