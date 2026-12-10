#!/usr/bin/env bash
# Legacy-билдер исполняет стадии по порядку до целевой, поэтому `--target gfx906`
# раньше тянул за собой `tiny` и `ext`. Проверяем, что вырезание стадий
# оставляет ровно то, что нужно цели, и ничего лишнего.
#
#   ./scripts/tests/dockerfile-prune.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

command -v python3 >/dev/null || { echo "python3 нет — проверка пропущена"; exit 0; }
DF="${1:-Dockerfile}"
fail=0

check() { # цель, что должно остаться, чего быть не должно
    local target="$1" want="$2" deny="$3" out
    out="$(python3 scripts/dockerfile-prune.py "$DF" "$target" 2>/dev/null)" || {
        echo "FAIL: не удалось вырезать стадии для $target" >&2; fail=1; return; }
    for name in $want; do
        printf '%s\n' "$out" | grep -qE "^[[:space:]]*FROM[[:space:]].*[[:space:]][aA][sS][[:space:]]+$name[[:space:]]*$" \
            || { echo "FAIL: для $target потеряна стадия $name" >&2; fail=1; }
    done
    for name in $deny; do
        printf '%s\n' "$out" | grep -qE "^[[:space:]]*FROM[[:space:]].*[[:space:]][aA][sS][[:space:]]+$name[[:space:]]*$" \
            && { echo "FAIL: для $target осталась лишняя стадия $name" >&2; fail=1; }
    done
    echo "ok   $target: только нужные стадии"
}

check gfx906 "builder gfx906" "tiny ext runtime builder-tiny"
check runtime "builder runtime" "tiny ext gfx906 builder-tiny"
check tiny "builder-tiny tiny" "builder ext gfx906 runtime"
check ext "builder ext" "tiny gfx906 runtime builder-tiny"

# несуществующая цель — ошибка, а не пустой файл
if python3 scripts/dockerfile-prune.py "$DF" nosuch >/dev/null 2>&1; then
    echo "FAIL: неизвестная цель не дала ошибку" >&2; fail=1
else
    echo "ok   неизвестная цель отвергнута"
fi

[ "$fail" -eq 0 ] && echo "→ вырезание стадий работает"
exit "$fail"
