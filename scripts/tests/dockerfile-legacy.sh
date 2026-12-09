#!/usr/bin/env bash
# Dockerfile должен собираться старым docker без BuildKit (legacy-билдер).
#
# Проверка мгновенная: ищем инструкции, которые legacy-билдер не понимает.
# Именно на `RUN --mount=type=cache` сборка у пользователя падала на 7-м шаге
# («the --mount option requires BuildKit»), а CI этого не видел: там buildx.
#
#   ./scripts/tests/dockerfile-legacy.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

DF="${1:-Dockerfile}"
[ -f "$DF" ] || { echo "нет файла $DF" >&2; exit 2; }
fail=0
grep_bad() { # шаблон, что искать в подсказке
    if grep -nE "$1" "$DF" | grep -v '^[0-9]*:#' ; then
        echo "FAIL $DF: $2 (требует BuildKit)" >&2
        fail=1
    else
        echo "ok   нет $2"
    fi
}

grep_bad '^[[:space:]]*RUN[^\n]*--mount'        'RUN --mount=type=cache'
grep_bad '^[[:space:]]*RUN[[:space:]]*<<-?'     'heredoc в RUN'
grep_bad '^ *(COPY|ADD)[^\n]*--link'            'COPY --link'
grep_bad '^ *(COPY|ADD)[^\n]*--chmod'           'COPY --chmod'
grep_bad '^ *(COPY|ADD)[^\n]*--exclude'         'COPY --exclude'

# `COPY --from=X`: legacy понимает стадии (по имени и номеру), внешние образы — нет
stages="$(sed -nE 's/^[[:space:]]*FROM[[:space:]]+[^ ]+([[:space:]]+[aA][sS][[:space:]]+([^[:space:]]+))?.*/\2/p' "$DF")"
n_stages="$(grep -cE '^[[:space:]]*FROM' "$DF")"
for from in $(grep -oE '^[[:space:]]*COPY[^\n]*--from=[^ ]+' "$DF" | sed 's/.*--from=//'); do
    ok=0
    printf '%s\n' $stages | grep -qx "$from" && ok=1
    case "$from" in ''|*[!0-9]*) ;; *) [ "$from" -lt "$n_stages" ] && ok=1 ;; esac
    if [ "$ok" -eq 0 ]; then
        echo "FAIL $DF: COPY --from=$from — не стадия сборки (legacy умеет только стадии)" >&2
        fail=1
    fi
done
[ "$fail" -eq 0 ] && echo "ok   COPY --from — только стадии"

[ "$fail" -eq 0 ] && echo "→ $DF совместим с legacy-билдером"

# и настоящая сборка, если docker есть и его об этом просят
if [ "${1:-}" = "--build" ] || [ "${LEGACY_BUILD:-0}" = "1" ]; then
    DOCKER_BUILDKIT=0 docker build --target "${TARGET:-runtime}" -t fulcrum:legacy-test . \
        2>&1 | tee /tmp/legacy-build.log
    grep -q 'requires BuildKit' /tmp/legacy-build.log && { echo "FAIL: BuildKit-only" >&2; exit 1; }
    echo "→ сборка legacy-билдером прошла"
fi
exit "$fail"
