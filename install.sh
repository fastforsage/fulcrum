#!/usr/bin/env bash
#
# Fulcrum — первичная установка: проверка/установка Rust, сборка, тесты.
#
#   ./install.sh                # тулчейн + release-сборка + тесты
#   ./install.sh --debug        # debug-сборка (быстрее компилируется)
#   ./install.sh --no-test      # без прогона тестов
#   ./install.sh --no-rustup    # не ставить Rust автоматически
#   ./install.sh --check        # только проверить окружение, ничего не собирать
#   ./install.sh --run          # после сборки запустить веб-монитор
#   ./install.sh --bind 0.0.0.0:9000 --run
#   ./install.sh --install-bin  # скопировать бинарь в ~/.local/bin
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MIN_RUST_MINOR=73          # MSRV: 1.73
PROFILE="release"
DO_TESTS=1
WITH_RUSTUP=1
CHECK_ONLY=0
RUN_MONITOR=0
INSTALL_BIN=0
BIND="0.0.0.0:8090"

# ---------- вывод ----------

if [ -t 1 ]; then
    C_R=$'\033[0m'; C_B=$'\033[1m'; C_D=$'\033[2m'
    C_G=$'\033[32m'; C_Y=$'\033[33m'; C_E=$'\033[31m'; C_C=$'\033[36m'
else
    C_R=""; C_B=""; C_D=""; C_G=""; C_Y=""; C_E=""; C_C=""
fi

step() { printf '%s==>%s %s\n' "$C_C" "$C_R" "$*"; }
ok()   { printf '%s ok %s %s\n' "$C_G" "$C_R" "$*"; }
warn() { printf '%swarn%s %s\n' "$C_Y" "$C_R" "$*" >&2; }
die()  { printf '%serror%s %s\n' "$C_E" "$C_R" "$*" >&2; exit 1; }
dim()  { printf '%s%s%s\n' "$C_D" "$*" "$C_R"; }

usage() {
    cat <<USAGE
Fulcrum — первичная установка: проверка/установка Rust, сборка, тесты.

  ./install.sh                     тулчейн + release-сборка + тесты
  ./install.sh --debug             debug-сборка (быстрее компилируется)
  ./install.sh --no-test           без прогона тестов
  ./install.sh --no-rustup         не ставить Rust автоматически
  ./install.sh --check             только проверить окружение
  ./install.sh --run               после сборки запустить монитор
  ./install.sh --bind 0.0.0.0:9000 --run
  ./install.sh --install-bin       скопировать бинарь в ~/.local/bin

USAGE
    exit 0
}

while [ $# -gt 0 ]; do
    case "$1" in
        --debug)       PROFILE="debug" ;;
        --release)     PROFILE="release" ;;
        --no-test)     DO_TESTS=0 ;;
        --no-rustup)   WITH_RUSTUP=0 ;;
        --check)       CHECK_ONLY=1 ;;
        --run)         RUN_MONITOR=1 ;;
        --install-bin) INSTALL_BIN=1 ;;
        --bind)
            [ $# -ge 2 ] || die "--bind требует аргумент, например --bind 0.0.0.0:9000"
            BIND="$2"; shift ;;
        -h|--help)     usage ;;
        *)             die "неизвестная опция: $1 (см. --help)" ;;
    esac
    shift
done

# ---------- окружение ----------

load_cargo_env() {
    # rustup кладёт PATH-обёртку в ~/.cargo/env — подхватываем, если есть
    if [ -f "$HOME/.cargo/env" ]; then
        # shellcheck disable=SC1091
        . "$HOME/.cargo/env"
    fi
}

has_rust() { command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; }

install_rust() {
    command -v curl >/dev/null 2>&1 \
        || die "нет curl — поставьте curl (или Rust вручную: https://rustup.rs) и повторите"
    step "Rust не найден — ставлю через rustup (это займёт ~минуту)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    load_cargo_env
    has_rust || die "rustup отработал, но cargo/rustc всё ещё не в PATH. Откройте новый терминал и повторите."
    ok "Rust установлен: $(rustc --version)"
}

check_version() {
    local v major minor
    v="$(rustc --version | awk '{print $2}')"            # 1.83.0 / 1.100.1-nightly
    major="${v%%.*}"
    minor="$(printf '%s' "$v" | cut -d. -f2 | tr -cd '0-9')"
    [ "$major" -ge 2 ] || [ "${minor:-0}" -ge "$MIN_RUST_MINOR" ] \
        || die "нужен rustc 1.${MIN_RUST_MINOR}+, а стоит $v (обновить: rustup update stable)"
    ok "rustc $v"
}

# ---------- 1. тулчейн ----------

step "Проверяю тулчейн"
has_rust || load_cargo_env
if ! has_rust; then
    if [ "$WITH_RUSTUP" -eq 1 ]; then
        install_rust
    else
        die "Rust не найден, а --no-rustup задан. Установите: https://rustup.rs"
    fi
fi
check_version
ok "cargo $(cargo --version | awk '{print $2}')"

step "Проверяю исходники"
[ -f "$ROOT/Cargo.toml" ] || die "нет Cargo.toml — скрипт должен лежать в корне репозитория"
ok "workspace: $(grep -c 'crates/' "$ROOT/Cargo.toml") крейтов"

if [ "$CHECK_ONLY" -eq 1 ]; then
    ok "окружение готово (--check: сборку пропускаю)"
    exit 0
fi

# ---------- 2. сборка ----------

step "Собираю ($PROFILE)"
if [ "$PROFILE" = "release" ]; then
    cargo build --release --locked 2>/dev/null || cargo build --release
else
    cargo build 2>/dev/null || cargo build
fi
BIN="$ROOT/target/$PROFILE/fulcrum"
[ -x "$BIN" ] || die "сборка прошла, но бинаря нет: $BIN"
ok "бинарник: $BIN ($(du -h "$BIN" | cut -f1))"

# ---------- 3. тесты ----------

if [ "$DO_TESTS" -eq 1 ]; then
    step "Тесты"
    LOG="$(mktemp)"
    if ! cargo test --workspace -q >"$LOG" 2>&1; then
        tail -n 40 "$LOG" >&2
        rm -f "$LOG"
        die "тесты упали (см. вывод выше)"
    fi
    PASSED="$(grep -oE '[0-9]+ passed' "$LOG" | awk '{s+=$1} END {print s+0}')"
    rm -f "$LOG"
    ok "тестов пройдено: $PASSED"
else
    dim "тесты пропущены (--no-test)"
fi

# ---------- 4. смоук-тест ----------

step "Смоук-тест CLI"
if "$BIN" --help >/dev/null 2>&1; then
    ok "бинарь запускается"
else
    die "бинарь не отвечает на --help"
fi

# ---------- 5. по желанию: ~/.local/bin ----------

if [ "$INSTALL_BIN" -eq 1 ]; then
    step "Копирую бинарь в ~/.local/bin"
    mkdir -p "$HOME/.local/bin"
    install -m 0755 "$BIN" "$HOME/.local/bin/fulcrum"
    ok "~/.local/bin/fulcrum"
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) ;;
        *) warn "~/.local/bin нет в PATH — добавьте: export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
    esac
fi

# ---------- 6. что дальше ----------

printf '\n%sfulcrum готов%s\n' "$C_B" "$C_R"
cat <<EOF
  $(dim "метаданные модели:")   $BIN inspect /path/to/model.gguf
  $(dim "токенизация:")         $BIN tokenize /path/to/model.gguf "Привет, мир"
  $(dim "веб-монитор:")         $BIN serve $BIND
EOF

if [ "$RUN_MONITOR" -eq 1 ]; then
    printf '\n'
    step "Запускаю монитор на $BIND (Ctrl+C — остановить)"
    exec "$BIN" serve "$BIND"
fi
