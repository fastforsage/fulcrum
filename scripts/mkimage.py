#!/usr/bin/env python3
"""Собрать образ Fulcrum в формате `docker save` — без docker и без root.

Зачем это отдельным скриптом
----------------------------
Обычный путь — `docker build`. Но `docker build` нужен демон, а он есть не
везде: в закрытой CI-песочнице, на машине без прав, в сборочном раннере без
Docker-in-Docker демона нет. При этом образ всё равно нужен: именно его
разворачивают на железе.

Поэтому здесь ровно два шага и ни одной внешней зависимости (только stdlib
Python):

1. **rootfs** — что положить в образ: статически собранный бинарь не годится
   (у него нет загрузчика, а значит нет `dlopen` для ROCm), поэтому берётся
   обычный динамический бинарь + ровно те библиотеки, которые ему нужны
   (`ldd`), + библиотеки для `libamdhip64.so` (если они есть на сборочной
   машине), + `libspasswd`/`/etc/group`, каталоги `/models` и `/tmp`.
2. **tar** — раскладка `docker save`: `manifest.json`, конфиг образа, один
   слой `layer.tar`. Именно такой архив понимает `docker load -i`.

Использование
-------------
    cargo build --release
    ./scripts/mkimage.py --tag fulcrum:dev --out fulcrum-dev.tar.gz

    # на машине с докером:
    docker load -i fulcrum-dev.tar.gz
    docker run --rm -p 8090:8090 fulcrum:dev

Что внутри слоя — печатается в конце, чтобы не было сюрпризов.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

# Фиксированное время: две сборки одного коммита дают одинаковый слой
# (diffID совпадает, образ можно сверять по хешу).
EPOCH = 1765000000

UID_FULCRUM = 10001
GID_FULCRUM = 10001

LIB_DIRS = (
    "/lib/x86_64-linux-gnu",
    "/usr/lib/x86_64-linux-gnu",
    "/lib64",
    "/usr/lib64",
    "/lib",
    "/usr/lib",
)

# Библиотеки, которые dlopen'ит ROCm-путь (`libamdhip64.so` с хоста).
# Берём те, что есть на сборочной машине: лишние килобайты не стоят риска
# «cannot open shared object file» уже на железе.
ROCm_DLOPEN_DEPS = (
    "libstdc++.so.6",
    "libelf.so.1",
    "libnuma.so.1",
    "libdrm.so.2",
    "libz.so.1",
    "libzstd.so.1",
)

PASSWD = (
    "root:x:0:0:root:/root:/usr/sbin/nologin\n"
    f"fulcrum:x:{UID_FULCRUM}:{GID_FULCRUM}:fulcrum:/tmp:/usr/sbin/nologin\n"
)
GROUP = f"root:x:0:\nfulcrum:x:{GID_FULCRUM}:\n"


def log(msg):
    print(f"mkimage: {msg}", file=sys.stderr)


def needed_libs(binary):
    """Библиотеки, на которые ссылается бинарь (из `ldd`)."""
    try:
        out = subprocess.run(
            ["ldd", binary], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        log(f"не удалось запустить ldd: {e}; беру стандартный набор glibc")
        return [find_lib(name) for name in ("libc.so.6", "libm.so.6", "libgcc_s.so.1")]

    libs = []
    for line in out.splitlines():
        line = line.strip()
        if "=>" in line:
            path = line.split("=>", 1)[1].split("(")[0].strip()
        else:
            path = line.split("(")[0].strip()
        if not path or path.startswith("linux-vdso") or "not found" in line:
            continue
        if os.path.exists(path):
            libs.append(path)
    return libs


def find_lib(name):
    for d in LIB_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def dest_for(path):
    """Куда положить библиотеку в образе: сохраняем путь, если он стандартный.

    Нестандартные пути (например, `/nix/store/…`) схлопываем в
    `/usr/lib/x86_64-linux-gnu/<имя>` — иначе загрузчик их всё равно не найдёт.
    """
    real = os.path.realpath(path)
    base = os.path.basename(real)
    if path.startswith(("/lib/", "/usr/lib/", "/lib64/", "/usr/lib64/")):
        return path
    return f"/usr/lib/x86_64-linux-gnu/{base}"


def collect(binary, extra_env_libs):
    """Список (путь_в_образе, источник, mode, uid, gid, is_dir)."""
    entries = []

    entries.append(("/usr/local/bin/fulcrum", binary, 0o755, 0, 0, False))

    libs = {}
    for path in needed_libs(binary):
        name = os.path.basename(os.path.realpath(path))
        libs.setdefault(name, path)
    for name in ROCm_DLOPEN_DEPS:
        found = find_lib(name)
        if found:
            libs.setdefault(name, found)
        else:
            log(f"нет {name} — пропускаю (для GPU её может дать монтирование с хоста)")

    for name, path in sorted(libs.items()):
        # сам загрузчик должен быть исполняемым: его зовут и напрямую
        # (`ld.so --library-path …`) при отладке образа
        mode = 0o755 if name.startswith("ld-linux") else 0o644
        entries.append((dest_for(path), path, mode, 0, 0, False))

    # /etc — чтобы uid 10001 существовал и `whoami`-подобные вещи не падали
    entries.append(("/etc/passwd", PASSWD.encode(), 0o644, 0, 0, False))
    entries.append(("/etc/group", GROUP.encode(), 0o644, 0, 0, False))

    entries.append(("/models", None, 0o755, UID_FULCRUM, GID_FULCRUM, True))
    entries.append(("/tmp", None, 0o1777, 0, 0, True))

    for path in extra_env_libs:
        entries.append((dest_for(path), path, 0o644, 0, 0, False))

    return entries


def build_layer_tar(entries):
    """Один слой: tar с фиксированным mtime и сортировкой (детерминизм)."""
    buf = io.BytesIO()
    dirs = sorted({os.path.dirname(p) for p, *_ in entries if p != "/"})
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for d in dirs:
            if d in ("", "/"):
                continue
            info = tarfile.TarInfo(d.lstrip("/"))
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.uid = info.gid = 0
            info.mtime = EPOCH
            tar.addfile(info)

        for path, src, mode, uid, gid, is_dir in sorted(entries):
            name = path.lstrip("/")
            info = tarfile.TarInfo(name)
            info.mtime = EPOCH
            info.mode = mode
            info.uid = uid
            info.gid = gid
            info.uname = "root" if uid == 0 else "fulcrum"
            info.gname = "root" if gid == 0 else "fulcrum"
            if is_dir:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
                continue
            if isinstance(src, bytes):
                data = src
            else:
                with open(src, "rb") as f:
                    data = f.read()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def image_config(layer_diff_id, created, labels, env):
    return {
        "created": created,
        "architecture": "amd64",
        "os": "linux",
        "config": {
            "User": f"{UID_FULCRUM}:{GID_FULCRUM}",
            "Env": env,
            "Entrypoint": ["/usr/local/bin/fulcrum"],
            "Cmd": ["serve"],
            "WorkingDir": "/models",
            "ExposedPorts": {"8090/tcp": {}},
            "Labels": labels,
            "Healthcheck": {
                "Test": ["CMD", "/usr/local/bin/fulcrum", "health"],
                "Interval": 30_000_000_000,
                "Timeout": 5_000_000_000,
                "StartPeriod": 5_000_000_000,
                "Retries": 3,
            },
        },
        "rootfs": {"type": "layers", "diff_ids": ["sha256:" + layer_diff_id]},
        "history": [
            {
                "created": created,
                "created_by": "mkimage.py: rootfs из локального бинаря (без docker build)",
                "comment": "fulcrum: динамическая glibc, dlopen для ROCm доступен",
            }
        ],
    }


def write_image_tar(out_path, tag, config_bytes, layer_tar, layer_id):
    config_sha = hashlib.sha256(config_bytes).hexdigest()

    manifest = [
        {
            "Config": config_sha + ".json",
            "RepoTags": [tag],
            "Layers": [f"{layer_id}/layer.tar"],
        }
    ]
    repo, _, tag_part = tag.partition(":")
    repositories = {repo: {(tag_part or "latest"): layer_id}}
    legacy_layer_json = json.dumps(
        {"id": layer_id, "created": "2026-12-09T00:00:00Z", "os": "linux"},
        separators=(",", ":"),
    ).encode()

    def add(tar, name, data, mode=0o644):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mode = mode
        info.mtime = EPOCH
        info.uid = info.gid = 0
        tar.addfile(info, io.BytesIO(data))

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        add(tar, config_sha + ".json", config_bytes)
        add(tar, f"{layer_id}/layer.tar", layer_tar)
        add(tar, f"{layer_id}/VERSION", b"1.0")
        add(tar, f"{layer_id}/json", legacy_layer_json)
        add(tar, "manifest.json", json.dumps(manifest, indent=2).encode())
        add(tar, "repositories", json.dumps(repositories).encode())

    data = raw.getvalue()
    if out_path.endswith(".gz"):
        with open(out_path, "wb") as f:
            with gzip.GzipFile(fileobj=f, mode="wb", mtime=EPOCH) as gz:
                gz.write(data)
    else:
        with open(out_path, "wb") as f:
            f.write(data)
    return config_sha, hashlib.sha256(layer_tar).hexdigest()


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Собрать образ Fulcrum в формате docker save")
    ap.add_argument(
        "--binary",
        default=os.path.join(here, "target", "release", "fulcrum"),
        help="собранный бинарь (по умолчанию target/release/fulcrum)",
    )
    ap.add_argument("--tag", default="fulcrum:dev", help="тег образа (fulcrum:dev)")
    ap.add_argument(
        "--out",
        default=None,
        help="файл назначения (по умолчанию fulcrum-<тег>.tar.gz в корне репо)",
    )
    ap.add_argument(
        "--list",
        action="store_true",
        help="только показать содержимое будущего образа",
    )
    args = ap.parse_args()

    if not os.path.exists(args.binary):
        sys.exit(
            f"mkimage: нет бинаря {args.binary}\n"
            "          сначала: cargo build --release --locked"
        )

    entries = collect(args.binary, [])
    if args.list:
        total = 0
        for path, src, *_rest in sorted(entries):
            size = len(src) if isinstance(src, bytes) else (
                os.path.getsize(src) if src else 0
            )
            total += size
            print(f"{size:>10}  {path}")
        print(f"{total:>10}  всего (несжатый слой)")
        return

    layer_tar = build_layer_tar(entries)
    layer_id = hashlib.sha256(layer_tar).hexdigest()[:64]
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(EPOCH))
    labels = {
        "org.opencontainers.image.title": "fulcrum",
        "org.opencontainers.image.description": "Инференс-движок Fulcrum: GGUF, токенизатор, llama-рантайм, монитор и HTTP-API",
        "org.opencontainers.image.source": "https://github.com/fastforsage/fulcrum",
        "org.opencontainers.image.version": args.tag.partition(":")[2] or "dev",
        "org.opencontainers.image.licenses": "MIT",
    }
    env = [
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "FULCRUM_BIND=0.0.0.0:8090",
    ]
    config_bytes = json.dumps(
        image_config(layer_id, created, labels, env), separators=(",", ":")
    ).encode()

    out = args.out or os.path.join(here, f"fulcrum-{args.tag.replace(':', '-')}.tar.gz")
    config_sha, diff_id = write_image_tar(out, args.tag, config_bytes, layer_tar, layer_id)

    size = os.path.getsize(out)
    with open(out, "rb") as f:
        file_sha = hashlib.sha256(f.read()).hexdigest()

    log(f"образ {args.tag} → {out}")
    log(f"размер файла: {size / 1e6:.2f} МБ, слой (несжатый): {len(layer_tar) / 1e6:.2f} МБ")
    log(f"config sha256: {config_sha}")
    log(f"diff_id:       sha256:{diff_id}")
    log(f"файл sha256:   {file_sha}")
    log(f"загрузить:     docker load -i {os.path.basename(out)}")
    print(file_sha)


if __name__ == "__main__":
    main()
