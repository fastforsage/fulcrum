# Развёртывание

Один образ — **`fulcrum:gfx906`** (MI50/MI60/Radeon Pro VII): ROCm внутри, ядро
`gemv_f32.hsaco` собрано при сборке образа под `--offload-arch=gfx906`. На хосте
не нужны ни ROCm, ни hipcc.

Быстрые ссылки: [образ](#1-образ), [быстрый старт](#2-быстрый-старт-60-секунд),
[ресурсы](#3-что-важно-знать-про-ресурсы), [GPU](#4-gpu-на-реальном-железе-gfx906),
[сборка](#5-собрать-образ-самому), [приёмка](#6-чек-лист-приёмки),
[если не работает](#7-если-не-работает).

---

## 1. Образ

| Что | Зачем |
|---|---|
| `/usr/local/bin/fulcrum` | бинарь (тот же, что `cargo build --release`) |
| `/opt/rocm/lib/libamdhip64.so` | HIP runtime: движок грузит его через `dlopen` |
| `/usr/local/lib/fulcrum/gemv_f32.hsaco` | ядро GEMV под gfx906 |
| `/models` | рабочая директория; модели монтируются сюда (rw — для скачивания со страницы) |

Бинарь динамический (glibc): статический musl-бинарь `dlopen` не умеет в
принципе, и GPU-путь в нём молча выключается — поэтому других целей сборки нет.

Модель **не входит** в образ: 22-гигабайтный файл монтируется с хоста.

| Переменная | Что делает | По умолчанию |
|---|---|---|
| `FULCRUM_MODEL` | путь к `.gguf` внутри контейнера; включает HTTP-API | не задана → только монитор |
| `FULCRUM_MODELS_DIR` | каталог, который смотрит страница | `/models` |
| `FULCRUM_BIND` | адрес сервера | `0.0.0.0:8090` |
| `FULCRUM_BACKEND` | `hip` (GPU обязателен) или `cpu` | `hip` в образе |
| `FULCRUM_REQUIRE_GPU` | без HIP сервер не поднимается | `1` в образе |
| `FULCRUM_HSACO` | путь к ядру | `/usr/local/lib/fulcrum/gemv_f32.hsaco` |
| `FULCRUM_VRAM_MB` | бюджет VRAM под кэш весов | 6/7 свободной VRAM |
| `FULCRUM_CTX`, `FULCRUM_THREADS` | контекст, потоки CPU | модель / все ядра |
| `FULCRUM_API_KEY` | ключ для `/v1/*` | нет → ключ не нужен |

---

## 2. Быстрый старт (60 секунд)

```bash
# 1. собрать образ (ROCm и ядро внутри; ~10–20 минут, база с ROCm ~15 ГБ)
docker build -t fulcrum:gfx906 .

# 2. сказать compose, где лежат модели НА ХОСТЕ
cp .env.example .env
#   MODELS_DIR=/home/admin/models

# 3. поднять: монитор + вкладка «анализ»
docker compose up -d
# → http://<хост>:8090/   (/v1/* → 503, пока модель не задана)

# 4. GPU виден?
docker exec fulcrum fulcrum devices
docker exec fulcrum fulcrum inspect /models/model.gguf --check
```

С моделью — `MODEL_FILE=<имя файла внутри /models>` в `.env`, затем
`docker compose up -d --force-recreate`.

```bash
curl -s localhost:8090/health                      # {"ok":true}
curl -s -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":16,"temperature":0}'
curl -N -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":16,"stream":true}'   # SSE, кадр на токен
```

---

## 3. Что важно знать про ресурсы

**RAM.** Файл модели отображается в память (`mmap`), а не читается в `Vec<u8>`:
22-гигабайтная модель не требует ещё 22 ГиБ анонимной памяти, страницы
подтягивает ядро. `--mlock` в compose фиксирует экспертов, чтобы их не вытеснил
page cache (нужен `ulimits.memlock: -1` — он уже стоит).

**VRAM.** Бюджет кэша весов — 6/7 от **свободной** VRAM, меняется `VRAM_MB`.
Что не осело, едет по PCIe на каждом токене: корректно, но медленно — строка
`профиль бэкенда` в `generate` показывает `staging`.

**Диск.** 22 ГиБ файла читаются один раз: дальше всё в mmap. Первый токен
платит за чтение страниц.

---

## 4. GPU на реальном железе (gfx906)

```bash
docker compose up -d
docker exec fulcrum fulcrum doctor       # ✅/⚠️/❌ по строке на проверку, --json — машинно
docker exec fulcrum fulcrum devices      # карта, CU, VRAM, HIP
docker exec fulcrum fulcrum generate /models/model.gguf "Привет" --backend hip --n 8
```

`doctor` печатает модели, `/dev/kfd`, HIP, `.hsaco`, лимит mlock, RAM и сводный
вердикт; код возврата 1, если есть хоть один ❌.

**Кванты на GPU**: Q8_0, Q4_K, Q5_K, Q6_K и IQ4_XS читаются ядром прямо из
байтов файла (веса в VRAM не раздуваются), остальные форматы деквантуются на
CPU и уезжают плотными.

---

## 5. Собрать образ самому

```bash
docker build -t fulcrum:gfx906 .                        # база с ROCm под gfx906
docker build --build-arg ROCM_BASE=<свой-образ> .       # своя glibc-база с ROCm
./scripts/build-image.sh --check                        # + smoke
./scripts/build-image.sh --tag fulcrum:0.1.0 --save --push
```

В Dockerfile нет ни одной BuildKit-фичи: сборка идёт и старым docker с
legacy-билдером. Внешних зависимостей у проекта нет, `cargo build` в образе не
ходит в сеть.

---

## 6. Чек-лист приёмки

```bash
docker exec fulcrum /usr/local/bin/fulcrum health          # HTTP 200, exit 0
sleep 35 && docker inspect -f '{{.State.Health.Status}}' fulcrum   # healthy
docker exec fulcrum fulcrum --help | head -3
curl -s localhost:8090/v1/models
curl -s -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":8,"temperature":0}'
docker exec fulcrum fulcrum devices                        # карта и HIP
docker exec fulcrum fulcrum inspect /models/model.gguf --check
```

Детерминизм: два одинаковых запроса с `temperature:0` дают один текст.

---

## 7. Если не работает

| Симптом | Причина | Что делать |
|---|---|---|
| `docker load`: `invalid tar header` / `unrecognized image format` | файл обрезан или это не `docker save`-архив | сверить `sha256sum -c fulcrum-*.sha256`; пересобрать `./scripts/build-image.sh --save` |
| `libamdhip64.so: cannot open shared object file` | не смонтирован `/opt/rocm` или не задан путь | `-v /opt/rocm:/opt/rocm:ro -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so` |
| `devices`: «libamdhip64.so не найдена» | в образе нет ROCm: поднят не тот образ/стек, либо собрано с `--build-arg ROCM_BASE=` без ROCm | пересобрать `docker build -t fulcrum:gfx906 .` и пересоздать контейнер; проверить: `docker run --rm --entrypoint sh fulcrum:gfx906 -c 'ls -l /opt/rocm/lib/libamdhip64*'` |
| «libhsa-runtime64.so.1: cannot open shared object file» | у `libamdhip64.so` не находятся её собственные зависимости (`/opt/rocm/lib` не в путях загрузчика) | `-e LD_LIBRARY_PATH=/opt/rocm/lib` |
| `error while loading shared libraries: libdrm.so.2` | база с ROCm без системных зависимостей | смонтировать библиотеку с хоста или взять базу с ними (`ROCM_BASE=rocm/dev-ubuntu-22.04`) |
| `hipErrorNoBinaryForGpu` / «ядро не найдено» | `.hsaco` собран под другую архитектуру | пересобрать `./scripts/build-hip.sh` на этой машине и смонтировать новый файл |
| контейнер `unhealthy`, но сервер отвечает | `FULCRUM_BIND`/порт не совпадает с `FULCRUM_HEALTH_URL` | задать `-e FULCRUM_HEALTH_URL=http://127.0.0.1:<порт>/health` |
| `503 модель не загружена` | не задан `FULCRUM_MODEL`/`MODEL_FILE` (или файл не виден) | задать в `.env`: `MODEL_FILE=<имя в /models>`; проверить `docker exec fulcrum ls /models` |
| страница пишет «`/models` пуст» / «нет ни одного `*.gguf`», хотя файлы на хосте есть | в контейнер смонтирован не тот каталог (или относительный `./models` развернулся не там) | смонтировать абсолютный хостовый путь: `-v /полный/путь/к/моделям:/models:rw`; в compose — `MODELS_DIR=/полный/путь`; проверить: `docker exec <имя> ls /models` |
| на странице «Скачать модель» — «каталог моделей только для чтения» (`409`) | `/models` смонтирован `:ro`, записать туда нельзя | заменить `:/models:ro` на `:/models:rw` и пересоздать контейнер (`docker compose up -d --force-recreate`); в compose-файлах уже `:rw` |
| на странице «нельзя писать в /models (Permission denied)» (`409`) | монтирование `:rw`, но uid контейнера (10001) ≠ владелец каталога на хосте | в compose уже `user: "${PUID:-1000}:${PGID:-1000}"`; если ваш uid не 1000 — `PUID=$(id -u) PGID=$(id -g) MODELS_DIR=/home/admin/models docker compose up -d --force-recreate` |
| «не понимаю, пересобрался ли образ» | сравнивать нечего | в логе старта и на странице («Сборка») печатается хеш коммита: `Fulcrum 0.1.0+ef70027`; `fulcrum generate` печатает ту же отметку, если файл не прошёл контракт |
| `generate`: «архитектура «qwen35moe» не поддерживается: нужен отдельный граф», хотя граф в коде есть | в контейнере остался прежний образ: `docker exec` запускает тот бинарь, что вшит в образ, а не то, что собрано на хосте | рядом с отказом печатается `сборка: <версия>+<хеш>` — сверьте с `git log -1`; пересобрать: `git pull && docker build -t fulcrum:gfx906 . && docker compose up -d --force-recreate` |
| скачивание: «файла нет по этому имени или репозиторий требует токен» (`403`/`404`) | gated-репозиторий (Llama, Gemma) или опечатка в имени | принять согласие на huggingface.co, затем `-e HF_TOKEN=...` (или `hf auth login` внутри контейнера); имя — ровно `owner/name` |
| `Permission denied` на модели | файл недоступен uid 10001 | `chmod 644 models/*.gguf` или `--user $(id -u):$(id -g)` |
| `Permission denied` на `/dev/kfd` | нет прав на устройство | `--group-add video --group-add render`; проверить `ls -l /dev/kfd` |
| OOM-killer убивает контейнер | модель не влезает в RAM (файл в mmap, но страницы всё равно занимают кэш) | взять квант поменьше (`IQ4_XS`/`Q4_K`), увеличить память хоста |
| `read_only` + ROCm: «cannot create cache» | ROCm пишет в `$HOME` | `-e HOME=/tmp` и `--tmpfs /tmp` |
| `fulcrum generate /home/admin/models/x.gguf` → «файла нет по этому пути» | путь **хоста** внутри контейнера не существует: смонтированный каталог виден как `/models` | `docker exec fulcrum fulcrum generate /models/x.gguf …`; либо `./scripts/gpu-check.sh /home/admin/models/x.gguf` — переведёт путь сам |
| «команды из инструкции не работают: `cd ~/fulcrum` — нет такого каталога» | клон лежит не в `~`, а, например, в `/home/admin/projects/fulcrum` | `cd /home/admin/projects/fulcrum`; а лучше `./scripts/gpu-check.sh` — он считает корень от собственного расположения и `.env` рядом с `docker-compose.yml` |
| очень медленно | веса не влезли в VRAM и едут по PCIe каждый токен | поднять `VRAM_MB` до свободной минус ~1 ГиБ; в `generate` это видно по `staging` и строке «токен N: … мс» |

Если ничего не помогло — приложите к issue вывод `docker logs`, `fulcrum devices`
и `curl /api/stats`: этого обычно хватает, чтобы понять, на каком слое сломалось.

---


## 8. Что дальше

- Числа с вашей карты (ток/с, Гфлоп/с, VRAM) — в `docs/HIP.md §8`: это первый
  замер, которого у проекта ещё не было.
- GPU-путь без карты проверяется на поддельной `libamdhip64.so`
  (`docs/TESTING.md`), поэтому `dlopen`, форматы и отказные пути покрыты, а
  реальные ток/с — только на железе.
