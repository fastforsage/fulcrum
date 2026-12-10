# Развернуть Fulcrum на реальном железе

Документ — про контейнер: как загрузить готовый образ, как поднять его с моделью,
как включить GPU (MI50/gfx906 и другие карты ROCm) и что проверить, чтобы не
принять «контейнер запустился» за «движок работает».

Образ в Docker Hub: **`fastforsage/fulcrum`** (собирается и пушится
GitHub Actions на каждый пуш в `main`). Альтернатива без сети — файл:
`fulcrum-0.1.0-e5-image.tar.gz` (3.0 МБ, тег `fulcrum:0.1.0-e5`), sha256 рядом;
загружается `docker load -i …`.

| Тег в Docker Hub | Что это | Когда обновляется |
|---|---|---|
| `latest`, `0.1.0` | цель `runtime` — Debian 12, **GPU работает** | пуш в `main` |
| `sha-<короткий>` | тот же образ, прибитый к коммиту | каждый пуш |
| `main` | ветка `main` | пуш в `main` |
| `tiny`, `tiny-0.1.0` | alpine + musl static, ~9 МБ, **без GPU** | пуш в `main` |
| `pr-<N>` | сборка PR (не публикуется) | pull request |

`latest` собирается именно из цели `runtime`: раньше CI брал последнюю стадию
`Dockerfile` (а это `tiny`), и в Docker Hub уезжал образ, в котором GPU не может
работать в принципе — теперь `target: runtime` указан явно, а `tiny` публикуется
под своим тегом.

Быстрые ссылки: [образ и что внутри](#1-образ-и-что-внутри), [быстрый старт](#2-быстрый-старт-60-секунд),
[ROCm](#4-rocm-хотим-её-или-нет), [GPU](#4а-gpu-на-реальном-железе-mi50gfx906), [своя сборка](#5-собрать-образ-самому),
[приёмка](#6-чек-лист-приёмки-после-развёртывания), [если не работает](#7-если-не-работает).

---

## 1. Образ и что внутри

Есть две цели сборки, и это не «большой/маленький», а **разные возможности**:

| Тег / цель | База | Размер | CPU | Веб-монитор | HTTP-API | **GPU (`--backend hip`)** |
|---|---|---|---|---|---|---|
| `fulcrum:<версия>` (`--target runtime`, по умолчанию) | Debian 12, glibc | ≈ 90 МБ (файл из `mkimage.py` — 3 МБ) | ✅ | ✅ | ✅ | ✅ `dlopen` работает |
| `fulcrum:tiny` (`--target tiny`) | alpine, musl static | ≈ 9 МБ | ✅ | ✅ | ✅ | ❌ нет `dlopen` в статическом бинаре |
| `fulcrum:gpu` (`--target ext`) | **ваш** базовый образ (`RUNTIME_BASE`), например `rocm/dev-ubuntu-22.04` | зависит от базы | ✅ | ✅ | ✅ | ✅ ROCm внутри образа |
| `fulcrum:gfx906` (`--target gfx906`) | `mixa3607/rocm-gfx906:10.1-complete` (меняется `ROCM_BASE`) или свой ROCm из исходников | ≈ база + 6 МБ | ✅ | ✅ | ✅ | ✅ ROCm внутри + `.hsaco` собран под gfx906 |

Причина в третьей колонке: GPU-путь грузит `libamdhip64.so` **через `dlopen`**, а
статически слинкованный бинарь (musl/scratch) этого не умеет вообще — библиотека
не найдётся, как её ни монтируй. Поэтому «самый маленький образ» и «образ с GPU» —
это два разных образа, и по умолчанию собирается тот, что с GPU.

В `runtime` лежит ровно то, что нужно:

| Путь | Зачем |
|---|---|
| `/usr/local/bin/fulcrum` | бинарь (тот же, что `cargo build --release`) |
| `/lib/x86_64-linux-gnu/libc.so.6`, `libm.so.6`, `libgcc_s.so.1`, `/lib64/ld-linux-x86-64.so.2` | то, на что ссылается бинарь (`ldd`) |
| `libstdc++.so.6`, `libelf.so.1`, `libnuma.so.1`, `libdrm.so.2` | зависимости `libamdhip64.so`, которую монтируют с хоста |
| `/etc/passwd`, `/etc/group` | пользователь `fulcrum` (uid 10001) |
| `/models` | рабочая директория; сюда монтируют модели (read-only) |

Модель **не входит** в образ: 1B-модель — это сотни мегабайт, 7B — гигабайты.

Файл, собранный `scripts/mkimage.py` (distroless-стиль) содержит ровно этот набор
и весит **3.0 МБ**; образ из `docker build` (там ещё apt-пакеты Debian) — ≈ 90 МБ.
Функционально они равны, кроме одного: в файле нет `libdrm.so.2` (её не было на
сборочной машине), поэтому для ROCm, которой она нужна, смонтируйте её с хоста
(§7) или соберите образ через `docker build`.

Все настройки задаются переменными окружения (флаги командной строки главнее):

| Переменная | Что делает | По умолчанию |
|---|---|---|
| `FULCRUM_MODEL` | путь к `.gguf` внутри контейнера; включает HTTP-API | не задана → только монитор |
| `FULCRUM_BIND` | адрес сервера | `0.0.0.0:8090` |
| `FULCRUM_BACKEND` | `cpu` \| `hip` \| `auto` | `cpu` |
| `FULCRUM_REQUIRE_GPU` | `1`/`true` — только GPU: сервер **не стартует**, если HIP не поднялся, и модель со страницы грузится бэкендом `hip` (CPU-путь не предлагается). Включён в образе `gfx906` и в `docker-compose.gfx906.yml` | не задана → откат на CPU разрешён |
| `FULCRUM_THREADS` | потоков CPU (1…32) | все ядра |
| `FULCRUM_CTX` | ограничить контекст | из модели |
| `FULCRUM_HIP_LIB` | путь к `libamdhip64.so` | ищется сам: `libamdhip64.so*` в `/opt/rocm/lib{,64}`, `/opt/rocm-*/lib`, `$ROCM_PATH/lib`, `LD_LIBRARY_PATH`, `/usr/lib{,64}`, `/usr/lib/x86_64-linux-gnu` — в том числе версии без симлинка |
| `FULCRUM_HSACO` | путь к собранному ядру `gemv` | — |
| `FULCRUM_VRAM_MB` | бюджет VRAM под кэш весов (f32-копии матриц). Не задан — берётся ~85 % свободной VRAM карты; матрицы, которые не влезли, перекачиваются по PCIe на каждом токене (видно в профиле бэкенда) | авто от свободной VRAM |
| `FULCRUM_HEALTH_URL` | что проверяет `HEALTHCHECK` | `http://127.0.0.1:8090/health` |
| `FULCRUM_API_KEY` | если задан — `/v1/*` требуют `Authorization: Bearer <ключ>` (или `x-api-key`), иначе 401 | не задан → ключ не нужен |

---

## 2. Быстрый старт (60 секунд)

```bash
# 1. взять образ: из Docker Hub (обычный путь) или из файла (без сети)
docker pull fastforsage/fulcrum:latest
# docker load -i fulcrum-0.1.0-e5-image.tar.gz

# 2. положить модель рядом
mkdir -p models && cp /путь/к/tinyllama-1.1b.Q4_K_M.gguf models/

# 3. только монитор — без модели
docker run --rm -p 8090:8090 \
  -v /sys/class/drm:/sys/class/drm:ro \
  fulcrum:0.1.0-e5
# → http://<хост>:8090/  (карточки GPU/CPU, форма генерации скрыта, /v1/* → 503)

# 4. с моделью — монитор + HTTP-API
docker run --rm -p 8090:8090 \
  -v /sys/class/drm:/sys/class/drm:ro \
  -v "$PWD/models:/models:ro" \
  -e FULCRUM_MODEL=/models/tinyllama-1.1b.Q4_K_M.gguf \
  -e FULCRUM_THREADS=4 \
  fulcrum:0.1.0-e5
```

Проверка (в соседнем терминале):

```bash
curl -s localhost:8090/health                      # {"ok":true}
curl -s localhost:8090/v1/models                   # {"object":"list",...}
curl -s -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":16,"temperature":0}'
curl -N -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":16,"stream":true}'   # SSE, кадр на токен
```

Остановка — `Ctrl-C` (или `docker stop`): контейнер ничего не пишет на диск, кроме
stdout.

---

## 2а. Стек для dockhand / Portainer

Готовый файл — [`docker-compose.dockhand.yml`](../docker-compose.dockhand.yml)
(в нём же комментарии «что подставить своё»). Минимум, что нужно поменять: путь
к моделям, имя `.gguf`, id групп `video`/`render` и путь к ROCm.

```yaml
services:
  fulcrum:
    image: fastforsage/fulcrum:latest
    container_name: fulcrum
    command:
      - 'serve'
      - 0.0.0.0:8090
      - '--model'
      - /models/tinyllama-1.1b.Q4_K_M.gguf
      - '--backend'
      - hip
      - '--hsaco'
      - /models/gemv_f32.hsaco
      - '--threads'
      - '8'
      - '--ctx'
      - '4096'
      - '--vram-mb'
      - '8192'
    environment:
      - FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so
      - HOME=/tmp
    volumes:
      - /home/admin/fulcrum/models:/models:ro
      - /opt/rocm:/opt/rocm:ro
    ports:
      - "8090:8090"
    restart: unless-stopped
    networks:
      - llm-net
    devices:
      - /dev/kfd:/dev/kfd
      - /dev/dri:/dev/dri
    group_add:
      - '983'
      - '987'
    working_dir: /models
    ipc: host
    security_opt:
      - label=disable

networks:
  llm-net:
    external: true
```

id групп на конкретной машине:

```bash
getent group video render | cut -d: -f1,3      # → video:983 render:987
```

Без карты уберите `--backend hip`, `--hsaco`, `devices`, `group_add` и строку с
`/opt/rocm` — сервер поднимется на CPU (тогда `--threads` = `nproc`).

`HEALTHCHECK` уже встроен в образ (`fulcrum health`), поэтому в стеке он не
нужен; если порт внутри меняли — задайте `FULCRUM_HEALTH_URL`.

---

## 3. Что важно знать про ресурсы

- **Какие модели поддерживаются.** GGUF архитектур *llama* (Llama 2/3,
  TinyLlama, Mistral-подобные), *qwen3* (плотная) и ***qwen3moe*** (Qwen3-30B-A3B
  и файнтюны — см. [MOE.md](MOE.md)). Кванты — все ходовые: `F32/F16/BF16`,
  `Q4_0/Q4_1/Q5_0/Q5_1/Q8_0`, `Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K` и `IQ2_XXS`.
  То есть `Q4_K_M`, `Q5_K_M`, `Q3_K_M`, `Q8_0` и старые `Q4_0/Q5_1` считаются;
  архитектура определяется **раскладкой тензоров**, а не именем: llama-семейство
  (`llama`, `mistral`, `qwen2`, `qwen3`, `yi`, …), MoE с `ffn_*_exps`
  (`qwen3moe`, `mixtral`, `qwen2moe`) и незнакомые имена с той же раскладкой
  (грузятся с предупреждением `arch_note`).
  каждый формат сверен с эталоном ggml до 1e-6
  (`crates/fulcrum-kernels/tests/golden_dequant.rs`).
  Во вкладке «анализ модели» (`http://хост:8090/` → «анализ модели») видно то же самое до
  запуска: список моделей из `FULCRUM_MODELS_DIR` (в compose это `/models`),
  раскладка, оценка ток/с и предупреждение про незнакомое имя архитектуры.
  Отвергается при загрузке только то, чего мы честно не умеем: IQ-кодбуки
  (`IQ2_XS`, `IQ3_XXS`, `IQ4_XS`), `Q8_1` и чужие архитектуры (`gemma`,
  `deepseek2`, `phi*`). Ошибка называет формат, а `fulcrum inspect`
  перечисляет неподдержанное поимённо. Он же считает раскладку под вашу карту:
  `fulcrum inspect model.gguf --vram-mb 15360 --ram-mb 32000 --ctx 8192`
  (сколько экспертов в VRAM, сколько в RAM, ожидаемые ток/с; `--json` для
  скриптов).
- **MoE считать выгодно, но пока только на CPU.** Файл модели отображается в
  память (`mmap`), поэтому 18-гигабайтная 30B-A3B требует ≈ столько же RAM в
  страничном кэше, но не «файл + копия». GPU-путь держит веса плотным `f32` в
  VRAM, поэтому MoE на gfx906 пока не поднять (35B в f32 — это ~140 ГБ);
  квантованный GEMV на GPU — E4-б в [ROADMAP.md](ROADMAP.md). Для плотных
  моделей на gfx906 — 1B–7B в `Q4_K`/`Q5_K`/`IQ2_XXS`.
- **Модель читается целиком** (в память отображается, но страницы нужны все,
  чтобы не было постоянных чтений с диска). Для 7B Q4_K нужно ≈ 4 ГБ RSS
  сверх прочего, для 30B-A3B — 18–20 ГБ. Если памяти впритык, контейнер убьёт
  OOM-killer, и это будет выглядеть как «молча упал», а не как ошибка загрузки.
- **Один запрос за раз.** `Engine` держит модель под мьютексом: параллельные
  клиенты стоят в очереди. Это честно для одного пользователя и записано
  гипотезами H-11/H-12 (KV-кэш по префиксу, очередь) в [ROADMAP.md](ROADMAP.md).
- **Тело запроса ≤ 1 МиБ**, `max_tokens` зажимается в 1…4096, промпт длиннее
  `ctx` → `400`. Аутентификации нет — наружу только за reverse-proxy
  ([SECURITY.md](../SECURITY.md)).
- **Монитор** читает `/sys/class/drm` и `/proc`; без монтирования `/sys/class/drm`
  карточка GPU покажет «нет данных», всё остальное будет работать.

---

## 4. ROCm: хотим её или нет?

Короткий ответ: **хотим, но в рантайме, а не внутри `runtime`-образа** — с одной
поправкой: если ROCm на хосте собран без вашей архитектуры (типичная история с
gfx906 в свежих ROCm), то правильный ответ — «хотим внутри, но в отдельном
образе» (`--target gfx906`).

### 4.1 Что нашему движку на самом деле нужно

Не весь ROCm, а две вещи:

1. **`libamdhip64.so`, которая умеет `hipInit` на вашей карте** (плюс её
   зависимости: `libstdc++6`, `libelf1`, `libnuma1`, `libdrm2` — они в образе).
2. **Наше ядро `gemv_f32.hsaco`, собранное `--offload-arch=gfx906`.**

Чего не нужно: `rocBLAS`/`hipBLASLt`/Tensile-кернелов под gfx906, `rocFFT`,
`MIOpen` и прочего. Движок не вызывает BLAS — он грузит собственный code object
и запускает его. Поэтому «ROCm без пересборки под gfx906» часто **достаточен**:
пересборка нужна библиотекам с готовыми кернелами, а не HIP runtime.

Проверяется это одной командой, до всякой сборки образов (1 минута):

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  -v /opt/rocm:/opt/rocm:ro \
  -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so \
  fastforsage/fulcrum:latest devices
```

* печатает карту и версию HIP → вариант **A**, дальше нужен только `.hsaco` (§4.2);
* «GPU-путь выключен: …» с причиной → смотрим, на чём именно: нет файла
  библиотеки / нет символов HIP / ошибка `hipInit` (обычно «нет прав на
  `/dev/kfd`» или несовпадение версии с драйвером) → вариант **B** или **C**.

### 4.2 Если `hipInit` работает, а ядра нет

`.hsaco` собирается компилятором **той** ROCm, что будет его запускать. Два
пути, оба без установки ROCm на хост:

```bash
# (а) через готовый образ с ROCm — компилятор внутри, на хост ничего не ставим
docker run --rm \
  -v "$PWD/crates/fulcrum-runtime/kernels/hip:/src:ro" -v "$PWD/models:/out" \
  mixa3607/rocm-gfx906:10.1-complete \
  hipcc --genco -O3 --offload-arch=gfx906 -o /out/gemv_f32.hsaco /src/gemv_f32.hip

# (б) если hipcc есть на хосте
./scripts/build-hip.sh          # → target/hip/gemv_f32.hsaco
```

и примонтировать файл в контейнер (`-v $PWD/models:/models:ro`), указав
`FULCRUM_HSACO=/models/gemv_f32.hsaco` (или `--hsaco` в аргументах).

### 4.3 Если `hipInit` не работает: ROCm с архитектурой

Два способа получить ROCm, в которой есть gfx906, не трогая систему.

**(а) Вытащить ROCm из готового образа и смонтировать** — без пересборки нашего
образа, 2 минуты, работает с `fastforsage/fulcrum:latest`:

```bash
docker create --name rocm-src mixa3607/rocm-gfx906:10.1-complete
docker cp rocm-src:/opt/rocm /opt/rocm-gfx906     # ~5–10 ГБ один раз
docker rm rocm-src

docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  -v /opt/rocm-gfx906:/opt/rocm:ro \
  -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so \
  fastforsage/fulcrum:latest devices
```

Важно: ROCm с хоста почти всегда ссылается ещё и на библиотеки хост-дистрибутива
(`libfmt.so.12`, `libdrm.so.2`, …). В образе Debian их нет — движок скажет «нет
зависимости …», а не «не найдена». Именно поэтому вариант A — для проверки, а
рабочий путь — B (`--target gfx906`): там ROCm и её зависимости из одного образа.

`docker cp` копирует симлинки как есть — если внутри образа `libamdhip64.so`
указывает на абсолютный путь вида `/opt/rocm/lib/libamdhip64.so.7`, после
копирования в `/opt/rocm-gfx906` он станет битым (`devices` так и скажет:
«битый симлинк: цель отсутствует»). Проверка и лечение:

```bash
ls -l /opt/rocm-gfx906/lib/libamdhip64.so*     # цель должна существовать
```

**(б) Собрать наш образ поверх ROCm-образа** — всё внутри, на хосте не нужно
ничего, кроме docker:

```bash
docker build --target gfx906 -t fulcrum:gfx906 .
# другой базой: --build-arg ROCM_BASE=rocm/dev-ubuntu-22.04
```

В этом образе ROCm уже внутри, ядро `gemv_f32.hsaco` собирается hipcc'ом *этой*
ROCm на этапе сборки (в `/usr/local/lib/fulcrum/`), `FULCRUM_HIP_LIB`,
`FULCRUM_HSACO`, `LD_LIBRARY_PATH` и `HOME=/tmp` прописаны — стек становится
короче: [`docker-compose.gfx906.yml`](../docker-compose.gfx906.yml).

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  fulcrum:gfx906 devices        # ROCm и ядро внутри, /opt/rocm монтировать не надо
```

### 4.4 Сводка

| Вариант | Когда выбирать | Цена | Как |
|---|---|---|---|
| **A. ROCm с хоста** | `devices` в контейнере видит карту | 1 команда | `-v /opt/rocm:/opt/rocm:ro -e FULCRUM_HIP_LIB=…` |
| **A′. ROCm из чужого образа, скопированная на хост** | хостовый ROCm не инициализирует карту, а рабочий есть в образе | 2 минуты, +5–10 ГБ на диске | `docker cp` из §4.3(а), дальше как A |
| **B. Свой образ с ROCm** (`--target gfx906`) | хочется самодостаточно и воспроизводимо | одна сборка (~5–10 мин) | `docker build --target gfx906 -t fulcrum:gfx906 .` |
| **C. ext на произвольной базе** (`--target ext`) | есть другой образ с ROCm, ядро собираете сами | одна сборка | `--build-arg RUNTIME_BASE=…` |
| **D. Без ROCm** | карты нет / не нужна | 0 | не задавать `--backend hip`; `--backend auto` откатится на CPU |

Почему в `runtime` (и в `latest`) ROCm нет: `libamdhip64.so` сверяет версию
драйвера `amdgpu` в ядре, и «своя» ROCm из образа чаще всего с хостом не
сходится. В `gfx906`-образе это осознанный размен: версия фиксирована, зато
воспроизводимо и не зависит от того, что стоит на хосте.

Проверить, что видит движок, можно и без карты: `fulcrum devices` печатает,
какую библиотеку нашёл, её версию и список устройств (или честное «GPU-путь
выключен» с причиной).

---

## 4а. GPU на реальном железе (MI50/gfx906)

### Первое, что стоит запустить: `doctor`

```bash
docker compose --env-file .env.gfx906 -f docker-compose.gfx906.yml exec fulcrum fulcrum doctor
```

Печатает по строке на проверку — ✅/⚠️/❌ и рецепт:

```
✅ модели     /models: 3 файл(ов), 17.2 ГиБ · qwen3.gguf (17.1 ГиБ)
✅ GPU        card0: 0.5 ГиБ, card1: 16.0 ГиБ (выбрана card1) · 39 °C
✅ devices    /dev/kfd открывается, renderD128
✅ HIP        libamdhip64 10.1 · AMD Instinct MI50 (16.0 ГиБ)
⚠️ hsaco      /usr/local/lib/fulcrum/gemv_f32.hsaco: No such file or directory
             └─ соберите ядро: `./scripts/build-hip.sh` и задайте FULCRUM_HSACO
✅ mlock      лимит без лимита, 1 МиБ фиксируется
✅ RAM        11.2 ГиБ свободно из 30.4 ГиБ, своп 0.0/29.0 ГиБ
```

`--json` — то же машинно-читаемо. Код возврата 1, если есть хоть один ❌.

### Короткий путь: одна команда

```bash
cd ~/fulcrum && git pull
./scripts/gfx906-up.sh                    # собрать образ и поднять монитор
./scripts/gfx906-up.sh --model ./models/qwen3-30b-a3b-q4_k_m.gguf --vram-mb 12288
```

Скрипт сам: проверяет `docker`, `/dev/kfd`, `/dev/dri`; выясняет gid групп
`video`/`render` и пишет `.env.gfx906`; собирает `fulcrum:gfx906` (если образа
ещё нет); прогоняет `devices` (HIP должен увидеть MI50); поднимает
`docker-compose.gfx906.yml` и печатает адрес.

Первый экран страницы (`http://хост:8090/`) — **куда подключаться**: base URL
`…/v1` (берётся из `Host` запроса), id модели, поле ключа (`FULCRUM_API_KEY`,
по умолчанию «не требуется») с кнопками «скопировать» и готовые сниппеты
cURL / Python / JavaScript. Кнопка «Проверить подключение» дёргает `/v1/models`
и показывает, что ответил сервер.

Модель больше не обязана быть при старте: на вкладке **«модель»** её можно
загрузить и выгрузить (ctx, бэкенд `cpu`/`hip`/`auto`, потоки, бюджет VRAM), а
вкладки **«бенчмарк»** и **«журнал»** дают замер ток/с и тот же текст, что
`docker logs`. API: `POST /api/model/load?file=…`, `POST /api/model/unload`,
`GET /api/bench?n=128`, `GET /api/log?since=N`.

Первый запуск **без** `--model` — это монитор с вкладкой «анализ модели»: там виден
список `*.gguf` из смонтированного каталога, раскладка по VRAM/RAM и оценка
ток/с по одной только шапке файла. Отсюда и берётся `--vram-mb` (свободная
VRAM минус ~1 ГиБ на резерв).

Вручную то же самое:

```bash
cd ~/fulcrum
docker build --target gfx906 -t fulcrum:gfx906 .
{ echo "VIDEO_GID=$(getent group video | cut -d: -f3)"; \
  echo "RENDER_GID=$(getent group render | cut -d: -f3)"; } > .env.gfx906
echo "MODEL_FILE=qwen3-30b-a3b-q4_k_m.gguf" >> .env.gfx906
docker compose --env-file .env.gfx906 -f docker-compose.gfx906.yml up -d
```

Если `getent group render` ничего не вернул — это нормально, в compose
подставится 109. Если `permission denied` на `/dev/kfd` — образ работает от
`USER 10001`, добавьте в сервис `user: "0:0"`.

### Что нужно на хосте

1. Драйвер `amdgpu` и работающая ROCm (`rocminfo` видит карту, `hipcc` есть).
2. Права на `/dev/kfd` и `/dev/dri` (обычно группа `video`/`render`).
3. Собранное ядро `gemv` под вашу карту — **на хосте**, не в контейнере:

```bash
./scripts/build-hip.sh                     # → target/hip/gemv_f32.hsaco
cp target/hip/gemv_f32.hsaco models/
```

Запуск:

```bash
docker run --rm -p 8090:8090 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -v /opt/rocm:/opt/rocm:ro \
  -v /sys/class/drm:/sys/class/drm:ro \
  -v "$PWD/models:/models:ro" \
  -e FULCRUM_MODEL=/models/model-f32.gguf \
  -e FULCRUM_BACKEND=hip \
  -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so \
  -e FULCRUM_HSACO=/models/gemv_f32.hsaco \
  -e FULCRUM_VRAM_MB=8192 \
  -e HOME=/tmp \
  fulcrum:0.1.0-e5
```

Если ROCm на хосте нет и вы собираете вариант B (всё внутри образа):

```bash
docker build --target ext \
  --build-arg RUNTIME_BASE=rocm/dev-ubuntu-22.04 \
  -t fulcrum:gpu .
# база должна быть glibc-based (ubuntu/debian/rocm); у alpine другая libc
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  -v "$PWD/models:/models:ro" -e FULCRUM_MODEL=/models/model.gguf \
  -e FULCRUM_BACKEND=hip -e FULCRUM_HSACO=/models/gemv_f32.hsaco fulcrum:gpu
```

Через compose — то же самое одной строкой:

```bash
FULCRUM_MODEL=/models/model-f32.gguf \
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

Почему ROCm монтируется, а не ставится в образ: `libamdhip64.so` проверяет версию
драйвера и ядра `amdgpu`, и своя копия ROCm в образе чаще всего расходится с
хостом. Движку достаточно, чтобы библиотека была видна и её зависимости были
внутри (они там есть, см. §1). `HOME=/tmp` нужен потому, что ROCm пишет кэш ядер
в домашний каталог, а `read_only` rootfs его не даст.

**Важно про кванты на GPU.** GPU-путь сейчас принимает `F32` и квантованные
матрицы (Q2_K/Q4_K/Q5_K/IQ2_XXS/F16/BF16) — деквант идёт на CPU, ядро считает
плотный f32. Модель с неподдержанным форматом отвергается при загрузке с именем
тензора, а не считается молча в NaN.

**Честно:** в песочнице, где готовился образ, карты нет (нет ни `/dev/kfd`, ни
ROCm), поэтому GPU-путь проверен только на поддельной `libamdhip64.so`. В образе
проверено ровно то, что нужно для GPU и что можно проверить без карты: `dlopen`
работает (см. `devices` в §6). Числа ток/с на вашей карте — это первый замер,
которого у проекта ещё не было; запишите их в `docs/PLAN.md`/`docs/HIP.md §8`.

---

## 5. Собрать образ самому

> Сборка идёт и на старом docker без buildx (legacy-билдер): в Dockerfile нет
> ни одной BuildKit-фичи (`RUN --mount=type=cache` убран — именно он валил
> сборку с «the --mount option requires BuildKit»). Внешних зависимостей у
> проекта нет, поэтому `cargo build` внутри образа не ходит в сеть.

Двумя способами — с докером и без.

**С докером (обычный путь, нужен демон и сеть):**

```bash
./scripts/build-image.sh --tag fulcrum:0.1.0-e5 --save --check
#   --save    → fulcrum-0.1.0-e5-image.tar.gz + .sha256
#   --check   → smoke: /health, /api/stats, страница, dlopen-путь, отказ на битом пути
#   --target tiny → alpine-вариант без GPU
```

**Без докера** (песочница, CI без Docker-in-Docker, машина без прав):

```bash
cargo build --release --locked
./scripts/mkimage.py --tag fulcrum:0.1.0-e5 --out fulcrum-0.1.0-e5-image.tar.gz
# скрипт печатает sha256 и раскладку слоя; --list показывает содержимое
```

`mkimage.py` кладёт в слой тот же rootfs, что и `--target runtime` (бинарь +
библиотеки из `ldd` + зависимости для `dlopen` ROCm), и пакует его по
спецификации `docker save`. Разница с `docker build`: нет apt-пакетов сверх
перечисленных, поэтому **если на вашем хосте ROCm требует `libdrm.so.2`, а в
слое его нет — соберите образ через `docker build`** (там `libdrm2` ставится
явно) или смонтируйте библиотеку с хоста (§7).

---

## 6. Чек-лист приёмки после развёртывания

Прогоняйте по порядку: каждая строка ловит свой класс поломок.

```bash
C=fulcrum-$RANDOM
docker run -d --name $C -p 8090:8090 -v "$PWD/models:/models:ro" \
  -e FULCRUM_MODEL=/models/tinyllama-1.1b.Q4_K_M.gguf fulcrum:0.1.0-e5

# 1) контейнер живой и healthcheck зелёный (сам себе, без shell)
docker exec $C /usr/local/bin/fulcrum health          # HTTP/1.1 200 OK, exit 0
sleep 35 && docker inspect -f '{{.State.Health.Status}}' $C   # healthy

# 2) версия и команды на месте
docker exec $C fulcrum --help | head -3

# 3) API отвечает и модель видна
curl -s localhost:8090/v1/models
curl -s -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":8,"temperature":0}'

# 4) детерминизм: два одинаковых запроса дают один текст
A=$(curl -s -X POST localhost:8090/v1/completions -d '{"prompt":"Hello","max_tokens":8,"temperature":0}')
B=$(curl -s -X POST localhost:8090/v1/completions -d '{"prompt":"Hello","max_tokens":8,"temperature":0}')
[ "$A" = "$B" ] && echo "детерминизм ok"

# 5) поток: кадр на токен и [DONE]
curl -N -s -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":8,"stream":true}' | tail -2

# 6) скорость (ток/с последнего запроса) и потоки
curl -s localhost:8090/api/stats | tr ',' '\n' | grep -E 'model|tokens_per_sec|threads'

# 7) GPU: видит ли движок библиотеку и карту (в образе — dlopen)
docker run --rm -v /opt/rocm:/opt/rocm:ro --device=/dev/kfd --device=/dev/dri \
  -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so fulcrum:0.1.0-e5 devices

# 8) качество: PPL на фиксированном тексте (число должно совпасть с записанным)
printf 'The quick brown fox jumps over the lazy dog.\n' | \
  docker exec -i $C fulcrum ppl /models/tinyllama-1.1b.Q4_K_M.gguf @/dev/stdin
```

Ожидаемые числа для контроля (CPU, 2 ядра, TinyLlama 1.1B IQ2_XXS):
`bench --size 2048` ≈ 4.7 мс / 1.8 Гфлоп/с; генерация ≈ **0.5 ток/с**; эталон
PPL на `tests/data/ppl-sample.txt` — **568.9945**. На другом железе числа
скорости будут другими — важно, что PPL совпадает, а `bench` растёт с потоками.

---

## 7. Если не работает

| Симптом | Причина | Что делать |
|---|---|---|
| `docker load`: `invalid tar header` / `unrecognized image format` | файл обрезан или это не `docker save`-архив | сверить `sha256sum -c fulcrum-*.sha256`; пересобрать `./scripts/build-image.sh --save` |
| `libamdhip64.so: cannot open shared object file` | не смонтирован `/opt/rocm` или не задан путь | `-v /opt/rocm:/opt/rocm:ro -e FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so` |
| `devices`: «libamdhip64.so не найдена», хотя `/opt/rocm` смонтирован | сообщение старое и скрывало причину; теперь движок печатает настоящий `dlerror` с подсказкой | пересоберите/обновите образ (`docker pull`) и повторите; если причина не ясна — `docker run --rm --entrypoint sh -v /opt/rocm:/opt/rocm:ro <образ> -c 'ls -l /opt/rocm/lib/libamdhip64*; ldd /opt/rocm/lib/libamdhip64.so.7 \| grep -i "not found"'` |
| «version `GLIBC_2.3x' not found» | ROCm собран под более новую glibc, чем в `runtime`-образе (Debian 12 = 2.36) | собрать образ на базе своей ROCm: `docker build --target gfx906 -t fulcrum:gfx906 .`, затем `docker-compose.gfx906.yml` |
| «libfmt.so.12: cannot open shared object file» (или другой `lib*` не из ROCm) | ROCm собрана под хост-дистрибутив и тянет его библиотеки; в образе Debian их нет. `ldd` **на хосте** этого не покажет — он видит хостовые пути | быстрый опыт: `ldd /opt/rocm/lib/libamdhip64.so.7 \| grep fmt` → смонтировать найденный файл (`-v /usr/lib64/libfmt.so.12:/usr/lib64/libfmt.so.12:ro`); надёжно: `docker build --target gfx906` |
| «libhsa-runtime64.so.1: cannot open shared object file» | у `libamdhip64.so` не находятся её собственные зависимости (`/opt/rocm/lib` не в путях загрузчика) | `-e LD_LIBRARY_PATH=/opt/rocm/lib` |
| `error while loading shared libraries: libdrm.so.2` | в минимальном слое нет `libdrm` (см. §5) | собрать через `docker build` (там `libdrm2`) или `-v /usr/lib/x86_64-linux-gnu/libdrm.so.2:/usr/lib/x86_64-linux-gnu/libdrm.so.2:ro` |
| `devices` печатает «GPU-путь выключен» даже с ROCm | образ собран как `tiny` (musl static) | взять цель `runtime` — статический бинарь не умеет `dlopen` |
| `hipErrorNoBinaryForGpu` / «ядро не найдено» | `.hsaco` собран под другую архитектуру | пересобрать `./scripts/build-hip.sh` на этой машине и смонтировать новый файл |
| контейнер `unhealthy`, но сервер отвечает | `FULCRUM_BIND`/порт не совпадает с `FULCRUM_HEALTH_URL` | задать `-e FULCRUM_HEALTH_URL=http://127.0.0.1:<порт>/health` |
| `503 модель не загружена` | не задан `FULCRUM_MODEL` (или файл не виден) | `-e FULCRUM_MODEL=/models/x.gguf`, проверить `-v "$PWD/models:/models:ro"` |
| на странице «Скачать модель» — «на сервере нет `curl`» (`503`) | образ собран на своей базе без curl (цель `ext`), либо базовый слой порезан | официальные образы (`runtime`, `tiny`, `gfx906`) ставят `curl` + `ca-certificates` сами; в свою базу — `apt-get install -y curl ca-certificates` (Debian/Ubuntu) или `apk add curl ca-certificates` (Alpine), затем пересобрать |
| страница пишет «`/models` пуст» / «нет ни одного `*.gguf`», хотя файлы на хосте есть | в контейнер смонтирован не тот каталог (или относительный `./models` развернулся не там) | смонтировать абсолютный хостовый путь: `-v /полный/путь/к/моделям:/models:rw`; в compose — `MODELS_DIR=/полный/путь`; проверить: `docker exec <имя> ls /models` |
| на странице «Скачать модель» — «каталог моделей только для чтения» (`409`) | `/models` смонтирован `:ro`, записать туда нельзя | заменить `:/models:ro` на `:/models:rw` и пересоздать контейнер (`docker compose up -d --force-recreate`); в compose-файлах уже `:rw` |
| на странице «нельзя писать в /models (Permission denied)» (`409`) | монтирование `:rw`, но uid контейнера (10001) ≠ владелец каталога на хосте | в compose уже `user: "${PUID:-1000}:${PGID:-1000}"`; если ваш uid не 1000 — `PUID=$(id -u) PGID=$(id -g) MODELS_DIR=/home/admin/models docker compose -f docker-compose.gfx906.yml up -d --force-recreate` |
| «не понимаю, пересобрался ли образ» | сравнивать нечего | в логе старта и на странице («Сборка») печатается хеш коммита: `Fulcrum 0.1.0+ef70027`; `fulcrum generate` печатает ту же отметку, если файл не прошёл контракт |
| `devices`: «libamdhip64.so не найдена» сразу после `docker compose up` | поднялся **голый** compose: образ `runtime` без ROCm, `/opt/rocm` в него не монтируется | на MI50/MI60: `docker compose -f docker-compose.gfx906.yml up -d` (ROCm в образе); с хостовой ROCm: `-f docker-compose.yml -f docker-compose.gpu.yml` |
| `generate`: «архитектура «qwen35moe» не поддерживается: нужен отдельный граф», хотя граф в коде есть | в контейнере остался прежний образ: `docker exec` запускает тот бинарь, что вшит в образ, а не то, что собрано на хосте | рядом с отказом печатается `сборка: <версия>+<хеш>` — сверьте с `git log -1`; пересобрать: `git pull && docker compose up -d --build` (или `./scripts/build-image.sh --tag fulcrum:dev`, затем пересоздать контейнер) |
| скачивание: «файла нет по этому имени или репозиторий требует токен» (`403`/`404`) | gated-репозиторий (Llama, Gemma) или опечатка в имени | принять согласие на huggingface.co, затем `-e HF_TOKEN=...` (или `hf auth login` внутри контейнера); имя — ровно `owner/name` |
| `Permission denied` на модели | файл недоступен uid 10001 | `chmod 644 models/*.gguf` или `--user $(id -u):$(id -g)` |
| `Permission denied` на `/dev/kfd` | нет прав на устройство | `--group-add video --group-add render`; проверить `ls -l /dev/kfd` |
| OOM-killer убивает контейнер | модель не влезает в RAM (mmap пока нет) | взять квант поменьше (`Q4_K` вместо `F16`), увеличить память |
| `read_only` + ROCm: «cannot create cache» | ROCm пишет в `$HOME` | `-e HOME=/tmp` и `--tmpfs /tmp` |
| очень медленно (<0.1 ток/с) | не заданы потоки / модель огромная для CPU | `-e FULCRUM_THREADS=$(nproc)`, проверить `bench` |

Если ничего не помогло — приложите к issue вывод `docker logs`, `fulcrum devices`
и `curl /api/stats`: этого обычно хватает, чтобы понять, на каком слое сломалось.

---

## 8. Что дальше

- Числа с вашей карты (ток/с, Гфлоп/с, VRAM) — в `docs/HIP.md §8`, это первый
  реальный замер проекта.
- Фьюзинг стадии 1 (QKV и gate+up одним запуском) — следующий шаг, он бит-в-бит
  и не требует нового эталона PPL: гипотеза H-30 в [ROADMAP.md](ROADMAP.md).
- KV-кэш по общему префиксу и очередь запросов — H-11/H-12: именно они
  превращают «API для одного» в «API для команды».
