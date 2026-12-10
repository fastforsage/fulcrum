# Fulcrum

[![build](https://github.com/fastforsage/fulcrum/actions/workflows/build.yml/badge.svg)](https://github.com/fastforsage/fulcrum/actions/workflows/build.yml)
[![docker](https://github.com/fastforsage/fulcrum/actions/workflows/docker.yml/badge.svg)](https://github.com/fastforsage/fulcrum/actions/workflows/docker.yml)
![tests](https://img.shields.io/badge/tests-341%20passing-brightgreen)
![rustc](https://img.shields.io/badge/rustc-1.73%2B-informational)
![deps](https://img.shields.io/badge/dependencies-0-success)
![license](https://img.shields.io/badge/license-MIT-blue)

**Собственный инференс-движок на Rust без единой внешней зависимости.**

- **Цель:** AMD `gfx906` (MI50 / MI60 / Radeon VII), 35B-модели в 2–5 битах.
- **Сейчас:** CPU-форвард реальных весов — TinyLlama 1.1B в IQ2_XXS (2.06 bpw,
  322 МБ) генерирует осмысленный текст; GGUF, SPM/BPE-токенизатор, деквант на лету,
  KV-cache, веб-монитор, Docker-образ. Плюс **MoE**: `qwen3moe` (Qwen3-30B-A3B
  и файнтюны) с маршрутизацией top-k, QK-нормами и `mmap` — см.
  [docs/MOE.md](docs/MOE.md); план раскладки на карте (кэш экспертов, префетч,
  CPU только для маршрутизации) — [docs/MOE-GPU.md](docs/MOE-GPU.md).
- **Дальше:** E4 — GPU/HIP-ядра gfx906 (`trait Backend`, `dlopen(libamdhip64.so)`).

Внешних библиотек и крейтов нет — только Rust std (`[dependencies]` пуст во всех
крейтах движка). Тестовый каркас `fulcrum-testkit` тоже без зависимостей и в
релиз не попадает. Лицензия MIT.

> **Статус (E4-а):** закрыты каркас, GGUF, CPU-ядра, Docker, **форвард по
> реальным весам** и **шов под GPU**: `--backend cpu|hip|auto`, HIP через
> `dlopen` (сборка без ROCm), `fulcrum devices`. GPU-ядро `gemv_f32` написано и
> проверено на поддельной `libamdhip64.so`, но **на реальной карте не
> запускалось** — чек-лист в [docs/HIP.md](docs/HIP.md). Дальше — E4-б/в
> (кванты и attention на GPU). Подробно — [docs/PLAN.md](docs/PLAN.md).

## Документация

Полный индекс — [docs/README.md](docs/README.md). Коротко:

| Документ | О чём |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | как устроен движок: крейты, путь токена, KV-cache, деквант на лету, точки расширения под GPU ([схема](docs/architecture.png)) |
| [docs/PLAN.md](docs/PLAN.md) | этапы E0–E5, роли (R1–R6), оценки, матрица ответственности, риски ([схема](docs/plan.png)) |
| [docs/HIP.md](docs/HIP.md) | GPU-путь: `dlopen`, контракт ядра, запуск на ROCm, чек-лист приёмки на железе |
| [docs/DEMO.md](docs/DEMO.md) | как поднять демо одной командой (Docker или локально) и что смотреть |
| [docs/DEPLOY.md](docs/DEPLOY.md) | как развернуть образ на реальном железе: модели, GPU/ROCm, чек-лист приёмки, если не работает |
| [docs/ROCM-STACK.md](docs/ROCM-STACK.md) | стек ROCm под gfx906: что мы берём из ROCm, почему не rocBLAS, TheRock против пересборки из исходников |
| [docs/MOE.md](docs/MOE.md) | MoE-модели (`qwen3moe`): маршрутизация, QK-нормы, память/скорость, что не поддержано |
| [docs/ROADMAP.md](docs/ROADMAP.md) | бэклог гипотез: «гипотеза → метрика → что опровергнет», статусы и очередь |
| [docs/TESTING.md](docs/TESTING.md) | пирамида тестов, карта «какой тест что ловит», работа с численными эталонами |
| [CONTRIBUTING.md](CONTRIBUTING.md) | ветки, коммиты, стиль, обязательные тесты, PR и ревью, релизы |
| [SECURITY.md](SECURITY.md) | модель угроз, как сообщить об уязвимости, сроки, hardening |
| [CHANGELOG.md](CHANGELOG.md) | что изменилось между версиями (Keep a Changelog) |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | нормы общения в проекте |

Коротко, как всё связано:

```
 fulcrum (cli)                          fulcrum-server (:8090)
   │  generate / logits / tensor           │ sysfs + /proc → HTML/JSON
   ▼                                       │ /v1/completions → SSE
 ┌────────────────────────────┐            │
 │ fulcrum-runtime            │◄───────────┘ (Engine::open: тот же forward,
 │  llama.rs  — реальные веса │                тот же сэмплер, те же числа)
 │  llama.rs  — реальные веса │
 │  backend.rs — Cpu/Hip      │
 └──────┬──────┬───────┬──────┘
        ▼      ▼       ▼
 fulcrum-  fulcrum-  fulcrum-tokenizer
 kernels    hip      SPM/BPE
  деквант  dlopen
        └──────┬───────┘
               ▼
         fulcrum-gguf  →  *.gguf
```

## Быстрый старт

**Посмотреть демо сразу** (модель скачивать не нужно — соберётся на месте):

```bash
./scripts/demo.sh          # Docker, а если его нет — локально; монитор на :8090
./scripts/demo.sh --stop   # остановить
```

Подробности, что видно на экране и как гонять `generate` в контейнере —
[docs/DEMO.md](docs/DEMO.md).

Дальше — сборка и установка одной командой из корня репозитория:

```bash
./install.sh            # поставит Rust (если нет) → соберёт → прогонит тесты
./install.sh --run      # то же + сразу поднимет веб-монитор на :8090
```

Скрипт идемпотентен: тулчейн ставится только если его нет, версия
проверяется на MSRV 1.73, сборка идёт с `--locked`.

| Опция | Что делает |
|---|---|
| `--debug` | debug-сборка (`target/debug/fulcrum`), компилируется быстрее |
| `--no-test` | пропустить `cargo test` |
| `--no-rustup` | не ставить Rust автоматически (только проверить) |
| `--check` | проверить окружение и выйти, ничего не собирая |
| `--run` | после сборки запустить монитор |
| `--bind ADDR` | адрес монитора, по умолчанию `0.0.0.0:8090` |
| `--install-bin` | скопировать бинарь в `~/.local/bin/fulcrum` |

## GPU (HIP, gfx906) — статус

| Что | Состояние |
|---|---|
| сборка без ROCm | работает, ROCm не нужен |
| `dlopen("libamdhip64.so")`, память, модули, запуск ядра | готово, покрыто тестами на заглушке |
| `gemv_f32` на gfx906 | написано (`kernels/hip/gemv_f32.hip`), **на железе не проверено** |
| квантованные веса (Q2_K/Q4_K/Q5_K/IQ2_XXS, F16/BF16) | работают: деквант на CPU → плотный f32 в VRAM, бюджет `--vram-mb` |
| `fulcrum bench`, приёмка одной командой | готово: `scripts/gpu-acceptance.sh` |
| attention и KV-cache в VRAM | не сделано (осознанно: <10 % FLOP, см. `docs/HIP.md` §7) |

Подробности, запуск и чек-лист приёмки на карте — [docs/HIP.md](docs/HIP.md).

## Требования

| Что | Нужно |
|---|---|
| Rust | stable **1.73+** (`rustc`, `cargo`) — [rustup](https://rustup.rs) ставит последний stable |
| ОС | Linux (монитору нужен `/sys` и `/proc`; само ядро кроссплатформенное) |
| GPU | не обязателен. Для монитора — amdgpu-драйвер (любая карта с `gpu_busy_percent`) |
| ROCm | **не нужен** до этапа E4 (там появится `dlopen(libamdhip64.so)`) |

Проверка тулчейна:

```bash
rustc --version   # rustc 1.73.0+
cargo --version
```

Нет — `./install.sh` поставит Rust сам (через rustup, профиль `minimal`).
Вручную:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

## Сборка

Проще всего — `./install.sh` (см. выше). Вручную, из корня репозитория:

```bash
cargo build --release --locked
```

Бинарник: `target/release/fulcrum`.

(Путь к `/target/` добавлен в `.gitignore` — артефакты в Git не попадают.)

## Запуск

```bash
BIN=target/release/fulcrum

# что за модель и что с ней будет на этой карте (шапка GGUF, веса не читаются):
# постоянная часть VRAM (плотные веса + KV + scratch), сколько экспертов влезет
# в HBM2, сколько уйдёт в RAM, вердикт и оценка ток/с по полосе памяти
$BIN inspect /models/ornith-35b-Q4_K.gguf --ctx 8192   # свободная VRAM из HIP, RAM из MemAvailable
$BIN inspect /models/ornith-35b-Q4_K.gguf --vram-mb 15360 --ram-mb 32000 --kv q8_0 --json
$BIN inspect /models/ornith-35b-Q4_K.gguf --tensors --metadata   # полный дамп шапки
$BIN inspect /models/ornith-35b-Q4_K.gguf --check   # загрузится ли: раскладка, форматы, MTP-тензоры
$BIN inspect /models/ornith-35b-Q4_K.gguf --layout  # как устроен файл: метаданные и шаблоны имён тензоров

# токенизация: тип словаря (SPM или BPE) определяется по файлу сам
$BIN tokenize /models/ornith-35b-Q4_K.gguf "Привет, мир"

# генерация (жадно; без --greedy — сэмплинг с температурой/top-k)
$BIN generate /models/tinyllama.gguf "Once upon a time" --n 32 --greedy
# --mlock фиксирует веса (у MoE — только экспертов) в RAM: иначе своп
$BIN generate /models/moe.gguf "Привет" --n 32 --mlock

# отладка: логиты по заданным token-id (сверка с эталоном) и деквант строки тензора
$BIN logits /models/tinyllama.gguf 1,9038,2501
$BIN tensor /models/tinyllama.gguf blk.0.attn_q.weight 0

# контроль качества: perplexity на фиксированном тексте
# (любая оптимизация обязана оставить это число прежним)
$BIN ppl /models/tinyllama.gguf @tests/data/ppl-sample.txt

# веб-монитор и HTTP-API (см. ниже) — порт по умолчанию 8090
$BIN serve                 # только монитор: метрики GPU/CPU, 0.0.0.0:8090
$BIN serve 0.0.0.0:9000    # свой порт
$BIN serve :8090 --model /models/tinyllama.gguf --threads 2 --ctx 128

# генерация по HTTP (OpenAI-совместимый минимум)
curl -s localhost:8090/v1/models
curl -s -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":32,"temperature":0}'
curl -N -X POST localhost:8090/v1/completions \
     -d '{"prompt":"Hello","max_tokens":32,"stream":true}'   # SSE

# GPU: что видит HIP (без ROCm честно скажет «GPU: нет»)
$BIN devices

# GPU-путь (нужны ROCm и собранные ядра — docs/HIP.md)
./scripts/build-hip.sh
$BIN generate /models/model-f32.gguf "Hello" --backend hip --hsaco target/hip/gemv_f32.hsaco
$BIN generate /models/model.gguf "Hello" --backend auto   # GPU → иначе CPU с объяснением

# замер: сколько Гфлоп/с даёт железо (и на CPU тоже)
$BIN bench --device cpu --size 2048
$BIN bench --device hip --hsaco target/hip/gemv_f32.hsaco

# вся приёмка GPU на карте одной командой
./scripts/gpu-acceptance.sh /models/model-f32.gguf
```

`--backend cpu` — дефолт (CPU-эталон, работает всегда). `hip` без карты — exit 1
с причиной; `auto` — откат на CPU с предупреждением. GPU пока умеет только
`F32`-веса: модель с квантами отвергается при загрузке с именем тензора, а не
считается молча в NaN.

## Токенизаторы

Тип словаря берётся из `tokenizer.ggml.model`, выбирать руками нечего:

| Словарь | Кто так устроен | Как считается |
|---|---|---|
| `llama` / `spm` | Llama-2, Mistral, TinyLlama, Saiga | пробел → `▁`, жадный longest-match, `<0xXX>`-фолбэк |
| `gpt2` (BPE) | Qwen2/3/3.5, Llama-3, Gemma-подобные, код-модели | байтовый алфавит GPT-2, мержи по рангам, пре-токенизация из `tokenizer.ggml.pre` |

Пре-токенизаторы (`tokenizer.ggml.pre`) поддержаны для `gpt-2`, `mpt`,
`llama3`/`llama-bpe`, `qwen2`/`deepseek-r1-qwen`/`stablelm2`, `qwen35`/`qwen4`,
`starcoder`/`refact`/`command-r`. Незнакомый `pre` не роняет загрузку — берётся
GPT-2-раскладка (расходится только на редких сочетаниях цифр и пробелов);
`falcon`, `deepseek-coder` и SPM-в-BPE (`gemma4`) пока приближённо.

Точность проверяется не на глаз: `crates/fulcrum-tokenizer/tests/bpe_parity.rs`
сверяет id с `llama_tokenize` из llama.cpp на четырёх словарях, а
`docs/tools/make_bpe_fixture.py` + `docs/tools/tokref.c` показывают, как такой
эталон снимается с настоящего llama.cpp.

## Поддержка квантов

Сейчас читаются и деквантируются на лету (CPU, f32-аккумулятор):

| Тип | Байт на 256 весов | Где встречается |
|---|---|---|
| `F32`, `F16`, `BF16` | — | нормы, эмбеддинги в f32/bf16-моделях |
| `Q2_K` | 84 | `token_embd`, `ffn_down` в 2-битных моделях |
| `Q4_K` | 144 | `attn_v`, часть матриц 4-битных моделей |
| `Q5_K` | 176 | `output.weight` в 2-битных смешанных моделях |
| `Q6_K` | 210 | `output.weight` и часть `ffn_down` в `Q4_K_M`/`Q5_K_M` |
| `IQ2_XXS` | 66 | `attn_q/k`, `ffn_gate/up` в i-quant моделях |
| `Q3_K`, `Q8_K`, `Q8_0` | 110 / 292 / 34 | плотные слои `Q3_K_M`, `Q8_0`-модели |
| `IQ4_NL` | 18 Б на 32 | 4-битные «нелинейные» модели (`*_IQ4_NL.gguf`) |
| `IQ4_XS` | 136 | смеси `UD-*`, `Q4_K_XL` с i-квантованными экспертами |

`IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ1_M`, `IQ2_S` пока не подключены — на таких
файлах `inspect` перечислит их поимённо, а `generate`/`logits` вернут ошибку.
Какие именно форматы в конкретном файле — `fulcrum inspect FILE --check`.

Проверка корректности (методика E3-г): деквант каждой строки сверяется
побайтово с `ggml` из llama.cpp (`dequantize_row_*`), а логиты — с
`llama.cpp` на той же модели. На F32-модели расхождение ≤1e-4 (различия
только от порядка суммирования), на квантованной — порядка 1e-3…1e-1,
потому что llama.cpp квантует *активации* в Q8_K в квантованном matmul;
у нас активации всегда f32 (точнее, но не побитово совпадает).

Скорость CPU-эталона: **0.52 ток/с на 2 ядрах** для TinyLlama 1.1B IQ2_XXS
(≈2.2 Гфлоп на токен) против 0.28 на одном потоке. GEMV распараллелен по
строкам (`--threads N`, по умолчанию — все ядра, `FULCRUM_THREADS`), порядок
суммирования внутри строки от этого не меняется, поэтому логиты и PPL при 1 и N
потоках совпадают **побитово** (тесты `threads_do_not_change_numbers`,
`threads_more_than_rows_is_fine`). `fulcrum bench --size 2048`: 9.118 мс /
0.9 Гфлоп/с → 4.742 мс / 1.8 Гфлоп/с. Дальше — SIMD и фьюзинг, бэклог гипотез
с метриками: [docs/ROADMAP.md](docs/ROADMAP.md).

## Веб-монитор

`fulcrum serve` → **`http://<хост>:8090/`** — одна лёгкая страница (свой
HTML/CSS/JS, без CDN) и пять экранов: **подключение**, **модель**,
**бенчмарк**, **журнал**, **анализ модели**.

Первый экран отвечает на вопрос, который раньше приходилось выяснять
опытом: **куда подключаться и какой ключ**.

| Поле | Откуда берётся |
|---|---|
| Адрес (base URL) | `http://<Host из запроса>/v1` — тот же, по которому открыта страница |
| Модель | id из загруженной модели; без `--model` — «сервер без модели» |
| API-ключ | `FULCRUM_API_KEY`; если не задан — «не требуется, можно любое слово» |

Ниже — готовые сниппеты **cURL / Python / JavaScript** с уже подставленными
адресом, моделью и ключом, кнопка «скопировать» у каждого поля и кнопка
«Проверить подключение» (дёргает `/v1/models` и говорит, что ответил сервер).
Метрики — плитками: GPU, температура, мощность, VRAM, CPU, RAM, swap, ток/с.

### Модель, бенчмарк и журнал

| Вкладка | Что делает |
|---|---|
| **модель** | выбрать `.gguf` из каталога, задать ctx / бэкенд (`cpu`/`hip`/`auto`) / потоки / бюджет VRAM — и **загрузить**; рядом **выгрузить**. Перезапуск контейнера не нужен: новые запросы идут на новой модели, начатые дорабатывают на прежней |
| **бенчмарк** | честный замер на загруженной модели: **скорость ответа** (ток/с после первого токена), **время до первого токена** (обработка промпта), ток/с на промпте, сколько токенов и почему остановились |
| **журнал** | тот же текст, что `docker logs`: загрузка и выгрузка модели, «готово за N мс», запросы (промпт/ответ/ток-с), замеры, ошибки; автопрокрутка, пауза, очистка экрана |

Загрузка синхронная: 26-гигабайтный файл читается с диска секундами, и ответ
сразу говорит, что получилось (`{"ok":true,"model":{…},"seconds":…}`) или
почему нет (битый файл, чужая раскладка, нет `.hsaco`).

| Плитка | Источник |
|---|---|
| GPU load / temp / power | sysfs amdgpu: `gpu_busy_percent`, hwmon `temp1_input`, `power1_average` |
| VRAM used/total | `mem_info_vram_used` / `mem_info_vram_total` — **с дискретной карты**, не с iGPU |
| CPU load | `/proc/loadavg` (1 min) |
| RAM | `/proc/meminfo` (MemTotal − MemAvailable) |
| Uptime | `/proc/uptime` |

### Вкладка «анализ»

То же, что `fulcrum inspect`, но в браузере: выбираете `.gguf` из каталога
(`FULCRUM_MODELS_DIR`, по умолчанию `/models`), контекст, `kv`, бюджеты
VRAM/RAM — и получаете раскладку (что в VRAM, что в RAM), оценку ток/с и
список «что даст больше всего». Читается **только шапка** файла, поэтому
24-гигабайтная модель анализируется мгновенно и без загрузки весов;
чужая архитектура честно помечается «движок не умеет», незнакомое имя с нашей
раскладкой — жёлтой заметкой.

| Метод и путь | Что отдаёт |
|---|---|
| `GET /api/models` | `{"dir":"/models","models":[{"name":"a.gguf","bytes":123}]}` (только `.gguf`, по размеру) |
| `GET /api/plan?file=a.gguf&ctx=8192&kv=q8_0&vram_mb=14336&ram_mb=24000` | план в JSON; пустые `vram_mb`/`ram_mb` → свободная память машины |

Имя файла — только базовое (`../` и подкаталоги отвергаются с 400).

JSON API — `GET /api/stats`, health — `GET /health`, адрес для клиентов —
`GET /api/info` (`{"api_base":"…/v1","model":…,"key_required":false,…}`). Если сервер запущен с
моделью, в `/api/stats` появляется блок `model` (id, бэкенд, потоки, ctx,
ток/с последнего запроса), а на странице — форма генерации.

## HTTP-API генерации

`fulcrum serve [bind] --model model.gguf [--backend cpu|hip|auto] [--threads N]
[--ctx N] [--hsaco FILE] [--vram-mb N]` — тот же сервер плюс модель в памяти.
Без `--model` он остаётся монитором, а `/v1/*` отвечают **503** с подсказкой,
чем это лечится (никаких паник и полуживых потоков).

| Метод и путь | Что отдаёт |
|---|---|
| `GET /v1/models` | `{"object":"list","data":[{"id":"tinyllama",…}]}` |
| `POST /v1/completions` | JSON с `choices[0].text` и `usage`; `"stream":true` → SSE |
| `GET /api/generate?prompt=…&n=…&temp=…&stream=1` | то же, но параметрами в строке; без `stream` — `text/plain` |
| `GET /api/stats` | метрики GPU/CPU + блок `model` |
| `GET /health` | `{"ok":true}` |
| `GET /api/info` | `{"base_url","api_base","model","loaded","key_required","key_hint","endpoints"}` |
| `POST /api/model/load?file=a.gguf&ctx=4096&backend=cpu&threads=8&vram_mb=8192` | загрузить модель из каталога: `{"ok":true,"model":{…},"seconds":…}` или 400 с причиной |
| `POST /api/model/unload` | выгрузить: `{"ok":true,"unloaded":true,"model":null}` |
| `GET /api/model` | текущая модель и каталог: `{"model":{…},"dir":"/models"}` (`null`, если не загружена) |
| `GET /api/bench?n=128&prompt=Hello` | замер: `{"tokens_per_sec","ttft_ms","prompt_tokens_per_sec","tokens","elapsed_ms",…}`; без модели — 503 |
| `GET /api/log?since=N` | `{"next":N,"lines":[…]}` — только новые строки журнала (кольцевой буфер на 500) |
| `GET /api/selftest` | сервер сам дёргает свой `/v1/models` (с ключом из окружения): `{"ok":true,"status":200,"model":…,"key_ok":true}` |

### Ключ доступа

По умолчанию ключ не проверяется: сервис локальный, и лишний барьер только
мешает. Нужен ключ — задайте `FULCRUM_API_KEY` (в compose он пробрасывается
одноимённой переменной окружения):

```bash
FULCRUM_API_KEY=sk-fulcrum-1 fulcrum serve :8090 --model /models/m.gguf
curl -s localhost:8090/v1/models -H "Authorization: Bearer sk-fulcrum-1"
```

Тогда `/v1/*` без ключа отвечают **401** в формате OpenAI (`invalid_api_key`),
принимаются `Authorization: Bearer …`, `Authorization: …` и `x-api-key: …`.
Страница монитора при этом открыта (это локальная диагностика), а ключ в ней
показывается **маской** (`sk-…-1`), не целиком.

Параметры `POST /v1/completions`: `prompt`, `max_tokens` (1…4096, по умолчанию
64), `temperature` (`0` = argmax, детерминированно), `seed`, `stream`.

```bash
# поток: по одному кадру на токен и финальный [DONE]
curl -N -X POST localhost:8090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":8,"temperature":0,"stream":true}'
# data: {"object":"text_completion","choices":[{"text":" Hello","index":0,"finish_reason":null}]}
# ...
# data: {"object":"text_completion","choices":[{"text":"","index":0,"finish_reason":"length"}],"usage":{…}}
# data: [DONE]
```

Свойства, которые проверены тестами (`crates/fulcrum-server/tests/api.rs`):

* `temperature:0` даёт **тот же текст**, что `fulcrum generate --greedy`: HTTP
  не добавляет ни одного лишнего преобразования;
* поток и обычный ответ склеиваются в один и тот же текст (не теряют и не
  дублируют куски);
* **отмена**: клиент закрыл соединение → генерация останавливается на
  следующем токене (`finish_reason:"cancelled"`), а не догорает в пустоту.
  Проверено и вручную: оборванный поток из 20 токенов освобождает модель сразу,
  следующий запрос ждёт секунды, а не десятки секунд;
* промпт длиннее `ctx` → честный **400** с числами, а не молчаливая обрезка;
* пустой запрос/мусор в строке запроса по-прежнему отдаёт страницу — сервер
  не рвёт соединение молча.

Чего пока **нет** (и это записано гипотезами в [ROADMAP.md](docs/ROADMAP.md)):
keep-alive и `chunked`, переиспользование KV-кэша по общему префиксу, очередь
запросов вместо мьютекса, батчинг, аутентификация. Ограничения прототипа:
одна модель на процесс, один запрос за раз (мьютекс вокруг модели), тело
запроса до 1 МиБ.

Если GPU-карточка показывает «нет данных»:

```bash
cat /sys/class/drm/card0/device/gpu_busy_percent   # должен печатать число
# cardN подбирается автоматически (card0, card1, … без card0-eDP-1)
```

## Docker

Образ: **`fastforsage/fulcrum`**. Две цели сборки, и разница между ними не в
размере, а в возможностях:

| Цель | База | Размер | GPU (`--backend hip`) |
|---|---|---|---|
| `runtime` (по умолчанию) | Debian 12, glibc, **динамическая** линковка | ≈ 90 МБ | ✅ `dlopen(libamdhip64.so)` работает |
| `tiny` | `alpine:3.21`, статический musl | ≈ 9 МБ | ❌ статический бинарь не умеет `dlopen` |
| `ext` | **ваш** образ (`--build-arg RUNTIME_BASE=…`), например с ROCm внутри | зависит от базы | ✅ если база glibc |
| `gfx906` | `ROCM_BASE` (по умолчанию `mixa3607/rocm-gfx906:10.1-complete`) или **свой ROCm из исходников** (`--rocm-from-source`), `.hsaco` собирается внутри | ≈ база + 6 МБ | ✅ ROCm и ядро внутри |

Раньше образ собирался только статическим — и тогда GPU-путь молча выключался
(библиотеку ROCm статический бинарь не загружает в принципе). Теперь по
умолчанию динамический образ, а `tiny` остаётся для «просто монитор» на слабом
железе.

**ROCm: хотим, но в рантайме.** Движок не линкуется с ROCm, а грузит
`libamdhip64.so` через `dlopen`, поэтому по умолчанию ROCm монтируется с хоста
(`-v /opt/rocm:/opt/rocm:ro`) — версия всегда совпадает с драйвером. Если на
хосте её нет, соберите самодостаточный образ поверх базы с ROCm:
`docker build --target gfx906 -t fulcrum:gfx906 .`
Подробнее — [docs/DEPLOY.md §4](docs/DEPLOY.md#4-rocm-хотим-её-или-нет).

Для gfx906 это не роскошь: свежие ROCm собраны без кернелов под MI50, и
хостовый `/opt/rocm` может не инициализировать карту. Нашему движку, впрочем,
rocBLAS/Tensile не нужны — только `hipInit` и собственное ядро, собранное
`--offload-arch=gfx906` (движок грузит его через HIP runtime).

**Свой ROCm из исходников, без чужого образа.** Готовая база `mixa3607/…` — это
~15 ГБ чужой сборки ROCm, из которой нам нужны три библиотеки и компилятор.
Есть своя сборка ровно того, что потребляет движок (`libamdhip64`,
`libhsa-runtime64`, `libamd_comgr`, `amdclang++` с gfx906) — ~1.5–2 ГБ:

```bash
./scripts/build-rocm-src.sh --check         # теги и план, без сборки
./scripts/build-rocm-src.sh                # собрать фундамент (LLVM — часы)
./scripts/gfx906-up.sh --rocm-from-source  # fulcrum поверх своего ROCm
```

Подробности и стоимость — [docs/ROCM-STACK.md §10](docs/ROCM-STACK.md#10-своя-сборка-из-исходников-сделано-dockerrocm-hip-srcdockerfile).

**Загрузка моделей — с диагнозом, а не «нет embedding_length».** Файл
проверяется по контракту до чтения весов: обязательные ключи, умолчания
(`context_length`, `rope.freq_base`, `head_count_kv`), тензоры, форматы. В ответ
и в журнал попадает **весь** список того, чего не хватает, с пояснением, зачем
это нужно:

```bash
fulcrum inspect model.gguf --check        # параметры + тензоры + вердикт
fulcrum inspect model.gguf --check --json # missing_params для скриптов
```

Что именно требуется от GGUF и какие модели скачать для проверки —
[MODELS.md](docs/MODELS.md).

**Скачать модель — из веб-страницы, с прогресс-баром.** На вкладке «модель»
лежит тот же список, что в [MODELS.md](docs/MODELS.md): размер, назначение,
«нужен токен». Кнопка «Скачать» тянет файл с `huggingface.co` в `FULCRUM_MODELS_DIR`
(`/models`), показывает проценты, скорость и остаток; отмена убирает `.part`,
готовый файл проверяется на магию `GGUF` и сразу появляется в списке моделей.
Свой репозиторий — `owner/name` и (необязательно) имя файла: без имени файл
подбирается по списку (`Q4_K_M` → `Q4_K_S` → `Q5_K_M` → `Q8_0`, IQ-кванты не
берём). Каталог в контейнере должен быть `:rw` (иначе — подсказка заменить
`:ro`), для gated-моделей нужен токен: `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` в
окружении или `hf auth login` в контейнере (`~/.cache/huggingface/token`).
Токен передаётся `curl` через временный конфиг с правами `0600`, в argv его нет.
`curl` и `ca-certificates` есть во всех официальных образах (`runtime`, `tiny`,
`gfx906`); если собираете `ext` на своей базе — поставьте их туда сами.

Модель в образ не входит — её монтируют: без `FULCRUM_MODEL` контейнер остаётся
монитором, с ним поднимается и HTTP-API.

```bash
# из файла (без Docker Hub): docker save | gzip → docker load
docker load -i fulcrum-0.1.0-e5-image.tar.gz

# GPU-only стенд: без HIP сервер не поднимется (в образе gfx906 это уже включено)
#   -e FULCRUM_REQUIRE_GPU=1
# запуск готового образа (sysfs нужен для метрик GPU, без него gpu=null)
# слева — путь НА ХОСТЕ, где лежат .gguf (он может быть любым: /home/admin/models, /data/llm…)
docker run -d --name fulcrum -p 8090:8090 \
  -v /sys/class/drm:/sys/class/drm:ro \
  -v "/home/admin/models:/models:rw" \
  -e FULCRUM_MODEL=/models/model.gguf \
  fulcrum:0.1.0-e5

# имя контейнера: у голого compose — fulcrum-demo (FULCRUM_NAME=fulcrum вернёт
# короткое), у gfx906 — fulcrum (CONTAINER_NAME=…). `docker exec <имя> …` идёт по
# имени контейнера, `docker compose exec fulcrum …` — по имени сервиса (не зависит
# от имени контейнера, так надёжнее в скриптах).
#
# ВАЖНО: голый `docker compose up` поднимает образ БЕЗ ROCm — GPU там нет.
# На MI50/MI60 запускайте gfx906-стек (ROCm в образе, контейнер `fulcrum`):
#   docker build --target gfx906 -t fulcrum:gfx906 .
#   docker compose -f docker-compose.gfx906.yml up -d
# или оверлей с ROCm с хоста (образ runtime):
#   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

# или через compose (read_only rootfs, tmpfs /tmp, healthcheck);
# MODELS_DIR — хостовый каталог с .gguf; по умолчанию ./models рядом с compose-файлом,
# поэтому «в /models 2 файла, но ни одного .gguf» = смонтирован не тот каталог.
# Образец всех переменных: cp .env.example .env
MODELS_DIR=/home/admin/models FULCRUM_MODEL=/models/model.gguf docker compose up -d
docker compose up -d --build     # собрать локально
FULCRUM_PORT=9000 docker compose up -d   # другой внешний порт

# GPU: ROCm с хоста, ядро собрано на хосте (подробно — docs/DEPLOY.md)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

# сборка вручную (нужен демон docker)
./scripts/build-image.sh --tag fulcrum:dev --save --check
./scripts/gfx906-up.sh --model ./models/qwen3.gguf   # MI50: образ + compose + проверки

# сборка БЕЗ docker (песочница, CI без Docker-in-Docker) — тот же формат
cargo build --release --locked && ./scripts/mkimage.py --tag fulcrum:dev
```

`HEALTHCHECK` — это `fulcrum health` (встроенная команда: GET на `/health` и код
возврата), поэтому ни `curl`, ни busybox в образе не нужны.

Модели монтируются в `/models` (WORKDIR образа), дальше — как обычно:

```bash
docker run --rm -v "$PWD/models:/models:ro" fastforsage/fulcrum:dev \
  inspect /models/model.gguf
docker run --rm -v "$PWD/models:/models:ro" fastforsage/fulcrum:dev \
  generate /models/model.gguf "Once upon a time" --n 32
```

Теги (`.github/workflows/docker.yml`):

| Тег | Что | Когда |
|---|---|---|
| `latest`, `0.1.0` | цель `runtime` (Debian 12, **GPU работает**) | git-тег `v*` или ручной `workflow_dispatch` |
| `main`, `sha-<короткий>` | тот же образ по ветке/коммиту | тот же прогон (по тегу/вручную) |
| `tiny`, `tiny-0.1.0` | alpine + musl static, ~9 МБ, **без GPU** | тот же прогон |
| `pr-<N>` | pull request (только сборка, без пуша) | PR |
| `1.2.3`, `1.2` | git-тег `v1.2.3` | тег |

Пуш в `main` образы **не** собирает: это стоило 15–26 минут на каждый мерж и
копило очередь. На main гоняются только тесты (`build.yml`, ~минута), образы
собираются локально (`scripts/build-image.sh`) и льются в CI «по готовности» —
тегом или вручную. У `docker.yml` включён `concurrency: cancel-in-progress`:
новый прогон отменяет предыдущий.

`latest` собирается из цели `runtime` (`target:` в workflow) — иначе CI брал бы
последнюю стадию `Dockerfile`, а это `tiny`, где `dlopen` (и значит GPU) не
работает. Готовый стек для dockhand/Portainer —
[`docker-compose.dockhand.yml`](docker-compose.dockhand.yml).

Для пуша нужны секреты репозитория `DOCKERHUB_USERNAME` и `DOCKERHUB_TOKEN`
(токен Docker Hub с правами Read & Write). PR собирается без логина.

Развёртывание на реальном железе (GPU, ROCm, чек-лист приёмки, диагностика) —
[docs/DEPLOY.md](docs/DEPLOY.md).

## Тесты

**342 проверки** (341 тест + doctest примера `GgufBuilder`), `cargo test --workspace`
≈ 7 секунд, внешних зависимостей нет. GPU-путь проверяется на поддельной
`libamdhip64.so`, которую тесты собирают через `gcc` (нет `gcc` — тест
пропускается, а не падает); ещё 5 тестов на настоящую карту помечены `#[ignore]`
и запускаются `./scripts/gpu-acceptance.sh`.

```bash
cargo test --workspace                              # всё (или ./install.sh — тесты входят в установку)
cargo test -p fulcrum-runtime --test forward        # один файл
cargo test -p fulcrum-cli forward -- --nocapture    # по имени, с выводом
```

| Слой | Что проверяет | Где |
|---|---|---|
| юнит | ядра, разбор конфига, флаги CLI, JSON-схема | `src/**` → `mod tests` |
| интеграционные | GGUF-выравнивание, KV-cache, HTTP-маршруты, byte-fallback | `crates/*/tests/parse.rs`, `forward.rs`, `edges.rs`, `http_edges.rs` |
| регрессионные | деквант против **ggml** (`1e-6`), «золотые» логиты CLI | `tests/golden_dequant.rs`, `tests/golden_forward.rs` + `tests/data/` |
| паритет бэкендов | CPU против независимой реализации и против HIP на заглушке (`1e-6`) для F32 и Q4_K, отказ на неподдержанном кванте | `crates/fulcrum-runtime/tests/backends.rs` |
| на железе | паритет F32/Q4_K на реальной карте, VRAM без утечек, замер Гфлоп/с | `crates/fulcrum-runtime/tests/gpu_hardware.rs` (`--ignored`) |
| качество | `ppl` воспроизводится байт-в-байт, GPU- и CPU-путь дают одинаковое число | `crates/fulcrum-cli/tests/cli.rs` |
| сквозные | коды возврата и форматы вывода бинарника | `crates/fulcrum-cli/tests/cli.rs` |

Синтетическая модель и GGUF собираются крейтом `fulcrum-testkit` (dev-only),
поэтому тесты не зависят от скачанных весов. Эталоны обновляются осознанно:

```bash
FULCRUM_BLESS=1 cargo test -p fulcrum-cli --test golden_forward   # затем git diff — глазами
```

Те же команды гоняются в CI на каждый PR и пуш в `main`
(`.github/workflows/build.yml`: `cargo test --workspace --locked --all-targets`,
`cargo build --release --locked`, smoke-проверка бинарника). Методика сверки с
llama.cpp на реальной модели — [docs/TESTING.md §6](docs/TESTING.md#6-сверка-с-llamacpp-на-реальной-модели-приёмка-этапа).

## Структура

```text
.
├── docs/                      # архитектура, план, тестовая стратегия, схемы, tools/
├── install.sh                 # первичная установка: тулчейн → сборка → тесты
├── Dockerfile                 # сборка на rust:1-alpine → alpine:3.21
├── docker-compose.yml         # развёртывание: порт 8090, /sys для GPU
├── Cargo.toml                 # workspace (MSRV 1.73, без внешних крейтов)
├── Cargo.lock                 # зафиксированные версии (deps нет, но lock в git)
├── rust-toolchain.toml        # единый тулчейн для локальной сборки и CI
├── scripts/demo.sh            # демо: модель → контейнер/процесс → health → подсказки
├── scripts/build-hip.sh       # HSACO-ядра gfx906 (нужен ROCm)
├── scripts/gpu-acceptance.sh  # приёмка GPU на карте одной командой
├── CONTRIBUTING.md            # правила участия, стиль, тесты, релизы
├── SECURITY.md                # модель угроз и раскрытие уязвимостей
├── CHANGELOG.md               # история версий
├── CODE_OF_CONDUCT.md         # нормы общения
├── .github/workflows/         # CI: тесты + сборка, публикация Docker-образа
├── .github/ISSUE_TEMPLATE/    # шаблоны багов и предложений
└── crates/
    ├── fulcrum-gguf/          # читатель GGUF v3 (+ tests/parse.rs)
    ├── fulcrum-tokenizer/     # SPM + BPE (+ tests/edges.rs, bpe_parity.rs)
    ├── fulcrum-kernels/       # GEMM/attention/softmax/rms/MoE + деквант (+ tests/golden_dequant.rs)
    ├── fulcrum-runtime/       # forward Llama + KV-cache + шов бэкендов (+ tests/forward.rs, backends.rs)
    ├── fulcrum-hip/           # HIP через dlopen: память, модули, запуск ядер (без ROCm в сборке)
    ├── fulcrum-server/        # монитор + HTTP-API (engine.rs; tests/http_edges.rs, api.rs)
    ├── fulcrum-cli/           # бинарь `fulcrum` (+ tests/cli.rs, tests/golden_forward.rs)
    └── fulcrum-testkit/       # тестовый каркас: GgufBuilder, Synth, временные файлы (dev-only)
```

## Куда дальше

Этапы и роли — в [docs/PLAN.md](docs/PLAN.md). Коротко:

| Этап | Что | Статус |
|---|---|---|
| E0–E3-г | каркас, GGUF, CPU-ядра, Docker, форвард реальной модели | сделано |
| E4 | GPU/HIP на gfx906 (`trait Backend`, `dlopen(libamdhip64.so)`, ядра) | сделано на заглушке, приёмка на карте — по [docs/HIP.md](docs/HIP.md) |
| E5 | потоки в GEMV, стриминг-API + отмена (`/v1/completions`) | **в работе**: прототип есть |
| E5 | остальные кванты, SIMD, фьюзинг, спекуляция, MoE, релиз v1.0 | бэклог гипотез — [docs/ROADMAP.md](docs/ROADMAP.md) |

## Troubleshooting

| Симптом | Причина/решение |
|---|---|
| `error: no target specified` / нет `Cargo.toml` | инструкция выполняется из корня репозитория (там, где `Cargo.toml`) |
| `can't find crate for 'core'` | Rust не установлен или не в `PATH` → `source "$HOME/.cargo/env"` |
| `permission denied` на `serve` | порт <1024 → `fulcrum serve 0.0.0.0:8090` |
| Страница монитора пуста | сервер не запущен или firewall; curl-проверка: `curl http://127.0.0.1:8090/health` |
| Нет GPU-метрик | см. sysfs-проверку выше; на виртуалках/без драйвера amdgpu — ожидаемо `"gpu":null` |
| `self-contained linker ... wasn't found` | нестандартный тулчейн без `rust-lld` → сборка с системным линкером: `RUSTFLAGS="-C link-self-contained=no" cargo build --release` |

## Участие в проекте

Проект открыт для PR: правила — [CONTRIBUTING.md](CONTRIBUTING.md), задачи для
первого вклада помечены `good first issue`. Коротко:

- одна тема — одна ветка от `main`, коммиты в стиле Conventional Commits (на русском);
- новая функциональность приходит с тестами, багфикс — с тестом, который падал до фикса;
- новые зависимости в `[dependencies]` не добавляются: движок собирается на одном std;
- `cargo test --workspace --locked --all-targets` и `cargo build --release --locked`
  должны быть зелёными до ревью;
- общение — по [кодексу поведения](CODE_OF_CONDUCT.md).

## Безопасность

Не создавайте публичный issue об уязвимости: канал, сроки и модель угроз —
в [SECURITY.md](SECURITY.md). Веб-монитор не имеет аутентификации, поэтому по
умолчанию его слушают локально (`fulcrum serve 127.0.0.1:8090`) и ставят за
reverse-proxy.

## Лицензия

MIT — см. [LICENSE](LICENSE). Порт таблиц квантов и формул декванта из
llama.cpp (`ggml-common.h`, MIT) — с указанием источника в шапках файлов.
