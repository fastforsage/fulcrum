# Тестирование Fulcrum

Документ отвечает на три вопроса: **что** мы проверяем, **где** это лежит и
**как** поддерживать тесты в рабочем состоянии. Он же — инструкция для того,
кто впервые ломает тест и не понимает, «эталон врёт или код».

Сборка должна быть без предупреждений — проверяется локально одной строкой:

```bash
RUSTFLAGS="-D warnings" cargo build --workspace --all-targets
```

Сводка на текущий момент: **341 тест + 1 doctest = 342 проверки**, ещё
**5 тестов помечены `#[ignore]`** — они запускаются только на настоящей карте
(`scripts/gpu-acceptance.sh`). `cargo test --workspace` ≈ 7 секунд,
внешних зависимостей нет (тестовый каркас `fulcrum-testkit` — тоже только std).

GPU-путь проверяется на поддельной `libamdhip64.so`, которую тесты собирают
через `gcc`; нет `gcc` — тест печатает «пропуск» и не падает.

---

## 1. Пирамида тестов

```
        ┌───────────────────────────────┐
        │ на железе (GPU, `--ignored`)  │  5 тестов, только на карте
        ├───────────────────────────────┤
        │ сквозные (CLI, HTTP-API, Docker) │  ≈36 тестов, секунды
        ├───────────────────────────────┤
        │ регрессионные («золотые»)     │  11 тестов, детерминированные
        ├───────────────────────────────┤
        │ интеграционные по крейтам     │  ≈40 тестов, синтетические GGUF
        ├───────────────────────────────┤
        │ юнит-тесты модулей            │  ≈73 теста, миллисекунды
        └───────────────────────────────┘
```

«Золотые» входят в интеграционные, поэтому сумма по слоям больше итога — это
пирамида, а не разбиение.

Принцип: **чем выше уровень, тем меньше тестов и тем дороже их падение.**
Юнит-тест объясняет, *что* сломалось; регрессионный — *что поведение
изменилось*; сквозной — *что пользователь это увидит*.

| Уровень | Где | Что ловит | Скорость |
|---|---|---|---|
| юнит | `src/**.rs` → `#[cfg(test)] mod tests` | арифметика ядер, разбор конфига, парсинг флагов | мс |
| интеграционный | `crates/*/tests/*.rs` | чтение GGUF, форму тензоров, KV-cache, HTTP-маршруты | мс–десятки мс |
| регрессионный | `crates/*/tests/golden_*.rs` + `tests/data/`, `tests/fixtures/` | дрейф чисел относительно ggml и относительно прошлых коммитов | мс |
| сквозной | `crates/fulcrum-cli/tests/cli.rs` | коды возврата, форматы вывода, отказы CLI, выбор бэкенда | ~0.2 с |

Отдельно: **сверка с llama.cpp на реальной модели** — не часть `cargo test`
(35B и даже 1.1B в CI не качаем), а процедура приёмки этапа, см. §6.

---

## 2. Карта: где какой тест живёт

| Файл | Тестов | О чём |
|---|---|---|
| `crates/fulcrum-gguf/src/lib.rs` | 9 | шапка, типы метаданных, чтение тензора, чужой magic |
| `crates/fulcrum-gguf/tests/parse.rs` | 4 | выравнивание data-секции (32/64/1024), смещения тензоров, размеры квантованных блоков, версия/magic/обрезка файла |
| `crates/fulcrum-tokenizer/src/lib.rs` | 14 | SPM (byte-fallback, BOS/EOS, `<unk>`) и BPE (таблица байтов GPT-2, мержи по рангам, байтовый фолбэк, пре-токенизация qwen/llama3) |
| `crates/fulcrum-tokenizer/tests/edges.rs` | 9 | multibyte, `<0xXX>`-края, `<unk>` вместо байта, спец-токены не матчатся из текста, отказ на неизвестном типе словаря (`bert`) |
| `crates/fulcrum-tokenizer/tests/bpe_parity.rs` | 5 | **сверка с llama.cpp**: id на словарях `qwen2`, `qwen35`, `llama3`, `gpt2` (фикстуры `tests/data/bpe-*`), декод обратно в текст, спец-токены в тексте, `decode_bytes` для кириллицы, BOS из метаданных |
| `crates/fulcrum-kernels/src/*` | 29 | GEMM/softmax/attention/RMSNorm/MoE + деквант всех ходовых квантов (K-кванты, `Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_K`, `IQ4_NL/IQ4_XS`) + инварианты таблиц IQ2_XXS |
| `crates/fulcrum-kernels/tests/golden_dequant.rs` | 16 | **сверка с ggml**: `Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K`, `Q4_0/Q4_1/Q5_0/Q5_1/Q8_0`, IQ2_XXS, **IQ4_NL/IQ4_XS** — по 8 блоков каждого, плюс F16/BF16 и `dequant_row_by_id` |
| `crates/fulcrum-runtime/src/sysinfo.rs` | 6 | sysfs: выбор дискретной карты (iGPU 512 МиБ не перекрывает MI50), hwmon и `power1_input` как запасной источник, разбор `/proc/meminfo` |
| `crates/fulcrum-cli/src/doctor.rs` | 9 | `fulcrum doctor`: модели, GPU, `/dev/kfd`, HIP, `.hsaco` с проверкой ISA-строки, лимит `mlock` + проба фиксации 1 МиБ, RAM/своп; JSON и экранирование |
| `crates/fulcrum-runtime/src/mlock.rs` | 4 | `mlock`: выравнивание диапазонов по страницам, «просили/зафиксировали» без вранья, текст отказа с `ulimits: memlock: -1` |
| `crates/fulcrum-runtime/src/plan.rs` | 10 | **Планировщик раскладки**: размер эксперта (а не сумма по слоям), KV f32/q8_0, слотов экспертов в бюджете VRAM, `Hybrid/RamOnly/TooBig`, чтение на токен, оценки ток/с (HBM2, PCIe, CPU-ветка), советы, сверка с примером из `docs/MOE.md` |
| `crates/fulcrum-runtime/tests/plan.rs` | 3 | факты из настоящей шапки GGUF: размер эксперта = три матрицы одного слоя, `AllVram`/`RamOnly` по бюджету, разница KV f32−q8_0 ровно равна KV-части |
| `crates/fulcrum-runtime/src/lib.rs` | 13 | forward эталонной f32-модели, шов `Backend`/`CpuBackend` (`dequant_row`, `Gemv::validate`), `HipBackend` (выбор ядра, раскладка сетки) |
| `crates/fulcrum-runtime/tests/moe.rs` | 8 | **MoE**: конфиг `qwen3moe` из GGUF (эксперты, top-k, `head_dim` из внимания), детерминизм forward, **эквивалентность плотной llama при одном эксперте** (Δ<1e-4), эксперты в `Q4_K`/`Q6_K`, веса роутера нормированы и отсортированы |
| `crates/fulcrum-runtime/tests/backends.rs` | 23 | **паритет бэкендов**: CPU против независимой реализации (`1e-5`), CPU против HIP на заглушке (`1e-6`, top-1) для F32 и **Q4_K** (ненулевые веса, кэш VRAM не растёт), отказ на Q3_K, текст ошибки без ROCm, дефолт `cpu`, **числа при 1 и 4 потоках совпадают побитово** (`to_bits`), 32 потока при 2 строках не ломают результат, **rocBLAS**: плотный f32-GEMV совпал с эталоном (1e-6) через заглушку rocBLAS, квантованный GEMV в rocBLAS не уходит, без библиотеки работает наше ядро, у квантованной модели профиль прямо пишет «rocBLAS загружен, но GEMV через него 0» |
| `crates/fulcrum-runtime/tests/gpu_hardware.rs` | 5 `#[ignore]` | **приёмка на настоящей карте**: устройство и его числа, паритет F32 и Q4_K с CPU, GPU не в разы медленнее CPU, 20 генераций не растят VRAM. Запуск — `FULCRUM_REQUIRE_GPU=1 … --ignored` (без него падение, а не пропуск) |
| `crates/fulcrum-hip/src/lib.rs` | 14 | dlopen-обвязка: «библиотеки нет» — мягкая ошибка, чужая библиотека → список символов, декодирование версии, оценка Гфлоп/с для MI50; **разбор `dlerror`** (`is_missing_self`: нет файла / нет зависимости / другая glibc), битый симлинк, подсказки про `gfx906`, `LD_LIBRARY_PATH` и монтирование; разбор «нет зависимости `libfmt.so.12`» и её поиск рядом с библиотекой/в `/opt/rocm`/в системе |
| `crates/fulcrum-hip/tests/stub.rs` | 5 | сквозной путь на поддельной `libamdhip64.so`: две карты, alloc/copy/free, пустой модуль, неизвестное ядро по имени, **реальный матвек через `gemv_f32`** |
| `crates/fulcrum-runtime/tests/contract.rs` | 10 | **контракт модели**: все отсутствующие ключи называются разом (а не по одному за перезапуск), умолчания (`context_length`, `rope.freq_base`, `head_count_kv`) попадают в лог с взятым значением, чужая архитектура — причина, а не «нет ключа», нет `tokenizer.*` — веса грузятся, генерация нет, MoE требует `expert_count`/`expert_used_count`/`expert_feed_forward_length` |
| `crates/fulcrum-runtime/tests/forward.rs` | 15 | разбор конфига, tied-output, детерминизм, KV-cache = полный пересчёт, перестановка словаря, F16-веса, отказы, **`check_layout`**: вердикт «грузится», отказ на чужой раскладке с именами тензоров, MTP-тензоры не мешают, неподдержанный формат назван по имени |
| `crates/fulcrum-server/src/hub.rs` | 4 | загрузка/выгрузка модели без перезапуска: журнал (порядок, «только новое», кольцо на 500), `load` меняет текущую модель, отказ на `../`, отсутствующий и битый файл — без паники |
| `crates/fulcrum-server/tests/model_api.rs` | 4 | HTTP-путь смены модели: `503` без модели → `load` → `/v1/models`, `/api/bench` (ток/с и первый токен — числа) → `unload` → снова `503`; переключение llama→MoE; журнал отдаёт `since`, `next` не повторяет строки |
| `crates/fulcrum-server/src/downloads.rs` | 2 | каталог страницы совпадает с таблицей `docs/MODELS.md` §4 (и обратно: каждая строка таблицы — карточка), мусор в `repo`/`file` отсекается до сети (`../`, `sub/x.gguf`, `evil.example/x`, `model.bin`) |
| `crates/fulcrum-server/tests/downloads.rs` | 1 (11 сценариев) | **скачивание моделей с HF**: каталог из `docs/MODELS.md` отдаётся без сети (`curl` подменён заглушкой через `FULCRUM_CURL`), прогресс по размеру `.part` (percent строго между 0 и 100, `speed_bps`/`eta_s`), готовый файл проверяется на магию `GGUF` и больше не качается (`409` «уже есть»), отмена убирает `.part`, `403` → «нужен токен», вместо файла HTML-страница согласия → «скачалось не GGUF», свой репозиторий без имени файла — автоподбор `Q4_K_M`, мусор в `repo`/`file` → `400`, неизвестный id → `404`, нет `curl` → `503`, каталог `:ro` → `409` с подсказкой про `:rw`, страница содержит список и отрисовку прогресса |
| `crates/fulcrum-server/src/lib.rs` | 8 | JSON-схема метрик, «страница лёгкая» (без CDN, блок «куда подключаться», вкладка анализа), роуты `/api/models` и `/api/plan`, `/api/info` (адрес из `Host`, ключ только маской), гейт `/v1/*` по `FULCRUM_API_KEY` (401 `invalid_api_key`, `Bearer`/`x-api-key`, монитор остаётся открытым) |
| `crates/fulcrum-server/src/analyze.rs` | 5 | вкладка «анализ»: список только `*.gguf` по размеру, отказ `../`/подкаталогов и не-`.gguf` (400) и отсутствующего файла (404), настоящий GGUF → план с экспертами/ctx/бюджетами, чужая архитектура → `supported_arch:false`, незнакомая → `arch_note` |
| `crates/fulcrum-server/src/engine.rs` | 10 | движок API: разбор JSON-полей (`json_str`/`json_num`/`json_bool`, вложенный ключ не подменяет верхний уровень), экранирование и обратный разбор, argmax при `temperature=0`, частота веток при горячем сэмплинге, общий префикс по границе символов |
| `crates/fulcrum-server/tests/api.rs` | 9 | **HTTP-API генерации**: форма `/v1/models`; `/v1/completions` без потока детерминирован при `temperature:0` и совпадает с прямым вызовом `Engine::generate`; SSE-кадры (Content-Type, нет `Content-Length`, `finish_reason`, `[DONE]`); поток и обычный ответ склеиваются в один текст; `/api/stats` с блоком `model` и ток/с; **503 без модели при живом мониторе**; **отмена** колбэком (`reason:"cancelled"`); промпт длиннее ctx → 400 |
| `crates/fulcrum-server/tests/http_edges.rs` | 8 | query-строка, 404, POST, пустой запрос, Content-Length = тело, `/api/bench/hw` отдаёт JSON и поле `rocblas`, на странице есть кнопка «Проверить» |
| `crates/fulcrum-cli/src/main.rs` | 7 | разбор `--n/--temp/--seed/--ctx/--greedy`, `trunc` по символам |
| `crates/fulcrum-cli/src/inspect.rs` | 6 | разбор флагов (`--ctx`/`--kv`/`--vram-mb`, понятные ошибки) и `/proc/meminfo`: берём `MemAvailable`, а не `MemTotal`, с откатом и защитой от мусора |
| `crates/fulcrum-cli/tests/cli.rs` | 49 | `--help`, exit 2 на неизвестной команде, `inspect/tokenize/logits/tensor/generate`, воспроизводимость с `--seed`, отсутствие паники на закрытом пайпе, `devices`, `--backend cpu/hip/auto`, `--vram-mb`, `bench` (Гфлоп/с + сверка результата), `bench --quant` без `--device` идёт на карту (`auto`), `--help` знает `bench --pcie`, `ppl` (воспроизводимость и отказы), `health` (живой сервер → exit 0, закрытый порт → exit 1, `https` → exit 2), опечатка в значении флага; `inspect` — план на карту (`--vram-mb/--ctx/--kv`), однострочный `--json`, отказ на `--kv q5` |
| `crates/fulcrum-cli/tests/golden_forward.rs` | 4 | **«золотые» выводы** CLI на синтетической модели |
| `crates/fulcrum-testkit/src/lib.rs` | 0 + doctest | каркас; пример в документации `GgufBuilder` — единственный doctest проекта. Здесь же `build_hip_stub()` — сборка поддельной `libamdhip64.so` через `gcc` и `hip_stub.c` |

Проверить актуальность таблицы:

```bash
grep -rc "#\[test\]" crates --include=*.rs | grep -v ":0$"
cargo test --workspace            # итоговая строка: N passed
```

---

## 3. Как запускать

```bash
cargo test --workspace                      # всё (≈5 с)
cargo test -p fulcrum-runtime               # один крейт
cargo test -p fulcrum-kernels --test golden_dequant   # один файл тестов
cargo test -p fulcrum-cli forward -- --nocapture      # по имени + вывод
cargo test --workspace -- --test-threads=1           # последовательно (отладка)
cargo test -p fulcrum-hip                             # HIP-обвязка + заглушка (нужен gcc)
cargo test -p fulcrum-runtime --test backends         # паритет CPU↔CPU и CPU↔HIP
cargo test -p fulcrum-server --test api               # HTTP-API генерации (E5)
./scripts/gpu-acceptance.sh model.gguf                # весь чек-лист на настоящей карте
./scripts/tests/dockerfile-legacy.sh                  # Dockerfile без BuildKit-only инструкций
./scripts/tests/hip-kernel-syntax.sh                  # .hip компилируется g++ с заглушкой HIP
./scripts/tests/hip-kernel-i8.sh                     # int8-раскладка Q4_K/Q5_K/Q6_K/IQ4_XS против float-пути
```

GPU-тесты сами собирают поддельную `libamdhip64.so` (`gcc -shared -fPIC`, файл
во временном каталоге). Нет `gcc` — тест печатает «пропуск: нет gcc» и
проходит: падение из-за отсутствия компилятора C было бы ложной тревогой.
Тест «нет настоящего HIP» тоже мягкий: на машине с картой он просто печатает
`describe()` и не проверяет ветку ошибки.

CI (`.github/workflows/build.yml`) гоняет `cargo test --workspace --locked
--all-targets`, `bash -n` по всем скриптам + `scripts/tests/dockerfile-legacy.sh`
(подменяет `docker` заглушкой и проверяет, что скрипт собирает правильные
команды, env-файл и не пересобирает готовый образ), затем
`cargo build --release --locked` и smoke-проверку бинарника. Локально те же
команды. Сборку образа gfx906 CI проверяет с `--build-arg ROCM_BASE=debian:12-slim`
(стадия, бинарь, `.hsaco`-шаг, `devices`), а не с 15-гигабайтной ROCm-базой:
тянуть её в CI дороже, чем польза.

---

## 4. Тестовый каркас `fulcrum-testkit`

Отдельный крейт (dev-dependency, в релиз не попадает, `publish = false`),
чтобы не собирать GGUF руками в каждом тесте:

| Что | Зачем |
|---|---|
| `GgufBuilder` | собрать валидный GGUF v3 в памяти: `meta`, `tensor_f32`, `tensor_raw`, `llama_config`, `alignment`, `build`/`write` |
| `Synth::tiny()` | готовая llama-модель (2 слоя, d=64, 4 головы, GQA 2:1, словарь 64, ctx 32) с SPM-словарём |
| `Synth::bpe()` | то же, но `qwen2`-архитектура и **BPE-словарь** (`gpt2`): 256 байтовых символов + мержи + `<|im_start|>`. Нужна, чтобы проверять загрузку и генерацию на реальном типе словаря |
| `lcg_f32`/`lcg_bytes` | детерминированные «случайные» данные без внешнего `rand` |
| `f16_bits`/`put_f16` | f16-байты для норм и блоков квантов |
| `write_tmp` | временный файл в `$TMPDIR`, имя уникально для процесса |
| `Synth::gguf_quantized(dtype)` | та же модель, но все матрицы — блоки заданного кванта (нули): проверка «бэкенд не умеет формат» без настоящих весов |
| `build_hip_stub()` / `hip_stub_source()` | поддельная `libamdhip64.so` из `hip_stub.c`: две карты, память, модуль и честный `gemv_f32` |

Правило: **новый тест не собирает GGUF вручную.** Если нужен тензор особой
формы — добавляйте метод в `GgufBuilder`, а не байты в тест.

---

## 5. «Золотые» эталоны и как их обновлять

### 5.1 Деквант против ggml (`tests/fixtures`)

`crates/fulcrum-kernels/tests/fixtures/` — по 8 случайных блоков на формат:

```
q4_0.bin  / q4_0.f32     18 Б блока, 32 значения   (так же q4_1, q5_0, q5_1, q8_0)
q2_k.bin  / q2_k.f32     84 Б блока  → 2048 значений
q3_k.bin  / q3_k.f32    110 Б
q4_k.bin  / q4_k.f32    144 Б
q5_k.bin  / q5_k.f32    176 Б
q6_k.bin  / q6_k.f32    210 Б
q8_k.bin  / q8_k.f32    292 Б
iq2_xxs.bin / iq2_xxs.f32 66 Б
iq4_nl.bin / iq4_nl.f32    18 Б, 32 значения (144 Б блоков → 256 значений)
iq4_xs.bin / iq4_xs.f32   136 Б
```

Генератор — `docs/tools/gen_quant_fixtures.py`, эталон — `docs/tools/deq.c`
(собирается из `ggml-quants.c` llama.cpp, рецепт в шапке файла).

`.f32` получен **эталонным** `dequantize_row_*` из llama.cpp, не нашим кодом.
Тест требует совпадения с точностью `1e-6` — это численный контракт движка.

Пересоздать (нужен собранный llama.cpp и утилита `deq`, см. скрипт):

```bash
DEQ=/path/to/deq python3 docs/tools/gen_quant_fixtures.py
```

### 5.2 «Золотые» выводы CLI (`crates/fulcrum-cli/tests/data`)

Синтетическая модель из `Synth::tiny()` одинакова на всех машинах, поэтому её
логиты можно зафиксировать:

| Файл | Команда, чей вывод зафиксирован |
|---|---|
| `synthetic_logits.txt` | `logits <model> 3,17,42` |
| `synthetic_tensor_row.txt` | `tensor <model> token_embd.weight 5` |
| `synthetic_tokenize.txt` | `tokenize <model> "t3 t17"` |
| `synthetic_generate.txt` | `generate <model> t7 --n 8 --greedy --show-ids` |

Обновление — **только осознанно**, когда изменение чисел ожидаемо (например,
поменялся порядок суммирования в GEMV или тип аккумулятора):

```bash
FULCRUM_BLESS=1 cargo test -p fulcrum-cli --test golden_forward
git diff crates/fulcrum-cli/tests/data   # глазами, построчно
```

Без `FULCRUM_BLESS` тесты только сравнивают. При расхождении тест печатает
**первую разошедшуюся строку** с эталоном и текущим значением.

> ⚠️ `FULCRUM_BLESS=1` в CI не выставляется никогда. Если эталон поправили
> «чтобы позеленело» — это регресс, а не починка. В PR такие диффы ревьюятся
> отдельно.

### 5.3 Ворота качества: `ppl`

Любая оптимизация (GPU-ядро, фьюзинг, другой порядок суммирования, новый
бэкенд) проверяется одинаково: **perplexity на фиксированном тексте не должна
вырасти**.

```bash
$ ./target/release/fulcrum ppl models/tinyllama.gguf @tests/data/ppl-sample.txt
модель:     22 слоёв, d=2048, бэкенд cpu
загрузка:   0.2 c
токенов:    37 (в зачёт 36)
NLL:        6.3439 нат/токен, 9.1523 бит/токен
perplexity: 568.9945
худший токен: id 15863 — 15.11 нат
```

Числа выше — TinyLlama **IQ2_XXS** (2 бита) на скороговорках без контекста, поэтому
абсолютное значение большое; смысл имеет только сравнение «до/после» на том же
тексте. Для файла-эталона важен не размер, а неизменность: `tests/data/ppl-sample.txt`
держим в репозитории, чтобы замеры разных людей были сравнимы.

Правила:

* сравнивать только один и тот же текст, один и тот же токенизатор и один и тот
  же контекст (текст длиннее `ctx` обрезается с предупреждением);
* `--backend hip` обязан давать **то же число**, что `--backend cpu` (в тестах
  это проверяется на поддельной `libamdhip64.so` побайтово);
* рост PPL — это деградация качества, а не «шум»: значит, оптимизация меняет
  арифметику, и её нельзя включать по умолчанию;
* «бит/токен» удобнее «perplexity» для сравнения с чужими замерами.

### 5.4 Когда можно менять числа

| Изменение | Эталоны | Допуск |
|---|---|---|
| рефакторинг без смены порядка операций | не меняются | бит в бит |
| новый порядок суммирования / f64-аккумулятор | меняются `synthetic_logits` | CPU↔CPU ≤1e-3 |
| новый квант (Q6_K и т.п.) | новый набор фикстур | против ggml ≤1e-6 |
| включение SIMD/GPU | только GPU-эталоны | CPU↔GPU ≤1e-2 + top-1 на 20 токенах |

---

## 6. Сверка с llama.cpp на реальной модели (приёмка этапа)

В CI не входит: модель весит сотни мегабайт. Порядок:

```bash
# 1. логиты из llama.cpp на том же файле и тех же id
llama-cli -m model.gguf -st -no-warmup --ids 1,9038,2501 -n 0 ...
# 2. наши логиты
./target/release/fulcrum logits model.gguf 1,9038,2501
```

Сравниваем `first8` (форма значений) и `top5` (ранжирование). Для квантованной
модели допускается расхождение порядка 1e-3…1e-1 — llama.cpp квантует
*активации* в Q8_K внутри квантованного matmul, у нас активации всегда f32.
Для F32-модели расхождение ≤1e-4 (только порядок суммирования).

Результаты приёмки фиксируются в `docs/PLAN.md` (статус этапа), а не в тестах.

### 6.1 Токенизатор: эталон снимается с llama.cpp так же

У BPE нет «правильных» id на бумаге — они такие, какие выдаёт эталонная
реализация. Поэтому эталон не выдумываем, а снимаем:

```bash
# 1. собрать llama.cpp с библиотекой (нужен только cmake/g++)
git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
make -C /tmp/llama.cpp/build llama -j4

# 2. собрать наш ключ к llama_tokenize (он же — docs/tools/tokref.c)
gcc -O2 -I /tmp/llama.cpp/include -I /tmp/llama.cpp/ggml/include docs/tools/tokref.c \
    -o /tmp/tokref -L /tmp/llama.cpp/build/bin -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,/tmp/llama.cpp/build/bin

# 3. перегенерировать фикстуры и эталонные id (словарь пишется тут же)
python3 docs/tools/make_bpe_fixture.py --tokref /tmp/tokref --pre qwen2
python3 docs/tools/make_bpe_fixture.py --tokref /tmp/tokref --pre qwen35
python3 docs/tools/make_bpe_fixture.py --tokref /tmp/tokref --pre llama3
python3 docs/tools/make_bpe_fixture.py --tokref /tmp/tokref --pre none --name bpe-gpt2
```

В репозитории лежат уже снятые `crates/fulcrum-tokenizer/tests/data/bpe-*.gguf`
и `*.ids` (по ~6 КБ), так что `cargo test` llama.cpp не требует. Сверить свой
словарь руками на настоящей модели можно и без фикстур: `tokref model.gguf` и
`cargo run -p fulcrum-tokenizer --example tokenize -- model.gguf` читают один и
тот же текст со стандартного ввода и печатают id — вывод должен совпасть.

Что уже сверено на реальных словарях из `llama.cpp/models/ggml-vocab-*.gguf`
(корпус из 67 строк: пунктуация, цифры, кириллица, CJK, эмодзи, переводы строк):
`gpt-2`, `mpt`, `qwen2`, `qwen35`, `llama-bpe`, `starcoder`, `refact`,
`command-r` — **совпадение байт в байт**; `falcon` и `deepseek-coder` пока
расходятся (другие пре-токенизаторы), `gemma-4` использует SPM-в-BPE — не поддержан.

---

## 7. Что пока не покрыто (честный список)

| Пробел | Почему | План |
|---|---|---|
| генерация на реальных весах | нет модели в CI | ручная приёмка (§6), позже — «мини-модель» в артефактах |
| IQ2_XS/IQ3_XXS/IQ1_S/IQ1_M/IQ2_S | форматы не подключены | тесты появятся вместе с деквантом; `inspect --check` уже называет такие тензоры поимённо |
| переполнение ctx (`pos >= ctx`) | сейчас это паника индексации | решить в E4: ошибка `Result` или обрезка |
| SIMD-путь | кода ещё нет | когда появится: отдельный профиль PPL и допуск CPU↔CPU ≤1e-3 (бит-в-бит остаётся у скалярного профиля) |
| GPU-ядра gfx906 на реальном железе | карты в CI нет; в песочнице E4-а не было ни `/dev/kfd`, ни ROCm/`clang` | оффлайн-стенд по чек-листу [HIP.md §8](HIP.md#8-чек-лист-приёмки-на-железе): паритет логитов F32-модели, замер ток/с |
| квантованный GEMV на GPU | не реализован (GPU умеет только `F32`) | тест «отказ при загрузке» уже есть; появится паритет Q4_K↔CPU вместе с ядром |
| запуск настоящего `.hsaco` | нечем собрать (нет HIP-компилятора) | `scripts/build-hip.sh` на машине с ROCm; до тех пор контракт ядра зафиксирован заглушкой |
| скорость на реальной карте | в CI и песочнице нет GPU | `fulcrum bench` + `scripts/gpu-acceptance.sh`; числа вписать в PLAN.md |
| абсолютная PPL на реальных весах | 1B-модель в CI не качаем, а на скалярном CPU это минуты | `fulcrum ppl` вручную на коротком тексте (~40 с на 16 токенов TinyLlama); в тестах — синтетическая модель и сверка воспроизводимости |
| экзотические пре-токенизаторы BPE | `falcon`, `deepseek-coder`, SPM-в-BPE (`gemma4`) считаются gpt2-раскладкой; `bert` (wordpiece) отвергается | эталон llama.cpp на этих словарях: `docs/tools/make_bpe_fixture.py` умеет снимать id с любого `ggml-vocab-*.gguf` |
| keep-alive, очередь запросов, батчинг, KV-кэш по префиксу | в прототипе API их нет (мьютекс + `Connection: close`) | гипотезы H-10…H-12 в [ROADMAP.md](ROADMAP.md); тесты появятся вместе с кодом |
| отмена на настоящей карте | проверена только колбэком и вручную на CPU | гипотеза H-13: `rocm-smi` и VRAM через секунду после обрыва |
| Docker-образ | `docker.yml` на каждый PR собирает стадию на минимальной glibc-базе: бинарь запускается, `devices` находит `libamdhip64` (dlopen жив), контейнер отвечает `/health`, `/api/stats`, страница, `inspect` на отсутствующем файле возвращает 1 | развёртывание — [DEPLOY.md](DEPLOY.md) |

---

## 8. Правила для авторов PR

1. Новая функциональность → тест. Багфикс → тест, который падал до фикса.
2. Тест должен падать по делу: убедитесь, что он краснеет, если сломать код
   (быстрая проверка — временно испортить константу).
3. Никакой зависимости от `/tmp`, сети и текущего времени: только `write_tmp`,
   `Synth`, фикстуры.
4. Никакого «сна/поллинга» в тестах HTTP: сервер отвечает синхронно, `handle`
   вызывается напрямую.
5. Эталоны (`tests/data`, `tests/fixtures`) — часть кода: обновление
   обосновывается в описании PR.
6. Тесты не должны печатать в stdout без `--nocapture`-нужды: вывод ломает
   «золотые» сравнения.
