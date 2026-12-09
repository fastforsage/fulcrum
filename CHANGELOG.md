# История изменений

Формат — [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/),
нумерация — [семантическое версионирование](https://semver.org/lang/ru/).
Проект в стадии `0.x`: ломающие изменения возможны в минорной версии и
описываются в разделе «Изменено».

## [Unreleased]

### Добавлено

- **План MoE на GPU (`docs/MOE-GPU.md`).** Разбор
  [`fastforsage/restrata`](https://github.com/fastforsage/restrata) (PolyStrata под
  gfx906: 58.8–62.2 ток/с на MI50 16 ГБ, попадания в экспертный кэш 94–96 %,
  0 Б/с с диска) и предложения под нашу архитектуру: квантованный GEMV в
  HIP-ядре, кэш экспертов в VRAM с ключом `(layer, expert)` и префетчем,
  **CPU только для softmax/top-k** (роутер и эксперты — на карте), профиль
  горячих экспертов, `mlock` весов, KV в `q8_0` на карте, опциональный
  `--tail-skip`. В `docs/ROADMAP.md` — раздел 7а с гипотезами H-52…H-58 и
  обновлённой очередью (квантованный GEMV — первый).
- **MoE: движок считает модели со смесью экспертов (`qwen3moe`).**
  Qwen3-30B-A3B и её файнтюны — это разреженные модели: 35 млрд параметров в
  файле, ~3 млрд в счёте на токен. Теперь они считаются:
  - архитектуры `qwen3moe` и `qwen3` (плотная) в дополнение к `llama`;
  - маршрутизатор `ffn_gate_inp` → softmax по всем экспертам → top-k →
    нормировка весов (с `expert_weights_scale`) → SwiGLU по каждому выбранному
    эксперту → взвешенная сумма — порядок как в `llama.cpp`;
  - эксперты читаются из трёхмерных `ffn_*_exps` срезом по смещению, без
    копирования весов (`Weight::expert`);
  - **QK-нормы** (`attn_q_norm`/`attn_k_norm`) перед RoPE — без них Qwen3 не
    считается;
  - `head_dim` берётся из формы `attn_q`, а не `d_model / n_heads` (у
    Qwen3-30B-A3B это 128 против 64 — иначе логиты мусор);
  - **файл модели отображается в память** (`mmap`): 18-гигабайтная модель не
    требует ещё столько же RAM.
  Эталон: MoE с одним экспертом обязан совпасть с плотной llama на тех же
  весах — тест ловит перепутанные срезы (`d_ff` против `d_model`) и порядок
  нормировки.
- **`Q6_K` (210 байт на 256 значений) читается.** Это формат `output.weight` и
  части `ffn_down` почти в каждом `Q4_K_M`/`Q5_K_M` — без него MoE-модели в
  4-битных файлах не грузились вовсе.
- **`fulcrum inspect` считает размещение:** `VRAM (f32)` (сколько весов займёт
  GPU-путь), `KV (f32)` (кэш на весь контекст) и вердикт `размещение` —
  влезает в 32 ГБ или только `--backend cpu`.
- **`fulcrum inspect` говорит, потянет ли движок модель:** архитектура и
  «поддерживается / НЕ поддерживается», число экспертов и top-k, `head_dim`,
  форматы весов (с перечнем неподдержанных) и общий вес в ГиБ.

### Исправлено

- `devices`/`generate` на MoE-модели больше не падают на «нет тензора
  `ffn_gate.weight`»: у таких моделей плотной FFN нет, и раньше отказ был
  невнятным.

### Добавлено (диагностика ROCm)

- **Отсутствующая зависимость ROCm теперь ищется и называется.** С хоста пришло
  `libfmt.so.12: cannot open shared object file` — ROCm, собранная под систему
  хоста, ссылается на библиотеки этого дистрибутива, а в образе их нет.
  Движок:
  - вытаскивает имя недостающей зависимости из `dlerror` и ищет файл рядом с
    библиотекой, в `/opt/rocm/{lib,lib64,lib/llvm/lib,lib/rocm_sysdeps/lib,…}` и
    в системных каталогах; нашёл — подгружает глобально и повторяет `dlopen`
    (до четырёх шагов, зависимости бывают цепочкой);
  - не нашёл — говорит прямо: «нет зависимости `libfmt.so.12` … это библиотека
    хост-дистрибутива» и даёт два выхода: смонтировать её из хоста или собрать
    образ с ROCm внутри (`--target gfx906`);
  - если `LD_LIBRARY_PATH` уже указывает на `/opt/rocm`, больше не советует
    «добавьте `LD_LIBRARY_PATH=/opt/rocm/lib`» — это был тупик.
  Тесты: +3 (разбор `dlerror` с `libfmt`, поиск зависимости рядом с библиотекой,
  подсказка про хост-дистрибутив).

- **Диагностика `dlopen` больше не врёт.** `fulcrum devices` на смонтированном
  `/opt/rocm` показывал «libamdhip64.so не найдена» — даже когда файл был на
  месте, а не грузился из-за несовпадения glibc или отсутствующей зависимости:
  любая ошибка `dlopen` с текстом «not found» превращалась в «не найдена».
  Теперь:
  - путь проверяется по файловой системе (`symlink_metadata`/`exists`) — «нет
    файла», «битый симлинк» и «файл есть, но не открылся» различаются;
  - для имени без пути `dlerror` разбирается: если он называет **другую**
    библиотеку — это отсутствующая зависимость, а не отсутствие HIP;
  - в `Display` добавлены рецепты: несовпадение glibc → собрать `--target
    gfx906`; `cannot open shared object file` → `LD_LIBRARY_PATH=/opt/rocm/lib`;
    битый симлинк → проверить цель; `LibNotFound` для `/opt/rocm` → «каталог не
    смонтирован»;
  - при переборе кандидатов возвращается **самая полезная** ошибка
    (`MissingSymbols` > `OpenFailed` > `LibNotFound`), а не первая попавшаяся;
  - добавлен кандидат `/opt/rocm/lib64/libamdhip64.so`.
  Тесты: +5 (`is_missing_self` на трёх видах `dlerror`, битый симлинк, подсказки
  про `gfx906`/`LD_LIBRARY_PATH`/монтирование).

- **Цель `gfx906` — ROCm внутри образа и ядро, собранное под карту.**
  `docker build --target gfx906` берёт `mixa3607/rocm-gfx906:10.1-complete`
  (меняется `--build-arg ROCM_BASE`), кладёт наш бинарь и **собирает
  `gemv_f32.hsaco` hipcc'ом этой же ROCm** с `--offload-arch=gfx906`. На выходе
  самодостаточный образ: `FULCRUM_HIP_LIB`, `FULCRUM_HSACO`, `LD_LIBRARY_PATH`
  и `HOME=/tmp` уже прописаны, от хоста нужны только `/dev/kfd`, `/dev/dri`.
  Зачем: свежие ROCm собраны без кернелов под gfx906, и хостовый `/opt/rocm`
  может не инициализировать MI50 — но rocBLAS/Tensile нам и не нужны, достаточно
  `hipInit` + своего code object. Проверка базы на glibc и ветка «в базе нет
  hipcc» отрабатывают с внятным сообщением, а не падением. Стек —
  `docker-compose.gfx906.yml`; разбор вариантов (с хоста / `docker cp` из
  готового образа / свой образ / без ROCm) — `docs/DEPLOY.md §4`.
  CI: job `gfx906` собирает стадию на минимальной базе и проверяет
  предупреждение «нет hipcc» и запуск бинаря (сама сборка `.hsaco` — на железе).

- **Цель `ext` — самодостаточный GPU-образ.** `docker build --target ext
  --build-arg RUNTIME_BASE=rocm/dev-ubuntu-22.04` кладёт движок поверх любого
  glibc-образа с ROCm: на хосте тогда ничего ставить не нужно. По умолчанию
  (и в Docker Hub) остаётся `runtime` — ROCm монтируется с хоста, версия всегда
  совпадает с драйвером. В `runtime` при этом лежат только *зависимости*
  `libamdhip64.so` (libstdc++/libelf/libnuma/libdrm) — иначе `dlopen` падает.
  В CI добавлена job `ext`, которая собирает стадию на минимальной базе и
  проверяет `--help`/`devices` — чтобы ошибка в стадии ловилась в CI, а не у
  пользователя. Раздел «ROCm: хотим её или нет?» — `docs/DEPLOY.md §4`.

- **Публикация образа в Docker Hub приведена в порядок.**
  - CI собирал *последнюю* стадию `Dockerfile`, а это `tiny` (alpine, без
    `dlopen`) — в Docker Hub уезжал образ, где GPU-путь выключен в принципе.
    Теперь `target: runtime` указан явно, а `tiny` собирается отдельной job и
    публикуется под тегами `tiny`, `tiny-0.1.0`, `sha-*-tiny`.
  - Тег версии берётся из `Cargo.toml` (`0.1.0`) — один источник правды; кроме
    него `latest`, `main`, `sha-<короткий>`, `pr-<N>`.
  - `load: true` для всех сборок: smoke-проверка гоняется и на `main`, и
    проверяет ровно тот образ, который только что уехал в Docker Hub.
  - Новый стек `docker-compose.dockhand.yml` для dockhand/Portainer: GPU,
    ROCm с хоста, `/dev/kfd`+`/dev/dri`, `group_add`, внешняя сеть `llm-net`,
    `ipc: host`, `security_opt: label=disable`. В `docs/DEPLOY.md` — таблица
    тегов и раздел «какие модели поддерживаются» (только llama-архитектура;
    MoE/gemma и 26B в 32 ГБ — нет).

- **Образ для реального железа.** `Dockerfile` теперь собирает две цели:
  `runtime` (Debian 12, **динамическая** glibc — работает `dlopen` для ROCm, то
  есть GPU) и `tiny` (alpine + статический musl, ~9 МБ, только CPU и монитор).
  Прежний образ был только статическим, и GPU-путь в нём молча выключался.
  - `scripts/build-image.sh` — сборка через docker: теги, `docker save` в
    `.tar.gz`, sha256, smoke-проверка (`--check`), `--target tiny|runtime`.
  - `scripts/mkimage.py` — сборка образа **без Docker** (песочница, CI без
    Docker-in-Docker): rootfs из бинаря и его библиотек, упаковка по
    спецификации `docker save`; `docker load -i` его принимает.
  - `docker/`-независимая конфигурация: `serve` читает `FULCRUM_MODEL`,
    `FULCRUM_BIND`, `FULCRUM_BACKEND`, `FULCRUM_THREADS`, `FULCRUM_CTX`,
    `FULCRUM_HSACO`, `FULCRUM_VRAM_MB` из окружения, поэтому контейнеру не нужен
    shell-скрипт точки входа (образ работает и как distroless).
  - `fulcrum health [url]` — встроенный healthcheck: GET на `/health`, exit 0/1
    (2 — `https`), работает без `curl`/`wget`/busybox; используется в
    `HEALTHCHECK` и в compose.
  - `docker-compose.gpu.yml` — оверлей для карты: `/dev/kfd`, `/dev/dri`,
    `group_add video/render`, ROCm с хоста, `HOME=/tmp` для кэша ядер.
  - CI: в `docker.yml` добавлена job `nodocker` (собирает образ скриптом, грузит
    в докер, проверяет `/v1/models`, `/v1/completions`, SSE и `dlopen`), а в
    PR-smoke — проверка `fulcrum health` и поиска `libamdhip64`.
  - `docs/DEPLOY.md` — развёртывание на железе: что внутри образа, быстрый
    старт, GPU/ROCm на MI50, сборка с докером и без, чек-лист приёмки (8 шагов),
    таблица «если не работает».

- **E5 (прототип): HTTP-API генерации и потоки в GEMV.**
  - `fulcrum serve --model model.gguf [--backend cpu|hip|auto] [--threads N]
    [--ctx N] [--hsaco FILE] [--vram-mb N]` — тот же сервер, но с моделью в
    памяти. Без `--model` остаётся монитором, `/v1/*` отвечают 503 с подсказкой.
  - `POST /v1/completions` (JSON; `"stream":true` → SSE `data: {…}` и
    `data: [DONE]`), `GET /v1/models`, `GET /api/generate?prompt=…&stream=1`.
    `temperature:0` — argmax, текст совпадает с `fulcrum generate --greedy`.
  - Отмена: клиент закрыл соединение → генерация останавливается на следующем
    токене (`finish_reason:"cancelled"`), модель сразу свободна.
  - `/api/stats` отдаёт блок `model` (id, бэкенд, потоки, ctx) и ток/с последней
    генерации; на странице монитора появилась форма генерации (страница
    по-прежнему <8 КБ и без внешних ресурсов).
  - **Многопоточный CPU-GEMV** (`--threads N`, `FULCRUM_THREADS`, по умолчанию
    все ядра; clamp 1…32). Работа делится по строкам, поэтому числа не меняются:
    1/4/32 потока дают побитово одинаковые логиты (2 новых теста). Замер на
    2 ядрах: `bench --size 2048` 9.118 мс / 0.9 Гфлоп/с → 4.742 мс / 1.8 Гфлоп/с;
    TinyLlama 0.28 → 0.52 ток/с (×1.86).
  - Тесты API (`crates/fulcrum-server/tests/api.rs`, 9 шт.) и юнит-тесты
    движка (10 шт.): форма `/v1/models`, детерминизм и совпадение с прямым
    вызовом движка, SSE-кадры, склейка потока, 503 без модели, отмена, 400 на
    промпт длиннее ctx. Тесты: 145 → **162** (+doctest = 163).
- **`docs/ROADMAP.md` — бэклог гипотез** под роадмап: «гипотеза → метрика →
  что докажет/опровергнет → цена → статус» для производительности CPU, SIMD,
  фьюзинга GPU (стадии 1 и 2 с разными контрактами), спекулятивного
  декодирования, MoE, квантов и API; отдельный раздел «отклонено и почему»
  и очередь на три итерации.

- **Контроль качества: `fulcrum ppl`.** Perplexity на фиксированном тексте
  (`fulcrum ppl model.gguf @file.txt`): NLL и биты на токен, худший токен,
  повторяемость байт-в-байт. Это ворота для будущих оптимизаций: GPU-ядро,
  фьюзинг или другой порядок суммирования не мержатся, если PPL вырос. CPU- и
  GPU-путь обязаны давать одно и то же число (проверяется в сквозных тестах на
  поддельной `libamdhip64.so`). Тесты: 141 → 145 (+doctest = 146).
- **Разбор внешних практик** в `docs/PLAN.md`: что из MoE-оффлоада ExpertFlow
  берём (метрика качества, борьба с синхронизациями, fused `w13`, спекуляция с
  точной проверкой) и что отклоняем как **не lossless** (INT2 для холодных
  экспертов, MLX 2-bit/3-bit, бюджетирование экспертов при верификации).

- **E4-б: квантованные веса на GPU-пути, бюджет VRAM, замер и приёмка.**
  - Квантованные матрицы (Q2_K/Q4_K/Q5_K/IQ2_XXS, F16/BF16) теперь считаются
    GPU-путём: деквант на CPU (`dequant_row`) → плотный f32 в VRAM → ядро
    `gemv_f32`. Неподдержанные форматы (Q6_K и т. п.) отвергаются при загрузке
    модели, с именем тензора.
  - Кэш весов в VRAM с ключом `(адрес, длина, формат)`, вытеснением LRU и
    бюджетом: `--vram-mb N` / `FULCRUM_VRAM_MB` (по умолчанию 4096 МиБ).
    Матрицы сверх бюджета считаются через стейджинг-буфер. `generate` печатает
    «в VRAM: N МиБ».
  - `fulcrum bench [--device cpu|hip] [--size N] [--iters N]` — Гфлоп/с для
    `y = W·x` с автоподбором итераций и **проверкой результата** против
    наивного `dot` на CPU.
  - `FULCRUM_HSACO` как синоним `FULCRUM_HIP_MODULE` (одна переменная для CLI и
    тестов).
  - Тесты приёмки на настоящей карте: `crates/fulcrum-runtime/tests/gpu_hardware.rs`
    (5 тестов, `#[ignore]`; `FULCRUM_REQUIRE_GPU=1` превращает пропуск в
    падение): устройство и его числа, паритет F32 и Q4_K с CPU, GPU не в разы
    медленнее CPU, 20 генераций не растят VRAM.
  - `scripts/gpu-acceptance.sh` — весь чек-лист одной командой (7 шагов:
    сборка, `devices`, HSACO, паритет на заглушке, тесты на карте, бенчмарк,
    сверка текста CPU↔GPU), код возврата 1 при любом расхождении. Отрепетирован
    на поддельной `libamdhip64.so`.
  - Тесты: **133 → 141** (+1 doctest = 142 проверки) и 5 `#[ignore]` на карту.
    Новое: 2 юнит-теста вытеснения кэша, паритет Q4_K↔CPU (`1e-6`) на заглушке,
    5 сквозных CLI на `bench`/`--vram-mb`.
  - Документация: `docs/HIP.md` §3 (кэш и бюджет), §5 (`bench`, `--vram-mb`),
    §7 (что дальше: деквант в ядре, attention), §8 (приёмка одной командой),
    §9 (диагностика); обновлены PLAN (E4-б), ARCHITECTURE, TESTING, README.

- **E4-а: шов под GPU и HIP через `dlopen`.** CPU остаётся дефолтом, сборка без
  ROCm не меняется.
  - `fulcrum-runtime::backend` — `Gemv`, `trait Backend`, `CpuBackend`;
    `dequant_row` переехал сюда (одна копия на весь проект). Поведение CPU не
    изменилось: логиты TinyLlama те же.
  - `fulcrum-runtime::hip` — `HipBackend`: кэш весов в VRAM, слоты `x`/`y`,
    запуск `gemv_f32` (grid `ceil(n_out/64)`, block 64), `describe()`.
  - Крейт `fulcrum-hip` (без зависимостей и без линковки с ROCm):
    `dlopen`/`dlsym`, `Hip::{load, load_lib, devices, alloc, copy_h2d/d2h,
    sync, module}`, `Buffer`, `Module`, `Kernel::launch`. Чужая библиотека
    диагностируется списком отсутствующих символов; `LibNotFound` — мягкая
    ошибка с подсказкой про `FULCRUM_HIP_LIB`.
  - CLI: `--backend cpu|hip|auto`, `--hsaco FILE`, `FULCRUM_HIP_MODULE`,
    `FULCRUM_HIP_LIB`; новая команда `fulcrum devices`. Явный `hip` без карты —
    exit 1 с причиной, `auto` — откат на CPU с объяснением.
  - Отказ при загрузке, если бэкенд не умеет формат хотя бы одного тензора
    (сообщение содержит имя тензора и подсказку `--backend cpu`).
  - Ядро `crates/fulcrum-runtime/kernels/hip/gemv_f32.hip` и
    `scripts/build-hip.sh` (`--genco --offload-arch=gfx906`, понятная ошибка без
    ROCm). **На реальной карте не запускалось** — см. [docs/HIP.md](docs/HIP.md).
  - Тесты: **109 → 133** (+1 doctest = 134 проверки). 4 юнит-теста dlopen-обвязки,
    5 сквозных на поддельной `libamdhip64.so` (считает настоящий `y = W·x`),
    5 юнит-тестов шва бэкендов, 5 паритетных (`crates/fulcrum-runtime/tests/backends.rs`),
    5 сквозных CLI на `devices`/`--backend`. Поддельная библиотека собирается
    тестами через `gcc`; нет `gcc` — тест пропускается.
  - Документация: [docs/HIP.md](docs/HIP.md) (устройство, контракт ядра, запуск,
    чек-лист приёмки на железе, диагностика), обновлены PLAN (E4-а), ARCHITECTURE,
    TESTING, README.

- **Тесты: 38 → 109** (108 тестов + doctest). Юнит-тесты на непокрытые модули и отдельный слой
  регрессионных проверок.
  - `crates/fulcrum-runtime/tests/forward.rs` — 12 тестов прямого прохода:
    разбор конфига, tied-output, детерминизм, KV-cache против полного
    пересчёта, эквивариантность перестановки словаря, F16-веса, отказы.
  - `crates/fulcrum-kernels/tests/golden_dequant.rs` — сверка декванта
    Q2_K/Q4_K/Q5_K/IQ2_XXS с эталоном **ggml** (8 блоков на формат, `1e-6`).
  - `crates/fulcrum-gguf/tests/parse.rs` — выравнивание (32/64/1024),
    смещения тензоров, обрезка файла, чужая версия/magic.
  - `crates/fulcrum-tokenizer/tests/edges.rs` — byte-fallback, `<0xXX>`,
    спец-токены, отказ на BPE.
  - `crates/fulcrum-cli/tests/cli.rs` — сквозные проверки CLI: коды возврата,
    форматы вывода, воспроизводимость при фиксированном `--seed`.
  - `crates/fulcrum-cli/tests/golden_forward.rs` — «золотые» выводы на
    синтетической модели, обновление через `FULCRUM_BLESS=1`.
  - `crates/fulcrum-server/tests/http_edges.rs` — query-строка, 404, POST,
    пустой запрос, `Content-Length` = тело.
  - `broken_pipe_is_not_a_panic` — `fulcrum inspect | head` не падает на `EPIPE`.
- Демо без скачивания весов: `scripts/demo.sh` (Docker или локально),
  `cargo run --example demo_model` → демо-модель 311 КБ, `docs/DEMO.md`
  со сценариями и диагностикой; smoke-проверка образа в CI.
- Крейт `fulcrum-testkit` (dev-only, std): `GgufBuilder`, `Synth::tiny()`,
  детерминированные генераторы, f16-утилиты, временные файлы.
- Документация: `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `docs/TESTING.md` (пирамида, карта тестов, работа с эталонами),
  `docs/README.md` (индекс), шаблон PR и шаблоны issue.
- CI: `cargo test --workspace --locked --all-targets`, кэш cargo, smoke-проверка
  релизного бинарника, отмена устаревших прогонов; `rust-toolchain.toml`.

### Изменено

- CLI-вывод не паникует на закрытом пайпе (`out!`/`outn!` вместо `println!`),
  после текста генерации печатается перевод строки — сводка не прилипает.
- `docker-compose.yml`: `FULCRUM_PORT`/`FULCRUM_NAME` для порта и имени
  контейнера; порт по умолчанию 8090.
- В `Cargo.toml` объявлен MSRV `rust-version = "1.73"`, крейты наследуют
  `repository` и `rust-version` из workspace.
- Убраны предупреждения сборки: `#[allow(non_camel_case_types)]` для `DType`
  (имена обязаны совпадать с ggml), удалён неиспользуемый код в рантайме.
- README: бейджи CI, актуальные ссылки на `docs/`, раздел про тесты и участие.

## [0.1.0] — 2026-12-09

Первый работающий срез: **форвард реальной модели на CPU**.

### Добавлено

- `fulcrum-gguf` — читатель GGUF v1–v3: метаданные, таблица тензоров,
  выравнивание data-секции, потоковое чтение тензоров.
- `fulcrum-tokenizer` — SPM-токенизатор (llama): жадный longest-match,
  byte-fallback, BOS/EOS, chat-template.
- `fulcrum-kernels` — CPU-эталон f32: tiled GEMM, numerically-stable softmax,
  single-head attention с causal-маской, RMSNorm, top-k MoE-гейт;
  деквант `F32/F16/BF16/Q2_K/Q4_K/Q5_K/IQ2_XXS` (порт из llama.cpp).
- `fulcrum-runtime` — прямой проход Llama-архитектуры (GQA, RoPE, SwiGLU,
  tied output) с KV-cache; `LlamaModel::load/forward/eval_tokens`.
- `fulcrum-server` — веб-монитор на std TCP: HTML-страница <8 КБ,
  `GET /api/stats`, `GET /health`, метрики amdgpu/sysfs и `/proc`.
- `fulcrum-cli` — `inspect`, `tokenize`, `generate`, `logits`, `tensor`, `serve`.
- `install.sh` — первичная установка: тулчейн → сборка `--locked` → тесты,
  опции `--debug/--no-test/--check/--run/--bind/--install-bin`.
- Docker: сборка на `rust:1-alpine` (musl, статический бинарь), рантайм
  `alpine:3.21`, non-root uid 10001, `HEALTHCHECK`; публикация образа
  `fastforsage/fulcrum` через GitHub Actions (теги `latest`, ветка, `sha-*`,
  `pr-*`, `X.Y.Z`).
- Документация: `docs/ARCHITECTURE.md` (со схемой), `docs/PLAN.md`
  (этапы E0–E5, роли R1–R6, матрица ответственности), `README.md`.

### Проверено

- TinyLlama 1.1B IQ2_XXS (2.06 bpw, 322 МБ) генерирует осмысленный текст;
  ~0.3 ток/с на 2 ядрах (≈2.2 Гфлоп/токен) — скалярный эталон без SIMD.
- Деквант строк сверен с `ggml` побайтово; логиты на F32-модели совпадают с
  llama.cpp в пределах `1e-4` (только порядок суммирования).

### Известные ограничения

- `Q3_K`, `Q6_K`, `Q8_0`, `IQ2_XS`, `IQ3_XXS` не подключены — `generate`
  на таких файлах вернёт ошибку.
- GPU (gfx906/HIP) не начат — этап E4.
- Переполнение `ctx` в `forward` — паника индексации, а не `Result`.
- BPE-токенизатор не реализован (только SPM).
