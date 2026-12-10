# Архитектура Fulcrum

Собственный инференс-движок для AMD `gfx906` (MI50 / MI60 / Radeon VII).
Документ описывает то, **что уже написано** (E0–E3-г), и те места, куда
встраиваются следующие этапы (E4 — GPU/HIP, E5 — MoE/сервер/стриминг).

Связанные документы: [README](../README.md) — установка и запуск,
[docs/PLAN.md](PLAN.md) — этапы и роли.

---

## 1. Принципы

| Принцип | Как соблюдается |
|---|---|
| **Только Rust std** | В `Cargo.toml` нет ни одной внешней зависимости; HTTP-сервер, JSON, парсер GGUF, SPM- и BPE-токенизаторы — свои |
| **Сначала эталон, потом GPU** | CPU-путь полностью рабочий и является эталоном для GPU-ядер: расхождение проверяется числами, а не глазами |
| **Квантованные веса — на лету** | Файл модели читается целиком в память, но f32-копий матриц нет: GEMV деквантует строку в буфер и сразу считает скалярное произведение |
| **Один бинарь** | `fulcrum` умеет `inspect / tokenize / generate / logits / tensor / serve`; Docker-образ — тот же бинарь на `scratch`-подобной базе |
| **Документация и код по-русски** | Комментарии, сообщения об ошибках, README, docs — русский |
| **Проверяемость** | Всё, что можно, сверяется с `llama.cpp` (деквант — побайтово, логиты — числом); методика в §10 |

---

## 2. Общая схема

![Архитектура Fulcrum](architecture.png)

То же текстом (удобно читать в терминале и в diff):

```
┌────────────────────────────────────────────────────────────────────────┐
│                          бинарь fulcrum (cli)                          │
│  inspect · tokenize · generate · logits · tensor · serve               │
└───────┬───────────────────────────────────────┬────────────────────────┘
        │                                       │
        │ generate                              │ serve [--model …]
        ▼                                       ▼
┌─────────────────────────┐            ┌──────────────────────────────┐
│  fulcrum-runtime        │◄───────────┤  fulcrum-server              │
│   llama.rs              │  Engine    │   lib.rs  роутер, SSE, HTML  │
│    реальные веса GGUF   │  открывает │   engine.rs  модель+сэмплер  │
│   lib.rs                │  модель    │   sysfs /sys/class/drm       │
│    мини-GPT на синтет-  │            │   /proc/loadavg, /proc/meminfo│
│    весах (эталон E2)    │            │   TCP/HTTP на 0.0.0.0:8090   │
└───────┬──────────┬──────┘            └──────────────────────────────┘
        │          │
        │          └──────────────────┐
        ▼                             ▼
┌─────────────────────────┐   ┌──────────────────────────┐
│  fulcrum-kernels        │   │  fulcrum-tokenizer       │
│   quant.rs   деквант    │   │   SPM / BPE (Qwen, L3)   │
│   lib.rs     matmul,    │   │   encode/decode,         │
│              softmax,   │   │   dummy-prefix «▁»       │
│              rms_norm,  │   └────────────┬─────────────┘
│              attention, │                │
│              moe_gate   │                │
└───────┬─────────────────┘                │
        │                                  │
        ▼                                  ▼
┌──────────────────────────────────────────────────────────┐
│  fulcrum-gguf                                            │
│   шапка v3, метаданные (Value), таблица тензоров          │
│   DType: F32/F16/BF16/Q2_K/Q4_K/Q5_K/IQ2_XXS, row_bytes  │
└──────────────────────────┬───────────────────────────────┘
                           ▼
                     *.gguf (322 МБ для TinyLlama IQ2_XXS)
```

Зависимости строго вниз: `cli → {runtime, server, tokenizer}`, `server →
{runtime, tokenizer, gguf}`, `runtime → {kernels, hip} → gguf`, `tokenizer →
gguf`. Обратных зависимостей нет: сервер не знает про CLI, а рантайм — про
HTTP. Модель в сервер приходит «снаружи» — `cli` собирает бэкенд (CPU/HIP по
флагам) и отдаёт его в `Engine::open`, поэтому `serve` и `generate` считают
одним и тем же кодом с одинаковыми числами.
GPU-бэкенд и появился именно так — внутри `runtime`, не затронув ни формат
файлов, ни CLI: `fulcrum-hip` знает только про `dlopen`, `fulcrum-runtime`
выбирает бэкенд, `cli` передаёт флаг.

---

## 3. Крейты и ответственность

| Крейт | Файл(ы) | Что делает | Чего не делает |
|---|---|---|---|
| `fulcrum-gguf` | `lib.rs` | разбор шапки GGUF v3, метаданные во `Value`, таблица тензоров, `DType` (block/row_bytes), чтение байтов тензора | не деквантует, не знает про архитектуру модели |
| `fulcrum-tokenizer` | `lib.rs`, `bpe.rs` | словарь из метаданных, `encode`/`encode_prefixed`/`decode`/`decode_bytes`: SPM (`▁`, longest-match) и BPE (байтовый алфавит, мержи, пре-токенизация) | не считает логиты |
| `fulcrum-kernels` | `lib.rs`, `quant.rs`, `iq2xxs_tables.rs` | деквант Q2_K/Q4_K/Q5_K/IQ2_XXS, GEMM/softmax/rms_norm/attention/MoE-гейт на f32, таблицы IQ2 | не читает файлы, не держит состояние |
| `fulcrum-runtime` | `llama.rs`, `backend.rs`, `hip.rs`, `lib.rs` | `LlamaConfig` из метаданных, `Weight`, `LlamaModel`: загрузка, KV-cache, `forward`, `eval_tokens`, сэмплинг; шов бэкендов (`Gemv`, `Backend`, `CpuBackend`) и `HipBackend`; плюс мини-GPT эталон E2 | не парсит CLI-аргументы |
| `fulcrum-hip` | `lib.rs` | HIP через `dlopen`: устройства, память, модули, запуск ядер; ничего не знает про GGUF | не линкуется с ROCm, не решает, что считать |
| `fulcrum-server` | `lib.rs`, `engine.rs` | сбор метрик (GPU/CPU/RAM/uptime), HTML за <8 КБ, `/api/stats`, `/health`; роутер HTTP (`/v1/models`, `/v1/completions` c SSE, `/api/generate`); `engine.rs` — модель, сэмплер, потоковая выдача, отмена | не выбирает бэкенд и не читает CLI-флаги (бэкенд приходит извне) |
| `fulcrum-cli` | `main.rs` | разбор аргументов, все команды, форматирование вывода | не содержит математики |

---

## 4. Путь одного токена (generate)

```
"Once upon a time"
      │  Tokenizer::encode_prefixed(add_bos = true)
      ▼
 [1, 9038, 2501, 263, 931]        ← SPM + dummy-prefix (иначе первое слово → <unk>)
      │
      │  LlamaModel::eval_tokens — по одному токену, pos = 0..n-1
      ▼
 ┌─────────────────────── forward(token, pos) ───────────────────────────┐
 │  x = embed_row(token)                       q2_K → f32, d = 2048       │
 │  для 22 слоёв:                                                         │
 │     h    = rms_norm(x) · attn_norm.weight   (eps = 1e-5)               │
 │     q,k,v= W·h                             GEMV: деквант строки → dot  │
 │     q,k  = rope(q,k,pos)                   NORMAL: пары (2i, 2i+1)     │
 │     KV   : k,v → cache[li][pos]            GQA: голова q → kv h/8       │
 │     attn = Σ_t softmax(q·k_t/√64) · v_t    causal, t ≤ pos             │
 │     x   += Wo · attn                                                   │
 │     h    = rms_norm(x) · ffn_norm.weight                               │
 │     x   += Wd · (silu(Wg·h) ⊙ Wu·h)         SwiGLU                     │
 │  h     = rms_norm(x) · output_norm.weight                              │
 │  logits = Wout · h                          q5_K → 32000 значений      │
 └────────────────────────────────────────────────────────────────────────┘
      │
      ├─ greedy: argmax            (--greedy, temp = 0)
      └─ сэмплинг: temp + top-k + LCG(seed)   (по умолчанию temp 0.8, seed 42)
      ▼
   id → Tokenizer::decode → stdout; id скармливается обратно (pos += 1)
```

Контекст ограничен `cfg.ctx` (из `llama.context_length`): промпт обрезается до
`ctx − n − 2`, KV-cache статический.

---

## 5. Внутреннее устройство форварда

### 5.1 Веса как «смещение + шаг строки»

```
Weight { dtype, in_dim, out_dim, row_bytes, abs_offset }   // runtime/llama.rs
```

`abs_offset = data_offset + tensor.offset`, `row_bytes` считает `DType`
(`in_dim / block · bytes_per_block`). Модель целиком лежит в `Vec<u8>`, любую
строку можно взять срезом — без копирования и без выравнивания на диск.

### 5.2 GEMV: деквант в буфер и скалярное произведение

```
        строка r матрицы W (row_bytes байт)
                 │
                 ▼
   dequant_row(dtype, row, buf[..in_dim])      ← 256 значений на блок
                 │
                 ▼
        acc = Σ_i buf[i] · x[i]                f32, без накопления в f16
                 │
                 ▼
              y[r] = acc
```

Одна и та же функция обслуживает `token_embd`, `q/k/v`, `Wo`, `Wg/Wu/Wd` и
`Wout` — матриц разных типов в одном файле сколько угодно.

С E4 этот участок спрятан за трейтом: `dequant_row` живёт в
`runtime/src/backend.rs` и вызывается `CpuBackend`; `HipBackend` делает то же
самое на GPU. Модель передаёт бэкенду `Gemv { name, dtype, rows, row_bytes,
n_out, x }` и не знает, где считается. Подробности — [HIP.md](HIP.md).

**Потоки (E5).** `CpuBackend` делит работу между потоками *по строкам* матрицы:
поток получает непрерывный кусок `rows` и считает те же `dequant_row` + `dot`
для своих строк. Внутри строки порядок суммирования не меняется, поэтому
результат побитово совпадает с однопоточным (тесты
`threads_do_not_change_numbers`, `threads_more_than_rows_is_fine`), а
дополнительная синхронизация — только «дождаться всех» в конце вызова. Именно
поэтому многопоточность можно включить по умолчанию: она не меняет числа, а
значит не требуют нового эталона PPL. Число потоков берётся из
`--threads N` / `FULCRUM_THREADS` (clamp 1…32, по умолчанию — все ядра).

### 5.3 KV-cache и GQA

```
k, v : Vec<f32> длиной n_layers · ctx · n_kv_heads · d_head

адрес:  li · ctx · n_kv · dh  +  pos · n_kv · dh  +  kv_head · dh
        └── слой ──┘             └ позиция ┘          └ голова ┘
```

Голова запроса `h` читает kv-голову `h / (n_heads / n_kv_heads)` — для
TinyLlama 32/4 это `h / 8`. Масштаб скоров — `1/√d_head` (как
`kq_scale = 1/sqrt(n_embd_head)` в llama.cpp).

### 5.4 Что уже проверено на реальных весах

TinyLlama 1.1B, 22 слоя, `d = 2048`, heads 32/4, ff 5632, ctx 2048, vocab 32000,
201 тензор, `data_offset = 736224`, файл 322 591 712 Б (IQ2_XXS, 2.06 bpw).

| Проверка | Результат |
|---|---|
| Деквант Q2_K / Q4_K / Q5_K / IQ2_XXS против `ggml` | 0 расхождений на 2048 значениях строки |
| Логиты на f32-модели против llama.cpp | ≤ 1e-4 (порядок суммирования) |
| Логиты на квантованной модели | 1e-3…1e-1: llama.cpp квантует *активации* в Q8_K, у нас они f32 |
| Генерация | «Once upon a time, the world was a place of mystery and wonder…» |

Подробности методики — §10.

---

## 6. Поддержка форматов

| Тип | Байт на 256 весов | Статус |
|---|---|---|
| `F32` | — | есть |
| `F16` | — | есть |
| `BF16` | — | есть (bf16 = старшие 16 бит f32, `dequant_bf16`) |
| `Q2_K` | 84 | есть |
| `Q4_K` | 144 | есть |
| `Q5_K` | 176 | есть |
| `Q6_K` | 210 | есть |
| `IQ2_XXS` | 66 | есть (таблицы `iq2xxs_tables.rs`) |
| `Q3_K`, `Q4_0/1`, `Q5_0/1`, `Q8_0`, `Q8_K` | 110 / 18 / 20 / 22 / 24 / 34 / 292 | есть |
| `IQ4_NL` | 18 Б на 32 | есть: нелинейная таблица `KVALUES_IQ4NL` (`kvalues_iq4nl` из ggml) |
| `IQ4_XS` | 136 | есть: та же таблица, шкала 32-группы — 6 бит минус 32 (8 подблоков) |
| `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ1_M`, `IQ2_S` | 74 / 98 / — | **нет**: `inspect` назовёт формат, `generate` откажет |

Раскладки блоков, на которых уже спотыкались (обе — регрессионные тесты):

* **Q5_K**: `d, dmin, scales[12], qh[32], qs[128]` — `qh` идёт **до** `qs`;
* **IQ2_XXS**: `qs` трактуется как `uint16_t[32]`, поэтому группы по 32 значения
  идут с шагом **8** байт, а не 4.

---

## 7. Память и производительность

| Что | Сколько |
|---|---|
| Файл модели (TinyLlama IQ2_XXS) | 322 МБ — целиком в `Vec<u8>` |
| KV-cache | 22 · 2048 · 4 · 64 · 4 Б · 2 (k и v) ≈ 46 МБ |
| Буферы активаций на токен | ~10 векторов по 2048–5632 f32 ≈ 250 КБ |
| Скорость (2 ядра, скалярно) | ~0.3 ток/с ≈ 0.7 Гфлоп/с при ~2.2 Гфлоп на токен |

Узкое место очевидно: скалярный `dequant + dot` в один поток. Что даст
ускорение без смены архитектуры (E5, роль R1):

1. распараллелить `gemv` по строкам через `std::thread::scope` (ожидаемо ×N ядер);
2. деквант блока один раз для нескольких выходных строк (переиспользование `h`);
3. целевой `#[cfg(target_arch)]` SIMD/`f32x8`; на x86 — AVX2, на gfx906 — HIP-ядро
   (E4-а: ядро и проводка есть, на железе не измерялось — [HIP.md](HIP.md)).

---

## 8. Токенизатор

`fulcrum-tokenizer` — два вида словарей, тип берётся из `tokenizer.ggml.model`:

**SPM** (`llama`, `spm`, `sentencepiece`):

* словарь и скоры берутся из `tokenizer.ggml.tokens` / `.scores`;
* `encode_prefixed(text, add_bos)` подставляет dummy-prefix `▁` — без него
  первое слово распадается в `<unk>`;
* не нашли кусок — байтовый фолбэк через `<0xXX>`;
* `decode(ids)` собирает байты и снимает `▁` → пробел.

**BPE** (`gpt2`) — `bpe.rs`, перенос `llama-vocab.cpp` + `unicode.cpp`:

* байты текста → символы GPT-2 (`bytes_to_unicode`), поэтому в словаре
  лежат строки вида `Ġthe`;
* пре-токенизация по `tokenizer.ggml.pre` (gpt2 / llama3 / qwen2 / qwen35 /
  starcoder); незнакомый тип — gpt2-раскладка как наиболее близкая;
* мержи из `tokenizer.ggml.merges`: сливаем пару с наименьшим рангом, при
  равенстве — левую; у `llama3`/`qwen4` (`ignore_merges`) слово берётся целиком;
* спец-токены (`token_type` 3/4) распознаются в тексте до мержей;
* `decode`/`decode_bytes` — обратная байтовая таблица; недописанный UTF-8
  хвост движок придерживает, чтобы кириллическая буква не рвалась на два куска;
* эталон — `tests/bpe_parity.rs` (id сверяются с `llama_tokenize`).

---

## 9. CLI, сервер, инфраструктура

| Команда / файл | Что делает |
|---|---|
| `fulcrum inspect <gguf>` | шапка, раскладка по VRAM/RAM, оценка ток/с; `--json`, `--tensors`, `--metadata` |
| `fulcrum tokenize <gguf> <text>` | id + куски |
| `fulcrum generate <gguf> [prompt] [--n 32] [--temp 0.8] [--seed 42] [--greedy] [--ctx N] [--show-ids] [--backend cpu\|hip\|auto] [--hsaco FILE]` | генерация |
| `fulcrum devices` | что видит HIP: библиотека, устройства, VRAM, версия (без GPU — объяснение) |
| `fulcrum logits <gguf> <id,id,…>` | отладка: `ids:`, `first8:`, `top5:` — сверка с эталоном |
| `fulcrum tensor <gguf> <name> [row]` | отладка: деквант строки тензора (mean/std/first8) |
| `fulcrum serve [addr] [--model FILE] [--backend …] [--threads N] [--ctx N]` | монитор на `0.0.0.0:8090`: `/`, `/api/stats`, `/health`; с `--model` ещё `/v1/models`, `/v1/completions` (JSON и SSE), `/api/generate` |
| `install.sh` | тулчейн → сборка `--locked` → тесты; `--run`, `--check`, `--install-bin` |
| `Dockerfile` | `rust:1-slim-bookworm` (бинарь) → база с ROCm под gfx906, ядро `.hsaco` собирается внутри, uid 10001, `WORKDIR /models` |
| `docker-compose.yml` | единственный стек: `fulcrum:gfx906`, `/dev/kfd`, порт 8090, `read_only` rootfs, tmpfs `/tmp`, healthcheck, `/sys/class/drm:ro` |
| `.github/workflows/build.yml` | `cargo test` + сборка на каждый PR и пуш в `main` |
| `.github/workflows/docker.yml` | стадия + smoke на каждый PR; push `fastforsage/fulcrum` только по тегу `v*` (semver, `latest`, `sha-*`) |

### 9.1 HTTP-API генерации (E5)

```
TcpListener ──► поток на соединение ──► read_request (строка + заголовки + тело)
                                            │
        ┌───────────────────────────────────┼──────────────────────────────┐
        ▼                                   ▼                              ▼
  "/" PAGE (HTML)              "/api/stats","/health"          "/v1/models",
                                                              "/v1/completions",
                                                              "/api/generate"
                                                                     │
                                                                     ▼
                                            Engine (Mutex<LlamaModel> + Tokenizer)
                                                 │  generate(prompt, &GenOpts, emit)
                                                 ▼
                                     emit(&str) -> bool : true = дальше,
                                                          false = клиент ушёл
```

* `engine.rs` держит модель в `Mutex` (у `forward` `&mut self`, соединения —
  разные потоки), снимает `ModelInfo` при загрузке и хранит счётчики токенов и
  микросекунд для ток/с — монитор не лезет в занятый мьютекс.
* `temperature = 0` → argmax, поэтому `POST /v1/completions` даёт тот же текст,
  что `fulcrum generate --greedy` (тест в `tests/api.rs`).
* `stream: true` → `200` + `Content-Type: text/event-stream`, кадр на токен, в
  конце кадр с `finish_reason` и `[DONE]`. `Content-Length` не ставится,
  соединение закрывается после последнего кадра.
* Отмена — это `emit`, вернувший `false`; сервер возвращает
  `finish_reason:"cancelled"` и освобождает модель. Тот же механизм сработает и
  на GPU: отмена происходит между `forward`, а не внутри ядра.
* Без `--model` `Engine` нет: `/v1/*` отвечают `503`, монитор живёт как раньше.
* Текст собирается декодированием всего ответа с выдачей только нового хвоста —
  так байтовый fallback токенизатора не рвёт UTF-8 на границе токена.

---

## 10. Диагностика и сверка с эталоном (E3-г)

Три уровня проверки, от простого к точному:

```
уровень 1 ─ fulcrum tensor  ↔  deq (ggml to_float)      деквант строки, побайтово
уровень 2 ─ fulcrum logits  ↔  dump (llama.cpp)         логиты по одним id
уровень 3 ─ f32-модель      ↔  llama.cpp на том же файле   чистая математика, 1e-4
```

Приёмы, которые сэкономили время (и которые стоит помнить):

* **Подмена `output.weight` на единичную матрицу** — логиты llama.cpp становятся
  её скрытым состоянием `h3`, то есть появляется оракул для промежуточных векторов.
* **Бисекция по слоям**: подмножество тензоров пишется в новый GGUF с другим
  `block_count` (1, 2, 3, …) — llama.cpp грузит ровно столько слоёв.
* **Нейтрализация куска модели**: занулить `attn_output`/`ffn_down` в копии файла —
  и видно, какая часть слоя расходится.
* **Позиции в батче надо ставить явно**: `llama_batch_ext_add_token` сам их не
  выставляет, нужен `llama_batch_ext_set_pos`, иначе все токены идут с `pos = 0`,
  RoPE не крутится, и кажется, что расходится attention.

Регрессии на найденные баги: `q5_k_layout_qh_before_qs`,
`iq2_xxs_group_stride_is_8_bytes` (`crates/fulcrum-kernels/src/quant.rs`), а также
`golden_dequant` (`crates/fulcrum-kernels/tests/`) — сверка всех четырёх квантов
с `ggml` на зафиксированных блоках. Методика и допуски — в
[TESTING.md](TESTING.md).

---

## 11. Куда встроен GPU (E4-а)

Точки расширения выбраны так, чтобы CPU-путь остался эталоном:

```
                 ┌──────────────────────────────┐
                 │  runtime: forward()          │
                 └──────────────┬───────────────┘
                                │  gemv(w, x, y) / attention(...)
                 ┌──────────────▼───────────────┐
                 │  trait Backend               │   ← E4-а: есть gemv
                 │    fn gemv(&self, …)         │
                 │    fn attention(&self, …)    │   ← E4-в, ещё нет
                 ├───────────────┬──────────────┤
                 │ CpuBackend    │ HipBackend   │
                 │ (текущий код) │ dlopen(libamdhip64.so), hsaco
                 └───────────────┴──────────────┘
```

Правила для E4: (1) HIP подключается через `dlopen`, чтобы сборка без ROCm
оставалась рабочей; (2) ядра пишутся отдельными файлами gfx906 (ассемблер/WMMA);
(3) каждое GPU-ядро обязано давать расхождение с CPU-эталоном в заданном
допуске — иначе не мержится; (4) дефолт остаётся CPU, GPU — по флагу.

Состояние на E4-а: сделаны (1) и (4) полностью, (3) — на поддельной
`libamdhip64.so` (паритет `1e-6` против CPU, тот же top-1), (2) — скалярное
ядро `gemv_f32` (`crates/fulcrum-runtime/kernels/hip/gemv_f32.hip`), на железе
не проверено. Квантованный GEMV и attention — E4-б/в. Детали —
[HIP.md](HIP.md).

---

## 12. Ограничения текущей версии

* архитектуры `llama`, `qwen3`, `qwen3moe` (проверяется в
  `LlamaConfig::from_gguf`); `deepseek2`, `gemma`, `llama4` — отказ;
* кванты: см. §6; `Q3_K`/`Q8_0`/`IQ4_XS`/`IQ2_XS`/`IQ3_XXS` вариантов нет;
* нет батчинга, стриминга (SSE), отмены генерации, `--parallel`;
* сервер не отдаёт модель — только метрики;
* скорость ~0.3 ток/с — это эталон, а не продукт;
* GPU: ускоряется только GEMV (F32 — как есть, кванты — через деквант на CPU
  в VRAM, бюджет `--vram-mb`); внимание считается на CPU, KV-cache живёт в RAM,
  на реальной карте путь не запускался ([HIP.md](HIP.md));
* модель читается в RAM целиком (mmap не используется: `std` без `unsafe`).

---

## 13. Структура репозитория

```
.
├── README.md                  # установка, запуск, Docker, кванты
├── CONTRIBUTING.md            # правила участия, тесты, релизы
├── SECURITY.md / CODE_OF_CONDUCT.md / CHANGELOG.md
├── docs/
│   ├── README.md              # индекс документации по ролям
│   ├── ARCHITECTURE.md        # этот файл
│   ├── architecture.png       # схема (этот документ, §2)
│   ├── PLAN.md                # этапы, роли, оценки, риски
│   ├── plan.png               # матрица «этапы × роли»
│   ├── TESTING.md             # пирамида тестов, эталоны, допуски
│   └── tools/                 # генераторы картинок и фикстур (docs-only)
├── install.sh                 # первичная установка
├── Dockerfile                 # rust:1-alpine → alpine:3.21
├── docker-compose.yml
├── rust-toolchain.toml        # единый тулчейн (stable) для локальной сборки и CI
├── Cargo.toml                 # workspace, MSRV 1.73, без внешних зависимостей
└── crates/
    ├── fulcrum-gguf/          # читатель GGUF v3            (+ tests/parse.rs)
    ├── fulcrum-tokenizer/     # SPM + BPE (+ tests/edges.rs, bpe_parity.rs)
    ├── fulcrum-kernels/       # деквант + CPU-ядра (f32)      (+ tests/golden_dequant.rs)
    ├── fulcrum-runtime/       # forward Llama + KV-cache + бэкенды (+ tests/forward.rs, backends.rs)
    │                          # kernels/hip/gemv_f32.hip — ядро gfx906
    ├── fulcrum-hip/           # HIP через dlopen (без ROCm в сборке) (+ tests/stub.rs)
    ├── fulcrum-server/        # монитор + HTTP-API генерации  (+ tests/http_edges.rs, api.rs)
    ├── fulcrum-cli/           # бинарь fulcrum                (+ tests/cli.rs, golden_forward.rs)
    └── fulcrum-testkit/       # тестовый каркас: GgufBuilder, Synth (dev-only, в релиз не входит)
```

---

## 14. Тесты как часть архитектуры

Тестовая стратегия вынесена в [TESTING.md](TESTING.md), здесь — то, что важно
для понимания устройства:

* **Эталон живёт отдельно от кода.** `crates/fulcrum-kernels/tests/fixtures/`
  содержит значения, посчитанные `ggml`, а не нами; совпадение требуется с
  точностью `1e-6`. Изменение декванта без изменения эталона — регресс.
* **«Золотые» выводы фиксируют поведение целиком.** Синтетическая модель из
  `fulcrum-testkit` (`Synth::tiny()`) одинакова на всех машинах, поэтому
  `logits`/`tensor`/`tokenize`/`generate` сравниваются построчно
  (`crates/fulcrum-cli/tests/data/`). Обновление — только через
  `FULCRUM_BLESS=1` и с просмотром диффа.
* **Инварианты вместо примеров.** Например, tied-output обязан давать те же
  логиты, что явный `output.weight`; перестановка строк словаря обязана
  переставлять логиты ровно так же; `reset()` + повторный прогон обязан
  совпасть с инкрементальным проходом через KV-cache.
* **Тестовая модель — данные, а не код.** `fulcrum-testkit` собирает валидный
  GGUF v3 в памяти, поэтому тесты не требуют ни сети, ни скачанных весов.
