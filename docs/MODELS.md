# Модели: что грузим, чего требуем и чего не хватает

Документ про загрузку: какие архитектуры понимает движок, какие параметры
GGUF ему обязательны, что он подставляет по умолчанию и как узнает, что файл
не подходит. Плюс — конкретный список моделей, которые стоит скачать для
проверки на gfx906.

## 1. Что понимаем

| Архитектура (`general.architecture`) | Граф | Проверено |
|---|---|---|
| `llama`, `mistral`, `qwen2`, `qwen3`, `tinyllama`, `yi`, `stablelm`, `smollm` | llama-семейство: RMS-нормы, RoPE, GQA, плотная FFN или эксперты | тесты `forward.rs`, сверка логитов |
| `mixtral`, `qwen2moe`, `qwen3moe`, `qwen3next` | то же + MoE (`ffn_*_exps`, роутер `ffn_gate_inp`) | `tests/moe.rs`, `tests/plan.rs` |
| прочие имена с той же раскладкой | грузим, но пишем в лог «архитектура незнакома, сверимся по тензорам» | `forward.rs` |
| `gemma*`, `deepseek*`, `phi*`, `falcon`, `mpt`, `gpt2`, `gptneox`, `bloom`, `lfm*`, `bert`-подобные | **не** грузим: другая формула (норма `1+w`, MLA, своя раскладка qkv) | отказ с причиной |
| `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp` | **не** грузим: гибридное внимание (линейные слои gated delta net + полное внимание раз в N слоёв, гейт на выходе внимания) | отказ с причиной «нужен отдельный граф» |

Список поддерживаемых имён — в коде (`llama::KNOWN_ARCHS`), оттуда же он
попадает в оба сообщения об отказе (`llama::supported_archs_list`): «архитектура
«gemma3» не поддерживается: … Читаем: llama, mistral, …, smollm (и любая другая
с той же раскладкой тензоров)». Так не приходится угадывать, подойдёт ли файл.

Словари: SentencePiece (`tokenizer.ggml.model = llama`/`spm`) и BPE
(`gpt2`/`bpe`) — см. `crates/fulcrum-tokenizer/src/bpe.rs`.

### Кванты

Читаем (деквант в f32 на CPU, см. `crates/fulcrum-kernels/src/quant.rs`):

| Семейство | Форматы | Комментарий |
|---|---|---|
| без потерь | `F32`, `F16`, `BF16` | BF16 — конвертеры встречаются редко, но бывает |
| legacy | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` | Q8_0 — то, с чего начинали на gfx906 |
| K-кванты | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` | **`Q4_K_M`/`Q4_K_S` — основной формат** |
| IQ | `IQ2_XXS`, `IQ4_NL`, `IQ4_XS` | **`IQ4_XS` (то, что обычно и значит «IQ4») работает** |

Не читаем — и говорим об этом до первого токена, с именем тензора и советом,
на что заменить: `Q8_1`, `IQ1_S/M`, `IQ2_S/XS`, `IQ3_S`, `TQ1_0/2_0`, `MXFP4`.
Для `IQ3_S`/`IQ2_S`/`MXFP4` подсказка прямо предлагает `Q4_K_M` или `IQ4_XS`.
Все идентификаторы форматов сверены с ggml (`DType::from_u32`), включая редкие:
раньше `I64`/`F64` были перепутаны местами — теперь номера как в спецификации.

Список форматов — не «на глаз»: тест `supported_names_match_the_dequantiser`
проходит по всем номерам `DType` и требует, чтобы подсказка «формат не
поддержан» совпадала с реально работающим деквантом.

## 2. Контракт: что обязательно, а что по умолчанию

Проверяется до чтения весов — по шапке, мгновенно даже на 26-гиговом файле
(`crates/fulcrum-runtime/src/contract.rs`).

**Обязательно** (нет — не грузимся):

| Ключ | Что это |
|---|---|
| `general.architecture` | имя архитектуры; из него строятся все остальные ключи |
| `<arch>.block_count` | число слоёв |
| `<arch>.embedding_length` | `d_model` |
| `<arch>.attention.head_count` | число голов внимания |
| `<arch>.feed_forward_length` | ширина FFN (у MoE — `expert_feed_forward_length` + `expert_count`, `expert_used_count`) |
| `tokenizer.ggml.model` / `.type` и `tokenizer.ggml.tokens` | словарь — обязателен для генерации, **но не для загрузки весов** (`logits`/`ppl` на готовых токенах работают) |

**По умолчанию** (нет — грузимся, но пишем в лог, какое значение взяли):

| Ключ | Берём | Когда так бывает |
|---|---|---|
| `<arch>.attention.head_count_kv` | `= head_count` (MHA) | файлы без GQA-информации |
| `<arch>.context_length` | 2048 | урезанные конвертеры |
| `<arch>.attention.layer_norm_rms_epsilon` | 1e-5 | llama-семейство почти всегда так |
| `<arch>.rope.freq_base` | 10000 | длинноконтекстные модели задают 1e6 явно |
| `<arch>.rope.dimension_count` | `d_model / head_count` | ppl-варианты RoPE |
| `<arch>.expert_weights_scale` | 1.0 | Qwen3-MoE |

**Тензоры**: `token_embd.weight`, `output_norm.weight`, и на слое —
`attn_norm`, `ffn_norm`, `attn_q/k/v`, `attn_output` плюс либо `ffn_gate/up/down`
(плотная), либо `ffn_gate_inp` + `ffn_{gate,up,down}_exps` (MoE). `output.weight`
не обязателен: без него выход привязан к эмбеддингам (tied). Per-head нормы
`attn_q_norm`/`attn_k_norm` нужны, если они есть в файле (Qwen3).

MoE определяется по двум признакам сразу — тензоры `_exps` **или**
`expert_count` в метадате. Иначе файл с потерянными экспертами выглядел бы
«плотной моделью без ffn_gate/up/down», и сообщение было бы про не ту болезнь.

## 3. Как посмотреть, чего не хватает

```bash
fulcrum inspect model.gguf --check          # параметры + тензоры + вердикт
fulcrum inspect model.gguf --check --json   # то же машинно: missing_params, params[].state
fulcrum inspect model.gguf --tensors --metadata   # что в файле вообще есть
FULCRUM_MODEL=model.gguf fulcrum doctor     # строка «контракт» рядом с «модель»
```

Пример: нет `attention.head_count` — видно и ключ, и зачем он нужен:

```
архитектура: llama
параметры:    9 есть, 0 по умолчанию, 1 нет
  ✗ llama.attention.head_count — число голов внимания (n_heads)
      длина головы = d_model / n_heads; что делать: ключ есть в любом настоящем GGUF…
```

В сервере та же диагностика попадает в журнал **до** загрузки весов — вкладка
«журнал» и `docker logs`:

```
контракт модели: не подходит
  · нет llama.attention.head_count — число голов внимания (n_heads); …
```

При удаче — одна строка: `контракт модели: архитектура «qwen3», параметров на
месте 12/12, тензоров 10/10; по умолчанию: rope.dimension_count=64`.

## 4. Что скачать с Hugging Face (для проверки на gfx906)

Ниже — по одному файлу на проверяемое свойство. Имена репозиториев GGUF
меняются (люди перезаливают файлы), поэтому команда написана так, чтобы
падение было дешёвым: `hf download <repo> --include` скачает только нужный
квант. Если репозиторий переименован — ищите на HF по `<org>/<модель> GGUF`,
сборщики — `bartowski`, `unsloth`, `ggml-org`, `lmstudio-community`.

| # | Что проверяем | Модель (GGUF, Q4_K_M если не сказано) | Размер |
|---|---|---|---|
| 1 | плотная, BPE-словарь, GQA | `bartowski/Qwen2.5-7B-Instruct-GGUF` | ≈ 4.7 ГБ |
| 2 | плотная, SPM-словарь | `bartowski/Mistral-7B-Instruct-v0.3-GGUF` | ≈ 4.4 ГБ |
| 3 | BPE с пре-токенизатором `llama3` | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` | ≈ 4.9 ГБ |
| 4 | MoE: 128 экспертов, top-8 | `unsloth/Qwen3-30B-A3B-GGUF` | ≈ 18 ГБ |
| 5 | MoE, влезающий в 16 ГБ (`qwen2moe`, 60 экспертов) | `bartowski/Qwen1.5-MoE-A2.7B-Chat-GGUF` | ≈ 8.5 ГБ |
| 6 | код/BPE, `qwen2` | `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF` | ≈ 4.7 ГБ |
| 7 | **негативный тест**: чужая архитектура (`gemma`) | `bartowski/google_gemma-3-12b-it-GGUF` | ≈ 7.3 ГБ |
| 8 | быстрый смоук, Q8_0 | `bartowski/Llama-3.2-1B-Instruct-GGUF` | ≈ 1.3 ГБ |

**Проще всего — из веб-страницы:** вкладка «модель» → «Скачать модель» →
«Скачать» у нужной строки. Каталог там ровно этот (столбцы «размер» и «зачем»),
прогресс/скорость/остаток видны на месте, файл кладётся в `FULCRUM_MODELS_DIR`
(`/models`). Каталог в контейнере должен быть смонтирован `:rw` — при `:ro`
страница честно скажет, что монтирование надо поменять. Для gated-репозиториев
(Llama-3.1, Gemma) нужен токен: `HF_TOKEN` в окружении контейнера или
`hf auth login` внутри него (мы прочитаем `~/.cache/huggingface/token`).
Свой репозиторий — поля `owner/name` и (необязательно) имя файла. Скачивание
делает `curl` (своих TLS-крейтов у сервера нет) — официальные образы `fulcrum`
(`runtime`, `tiny`, `gfx906`) ставят его вместе с `ca-certificates`; если база
своя и curl в ней нет, страница скажет об этом прямо и попросит его поставить.

Команды для терминала (нужен `pip install huggingface_hub`):

```bash
mkdir -p models && cd models

hf download bartowski/Qwen2.5-7B-Instruct-GGUF   --include "*Q4_K_M.gguf" --local-dir .
hf download bartowski/Mistral-7B-Instruct-v0.3-GGUF --include "*Q4_K_M.gguf" --local-dir .
hf download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF --include "*Q4_K_M.gguf" --local-dir .
hf download unsloth/Qwen3-30B-A3B-GGUF          --include "*Q4_K_M.gguf" --local-dir .
hf download bartowski/Qwen1.5-MoE-A2.7B-Chat-GGUF --include "*Q4_K_M.gguf" --local-dir .
hf download bartowski/Qwen2.5-Coder-7B-Instruct-GGUF --include "*Q4_K_M.gguf" --local-dir .
hf download bartowski/Llama-3.2-1B-Instruct-GGUF --include "*Q8_0.gguf"  --local-dir .
# негативный тест (ожидаем внятный отказ, а не падение):
hf download bartowski/google_gemma-3-12b-it-GGUF --include "*Q4_K_M.gguf" --local-dir .
```

Без `hf` CLI — обычный `curl` по прямой ссылке:

```bash
curl -L -O "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
```

Что с ними делать (порядок — от дешёвого к дорогому):

```bash
# 1. контракт: какие параметры есть, что подставим, чего нет
for f in models/*.gguf; do fulcrum inspect "$f" --check; done

# 2. RAM/VRAM-план и ток/с на CPU
fulcrum inspect models/*Qwen2.5-7B*Q4_K_M.gguf
fulcrum bench models/*Qwen2.5-7B*Q4_K_M.gguf

# 3. на карте (после ./scripts/gfx906-up.sh)
fulcrum generate models/*Qwen2.5-7B*Q4_K_M.gguf "Привет" --backend hip --n 32
fulcrum ppl models/*Qwen2.5-7B*Q4_K_M.gguf @docs/DEMO.md
```

Про память: MI50 бывает на 16 и 32 ГБ. Пункты 1–3, 5 и 6 влезают в 16 ГБ с
запасом; Qwen3-30B-A3B в Q4_K_M (≈18 ГБ) — только на 32 ГБ (или на 16 ГБ с
`--vram-mb` меньше размера модели: тогда эксперты считаются на CPU — см.
[MOE-GPU.md](MOE-GPU.md)). IQ-кванты (меньше по размеру) не подойдут: кодбуки
мы не деквантуем.

## 5. Что дальше

- Скачанные файлы — в `./models` (или `FULCRUM_MODELS_DIR`); `gfx906-up.sh`
  сам их увидит и подхватит в мониторе.
- Каждый файл, который «не подошёл», стоит прогнать через
  `fulcrum inspect <файл> --check --json`: там `missing_params` — готовый
  список ключей, которых не хватило. Это же поле удобно прикладывать к issue.
