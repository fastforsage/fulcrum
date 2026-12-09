# GPU-путь: HIP на gfx906 (E4)

Документ описывает **как устроен GPU-бэкенд Fulcrum**, **что уже проверено**,
и — отдельно и честно — **что проверено не было**, потому что у проекта пока не
было доступа к карте.

Короткая версия: шов «модель → бэкенд» сделан и покрыт тестами, HIP
подключается через `dlopen` и работает на поддельной `libamdhip64.so`, ядро
`gemv_f32` написано, квантованные веса считаются (деквант на CPU → VRAM) и
есть `fulcrum bench`. Но **на реальном железе этот путь не запускался**:
в песочнице не было ни карты, ни ROCm, ни HIP-компилятора. CPU-путь остаётся
дефолтом и от GPU не зависит никак, а приёмка на карте — одна команда (§8).

---

## 1. Статус

| Что | Состояние | Чем подтверждено |
|---|---|---|
| Сборка без ROCm | **работает** | `cargo build`, CI; `fulcrum-hip` не линкуется с `libamdhip64` |
| `trait Backend`, `CpuBackend` | **готово** | юнит-тесты, паритет с независимой реализацией |
| Поиск и загрузка `libamdhip64.so` | **готово** | тесты на заглушке + отказ при чужой библиотеке |
| Память (alloc/copy/free), модуль, запуск ядра | **готово** | 5 сквозных тестов на заглушке, считающей `y = W·x` |
| `HipBackend`: кэш VRAM, слоты `x/y`, GEMV f32 | **готово** | паритет CPU↔HIP в тестах (`tests/backends.rs`) |
| Квантованные веса (Q2_K/Q4_K/Q5_K/IQ2_XXS/F16/BF16) | **готово гибридно**: деквант на CPU → плотный f32 в VRAM | паритет Q4_K↔CPU (`1e-6`) на заглушке |
| Бюджет VRAM и вытеснение (`--vram-mb`, `FULCRUM_VRAM_MB`) | **готово** | юнит-тесты вытеснения + повторный проход не растит кэш |
| `fulcrum bench` (Гфлоп/с, сверка результата) | **готово** | сквозные тесты CLI, прогон на заглушке |
| Приёмка на железе одной командой (`scripts/gpu-acceptance.sh`) | **готово** | отрепетировано на заглушке: 7 шагов, 0 провалов |
| `--backend cpu\|hip\|auto`, `fulcrum devices` | **готово** | сквозные тесты CLI |
| Ядро `gemv_f32` для gfx906 | **написано, не собрано** | исходник + `scripts/build-hip.sh`; компилятора HIP в CI нет |
| Деквант квантов **в ядре** (без гибрида) | **не сделано** | сейчас гибрид: см. §7 |
| Attention-ядро, KV-cache в VRAM | **не сделано, осознанно** | §7 п. 3: <10 % FLOP, сначала деквант в ядре |
| Замер скорости на MI50 | **не сделано** | `fulcrum bench` готов, числа появятся на карте |

Смысл такого разреза: всё, что можно проверить без видеокарты, — проверено
тестами; всё остальное собрано в один список приёмки (§8), чтобы человек с
картой не исследовал код, а выполнял шаги.

---

## 2. Почему `dlopen`, а не линковка с ROCm

Обычный путь — `-lamdhip64` и `#include <hip/hip_runtime.h>`. Тогда:

* `cargo build` на машине без ROCm **падает** (нет заголовков и библиотеки);
* CI пришлось бы делить на «с ROCm» и «без»;
* версия ROCm влияет на сборку, хотя нам нужны пять функций.

Поэтому `crates/fulcrum-hip` — маленький крейт **без зависимостей и без
линковки**: он вызывает `dlopen`/`dlsym` и хранит указатели на функции.
Нет ROCm → нет `libamdhip64.so` → аккуратная ошибка `Error::LibNotFound`, и
проект живёт на CPU.

Что ищется (в порядке приоритета):

1. `FULCRUM_HIP_LIB` — явный путь;
2. `libamdhip64.so`, `libamdhip64.so.7`, `.6`, `.5` (обычные soname);
3. `/opt/rocm/lib/libamdhip64.so` и `/opt/rocm/lib64/…`.

Символы, которые обязаны найтись: `hipInit`, `hipGetDeviceCount`,
`hipGetDevicePropertiesR0600`, `hipMemGetInfo`, `hipMalloc`, `hipFree`,
`hipMemcpy`/`hipMemcpyAsync`, `hipDeviceSynchronize`, `hipModuleLoadData`,
`hipModuleGetFunction`, `hipModuleLaunchKernel`, `hipRuntimeGetVersion`.
Не хватает хотя бы одного — `Error::MissingSymbols { lib, missing }` со
списком: «загрузили не ту библиотеку» диагностируется сразу, а не через
`SIGSEGV`.

Библиотека **не выгружается** до конца процесса (`dlclose` не вызывается):
`Buffer`, `Module` и `Kernel` держат указатели на её функции и переживают
`Hip`; выгрузка драйверной библиотеки «на ходу» — классический источник
падений. Так же ведёт себя CUDA-рантайм.

---

## 3. Архитектура шва

```
LlamaModel::forward ──► fn gemv(&self, w, x, y)
                              │
                              ▼
                        Gemv { name, dtype, rows, row_bytes, n_out, x }
                              │
                    ┌─────────┴──────────┐
                    ▼                    ▼
              CpuBackend            HipBackend
         dequant_row + dot       VRAM + gemv_f32
```

* `crates/fulcrum-runtime/src/backend.rs` — `Gemv`, `trait Backend`,
  `CpuBackend` и **единственная** копия `dequant_row`.
* `crates/fulcrum-runtime/src/hip.rs` — `HipBackend`: кэш весов в VRAM по
  ключу `(адрес в файле, длина, формат)`, вытеснение LRU под бюджет, слоты
  `x`/`y`, стейджинг-буфер для матриц, не влезших в бюджет, вызов ядра.
* `crates/fulcrum-hip` — обвязка `dlopen`, ничего не знает про GGUF.

`Gemv::validate()` проверяет размеры (`rows.len() == n_out * row_bytes`,
`x.len() == in_dim`, `row_bytes` соответствует `dtype`). Бэкенд обязан
вызвать его первым делом: ошибка размеров не должна превращаться в чтение за
границей буфера.

### Кэш весов

Веса грузятся в VRAM **один раз**, при первом обращении к матрице: ключ —
адрес среза в файле модели (он не двигается) плюс длина и формат, поэтому
`token_embd` и связанный с ним `output` делят один буфер. Дальше каждый токен
платит только за `x` (килобайты), запуск ядра и чтение `y`.

Квантованные матрицы перед загрузкой деквантуются на CPU и уезжают в VRAM
плотными: `n_out · n_in · 4` байт на матрицу (IQ2_XXS 5632×2048 — 46 МиБ).
Именно поэтому у кэша есть бюджет: `--vram-mb` / `FULCRUM_VRAM_MB`, по
умолчанию 4096 МиБ. Матрицы, которые в бюджет не влезли, считаются через
стейджинг-буфер — числа верные, но данные едут по PCIe на каждом токене
(`fulcrum generate` печатает «в VRAM: N МиБ», по этому числу видно, всё ли
осело).

### Форматы

Поддержаны все форматы, которые умеет `dequant_row` (F32/F16/BF16/Q2_K/Q4_K/
Q5_K/Q6_K/IQ2_XXS). Не поддержаны Q3_K/Q8_*/IQ4_XS/IQ2_XS/IQ3_XXS — тогда отказ
**при загрузке**, с именем тензора:

```
$ fulcrum generate model-q6k.gguf "Hi" --backend hip
ошибка: бэкенд «hip» не умеет формат q6_k (тензор blk.0.attn_q.weight);
        запустите с --backend cpu
```

Проверка форматов идёт **при загрузке модели**, а не в первом токене: цена
ошибки — не «медленно», а «NaN через полминуты ожидания».

---

## 4. Контракт ядра

```c
extern "C" __global__ void gemv_f32(const float* w,   // n_out × n_in, row-major
                                    const float* x,   // n_in
                                    float* y,         // n_out
                                    int n_in,
                                    int n_out);
```

* `grid  = ceil(n_out / 64)`, `block = 64`, `shared = 0`;
* `y[r] = Σ_i w[r·n_in + i] · x[i]`, суммирование в `f32` (порядок — как у CPU);
* ровно пять аргументов, каждый передаётся указателем на значение
  (`hipModuleLaunchKernel` ждёт `void* kernelParams[]`).

Любое изменение этих чисел — ломающее: их повторяют и заглушка
(`crates/fulcrum-testkit/src/hip_stub.c`), и исходник ядра
(`crates/fulcrum-runtime/kernels/hip/gemv_f32.hip`). Меняете — меняйте все три
места и тесты.

---

## 5. Как запустить на машине с ROCm

```bash
# 1. Что видит HIP
./target/release/fulcrum devices
#   == HIP ==
#   библиотека: /opt/rocm/lib/libamdhip64.so
#   версия HIP: 6.2.41133
#   устройств: 1
#     [0] AMD Radeon Instinct MI50 — 60 CU, warp 64, 1725 МГц, VRAM 15.9 ГиБ ...

# 2. Собрать ядра под свою архитектуру
./scripts/build-hip.sh                 # gfx906 → target/hip/gemv_f32.hsaco
./scripts/build-hip.sh gfx90a out.hsaco

# 3. Запустить модель (нужен F32-GGUF: кванты на GPU пока не поддержаны)
FULCRUM_HIP_MODULE=target/hip/gemv_f32.hsaco \
  ./target/release/fulcrum generate model-f32.gguf "Hello" --backend hip

# или с явными флагами
./target/release/fulcrum generate model-f32.gguf "Hello" \
  --backend hip --hsaco target/hip/gemv_f32.hsaco --n 16 --greedy
```

Флаги:

| Флаг | Смысл |
|---|---|
| `--backend cpu` | дефолт: CPU-эталон, ничего про GPU не грузится |
| `--backend auto` | пробуем GPU; любая проблема → CPU + объяснение в stderr |
| `--backend hip` | GPU обязателен: нет библиотеки/ядер/поддержки формата → exit 1 |
| `--hsaco FILE` | путь к HSACO-модулю (важнее `FULCRUM_HSACO`/`FULCRUM_HIP_MODULE`) |
| `--vram-mb N` | бюджет VRAM под веса (по умолчанию 4096 МиБ; `FULCRUM_VRAM_MB`) |

Переменные окружения: `FULCRUM_HIP_LIB` (путь к `libamdhip64.so`),
`FULCRUM_HIP_MODULE` или `FULCRUM_HSACO` (путь к `.hsaco`), `FULCRUM_VRAM_MB`
(бюджет VRAM).

### Замер

```console
$ ./target/release/fulcrum bench --device cpu --size 2048
устройство: cpu
матрица:    2048×2048 f32 (16.0 МиБ), авто итераций
прогрев:    9.4 мс (включая заливку весов)
на итерацию: 9.1 мс
скорость:   0.9 Гфлоп/с
проверка:   ok
оценка:     ~0.4 ток/с для 1B-модели, если бы всё было GEMV

$ ./target/release/fulcrum bench --device hip --hsaco target/hip/gemv_f32.hsaco
GPU: AMD Radeon Instinct MI50 (60 CU, 15.9 ГиБ VRAM, ~13.2 Тфлоп/с FP32), HIP 6.2.41133
…
скорость:   N Гфлоп/с          ← вот эти числа и нужны от железа
в VRAM:     16.0 МиБ под веса
```

`bench` меряет именно `y = W·x` на матрице `size×size` (2048 — размерность
TinyLlama), сам подбирает число итераций под ~0,3 с и **сверяет** первые строки
с наивным `dot` на CPU: «проверка: ok» означает, что замер честный, а не
«ядро ничего не посчитало и быстро вернулось».

`serve` и HTTP-монитор по-прежнему работают на CPU: сервер не выбирает
устройство, это задача следующего шага.

---

## 6. Как это проверяется без видеокарты

`crates/fulcrum-testkit/src/hip_stub.c` — **поддельная `libamdhip64.so`**.
Она экспортирует те же символы и:

* «находит» два устройства (MI50 и MI60) с правдоподобными числами;
* `hipMalloc`/`hipFree` — это `malloc`/`free`, `hipMemcpy` — `memcpy`;
* `hipModuleLoadData` возвращает фиктивный модуль, `hipModuleGetFunction`
  знает только `gemv_f32` (остальные — ошибка по имени);
* при запуске `gemv_f32` **честно считает** `y = W·x`, проверяет, что сетка
  покрывает все строки, и ведёт счётчики `fulcrum_stub_launch_count`,
  `fulcrum_stub_last_grid`.

Тесты собирают её через `gcc -shared -fPIC` (нет `gcc` — тест печатает
«пропуск» и **не падает**):

```bash
cargo test -p fulcrum-hip                        # 4 юнит + 5 на заглушке
cargo test -p fulcrum-runtime --test backends    # паритет CPU↔HIP, F32 и Q4_K
```

Что именно ловится:

| Тест | Что проверяет |
|---|---|
| `cargo test -p fulcrum-hip --test stub` | загрузка библиотеки, две карты, alloc/copy/free, отказ на пустом модуле и неизвестном ядре, реальный матвек через ядро |
| `cpu_backend_matches_independent_reference` | шов «модель → GEMV» не перепутал строки: CPU против наивной реализации с другим порядком суммирования (`1e-5`) |
| `hip_backend_matches_cpu_through_stub_driver` | весь GPU-путь (VRAM, модуль, аргументы, сетка) даёт те же логиты и тот же top-1, что CPU (`1e-6`) |
| `hip_backend_handles_q4k_weights` | Q4_K-модель с ненулевыми весами даёт те же логиты, что CPU; кэш VRAM не растёт на втором проходе |
| `new_quants_load_and_unknown_still_fail` | новые кванты (`Q4_0`…`Q8_K`) грузятся и дают конечные логиты, а `IQ2_XS` отвергается и CPU, и HIP — до первого токена, с именем формата |
| `hip_backend_reports_missing_library_as_text` | без ROCm — текстовая ошибка, а не паника |
| CLI: `devices`, `--backend cpu/hip/auto`, опечатка в значении | коды возврата и тексты, на которые смотрят скрипты |

Тот же паритетный тест становится приёмочным на железе: достаточно убрать
заглушку и дать настоящую библиотеку и HSACO — тест сравнит HIP с CPU на тех
же промптах.

---

## 7. Что дальше

0. **Меньше синхронизаций на токен.** Сейчас на каждый GEMV: H2D `x` →
   запуск ядра → `hipDeviceSynchronize` → D2H `y`, то есть ~199 остановок на
   токен. Любая оптимизация здесь — фьюзинг QKV и gate+up в один запуск,
   перенос RMSNorm/SiLU/rope/softmax на устройство, потом графы — **не меняет
   чисел**, и проверяется через `fulcrum ppl` (см. TESTING §5.3).
1. **Деквант в ядре** (сейчас гибрид: CPU-деквант → f32 в VRAM). Это снимает
   главное ограничение — VRAM: IQ2_XXS-модель занимает 322 МБ на диске и
   ~4,4 ГБ в f32. Ядро идёт по блокам (`Q4_K` — 256 значений на 144 Б,
   `IQ2_XXS` — таблицы) и сразу считает `y` в f32. Порядок: сначала `Q4_K`
   (самый частый), затем `IQ2_XXS`, затем остальные.
2. **Быстрее, чем скалярно.** Сейчас одна волна на строку, каждый поток читает
   всю строку — это ~`n_in` обращений к `x` на строку. Следующий шаг: строка
   на CU, `x` в LDS, `wave64`-редукция; затем `dot2`/`dot4` (gfx906 умеет
   `v_dot2_f32_f16` и `v_dot4_i32_i8`) и `__builtin_amdgcn_sched_barrier`.
3. **Attention на GPU** + KV-cache в VRAM. Осознанно отложено: на 1B-модели
   attention — это ~0,2 Гфлоп из ~2,2 Гфлоп на токен (меньше 10 %), а KV-cache
   пришлось бы гонять по PCIe каждый токен (2 МБ на слой при ctx=2048), что
   съест выигрыш. Правильный порядок — сначала деквант в ядре (п. 1), потом
   attention; шов `trait Backend` для этого уже готов.
4. **Порог `auto`**: выбирать GPU, только если `supports(все форматы модели)` и
   VRAM хватает; иначе предупреждение и CPU.
5. ~~Бенчмарк~~ — сделано: `fulcrum bench` (§5).

---

## 8. Чек-лист приёмки на железе

Одной командой:

```bash
FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so ./scripts/gpu-acceptance.sh model-f32.gguf
```

Скрипт проходит 7 шагов (сборка → `devices` → HSACO → паритет на заглушке →
`FULCRUM_REQUIRE_GPU=1 cargo test --test gpu_hardware -- --ignored` → бенчмарк
GPU против CPU → сверка текста генерации) и возвращает 1, если хоть что-то не
сошлось. В песочнице без карты он честно падает на шаге «что видит HIP».

То же вручную — тесты помечены `#[ignore]`, потому что в CI карты нет:

```bash
FULCRUM_REQUIRE_GPU=1 FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so \
FULCRUM_HSACO=target/hip/gemv_f32.hsaco \
  cargo test -p fulcrum-runtime --test gpu_hardware -- --ignored --test-threads=1 --nocapture
```

С `FULCRUM_REQUIRE_GPU=1` отсутствие карты — **падение**, а не пропуск: на
машине с GPU «нечего проверять» не бывает.

Что проверяется (`crates/fulcrum-runtime/tests/gpu_hardware.rs`):

| Тест | Что означает «прошёл» |
|---|---|
| `hardware_is_visible_with_sane_numbers` | карта видна, CU/warp/VRAM/Гфлоп правдоподобны |
| `hardware_matches_cpu_on_f32_model` | логиты совпали (`1e-5`) и top-1 тот же на двух промптах |
| `hardware_matches_cpu_on_q4k_model` | то же для Q4_K; повторный проход детерминирован и не растит VRAM |
| `hardware_gemv_is_not_slower_than_cpu_by_much` | GPU не в разы медленнее CPU (иначе сломана проводка) |
| `hardware_does_not_leak_vram_across_tokens` | 20 генераций — VRAM стабильна |

Ручной чек-лист (для отчёта в PR/issue):

- [ ] `cargo test --workspace --all-targets` зелёный **с** ROCm и **без** ROCm.
- [ ] `fulcrum devices` печатает карту, VRAM и версию HIP (не «GPU: нет»).
- [ ] `./scripts/build-hip.sh` собирает `gemv_f32.hsaco` (≥ 1 КБ).
- [ ] `cargo test -p fulcrum-runtime --test backends -- --nocapture` без
      заглушки: паритет логитов с CPU (`1e-5`), тот же top-1 на трёх промптах.
- [ ] `--backend hip` на F32-модели даёт **тот же текст**, что `--greedy` на
      CPU; расхождение — баг проводки, а не «шум GPU».
- [ ] `fulcrum bench --device hip` печатает Гфлоп/с и «проверка: ok»; число
      записать в PLAN.md (цель E4 — ≥ 10 ток/с для 1B-модели).
- [ ] `--backend auto` без ROCm откатывается на CPU с внятным сообщением
      (проверяется и на машине без карты).
- [ ] Модель с `IQ2_XS` и `--backend hip` отвергается **до** первого токена
      (а `Q4_K`/`Q6_K` — грузится и считает).
- [ ] Утечки: 200 генераций подряд не растят VRAM (`hipMemGetInfo`).

Пункты, отмеченные галочкой на реальной карте, — единственный способ
перевести строки таблицы §1 из «написано» в «проверено».

---

## 9. Диагностика

| Симптом | Причина и что делать |
|---|---|
| `libamdhip64.so не найдена` | ROCm не установлен или лежит нестандартно: `FULCRUM_HIP_LIB=/path/libamdhip64.so` |
| `в библиотеке нет символов: …` | загрузилась чужая библиотека с тем же именем; проверьте `FULCRUM_HIP_LIB` |
| `не заданы ядра gfx906` | нет `--hsaco` и `FULCRUM_HIP_MODULE`; соберите `./scripts/build-hip.sh` |
| `HIP: нет устройств` | карта не видна (`rocm-smi`), нет прав на `/dev/kfd` (группа `render`/`video`) |
| `не умеет формат q6_k` | формат не поддержан нигде (нет декванта); запустите `--backend cpu` |
| `в VRAM: N МиБ` растёт от токена к токену | матрицы не влезли в бюджет и каждый раз грузятся заново; поднимите `--vram-mb` или уменьшите модель |
| `bench`: «РАСХОЖДЕНИЕ» | ядро вернуло неверные числа: сетка/аргументы/тип буфера — см. §4 |
| `gemv: HIP: ...` в stderr и NaN в выводе | ядро вернуло ошибку: обычно битый HSACO или не та архитектура |
| Числа отличаются от CPU | первым делом сравните сетку/блок (`grid·block ≥ n_out`) и порядок аргументов |

---

## 10. Ссылки

* [ARCHITECTURE.md §7](ARCHITECTURE.md) — точки расширения под GPU.
* [PLAN.md](PLAN.md) — этап E4 и критерии приёмки.
* [TESTING.md](TESTING.md) — пирамида тестов, включая слой бэкендов.
* [DEMO.md](DEMO.md) — демо без весов (CPU-путь).
