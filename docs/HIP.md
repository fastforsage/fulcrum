# GPU-путь: HIP на gfx906 (E4)

Документ описывает **как устроен GPU-бэкенд Fulcrum**, **что уже проверено**,
и — отдельно и честно — **что проверено не было**, потому что у проекта пока не
было доступа к карте.

Короткая версия: шов «модель → бэкенд» сделан и покрыт тестами, HIP
подключается через `dlopen` и работает на поддельной `libamdhip64.so`, ядро
`gemv_f32` написано, но **на реальном железе этот путь не запускался**.
CPU-путь остаётся дефолтом и от GPU не зависит никак.

---

## 1. Статус

| Что | Состояние | Чем подтверждено |
|---|---|---|
| Сборка без ROCm | **работает** | `cargo build`, CI; `fulcrum-hip` не линкуется с `libamdhip64` |
| `trait Backend`, `CpuBackend` | **готово** | юнит-тесты, паритет с независимой реализацией |
| Поиск и загрузка `libamdhip64.so` | **готово** | тесты на заглушке + отказ при чужой библиотеке |
| Память (alloc/copy/free), модуль, запуск ядра | **готово** | 5 сквозных тестов на заглушке, считающей `y = W·x` |
| `HipBackend`: кэш VRAM, слоты `x/y`, GEMV f32 | **готово** | паритет CPU↔HIP в тестах (`tests/backends.rs`) |
| `--backend cpu\|hip\|auto`, `fulcrum devices` | **готово** | сквозные тесты CLI |
| Ядро `gemv_f32` для gfx906 | **написано, не собрано** | исходник + `scripts/build-hip.sh`; компилятора HIP в CI нет |
| Квантованные форматы на GPU (Q4_K и др.) | **не сделано** | отказ при загрузке с именем тензора |
| Attention-ядро, KV-cache в VRAM | **не сделано** | вне E4-а |
| Замер скорости на MI50 | **не сделано** | нет железа |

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
  ключу `(адрес в файле, длина)`, слоты `x` и `y`, вызов ядра.
* `crates/fulcrum-hip` — обвязка `dlopen`, ничего не знает про GGUF.

`Gemv::validate()` проверяет размеры (`rows.len() == n_out * row_bytes`,
`x.len() == in_dim`, `row_bytes` соответствует `dtype`). Бэкенд обязан
вызвать его первым делом: ошибка размеров не должна превращаться в чтение за
границей буфера.

Форматы проверяются **при загрузке модели**, а не в первом токене:

```
$ fulcrum generate tinyllama.gguf "Hi" --backend hip --hsaco gemv.hsaco
ошибка: бэкенд «hip» не умеет формат q4_k (тензор blk.0.attn_q.weight);
        запустите с --backend cpu
```

Пока GPU-путь умеет только `F32`; остальные форматы — задачи E4-б/в (§7).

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
| `--hsaco FILE` | путь к HSACO-модулю (важнее `FULCRUM_HIP_MODULE`) |

Переменные окружения: `FULCRUM_HIP_LIB` (путь к `libamdhip64.so`),
`FULCRUM_HIP_MODULE` (путь к `.hsaco`).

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
cargo test -p fulcrum-hip                 # 4 юнит + 5 на заглушке
cargo test -p fulcrum-runtime --test backends   # паритет CPU↔HIP
```

Что именно ловится:

| Тест | Что проверяет |
|---|---|
| `cargo test -p fulcrum-hip --test stub` | загрузка библиотеки, две карты, alloc/copy/free, отказ на пустом модуле и неизвестном ядре, реальный матвек через ядро |
| `cpu_backend_matches_independent_reference` | шов «модель → GEMV» не перепутал строки: CPU против наивной реализации с другим порядком суммирования (`1e-5`) |
| `hip_backend_matches_cpu_through_stub_driver` | весь GPU-путь (VRAM, модуль, аргументы, сетка) даёт те же логиты и тот же top-1, что CPU (`1e-6`) |
| `hip_backend_rejects_quantized_model_at_load` | Q4_K-модель грузится на CPU и отвергается HIP с именем тензора |
| `hip_backend_reports_missing_library_as_text` | без ROCm — текстовая ошибка, а не паника |
| CLI: `devices`, `--backend cpu/hip/auto`, опечатка в значении | коды возврата и тексты, на которые смотрят скрипты |

Тот же паритетный тест становится приёмочным на железе: достаточно убрать
заглушку и дать настоящую библиотеку и HSACO — тест сравнит HIP с CPU на тех
же промптах.

---

## 7. Что дальше (E4-б/в)

1. **Квантованный GEMV на GPU.** Варианты: (а) деквант блока в LDS прямо в
   ядре (`Q4_K` — 256 значений на блок, 144 Б); (б) гибрид «деквант на CPU в
   f32-буфер → `gemv_f32`»: проще, но упирается в PCIe, годится только как
   проверка. Решение — по замеру на MI50.
2. **Быстрее, чем скалярно.** Сейчас одна волна на строку, каждый поток читает
   всю строку — это ~`n_in` обращений к `x` на строку. Следующий шаг: строка
   на CU, `x` в LDS, `wave64`-редукция; затем `dot2`/`dot4` (gfx906 умеет
   `v_dot2_f32_f16` и `v_dot4_i32_i8`) и `__builtin_amdgcn_sched_barrier`.
3. **Attention на GPU** + KV-cache в VRAM: без этого остальное упирается в
   копирование.
4. **Порог `auto`**: выбирать GPU, только если `supports(все форматы модели)` и
   VRAM хватает; иначе предупреждение и CPU.
5. **Бенчмарк** в `fulcrum devices` (пустой прогон `gemv_f32` на 4096×4096) —
   чтобы «GPU есть» означало «GPU считает».

---

## 8. Чек-лист приёмки на железе

Выполняется один раз на карте gfx906 (MI50/MI60/Radeon VII) или gfx90a:

- [ ] `cargo test --workspace --all-targets` зелёный **с** ROCm и **без** ROCm.
- [ ] `fulcrum devices` печатает карту, VRAM и версию HIP (не «GPU: нет»).
- [ ] `./scripts/build-hip.sh` собирает `gemv_f32.hsaco` (≥ 1 КБ).
- [ ] `cargo test -p fulcrum-runtime --test backends -- --nocapture` без
      заглушки: паритет логитов с CPU (`1e-5`), тот же top-1 на трёх промптах.
- [ ] `--backend hip` на F32-модели даёт **тот же текст**, что `--greedy` на
      CPU; расхождение — баг проводки, а не «шум GPU».
- [ ] Скорость: замер ток/с для 1B-модели; записать в PLAN.md (цель E4 —
      ≥ 10 ток/с).
- [ ] `--backend auto` без ROCm откатывается на CPU с внятным сообщением
      (проверяется и на машине без карты).
- [ ] Модель с `Q4_K` и `--backend hip` отвергается **до** первого токена.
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
| `не умеет формат q4_k` | квантованный GEMV ещё не сделан (§7); запустите `--backend cpu` |
| `gemv: HIP: ...` в stderr и NaN в выводе | ядро вернуло ошибку: обычно битый HSACO или не та архитектура |
| Числа отличаются от CPU | первым делом сравните сетку/блок (`grid·block ≥ n_out`) и порядок аргументов |

---

## 10. Ссылки

* [ARCHITECTURE.md §7](ARCHITECTURE.md) — точки расширения под GPU.
* [PLAN.md](PLAN.md) — этап E4 и критерии приёмки.
* [TESTING.md](TESTING.md) — пирамида тестов, включая слой бэкендов.
* [DEMO.md](DEMO.md) — демо без весов (CPU-путь).
