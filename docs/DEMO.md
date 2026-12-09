# Демо: поднять и посмотреть

Цель — за **две минуты** увидеть всё, что умеет текущая версия: веб-монитор,
`inspect`, `tokenize`, `generate`, `logits`, `tensor`. Веса скачивать не нужно.

```bash
git clone https://github.com/fastforsage/fulcrum && cd fulcrum
./scripts/demo.sh              # Docker, если он есть; иначе локально
```

Дальше — открыть **http://localhost:8090/** и читать подсказки, которые скрипт
напечатает. Остановить: `./scripts/demo.sh --stop`.

| Что делает скрипт | Подробности |
|---|---|
| собирает демо-модель (311 КБ) | `cargo run --example demo_model`, веса синтетические, словарь — настоящие слова |
| поднимает контейнер (или процесс) | `docker compose up -d --build` / `./target/release/fulcrum serve` |
| ждёт `/health` и проверяет `/api/stats` | если не поднялось — печатает логи контейнера |
| печатает готовые команды | `docker exec fulcrum-demo fulcrum …` или `./target/release/fulcrum …` |

Флаги: `--local` (без Docker), `--docker` (только Docker), `--port 9000`,
`--model путь.gguf`, `--stop`, `--help`.

> ⚠️ Демо-модель — про **конвейер**, а не про качество текста: 2 слоя, d=64,
> случайные веса. «Привет, мир Fulcrum памяти этот IQ2_XXS…» — нормальный
> результат. Настоящая модель описана в §4.

---

## 1. Что видно в мониторе

`fulcrum serve` отдаёт одну страницу (~4.3 КБ, без внешних ресурсов), которая
обновляется раз в секунду через `GET /api/stats`:

| Карточка | Источник |
|---|---|
| GPU load / temp / power | sysfs amdgpu: `gpu_busy_percent`, hwmon `temp1_input`, `power1_average` |
| VRAM used/total | `mem_info_vram_used` / `mem_info_vram_total` |
| CPU load | `/proc/loadavg` (1 мин) |
| RAM | `/proc/meminfo` (MemTotal − MemAvailable) |
| Uptime | `/proc/uptime` |
| модель · ток/с | блок `model` в `/api/stats` (появляется с `--model`) |

С `--model` на странице ещё и форма генерации: промпт, кнопка, поток текста
через `GET /api/generate?stream=1`. Без модели форма скрыта, `/v1/*` → 503.

Без GPU (виртуалка, контейнер без `/sys/class/drm`) карточка GPU честно
показывает «нет данных», остальное работает:

```console
$ curl -s http://127.0.0.1:8090/api/stats
{"gpu":null,"cpu":{"load1":0.00,"mem_used_kib":303668,"mem_total_kib":4034452},"uptime_s":5743.2,"model":null}
```

## 2. Движок на демо-модели

```console
$ ./target/release/fulcrum inspect models/demo-tiny.gguf --vram-mb 16384 --ram-mb 32768
file:         models/demo-tiny.gguf
gguf:         v3, 20 тензоров, 16 ключей метаданных

== модель ==
архитектура:  llama — поддерживается
смесь:        нет — плотная FFN
внимание:     4 голов (kv 2), head_dim 16, контекст модели 64
вес файла:    0.00 ГиБ; форматы: все поддержаны

== размещение ==
бюджет:       VRAM 16.0 ГиБ (резерв 1024 МиБ), RAM 3.8 ГиБ
занято всегда: 0.25 ГиБ — плотная 0.00 + KV q8_0 @64 0.00 + scratch 0.25
эксперты:      нет (плотная модель) — вся в VRAM
итог:         всё в VRAM

$ ./target/release/fulcrum tokenize models/demo-tiny.gguf "Привет, мир"
vocab:    75 (type spm)
bos/eos:  Some(1) / Some(2)
ids:      1, 65, 73, 4
tokens:   ["<s>", "Привет", ",", "▁мир"]
decode:   "Привет, мир"

$ ./target/release/fulcrum generate models/demo-tiny.gguf "Привет, мир" --n 12 --greedy
Привет, мир образПривет KV мир медленно про мирмодель быстро зависимостей быстро
скорость: ~3000–4000 ток/с (0.00 c на токен)
сгенерировано: 12 токенов

$ ./target/release/fulcrum logits models/demo-tiny.gguf 1,3,4
ids: 1,3,4
first8: -0.220456 5.976113 3.760707 -0.883730 -1.971258 0.120025 0.118385 -5.267893
top5: [8]=13.535795 "▁Fulcrum"  [54]=8.011148 "▁Docker"  [44]=7.740694 "▁будет"  …

$ ./target/release/fulcrum tensor models/demo-tiny.gguf token_embd.weight 0
name token_embd.weight dtype f32 dims [64, 75] rows 75
first8: 0.7464286 0.1729885 -0.8425598 -0.6013296 0.8273345 0.7940555 -0.3956292 -0.6803635
mean -0.04273401 std 0.55551034
```

Заметьте: `| head -7` в первой команде больше не роняет процесс на `EPIPE` —
`fulcrum` ведёт себя как unix-фильтр (регрессионный тест
`broken_pipe_is_not_a_panic`).

Что здесь важно: `logits`/`tensor` — это инструменты сверки с эталоном
(`llama.cpp`), а не «красивые числа». Именно ими ловились расхождения Q5_K и
IQ2_XXS, см. [ARCHITECTURE.md §10](ARCHITECTURE.md#10-диагностика-и-сверка-с-эталоном-e3-г).

### 2.1. GPU-путь без видеокарты

Если карты нет, HIP-путь всё равно можно показать: тестовая заглушка
(`crates/fulcrum-testkit/src/hip_stub.c`) — это настоящая разделяемая
библиотека с теми же символами, и ядро `gemv_f32` в ней честно считает `y = W·x`.

```console
$ ./target/release/fulcrum devices
== HIP ==
GPU: нет
  libamdhip64.so не найдена (искали: libamdhip64.so). GPU-путь выключен, CPU работает. …

$ gcc -shared -fPIC -O2 -o /tmp/stub_hip.so crates/fulcrum-testkit/src/hip_stub.c
$ printf STUB > /tmp/gemv_stub.hsaco          # содержимое заглушка не читает

$ FULCRUM_HIP_LIB=/tmp/stub_hip.so ./target/release/fulcrum devices
библиотека: /tmp/stub_hip.so
версия HIP: 6.0.53112
устройств: 2
  [0] AMD Instinct MI50 (stub) — 60 CU, warp 64, 1725 МГц, VRAM 32.0 ГиБ …, ~13.2 Тфлоп/с FP32

$ FULCRUM_HIP_LIB=/tmp/stub_hip.so FULCRUM_HIP_MODULE=/tmp/gemv_stub.hsaco \
    ./target/release/fulcrum generate models/demo-tiny.gguf "Привет, мир" --n 12 --greedy --backend hip
GPU: AMD Instinct MI50 (stub) (60 CU, 32 ГиБ VRAM, ~13.2 Тфлоп/с FP32), HIP 6.0.53112
модель: … бэкенд hip — загружена за 0.0 c
Привет, мир образПривет KV мир …        ← тот же текст, что и на CPU
```

Это не «эмуляция ради галочки»: так проверяется вся проводка — `dlopen`,
`dlsym`, память, модуль, передача пяти аргументов ядру, сетка, копирование
результата. Ограничение одно: в заглушке нет настоящего параллелизма, поэтому
скорость на ней бессмысленна — для скорости есть замер на настоящей карте.

Ещё две команды, которые видно без GPU:

```console
$ ./target/release/fulcrum bench --size 512 --iters 5
устройство: cpu
на итерацию: 7.196 мс
скорость:   0.1 Гфлоп/с
проверка:   ok            ← сверка с наивным dot: замер честный

$ FULCRUM_HIP_LIB=/tmp/stub_hip.so ./target/release/fulcrum bench \
      --device hip --hsaco /tmp/gemv_stub.hsaco --size 512 --iters 5
GPU: AMD Instinct MI50 (stub) (60 CU, 32 ГиБ VRAM, ~13.2 Тфлоп/с FP32), HIP 6.0.53112
проверка:   ok
в VRAM:     1.0 МиБ под веса
```

А весь чек-лист приёмки на карте (и его репетиция на заглушке) — одна команда:
`./scripts/gpu-acceptance.sh model.gguf`; см.
[HIP.md §8](HIP.md#8-чек-лист-приёмки-на-железе).


## 2а. Генерация по HTTP (E5)

Сервер можно поднять сразу с моделью — тогда он умеет и метрики, и API:

```console
$ ./target/release/fulcrum serve 0.0.0.0:8090 --model models/demo-tiny.gguf --threads 2
fulcrum → http://0.0.0.0:8090/  (demo-tiny: 2 слоёв, d=64, vocab=75, ctx=64, бэкенд cpu (2 потоков)), API: /v1/completions

$ curl -s localhost:8090/v1/models
{"object":"list","data":[{"id":"demo-tiny","object":"model","created":1796819363,"owned_by":"fulcrum"}]}

$ curl -s -X POST localhost:8090/v1/completions \
       -d '{"prompt":"Привет","max_tokens":8,"temperature":0}'
{"id":"cmpl-10","object":"text_completion","model":"demo-tiny","choices":[{"text":" Привет медленно быстро зависимостей ноль Rust на докере ?","index":0,"finish_reason":"length"}],"usage":{"prompt_tokens":2,"completion_tokens":8,"total_tokens":10}}

$ curl -N -X POST localhost:8090/v1/completions \
       -d '{"prompt":"Привет","max_tokens":4,"stream":true}'
data: {"object":"text_completion","choices":[{"text":" Привет","index":0,"finish_reason":null}]}
…
data: [DONE]
```

Демо-модель — синтетика (веса случайные, словарь настоящий), поэтому текст
бессмысленный; важно, что поток идёт по токену, а `temperature:0` совпадает с
`fulcrum generate --greedy`. На странице монитора при этом появляется карточка
«модель / ток/с» и форма генерации.

Без `--model` сервер остаётся монитором: `/v1/models` и `/v1/completions`
отвечают **503** и говорят, чего не хватает.

## 3. Как это же выглядит в Docker

```bash
./scripts/demo.sh --docker          # сборка образа + запуск + проверка health
docker compose up -d --build        # то же вручную
docker ps --filter name=fulcrum-demo
docker exec fulcrum-demo fulcrum generate /models/demo-tiny.gguf "Привет, мир" --n 8 --greedy
docker exec fulcrum-demo fulcrum inspect /models/demo-tiny.gguf --vram-mb 16384 | head -8
curl -s localhost:8090/health       # {"ok":true}
docker compose logs -f fulcrum      # лог сервера
docker compose down                 # остановить
```

Ручная сборка без compose:

```bash
docker build -t fastforsage/fulcrum:dev .
docker run -d --name fulcrum-demo -p 8090:8090 \
  -v /sys/class/drm:/sys/class/drm:ro \
  -v "$PWD/models:/models:ro" \
  --read-only --tmpfs /tmp \
  fastforsage/fulcrum:dev serve 0.0.0.0:8090
```

Что внутри образа (важно для понимания «почему так»):

| Свойство | Зачем |
|---|---|
| `rust:1-alpine` → `alpine:3.21` | сборка на musl даёт статический бинарь; рантайм ~8 МБ |
| пользователь `fulcrum` (uid 10001) | не root в контейнере |
| `read_only: true`, `tmpfs /tmp` | контейнер ничего не пишет на диск |
| `/sys/class/drm:ro` | метрики GPU; без него `"gpu":null` |
| `./models:/models:ro` | модели только на чтение; демо-модель попадает туда же |
| `HEALTHCHECK` = `wget /health` | `docker ps` показывает `healthy`, compose умеет `depends_on` |

Проверить руками, что образ живой:

```bash
docker run --rm fastforsage/fulcrum:dev --help | head -3
docker run --rm fastforsage/fulcrum:dev inspect /nonexistent.gguf; echo "код: $?"   # 1
curl -fsS localhost:8090/ | head -c 60                                              # <!doctype html>
```

То же самое автоматически делает CI: `.github/workflows/docker.yml` собирает
образ на каждый PR, поднимает контейнер и проверяет `/health`, `/api/stats`,
заголовок страницы и код возврата `inspect` на отсутствующем файле.

## 4. Настоящая модель (тот же движок, реальные числа)

```bash
mkdir -p models
cp /путь/к/tinyllama-1.1b-chat-v1.0.Q2_K.gguf models/tinyllama.gguf
./scripts/demo.sh --stop && ./scripts/demo.sh          # скрипт возьмёт первый *.gguf
```

Скрипт сам подставит эту модель вместо демо-модели. Ожидаемое поведение
(2 ядра, без SIMD — эталонный скалярный код):

```console
$ ./target/release/fulcrum generate models/tinyllama.gguf "Once upon a time" --n 12 --greedy
модель: 22 слоёв, d=2048, heads=32/4 kv, vocab=32000, ctx=2048 — загружена за 6.2 c
промпт: "Once upon a time" → 5 токенов
Once upon a time, the world was a place of mystery and wonder. The
скорость: 0.30 ток/с (3.39 c на токен)
сгенерировано: 12 токенов
```

12 токенов ≈ 45 секунд. Медленно — это осознанно: сначала корректность, потом
скорость (E4 — GPU, E5 — потоки и SIMD), см. [PLAN.md](PLAN.md).

## 5. Если Docker недоступен

Так бывает в CI-песочницах и на машинах без демона. Скрипт это определяет сам
и переключается на локальный режим, который даёт **тот же** бинарь и порт:

```bash
./scripts/demo.sh --local      # cargo build --release --locked + serve + health
./scripts/demo.sh --local --port 9000
```

Разница только в изоляции: нет `read_only`, нет non-root, `/sys` читается как
обычно. На поведение движка это не влияет.

## 6. Диагностика

| Симптом | Причина / решение |
|---|---|
| `Address already in use` | занят порт: `--port 9000` или `./scripts/demo.sh --stop` |
| `health-check не прошёл` | скрипт печатает логи; чаще всего занят порт или нет прав на bind |
| В контейнере «нет данных» по GPU | не смонтирован `/sys/class/drm` (или это не amdgpu) |
| `models/demo-tiny.gguf` нет | `cargo run --release --example demo_model -- models/demo-tiny.gguf` |
| `docker compose` не найден | старый Docker: скрипт соберёт и запустит через `docker run` |
| Модель «не видна» в контейнере | в контейнер попадают только `./models/*.gguf` (bind-mount) |
| Страница не открывается с другого хоста | сервер слушает `0.0.0.0:8090`, проверьте firewall |

## 7. Куда смотреть дальше

- **Как устроено внутри** — [ARCHITECTURE.md](ARCHITECTURE.md) (схема: [architecture.png](architecture.png)).
- **Что проверяют тесты и как сверяться с llama.cpp** — [TESTING.md](TESTING.md).
- **Что дальше по плану** — [PLAN.md](PLAN.md) (E4: GPU/HIP на gfx906).
