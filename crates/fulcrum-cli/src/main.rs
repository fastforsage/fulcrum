//! Fulcrum CLI: `inspect|tokenize|generate|serve|health`.
//!
//! inspect — шапка, метаданье и таблица тензоров (без чтения данных);
//! tokenize — SPM-токенизация текста словарём из GGUF;
//! generate — генерация текста реальной llama-моделью (E3-г);
//! serve — веб-монитор и HTTP-API генерации;
//! health — проверка жив ли сервер (для HEALTHCHECK в контейнере без shell).

use std::io::Write;

use fulcrum_gguf::GgufFile;
use fulcrum_runtime::backend::{resolve_threads, Backend, CpuBackend, Gemv};
use fulcrum_runtime::hip::HipBackend;
use fulcrum_runtime::model::AnyModel;
use fulcrum_tokenizer::Tokenizer;

/// Печать в stdout, которая не паникует на закрытом пайпе.
///
/// `fulcrum inspect model.gguf | head` — нормальный сценарий, а `println!`
/// в Rust паникует при `EPIPE` («failed printing to stdout: Broken pipe»).
/// Здесь ошибка записи трактуется как конец вывода: молча выходим с кодом 0,
/// как это делает любой unix-фильтр.
macro_rules! out {
    ($($arg:tt)*) => {{
        let mut so = std::io::stdout().lock();
        if std::io::Write::write_fmt(&mut so, format_args!($($arg)*))
            .and_then(|_| std::io::Write::write_all(&mut so, b"\n"))
            .is_err()
        {
            std::process::exit(0);
        }
    }};
}

/// То же, но без перевода строки — для потокового вывода генерации.
macro_rules! outn {
    ($($arg:tt)*) => {{
        let mut so = std::io::stdout().lock();
        if std::io::Write::write_fmt(&mut so, format_args!($($arg)*)).is_err() {
            std::process::exit(0);
        }
    }};
}

// модуль объявлен после макросов `out!`/`outn!`: `macro_rules!` виден только
// тому, что идёт ниже по тексту
mod doctor;
mod inspect;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.into_iter();
    let cmd = it.next();
    let arg = it.next();
    let extra = it.next();

    // у doctor нет позиционных аргументов: всё после него — флаги
    if cmd.as_deref() == Some("doctor") {
        let mut tail: Vec<String> = arg.into_iter().collect();
        if let Some(x) = extra {
            tail.push(x);
        }
        tail.extend(it);
        doctor::run(tail);
        return;
    }

    match (cmd.as_deref(), arg, extra) {
        (Some("inspect"), Some(path), rest) => {
            let mut tail: Vec<String> = rest.into_iter().collect();
            tail.extend(it);
            inspect::run(&path, tail)
        }
        (Some("tokenize"), Some(path), Some(text)) => tokenize(&path, &text),
        (Some("generate"), Some(path), rest) => {
            let mut tail: Vec<String> = rest.into_iter().collect();
            tail.extend(it);
            generate(&path, tail)
        }
        (Some("logits"), Some(path), Some(ids)) => {
            let tail: Vec<String> = it.collect();
            logits(&path, &ids, tail)
        }
        (Some("devices"), None, None) => devices(),
        (Some("ppl"), Some(path), arg) => {
            let mut tail: Vec<String> = arg.into_iter().collect();
            tail.extend(it);
            ppl(&path, tail)
        }
        (Some("bench"), a, b) => {
            let mut tail: Vec<String> = a.into_iter().chain(b).collect();
            tail.extend(it);
            bench(tail)
        }
        (Some("tensor"), Some(path), Some(name)) => tensor(&path, &name, it.next()),
        (Some("health") | Some("check"), a, b) => {
            let url = a.or(b);
            health(url.as_deref())
        }
        (Some("serve"), a, b) => {
            let mut tail: Vec<String> = a.into_iter().chain(b).collect();
            tail.extend(it);
            serve(tail)
        }
        (Some("-h") | Some("--help"), None, None) | (None, None, None) => usage(),
        _ => {
            usage_short();
            std::process::exit(2);
        }
    }
}

fn usage() {
    out!("fulcrum — GGUF/токенизатор/llama-рантайм/монитор/API");
    out!("usage: fulcrum inspect <file.gguf> [--vram-mb N] [--ram-mb N] [--ctx N] [--kv f32|q8_0]");
    out!("                       [--json] [--tensors] [--metadata]");
    out!("                            (раскладка по VRAM/RAM и оценка ток/с без загрузки весов)");
    out!("       fulcrum doctor [--json]   # что здесь работает: GPU, /dev/kfd, HIP, hsaco, mlock, модели");
    out!("       fulcrum tokenize <file.gguf> <text>");
    out!("       fulcrum generate <file.gguf> [prompt] [--n 32] [--temp 0.8] [--seed 42] [--greedy]");
    out!("                        [--backend cpu|hip|auto] [--hsaco gemv.hsaco]");
    out!("                        [--threads N] [--vram-mb N]");
    out!("       fulcrum devices      (что видит HIP: устройства, VRAM, версия)");
    out!("       fulcrum ppl <file.gguf> <текст|@файл> [--backend …]");
    out!("                            (perplexity: контроль качества; FULCRUM_TRACE=1 —");
    out!("                             ‖attn‖/‖ffn‖/‖x‖ по слоям, видно, где граф уезжает)");
    out!("       fulcrum bench [--device cpu|hip] [--hsaco FILE] [--size N] [--iters N] [--threads N]");
    out!("                            (замер GEMV: Гфлоп/с на выбранном устройстве)");
    out!("       fulcrum bench --quant q4k|q5k|q6k|iq4xs|q8|all [--size N]");
    out!("                            (замер квантованного ядра: мкс и ГБ/с по весам —");
    out!("                             это то, что определяет ток/с; FULCRUM_GEMV_LDS=0 —");
    out!("                             сравнить с чтением x из L2 вместо LDS)");
    out!("       fulcrum bench --rocblas [--size N] [--hsaco FILE]");
    out!("                            (плотный f32-GEMV: наше ядро против rocBLAS —");
    out!("                             мкс, ГБ/с и сверка чисел; квантованные веса");
    out!("                             rocBLAS не умеет — у него нет шкал на блок)");
    out!("       fulcrum bench --pcie [--size 64] [--iters 10]");
    out!("                            (сколько ГБ/с реально идёт хост ↔ карта: H2D и D2H,");
    out!("                             плюс мс на токен при f=0.8 и f=0.15; ядра не нужны)");
    out!("       fulcrum logits <file.gguf> 1,9038,2501   (отладка: логиты по id)");
    out!("       fulcrum tensor <file.gguf> <name> [row]  (отладка: деквант строки)");
    out!("       fulcrum health [http://127.0.0.1:8090/health]   (exit 0 — жив)");
    out!("         окружение: FULCRUM_BIND/MODEL/BACKEND/THREADS/CTX/HSACO/VRAM_MB");
    out!("       fulcrum serve [bind] [--model model.gguf] [--n 32]");
    out!("                        [--backend cpu|hip|auto] [--threads N] [--ctx N]");
    out!("                        [--hsaco gemv.hsaco] [--vram-mb N] [--mlock]");
    out!("                            (монитор + вкладка «анализ»: /api/models, /api/plan;");
    out!("                             с --model ещё и HTTP-API: /v1/completions)");
    out!("                            каталог моделей — FULCRUM_MODELS_DIR (по умолчанию /models)");
}

fn usage_short() {
    eprintln!("usage: fulcrum inspect <file.gguf> [--vram-mb N] [--ram-mb N] [--ctx N] [--json]");
    eprintln!("       fulcrum tokenize <file.gguf> <text>");
    eprintln!("       fulcrum generate <file.gguf> [prompt] [--n N] [--temp T] [--seed S] [--greedy]");
    eprintln!("                           [--backend cpu|hip|auto] [--hsaco FILE] [--threads N]");
    eprintln!("       fulcrum devices");
    eprintln!("       fulcrum ppl <file.gguf> <текст|@файл>");
    eprintln!("       fulcrum bench [--device cpu|hip] [--hsaco FILE] [--size N] [--quant q4k|all]");
    eprintln!("       fulcrum logits <file.gguf> <id,id,...>");
    eprintln!("       fulcrum tensor <file.gguf> <name> [row]");
    eprintln!("       fulcrum serve [bind] [--model FILE] [--backend cpu|hip|auto] [--threads N]");
    eprintln!("       fulcrum health [url]");
}

/// `fulcrum health [url]` — GET на `/health` и код возврата.
///
/// Нужен, чтобы контейнер мог проверять себя **без shell и без curl**: в образе
/// нет ни busybox, ни wget, а `HEALTHCHECK` должен быть одной командой.
fn health(url: Option<&str>) {
    let fallback = std::env::var("FULCRUM_HEALTH_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8090/health".to_string());
    let url = url.unwrap_or(fallback.as_str());
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    if url.starts_with("https://") {
        eprintln!("health: https не поддержан (нет TLS в std) — проверяйте через прокси");
        std::process::exit(2);
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/health"),
    };
    let authority = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:8090")
    };
    let path = if path.is_empty() { "/health" } else { path };

    let code = match std::net::TcpStream::connect(&authority) {
        Ok(mut s) => {
            let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(3)));
            let _ = s.set_write_timeout(Some(std::time::Duration::from_secs(3)));
            let req = format!("GET {path} HTTP/1.0\r\nHost: {authority}\r\nConnection: close\r\n\r\n");
            if s.write_all(req.as_bytes()).is_err() {
                eprintln!("health: {authority}: не удалось отправить запрос");
                std::process::exit(1);
            }
            let mut buf = [0u8; 64];
            match std::io::Read::read(&mut s, &mut buf) {
                Ok(n) if n > 0 => {
                    let head = String::from_utf8_lossy(&buf[..n]).lines().next().unwrap_or("").to_string();
                    out!("{head}");
                    head
                }
                _ => {
                    eprintln!("health: {authority}: пустой ответ");
                    std::process::exit(1);
                }
            }
        }
        Err(e) => {
            eprintln!("health: {authority}: {e}");
            std::process::exit(1);
        }
    };
    if code.split_whitespace().nth(1) == Some("200") {
        std::process::exit(0);
    }
    std::process::exit(1);
}

/// Переменная окружения, если она непустая.
fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// `fulcrum serve [bind] [--model …]` — монитор, а с моделью ещё и API.
///
/// Значения по умолчанию берутся из окружения — так контейнеру не нужен
/// shell-скрипт точки входа: `docker run -e FULCRUM_MODEL=/models/m.gguf image`
/// уже поднимает сервер с моделью. Флаги по-прежнему главнее окружения.
fn serve(args: Vec<String>) {
    let mut bind = env_nonempty("FULCRUM_BIND").unwrap_or_else(|| "0.0.0.0:8090".to_string());
    let mut model: Option<String> = env_nonempty("FULCRUM_MODEL");
    let mut kind = match env_nonempty("FULCRUM_BACKEND").as_deref() {
        Some("hip") | Some("gpu") => BackendKind::Hip,
        Some("auto") => BackendKind::Auto,
        _ => BackendKind::Cpu,
    };
    let mut threads: Option<usize> =
        env_nonempty("FULCRUM_THREADS").and_then(|v| v.parse().ok());
    let mut vram_mb: Option<usize> = env_nonempty("FULCRUM_VRAM_MB").and_then(|v| v.parse().ok());
    let mut hsaco: Option<String> = env_nonempty("FULCRUM_HSACO")
        .or_else(|| env_nonempty("FULCRUM_HIP_MODULE"));
    let mut ctx: Option<usize> = env_nonempty("FULCRUM_CTX").and_then(|v| v.parse().ok());
    let mut mlock = std::env::var("FULCRUM_MLOCK").map(|v| v == "1" || v == "true").unwrap_or(false);

    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" | "-m" => model = it.next(),
            "--backend" => {
                kind = match it.next().as_deref() {
                    Some("hip") | Some("gpu") => BackendKind::Hip,
                    Some("auto") => BackendKind::Auto,
                    _ => BackendKind::Cpu,
                }
            }
            "--threads" => threads = it.next().and_then(|v| v.parse().ok()),
            "--vram-mb" => vram_mb = it.next().and_then(|v| v.parse().ok()),
            "--hsaco" => hsaco = it.next(),
            "--ctx" => ctx = it.next().and_then(|v| v.parse().ok()),
            "--mlock" => mlock = true,
            other if other.starts_with('-') => {
                eprintln!("serve: неизвестный флаг {other}");
                std::process::exit(2);
            }
            other => bind = other.to_string(),
        }
    }

    // GPU-only запуск: CPU-путь не предлагаем вовсе. Ошибка — сразу и до модели,
    // иначе сервер молча поднимется на CPU, а это не то, что просили.
    if require_gpu() {
        kind = BackendKind::Hip;
        if let Err(e) = fulcrum_hip::Hip::load() {
            eprintln!("GPU обязателен (FULCRUM_REQUIRE_GPU=1), а HIP не загрузился: {e}");
            std::process::exit(1);
        }
    }

    let engine = model.map(|path| {
        if !report_contract(&path) {
            std::process::exit(1);
        }
        let backend = make_backend(kind, hsaco.as_deref(), vram_mb, threads);
        match fulcrum_server::Engine::open(std::path::Path::new(&path), backend, ctx) {
            Ok(e) => {
                if mlock {
                    let rep = e.lock_weights();
                    eprintln!("{}", rep.describe());
                }
                std::sync::Arc::new(e)
            }
            Err(e) => {
                eprintln!("ошибка: {path}: {e}");
                std::process::exit(1);
            }
        }
    });

    if let Err(e) = fulcrum_server::serve(&bind, engine) {
        eprintln!("serve {bind}: {e}");
        std::process::exit(1);
    }
}

/// Чем собран этот бинарь: версия + хеш из `FULCRUM_BUILD` (его ставит сборка
/// образа). Нужен, чтобы «образ не пересобрался» перестало быть догадкой.
fn build_stamp() -> String {
    let v = env!("CARGO_PKG_VERSION");
    match std::env::var("FULCRUM_BUILD") {
        Ok(b) if !b.trim().is_empty() => format!("{v}+{}", b.trim()),
        _ => format!("{v}+local"),
    }
}

/// Сказать в stderr, что файлу нужно для нашего графа — до чтения весов.
///
/// Одна строка при удаче («архитектура, 12/12 параметров, подстановок нет»)
/// и полный список препятствий при отказе: `load` дальше вернёт ту же
/// диагностику, но в лог она попадает **до** многосекундного mmap весов.
fn report_contract(path: &str) -> bool {
    match fulcrum_runtime::contract::of_path(std::path::Path::new(path)) {
        Ok(c) => {
            let ok = c.ok();
            for line in c.log_lines() {
                eprintln!("{line}");
            }
            if !ok {
                // «модель не подходит» бывает двух видов: файл правда чужой или
                // бинарь старше кода (в контейнере остался прежний образ). Без
                // отметки сборки это не отличить, и полдня уходит не туда.
                eprintln!(
                    "сборка: {} — если архитектура должна поддерживаться, бинарь/образ старше кода: \
                     пересоберите (docker compose up -d --build) или проверьте `fulcrum devices`",
                    build_stamp()
                );
            }
            ok
        }
        Err(e) => {
            eprintln!("шапка GGUF: {e}");
            false
        }
    }
}

/// Какой бэкенд просили.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendKind {
    Cpu,
    Hip,
    /// Пробуем GPU, при любой проблеме — CPU с предупреждением.
    Auto,
}

struct GenOpts {
    prompt: String,
    n: usize,
    temp: f32,
    seed: u64,
    ctx: usize,
    show_ids: bool,
    backend: BackendKind,
    /// Путь к `.hsaco`; пусто — берём FULCRUM_HIP_MODULE.
    hsaco: Option<String>,
    /// Сколько МиБ VRAM разрешено под кэш весов (иначе FULCRUM_VRAM_MB / 4096).
    vram_mb: Option<usize>,
    /// Сколько потоков считать на CPU (иначе FULCRUM_THREADS / все ядра).
    threads: Option<usize>,
    /// Зафиксировать веса в RAM (`mlock`): иначе своп и вытеснение съедают кэш.
    mlock: bool,
}

fn parse_gen_opts(tail: Vec<String>) -> GenOpts {
    let mut o = GenOpts {
        prompt: String::new(),
        n: 32,
        temp: 0.8,
        seed: 42,
        ctx: 0,
        show_ids: false,
        backend: BackendKind::Cpu,
        hsaco: None,
        vram_mb: None,
        threads: None,
        mlock: std::env::var("FULCRUM_MLOCK").map(|v| v == "1" || v == "true").unwrap_or(false),
    };
    let mut words: Vec<String> = Vec::new();
    let mut it = tail.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--n" | "-n" => o.n = it.next().and_then(|v| v.parse().ok()).unwrap_or(32),
            "--temp" | "-t" => o.temp = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.8),
            "--seed" | "-s" => o.seed = it.next().and_then(|v| v.parse().ok()).unwrap_or(42),
            "--ctx" => o.ctx = it.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--greedy" => o.temp = 0.0,
            "--backend" => {
                o.backend = match it.next().as_deref() {
                    Some("hip") => BackendKind::Hip,
                    Some("auto") => BackendKind::Auto,
                    _ => BackendKind::Cpu,
                }
            }
            "--hsaco" => o.hsaco = it.next(),
            "--vram-mb" => o.vram_mb = it.next().and_then(|v| v.parse().ok()),
            // `-t` занят температурой в generate, поэтому только длинная форма
            "--threads" => o.threads = it.next().and_then(|v| v.parse().ok()),
            "--show-ids" => o.show_ids = true,
            "--mlock" => o.mlock = true,
            other => words.push(other.to_string()),
        }
    }
    o.prompt = words.join(" ");
    o
}

/// Куда идти за HSACO-ядром: флаг важнее переменных окружения.
///
/// `FULCRUM_HIP_MODULE` — основное имя, `FULCRUM_HSACO` — то же самое (его
/// использует `scripts/gpu-acceptance.sh`, чтобы одна переменная годилась и
/// тестам, и CLI).
fn hsaco_path(flag: Option<&str>) -> Option<String> {
    flag.map(|s| s.to_string())
        .or_else(|| std::env::var("FULCRUM_HIP_MODULE").ok())
        .or_else(|| std::env::var("FULCRUM_HSACO").ok())
        .filter(|s| !s.is_empty())
        // Ровно тот путь, который ставит образ и ищет `doctor`: без этого
        // `fulcrum bench --device hip` на машине с ROCm требовал `--hsaco`,
        // хотя ядро уже лежит на месте.
        .or_else(|| {
            let p = "/usr/local/lib/fulcrum/gemv_f32.hsaco";
            std::path::Path::new(p).exists().then(|| p.to_string())
        })
}

/// Открыть GPU-бэкенд (или вернуть текст, почему не вышло).
///
/// Сначала библиотека, потом ядра: самая частая причина — «ROCm не стоит», и
/// сообщение должно говорить именно об этом, а не про отсутствующий `.hsaco`.
fn open_hip(hsaco: Option<&str>, vram_mb: Option<usize>) -> Result<HipBackend, String> {
    let backend = open_hip_quiet(hsaco, vram_mb)?;
    eprintln!(
        "GPU: {} — под веса до {:.0} МиБ VRAM",
        backend.describe(),
        backend.vram_budget() as f64 / (1u64 << 20) as f64
    );
    Ok(backend)
}

/// То же, но без строки в stderr: нужно, когда в одном процессе поднимается
/// два бэкенда (сравнение путей в `bench --rocblas`).
fn open_hip_quiet(hsaco: Option<&str>, vram_mb: Option<usize>) -> Result<HipBackend, String> {
    let hip = fulcrum_hip::Hip::load().map_err(|e| e.to_string())?;
    let path = hsaco_path(hsaco).ok_or_else(|| {
        "не заданы ядра gfx906: укажите --hsaco FILE или FULCRUM_HIP_MODULE=... (см. docs/HIP.md)"
            .to_string()
    })?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let backend = HipBackend::open_with_hip(hip, &bytes)?;
    Ok(match vram_mb {
        Some(mb) => backend.with_vram_budget(mb),
        None => backend,
    })
}

/// Бэкенд по флагу. `hip` без GPU — ошибка (пользователь попросил явно),
/// `auto` — откат на CPU с объяснением.
/// `FULCRUM_REQUIRE_GPU=1|true` — работать только на GPU, без отката на CPU.
fn require_gpu() -> bool {
    wants_gpu(std::env::var("FULCRUM_REQUIRE_GPU").ok().as_deref())
}

fn wants_gpu(v: Option<&str>) -> bool {
    matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("true") | Some("yes"))
}

/// Сравнение двух путей для **плотного f32** GEMV: наше ядро и rocBLAS.
///
/// Зачем отдельно от `bench --quant`: rocBLAS умеет только плотные матрицы. У
/// IQ4_XS/Q4_K/Q6_K своя шкала на 32 значения — применить её rocBLAS нечем,
/// поэтому квантованные GEMV остаются на `dp4a`-ядрах, и приписывать rocBLAS
/// ускорение 35B-модели было бы неправдой. А вот плотные f32-тензоры (F32 из
/// файла и путь «деквант на CPU → VRAM») он считает заметно лучше нашего ядра.
///
/// Печатает микросекунды, ГБ/с по весам и Гфлоп/с для обоих путей плюс сверку
/// чисел: ускорение, полученное ценой других чисел, нам не нужно.
fn bench_rocblas(size: usize, iters: Option<usize>, hsaco: Option<&str>) {
    let mut ours = open_hip_quiet(hsaco, None).unwrap_or_else(|e| {
        eprintln!("ошибка GPU: {e}");
        std::process::exit(1);
    });
    ours = ours.with_rocblas(false);
    let mut blas = open_hip_quiet(hsaco, None).unwrap_or_else(|e| {
        eprintln!("ошибка GPU: {e}");
        std::process::exit(1);
    });
    blas = blas.with_rocblas(true);
    eprintln!("GPU: {} — {}", ours.describe(), blas.rocblas_status());
    if blas.rocblas_status().starts_with("rocBLAS нет") {
        eprintln!(
            "rocBLAS не найден: он идёт в комплекте ROCm (/opt/rocm/lib/librocblas.so). \
             Сравнивать нечего — плотные f32 считает наше ядро."
        );
        std::process::exit(1);
    }

    // Те же данные, что у `bench`: детерминированные, без зависимостей.
    let n = size * size;
    let mut st: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 40) as f32 / 8_388_608.0) - 0.5
    };
    let mut w_bytes: Vec<u8> = Vec::with_capacity(n * 4);
    for _ in 0..n {
        w_bytes.extend_from_slice(&next().to_le_bytes());
    }
    let x: Vec<f32> = (0..size).map(|_| next()).collect();
    let g = Gemv {
        name: "bench.rocblas",
        dtype: fulcrum_gguf::DType::F32,
        rows: &w_bytes,
        row_bytes: size * 4,
        n_out: size,
        x: &x,
    };

    let time_one = |backend: &dyn Backend, y: &mut Vec<f32>| -> f64 {
        // прогрев: для GPU это ещё и заливка весов в VRAM
        if let Err(e) = backend.gemv(&g, y) {
            eprintln!("ошибка GEMV: {e}");
            std::process::exit(1);
        }
        let n_iter = iters.unwrap_or_else(|| {
            let t = std::time::Instant::now();
            let _ = backend.gemv(&g, y);
            let warm = t.elapsed().as_secs_f64().max(1e-9);
            ((0.3 / warm).ceil() as usize).clamp(1, 200)
        });
        let t0 = std::time::Instant::now();
        for _ in 0..n_iter {
            if let Err(e) = backend.gemv(&g, y) {
                eprintln!("ошибка GEMV: {e}");
                std::process::exit(1);
            }
        }
        t0.elapsed().as_secs_f64() / n_iter as f64
    };

    let mut y_ours = vec![0f32; size];
    let mut y_blas = vec![0f32; size];
    let ours_s = time_one(&ours, &mut y_ours);
    let blas_s = time_one(&blas, &mut y_blas);

    let bytes = (n * 4) as f64;
    let flops = 2.0 * (size as f64) * (size as f64);
    out!(
        "формат:     f32 · матрица {size}×{size} ({:.1} МиБ по весам)",
        bytes / (1u64 << 20) as f64
    );
    out!("путь                 мкс/вызов   ГБ/с по весам   Гфлоп/с");
    out!("-------------------------------------------------------");
    for (name, secs) in [("наше ядро gemv_f32", ours_s), ("rocBLAS sgemv", blas_s)] {
        out!(
            "{name:<20} {:>8.1}   {:>12.1}   {:>7.1}",
            secs * 1e6,
            bytes / secs / 1e9,
            flops / secs / 1e9
        );
    }
    // Сверка: путь rocBLAS не имеет права считать другие числа.
    let worst = y_ours
        .iter()
        .zip(&y_blas)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        / y_ours.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
    out!(
        "разница:    {:.1}× по времени · числа {} (отн. {worst:.1e})",
        ours_s / blas_s,
        if worst < 1e-3 { "сошлись" } else { "РАСХОДЯТСЯ" }
    );
    out!(
        "квантованные форматы (Q4_K/Q5_K/Q6_K/IQ4_XS) в rocBLAS не уходят: \
         у него нет шкал на блок — там работают dp4a-ядра (bench --quant)"
    );
}

/// Замер **квантованного** GEMV: то, чем модель реально считает на GPU.
///
/// Зачем отдельно от `bench`: плотный f32-замер ничего не говорит о скорости
/// квантованного ядра, а именно оно определяет ток/с (40 мс на токен из 196 —
/// это оно). Здесь печатаются микросекунды на вызов и **ГБ/с по весам**: у
/// HBM на MI50 ~800 ГБ/с, и если ядро даёт 26 — вопрос не в карте.
///
/// `FULCRUM_GEMV_LDS=0` переключает ядро на вариант с чтением `x` из L2, чтобы
/// сравнить на своём железе; числа при этом совпадают бит-в-бит.
fn bench_quant(
    which: &str,
    device: BackendKind,
    hsaco: Option<&str>,
    size: usize,
    iters: Option<usize>,
    threads: Option<usize>,
) {
    use fulcrum_gguf::DType;

    let dtypes: Vec<(&str, DType)> = match which.to_ascii_lowercase().as_str() {
        "q8" | "q8_0" => vec![("Q8_0", DType::Q8_0)],
        "q4k" | "q4_k" => vec![("Q4_K", DType::Q4_K)],
        "q5k" | "q5_k" => vec![("Q5_K", DType::Q5_K)],
        "q6k" | "q6_k" => vec![("Q6_K", DType::Q6_K)],
        "iq4xs" | "iq4_xs" => vec![("IQ4_XS", DType::IQ4_XS)],
        "all" => vec![
            ("Q4_K", DType::Q4_K),
            ("Q5_K", DType::Q5_K),
            ("Q6_K", DType::Q6_K),
            ("IQ4_XS", DType::IQ4_XS),
            ("Q8_0", DType::Q8_0),
        ],
        other => {
            eprintln!("bench: неизвестный формат {other} (q4k|q5k|q6k|iq4xs|q8|all)");
            std::process::exit(2);
        }
    };

    let backend = make_backend(device, hsaco, None, threads);
    let n_out = size;
    out!(
        "устройство: {} · матрица {}×{} · формат {}",
        backend.name(),
        n_out,
        size,
        which
    );
    if backend.is_gpu() {
        out!("транспорт:  {}", backend.stats_line().unwrap_or_default());
        out!(
            "активации:  {} (Q4_K/Q5_K/Q6_K/IQ4_XS; FULCRUM_GEMV_INT8=0 — float-ядро)",
            backend.activation_format()
        );
    }
    out!("формат     мкс/вызов   ГБ/с по весам   Гвызовов/с   (проверка)");
    out!("--------------------------------------------------------------");

    for (name, dtype) in dtypes {
        let Some((per_block, block_bytes)) = dtype.block() else {
            out!("{name:<10} нет раскладки блока");
            continue;
        };
        let (per_block, block_bytes) = (per_block as usize, block_bytes as usize);
        if size % per_block != 0 {
            out!("{name:<10} размер {size} не делится на {per_block}");
            continue;
        }
        let blocks = size / per_block;
        let row_bytes = blocks * block_bytes;

        // Детерминированные байты в раскладке формата. Шкалы (f16) ставим
        // конечными, чтобы не получить inf: значения q в 6 битах, d = 0.0625.
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as u8
        };
        let mut rows = vec![0u8; row_bytes * n_out];
        for r in 0..n_out {
            let base = r * row_bytes;
            for b in 0..blocks {
                let blk = base + b * block_bytes;
                for i in 0..block_bytes {
                    rows[blk + i] = next();
                }
                // шкалы: d (и dmin для Q4_K/Q5_K), у Q6_K — в конце блока
                let scale_at = match dtype {
                    DType::Q6_K => blk + block_bytes - 2,
                    _ => blk,
                };
                rows[scale_at] = 0x00;
                rows[scale_at + 1] = 0x2C; // f16 0.0625
                if matches!(dtype, DType::Q4_K | DType::Q5_K) {
                    rows[blk + 2] = 0x00;
                    rows[blk + 3] = 0x2C;
                }
            }
        }
        let x: Vec<f32> = (0..size)
            .map(|i| ((i as f32 * 0.001).sin()) * 0.5)
            .collect();
        let mut y = vec![0f32; n_out];
        let g = Gemv {
            name: "bench.gemv_quant",
            dtype,
            rows: &rows,
            row_bytes,
            n_out,
            x: &x,
        };

        let t0 = std::time::Instant::now();
        if let Err(e) = backend.gemv(&g, &mut y) {
            out!("{name:<10} ошибка: {e}");
            continue;
        }
        let warm = t0.elapsed().as_secs_f64();
        let iters = iters.unwrap_or_else(|| {
            ((0.3 / warm.max(1e-9)).ceil() as usize).clamp(3, 500)
        });
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            if let Err(e) = backend.gemv(&g, &mut y) {
                out!("{name:<10} ошибка: {e}");
                break;
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let us = secs / iters as f64 * 1e6;
        let gbs = (row_bytes * n_out) as f64 * iters as f64 / secs / 1e9;
        let calls = iters as f64 / secs;

        // Сверка с CPU-эталоном: ядро может быть быстрым и неправильным.
        // Допуск зависит от точности активаций: int8-ядро (q8_1) физически не
        // может дать 1e-3 на Q4_K — его шум порядка 1e-2, и это ожидаемо.
        let int8 = backend.activation_format() == "q8_1" && fulcrum_runtime::hip::i8_supported(dtype);
        // Допуски разные, потому что и ошибки разные по природе. int8 — шум
        // 8-битной активации (2e-2). float — тот же f32, но сумма идёт лейн за
        // лейном против построчной на CPU: на строках с взаимным погашением это
        // даёт 1e-3 на сумме 0.33 при слагаемых порядка единиц. 1e-3 ловил
        // именно это и печатал «1 строка расходится» на здоровом ядре, поэтому
        // 5e-3: ошибка раскладки даёт единицы, третий знак её не маскирует.
        let tol = if int8 { 2e-2 } else { 5e-3 };
        let cpu = CpuBackend::with_threads(resolve_threads(threads));
        let mut yc = vec![0f32; n_out];
        let check = match cpu.gemv(&g, &mut yc) {
            Ok(()) => {
                let mut bad = 0usize;
                let mut worst = 0f32;
                for i in 0..n_out {
                    let rel = (yc[i] - y[i]).abs() / yc[i].abs().max(1.0);
                    worst = worst.max(rel);
                    if rel > tol {
                        bad += 1;
                    }
                }
                if bad == 0 {
                    if int8 {
                        format!("ok, int8 (макс. откл. {worst:.1e})")
                    } else {
                        "ok".to_string()
                    }
                } else {
                    // Первые разошедшиеся строки — в stderr: по индексам видно,
                    // где кончается «правильная» часть (периодичность блока,
                    // строки или куска), и не нужно гадать по одному числу.
                    let mut rows: Vec<String> = Vec::new();
                    for i in 0..n_out {
                        if rows.len() >= 5 {
                            break;
                        }
                        let rel = (yc[i] - y[i]).abs() / yc[i].abs().max(1.0);
                        if rel > tol {
                            rows.push(format!("{i}: gpu {:.5} · cpu {:.5} · {rel:.1e}", y[i], yc[i]));
                        }
                    }
                    eprintln!("  {name}: расходятся строки — {}", rows.join(" · "));
                    format!("{bad} строк расходятся (макс. откл. {worst:.1e})")
                }
            }
            Err(e) => format!("эталон не посчитал: {e}"),
        };
        out!("{name:<10} {us:>9.1} {gbs:>14.1} {calls:>12.0}   ({check})");
    }
    if backend.is_gpu() {
        out!("--------------------------------------------------------------");
        out!("ориентир: MI50 HBM ~800 ГБ/с. Если ГБ/с далеко от этого, упор в ядро,");
        out!("а не в карту. Сравните с FULCRUM_GEMV_LDS=0 (x из L2 вместо LDS).");
    }
}

/// `fulcrum bench --pcie` — сколько ГБ/с реально идёт хост ↔ карта.
///
/// Это второй вход в модель скорости: время токена ≈ «веса из VRAM» +
/// `f` · «все веса» / эта скорость (см. docs/DECODE-PLAN.md §1). Ядра для
/// замера не нужны, поэтому .hsaco здесь не требуется.
fn bench_pcie(size: usize, iters: Option<usize>) {
    let hip = match fulcrum_hip::Hip::load() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("ошибка GPU: {e}");
            std::process::exit(1);
        }
    };
    let mb = size.clamp(16, 512);
    let iters = iters.unwrap_or(10).clamp(1, 200);
    match fulcrum_runtime::hip::transfer_gbs(&hip, mb, iters) {
        Ok((h2d, d2h)) => {
            out!("шина: {mb} МБ × {iters} · H2D {h2d:.1} ГБ/с · D2H {d2h:.1} ГБ/с");
            out!(
                "токен ≈ 11 мс (1 ГБ весов из VRAM) + f · 1 ГБ / {h2d:.1} ГБ/с: \
                 при f=0.8 — {:.0} мс, при f=0.15 — {:.0} мс",
                1000.0 * 0.8 / h2d,
                1000.0 * 0.15 / h2d
            );
        }
        Err(e) => {
            eprintln!("ошибка шины: {e}");
            std::process::exit(1);
        }
    }
}

fn make_backend(
    kind: BackendKind,
    hsaco: Option<&str>,
    vram_mb: Option<usize>,
    threads: Option<usize>,
) -> Box<dyn Backend> {
    let cpu = || -> Box<dyn Backend> { Box::new(CpuBackend::with_threads(resolve_threads(threads))) };
    match kind {
        BackendKind::Cpu => cpu(),
        BackendKind::Hip => match open_hip(hsaco, vram_mb) {
            Ok(b) => Box::new(b),
            Err(e) => {
                eprintln!("ошибка GPU: {e}");
                std::process::exit(1);
            }
        },
        BackendKind::Auto => match open_hip(hsaco, vram_mb) {
            Ok(b) => Box::new(b),
            Err(e) => {
                eprintln!("GPU недоступен ({e}) — работаю на CPU");
                cpu()
            }
        },
    }
}

/// `fulcrum devices` — что видит HIP на этой машине.
fn devices() {
    out!("== HIP ==");
    match fulcrum_hip::Hip::load() {
        Ok(hip) => {
            out!("библиотека: {}", hip.lib_path());
            out!(
                "версия HIP: {}",
                hip.version_string().unwrap_or_else(|| "не сообщается".into())
            );
            match hip.devices() {
                Ok(list) if !list.is_empty() => {
                    out!("устройств: {}", list.len());
                    for d in list {
                        // Если ROCm не отдал CU/warp/частоту (бывает и так), не
                        // печатаем нули: они читаются как «карта не работает».
                        let specs = if d.multiprocessors > 0 && d.warp_size > 0 && d.clock_khz > 0 {
                            format!(
                                "{} CU, warp {}, {} МГц",
                                d.multiprocessors,
                                d.warp_size,
                                d.clock_khz / 1000
                            )
                        } else {
                            "CU/warp/частота не сообщаются (hipDeviceGetAttribute молчит)"
                                .to_string()
                        };
                        let tflops = if d.multiprocessors > 0 && d.clock_khz > 0 {
                            format!("~{:.1} Тфлоп/с FP32", d.fp32_gflops() / 1000.0)
                        } else {
                            "Тфлоп/с: нет данных".to_string()
                        };
                        out!(
                            "  [{}] {} — {}, VRAM {:.1} ГиБ (свободно {:.1}), {}",
                            d.index,
                            d.name,
                            specs,
                            d.vram_total as f64 / (1u64 << 30) as f64,
                            d.vram_free as f64 / (1u64 << 30) as f64,
                            tflops
                        );
                    }
                    out!("");
                    out!("дальше: соберите ядра (docs/HIP.md) и запустите");
                    out!("  fulcrum generate model.gguf \"prompt\" --backend hip --hsaco gemv.hsaco");
                }
                Ok(_) => out!("устройств нет"),
                Err(e) => out!("устройства не читаются: {e}"),
            }
        }
        Err(e) => {
            out!("GPU: нет");
            out!("  {e}");
            out!("");
            out!("это нормально: CPU-путь не требует ROCm.");
            out!("проверка GPU на машине с ROCm: FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so fulcrum devices");
        }
    }
    out!("");
    out!("автовыбор: fulcrum generate model.gguf ... --backend auto");
}


/// `fulcrum bench` — замер GEMV на выбранном устройстве.
///
/// Мерит то, что реально упирается в железо: `y = W·x` для матрицы `size×size`
/// в f32. По умолчанию 2048×2048 — это размерность TinyLlama (d=2048), то есть
/// одна матрица слоя. Число итераций подбирается так, чтобы замер длился ~0,3 с.
fn bench(args: Vec<String>) {
    let mut device = BackendKind::Cpu;
    let mut hsaco: Option<String> = None;
    let mut size = 2048usize;
    let mut iters: Option<usize> = None;
    let mut threads: Option<usize> = None;
    let mut quant: Option<String> = None;
    let mut pcie = false;
    let mut rocblas = false;
    let mut device_given = false;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--device" | "--backend" => {
                device_given = true;
                device = match it.next().as_deref() {
                    Some("hip") | Some("gpu") => BackendKind::Hip,
                    Some("auto") => BackendKind::Auto,
                    _ => BackendKind::Cpu,
                }
            }
            "--hsaco" => hsaco = it.next(),
            "--pcie" | "--transfer" => pcie = true,
            "--rocblas" | "--compare-rocblas" => rocblas = true,
            "--quant" | "-q" => quant = it.next(),
            "--size" | "-s" => size = it.next().and_then(|v| v.parse().ok()).unwrap_or(size),
            "--iters" => iters = it.next().and_then(|v| v.parse().ok()),
            "--threads" | "-t" => threads = it.next().and_then(|v| v.parse().ok()),
            other => {
                eprintln!("bench: неизвестный аргумент {other}");
                std::process::exit(2);
            }
        }
    }
    if size < 64 || size > 16384 {
        eprintln!("bench: размер должен быть 64…16384 (получено {size})");
        std::process::exit(2);
    }
    // `bench --quant` — это замер ядра: 2514 мкс на CPU против 107 мкс на
    // gfx906. Без `--device` он молча мерил CPU, и в логе выходила «полоса
    // в 20 раз хуже», хотя карту просто не спросили.
    if quant.is_some() && !device_given {
        device = BackendKind::Auto;
    }

    if pcie {
        bench_pcie(size, iters);
        return;
    }

    if rocblas {
        bench_rocblas(size, iters, hsaco.as_deref());
        return;
    }

    if let Some(q) = quant.as_deref() {
        bench_quant(&q, device, hsaco.as_deref(), size, iters, threads);
        return;
    }

    let backend = make_backend(device, hsaco.as_deref(), None, threads);
    let n = size * size;

    // Данные — детерминированные, без зависимостей: LCG как в тестах.
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / 8_388_608.0) - 0.5 // [-0.5, 0.5)
    };
    let mut w = vec![0f32; n];
    for v in w.iter_mut() {
        *v = next();
    }
    let x: Vec<f32> = (0..size).map(|_| next()).collect();
    let mut y = vec![0f32; size];
    let mut w_bytes = Vec::with_capacity(n * 4);
    for v in &w {
        w_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let g = Gemv {
        name: "bench.gemv",
        dtype: fulcrum_gguf::DType::F32,
        rows: &w_bytes,
        row_bytes: size * 4,
        n_out: size,
        x: &x,
    };

    let flops = 2.0 * (size as f64) * (size as f64);
    let one = |y: &mut Vec<f32>| {
        if let Err(e) = backend.gemv(&g, y) {
            eprintln!("ошибка GEMV: {e}");
            std::process::exit(1);
        }
    };

    out!(
        "устройство: {} (потоков: {})",
        backend.name(),
        backend.threads().max(1)
    );
    out!("матрица:    {size}×{size} f32 ({:.1} МиБ), {} итераций", (n * 4) as f64 / (1u64 << 20) as f64,
        iters.map(|i| i.to_string()).unwrap_or_else(|| "авто".into()));

    // Прогрев (для GPU он же — заливка весов в VRAM) и калибровка.
    let t0 = std::time::Instant::now();
    one(&mut y);
    let warm = t0.elapsed().as_secs_f64();
    let iters = iters.unwrap_or_else(|| {
        let want = 0.3;
        ((want / warm.max(1e-9)).ceil() as usize).clamp(1, 200)
    });

    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        one(&mut y);
    }
    let secs = t0.elapsed().as_secs_f64();
    let per_iter = secs / iters as f64;
    let gflops = flops * iters as f64 / secs / 1e9;

    out!("прогрев:    {:.1} мс (включая заливку весов)", warm * 1000.0);
    out!("итого:      {:.3} с на {iters} итераций", secs);
    out!("на итерацию: {:.3} мс", per_iter * 1000.0);
    out!("скорость:   {gflops:.1} Гфлоп/с");

    // Проверка результата: первые 8 элементов против наивного dot на CPU.
    let mut ok = true;
    for r in 0..8.min(size) {
        let mut acc = 0f64;
        for i in 0..size {
            acc += w[r * size + i] as f64 * x[i] as f64;
        }
        let expect = acc as f32;
        let got = y[r];
        if (expect - got).abs() > 1e-3 * expect.abs().max(1.0) {
            ok = false;
            out!("строка {r}: ожидали {expect:.6}, получили {got:.6}");
        }
    }
    out!("проверка:   {}", if ok { "ok" } else { "РАСХОЖДЕНИЕ" });

    // Ориентир: у 1B-модели ~2,2 Гфлоп на токен, и почти всё — такие GEMV.
    let tok_per_s = gflops / 2.2;
    out!("оценка:     ~{tok_per_s:.1} ток/с для 1B-модели, если бы всё было GEMV");
    if backend.is_gpu() {
        out!("в VRAM:     {:.1} МиБ под веса", backend.vram_used() as f64 / (1u64 << 20) as f64);
    }
    if !ok {
        std::process::exit(1);
    }
}


/// `fulcrum ppl` — perplexity модели на фиксированном тексте.
///
/// Это наш контроль качества: любая оптимизация (GPU, фьюзинг, другой порядок
/// суммирования) обязана оставлять PPL **тем же** — до последнего знака, если
/// числа не менялись, и в пределах шума, если менялись. Без такой метрики
/// «стало быстрее» неотличимо от «стало хуже».
///
/// Считаем честно: NLL каждого токена по логитам предыдущего шага
/// (`log_softmax`), текстовый аргумент, начинающийся с `@`, читается из файла.
fn ppl(path: &str, args: Vec<String>) {
    let o = parse_gen_opts(args.clone());
    let text = match args.iter().find(|a| !a.starts_with('-')) {
        Some(a) if a.starts_with('@') => {
            let f = &a[1..];
            match std::fs::read_to_string(f) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("ошибка: {f}: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some(a) => a.clone(),
        None => {
            eprintln!("usage: fulcrum ppl <file.gguf> <текст|@файл> [--backend cpu|hip]");
            std::process::exit(2);
        }
    };

    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    drop(g);

    let ids = match tok.encode_prefixed(&text, tok.add_bos_token) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ошибка токенизации: {e}");
            std::process::exit(1);
        }
    };
    if ids.len() < 2 {
        eprintln!("ppl: в тексте меньше двух токенов — считать нечего");
        std::process::exit(2);
    }

    let backend = make_backend(o.backend, o.hsaco.as_deref(), o.vram_mb, o.threads);
    if !report_contract(path) {
        std::process::exit(1);
    }
    let t0 = std::time::Instant::now();
    let mut model = match AnyModel::open(std::path::Path::new(path), backend) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(1);
        }
    };
    let load_s = t0.elapsed().as_secs_f32();

    // Хвост, который не влезает в контекст, отбрасываем: PPL на обрезанном
    // тексте — это PPL другого текста, о нём надо предупредить.
    let mut ids = ids;
    let ctx = model.ctx();
    if ids.len() > ctx {
        eprintln!("внимание: текст обрезан до {ctx} токенов (контекст модели)");
        ids.truncate(ctx);
    }

    model.reset();
    let mut nll = 0f64;
    let mut worst: (f32, u32) = (0.0, 0);
    // Первый же прогноз — самый быстрый признак «граф жив»: у исправной модели
    // после первого токена уже видно осмысленное продолжение.
    let mut first_pred: Option<(u32, f32)> = None;
    for i in 1..ids.len() {
        let lg = model.forward(ids[i - 1], i - 1);
        let t = ids[i] as usize;
        let max = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = lg.iter().map(|v| ((v - max) as f64).exp()).sum();
        let n = -(lg[t] - max) as f64 + sum.ln();
        nll += n;
        if n as f32 > worst.0 {
            worst = (n as f32, ids[i]);
        }
        if i == 1 {
            let (best, best_lg) = lg
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |acc, (j, &x)| if x > acc.1 { (j, x) } else { acc });
            let p = ((best_lg - max) as f64).exp() / sum;
            first_pred = Some((best as u32, p as f32));
        }
    }
    let n = (ids.len() - 1) as f64;
    let per_tok = nll / n;
    let bits = per_tok / std::f64::consts::LN_2;

    out!(
        "модель:     {} слоёв, d={}, граф {}, бэкенд {}",
        model.n_layers(),
        model.d_model(),
        model.kind(),
        model.backend_name()
    );
    out!("загрузка:   {load_s:.1} c");
    out!("токенов:    {} (в зачёт {})", ids.len(), n as usize);
    out!("NLL:        {per_tok:.4} нат/токен, {bits:.4} бит/токен");
    out!("perplexity: {:.4}", per_tok.exp());
    out!("худший токен: id {} — {:.2} нат", worst.1, worst.0);
    if let Some((id, p)) = first_pred {
        let s = tok.token_str(id).unwrap_or("?");
        out!("прогноз после 1-го токена: id {id} «{s}» p={p:.4}");
    }
    if model.vram_used() > 0 {
        out!("в VRAM:     {:.1} МиБ под веса", model.vram_used() as f64 / (1u64 << 20) as f64);
    }
}

fn generate(path: &str, args: Vec<String>) {
    let o = parse_gen_opts(args);

    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    drop(g);

    let backend = make_backend(o.backend, o.hsaco.as_deref(), o.vram_mb, o.threads);
    if !report_contract(path) {
        std::process::exit(1);
    }
    let t0 = std::time::Instant::now();
    // Граф выбирается по шапке: плотная/экспертная llama-семейка или гибрид
    // qwen3.5 (линейные слои + полное внимание + MTP). Раньше здесь был
    // `LlamaModel` напрямую, и гибридный файл падал на «нужен другой граф».
    let mut model = match AnyModel::open(std::path::Path::new(path), backend) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(1);
        }
    };
    let load_s = t0.elapsed().as_secs_f32();

    if o.mlock {
        match model.lock_weights(false) {
            Some(rep) => eprintln!("{}", rep.describe()),
            None => eprintln!("--mlock: прижать нечего (в файле нет матриц экспертов)"),
        }
    }

    // Контекст по умолчанию: не «сколько влезло в шапку», а сколько нужно
    // генерации. У Ornith в шапке 262144 — это KV на ~5.9 ГиБ VRAM, и он
    // молча отнимается у кэша весов: на 16 ГиБ карте веса уходят в PCIe
    // (`f` → 0.8), и токен стоит 200 мс вместо 12. Модель от этого не
    // ломается, поэтому забыть `--ctx` легко, а найти — тяжело.
    let default_ctx = 8192;
    let want_ctx = if o.ctx > 0 {
        o.ctx.min(model.ctx())
    } else {
        default_ctx.min(model.ctx())
    };
    if o.ctx == 0 && model.ctx() > default_ctx {
        eprintln!(
            "ctx не задан: беру {want_ctx} вместо {} из шапки — KV на {} токенов съел бы \
             VRAM у весов; для длинного контекста передайте --ctx N",
            model.ctx(),
            model.ctx()
        );
    }
    if want_ctx != model.ctx() {
        model.set_ctx(want_ctx);
    }
    // План VRAM — после выбора контекста: именно ctx решает, сколько VRAM
    // останется весам (и, значит, какой будет f).
    if let Some(line) = model.vram_plan() {
        eprintln!("{line}");
    }
    let ctx_left = model.ctx().saturating_sub(o.n + 2);
    let mut prompt = o.prompt.clone();
    if prompt.is_empty() {
        prompt = "Once upon a time".to_string();
    }

    let mut ids = match tok.encode_prefixed(&prompt, tok.add_bos_token) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ошибка токенизации: {e}");
            std::process::exit(1);
        }
    };
    if ids.len() > ctx_left {
        ids.truncate(ctx_left);
    }

    let (n_heads, n_kv) = model.heads();
    eprintln!(
        "модель: {} слоёв, d={}, граф {}, heads={n_heads}/{n_kv} kv, vocab={}, ctx={}, бэкенд {} ({} потоков) — загружена за {load_s:.1} c",
        model.n_layers(),
        model.d_model(),
        model.kind(),
        model.vocab(),
        model.ctx(),
        model.backend_name(),
        model.threads().max(1),
    );
    if let Some((n_exp, n_used, d_ff)) = model.moe() {
        eprintln!(
            "смешивание экспертов: {n_exp} в слое, активируется {n_used} на токен, ширина эксперта {d_ff}"
        );
    }
    if model.has_mtp() {
        eprintln!("MTP-голова в файле есть (спекулятивное декодирование пока не подключено)");
    }
    eprintln!("промпт: {:?} → {} токенов", prompt, ids.len());

    outn!("{prompt}");
    std::io::stdout().flush().ok();

    if o.show_ids {
        let probe = ids.clone();
        let lg = model.eval_tokens(&probe);
        let nan = lg.iter().filter(|v| v.is_nan()).count();
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mn = lg.iter().cloned().fold(f32::INFINITY, f32::min);
        eprintln!("[debug] logits: min={mn:.4} max={mx:.4} nan={nan} из {}", lg.len());
        let mut top: Vec<(usize, f32)> = lg.iter().cloned().enumerate().collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (i, v) in top.iter().take(5) {
            eprintln!("[debug]   id={i} logit={v:.4} token={:?}", tok.token_str(*i as u32).unwrap_or("?"));
        }
    }

    let generated = generate_loop(&mut model, &tok, &mut ids, &o);
    out!("");
    eprintln!("сгенерировано: {} токенов", generated);
}

fn generate_loop(
    model: &mut AnyModel,
    tok: &Tokenizer,
    ids: &mut Vec<u32>,
    o: &GenOpts,
) -> usize {
    let mut seed = o.seed;
    let start = std::time::Instant::now();
    let mut produced = 0usize;

    // префилл: промпт целиком, берём логиты последнего токена
    let mut pos = 0usize;
    let mut logits = Vec::new();
    let t_prefill = std::time::Instant::now();
    for &t in ids.iter() {
        logits = model.forward(t, pos);
        pos += 1;
    }
    // Первый прогон на 35B-файле идёт минутами: без этой строки «зависло» и
    // «считает» не отличить. Заодно видно, осели веса в VRAM или стримятся.
    let prefill_s = t_prefill.elapsed().as_secs_f32();
    if let Some(st) = model.backend_stats() {
        // `\n` — потому что промпт выше печатается в stdout без перевода строки:
        // без него в терминале выходило «Расскажи про Венерупрефилл: …».
        eprintln!("\nпрефилл: {} токенов за {prefill_s:.1} c · {st}", ids.len());
    } else {
        eprintln!("\nпрефилл: {} токенов за {prefill_s:.1} c", ids.len());
    }
    let mut slow = 0usize;

    for _ in 0..o.n {
        let next = fulcrum_runtime::llama::sample(&logits, o.temp, 40, &mut seed);
        if Some(next) == tok.eos_id {
            break;
        }
        if o.show_ids {
            eprintln!("  id={next} token={:?}", tok.token_str(next).unwrap_or("?"));
        }
        outn!("{}", tok.decode(&[next]));
        std::io::stdout().flush().ok();
        produced += 1;
        ids.push(next);

        if pos + 1 >= model.ctx() {
            eprintln!("\n[упёрлись в ctx]");
            break;
        }
        let t_tok = std::time::Instant::now();
        logits = model.forward(next, pos);
        let ms = t_tok.elapsed().as_millis();
        // Медленный токен — это стриминг весов по PCIe. Сказать об этом сразу,
        // а не после сотого токена, когда уже ушли минуты.
        if ms >= 2000 {
            slow += 1;
            if slow <= 3 {
                eprintln!("  токен {produced}: {ms} мс — веса не в VRAM, идут по PCIe (поднимите --vram-mb)");
            }
        }
        pos += 1;
    }

    // перевод строки: иначе служебная сводка (stderr) прилипает к тексту (stdout)
    out!("");

    let dt = start.elapsed().as_secs_f32();
    if dt > 0.0 && produced > 0 {
        eprintln!("скорость: {:.2} ток/с ({:.2} c на токен)", produced as f32 / dt, dt / produced as f32);
    }
    if model.vram_used() > 0 {
        eprintln!("в VRAM: {:.1} МиБ под веса", model.vram_used() as f64 / (1u64 << 20) as f64);
    }
    if slow > 3 {
        eprintln!(
            "медленных токенов (>2 c): {slow} — почти всё время уходит на PCIe, \
             а не на счёт: поднимите --vram-mb или возьмите квант поменьше"
        );
    }
    // Где именно ушло время: без этого «1.9 ток/с» — просто цифра.
    if let Some(st) = model.backend_stats() {
        eprintln!("профиль бэкенда: {st}");
    }
    produced
}

/// Отладка: деквант строки тензора — сверка с эталонным деквантом (ggml).
fn tensor(path: &str, name: &str, row: Option<String>) {
    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    let t = match g.tensors.iter().find(|t| t.name == name) {
        Some(t) => t.clone(),
        None => {
            eprintln!("нет тензора {name}");
            std::process::exit(1);
        }
    };
    let data = std::fs::read(path).unwrap_or_default();
    let dtype = t.dtype_enum().expect("неизвестный dtype");
    let n_in = t.dims[0] as usize;
    let n_out: usize = t.dims.iter().skip(1).product::<u64>() as usize;
    let row_bytes = dtype.row_bytes(n_in as u64).expect("размер строки") as usize;
    let r: usize = row.and_then(|v| v.parse().ok()).unwrap_or(0);
    let start = (g.data_offset + t.offset) as usize + r * row_bytes;
    let mut vals = vec![0f32; n_in];
    if let Err(e) = fulcrum_kernels::quant::dequant_row_by_id(t.dtype, &data[start..start + row_bytes], &mut vals) {
        eprintln!("dequant: {e}");
        std::process::exit(1);
    }
    out!("name {} dtype {} dims {:?} rows {}", t.name, dtype.name(), t.dims, n_out);
    out!(
        "first8: {}",
        vals.iter().take(8).map(|v| format!("{v:.7}")).collect::<Vec<_>>().join(" ")
    );
    let n = vals.len() as f64;
    let mean = vals.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = vals.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
    out!("mean {mean:.8} std {:.8}", var.sqrt());
}

/// Отладка: логиты после прогона заданных token-id (сверка с эталоном).
fn logits(path: &str, ids: &str, tail: Vec<String>) {
    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    drop(g);
    let o = parse_gen_opts(tail);
    let toks: Vec<u32> = ids
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    if toks.is_empty() {
        eprintln!("нужен список id: fulcrum logits model.gguf 1,9038,2501");
        std::process::exit(2);
    }
    let backend = make_backend(o.backend, o.hsaco.as_deref(), o.vram_mb, o.threads);
    if !report_contract(path) {
        std::process::exit(1);
    }
    let mut model = match AnyModel::open(std::path::Path::new(path), backend) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(1);
        }
    };
    let lg = model.eval_tokens(&toks);
    out!("ids: {}", toks.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
    out!(
        "first8: {}",
        lg.iter().take(8).map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(" ")
    );
    let mut top: Vec<(usize, f32)> = lg.iter().cloned().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let items: Vec<String> = top
        .iter()
        .take(5)
        .map(|(i, v)| format!("[{i}]={v:.6} {:?}", tok.token_str(*i as u32).unwrap_or("?")))
        .collect();
    out!("top5: {}", items.join("  "));
}

fn trunc(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max.saturating_sub(1)).collect();
    format!("{cut}…")
}

fn tokenize(path: &str, text: &str) {
    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };
    let ids = match tok.encode(text, true) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(1);
        }
    };

    out!("vocab:    {} (type {})", tok.vocab_size(), tok.kind());
    out!("bos/eos:  {:?} / {:?}", tok.bos_id, tok.eos_id);
    out!("ids:      {}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
    out!(
        "tokens:   [{}]",
        ids.iter()
            .map(|&i| format!("{:?}", tok.token_str(i).unwrap_or("?")))
            .collect::<Vec<_>>()
            .join(", ")
    );
    out!("decode:   {:?}", tok.decode(&ids));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn require_gpu_flag_is_parsed_strictly() {
        for on in ["1", "true", "TRUE", " yes "] {
            assert!(wants_gpu(Some(on)), "{on:?} должно включать GPU-only");
        }
        for off in ["", "0", "false", "no", "cpu", "2"] {
            assert!(!wants_gpu(Some(off)), "{off:?} не должно включать GPU-only");
        }
        assert!(!wants_gpu(None), "без переменной живём как раньше");
    }

    fn opts(args: &[&str]) -> GenOpts {
        parse_gen_opts(args.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn gen_defaults() {
        let o = opts(&[]);
        assert_eq!(o.n, 32);
        assert_eq!(o.temp, 0.8);
        assert_eq!(o.seed, 42);
        assert_eq!(o.ctx, 0);
        assert!(!o.show_ids);
        assert_eq!(o.prompt, "");
    }

    #[test]
    fn gen_flags_long_and_short() {
        let o = opts(&["Hello", "world", "--n", "8", "-t", "0.25", "--seed", "7", "--ctx", "512"]);
        assert_eq!(o.n, 8);
        assert_eq!(o.temp, 0.25);
        assert_eq!(o.seed, 7);
        assert_eq!(o.ctx, 512);
        assert_eq!(o.prompt, "Hello world", "слова промпта должны склеиваться через пробел");
    }

    #[test]
    fn greedy_overrides_temperature_and_flags_are_order_independent() {
        // --greedy после --temp: температура обнуляется
        let o = opts(&["--temp", "1.5", "--greedy"]);
        assert_eq!(o.temp, 0.0);
        // --temp после --greedy: явное значение главнее
        let o = opts(&["--greedy", "--temp", "0.7"]);
        assert_eq!(o.temp, 0.7);
    }

    #[test]
    fn bad_or_missing_values_fall_back_to_defaults() {
        // нечисловое значение и флаг в конце строки не паникуют
        let o = opts(&["--n", "abc", "--seed"]);
        assert_eq!(o.n, 32);
        assert_eq!(o.seed, 42);
        assert_eq!(o.temp, 0.8);
        // промпт при этом пуст: мусорные значения съедены флагами
        assert_eq!(o.prompt, "");
    }

    #[test]
    fn show_ids_flag() {
        assert!(opts(&["--show-ids"]).show_ids);
        assert!(opts(&["--show-ids", "prompt"]).show_ids);
    }

    #[test]
    fn trunc_keeps_short_and_cuts_long_by_chars() {
        assert_eq!(trunc("abc", 10), "abc");
        assert_eq!(trunc("abcdef", 6), "abcdef");
        // ровно лимит символов, а не байт
        assert_eq!(trunc("Привет", 6), "Привет");
        let cut = trunc("Приветствие", 6);
        assert_eq!(cut.chars().count(), 6);
        assert!(cut.ends_with('…'));
        assert_eq!(cut, "Приве…");
    }
}
