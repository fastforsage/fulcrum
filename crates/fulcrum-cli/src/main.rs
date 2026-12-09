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
use fulcrum_runtime::llama::LlamaModel;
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.into_iter();
    let cmd = it.next();
    let arg = it.next();
    let extra = it.next();

    match (cmd.as_deref(), arg, extra) {
        (Some("inspect"), Some(path), None) => inspect(&path),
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
    out!("usage: fulcrum inspect <file.gguf>");
    out!("       fulcrum tokenize <file.gguf> <text>");
    out!("       fulcrum generate <file.gguf> [prompt] [--n 32] [--temp 0.8] [--seed 42] [--greedy]");
    out!("                        [--backend cpu|hip|auto] [--hsaco gemv.hsaco]");
    out!("                        [--threads N] [--vram-mb N]");
    out!("       fulcrum devices      (что видит HIP: устройства, VRAM, версия)");
    out!("       fulcrum ppl <file.gguf> <текст|@файл> [--backend …]");
    out!("                            (perplexity: контроль качества после оптимизаций)");
    out!("       fulcrum bench [--device cpu|hip] [--hsaco FILE] [--size N] [--iters N] [--threads N]");
    out!("                            (замер GEMV: Гфлоп/с на выбранном устройстве)");
    out!("       fulcrum logits <file.gguf> 1,9038,2501   (отладка: логиты по id)");
    out!("       fulcrum tensor <file.gguf> <name> [row]  (отладка: деквант строки)");
    out!("       fulcrum health [http://127.0.0.1:8090/health]   (exit 0 — жив)");
    out!("         окружение: FULCRUM_BIND/MODEL/BACKEND/THREADS/CTX/HSACO/VRAM_MB");
    out!("       fulcrum serve [bind] [--model model.gguf] [--n 32]");
    out!("                        [--backend cpu|hip|auto] [--threads N] [--ctx N]");
    out!("                        [--hsaco gemv.hsaco] [--vram-mb N]");
    out!("                            (монитор; с --model ещё и HTTP-API: /v1/completions)");
}

fn usage_short() {
    eprintln!("usage: fulcrum inspect <file.gguf>");
    eprintln!("       fulcrum tokenize <file.gguf> <text>");
    eprintln!("       fulcrum generate <file.gguf> [prompt] [--n N] [--temp T] [--seed S] [--greedy]");
    eprintln!("                           [--backend cpu|hip|auto] [--hsaco FILE] [--threads N]");
    eprintln!("       fulcrum devices");
    eprintln!("       fulcrum ppl <file.gguf> <текст|@файл>");
    eprintln!("       fulcrum bench [--device cpu|hip] [--hsaco FILE] [--size N]");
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
            other if other.starts_with('-') => {
                eprintln!("serve: неизвестный флаг {other}");
                std::process::exit(2);
            }
            other => bind = other.to_string(),
        }
    }

    let engine = model.map(|path| {
        let backend = make_backend(kind, hsaco.as_deref(), vram_mb, threads);
        match fulcrum_server::Engine::open(std::path::Path::new(&path), backend, ctx) {
            Ok(e) => std::sync::Arc::new(e),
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

fn inspect(path: &str) {
    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };

    out!("file:         {path}");
    out!("gguf version: {}", g.version);
    out!("alignment:    {}", g.alignment);
    out!("data offset:  {}", g.data_offset);
    out!("tensors:      {}", g.tensors.len());
    out!("metadata:     {}", g.metadata.len());

    out!("\n== metadata ==");
    let mut keys: Vec<&String> = g.metadata.keys().collect();
    keys.sort();
    for k in keys {
        let v = &g.metadata[k];
        out!("  {k} = {}", v.display());
    }

    engine_summary(&g);

    out!("\n== tensors ==");
    out!("  {:<40} {:<18} {:<6} {}", "name", "shape", "dtype", "bytes");
    for t in &g.tensors {
        let shape: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
        let shape = format!("[{}]", shape.join(", "));
        let dt = t.dtype_enum().map(|d| d.name().to_string()).unwrap_or_else(|| format!("?({})", t.dtype));
        let nbytes = t.nbytes().map(|n| n.to_string()).unwrap_or_else(|| "quant".to_string());
        out!("  {:<40} {:<18} {:<6} {}", trunc(&t.name, 40), trunc(&shape, 18), dt, nbytes);
    }
}

/// Что движок умеет с этой моделью: архитектура, MoE-параметры, форматы.
///
/// Раньше `generate` на незнакомой архитектуре просто отказывал, и приходилось
/// гадать, что в файле лежит. Здесь ответ до запуска: поддерживается или нет,
/// сколько экспертов, какие форматы весов и сколько всё это займёт.
fn engine_summary(g: &GgufFile) {
    let arch = g.str_meta("general.architecture").unwrap_or("?");
    let known = matches!(arch, "llama" | "qwen3" | "qwen3moe");
    out!("\n== движок ==");
    if known {
        out!("архитектура:  {arch} — поддерживается");
    } else {
        out!("архитектура:  {arch} — НЕ поддерживается (умеем: llama, qwen3, qwen3moe)");
    }

    let num = |k: &str| -> Option<u64> {
        match g.metadata.get(&format!("{arch}.{k}")) {
            Some(fulcrum_gguf::Value::U32(v)) => Some(*v as u64),
            Some(fulcrum_gguf::Value::U64(v)) => Some(*v),
            Some(fulcrum_gguf::Value::I32(v)) if *v > 0 => Some(*v as u64),
            _ => None,
        }
    };
    let flt = |k: &str| -> Option<f32> {
        match g.metadata.get(&format!("{arch}.{k}")) {
            Some(fulcrum_gguf::Value::F32(v)) => Some(*v),
            Some(fulcrum_gguf::Value::F64(v)) => Some(*v as f32),
            _ => None,
        }
    };

    let line = |label: &str, val: String| out!("{:<15}{val}", format!("{label}:"));
    if let (Some(n), Some(used)) = (num("expert_count"), num("expert_used_count")) {
        let ff = num("expert_feed_forward_length").unwrap_or(0);
        line(
            "тип",
            format!("MoE — экспертов {n}, на токен {used}, ширина эксперта {ff}"),
        );
        if let Some(sc) = flt("expert_weights_scale") {
            line("scale", format!("expert_weights_scale = {sc}"));
        }
    } else if known {
        line("тип", "плотная (FFN на каждом слое)".to_string());
    }
    if let Some(h) = num("attention.head_count") {
        let kv = num("attention.head_count_kv").unwrap_or(h);
        let hd = g
            .tensors
            .iter()
            .find(|t| t.name == "blk.0.attn_q.weight")
            .and_then(|t| t.dims.get(1))
            .map(|d| *d / h)
            .unwrap_or(0);
        line("головы", format!("{h} (kv {kv}), head_dim {hd}"));
    }
    if let Some(d) = num("embedding_length") {
        line(
            "модель",
            format!(
                "d_model {d}, слоёв {}, контекст {}",
                num("block_count").unwrap_or(0),
                num("context_length").unwrap_or(0)
            ),
        );
    }

    // форматы весов: что CPU-путь умеет деквантовать, а что нет
    let mut dtypes: Vec<(String, usize)> = Vec::new();
    let mut unsupported: Vec<String> = Vec::new();
    let mut bytes: u128 = 0;
    for t in &g.tensors {
        bytes += t.nbytes().unwrap_or(0) as u128;
        let name = t
            .dtype_enum()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|| format!("?({})", t.dtype));
        match dtypes.iter_mut().find(|(n, _)| *n == name) {
            Some(e) => e.1 += 1,
            None => dtypes.push((name.clone(), 1)),
        }
        if let Some(dt) = t.dtype_enum() {
            if !fulcrum_runtime::backend::dequant_supported(dt) && !unsupported.contains(&name) {
                unsupported.push(name);
            }
        }
    }
    dtypes.sort_by(|a, b| b.1.cmp(&a.1));
    let list: Vec<String> = dtypes.iter().map(|(n, c)| format!("{n}×{c}")).collect();
    line("форматы", list.join(", "));
    if unsupported.is_empty() {
        line("квант", "все форматы поддержаны".to_string());
    } else {
        line(
            "квант",
            format!(
                "НЕ поддержаны: {} — пересохраните модель в Q4_K_M/Q5_K_M (эти читаются)",
                unsupported.join(", ")
            ),
        );
    }
    line("вес", format!("{:.2} ГиБ весов", bytes as f64 / (1u128 << 30) as f64));

    // Размещение: где что будет лежать. GPU-путь пока деквантует веса в f32 —
    // именно это, а не размер файла, решает «влезет в карту или нет».
    let f32_bytes: u128 = g.tensors.iter().map(|t| t.numel() as u128 * 4).sum();
    let gib = |b: u128| b as f64 / (1u128 << 30) as f64;
    line(
        "VRAM (f32)",
        format!(
            "≈ {:.1} ГиБ, если считать на GPU (веса деквантуются в f32)",
            gib(f32_bytes)
        ),
    );
    let layers = num("block_count").unwrap_or(0) as u128;
    let n_kv = num("attention.head_count_kv")
        .or_else(|| num("attention.head_count"))
        .unwrap_or(0) as u128;
    let ctx = num("context_length").unwrap_or(0) as u128;
    let hd = g
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_q.weight")
        .and_then(|t| t.dims.get(1))
        .zip(num("attention.head_count"))
        .map(|(d, h)| *d / h.max(1))
        .unwrap_or(0) as u128;
    let kv = 2 * layers * ctx * n_kv * hd * 4; // K и V, f32
    line(
        "KV (f32)",
        format!("≈ {:.0} МиБ на весь контекст {ctx}", kv as f64 / (1u128 << 20) as f64),
    );
    if gib(f32_bytes) > 28.0 {
        line(
            "размещение",
            "в 32 ГБ VRAM не влезет как f32 — считайте `--backend cpu` (вся модель в RAM)"
                .to_string(),
        );
    } else {
        line(
            "размещение",
            "влезает в 32 ГБ VRAM (f32) — можно `--backend hip`".to_string(),
        );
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
}

/// Открыть GPU-бэкенд (или вернуть текст, почему не вышло).
///
/// Сначала библиотека, потом ядра: самая частая причина — «ROCm не стоит», и
/// сообщение должно говорить именно об этом, а не про отсутствующий `.hsaco`.
fn open_hip(hsaco: Option<&str>, vram_mb: Option<usize>) -> Result<HipBackend, String> {
    let hip = fulcrum_hip::Hip::load().map_err(|e| e.to_string())?;
    let path = hsaco_path(hsaco).ok_or_else(|| {
        "не заданы ядра gfx906: укажите --hsaco FILE или FULCRUM_HIP_MODULE=... (см. docs/HIP.md)"
            .to_string()
    })?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let backend = HipBackend::open_with_hip(hip, &bytes)?;
    let backend = match vram_mb {
        Some(mb) => backend.with_vram_budget(mb),
        None => backend,
    };
    eprintln!(
        "GPU: {} — под веса до {:.0} МиБ VRAM",
        backend.describe(),
        backend.vram_budget() as f64 / (1u64 << 20) as f64
    );
    Ok(backend)
}

/// Бэкенд по флагу. `hip` без GPU — ошибка (пользователь попросил явно),
/// `auto` — откат на CPU с объяснением.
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
                        out!(
                            "  [{}] {} — {} CU, warp {}, {} МГц, VRAM {:.1} ГиБ (свободно {:.1}), ~{:.1} Тфлоп/с FP32",
                            d.index,
                            d.name,
                            d.multiprocessors,
                            d.warp_size,
                            d.clock_khz / 1000,
                            d.vram_total as f64 / (1u64 << 30) as f64,
                            d.vram_free as f64 / (1u64 << 30) as f64,
                            d.fp32_gflops() / 1000.0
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
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--device" | "--backend" => {
                device = match it.next().as_deref() {
                    Some("hip") | Some("gpu") => BackendKind::Hip,
                    Some("auto") => BackendKind::Auto,
                    _ => BackendKind::Cpu,
                }
            }
            "--hsaco" => hsaco = it.next(),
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

    let ids = match tok.encode_prefixed(&text, true) {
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
    let t0 = std::time::Instant::now();
    let mut model = match LlamaModel::load_with_backend(std::path::Path::new(path), backend) {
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
    let ctx = model.cfg.ctx;
    if ids.len() > ctx {
        eprintln!("внимание: текст обрезан до {ctx} токенов (контекст модели)");
        ids.truncate(ctx);
    }

    model.reset();
    let mut nll = 0f64;
    let mut worst: (f32, u32) = (0.0, 0);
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
    }
    let n = (ids.len() - 1) as f64;
    let per_tok = nll / n;
    let bits = per_tok / std::f64::consts::LN_2;

    out!("модель:     {} слоёв, d={}, бэкенд {}", model.cfg.n_layers, model.cfg.d_model, model.backend_name());
    out!("загрузка:   {load_s:.1} c");
    out!("токенов:    {} (в зачёт {})", ids.len(), n as usize);
    out!("NLL:        {per_tok:.4} нат/токен, {bits:.4} бит/токен");
    out!("perplexity: {:.4}", per_tok.exp());
    out!("худший токен: id {} — {:.2} нат", worst.1, worst.0);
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
    let t0 = std::time::Instant::now();
    let mut model = match LlamaModel::load_with_backend(std::path::Path::new(path), backend) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(1);
        }
    };
    let load_s = t0.elapsed().as_secs_f32();

    if o.ctx > 0 {
        model.cfg.ctx = o.ctx.min(model.cfg.ctx);
    }
    let ctx_left = model.cfg.ctx.saturating_sub(o.n + 2);
    let mut prompt = o.prompt.clone();
    if prompt.is_empty() {
        prompt = "Once upon a time".to_string();
    }

    let mut ids = match tok.encode_prefixed(&prompt, true) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ошибка токенизации: {e}");
            std::process::exit(1);
        }
    };
    if ids.len() > ctx_left {
        ids.truncate(ctx_left);
    }

    eprintln!(
        "модель: {} слоёв, d={}, heads={}/{} kv, vocab={}, ctx={}, бэкенд {} ({} потоков) — загружена за {:.1} c",
        model.cfg.n_layers,
        model.cfg.d_model,
        model.cfg.n_heads,
        model.cfg.n_kv_heads,
        model.cfg.n_vocab,
        model.cfg.ctx,
        model.backend_name(),
        model.threads().max(1),
        load_s
    );
    if model.cfg.is_moe() {
        eprintln!(
            "смешивание экспертов: {} в слое, активируется {} на токен, ширина эксперта {}",
            model.cfg.n_expert,
            model.cfg.n_expert_used,
            model.cfg.d_ff_exp
        );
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
    model: &mut LlamaModel,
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
    for &t in ids.iter() {
        logits = model.forward(t, pos);
        pos += 1;
    }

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

        if pos + 1 >= model.cfg.ctx {
            eprintln!("\n[упёрлись в ctx]");
            break;
        }
        logits = model.forward(next, pos);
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
    let mut model = match LlamaModel::load_with_backend(std::path::Path::new(path), backend) {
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

    out!("vocab:    {} (type spm)", tok.vocab_size());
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
