//! Fulcrum CLI: `inspect|tokenize|generate|serve`.
//!
//! inspect — шапка, метаданье и таблица тензоров (без чтения данных);
//! tokenize — SPM-токенизация текста словарём из GGUF;
//! generate — генерация текста реальной llama-моделью (E3-г);
//! serve — веб-монитор.

use std::io::Write;

use fulcrum_gguf::GgufFile;
use fulcrum_runtime::llama::LlamaModel;
use fulcrum_tokenizer::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.into_iter();
    let cmd = it.next();
    let arg = it.next();
    let extra = it.next();

    match (cmd.as_deref(), arg, extra) {
        (Some("inspect"), Some(path), None) => inspect(&path),
        (Some("tokenize"), Some(path), Some(text)) => tokenize(&path, &text),
        (Some("generate"), Some(path), rest) => generate(&path, rest, std::env::args().skip(4).collect()),
        (Some("serve"), None, None) => serve("0.0.0.0:8090"),
        (Some("serve"), Some(bind), None) => serve(&bind),
        (Some("-h") | Some("--help"), None, None) | (None, None, None) => usage(),
        _ => {
            usage_short();
            std::process::exit(2);
        }
    }
}

fn usage() {
    println!("fulcrum — GGUF/токенизатор/llama-рантайм/монитор");
    println!("usage: fulcrum inspect <file.gguf>");
    println!("       fulcrum tokenize <file.gguf> <text>");
    println!("       fulcrum generate <file.gguf> [prompt] [--n 32] [--temp 0.8] [--seed 42] [--greedy]");
    println!("       fulcrum serve [bind]        (default 0.0.0.0:8090)");
}

fn usage_short() {
    eprintln!("usage: fulcrum inspect <file.gguf>");
    eprintln!("       fulcrum tokenize <file.gguf> <text>");
    eprintln!("       fulcrum generate <file.gguf> [prompt] [--n N] [--temp T] [--seed S] [--greedy]");
    eprintln!("       fulcrum serve [bind]");
}

fn serve(bind: &str) {
    if let Err(e) = fulcrum_server::serve(bind) {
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

    println!("file:         {path}");
    println!("gguf version: {}", g.version);
    println!("alignment:    {}", g.alignment);
    println!("data offset:  {}", g.data_offset);
    println!("tensors:      {}", g.tensors.len());
    println!("metadata:     {}", g.metadata.len());

    println!("\n== metadata ==");
    let mut keys: Vec<&String> = g.metadata.keys().collect();
    keys.sort();
    for k in keys {
        let v = &g.metadata[k];
        println!("  {k} = {}", v.display());
    }

    println!("\n== tensors ==");
    println!("  {:<40} {:<18} {:<6} {}", "name", "shape", "dtype", "bytes");
    for t in &g.tensors {
        let shape: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
        let shape = format!("[{}]", shape.join(", "));
        let dt = t.dtype_enum().map(|d| d.name().to_string()).unwrap_or_else(|| format!("?({})", t.dtype));
        let nbytes = t.nbytes().map(|n| n.to_string()).unwrap_or_else(|| "quant".to_string());
        println!("  {:<40} {:<18} {:<6} {}", trunc(&t.name, 40), trunc(&shape, 18), dt, nbytes);
    }
}

struct GenOpts {
    prompt: String,
    n: usize,
    temp: f32,
    seed: u64,
    ctx: usize,
    show_ids: bool,
}

fn parse_gen_opts(tail: Vec<String>) -> GenOpts {
    let mut o = GenOpts { prompt: String::new(), n: 32, temp: 0.8, seed: 42, ctx: 0, show_ids: false };
    let mut words: Vec<String> = Vec::new();
    let mut it = tail.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--n" | "-n" => o.n = it.next().and_then(|v| v.parse().ok()).unwrap_or(32),
            "--temp" | "-t" => o.temp = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.8),
            "--seed" | "-s" => o.seed = it.next().and_then(|v| v.parse().ok()).unwrap_or(42),
            "--ctx" => o.ctx = it.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--greedy" => o.temp = 0.0,
            "--show-ids" => o.show_ids = true,
            other => words.push(other.to_string()),
        }
    }
    o.prompt = words.join(" ");
    o
}

fn generate(path: &str, first: Option<String>, tail: Vec<String>) {
    let mut args = Vec::new();
    if let Some(f) = first {
        args.push(f);
    }
    args.extend(tail);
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

    let t0 = std::time::Instant::now();
    let mut model = match LlamaModel::load(std::path::Path::new(path)) {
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
        "модель: {} слоёв, d={}, heads={}/{} kv, vocab={}, ctx={} — загружена за {:.1} c",
        model.cfg.n_layers,
        model.cfg.d_model,
        model.cfg.n_heads,
        model.cfg.n_kv_heads,
        model.cfg.n_vocab,
        model.cfg.ctx,
        load_s
    );
    eprintln!("промпт: {:?} → {} токенов", prompt, ids.len());

    print!("{prompt}");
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
    println!();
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
        print!("{}", tok.decode(&[next]));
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

    let dt = start.elapsed().as_secs_f32();
    if dt > 0.0 && produced > 0 {
        eprintln!("скорость: {:.2} ток/с ({:.2} c на токен)", produced as f32 / dt, dt / produced as f32);
    }
    produced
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

    println!("vocab:    {} (type spm)", tok.vocab_size());
    println!("bos/eos:  {:?} / {:?}", tok.bos_id, tok.eos_id);
    println!("ids:      {}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
    println!(
        "tokens:   [{}]",
        ids.iter()
            .map(|&i| format!("{:?}", tok.token_str(i).unwrap_or("?")))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("decode:   {:?}", tok.decode(&ids));
}
