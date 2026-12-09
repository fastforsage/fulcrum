//! Fulcrum CLI — E0/E1: `fulcrum inspect|tokenize`.
//!
//! inspect — шапка, метаданье и таблица тензоров (без чтения данных);
//! tokenize — SPM-токенизация текста словарём из GGUF.

use fulcrum_gguf::GgufFile;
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
        (Some("serve"), None, None) => serve("0.0.0.0:8090"),
        (Some("serve"), Some(bind), None) => serve(&bind),
        (Some("-h") | Some("--help"), None, None) | (None, None, None) => {
            println!("fulcrum — E0..E3");
            println!("usage: fulcrum inspect <file.gguf>");
            println!("       fulcrum tokenize <file.gguf> <text>");
            println!("       fulcrum serve [bind]        (default 0.0.0.0:8090)");
        }
        _ => {
            eprintln!("usage: fulcrum inspect <file.gguf>");
            eprintln!("       fulcrum tokenize <file.gguf> <text>");
            eprintln!("       fulcrum serve [bind]");
            std::process::exit(2);
        }
    }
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
