//! Ручная проверка словаря: `tokenize <model.gguf>` — строки со stdin → id.
//!
//! Удобно сверить свой словарь с llama.cpp на настоящей модели:
//!
//! ```text
//! printf 'Hello world\nпривет\n' | cargo run -q -p fulcrum-tokenizer --example tokenize -- model.gguf
//! ```
//!
//! Во входе понимаются экранирования `\n`, `\t`, `\\` — так же, как в
//! эталонном `tokref` из `docs/tools/tokref.c`.

use fulcrum_gguf::GgufFile;
use fulcrum_tokenizer::Tokenizer;
use std::io::{BufRead, Write};

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: tokenize <model.gguf>");
            std::process::exit(2);
        }
    };
    let g = GgufFile::open(&path)?;
    let t = Tokenizer::from_gguf(&g)?;
    eprintln!("{:?}, {} токенов", t.kind(), t.vocab_size());

    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let text = unescape(&line);
        let ids = t.encode(&text, false)?;
        let s: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        writeln!(out, "{}", s.join(" "))?;
    }
    Ok(())
}
