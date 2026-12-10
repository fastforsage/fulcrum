//! Сверка BPE с эталоном llama.cpp.
//!
//! Фикстуры `tests/data/bpe-*.gguf` + `*.ids` сделаны скриптом
//! `docs/tools/make_bpe_fixture.py`: он пишет крошечный словарь и просит
//! `llama_tokenize` из llama.cpp закодировать корпус. Мы обязаны получить
//! те же id — иначе наш словарь разойдётся с настоящими моделями.

use fulcrum_gguf::GgufFile;
use fulcrum_tokenizer::{Kind, Tokenizer};

const CORPUS_FILES: [(&str, &str); 4] = [
    ("bpe-qwen2", "qwen2"),
    ("bpe-qwen35", "qwen35"),
    ("bpe-llama3", "llama3"),
    ("bpe-gpt2", "gpt2-по-умолчанию"),
];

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

fn load(name: &str) -> Tokenizer {
    let gguf = format!("{}/tests/data/{name}.gguf", env!("CARGO_MANIFEST_DIR"));
    let g = GgufFile::open(&gguf).unwrap_or_else(|e| panic!("{gguf}: {e}"));
    Tokenizer::from_gguf(&g).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn expectations(name: &str) -> Vec<(String, Vec<u32>)> {
    let path = format!("{}/tests/data/{name}.ids", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let (raw, ids) = line.rsplit_once('\t').expect("в строке эталона нет \\t");
        let ids: Vec<u32> = ids
            .split(' ')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().expect("id не число"))
            .collect();
        out.push((unescape(raw), ids));
    }
    assert!(!out.is_empty(), "{path}: пустой эталон");
    out
}

#[test]
fn bpe_matches_llama_cpp_byte_for_byte() {
    for (file, label) in CORPUS_FILES {
        let tok = load(file);
        assert_eq!(tok.kind(), Kind::Bpe, "{label}: тип словаря");
        let mut bad = Vec::new();
        for (text, want) in expectations(file) {
            let got = tok.encode(&text, false).expect("encode");
            if got != want {
                bad.push(format!("{text:?}: ждали {want:?}, получили {got:?}"));
            }
        }
        assert!(bad.is_empty(), "{label}:\n{}", bad.join("\n"));
    }
}

#[test]
fn bpe_decodes_back_to_text() {
    for (file, _) in CORPUS_FILES {
        let tok = load(file);
        for (text, want) in expectations(file) {
            // спец-токенов в корпусе нет, поэтому декод обязан совпасть символ в символ
            assert_eq!(tok.decode(&want), text, "{file}: {text:?}");
        }
    }
}

#[test]
fn bpe_recognises_special_tokens_in_text() {
    let tok = load("bpe-qwen2");
    let id = tok
        .encode("<|im_start|>", false)
        .expect("encode спец-токена");
    assert_eq!(id.len(), 1, "спец-токен развалился: {id:?}");
    // и обратно: спец-токены в декоде не печатаются
    assert_eq!(tok.decode(&id), "");
    // обычный текст рядом со спец-токеном
    let ids = tok.encode("Hello<|im_end|>", false).expect("encode");
    assert_eq!(ids.len(), 2);
}

#[test]
fn bpe_decode_bytes_keeps_utf8_intact() {
    // Кириллица в BPE — это два байта на букву; движок декодирует по байтам,
    // поэтому важно, чтобы они не терялись и не заменялись на «?».
    let tok = load("bpe-qwen2");
    let ids = tok.encode("код тест", false).expect("encode");
    let bytes = tok.decode_bytes(&ids);
    assert_eq!(bytes, "код тест".as_bytes(), "байты туда-обратно");
    assert_eq!(tok.decode(&ids), "код тест");
}

#[test]
fn bpe_does_not_add_bos_by_default() {
    // У Qwen BOS не нужен: роль «начала» играет <|im_start|> из шаблона чата
    let tok = load("bpe-qwen2");
    assert!(!tok.add_bos_token, "add_bos_token из GGUF = false");
    let with = tok.encode("Hello", true).expect("encode");
    let without = tok.encode("Hello", false).expect("encode");
    assert_eq!(with.len(), without.len() + 1, "BOS добавляется только по просьбе");
}
