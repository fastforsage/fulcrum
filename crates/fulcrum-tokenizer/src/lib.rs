//! Fulcrum E1 — токенизатор из GGUF-словаря.
//!
//! E1 покрывает SentencePiece (llama/mistral-словари): замена пробелов на `▁`,
//! жадный longest-match, byte-fallback `<0xXX>`, декод с обратной заменой.
//! BPE (gpt2/roberta) — следующий кирпич (E1.1): constructor отдаёт ошибку.

use std::collections::HashMap;
use std::fmt;

use fulcrum_gguf::{GgufFile, Value};

/// U+2581 — знак «␣» SentencePiece.
pub const SP: char = '\u{2581}';

#[derive(Debug)]
pub enum Error {
    Missing(&'static str),
    Unsupported(String),
    Type(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Missing(k) => write!(f, "в GGUF нет {k}"),
            Error::Unsupported(s) => write!(f, "не поддерживается: {s}"),
            Error::Type(want) => write!(f, "метаданные не того типа (нужен {want})"),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Spm,
}

#[derive(Debug)]
pub struct Tokenizer {
    pub kind: Kind,
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    pub unk_id: Option<u32>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub pad_id: Option<u32>,
    byte_ids: [Option<u32>; 256],
    pub chat_template: Option<String>,
}

fn meta_array<'a>(g: &'a GgufFile, key: &'static str) -> Result<&'a Vec<Value>, Error> {
    match g.metadata.get(key) {
        Some(Value::Array(a)) => Ok(a),
        Some(_) => Err(Error::Type("array")),
        None => Err(Error::Missing(key)),
    }
}

impl Tokenizer {
    /// Словарь из метаданных открытого GGUF.
    pub fn from_gguf(g: &GgufFile) -> Result<Tokenizer, Error> {
        // llama.cpp пишет `tokenizer.ggml.model`, старые конвертеры — `...type`
        let ttype = g
            .str_meta("tokenizer.ggml.type")
            .or_else(|| g.str_meta("tokenizer.ggml.model"))
            .ok_or(Error::Missing("tokenizer.ggml.type"))?;
        match ttype {
            "llama" | "spm" | "sentencepiece" => {}
            other => {
                return Err(Error::Unsupported(format!(
                    "тип «{other}» (BPE) — следующий кирпич E1.1"
                )))
            }
        }

        let arr = meta_array(g, "tokenizer.ggml.tokens")?;
        let mut tokens = Vec::with_capacity(arr.len());
        for v in arr {
            match v {
                Value::Str(s) => tokens.push(s.clone()),
                _ => return Err(Error::Type("str[]")),
            }
        }

        let mut ids = HashMap::with_capacity(tokens.len());
        let mut byte_ids = [None; 256];
        for (i, t) in tokens.iter().enumerate() {
            let id = i as u32;
            ids.entry(t.clone()).or_insert(id);
            if let Some(b) = parse_byte_token(t) {
                byte_ids[b as usize] = Some(id);
            }
        }

        Ok(Tokenizer {
            kind: Kind::Spm,
            tokens,
            ids,
            unk_id: g.metadata.get("tokenizer.ggml.unknown_token_id").and_then(as_u32),
            bos_id: g.metadata.get("tokenizer.ggml.bos_token_id").and_then(as_u32),
            eos_id: g.metadata.get("tokenizer.ggml.eos_token_id").and_then(as_u32),
            pad_id: g.metadata.get("tokenizer.ggml.pad_token_id").and_then(as_u32),
            byte_ids,
            chat_template: g.str_meta("tokenizer.chat_template").map(|s| s.to_string()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    fn is_special(&self, id: u32) -> bool {
        Some(id) == self.unk_id
            || Some(id) == self.bos_id
            || Some(id) == self.eos_id
            || Some(id) == self.pad_id
    }

    /// SPM: пробел → `▁`, жадный longest-match, byte-fallback.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, Error> {
        self.encode_full(text, add_bos, false)
    }

    /// То же, но с «dummy prefix»: первое слово получает `▁`, как в llama.cpp
    /// (`add_space_prefix`). Нужно для совпадения с эталонным токенайзером.
    pub fn encode_prefixed(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, Error> {
        self.encode_full(text, add_bos, true)
    }

    fn encode_full(&self, text: &str, add_bos: bool, add_space_prefix: bool) -> Result<Vec<u32>, Error> {
        match self.kind {
            Kind::Spm => Ok(self.encode_spm(text, add_bos, add_space_prefix)),
        }
    }

    fn encode_spm(&self, text: &str, add_bos: bool, add_space_prefix: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() + 1);
        if add_bos {
            if let Some(b) = self.bos_id {
                out.push(b);
            }
        }
        let mut norm: String = text.replace(' ', "\u{2581}");
        if add_space_prefix && !norm.starts_with(SP) {
            norm.insert(0, SP);
        }
        let chars: Vec<char> = norm.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let mut hit: Option<(usize, u32)> = None;
            for j in (i + 1..=chars.len()).rev() {
                let s: String = chars[i..j].iter().collect();
                if let Some(&id) = self.ids.get(&s) {
                    if !self.is_special(id) {
                        hit = Some((j, id));
                        break;
                    }
                }
            }
            if let Some((j, id)) = hit {
                out.push(id);
                i = j;
            } else {
                // byte-fallback: байты одного символа
                let mut buf = [0u8; 4];
                let s = chars[i].encode_utf8(&mut buf);
                for &b in s.as_bytes() {
                    match self.byte_ids[b as usize] {
                        Some(id) => out.push(id),
                        None => {
                            if let Some(u) = self.unk_id {
                                out.push(u);
                            }
                        }
                    }
                }
                i += 1;
            }
        }
        out
    }

    /// Обратный текст: `▁`→пробел, `<0xXX>`→байт, спец-токены — молча.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if self.is_special(id) {
                continue;
            }
            let Some(t) = self.token_str(id) else { continue };
            if let Some(b) = parse_byte_token(t) {
                bytes.push(b);
                continue;
            }
            for ch in t.chars() {
                if ch == SP {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn as_u32(v: &Value) -> Option<u32> {
    match v {
        Value::U32(x) => Some(*x),
        Value::U64(x) => Some(*x as u32),
        _ => None,
    }
}

/// `<0xXX>` → байт.
fn parse_byte_token(s: &str) -> Option<u8> {
    let inner = s.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() == 2 {
        u8::from_str_radix(inner, 16).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn put_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_str(b: &mut Vec<u8>, s: &str) {
        put_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    struct Meta {
        bytes: Vec<u8>,
        n: u64,
    }
    impl Meta {
        fn new() -> Self {
            Meta { bytes: Vec::new(), n: 0 }
        }
        fn s(&mut self, key: &str, val: &str) {
            put_str(&mut self.bytes, key);
            put_u32(&mut self.bytes, 8);
            put_str(&mut self.bytes, val);
            self.n += 1;
        }
        fn u32(&mut self, key: &str, val: u32) {
            put_str(&mut self.bytes, key);
            put_u32(&mut self.bytes, 4);
            put_u32(&mut self.bytes, val);
            self.n += 1;
        }
        fn arr_str(&mut self, key: &str, items: &[&str]) {
            put_str(&mut self.bytes, key);
            put_u32(&mut self.bytes, 9);
            put_u32(&mut self.bytes, 8); // elem: str
            put_u64(&mut self.bytes, items.len() as u64);
            for s in items {
                put_str(&mut self.bytes, s);
            }
            self.n += 1;
        }
    }

    /// Синтетический GGUF: SPM-словарь (llama) с byte-fallback.
    fn build_tok_gguf() -> Vec<u8> {
        let mut m = Meta::new();
        m.s("tokenizer.ggml.type", "llama");
        m.s("general.architecture", "llama");
        m.u32("tokenizer.ggml.unknown_token_id", 0);
        m.u32("tokenizer.ggml.bos_token_id", 1);
        m.u32("tokenizer.ggml.eos_token_id", 2);
        m.arr_str(
            "tokenizer.ggml.tokens",
            &[
                "<unk>", "<s>", "</s>", "Привет", "▁Привет", "мир", "▁мир", "▁", "П", "é",
                "<0xC3>", "<0xA9>", "<0x3C>", "<0x73>", "<0x3E>", "<0xD0>", "<0x96>",
            ],
        );
        m.s("tokenizer.chat_template", "{{ messages }}");

        let mut b = Vec::new();
        put_u32(&mut b, fulcrum_gguf::GGUF_MAGIC);
        put_u32(&mut b, fulcrum_gguf::GGUF_VERSION);
        put_u64(&mut b, 0); // n_tensors
        put_u64(&mut b, m.n);
        b.extend_from_slice(&m.bytes);
        b
    }

    fn write_tmp(bytes: &[u8]) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "fulcrum-tok-{}-{n}.gguf",
            std::process::id()
        ));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        path
    }

    fn tok() -> Tokenizer {
        let path = write_tmp(&build_tok_gguf());
        let g = GgufFile::open(&path).unwrap();
        let t = Tokenizer::from_gguf(&g).unwrap();
        std::fs::remove_file(path).unwrap();
        t
    }

    #[test]
    fn encode_spm_roundtrip() {
        let t = tok();
        let ids = t.encode("Привет мир", false).unwrap();
        assert_eq!(t.token_str(ids[0]), Some("Привет"));
        assert_eq!(t.token_str(ids[1]), Some("▁мир"));
        assert_eq!(t.decode(&ids), "Привет мир");
    }

    #[test]
    fn space_prefix_matches_llama() {
        let t = tok();
        let ids = t.encode_prefixed("Привет мир", false).unwrap();
        assert_eq!(t.token_str(ids[0]), Some("▁Привет"));
        assert_eq!(t.token_str(ids[1]), Some("▁мир"));
        // «▁» декодируется в пробел, поэтому префикс виден и в декоде
        assert_eq!(t.decode(&ids), " Привет мир");
        // без флага поведение прежнее
        assert_eq!(t.token_str(t.encode("Привет мир", false).unwrap()[0]), Some("Привет"));
    }

    #[test]
    fn bos_prepend() {
        let t = tok();
        let ids = t.encode("Привет", true).unwrap();
        assert_eq!(ids[0], t.bos_id.unwrap());
        assert_eq!(t.decode(&ids), "Привет"); // <s> не печатается
    }

    #[test]
    fn byte_fallback_and_decode() {
        let t = tok();
        // é отсутствует как цельный токен? — в словаре есть «é», возьмём символ без словаря:
        // используем кириллицу «Ж» — её нет в словаре → байты D0 B2? Ж = D0 96
        let ids = t.encode("Ж", false).unwrap();
        assert_eq!(t.token_str(ids[0]), Some("<0xD0>"));
        assert_eq!(t.token_str(ids[1]), Some("<0x96>"));
        assert_eq!(t.decode(&ids), "Ж");
    }

    #[test]
    fn special_not_matched_in_text() {
        let t = tok();
        // текст «<s>» не должен превратиться в bos-токен
        let ids = t.encode("<s>", false).unwrap();
        assert!(!ids.contains(&t.bos_id.unwrap()));
        assert_eq!(t.decode(&ids), "<s>");
    }

    #[test]
    fn rejects_bpe() {
        let mut m = Meta::new();
        m.s("tokenizer.ggml.type", "gpt2");
        m.arr_str("tokenizer.ggml.tokens", &["hello"]);
        let mut b = Vec::new();
        put_u32(&mut b, fulcrum_gguf::GGUF_MAGIC);
        put_u32(&mut b, fulcrum_gguf::GGUF_VERSION);
        put_u64(&mut b, 0);
        put_u64(&mut b, m.n);
        b.extend_from_slice(&m.bytes);
        let path = write_tmp(&b);
        let g = GgufFile::open(&path).unwrap();
        let e = Tokenizer::from_gguf(&g).unwrap_err();
        assert!(e.to_string().contains("BPE"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn missing_tokens_is_error() {
        let mut m = Meta::new();
        m.s("tokenizer.ggml.type", "llama");
        let mut b = Vec::new();
        put_u32(&mut b, fulcrum_gguf::GGUF_MAGIC);
        put_u32(&mut b, fulcrum_gguf::GGUF_VERSION);
        put_u64(&mut b, 0);
        put_u64(&mut b, m.n);
        b.extend_from_slice(&m.bytes);
        let path = write_tmp(&b);
        let g = GgufFile::open(&path).unwrap();
        let e = Tokenizer::from_gguf(&g).unwrap_err();
        assert!(e.to_string().contains("tokenizer.ggml.tokens"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn chat_template_preserved() {
        let t = tok();
        assert_eq!(t.chat_template.as_deref(), Some("{{ messages }}"));
        assert_eq!(t.vocab_size(), 17);
    }
}
