//! BPE-токенизатор (GPT-2-стиль): байтовый алфавит, мержи, пре-токенизация.
//!
//! Устроено ровно как в llama.cpp (`llama-vocab.cpp` + `unicode.cpp`):
//!
//! 1. текст режется на «слова» пре-токенизатором, который зависит от
//!    `tokenizer.ggml.pre` (у Qwen — свой, у Llama-3 — свой, у GPT-2 — базовый);
//! 2. каждый байт слова превращается в символ по таблице GPT-2
//!    (`bytes_to_unicode`), поэтому в словаре лежат строки вида `Ġthe`;
//! 3. внутри слова пары символов сливаются по рангу мержей — самый дешёвый
//!    ранг первым, при равенстве — левая пара;
//! 4. готовые куски ищутся в словаре; чего нет — разбивается по байтам.
//!
//! Точность проверяется не «на глаз», а эталоном: `tests/bpe.rs` сверяет id
//! нашего кодировщика с `llama_tokenize` из llama.cpp на фикстурах
//! `tests/data/bpe-*.ids` (генератор — `docs/tools/make_bpe_fixture.py`).

use std::collections::HashMap;

/// Таблица GPT-2 «байт → символ».
pub fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(0x21..=0x7e); // '!'..'~'
    bs.extend(0xa1..=0xac); // '¡'..'¬'
    bs.extend(0xae..=0xff); // '®'..'ÿ'
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        table[*b as usize] = char::from_u32(*c).unwrap_or('\0');
    }
    table
}

/// Пре-токенизатор: какое «слово» уходит в BPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pretok {
    /// GPT-2 / MPT / OLMo: `'s|'t|…| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`
    Gpt2,
    /// Llama-3: как GPT-2, но числа режутся по три цифры.
    Llama3,
    /// StarCoder / Refact / Command-R: каждая цифра — отдельное слово, а
    /// финального правила `\s+` нет.
    StarCoder,
    /// Qwen2 и родственники: одна цифра = одно слово, пунктуация «прилипает»
    /// к переводу строки.
    Qwen2,
    /// Qwen3.5+: как Qwen2, но буквенные серии захватывают комбинирующие знаки.
    Qwen35,
}

impl Pretok {
    /// Тип по строке `tokenizer.ggml.pre`.
    pub fn from_pre(pre: Option<&str>) -> Pretok {
        let p = pre.unwrap_or("").trim().to_ascii_lowercase();
        match p.as_str() {
            // `gpt-2` — именно так пишет конвертер llama.cpp для GPT-2/MPT/OLMo
            "" | "default" | "gpt2" | "gpt-2" | "mpt" | "olmo" | "phi-2" | "gigachat" | "jina-es"
            | "jina-de" => Pretok::Gpt2,
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0" | "lfm2"
            | "jina-v5-nano" | "minicpm5" => Pretok::Llama3,
            "starcoder" | "refact" | "command-r" | "smollm" | "codeshell" | "exaone" | "minerva"
            | "mellum2" => Pretok::StarCoder,
            "qwen35" | "qwen4" => Pretok::Qwen35,
            // Семейство Qwen2/DeepSeek-R1 и «стабильные» словари
            "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge" | "stablelm2"
            | "solar-open" | "hunyuan" => Pretok::Qwen2,
            // Незнакомый тип: берём GPT-2-раскладку — она ближе всех к остальным
            // (расходится только на цифрах/пробелах), чем «отказ грузить модель».
            _ => Pretok::Gpt2,
        }
    }

    /// Разбить текст на куски; возвращает границы в **символах** (char).
    pub fn split(self, text: &str) -> Vec<(usize, usize)> {
        let c: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let n = c.len();
        let at = |i: usize| -> Option<char> { if i < n { Some(c[i]) } else { None } };
        let letter = |ch: Option<char>| matches!(ch, Some(x) if is_letter(x) || (self == Pretok::Qwen35 && is_mark(x)));
        let number = |ch: Option<char>| matches!(ch, Some(x) if x.is_numeric());
        let space = |ch: Option<char>| matches!(ch, Some(x) if x.is_whitespace());
        // «прочее»: не пробел, не буква, не цифра — и точно есть
        let other = |ch: Option<char>| match ch {
            Some(x) => !x.is_whitespace() && !is_letter(x) && !x.is_numeric() && !(self == Pretok::Qwen35 && is_mark(x)),
            None => false,
        };

        let mut pos = 0usize;
        while pos < n {
            let cpt = c[pos];
            // (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if cpt == '\'' && pos + 1 < n {
                let a = c[pos + 1].to_ascii_lowercase();
                if matches!(a, 's' | 't' | 'm' | 'd') {
                    out.push((pos, pos + 2));
                    pos += 2;
                    continue;
                }
                if pos + 2 < n {
                    let b = c[pos + 2].to_ascii_lowercase();
                    if (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') {
                        out.push((pos, pos + 3));
                        pos += 3;
                        continue;
                    }
                }
            }

            match self {
                Pretok::Gpt2 => {
                    if let Some((s, e)) = gpt2_piece(&c, pos, &letter, &number, &other, true) {
                        out.push((s, e));
                        pos = e;
                        continue;
                    }
                }
                Pretok::StarCoder => {
                    // \p{N} — каждая цифра отдельно
                    if cpt.is_numeric() {
                        out.push((pos, pos + 1));
                        pos += 1;
                        continue;
                    }
                    if let Some((s, e)) = gpt2_piece(&c, pos, &letter, &number, &other, false) {
                        out.push((s, e));
                        pos = e;
                        continue;
                    }
                }
                Pretok::Llama3 | Pretok::Qwen2 | Pretok::Qwen35 => {
                    // [^\r\n\p{L}\p{N}]?\p{L}+ (у Qwen35 ещё и \p{M})
                    if cpt != '\r' && cpt != '\n' && !cpt.is_numeric() {
                        if letter(Some(cpt)) || letter(at(pos + 1)) {
                            let start = pos;
                            pos += 1;
                            while letter(at(pos)) {
                                pos += 1;
                            }
                            out.push((start, pos));
                            continue;
                        }
                    }
                    // \p{N} (Qwen2/3.5) или \p{N}{1,3} (Llama-3)
                    if cpt.is_numeric() {
                        let start = pos;
                        if self == Pretok::Llama3 {
                            loop {
                                pos += 1;
                                if pos - start >= 3 || !number(at(pos)) {
                                    break;
                                }
                            }
                        } else {
                            pos += 1;
                        }
                        out.push((start, pos));
                        continue;
                    }
                    // <space>?[^\s\p{L}\p{N}]+[\r\n]*
                    let probe = if cpt == ' ' { at(pos + 1) } else { Some(cpt) };
                    if other(probe) {
                        let start = pos;
                        pos += usize::from(cpt == ' ');
                        while other(at(pos)) {
                            pos += 1;
                        }
                        while matches!(at(pos), Some('\r') | Some('\n')) {
                            pos += 1;
                        }
                        out.push((start, pos));
                        continue;
                    }
                }
            }

            // пробельные серии
            let mut ws = 0usize;
            let mut last_nl = 0usize;
            while space(at(pos + ws)) {
                if matches!(at(pos + ws), Some('\r') | Some('\n')) {
                    last_nl = pos + ws + 1;
                }
                ws += 1;
            }
            // `\s*[\r\n]+` есть только у Qwen/Llama-3: перевод строки «съедает»
            // предшествующие пробелы
            let nl_rule = matches!(self, Pretok::Llama3 | Pretok::Qwen2 | Pretok::Qwen35);
            if nl_rule && last_nl > 0 {
                out.push((pos, last_nl));
                pos = last_nl;
                continue;
            }
            if ws > 1 && pos + ws < n {
                // \s+(?!\S) — последний пробел уходит в следующее слово
                out.push((pos, pos + ws - 1));
                pos += ws - 1;
                continue;
            }
            // у StarCoder финального `\s+` нет: пробел, за которым идёт
            // не-пробел, остаётся отдельным символом (а серия в конце текста
            // целиком попадает под `\s+(?!\S)`)
            if ws > 0 && (self != Pretok::StarCoder || pos + ws >= n) {
                out.push((pos, pos + ws));
                pos += ws;
                continue;
            }
            // ничего не совпало — один символ как есть
            out.push((pos, pos + 1));
            pos += 1;
        }
        out
    }
}

/// Правила GPT-2: ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`.
/// `digits_as_run = false` (StarCoder) — цифры сюда не попадают.
fn gpt2_piece(
    c: &[char],
    pos: usize,
    letter: &dyn Fn(Option<char>) -> bool,
    number: &dyn Fn(Option<char>) -> bool,
    other: &dyn Fn(Option<char>) -> bool,
    digits_as_run: bool,
) -> Option<(usize, usize)> {
    let at = |i: usize| -> Option<char> { c.get(i).copied() };
    let cpt = c[pos];
    let probe = if cpt == ' ' { at(pos + 1) } else { Some(cpt) };
    let mut p = pos + usize::from(cpt == ' ');
    if letter(probe) {
        while letter(at(p)) {
            p += 1;
        }
        return Some((pos, p));
    }
    if digits_as_run && number(probe) {
        while number(at(p)) {
            p += 1;
        }
        return Some((pos, p));
    }
    if other(probe) {
        while other(at(p)) {
            p += 1;
        }
        return Some((pos, p));
    }
    None
}

/// Комбинирующий знак (`\p{M}`): берём основные блоки — на них и живут
/// реальные тексты. Полную таблицу Unicode в движок не тянем.
fn is_mark(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x0610..=0x061A
        | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x0900..=0x0903
        | 0x093A..=0x094F | 0x0E31 | 0x0E34..=0x0E3A | 0x1AB0..=0x1AFF
        | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

/// BPE-словарь: тексты токенов, ранги мержей, спец-токены.
#[derive(Debug)]
pub struct Bpe {
    pub pretok: Pretok,
    /// `true` — если слово целиком есть в словаре, мержи не применяются
    /// (Llama-3 и родственники).
    pub ignore_merges: bool,
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    bytes: [char; 256],
    /// Спец-токены (control/user-defined): в тексте распознаются как есть.
    pub specials: Vec<(String, u32)>,
}

impl Bpe {
    pub fn new(
        pretok: Pretok,
        ignore_merges: bool,
        tokens: &[String],
        merges: &[String],
        token_type: Option<&[i32]>,
    ) -> Bpe {
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(i as u32);
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                ranks.entry((a.to_string(), b.to_string())).or_insert(i as u32);
            }
        }
        // спец-токены: типы 3 (control) и 4 (user-defined) в GGUF
        let mut specials = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let ty = token_type.and_then(|tt| tt.get(i)).copied().unwrap_or(1);
            if ty == 3 || ty == 4 {
                specials.push((t.clone(), i as u32));
            }
        }
        // длинные первыми: `<|im_start|>` не должен распознаться как `<|im`
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        Bpe {
            pretok,
            ignore_merges,
            vocab,
            ranks,
            bytes: bytes_to_unicode(),
            specials,
        }
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// Закодировать текст (без BOS — его добавляет вызывающий).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 1);
        // сначала режем по спец-токенам: они не участвуют в мержах
        let mut rest = text;
        while !rest.is_empty() {
            match self.find_special(rest) {
                Some((at, len, id)) => {
                    if at > 0 {
                        self.encode_plain(&rest[..at], &mut out);
                    }
                    out.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn find_special(&self, text: &str) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (s, id) in &self.specials {
            if let Some(at) = text.find(s.as_str()) {
                match best {
                    Some((b, _, _)) if b <= at => {}
                    _ => best = Some((at, s.len(), *id)),
                }
            }
        }
        best
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let chars: Vec<char> = text.chars().collect();
        for (a, b) in self.pretok.split(text) {
            // символы → байты → «красивые» символы GPT-2
            let mut piece = String::new();
            for ch in &chars[a..b] {
                let mut buf = [0u8; 4];
                for byte in ch.encode_utf8(&mut buf).as_bytes() {
                    piece.push(self.bytes[*byte as usize]);
                }
            }
            self.bpe_word(&piece, out);
        }
    }

    /// Слить пары по рангам и выдать id.
    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.vocab.get(word) {
            if self.ignore_merges {
                out.push(id);
                return;
            }
        }
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&rank) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    let better = match best {
                        None => true,
                        Some((r, _)) => rank < r,
                    };
                    if better {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let right = syms.remove(i + 1);
            syms[i].push_str(&right);
        }
        for s in syms {
            match self.vocab.get(&s) {
                Some(&id) => out.push(id),
                None => {
                    // байтовый fallback: символ строки = один байт исходного текста
                    for ch in s.chars() {
                        match self.vocab.get(&ch.to_string()) {
                            Some(&id) => out.push(id),
                            None => {} // байта нет в словаре — пропускаем, как llama.cpp
                        }
                    }
                }
            }
        }
    }

    /// Текст токена → исходные байты (обратная таблица).
    pub fn token_bytes(&self, token: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(token.len());
        for ch in token.chars() {
            match self.bytes.iter().position(|&c| c == ch) {
                Some(b) => out.push(b as u8),
                None => {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_table_matches_gpt2() {
        let t = bytes_to_unicode();
        // первая сотня печатных ASCII — как есть
        assert_eq!(t[b'A' as usize], 'A');
        assert_eq!(t[b'!' as usize], '!');
        // пробел и прочие непечатаемые — в диапазон 256+
        assert_eq!(t[0x20], '\u{0120}'); // Ġ
        assert_eq!(t[0x00], '\u{0100}');
        assert_eq!(t[0xFF], '\u{00FF}');
        // все 256 различны
        let mut seen: Vec<char> = t.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn pretokenizer_splits_like_qwen() {
        let p = Pretok::Qwen2;
        let text = "Hello world";
        let pieces: Vec<String> = p
            .split(text)
            .iter()
            .map(|&(a, b)| text.chars().skip(a).take(b - a).collect())
            .collect();
        assert_eq!(pieces, vec!["Hello", " world"]);
    }

    #[test]
    fn pretokenizer_keeps_contractions_and_digits_apart() {
        let p = Pretok::Qwen2;
        let split = |t: &str| -> Vec<String> {
            p.split(t)
                .iter()
                .map(|&(a, b)| t.chars().skip(a).take(b - a).collect())
                .collect()
        };
        assert_eq!(split("it's"), vec!["it", "'s"]);
        assert_eq!(split("12"), vec!["1", "2"]);
        // у Llama-3 числа режутся по три
        assert_eq!(
            Pretok::Llama3
                .split("1234567")
                .iter()
                .map(|&(a, b)| "1234567".chars().skip(a).take(b - a).collect::<String>())
                .collect::<Vec<_>>(),
            vec!["123", "456", "7"]
        );
    }

    #[test]
    fn merges_apply_by_rank_then_leftmost() {
        let tokens: Vec<String> = ["a", "b", "ab", "abc"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let merges: Vec<String> = ["a b", "ab c"].iter().map(|s| s.to_string()).collect();
        let bpe = Bpe::new(Pretok::Gpt2, false, &tokens, &merges, None);
        // "abc" соберётся из "a"+"b"+"c" по рангам
        assert_eq!(bpe.encode("abc"), vec![3]);
        assert_eq!(bpe.encode("ab"), vec![2]);
    }

    #[test]
    fn unknown_bytes_fall_back_to_single_chars() {
        let tokens: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
        let bpe = Bpe::new(Pretok::Gpt2, false, &tokens, &[], None);
        assert_eq!(bpe.encode("ab"), vec![0, 1]);
        assert_eq!(bpe.encode("abz"), vec![0, 1], "z нет в словаре — пропуск");
    }
}
