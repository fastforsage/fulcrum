//! Движок для HTTP-API (E5): модель + токенизатор + генерация с потоковой
//! выдачей.
//!
//! Раньше сервер был только монитором (`/api/stats`, `/health`) и модель не
//! держал. Для API (`/v1/completions`) он нужен здесь, поэтому генерация живёт
//! в этом модуле, а не в CLI: CLI передаёт уже собранный бэкенд (CPU или HIP) и
//! больше про модель ничего не знает.
//!
//! Три вещи, которые делает этот код:
//! * **потоковая выдача** — кусок текста отдаётся сразу после каждого токена;
//! * **отмена** — если колбэк вернул `false` (клиент закрыл соединение),
//!   генерация останавливается, а не продолжает жечь CPU в пустоту;
//! * **детерминизм** — `temperature = 0` даёт побитово тот же текст, что
//!   `fulcrum generate --greedy`: арифметика та же, сэмплер тот же (argmax).

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use fulcrum_runtime::backend::Backend;
use fulcrum_runtime::model::AnyModel;
use fulcrum_tokenizer::Tokenizer;

/// Параметры одного запроса на генерацию.
#[derive(Debug, Clone)]
pub struct GenOpts {
    pub max_tokens: usize,
    pub temperature: f32,
    pub seed: u64,
}

impl Default for GenOpts {
    fn default() -> Self {
        GenOpts { max_tokens: 64, temperature: 0.0, seed: 42 }
    }
}

/// Что получилось.
#[derive(Debug, Clone, Default)]
pub struct GenResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// true — остановились из-за отмены (клиент ушёл) или EOS
    pub stopped: bool,
    /// «length» | «stop» | «cancelled» — для `finish_reason` в JSON
    pub reason: &'static str,
}

/// Что показать про модель в `/v1/models` и `/api/stats`. Снимается один раз
/// при загрузке: во время генерации модельный `Mutex` занят, и лезть в него за
/// статистикой нельзя — монитор замер бы на каждом токене.
#[derive(Debug, Clone, Default)]
pub struct ModelInfo {
    pub backend: String,
    pub threads: usize,
    pub layers: usize,
    pub d_model: usize,
    pub vocab: usize,
    pub ctx: usize,
}

/// Модель в сервисе: `Mutex` потому что `forward` требует `&mut self`, а
/// HTTP-соединения обслуживаются разными потоками. Это честная
/// последовательная обработка: GPU/CPU всё равно считает один токен за раз.
pub struct Engine {
    model: Mutex<AnyModel>,
    tok: Tokenizer,
    pub id: String,
    pub created: u64,
    pub info: ModelInfo,
    /// Токенов в последней генерации и её длительность в микросекундах —
    /// отсюда `/api/stats` считает ток/с (без блокировки модели).
    last_tokens: AtomicU64,
    last_micros: AtomicU64,
}

impl Engine {
    /// Зафиксировать веса модели в RAM (`mlock`).
    ///
    /// Для MoE фиксируются только эксперты — именно они «холодные» и именно
    /// они читаются на каждом промахе кэша; для плотной модели — весь файл.
    pub fn lock_weights(&self) -> fulcrum_runtime::mlock::Report {
        match self.model.lock() {
            Ok(guard) => match &*guard {
                AnyModel::Dense(m) if m.cfg.is_moe() => m.lock_experts(),
                AnyModel::Dense(m) => m.lock_all(),
                // у гибрида блокировка пока не размечена по диапазонам: молчим,
                // а не делаем вид, что зафиксировали
                AnyModel::Hybrid(_) => fulcrum_runtime::mlock::Report::default(),
            },
            Err(_) => fulcrum_runtime::mlock::Report::default(),
        }
    }
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine").field("id", &self.id).finish()
    }
}

impl Engine {
    /// Загрузить модель. `backend` выбирает вызывающий (CPU/HIP) — сервер
    /// про устройства ничего не решает.
    pub fn open(path: &Path, backend: Box<dyn Backend>, ctx: Option<usize>) -> Result<Engine, String> {
        let g = fulcrum_gguf::GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let tok = Tokenizer::from_gguf(&g).map_err(|e| format!("{}: {e}", path.display()))?;
        drop(g);
        // Граф выбирается по архитектуре из шапки: llama-семейство или гибрид
        // qwen3.5 (линейные слои gated delta net).
        let mut model = AnyModel::open(path, backend)?;
        if let Some(c) = ctx {
            let c = c.min(model.ctx());
            if c != model.ctx() {
                model.set_ctx(c);
            }
        }
        let id = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string());
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let info = ModelInfo {
            backend: model.backend_name().to_string(),
            threads: model.threads(),
            layers: model.n_layers(),
            d_model: model.d_model(),
            vocab: model.vocab(),
            ctx: model.ctx(),
        };
        Ok(Engine {
            model: Mutex::new(model),
            tok,
            id,
            created,
            info,
            last_tokens: AtomicU64::new(0),
            last_micros: AtomicU64::new(0),
        })
    }

    /// Короткое описание модели для логов при старте.
    pub fn describe(&self) -> String {
        let i = &self.info;
        format!(
            "{}: {} слоёв, d={}, vocab={}, ctx={}, бэкенд {} ({} потоков)",
            self.id, i.layers, i.d_model, i.vocab, i.ctx, i.backend, i.threads
        )
    }

    /// Токенов в секунду по последней завершённой генерации (`None` — ещё не
    /// было). Считается по времени после загрузки модели, т.е. «горячий» темп.
    /// Вид словаря (`spm`/`bpe`) — показываем в карточке модели.
    pub fn tokenizer_kind(&self) -> fulcrum_tokenizer::Kind {
        self.tok.kind()
    }

    /// Что происходит внутри бэкенда: кэш весов, PCIe, время по фазам.
    pub fn backend_stats(&self) -> Option<String> {
        self.model.lock().ok().and_then(|m| m.backend_stats())
    }

    pub fn last_tokens_per_sec(&self) -> Option<f32> {
        let n = self.last_tokens.load(Ordering::Relaxed);
        let us = self.last_micros.load(Ordering::Relaxed);
        if n == 0 || us == 0 {
            None
        } else {
            Some(n as f32 / (us as f32 / 1e6))
        }
    }

    /// Сгенерировать текст. `emit` вызывается на каждый новый кусочек текста;
    /// `false` от него = «клиент ушёл, прекращаем».
    pub fn generate(
        &self,
        prompt: &str,
        o: &GenOpts,
        mut emit: impl FnMut(&str) -> bool,
    ) -> Result<GenResult, String> {
        let mut model = self.model.lock().map_err(|_| "модель занята".to_string())?;
        let ctx = model.ctx();
        let started = std::time::Instant::now();
        // BOS — по метаданным словаря: у BPE-моделей (Qwen) его обычно нет,
        // у SPM-моделей (llama/mistral) — есть
        let mut ids = self
            .tok
            .encode_prefixed(prompt, self.tok.add_bos_token)
            .map_err(|e| e.to_string())?;
        if ids.is_empty() {
            ids.push(self.tok.bos_id.unwrap_or(1));
        }
        if ids.len() >= ctx {
            return Err(format!(
                "промпт не влезает в контекст: {} токенов при ctx={ctx}",
                ids.len()
            ));
        }

        model.reset();
        let mut logits = Vec::new();
        for (i, &t) in ids.iter().enumerate() {
            logits = model.forward(t, i);
        }
        let prompt_tokens = ids.len();

        let mut rng = o.seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut res = GenResult {
            prompt_tokens,
            reason: "length",
            ..Default::default()
        };
        let mut emitted_len = 0usize;

        while res.completion_tokens < o.max_tokens {
            if model.pos() >= ctx {
                res.reason = "length";
                break;
            }
            let next = sample(&logits, o.temperature, &mut rng);
            ids.push(next);
            res.completion_tokens += 1;

            // Декодируем весь ответ целиком и выдаём только новый хвост. Хвост
            // недописанного UTF-8 символа придерживаем: в BPE кириллическая
            // буква нередко приходит двумя токенами, и без этого в поток
            // уходили бы «» вместо буквы.
            let bytes = self.tok.decode_bytes(&ids);
            let ready = utf8_ready_len(&bytes);
            let full = String::from_utf8_lossy(&bytes[..ready]).into_owned();
            if full.len() > emitted_len {
                let from = common_prefix(&full, &res.text);
                let piece = full[from..].to_string();
                res.text = full;
                emitted_len = res.text.len();
                if !piece.is_empty() && !emit(&piece) {
                    res.stopped = true;
                    res.reason = "cancelled";
                    self.record(&res, started);
                    return Ok(res);
                }
            }

            if Some(next) == self.tok.eos_id {
                res.reason = "stop";
                res.stopped = true;
                break;
            }
            let pos = model.pos();
            logits = model.forward(next, pos);
        }
        self.record(&res, started);
        Ok(res)
    }

    fn record(&self, r: &GenResult, started: std::time::Instant) {
        self.last_tokens.store(r.completion_tokens as u64, Ordering::Relaxed);
        self.last_micros
            .store(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Длина общего префикса двух строк (по границе символов).
/// Сколько байт можно безопасно показать: всё, кроме недописанного
/// многобайтового символа UTF-8 в конце (1–3 байта).
///
/// «Недописанный» — это ведущий байт, у которого не хватает продолжений:
/// так рвётся буква, пришедшая двумя токенами. Прочий мусор не придерживаем,
/// иначе на синтетических моделях вывод застрял бы навсегда.
fn utf8_ready_len(bytes: &[u8]) -> usize {
    let n = bytes.len();
    for back in 1..=3.min(n) {
        let tail = &bytes[n - back..];
        let need = match tail[0] {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => continue, // не ведущий байт — значит, хвост не «начало символа»
        };
        if tail.len() < need && tail[1..].iter().all(|b| (0x80..=0xBF).contains(b)) {
            return n - back;
        }
    }
    n
}

fn common_prefix(a: &str, b: &str) -> usize {
    let mut n = 0;
    for ((i, ca), (_, cb)) in a.char_indices().zip(b.char_indices()) {
        if ca != cb {
            return i;
        }
        n = i + ca.len_utf8();
    }
    n.min(a.len())
}

/// Выбор следующего токена: `temperature = 0` — argmax (детерминированно, как
/// `--greedy` в CLI), иначе — сэмплирование с температурой.
fn sample(logits: &[f32], temperature: f32, rng: &mut u64) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    if !(temperature > 0.0) {
        return best as u32;
    }
    let max = logits[best];
    let t = temperature as f64;
    let mut sum = 0f64;
    let mut probs = Vec::with_capacity(logits.len());
    for &v in logits {
        let p = (((v - max) as f64) / t).exp();
        sum += p;
        probs.push(p);
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return best as u32;
    }
    *rng = rng
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut r = ((*rng >> 11) as f64 / (1u64 << 53) as f64) * sum;
    for (i, p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

// ---------------------------------------------------------------------------
// Минимальный JSON: тело запроса читаем без зависимостей, но с тестами.
// ---------------------------------------------------------------------------

/// Экранирование строки для JSON-ответа.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Найти значение по ключу верхнего уровня (прототип: плоский JSON).
///
/// Возвращает «сырой» литерал: `"текст"` (с кавычками), число, `true/false/null`.
pub fn json_raw<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let bytes = body.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
            }
            b'"' => {
                // читаем строку целиком
                let start = i + 1;
                let mut j = start;
                let mut esc = false;
                while j < bytes.len() {
                    match bytes[j] {
                        b'\\' if !esc => esc = true,
                        b'"' if !esc => break,
                        _ => esc = false,
                    }
                    j += 1;
                }
                let name = &body[start..j];
                i = j + 1;
                if name == key && depth == 1 {
                    // пропускаем пробелы и ':'
                    while i < bytes.len() && (bytes[i] as char).is_whitespace() {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b':' {
                        i += 1;
                        while i < bytes.len() && (bytes[i] as char).is_whitespace() {
                            i += 1;
                        }
                        let vstart = i;
                        if i < bytes.len() && bytes[i] == b'"' {
                            let s = i + 1;
                            let mut j = s;
                            let mut esc = false;
                            while j < bytes.len() {
                                match bytes[j] {
                                    b'\\' if !esc => esc = true,
                                    b'"' if !esc => break,
                                    _ => esc = false,
                                }
                                j += 1;
                            }
                            return Some(&body[vstart..=j]);
                        }
                        let mut j = i;
                        while j < bytes.len() && bytes[j] != b',' && bytes[j] != b'}' {
                            j += 1;
                        }
                        return Some(body[vstart..j].trim());
                    }
                }
            }
            _ => i += 1,
        }
    }
    None
}

/// Строковое поле (снимает кавычки и простые escape-последовательности).
pub fn json_str(body: &str, key: &str) -> Option<String> {
    let raw = json_raw(body, key)?;
    let inner = raw.strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('u') => {
                let hex: String = chars.by_ref().take(4).collect();
                if let Ok(code) = u32::from_str_radix(&hex, 16) {
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
            }
            Some(c) => out.push(c),
            None => break,
        }
    }
    Some(out)
}

/// Числовое поле.
pub fn json_num(body: &str, key: &str) -> Option<f64> {
    json_raw(body, key)?.parse().ok()
}

/// Логическое поле (`true`/`false`); заодно понимает `1`/`0`.
pub fn json_bool(body: &str, key: &str) -> Option<bool> {
    match json_raw(body, key)? {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_fields_are_found() {
        let b = r#"{"prompt":"once \"upon\" a time","max_tokens":7,"temperature":0.5,"stream":true}"#;
        assert_eq!(json_str(b, "prompt").unwrap(), "once \"upon\" a time");
        assert_eq!(json_num(b, "max_tokens"), Some(7.0));
        assert_eq!(json_num(b, "temperature"), Some(0.5));
        assert_eq!(json_bool(b, "stream"), Some(true));
        assert_eq!(json_str(b, "nope"), None);
    }

    #[test]
    fn json_nested_keys_are_ignored() {
        // ключ внутри вложенного объекта не должен подменять верхний уровень
        let b = r#"{"a":{"prompt":"вложенный"},"prompt":"верхний"}"#;
        assert_eq!(json_str(b, "prompt").unwrap(), "верхний");
    }

    #[test]
    fn json_escape_roundtrip() {
        let s = "строка \"в кавычках\"\nи перевод строки";
        let e = json_escape(s);
        assert!(!e.contains('\n'));
        assert_eq!(json_str(&format!("{{\"k\":\"{e}\"}}"), "k").unwrap(), s);
    }

    #[test]
    fn greedy_sampling_is_argmax() {
        let mut rng = 1;
        assert_eq!(sample(&[0.1, 2.0, -1.0], 0.0, &mut rng), 1);
    }

    #[test]
    fn hot_sampling_respects_probabilities() {
        // при большой температуре обе ветки достижимы, но с разной частотой
        let mut rng = 7;
        let mut a = 0;
        for _ in 0..200 {
            if sample(&[3.0, 0.0], 1.0, &mut rng) == 0 {
                a += 1;
            }
        }
        assert!(a > 120, "argmax должен выпадать чаще: {a}/200");
    }

    #[test]
    fn utf8_tail_is_held_back_until_complete() {
        // целый текст — показываем всё
        assert_eq!(utf8_ready_len("hello".as_bytes()), 5);
        // «я» = 0xD1 0x8F: пришёл только первый байт — ждём
        assert_eq!(utf8_ready_len(b"hello\xd1"), 5);
        // пришёл весь символ — показываем
        assert_eq!(utf8_ready_len(b"hello\xd1\x8f"), 7);
        // трёхбайтовый символ, пришло два байта
        assert_eq!(utf8_ready_len(b"\xe2\x9c"), 0);
        // мусор (не ведущий байт) не придерживаем
        assert_eq!(utf8_ready_len(b"a\xbf"), 2);
    }

    #[test]
    fn common_prefix_by_chars() {
        assert_eq!(common_prefix("привет", "привет, мир"), "привет".len());
        assert_eq!(common_prefix("привет", "привет"), "привет".len());
        assert_eq!(common_prefix("аб", "ав"), "а".len());
    }
}
