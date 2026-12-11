//! Тестовые утилиты Fulcrum: сборка синтетических GGUF, временные файлы,
//! детерминированные «случайные» данные.
//!
//! Крейт нужен только тестам (`dev-dependencies`) и в бинарь не попадает.
//! Внешних зависимостей нет — только `std`.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

pub const GGUF_MAGIC: u32 = 0x4655_4747;
pub const GGUF_VERSION: u32 = 3;

// ── идентификаторы типов GGUF, которые нам нужны в тестах ────────────────────
pub const DT_F32: u32 = 0;
pub const DT_F16: u32 = 1;
pub const DT_Q2_K: u32 = 10;
pub const DT_Q3_K: u32 = 11;
pub const DT_Q4_K: u32 = 12;
pub const DT_Q5_K: u32 = 13;
pub const DT_IQ2_XXS: u32 = 16;
// блочные форматы по 32 значения (для «любых квантов»)
pub const DT_Q4_0: u32 = 2;
pub const DT_Q4_1: u32 = 3;
pub const DT_Q5_0: u32 = 6;
pub const DT_Q5_1: u32 = 7;
pub const DT_Q8_0: u32 = 8;
pub const DT_Q8_K: u32 = 15;
pub const DT_IQ2_XS: u32 = 17;
/// IQ4_NL — 4-битная нелинейная таблица, 18 Б на 32 значения.
pub const DT_IQ4_NL: u32 = 20;
/// IQ4_XS — та же таблица с 6-битными шкалами, 136 Б на 256.
pub const DT_IQ4_XS: u32 = 23;
/// IQ3_XXS — кодбук, наш движок его не умеет (для тестов отказа).
pub const DT_IQ3_XXS: u32 = 18;
pub const DT_Q6_K: u32 = 14;

/// Значение метаданных, которое умеет писать строитель.
#[derive(Debug, Clone)]
pub enum MetaVal {
    U32(u32),
    U64(u64),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    U32Array(Vec<u32>),
    /// `token_type` у BPE-словарей: 1 — обычный, 3 — управляющий (`<|im_start|>`).
    I32Array(Vec<i32>),
}

impl MetaVal {
    fn type_id(&self) -> u32 {
        match self {
            MetaVal::U32(_) => 4,
            MetaVal::U64(_) => 10,
            MetaVal::I32(_) => 5,
            MetaVal::F32(_) => 6,
            MetaVal::Bool(_) => 7,
            MetaVal::Str(_) => 8,
            MetaVal::StrArray(_) => 9,
            MetaVal::U32Array(_) => 9,
            MetaVal::I32Array(_) => 9,
        }
    }
}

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

/// Сколько байт занимает один тензор целиком (для f32/f16 и K-квантов).
pub fn tensor_bytes(dtype: u32, dims: &[u64]) -> usize {
    let numel: u64 = dims.iter().product();
    let (block, bits) = match dtype {
        DT_F32 => (1, 32),
        DT_F16 => (1, 16),
        DT_Q2_K => (256, 84 * 8),
        DT_Q3_K => (256, 110 * 8),
        DT_Q4_K => (256, 144 * 8),
        DT_Q5_K => (256, 176 * 8),
        DT_IQ2_XXS => (256, 66 * 8),
        DT_Q6_K => (256, 210 * 8),
        DT_Q8_K => (256, 292 * 8),
        DT_Q4_0 => (32, 18 * 8),
        DT_Q4_1 => (32, 20 * 8),
        DT_Q5_0 => (32, 22 * 8),
        DT_Q5_1 => (32, 24 * 8),
        DT_Q8_0 => (32, 34 * 8),
        DT_IQ2_XS => (256, 74 * 8),
        DT_IQ3_XXS => (256, 98 * 8),
        DT_IQ4_NL => (32, 18 * 8),
        DT_IQ4_XS => (256, 136 * 8),
        other => panic!("testkit: неизвестный dtype {other}"),
    };
    (numel / block * (bits / 8)) as usize
}

/// Строитель синтетического GGUF-файла.
///
/// Пример:
/// ```
/// use fulcrum_testkit::{GgufBuilder, MetaVal};
/// let bytes = GgufBuilder::new()
///     .meta("general.architecture", MetaVal::Str("llama".into()))
///     .tensor_f32("weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0])
///     .build();
/// assert_eq!(&bytes[0..4], b"GGUF");
/// ```
pub struct GgufBuilder {
    meta: Vec<(String, MetaVal)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    alignment: u64,
    version: u32,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        GgufBuilder {
            meta: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
            version: GGUF_VERSION,
        }
    }

    /// Выравнивание данных тензоров (по умолчанию 32, llama.cpp пишет 32).
    pub fn alignment(mut self, a: u64) -> Self {
        self.alignment = a;
        self
    }

    /// Версия формата в шапке — для тестов на отказ.
    pub fn version(mut self, v: u32) -> Self {
        self.version = v;
        self
    }

    pub fn meta(mut self, key: &str, v: MetaVal) -> Self {
        self.meta.push((key.to_string(), v));
        self
    }

    /// Тензор f32: `dims` — как в GGUF (dims[0] — внутренняя размерность).
    pub fn tensor_f32(mut self, name: &str, dims: &[u64], data: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(bytes.len(), tensor_bytes(DT_F32, dims), "testkit: {name}: размер не сходится");
        self.tensors.push((name.to_string(), dims.to_vec(), DT_F32, bytes));
        self
    }

    /// Тензор из заранее подготовленных байт (квантованные данные и т.п.).
    pub fn tensor_raw(mut self, name: &str, dims: &[u64], dtype: u32, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), tensor_bytes(dtype, dims), "testkit: {name}: размер не сходится");
        self.tensors.push((name.to_string(), dims.to_vec(), dtype, data));
        self
    }

    /// Метрики стандартной llama-модели: удобно для тестов рантайма.
    pub fn llama_config(self, d_model: u64, n_layers: u64, n_heads: u64, n_kv: u64, d_ff: u64, n_vocab: u64, ctx: u64) -> Self {
        self.llama_config_as("llama", d_model, n_layers, n_heads, n_kv, d_ff, n_vocab, ctx)
    }

    /// То же, но с именем архитектуры: ключи метаданных идут с её префиксом,
    /// как в настоящем GGUF (`qwen2.block_count` и т.д.).
    pub fn llama_config_as(
        self,
        arch: &str,
        d_model: u64,
        n_layers: u64,
        n_heads: u64,
        n_kv: u64,
        d_ff: u64,
        n_vocab: u64,
        ctx: u64,
    ) -> Self {
        let k = |name: &str| format!("{arch}.{name}");
        self.meta("general.architecture", MetaVal::Str(arch.into()))
            .meta(&k("embedding_length"), MetaVal::U32(d_model as u32))
            .meta(&k("block_count"), MetaVal::U32(n_layers as u32))
            .meta(&k("attention.head_count"), MetaVal::U32(n_heads as u32))
            .meta(&k("attention.head_count_kv"), MetaVal::U32(n_kv as u32))
            .meta(&k("feed_forward_length"), MetaVal::U32(d_ff as u32))
            .meta(&k("context_length"), MetaVal::U32(ctx as u32))
            .meta(&k("attention.layer_norm_rms_epsilon"), MetaVal::F32(1e-5))
            .meta(&k("rope.freq_base"), MetaVal::F32(10000.0))
            .meta(&k("rope.dimension_count"), MetaVal::U32((d_model / n_heads) as u32))
            .meta(&k("vocab_size"), MetaVal::U32(n_vocab as u32))
    }

    /// Убрать ключ метаданных (проверка контракта: «чего не хватает»).
    pub fn without_meta(mut self, key: &str) -> Self {
        self.meta.retain(|(k, _)| k != key);
        self
    }

    /// Убрать тензор (проверка отказов: «в метадате есть, в файле нет»).
    pub fn without_tensor(mut self, name: &str) -> Self {
        self.tensors.retain(|(n, _, _, _)| n != name);
        self
    }

    /// Байты файла целиком.
    pub fn build(&self) -> Vec<u8> {
        let align = self.alignment as usize;
        let mut b = Vec::new();
        put_u32(&mut b, GGUF_MAGIC);
        put_u32(&mut b, self.version);
        put_u64(&mut b, self.tensors.len() as u64);
        put_u64(&mut b, self.meta.len() as u64);

        for (k, v) in &self.meta {
            put_str(&mut b, k);
            put_u32(&mut b, v.type_id());
            match v {
                MetaVal::U32(x) => put_u32(&mut b, *x),
                MetaVal::I32(x) => put_u32(&mut b, *x as u32),
                MetaVal::U64(x) => put_u64(&mut b, *x),
                MetaVal::F32(x) => b.extend_from_slice(&x.to_le_bytes()),
                MetaVal::Bool(x) => b.push(*x as u8),
                MetaVal::Str(s) => put_str(&mut b, s),
                MetaVal::StrArray(items) => {
                    put_u32(&mut b, 8);
                    put_u64(&mut b, items.len() as u64);
                    for it in items {
                        put_str(&mut b, it);
                    }
                }
                MetaVal::U32Array(items) => {
                    put_u32(&mut b, 4);
                    put_u64(&mut b, items.len() as u64);
                    for it in items {
                        put_u32(&mut b, *it);
                    }
                }
                MetaVal::I32Array(items) => {
                    put_u32(&mut b, 5);
                    put_u64(&mut b, items.len() as u64);
                    for it in items {
                        put_u32(&mut b, *it as u32);
                    }
                }
            }
        }

        // смещения тензоров считаем заранее: таблица идёт до данных
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cur = 0usize;
        for (_, _, _, data) in &self.tensors {
            offsets.push(cur as u64);
            cur += data.len();
            cur = cur.div_ceil(align) * align;
        }

        for ((name, dims, dtype, _), off) in self.tensors.iter().zip(offsets.iter()) {
            put_str(&mut b, name);
            put_u32(&mut b, dims.len() as u32);
            for d in dims {
                put_u64(&mut b, *d);
            }
            put_u32(&mut b, *dtype);
            put_u64(&mut b, *off);
        }

        while b.len() % align != 0 {
            b.push(0);
        }

        for (_, _, _, data) in &self.tensors {
            b.extend_from_slice(data);
            while b.len() % align != 0 {
                b.push(0);
            }
        }
        b
    }

    /// Записать файл во временный каталог и вернуть путь.
    pub fn write(&self, tag: &str) -> PathBuf {
        write_tmp(tag, &self.build())
    }
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// Уникальное имя временного файла (тесты бегут параллельно в одном процессе).
pub fn temp_path(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!(
        "fulcrum-test-{}-{tag}-{n}.gguf",
        std::process::id()
    ))
}

/// Записать байты в уникальный временный файл.
pub fn write_tmp(tag: &str, bytes: &[u8]) -> PathBuf {
    let path = temp_path(tag);
    let mut f = std::fs::File::create(&path).expect("testkit: временный файл");
    f.write_all(bytes).expect("testkit: запись");
    path
}

/// Детерминированные «случайные» f32 в диапазоне [-1, 1) (LCG, без крейтов).
pub fn lcg_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        })
        .collect()
}

/// Детерминированные байты (для квантованных блоков).
pub fn lcg_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) & 0xFF) as u8
        })
        .collect()
}

/// f16-биты для значения (упрощённо: только «нормальные» числа, без NaN/Inf).
pub fn f16_bits(v: f32) -> u16 {
    let f = v.to_bits();
    let sign = ((f >> 16) & 0x8000) as u16;
    let exp = ((f >> 23) & 0xFF) as i32 - 127;
    let man = (f >> 13) & 0x3FF;
    if v == 0.0 {
        return sign;
    }
    let e = exp + 15;
    assert!((1..30).contains(&e), "f16_bits: значение вне диапазона f16: {v}");
    sign | ((e as u16) << 10) | man as u16
}

/// Записать f16-значение в начало блока кванта (`d`/`dmin`).
pub fn put_f16(block: &mut [u8], at: usize, v: f32) {
    let bits = f16_bits(v).to_le_bytes();
    block[at] = bits[0];
    block[at + 1] = bits[1];
}

/// Параметры синтетической llama-модели для сквозных тестов.
///
/// Веса псевдослучайные, но детерминированные (LCG с фиксированными зёрнами),
/// поэтому результаты прогонов воспроизводимы между машинами и версиями.
#[derive(Debug, Clone, Copy)]
pub struct Synth {
    pub d_model: u64,
    pub n_layers: u64,
    pub n_heads: u64,
    pub n_kv: u64,
    pub d_ff: u64,
    pub n_vocab: u64,
    pub ctx: u64,
}

impl Synth {
    /// Маленькая модель: 2 слоя, d=64, 4 головы (GQA 2:1), словарь 64.
    pub fn tiny() -> Synth {
        Synth { d_model: 64, n_layers: 2, n_heads: 4, n_kv: 2, d_ff: 128, n_vocab: 64, ctx: 32 }
    }

    /// GGUF-файл со всеми тензорами llama-архитектуры и SPM-словарём `t0…tN`.
    pub fn gguf(&self) -> GgufBuilder {
        self.gguf_as("llama")
    }

    /// То же, но под другим именем архитектуры (ключи метаданных — с её
    /// префиксом). Нужно, чтобы проверить «раскладка наша, имя чужое».
    pub fn gguf_as(&self, arch: &str) -> GgufBuilder {
        let toks: Vec<String> = (0..self.n_vocab).map(|i| format!("t{i}")).collect();
        self.gguf_with_tokens_as(toks, arch)
    }

    /// То же, но с собственным словарём (`tokens.len()` должен совпадать с `n_vocab`).
    ///
    /// Нужно для демо-модели: веса синтетические, а токены — настоящие слова,
    /// поэтому вывод выглядит как текст, а не как `t12t40t7`.
    pub fn gguf_with_tokens(&self, toks: Vec<String>) -> GgufBuilder {
        self.gguf_with_tokens_as(toks, "llama")
    }

    /// То же с явным именем архитектуры.
    pub fn gguf_with_tokens_as(&self, toks: Vec<String>, arch: &str) -> GgufBuilder {
        let (d, ff, vocab) = (self.d_model as usize, self.d_ff as usize, self.n_vocab as usize);
        let dh = d / self.n_heads as usize;
        assert_eq!(toks.len(), vocab, "testkit: словарь не совпадает с n_vocab");
        let mut b = GgufBuilder::new()
            .llama_config_as(arch, d as u64, self.n_layers, self.n_heads, self.n_kv, ff as u64, self.n_vocab, self.ctx)
            .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
            .meta("tokenizer.ggml.tokens", MetaVal::StrArray(toks))
            .meta("tokenizer.ggml.unknown_token_id", MetaVal::U32(0))
            .meta("tokenizer.ggml.bos_token_id", MetaVal::U32(1))
            .meta("tokenizer.ggml.eos_token_id", MetaVal::U32(2))
            .tensor_f32("token_embd.weight", &[d as u64, vocab as u64], &lcg_f32(d * vocab, 11))
            .tensor_f32("output_norm.weight", &[d as u64], &norms(d));

        for i in 0..self.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let s = i;
            b = b
                .tensor_f32(&p("attn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(&p("ffn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(&p("attn_q.weight"), &[d as u64, d as u64], &lcg_f32(d * d, 100 + s))
                .tensor_f32(
                    &p("attn_k.weight"),
                    &[d as u64, (self.n_kv as usize * dh) as u64],
                    &lcg_f32(d * self.n_kv as usize * dh, 200 + s),
                )
                .tensor_f32(
                    &p("attn_v.weight"),
                    &[d as u64, (self.n_kv as usize * dh) as u64],
                    &lcg_f32(d * self.n_kv as usize * dh, 300 + s),
                )
                .tensor_f32(&p("attn_output.weight"), &[d as u64, d as u64], &lcg_f32(d * d, 400 + s))
                .tensor_f32(&p("ffn_gate.weight"), &[d as u64, ff as u64], &lcg_f32(d * ff, 500 + s))
                .tensor_f32(&p("ffn_up.weight"), &[d as u64, ff as u64], &lcg_f32(d * ff, 600 + s))
                .tensor_f32(&p("ffn_down.weight"), &[ff as u64, d as u64], &lcg_f32(d * ff, 700 + s));
        }
        b
    }
}

/// Словарь BPE (GPT-2-стиль) для тестов: 256 байтовых символов + мержи.
///
/// Возвращает `(tokens, merges)`; спец-токены добавляет [`Synth::gguf_bpe`].
pub fn bpe_vocab() -> (Vec<String>, Vec<String>) {
    // таблица GPT-2 «байт → символ»
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(0x21..=0x7e);
    bs.extend(0xa1..=0xac);
    bs.extend(0xae..=0xff);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_chars = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        byte_chars[*b as usize] = char::from_u32(*c).unwrap();
    }
    let enc = |w: &str| -> String { w.bytes().map(|b| byte_chars[b as usize]).collect() };

    let mut tokens: Vec<String> = byte_chars.iter().map(|c| c.to_string()).collect();
    let mut merges: Vec<String> = Vec::new();
    for w in [" the", "Hello", "world", "код", "тест"] {
        let word = enc(w);
        let mut left = word.chars().next().map(|c| c.to_string()).unwrap_or_default();
        for ch in word.chars().skip(1) {
            let pair = format!("{left} {}", char::from(ch));
            if !merges.contains(&pair) {
                merges.push(pair);
                let merged = format!("{left}{ch}");
                if !tokens.contains(&merged) {
                    tokens.push(merged);
                }
            }
            left.push(ch);
        }
    }
    (tokens, merges)
}

impl Synth {
    /// Синтетическая модель с **BPE-словарём** (`tokenizer.ggml.model=gpt2`,
    /// `pre=qwen2`) и архитектурой qwen2 — как у настоящих Qwen.
    pub fn bpe() -> Synth {
        let (tokens, _) = bpe_vocab();
        Synth {
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv: 2,
            d_ff: 128,
            n_vocab: (tokens.len() + 3) as u64, // + спец-токены
            ctx: 32,
        }
    }

    /// GGUF с BPE-словарём: байтовые символы, мержи, три спец-токена.
    pub fn gguf_bpe(&self) -> GgufBuilder {
        let (mut tokens, merges) = bpe_vocab();
        let n_plain = tokens.len();
        tokens.push("<|im_start|>".into());
        tokens.push("<|im_end|>".into());
        tokens.push("<|endoftext|>".into());
        assert_eq!(tokens.len() as u64, self.n_vocab, "testkit: словарь не совпал");

        let mut types = vec![1i32; n_plain];
        types.extend([3, 3, 3]); // управляющие

        let (d, ff) = (self.d_model as usize, self.d_ff as usize);
        let vocab = self.n_vocab as usize;
        let dh = d / self.n_heads as usize;
        let mut b = GgufBuilder::new()
            .llama_config_as("qwen2", d as u64, self.n_layers, self.n_heads, self.n_kv, ff as u64, self.n_vocab, self.ctx)
            .meta("tokenizer.ggml.model", MetaVal::Str("gpt2".into()))
            .meta("tokenizer.ggml.pre", MetaVal::Str("qwen2".into()))
            .meta("tokenizer.ggml.tokens", MetaVal::StrArray(tokens))
            .meta("tokenizer.ggml.merges", MetaVal::StrArray(merges))
            .meta("tokenizer.ggml.token_type", MetaVal::I32Array(types))
            .meta("tokenizer.ggml.bos_token_id", MetaVal::U32((n_plain + 1) as u32))
            .meta("tokenizer.ggml.eos_token_id", MetaVal::U32((n_plain + 1) as u32))
            .meta("tokenizer.ggml.add_bos_token", MetaVal::Bool(false))
            .tensor_f32("token_embd.weight", &[d as u64, vocab as u64], &lcg_f32(d * vocab, 11))
            .tensor_f32("output_norm.weight", &[d as u64], &norms(d));
        for i in 0..self.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let sd = i;
            b = b
                .tensor_f32(&p("attn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(&p("ffn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(&p("attn_q.weight"), &[d as u64, d as u64], &lcg_f32(d * d, 100 + sd))
                .tensor_f32(&p("attn_k.weight"), &[d as u64, (self.n_kv as usize * dh) as u64], &lcg_f32(d * self.n_kv as usize * dh, 200 + sd))
                .tensor_f32(&p("attn_v.weight"), &[d as u64, (self.n_kv as usize * dh) as u64], &lcg_f32(d * self.n_kv as usize * dh, 300 + sd))
                .tensor_f32(&p("attn_output.weight"), &[d as u64, d as u64], &lcg_f32(d * d, 400 + sd))
                .tensor_f32(&p("ffn_gate.weight"), &[d as u64, ff as u64], &lcg_f32(d * ff, 500 + sd))
                .tensor_f32(&p("ffn_up.weight"), &[d as u64, ff as u64], &lcg_f32(d * ff, 600 + sd))
                .tensor_f32(&p("ffn_down.weight"), &[ff as u64, d as u64], &lcg_f32(d * ff, 700 + sd));
        }
        b
    }
}

/// Параметры синтетической MoE-модели (`qwen3moe`) для тестов.
///
/// Отдельно от [`Synth`], потому что у Qwen3-MoE два отличия от llama:
/// эксперты вместо плотной FFN и `head_dim`, который не равен `d_model/n_heads`.
#[derive(Debug, Clone, Copy)]
pub struct SynthMoe {
    pub base: Synth,
    pub n_expert: usize,
    pub n_used: usize,
    pub d_ff_exp: u64,
    /// `attention.key_length`; `None` — как у llama (`d_model/n_heads`).
    pub head_dim: Option<u64>,
    /// Добавить `attn_q_norm`/`attn_k_norm` (Qwen3).
    pub qk_norm: bool,
}

impl SynthMoe {
    /// 1 слой, 4 эксперта (2 активируются), `head_dim` вдвое меньше обычного.
    pub fn tiny() -> SynthMoe {
        SynthMoe {
            base: Synth { d_model: 256, n_layers: 1, n_heads: 4, n_kv: 2, d_ff: 64, n_vocab: 64, ctx: 32 },
            n_expert: 4,
            n_used: 2,
            d_ff_exp: 64,
            head_dim: Some(32),
            qk_norm: true,
        }
    }

    fn hd(&self) -> usize {
        self.head_dim.unwrap_or(self.base.d_model / self.base.n_heads) as usize
    }

    fn meta(&self, b: GgufBuilder) -> GgufBuilder {
        let d = self.base.d_model;
        let b = b
            .meta("general.architecture", MetaVal::Str("qwen3moe".into()))
            .meta("qwen3moe.embedding_length", MetaVal::U32(d as u32))
            .meta("qwen3moe.block_count", MetaVal::U32(self.base.n_layers as u32))
            .meta("qwen3moe.attention.head_count", MetaVal::U32(self.base.n_heads as u32))
            .meta("qwen3moe.attention.head_count_kv", MetaVal::U32(self.base.n_kv as u32))
            .meta("qwen3moe.attention.layer_norm_rms_epsilon", MetaVal::F32(1e-5))
            .meta("qwen3moe.rope.freq_base", MetaVal::F32(10000.0))
            .meta("qwen3moe.context_length", MetaVal::U32(self.base.ctx as u32))
            .meta("qwen3moe.expert_count", MetaVal::U32(self.n_expert as u32))
            .meta("qwen3moe.expert_used_count", MetaVal::U32(self.n_used as u32))
            .meta("qwen3moe.expert_feed_forward_length", MetaVal::U32(self.d_ff_exp as u32))
            .meta("qwen3moe.expert_weights_scale", MetaVal::F32(1.0))
            .meta("qwen3moe.expert_weights_norm", MetaVal::Bool(true));
        if let Some(hd) = self.head_dim {
            b.meta("qwen3moe.attention.key_length", MetaVal::U32(hd as u32))
        } else {
            b
        }
    }

    /// GGUF с `qwen3moe`: внимание как у [`Synth::gguf`] (те же зёрна),
    /// FFN заменена экспертами.
    ///
    /// Зёрна для экспертных матриц те же 500/600/700, что у плотной FFN llama —
    /// поэтому модель с `n_expert = 1` обязана совпасть с плотной до бита.
    pub fn gguf(&self) -> GgufBuilder {
        let d = self.base.d_model as usize;
        let vocab = self.base.n_vocab as usize;
        let hd = self.hd();
        let n_kv = self.base.n_kv as usize;
        let ff = self.d_ff_exp as usize;
        let toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        let mut b = self
            .meta(GgufBuilder::new())
            .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
            .meta("tokenizer.ggml.tokens", MetaVal::StrArray(toks))
            .meta("tokenizer.ggml.unknown_token_id", MetaVal::U32(0))
            .meta("tokenizer.ggml.bos_token_id", MetaVal::U32(1))
            .meta("tokenizer.ggml.eos_token_id", MetaVal::U32(2))
            .tensor_f32("token_embd.weight", &[d as u64, vocab as u64], &lcg_f32(d * vocab, 11))
            .tensor_f32("output_norm.weight", &[d as u64], &norms(d));

        for i in 0..self.base.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let s = i;
            b = b
                .tensor_f32(&p("attn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(&p("ffn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(
                    &p("attn_q.weight"),
                    &[d as u64, (self.base.n_heads as usize * hd) as u64],
                    &lcg_f32(d * self.base.n_heads as usize * hd, 100 + s),
                )
                .tensor_f32(
                    &p("attn_k.weight"),
                    &[d as u64, (n_kv * hd) as u64],
                    &lcg_f32(d * n_kv * hd, 200 + s),
                )
                .tensor_f32(
                    &p("attn_v.weight"),
                    &[d as u64, (n_kv * hd) as u64],
                    &lcg_f32(d * n_kv * hd, 300 + s),
                )
                .tensor_f32(
                    &p("attn_output.weight"),
                    &[(self.base.n_heads as usize * hd) as u64, d as u64],
                    &lcg_f32(d * self.base.n_heads as usize * hd, 400 + s),
                )
                .tensor_f32(
                    &p("ffn_gate_inp.weight"),
                    &[d as u64, self.n_expert as u64],
                    &lcg_f32(d * self.n_expert, 900 + s),
                )
                .tensor_f32(
                    &p("ffn_gate_exps.weight"),
                    &[d as u64, ff as u64, self.n_expert as u64],
                    &lcg_f32(d * ff * self.n_expert, 500 + s),
                )
                .tensor_f32(
                    &p("ffn_up_exps.weight"),
                    &[d as u64, ff as u64, self.n_expert as u64],
                    &lcg_f32(d * ff * self.n_expert, 600 + s),
                )
                .tensor_f32(
                    &p("ffn_down_exps.weight"),
                    &[ff as u64, d as u64, self.n_expert as u64],
                    &lcg_f32(d * ff * self.n_expert, 700 + s),
                );
            if self.qk_norm {
                b = b
                    .tensor_f32(&p("attn_q_norm.weight"), &[hd as u64], &norms(hd))
                    .tensor_f32(&p("attn_k_norm.weight"), &[hd as u64], &norms(hd));
            }
        }
        b
    }
}

impl SynthMoe {
    /// MoE-модель, у которой матрицы экспертов лежат в k-кванте (`Q4_K`, `Q6_K`, …).
    ///
    /// Так выглядят реальные 30B-A3B: внимание/нормы в f32-подобных типах, а
    /// эксперты — квантованные, причём **трёхмерные**. Проверяет, что движок
    /// правильно считает смещения экспертов внутри такого тензора.
    pub fn gguf_experts_quantized(&self, dtype: u32) -> GgufBuilder {
        assert_eq!(self.base.d_model % 256, 0, "d_model должен быть кратен 256");
        assert_eq!(self.d_ff_exp % 256, 0, "d_ff_exp должен быть кратен 256");
        let d = self.base.d_model as usize;
        let vocab = self.base.n_vocab as usize;
        let hd = self.hd();
        let n_kv = self.base.n_kv as usize;
        let ff = self.d_ff_exp as usize;
        let toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        let zero = |dims: &[u64]| vec![0u8; tensor_bytes(dtype, dims)];
        let mut b = self
            .meta(GgufBuilder::new())
            .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
            .meta("tokenizer.ggml.tokens", MetaVal::StrArray(toks))
            .tensor_f32("token_embd.weight", &[d as u64, vocab as u64], &lcg_f32(d * vocab, 11))
            .tensor_f32("output_norm.weight", &[d as u64], &norms(d));

        for i in 0..self.base.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let s = i;
            b = b
                .tensor_f32(&p("attn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(&p("ffn_norm.weight"), &[d as u64], &norms(d))
                .tensor_f32(
                    &p("attn_q.weight"),
                    &[d as u64, (self.base.n_heads as usize * hd) as u64],
                    &lcg_f32(d * self.base.n_heads as usize * hd, 100 + s),
                )
                .tensor_f32(
                    &p("attn_k.weight"),
                    &[d as u64, (n_kv * hd) as u64],
                    &lcg_f32(d * n_kv * hd, 200 + s),
                )
                .tensor_f32(
                    &p("attn_v.weight"),
                    &[d as u64, (n_kv * hd) as u64],
                    &lcg_f32(d * n_kv * hd, 300 + s),
                )
                .tensor_f32(
                    &p("attn_output.weight"),
                    &[(self.base.n_heads as usize * hd) as u64, d as u64],
                    &lcg_f32(d * self.base.n_heads as usize * hd, 400 + s),
                )
                .tensor_f32(
                    &p("ffn_gate_inp.weight"),
                    &[d as u64, self.n_expert as u64],
                    &lcg_f32(d * self.n_expert, 900 + s),
                )
                .tensor_raw(
                    &p("ffn_gate_exps.weight"),
                    &[d as u64, ff as u64, self.n_expert as u64],
                    dtype,
                    zero(&[d as u64, ff as u64, self.n_expert as u64]),
                )
                .tensor_raw(
                    &p("ffn_up_exps.weight"),
                    &[d as u64, ff as u64, self.n_expert as u64],
                    dtype,
                    zero(&[d as u64, ff as u64, self.n_expert as u64]),
                )
                .tensor_raw(
                    &p("ffn_down_exps.weight"),
                    &[ff as u64, d as u64, self.n_expert as u64],
                    dtype,
                    zero(&[ff as u64, d as u64, self.n_expert as u64]),
                );
            if self.qk_norm {
                b = b
                    .tensor_f32(&p("attn_q_norm.weight"), &[hd as u64], &norms(hd))
                    .tensor_f32(&p("attn_k_norm.weight"), &[hd as u64], &norms(hd));
            }
        }
        b
    }
}

/// Положительные веса норм: 1 + 0.5·[-1, 1).
fn norms(n: usize) -> Vec<f32> {
    lcg_f32(n, 7).iter().map(|v| 1.0 + 0.5 * v).collect()
}

/// Исходник поддельной `libamdhip64.so` (см. `hip_stub.c`).
///
/// Нужен, чтобы проверять HIP-путь без видеокарты: заглушка реализует
/// hipInit/hipMalloc/hipMemcpy/модули, а `hipModuleLaunchKernel` для ядра
/// `gemv_f32` честно считает `y = W·x`.
pub fn hip_stub_source() -> &'static str {
    include_str!("hip_stub.c")
}

/// Исходник поддельной `librocblas.so` (см. `rocblas_stub.c`).
///
/// Зачем: у rocBLAS своя библиотека и свой хэндл, и проверять их надо так же —
/// без карты. Заглушка считает `y = op(A)·x` на той же памяти, что HIP-заглушка
/// выдаёт за VRAM, поэтому паритет с CPU получается настоящим.
pub fn rocblas_stub_source() -> &'static str {
    include_str!("rocblas_stub.c")
}

/// Собрать `.so` из исходника через `gcc`. `None` — gcc нет или сборка не удалась.
///
/// Тесты на этом не падают: без компилятора C они просто пропускаются.
fn build_shared(tag: &str, source: &str) -> Option<std::path::PathBuf> {
    use std::io::Write as _;
    let tag = format!(
        "{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let dir = std::env::temp_dir();
    let src = dir.join(format!("fulcrum-{tag}.c"));
    let out = dir.join(format!("fulcrum-{tag}.so"));
    {
        let mut f = std::fs::File::create(&src).ok()?;
        f.write_all(source.as_bytes()).ok()?;
    }
    let status = std::process::Command::new("gcc")
        .args(["-shared", "-fPIC", "-O2", "-o"])
        .arg(&out)
        .arg(&src)
        .status()
        .ok()?;
    let _ = std::fs::remove_file(&src);
    if !status.success() {
        return None;
    }
    Some(out)
}

/// Собрать заглушку HIP в `.so`.
pub fn build_hip_stub() -> Option<std::path::PathBuf> {
    build_shared("hip-stub", hip_stub_source())
}

/// Собрать заглушку rocBLAS в `.so`.
pub fn build_rocblas_stub() -> Option<std::path::PathBuf> {
    build_shared("rocblas-stub", rocblas_stub_source())
}

impl Synth {
    /// Как `gguf()`, но все матрицы весов — Q4_K с ненулевыми значениями.
    /// Нужен паритетным тестам: на нулях ошибка проводки не видна.
    pub fn gguf_q4k(&self) -> GgufBuilder {
        let (d, ff, vocab) = (self.d_model, self.d_ff, self.n_vocab);
        let dh = d / self.n_heads;
        let norms = lcg_f32(d as usize, 7);
        let q = |n_out: u64, n_in: u64| q4k_bytes(n_out as usize, n_in as usize, n_out * 131 + n_in);

        let mut b = GgufBuilder::new()
            .llama_config(d, self.n_layers, self.n_heads, self.n_kv, ff, vocab, self.ctx)
            .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
            .meta(
                "tokenizer.ggml.tokens",
                MetaVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
            )
            .tensor_raw("token_embd.weight", &[d, vocab], DT_Q4_K, q(vocab, d))
            .tensor_f32("output_norm.weight", &[d], &norms);

        for i in 0..self.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            b = b
                .tensor_f32(&p("attn_norm.weight"), &[d], &norms)
                .tensor_f32(&p("ffn_norm.weight"), &[d], &norms)
                .tensor_raw(&p("attn_q.weight"), &[d, d], DT_Q4_K, q(d, d))
                .tensor_raw(&p("attn_k.weight"), &[d, self.n_kv * dh], DT_Q4_K, q(self.n_kv * dh, d))
                .tensor_raw(&p("attn_v.weight"), &[d, self.n_kv * dh], DT_Q4_K, q(self.n_kv * dh, d))
                .tensor_raw(&p("attn_output.weight"), &[d, d], DT_Q4_K, q(d, d))
                .tensor_raw(&p("ffn_gate.weight"), &[d, ff], DT_Q4_K, q(ff, d))
                .tensor_raw(&p("ffn_up.weight"), &[d, ff], DT_Q4_K, q(ff, d))
                .tensor_raw(&p("ffn_down.weight"), &[ff, d], DT_Q4_K, q(d, ff));
        }
        b
    }

    /// Как `gguf()`, но все матрицы весов — квантованные блоки `dtype`,
    /// заполненные нулями. Нужны только размеры строк: проверять на таких
    /// весах результаты бессмысленно, а вот «бэкенд не умеет этот формат» —
    /// самое то. Требование: `d_model` и `d_ff` кратны 256.
    pub fn gguf_quantized(&self, dtype: u32) -> GgufBuilder {
        let (d, ff, vocab) = (self.d_model, self.d_ff, self.n_vocab);
        assert_eq!(d % 256, 0, "d_model должен быть кратен 256");
        assert_eq!(ff % 256, 0, "d_ff должен быть кратен 256");
        let dh = d / self.n_heads;

        let norms = lcg_f32(d as usize, 7);
        let zero = |dims: &[u64]| vec![0u8; tensor_bytes(dtype, dims)];
        let mut b = GgufBuilder::new()
            .llama_config(d, self.n_layers, self.n_heads, self.n_kv, ff, vocab, self.ctx)
            .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
            .meta(
                "tokenizer.ggml.tokens",
                MetaVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
            )
            .tensor_raw("token_embd.weight", &[d, vocab], dtype, zero(&[d, vocab]))
            .tensor_f32("output_norm.weight", &[d], &norms);

        for i in 0..self.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            b = b
                .tensor_f32(&p("attn_norm.weight"), &[d], &norms)
                .tensor_f32(&p("ffn_norm.weight"), &[d], &norms)
                .tensor_raw(&p("attn_q.weight"), &[d, d], dtype, zero(&[d, d]))
                .tensor_raw(&p("attn_k.weight"), &[d, self.n_kv * dh], dtype, zero(&[d, self.n_kv * dh]))
                .tensor_raw(&p("attn_v.weight"), &[d, self.n_kv * dh], dtype, zero(&[d, self.n_kv * dh]))
                .tensor_raw(&p("attn_output.weight"), &[d, d], dtype, zero(&[d, d]))
                .tensor_raw(&p("ffn_gate.weight"), &[d, ff], dtype, zero(&[d, ff]))
                .tensor_raw(&p("ffn_up.weight"), &[d, ff], dtype, zero(&[d, ff]))
                .tensor_raw(&p("ffn_down.weight"), &[ff, d], dtype, zero(&[ff, d]));
        }
        b
    }
}

/// Байты матрицы `n_out × in_dim` в формате с int8-раскладкой.
///
/// Нужны, чтобы проверять квантованные ядра по форматам без настоящих моделей:
/// шкалы ставятся осмысленные (d = 0.01, sc = 1, min = 0), коды — из LCG.
/// Так значения получаются мелкими, но различимыми, и сумма по строке не
/// вырождается в ноль — иначе относительная ошибка ничего не значит.
///
/// Поддержаны ровно те форматы, для которых есть int8-ядро:
/// Q4_K (144 Б/256), Q5_K (176), Q6_K (210), IQ4_XS (136).
///
/// `dtype` — номер типа ggml (12 Q4_K, 13 Q5_K, 14 Q6_K, 23 IQ4_XS): сам
/// testkit не тянет за собой `fulcrum-gguf`, чтобы остаться без зависимостей.
pub fn quant_bytes(dtype: u32, n_out: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    assert_eq!(in_dim % 256, 0, "форматы K-квантов: in_dim кратен 256");
    let block_bytes = match dtype {
        12 => 144usize,
        13 => 176,
        14 => 210,
        23 => 136,
        other => panic!("quant_bytes: тип {other} не поддержан"),
    };
    let per_row = in_dim / 256;
    let mut out = Vec::with_capacity(n_out * per_row * block_bytes);
    for r in 0..n_out {
        for b in 0..per_row {
            let mut blk = vec![0u8; block_bytes];
            let mut s = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(((r as u64) << 40) ^ (b as u64));
            for byte in blk.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *byte = (s >> 33) as u8;
            }
            match dtype {
                12 => {
                    // d = 0.01, dmin = 0, sc первых четырёх подблоков = 1
                    blk[0..2].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                    blk[2..4].copy_from_slice(&f16_bits(0.0).to_le_bytes());
                    for v in blk[4..8].iter_mut() {
                        *v = 1;
                    }
                }
                13 => {
                    blk[0..2].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                    blk[2..4].copy_from_slice(&f16_bits(0.0).to_le_bytes());
                    for v in blk[4..8].iter_mut() {
                        *v = 1;
                    }
                }
                14 => {
                    // 16 шкал подблоков = 1, d = 0.01 (в конце блока)
                    for v in blk[192..208].iter_mut() {
                        *v = 1;
                    }
                    blk[208..210].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                }
                23 => {
                    // d = 0.01, шкала подблока = 33 → 6-битка 33, то есть d·1
                    blk[0..2].copy_from_slice(&f16_bits(0.01).to_le_bytes());
                    blk[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes()); // старшие 2 бита = 2
                    for v in blk[4..8].iter_mut() {
                        *v = 0x11; // младшие 4 бита = 1
                    }
                }
                _ => unreachable!(),
            }
            out.extend_from_slice(&blk);
        }
    }
    out
}

/// Байты Q4_K-матрицы `n_out × n_in` с **ненулевыми** конечными значениями.
///
/// Схема блока ggml (144 Б): `d: f16`, `dmin: f16`, `scales[12]`, `qs[128]`.
/// Ставим `d = 0.01`, `dmin = 0`, первые четыре 6-битных скейла = 1, нибблы
/// `qs` — из LCG. Значения получаются ~0.01·q (q ≤ 15): маленькие, но
/// различимые — этого достаточно, чтобы паритетный тест ловил сдвиг строки,
/// перепутанные размеры и ошибки кэша VRAM.
pub fn q4k_bytes(n_out: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    assert_eq!(in_dim % 256, 0, "Q4_K: in_dim кратен 256");
    let blocks_per_row = in_dim / 256;
    let mut out = Vec::with_capacity(n_out * blocks_per_row * 144);
    for r in 0..n_out {
        for b in 0..blocks_per_row {
            let mut block = [0u8; 144];
            block[0..2].copy_from_slice(&f16_bits(0.01).to_le_bytes());
            block[2..4].copy_from_slice(&f16_bits(0.0).to_le_bytes());
            // скейлы: sc = 1 для первых четырёх подблоков, min = 0
            block[4] = 1;
            block[5] = 1;
            block[6] = 1;
            block[7] = 1;
            let mut s = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((r as u64) << 32 ^ (b as u64));
            for q in &mut block[16..144] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *q = (s >> 33) as u8;
            }
            out.extend_from_slice(&block);
        }
    }
    out
}
