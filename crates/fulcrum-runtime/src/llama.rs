//! Llama-подобный форвард по весам из GGUF (E3-г).
//!
//! Реальные модели лежат в k-квантах: файл читается целиком в память,
//! а GEMV деквантует блок в стек-буфер и сразу умножает — f32-копии
//! матриц не нужны (TinyLlama 1.1B в IQ2/Q2_Q4 весит ~322 МБ).
//!
//! Архитектура: embedding → N × [rms_norm → q/k/v (GQA) → RoPE → attention
//! с KV-cache → out-proj → residual → rms_norm → SwiGLU-FFN → residual]
//! → rms_norm → lm_head.

use fulcrum_gguf::{DType, GgufFile, Value};
use fulcrum_kernels::quant::{copy_f32, dequant_bf16, dequant_f16};

use crate::backend::{dequant_row, Backend, CpuBackend, Gemv};

#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub n_vocab: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub ctx: usize,
    pub eps: f32,
    pub rope_dim: usize,
    pub rope_base: f32,
}

impl LlamaConfig {
    pub fn d_head(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Конфиг из `*.attention.*`/`*.embedding_length` и таблицы тензоров.
    pub fn from_gguf(g: &GgufFile) -> Result<LlamaConfig, String> {
        let arch = g
            .str_meta("general.architecture")
            .ok_or_else(|| "в GGUF нет general.architecture".to_string())?;
        if arch != "llama" {
            return Err(format!("архитектура «{arch}» пока не поддерживается (нужна llama)"));
        }
        let get = |k: &str| -> Option<u64> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(Value::U32(v)) => Some(*v as u64),
                Some(Value::U64(v)) => Some(*v),
                Some(Value::I32(v)) if *v > 0 => Some(*v as u64),
                _ => None,
            }
        };
        let getf = |k: &str| -> Option<f32> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(Value::F32(v)) => Some(*v),
                Some(Value::F64(v)) => Some(*v as f32),
                _ => None,
            }
        };

        let d_model = get("embedding_length").ok_or("нет embedding_length")? as usize;
        let n_heads = get("attention.head_count").ok_or("нет attention.head_count")? as usize;
        let n_layers = get("block_count").ok_or("нет block_count")? as usize;
        let n_kv_heads = get("attention.head_count_kv").unwrap_or(n_heads as u64) as usize;
        let ctx = get("context_length").unwrap_or(2048) as usize;
        let eps = getf("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_base = getf("rope.freq_base").unwrap_or(10000.0);

        // словарь берём из формы токен-эмбеддинга: [d_model, n_vocab]
        let embd = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or("нет token_embd.weight")?;
        let n_vocab = *embd.dims.get(1).ok_or("token_embd.weight без dims[1]")? as usize;
        let d_ff = get("feed_forward_length").ok_or("нет feed_forward_length")? as usize;
        let d_head = d_model / n_heads;
        let rope_dim = get("rope.dimension_count").map(|v| v as usize).unwrap_or(d_head);

        Ok(LlamaConfig {
            n_vocab,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            d_ff,
            ctx,
            eps,
            rope_dim,
            rope_base,
        })
    }
}

/// Матрица из GGUF: `out_dim` строк по `in_dim` элементов.
#[derive(Debug, Clone)]
pub struct Weight {
    pub name: String,
    pub dtype: DType,
    pub in_dim: usize,
    pub out_dim: usize,
    pub row_bytes: usize,
    /// Смещение от начала файла.
    pub abs_offset: usize,
}

impl Weight {
    /// Сколько байт занимают все строки матрицы в файле.
    pub fn nbytes(&self) -> usize {
        self.row_bytes * self.out_dim
    }
}

fn find_tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a fulcrum_gguf::TensorInfo, String> {
    g.tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| format!("в модели нет тензора {name}"))
}

fn load_weight(g: &GgufFile, name: &str) -> Result<Weight, String> {
    let t = find_tensor(g, name)?;
    let dtype = t
        .dtype_enum()
        .ok_or_else(|| format!("{name}: неизвестный dtype {}", t.dtype))?;
    let in_dim = *t.dims.first().ok_or_else(|| format!("{name}: пустые dims"))? as usize;
    let out_dim: usize = t.dims.iter().skip(1).product::<u64>() as usize;
    let out_dim = if out_dim == 0 { 1 } else { out_dim };
    let row_bytes = dtype
        .row_bytes(in_dim as u64)
        .ok_or_else(|| format!("{name}: размер строки не считается (dtype {})", dtype.name()))?;
    let abs_offset = g.data_offset + t.offset;
    Ok(Weight {
        name: name.to_string(),
        dtype,
        in_dim,
        out_dim,
        row_bytes: row_bytes as usize,
        abs_offset: abs_offset as usize,
    })
}

fn load_f32(g: &GgufFile, data: &[u8], name: &str) -> Result<Vec<f32>, String> {
    let t = find_tensor(g, name)?;
    let total: usize = t.numel() as usize;
    let nbytes = t
        .nbytes()
        .ok_or_else(|| format!("{name}: неизвестный размер"))? as usize;
    let start = (g.data_offset + t.offset) as usize;
    let mut out = vec![0f32; total];
    match t.dtype_enum() {
        Some(DType::F32) => copy_f32(&data[start..start + nbytes], &mut out),
        Some(DType::F16) => dequant_f16(&data[start..start + nbytes], &mut out),
        Some(DType::BF16) => dequant_bf16(&data[start..start + nbytes], &mut out),
        other => return Err(format!("{name}: ожидался f32/f16, а тут {other:?}")),
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct LlamaLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wo: Weight,
    pub w_gate: Weight,
    pub w_up: Weight,
    pub w_down: Weight,
}

pub struct LlamaModel {
    pub cfg: LlamaConfig,
    pub layers: Vec<LlamaLayer>,
    pub tok_embd: Weight,
    pub output: Weight,
    pub output_tied: bool,
    pub output_norm: Vec<f32>,
    /// Весь файл модели в памяти: GEMV читает квантованные строки напрямую.
    data: Vec<u8>,
    // KV-cache: [n_layers][ctx][n_kv_heads*d_head]
    k: Vec<f32>,
    v: Vec<f32>,
    pub pos: usize,
    /// Чем считаем GEMV: CPU-эталон или HIP (E4).
    backend: Box<dyn Backend>,
}

impl LlamaModel {
    /// Загрузить модель на CPU-эталоне (поведение E3-г без изменений).
    pub fn load(path: &std::path::Path) -> Result<LlamaModel, String> {
        Self::load_with_backend(path, Box::new(CpuBackend::default()))
    }

    /// Загрузить модель на выбранном бэкенде.
    ///
    /// Совместимость проверяется сразу: если бэкенд не умеет формат хотя бы
    /// одного веса, возвращается ошибка с именем тензора — а не NaN на 30-й
    /// секунде генерации.
    pub fn load_with_backend(
        path: &std::path::Path,
        backend: Box<dyn Backend>,
    ) -> Result<LlamaModel, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let g = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_gguf_with_backend(&g, data, backend)
    }

    pub fn from_gguf(g: &GgufFile, data: Vec<u8>) -> Result<LlamaModel, String> {
        Self::from_gguf_with_backend(g, data, Box::new(CpuBackend::default()))
    }

    pub fn from_gguf_with_backend(
        g: &GgufFile,
        data: Vec<u8>,
        backend: Box<dyn Backend>,
    ) -> Result<LlamaModel, String> {
        let cfg = LlamaConfig::from_gguf(g)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(LlamaLayer {
                attn_norm: load_f32(g, &data, &p("attn_norm.weight"))?,
                ffn_norm: load_f32(g, &data, &p("ffn_norm.weight"))?,
                wq: load_weight(g, &p("attn_q.weight"))?,
                wk: load_weight(g, &p("attn_k.weight"))?,
                wv: load_weight(g, &p("attn_v.weight"))?,
                wo: load_weight(g, &p("attn_output.weight"))?,
                w_gate: load_weight(g, &p("ffn_gate.weight"))?,
                w_up: load_weight(g, &p("ffn_up.weight"))?,
                w_down: load_weight(g, &p("ffn_down.weight"))?,
            });
        }
        let tok_embd = load_weight(g, "token_embd.weight")?;
        let output = if g.tensors.iter().any(|t| t.name == "output.weight") {
            load_weight(g, "output.weight")?
        } else {
            tok_embd.clone()
        };
        let output_tied = output.name == tok_embd.name;
        let output_norm = load_f32(g, &data, "output_norm.weight")?;

        // Совместимость «бэкенд × форматы» — проверяем до первого токена.
        let all = layers
            .iter()
            .flat_map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down])
            .chain([&tok_embd, &output]);
        for w in all {
            if !backend.supports(w.dtype) {
                return Err(format!(
                    "бэкенд «{}» не умеет формат {} (тензор {}); запустите с --backend cpu",
                    backend.name(),
                    w.dtype.name(),
                    w.name
                ));
            }
        }

        let kv_len = cfg.n_layers * cfg.ctx * cfg.n_kv_heads * cfg.d_head();
        Ok(LlamaModel {
            backend,
            layers,
            tok_embd,
            output,
            output_tied,
            output_norm,
            k: vec![0.0; kv_len],
            v: vec![0.0; kv_len],
            pos: 0,
            cfg,
            data,
        })
    }

    pub fn vocab(&self) -> usize {
        self.cfg.n_vocab
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.k.iter_mut().for_each(|x| *x = 0.0);
        self.v.iter_mut().for_each(|x| *x = 0.0);
    }

    /// Имя бэкенда: `cpu` или `hip`.
    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Сколько байт весов сейчас в памяти устройства (CPU — 0).
    pub fn vram_used(&self) -> usize {
        self.backend.vram_used()
    }

    /// Сколько потоков считает GEMV (0 — GPU).
    pub fn threads(&self) -> usize {
        self.backend.threads()
    }

    /// y = W · x. Работу делает бэкенд; сюда ошибки попадать не должны
    /// (форматы проверены при загрузке), но если попали — честный NaN.
    fn gemv(&self, w: &Weight, x: &[f32], y: &mut [f32]) {
        let start = w.abs_offset;
        let rows = &self.data[start..start + w.nbytes()];
        let g = Gemv {
            name: &w.name,
            dtype: w.dtype,
            rows,
            row_bytes: w.row_bytes,
            n_out: w.out_dim,
            x,
        };
        if let Err(e) = self.backend.gemv(&g, y) {
            eprintln!("gemv: {e}");
            for v in y.iter_mut().take(w.out_dim) {
                *v = f32::NAN;
            }
        }
    }

    /// Строка эмбеддингов токена.
    fn embed_row(&mut self, token: u32, out: &mut [f32]) {
        let start = self.tok_embd.abs_offset + token as usize * self.tok_embd.row_bytes;
        let row = &self.data[start..start + self.tok_embd.row_bytes];
        if dequant_row(self.tok_embd.dtype, row, out).is_err() {
            out.iter_mut().for_each(|v| *v = f32::NAN);
        }
    }

    /// Один токен в позиции `pos`: полный прямой проход, возвращает логиты.
    pub fn forward(&mut self, token: u32, pos: usize) -> Vec<f32> {
        let cfg = self.cfg.clone();
        let d = cfg.d_model;
        let dh = cfg.d_head();
        let n_kv = cfg.n_kv_heads;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let mut x = vec![0f32; d];
        self.embed_row(token, &mut x);

        let mut h = vec![0f32; d];
        let mut q = vec![0f32; d];
        let mut k = vec![0f32; n_kv * dh];
        let mut v = vec![0f32; n_kv * dh];
        let mut attn = vec![0f32; d];
        let mut proj = vec![0f32; d];
        let mut gate = vec![0f32; cfg.d_ff];
        let mut up = vec![0f32; cfg.d_ff];
        let mut act = vec![0f32; cfg.d_ff];
        let mut down = vec![0f32; d];
        let mut scores = vec![0f32; pos + 1];
        let mut logits = vec![0f32; cfg.n_vocab];

        for li in 0..cfg.n_layers {
            let layer = &self.layers[li];

            rms_norm(&x, &layer.attn_norm, cfg.eps, &mut h);
            self.gemv(&layer.wq, &h, &mut q);
            self.gemv(&layer.wk, &h, &mut k);
            self.gemv(&layer.wv, &h, &mut v);

            rope(&mut q, cfg.n_heads, dh, cfg.rope_dim, pos, cfg.rope_base);
            rope(&mut k, n_kv, dh, cfg.rope_dim, pos, cfg.rope_base);

            // KV-cache: [n_layers][ctx][n_kv_heads*d_head]
            let base = li * cfg.ctx * n_kv * dh + pos * n_kv * dh;
            self.k[base..base + n_kv * dh].copy_from_slice(&k);
            self.v[base..base + n_kv * dh].copy_from_slice(&v);

            attn.iter_mut().for_each(|z| *z = 0.0);
            for head in 0..cfg.n_heads {
                let kvh = head / group;
                let qoff = head * dh;
                let scale = 1.0 / (dh as f32).sqrt();
                for t in 0..=pos {
                    let koff = li * cfg.ctx * n_kv * dh + t * n_kv * dh + kvh * dh;
                    let mut s = 0f32;
                    for i in 0..dh {
                        s += q[qoff + i] * self.k[koff + i];
                    }
                    scores[t] = s * scale;
                }
                softmax(&mut scores[..=pos]);
                for i in 0..dh {
                    let mut acc = 0f32;
                    for t in 0..=pos {
                        let voff = li * cfg.ctx * n_kv * dh + t * n_kv * dh + kvh * dh;
                        acc += scores[t] * self.v[voff + i];
                    }
                    attn[qoff + i] = acc;
                }
            }

            self.gemv(&layer.wo, &attn, &mut proj);
            for i in 0..d {
                x[i] += proj[i];
            }

            rms_norm(&x, &layer.ffn_norm, cfg.eps, &mut h);
            self.gemv(&layer.w_gate, &h, &mut gate);
            self.gemv(&layer.w_up, &h, &mut up);
            for i in 0..cfg.d_ff {
                let g = gate[i];
                act[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            self.gemv(&layer.w_down, &act, &mut down);
            for i in 0..d {
                x[i] += down[i];
            }
        }

        rms_norm(&x, &self.output_norm, cfg.eps, &mut h);
        self.gemv(&self.output, &h, &mut logits);
        self.pos = pos + 1;
        logits
    }

    /// Полный прогон промпта (без сэмплинга) — логиты последнего токена.
    pub fn eval_tokens(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.reset();
        let mut logits = Vec::new();
        for (i, &t) in tokens.iter().enumerate() {
            logits = self.forward(t, i);
        }
        logits
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

/// Llama-RoPE: соседние пары (2i, 2i+1) внутри головы —
/// `GGML_ROPE_TYPE_NORMAL`, `rotate_pairs(n_dims, 1, ...)` в llama.cpp.
fn rope(x: &mut [f32], n_heads: usize, dh: usize, rope_dim: usize, pos: usize, base: f32) {
    for h in 0..n_heads {
        let off = h * dh;
        let mut theta = pos as f32;
        let theta_scale = base.powf(-2.0 / rope_dim as f32);
        let mut i = 0;
        while i + 1 < rope_dim {
            let (s, c) = theta.sin_cos();
            let a = x[off + i];
            let b = x[off + i + 1];
            x[off + i] = a * c - b * s;
            x[off + i + 1] = a * s + b * c;
            theta *= theta_scale;
            i += 2;
        }
    }
}

fn softmax(xs: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in xs.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0f32;
    for v in xs.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in xs.iter_mut() {
            *v /= sum;
        }
    }
}

/// Greedy: индекс максимума (первый при равенстве).
pub fn argmax(xs: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

/// Сэмплинг по температуре + top-k (детерминированный LCG).
pub fn sample(logits: &[f32], temp: f32, top_k: usize, seed: &mut u64) -> u32 {
    if temp <= 0.0 {
        return argmax(logits);
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(top_k.max(1).min(idx.len()));

    let max = logits[idx[0]];
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - max) / temp).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let r = ((*seed >> 40) as f32) / (1u64 << 24) as f32;

    let mut acc = 0f32;
    for (k, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return idx[k] as u32;
        }
    }
    idx[idx.len() - 1] as u32
}
