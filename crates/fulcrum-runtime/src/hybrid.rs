//! Гибридное внимание Qwen3.5 MoE (`qwen35moe`) — граф целиком.
//!
//! Устройство взято из llama.cpp (`src/models/qwen35moe.cpp`,
//! `llama-model.cpp`), а не угадано по именам тензоров:
//!
//! * 40 блоков ствола: 30 с **линейным вниманием** (gated delta net, состояние
//!   вместо KV) и 10 с полным, каждый 4-й; плюс 1 блок MTP в хвосте файла;
//! * у полного внимания проекция Q выдаёт сразу **q и гейт** (`[2·n_head·head]`),
//!   per-head RMS-нормы q и k, IMRoPE по `rope.dimension_count`
//!   (32 из 128: `partial_rotary_factor 0.25`) и `attn ⊙ sigmoid(gate)` на
//!   выходе. Для текста IMRoPE сводится к NeoX: секции `[11,11,10,0]` задают
//!   только ось позиции, а она у текста одна (`ggml_mrope_cache_init` считает
//!   одинаковую `theta` для всех секций, пары — те же `(i, i+n/2)`);
//! * у линейного — `attn_qkv` (q + k + v одним куском), отдельный `attn_gate`
//!   (это z), несвёрнутые `ssm_alpha`/`ssm_beta`, свёртка ядром 4, L2-нормы,
//!   delta-правило и gated RMS-норма (математика — `crate::deltanet`);
//! * FFN — 256 экспертов top-8 плюс **общий эксперт** под скалярным
//!   sigmoid-гейтом; считается от `post_attention_norm` — `ffn_norm` в файле нет.
//!
//! Почему отдельный граф, а не ветка в `llama.rs`: у слоёв другое число
//! тензоров и другой смысл `attn_q`, поэтому «одна формула на всё» тут
//! означала бы ветвления в каждом втором выражении.

use std::sync::Arc;

use crate::backend::{Backend, Gemv, GemvJob};
use crate::deltanet::{self, DeltaCfg, DeltaState, DeltaWeights};
use crate::llama::{self, ModelData, Weight};

/// Разобранная шапка гибрида.
#[derive(Debug, Clone)]
pub struct HybridConfig {
    pub arch: String,
    pub d: usize,
    pub n_layers: usize,
    /// Блоки MTP в хвосте файла (`nextn_predict_layers`).
    pub n_mtp: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub ctx: usize,
    pub vocab: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub d_ff_exp: usize,
    pub d_ff_shexp: usize,
    /// `expert_weights_scale` из шапки (llama.cpp умножает на него веса top-k
    /// **после** нормировки). У qwen3.5 там 1.0, но читаем, а не предполагаем.
    pub expert_weights_scale: f32,
    /// «Полное внимание каждый N-й слой».
    pub interval: usize,
    /// `<arch>.attention.recurrent_layers` из шапки: llama.cpp читает этот
    /// массив **до** формулы «каждый N-й» (`load_arch_hparams` в
    /// `qwen35moe.cpp`). У обычного Qwen3.5 он совпадает с формулой, но если
    /// квант собран с другим `layer_types`, верить надо массиву: иначе
    /// состояния линейных слоёв разъедутся по номерам.
    pub recurrent: Option<Vec<bool>>,
    pub delta: DeltaCfg,
}

impl HybridConfig {
    pub fn from_gguf(g: &fulcrum_gguf::GgufFile) -> Result<Self, String> {
        use fulcrum_gguf::Value;
        let arch = g
            .str_meta("general.architecture")
            .ok_or("в GGUF нет general.architecture")?
            .to_string();
        let num = |k: &str| -> Option<u64> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(Value::U32(v)) => Some(*v as u64),
                Some(Value::U64(v)) => Some(*v),
                Some(Value::I32(v)) if *v > 0 => Some(*v as u64),
                _ => None,
            }
        };
        let f32m = |k: &str| -> Option<f32> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(Value::F32(v)) => Some(*v),
                Some(Value::F64(v)) => Some(*v as f32),
                _ => None,
            }
        };
        // Числовой параметр, который в GGUF бывает и массивом на слой
        // (`expert_feed_forward_length` у qwen3.5moe — `get_key_or_arr` в
        // llama.cpp). Раньше массив молча читался как 0, и MoE считался с
        // нулевой шириной.
        let num_any = |k: &str| -> Option<u64> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(Value::Array(a)) => a.iter().find_map(|v| match v {
                    Value::U32(v) => Some(*v as u64),
                    Value::U64(v) => Some(*v),
                    Value::I32(v) if *v > 0 => Some(*v as u64),
                    _ => None,
                }),
                _ => num(k),
            }
        };
        // `attention.recurrent_layers`: массив bool на слой.
        let recurrent = match g.metadata.get(&format!("{arch}.attention.recurrent_layers")) {
            Some(Value::Array(a)) => Some(
                a.iter()
                    .map(|v| match v {
                        Value::Bool(b) => *b,
                        Value::U8(v) => *v != 0,
                        Value::I8(v) => *v != 0,
                        Value::U16(v) => *v != 0,
                        Value::I16(v) => *v != 0,
                        Value::U32(v) => *v != 0,
                        Value::I32(v) => *v != 0,
                        _ => false,
                    })
                    .collect::<Vec<bool>>(),
            ),
            _ => None,
        };
        let need = |k: &str| -> Result<usize, String> {
            num(k)
                .map(|v| v as usize)
                .ok_or_else(|| format!("нет {arch}.{k}"))
        };

        let d = need("embedding_length")?;
        let n_layers_all = need("block_count")?;
        let n_mtp = num("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = n_layers_all.saturating_sub(n_mtp);
        let n_heads = need("attention.head_count")?;
        let n_kv = num("attention.head_count_kv").unwrap_or(n_heads as u64) as usize;
        let head_dim = num("attention.key_length").unwrap_or((d / n_heads) as u64) as usize;
        let rope_dim = num("rope.dimension_count").unwrap_or(head_dim as u64) as usize;

        let n_k = need("ssm.group_count")?;
        let n_v = need("ssm.time_step_rank")?;
        let head_k = num("ssm.state_size").unwrap_or(128) as usize;
        let inner = need("ssm.inner_size")?;

        Ok(Self {
            delta: DeltaCfg {
                d_conv: need("ssm.conv_kernel")?,
                n_k,
                n_v,
                head_k,
                head_v: inner / n_v.max(1),
            },
            d,
            n_layers,
            n_mtp,
            n_heads,
            n_kv,
            head_dim,
            rope_dim,
            rope_base: f32m("rope.freq_base").unwrap_or(10_000.0),
            eps: f32m("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            ctx: num("context_length").unwrap_or(4096) as usize,
            vocab: num("vocab_size").unwrap_or(0) as usize,
            n_expert: num("expert_count").unwrap_or(0) as usize,
            n_used: num("expert_used_count").unwrap_or(0) as usize,
            d_ff_exp: num_any("expert_feed_forward_length").unwrap_or(0) as usize,
            d_ff_shexp: num_any("expert_shared_feed_forward_length").unwrap_or(0) as usize,
            expert_weights_scale: f32m("expert_weights_scale").unwrap_or(1.0),
            interval: num("full_attention_interval").unwrap_or(4) as usize,
            recurrent,
            arch,
        })
    }

    /// Слой с линейным вниманием? MTP-блоки сюда не входят: они всегда полные.
    ///
    /// Порядок как в llama.cpp: сначала массив `attention.recurrent_layers` из
    /// шапки, и только если его нет — формула `(il + 1) % interval != 0`.
    pub fn is_linear(&self, il: usize) -> bool {
        is_linear_at(self.recurrent.as_deref(), self.interval, self.n_layers, il)
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv * self.head_dim
    }
}

/// Выбор типа слоя — ровно как `llama_model_qwen35moe::load_arch_hparams`:
/// массив `attention.recurrent_layers` (если он есть) главнее формулы.
fn is_linear_at(recurrent: Option<&[bool]>, interval: usize, n_layers: usize, il: usize) -> bool {
    if il >= n_layers {
        return false;
    }
    match recurrent {
        Some(v) if il < v.len() => v[il],
        _ => (il + 1) % interval.max(1) != 0,
    }
}

pub enum Attn {
    Linear(LinearAttn),
    Full(FullAttn),
}

pub struct LinearAttn {
    pub wqkv: Weight,
    pub wgate: Weight,
    pub wbeta: Weight,
    pub walpha: Weight,
    pub wout: Weight,
    pub w: DeltaWeights,
}

pub struct FullAttn {
    /// q и гейт одной матрицей: `[d, 2·q_dim]`.
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wout: Weight,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct MoeWeights {
    pub gate_inp: Weight,
    pub gate: Weight,
    pub up: Weight,
    pub down: Weight,
    /// Общий эксперт: скалярный гейт `[d]`, затем SwiGLU.
    pub shexp_gate_inp: Option<Vec<f32>>,
    pub shexp_gate: Option<Weight>,
    pub shexp_up: Option<Weight>,
    pub shexp_down: Option<Weight>,
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub attn: Attn,
    pub moe: MoeWeights,
}

/// Блок MTP: `concat(enorm(emb), hnorm(h))` → `eh_proj` → полный блок → голова.
pub struct MtpBlock {
    pub eh_proj: Weight,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub head_norm: Vec<f32>,
    pub layer: Layer,
}

/// Всё, что меняется от токена к токену.
pub struct HybridState {
    /// KV только у слоёв с полным вниманием: `[n_full][ctx][n_kv·head]`.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Состояние линейных слоёв (свёртка + матрица S).
    pub delta: Vec<DeltaState>,
    pub pos: usize,
}

pub struct HybridModel {
    pub cfg: HybridConfig,
    pub layers: Vec<Layer>,
    pub mtp: Option<MtpBlock>,
    pub tok_embd: Weight,
    pub output: Weight,
    pub output_norm: Vec<f32>,
    /// Полный размер тензоров модели в байтах (для плана VRAM).
    pub model_bytes: u64,
    pub state: HybridState,
    /// Внимание и KV-кэш живут на устройстве (`kv_init` вернул `Ok`). Тогда
    /// `state.k`/`state.v` пустые: держать ту же копию на хосте незачем.
    pub gpu_attn: bool,
    data: Arc<ModelData>,
    backend: Box<dyn Backend>,
}

/// Где живёт KV-кэш полного внимания и, значит, где считается само внимание.
enum KvStore<'a> {
    /// Как было: f32 на хосте, внимание — циклом по позициям.
    Host {
        k: &'a mut [f32],
        v: &'a mut [f32],
    },
    /// В VRAM: одна строка за токен уезжает на карту, остальное там же.
    Dev { backend: &'a dyn Backend, layer: usize },
}

/// Только чтение: данные файла и бэкенд. Отдельный тип нужен, чтобы можно было
/// одновременно держать веса (`&self.layers`) и править состояние
/// (`&mut self.state`) — у полей заимствование независимое.
struct Ctx<'a> {
    data: &'a [u8],
    backend: &'a dyn Backend,
}

impl Ctx<'_> {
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
            y.iter_mut().take(w.out_dim).for_each(|v| *v = f32::NAN);
        }
    }

    /// Задание на один GEMV для пакета.
    fn job<'a>(&'a self, w: &'a Weight, x: &'a [f32], y: &'a mut [f32]) -> GemvJob<'a> {
        let start = w.abs_offset;
        let rows = &self.data[start..start + w.nbytes()];
        GemvJob::new(
            Gemv {
                name: &w.name,
                dtype: w.dtype,
                rows,
                row_bytes: w.row_bytes,
                n_out: w.out_dim,
                x,
            },
            y,
        )
    }

    /// Пакет GEMV одним запуском ядра (на GPU). Ошибка — NaN, как и у [`Self::gemv`].
    fn gemv_batch(&self, mut jobs: Vec<GemvJob<'_>>) {
        if let Err(e) = self.backend.gemv_many(&mut jobs) {
            eprintln!("gemv (пакет): {e}");
            for j in jobs.iter_mut() {
                let n = j.g.n_out.min(j.y.len());
                j.y[..n].iter_mut().for_each(|v| *v = f32::NAN);
            }
        }
    }
}

fn rms(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0f32;
    for v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len().max(1) as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w.get(i).copied().unwrap_or(1.0);
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Длина вектора — только для `FULCRUM_TRACE`.
fn l2(v: &[f32]) -> f32 {
    v.iter().map(|a| a * a).sum::<f32>().sqrt()
}

/// Сумма всех значений — то же число, что `llama-eval-callback` печатает
/// строкой `sum = …` для каждого узла графа. По нему мы сверяем слой со слоем.
fn sum(v: &[f32]) -> f32 {
    v.iter().sum::<f32>()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax(xs: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in xs.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0f32;
    for v in xs.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in xs.iter_mut() {
            *v /= sum;
        }
    }
}

fn top_k(p: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k.min(p.len()));
    let w: Vec<f32> = idx.iter().map(|&i| p[i]).collect();
    (idx, w)
}

/// Веса выбранных экспертов — как в `llm_graph_context::build_moe_ffn`
/// (`norm_w=true`): softmax по всем экспертам → top-k → **деление на сумму
/// top-k** (кламп `6.103515625e-5`, чтобы не делить на ноль) → `expert_weights_scale`.
///
/// Без этого шага MoE-ветка тише ровно в `1/Σp` раз в каждом слое: сумма
/// вероятностей top-8 из 256 — это не единица, а доли. Модель тогда «работает»,
/// но отвечает мусором (по `ppl` — как будто предсказывает случайный токен).
fn top_k_weights(p: &[f32], k: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let (idx, mut w) = top_k(p, k);
    let sum = w.iter().sum::<f32>().max(6.103_515_625e-5);
    // 0.0 в шапке у llama.cpp значит «масштаба нет» (`w_scale != 0 && != 1`).
    let ws = if scale == 0.0 { 1.0 } else { scale };
    for v in w.iter_mut() {
        *v = *v / sum * ws;
    }
    (idx, w)
}

fn embed_row(w: &Weight, data: &[u8], token: u32, out: &mut [f32]) {
    let start = w.abs_offset + token as usize * w.row_bytes;
    if start + w.row_bytes > data.len() {
        out.iter_mut().for_each(|v| *v = f32::NAN);
        return;
    }
    let row = &data[start..start + w.row_bytes];
    if crate::backend::dequant_row(w.dtype, row, out).is_err() {
        out.iter_mut().for_each(|v| *v = f32::NAN);
    }
}

/// Полное внимание: q+гейт одной матрицей, per-head нормы, IMRoPE, гейт.
#[allow(clippy::too_many_arguments)]
fn full_attn(
    cfg: &HybridConfig,
    ctx: &Ctx<'_>,
    f: &FullAttn,
    h: &[f32],
    pos: usize,
    kvs: KvStore<'_>,
) -> Vec<f32> {
    let d = cfg.d;
    let dh = cfg.head_dim;
    let qdim = cfg.q_dim();
    let kv = cfg.kv_dim();

    let mut qg = vec![0f32; qdim * 2];
    let mut k = vec![0f32; kv];
    let mut v = vec![0f32; kv];
    // QKV читают один `h`: один запуск вместо трёх (n_out у них разный — это ок).
    ctx.gemv_batch(vec![
        ctx.job(&f.wq, h, &mut qg),
        ctx.job(&f.wk, h, &mut k),
        ctx.job(&f.wv, h, &mut v),
    ]);

    // q и гейт идут парами по головам: [q_head0, gate_head0, q_head1, …]
    let mut q = vec![0f32; qdim];
    let mut gate = vec![0f32; qdim];
    for hd in 0..cfg.n_heads {
        q[hd * dh..(hd + 1) * dh].copy_from_slice(&qg[hd * 2 * dh..hd * 2 * dh + dh]);
        gate[hd * dh..(hd + 1) * dh].copy_from_slice(&qg[hd * 2 * dh + dh..(hd + 1) * 2 * dh]);
    }

    llama::head_rms_norm(&mut q, &f.q_norm, cfg.n_heads, dh, cfg.eps);
    llama::head_rms_norm(&mut k, &f.k_norm, cfg.n_kv, dh, cfg.eps);
    // Для текста все оси MRoPE одинаковы, поэтому interleaved-MRoPE с секциями
    // [11,11,10,0] — это обычный NeoX по `rope_dim` из `head_dim`.
    llama::rope_neox(&mut q, cfg.n_heads, dh, cfg.rope_dim, pos, cfg.rope_base);
    llama::rope_neox(&mut k, cfg.n_kv, dh, cfg.rope_dim, pos, cfg.rope_base);

    let group = (cfg.n_heads / cfg.n_kv.max(1)).max(1);
    let scale = 1.0 / (dh as f32).sqrt();
    let mut out = vec![0f32; qdim];

    match kvs {
        // KV на хосте: строка в кэш, затем цикл по позициям — как было.
        KvStore::Host { k: kcache, v: vcache } => {
            let base = pos * kv;
            kcache[base..base + kv].copy_from_slice(&k);
            vcache[base..base + kv].copy_from_slice(&v);
            let mut scores = vec![0f32; pos + 1];
            for hd in 0..cfg.n_heads {
                let kvh = hd / group;
                let qoff = hd * dh;
                for (t, score) in scores.iter_mut().enumerate() {
                    let koff = t * kv + kvh * dh;
                    let mut acc = 0f32;
                    for i in 0..dh {
                        acc += q[qoff + i] * kcache[koff + i];
                    }
                    *score = acc * scale;
                }
                softmax(&mut scores);
                for i in 0..dh {
                    let mut acc = 0f32;
                    for (t, score) in scores.iter().enumerate() {
                        acc += score * vcache[t * kv + kvh * dh + i];
                    }
                    out[qoff + i] = acc;
                }
            }
        }
        // KV в VRAM: одна строка за токен на карту, дальше всё там же.
        KvStore::Dev { backend, layer } => {
            if let Err(e) = backend.kv_append(layer, pos, &k, &v) {
                eprintln!("KV (запись): {e}");
            }
            if let Err(e) = backend.attn_decode(
                layer,
                &q,
                cfg.n_heads,
                cfg.n_kv,
                dh,
                pos + 1,
                scale,
                &mut out,
            ) {
                eprintln!("внимание на карте: {e}");
                out.iter_mut().for_each(|v| *v = f32::NAN);
            }
        }
    }

    // Гейт внимания — по головам, на хосте: это одна сигмоида на значение.
    for i in 0..qdim {
        out[i] *= sigmoid(gate[i]);
    }

    let mut y = vec![0f32; d];
    ctx.gemv(&f.wout, &out, &mut y);
    y
}

/// Линейное внимание: `attn_qkv` (q+k+v), `attn_gate` (z), alpha/beta отдельно.
fn linear_attn(
    cfg: &HybridConfig,
    ctx: &Ctx<'_>,
    l: &LinearAttn,
    h: &[f32],
    state: &mut DeltaState,
) -> Vec<f32> {
    let dc = &cfg.delta;
    let mut qkv = vec![0f32; dc.conv_dim()];
    let mut z = vec![0f32; dc.value_dim()];
    let mut beta = vec![0f32; dc.n_v];
    let mut alpha = vec![0f32; dc.n_v];
    ctx.gemv_batch(vec![
        ctx.job(&l.wqkv, h, &mut qkv),
        ctx.job(&l.wgate, h, &mut z),
        ctx.job(&l.wbeta, h, &mut beta),
        ctx.job(&l.walpha, h, &mut alpha),
    ]);

    let out = deltanet::step(dc, &l.w, &qkv, &z, &beta, &alpha, cfg.eps, state);
    let mut y = vec![0f32; cfg.d];
    ctx.gemv(&l.wout, &out, &mut y);
    y
}

/// MoE: top-k экспертов по softmax + общий эксперт под скалярным sigmoid-гейтом.
fn moe_ffn(cfg: &HybridConfig, ctx: &Ctx<'_>, m: &MoeWeights, h: &[f32]) -> Vec<f32> {
    let d = cfg.d;
    let mut out = vec![0f32; d];

    if cfg.n_expert > 0 && cfg.n_used > 0 {
        let mut probs = vec![0f32; cfg.n_expert];
        ctx.gemv(&m.gate_inp, h, &mut probs);
        softmax(&mut probs);
        let (idx, wts) = top_k_weights(&probs, cfg.n_used, cfg.expert_weights_scale);
        let dfe = cfg.d_ff_exp;
        let k = idx.len();
        // Свой буфер на эксперта: gate/up и down всех экспертов — по одному
        // запуску ядра вместо 3·k.
        let mut gate_e = vec![0f32; k * dfe];
        let mut up_e = vec![0f32; k * dfe];
        let mut act_e = vec![0f32; k * dfe];
        let mut down_e = vec![0f32; k * d];
        let wg: Vec<Weight> = idx.iter().map(|&e| m.gate.expert(e, cfg.n_expert)).collect();
        let wu: Vec<Weight> = idx.iter().map(|&e| m.up.expert(e, cfg.n_expert)).collect();
        let wd: Vec<Weight> = idx.iter().map(|&e| m.down.expert(e, cfg.n_expert)).collect();
        {
            let mut jobs = Vec::with_capacity(2 * k);
            for ((i, gy), uy) in gate_e.chunks_mut(dfe).enumerate().zip(up_e.chunks_mut(dfe)) {
                jobs.push(ctx.job(&wg[i], h, gy));
                jobs.push(ctx.job(&wu[i], h, uy));
            }
            ctx.gemv_batch(jobs);
        }
        for i in 0..k {
            for j in 0..dfe {
                act_e[i * dfe + j] = silu(gate_e[i * dfe + j]) * up_e[i * dfe + j];
            }
        }
        {
            let act: &[f32] = &act_e;
            let mut jobs = Vec::with_capacity(k);
            for (i, dy) in down_e.chunks_mut(d).enumerate() {
                jobs.push(ctx.job(&wd[i], &act[i * dfe..(i + 1) * dfe], dy));
            }
            ctx.gemv_batch(jobs);
        }
        for (i, &wt) in wts.iter().enumerate() {
            for j in 0..d {
                out[j] += wt * down_e[i * d + j];
            }
        }
    }

    if let (Some(gi), Some(wg), Some(wu), Some(wd)) = (
        &m.shexp_gate_inp,
        &m.shexp_gate,
        &m.shexp_up,
        &m.shexp_down,
    ) {
        // Ширина общего эксперта — из самого тензора: в шапке
        // `expert_shared_feed_forward_length` есть не у всех квантов, а нулевая
        // ширина означала бы «молча выкинуть общего эксперта».
        let nf = wg.out_dim.max(1);
        let mut gs = vec![0f32; nf];
        let mut us = vec![0f32; nf];
        ctx.gemv_batch(vec![ctx.job(wg, h, &mut gs), ctx.job(wu, h, &mut us)]);
        let mut act = vec![0f32; nf];
        for i in 0..nf {
            act[i] = silu(gs[i]) * us[i];
        }
        let mut ds = vec![0f32; d];
        ctx.gemv(wd, &act, &mut ds);
        let mut gate = 0f32;
        for i in 0..d.min(gi.len()) {
            gate += gi[i] * h[i];
        }
        let gate = sigmoid(gate);
        for i in 0..d {
            out[i] += gate * ds[i];
        }
    }
    out
}

impl HybridModel {
    /// Загрузить модель с диска (mmap, веса не копируются).
    pub fn load(path: &std::path::Path, backend: Box<dyn Backend>) -> Result<Self, String> {
        let g = fulcrum_gguf::GgufFile::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let data = ModelData::open(path)?;
        Self::assemble(&g, Arc::new(data), backend)
    }

    fn assemble(
        g: &fulcrum_gguf::GgufFile,
        data: Arc<ModelData>,
        backend: Box<dyn Backend>,
    ) -> Result<Self, String> {
        let mut cfg = HybridConfig::from_gguf(g)?;
        let ctx = Ctx { data: &data, backend: &*backend };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            layers.push(load_layer(g, &ctx, &cfg, il)?);
        }

        // Блок MTP лежит сразу после ствола: `blk.{n_layers}`.
        let mut mtp = None;
        if cfg.n_mtp > 0 {
            let il = cfg.n_layers;
            let has = |n: &str| g.tensors.iter().any(|t| t.name == format!("blk.{il}.{n}"));
            if has("nextn.eh_proj.weight") {
                mtp = Some(MtpBlock {
                    eh_proj: llama::load_weight(g, &format!("blk.{il}.nextn.eh_proj.weight"))?,
                    enorm: llama::load_f32(g, &data, &format!("blk.{il}.nextn.enorm.weight"))?,
                    hnorm: llama::load_f32(g, &data, &format!("blk.{il}.nextn.hnorm.weight"))?,
                    head_norm: if has("nextn.shared_head_norm.weight") {
                        llama::load_f32(g, &data, &format!("blk.{il}.nextn.shared_head_norm.weight"))?
                    } else {
                        llama::load_f32(g, &data, "output_norm.weight")?
                    },
                    layer: load_layer(g, &ctx, &cfg, il)?,
                });
            }
        }

        let tok_embd = llama::load_weight(g, "token_embd.weight")?;
        let output = if g.tensors.iter().any(|t| t.name == "output.weight") {
            llama::load_weight(g, "output.weight")?
        } else {
            tok_embd.clone()
        };
        let output_norm = llama::load_f32(g, &data, "output_norm.weight")?;
        // В файле может не быть `<arch>.vocab_size` (у APEX/MTP-квантов его нет),
        // и тогда словарь выходил нулевым: логиты обрезались до одного, сэмплер
        // всегда отдавал токен 0. Размер словаря — это ровно число строк
        // выходной матрицы.
        if cfg.vocab == 0 {
            cfg.vocab = output.out_dim;
        }

        // Считаем по **загруженным** слоям, а не по формуле: `load_layer` уже
        // решил тип по наличию тензоров в файле, и состояния обязаны идти в
        // том же порядке, иначе слоты разъезжаются.
        let n_full = layers
            .iter()
            .filter(|l| matches!(l.attn, Attn::Full(_)))
            .count()
            + usize::from(mtp.is_some());
        // Внимание на карте: KV-кэш в VRAM. Не получилось — считаем на хосте,
        // как раньше (никакой тихой подмены: `gpu_attn` — это правда).
        let gpu_attn = backend.kv_init(n_full.max(1), cfg.kv_dim(), cfg.ctx).is_ok();
        let kv_len = if gpu_attn {
            0
        } else {
            n_full.max(1) * cfg.ctx * cfg.kv_dim()
        };
        let delta = layers
            .iter()
            .filter(|l| matches!(l.attn, Attn::Linear(_)))
            .map(|_| DeltaState::new(&cfg.delta))
            .collect();

        // Размер модели нужен для честного плана VRAM: «23.7 ГиБ в 16 ГиБ»
        // должно быть видно сразу, а не по f=0.8 в профиле после прогона.
        let model_bytes: u64 = g.tensors.iter().map(|t| t.nbytes().unwrap_or(0)).sum();

        Ok(Self {
            cfg,
            layers,
            mtp,
            tok_embd,
            output,
            output_norm,
            model_bytes,
            state: HybridState {
                k: vec![0.0; kv_len],
                v: vec![0.0; kv_len],
                delta,
                pos: 0,
            },
            gpu_attn,
            data,
            backend,
        })
    }

    /// План VRAM строкой: сколько модели, сколько под кэш весов, какой отсюда
    /// `f`. Печатать **после** `set_ctx`: контекст отнимает память у весов, и
    /// до него числа другие.
    pub fn vram_plan(&self) -> Option<String> {
        let budget = self.backend.vram_budget();
        if budget == 0 || self.model_bytes == 0 {
            return None;
        }
        let in_cache = self.model_bytes.min(budget as u64);
        let f = 1.0 - in_cache as f64 / self.model_bytes as f64;
        let mut line = format!(
            "VRAM: модель {:.1} ГиБ, под кэш весов {:.1} ГиБ ⇒ вложится {:.0}%, ожидаемый f ≈ {f:.2}",
            self.model_bytes as f64 / (1u64 << 30) as f64,
            budget as f64 / (1u64 << 30) as f64,
            100.0 * in_cache as f64 / self.model_bytes as f64,
        );
        if f > 0.3 {
            line.push_str(
                " — веса не влезают: каждый токен потянет их часть по PCIe; \
                 поможет квант поменьше или --ctx меньше",
            );
        }
        Some(line)
    }

    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    /// Сколько KV-слотов (слоёв с полным вниманием + MTP-блок).
    pub fn n_kv_slots(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.attn, Attn::Full(_)))
            .count()
            + usize::from(self.mtp.is_some())
    }

    /// Пересоздать состояние под новый контекст.
    pub fn set_ctx(&mut self, ctx: usize) {
        if self.cfg.ctx == ctx {
            return;
        }
        self.cfg.ctx = ctx;
        let kv_dim = self.cfg.kv_dim();
        // Пробуем заново **всегда**: модель могла прийти с ctx из файла (128K+),
        // под который KV в VRAM не влез, а с `--ctx 4096` — влезает с запасом.
        // Раньше здесь стояло `if self.gpu_attn`, и неудача на старте навсегда
        // оставляла внимание на хосте, даже когда место уже есть.
        self.gpu_attn = self
            .backend
            .kv_init(self.n_kv_slots().max(1), kv_dim, ctx)
            .is_ok();
        let len = if self.gpu_attn {
            0
        } else {
            self.n_kv_slots().max(1) * ctx * kv_dim
        };
        // Сколько VRAM забирает KV — второе по величине слагаемое после весов,
        // и именно оно решает, останется ли весам место (f). Печатаем только
        // заметные размеры, чтобы не шуметь на 4К-контексте.
        let kv_bytes = self.n_kv_slots().max(1) as u64 * ctx as u64 * kv_dim as u64 * 4 * 2;
        if kv_bytes > (256 << 20) as u64 {
            eprintln!(
                "KV: {} слотов × ctx {} → {:.2} ГиБ {}{}",
                self.n_kv_slots().max(1),
                ctx,
                kv_bytes as f64 / (1u64 << 30) as f64,
                if self.gpu_attn { "в VRAM" } else { "в RAM (карта не взяла)" },
                if self.gpu_attn {
                    " — эти байты вычтены из кэша весов, при короткой генерации поможет --ctx меньше"
                } else {
                    ""
                }
            );
        }
        self.state.k = vec![0.0; len];
        self.state.v = vec![0.0; len];
        self.reset();
    }

    pub fn n_linear_layers(&self) -> usize {
        self.state.delta.len()
    }

    pub fn reset(&mut self) {
        self.state.pos = 0;
        self.state.k.iter_mut().for_each(|v| *v = 0.0);
        self.state.v.iter_mut().for_each(|v| *v = 0.0);
        for s in &mut self.state.delta {
            s.reset();
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Сколько байт весов сейчас на устройстве (CPU — 0).
    pub fn vram_used(&self) -> usize {
        self.backend.vram_used()
    }

    /// Диапазоны байт матриц экспертов (`gate`/`up`/`down` каждого MoE-слоя,
    /// включая MTP-блок) — для `mlock`.
    pub fn expert_ranges(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut push = |m: &MoeWeights| {
            for w in [&m.gate, &m.up, &m.down] {
                out.push((w.abs_offset, w.nbytes()));
            }
        };
        for l in &self.layers {
            push(&l.moe);
        }
        if let Some(b) = &self.mtp {
            push(&b.layer.moe);
        }
        out
    }

    /// Все веса файла (один диапазон): фиксировать так 23 ГБ — только если RAM
    /// действительно хватает.
    pub fn all_ranges(&self) -> Vec<(usize, usize)> {
        vec![(0, self.data.len())]
    }

    /// Прижать экспертов в RAM. 23.7-гигабайтная модель в 16 ГиБ VRAM не
    /// влезает, и без этого вытесненные эксперты приезжают с диска на каждом
    /// токене — именно это restrata называет «0 Б/с с диска».
    pub fn lock_experts(&self) -> crate::mlock::Report {
        self.lock_ranges(&self.expert_ranges())
    }

    /// Прижать весь файл модели.
    pub fn lock_all(&self) -> crate::mlock::Report {
        let ranges = self.all_ranges();
        self.lock_ranges(&ranges)
    }

    fn lock_ranges(&self, ranges: &[(usize, usize)]) -> crate::mlock::Report {
        if ranges.is_empty() {
            return crate::mlock::Report::default();
        }
        // сначала просим ядро подтянуть страницы, потом фиксируем — как в llama
        crate::mlock::willneed(self.data.as_ptr(), ranges);
        crate::mlock::lock_ranges(self.data.as_ptr(), ranges)
    }

    pub fn backend_stats(&self) -> Option<String> {
        self.backend.stats_line()
    }

    fn ctx(&self) -> Ctx<'_> {
        Ctx { data: &self.data, backend: &*self.backend }
    }

    /// Один токен в позиции `pos`. Логиты по всему словарю.
    pub fn forward(&mut self, token: u32, pos: usize) -> Vec<f32> {
        self.forward_with_hidden(token, pos).0
    }

    /// То же, но вместе со скрытым состоянием после `output_norm` — оно нужно
    /// MTP-голове как «h» следующего черновика.
    pub fn forward_with_hidden(&mut self, token: u32, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let d = cfg.d;
        let eps = cfg.eps;
        let ctx = Ctx { data: &self.data, backend: &*self.backend };

        let mut x = vec![0f32; d];
        embed_row(&self.tok_embd, &self.data, token, &mut x);

        let mut kv_slot = 0usize;
        let kv_dim = cfg.kv_dim();
        let mut linear_slot = 0usize;
        // FULCRUM_TRACE=1 — по строке на узел графа, теми же именами и тем же
        // числом (`sum`), что печатает `llama-eval-callback`. Один короткий
        // промпт → те же суммы на обеих сторонах → видно первый разошедшийся слой.
        let trace = std::env::var_os("FULCRUM_TRACE").is_some();
        for li in 0..cfg.n_layers {
            let layer = &self.layers[li];
            let mut h = vec![0f32; d];
            rms(&x, &layer.attn_norm, eps, &mut h);
            if trace {
                eprintln!("[trace] attn_norm-{li} sum={:.6}", sum(&h));
            }

            let attn_out = match &layer.attn {
                Attn::Linear(l) => {
                    let out = linear_attn(cfg, &ctx, l, &h, &mut self.state.delta[linear_slot]);
                    linear_slot += 1;
                    out
                }
                Attn::Full(f) => {
                    let kv = if self.gpu_attn {
                        KvStore::Dev {
                            backend: &*self.backend,
                            layer: kv_slot,
                        }
                    } else {
                        let stride = cfg.ctx * kv_dim.max(1);
                        let from = kv_slot * stride;
                        KvStore::Host {
                            k: &mut self.state.k[from..from + stride],
                            v: &mut self.state.v[from..from + stride],
                        }
                    };
                    let out = full_attn(cfg, &ctx, f, &h, pos, kv);
                    kv_slot += 1;
                    out
                }
            };
            if trace {
                eprintln!("[trace] attn_output-{li} sum={:.6}", sum(&attn_out));
            }
            for i in 0..d {
                x[i] += attn_out[i];
            }
            if trace {
                eprintln!("[trace] attn_residual-{li} sum={:.6}", sum(&x));
            }

            let mut h2 = vec![0f32; d];
            rms(&x, &layer.post_attn_norm, eps, &mut h2);
            if trace {
                eprintln!("[trace] attn_post_norm-{li} sum={:.6}", sum(&h2));
            }
            let ffn = moe_ffn(cfg, &ctx, &layer.moe, &h2);
            if trace {
                eprintln!(
                    "[trace] ffn_out-{li} sum={:.6} ({} слой)",
                    sum(&ffn),
                    match &layer.attn {
                        Attn::Linear(_) => "линейный",
                        Attn::Full(_) => "полный",
                    },
                );
            }
            for i in 0..d {
                x[i] += ffn[i];
            }
            if trace {
                eprintln!("[trace] l_out-{li} sum={:.6} ‖x‖={:.4}", sum(&x), l2(&x));
            }
        }

        let mut h = vec![0f32; d];
        rms(&x, &self.output_norm, eps, &mut h);
        let mut logits = vec![0f32; self.output.out_dim.max(1)];
        ctx.gemv(&self.output, &h, &mut logits);
        logits.truncate(cfg.vocab.max(1));
        self.state.pos = pos + 1;
        (logits, h)
    }

    /// Маршрутизация слоя — для диагностики (какие эксперты выбраны).
    pub fn route(&self, il: usize, h: &[f32]) -> Option<(Vec<usize>, Vec<f32>)> {
        let m = &self.layers.get(il)?.moe;
        if self.cfg.n_expert == 0 {
            return None;
        }
        let ctx = self.ctx();
        let mut p = vec![0f32; self.cfg.n_expert];
        ctx.gemv(&m.gate_inp, h, &mut p);
        softmax(&mut p);
        Some(top_k(&p, self.cfg.n_used))
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Черновик от MTP-головы: скрытое состояние последнего принятого токена и
    /// эмбеддинг следующего токена. Возвращает логиты (дальше — argmax или
    /// сэмплер, и проверка через `crate::spec`).
    ///
    /// Порядок из llama.cpp `graph_mtp`: `hnorm(h)` ∥ `enorm(emb(t))` →
    /// `eh_proj` → полный блок → `shared_head_norm` → LM-голова (`output`).
    pub fn mtp_logits(&mut self, hidden: &[f32], next_token: u32, pos: usize) -> Option<Vec<f32>> {
        let blk = self.mtp.as_ref()?;
        let cfg = &self.cfg;
        let d = cfg.d;
        let ctx = Ctx { data: &self.data, backend: &*self.backend };

        let mut h_norm = vec![0f32; d];
        rms(hidden, &blk.hnorm, cfg.eps, &mut h_norm);
        let mut e = vec![0f32; d];
        embed_row(&self.tok_embd, &self.data, next_token, &mut e);
        let mut e_norm = vec![0f32; d];
        rms(&e, &blk.enorm, cfg.eps, &mut e_norm);

        let mut cat = vec![0f32; 2 * d];
        cat[..d].copy_from_slice(&e_norm);
        cat[d..].copy_from_slice(&h_norm);
        let mut cur = vec![0f32; d];
        ctx.gemv(&blk.eh_proj, &cat, &mut cur);

        let inp_sa = cur.clone();
        let mut h1 = vec![0f32; d];
        rms(&cur, &blk.layer.attn_norm, cfg.eps, &mut h1);
        let f = match &blk.layer.attn {
            Attn::Full(f) => f,
            Attn::Linear(_) => return None,
        };
        // MTP-блок занимает последний KV-слот (свой, а не общий со стволом).
        let slot = self.n_kv_slots().saturating_sub(1);
        let kv = if self.gpu_attn {
            KvStore::Dev {
                backend: &*self.backend,
                layer: slot,
            }
        } else {
            let stride = (cfg.ctx * cfg.kv_dim()).max(1);
            let from = slot * stride;
            KvStore::Host {
                k: &mut self.state.k[from..from + stride],
                v: &mut self.state.v[from..from + stride],
            }
        };
        let attn = full_attn(cfg, &ctx, f, &h1, pos, kv);
        for i in 0..d {
            cur[i] += attn[i] + inp_sa[i];
        }
        let mut h2 = vec![0f32; d];
        rms(&cur, &blk.layer.post_attn_norm, cfg.eps, &mut h2);
        let ffn = moe_ffn(cfg, &ctx, &blk.layer.moe, &h2);
        for i in 0..d {
            cur[i] += ffn[i];
        }

        let mut hn = vec![0f32; d];
        rms(&cur, &blk.head_norm, cfg.eps, &mut hn);
        let mut logits = vec![0f32; self.output.out_dim.max(1)];
        ctx.gemv(&self.output, &hn, &mut logits);
        logits.truncate(cfg.vocab.max(1));
        Some(logits)
    }
}

fn f32_of(
    g: &fulcrum_gguf::GgufFile,
    data: &[u8],
    cands: &[String],
) -> Result<Vec<f32>, String> {
    for c in cands {
        if g.tensors.iter().any(|t| &t.name == c) {
            return llama::load_f32(g, data, c);
        }
    }
    Err(format!("нет тензора: {}", cands.join(" или ")))
}

/// `ssm_conv1d.weight` в GGUF — `[d_conv, conv_dim]`: у каждого канала подряд
/// все тапы (`ggml_ssm_conv` читает `c[tap + channel*d_conv]`). `DeltaWeights`
/// ждёт `[тап][канал]` (`conv1d[k*conv_dim + c]`), поэтому разворачиваем.
///
/// Ошибка тут невидима для проверок формы: число элементов то же, и свёртка
/// продолжает выдавать правдоподобные числа — просто берёт веса **соседних
/// каналов**. На 30 линейных слоях это ровно «амплитуды нормальные, а ответ
/// мусор».
fn conv1d_of(
    g: &fulcrum_gguf::GgufFile,
    data: &[u8],
    cands: &[String],
    d_conv: usize,
) -> Result<Vec<f32>, String> {
    for c in cands {
        if let Some(t) = g.tensors.iter().find(|t| &t.name == c) {
            let raw = llama::load_f32(g, data, c)?;
            return conv1d_taps(&t.dims, raw, d_conv).map_err(|e| format!("{c}: {e}"));
        }
    }
    Err(format!("нет тензора: {}", cands.join(" или ")))
}

/// Разворот ядра свёртки в `[тап][канал]`. `dims` — как в GGUF (`ne[0]` первым).
fn conv1d_taps(dims: &[u64], raw: Vec<f32>, d_conv: usize) -> Result<Vec<f32>, String> {
    if d_conv == 0 || raw.len() % d_conv != 0 {
        return Err(format!(
            "ядро свёртки: {} значений не делится на d_conv={d_conv}",
            raw.len()
        ));
    }
    let conv_dim = raw.len() / d_conv;
    match dims.first().copied() {
        // по каналу: c*d_conv + tap → k*conv_dim + c
        Some(n) if n as usize == d_conv => {
            let mut out = vec![0f32; raw.len()];
            for c in 0..conv_dim {
                for k in 0..d_conv {
                    out[k * conv_dim + c] = raw[c * d_conv + k];
                }
            }
            Ok(out)
        }
        // уже по тапам
        _ if dims.get(1).copied() == Some(d_conv as u64) => Ok(raw),
        Some(n) => Err(format!(
            "ядро свёртки: ne[0]={n}, ne[1]={:?}, а d_conv={d_conv}",
            dims.get(1)
        )),
        None => Err("ядро свёртки: пустые dims".to_string()),
    }
}

/// Загрузить один слой — ствола или MTP, раскладка у них одна и та же.
fn load_layer(
    g: &fulcrum_gguf::GgufFile,
    ctx: &Ctx<'_>,
    cfg: &HybridConfig,
    il: usize,
) -> Result<Layer, String> {
    let p = |n: &str| format!("blk.{il}.{n}");
    let has = |n: &str| g.tensors.iter().any(|t| t.name == p(n));
    let data: &[u8] = ctx.data;

    // MTP-блок всегда с полным вниманием, даже если номер слоя «линейный»
    let linear = cfg.is_linear(il) && has("attn_qkv.weight");

    let attn = if linear {
        let dc = &cfg.delta;
        let wqkv = llama::load_weight(g, &p("attn_qkv.weight"))?;
        let wgate = llama::load_weight(g, &p("attn_gate.weight"))?;
        let wbeta = llama::load_weight(g, &p("ssm_beta.weight"))?;
        let walpha = llama::load_weight(g, &p("ssm_alpha.weight"))?;
        let wout = llama::load_weight(g, &p("ssm_out.weight"))?;
        let conv1d = conv1d_of(g, data, &[p("ssm_conv1d.weight"), p("ssm_conv1d")], dc.d_conv)?;
        let dt_bias = f32_of(g, data, &[p("ssm_dt.bias")])?;
        let a = f32_of(g, data, &[p("ssm_a.weight"), p("ssm_a")])?;
        let norm = f32_of(g, data, &[p("ssm_norm.weight"), p("ssm_norm")])?;

        // Раскладку не угадываем: `attn_qkv` — это ровно `[q|k|v]`
        // (`key_dim*2 + value_dim`), `ssm_beta`/`ssm_alpha` — отдельные
        // проекции по `n_v`, `ssm_a`/`ssm_dt` — тоже по `n_v`.
        want(&wqkv, cfg.d, dc.conv_dim(), il, "attn_qkv (q|k|v)")?;
        want(&wgate, cfg.d, dc.value_dim(), il, "attn_gate (z)")?;
        want(&wbeta, cfg.d, dc.n_v, il, "ssm_beta")?;
        want(&walpha, cfg.d, dc.n_v, il, "ssm_alpha")?;
        want(&wout, dc.value_dim(), cfg.d, il, "ssm_out")?;
        want_len(&conv1d, dc.d_conv * dc.conv_dim(), il, "ssm_conv1d")?;
        want_len(&dt_bias, dc.n_v, il, "ssm_dt")?;
        want_len(&a, dc.n_v, il, "ssm_a")?;
        want_len(&norm, dc.head_v, il, "ssm_norm")?;

        Attn::Linear(LinearAttn {
            wqkv,
            wgate,
            wbeta,
            walpha,
            wout,
            w: DeltaWeights { conv1d, dt_bias, a, norm },
        })
    } else {
        let wq = llama::load_weight(g, &p("attn_q.weight"))?;
        let wk = llama::load_weight(g, &p("attn_k.weight"))?;
        let wv = llama::load_weight(g, &p("attn_v.weight"))?;
        let wout = llama::load_weight(g, &p("attn_output.weight"))?;
        let q_norm = llama::load_f32(g, data, &p("attn_q_norm.weight"))?;
        let k_norm = llama::load_f32(g, data, &p("attn_k_norm.weight"))?;

        // `attn_q` — это q и гейт **одним** тензором: `[d, 2·n_head·head]`
        // (llama.cpp: `build_qkv(..., n_embd_head*2, n_head, ...)`).
        want(&wq, cfg.d, 2 * cfg.q_dim(), il, "attn_q (q|gate)")?;
        want(&wk, cfg.d, cfg.kv_dim(), il, "attn_k")?;
        want(&wv, cfg.d, cfg.kv_dim(), il, "attn_v")?;
        want(&wout, cfg.q_dim(), cfg.d, il, "attn_output")?;
        want_len(&q_norm, cfg.head_dim, il, "attn_q_norm")?;
        want_len(&k_norm, cfg.head_dim, il, "attn_k_norm")?;

        Attn::Full(FullAttn { wq, wk, wv, wout, q_norm, k_norm })
    };

    let attn_norm = llama::load_f32(g, data, &p("attn_norm.weight"))?;
    // у гибрида нет ffn_norm: FFN считается от post_attention_norm
    let post_attn_norm = llama::load_f32(g, data, &p("post_attention_norm.weight"))?;
    want_len(&attn_norm, cfg.d, il, "attn_norm")?;
    want_len(&post_attn_norm, cfg.d, il, "post_attention_norm")?;

    let gate_inp = llama::load_weight(g, &p("ffn_gate_inp.weight"))?;
    let gate = llama::load_weight(g, &p("ffn_gate_exps.weight"))?;
    let up = llama::load_weight(g, &p("ffn_up_exps.weight"))?;
    let down = llama::load_weight(g, &p("ffn_down_exps.weight"))?;
    want(&gate_inp, cfg.d, cfg.n_expert, il, "ffn_gate_inp")?;
    if cfg.n_expert > 0 && cfg.d_ff_exp > 0 {
        let n_ff = cfg.d_ff_exp * cfg.n_expert;
        want(&gate, cfg.d, n_ff, il, "ffn_gate_exps")?;
        want(&up, cfg.d, n_ff, il, "ffn_up_exps")?;
        want(&down, cfg.d_ff_exp, cfg.d * cfg.n_expert, il, "ffn_down_exps")?;
    }

    let shexp = has("ffn_up_shexp.weight");
    let shexp_gate_inp = if has("ffn_gate_inp_shexp.weight") {
        let v = f32_of(g, data, &[p("ffn_gate_inp_shexp.weight")])?;
        want_len(&v, cfg.d, il, "ffn_gate_inp_shexp")?;
        Some(v)
    } else {
        None
    };
    let (shexp_gate, shexp_up, shexp_down) = if shexp {
        let wg = llama::load_weight(g, &p("ffn_gate_shexp.weight"))?;
        let wu = llama::load_weight(g, &p("ffn_up_shexp.weight"))?;
        let wd = llama::load_weight(g, &p("ffn_down_shexp.weight"))?;
        // Ширину общего эксперта берём из самих тензоров: в шапке
        // `expert_shared_feed_forward_length` бывает не у всех квантов.
        let n_ff = wg.out_dim;
        want(&wg, cfg.d, n_ff, il, "ffn_gate_shexp")?;
        want(&wu, cfg.d, n_ff, il, "ffn_up_shexp")?;
        want(&wd, n_ff, cfg.d, il, "ffn_down_shexp")?;
        (Some(wg), Some(wu), Some(wd))
    } else {
        (None, None, None)
    };

    Ok(Layer {
        attn_norm,
        post_attn_norm,
        attn,
        moe: MoeWeights { gate_inp, gate, up, down, shexp_gate_inp, shexp_gate, shexp_up, shexp_down },
    })
}

/// Формы тензора против ожидаемых.
///
/// Молчаливое расхождение раскладки (например, `attn_q` без второй половины
/// гейта, слитые `ssm_beta`+`ssm_alpha`, другой `conv_dim`) загрузку не ломает —
/// ломается вывод, и это видно только по `ppl`. Поэтому сверяем числа на старте.
fn want(w: &llama::Weight, in_dim: usize, out_dim: usize, il: usize, what: &str) -> Result<(), String> {
    if w.in_dim == in_dim && w.out_dim == out_dim {
        return Ok(());
    }
    Err(format!(
        "blk.{il}: {what} ({}): ждали [{in_dim}×{out_dim}], в файле [{}×{}]",
        w.name, w.in_dim, w.out_dim
    ))
}

fn want_len(v: &[f32], n: usize, il: usize, what: &str) -> Result<(), String> {
    if v.len() == n {
        return Ok(());
    }
    Err(format!("blk.{il}: {what}: ждали {n} значений, в файле {}", v.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Сумма вероятностей top-8 из 256 — это доли, а не единица. Веса обязаны
    /// нормироваться: сумма после `top_k_weights` ровно 1 (при `scale = 1`).
    #[test]
    fn moe_weights_are_renormalized_over_top_k() {
        // 256 экспертов, у восьми логиты заметно выше остальных
        let mut p = vec![0.0f32; 256];
        for (i, v) in p.iter_mut().enumerate() {
            *v = if i < 8 { 6.0 } else { 0.0 };
        }
        softmax(&mut p);
        let raw: f32 = p.iter().take(8).sum();
        let (idx, w) = top_k_weights(&p, 8, 1.0);
        assert_eq!(idx.len(), 8);
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "сумма весов = {sum}");
        // и это именно исходные веса, поделённые на их сумму
        assert!(raw < 0.99, "без нормировки сумма была бы {raw}");
        assert!((w[0] - p[idx[0]] / raw).abs() < 1e-6);
    }

    /// `expert_weights_scale` из шапки — множитель **после** нормировки;
    /// 0.0 у llama.cpp значит «масштаба нет».
    #[test]
    fn moe_weights_apply_hparams_scale() {
        let mut p = vec![1.0f32; 4];
        softmax(&mut p);
        let (_, w) = top_k_weights(&p, 2, 2.5);
        assert!((w.iter().sum::<f32>() - 2.5).abs() < 1e-6);
        let (_, w0) = top_k_weights(&p, 2, 0.0);
        assert!((w0.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    /// Пустой/нулевой роутер не должен давать NaN (деление на клампнутую сумму).
    #[test]
    fn moe_weights_survive_zero_probs() {
        let p = vec![0.0f32; 4];
        let (_, w) = top_k_weights(&p, 2, 1.0);
        assert!(w.iter().all(|v| v.is_finite()), "{w:?}");
    }

    /// Ядро свёртки из GGUF (`[d_conv, channels]`, по каналу подряд) обязано
    /// превратиться в `[тап][канал]`: иначе свёртка берёт веса соседних
    /// каналов, а длины и формы при этом сходятся.
    #[test]
    fn conv1d_is_unpacked_from_channel_major() {
        // 2 канала, ядро 4: сначала все тапы канала 0, потом канала 1
        let raw = vec![10., 11., 12., 13., 20., 21., 22., 23.];
        let got = conv1d_taps(&[4, 2], raw, 4).expect("разворот");
        assert_eq!(got, vec![10., 20., 11., 21., 12., 22., 13., 23.]);

        // уже по тапам — не трогаем
        let raw = vec![10., 20., 11., 21., 12., 22., 13., 23.];
        let got = conv1d_taps(&[2, 4], raw.clone(), 4).expect("как есть");
        assert_eq!(got, raw);

        // ни одна ось не равна ядру — это не свёртка, молчать нельзя
        assert!(conv1d_taps(&[8, 1], vec![0.; 8], 4).is_err());
    }

    /// Без массива в шапке тип слоя берётся из формулы: «каждый N-й полный»,
    /// MTP-блоки (il >= n_layers) всегда полные.
    #[test]
    fn layer_kind_falls_back_to_interval() {
        let lin = |il| is_linear_at(None, 4, 40, il);
        assert!(lin(0) && lin(1) && lin(2));
        assert!(!lin(3), "слой 3 — первый полный");
        assert!(lin(4));
        assert!(!lin(40), "MTP-блок всегда полный");
        assert!(!lin(999));
    }

    /// Массив `attention.recurrent_layers` из шапки главнее формулы — так
    /// делает llama.cpp (`get_key_or_arr` до расчёта по интервалу). Модель с
    /// другим раскладом слоёв не должна разъезжаться по номерам состояний.
    #[test]
    fn layer_kind_prefers_recurrent_layers_array() {
        let mut rec = vec![true; 41];
        rec[0] = false; // слой 0 полный — формула этого не предскажет
        let r = Some(rec.as_slice());
        assert!(!is_linear_at(r, 4, 40, 0));
        assert!(is_linear_at(r, 4, 40, 1));
        assert!(is_linear_at(r, 4, 40, 3), "формула тут дала бы полный");
        assert!(!is_linear_at(r, 4, 40, 40), "MTP за пределами n_layers");
        // массив короче числа слоёв — добираем формулой
        let short = Some([true, true, true].as_slice());
        assert!(is_linear_at(short, 4, 40, 2));
        assert!(!is_linear_at(short, 4, 40, 3));
    }
}
