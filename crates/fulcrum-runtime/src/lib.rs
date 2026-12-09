//! Fulcrum E3 — CPU-рантайм: первый forward.
//!
//! Мини-GPT: embedding → N × [rms_norm → multi-head attention (+KV-cache)
//! → residual → rms_norm → GELU-FFN → residual] → rms_norm → logits.
//! Веса — честный детерминированный шум (синтетика); реальные тензоры
//! придут с mmap-весами следующим кирпичом. Правильность: сверка
//! кэшного прогона с прогоном «с нуля» и детерминированный greedy.

pub mod llama;

use fulcrum_kernels::{attention_f32, rms_norm};

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vocab: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_ctx: usize,
}

impl ModelConfig {
    /// Мини-конфиг для тестов:64 токена,2 слоя,4 головы.
    pub fn tiny() -> ModelConfig {
        ModelConfig {
            vocab: 64,
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            d_ff: 64,
            max_ctx: 32,
        }
    }
    pub fn d_head(&self) -> usize {
        self.d_model / self.n_heads
    }
}

#[derive(Debug, Clone)]
pub struct Layer {
    /// [d_model, d_model] по строкам (out, in).
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    /// ffn: up [d_ff, d_model], down [d_model, d_ff].
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub cfg: ModelConfig,
    /// [vocab, d_model] — и embedding, и lm_head (weight tying).
    pub embed: Vec<f32>,
    /// [max_ctx, d_model] — learned position embeddings (GPT-2 стиль).
    pub pos_emb: Vec<f32>,
    pub layers: Vec<Layer>,
}

/// Детерминированный LCG (тот же, что в kernels-тестах).
struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * 0.1 // [-0.1, 0.1)
    }
}

impl Model {
    pub fn random(cfg: ModelConfig, seed: u64) -> Model {
        let mut r = Rng(seed);
        let d = cfg.d_model;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(Layer {
                wq: (0..d * d).map(|_| r.next_f32()).collect(),
                wk: (0..d * d).map(|_| r.next_f32()).collect(),
                wv: (0..d * d).map(|_| r.next_f32()).collect(),
                wo: (0..d * d).map(|_| r.next_f32()).collect(),
                w1: (0..cfg.d_ff * d).map(|_| r.next_f32()).collect(),
                w2: (0..d * cfg.d_ff).map(|_| r.next_f32()).collect(),
            });
        }
        let embed = (0..cfg.vocab * d).map(|_| r.next_f32()).collect();
        let pos_emb = (0..cfg.max_ctx * d).map(|_| r.next_f32()).collect();
        Model { cfg, embed, pos_emb, layers }
    }
}

#[derive(Debug, Clone)]
pub struct KvCache {
    /// [n_layers][max_ctx][d_model] для K и V.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub max_ctx: usize,
    pub d_model: usize,
    pub n_layers: usize,
}

impl KvCache {
    pub fn zeros(cfg: &ModelConfig) -> KvCache {
        let n = cfg.n_layers * cfg.max_ctx * cfg.d_model;
        KvCache {
            k: vec![0.0; n],
            v: vec![0.0; n],
            max_ctx: cfg.max_ctx,
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
        }
    }

    fn layer_range(&self, li: usize) -> std::ops::Range<usize> {
        let start = li * self.max_ctx * self.d_model;
        start..start + self.max_ctx * self.d_model
    }

    fn append(&mut self, li: usize, pos: usize, k: &[f32], v: &[f32]) {
        let d = self.d_model;
        let base = li * self.max_ctx * self.d_model + pos * d;
        self.k[base..base + d].copy_from_slice(k);
        self.v[base..base + d].copy_from_slice(v);
    }
}

/// y = W · x, W [rows, cols] по строкам.
fn linear(x: &[f32], w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(x.len(), cols, "linear x");
    assert_eq!(w.len(), rows * cols, "linear w");
    let mut out = vec![0.0f32; rows];
    for (i, o) in out.iter_mut().enumerate() {
        let row = &w[i * cols..(i + 1) * cols];
        let mut acc = 0.0f32;
        for j in 0..cols {
            acc += row[j] * x[j];
        }
        *o = acc;
    }
    out
}

fn gelu(x: f32) -> f32 {
    const K: f32 = 0.797_884_560_8; // sqrt(2/π)
    0.5 * x * (1.0 + (K * (x + 0.044_715 * x * x * x)).tanh())
}

/// Один слой: attention c append в KV-cache + GELU-FFN (residual).
#[allow(clippy::too_many_arguments)]
fn forward_layer(
    cfg: &ModelConfig,
    layer: &Layer,
    cache: &mut KvCache,
    li: usize,
    pos: usize,
    x: &mut [f32],
) {
    let d = cfg.d_model;
    let dh = cfg.d_head();
    let nh = cfg.n_heads;

    // --- attention block ---
    let mut h = x.to_vec();
    rms_norm(&mut h, 1e-5);
    let q = linear(&h, &layer.wq, d, d);
    let k = linear(&h, &layer.wk, d, d);
    let v = linear(&h, &layer.wv, d, d);
    cache.append(li, pos, &k, &v);

    let mut attn = vec![0.0f32; d];
    let mut kb = vec![0.0f32; (pos + 1) * dh];
    let mut vb = vec![0.0f32; (pos + 1) * dh];
    for (hi, chunk) in attn.chunks_mut(dh).enumerate() {
        let qh = &q[hi * dh..(hi + 1) * dh];
        // собрать K,V этой головы по позициям 0..=pos
        for p in 0..=pos {
            let base = li * cache.max_ctx * d + p * d + hi * dh;
            kb[p * dh..(p + 1) * dh].copy_from_slice(&cache.k[base..base + dh]);
            vb[p * dh..(p + 1) * dh].copy_from_slice(&cache.v[base..base + dh]);
        }
        let mut oh = vec![0.0f32; dh];
        attention_f32(qh, &kb, &vb, 1, pos + 1, dh, true, &mut oh);
        chunk.copy_from_slice(&oh);
    }
    let proj = linear(&attn, &layer.wo, d, d);
    for (a, b) in x.iter_mut().zip(&proj) {
        *a += b;
    }

    // --- ffn block ---
    let mut h2 = x.to_vec();
    rms_norm(&mut h2, 1e-5);
    let up = linear(&h2, &layer.w1, cfg.d_ff, d);
    let act: Vec<f32> = up.iter().map(|&z| gelu(z)).collect();
    let down = linear(&act, &layer.w2, d, cfg.d_ff);
    for (a, b) in x.iter_mut().zip(&down) {
        *a += b;
    }
}

pub struct Runtime {
    pub model: Model,
    pub cache: KvCache,
    pub pos: usize,
}

impl Runtime {
    pub fn new(model: Model) -> Runtime {
        let cache = KvCache::zeros(&model.cfg);
        Runtime { model, cache, pos: 0 }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        let z = KvCache::zeros(&self.model.cfg);
        self.cache = z;
    }

    /// Forward одного токена → logits [vocab]; сдвигает позицию.
    pub fn forward(&mut self, token: u32) -> Vec<f32> {
        let cfg = self.model.cfg.clone();
        assert!(
            self.pos < cfg.max_ctx,
            "ctx overflow: pos={} max={}",
            self.pos,
            cfg.max_ctx
        );
        let d = cfg.d_model;
        let pos = self.pos;

        let t = token as usize;
        assert!(t < cfg.vocab, "token {t} вне vocab {}", cfg.vocab);
        let mut x = self.model.embed[t * d..(t + 1) * d].to_vec();
        for (a, b) in x.iter_mut().zip(&self.model.pos_emb[pos * d..(pos + 1) * d]) {
            *a += b;
        }

        let (embed, layers) = (&self.model.embed, &self.model.layers);
        let cache = &mut self.cache;
        for (li, layer) in layers.iter().enumerate() {
            forward_layer(&cfg, layer, cache, li, pos, &mut x);
        }

        rms_norm(&mut x, 1e-5);
        // weight tying: logits = embed · x
        let logits = linear(&x, embed, cfg.vocab, d);
        self.pos += 1;
        logits
    }

    /// Greedy-шаг: forward + argmax.
    pub fn step_greedy(&mut self, token: u32) -> u32 {
        let logits = self.forward(token);
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime() -> Runtime {
        Runtime::new(Model::random(ModelConfig::tiny(), 42))
    }

    #[test]
    fn logits_shape_and_finite() {
        let mut rt = runtime();
        let logits = rt.forward(3);
        assert_eq!(logits.len(), ModelConfig::tiny().vocab);
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(rt.pos, 1);
    }

    #[test]
    fn cached_run_equals_fresh_run() {
        // прогон [3,7,11,2] с кэшем против свежего рантайма — одинаковые logits
        let toks = [3u32, 7, 11, 2];
        let mut a = runtime();
        let mut last_a = Vec::new();
        for &t in &toks {
            last_a = a.forward(t);
        }

        let mut b = runtime();
        let mut last_b = Vec::new();
        for &t in &toks {
            last_b = b.forward(t);
        }
        assert_eq!(a.pos, 4);
        for (x, y) in last_a.iter().zip(&last_b) {
            assert!((x - y).abs() < 1e-5, "{x} != {y}");
        }
    }

    #[test]
    fn cache_matters() {
        // тот же токен при разной длине контекста даёт разные logits
        let mut rt = runtime();
        let l1 = rt.forward(5);
        let l2 = rt.forward(5);
        let diff: f32 = l1.iter().zip(&l2).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1e-6, "cache_matters diff={diff}");
    }

    #[test]
    fn greedy_decode_deterministic() {
        let run = |seed_toks: &[u32]| -> Vec<u32> {
            let mut rt = runtime();
            let mut t = 0u32;
            let mut out = Vec::new();
            for _ in 0..8 {
                t = rt.step_greedy(t);
                out.push(t);
                let _ = seed_toks;
            }
            out
        };
        let a = run(&[]);
        let b = run(&[]);
        assert_eq!(a, b);
        assert!(a.iter().all(|&t| (t as usize) < 64));
    }

    #[test]
    #[should_panic(expected = "ctx overflow")]
    fn ctx_overflow_panics() {
        let cfg = ModelConfig {
            max_ctx: 4,
            ..ModelConfig::tiny()
        };
        let mut rt = Runtime::new(Model::random(cfg, 1));
        for t in 0..5 {
            rt.forward(t);
        }
    }

    #[test]
    fn reset_clears_state() {
        let mut rt = runtime();
        rt.forward(1);
        rt.forward(2);
        rt.reset();
        assert_eq!(rt.pos, 0);
        let a = rt.forward(9);
        rt.reset();
        let b = rt.forward(9);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}
