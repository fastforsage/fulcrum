//! Линейное внимание gated delta net — 30 из 40 слоёв у Qwen3.5.
//!
//! Почему отдельным модулем: это не «ещё один GEMV», а другая формула.
//! У llama-слоя есть KV-кэш, и всё внимание сводится к `softmax(q·k)·v`.
//! У линейного слоя кэша нет вообще: вместо него **состояние** `S` на каждую
//! value-голову (матрица `head_v × head_k`), которое обновляется на каждом
//! токене по delta-правилу:
//!
//! ```text
//! S ← S · decay                      (decay = exp(−exp(A)·softplus(α + dt)))
//! δ_j = (v_j − Σ_i S[j][i]·k_i)·β     (β = sigmoid(beta))
//! S[j][i] ← S[j][i] + k_i·δ_j
//! y_j = Σ_i S[j][i]·q_i
//! ```
//!
//! Перед этим `q/k/v` проходят свёртку по времени (ядро 4, состояние — те же
//! `d_conv−1` предыдущих векторов) и `silu`, а `q`/`k` — L2-нормировку по
//! голове. Выход закрывается gated RMSNorm: `rms(y)·silu(z)`.
//!
//! Числа и порядок операций повторяют ggml: `ggml_ssm_conv` (тапы от старых к
//! новым), `ggml_gated_delta_net` (состояние хранится как `S[j][i]`) и
//! `build_gdn_l2_norm`. Всё считается в f32, как в референсе.

/// Геометрия линейного слоя (`ssm.*` в шапке GGUF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaCfg {
    /// Ядро свёртки (`ssm.conv_kernel`, обычно 4).
    pub d_conv: usize,
    /// Сколько голов у q/k (`ssm.group_count`).
    pub n_k: usize,
    /// Сколько голов у v (`ssm.time_step_rank`).
    pub n_v: usize,
    /// Длина головы q/k (`ssm.state_size`).
    pub head_k: usize,
    /// Длина головы v (`ssm.inner_size / ssm.time_step_rank`).
    pub head_v: usize,
}

impl DeltaCfg {
    pub fn key_dim(&self) -> usize {
        self.n_k * self.head_k
    }
    pub fn value_dim(&self) -> usize {
        self.n_v * self.head_v
    }
    /// Каналы, которые проходят свёртку: `[q | k | v]`.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// Во сколько value-голов больше, чем k-голов (1 — поровну).
    pub fn v_per_k(&self) -> usize {
        self.n_v / self.n_k.max(1)
    }
}

/// Состояние линейного слоя. Живёт всё время генерации, между токенами.
#[derive(Debug, Clone)]
pub struct DeltaState {
    /// История для свёртки: `d_conv−1` последних векторов по `conv_dim`,
    /// от старых к новым.
    pub conv: Vec<f32>,
    /// Рекуррентное состояние: `n_v` матриц `head_v × head_k` (строка — value).
    pub s: Vec<f32>,
    /// Сколько токенов уже прошло (для прогрева свёртки).
    pub seen: usize,
}

impl DeltaState {
    pub fn new(cfg: &DeltaCfg) -> Self {
        DeltaState {
            conv: vec![0.0; cfg.d_conv.saturating_sub(1) * cfg.conv_dim()],
            s: vec![0.0; cfg.n_v * cfg.head_v * cfg.head_k],
            seen: 0,
        }
    }

    /// Забыть контекст (новый диалог): состояния и история в ноль.
    pub fn reset(&mut self) {
        self.conv.iter_mut().for_each(|v| *v = 0.0);
        self.s.iter_mut().for_each(|v| *v = 0.0);
        self.seen = 0;
    }
}

/// Веса линейного слоя, которые нужны самому слою (после всех GEMV).
///
/// `qkv`, `z`, `beta`, `alpha` считаются матрицами модели, здесь — только то,
/// что применяется поэлементно.
#[derive(Debug, Clone)]
pub struct DeltaWeights {
    /// `ssm_conv1d.weight`: `[d_conv][conv_dim]` — тап 0 самый старый.
    pub conv1d: Vec<f32>,
    /// `ssm_dt.bias` (`n_v`).
    pub dt_bias: Vec<f32>,
    /// `ssm_a` — уже отрицательное `−exp(A_log)` (`n_v`).
    pub a: Vec<f32>,
    /// `ssm_norm.weight` (`head_v`) — вес gated RMSNorm.
    pub norm: Vec<f32>,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    // как ggml: log(1+e^x), но без переполнения на больших x
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// L2-норма по каждой голове: `x / max(‖x‖, eps)` — ровно как `ggml_l2_norm`
/// (`1.0f/fmaxf(sqrtf(sum), eps)`), а не `1/sqrt(Σx²+eps)`.
fn l2_norm_heads(x: &mut [f32], heads: usize, head_dim: usize, eps: f32) {
    for h in 0..heads {
        let off = h * head_dim;
        let mut ss = 0f32;
        for i in 0..head_dim {
            ss += x[off + i] * x[off + i];
        }
        let inv = 1.0 / ss.sqrt().max(eps);
        for i in 0..head_dim {
            x[off + i] *= inv;
        }
    }
}

/// Свёртка по времени (`ggml_ssm_conv`) + `silu`.
///
/// Ядро `conv1d` лежит **по тапу**: `conv1d[k*conv_dim + c]`. В GGUF тензор
/// `ssm_conv1d.weight` лежит наоборот — по каналу (`c[tap + channel*d_conv]`,
/// см. `ggml_compute_forward_ssm_conv_f32`), поэтому `load_layer` разворачивает
/// его при загрузке. Перепутать местами нельзя: длины совпадают, и проверки
/// формы такую ошибку не ловят — свёртка просто начинает брать веса соседних
/// каналов, а выход остаётся правдоподобным по величине.
pub fn conv_step(cfg: &DeltaCfg, conv1d: &[f32], qkv: &[f32], state: &mut DeltaState) -> Vec<f32> {
    let conv_dim = cfg.conv_dim();
    let hist = cfg.d_conv.saturating_sub(1);
    let mut conv_out = vec![0f32; conv_dim];
    for k in 0..cfg.d_conv {
        // окно: сначала история (самые старые), последний тап — текущий токен
        let src: &[f32] = match k.cmp(&hist) {
            std::cmp::Ordering::Less => &state.conv[k * conv_dim..(k + 1) * conv_dim],
            _ => qkv,
        };
        let taps = &conv1d[k * conv_dim..(k + 1) * conv_dim];
        for c in 0..conv_dim {
            conv_out[c] += taps[c] * src[c];
        }
    }
    if hist > 0 {
        state.conv.copy_within(conv_dim.., 0);
        state.conv[(hist - 1) * conv_dim..].copy_from_slice(qkv);
    }
    state.seen += 1;
    conv_out.iter_mut().for_each(|v| *v = silu(*v));
    conv_out
}

/// Один токен через линейный слой: `y = delta_net(qkv, z, β, α, state)`.
///
/// * `qkv` — сырая проекция `attn_qkv` (длина `conv_dim`), в порядке `[q|k|v]`;
/// * `z` — гейт `attn_gate` (длина `value_dim`);
/// * `beta_raw` / `alpha_raw` — проекции `ssm_beta` / `ssm_alpha` (по `n_v`);
/// * `state` — обновляется на месте (свёртка + `S`).
///
/// Возвращает вектор длиной `value_dim` (по головам v), который дальше
/// умножается на `ssm_out`.
pub fn step(
    cfg: &DeltaCfg,
    w: &DeltaWeights,
    qkv: &[f32],
    z: &[f32],
    beta_raw: &[f32],
    alpha_raw: &[f32],
    eps: f32,
    state: &mut DeltaState,
) -> Vec<f32> {
    let conv_dim = cfg.conv_dim();
    debug_assert_eq!(qkv.len(), conv_dim);
    debug_assert_eq!(z.len(), cfg.value_dim());
    debug_assert_eq!(state.conv.len(), cfg.d_conv.saturating_sub(1) * conv_dim);
    debug_assert_eq!(state.s.len(), cfg.n_v * cfg.head_v * cfg.head_k);

    // --- 1. свёртка по времени и silu ---
    let conv_out = conv_step(cfg, &w.conv1d, qkv, state);

    // --- 2. q/k/v из свёртки, L2 по головам ---
    let kdim = cfg.key_dim();
    let vdim = cfg.value_dim();
    let mut q = conv_out[..kdim].to_vec();
    let mut k = conv_out[kdim..2 * kdim].to_vec();
    let v = &conv_out[2 * kdim..2 * kdim + vdim];
    l2_norm_heads(&mut q, cfg.n_k, cfg.head_k, eps);
    l2_norm_heads(&mut k, cfg.n_k, cfg.head_k, eps);

    let scale = 1.0 / (cfg.head_k as f32).sqrt();
    let per_k = cfg.v_per_k();
    let mut out = vec![0f32; vdim];
    // буферы под одну голову
    let mut decayed = vec![0f32; cfg.head_k];
    let mut delta = vec![0f32; cfg.head_v];

    for hv in 0..cfg.n_v {
        // раскладка головы v: в GGUF value-головы переставлены из «группами по
        // k» в «плиткой», поэтому голова q/k для v-головы hv — это hv % n_k
        // (см. `_LinearAttentionVReorderBase` в конвертере llama.cpp).
        let hk = hv % cfg.n_k.max(1);
        let _ = per_k;
        let qh = &q[hk * cfg.head_k..(hk + 1) * cfg.head_k];
        let kh = &k[hk * cfg.head_k..(hk + 1) * cfg.head_k];
        let vh = &v[hv * cfg.head_v..(hv + 1) * cfg.head_v];

        let beta = sigmoid(beta_raw[hv]);
        let gate = w.a[hv] * softplus(alpha_raw[hv] + w.dt_bias[hv]);
        let decay = gate.exp();

        let base = hv * cfg.head_v * cfg.head_k;
        for j in 0..cfg.head_v {
            let row = base + j * cfg.head_k;
            // A: затухание старого состояния и свёртка с k
            let mut dot = 0f32;
            for i in 0..cfg.head_k {
                let s = state.s[row + i] * decay;
                decayed[i] = s;
                dot += s * kh[i];
            }
            // delta-правило: сколько «не хватает» от v
            delta[j] = (vh[j] - dot) * beta;
            // B: обновление строки и чтение по q
            let mut acc = 0f32;
            for i in 0..cfg.head_k {
                let s = decayed[i] + kh[i] * delta[j];
                state.s[row + i] = s;
                acc += s * qh[i];
            }
            out[hv * cfg.head_v + j] = acc * scale;
        }
    }

    // --- 3. gated RMSNorm: rms(y) * silu(z), по головам ---
    for hv in 0..cfg.n_v {
        let off = hv * cfg.head_v;
        let mut ss = 0f32;
        for j in 0..cfg.head_v {
            ss += out[off + j] * out[off + j];
        }
        let inv = 1.0 / (ss / cfg.head_v as f32 + eps).sqrt();
        for j in 0..cfg.head_v {
            let g = silu(z[off + j]);
            out[off + j] = out[off + j] * inv * w.norm[j] * g;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(d_conv: usize, n_k: usize, n_v: usize, head_k: usize, head_v: usize) -> DeltaCfg {
        DeltaCfg { d_conv, n_k, n_v, head_k, head_v }
    }

    /// Свёртка берёт тап `k` **того же канала** и окно «от старых к новым».
    /// Ядро 2, тап 0 = [2, 3], тап 1 = [1, 0.5]. Токен 1 (qkv = [1, 2, 0])
    /// видит только тап 1 (истории ещё нет) → [1, 1]; токен 2 (qkv = [0, 0, 0])
    /// видит тап 0 от токена 1 → [2, 6].
    #[test]
    fn conv_uses_same_channel_taps() {
        let c = cfg(2, 1, 1, 1, 1); // conv_dim = 2*1 + 1 = 3
        let w = [2.0, 3.0, 0.0, 1.0, 0.5, 0.0];
        let mut st = DeltaState::new(&c);
        let first = conv_step(&c, &w, &[1.0, 2.0, 0.0], &mut st);
        assert!((first[0] - silu(1.0)).abs() < 1e-6, "{first:?}");
        assert!((first[1] - silu(1.0)).abs() < 1e-6, "{first:?}");
        let second = conv_step(&c, &w, &[0.0, 0.0, 0.0], &mut st);
        assert!((second[0] - silu(2.0)).abs() < 1e-6, "{second:?}");
        assert!((second[1] - silu(6.0)).abs() < 1e-6, "{second:?}");
    }

    /// Игрушечный слой 1×1×1×1: руками считается вся цепочка (silu → L2 →
    /// delta-правило → gated norm). Нужен, чтобы ловить именно арифметику, а не
    /// «код компилируется».
    #[test]
    fn one_head_step_matches_hand_computation() {
        let c = cfg(1, 1, 1, 1, 1);
        let w = DeltaWeights {
            conv1d: vec![1.0; c.conv_dim()], // ядро 1 — свёртка = вход
            dt_bias: vec![0.0],
            a: vec![-1.0],
            norm: vec![1.0],
        };
        let mut st = DeltaState::new(&c);
        // q=2, k=1, v=1 → после silu: q=2σ(2)=1.76159, k=σ(1)=0.73106, v=0.73106;
        // L2 по голове из одного элемента делает q и k единицами, v не нормируется.
        // β=sigmoid(0)=0.5, decay=exp(−softplus(0))=0.5, состояние пустое:
        //   δ=(0.73106−0)·0.5=0.36553; S=1·δ; out=S·1=0.36553
        // gated RMSNorm: rms(0.36553)=|0.36553| → 1; z=20 → silu(20)≈20 → 20.
        let out = step(&c, &w, &[2.0, 1.0, 1.0], &[20.0], &[0.0], &[0.0], 1e-6, &mut st);
        assert!((out[0] - 20.0).abs() < 0.05, "out = {}", out[0]);
        assert!((st.s[0] - 0.36553).abs() < 1e-4, "состояние = {}", st.s[0]);
    }

    /// Затухание: с пустым входом состояние умножается на exp(gate) < 1.
    #[test]
    fn state_decays_when_input_is_zero() {
        let c = cfg(1, 1, 1, 1, 1);
        let w = DeltaWeights {
            conv1d: vec![1.0; c.conv_dim()],
            dt_bias: vec![0.0],
            a: vec![-1.0],
            norm: vec![1.0],
        };
        let mut st = DeltaState::new(&c);
        st.s[0] = 1.0;
        // alpha=0, dt=0 → softplus(0)=ln2, gate=−ln2, decay=0.5
        let _ = step(&c, &w, &[0.0, 0.0, 0.0], &[0.0], &[0.0], &[0.0], 1e-6, &mut st);
        assert!((st.s[0] - 0.5).abs() < 1e-6, "state = {}", st.s[0]);
    }

    /// Свёртка: тап 0 — самый старый. Ядро [1,0] при d_conv=2 читает историю,
    /// [0,1] — текущий токен; история сдвигается на каждом шаге.
    #[test]
    fn convolution_reads_history_from_oldest_to_newest() {
        let c = cfg(2, 1, 1, 1, 1);
        // три канала (q|k|v): тап 0 = история, тап 1 = текущий токен
        let w = DeltaWeights {
            conv1d: vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            dt_bias: vec![0.0],
            a: vec![-1.0],
            norm: vec![1.0],
        };
        let mut st = DeltaState::new(&c);
        assert_eq!(st.conv.len(), 3, "одна строка истории на 3 канала");

        // первый токен: истории ещё нет → свёртка нулевая, в историю лёг токен
        let _ = step(&c, &w, &[1.0, 1.0, 1.0], &[0.0], &[0.0], &[0.0], 1e-6, &mut st);
        assert_eq!(st.conv, vec![1.0, 1.0, 1.0]);
        assert_eq!(st.seen, 1);

        // второй токен нулевой, а ядро читает историю → это первый токен
        let out = step(&c, &w, &[0.0, 0.0, 0.0], &[0.0], &[0.0], &[0.0], 1e-6, &mut st);
        assert_eq!(st.conv, vec![0.0, 0.0, 0.0], "история сдвинулась на текущий токен");
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// Сколько value-голов на одну k-голову — и что `hv % n_k` даёт верную пару.
    #[test]
    fn v_heads_map_to_k_heads_in_tiles() {
        let c = cfg(1, 2, 4, 2, 2);
        assert_eq!(c.v_per_k(), 2);
        assert_eq!(c.key_dim(), 4);
        assert_eq!(c.value_dim(), 8);
        assert_eq!(c.conv_dim(), 16);
        // плитка: [v0(k0), v1(k1), v2(k0), v3(k1)] — именно это делает конвертер
        let map: Vec<usize> = (0..4).map(|hv| hv % 2).collect();
        assert_eq!(map, vec![0, 1, 0, 1]);
    }

    #[test]
    fn reset_forgets_context() {
        let c = cfg(3, 2, 2, 4, 4);
        let mut st = DeltaState::new(&c);
        st.s.iter_mut().for_each(|v| *v = 1.0);
        st.conv.iter_mut().for_each(|v| *v = 2.0);
        st.seen = 7;
        st.reset();
        assert!(st.s.iter().all(|v| *v == 0.0));
        assert!(st.conv.iter().all(|v| *v == 0.0));
        assert_eq!(st.seen, 0);
    }
}
