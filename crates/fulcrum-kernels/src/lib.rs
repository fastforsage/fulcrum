//! Fulcrum E2 — CPU-эталон (f32): «медленно, но правильно».
//!
//! Ядра: tiled GEMM, numerically-stable softmax, single-head attention
//! (causal mask), RMSNorm, top-k MoE-гейт. Наивные реализации в тестах
//! сверяются с аналитическими значениями и независимым ijk-пересчётом.

pub mod quant;
pub mod simd;
mod iq2xxs_tables;
#[cfg(test)]
mod tables_tests;

/// C[m,n] = A[m,k] · B[k,n]. Тайлинг8×8, ikj-обход (кэш по n).
pub fn matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, c: &mut [f32]) {
    assert_eq!(a.len(), m * k, "A");
    assert_eq!(b.len(), k * n, "B");
    assert_eq!(c.len(), m * n, "C");
    c.fill(0.0);
    const T: usize = 8;
    for i0 in (0..m).step_by(T) {
        for j0 in (0..n).step_by(T) {
            for p in 0..k {
                let b_row = &b[p * n..(p + 1) * n];
                for i in i0..(i0 + T).min(m) {
                    let av = a[i * k + p];
                    if av == 0.0 {
                        continue;
                    }
                    let c_row = &mut c[i * n..(i + 1) * n];
                    for j in j0..(j0 + T).min(n) {
                        c_row[j] += av * b_row[j];
                    }
                }
            }
        }
    }
}

/// Softmax на месте: max-subtraction (стабильность) + нормировка.
pub fn softmax(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// RMSNorm на месте: x / sqrt(mean(x²) + eps) · weight не берём (эталон).
pub fn rms_norm(x: &mut [f32], eps: f32) {
    assert!(!x.is_empty());
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Single-head attention: out[tq,d] = softmax(q_i·k_j/√d [+mask]) · V.
/// `causal`: позиция i видит только j ≤ i (если tk ≥ tq; иначе j ≤ i+tk-tq).
pub fn attention_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tq: usize,
    tk: usize,
    d: usize,
    causal: bool,
    out: &mut [f32],
) {
    assert_eq!(q.len(), tq * d, "q");
    assert_eq!(k.len(), tk * d, "k");
    assert_eq!(v.len(), tk * d, "v");
    assert_eq!(out.len(), tq * d, "out");
    let scale = 1.0 / (d as f32).sqrt();
    let mut scores = vec![0f32; tk];
    for i in 0..tq {
        for j in 0..tk {
            let mut acc = 0.0f32;
            for t in 0..d {
                acc += q[i * d + t] * k[j * d + t];
            }
            scores[j] = acc * scale;
        }
        let len = if causal {
            let shift = tk.saturating_sub(tq);
            (i + shift + 1).min(tk)
        } else {
            tk
        };
        softmax(&mut scores[..len]);
        for t in 0..d {
            let mut acc = 0.0f32;
            for j in 0..len {
                acc += scores[j] * v[j * d + t];
            }
            out[i * d + t] = acc;
        }
    }
}

/// Top-k индексы по убыванию logits (стабильная сортировка).
pub fn topk_indices(logits: &[f32], k: usize) -> Vec<usize> {
    assert!(k <= logits.len());
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(k);
    idx
}

/// MoE-гейт: top-k экспертов + softmax-веса по отобранным logits.
pub fn moe_gate(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let idx = topk_indices(logits, k);
    let mut w: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
    softmax(&mut w);
    (idx, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Детерминированный LCG: значения в [-1, 1).
    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32; // [0,1)
            u * 2.0 - 1.0
        }
    }

    fn rand_mat(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng(seed);
        (0..rows * cols).map(|_| r.next_f32()).collect()
    }

    /// Наивный ijk-эталон (независимый обход от рабочего tiled).
    fn naive_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
        c
    }

    #[test]
    fn matmul_matches_naive() {
        let (m, k, n) = (40, 32, 24);
        let a = rand_mat(m, k, 1);
        let b = rand_mat(k, n, 2);
        let mut c = vec![0f32; m * n];
        matmul_f32(&a, &b, m, k, n, &mut c);
        let expected = naive_matmul(&a, &b, m, k, n);
        for (x, y) in c.iter().zip(&expected) {
            assert!((x - y).abs() < 1e-4, "{x} != {y}");
        }
    }

    #[test]
    fn matmul_identity() {
        // A · I = A
        let a = rand_mat(5, 5, 3);
        let mut eye = vec![0f32; 25];
        for i in 0..5 {
            eye[i * 5 + i] = 1.0;
        }
        let mut c = vec![0f32; 25];
        matmul_f32(&a, &eye, 5, 5, 5, &mut c);
        for (x, y) in c.iter().zip(&a) {
            assert!((x - y).abs() < 1e-6);
        }
    }

    #[test]
    fn softmax_values() {
        let mut v = [1.0f32, 2.0, 3.0];
        softmax(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        // ручной расчёт: e^1,e^2,e^3 / Σ
        let (a, b, c) = (1.0f32.exp(), 2.0f32.exp(), 3.0f32.exp());
        let s = a + b + c;
        assert!((v[0] - a / s).abs() < 1e-6);
        assert!((v[2] - c / s).abs() < 1e-6);
        // стабильность на больших числах
        let mut big = [1000.0f32, 1001.0, 1002.0];
        softmax(&mut big);
        assert!(big.iter().all(|x| x.is_finite()));
        assert!((big.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_unit_variance() {
        let mut x = [3.0f32, 4.0];
        rms_norm(&mut x, 1e-6);
        // mean(x²)=12.5 → масштаб 1/√12.5
        let scale = 1.0f32 / 12.5f32.sqrt();
        assert!((x[0] - 3.0 * scale).abs() < 1e-5);
        assert!((x[1] - 4.0 * scale).abs() < 1e-5);
        let ms = x.iter().map(|v| v * v).sum::<f32>() / 2.0;
        assert!((ms - 1.0).abs() < 1e-5);
    }

    #[test]
    fn attention_causal_hand_computed() {
        // d=2, tq=tk=2, q=[[1,0],[1,0]], k=v=[[1,0],[0,1]]
        let q = [1.0f32, 0.0, 1.0, 0.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let mut out = [0f32; 4];
        attention_f32(&q, &k, &v, 2, 2, 2, true, &mut out);
        let sc = 1.0f32 / 2.0f32.sqrt();
        // i=0: видит только j=0 → out0 = v0
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[1] - 0.0).abs() < 1e-5);
        // i=1: scores=[sc, 0] → softmax=[e^sc/(e^sc+1), 1/(e^sc+1)]
        let e = sc.exp();
        let w0 = e / (e + 1.0);
        let w1 = 1.0 / (e + 1.0);
        assert!((out[2] - (w0 * 1.0 + w1 * 0.0)).abs() < 1e-5);
        assert!((out[3] - (w0 * 0.0 + w1 * 1.0)).abs() < 1e-5);
    }

    #[test]
    fn attention_full_vs_causal_differs() {
        let q = [1.0f32, 0.0, 1.0, 0.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let mut full = [0f32; 4];
        let mut causal = [0f32; 4];
        attention_f32(&q, &k, &v, 2, 2, 2, false, &mut full);
        attention_f32(&q, &k, &v, 2, 2, 2, true, &mut causal);
        // первая строка в full видит оба ключа — отличается от causal
        assert!((full[0] - causal[0]).abs() > 1e-3);
    }

    #[test]
    fn moe_gate_topk_softmax() {
        let logits = [0.1f32, 0.9, 0.3, 0.5];
        let (idx, w) = moe_gate(&logits, 2);
        assert_eq!(idx, vec![1, 3]);
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        // softmax([0.9, 0.5])
        let e0 = 0.9f32.exp();
        let e1 = 0.5f32.exp();
        assert!((w[0] - e0 / (e0 + e1)).abs() < 1e-6);
    }

    #[test]
    fn topk_order() {
        let logits = [0.1f32, -0.5, 0.3, 0.3, 0.2];
        assert_eq!(topk_indices(&logits, 3), vec![2, 3, 4]); // равные — стабильны
    }
}
