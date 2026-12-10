//! Спекулятивное декодирование: проверка черновика.
//!
//! Идея одна на все источники черновиков — MTP-голову внутри модели, отдельную
//! draft-модель (dflash), обычную n-грамму. Источник даёт `k` токенов, целевая
//! модель за **один** проход считает логиты для всех `k+1` позиций, и здесь
//! («ядро») решается, сколько токенов можно принять. Если проверка сделана
//! неправильно, модель не падает — она начинает врать в распределении. Поэтому
//! здесь отдельный модуль без зависимостей от графа и с тестами на числах.
//!
//! Схема приёма — стандартная (Leviathan et al., Chen et al.):
//!
//! * жадный режим: принимаем, пока `argmax p_i == черновик_i`;
//! * с температурой: черновик `d` принимается с вероятностью
//!   `min(1, p_i(d) / q_i(d))`, иначе берём токен из остатка
//!   `norm(max(0, p_i − q_i))` и на этом черновик кончается;
//! * все приняты — добавляем ещё один токен из распределения цели на последней
//!   позиции (`p_k`), потому что он всё равно посчитан.
//!
//! Такой приём сохраняет распределение целевой модели: суммарная вероятность
//! каждого токена остаётся `p_i`, просто часть токенов приходит бесплатно.

/// Настройки сэмплера. `temp == 0` — жадный режим.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    pub temp: f32,
    /// 0 — без ограничения.
    pub top_k: usize,
    /// 1.0 — без ограничения.
    pub top_p: f32,
}

impl Default for Sampler {
    fn default() -> Self {
        Self { temp: 1.0, top_k: 0, top_p: 1.0 }
    }
}

impl Sampler {
    pub const fn greedy() -> Self {
        Self { temp: 0.0, top_k: 0, top_p: 1.0 }
    }

    pub fn is_greedy(&self) -> bool {
        self.temp <= 0.0
    }

    /// Вероятности из логитов: температура, top-k, top-p, нормировка.
    pub fn probs(&self, logits: &[f32]) -> Vec<f32> {
        if self.is_greedy() {
            let mut p = vec![0.0; logits.len()];
            if let Some(i) = argmax(logits) {
                p[i] = 1.0;
            }
            return p;
        }
        let t = self.temp;
        let mut p: Vec<f32> = logits.iter().map(|&l| (l / t).exp()).collect();
        if let Some(mx) = p.iter().cloned().fold(None, |a: Option<f32>, b| Some(a.map_or(b, |a| a.max(b)))) {
            if !mx.is_finite() || mx <= 0.0 {
                // вырожденные логиты (NaN/-inf): честнее отдать равномерное,
                // чем тихо получить нули и деление на ноль ниже
                let n = p.len().max(1) as f32;
                return vec![1.0 / n; p.len()];
            }
        }
        let sum: f32 = p.iter().sum();
        if sum > 0.0 && sum.is_finite() {
            for v in &mut p {
                *v /= sum;
            }
        }
        if self.top_k > 0 && self.top_k < p.len() {
            let mut idx: Vec<usize> = (0..p.len()).collect();
            idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal));
            let keep = self.top_k;
            let mut mask = vec![0f32; p.len()];
            for &i in idx.iter().take(keep) {
                mask[i] = p[i];
            }
            p = mask;
        }
        if self.top_p < 1.0 {
            let mut idx: Vec<usize> = (0..p.len()).collect();
            idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal));
            let mut acc = 0.0;
            let mut mask = vec![0f32; p.len()];
            for &i in &idx {
                if acc >= self.top_p {
                    break;
                }
                mask[i] = p[i];
                acc += p[i];
            }
            p = mask;
        }
        let sum: f32 = p.iter().sum();
        if sum > 0.0 && sum.is_finite() {
            for v in &mut p {
                *v /= sum;
            }
        }
        p
    }
}

fn argmax(xs: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in xs.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        match best {
            Some((_, b)) if v <= b => {}
            _ => best = Some((i, v)),
        }
    }
    best.map(|(i, _)| i)
}

/// Быстрый детерминированный ГПСЧ: тесты должны повторяться, а тянуть
/// зависимость ради пары вызовов на токен незачем.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Равномерное на [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Токен из распределения (предполагается нормированным).
    pub fn sample(&mut self, p: &[f32]) -> u32 {
        let r = self.next_f32();
        let mut acc = 0.0;
        for (i, &v) in p.iter().enumerate() {
            acc += v;
            if r < acc {
                return i as u32;
            }
        }
        // из-за округления сумма может чуть не дотянуть до 1.0
        p.iter().rposition(|&v| v > 0.0).unwrap_or(0) as u32
    }
}

/// Черновик: токены и (для не-жадного режима) их вероятности у источника.
#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub tokens: Vec<u32>,
    /// `probs[i]` — вероятность `tokens[i]` у черновика. Пусто — считаем 1.0,
    /// то есть «черновик уверен»; для MTP так и есть, он берёт argmax.
    pub probs: Vec<f32>,
}

impl Draft {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self { tokens, probs: Vec::new() }
    }

    pub fn with_probs(tokens: Vec<u32>, probs: Vec<f32>) -> Self {
        Self { tokens, probs }
    }
}

/// Итог проверки.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verified {
    /// Сколько токенов черновика принято.
    pub accepted: usize,
    /// Следующий токен — от цели (принятый «бонус» или замена отказанному).
    pub token: u32,
}

impl Verified {
    /// Сколько токенов дал один проход цели: принятые + один свой.
    pub fn produced(&self) -> usize {
        self.accepted + 1
    }
}

/// Проверить черновик по логитам цели.
///
/// `target_logits[i]` — логиты цели на позиции, где стоял бы `draft.tokens[i]`;
/// элементов должно быть **на один больше**, чем токенов (последний — бонус).
pub fn verify(
    target_logits: &[Vec<f32>],
    draft: &Draft,
    sampler: &Sampler,
    rng: &mut Rng,
) -> Verified {
    assert!(
        target_logits.len() > draft.tokens.len(),
        "нужно {} наборов логитов (черновик {} + бонус), пришло {}",
        draft.tokens.len() + 1,
        draft.tokens.len(),
        target_logits.len()
    );

    if sampler.is_greedy() {
        for (i, &d) in draft.tokens.iter().enumerate() {
            match argmax(&target_logits[i]) {
                Some(t) if t as u32 == d => continue,
                other => {
                    // argmax не определился (все NaN) — оставляем токен черновика
                    let token = other.unwrap_or(d as usize) as u32;
                    return Verified { accepted: i, token };
                }
            }
        }
        let last = draft.tokens.len();
        let token = argmax(&target_logits[last]).unwrap_or(0) as u32;
        return Verified { accepted: last, token };
    }

    for (i, &d) in draft.tokens.iter().enumerate() {
        let p = sampler.probs(&target_logits[i]);
        let di = d as usize;
        let pd = p.get(di).copied().unwrap_or(0.0);
        let qd = draft.probs.get(i).copied().unwrap_or(1.0).max(f32::MIN_POSITIVE);
        // min(1, p/q) — вероятность принять
        let accept = (pd / qd).min(1.0);
        if rng.next_f32() < accept {
            continue;
        }
        // отказ: берём из остатка max(0, p − q). Точного q цели у нас нет —
        // известна только вероятность самого черновика, поэтому вычитаем её
        // из его же токена, а остальные компоненты черновика считаем нулевыми.
        let mut resid: Vec<f32> = p.clone();
        if let Some(qi) = draft.probs.get(i) {
            // известна только вероятность самого черновика; остальные компоненты
            // черновика аппроксимируем нулём — тогда остаток = p с вычтенной
            // вероятностью черновика в его токене
            resid[di] = (resid[di] - qi).max(0.0);
        }
        let sum: f32 = resid.iter().sum();
        let token = if sum > 0.0 {
            for v in &mut resid {
                *v /= sum;
            }
            rng.sample(&resid)
        } else {
            rng.sample(&p)
        };
        return Verified { accepted: i, token };
    }

    let last = draft.tokens.len();
    let p = sampler.probs(&target_logits[last]);
    Verified { accepted: last, token: rng.sample(&p) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(hot: &[(usize, f32)], n: usize) -> Vec<f32> {
        let mut v = vec![0.0; n];
        for &(i, x) in hot {
            v[i] = x;
        }
        v
    }

    /// Жадный приём: совпало — идём дальше, разошлось — заменяем.
    #[test]
    fn greedy_accepts_prefix_and_replaces_first_mismatch() {
        let t = vec![
            logits(&[(5, 10.0)], 8),
            logits(&[(7, 10.0)], 8),
            logits(&[(2, 10.0)], 8),
        ];
        let d = Draft::new(vec![5, 7]);
        let mut rng = Rng::new(1);
        let v = verify(&t, &d, &Sampler::greedy(), &mut rng);
        assert_eq!(v, Verified { accepted: 2, token: 2 }, "оба приняты, бонус из последней позиции");
        assert_eq!(v.produced(), 3);

        let d = Draft::new(vec![5, 6]); // второй токен не тот
        let v = verify(&t, &d, &Sampler::greedy(), &mut rng);
        assert_eq!(v, Verified { accepted: 1, token: 7 });
    }

    /// Пустой черновик — обычное декодирование: один токен из цели.
    #[test]
    fn empty_draft_is_plain_decoding() {
        let t = vec![logits(&[(3, 5.0)], 8)];
        let mut rng = Rng::new(2);
        let v = verify(&t, &Draft::new(vec![]), &Sampler::greedy(), &mut rng);
        assert_eq!(v, Verified { accepted: 0, token: 3 });
    }

    /// Если цель даёт на месте черновика нулевую вероятность — отказ
    /// обязателен, и замена берётся из цели, а не из черновика.
    #[test]
    fn zero_target_probability_always_rejects() {
        let t = vec![
            logits(&[(4, 20.0), (1, 0.0)], 8), // цель хочет 4, а не 1
            logits(&[(4, 20.0)], 8),
        ];
        let d = Draft::with_probs(vec![1], vec![0.9]);
        let mut rng = Rng::new(3);
        let v = verify(&t, &d, &Sampler { temp: 1.0, top_k: 0, top_p: 1.0 }, &mut rng);
        assert_eq!(v.accepted, 0);
        assert_eq!(v.token, 4, "замена должна прийти из распределения цели");
    }

    /// Совпавшие распределения — черновик принимается всегда (p/q = 1).
    #[test]
    fn identical_distributions_accept_everything() {
        let s = Sampler { temp: 1.0, top_k: 0, top_p: 1.0 };
        let l = vec![1.0, 2.0, 3.0, 4.0];
        let p = s.probs(&l);
        let t = vec![l.clone(), l.clone(), l.clone()];
        let d = Draft::with_probs(vec![3, 3], vec![p[3], p[3]]);
        let mut rng = Rng::new(4);
        let v = verify(&t, &d, &s, &mut rng);
        assert_eq!(v.accepted, 2, "p/q == 1 везде, отказов быть не может");
    }

    /// Вероятность отказа растёт, когда черновик уверен сильнее цели:
    /// это и есть смысл проверки (иначе выборка смещается).
    #[test]
    fn overconfident_draft_is_rejected_more_often() {
        let s = Sampler { temp: 1.0, top_k: 0, top_p: 1.0 };
        let l = vec![0.0, 1.0, 0.0, 0.0];
        let p = s.probs(&l);
        let t = vec![l.clone(), l.clone()];
        let mut accepted_shy = 0;
        let mut accepted_bold = 0;
        for seed in 0..2000 {
            let mut rng = Rng::new(seed);
            let d = Draft::with_probs(vec![1], vec![p[1]]); // честная уверенность
            accepted_shy += verify(&t, &d, &s, &mut rng).accepted;
            let mut rng = Rng::new(seed);
            let d = Draft::with_probs(vec![1], vec![0.99]); // завышенная
            accepted_bold += verify(&t, &d, &s, &mut rng).accepted;
        }
        assert_eq!(accepted_shy, 2000, "честный черновик принимается всегда");
        assert!(
            accepted_bold < 1200,
            "завышенная уверенность должна давать заметные отказы, принято {accepted_bold}/2000"
        );
    }

    /// Сэмплер: жадный режим — дельта на argmax, температура сохраняет сумму.
    #[test]
    fn sampler_basics_hold() {
        let l = vec![1.0, 3.0, 2.0];
        let g = Sampler::greedy().probs(&l);
        assert_eq!(g, vec![0.0, 1.0, 0.0]);

        let s = Sampler { temp: 0.7, top_k: 0, top_p: 1.0 };
        let p = s.probs(&l);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(p[1] > p[2] && p[2] > p[0]);

        // top_k = 1 в не-жадном режиме эквивалентен жадному
        let s = Sampler { temp: 1.0, top_k: 1, top_p: 1.0 };
        assert_eq!(s.probs(&l), vec![0.0, 1.0, 0.0]);
    }

    /// ГПСЧ не должен залипать и должен давать разные значения.
    #[test]
    fn rng_is_not_degenerate() {
        let mut rng = Rng::new(7);
        let xs: Vec<f32> = (0..1000).map(|_| rng.next_f32()).collect();
        assert!(xs.iter().all(|&x| (0.0..1.0).contains(&x)));
        let mean = xs.iter().sum::<f32>() / xs.len() as f32;
        assert!((mean - 0.5).abs() < 0.05, "среднее {mean}");
        assert!(xs.windows(2).any(|w| w[0] != w[1]));
    }
}
