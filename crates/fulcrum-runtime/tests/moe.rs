//! MoE-путь (`qwen3moe`): эксперты вместо плотной FFN, QK-нормы, head_dim.
//!
//! Настоящие 30B-A3B в тесты не влезают, поэтому проверяем то, что можно
//! проверить точно: формы, выбор экспертов, нормировку весов и — главное —
//! эквивалентность плотной FFN модели с одним-единственным экспертом.

use fulcrum_runtime::llama::LlamaModel;
use fulcrum_testkit::{Synth, SynthMoe};

fn tiny_moe() -> SynthMoe {
    SynthMoe::tiny()
}

#[test]
fn moe_config_read_from_gguf() {
    let path = tiny_moe().gguf().write("moe-config");
    let m = LlamaModel::load(&path).expect("модель должна загрузиться");
    let c = &m.cfg;
    assert!(c.is_moe());
    assert_eq!(c.n_expert, 4);
    assert_eq!(c.n_expert_used, 2);
    assert_eq!(c.d_ff_exp, 64);
    assert_eq!(c.head_dim, 32, "head_dim должен браться из внимания, а не d_model/n_heads");
    assert_ne!(c.head_dim, c.d_model / c.n_heads);
    assert!(c.qk_norm, "у модели есть attn_q_norm");
    assert_eq!(c.n_heads, 4);
}

#[test]
fn moe_forward_is_finite_and_deterministic() {
    let path = tiny_moe().gguf().write("moe-forward");
    let mut m = LlamaModel::load(&path).expect("загрузка");
    let a = m.forward(3, 0);
    m.reset();
    let b = m.forward(3, 0);
    assert_eq!(a.len(), m.vocab());
    assert!(a.iter().all(|v| v.is_finite()), "в логитах не числа");
    assert_eq!(a, b, "прогон должен быть воспроизводим");
    // разные токены — разные логиты (маршрутизатор и эксперты реально влияют)
    let c = m.forward(4, 1);
    assert!(a.iter().zip(&c).any(|(x, y)| (x - y).abs() > 1e-6));
}

/// Сильнейшая проверка графа: MoE с одним экспертом и top-1 обязан совпасть
/// с плотной llama на тех же весах (вес эксперта = 1.0, softmax из одного).
#[test]
fn single_expert_moe_equals_dense_llama() {
    let dense_spec = Synth {
        d_model: 256,
        n_layers: 1,
        n_heads: 4,
        n_kv: 2,
        d_ff: 64,
        n_vocab: 64,
        ctx: 32,
    };
    let moe_spec = SynthMoe {
        base: dense_spec,
        n_expert: 1,
        n_used: 1,
        d_ff_exp: 64,
        head_dim: None,
        qk_norm: false,
    };
    let dense = LlamaModel::load(&dense_spec.gguf().write("eq-dense")).expect("плотная");
    let moe = LlamaModel::load(&moe_spec.gguf().write("eq-moe")).expect("moe");
    assert!(!dense.cfg.is_moe());
    assert!(moe.cfg.is_moe());

    let mut dense = dense;
    let mut moe = moe;
    let a = dense.forward(5, 0);
    let b = moe.forward(5, 0);
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!(
            (x - y).abs() <= 1e-4 * x.abs().max(1.0),
            "логит {i}: плотная {x}, moe {y}"
        );
    }
}

#[test]
fn moe_with_q4k_and_q6k_experts_loads() {
    // реальные 30B-A3B: эксперты в Q4_K/Q6_K, тензоры трёхмерные
    let spec = SynthMoe {
        base: Synth { d_model: 256, n_layers: 1, n_heads: 4, n_kv: 2, d_ff: 256, n_vocab: 64, ctx: 32 },
        n_expert: 4,
        n_used: 2,
        d_ff_exp: 256,
        head_dim: Some(64),
        qk_norm: true,
    };
    for (dtype, tag) in [(fulcrum_testkit::DT_Q4_K, "q4k"), (fulcrum_testkit::DT_Q6_K, "q6k")] {
        let path = spec.gguf_experts_quantized(dtype).write(&format!("moe-{tag}"));
        let mut m = LlamaModel::load(&path)
            .unwrap_or_else(|e| panic!("{tag}: загрузка: {e}\n(эксперты в k-кванте)"));
        let logits = m.forward(7, 0);
        assert!(logits.iter().all(|v| v.is_finite()), "{tag}: в логитах не числа");
    }
}

#[test]
fn router_weights_sum_to_one_and_top_k() {
    let path = tiny_moe().gguf().write("moe-route");
    let m = LlamaModel::load(&path).expect("загрузка");
    let h: Vec<f32> = (0..m.cfg.d_model).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect();
    let (idx, w) = m.route(0, &h).expect("слой 0 — MoE");
    assert_eq!(idx.len(), 2, "top-2");
    assert!(idx[0] != idx[1], "эксперты не повторяются");
    let sum: f32 = w.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "веса нормированы: {sum}");
    assert!(w[0] >= w[1], "первый вес — самый большой: {w:?}");
    // у плотной модели маршрутизатора нет
    let dense = Synth { d_model: 256, n_layers: 1, n_heads: 4, n_kv: 2, d_ff: 64, n_vocab: 64, ctx: 32 };
    let d = LlamaModel::load(&dense.gguf().write("moe-route-dense")).expect("плотная");
    assert!(d.route(0, &h).is_none());
}

#[test]
fn expert_ranges_cover_all_expert_bytes() {
    // Диапазоны для mlock: по три матрицы на слой, без пересечений,
    // и в сумме — ровно то, что обещает размер эксперта × число экспертов.
    let spec = SynthMoe {
        base: Synth {
            d_model: 256,
            n_layers: 2,
            n_heads: 4,
            n_kv: 2,
            d_ff: 64,
            n_vocab: 64,
            ctx: 32,
        },
        ..SynthMoe::tiny()
    };
    let path = spec.gguf().write("mlock-ranges");
    let m = LlamaModel::load(&path).expect("загрузка");
    assert!(m.cfg.is_moe());

    let mut ranges = m.expert_ranges();
    assert_eq!(ranges.len(), 2 * 3, "два слоя × три матрицы экспертов");
    ranges.sort();
    // трёх матриц по 4 эксперта: gate/up [256×64], down [64×256]
    let per_expert = 3 * 256 * 64 * 4;
    let total: usize = ranges.iter().map(|(_, l)| *l).sum();
    assert_eq!(total, 2 * 4 * per_expert, "сумма диапазонов");

    // диапазоны не пересекаются и лежат внутри файла
    let size = std::fs::metadata(&path).expect("размер").len() as usize;
    let mut end_prev = 0;
    for (off, len) in &ranges {
        assert!(*off >= end_prev, "пересечение на {off}");
        assert!(off + len <= size, "диапазон за файлом");
        end_prev = off + len;
    }
}

#[test]
fn mlock_reports_honestly_for_experts() {
    let path = SynthMoe::tiny().gguf().write("mlock-experts");
    let m = LlamaModel::load(&path).expect("загрузка");
    let rep = m.lock_experts();
    assert!(rep.requested > 0, "эксперты есть — просить есть что");
    assert!(rep.locked <= rep.requested, "нельзя зафиксировать больше, чем просили");
    let text = rep.describe();
    assert!(text.contains("mlock"), "{text}");
    if !rep.full() {
        let e = rep.error.as_ref().expect("отказ обязан быть объяснён");
        assert!(e.contains("ulimit") || e.contains("memlock"), "{e}");
    }
}
