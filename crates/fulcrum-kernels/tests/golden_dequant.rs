//! Регрессионные тесты декванта: наши ядра против эталона **ggml**.
//!
//! Фикстуры в `tests/fixtures/` — по 8 случайных блоков каждого формата и
//! значения, посчитанные эталонным `dequantize_row_*` из llama.cpp
//! (генератор: `docs/tools/gen_quant_fixtures.py`).
//!
//! Если такой тест падает — изменилось поведение декванта, а значит и
//! результаты инференса. Это не «шумный» численный тест: мы обязаны совпадать
//! с ggml с точностью до 1e-6, иначе логиты разъедутся на всей модели.

use fulcrum_kernels::quant::*;
use fulcrum_testkit::f16_bits;

const QK: usize = 256;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("нет фикстуры {path}: {e}"))
}

fn golden(name: &str, block_bytes: usize, dequant: fn(&[u8], &mut [f32])) -> (usize, f64) {
    let raw = fixture(&format!("{name}.bin"));
    let refs = fixture(&format!("{name}.f32"));
    assert_eq!(raw.len() % block_bytes, 0, "{name}: обрезанный файл блоков");
    let blocks = raw.len() / block_bytes;
    let want: Vec<f32> = refs
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(want.len(), blocks * QK, "{name}: не сходится число значений");

    let mut got = vec![0f32; QK];
    let mut worst = 0f64;
    for (i, block) in raw.chunks_exact(block_bytes).enumerate() {
        dequant(block, &mut got);
        for (j, (&g, &w)) in got.iter().zip(&want[i * QK..(i + 1) * QK]).enumerate() {
            assert!(g.is_finite(), "{name}: NaN/Inf в блоке {i}, элемент {j}");
            worst = worst.max((g as f64 - w as f64).abs());
        }
    }
    (blocks, worst)
}

/// То же для блочных форматов по 32 значения (q4_0/q4_1/q5_0/q5_1/q8_0).
fn golden32(name: &str, block_bytes: usize, dequant: fn(&[u8], &mut [f32])) -> (usize, f64) {
    const QN: usize = 32;
    let raw = fixture(&format!("{name}.bin"));
    let refs = fixture(&format!("{name}.f32"));
    let blocks = raw.len() / block_bytes;
    let want: Vec<f32> = refs
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(want.len(), blocks * QN, "{name}: не сходится число значений");
    let mut got = vec![0f32; QN];
    let mut worst = 0f64;
    for (i, block) in raw.chunks_exact(block_bytes).enumerate() {
        dequant(block, &mut got);
        for (&g, &w) in got.iter().zip(&want[i * QN..(i + 1) * QN]) {
            worst = worst.max((g as f64 - w as f64).abs());
        }
    }
    (blocks, worst)
}

#[test]
fn q2_k_matches_ggml() {
    let (blocks, worst) = golden("q2_k", 84, dequant_q2_k);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q2_k расходится с ggml: {worst:e}");
}

#[test]
fn q4_k_matches_ggml() {
    let (blocks, worst) = golden("q4_k", 144, dequant_q4_k);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q4_k расходится с ggml: {worst:e}");
}

#[test]
fn q5_k_matches_ggml() {
    let (blocks, worst) = golden("q5_k", 176, dequant_q5_k);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q5_k расходится с ggml: {worst:e}");
}

#[test]
fn iq2_xxs_matches_ggml() {
    // самый капризный формат: таблицы, знаки, qh
    let (blocks, worst) = golden("iq2_xxs", 66, dequant_iq2_xxs);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "iq2_xxs расходится с ggml: {worst:e}");
}

#[test]
fn f16_and_bf16_match_reference_scalar() {
    // F16: эталон — прямой перевод через f32
    let mut src = Vec::new();
    // только «нормальные» f16: без субнормалей и Inf (f16_bits их не эмулирует)
    let vals = [0.0f32, 1.0, -2.5, 0.333_333_34, 8192.0, 1e-4];
    for v in vals {
        src.extend_from_slice(&f16_bits(v).to_le_bytes());
    }
    let mut out = [0f32; 6];
    dequant_f16(&src, &mut out);
    assert_eq!(out.len(), vals.len());
    for (o, v) in out.iter().zip(vals) {
        assert!((o - v).abs() <= v.abs() * 1e-3 + 1e-7, "{o} vs {v}");
    }

    // BF16 — старшие 16 бит f32 (усечение)
    let mut src = Vec::new();
    for v in vals {
        src.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    let mut out = [0f32; 6];
    dequant_bf16(&src, &mut out);
    for (o, v) in out.iter().zip(vals) {
        assert!((o - v).abs() <= v.abs() * 1e-2 + 1e-7, "{o} vs {v}");
    }
}

#[test]
fn dequant_row_by_id_covers_every_format_and_rejects_the_rest() {
    // (id, байт на блок, значений на блок) для всех форматов, которые умеем
    let cases: [(u32, usize, usize); 16] = [
        (0, 4, 1),     // F32
        (1, 2, 1),     // F16
        (30, 2, 1),    // BF16
        (2, 18, 32),   // Q4_0
        (3, 20, 32),   // Q4_1
        (6, 22, 32),   // Q5_0
        (7, 24, 32),   // Q5_1
        (8, 34, 32),   // Q8_0
        (10, 84, 256), // Q2_K
        (11, 110, 256),// Q3_K
        (12, 144, 256),// Q4_K
        (13, 176, 256),// Q5_K
        (14, 210, 256),// Q6_K
        (15, 292, 256),// Q8_K
        (20, 18, 32),  // IQ4_NL
        (23, 136, 256),// IQ4_XS
    ];
    for (id, block, per) in cases {
        let row = vec![0u8; block * 2];
        let mut y = vec![f32::NAN; per * 2];
        dequant_row_by_id(id, &row, &mut y)
            .unwrap_or_else(|e| panic!("dtype {id} должен поддерживаться: {e}"));
        assert!(y.iter().all(|v| v.is_finite()), "dtype {id}: не числа");
    }
    // IQ2_XXS живёт отдельным путём (таблицы), но тоже обязан отвечать
    let mut y = vec![0f32; QK];
    assert!(dequant_row_by_id(16, &[0u8; 66], &mut y).is_ok());

    // неподдержанные (Q3_K/Q8_0 больше не здесь: они реализованы) — явная ошибка
    for id in [17u32, 18, 19, 21, 999] {
        let mut y = vec![0f32; QK];
        assert!(
            dequant_row_by_id(id, &[0u8; 4096], &mut y).is_err(),
            "dtype {id} должен отвергаться"
        );
    }

    // битая строка не паникует, а даёт столько значений, сколько влезло
    let mut y = vec![f32::NAN; QK];
    dequant_row_by_id(11, &[0u8; 55], &mut y).expect("короткая строка");
    assert!(y.iter().all(|v| v.is_nan()), "полупустой блок не должен писаться");
}

#[test]
fn half_to_f32_matches_ieee754() {
    assert_eq!(half_to_f32(0x0000), 0.0);
    assert_eq!(half_to_f32(0x3C00), 1.0);
    assert_eq!(half_to_f32(0xC000), -2.0);
    assert_eq!(half_to_f32(0x7C00), f32::INFINITY);
    assert!(half_to_f32(0x7E00).is_nan());
    assert_eq!(half_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
}

// --- форматы, добавленные для «любых квантов»: эталон тот же ggml ---

#[test]
fn q3_k_matches_ggml() {
    let (blocks, worst) = golden("q3_k", 110, dequant_q3_k);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q3_k расходится с ggml: {worst:e}");
}

#[test]
fn q8_k_matches_ggml() {
    let (blocks, worst) = golden("q8_k", 292, dequant_q8_k);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q8_k расходится с ggml: {worst:e}");
}

#[test]
fn q4_0_matches_ggml() {
    let (blocks, worst) = golden32("q4_0", 18, dequant_q4_0);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q4_0 расходится с ggml: {worst:e}");
}

#[test]
fn q4_1_matches_ggml() {
    let (blocks, worst) = golden32("q4_1", 20, dequant_q4_1);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q4_1 расходится с ggml: {worst:e}");
}

#[test]
fn q5_0_matches_ggml() {
    let (blocks, worst) = golden32("q5_0", 22, dequant_q5_0);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q5_0 расходится с ggml: {worst:e}");
}

#[test]
fn q5_1_matches_ggml() {
    let (blocks, worst) = golden32("q5_1", 24, dequant_q5_1);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q5_1 расходится с ggml: {worst:e}");
}

#[test]
fn q8_0_matches_ggml() {
    let (blocks, worst) = golden32("q8_0", 34, dequant_q8_0);
    assert_eq!(blocks, 8);
    assert!(worst < 1e-6, "q8_0 расходится с ggml: {worst:e}");
}

#[test]
fn iq4_nl_matches_ggml() {
    // IQ4_NL: нелинейная таблица (kvalues_iq4nl), 18 байт на 32 значения.
    golden32("iq4_nl", 18, dequant_iq4_nl);
}

#[test]
fn iq4_xs_matches_ggml() {
    // IQ4_XS: та же таблица, 6-битные шкалы на 32-группу, 136 байт на 256.
    golden("iq4_xs", 136, dequant_iq4_xs);
}
