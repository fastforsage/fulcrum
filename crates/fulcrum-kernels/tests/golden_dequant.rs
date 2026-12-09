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
    // 10/12/13/14/16 — Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS; 0/1/30 — F32/F16/BF16
    for (id, block) in [
        (0u32, 4 * QK),
        (1, 2 * QK),
        (30, 2 * QK),
        (10, 84),
        (12, 144),
        (13, 176),
        (14, 210),
        (16, 66),
    ] {
        let row = vec![0u8; block];
        let mut y = vec![0f32; QK];
        dequant_row_by_id(id, &row, &mut y)
            .unwrap_or_else(|e| panic!("dtype {id} должен поддерживаться: {e}"));
        assert!(y.iter().all(|v| v.is_finite()), "dtype {id}: не числа");
    }
    // неподдерживаемые (Q3_K=11, Q8_0=8, IQ2_XS=17) — явная ошибка
    for id in [11u32, 8, 17, 999] {
        let mut y = vec![0f32; QK];
        assert!(
            dequant_row_by_id(id, &[0u8; 4096], &mut y).is_err(),
            "dtype {id} должен отвергаться"
        );
    }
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
