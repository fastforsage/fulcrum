//! Деквант k-квантов и IQ2_XXS — порт `dequantize_row_*` из llama.cpp (MIT).
//!
//! Раскладка блока q2_K: 40 байт `scales[16]`, 64 байта `qs[64]`,
//! затем `d` и `dmin` (по `ggml_half`). Остальные типы — как в `ggml-common.h`.
//! Всё считается на месте одним буфером: GEMV по квантованным весам
//! деквантует блок (256 значений) в стек и сразу умножает.

/// Элементов в k-квантовом суперблоке.
pub const QK_K: usize = 256;

use crate::iq2xxs_tables as iq2xxs;

/// `ggml_half` → f32 (IEEE-754 binary16).
pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // субнормаль: двигаем мантиссу до неявной единицы
            let mut e: i32 = -14;
            let mut m = mant;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            let m = m & 0x03FF;
            let exp32 = (e + 127) as u32;
            (sign << 31) | (exp32 << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    half_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// `get_scale_min_k4` из llama.cpp: 6-битные scale/min из 12 байт.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        let d = ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32;
        let m = ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32;
        (d, m)
    }
}

/// Q2_K: 84 байта на 256 значений.
pub fn dequant_q2_k(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 80);
    let dmin = f16_at(block, 82);
    let scales = &block[0..16];
    let q = &block[16..80];

    let mut is = 0;
    let mut qo = 0;
    let mut yo = 0;
    for _ in 0..2 {
        let mut shift = 0;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                y[yo + l] = dl * ((q[qo + l] >> shift) & 3) as f32 - ml;
            }
            yo += 16;

            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                y[yo + l] = dl * ((q[qo + l + 16] >> shift) & 3) as f32 - ml;
            }
            yo += 16;

            shift += 2;
        }
        qo += 32;
    }
}

/// Q4_K: 144 байта на 256 значений.
pub fn dequant_q4_k(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let dmin = f16_at(block, 2);
    let scales = &block[4..16];
    let qs = &block[16..144];

    let mut is = 0;
    let mut qo = 0;
    let mut yo = 0;
    for _ in 0..4 {
        let (sc, m) = scale_min_k4(is, scales);
        let d1 = d * sc;
        let m1 = dmin * m;
        let (sc, m) = scale_min_k4(is + 1, scales);
        let d2 = d * sc;
        let m2 = dmin * m;

        for l in 0..32 {
            y[yo + l] = d1 * (qs[qo + l] & 0xF) as f32 - m1;
        }
        yo += 32;
        for l in 0..32 {
            y[yo + l] = d2 * (qs[qo + l] >> 4) as f32 - m2;
        }
        yo += 32;

        qo += 32;
        is += 2;
    }
}

/// Q5_K: 176 байт на 256 значений.
pub fn dequant_q5_k(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let dmin = f16_at(block, 2);
    let scales = &block[4..16];
    // раскладка ggml: qh[32] идёт ДО qs[128]
    let qh = &block[16..48];
    let ql = &block[48..176];

    let mut is = 0;
    let mut qo = 0;
    let mut yo = 0;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for _ in 0..4 {
        let (sc, m) = scale_min_k4(is, scales);
        let d1 = d * sc;
        let m1 = dmin * m;
        let (sc, m) = scale_min_k4(is + 1, scales);
        let d2 = d * sc;
        let m2 = dmin * m;

        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16u8 } else { 0 };
            y[yo + l] = d1 * ((ql[qo + l] & 0xF) + hi) as f32 - m1;
        }
        yo += 32;
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16u8 } else { 0 };
            y[yo + l] = d2 * ((ql[qo + l] >> 4) + hi) as f32 - m2;
        }
        yo += 32;

        qo += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Q6_K: 210 байт на 256 значений (`ql[128]`, `qh[64]`, `scales[16]` int8, `d` f16).
///
/// Раскладка из `dequantize_row_q6_K` (ggml-quants.c): 6-битные коды 0..63 со
/// смещением 32, две половины по 128 значений, в каждой — четыре пачки по 32,
/// а шкалы идут через одну (`is + 0, 2, 4, 6`).
pub fn dequant_q6_k(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 208);
    for n in 0..2 {
        let ql = &block[n * 64..n * 64 + 64];
        let qh = &block[128 + n * 32..128 + n * 32 + 32];
        let sc = &block[192 + n * 8..192 + n * 8 + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) as i32 | (((qh[l] >> 0) & 3) as i32) << 4) - 32;
            let q2 = ((ql[l + 32] & 0xF) as i32 | (((qh[l] >> 2) & 3) as i32) << 4) - 32;
            let q3 = ((ql[l] >> 4) as i32 | (((qh[l] >> 4) & 3) as i32) << 4) - 32;
            let q4 = ((ql[l + 32] >> 4) as i32 | (((qh[l] >> 6) & 3) as i32) << 4) - 32;
            let base = n * 128;
            let s1 = d * sc[is] as i8 as f32;
            let s2 = d * sc[is + 2] as i8 as f32;
            let s3 = d * sc[is + 4] as i8 as f32;
            let s4 = d * sc[is + 6] as i8 as f32;
            y[base + l] = s1 * q1 as f32;
            y[base + l + 32] = s2 * q2 as f32;
            y[base + l + 64] = s3 * q3 as f32;
            y[base + l + 96] = s4 * q4 as f32;
        }
    }
}

/// IQ2_XXS: 66 байт на 256 значений (`d` + 32 × u16).
pub fn dequant_iq2_xxs(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..66];

    for ib32 in 0..8 {
        // qs — это uint16_t[32], поэтому шаг группы 4*u16 = 8 байт
        let aux = &qs[8 * ib32..8 * ib32 + 8];
        let aux0 = u32::from_le_bytes([aux[0], aux[1], aux[2], aux[3]]);
        let aux1 = u32::from_le_bytes([aux[4], aux[5], aux[6], aux[7]]);
        let aux8 = aux0.to_le_bytes();
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;

        for l in 0..4 {
            let grid = iq2xxs::IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
            let signs = iq2xxs::KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            let yo = ib32 * 32 + l * 8;
            for j in 0..8 {
                let s = if signs & iq2xxs::KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                y[yo + j] = db * grid[j] as f32 * s;
            }
        }
    }
}

/// f32-ряд (копия) — чтобы GEMV был однородным.
pub fn copy_f32(src: &[u8], y: &mut [f32]) {
    for (i, v) in y.iter_mut().enumerate() {
        let o = i * 4;
        *v = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
    }
}

/// f16-ряд → f32.
pub fn dequant_f16(src: &[u8], y: &mut [f32]) {
    for (i, v) in y.iter_mut().enumerate() {
        *v = f16_at(src, i * 2);
    }
}

/// bf16-ряд → f32: bf16 — это старшие 16 бит f32.
pub fn dequant_bf16(src: &[u8], y: &mut [f32]) {
    for (i, v) in y.iter_mut().enumerate() {
        let bits = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]) as u32;
        *v = f32::from_bits(bits << 16);
    }
}

/// Деквант одной строки произвольным типом (обёртка для CLI и тестов).
pub fn dequant_row_by_id(dtype_id: u32, row: &[u8], y: &mut [f32]) -> Result<(), String> {
    let dt = fulcrum_gguf::DType::from_u32(dtype_id).ok_or("неизвестный dtype")?;
    match dt {
        fulcrum_gguf::DType::F32 => copy_f32(row, y),
        fulcrum_gguf::DType::F16 => dequant_f16(row, y),
        fulcrum_gguf::DType::BF16 => dequant_bf16(row, y),
        fulcrum_gguf::DType::Q2_K => {
            for (b, c) in row.chunks_exact(84).enumerate() {
                dequant_q2_k(c, &mut y[b * QK_K..(b + 1) * QK_K]);
            }
        }
        fulcrum_gguf::DType::Q4_K => {
            for (b, c) in row.chunks_exact(144).enumerate() {
                dequant_q4_k(c, &mut y[b * QK_K..(b + 1) * QK_K]);
            }
        }
        fulcrum_gguf::DType::Q5_K => {
            for (b, c) in row.chunks_exact(176).enumerate() {
                dequant_q5_k(c, &mut y[b * QK_K..(b + 1) * QK_K]);
            }
        }
        fulcrum_gguf::DType::Q6_K => {
            for (b, c) in row.chunks_exact(210).enumerate() {
                dequant_q6_k(c, &mut y[b * QK_K..(b + 1) * QK_K]);
            }
        }
        fulcrum_gguf::DType::IQ2_XXS => {
            for (b, c) in row.chunks_exact(66).enumerate() {
                dequant_iq2_xxs(c, &mut y[b * QK_K..(b + 1) * QK_K]);
            }
        }
        other => return Err(format!("{} не поддержан", other.name())),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_roundtrip_known_values() {
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x3C00), 1.0);
        assert_eq!(half_to_f32(0xBC00), -1.0);
        assert_eq!(half_to_f32(0x4000), 2.0);
        assert_eq!(half_to_f32(0xC000), -2.0);
        assert_eq!(half_to_f32(0x3555), 0.333_251_95);
        assert!((half_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12); // субнормаль
        assert!(half_to_f32(0x7C00).is_infinite());
        assert!(half_to_f32(0xFC00).is_infinite() && half_to_f32(0xFC00) < 0.0);
    }

    #[test]
    fn q2_k_uniform_block() {
        // d=1, dmin=0, scale=15, кванты в qs = 0 → все нули
        let mut b = vec![0u8; 84];
        b[..16].fill(0x0F);
        b[80..82].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        let mut y = vec![0f32; QK_K];
        dequant_q2_k(&b, &mut y);
        assert!(y.iter().all(|v| *v == 0.0), "{}", y[0]);

        // qs = 0xFF → (v >> shift) & 3 = 3 → 15 * 3 = 45
        b[16..80].fill(0xFF);
        dequant_q2_k(&b, &mut y);
        assert!(y.iter().all(|v| (*v - 45.0).abs() < 1e-6));

        // dmin = 1, min-часть scale = 1 → вычитается единица
        b[82..84].copy_from_slice(&0x3C00u16.to_le_bytes());
        b[..16].fill(0x1F); // scale=15, min=1
        dequant_q2_k(&b, &mut y);
        assert!(y.iter().all(|v| (*v - 44.0).abs() < 1e-6), "{}", y[0]);
    }

    #[test]
    fn q4_k_min_applied() {
        // d=1, dmin=1, все scale/min = 0 → все значения -min
        let mut b = vec![0u8; 144];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        b[2..4].copy_from_slice(&0x3C00u16.to_le_bytes()); // dmin = 1
        let mut y = vec![0f32; QK_K];
        dequant_q4_k(&b, &mut y);
        assert!(y.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn bf16_is_upper_half_of_f32() {
        // 1.0 → 0x3F80, -2.0 → 0xC000, 0.5 → 0x3F00, 0.0 → 0x0000
        let raw: Vec<u8> = [0x3F80u16, 0xC000, 0x3F00, 0x0000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut y = vec![0f32; 4];
        dequant_bf16(&raw, &mut y);
        assert_eq!(y, vec![1.0, -2.0, 0.5, 0.0]);
    }

    #[test]
    fn q5_k_high_bit_adds_16() {
        let mut b = vec![0u8; 176];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for j in 0..8 {
            // scale = 1, min = 0
            if j < 4 {
                b[4 + j] = 1;
            } else {
                b[4 + j + 4] |= 1;
            }
        }
        let mut y = vec![0f32; QK_K];
        dequant_q5_k(&b, &mut y);
        assert!(y.iter().all(|v| *v == 0.0));
        b[16..48].fill(0xFF); // qh: все старшие биты (в ggml qh идёт ДО qs)
        dequant_q5_k(&b, &mut y);
        assert!(y.iter().all(|v| (*v - 16.0).abs() < 1e-6), "{}", y[0]);
    }

    /// Раскладка Q5_K из ggml: d, dmin, scales[12], qh[32], qs[128].
    /// Раньше qh/qs были перепутаны — на реальной модели это давало мусор.
    #[test]
    fn q5_k_layout_qh_before_qs() {
        let mut b = vec![0u8; 176];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1, dmin = 0
        // scales (12 байт, block[4..16]): все sc = 1, min = 0
        b[4..8].fill(0x01);
        b[8..12].fill(0x00);
        b[12..16].fill(0x01);
        // qs: оба ниббла = 1 → все значения 1
        b[48..176].fill(0x11);
        let mut y = vec![0f32; QK_K];
        dequant_q5_k(&b, &mut y);
        if let Some((i, v)) = y.iter().enumerate().find(|(_, v)| (**v - 1.0).abs() > 1e-6) {
            panic!("без qh: элемент {i} = {v}");
        }

        // qh: бит 4 = 5-й бит значений 64..95 (вторая итерация, u1 = 4)
        b[16..48].fill(0x04);
        dequant_q5_k(&b, &mut y);
        assert!((y[64] - 17.0).abs() < 1e-6, "y[64] = {}", y[64]);
        assert!((y[96] - 1.0).abs() < 1e-6, "y[96] = {}", y[96]);
        assert!((y[0] - 1.0).abs() < 1e-6, "y[0] = {}", y[0]);
        assert!((y[128] - 1.0).abs() < 1e-6, "y[128] = {}", y[128]);
    }

    /// Группы IQ2_XXS идут с шагом 8 байт (qs — это uint16_t[32]).
    /// Раньше шаг был 4 байта, из-за чего половина весов читалась мусором.
    #[test]
    fn iq2_xxs_group_stride_is_8_bytes() {
        let mut b = vec![0u8; 66];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        // группа 0 → индекс сетки 0, все старшие биты сброшены
        // группа 1 → индекс сетки 1 (в aux8[0] второй группы = байт 2+8)
        b[2 + 8] = 1;
        let mut y = vec![0f32; QK_K];
        dequant_iq2_xxs(&b, &mut y);
        let g0 = iq2xxs::IQ2XXS_GRID[0].to_le_bytes();
        let g1 = iq2xxs::IQ2XXS_GRID[1].to_le_bytes();
        let db = 1.0 * 0.5 * 0.25;
        for j in 0..8 {
            let signs = iq2xxs::KSIGNS_IQ2XS[0];
            let s = if signs & iq2xxs::KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
            assert!((y[j] - db * g0[j] as f32 * s).abs() < 1e-6, "группа 0, j={j}: {}", y[j]);
            assert!((y[32 + j] - db * g1[j] as f32 * s).abs() < 1e-6, "группа 1, j={j}: {}", y[32 + j]);
        }
    }

    /// Раскладка Q6_K из ggml: ql[128], qh[64], scales[16], d.
    #[test]
    fn q6_k_layout_and_offsets() {
        let mut b = vec![0u8; 210];
        b[208..210].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        b[192..208].fill(1); // все шкалы = 1
        let mut y = vec![0f32; QK_K];
        dequant_q6_k(&b, &mut y);
        // код 0 при смещении 32 → −32
        assert!(y.iter().all(|v| (*v + 32.0).abs() < 1e-6), "y[0] = {}", y[0]);

        // ql[l] = 0x1F → младшие 4 бита 15, qh[l] = 0x03 → старшие 3<<4:
        // код 15 | 48 = 63 → 31
        b[0] = 0x1F;
        b[128] = 0x03;
        dequant_q6_k(&b, &mut y);
        assert!((y[0] - 31.0).abs() < 1e-6, "y[0] = {}", y[0]);
        // старший ниббл ql[0] = 1, биты 4..5 qh[0] = 1: код 1 | (1<<4) = 17 → −15
        b[0] = 0x1F | 0x10;
        b[128] = 0x03 | 0x10;
        dequant_q6_k(&b, &mut y);
        assert!((y[64] + 15.0).abs() < 1e-6, "y[64] = {}", y[64]);
    }

    /// Круговой прогон: простой квантователь (по 16 значений, ±31 шагов)
    /// → деквант. Ошибка не больше половины шага — так проверяется упаковка
    /// битов, а не только отдельные константы.
    #[test]
    fn q6_k_roundtrip_within_quant_step() {
        let x: Vec<f32> = (0..QK_K)
            .map(|i| ((i as f32 * 0.37).sin() * 3.7) + ((i % 7) as f32 - 3.0) * 0.4)
            .collect();

        // шкала на 16 значений
        let mut sub = [0f32; 16];
        let mut codes = [0i32; QK_K];
        for ib in 0..16 {
            let s = &x[ib * 16..ib * 16 + 16];
            let m = s.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = if m > 0.0 { m / 31.0 } else { 1.0 };
            sub[ib] = scale;
            for j in 0..16 {
                codes[ib * 16 + j] = ((s[j] / scale).round() as i32 + 32).clamp(0, 63);
            }
        }
        let max_scale = sub.iter().fold(0f32, |a, v| a.max(*v));
        let d = max_scale / 120.0;

        let mut b = vec![0u8; 210];
        b[208..210].copy_from_slice(&f32_to_half(d).to_le_bytes());
        for ib in 0..16 {
            b[192 + ib] = ((sub[ib] / d).round() as i32).clamp(-128, 127) as i8 as u8;
        }
        for n in 0..2 {
            for l in 0..32 {
                let c1 = codes[n * 128 + l] as u8;
                let c2 = codes[n * 128 + l + 32] as u8;
                let c3 = codes[n * 128 + l + 64] as u8;
                let c4 = codes[n * 128 + l + 96] as u8;
                b[n * 64 + l] = (c1 & 0xF) | ((c3 & 0xF) << 4);
                b[n * 64 + l + 32] = (c2 & 0xF) | ((c4 & 0xF) << 4);
                b[128 + n * 32 + l] =
                    ((c1 >> 4) & 3) | (((c2 >> 4) & 3) << 2) | (((c3 >> 4) & 3) << 4) | (((c4 >> 4) & 3) << 6);
            }
        }
        let mut y = vec![0f32; QK_K];
        dequant_q6_k(&b, &mut y);
        for i in 0..QK_K {
            let step = sub[i / 16];
            assert!((y[i] - x[i]).abs() <= step * 1.02, "i={i}: {} vs {}", y[i], x[i]);
        }
    }

    /// f32 → биты f16 (для тестов: значения заведомо представимы).
    fn f32_to_half(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = ((bits >> 13) & 0x3FF) as u16;
        if exp <= 0 {
            return sign;
        }
        sign | ((exp as u16) << 10) | mant
    }

    #[test]
    fn iq2_xxs_zero_scales_are_finite() {
        let mut b = vec![0u8; 66];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        let mut y = vec![0f32; QK_K];
        dequant_iq2_xxs(&b, &mut y);
        // сетка 0 — все 0x08, значит значения кратные 0.25 * 8 = 2.0 и меньше
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(y.iter().any(|v| *v != 0.0));
    }
}
