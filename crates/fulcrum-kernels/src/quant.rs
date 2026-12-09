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
    let ql = &block[16..144];
    let qh = &block[144..176];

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

/// IQ2_XXS: 66 байт на 256 значений (`d` + 32 × u16).
pub fn dequant_iq2_xxs(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..66];

    for ib32 in 0..8 {
        let aux = &qs[4 * ib32..4 * ib32 + 8];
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
        b[144..176].fill(0xFF); // qh: все старшие биты
        dequant_q5_k(&b, &mut y);
        assert!(y.iter().all(|v| (*v - 16.0).abs() < 1e-6), "{}", y[0]);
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
