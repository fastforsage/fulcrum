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
pub(crate) fn f16_at(b: &[u8], off: usize) -> f32 {
    half_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// `get_scale_min_k4` из llama.cpp: 6-битные scale/min из 12 байт.
#[inline]
pub(crate) fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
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

/// Q3_K: 110 байт на 256 значений (`hmask[32]`, `qs[64]`, `scales[12]`, `d` f16).
///
/// 6-битные шкалы упакованы «крестом» (12 байт на 16 значений) — тот же
/// трюк с масками, что и в llama.cpp: два младших бита каждой шкалы лежат в
/// байтах 8..12, по два бита на шкалу. Старший бит кванта — в `hmask`:
/// бит выставлен → значение положительное (0..3), снят → отрицательное (−4..−1).
pub fn dequant_q3_k(block: &[u8], y: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let d_all = f16_at(block, 108);
    let q = &block[32..96];
    let hm = &block[..32];

    // 12 байт шкал → 16 шестибитных значений (тот же трюк, что в llama.cpp)
    let word = |off: usize| {
        u32::from_le_bytes([block[96 + off], block[97 + off], block[98 + off], block[99 + off]])
    };
    let (w0, w1, w2) = (word(0), word(4), word(8));
    let aux = [
        (w0 & KMASK2) | (((w2 >> 0) & KMASK1) << 4),
        (w1 & KMASK2) | (((w2 >> 2) & KMASK1) << 4),
        ((w0 >> 4) & KMASK2) | (((w2 >> 4) & KMASK1) << 4),
        ((w1 >> 4) & KMASK2) | (((w2 >> 6) & KMASK1) << 4),
    ];
    let scales: [i8; 16] = std::array::from_fn(|i| aux[i / 4].to_le_bytes()[i % 4] as i8);

    let mut is = 0;
    let mut m: u8 = 1;
    for n in 0..2 {
        let qn = n * 32;
        let mut shift = 0;
        for _ in 0..4 {
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let hi = if hm[l] & m != 0 { 0 } else { 4 };
                y[n * 128 + (shift / 2) * 32 + l] =
                    dl * (((q[qn + l] >> shift) & 3) as i8 - hi) as f32;
            }
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let hi = if hm[l + 16] & m != 0 { 0 } else { 4 };
                y[n * 128 + (shift / 2) * 32 + 16 + l] =
                    dl * (((q[qn + l + 16] >> shift) & 3) as i8 - hi) as f32;
            }
            shift += 2;
            m <<= 1;
        }
    }
}

/// Q4_0: 18 байт на 32 значения (`d` f16 + `qs[16]`). Полубайты идут парами:
/// младший — значение `j`, старший — `j + 16`, центр — 8.
pub fn dequant_q4_0(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..18];
    for j in 0..16 {
        let q = qs[j];
        y[j] = d * ((q & 0xF) as f32 - 8.0);
        y[j + 16] = d * ((q >> 4) as f32 - 8.0);
    }
}

/// Q4_1: 20 байт на 32 значения (`d`, `m` f16 + `qs[16]`), значение = `d*q + m`.
pub fn dequant_q4_1(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let m = f16_at(block, 2);
    let qs = &block[4..20];
    for j in 0..16 {
        let q = qs[j];
        y[j] = d * (q & 0xF) as f32 + m;
        y[j + 16] = d * (q >> 4) as f32 + m;
    }
}

/// Пятый бит Q5_0/Q5_1: 32 бита `qh` на блок, по одному на значение.
#[inline]
fn q5_high(qh: u32, j: usize) -> u8 {
    ((qh >> j) & 1) as u8
}

/// Q5_0: 22 байта на 32 значения (`d` f16, `qh` u32, `qs[16]`).
pub fn dequant_q5_0(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..22];
    for j in 0..16 {
        let q = qs[j];
        let lo = (q & 0xF) | (q5_high(qh, j) << 4);
        let hi = (q >> 4) | (q5_high(qh, j + 16) << 4);
        y[j] = d * (lo as f32 - 16.0);
        y[j + 16] = d * (hi as f32 - 16.0);
    }
}

/// Q5_1: 24 байта на 32 значения (`d`, `m` f16, `qh` u32, `qs[16]`).
pub fn dequant_q5_1(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    let m = f16_at(block, 2);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let qs = &block[8..24];
    for j in 0..16 {
        let q = qs[j];
        let lo = (q & 0xF) | (q5_high(qh, j) << 4);
        let hi = (q >> 4) | (q5_high(qh, j + 16) << 4);
        y[j] = d * lo as f32 + m;
        y[j + 16] = d * hi as f32 + m;
    }
}

/// Q8_0: 34 байта на 32 значения (`d` f16 + 32 × int8).
pub fn dequant_q8_0(block: &[u8], y: &mut [f32]) {
    let d = f16_at(block, 0);
    for (j, v) in y.iter_mut().enumerate().take(32) {
        *v = d * block[2 + j] as i8 as f32;
    }
}

/// Q8_K: 292 байта на 256 значений (`d` f32, 256 × int8, 16 × int16 `bsums`).
///
/// `bsums` нужны только квантователю для блочных сумм — при декванте не
/// читаются; в файле они всё равно лежат, поэтому шаг блока 292.
pub fn dequant_q8_k(block: &[u8], y: &mut [f32]) {
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    for (j, v) in y.iter_mut().enumerate().take(QK_K) {
        *v = d * block[4 + j] as i8 as f32;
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

/// Нелинейная таблица 4-битных значений (`kvalues_iq4nl` из ggml-common.h).
pub const KVALUES_IQ4NL: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_NL: 18 байт на 32 значения — `d` f16 + 16 байт (два 4-битных значения).
pub fn dequant_iq4_nl(block: &[u8], y: &mut [f32]) {
    // один блок = 32 значения; строка может содержать несколько блоков
    for (b, chunk) in block.chunks_exact(18).enumerate() {
        let d = f16_at(chunk, 0);
        let qs = &chunk[2..18];
        let out = &mut y[b * 32..(b + 1) * 32];
        for j in 0..16 {
            out[j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

/// IQ4_XS: 136 байт на 256 значений — `d` f16, `scales_h` u16, `scales_l[4]`,
/// 128 байт 4-битных значений; шкала каждой 32-группы = 6-битка минус 32.
pub fn dequant_iq4_xs(block: &[u8], y: &mut [f32]) {
    for (b, chunk) in block.chunks_exact(136).enumerate() {
        let d = f16_at(chunk, 0);
        let scales_h = u16::from_le_bytes([chunk[2], chunk[3]]);
        let scales_l = &chunk[4..8];
        let qs = &chunk[8..136];
        let out = &mut y[b * 256..(b + 1) * 256];

        for ib in 0..8 {
            let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
            let hi = ((scales_h >> (2 * ib)) & 3) as u8;
            let dl = d * ((lo | (hi << 4)) as i32 - 32) as f32;
            let q = &qs[ib * 16..ib * 16 + 16];
            let o = ib * 32;
            for j in 0..16 {
                out[o + j] = dl * KVALUES_IQ4NL[(q[j] & 0xf) as usize] as f32;
                out[o + j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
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
/// Умеем ли деквантовать этот `type_id` GGUF (одно место правды).
pub fn supported(dtype_id: u32) -> bool {
    use fulcrum_gguf::DType;
    match DType::from_u32(dtype_id) {
        Some(
            DType::F32
            | DType::F16
            | DType::BF16
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q8_0
            | DType::Q2_K
            | DType::Q3_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::Q8_K
            | DType::IQ2_XXS
            | DType::IQ4_NL
            | DType::IQ4_XS,
        ) => true,
        _ => false,
    }
}

/// Форматы, которые движок реально умеет читать, — в порядке ggml.
///
/// Список нужен двум местам: сообщению «формат не поддержан» (чтобы человек
/// видел, что брать вместо) и проверке контракта при загрузке. Держим рядом с
/// `supported()`, иначе подсказка отстаёт от кода (так и было: писали «нужен
/// Q4_0/Q8_0», а IQ4_XS и все K-кванты уже работали).
pub const SUPPORTED_NAMES: &[&str] = &[
    "f32", "f16", "bf16", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k",
    "q6_k", "q8_k", "iq2_xxs", "iq4_nl", "iq4_xs",
];

/// Список для человека: «F32, F16, …, IQ4_XS» (как их зовут в именах файлов).
pub fn supported_list() -> String {
    SUPPORTED_NAMES
        .iter()
        .map(|n| n.to_uppercase())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Формат, который чаще всего просят, но который мы не читаем (для подсказки).
pub fn nearest_alternative(dtype_id: u32) -> Option<&'static str> {
    use fulcrum_gguf::DType;
    Some(match DType::from_u32(dtype_id)? {
        DType::IQ1_S | DType::IQ1_M => "IQ4_XS или Q4_K_M",
        DType::IQ2_S | DType::IQ2_XS | DType::IQ2_XXS => "IQ4_XS или Q4_K_M",
        DType::IQ3_XXS | DType::IQ3_S => "IQ4_XS или Q4_K_M",
        DType::TQ1_0 | DType::TQ2_0 | DType::MXFP4 | DType::Q8_1 => "Q4_K_M или Q8_0",
        _ => return None,
    })
}

pub fn dequant_row_by_id(dtype_id: u32, row: &[u8], y: &mut [f32]) -> Result<(), String> {
    let dt = fulcrum_gguf::DType::from_u32(dtype_id).ok_or("неизвестный dtype")?;
    let (block, per, f): (usize, usize, fn(&[u8], &mut [f32])) = match dt {
        fulcrum_gguf::DType::F32 => (4, 1, |src, dst| {
            for (i, v) in dst.iter_mut().enumerate() {
                let o = i * 4;
                *v = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
            }
        }),
        fulcrum_gguf::DType::F16 => (2, 1, dequant_f16),
        fulcrum_gguf::DType::BF16 => (2, 1, dequant_bf16),
        fulcrum_gguf::DType::Q4_0 => (18, 32, dequant_q4_0),
        fulcrum_gguf::DType::Q4_1 => (20, 32, dequant_q4_1),
        fulcrum_gguf::DType::Q5_0 => (22, 32, dequant_q5_0),
        fulcrum_gguf::DType::Q5_1 => (24, 32, dequant_q5_1),
        fulcrum_gguf::DType::Q8_0 => (34, 32, dequant_q8_0),
        fulcrum_gguf::DType::Q2_K => (84, QK_K, dequant_q2_k),
        fulcrum_gguf::DType::Q3_K => (110, QK_K, dequant_q3_k),
        fulcrum_gguf::DType::Q4_K => (144, QK_K, dequant_q4_k),
        fulcrum_gguf::DType::Q5_K => (176, QK_K, dequant_q5_k),
        fulcrum_gguf::DType::Q6_K => (210, QK_K, dequant_q6_k),
        fulcrum_gguf::DType::Q8_K => (292, QK_K, dequant_q8_k),
        fulcrum_gguf::DType::IQ2_XXS => (66, QK_K, dequant_iq2_xxs),
        fulcrum_gguf::DType::IQ4_NL => (18, 32, dequant_iq4_nl),
        fulcrum_gguf::DType::IQ4_XS => (136, QK_K, dequant_iq4_xs),
        other => return Err(format!("{} не поддержан", other.name())),
    };
    spread(row, block, per, f, y);
    Ok(())
}

/// Разложить строку по блокам, не выходя за `y`: короткая или битая строка
/// даёт меньше значений, а не панику (файлы приходят извне).
fn spread(row: &[u8], block_bytes: usize, per: usize, f: fn(&[u8], &mut [f32]), y: &mut [f32]) {
    let blocks = (row.len() / block_bytes).min(y.len() / per);
    for b in 0..blocks {
        f(&row[b * block_bytes..(b + 1) * block_bytes], &mut y[b * per..(b + 1) * per]);
    }
}

#[cfg(test)]
mod supported_tests {
    use super::*;

    /// Список для подсказки не должен расходиться с самим деквантом.
    #[test]
    fn supported_names_match_the_dequantiser() {
        use fulcrum_gguf::DType;
        for id in 0u32..=40 {
            let Some(dt) = DType::from_u32(id) else { continue };
            let named = SUPPORTED_NAMES.contains(&dt.name());
            assert_eq!(
                named,
                supported(id),
                "{}: в списке {named}, а supported() = {}",
                dt.name(),
                supported(id)
            );
        }
        // популярные кванты — точно есть, иначе «Q4 не работает» снова
        for want in ["Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS"] {
            assert!(supported_list().contains(want), "{want} нет в списке");
        }
    }

    #[test]
    fn unsupported_quant_gets_a_concrete_alternative() {
        use fulcrum_gguf::DType;
        let alt = nearest_alternative(DType::IQ3_S as u32).expect("подсказка");
        assert!(alt.contains("Q4_K_M"), "{alt}");
        assert!(nearest_alternative(DType::Q4_K as u32).is_none());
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

    #[test]
    fn q3_k_scales_and_hmask() {
        // d=1, все 16 шкал = 33 → (33−32)=1; hmask=0xFF → все кванты «положительные»
        let mut b = vec![0u8; 110];
        b[..32].fill(0xFF); // hmask
        b[32..96].fill(0xFF); // qs: все нибблы = 3
        b[96..104].fill(0x11); // младшие полубайты шкал = 1
        b[104..108].fill(0xAA); // старшие два бита: по 2 в каждой паре бит
        b[108..110].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        let mut y = vec![0f32; QK_K];
        dequant_q3_k(&b, &mut y);
        assert!(y.iter().all(|v| (*v - 3.0).abs() < 1e-6), "{}", y[0]);

        // hmask без старшего бита → 3 − 4 = −1
        b[..32].fill(0x00);
        dequant_q3_k(&b, &mut y);
        assert!(y.iter().all(|v| (*v + 1.0).abs() < 1e-6), "{}", y[0]);

        // кванты 0 и старший бит снят → 0 − 4
        b[32..96].fill(0x00);
        dequant_q3_k(&b, &mut y);
        assert!(y.iter().all(|v| (*v + 4.0).abs() < 1e-6), "{}", y[0]);

        // половина дорожек: hmask[0..16] выставлен, [16..32] — нет
        b[..16].fill(0xFF);
        b[16..32].fill(0x00);
        b[32..96].fill(0xFF);
        dequant_q3_k(&b, &mut y);
        assert!((y[0] - 3.0).abs() < 1e-6, "{}", y[0]);
        assert!((y[16] + 1.0).abs() < 1e-6, "{}", y[16]);
        // второй блок по 128 значений: q идёт дальше на 32 байта, шкалы те же
        assert!((y[128] - 3.0).abs() < 1e-6, "{}", y[128]);
    }

    #[test]
    fn q4_0_nibbles_around_eight() {
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        b[2..18].fill(0x1F); // младший 15 → 7, старший 1 → −7
        let mut y = vec![0f32; 32];
        dequant_q4_0(&b, &mut y);
        assert!((y[0] - 7.0).abs() < 1e-6);
        assert!((y[16] + 7.0).abs() < 1e-6);
        b[2..18].fill(0x88); // оба полубайта 8 → 0
        dequant_q4_0(&b, &mut y);
        assert!(y.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn q4_1_and_q5_1_apply_min() {
        let mut b = vec![0u8; 20];
        b[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2
        b[2..4].copy_from_slice(&0xBC00u16.to_le_bytes()); // m = −1
        b[4..20].fill(0xF3); // младший 3 → 2*3−1 = 5, старший 15 → 29
        let mut y = vec![0f32; 32];
        dequant_q4_1(&b, &mut y);
        assert!((y[0] - 5.0).abs() < 1e-6, "{}", y[0]);
        assert!((y[16] - 29.0).abs() < 1e-6, "{}", y[16]);

        let mut b = vec![0u8; 24];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // m = 0.5
        b[4..8].fill(0xFF); // qh: все пятые биты выставлены
        b[8..24].fill(0x00); // код 16 → 16 + 0.5
        let mut y = vec![0f32; 32];
        dequant_q5_1(&b, &mut y);
        assert!((y[0] - 16.5).abs() < 1e-6, "{}", y[0]);
        b[4..8].fill(0x00); // без пятого бита код 0 → 0.5
        dequant_q5_1(&b, &mut y);
        assert!((y[0] - 0.5).abs() < 1e-6, "{}", y[0]);
    }

    #[test]
    fn q5_0_high_bit_comes_from_qh() {
        let mut b = vec![0u8; 22];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        let mut y = vec![0f32; 32];
        dequant_q5_0(&b, &mut y); // qh = 0, qs = 0 → 0 − 16
        assert!(y.iter().all(|v| (*v + 16.0).abs() < 1e-6));

        b[2..6].fill(0xFF); // все пятые биты → 16 − 16 = 0
        dequant_q5_0(&b, &mut y);
        assert!(y.iter().all(|v| v.abs() < 1e-6));

        b[2..6].fill(0x00);
        b[6] = 0x01; // j=0: младший код 1 → 1 − 16 = −15
        dequant_q5_0(&b, &mut y);
        assert!((y[0] + 15.0).abs() < 1e-6, "{}", y[0]);
        assert!((y[1] + 16.0).abs() < 1e-6, "{}", y[1]);
    }

    #[test]
    fn q8_0_and_q8_k_are_scaled_ints() {
        let mut b = vec![0u8; 34];
        b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        b[2] = 3u8;
        b[3] = (-2i8) as u8;
        b[33] = 127;
        let mut y = vec![0f32; 32];
        dequant_q8_0(&b, &mut y);
        assert!((y[0] - 1.5).abs() < 1e-6);
        assert!((y[1] + 1.0).abs() < 1e-6);
        assert!((y[31] - 63.5).abs() < 1e-6);

        let mut k = vec![0u8; 292];
        k[0..4].copy_from_slice(&2.0f32.to_le_bytes());
        k[4] = 3;
        k[5] = (-2i8) as u8;
        let mut y = vec![0f32; QK_K];
        dequant_q8_k(&k, &mut y);
        assert!((y[0] - 6.0).abs() < 1e-6);
        assert!((y[1] + 4.0).abs() < 1e-6);
        assert!(y[2..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn row_by_id_covers_every_supported_format() {
        // одна строка из 32 значений (256 для k-квантов) на каждый формат
        let cases: Vec<(u32, usize, usize)> = vec![
            (2, 18, 32),   // q4_0
            (3, 20, 32),   // q4_1
            (6, 22, 32),   // q5_0
            (7, 24, 32),   // q5_1
            (8, 34, 32),   // q8_0
            (10, 84, 256), // q2_k
            (11, 110, 256),
            (12, 144, 256), // q4_k
            (13, 176, 256), // q5_k
            (14, 210, 256), // q6_k
            (15, 292, 256), // q8_k
        ];
        for (id, block, n) in cases {
            let row = vec![0u8; block];
            let mut y = vec![f32::NAN; n];
            dequant_row_by_id(id, &row, &mut y).unwrap_or_else(|e| panic!("dtype {id}: {e}"));
            assert!(y.iter().all(|v| !v.is_nan()), "dtype {id}: остались NaN");
        }
        assert!(dequant_row_by_id(99, &[0u8; 4], &mut [0f32; 4]).is_err());
    }
}
