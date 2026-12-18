//! Векторное скалярное произведение строки квантованных весов на `x`.
//!
//! Зачем отдельный модуль: в скалярном пути строка сначала **разворачивается**
//! в `f32` (у внимания это 2048 значений), и только потом умножается. На
//! MoE-модели за токен таких строк около тысячи, и деквант в одиночку даёт
//! 1–2 ГБ/с на поток. Чтобы считать холодных экспертов на CPU было выгоднее,
//! чем возить их по PCIe (~12 ГБ/с), нужен порядок 10–20 ГБ/с на несколько
//! потоков — отсюда AVX2: ниббл-коды разворачиваются в регистры и сразу идут в
//! `vfmadd`, без промежуточного буфера в памяти.
//!
//! Формулы — те же, что в [`crate::quant`] (там эталон и голден-фикстуры
//! ggml). Меняется только порядок суммирования: восемь полос AVX2 складываются
//! в конце, поэтому результат отличается от скалярного на ~1e-6 относительных,
//! а не бит-в-бит.
//!
//! Включается и выключается `FULCRUM_SIMD=0` — для A/B на живой машине.
//!
//! Есть вектора: Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 — то, в чём лежит и целевая
//! MoE-модель (IQ3/IQ4), и обычные GGUF-сборки. Остальные форматы идут общим
//! скалярным путём.

use std::cell::RefCell;

use fulcrum_gguf::DType;

use crate::quant::dequant_row_by_id;

/// Байт блока и значений в блоке для форматов, которые мы разбираем вектором.
fn layout(dtype: DType) -> Option<(usize, usize)> {
    match dtype {
        DType::Q4_K => Some((144, 256)),
        DType::Q5_K => Some((176, 256)),
        DType::Q6_K => Some((210, 256)),
        DType::IQ4_XS => Some((136, 256)),
        DType::Q8_0 => Some((34, 32)),
        _ => None,
    }
}

/// Включён ли векторный путь (по умолчанию да, если процессор умеет).
///
/// Ответ кэшируется: функция зовётся на каждую строку, а `env::var` — это
/// лок и аллокация, то есть миллисекунды на токен.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("FULCRUM_SIMD").is_ok_and(|v| v == "0" || v == "false" || v == "no") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// `dot(row, x)` — одна строка весов на вектор активации.
///
/// `row` содержит целое число блоков формата, `x` — столько же значений,
/// сколько в них весов (`blocks × per`). Раскладка проверяется здесь, а не в
/// вызывающем коде: ошибка в ширине должна рубить прогон, а не давать половину
/// суммы.
pub fn dot_row(dtype: DType, row: &[u8], x: &[f32]) -> Result<f32, String> {
    let (bytes, per) = match layout(dtype) {
        Some(v) => v,
        None => return dot_row_scalar(dtype, row, x),
    };
    if row.len() % bytes != 0 {
        return Err(format!(
            "{}: строка {} байт не кратна блоку {bytes}",
            dtype.name(),
            row.len()
        ));
    }
    let blocks = row.len() / bytes;
    if x.len() != blocks * per {
        return Err(format!(
            "{}: x длиной {}, а блоков {blocks}×{per} = {}",
            dtype.name(),
            x.len(),
            blocks * per
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if enabled() {
            // SAFETY: наличие AVX2 и FMA проверено `enabled()` один раз на
            // процесс; все обращения к памяти ограничены проверенными выше
            // `blocks` и шириной `per`.
            unsafe {
                return Ok(match dtype {
                    DType::Q4_K => x86::dot_q4_k_avx2(row, x, blocks),
                    DType::Q5_K => x86::dot_q5_k_avx2(row, x, blocks),
                    DType::Q6_K => x86::dot_q6_k_avx2(row, x, blocks),
                    DType::IQ4_XS => x86::dot_iq4_xs_avx2(row, x, blocks),
                    DType::Q8_0 => x86::dot_q8_0_avx2(row, x, blocks),
                    _ => unreachable!("layout() и ветки совпадают"),
                });
            }
        }
    }
    dot_row_scalar(dtype, row, x)
}

thread_local! {
    /// Буфер для скалярного пути: одна аллокация на поток, а не на строку.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Эталон: деквант в буфер и последовательная сумма. Тем же путём идут
/// форматы, для которых вектора ещё нет.
pub fn dot_row_scalar(dtype: DType, row: &[u8], x: &[f32]) -> Result<f32, String> {
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < x.len() {
            buf.resize(x.len(), 0.0);
        }
        let vals = &mut buf[..x.len()];
        dequant_row_by_id(dtype as u32, row, vals)
            .map_err(|e| format!("{}: {e}", dtype.name()))?;
        let mut acc = 0f32;
        for i in 0..vals.len() {
            acc += vals[i] * x[i];
        }
        Ok(acc)
    })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use crate::quant::{f16_at, scale_min_k4, KVALUES_IQ4NL};

    /// Свёртка восьми полос в одно число. Через память, а не `hadd`-каскад:
    /// считается раз на строку, зато нет зависимости от формы интринсика с
    /// номером перестановки.
    #[inline]
    unsafe fn hsum256(v: __m256) -> f32 {
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), v);
        let mut acc = 0f32;
        let mut i = 0;
        while i < 8 {
            acc += lanes[i];
            i += 1;
        }
        acc
    }

    /// Старший бит кванта Q5_K: у пары под-блоков `t` младший из пары берёт
    /// бит `2t` каждого байта `qh`, старший — бит `2t+1` (так же двигаются
    /// `u1`/`u2` в `dequant_q5_k`). Шифт 16-битными словами «загрязняет»
    /// старшие биты байта — маска `1` это снимает, ровно как в ggml.
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    unsafe fn q5_hi_bits(qh: __m128i, bit: usize) -> __m128i {
        let one = _mm_set1_epi8(1);
        let sh = match bit {
            0 => qh,
            1 => _mm_srli_epi16::<1>(qh),
            2 => _mm_srli_epi16::<2>(qh),
            3 => _mm_srli_epi16::<3>(qh),
            4 => _mm_srli_epi16::<4>(qh),
            5 => _mm_srli_epi16::<5>(qh),
            6 => _mm_srli_epi16::<6>(qh),
            _ => _mm_srli_epi16::<7>(qh),
        };
        _mm_slli_epi16::<4>(_mm_and_si128(sh, one))
    }

    /// Два старших бита кванта Q6_K (значение `0..3`, сдвинутое в `<<4`).
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    unsafe fn q6_hi_bits(qh: __m128i, s: usize) -> __m128i {
        let three = _mm_set1_epi8(3);
        let sh = match s {
            0 => qh,
            1 => _mm_srli_epi16::<2>(qh),
            2 => _mm_srli_epi16::<4>(qh),
            _ => _mm_srli_epi16::<6>(qh),
        };
        _mm_slli_epi16::<4>(_mm_and_si128(sh, three))
    }

    /// Q4_K: 144 байта на 256 значений, 8 под-блоков по 32.
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    pub unsafe fn dot_q4_k_avx2(row: &[u8], x: &[f32], blocks: usize) -> f32 {
        let mask = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut xo = 0usize;
        for b in 0..blocks {
            let block = &row[b * 144..(b + 1) * 144];
            let d = f16_at(block, 0);
            let dmin = f16_at(block, 2);
            let scales = &block[4..16];
            let qs = &block[16..144];
            for i in 0..8usize {
                let (sc, m) = scale_min_k4(i, scales);
                let d1 = _mm256_set1_ps(d * sc);
                let m1 = _mm256_set1_ps(dmin * m);
                let src = qs.as_ptr().add((i / 2) * 32);
                for g in 0..4usize {
                    let chunk = _mm_loadl_epi64(src.add(g * 8) as *const __m128i);
                    // старшие нибблы: сдвиг 16-битными словами + маска, как в ggml
                    let nib = if i % 2 == 1 {
                        _mm_and_si128(_mm_srli_epi16::<4>(chunk), mask)
                    } else {
                        _mm_and_si128(chunk, mask)
                    };
                    let q = _mm256_cvtepu8_epi32(nib);
                    let v = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q), d1), m1);
                    let xv = _mm256_loadu_ps(x.as_ptr().add(xo + g * 8));
                    acc = _mm256_fmadd_ps(v, xv, acc);
                }
                xo += 32;
            }
        }
        hsum256(acc)
    }

    /// Q5_K: 176 байт (d, dmin, scales[12], qh[32], ql[128]).
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    pub unsafe fn dot_q5_k_avx2(row: &[u8], x: &[f32], blocks: usize) -> f32 {
        let mask = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut xo = 0usize;
        for b in 0..blocks {
            let block = &row[b * 176..(b + 1) * 176];
            let d = f16_at(block, 0);
            let dmin = f16_at(block, 2);
            let scales = &block[4..16];
            let qh = &block[16..48];
            let ql = &block[48..176];
            let qh_lo = _mm_loadu_si128(qh.as_ptr() as *const __m128i);
            let qh_hi = _mm_loadu_si128(qh.as_ptr().add(16) as *const __m128i);
            for i in 0..8usize {
                let (sc, m) = scale_min_k4(i, scales);
                let d1 = _mm256_set1_ps(d * sc);
                let m1 = _mm256_set1_ps(dmin * m);
                let t = i / 2;
                // Чётный под-блок берёт бит `2t`, нечётный — `2t+1`.
                let bit = if i % 2 == 1 { 2 * t + 1 } else { 2 * t };
                let hi_lo = q5_hi_bits(qh_lo, bit);
                let hi_hi = q5_hi_bits(qh_hi, bit);
                let src = ql.as_ptr().add(t * 32);
                for half in 0..2usize {
                    let hi = if half == 0 { hi_lo } else { hi_hi };
                    for g in 0..2usize {
                        let off = half * 16 + g * 8;
                        let chunk = _mm_loadl_epi64(src.add(off) as *const __m128i);
                        let nib = if i % 2 == 1 {
                            _mm_and_si128(_mm_srli_epi16::<4>(chunk), mask)
                        } else {
                            _mm_and_si128(chunk, mask)
                        };
                        let hb = if g == 0 { hi } else { _mm_srli_si128::<8>(hi) };
                        let q = _mm256_cvtepu8_epi32(_mm_add_epi8(nib, hb));
                        let v = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q), d1), m1);
                        let xv = _mm256_loadu_ps(x.as_ptr().add(xo + off));
                        acc = _mm256_fmadd_ps(v, xv, acc);
                    }
                }
                xo += 32;
            }
        }
        hsum256(acc)
    }

    /// Q6_K: 210 байт (`ql[128]`, `qh[64]`, `scales[16]` i8, `d` f16 в конце).
    /// Код 0..63 со смещением 32, шкала — на 16 значений.
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    pub unsafe fn dot_q6_k_avx2(row: &[u8], x: &[f32], blocks: usize) -> f32 {
        let mask = _mm_set1_epi8(0x0F);
        let bias = _mm256_set1_epi32(32);
        let mut acc = _mm256_setzero_ps();
        for b in 0..blocks {
            let block = &row[b * 210..(b + 1) * 210];
            let d = f16_at(block, 208);
            for n in 0..2usize {
                let ql = block[n * 64..n * 64 + 64].as_ptr();
                let qh = block[128 + n * 32..128 + n * 32 + 32].as_ptr();
                let sc = block[192 + n * 8..192 + n * 8 + 8].as_ptr();
                let base = n * 128;
                for half in 0..2usize {
                    let qh16 = _mm_loadu_si128(qh.add(half * 16) as *const __m128i);
                    for j in 0..4usize {
                        let s = d * *(sc.add(half + 2 * j)) as i8 as f32;
                        let s = _mm256_set1_ps(s);
                        let hi = q6_hi_bits(qh16, j);
                        let ql16 =
                            _mm_loadu_si128(ql.add((j & 1) * 32 + half * 16) as *const __m128i);
                        let nib = if j >= 2 {
                            _mm_and_si128(_mm_srli_epi16::<4>(ql16), mask)
                        } else {
                            _mm_and_si128(ql16, mask)
                        };
                        let q6 = _mm_or_si128(nib, hi); // 0..63
                        let xoff = b * 256 + base + j * 32 + half * 16;
                        for g in 0..2usize {
                            let q8 = if g == 0 {
                                q6
                            } else {
                                _mm_srli_si128::<8>(q6)
                            };
                            let q = _mm256_cvtepu8_epi32(q8);
                            let q = _mm256_sub_epi32(q, bias);
                            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(q), s);
                            let xv = _mm256_loadu_ps(x.as_ptr().add(xoff + g * 8));
                            acc = _mm256_fmadd_ps(v, xv, acc);
                        }
                    }
                }
            }
        }
        hsum256(acc)
    }

    /// IQ4_XS: 136 байт на 256 значений; коды — индексы в таблицу `IQ4_NL`,
    /// которая целиком влезает в один 16-байтный `pshufb`.
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    pub unsafe fn dot_iq4_xs_avx2(row: &[u8], x: &[f32], blocks: usize) -> f32 {
        let tbl = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let nib = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut xo = 0usize;
        for b in 0..blocks {
            let chunk = &row[b * 136..(b + 1) * 136];
            let d = f16_at(chunk, 0);
            let scales_h = u16::from_le_bytes([chunk[2], chunk[3]]);
            let scales_l = &chunk[4..8];
            let qs = &chunk[8..136];
            for ib in 0..8usize {
                let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                let hi = ((scales_h >> (2 * ib)) & 3) as u8;
                let dl = d * ((lo | (hi << 4)) as i32 - 32) as f32;
                let dv = _mm256_set1_ps(dl);
                let b16 = _mm_loadu_si128(qs.as_ptr().add(ib * 16) as *const __m128i);
                let lo_idx = _mm_and_si128(b16, nib);
                let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(b16), nib);
                let vlo = _mm_shuffle_epi8(tbl, lo_idx);
                let vhi = _mm_shuffle_epi8(tbl, hi_idx);
                // Раскладка блока: сначала 16 значений младших нибблов, за ними
                // 16 старших (так же читает `dequant_iq4_xs`).
                for g in 0..2usize {
                    let ql = if g == 0 { vlo } else { _mm_srli_si128::<8>(vlo) };
                    let v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql)), dv);
                    let xv = _mm256_loadu_ps(x.as_ptr().add(xo + g * 8));
                    acc = _mm256_fmadd_ps(v, xv, acc);

                    let qh = if g == 0 { vhi } else { _mm_srli_si128::<8>(vhi) };
                    let v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh)), dv);
                    let xv = _mm256_loadu_ps(x.as_ptr().add(xo + 16 + g * 8));
                    acc = _mm256_fmadd_ps(v, xv, acc);
                }
                xo += 32;
            }
        }
        hsum256(acc)
    }

    /// Q8_0: 34 байта на 32 значения (`d`, затем 32 `i8`).
    #[target_feature(enable = "avx2")]
    #[target_feature(enable = "fma")]
    pub unsafe fn dot_q8_0_avx2(row: &[u8], x: &[f32], blocks: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mut xo = 0usize;
        for b in 0..blocks {
            let block = &row[b * 34..(b + 1) * 34];
            let d = _mm256_set1_ps(f16_at(block, 0));
            let qs = block[2..34].as_ptr();
            for g in 0..4usize {
                let v8 = _mm_loadl_epi64(qs.add(g * 8) as *const __m128i);
                let q = _mm256_cvtepi8_epi32(v8);
                let v = _mm256_mul_ps(_mm256_cvtepi32_ps(q), d);
                let xv = _mm256_loadu_ps(x.as_ptr().add(xo + g * 8));
                acc = _mm256_fmadd_ps(v, xv, acc);
            }
            xo += 32;
        }
        hsum256(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(what: &str, dtype: DType, got: f32, want: f32) {
        let scale = want.abs().max(1e-6);
        assert!(
            (got - want).abs() / scale < 1e-5,
            "{}: {what} {got} против скаляра {want}",
            dtype.name()
        );
    }

    /// Те же байты через скалярный и векторный путь: числа обязаны сойтись.
    ///
    /// Вектор зовём ещё и напрямую: если машина умеет AVX2, тест обязан
    /// проверить именно его, а не уехать в запасной скалярный путь.
    fn parity(dtype: DType, row: &[u8], x: &[f32]) {
        let want = dot_row_scalar(dtype, row, x).expect("скаляр");
        let got = dot_row(dtype, row, x).expect("вектор");
        close("через dot_row", dtype, got, want);

        #[cfg(target_arch = "x86_64")]
        if enabled() {
            let (bytes, _) = layout(dtype).expect("формат с вектором");
            let blocks = row.len() / bytes;
            let direct = unsafe {
                match dtype {
                    DType::Q4_K => x86::dot_q4_k_avx2(row, x, blocks),
                    DType::Q5_K => x86::dot_q5_k_avx2(row, x, blocks),
                    DType::Q6_K => x86::dot_q6_k_avx2(row, x, blocks),
                    DType::IQ4_XS => x86::dot_iq4_xs_avx2(row, x, blocks),
                    DType::Q8_0 => x86::dot_q8_0_avx2(row, x, blocks),
                    _ => want,
                }
            };
            close("AVX2 напрямую", dtype, direct, want);
        }
    }

    fn pseudo(seed: u64, n: usize, out: &mut Vec<u8>) {
        // Детерминированный «мусор»: тест не должен зависеть от rand.
        let mut s = seed | 1;
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((s >> 33) as u8);
        }
    }

    fn xvec(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.017).sin()).collect()
    }

    /// `d` = 0.0625 в f16 (`0x2C00`), чтобы шкалы были нормальными числами,
    /// а не inf/NaN из случайных байтов.
    fn set_f16(row: &mut [u8], off: usize, lo: u8, hi: u8) {
        row[off] = lo;
        row[off + 1] = hi;
    }

    #[test]
    fn q4_k_parity() {
        for blocks in [1usize, 3, 7] {
            let mut row = Vec::new();
            pseudo(11 + blocks as u64, blocks * 144, &mut row);
            for b in 0..blocks {
                set_f16(&mut row, b * 144, 0x00, 0x2C); // d
                set_f16(&mut row, b * 144 + 2, 0x00, 0x1C); // dmin = 2^-8
            }
            let x = xvec(blocks * 256);
            parity(DType::Q4_K, &row, &x);
        }
    }

    #[test]
    fn q5_k_parity() {
        for blocks in [1usize, 2, 5] {
            let mut row = Vec::new();
            pseudo(13 + blocks as u64, blocks * 176, &mut row);
            for b in 0..blocks {
                set_f16(&mut row, b * 176, 0x00, 0x2C);
                set_f16(&mut row, b * 176 + 2, 0x00, 0x1C);
            }
            let x = xvec(blocks * 256);
            parity(DType::Q5_K, &row, &x);
        }
    }

    #[test]
    fn q6_k_parity() {
        for blocks in [1usize, 3, 4] {
            let mut row = Vec::new();
            pseudo(17 + blocks as u64, blocks * 210, &mut row);
            for b in 0..blocks {
                set_f16(&mut row, b * 210 + 208, 0x00, 0x2C);
            }
            let x = xvec(blocks * 256);
            parity(DType::Q6_K, &row, &x);
        }
    }

    #[test]
    fn iq4_xs_parity() {
        for blocks in [1usize, 2, 5] {
            let mut row = Vec::new();
            pseudo(7 + blocks as u64, blocks * 136, &mut row);
            for b in 0..blocks {
                set_f16(&mut row, b * 136, 0x00, 0x30); // d = 0.125
            }
            let x = xvec(blocks * 256);
            parity(DType::IQ4_XS, &row, &x);
        }
    }

    #[test]
    fn q8_0_parity() {
        for blocks in [1usize, 4, 9] {
            let mut row = Vec::new();
            pseudo(3 + blocks as u64, blocks * 34, &mut row);
            for b in 0..blocks {
                set_f16(&mut row, b * 34, 0x00, 0x34); // d = 0.25
            }
            let x = xvec(blocks * 32);
            parity(DType::Q8_0, &row, &x);
        }
    }

    /// Формат без вектора обязан считать скалярно — и тем же числом.
    #[test]
    fn unsupported_format_falls_back_to_scalar() {
        let mut row = Vec::new();
        pseudo(5, 84, &mut row); // Q2_K: 84 байта на 256 значений
        set_f16(&mut row, 80, 0x00, 0x2C);
        let x = xvec(256);
        let got = dot_row(DType::Q2_K, &row, &x).expect("Q2_K");
        let want = dot_row_scalar(DType::Q2_K, &row, &x).expect("скаляр");
        assert_eq!(got.to_bits(), want.to_bits(), "без вектора путь один");
    }

    /// Ширина не сошлась — ошибка, а не «половина суммы».
    #[test]
    fn width_mismatch_is_an_error() {
        let row = vec![0u8; 144];
        let err = dot_row(DType::Q4_K, &row, &[1.0; 128]).unwrap_err();
        assert!(err.contains("256"), "{err}");
        let err = dot_row(DType::Q4_K, &vec![0u8; 100], &[1.0; 256]).unwrap_err();
        assert!(err.contains("кратна"), "{err}");
    }
}
