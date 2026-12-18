//! Паритет бэкендов (E4): числа не должны зависеть от того, чем считаем.
//!
//! Три уровня:
//! 1. `CpuBackend` против независимой наивной реализации — ловит ошибки
//!    рефакторинга самого шва «модель → GEMV»;
//! 2. `HipBackend` на поддельной `libamdhip64.so` — проверяет всю проводку
//!    (память, модуль, запуск ядра) в CI без видеокарты;
//! 3. отказ при несовместимом формате — модель не должна молча считать мусор.
//!
//! Настоящая карта проверяется тем же тестом без заглушки: `FULCRUM_HIP_LIB`
//! указывает на реальную `libamdhip64.so`, `FULCRUM_HIP_MODULE` — на `.hsaco`.

use fulcrum_gguf::DType;
use fulcrum_kernels::quant::{copy_f32, dequant_f16};
use fulcrum_runtime::backend::{Backend, CpuBackend, Gemv};
use fulcrum_runtime::hip::HipBackend;
use fulcrum_runtime::llama::LlamaModel;
use fulcrum_testkit::*;

/// Независимая реализация GEMV: другой порядок суммирования (f64-аккумулятор).
/// Если шов «модель → бэкенд» перепутает строки или размеры, это вылезет тут.
struct RefBackend;

impl Backend for RefBackend {
    fn name(&self) -> &'static str {
        "ref"
    }

    fn supports(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F16)
    }

    fn gemv(&self, g: &Gemv<'_>, y: &mut [f32]) -> Result<(), String> {
        g.validate()?;
        let n_in = g.in_dim();
        for r in 0..g.n_out {
            let row = &g.rows[r * g.row_bytes..(r + 1) * g.row_bytes];
            let mut vals = vec![0f32; n_in];
            match g.dtype {
                DType::F32 => copy_f32(row, &mut vals),
                DType::F16 => dequant_f16(row, &mut vals),
                other => return Err(format!("ref: {other:?}")),
            }
            let mut acc = 0f64;
            for i in (0..n_in).rev() {
                acc += vals[i] as f64 * g.x[i] as f64;
            }
            y[r] = acc as f32;
        }
        Ok(())
    }
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn cpu_backend_matches_independent_reference() {
    let path = Synth::tiny().gguf().write("parity-ref");
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut reference = LlamaModel::load_with_backend(&path, Box::new(RefBackend)).unwrap();
    assert_eq!(cpu.backend_name(), "cpu");
    assert_eq!(reference.backend_name(), "ref");

    let a = cpu.eval_tokens(&[3, 17, 42]);
    let b = reference.eval_tokens(&[3, 17, 42]);
    let diff = max_rel_diff(&a, &b);
    assert!(diff < 1e-5, "CPU и независимая реализация разошлись: {diff:e}");
}

#[test]
fn hip_backend_matches_cpu_through_stub_driver() {
    // Заглушка libamdhip64.so: 2 устройства, «VRAM» на хосте, ядро gemv_f32
    // считает y = W·x. Проверяем весь путь, включая передачу аргументов.
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc — заглушку libamdhip64.so не собрать");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).expect("заглушка HIP");
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").expect("модуль+ядро");
    assert!(backend.is_gpu());
    assert_eq!(backend.name(), "hip");
    assert_eq!(backend.device().multiprocessors, 60);
    assert!(backend.describe().contains("MI50"), "{}", backend.describe());

    let path = Synth::tiny().gguf().write("parity-hip");
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut gpu = LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap();
    assert_eq!(gpu.backend_name(), "hip");

    let prompts: [&[u32]; 3] = [&[3, 17, 42], &[1, 1, 1], &[0, 63]];
    for prompt in prompts {
        let a = cpu.eval_tokens(prompt);
        let b = gpu.eval_tokens(prompt);
        let diff = max_rel_diff(&a, &b);
        assert!(diff < 1e-6, "HIP и CPU разошлись на {prompt:?}: {diff:e}");
        // и top-1 совпадает — именно это проверяет паритетный тест на железе
        let top = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };
        assert_eq!(top(&a), top(&b), "разный top-1 на {prompt:?}");
    }
}

#[test]
fn hip_backend_handles_q4k_weights() {
    // E4-б: квантованные веса деквантуются на CPU и уезжают в VRAM плотными.
    // Проверяем, что на ненулевых значениях HIP и CPU дают одинаковые логиты:
    // сдвиг строки, неверный размер буфера или ключ кэша это сломают.
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();

    let spec = Synth {
        d_model: 256,
        n_layers: 1,
        n_heads: 4,
        n_kv: 2,
        d_ff: 256,
        n_vocab: 64,
        ctx: 64,
    };
    let path = spec.gguf_q4k().write("hip-q4k-parity");

    // int8-активации — отдельный тест со своим допуском; здесь сверяется
    // раскладка форматов, поэтому путь float.
    let backend = backend.with_gemv_int8(false);
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut gpu = LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap();

    let a = cpu.eval_tokens(&[3, 17, 42]);
    let b = gpu.eval_tokens(&[3, 17, 42]);
    assert!(a.iter().any(|v| v.abs() > 1e-6), "нули — тест ничего не проверит");
    let diff = max_rel_diff(&a, &b);
    assert!(diff < 1e-6, "Q4_K: HIP и CPU разошлись на {diff:e}");
    // каждый тензор должен оказаться в VRAM один раз, а не по разу на токен
    let cached = gpu.vram_used();
    assert!(cached > 0, "веса не попали в кэш VRAM");
    let a2 = cpu.eval_tokens(&[3, 17, 42]);
    let b2 = gpu.eval_tokens(&[3, 17, 42]);
    assert_eq!(gpu.vram_used(), cached, "кэш вырос на повторном проходе");
    assert!(max_rel_diff(&a2, &b2) < 1e-6);
}

#[test]
fn new_quants_load_and_unknown_still_fail() {
    let spec = Synth {
        d_model: 256,
        n_layers: 1,
        n_heads: 4,
        n_kv: 2,
        d_ff: 256,
        n_vocab: 64,
        ctx: 32,
    };

    // Q3_K и Q8_K раньше отвергались, теперь считаются: модель грузится,
    // логиты конечны и детерминированы
    for dt in [
        DT_Q4_0,
        DT_Q4_1,
        DT_Q5_0,
        DT_Q5_1,
        DT_Q8_0,
        DT_Q3_K,
        DT_Q8_K,
    ] {
        let path = spec.gguf_quantized(dt).write(&format!("quants-ok-{dt}"));
        let mut m = LlamaModel::load(&path).unwrap_or_else(|e| panic!("dtype {dt}: {e}"));
        let a = m.eval_tokens(&[1, 2, 3]);
        let b = m.eval_tokens(&[1, 2, 3]);
        assert!(a.iter().all(|v| v.is_finite()), "dtype {dt}: логиты не числа");
        assert_eq!(a, b, "dtype {dt}: недетерминизм");
    }

    // IQ2_XS (кодбуки) по-прежнему не умеем: отказ до первого токена, с именем
    let path = spec.gguf_quantized(DT_IQ2_XS).write("unsupported-iq2xs");
    match LlamaModel::load(&path) {
        Ok(_) => panic!("CPU не должен грузить IQ2_XS"),
        Err(e) => assert!(e.contains("iq2_xs"), "{e}"),
    }

    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"stub").unwrap();
    match LlamaModel::load_with_backend(&path, Box::new(backend)) {
        Ok(_) => panic!("HIP не должен грузить IQ2_XS"),
        Err(e) => {
            assert!(e.contains("iq2_xs"), "{e}");
            assert!(e.contains("--backend cpu"), "{e}");
        }
    }
}

#[test]
fn hip_backend_reports_missing_library_as_text() {
    // На машине без AMD (и в CI) путь должен давать человеческий текст,
    // а не панику. Если HIP вдруг есть — тест просто не проверяет ошибку.
    match HipBackend::open(b"stub") {
        Ok(b) => {
            eprintln!("пропуск: на этой машине есть настоящий HIP ({})", b.describe());
        }
        Err(e) => {
            assert!(
                e.contains("libamdhip64") || e.contains("устройств") || e.contains("FULCRUM_HIP_LIB"),
                "неожиданная ошибка: {e}"
            );
        }
    }
}

#[test]
fn cpu_backend_is_default_and_gpu_flag_is_false() {
    let path = Synth::tiny().gguf().write("parity-default");
    let model = LlamaModel::load(&path).unwrap();
    assert_eq!(model.backend_name(), "cpu");
    assert!(!CpuBackend::default().is_gpu());
}

#[test]
fn threads_do_not_change_numbers() {
    // Многопоточность делит строки, а не сумму внутри строки, поэтому числа
    // обязаны совпасть бит-в-бит. Сравниваем именно биты: `-0.0 == 0.0` и NaN
    // скрыли бы расхождение.
    let path = Synth::tiny().gguf().write("threads-parity");
    let mut one = LlamaModel::load_with_backend(&path, Box::new(CpuBackend::with_threads(1))).unwrap();
    let mut four = LlamaModel::load_with_backend(&path, Box::new(CpuBackend::with_threads(4))).unwrap();
    assert_eq!(one.threads(), 1);
    assert_eq!(four.threads(), 4);

    let a = one.eval_tokens(&[3, 17, 42]);
    let b = four.eval_tokens(&[3, 17, 42]);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&a), bits(&b), "многопоточный GEMV изменил числа");
}

#[test]
fn threads_more_than_rows_is_fine() {
    // 4 строки и 32 потока: лишние воркеры не должны ни падать, ни менять числа
    let path = Synth::tiny().gguf().write("threads-many");
    let mut one = LlamaModel::load_with_backend(&path, Box::new(CpuBackend::with_threads(1))).unwrap();
    let mut many = LlamaModel::load_with_backend(&path, Box::new(CpuBackend::with_threads(32))).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&one.eval_tokens(&[1, 2, 3])), bits(&many.eval_tokens(&[1, 2, 3])));
}

/// Квантованные веса уезжают в VRAM как есть: ядро `gemv_quant` разбирает
/// Q8_0 сам, поэтому HIP и CPU должны сойтись и на модели, чьи веса q8_0.
///
/// Проверка важна именно для Q8_0: раньше такой файл раздувался в f32 (4×), и
/// это был стоп-фактор для 22-гигабайтной модели.
/// Упаковать строку в Q8_0: на каждые 32 значения — f16-шкала и 32 int8.
fn q8_0_row(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity(vals.len() / 32 * 34);
    for chunk in vals.chunks(32) {
        let mx = chunk.iter().fold(0f32, |a, b| a.max(b.abs()));
        let d = if mx > 0.0 { mx / 127.0 } else { 0.0 };
        // f16-шкала: приводим через полуточность грубо, этого достаточно —
        // важно, что CPU и HIP читают одни и те же байты
        let half_bits = f32_to_f16_bits(d);
        out.extend_from_slice(&half_bits.to_le_bytes());
        for &v in chunk {
            let q = if d > 0.0 { (v / d).round().clamp(-127.0, 127.0) } else { 0.0 };
            out.push(q as i8 as u8);
        }
    }
    out
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = ((bits >> 13) & 0x3FF) as u16;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | mant
}

/// Упаковать строку в Q6_K: значения уже целые из [-32, 31], шкала `d = 1`,
/// все 16 шкал подблоков = 1 — тогда обратное чтение даёт ровно эти значения.
fn q6_k_row(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 256, 0);
    let mut out = Vec::with_capacity(vals.len() / 256 * 210);
    for chunk in vals.chunks(256) {
        let q: Vec<i32> = chunk.iter().map(|v| *v as i32 + 32).collect();
        let mut blk = vec![0u8; 210];
        for half in 0..2usize {
            let base = half * 128;
            for l in 0..32usize {
                let (q1, q2) = (q[base + l], q[base + l + 32]);
                let (q3, q4) = (q[base + l + 64], q[base + l + 96]);
                blk[half * 64 + l] = ((q1 & 0xF) | ((q3 & 0xF) << 4)) as u8;
                blk[half * 64 + l + 32] = ((q2 & 0xF) | ((q4 & 0xF) << 4)) as u8;
                let hi = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
                blk[128 + half * 32 + l] = hi as u8;
            }
            for k in 0..8usize {
                blk[192 + half * 8 + k] = 1; // шкала подблока
            }
        }
        let one_f16: u16 = 0x3C00;
        blk[208..210].copy_from_slice(&one_f16.to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

/// Q4_K: `d = 1`, `dmin = 0`, все шкалы = 1 → значение = 4-битка 0..15.
fn q4_k_row(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 256, 0);
    let mut out = Vec::with_capacity(vals.len() / 256 * 144);
    for chunk in vals.chunks(256) {
        let q: Vec<u8> = chunk.iter().map(|v| (*v).round().clamp(0.0, 15.0) as u8).collect();
        let mut blk = vec![0u8; 144];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
                                                             // dmin = 0
        let scales = [1u8, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
        blk[4..16].copy_from_slice(&scales);
        for i in 0..4usize {
            for l in 0..32usize {
                blk[16 + i * 32 + l] = q[i * 64 + l] | (q[i * 64 + 32 + l] << 4);
            }
        }
        out.extend_from_slice(&blk);
    }
    out
}

/// Q5_K: то же, но 5 бит — значения 0..31, старший бит в `qh[32]`.
fn q5_k_row(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 256, 0);
    let mut out = Vec::with_capacity(vals.len() / 256 * 176);
    for chunk in vals.chunks(256) {
        let q: Vec<u8> = chunk.iter().map(|v| (*v).round().clamp(0.0, 31.0) as u8).collect();
        let mut blk = vec![0u8; 176];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        let scales = [1u8, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
        blk[4..16].copy_from_slice(&scales);
        for i in 0..4usize {
            for l in 0..32usize {
                let (lo, hi) = (q[i * 64 + l], q[i * 64 + 32 + l]);
                blk[48 + i * 32 + l] = (lo & 0xF) | ((hi & 0xF) << 4);
                let b1 = (lo >> 4) & 1;
                let b2 = (hi >> 4) & 1;
                blk[16 + l] |= b1 << (2 * i) | b2 << (2 * i + 1);
            }
        }
        out.extend_from_slice(&blk);
    }
    out
}

/// Таблица IQ4_NL — значения, которые может выдать IQ4_XS.
const KV_IQ4NL: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// IQ4_XS: `d = 1`, код шкалы подблока 33 (`1 | 2<<4` → 33 − 32 = 1), значения
/// берутся по таблице IQ4_NL.
fn iq4_xs_row(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 256, 0);
    let mut out = Vec::with_capacity(vals.len() / 256 * 136);
    for chunk in vals.chunks(256) {
        // индекс в таблице — по значению (кодируем именно табличные значения)
        let idx: Vec<u8> = chunk
            .iter()
            .map(|v| {
                let mut best = (0usize, f32::MAX);
                for (i, k) in KV_IQ4NL.iter().enumerate() {
                    let d = (v - k).abs();
                    if d < best.1 {
                        best = (i, d);
                    }
                }
                best.0 as u8
            })
            .collect();
        let mut blk = vec![0u8; 136];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        blk[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes()); // все старшие 2 бита шкал = 2
        blk[4..8].copy_from_slice(&[0x11, 0x11, 0x11, 0x11]); // все младшие 4 бита = 1
        for ib in 0..8usize {
            for j in 0..16usize {
                blk[8 + ib * 16 + j] = idx[ib * 32 + j] | (idx[ib * 32 + j + 16] << 4);
            }
        }
        out.extend_from_slice(&blk);
    }
    out
}

/// Модель с настоящими (не нулевыми) весами в квантованном формате — чтобы
/// сравнение HIP и CPU было содержательным.
///
/// `dtype` 8 — Q8_0 (блок 32 значения), 14 — Q6_K (блок 256), поэтому для
/// Q6_K размерности берутся кратными 256.
fn synth_quantized(tag: &str, dtype: u32) -> std::path::PathBuf {
    use fulcrum_testkit::{GgufBuilder, MetaVal};
    let d = if matches!(dtype, 12 | 13 | 14 | 23) { 256 } else { 64 };
    let ff = d;
    let (vocab, n_heads, n_kv, n_layers, ctx) = (32usize, 4usize, 2usize, 2usize, 32usize);
    let dh = d / n_heads;
    let val = |n: usize, seed: f32| -> Vec<f32> {
        let raw: Vec<f32> = (0..n).map(|i| (((i as f32 + 1.0) * seed).sin()) * 0.5).collect();
        if dtype == 23 {
            // IQ4_XS кодирует только значения из таблицы IQ4_NL
            raw.iter().map(|v| v * 110.0).collect()
        } else if dtype == 14 {
            // Q6_K здесь кодирует только целые из [-32, 31]
            raw.iter().map(|v| (v * 20.0).round()).collect()
        } else if dtype == 12 || dtype == 13 {
            // Q4_K/Q5_K — целые 0..15 / 0..31
            raw.iter().map(|v| (v * 30.0).round()).collect()
        } else {
            raw
        }
    };
    let w = |n: usize, seed: f32| {
        let v = val(n, seed);
        match dtype {
            14 => q6_k_row(&v),
            12 => q4_k_row(&v),
            13 => q5_k_row(&v),
            23 => iq4_xs_row(&v),
            _ => q8_0_row(&v),
        }
    };

    let mut b = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("llama".into()))
        .meta("llama.block_count", MetaVal::U32(n_layers as u32))
        .meta("llama.embedding_length", MetaVal::U32(d as u32))
        .meta("llama.attention.head_count", MetaVal::U32(n_heads as u32))
        .meta("llama.attention.head_count_kv", MetaVal::U32(n_kv as u32))
        .meta("llama.feed_forward_length", MetaVal::U32(ff as u32))
        .meta("llama.context_length", MetaVal::U32(ctx as u32))
        .meta("llama.attention.layer_norm_rms_epsilon", MetaVal::F32(1e-5))
        .meta("llama.rope.dimension_count", MetaVal::U32(dh as u32))
        .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
        .meta(
            "tokenizer.ggml.tokens",
            MetaVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
        )
        .tensor_raw("token_embd.weight", &[d as u64, vocab as u64], dtype, w(d * vocab, 0.1))
        .tensor_f32("output_norm.weight", &[d as u64], &vec![1.0f32; d])
        .tensor_raw("output.weight", &[d as u64, vocab as u64], dtype, w(d * vocab, 0.2));

    for il in 0..n_layers {
        let p = |n: &str| format!("blk.{il}.{n}");
        b = b
            .tensor_f32(&p("attn_norm.weight"), &[d as u64], &vec![1.0f32; d])
            .tensor_f32(&p("ffn_norm.weight"), &[d as u64], &vec![1.0f32; d])
            .tensor_raw(&p("attn_q.weight"), &[d as u64, d as u64], dtype, w(d * d, 0.3 + il as f32))
            .tensor_raw(
                &p("attn_k.weight"),
                &[d as u64, (n_kv * dh) as u64],
                dtype,
                w(d * n_kv * dh, 0.4 + il as f32),
            )
            .tensor_raw(
                &p("attn_v.weight"),
                &[d as u64, (n_kv * dh) as u64],
                dtype,
                w(d * n_kv * dh, 0.5 + il as f32),
            )
            .tensor_raw(&p("attn_output.weight"), &[d as u64, d as u64], dtype, w(d * d, 0.6 + il as f32))
            .tensor_raw(&p("ffn_gate.weight"), &[d as u64, ff as u64], dtype, w(d * ff, 0.7 + il as f32))
            .tensor_raw(&p("ffn_up.weight"), &[d as u64, ff as u64], dtype, w(d * ff, 0.8 + il as f32))
            .tensor_raw(&p("ffn_down.weight"), &[ff as u64, d as u64], dtype, w(d * ff, 0.9 + il as f32));
    }
    b.write(tag)
}

#[test]
fn hip_quant_kernel_matches_cpu_on_q8_0_weights() {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();

    let path = synth_quantized("hip-q8-parity", 8);
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut gpu = LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap();

    for prompt in [&[3u32, 17, 42][..], &[1, 1, 1][..]] {
        let a = cpu.eval_tokens(prompt);
        let b = gpu.eval_tokens(prompt);
        let diff = max_rel_diff(&a, &b);
        // 3e-5, а не 1e-6: CPU суммирует строку в восьми полосах AVX2, HIP —
        // своим порядком. Ошибка раскладки даёт порядок единиц, а не 2e-6.
        assert!(diff < 3e-5, "Q8_0: HIP и CPU разошлись на {prompt:?}: {diff:e}");
    }
}

/// Квантованные k-форматы, на которых работают реальные файлы (Q4_K/IQ4_XS —
/// основные в APEX/UD-квантах 35B, Q5_K/Q6_K — хвост), сверяются с CPU
/// байт-в-байт: раскладка `ql/qh/sc` и таблица IQ4_NL должны совпадать с
/// `quant.rs`, иначе модель посчитается тихо неправильно.
///
/// Допуск 3e-5, а не 1e-6: CPU теперь считает строку AVX2-ядром (восемь полос,
/// свёртка в конце), а HIP — своим порядком. Проверяется раскладка, а ошибка
/// раскладки даёт расхождение в единицы, не в 3e-6.
fn quant_parity(dtype: u32, name: &str) {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();

    let path = synth_quantized(&format!("hip-{name}-parity"), dtype);
    let mut cpu = LlamaModel::load(&path).unwrap();
    // раскладка формата, а не точность активаций: сверяемся на float-пути
    let mut gpu =
        LlamaModel::load_with_backend(&path, Box::new(backend.with_gemv_int8(false))).unwrap();

    for prompt in [&[7][..], &[2][..], &[7, 2, 3][..], &[3, 17, 42][..], &[7, 2][..]] {
        let a = cpu.eval_tokens(prompt);
        let b = gpu.eval_tokens(prompt);
        let diff = max_rel_diff(&a, &b);
        assert!(diff < 3e-5, "{name}: HIP и CPU разошлись на {prompt:?}: {diff:e}");
    }
}

#[test]
fn hip_quant_kernel_matches_cpu_on_q4_k_weights() {
    quant_parity(12, "Q4_K");
}

#[test]
fn hip_quant_kernel_matches_cpu_on_q5_k_weights() {
    quant_parity(13, "Q5_K");
}

#[test]
fn hip_quant_kernel_matches_cpu_on_q6_k_weights() {
    quant_parity(14, "Q6_K");
}

#[test]
fn hip_quant_kernel_matches_cpu_on_iq4_xs_weights() {
    quant_parity(23, "IQ4_XS");
}

/// Транспорт на горячем пути: под заглушкой HIP умеет `hipHostMalloc` и
/// `hipMemcpyAsync`, значит должен включиться быстрый путь (pinned + поток).
///
/// Это не косметика в логе: именно сюда уходила треть времени на реальной
/// карте (обмен x/y — 6.4 с из 27.7 с, загрузка весов — 8.8 с). Если быстрый
/// путь не включается, строка профиля обязана сказать это прямо, а не молчать.
#[test]
fn hip_fast_transport_is_reported_and_computes_same_numbers() {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();

    let path = synth_quantized("hip-fast-transport", 12);
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut gpu =
        LlamaModel::load_with_backend(&path, Box::new(backend.with_gemv_int8(false))).unwrap();
    let a = cpu.eval_tokens(&[3, 17, 42]);
    let b = gpu.eval_tokens(&[3, 17, 42]);
    assert!(max_rel_diff(&a, &b) < 1e-6);

    let line = gpu.backend_stats().expect("HIP обязан отдать строку профиля");
    assert!(
        line.contains("pinned+stream"),
        "заглушка умеет закреплённую память — быстрый путь должен быть включён: {line}"
    );
    assert!(!line.contains("постраничный"), "{line}");
}

/// Пул буферов: при тесном бюджете матрицы вытесняются и грузятся снова, но
/// считаться должно то же самое. Раньше на каждом вытеснении был
/// `hipMalloc`+`hipFree`, теперь — возврат в пул.
#[test]
fn hip_small_budget_still_parity_and_uses_pool() {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO")
        .unwrap()
        .with_vram_budget(1)
        .with_gemv_int8(false);
    let path = synth_quantized("hip-tight-budget", 12);
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut gpu = LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap();
    let a = cpu.eval_tokens(&[5, 9]);
    let b = gpu.eval_tokens(&[5, 9]);
    assert!(max_rel_diff(&a, &b) < 1e-6, "тесный бюджет не должен менять числа");
    let line = gpu.backend_stats().unwrap();
    // каждый токен снова платит PCIe — это видно в профиле, а не только в скорости
    assert!(line.contains("не влезли") || line.contains("загрузок"), "{line}");
}

/// LDS-ядро против варианта через глобальную память: числа обязаны совпасть
/// **бит-в-бит** (меняется только источник `x`, не порядок суммирования).
///
/// Заодно проверяется проводка: LDS-вариант выбирается, размер разделяемой
/// памяти передаётся, а `FULCRUM_GEMV_LDS=0` возвращает старый путь.
#[test]
fn hip_lds_kernel_is_bitwise_same_as_global_x() {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let path = synth_quantized("hip-lds-parity", 12);
    let mut cpu = LlamaModel::load(&path).unwrap();

    let load = |lds: bool| -> LlamaModel {
        let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
        let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO")
            .unwrap()
            .with_gemv_lds(lds)
            .with_gemv_int8(false);
        LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap()
    };

    let mut with_lds = load(true);
    let mut without = load(false);
    let a = with_lds.eval_tokens(&[3, 17, 42]);
    let b = without.eval_tokens(&[3, 17, 42]);
    assert_eq!(a, b, "LDS и глобальный вариант разошлись — это не оптимизация");
    assert!(max_rel_diff(&a, &cpu.eval_tokens(&[3, 17, 42])) < 1e-6);

    let line = with_lds.backend_stats().unwrap();
    assert!(line.contains("LDS-ядро"), "LDS-вариант не включился: {line}");
    assert!(line.contains("пакетов"), "пакетный запуск не включился: {line}");
    let off = without.backend_stats().unwrap();
    assert!(!off.contains("LDS-ядро"), "выключенный LDS всё равно считал: {off}");
    // пакет при этом остаётся: выключается источник `x`, а не батчирование
    assert!(off.contains("пакетов"), "без LDS пакет должен сохраниться: {off}");
}

/// Пакет GEMV обязан давать те же числа, что и по одному запуску на матрицу:
/// сливаются запуски, а не арифметика. Заодно проверяются нарезка по `MAX_SET`
/// (40 матриц → несколько запусков), разная высота матриц и отказ от пакета,
/// когда у матриц не совпадает ширина строки.
#[test]
fn hip_gemv_many_matches_one_by_one_bitwise() {
    use fulcrum_runtime::backend::GemvJob;

    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();

    let in_dim = 256usize;
    let x: Vec<f32> = (0..in_dim)
        .map(|i| ((i as f32 + 1.0) * 0.37).sin().abs() * 1.5)
        .collect();

    // 40 матриц Q4_K разной высоты: пакет режется по MAX_SET.
    let mats: Vec<Vec<u8>> = (0..40usize)
        .map(|m| {
            let mut buf = Vec::new();
            for r in 0..1 + m % 7 {
                let vals: Vec<f32> = (0..in_dim)
                    .map(|i| (((i + r * 3 + m * 5) as f32) * 0.11).sin().abs() * 15.0)
                    .collect();
                buf.extend_from_slice(&q4_k_row(&vals));
            }
            buf
        })
        .collect();
    let heights: Vec<usize> = (0..40usize).map(|m| 1 + m % 7).collect();

    let mut one: Vec<Vec<f32>> = heights.iter().map(|&n| vec![0f32; n]).collect();
    for (i, y) in one.iter_mut().enumerate() {
        let g = Gemv {
            name: "w",
            dtype: DType::Q4_K,
            rows: &mats[i],
            row_bytes: 144,
            n_out: heights[i],
            x: &x,
        };
        backend.gemv(&g, y).unwrap();
    }

    let mut batched: Vec<Vec<f32>> = heights.iter().map(|&n| vec![0f32; n]).collect();
    let before = backend.stats_line().unwrap();
    assert!(!before.contains("пакетов"), "поштучные запуски не должны попадать в пакетную статистику");
    {
        let mut jobs: Vec<GemvJob<'_>> = Vec::with_capacity(40);
        for (i, y) in batched.iter_mut().enumerate() {
            let g = Gemv {
                name: "w",
                dtype: DType::Q4_K,
                rows: &mats[i],
                row_bytes: 144,
                n_out: heights[i],
                x: &x,
            };
            jobs.push(GemvJob::new(g, y));
        }
        backend.gemv_many(&mut jobs).unwrap();
    }
    assert_eq!(one, batched, "пакет GEMV разошёлся с поштучным запуском");
    let after = backend.stats_line().unwrap();
    assert!(after.contains("пакетов"), "пакет не склеил ни одного запуска: {after}");

    // Разные форматы (а значит и `row_bytes`) — пакет невозможен, но числа те
    // же: бэкенд обязан откатиться на путь «по очереди».
    // два блока по 34 Б — высота 2
    let q8 = q8_0_row(&x)[..68].to_vec();
    let mut ref_a = vec![0f32; 4];
    let mut ref_b = vec![0f32; 2];
    let g_a = Gemv {
        name: "q4k",
        dtype: DType::Q4_K,
        rows: &mats[3],
        row_bytes: 144,
        n_out: 4,
        x: &x,
    };
    let g_b = Gemv {
        name: "q8",
        dtype: DType::Q8_0,
        rows: &q8,
        row_bytes: 34,
        n_out: 2,
        x: &x,
    };
    backend.gemv(&g_a, &mut ref_a).unwrap();
    backend.gemv(&g_b, &mut ref_b).unwrap();

    let mut y_a = vec![0f32; 4];
    let mut y_b = vec![0f32; 2];
    {
        let mut jobs = vec![
            GemvJob::new(
                Gemv {
                    name: "q4k",
                    dtype: DType::Q4_K,
                    rows: &mats[3],
                    row_bytes: 144,
                    n_out: 4,
                    x: &x,
                },
                &mut y_a,
            ),
            GemvJob::new(
                Gemv {
                    name: "q8",
                    dtype: DType::Q8_0,
                    rows: &q8,
                    row_bytes: 34,
                    n_out: 2,
                    x: &x,
                },
                &mut y_b,
            ),
        ];
        backend.gemv_many(&mut jobs).unwrap();
    }
    assert_eq!(ref_a, y_a, "неоднородный пакет посчитан иначе");
    assert_eq!(ref_b, y_b, "неоднородный пакет посчитан иначе");
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        ab += *x as f64 * *y as f64;
        aa += *x as f64 * *x as f64;
        bb += *y as f64 * *y as f64;
    }
    if aa == 0.0 || bb == 0.0 {
        return 0.0;
    }
    (ab / (aa.sqrt() * bb.sqrt())) as f32
}

/// int8-путь (Q4_K × q8_1 через `dp4a`) обязан считать «те же» логиты, что и
/// float-путь: 8-битные активации дают ошибку порядка 1e-4…1e-2 относительно,
/// но направление вектора и порядок логитов обязаны совпасть — иначе это не
/// квантование, а сломанная раскладка.
///
/// Сверка идёт с CPU (независимый деквант) и с float-путём того же бэкенда:
/// первое ловит неверный `pack_q8_1`, второе — неверное чтение шкал в ядре.
///
/// Модель здесь одна — Q4_K: на синтетическом файле Q6_K логиты получаются
/// мелкие на фоне больших внутренних величин, и относительная ошибка на логитах
/// шумит сильнее самого допуска. Остальные форматы проверяются на уровне GEMV
/// (`hip_int8_matches_float_for_every_format`), где шум виден без этой подмены.
#[test]
fn hip_int8_kernel_is_within_quantization_noise() {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let path = synth_quantized("hip-int8-q4k", 12);
    let mut cpu = LlamaModel::load(&path).unwrap();

    let load = |int8: bool| -> LlamaModel {
        let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
        let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO")
            .unwrap()
            .with_gemv_int8(int8);
        LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap()
    };
    let mut fast = load(true);
    let mut exact = load(false);

    for prompt in [&[3u32, 17, 42][..], &[7, 2][..]] {
        let a = cpu.eval_tokens(prompt);
        let f = fast.eval_tokens(prompt);
        let e = exact.eval_tokens(prompt);
        // float-путь совпадает с CPU почти точно, int8 — в пределах шума
        assert!(max_rel_diff(&a, &e) < 1e-6, "float-путь сломался на {prompt:?}");
        let d = max_rel_diff(&a, &f);
        assert!(d < 3e-2, "int8 ушёл от CPU на {prompt:?}: {d:e}");
        let cos = cosine(&a, &f);
        assert!(cos > 0.999, "int8 поменял направление логитов: cos={cos}");
        // и top-1 тот же: именно это видно в тексте, а не в допусках
        let top = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };
        assert_eq!(top(&a), top(&f), "int8 сменил top-1 на {prompt:?}");
    }

    let line = fast.backend_stats().unwrap();
    assert!(line.contains("int8-ядро"), "int8-ядро не включилось: {line}");
    assert!(line.contains("пакетов"), "пакет для int8 не сработал: {line}");
    assert_eq!(fast.activation_format(), "q8_1");
    assert_eq!(exact.activation_format(), "f32");
}

/// int8-ядро обязано считать то же, что float-ядро, **для каждого формата**:
/// у Q4_K, Q5_K, Q6_K и IQ4_XS разные длины блоков, разные места шкал и разные
/// сдвиги у кодов, то есть одна раскладка ничего не говорит про остальные три.
///
/// Сравниваются два пути одного бэкенда (float и int8) на одной и той же
/// матрице: float-путь разбирает байты файла в лоб, int8 раскладывает их
/// четвёрками по лейнам. Расхождение здесь — это раскладка, а не квантование:
/// шум 8-битной активации на порядок меньше допуска.
#[test]
fn hip_int8_matches_float_for_every_format() {
    use fulcrum_gguf::DType;
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let (n_out, in_dim) = (48usize, 512usize);
    let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32 * 0.017).sin()) * 0.4).collect();

    for (dtype, name) in [
        (DType::Q4_K, "Q4_K"),
        (DType::Q5_K, "Q5_K"),
        (DType::Q6_K, "Q6_K"),
        (DType::IQ4_XS, "IQ4_XS"),
    ] {
        let rows = fulcrum_testkit::quant_bytes(dtype as u32, n_out, in_dim, 0x5EED);
        let row_bytes = rows.len() / n_out;
        let g = fulcrum_runtime::backend::Gemv {
            name: "i8.gemv",
            dtype,
            rows: &rows,
            row_bytes,
            n_out,
            x: &x,
        };
        let run = |int8: bool| -> Vec<f32> {
            let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
            let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO")
                .unwrap()
                .with_gemv_int8(int8)
                // на заглушке `dp4a` считается переносимым кодом и сходится на
                // всех четырёх форматах; на карте Q6_K/IQ4_XS пока выключены
                .with_gemv_int8_all_formats(int8);
            let mut y = vec![0f32; n_out];
            backend.gemv(&g, &mut y).unwrap();
            y
        };
        let fast = run(true);
        let exact = run(false);
        let d = max_rel_diff(&exact, &fast);
        assert!(d < 3e-2, "{name}: int8 ушёл от float на {d:e}");
        assert!(cosine(&exact, &fast) > 0.9999, "{name}: int8 сменил направление");
    }
}

/// Упаковка `x` в q8_1: шкала на каждые 32 значения, сумма — по настоящим `x`,
/// восстановление в пределах шага квантования. Ошибка здесь тихо ломает все
/// int8-GEMV сразу, а видно её только по качеству текста.
#[test]
fn pack_q8_1_keeps_scales_and_sums() {
    use fulcrum_runtime::hip::pack_q8_1;

    let n = 256;
    let x: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.05).sin() * ((i / 32) as f32 * 0.3 + 0.5))
        .collect();
    let p = pack_q8_1(&x);
    assert_eq!(p.len(), n + (n / 32) * 8, "раскладка [int8][d][s]");

    let q: Vec<i8> = p[..n].iter().map(|b| *b as i8).collect();
    let d: Vec<f32> = (0..n / 32)
        .map(|b| f32::from_le_bytes(p[n + b * 4..n + b * 4 + 4].try_into().unwrap()))
        .collect();
    let s: Vec<f32> = (0..n / 32)
        .map(|b| {
            let at = n + n / 32 * 4 + b * 4;
            f32::from_le_bytes(p[at..at + 4].try_into().unwrap())
        })
        .collect();

    for b in 0..n / 32 {
        let real: Vec<f32> = x[b * 32..(b + 1) * 32].to_vec();
        let mx = real.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((d[b] - mx / 127.0).abs() <= 1e-6 * mx.max(1.0), "шкала {b}");
        let sum: f32 = real.iter().sum();
        assert!((s[b] - sum).abs() <= 1e-5 * sum.abs().max(1.0), "сумма {b}");
        for (i, v) in real.iter().enumerate() {
            let back = q[b * 32 + i] as f32 * d[b];
            assert!((back - v).abs() <= d[b], "значение {}: {back} против {v}", b * 32 + i);
        }
    }
}

// --- rocBLAS: плотные f32 только ------------------------------------------

/// `y = W·x` для плотных f32-весов умеет не только наше ядро: это ровно
/// `sgemv`, и rocBLAS считает его лучше. Проверяем три вещи на заглушке:
/// числа совпадают с эталоном, в профиле видно, что GEMV ушёл в rocBLAS, и
/// квантованные веса туда **не** попадают (у rocBLAS нет построчных шкал).
#[test]
fn hip_dense_f32_gemv_goes_through_rocblas() {
    let (Some(hip_lib), Some(rb_lib)) = (
        fulcrum_testkit::build_hip_stub(),
        fulcrum_testkit::build_rocblas_stub(),
    ) else {
        eprintln!("пропуск: нет gcc — заглушки не собрать");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(hip_lib.to_str().unwrap()).expect("заглушка HIP");
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO")
        .expect("модуль+ядро")
        .with_rocblas_lib(rb_lib.to_str().unwrap());
    assert!(backend.describe().contains("rocBLAS"), "{}", backend.describe());

    let (n_out, n_in) = (8usize, 64usize);
    let mut rows: Vec<u8> = Vec::new();
    for r in 0..n_out {
        for i in 0..n_in {
            let v = (((r * n_in + i) as f32) * 0.017).sin();
            rows.extend_from_slice(&v.to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..n_in).map(|i| ((i as f32 + 1.0) * 0.31).cos()).collect();
    let g = Gemv {
        name: "плотные f32",
        dtype: DType::F32,
        rows: &rows,
        row_bytes: n_in * 4,
        n_out,
        x: &x,
    };

    let mut got = vec![0f32; n_out];
    backend.gemv(&g, &mut got).unwrap();
    let mut want = vec![0f32; n_out];
    RefBackend.gemv(&g, &mut want).unwrap();
    let diff = max_rel_diff(&want, &got);
    assert!(diff < 1e-6, "rocBLAS и эталон разошлись: {diff:e}");

    let line = backend.stats_line().unwrap();
    assert!(line.contains("rocBLAS 1 GEMV"), "rocBLAS не участвовал: {line}");

    // квантованный GEMV — мимо rocBLAS: он не умеет блочные шкалы
    let vals: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin() * 9.0).collect();
    let q4 = q4_k_row(&vals);
    let xq: Vec<f32> = (0..256).map(|i| ((i as f32 + 2.0) * 0.07).cos()).collect();
    let gq = Gemv {
        name: "q4k",
        dtype: DType::Q4_K,
        rows: &q4,
        row_bytes: 144,
        n_out: 1,
        x: &xq,
    };
    let mut yq = vec![0f32; 1];
    backend.gemv(&gq, &mut yq).unwrap();
    let line = backend.stats_line().unwrap();
    assert!(
        line.contains("rocBLAS 1 GEMV"),
        "квантованный GEMV ушёл в rocBLAS, а не должен: {line}"
    );
}

/// Без библиотеки rocBLAS плотный путь работает как раньше и молчит про неё:
/// отсутствие необязательного ускорителя не должно менять числа или падать.
#[test]
fn hip_dense_f32_without_rocblas_uses_our_kernel() {
    let Some(hip_lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(hip_lib.to_str().unwrap()).expect("заглушка HIP");
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();

    let (n_out, n_in) = (4usize, 32usize);
    let mut rows: Vec<u8> = Vec::new();
    for r in 0..n_out {
        for i in 0..n_in {
            rows.extend_from_slice(&((((r * n_in + i) as f32) * 0.05).sin()).to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..n_in).map(|i| ((i as f32 + 0.5) * 0.21).sin()).collect();
    let g = Gemv { name: "f32", dtype: DType::F32, rows: &rows, row_bytes: n_in * 4, n_out, x: &x };
    let mut got = vec![0f32; n_out];
    backend.gemv(&g, &mut got).unwrap();
    let mut want = vec![0f32; n_out];
    RefBackend.gemv(&g, &mut want).unwrap();
    assert!(max_rel_diff(&want, &got) < 1e-6);
    assert!(!backend.stats_line().unwrap().contains("rocBLAS"));
}

/// Квантованная модель: rocBLAS загружен, но звать его не с чем. Профиль
/// говорит это прямо — иначе выглядит, будто библиотеку положили рядом зря.
#[test]
fn quantized_model_reports_rocblas_has_nothing_to_do() {
    let (Some(hip_lib), Some(rb_lib)) = (
        fulcrum_testkit::build_hip_stub(),
        fulcrum_testkit::build_rocblas_stub(),
    ) else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let hip = fulcrum_hip::Hip::load_lib(hip_lib.to_str().unwrap()).expect("заглушка HIP");
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO")
        .unwrap()
        .with_rocblas_lib(rb_lib.to_str().unwrap());

    let vals: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.19).sin() * 7.0).collect();
    let q4 = q4_k_row(&vals);
    let x: Vec<f32> = (0..256).map(|i| ((i as f32 + 1.0) * 0.05).cos()).collect();
    let g = Gemv { name: "q4k", dtype: DType::Q4_K, rows: &q4, row_bytes: 144, n_out: 1, x: &x };
    let mut y = vec![0f32; 1];
    backend.gemv(&g, &mut y).unwrap();

    let line = backend.stats_line().unwrap();
    assert!(
        line.contains("rocBLAS загружен, но GEMV через него 0"),
        "профиль молчит про неиспользованный rocBLAS: {line}"
    );
}

/// Векторное ядро (`dot_row`) против независимого эталона: строки пишут те же
/// упаковщики, что в ggml-тестах, а сумма считается в f64 по `dequant`-значениям.
/// Так ловится не «вектор согласился со скаляром», а ошибка чтения раскладки.
#[test]
fn simd_dot_matches_independent_f64_reference() {
    let vals: Vec<f32> = (0..256)
        .map(|i| (((i as f32) * 0.37).sin().abs() * 20.0).round())
        .collect();
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.031).cos()).collect();
    let cases = [
        (DType::Q4_K, q4_k_row(&vals)),
        (DType::Q5_K, q5_k_row(&vals)),
        (DType::Q6_K, q6_k_row(&vals)),
        (DType::Q8_0, q8_0_row(&vals)),
    ];
    for (dtype, row) in cases {
        let mut deq = vec![0f32; 256];
        fulcrum_kernels::quant::dequant_row_by_id(dtype as u32, &row, &mut deq).unwrap();
        let want: f64 = deq.iter().zip(&x).map(|(w, xi)| *w as f64 * *xi as f64).sum();
        let got = fulcrum_kernels::simd::dot_row(dtype, &row, &x).unwrap();
        let diff = (got as f64 - want).abs() / want.abs().max(1e-9);
        assert!(diff < 1e-5, "{dtype:?}: {got} против {want} (отн. {diff})");
    }
}

/// Пакет GEMV на CPU делит **задания** между потоками пула, а не сумму внутри
/// строки. Числа обязаны совпасть с поштучным запуском бит-в-бит.
#[test]
fn cpu_gemv_many_matches_one_by_one_bitwise() {
    use fulcrum_runtime::backend::GemvJob;

    let in_dim = 256usize;
    let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32 + 1.0) * 0.19).sin()).collect();
    let mats: Vec<Vec<u8>> = (0..12usize)
        .map(|m| {
            let mut buf = Vec::new();
            for r in 0..1 + m % 5 {
                let vals: Vec<f32> = (0..in_dim)
                    .map(|i| (((i + r * 7 + m * 3) as f32) * 0.23).sin().abs() * 15.0)
                    .collect();
                buf.extend_from_slice(&q4_k_row(&vals));
            }
            buf
        })
        .collect();
    let heights: Vec<usize> = (0..mats.len()).map(|m| 1 + m % 5).collect();

    let single = CpuBackend::with_threads(1);
    let mut one: Vec<Vec<f32>> = heights.iter().map(|&n| vec![0f32; n]).collect();
    for (i, y) in one.iter_mut().enumerate() {
        let g = Gemv {
            name: "w",
            dtype: DType::Q4_K,
            rows: &mats[i],
            row_bytes: 144,
            n_out: heights[i],
            x: &x,
        };
        single.gemv(&g, y).unwrap();
    }

    let mut batched: Vec<Vec<f32>> = heights.iter().map(|&n| vec![0f32; n]).collect();
    {
        let mut jobs: Vec<GemvJob<'_>> = batched
            .iter_mut()
            .enumerate()
            .map(|(i, y)| {
                GemvJob::new(
                    Gemv {
                        name: "w",
                        dtype: DType::Q4_K,
                        rows: &mats[i],
                        row_bytes: 144,
                        n_out: heights[i],
                        x: &x,
                    },
                    y,
                )
            })
            .collect();
        CpuBackend::with_threads(8).gemv_many(&mut jobs).unwrap();
    }
    assert_eq!(one, batched, "пакет на пуле разошёлся с поштучным запуском");
}
