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
