//! Приёмка E4 на **настоящей** карте. По умолчанию не запускается: в CI нет
//! GPU, а тесты, которые «просто пропускаются», приучили бы не смотреть на них.
//!
//! Быстрый прогон всего чек-листа — `scripts/gpu-acceptance.sh`. Вручную:
//!
//! ```bash
//! ./scripts/build-hip.sh                       # → target/hip/gemv_f32.hsaco
//! FULCRUM_REQUIRE_GPU=1 \
//! FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so \
//! FULCRUM_HSACO=target/hip/gemv_f32.hsaco \
//!   cargo test -p fulcrum-runtime --test gpu_hardware -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! С `FULCRUM_REQUIRE_GPU=1` отсутствие карты — **падение**, а не пропуск:
//! на машине с GPU «нечего проверять» не бывает.

use fulcrum_gguf::DType;
use fulcrum_runtime::backend::{Backend, CpuBackend, Gemv};
use fulcrum_runtime::hip::HipBackend;
use fulcrum_runtime::llama::LlamaModel;
use fulcrum_testkit::Synth;

fn require_gpu() -> bool {
    std::env::var("FULCRUM_REQUIRE_GPU").is_ok_and(|v| v != "0" && !v.is_empty())
}

/// Открыть настоящий HIP или объяснить, почему тест пропущен.
fn hardware() -> Option<HipBackend> {
    let hsaco = std::env::var("FULCRUM_HSACO").ok().filter(|s| !s.is_empty());
    let opened = match hsaco {
        Some(path) => std::fs::read(&path)
            .map_err(|e| format!("{path}: {e}"))
            .and_then(|bytes| HipBackend::open(&bytes)),
        None => Err("не задан FULCRUM_HSACO — соберите ядра ./scripts/build-hip.sh".to_string()),
    };
    match opened {
        Ok(b) => {
            eprintln!("GPU: {}", b.describe());
            Some(b)
        }
        Err(e) => {
            assert!(
                !require_gpu(),
                "FULCRUM_REQUIRE_GPU=1, но GPU не открылся: {e}"
            );
            eprintln!("пропуск (нужна карта + ROCm): {e}");
            None
        }
    }
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
#[ignore = "нужна настоящая карта: scripts/gpu-acceptance.sh"]
fn hardware_is_visible_with_sane_numbers() {
    let Some(b) = hardware() else { return };
    let d = b.device();
    eprintln!(
        "{}: {} CU, warp {}, {} МГц, VRAM {:.1} ГиБ, ~{:.1} Тфлоп/с FP32",
        d.name,
        d.multiprocessors,
        d.warp_size,
        d.clock_khz / 1000,
        d.vram_total as f64 / (1u64 << 30) as f64,
        d.fp32_gflops() / 1000.0
    );
    assert!(!d.name.is_empty(), "пустое имя устройства");
    assert!(d.multiprocessors > 0, "нет вычислительных блоков");
    assert!(d.vram_total > 1 << 30, "VRAM меньше 1 ГиБ: {}", d.vram_total);
    assert!(d.warp_size == 32 || d.warp_size == 64, "странный warp {}", d.warp_size);
    assert!(b.vram_budget() > 0);
}

#[test]
#[ignore = "нужна настоящая карта: scripts/gpu-acceptance.sh"]
fn hardware_matches_cpu_on_f32_model() {
    let Some(backend) = hardware() else { return };
    let path = Synth::tiny().gguf().write("hw-f32");
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut gpu = LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap();
    assert_eq!(gpu.backend_name(), "hip");

    for prompt in [&[3u32, 17, 42][..], &[1, 1, 1][..]] {
        let a = cpu.eval_tokens(prompt);
        let b = gpu.eval_tokens(prompt);
        let diff = max_rel_diff(&a, &b);
        eprintln!("F32 {prompt:?}: расхождение {diff:e}");
        assert!(diff < 1e-5, "F32: HIP и CPU разошлись на {diff:e}");
        let top = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };
        assert_eq!(top(&a), top(&b), "разный top-1 на {prompt:?}");
    }
    assert!(gpu.vram_used() > 0, "веса не осели в VRAM");
}

#[test]
#[ignore = "нужна настоящая карта: scripts/gpu-acceptance.sh"]
fn hardware_matches_cpu_on_q4k_model() {
    let Some(backend) = hardware() else { return };
    let spec = Synth {
        d_model: 256,
        n_layers: 1,
        n_heads: 4,
        n_kv: 2,
        d_ff: 256,
        n_vocab: 64,
        ctx: 64,
    };
    let path = spec.gguf_q4k().write("hw-q4k");
    let mut cpu = LlamaModel::load(&path).unwrap();
    let mut gpu = LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap();

    let a = cpu.eval_tokens(&[3, 17, 42]);
    let b = gpu.eval_tokens(&[3, 17, 42]);
    let diff = max_rel_diff(&a, &b);
    eprintln!("Q4_K: расхождение {diff:e}, в VRAM {} МиБ", gpu.vram_used() / (1 << 20));
    assert!(diff < 1e-5, "Q4_K: HIP и CPU разошлись на {diff:e}");
    // повторный проход не должен ни менять числа, ни растить кэш
    let used = gpu.vram_used();
    let b2 = gpu.eval_tokens(&[3, 17, 42]);
    assert_eq!(gpu.vram_used(), used, "кэш растёт на повторном проходе");
    assert_eq!(b, b2, "недетерминизм между проходами");
}

#[test]
#[ignore = "нужна настоящая карта: scripts/gpu-acceptance.sh"]
fn hardware_gemv_is_not_slower_than_cpu_by_much() {
    let Some(backend) = hardware() else { return };
    let size = 1024usize;
    let n = size * size;
    let mut s: u64 = 12345;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / 8_388_608.0) - 0.5
    };
    let w: Vec<f32> = (0..n).map(|_| next()).collect();
    let x: Vec<f32> = (0..size).map(|_| next()).collect();
    let mut w_bytes = Vec::with_capacity(n * 4);
    for v in &w {
        w_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let g = Gemv {
        name: "hw.gemv",
        dtype: DType::F32,
        rows: &w_bytes,
        row_bytes: size * 4,
        n_out: size,
        x: &x,
    };

    let gflops = |b: &dyn Backend| -> f64 {
        let mut y = vec![0f32; size];
        b.gemv(&g, &mut y).expect("gemv"); // прогрев: веса в VRAM
        let iters = 20;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            b.gemv(&g, &mut y).expect("gemv");
        }
        let secs = t0.elapsed().as_secs_f64();
        assert!(y.iter().all(|v| v.is_finite()), "в y не числа");
        2.0 * (size as f64).powi(2) * iters as f64 / secs / 1e9
    };

    let cpu = CpuBackend::default();
    let cpu_g = gflops(&cpu);
    let gpu_g = gflops(&backend);
    eprintln!("gemv {size}×{size}: CPU {cpu_g:.1} Гфлоп/с, GPU {gpu_g:.1} Гфлоп/с");
    // Порог намеренно мягкий: скалярное ядро E4-а не обязано обгонять CPU,
    // но в разы медленнее быть не должно — иначе проводка/e2e сломаны.
    assert!(
        gpu_g > cpu_g * 0.25,
        "GPU ({gpu_g:.1} Гфлоп/с) в разы медленнее CPU ({cpu_g:.1} Гфлоп/с)"
    );
}

#[test]
#[ignore = "нужна настоящая карта: scripts/gpu-acceptance.sh"]
fn hardware_does_not_leak_vram_across_tokens() {
    let Some(backend) = hardware() else { return };
    let path = Synth::tiny().gguf().write("hw-leak");
    let mut gpu = LlamaModel::load_with_backend(&path, Box::new(backend)).unwrap();

    // первый проход заполняет кэш весов
    let base = {
        gpu.eval_tokens(&[1, 2, 3]);
        gpu.vram_used()
    };
    for i in 0..20 {
        gpu.eval_tokens(&[1, 2, 3, 4, 5 + i]);
        assert_eq!(gpu.vram_used(), base, "VRAM выросла на итерации {i}");
    }
    eprintln!("VRAM стабильна: {} МиБ", base / (1 << 20));
}
