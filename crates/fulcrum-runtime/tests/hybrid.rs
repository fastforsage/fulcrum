//! Тесты гибридного графа `qwen35moe` на синтетической модели.
//!
//! Настоящий файл — 22 ГБ, в тестах его нет. Поэтому собираем модель той же
//! **раскладки**, но крошечную: 4 блока ствола + 1 MTP, d=8, головы 2×4,
//! линейное внимание с 1 головой k и 2 головами v, 2 эксперта top-1.
//!
//! Проверяем то, что можно проверить без эталонных логитов: граф собирается,
//! считает конечные числа, детерминирован, состояние линейных слоёв растёт от
//! токена к токену, MTP-голова выдаёт логиты по словарю, а маршрутизатор
//! выбирает того эксперта, чей строке мы дали больший вес.

use fulcrum_runtime::backend::CpuBackend;
use fulcrum_runtime::hip::HipBackend;
use fulcrum_runtime::hybrid::HybridModel;
use fulcrum_testkit::{GgufBuilder, MetaVal};

const D: usize = 8;
const N_LAYERS: usize = 4;
const N_MTB: usize = 1;
const N_HEADS: usize = 2;
const HEAD: usize = 4;
const N_KV: usize = 1;
const N_EXPERT: usize = 2;
const D_FF_EXP: usize = 4;
const D_FF_SHEXP: usize = 4;
const VOCAB: usize = 16;
const D_CONV: usize = 2;
const N_K: usize = 1;
const N_V: usize = 2;
const INNER: usize = 8;
const HEAD_K: usize = 4;

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

/// Детерминированные «веса»: не нули (иначе тест проходит на всём подряд) и не
/// случайные (иначе падение не воспроизвести).
fn pat(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as f32 + 1.0) * (seed + 1.0) * 0.37).sin();
            (x * 0.5).clamp(-0.9, 0.9)
        })
        .collect()
}

fn build(tag: &str) -> std::path::PathBuf {
    build_with(tag, true)
}

/// `with_vocab_meta = false` — файл без `<arch>.vocab_size` (так у APEX/MTP-квантов).
fn build_with(tag: &str, with_vocab_meta: bool) -> std::path::PathBuf {
    let d = D as u64;
    let q_dim = (N_HEADS * HEAD) as u64;
    let kv_dim = (N_KV * HEAD) as u64;
    let conv_dim = (2 * N_K * HEAD_K + N_V * (INNER / N_V)) as u64;

    let mut b = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("qwen35moe".into()))
        .meta("qwen35moe.block_count", MetaVal::U32((N_LAYERS + N_MTB) as u32))
        .meta("qwen35moe.nextn_predict_layers", MetaVal::U32(N_MTB as u32))
        .meta("qwen35moe.embedding_length", MetaVal::U32(d as u32))
        .meta("qwen35moe.attention.head_count", MetaVal::U32(N_HEADS as u32))
        .meta("qwen35moe.attention.head_count_kv", MetaVal::U32(N_KV as u32))
        .meta("qwen35moe.attention.key_length", MetaVal::U32(HEAD as u32))
        .meta("qwen35moe.rope.dimension_count", MetaVal::U32(HEAD as u32))
        .meta("qwen35moe.context_length", MetaVal::U32(64))
        .meta("qwen35moe.attention.layer_norm_rms_epsilon", MetaVal::F32(1e-5))
        .meta("qwen35moe.expert_count", MetaVal::U32(N_EXPERT as u32))
        .meta("qwen35moe.expert_used_count", MetaVal::U32(1))
        .meta("qwen35moe.expert_feed_forward_length", MetaVal::U32(D_FF_EXP as u32))
        .meta(
            "qwen35moe.expert_shared_feed_forward_length",
            MetaVal::U32(D_FF_SHEXP as u32),
        )
        .meta("qwen35moe.full_attention_interval", MetaVal::U32(2))
        .meta("qwen35moe.ssm.conv_kernel", MetaVal::U32(D_CONV as u32))
        .meta("qwen35moe.ssm.group_count", MetaVal::U32(N_K as u32))
        .meta("qwen35moe.ssm.time_step_rank", MetaVal::U32(N_V as u32))
        .meta("qwen35moe.ssm.state_size", MetaVal::U32(HEAD_K as u32))
        .meta("qwen35moe.ssm.inner_size", MetaVal::U32(INNER as u32));

    if with_vocab_meta {
        b = b.meta("qwen35moe.vocab_size", MetaVal::U32(VOCAB as u32));
    }
    b = b
        .tensor_f32("token_embd.weight", &[d, VOCAB as u64], &pat(D * VOCAB, 0.1))
        .tensor_f32("output_norm.weight", &[d], &ones(D))
        .tensor_f32("output.weight", &[d, VOCAB as u64], &pat(D * VOCAB, 0.2));

    for il in 0..(N_LAYERS + N_MTB) {
        let p = |n: &str| format!("blk.{il}.{n}");
        let linear = il < N_LAYERS && (il + 1) % 2 != 0;

        b = b
            .tensor_f32(&p("attn_norm.weight"), &[d], &ones(D))
            .tensor_f32(&p("post_attention_norm.weight"), &[d], &ones(D))
            // маршрутизатор: у эксперта 1 строка жирнее — его и должен выбрать top-1
            .tensor_f32(
                &p("ffn_gate_inp.weight"),
                &[d, N_EXPERT as u64],
                &{
                    // строки матрицы идут экспертами: [эксперт][d], поэтому
                    // «жирная» строка второго эксперта — это v[D..2*D]
                    let mut v = vec![0.1f32; D * N_EXPERT];
                    for i in 0..D {
                        v[D + i] = 1.0;
                    }
                    v
                },
            )
            .tensor_f32(
                &p("ffn_gate_exps.weight"),
                &[d, D_FF_EXP as u64, N_EXPERT as u64],
                &pat(D * D_FF_EXP * N_EXPERT, il as f32 + 0.3),
            )
            .tensor_f32(
                &p("ffn_up_exps.weight"),
                &[d, D_FF_EXP as u64, N_EXPERT as u64],
                &pat(D * D_FF_EXP * N_EXPERT, il as f32 + 0.4),
            )
            .tensor_f32(
                &p("ffn_down_exps.weight"),
                &[D_FF_EXP as u64, d, N_EXPERT as u64],
                &pat(D * D_FF_EXP * N_EXPERT, il as f32 + 0.5),
            )
            .tensor_f32(&p("ffn_gate_inp_shexp.weight"), &[d], &pat(D, il as f32 + 0.6))
            .tensor_f32(
                &p("ffn_gate_shexp.weight"),
                &[d, D_FF_SHEXP as u64],
                &pat(D * D_FF_SHEXP, il as f32 + 0.7),
            )
            .tensor_f32(
                &p("ffn_up_shexp.weight"),
                &[d, D_FF_SHEXP as u64],
                &pat(D * D_FF_SHEXP, il as f32 + 0.8),
            )
            .tensor_f32(
                &p("ffn_down_shexp.weight"),
                &[D_FF_SHEXP as u64, d],
                &pat(D * D_FF_SHEXP, il as f32 + 0.9),
            );

        if linear {
            b = b
                .tensor_f32(&p("attn_qkv.weight"), &[d, conv_dim], &pat(D * conv_dim as usize, il as f32 + 1.1))
                .tensor_f32(
                    &p("attn_gate.weight"),
                    &[d, (N_V * (INNER / N_V)) as u64],
                    &pat(D * INNER, il as f32 + 1.2),
                )
                .tensor_f32(&p("ssm_beta.weight"), &[d, N_V as u64], &pat(D * N_V, il as f32 + 1.3))
                .tensor_f32(&p("ssm_alpha.weight"), &[d, N_V as u64], &pat(D * N_V, il as f32 + 1.4))
                .tensor_f32(
                    &p("ssm_conv1d.weight"),
                    &[D_CONV as u64, conv_dim],
                    &pat(D_CONV * conv_dim as usize, il as f32 + 1.5),
                )
                .tensor_f32(&p("ssm_dt.bias"), &[N_V as u64], &vec![0.5; N_V])
                .tensor_f32(&p("ssm_a.weight"), &[N_V as u64], &vec![-1.0; N_V])
                .tensor_f32(
                    &p("ssm_norm.weight"),
                    &[(INNER / N_V) as u64],
                    &ones(INNER / N_V),
                )
                .tensor_f32(
                    &p("ssm_out.weight"),
                    &[INNER as u64, d],
                    &pat(D * INNER, il as f32 + 1.6),
                );
        } else {
            b = b
                .tensor_f32(
                    &p("attn_q.weight"),
                    &[d, q_dim * 2],
                    &pat(D * q_dim as usize * 2, il as f32 + 2.1),
                )
                .tensor_f32(&p("attn_k.weight"), &[d, kv_dim], &pat(D * kv_dim as usize, il as f32 + 2.2))
                .tensor_f32(&p("attn_v.weight"), &[d, kv_dim], &pat(D * kv_dim as usize, il as f32 + 2.3))
                .tensor_f32(
                    &p("attn_output.weight"),
                    &[q_dim, d],
                    &pat(D * q_dim as usize, il as f32 + 2.4),
                )
                .tensor_f32(&p("attn_q_norm.weight"), &[HEAD as u64], &ones(HEAD))
                .tensor_f32(&p("attn_k_norm.weight"), &[HEAD as u64], &ones(HEAD));
        }

        // «веса» MTP-головы
        if il == N_LAYERS {
            b = b
                .tensor_f32(
                    &p("nextn.eh_proj.weight"),
                    &[(2 * D) as u64, d],
                    &pat(D * 2 * D, 3.1),
                )
                .tensor_f32(&p("nextn.enorm.weight"), &[d], &ones(D))
                .tensor_f32(&p("nextn.hnorm.weight"), &[d], &ones(D))
                .tensor_f32(&p("nextn.shared_head_norm.weight"), &[d], &ones(D));
        }
    }

    let path = b.write(tag);
    path
}

fn load(tag: &str) -> HybridModel {
    let path = build(tag);
    HybridModel::load(&path, Box::new(CpuBackend::default()))
        .expect("гибрид должен загрузиться")
}

#[test]
fn hybrid_model_loads_and_splits_layers() {
    let m = load("hybrid-load");
    assert_eq!(m.cfg.n_layers, N_LAYERS);
    assert_eq!(m.cfg.n_mtp, N_MTB);
    // при интервале 2: слои 0 и 2 линейные, 1 и 3 полные
    assert_eq!(m.n_linear_layers(), 2);
    assert!(m.has_mtp(), "MTP-блок должен подхватиться из blk.4");
}

#[test]
fn forward_is_finite_and_deterministic() {
    let mut m = load("hybrid-fwd");
    let a = m.forward(3, 0);
    assert_eq!(a.len(), VOCAB);
    assert!(a.iter().all(|v| v.is_finite()), "логиты: {a:?}");

    m.reset();
    let b = m.forward(3, 0);
    assert_eq!(a, b, "один и тот же токен — те же логиты");

    // разные токены не должны давать одинаковый ответ (иначе граф «не видит» вход)
    m.reset();
    let c = m.forward(5, 0);
    assert_ne!(a, c);
}

#[test]
fn sequence_advances_linear_state() {
    let mut m = load("hybrid-seq");
    // состояние линейных слоёв начинается с нуля и меняется после токена
    let before: Vec<f32> = m
        .state
        .delta
        .iter()
        .map(|s| s.s.iter().map(|v| v.abs()).sum::<f32>())
        .collect();
    assert!(before.iter().all(|v| *v == 0.0), "старт: пустое состояние");

    for (pos, tok) in [1u32, 4, 7, 2, 9].iter().enumerate() {
        let _ = m.forward(*tok, pos);
    }
    let after: Vec<f32> = m
        .state
        .delta
        .iter()
        .map(|s| s.s.iter().map(|v| v.abs()).sum::<f32>())
        .collect();
    assert!(
        after.iter().all(|v| *v > 0.0),
        "после пяти токенов состояние не может остаться нулевым: {after:?}"
    );
    assert!(after.iter().all(|v| v.is_finite()));
}

#[test]
fn router_picks_the_expert_with_the_heavier_row() {
    let m = load("hybrid-route");
    // слой 0 линейный, но маршрутизатор там такой же
    let h = vec![1.0f32; D];
    let (idx, w) = m.route(0, &h).expect("слой 0 с экспертами");
    assert_eq!(idx, vec![1], "вторая строка гейта жирнее — она и должна выиграть");
    // веса — это softmax по всем экспертам, а не «1.0 победителю»: второй
    // эксперт с более слабой строкой всё равно получает небольшую долю
    assert!(w[0] > 0.99, "доля выбранного эксперта должна быть почти 1, а тут {}", w[0]);
}

#[test]
fn mtp_head_produces_logits_over_vocab() {
    let mut m = load("hybrid-mtp");
    let (_logits, hidden) = m.forward_with_hidden(3, 0);
    assert_eq!(hidden.len(), D);
    // MTP-слот KV: MTP-блок пишет в последний слот, поэтому позиция 1
    let v = m.mtp_logits(&hidden, 4, 1).expect("MTP должен посчитать логиты");
    assert_eq!(v.len(), VOCAB);
    assert!(v.iter().all(|x| x.is_finite()), "логиты MTP: {v:?}");
}

#[test]
fn context_longer_than_one_token_is_fine() {
    let mut m = load("hybrid-ctx");
    for pos in 0..8 {
        let last = m.forward((pos as u32) % VOCAB as u32, pos);
        assert!(last.iter().all(|v| v.is_finite()), "позиция {pos}: {last:?}");
    }
    assert_eq!(m.state.pos, 8);
}

/// Аудит файла должен узнавать гибрид: «граф поддержан» с раскладкой слоёв.
/// Это тот же путь, которым `fulcrum inspect /models` отвечает на вопрос
/// «поедет ли эта модель».
#[test]
fn check_layout_recognises_the_hybrid_graph() {
    use fulcrum_runtime::llama::{check_layout, LayoutReport};
    let path = build("hybrid-check");
    let g = fulcrum_gguf::GgufFile::open(&path).expect("шапка");
    let rep: LayoutReport = check_layout(&g);
    assert!(rep.verdict.loads(), "вердикт: {:?}", rep.verdict.reason());
    let note = rep.verdict.reason().unwrap_or("");
    assert!(note.contains("гибрид"), "{note}");
    assert!(note.contains("2 линейных") && note.contains("2 полных"), "{note}");
    assert!(note.contains("1 MTP"), "{note}");
    assert!(rep.missing.is_empty(), "лишние жалобы: {:?}", rep.missing);
}

/// Два шлюза, через которые `fulcrum generate` проходит до первого токена:
/// контракт файла и выбор графа по шапке. Раньше CLI грузил `LlamaModel`
/// напрямую и на гибридном файле падал «нужен другой граф», хотя граф есть.
#[test]
fn contract_and_any_model_accept_the_hybrid_file() {
    let path = build("hybrid-cli-gates");

    let c = fulcrum_runtime::contract::of_path(&path).expect("контракт читается");
    // В синтетическом файле нет словаря — это его собственная нехватка. А вот
    // претензий к тензорам быть не должно: список плотной раскладки к гибриду
    // неприменим (там `attn_qkv`/`ssm_*`, а MTP-блок в хвосте).
    let lines = c.log_lines().join("\n");
    assert!(
        !lines.contains("нет тензора"),
        "гибрид не должен проверяться плотным списком тензоров:\n{lines}"
    );
    assert!(lines.contains("tokenizer.ggml.tokens"), "{lines}");

    let m = fulcrum_runtime::model::AnyModel::open(&path, Box::new(CpuBackend::default()))
        .expect("AnyModel должен выбрать гибридный граф");
    assert_eq!(m.kind(), "qwen3.5-гибрид");
    assert!(m.has_mtp(), "MTP-блок в файле есть");
    // в основном проходе только ствол: MTP-блок в хвосте файла считается
    // отдельно и в `block_count` входит
    assert_eq!(m.n_layers(), N_LAYERS);
    assert_eq!(m.vocab(), VOCAB);
    assert_eq!(m.heads().1, N_KV, "kv-головы для KV-кэша");
}

/// Внимание на карте: KV-кэш в VRAM, одна строка за токен, softmax в ядре.
///
/// Проверяется главное: числа те же, что у хостового цикла (разница — только
/// порядок суммирования и онлайн-softmax), хост-копия KV при этом не нужна, а
/// без ядра `attn_decode` модель честно остаётся на хосте.
#[test]
fn gpu_attention_matches_host_math() {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let path = build("hybrid-gpu-attn");

    let mut cpu = HybridModel::load(&path, Box::new(CpuBackend::default())).unwrap();
    assert!(!cpu.gpu_attn, "CPU-бэкенд не может считать внимание на карте");
    assert!(!cpu.state.k.is_empty(), "на хосте KV-кэш должен быть");

    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();
    let mut gpu = HybridModel::load(&path, Box::new(backend)).unwrap();
    assert!(gpu.gpu_attn, "ядро есть — внимание должно уйти на карту");
    assert!(
        gpu.state.k.is_empty() && gpu.state.v.is_empty(),
        "при KV в VRAM держать копию на хосте незачем"
    );

    // последовательность длиннее одного токена: у полного внимания ctx > 1
    let mut worst = 0f32;
    for (pos, tok) in [3u32, 5, 2, 7, 1, 4].iter().enumerate() {
        let a = cpu.forward(*tok, pos);
        let b = gpu.forward(*tok, pos);
        assert!(b.iter().all(|v| v.is_finite()), "логиты с карты: {b:?}");
        for (x, y) in a.iter().zip(b.iter()) {
            worst = worst.max((x - y).abs() / x.abs().max(1.0));
        }
    }
    assert!(
        worst < 1e-4,
        "внимание на карте разошлось с хостовым циклом: {worst:e}"
    );

    // профиль говорит правду: вызовы внимания на карте посчитаны
    let line = gpu.backend_stats().unwrap_or_default();
    assert!(
        line.contains("внимание на карте"),
        "в профиле нет внимания на карте: {line}"
    );
}

/// `mlock` на гибриде: раньше он честно отказывался («своя раскладка»), и
/// 23-гигабайтная модель читала вытесненных экспертов с диска. Теперь диапазоны
/// матриц экспертов известны, а отчёт говорит правду о том, что удалось.
#[test]
fn hybrid_can_lock_expert_ranges() {
    let m = load("hybrid-mlock");
    let ranges = m.expert_ranges();
    assert_eq!(
        ranges.len(),
        (N_LAYERS + N_MTB) * 3,
        "gate/up/down каждого MoE-слоя, включая MTP"
    );
    assert!(
        ranges.iter().all(|(off, len)| *len > 0 && *off < 1 << 20),
        "диапазоны должны быть внутри файла: {ranges:?}"
    );

    let rep = m.lock_experts();
    // лимит RLIMIT_MEMLOCK в песочнице может быть нулевым — это не провал теста.
    // `requested` считается по страницам, поэтому он не меньше суммы длин.
    let sum: u64 = ranges.iter().map(|(_, l)| *l as u64).sum();
    assert!(rep.requested >= sum, "{} < {sum}", rep.requested);
    assert!(rep.requested > 0);
    assert!(
        rep.locked <= rep.requested,
        "зафиксировать больше, чем просили, нельзя"
    );
    let text = rep.describe();
    assert!(text.contains("mlock"), "{text}");
}

/// В APEX/MTP-квантах в файле нет `<arch>.vocab_size`, и словарь получался
/// нулевым: логиты обрезались до одного, сэмплер всегда отдавал токен 0, а
/// `decode` печатал пустоту. Размер словаря берём из выходной матрицы.
#[test]
fn vocab_falls_back_to_output_matrix() {
    let path = build_with("hybrid-no-vocab-meta", false);
    let m = HybridModel::load(&path, Box::new(CpuBackend::default())).unwrap();
    assert_eq!(m.vocab(), VOCAB, "словарь — число строк output.weight");
    let mut m = m;
    assert_eq!(m.forward(3, 0).len(), VOCAB, "логиты не должны обрезаться");
}

/// `--ctx` меньше, чем `context_length` в файле: KV под 128K в VRAM не влезает,
/// а под 4K — влезает. Раньше решение принималось один раз на загрузке, и после
/// первой неудачи внимание навсегда оставалось на хосте.
#[test]
fn set_ctx_reconsiders_gpu_attention() {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let path = build("hybrid-set-ctx");
    let hip = fulcrum_hip::Hip::load_lib(lib.to_str().unwrap()).unwrap();
    let backend = HipBackend::open_with_hip(hip, b"FULCRUM-STUB-HSACO").unwrap();
    let mut m = HybridModel::load(&path, Box::new(backend)).unwrap();

    // до смены контекста — как решилось на загрузке (в тестовом файле ctx=64)
    let before = m.gpu_attn;
    m.set_ctx(16);
    assert!(m.gpu_attn, "под маленький ctx KV обязан влезть в VRAM");
    assert!(m.state.k.is_empty(), "хост-копия не нужна, когда KV в VRAM");
    let _ = before;

    // и обратно можно вернуться, когда контекст перестаёт помещаться
    let was = m.cfg.ctx;
    m.set_ctx(was.max(64));
    assert!(m.gpu_attn, "64 позиции по-прежнему влезают");
}
