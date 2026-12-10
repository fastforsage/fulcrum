//! Юнит-тесты прямого прохода (`llama.rs`) на синтетической модели.
//!
//! Модель маленькая и полностью детерминированная: 2 слоя, d=32, 4 головы
//! (GQA 2:1), словарь 48. Этого хватает, чтобы поймать ошибки индексации
//! весов, KV-cache, tied-output и разбора конфига — то, что на реальных
//! весах диагностируется часами.

use fulcrum_gguf::GgufFile;
use fulcrum_runtime::llama::{LlamaConfig, LlamaModel};
use fulcrum_testkit::*;

const D: u64 = 32;
const NH: u64 = 4;
const NKV: u64 = 2;
const FF: u64 = 64;
const VOCAB: u64 = 48;
const LAYERS: u64 = 2;
const CTX: u64 = 16;

fn dims_norm() -> Vec<f32> {
    // положительные веса норм: 1 + 0.5·[-1, 1)
    lcg_f32(D as usize, 7).iter().map(|v| 1.0 + 0.5 * v).collect()
}

fn embd(order: Option<&[usize]>) -> Vec<f32> {
    let base = lcg_f32((D * VOCAB) as usize, 11);
    let Some(order) = order else {
        return base;
    };
    let mut out = vec![0f32; base.len()];
    for (row, &src) in order.iter().enumerate() {
        let (dst, src) = (row * D as usize, src * D as usize);
        out[dst..dst + D as usize].copy_from_slice(&base[src..src + D as usize]);
    }
    out
}

/// Собирает полный чекпоинт llama-архитектуры и загружает его.
///
/// * `order` — перестановка строк словаря (для теста эквивариантности);
/// * `explicit_output` — положить `output.weight` (копию эмбеддингов) вместо tied.
fn model(order: Option<&[usize]>, explicit_output: bool) -> LlamaModel {
    let e = embd(order);
    let mut b = GgufBuilder::new()
        .llama_config(D, LAYERS, NH, NKV, FF, VOCAB, CTX)
        .tensor_f32("token_embd.weight", &[D, VOCAB], &e);
    if explicit_output {
        b = b.tensor_f32("output.weight", &[D, VOCAB], &e);
    }
    b = b.tensor_f32("output_norm.weight", &[D], &dims_norm());

    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}");
        let s = i as u64;
        b = b
            .tensor_f32(&p("attn_norm.weight"), &[D], &dims_norm())
            .tensor_f32(&p("ffn_norm.weight"), &[D], &dims_norm())
            .tensor_f32(&p("attn_q.weight"), &[D, D], &lcg_f32((D * D) as usize, 100 + s))
            .tensor_f32(&p("attn_k.weight"), &[D, NKV * (D / NH)], &lcg_f32((D * NKV * (D / NH)) as usize, 200 + s))
            .tensor_f32(&p("attn_v.weight"), &[D, NKV * (D / NH)], &lcg_f32((D * NKV * (D / NH)) as usize, 300 + s))
            .tensor_f32(&p("attn_output.weight"), &[D, D], &lcg_f32((D * D) as usize, 400 + s))
            .tensor_f32(&p("ffn_gate.weight"), &[D, FF], &lcg_f32((D * FF) as usize, 500 + s))
            .tensor_f32(&p("ffn_up.weight"), &[D, FF], &lcg_f32((D * FF) as usize, 600 + s))
            .tensor_f32(&p("ffn_down.weight"), &[FF, D], &lcg_f32((D * FF) as usize, 700 + s));
    }

    let path = b.write(&format!("synth-{}-{explicit_output}", order.is_some()));
    LlamaModel::load(&path).expect("синтетическая модель должна загружаться")
}

fn max_abs(xs: &[f32]) -> f32 {
    xs.iter().fold(0f32, |m, v| m.max(v.abs()))
}

#[test]
fn config_is_parsed_from_metadata() {
    let m = model(None, false);
    let c = &m.cfg;
    assert_eq!(c.n_vocab, VOCAB as usize);
    assert_eq!(c.d_model, D as usize);
    assert_eq!(c.n_layers, LAYERS as usize);
    assert_eq!(c.n_heads, NH as usize);
    assert_eq!(c.n_kv_heads, NKV as usize);
    assert_eq!(c.d_head(), (D / NH) as usize);
    assert_eq!(c.rope_dim, (D / NH) as usize);
    assert_eq!(c.ctx, CTX as usize);
    assert_eq!(m.layers.len(), LAYERS as usize);
}

#[test]
fn vocab_comes_from_embedding_shape_not_from_metadata() {
    // llama.vocab_size врёт (занижен) — конфиг обязан верить форме тензора
    let e = embd(None);
    let path = GgufBuilder::new()
        .llama_config(D, LAYERS, NH, NKV, FF, 7, CTX)
        .tensor_f32("token_embd.weight", &[D, VOCAB], &e)
        .tensor_f32("output_norm.weight", &[D], &dims_norm())
        .write("vocab-from-shape");
    let g = GgufFile::open(&path).unwrap();
    let c = LlamaConfig::from_gguf(&g).unwrap();
    assert_eq!(c.n_vocab, VOCAB as usize);
}

#[test]
fn output_is_tied_unless_output_weight_present() {
    let tied = model(None, false);
    assert!(tied.output_tied);
    assert_eq!(tied.output.name, "token_embd.weight");

    let untied = model(None, true);
    assert!(!untied.output_tied);
    assert_eq!(untied.output.name, "output.weight");
}

#[test]
fn tied_and_explicit_copy_give_same_logits() {
    // output.weight = копия эмбеддингов ⇒ логиты должны совпасть бит в бит
    let mut a = model(None, false);
    let mut b = model(None, true);
    let la = a.forward(5, 0);
    let lb = b.forward(5, 0);
    assert_eq!(la.len(), VOCAB as usize);
    assert_eq!(la, lb, "tied и явный output расходя­тся");
}

#[test]
fn logits_are_finite_and_prompt_dependent() {
    let mut m = model(None, false);
    let a = m.forward(1, 0);
    assert!(a.iter().all(|v| v.is_finite()), "в логитах NaN/Inf");
    assert!(max_abs(&a) > 0.0);

    let mut m2 = model(None, false);
    let b = m2.forward(2, 0);
    assert!((max_abs(&a) - max_abs(&b)).abs() > 1e-9 || a != b, "промпт не влияет на логиты");
}

#[test]
fn generation_is_deterministic_across_instances() {
    let mut a = model(None, false);
    let mut b = model(None, false);
    let la = a.eval_tokens(&[3, 9, 27]);
    let lb = b.eval_tokens(&[3, 9, 27]);
    assert_eq!(la, lb, "два одинаковых прогона дали разные логиты");
    assert_eq!(a.pos, 3);
}

#[test]
fn kv_cache_equals_full_recompute() {
    // инкрементальный проход и повторный прогон с reset дают один и тот же ответ
    let mut m = model(None, false);
    m.reset();
    m.forward(4, 0);
    m.forward(8, 1);
    let incremental = m.forward(15, 2);

    let fresh = model(None, false).eval_tokens(&[4, 8, 15]);
    assert_eq!(incremental, fresh, "KV-cache расходится с полным пересчётом");
}

#[test]
fn reset_clears_position_and_cache() {
    let mut m = model(None, false);
    let first = m.eval_tokens(&[1, 2, 3]);
    assert_eq!(m.pos, 3);
    m.reset();
    assert_eq!(m.pos, 0);
    let again = m.eval_tokens(&[1, 2, 3]);
    assert_eq!(first, again, "после reset результаты изменились");
}

#[test]
fn vocab_permutation_permutes_logits() {
    // переставляем строки эмбеддингов и смотрим, что логиты переставились так же:
    // это проверка индексации строк в embed_row/GEMV
    let mut base = model(None, false);
    let l_base = base.forward(6, 0);

    let order: Vec<usize> = (0..VOCAB as usize).map(|i| (i * 5 + 1) % VOCAB as usize).collect();
    let mut perm = model(Some(&order), false);
    let l_perm = perm.forward(6, 0);

    // токен 6 после перестановки читает другую строку — сравниваем не логиты,
    // а инвариант: множество значений совпадает с точностью до перестановки
    let mut a: Vec<f32> = l_base.iter().map(|v| (v * 1e4).round() / 1e4).collect();
    let mut b: Vec<f32> = l_perm.iter().map(|v| (v * 1e4).round() / 1e4).collect();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    b.sort_by(|x, y| x.partial_cmp(y).unwrap());
    // множества «похожи», но не обязаны совпасть — главное, что перестановка
    // строк словаря меняет ответ (значит индекс строки реально используется)
    assert_ne!(l_base, l_perm, "перестановка словаря не повлияла на логиты");
    assert!(l_perm.iter().all(|v| v.is_finite()));

    // и это ровно та же перестановка: l_perm[i] == l_base[order[i]]
    let mut shifted = model(None, false);
    let l_shifted = shifted.forward(order[6] as u32, 0);
    for i in 0..VOCAB as usize {
        assert_eq!(
            l_perm[i], l_shifted[order[i]],
            "строка {i}: перестановка словаря разъехалась с ожидаемой"
        );
    }
}

#[test]
fn f16_weights_load_and_stay_close_to_f32() {
    // те же числа, но в F16: путь dequant_f16 + load_f32 для норм
    let half = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f16_bits(v).to_le_bytes());
        }
        out
    };
    let norms = dims_norm();
    let e = embd(None);
    let mut b = GgufBuilder::new()
        .llama_config(D, LAYERS, NH, NKV, FF, VOCAB, CTX)
        .tensor_raw("token_embd.weight", &[D, VOCAB], DT_F16, half(&e))
        .tensor_raw("output_norm.weight", &[D], DT_F16, half(&norms));
    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}");
        let s = i as u64;
        b = b
            .tensor_raw(&p("attn_norm.weight"), &[D], DT_F16, half(&norms))
            .tensor_raw(&p("ffn_norm.weight"), &[D], DT_F16, half(&norms))
            .tensor_raw(&p("attn_q.weight"), &[D, D], DT_F16, half(&lcg_f32((D * D) as usize, 100 + s)))
            .tensor_raw(&p("attn_k.weight"), &[D, NKV * (D / NH)], DT_F16, half(&lcg_f32((D * NKV * (D / NH)) as usize, 200 + s)))
            .tensor_raw(&p("attn_v.weight"), &[D, NKV * (D / NH)], DT_F16, half(&lcg_f32((D * NKV * (D / NH)) as usize, 300 + s)))
            .tensor_raw(&p("attn_output.weight"), &[D, D], DT_F16, half(&lcg_f32((D * D) as usize, 400 + s)))
            .tensor_raw(&p("ffn_gate.weight"), &[D, FF], DT_F16, half(&lcg_f32((D * FF) as usize, 500 + s)))
            .tensor_raw(&p("ffn_up.weight"), &[D, FF], DT_F16, half(&lcg_f32((D * FF) as usize, 600 + s)))
            .tensor_raw(&p("ffn_down.weight"), &[FF, D], DT_F16, half(&lcg_f32((D * FF) as usize, 700 + s)));
    }
    let mut m16 = LlamaModel::load(&b.write("synth-f16")).expect("F16-модель должна загружаться");
    let l16 = m16.forward(5, 0);

    let mut m32 = model(None, false);
    let l32 = m32.forward(5, 0);

    let scale = max_abs(&l32).max(1e-6);
    let diff = l32.iter().zip(&l16).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(diff / scale < 5e-2, "F16 разошёлся с F32 сильнее 5%: {diff:e}");
}

#[test]
fn rejects_architecture_with_different_graph() {
    // У Gemma норма считается с весом 1+w, у DeepSeek — MLA, у Phi — своя
    // раскладка qkv: молча считать их нашим графом нельзя.
    for (arch, why) in [
        ("gemma", "1+w"),
        ("deepseek2", "MLA"),
        ("phi3", "Phi"),
        ("falcon", "FFN"),
        // Qwen3.5/3-Next — гибрид: линейное внимание (delta net) в большинстве
        // слоёв. Имя обязано объяснять это, а не «считаем по раскладке».
        ("qwen35", "delta net"),
        ("qwen35moe", "delta net"),
        ("qwen3next", "delta net"),
    ] {
        let path = GgufBuilder::new()
            .meta("general.architecture", MetaVal::Str(arch.into()))
            .meta(&format!("{arch}.embedding_length"), MetaVal::U32(32))
            .tensor_f32("token_embd.weight", &[D, VOCAB], &embd(None))
            .write(&format!("foreign-{arch}"));
        let g = GgufFile::open(&path).unwrap();
        let err = LlamaConfig::from_gguf(&g).expect_err("чужая архитектура должна отвергаться");
        assert!(err.contains(arch), "не назвали архитектуру: {err}");
        assert!(err.contains(why), "не объяснили причину ({why}): {err}");
    }
}

#[test]
fn layout_decides_not_the_arch_name() {
    // qwen2 — наша раскладка под чужим именем: грузим, без «незнакомо»
    let path = Synth::tiny().gguf_as("qwen2").write("arch-qwen2");
    let m = LlamaModel::load(&path).expect("qwen2 по раскладке llama");
    assert!(m.cfg.arch_note().is_none(), "{:?}", m.cfg.arch_note());

    // выдуманное имя — тоже грузим (раскладка совпала), но с предупреждением
    let path = Synth::tiny().gguf_as("exaone").write("arch-exaone");
    let mut m = LlamaModel::load(&path).expect("незнакомое имя не приговор");
    let note = m.cfg.arch_note().expect("обязаны предупредить");
    assert!(note.contains("exaone"), "{note}");
    assert!(m.eval_tokens(&[1, 2, 3]).iter().all(|v| v.is_finite()));
}

#[test]
fn moe_metadata_without_expert_tensors_is_rejected() {
    // метадата обещает экспертов, а тензоров `_exps` нет
    let path = SynthMoe::tiny()
        .gguf()
        .without_tensor("blk.0.ffn_gate_exps.weight")
        .write("moe-no-exps");
    let err = match LlamaModel::load(&path) {
        Ok(_) => panic!("без экспертов модель не должна грузиться"),
        Err(e) => e,
    };
    assert!(err.contains("ffn_gate_exps"), "{err}");

    // эксперты в файле есть, а `expert_count` в метадате — нет
    let path = Synth::tiny()
        .gguf()
        .tensor_f32("blk.0.ffn_gate_exps.weight", &[4, 4, 2], &vec![0.0f32; 32])
        .write("moe-no-count");
    let err = match LlamaModel::load(&path) {
        Ok(_) => panic!("эксперты без expert_count не должны грузиться"),
        Err(e) => e,
    };
    assert!(err.contains("expert_count"), "{err}");
}

#[test]
fn missing_tensor_is_reported_by_name() {
    // нет blk.1.attn_v.weight — ошибка обязана назвать тензор
    let path = GgufBuilder::new()
        .llama_config(D, 2, NH, NKV, FF, VOCAB, CTX)
        .tensor_f32("token_embd.weight", &[D, VOCAB], &embd(None))
        .tensor_f32("output_norm.weight", &[D], &dims_norm())
        .write("missing-tensor");
    let err = match LlamaModel::load(&path) {
        Ok(_) => panic!("неполная модель должна отвергаться"),
        Err(e) => e,
    };
    assert!(err.contains("blk.0.attn_norm.weight"), "неожиданная ошибка: {err}");
}

#[test]
fn check_layout_says_whether_a_file_loads() {
    // MoE по нашей раскладке — грузится
    let path = SynthMoe::tiny().gguf().write("check-moe");
    let g = GgufFile::open(&path).unwrap();
    let r = fulcrum_runtime::llama::check_layout(&g);
    assert_eq!(r.verdict, fulcrum_runtime::llama::Verdict::Load, "{:?}", r.verdict);
    assert!(r.is_moe && r.n_expert == 4);
    assert!(r.missing.is_empty(), "{:?}", r.missing);

    // чужая архитектура — отказ с причиной, а не «нет тензоров»
    let path = Synth::tiny().gguf_as("gemma").write("check-gemma");
    let g = GgufFile::open(&path).unwrap();
    let r = fulcrum_runtime::llama::check_layout(&g);
    assert!(matches!(r.verdict, fulcrum_runtime::llama::Verdict::Reject(_)));
    assert!(r.verdict.reason().unwrap().contains("gemma"), "{:?}", r.verdict);

    // MTP-головы (спекулятивные) не мешают: грузимся с оговоркой
    let path = Synth::tiny()
        .gguf()
        .tensor_f32("blk.0.mtp_gate.weight", &[4, 4], &vec![0.0f32; 16])
        .write("check-mtp");
    let g = GgufFile::open(&path).unwrap();
    let r = fulcrum_runtime::llama::check_layout(&g);
    assert!(matches!(r.verdict, fulcrum_runtime::llama::Verdict::LoadWithNote(_)), "{:?}", r.verdict);
    let why = r.verdict.reason().unwrap();
    assert!(why.contains("MTP"), "{why}");
    assert_eq!(r.extra.len(), 1, "{:?}", r.extra);
}

#[test]
fn check_layout_names_the_quant_it_cannot_decode() {
    // IQ3_XXS мы не умеем: вердикт обязан назвать формат и тензор
    // 256×2 значений по 98 байт на блок = два блока
    let mut raw = vec![0u8; 196];
    raw[0] = 1;
    let path = Synth::tiny()
        .gguf()
        .tensor_raw("blk.0.ffn_down.weight", &[256, 2], DT_IQ3_XXS, raw)
        .write("check-quant");
    let g = GgufFile::open(&path).unwrap();
    let r = fulcrum_runtime::llama::check_layout(&g);
    assert!(matches!(r.verdict, fulcrum_runtime::llama::Verdict::Reject(_)), "{:?}", r.verdict);
    let why = r.verdict.reason().unwrap();
    assert!(why.contains("iq3_xxs") && why.contains("ffn_down"), "{why}");
}

#[test]
fn check_layout_lists_missing_tensors_for_a_foreign_graph() {
    // выкинули attn_v — раскладка не наша, и это видно по имени
    let path = Synth::tiny().gguf().without_tensor("blk.0.attn_v.weight").write("check-missing");
    let g = GgufFile::open(&path).unwrap();
    let r = fulcrum_runtime::llama::check_layout(&g);
    assert!(matches!(r.verdict, fulcrum_runtime::llama::Verdict::Reject(_)), "{:?}", r.verdict);
    assert!(r.missing.iter().any(|m| m == "attn_v.weight"), "{:?}", r.missing);
    assert!(r.verdict.reason().unwrap().contains("attn_v.weight"));
}
