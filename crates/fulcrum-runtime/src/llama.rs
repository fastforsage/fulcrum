//! Llama-подобный форвард по весам из GGUF (E3-г).
//!
//! Реальные модели лежат в k-квантах: файл читается целиком в память,
//! а GEMV деквантует блок в стек-буфер и сразу умножает — f32-копии
//! матриц не нужны (TinyLlama 1.1B в IQ2/Q2_Q4 весит ~322 МБ).
//!
//! Архитектура: embedding → N × [rms_norm → q/k/v (GQA) → RoPE → attention
//! с KV-cache → out-proj → residual → rms_norm → SwiGLU-FFN → residual]
//! → rms_norm → lm_head.

use std::ffi::c_void;

use fulcrum_gguf::{DType, GgufFile, Value};
use fulcrum_kernels::quant::{copy_f32, dequant_bf16, dequant_f16};

use crate::backend::{dequant_row, Backend, CpuBackend, Gemv, GemvJob};

#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub n_vocab: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub ctx: usize,
    pub eps: f32,
    pub rope_dim: usize,
    pub rope_base: f32,
    /// Стиль RoPE: у Qwen (и большинства «новых» моделей) — NeoX, то есть
    /// пары `(i, i + rope_dim/2)`, а не соседние `(2i, 2i+1)` как у llama.
    /// Перепутать стиль = правильные числа в тестах и мусор на реальной модели.
    pub rope_neox: bool,
    /// Длина головы внимания: у Qwen3 она **не** `d_model / n_heads`
    /// (2048/32 = 64, а `head_dim` = 128), поэтому берётся из
    /// `attention.key_length`.
    pub head_dim: usize,
    /// Сколько экспертов в слое (0 — плотная FFN, как у llama).
    pub n_expert: usize,
    /// Сколько экспертов активируется на токен (top-k маршрутизатора).
    pub n_expert_used: usize,
    /// Ширина FFN одного эксперта.
    pub d_ff_exp: usize,
    /// `expert_weights_scale` (у Qwen3-MoE обычно 1.0).
    pub expert_scale: f32,
    /// `expert_weights_norm`: нормировать веса top-k на их сумму.
    pub expert_norm: bool,
    /// Есть ли per-head RMS-нормы на q/k (Qwen3, Qwen3-MoE).
    pub qk_norm: bool,
    /// Имя архитектуры из `general.architecture` (для отчётов и логов).
    pub arch: String,
    /// Предупреждение для незнакомой архитектуры (раскладка совпала, имя — нет).
    pub arch_note: Option<String>,
}

/// Архитектуры, которые считаются **не** нашим графом: у них другая формула.
///
/// Gemma нормализует с весом `1 + w`, Phi-3 использует GQA-вариант с
/// `qkv` в одном тензоре, DeepSeek — MLA-внимание, у mpt/falcon другая
/// раскладка FFN. Всё остальное проверяем по тензорам.
/// Имена, которые точно считаются нашей раскладкой (llama-семейство).
pub const KNOWN_ARCHS: &[&str] = &[
    "llama", "mistral", "mixtral", "qwen2", "qwen2moe", "qwen3", "qwen3moe",
    "yi", "tinyllama", "stablelm", "smollm",
];

/// Что за архитектуры движок считает по своему графу — для подсказок.
pub fn supported_archs_list() -> String {
    format!(
        "{} (и любая другая с той же раскладкой тензоров)",
        KNOWN_ARCHS.join(", ")
    )
}

/// `Some(текст)` — имя незнакомо, но граф мы считаем совместимым.
///
/// Это предупреждение, а не отказ: решает раскладка тензоров, а имя нужно
/// лишь чтобы человек знал, что модель не из проверенного списка.
pub fn arch_note(arch: &str) -> Option<String> {
    // семейства, у которых от версии к версии одна и та же раскладка: писать
    // «незнакомо» про каждый qwen3.6-nobody-пойми-что смысла нет
    const FAMILIES: &[&str] = &["qwen", "llama", "mistral", "mixtral", "smollm", "stablelm"];
    let a = arch.to_ascii_lowercase();
    if KNOWN_ARCHS.contains(&arch)
        || FAMILIES.iter().any(|f| a.starts_with(f))
        || unsupported_arch(arch).is_some()
    {
        return None;
    }
    Some(format!(
        "архитектура «{arch}» незнакома: считаем по раскладке llama-семейства \
         (плотная FFN или эксперты) — сверьте логиты с эталоном"
    ))
}

pub fn unsupported_arch(arch: &str) -> Option<&'static str> {
    let a = arch.to_ascii_lowercase();
    // по префиксу: `deepseek2`, `gemma3`, `phi3` — всё это чужие графы
    let hit = |p: &str| a.starts_with(p);
    if hit("gemma") {
        return Some("нормы Gemma считаются с весом 1+w, граф другой");
    }
    if hit("deepseek") {
        return Some("MLA-внимание (сжатый KV), граф другой");
    }
    if hit("phi") {
        return Some("у Phi своя раскладка qkv и FFN");
    }
    if hit("falcon") || hit("mpt") || hit("gpt2") || hit("gptneox") || hit("bloom") {
        return Some("другая раскладка внимания/FFN");
    }
    if hit("lfm") {
        return Some("у LFM2 свёрточные слои и другой граф внимания");
    }
    // Гибриды Qwen: большинство слоёв — линейное внимание (gated delta net),
    // полное — раз в N слоёв, плюс гейт на выходе внимания. Это не «другая
    // раскладка», а другая формула: ни один тензор `attn_q/k/v` в линейных
    // слоях не значит того же, что в llama.
    // qwen3.5 (`qwen35moe`) считается своим графом — см. `hybrid.rs`. Здесь
    // остаются только те, для которых графа нет вовсе.
    if hit("qwen4") {
        return Some(
            "гибрид qwen4: линейное внимание плюс разреженные эксперты другого вида — \
             графа в движке пока нет",
        );
    }
    if hit("inkling") {
        return Some(
            "зацикленное ядро (12 слоёв по три прохода), два вида внимания и таблица \
             относительных позиций вместо RoPE — граф другой",
        );
    }
    if hit("bert") || hit("nomic") || hit("jina") {
        return Some("энкодер без авторегрессионного выхода");
    }
    None
}

impl LlamaConfig {
    pub fn d_head(&self) -> usize {
        self.head_dim
    }

    /// Плотная ли FFN (llama) или MoE (qwen3moe).
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
    }

    /// Архитектура не из нашего графа: считаем по раскладке, но говорим об этом.
    pub fn arch_note(&self) -> Option<&str> {
        self.arch_note.as_deref()
    }

    /// Конфиг из `*.attention.*`/`*.embedding_length` и таблицы тензоров.
    pub fn from_gguf(g: &GgufFile) -> Result<LlamaConfig, String> {
        let arch = g
            .str_meta("general.architecture")
            .ok_or_else(|| "в GGUF нет general.architecture".to_string())?;
        // Граф у llama-семейства один: `attn_q/k/v/o` → FFN, где FFN либо
        // плотная (`ffn_gate/up/down`), либо эксперты (`ffn_*_exps`). Поэтому
        // решает не имя архитектуры, а **раскладка тензоров** — её и проверяем
        // ниже. Здесь отсекаем только то, что заведомо считается другой
        // формулой (нормы Gemma со сдвигом +1, GQA-варианты Phi, MLA у
        // DeepSeek): молча выдать NaN или чужой ответ хуже, чем отказать.
        if let Some(why) = unsupported_arch(arch) {
            return Err(format!(
                "архитектура «{arch}» не поддерживается: {why}. Читаем: {}; \
                 `fulcrum inspect` покажет параметры модели",
                supported_archs_list()
            ));
        }
        let get = |k: &str| -> Option<u64> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(Value::U32(v)) => Some(*v as u64),
                Some(Value::U64(v)) => Some(*v),
                Some(Value::I32(v)) if *v > 0 => Some(*v as u64),
                _ => None,
            }
        };
        let getf = |k: &str| -> Option<f32> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(Value::F32(v)) => Some(*v),
                Some(Value::F64(v)) => Some(*v as f32),
                _ => None,
            }
        };

        let d_model = get("embedding_length").ok_or("нет embedding_length")? as usize;
        let n_heads = get("attention.head_count").ok_or("нет attention.head_count")? as usize;
        let n_layers = get("block_count").ok_or("нет block_count")? as usize;
        let n_kv_heads = get("attention.head_count_kv").unwrap_or(n_heads as u64) as usize;
        let ctx = get("context_length").unwrap_or(2048) as usize;
        let eps = getf("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_base = getf("rope.freq_base").unwrap_or(10000.0);

        // словарь берём из формы токен-эмбеддинга: [d_model, n_vocab]
        let embd = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .ok_or("нет token_embd.weight")?;
        let n_vocab = *embd.dims.get(1).ok_or("token_embd.weight без dims[1]")? as usize;
        let n_expert = get("expert_count").unwrap_or(0) as usize;
        let n_expert_used = get("expert_used_count").unwrap_or(0) as usize;
        let d_ff_exp = get("expert_feed_forward_length").unwrap_or(0) as usize;
        let d_ff = if n_expert > 0 {
            // у MoE плотной FFN нет: `feed_forward_length` может отсутствовать
            get("feed_forward_length")
                .map(|v| v as usize)
                .unwrap_or(d_ff_exp * n_expert_used.max(1))
        } else {
            get("feed_forward_length").ok_or("нет feed_forward_length")? as usize
        };
        // Длина головы: сначала по форме attn_q ([d_model, n_heads*head_dim]) —
        // это факт из файла, потом метадата, потом арифметика.
        let head_dim = g
            .tensors
            .iter()
            .find(|t| t.name == "blk.0.attn_q.weight")
            .and_then(|t| t.dims.get(1))
            .map(|v| *v as usize / n_heads)
            .filter(|v| *v > 0)
            .or_else(|| get("attention.key_length").map(|v| v as usize))
            .unwrap_or(d_model / n_heads);
        let rope_dim = get("rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim);
        // llama.cpp: llama_model_rope_type → NEOX у qwen/qwen2/qwen3 и компании,
        // NORMAL остаётся у llama/llama3. Решает имя архитектуры, а не форма:
        // у обоих стилей dims одинаковые.
        let rope_neox = arch.to_ascii_lowercase().starts_with("qwen");
        let expert_scale = getf("expert_weights_scale").unwrap_or(1.0);
        let expert_norm = match g.metadata.get(&format!("{arch}.expert_weights_norm")) {
            Some(Value::Bool(v)) => *v,
            Some(Value::U32(v)) => *v != 0,
            _ => n_expert > 0,
        };
        let qk_norm = g
            .tensors
            .iter()
            .any(|t| t.name == "blk.0.attn_q_norm.weight");

        Ok(LlamaConfig {
            n_vocab,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            d_ff,
            ctx,
            eps,
            rope_dim,
            rope_base,
            rope_neox,
            head_dim,
            n_expert,
            n_expert_used,
            d_ff_exp,
            expert_scale,
            expert_norm,
            qk_norm,
            arch: arch.to_string(),
            arch_note: arch_note(arch),
        })
    }
}

/// Чем кончится попытка загрузить файл — вердикт для `inspect --check`.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Всё на месте: грузимся молча.
    Load,
    /// Грузимся, но с оговоркой (незнакомое имя, лишние тензоры).
    LoadWithNote(String),
    /// Не грузимся, и вот почему.
    Reject(String),
}

impl Verdict {
    pub fn name(&self) -> &'static str {
        match self {
            Verdict::Load => "load",
            Verdict::LoadWithNote(_) => "load-with-note",
            Verdict::Reject(_) => "reject",
        }
    }
    pub fn reason(&self) -> Option<&str> {
        match self {
            Verdict::Load => None,
            Verdict::LoadWithNote(r) | Verdict::Reject(r) => Some(r),
        }
    }
    pub fn loads(&self) -> bool {
        !matches!(self, Verdict::Reject(_))
    }
}

/// Отчёт «загрузится ли этот файл и чего не хватает».
///
/// Считается по шапке: веса не читаются, поэтому 26-гигабайтный файл
/// проверяется мгновенно. Нужен, чтобы не гадать по имени архитектуры —
/// у новых моделей (`qwen3.6`, MTP-головы, vision-тензоры) решает раскладка.
/// Почему файл не грузится — от этого зависит, что с ним делать дальше.
///
/// Разница практическая: «другой граф» — это работа для нас (написать граф),
/// «формат не читаем» — наша дыра в деквантовании, «битая шапка» — проблема
/// файла. Смешивать их в один счётчик значит врать в итоговой строке.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectKind {
    /// Файл грузится — отказа нет.
    None,
    /// Архитектура известна, но её граф мы не считаем (qwen35moe, gemma…).
    OtherGraph,
    /// Архитектура незнакома и шапка не по нашей схеме (inkling2_loop…).
    ForeignHeader,
    /// Архитектура наша, но раскладки тензоров не хватает.
    MissingTensors,
    /// Раскладка наша, формат весов — нет.
    BadQuants,
    /// В файле нет того, без чего не начать: `general.architecture` и т.п.
    BrokenHeader,
}

#[derive(Debug, Clone)]
pub struct LayoutReport {
    pub arch: String,
    pub note: Option<String>,
    pub n_layers: usize,
    pub n_expert: usize,
    pub is_moe: bool,
    /// Чего не хватает для загрузки (имена без префикса `blk.N.`).
    pub missing: Vec<String>,
    /// Форматы, которые мы не умеем деквантовать (с именами тензоров).
    pub bad_quants: Vec<String>,
    /// Тензоры, которые нам не нужны: MTP-головы, vision, прочее.
    pub extra: Vec<String>,
    pub verdict: Verdict,
    /// Причина отказа крупным планом (None — файл грузится).
    pub kind: RejectKind,
}

/// Тензоры, которые нужны нашему графу, живут в `contract.rs`: там же они
/// проверяются до загрузки, и второй список разошёлся бы с первым.
use crate::contract::{DENSE_FFN, LAYER_TENSORS, MOE_FFN};

/// Проверить раскладку файла, ничего не загружая.
pub fn check_layout(g: &GgufFile) -> LayoutReport {
    let arch_name = g.str_meta("general.architecture").unwrap_or("?").to_ascii_lowercase();
    if crate::model::AnyModel::is_hybrid_arch(&arch_name) {
        return check_hybrid_layout(g);
    }
    let cfg = match LlamaConfig::from_gguf(g) {
        Ok(c) => c,
        Err(e) => {
            let arch = g.str_meta("general.architecture").unwrap_or("?").to_string();
            // Знакомый по имени, но чужой граф — это «нет графа», а не «файл битый».
            let kind = if unsupported_arch(&arch).is_some() {
                RejectKind::OtherGraph
            } else if KNOWN_ARCHS.contains(&arch.as_str()) {
                RejectKind::BrokenHeader
            } else {
                RejectKind::ForeignHeader
            };
            let msg = match kind {
                RejectKind::OtherGraph => e,
                _ => format!("шапка не по нашей схеме: {e} (arch «{arch}»)"),
            };
            return LayoutReport {
                arch,
                note: None,
                n_layers: 0,
                n_expert: 0,
                is_moe: false,
                missing: Vec::new(),
                bad_quants: Vec::new(),
                extra: Vec::new(),
                verdict: Verdict::Reject(msg),
                kind,
            };
        }
    };

    let names: std::collections::HashSet<&str> = g.tensors.iter().map(|t| t.name.as_str()).collect();
    let has = |n: &str| names.contains(n);

    // чего не хватает на первом слое — этого достаточно, чтобы отказать
    let mut missing = Vec::new();
    let mut need: Vec<&str> = LAYER_TENSORS.to_vec();
    if cfg.qk_norm {
        need.extend(["attn_q_norm.weight", "attn_k_norm.weight"]);
    }
    if cfg.is_moe() {
        need.extend(MOE_FFN);
    } else {
        need.extend(DENSE_FFN);
    }
    for t in need {
        if !has(&format!("blk.0.{t}")) {
            missing.push(t.to_string());
        }
    }
    if !has("token_embd.weight") {
        missing.push("token_embd.weight".to_string());
    }

    // форматы, которые не умеем
    let mut bad_quants: Vec<String> = Vec::new();
    for t in &g.tensors {
        let ok = fulcrum_gguf::DType::from_u32(t.dtype)
            .map(crate::backend::dequant_supported)
            .unwrap_or(false);
        if !ok {
            bad_quants.push(format!("{}: {}", t.name, dtype_name(t.dtype)));
        }
    }

    // лишние тензоры: они нам не мешают, но полезно знать, что это
    let mut extra: Vec<String> = Vec::new();
    let known = |n: &str| {
        let base = n.strip_prefix("blk.").and_then(|r| r.split_once('.')).map(|(_, t)| t);
        match base {
            Some(t) => LAYER_TENSORS.contains(&t) || DENSE_FFN.contains(&t) || MOE_FFN.contains(&t)
                || t == "attn_q_norm.weight" || t == "attn_k_norm.weight",
            None => matches!(n, "token_embd.weight" | "output_norm.weight" | "output.weight"),
        }
    };
    for t in &g.tensors {
        if !known(&t.name) {
            extra.push(t.name.clone());
        }
    }
    let mtp: Vec<&String> = extra.iter().filter(|n| has_mtp_marker(n)).collect();

    let mut notes: Vec<String> = Vec::new();
    if let Some(n) = cfg.arch_note() {
        notes.push(n.to_string());
    }
    if !mtp.is_empty() {
        notes.push(format!(
            "{} тензор(ов) MTP/nextn (спекулятивные головы) не нужны нашему графу — пропускаем",
            mtp.len()
        ));
    }
    if !extra.is_empty() && mtp.len() != extra.len() {
        notes.push(format!(
            "прочих лишних тензоров: {}",
            extra.len() - mtp.len()
        ));
    }

    let kind = if !missing.is_empty() {
        RejectKind::MissingTensors
    } else if !bad_quants.is_empty() {
        RejectKind::BadQuants
    } else {
        RejectKind::None
    };

    let verdict = if !missing.is_empty() {
        Verdict::Reject(format!(
            "нет тензоров: {} — раскладка не наша ({} слой, arch «{}»)",
            missing.join(", "),
            cfg.n_layers,
            cfg.arch
        ))
    } else if !bad_quants.is_empty() {
        Verdict::Reject(format!(
            "{} тензор(ов) в неподдержанном формате: {}",
            bad_quants.len(),
            bad_quants.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
        ))
    } else if notes.is_empty() {
        Verdict::Load
    } else {
        Verdict::LoadWithNote(notes.join("; "))
    };

    LayoutReport {
        arch: cfg.arch.clone(),
        note: cfg.arch_note().map(|s| s.to_string()),
        n_layers: cfg.n_layers,
        n_expert: cfg.n_expert,
        is_moe: cfg.is_moe(),
        missing,
        bad_quants,
        extra,
        verdict,
        kind,
    }
}

/// Проверка раскладки гибрида qwen3.5: у линейных слоёв другой набор тензоров.
///
/// Список нужных тензоров берётся из того же места, что и загрузчик
/// (`hybrid::load_layer`): если они разойдутся, «граф поддержан» станет ложью.
fn check_hybrid_layout(g: &GgufFile) -> LayoutReport {
    let cfg = match crate::hybrid::HybridConfig::from_gguf(g) {
        Ok(c) => c,
        Err(e) => {
            return LayoutReport {
                arch: g.str_meta("general.architecture").unwrap_or("?").to_string(),
                note: None,
                n_layers: 0,
                n_expert: 0,
                is_moe: false,
                missing: Vec::new(),
                bad_quants: Vec::new(),
                extra: Vec::new(),
                verdict: Verdict::Reject(format!("шапка гибрида не разобрана: {e}")),
                kind: RejectKind::BrokenHeader,
            }
        }
    };
    let names: std::collections::HashSet<&str> = g.tensors.iter().map(|t| t.name.as_str()).collect();
    let has = |n: &str| names.contains(n);

    let mut missing: Vec<String> = Vec::new();
    let check = |il: usize, linear: bool, missing: &mut Vec<String>| {
        let p = |n: &str| format!("blk.{il}.{n}");
        let mut need: Vec<&str> = vec![
            "attn_norm.weight",
            "post_attention_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ];
        if linear {
            need.extend([
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_out.weight",
            ]);
        } else {
            need.extend([
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ]);
        }
        for t in need {
            if !has(&p(t)) {
                missing.push(format!("blk.{il}.{t}"));
            }
        }
        if linear {
            for t in ["ssm_conv1d", "ssm_norm"] {
                if !has(&p(&format!("{t}.weight"))) && !has(&p(t)) {
                    missing.push(format!("blk.{il}.{t}"));
                }
            }
            // часть тензоров лежит без суффикса `.weight` (ssm_a), часть с ним —
            // поэтому проверяем пару имён, а не каждое по отдельности
            if !has(&p("ssm_dt.bias")) {
                missing.push(format!("blk.{il}.ssm_dt.bias"));
            }
            if !has(&p("ssm_a")) && !has(&p("ssm_a.weight")) {
                missing.push(format!("blk.{il}.ssm_a"));
            }
        }
    };

    check(0, cfg.is_linear(0), &mut missing);
    // тип слоя и на «полном» слое: проверяем первый полный и первый линейный
    if let Some(full) = (0..cfg.n_layers).find(|&il| !cfg.is_linear(il)) {
        check(full, false, &mut missing);
    }
    if !has("token_embd.weight") {
        missing.push("token_embd.weight".to_string());
    }
    if !has("output_norm.weight") {
        missing.push("output_norm.weight".to_string());
    }

    let mut bad_quants: Vec<String> = Vec::new();
    for t in &g.tensors {
        let ok = fulcrum_gguf::DType::from_u32(t.dtype)
            .map(crate::backend::dequant_supported)
            .unwrap_or(false);
        if !ok {
            bad_quants.push(format!("{}: {}", t.name, dtype_name(t.dtype)));
        }
    }

    let n_linear = (0..cfg.n_layers).filter(|&il| cfg.is_linear(il)).count();
    let n_full = cfg.n_layers - n_linear;
    let note = format!(
        "гибрид: {n_linear} линейных + {n_full} полных слоёв{}",
        if cfg.n_mtp > 0 {
            format!(" + {} MTP", cfg.n_mtp)
        } else {
            String::new()
        }
    );

    let (verdict, kind) = if !missing.is_empty() {
        (
            Verdict::Reject(format!(
                "нет тензоров: {} — раскладка не совпала с гибридным графом",
                missing.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
            )),
            RejectKind::MissingTensors,
        )
    } else if !bad_quants.is_empty() {
        (
            Verdict::Reject(format!(
                "{} тензор(ов) в неподдержанном формате: {}",
                bad_quants.len(),
                bad_quants.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
            )),
            RejectKind::BadQuants,
        )
    } else {
        (Verdict::LoadWithNote(note.clone()), RejectKind::None)
    };

    LayoutReport {
        arch: cfg.arch.clone(),
        note: Some(note),
        n_layers: cfg.n_layers + cfg.n_mtp,
        n_expert: cfg.n_expert,
        is_moe: cfg.n_expert > 0,
        missing,
        bad_quants,
        extra: Vec::new(),
        verdict,
        kind,
    }
}

fn has_mtp_marker(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("mtp") || n.contains("nextn") || n.contains("draft") || n.contains("eagle")
}

/// Имя формата по id — только для сообщений (`dequant_row_by_id` живёт в
/// кернелах, но печатать оттуда неудобно).
fn dtype_name(id: u32) -> String {
    match fulcrum_gguf::DType::from_u32(id) {
        Some(d) => d.name().to_string(),
        None => format!("dtype {id}"),
    }
}

/// Вес файла модели в памяти./// Вес файла модели в памяти.
///
/// Модель на 20 ГБ нельзя читать в `Vec<u8>`: это ещё столько же RAM. Поэтому
/// файл отображается в память (`mmap`), и страницы подтягивает ядро — нужные
/// сейчас веса в кэше, остальные на диске. Для синтетических моделей из тестов
/// остаётся вариант с готовым `Vec<u8>`.
pub(crate) enum ModelData {
    Owned(Vec<u8>),
    Mapped { ptr: *mut c_void, len: usize },
}

// SAFETY: после `mmap` с `MAP_PRIVATE`+`PROT_READ` буфер только читается,
// а файл живёт независимо от процесса; делить ссылку между потоками безопасно.
unsafe impl Send for ModelData {}
unsafe impl Sync for ModelData {}

impl std::ops::Deref for ModelData {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            ModelData::Owned(v) => v,
            // SAFETY: ptr/len получены из успешного mmap и живут до Drop.
            ModelData::Mapped { ptr, len } => unsafe {
                std::slice::from_raw_parts(*ptr as *const u8, *len)
            },
        }
    }
}

impl Drop for ModelData {
    fn drop(&mut self) {
        if let ModelData::Mapped { ptr, len } = *self {
            // SAFETY: пара к mmap из `ModelData::map`; ошибку игнорируем — при
            // выходе из процесса отображение снимется само.
            unsafe {
                munmap(ptr, len);
            }
        }
    }
}

impl ModelData {
    /// Отобразить файл в память; если не вышло — прочитать целиком.
    pub(crate) fn open(path: &std::path::Path) -> Result<ModelData, String> {
        use std::os::fd::AsRawFd;
        let fail = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = std::fs::File::open(path).map_err(fail)?;
        let len = file.metadata().map_err(fail)?.len() as usize;
        if len == 0 {
            return Err(format!("{}: пустой файл", path.display()));
        }
        // SAFETY: дескриптор открыт и жив на время вызова; PROT_READ|MAP_PRIVATE
        // не даёт писать в файл, а смещение 0 валидно.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            // отображение может быть запрещено (сетевые ФС) — тогда обычное чтение
            let data = std::fs::read(path).map_err(fail)?;
            return Ok(ModelData::Owned(data));
        }
        Ok(ModelData::Mapped { ptr, len })
    }
}

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

/// Матрица из GGUF: `out_dim` строк по `in_dim` элементов.
#[derive(Debug, Clone)]
pub struct Weight {
    pub name: String,
    pub dtype: DType,
    pub in_dim: usize,
    pub out_dim: usize,
    pub row_bytes: usize,
    /// Смещение от начала файла.
    pub abs_offset: usize,
}

impl Weight {
    /// Сколько байт занимают все строки матрицы в файле.
    pub fn nbytes(&self) -> usize {
        self.row_bytes * self.out_dim
    }

    /// Срез тензора экспертов `[in, d_ff, n_expert]` под одного эксперта.
    ///
    /// В GGUF эксперты идут подряд блоками по `d_ff` строк, поэтому срез —
    /// это сдвиг смещения; отдельные `Weight` на каждого эксперта не нужны.
    pub fn expert(&self, e: usize, n_expert: usize) -> Weight {
        // строк на эксперта = полный out_dim / число экспертов; для down-матрицы
        // это d_model, а не ширина FFN — поэтому считаем, а не передаём числом.
        let per = self.out_dim / n_expert.max(1);
        let mut w = self.clone();
        w.abs_offset += e * self.row_bytes * per;
        w.out_dim = per;
        w
    }
}

fn find_tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a fulcrum_gguf::TensorInfo, String> {
    g.tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| format!("в модели нет тензора {name}"))
}

pub(crate) fn load_weight(g: &GgufFile, name: &str) -> Result<Weight, String> {
    let t = find_tensor(g, name)?;
    let dtype = t
        .dtype_enum()
        .ok_or_else(|| format!("{name}: неизвестный dtype {}", t.dtype))?;
    let in_dim = *t.dims.first().ok_or_else(|| format!("{name}: пустые dims"))? as usize;
    let out_dim: usize = t.dims.iter().skip(1).product::<u64>() as usize;
    let out_dim = if out_dim == 0 { 1 } else { out_dim };
    let row_bytes = dtype
        .row_bytes(in_dim as u64)
        .ok_or_else(|| format!("{name}: размер строки не считается (dtype {})", dtype.name()))?;
    let abs_offset = g.data_offset + t.offset;
    Ok(Weight {
        name: name.to_string(),
        dtype,
        in_dim,
        out_dim,
        row_bytes: row_bytes as usize,
        abs_offset: abs_offset as usize,
    })
}

pub(crate) fn load_f32(g: &GgufFile, data: &[u8], name: &str) -> Result<Vec<f32>, String> {
    let t = find_tensor(g, name)?;
    let total: usize = t.numel() as usize;
    let nbytes = t
        .nbytes()
        .ok_or_else(|| format!("{name}: неизвестный размер"))? as usize;
    let start = (g.data_offset + t.offset) as usize;
    let mut out = vec![0f32; total];
    match t.dtype_enum() {
        Some(DType::F32) => copy_f32(&data[start..start + nbytes], &mut out),
        Some(DType::F16) => dequant_f16(&data[start..start + nbytes], &mut out),
        Some(DType::BF16) => dequant_bf16(&data[start..start + nbytes], &mut out),
        other => return Err(format!("{name}: ожидался f32/f16, а тут {other:?}")),
    }
    Ok(out)
}

/// Экспертный блок слоя (`qwen3moe`).
///
/// `gate`/`up` — `[d_model, d_ff_exp, n_expert]`, `down` — `[d_ff_exp, d_model,
/// n_expert]`; маршрутизатор `gate_inp` — `[d_model, n_expert]`.
#[derive(Debug, Clone)]
pub struct Moe {
    pub gate_inp: Weight,
    pub gate: Weight,
    pub up: Weight,
    pub down: Weight,
}

#[derive(Debug, Clone)]
pub struct LlamaLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wo: Weight,
    /// Плотная FFN (llama) — `None` у MoE-слоёв.
    pub w_gate: Option<Weight>,
    pub w_up: Option<Weight>,
    pub w_down: Option<Weight>,
    /// Эксперты (qwen3moe) — `None` у плотных слоёв.
    pub moe: Option<Moe>,
    /// Per-head RMS-нормы Qwen3 (длина `head_dim`).
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
}

pub struct LlamaModel {
    pub cfg: LlamaConfig,
    pub layers: Vec<LlamaLayer>,
    pub tok_embd: Weight,
    pub output: Weight,
    pub output_tied: bool,
    pub output_norm: Vec<f32>,
    /// Файл модели (обычно mmap): GEMV читает квантованные строки напрямую.
    data: ModelData,
    // KV-cache: [n_layers][ctx][n_kv_heads*d_head]
    k: Vec<f32>,
    v: Vec<f32>,
    pub pos: usize,
    /// Чем считаем GEMV: CPU-эталон или HIP (E4).
    backend: Box<dyn Backend>,
}

impl LlamaModel {
    /// Диапазоны байт тензоров экспертов (для `mlock`): три матрицы на слой.
    pub fn expert_ranges(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for l in &self.layers {
            if let Some(m) = &l.moe {
                for w in [&m.gate, &m.up, &m.down] {
                    out.push((w.abs_offset, w.nbytes()));
                }
            }
        }
        out
    }

    /// Все веса файла (плотная модель): один диапазон на всё отображение.
    pub fn all_ranges(&self) -> Vec<(usize, usize)> {
        vec![(0, self.data.len())]
    }

    /// Зафиксировать холодные эксперты в RAM (`mlock`).
    ///
    /// Возвращает честный отчёт: сколько просили, сколько удалось. Отказ
    /// (лимит `RLIMIT_MEMLOCK`) — не повод падать, но и не «успех».
    pub fn lock_experts(&self) -> crate::mlock::Report {
        let ranges = if self.cfg.is_moe() {
            self.expert_ranges()
        } else {
            Vec::new()
        };
        self.lock_ranges(&ranges)
    }

    /// Зафиксировать всё, что читается на каждом токене (для плотных моделей).
    pub fn lock_all(&self) -> crate::mlock::Report {
        let ranges = self.all_ranges();
        self.lock_ranges(&ranges)
    }

    fn lock_ranges(&self, ranges: &[(usize, usize)]) -> crate::mlock::Report {
        if ranges.is_empty() {
            return crate::mlock::Report::default();
        }
        // сначала просим ядро подтянуть страницы (асинхронно), потом фиксируем
        crate::mlock::willneed(self.data.as_ptr(), ranges);
        crate::mlock::lock_ranges(self.data.as_ptr(), ranges)
    }


    /// Загрузить модель на CPU-эталоне (поведение E3-г без изменений).
    pub fn load(path: &std::path::Path) -> Result<LlamaModel, String> {
        Self::load_with_backend(path, Box::new(CpuBackend::default()))
    }

    /// Загрузить модель на выбранном бэкенде.
    ///
    /// Совместимость проверяется сразу: если бэкенд не умеет формат хотя бы
    /// одного веса, возвращается ошибка с именем тензора — а не NaN на 30-й
    /// секунде генерации.
    pub fn load_with_backend(
        path: &std::path::Path,
        backend: Box<dyn Backend>,
    ) -> Result<LlamaModel, String> {
        let g = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let data = ModelData::open(path)?;
        Self::assemble(&g, data, backend)
    }

    pub fn from_gguf(g: &GgufFile, data: Vec<u8>) -> Result<LlamaModel, String> {
        Self::from_gguf_with_backend(g, data, Box::new(CpuBackend::default()))
    }

    pub fn from_gguf_with_backend(
        g: &GgufFile,
        data: Vec<u8>,
        backend: Box<dyn Backend>,
    ) -> Result<LlamaModel, String> {
        Self::assemble(g, ModelData::Owned(data), backend)
    }

    fn assemble(
        g: &GgufFile,
        data: ModelData,
        backend: Box<dyn Backend>,
    ) -> Result<LlamaModel, String> {
        // Сначала контракт: он проверяет **все** требования разом, поэтому
        // человек видит полный список проблем, а не по одной за перезапуск.
        if let Some(err) = crate::contract::check_with_backend(g, backend.as_ref()).model_error() {
            return Err(err);
        }
        let cfg = LlamaConfig::from_gguf(g)?;
        let has = |name: &str| g.tensors.iter().any(|t| t.name == name);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            // Раскладка важнее имени архитектуры: если метадата говорит «MoE»,
            // а тензоров экспертов нет (или наоборот), честнее отказать здесь,
            // чем получить NaN на первом токене.
            if cfg.is_moe() && !has(&p("ffn_gate_exps.weight")) {
                return Err(format!(
                    "слой {i}: метадата обещает {} экспертов, а тензоров `{}` нет — \
                     файл не от нашей раскладки",
                    cfg.n_expert,
                    p("ffn_gate_exps.weight")
                ));
            }
            if !cfg.is_moe() && has(&p("ffn_gate_exps.weight")) {
                return Err(format!(
                    "слой {i}: в файле есть эксперты (`{}`), но нет `expert_count` в \
                     метадате — формат не поддержан",
                    p("ffn_gate_exps.weight")
                ));
            }
            let moe = if cfg.is_moe() {
                Some(Moe {
                    gate_inp: load_weight(g, &p("ffn_gate_inp.weight"))?,
                    gate: load_weight(g, &p("ffn_gate_exps.weight"))?,
                    up: load_weight(g, &p("ffn_up_exps.weight"))?,
                    down: load_weight(g, &p("ffn_down_exps.weight"))?,
                })
            } else {
                None
            };
            let dense = |n: &str| -> Result<Option<Weight>, String> {
                Ok(if has(&p(n)) { Some(load_weight(g, &p(n))?) } else { None })
            };
            layers.push(LlamaLayer {
                attn_norm: load_f32(g, &data, &p("attn_norm.weight"))?,
                ffn_norm: load_f32(g, &data, &p("ffn_norm.weight"))?,
                wq: load_weight(g, &p("attn_q.weight"))?,
                wk: load_weight(g, &p("attn_k.weight"))?,
                wv: load_weight(g, &p("attn_v.weight"))?,
                wo: load_weight(g, &p("attn_output.weight"))?,
                w_gate: dense("ffn_gate.weight")?,
                w_up: dense("ffn_up.weight")?,
                w_down: dense("ffn_down.weight")?,
                moe,
                attn_q_norm: if cfg.qk_norm {
                    Some(load_f32(g, &data, &p("attn_q_norm.weight"))?)
                } else {
                    None
                },
                attn_k_norm: if cfg.qk_norm {
                    Some(load_f32(g, &data, &p("attn_k_norm.weight"))?)
                } else {
                    None
                },
            });
        }
        let tok_embd = load_weight(g, "token_embd.weight")?;
        let output = if g.tensors.iter().any(|t| t.name == "output.weight") {
            load_weight(g, "output.weight")?
        } else {
            tok_embd.clone()
        };
        let output_tied = output.name == tok_embd.name;
        let output_norm = load_f32(g, &data, "output_norm.weight")?;

        // Совместимость «бэкенд × форматы» — проверяем до первого токена.
        let all = layers
            .iter()
            .flat_map(|l| {
                let mut v: Vec<&Weight> = vec![&l.wq, &l.wk, &l.wv, &l.wo];
                v.extend(l.w_gate.iter().chain(&l.w_up).chain(&l.w_down));
                if let Some(m) = &l.moe {
                    v.extend([&m.gate_inp, &m.gate, &m.up, &m.down]);
                }
                v
            })
            .chain([&tok_embd, &output]);
        for w in all {
            if !backend.supports(w.dtype) {
                return Err(format!(
                    "бэкенд «{}» не умеет формат {} (тензор {}); запустите с --backend cpu",
                    backend.name(),
                    w.dtype.name(),
                    w.name
                ));
            }
        }

        let kv_len = cfg.n_layers * cfg.ctx * cfg.n_kv_heads * cfg.d_head();
        Ok(LlamaModel {
            backend,
            layers,
            tok_embd,
            output,
            output_tied,
            output_norm,
            k: vec![0.0; kv_len],
            v: vec![0.0; kv_len],
            pos: 0,
            cfg,
            data,
        })
    }

    pub fn vocab(&self) -> usize {
        self.cfg.n_vocab
    }

    /// Пересоздать KV-кэш под новый контекст (сбрасывает состояние).
    pub fn resize_cache(&mut self) {
        let len = self.cfg.n_layers * self.cfg.ctx * self.cfg.n_kv_heads * self.cfg.d_head();
        self.k = vec![0.0; len];
        self.v = vec![0.0; len];
        self.pos = 0;
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.k.iter_mut().for_each(|x| *x = 0.0);
        self.v.iter_mut().for_each(|x| *x = 0.0);
    }

    /// Имя бэкенда: `cpu` или `hip`.
    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Сколько байт весов сейчас в памяти устройства (CPU — 0).
    pub fn vram_used(&self) -> usize {
        self.backend.vram_used()
    }

    /// Сколько потоков считает GEMV (0 — GPU).
    pub fn threads(&self) -> usize {
        self.backend.threads()
    }

    /// Диагностика горячего пути бэкенда (для GPU — кэш/PCIe/время по фазам).
    pub fn backend_stats(&self) -> Option<String> {
        self.backend.stats_line()
    }

    /// В каком виде бэкенд подаёт активации (`"f32"` или `"q8_1"`): int8
    /// меняет точность Q4_K-GEMV, и это видно в `fulcrum bench`.
    pub fn activation_format(&self) -> &'static str {
        self.backend.activation_format()
    }

    /// y = W · x. Работу делает бэкенд; сюда ошибки попадать не должны
    /// (форматы проверены при загрузке), но если попали — честный NaN.
    fn gemv(&self, w: &Weight, x: &[f32], y: &mut [f32]) {
        let start = w.abs_offset;
        let rows = &self.data[start..start + w.nbytes()];
        let g = Gemv {
            name: &w.name,
            dtype: w.dtype,
            rows,
            row_bytes: w.row_bytes,
            n_out: w.out_dim,
            x,
        };
        if let Err(e) = self.backend.gemv(&g, y) {
            eprintln!("gemv: {e}");
            for v in y.iter_mut().take(w.out_dim) {
                *v = f32::NAN;
            }
        }
    }

    /// Задание на один GEMV для пакета (матрица + куда положить результат).
    fn job<'a>(&'a self, w: &'a Weight, x: &'a [f32], y: &'a mut [f32]) -> GemvJob<'a> {
        let start = w.abs_offset;
        let rows = &self.data[start..start + w.nbytes()];
        GemvJob::new(
            Gemv {
                name: &w.name,
                dtype: w.dtype,
                rows,
                row_bytes: w.row_bytes,
                n_out: w.out_dim,
                x,
            },
            y,
        )
    }

    /// Пакет GEMV: бэкенд вправе слить его в один запуск ядра (GPU так и делает).
    ///
    /// Ошибка не должна ронять токен: как и в [`Self::gemv`], в `y` уходит NaN —
    /// тогда это видно в логитах, а не превращается в тихо неверный текст.
    fn gemv_batch(&self, mut jobs: Vec<GemvJob<'_>>) {
        if let Err(e) = self.backend.gemv_many(&mut jobs) {
            eprintln!("gemv (пакет): {e}");
            for j in jobs.iter_mut() {
                let n = j.g.n_out.min(j.y.len());
                j.y[..n].iter_mut().for_each(|v| *v = f32::NAN);
            }
        }
    }

    /// Строка эмбеддингов токена.
    fn embed_row(&mut self, token: u32, out: &mut [f32]) {
        let start = self.tok_embd.abs_offset + token as usize * self.tok_embd.row_bytes;
        let row = &self.data[start..start + self.tok_embd.row_bytes];
        if dequant_row(self.tok_embd.dtype, row, out).is_err() {
            out.iter_mut().for_each(|v| *v = f32::NAN);
        }
    }

    /// Один токен в позиции `pos`: полный прямой проход, возвращает логиты.
    ///
    /// Плотный слой (llama): `rms → SwiGLU`. MoE-слой (qwen3moe): маршрутизатор
    /// `gate_inp` → softmax по всем экспертам → top-k → (нормировка весов) →
    /// SwiGLU по каждому выбранному эксперту → взвешенная сумма.
    pub fn forward(&mut self, token: u32, pos: usize) -> Vec<f32> {
        let cfg = self.cfg.clone();
        let d = cfg.d_model;
        let dh = cfg.d_head();
        let n_kv = cfg.n_kv_heads;
        let q_dim = cfg.n_heads * dh;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let mut x = vec![0f32; d];
        self.embed_row(token, &mut x);

        let mut h = vec![0f32; d];
        let mut q = vec![0f32; q_dim];
        let mut k = vec![0f32; n_kv * dh];
        let mut v = vec![0f32; n_kv * dh];
        let mut attn = vec![0f32; q_dim];
        let mut proj = vec![0f32; d];
        let mut scores = vec![0f32; pos + 1];
        let mut logits = vec![0f32; cfg.n_vocab];

        // плотная FFN
        let mut gate = vec![0f32; cfg.d_ff];
        let mut up = vec![0f32; cfg.d_ff];
        let mut act = vec![0f32; cfg.d_ff];
        // эксперты
        let mut e_probs = vec![0f32; cfg.n_expert];
        // Буферы пакета экспертов: свой на каждого выбранного эксперта, чтобы
        // gate/up и down всех экспертов уходили одним запуском ядра.
        let k_used = cfg.n_expert_used.max(1);
        let mut gate_e = vec![0f32; k_used * cfg.d_ff_exp];
        let mut up_e = vec![0f32; k_used * cfg.d_ff_exp];
        let mut act_e = vec![0f32; k_used * cfg.d_ff_exp];
        let mut down_e = vec![0f32; k_used * d];
        let mut moe_out = vec![0f32; d];
        let mut down = vec![0f32; d];

        for li in 0..cfg.n_layers {
            let layer = &self.layers[li];

            rms_norm(&x, &layer.attn_norm, cfg.eps, &mut h);
            // QKV читают один и тот же `h`: одним запуском вместо трёх.
            let hs: &[f32] = &h;
            self.gemv_batch(vec![
                self.job(&layer.wq, hs, &mut q),
                self.job(&layer.wk, hs, &mut k),
                self.job(&layer.wv, hs, &mut v),
            ]);

            // Qwen3: RMS-норма по каждой голове до RoPE (веса длиной head_dim)
            if let Some(w) = &layer.attn_q_norm {
                head_rms_norm(&mut q, w, cfg.n_heads, dh, cfg.eps);
            }
            if let Some(w) = &layer.attn_k_norm {
                head_rms_norm(&mut k, w, n_kv, dh, cfg.eps);
            }

            if cfg.rope_neox {
                rope_neox(&mut q, cfg.n_heads, dh, cfg.rope_dim, pos, cfg.rope_base);
                rope_neox(&mut k, n_kv, dh, cfg.rope_dim, pos, cfg.rope_base);
            } else {
                rope(&mut q, cfg.n_heads, dh, cfg.rope_dim, pos, cfg.rope_base);
                rope(&mut k, n_kv, dh, cfg.rope_dim, pos, cfg.rope_base);
            }

            // KV-cache: [n_layers][ctx][n_kv_heads*d_head]
            let base = li * cfg.ctx * n_kv * dh + pos * n_kv * dh;
            self.k[base..base + n_kv * dh].copy_from_slice(&k);
            self.v[base..base + n_kv * dh].copy_from_slice(&v);

            attn.iter_mut().for_each(|z| *z = 0.0);
            for head in 0..cfg.n_heads {
                let kvh = head / group;
                let qoff = head * dh;
                let scale = 1.0 / (dh as f32).sqrt();
                for t in 0..=pos {
                    let koff = li * cfg.ctx * n_kv * dh + t * n_kv * dh + kvh * dh;
                    let mut sacc = 0f32;
                    for i in 0..dh {
                        sacc += q[qoff + i] * self.k[koff + i];
                    }
                    scores[t] = sacc * scale;
                }
                softmax(&mut scores[..=pos]);
                for i in 0..dh {
                    let mut acc = 0f32;
                    for t in 0..=pos {
                        let voff = li * cfg.ctx * n_kv * dh + t * n_kv * dh + kvh * dh;
                        acc += scores[t] * self.v[voff + i];
                    }
                    attn[qoff + i] = acc;
                }
            }

            self.gemv(&layer.wo, &attn, &mut proj);
            for i in 0..d {
                x[i] += proj[i];
            }

            rms_norm(&x, &layer.ffn_norm, cfg.eps, &mut h);

            if let Some(m) = &layer.moe {
                // маршрутизатор: вероятности по всем экспертам
                self.gemv(&m.gate_inp, &h, &mut e_probs);
                softmax(&mut e_probs);
                let (idx, wts) = top_k(
                    &e_probs,
                    cfg.n_expert_used,
                    cfg.expert_norm,
                    cfg.expert_scale,
                );
                moe_out.iter_mut().for_each(|z| *z = 0.0);
                let dfe = cfg.d_ff_exp;
                let k = idx.len();
                for v in gate_e.iter_mut().chain(up_e.iter_mut()).chain(act_e.iter_mut()) {
                    v.clone_from(&0.0);
                }
                // Виды матриц экспертов на этот слой: `expert()` отдаёт
                // `Weight` по значению, а пакету нужны живущие ссылки.
                let wg: Vec<Weight> = idx.iter().map(|&e| m.gate.expert(e, cfg.n_expert)).collect();
                let wu: Vec<Weight> = idx.iter().map(|&e| m.up.expert(e, cfg.n_expert)).collect();
                let wd: Vec<Weight> = idx.iter().map(|&e| m.down.expert(e, cfg.n_expert)).collect();

                // gate/up всех выбранных экспертов: один запуск, `x` у всех — `h`.
                {
                    let hs: &[f32] = &h;
                    let mut jobs = Vec::with_capacity(2 * k);
                    for ((i, gy), uy) in gate_e.chunks_mut(dfe).enumerate().zip(up_e.chunks_mut(dfe)) {
                        jobs.push(self.job(&wg[i], hs, gy));
                        jobs.push(self.job(&wu[i], hs, uy));
                    }
                    self.gemv_batch(jobs);
                }
                // SwiGLU по каждому эксперту (на хосте, как и раньше).
                for i in 0..k {
                    for j in 0..dfe {
                        let g = gate_e[i * dfe + j];
                        act_e[i * dfe + j] = (g / (1.0 + (-g).exp())) * up_e[i * dfe + j];
                    }
                }
                // down: у каждого эксперта свой `x` (его активация) — один запуск.
                {
                    let act: &[f32] = &act_e;
                    let mut jobs = Vec::with_capacity(k);
                    for (i, dy) in down_e.chunks_mut(d).enumerate() {
                        jobs.push(self.job(&wd[i], &act[i * dfe..(i + 1) * dfe], dy));
                    }
                    self.gemv_batch(jobs);
                }
                for (i, (_, &wt)) in idx.iter().zip(wts.iter()).enumerate() {
                    for j in 0..d {
                        moe_out[j] += wt * down_e[i * d + j];
                    }
                }
                for i in 0..d {
                    x[i] += moe_out[i];
                }
            } else if let (Some(wg), Some(wu), Some(wd)) =
                (&layer.w_gate, &layer.w_up, &layer.w_down)
            {
                {
                    let hs: &[f32] = &h;
                    self.gemv_batch(vec![self.job(wg, hs, &mut gate), self.job(wu, hs, &mut up)]);
                }
                for i in 0..cfg.d_ff {
                    let g = gate[i];
                    act[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                self.gemv(wd, &act, &mut down);
                for i in 0..d {
                    x[i] += down[i];
                }
            }
        }

        rms_norm(&x, &self.output_norm, cfg.eps, &mut h);
        self.gemv(&self.output, &h, &mut logits);
        self.pos = pos + 1;
        logits
    }

    /// Маршрутизация MoE-слоя: какие эксперты выбраны и с какими весами.
    ///
    /// Нужно для диагностики (`--backend cpu` на реальной модели): видно, что
    /// маршрутизатор живой и насколько «размазаны» веса. `None` — слой плотный.
    pub fn route(&self, layer: usize, h: &[f32]) -> Option<(Vec<usize>, Vec<f32>)> {
        let m = self.layers.get(layer)?.moe.as_ref()?;
        let mut p = vec![0f32; self.cfg.n_expert];
        self.gemv(&m.gate_inp, h, &mut p);
        softmax(&mut p);
        Some(top_k(&p, self.cfg.n_expert_used, self.cfg.expert_norm, self.cfg.expert_scale))
    }

    /// Полный прогон промпта (без сэмплинга) — логиты последнего токена.
    pub fn eval_tokens(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.reset();
        let mut logits = Vec::new();
        for (i, &t) in tokens.iter().enumerate() {
            logits = self.forward(t, i);
        }
        logits
    }
}

/// top-k по вероятностям маршрутизатора: индексы и веса.
///
/// Порядок как в llama.cpp (`build_moe_ffn`, `norm_w = true` у qwen3moe):
/// softmax уже сделан, выбираем k максимумов, нормируем их на сумму
/// (с защитой от нуля) и умножаем на `expert_weights_scale`.
fn top_k(p: &[f32], k: usize, norm: bool, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k.clamp(1, p.len()));
    let mut w: Vec<f32> = idx.iter().map(|&i| p[i]).collect();
    if norm {
        let sum = w.iter().sum::<f32>().max(6.103_515_625e-5);
        for v in w.iter_mut() {
            *v /= sum;
        }
    }
    if scale != 0.0 && scale != 1.0 {
        for v in w.iter_mut() {
            *v *= scale;
        }
    }
    (idx, w)
}

/// RMS-норма по каждой голове отдельно (Qwen3 `attn_q_norm`/`attn_k_norm`).
pub(crate) fn head_rms_norm(x: &mut [f32], w: &[f32], n_heads: usize, dh: usize, eps: f32) {
    for hh in 0..n_heads {
        let off = hh * dh;
        let mut ss = 0f32;
        for i in 0..dh {
            ss += x[off + i] * x[off + i];
        }
        let sc = 1.0 / (ss / dh as f32 + eps).sqrt();
        for i in 0..dh {
            x[off + i] = x[off + i] * sc * w[i.min(w.len().saturating_sub(1))];
        }
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

/// Llama-RoPE: соседние пары (2i, 2i+1) внутри головы —
/// `GGML_ROPE_TYPE_NORMAL`, `rotate_pairs(n_dims, 1, ...)` в llama.cpp.
fn rope(x: &mut [f32], n_heads: usize, dh: usize, rope_dim: usize, pos: usize, base: f32) {
    for h in 0..n_heads {
        let off = h * dh;
        let mut theta = pos as f32;
        let theta_scale = base.powf(-2.0 / rope_dim as f32);
        let mut i = 0;
        while i + 1 < rope_dim {
            let (s, c) = theta.sin_cos();
            let a = x[off + i];
            let b = x[off + i + 1];
            x[off + i] = a * c - b * s;
            x[off + i + 1] = a * s + b * c;
            theta *= theta_scale;
            i += 2;
        }
    }
}

/// NeoX-RoPE (`GGML_ROPE_TYPE_NEOX`) — пары `(i, i + rope_dim/2)`.
///
/// Именно его используют Qwen2/Qwen3/Qwen3.5 (llama.cpp:
/// `llama_model_rope_type` → `LLAMA_ROPE_TYPE_NEOX` для qwen-семейства).
/// Разница с `rope()` не косметическая: если повернуть не те пары, модель
/// выдаёт связный, но неверный текст — это трудно заметить на глаз.
pub(crate) fn rope_neox(x: &mut [f32], n_heads: usize, dh: usize, rope_dim: usize, pos: usize, base: f32) {
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let off = h * dh;
        let mut theta = pos as f32;
        let theta_scale = base.powf(-2.0 / rope_dim as f32);
        for i in 0..half {
            let (s, c) = theta.sin_cos();
            let a = x[off + i];
            let b = x[off + i + half];
            x[off + i] = a * c - b * s;
            x[off + i + half] = a * s + b * c;
            theta *= theta_scale;
        }
    }
}

#[cfg(test)]
mod rope_style_tests {
    use super::*;

    /// NeoX поворачивает пары (i, i+n/2), NORMAL — соседние (2i, 2i+1).
    /// Проверяем на векторе с одной ненулевой компонентой: NeoX размазывает
    /// её по второй половине, NORMAL — по соседу.
    #[test]
    fn neox_and_normal_rotate_different_pairs() {
        let mut neox = vec![0f32; 8];
        neox[0] = 1.0;
        rope_neox(&mut neox, 1, 8, 8, 1, 10000.0);
        assert!(neox[0].abs() < 1.0 - 1e-6, "первая компонента должна повернуться");
        assert!(neox[4].abs() > 0.1, "NeoX пишет во вторую половину: {:?}", neox);
        assert!(neox[1].abs() < 1e-6 && neox[2].abs() < 1e-6);

        let mut normal = vec![0f32; 8];
        normal[0] = 1.0;
        rope(&mut normal, 1, 8, 8, 1, 10000.0);
        assert!(normal[1].abs() > 0.1, "NORMAL пишет в соседнюю: {:?}", normal);
        assert!(normal[4].abs() < 1e-6);
    }

    /// Частичный RoPE (rope_dim < head_dim) не трогает хвост головы — у
    /// Qwen3.5 это 64 из 256.
    #[test]
    fn partial_rope_leaves_the_tail_alone() {
        let mut x = vec![0f32; 8];
        x[0] = 1.0;
        x[7] = 5.0;
        rope_neox(&mut x, 1, 8, 4, 3, 10000.0);
        assert_eq!(x[7], 5.0, "хвост за пределами rope_dim не трогаем");
        assert_eq!(x[6], 0.0);
    }
}

fn softmax(xs: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in xs.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0f32;
    for v in xs.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in xs.iter_mut() {
            *v /= sum;
        }
    }
}

/// Greedy: индекс максимума (первый при равенстве).
pub fn argmax(xs: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

/// Сэмплинг по температуре + top-k (детерминированный LCG).
pub fn sample(logits: &[f32], temp: f32, top_k: usize, seed: &mut u64) -> u32 {
    if temp <= 0.0 {
        return argmax(logits);
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(top_k.max(1).min(idx.len()));

    let max = logits[idx[0]];
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - max) / temp).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let r = ((*seed >> 40) as f32) / (1u64 << 24) as f32;

    let mut acc = 0f32;
    for (k, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return idx[k] as u32;
        }
    }
    idx[idx.len() - 1] as u32
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn top_k_picks_max_and_normalizes() {
        let p = [0.1f32, 0.5, 0.25, 0.15];
        let (idx, w) = top_k(&p, 2, true, 1.0);
        assert_eq!(idx, vec![1, 2], "два самых вероятных эксперта");
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "нормировка: {sum}");
        assert!(w[0] > w[1]);
    }

    #[test]
    fn top_k_scales_when_norm_disabled() {
        // без нормировки веса — сами вероятности, умноженные на scale
        let p = [0.1f32, 0.5, 0.25, 0.15];
        let (idx, w) = top_k(&p, 2, false, 2.5);
        assert_eq!(idx, vec![1, 2]);
        assert!((w[0] - 0.5 * 2.5).abs() < 1e-6, "{w:?}");
        assert!((w[1] - 0.25 * 2.5).abs() < 1e-6, "{w:?}");
    }

    #[test]
    fn top_k_clamps_to_expert_count() {
        let (idx, w) = top_k(&[1.0, 0.0], 8, true, 1.0);
        assert_eq!(idx.len(), 2);
        assert_eq!(w.len(), 2);
    }

    /// Qwen3 нормирует каждую голову отдельно — вес длиной head_dim,
    /// а не d_model, поэтому обычный rms_norm тут не подходит.
    #[test]
    fn head_rms_norm_is_per_head() {
        let dh = 4;
        let mut x = vec![3.0f32, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0];
        let w = [1.0f32; 4];
        head_rms_norm(&mut x, &w, 2, dh, 0.0);
        // каждая голова делится на свой RMS: 3/3 = 1, 1/1 = 1
        for v in &x {
            assert!((v - 1.0).abs() < 1e-5, "{x:?}");
        }
        // и веса применяются по индексу внутри головы
        let w2 = [2.0f32, 1.0, 1.0, 1.0];
        let mut y = vec![1.0f32; 8];
        head_rms_norm(&mut y, &w2, 2, dh, 0.0);
        assert!((y[0] - 2.0).abs() < 1e-5 && (y[1] - 1.0).abs() < 1e-5);
        assert!((y[4] - 2.0).abs() < 1e-5, "вторая голова тоже: {:?}", &y[4..]);
    }

    /// Срез эксперта — сдвиг на `out_dim / n_expert` строк: у down-матрицы это
    /// d_model, а не ширина FFN (из-за путаницы когда-то читался мусор).
    #[test]
    fn expert_slice_uses_rows_per_expert() {
        let w = Weight {
            name: "ffn_down_exps".into(),
            dtype: DType::F32,
            in_dim: 256,
            out_dim: 768, // 3 эксперта × d_model 256
            row_bytes: 1024,
            abs_offset: 5000,
        };
        let e = w.expert(1, 3);
        assert_eq!(e.out_dim, 256);
        assert_eq!(e.abs_offset, 5000 + 256 * 1024);
        assert_eq!(e.nbytes(), 256 * 1024);
        let e2 = w.expert(2, 3);
        assert_eq!(e2.abs_offset, 5000 + 2 * 256 * 1024);
    }
}
