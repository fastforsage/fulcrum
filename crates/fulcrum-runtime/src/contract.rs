//! Контракт модели: что нашему графу нужно от GGUF-файла — и чего в нём нет.
//!
//! Зачем отдельный модуль. `LlamaConfig::from_gguf` падал на **первом** же
//! отсутствующем ключе («нет embedding_length»), по одной строке за попытку:
//! человек правил файл, запускал снова, получал следующую строку. На 30-гиговом
//! файле и медленном диске это издевательство. Здесь требования собраны в один
//! список, проверяются разом, и в ответ попадает всё, что мешает загрузке.
//!
//! Три состояния параметра:
//!
//! * [`State::Present`] — в файле есть;
//! * [`State::Default`] — в файле нет, но у нас есть разумное значение
//!   (`context_length` → 2048); грузимся, но об этом честно пишем в лог;
//! * [`State::Missing`] — нет, и подставить нечего: загрузка невозможна.
//!
//! Тензоры проверяются по той же логике «нужен / есть»; форматы, которые мы не
//! умеем деквантовать, попадают в отдельный список — это отказ, но другой
//! природы (файл правильный, просто не наш формат).

use std::path::Path;

use fulcrum_gguf::{GgufFile, Value};

/// Тензоры, которые нужны нашему графу в каждом слое (без префикса `blk.N.`).
pub const LAYER_TENSORS: &[&str] = &[
    "attn_norm.weight",
    "ffn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
];
/// Плотная FFN (llama/mistral/qwen2 — не-MoE).
pub const DENSE_FFN: &[&str] = &["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];
/// Эксперты (qwen3moe/mixtral): FFN целиком в трёх тензорах-стеках.
pub const MOE_FFN: &[&str] = &[
    "ffn_gate_inp.weight",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
];

/// Кто именно требует параметр.
///
/// Разделение важнее, чем кажется: `LlamaModel` словарь не читает, поэтому
/// файл без `tokenizer.*` — нормальный чекпоинт для `logits`/`ppl` на готовых
/// токенах, и отказывать в загрузке графа из-за него нельзя. А `generate`
/// без словаря работать не будет — там проверка полная.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Нужно графу (формы, слои, головы) — блокирует `LlamaModel::load`.
    Graph,
    /// Нужно токенизатору — блокирует генерацию, но не загрузку весов.
    Tokenizer,
}

/// Состояние одного требования.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// Есть в файле.
    Present,
    /// Нет, но подставляем значение по умолчанию — грузимся с оговоркой.
    Default,
    /// Нет и подставить нечего — загрузка невозможна.
    Missing,
}

impl State {
    /// Машинное имя для JSON (`present`/`default`/`missing`).
    pub fn code(&self) -> &'static str {
        match self {
            State::Present => "present",
            State::Default => "default",
            State::Missing => "missing",
        }
    }

    /// Человеческое имя для текстового вывода.
    pub fn name(&self) -> &'static str {
        match self {
            State::Present => "есть",
            State::Default => "по умолчанию",
            State::Missing => "НЕТ",
        }
    }
}

/// Один параметр метаданных и его судьба.
#[derive(Debug, Clone)]
pub struct Param {
    /// Полный ключ, как он лежит в GGUF (`qwen3.attention.head_count`).
    pub key: String,
    /// Что это по-человечески.
    pub what: &'static str,
    /// Зачем нам это (что сломается без него) + что делать, если его нет.
    pub why: String,
    pub state: State,
    /// Значение, которое подставим (для `State::Default`).
    pub used: Option<String>,
    /// Кому это нужно: графу или словарю.
    pub stage: Stage,
}

/// Требуемый тензор и его наличие.
#[derive(Debug, Clone)]
pub struct TensorNeed {
    pub name: String,
    pub present: bool,
}

/// Отчёт «подходит ли файл нашему графу».
#[derive(Debug, Clone, Default)]
pub struct Contract {
    /// `general.architecture` (в нижнем регистре, как в файле).
    pub arch: Option<String>,
    pub params: Vec<Param>,
    pub tensors: Vec<TensorNeed>,
    /// Тензоры в форматах, которые мы не деквантуем.
    pub bad_quants: Vec<String>,
    /// Лишние тензоры (MTP-головы, vision) — не мешают, но в лог попадают.
    pub extra: Vec<String>,
    /// Замечания, которые не мешают загрузке (незнакомая архитектура и т.п.).
    pub notes: Vec<String>,
    /// Причина отказа, которая не сводится к «нет ключа»: чужая архитектура,
    /// битая шапка. Печатается как есть, без «нет такого-то ключа».
    pub blocker: Option<String>,
    /// Бэкенд, под который считаны форматы (`cpu` — умолчание `check`).
    pub backend: Option<&'static str>,
}

impl Contract {
    /// Грузится ли файл: нет ни одного `Missing` и ни одного чужого формата.
    pub fn ok(&self) -> bool {
        self.blocker.is_none()
            && self.missing().is_empty()
            && self.missing_tensors().is_empty()
            && self.bad_quants.is_empty()
    }

    /// Годится ли файл, чтобы **загрузить веса** (словарь не в счёт).
    pub fn model_ok(&self) -> bool {
        self.blocker.is_none()
            && self.missing_in(Stage::Graph).is_empty()
            && self.missing_tensors().is_empty()
            && self.bad_quants.is_empty()
    }

    pub fn params_in(&self, state: State) -> Vec<&Param> {
        self.params.iter().filter(|p| p.state == state).collect()
    }

    pub fn missing(&self) -> Vec<&Param> {
        self.params_in(State::Missing)
    }

    /// Чего не хватает для одной стадии.
    pub fn missing_in(&self, stage: Stage) -> Vec<&Param> {
        self.missing().into_iter().filter(|p| p.stage == stage).collect()
    }

    pub fn defaulted(&self) -> Vec<&Param> {
        self.params_in(State::Default)
    }

    pub fn missing_tensors(&self) -> Vec<&str> {
        self.tensors
            .iter()
            .filter(|t| !t.present)
            .map(|t| t.name.as_str())
            .collect()
    }

    /// Имя архитектуры для сообщений (`?` — если ключа нет вовсе).
    pub fn arch_name(&self) -> &str {
        self.arch.as_deref().unwrap_or("?")
    }

    /// Готовая ошибка загрузки: **все** препятствия сразу, а не по одному.
    ///
    /// `None` — грузиться можно (оговорки сюда не входят: они в [`Self::log_lines`]).
    pub fn error(&self) -> Option<String> {
        let missing = self.missing();
        let tensors = self.missing_tensors();
        if !self.ok() && missing.is_empty() && tensors.is_empty() && self.bad_quants.is_empty() {
            // остаётся только blocker
            return Some(format!(
                "файл не подходит движку: {}.",
                self.blocker.as_deref().unwrap_or("причина неизвестна")
            ));
        }
        if self.ok() {
            return None;
        }
        let mut out = String::new();
        out.push_str(&format!(
            "файл не подходит движку: архитектура «{}»",
            self.arch_name()
        ));
        let mut parts: Vec<String> = Vec::new();
        if !missing.is_empty() {
            parts.push(format!("параметров нет: {}", missing.len()));
        }
        if !tensors.is_empty() {
            parts.push(format!("тензоров нет: {}", tensors.len()));
        }
        if !self.bad_quants.is_empty() {
            parts.push(format!(
                "форматов не умеем деквантовать: {}",
                self.bad_quants.len()
            ));
        }
        out.push_str(&format!(" ({}).", parts.join(", ")));
        for p in missing {
            out.push_str(&format!(
                "\n  · нет {} — {}; {}",
                p.key, p.what, p.why
            ));
        }
        for t in tensors.iter().take(8) {
            out.push_str(&format!("\n  · нет тензора {t}"));
        }
        if tensors.len() > 8 {
            out.push_str(&format!(
                "\n  · … и ещё {} тензор(ов)",
                tensors.len() - 8
            ));
        }
        for q in self.bad_quants.iter().take(5) {
            out.push_str(&format!(
                "\n  · формат не поддержан: {q} — движок читает: {}",
                fulcrum_kernels::quant::supported_list()
            ));
        }
        if self.bad_quants.len() > 5 {
            out.push_str(&format!(
                "\n  · … и ещё {} тензор(ов) в неподдержанном формате",
                self.bad_quants.len() - 5
            ));
        }
        if !self.bad_quants.is_empty() {
            if let Some(b) = self.backend {
                if b != "cpu" {
                    out.push_str(&format!(
                        "\n  бэкенд «{b}» этот формат не умеет; запустите с --backend cpu \
                         (он умеет больше) или переконвертируйте модель"
                    ));
                }
            }
        }
        out.push_str(
            "\nчем подменить: `fulcrum inspect <файл> --tensors --metadata` показывает \
             всё, что в файле есть; `fulcrum inspect <файл> --check` — что именно не так.",
        );
        Some(out)
    }

    /// Ошибка загрузки весов: только то, что мешает `LlamaModel` (словарь не в счёт).
    pub fn model_error(&self) -> Option<String> {
        if self.model_ok() {
            return None;
        }
        let mut c = self.clone();
        c.params.retain(|p| p.stage == Stage::Graph);
        c.error()
    }

    /// Строки для журнала: одна сводка + всё, что подставили по умолчанию.
    ///
    /// При отказе строк будет больше — по одной на препятствие: в журнале
    /// сервера это читается глазами, без разбора одного длинного абзаца.
    pub fn log_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(e) = self.error() {
            out.push("контракт модели: не подходит".to_string());
            if let Some(b) = &self.blocker {
                out.push(format!("  {b}"));
                return out;
            }
            for line in e.lines().skip(1) {
                // первая строка — сводка «файл не подходит движку: …», она уже сказана
                out.push(format!("  {}", line.trim_start_matches("  ")));
            }
            return out;
        }
        let defaults: Vec<String> = self
            .defaulted()
            .iter()
            .map(|p| format!("{}={}", short_key(&p.key), p.used.as_deref().unwrap_or("?")))
            .collect();
        let present = self.params_in(State::Present).len();
        let mut line = format!(
            "контракт модели: архитектура «{}», параметров на месте {}/{}, тензоров {}/{}",
            self.arch_name(),
            present,
            self.params.len(),
            self.tensors.iter().filter(|t| t.present).count(),
            self.tensors.len()
        );
        if !defaults.is_empty() {
            line.push_str(&format!("; по умолчанию: {}", defaults.join(", ")));
        }
        out.push(line);
        for n in &self.notes {
            out.push(format!("  замечание: {n}"));
        }
        if !self.extra.is_empty() {
            out.push(format!(
                "  лишних тензоров: {} (MTP-головы/vision нам не нужны — пропускаем)",
                self.extra.len()
            ));
        }
        out
    }

    /// Короткая сводка одной строкой (для `inspect --check`, `doctor`).
    pub fn summary(&self) -> String {
        if let Some(e) = self.error() {
            return e.lines().next().unwrap_or_default().to_string();
        }
        let d = self.defaulted().len();
        if d == 0 {
            format!(
                "архитектура «{}»: {} параметров и {} тензоров на месте, подстановок нет",
                self.arch_name(),
                self.params.len(),
                self.tensors.len()
            )
        } else {
            format!(
                "архитектура «{}»: {} параметров и {} тензоров на месте, {} по умолчанию",
                self.arch_name(),
                self.params.len(),
                self.tensors.len(),
                d
            )
        }
    }
}

fn short_key(key: &str) -> &str {
    // «qwen3.attention.head_count_kv» → «attention.head_count_kv»
    match key.split_once('.') {
        Some((_, rest)) if !rest.is_empty() => rest,
        _ => key,
    }
}

fn num(g: &GgufFile, key: &str) -> Option<u64> {
    match g.metadata.get(key) {
        Some(Value::U8(v)) => Some(*v as u64),
        Some(Value::U16(v)) => Some(*v as u64),
        Some(Value::U32(v)) => Some(*v as u64),
        Some(Value::U64(v)) => Some(*v),
        Some(Value::I8(v)) if *v > 0 => Some(*v as u64),
        Some(Value::I16(v)) if *v > 0 => Some(*v as u64),
        Some(Value::I32(v)) if *v > 0 => Some(*v as u64),
        Some(Value::I64(v)) if *v > 0 => Some(*v as u64),
        _ => None,
    }
}

fn flt(g: &GgufFile, key: &str) -> Option<f32> {
    match g.metadata.get(key) {
        Some(Value::F32(v)) => Some(*v),
        Some(Value::F64(v)) => Some(*v as f32),
        _ => None,
    }
}

fn has_key(g: &GgufFile, key: &str) -> bool {
    g.metadata.contains_key(key)
}

/// Проверить шапку файла: ничего не загружая, посчитать контракт.
///
/// Веса не читаются — только таблица метаданных/тензоров, поэтому 30-гиговый
/// файл проверяется мгновенно.
pub fn check(g: &GgufFile) -> Contract {
    scan(g, &crate::backend::dequant_supported, None)
}

/// То же, но под конкретный бэкенд: у GPU набор форматов другой, и сообщение
/// об отказе должно советовать `--backend cpu`, только если он и правда поможет.
pub fn check_with_backend(g: &GgufFile, backend: &dyn crate::backend::Backend) -> Contract {
    scan(g, &|dt| backend.supports(dt), Some(backend.name()))
}

fn scan(
    g: &GgufFile,
    supports: &dyn Fn(fulcrum_gguf::DType) -> bool,
    backend: Option<&'static str>,
) -> Contract {
    let mut c = Contract {
        backend,
        ..Contract::default()
    };
    let arch = g
        .str_meta("general.architecture")
        .unwrap_or("")
        .to_string();
    c.arch = if arch.is_empty() { None } else { Some(arch.clone()) };
    let k = |name: &str| format!("{arch}.{name}");
    let names: std::collections::HashSet<&str> =
        g.tensors.iter().map(|t| t.name.as_str()).collect();
    // MoE определяем по двум признакам сразу: тензоры `_exps` в файле **или**
    // `expert_count` в метадате. Только по тензорам нельзя: файл, где эксперты
    // потерялись, выглядел бы «плотной моделью без ffn_gate/up/down», и человек
    // читал бы про отсутствующую плотную FFN вместо отсутствующих экспертов.
    let has_experts = names.iter().any(|n| n.ends_with("ffn_gate_exps.weight"))
        || num(g, &format!("{arch}.expert_count")).unwrap_or(0) > 0;

    // --- сам корень: без архитектуры нечего проверять дальше ---
    if arch.is_empty() {
        c.params.push(param_absent(
            "general.architecture".to_string(),
            "имя архитектуры",
            "по нему строятся имена всех остальных ключей",
            "например `llama`, `qwen3`, `qwen3moe`",
        ));
        return c;
    }

    // --- чужие графы отвергаем сразу и по делу ---
    if let Some(why) = crate::llama::unsupported_arch(&arch) {
        c.blocker = Some(format!(
            "архитектура «{arch}» не поддерживается: {why}. Читаем: {}",
            crate::llama::supported_archs_list()
        ));
        return c;
    }
    if let Some(note) = crate::llama::arch_note(&arch) {
        c.notes.push(note);
    }

    // --- обязательные числа ---
    // (ключ, что это, зачем, что делать)
    let required: &[(&str, &str, &str)] = &[
        (
            "block_count",
            "число слоёв (n_layers)",
            "по нему строится стек слоёв и обход весов",
        ),
        (
            "embedding_length",
            "размерность модели (d_model)",
            "без неё не определить формы тензоров",
        ),
        (
            "attention.head_count",
            "число голов внимания (n_heads)",
            "длина головы = d_model / n_heads",
        ),
    ];
    for (suffix, what, why) in required {
        let key = k(suffix);
        match num(g, &key) {
            Some(v) if v > 0 => c.params.push(param_present(key, what, why)),
            _ => c.params.push(param_absent(
                key,
                what,
                why,
                "ключ есть в любом настоящем GGUF; в синтетическом — допишите",
            )),
        }
    }

    // --- FFN: у плотной модели длина обязательна, у MoE — своя длина эксперта ---
    if has_experts {
        for (suffix, what, why) in [
            (
                "expert_count",
                "число экспертов в слое",
                "в файле есть `ffn_*_exps.weight`, но не сказано, сколько их",
            ),
            (
                "expert_used_count",
                "сколько экспертов на токен (top-k)",
                "ядро роутинга без этого не выбрать",
            ),
            (
                "expert_feed_forward_length",
                "ширина эксперта (d_ff эксперта)",
                "формы тензоров экспертов",
            ),
        ] {
            let key = k(suffix);
            match num(g, &key) {
                Some(v) if v > 0 => c.params.push(param_present(key, what, why)),
                _ => c.params.push(param_absent(
                    key,
                    what,
                    why,
                    "для MoE эти три ключа обязательны",
                )),
            }
        }
        // у MoE плотной FFN может не быть — тогда feed_forward_length не требуем
        if has_key(g, &k("feed_forward_length")) {
            c.params.push(param_present(
                k("feed_forward_length"),
                "ширина плотной FFN",
                "общая часть слоя",
            ));
        }
    } else {
        let key = k("feed_forward_length");
        match num(g, &key) {
            Some(v) if v > 0 => c.params.push(param_present(key, "ширина FFN", "формы ffn_*")),
            _ => c.params.push(param_absent(
                key,
                "ширина FFN (d_ff)",
                "формы тензоров ffn_gate/up/down",
                "у плотных моделей ключ есть всегда",
            )),
        }
    }

    // --- параметры с разумным умолчанием: грузимся, но пишем в лог ---
    let d_model = num(g, &k("embedding_length")).unwrap_or(0);
    let n_heads = num(g, &k("attention.head_count")).unwrap_or(0).max(1);
    let head_dim = if d_model > 0 { d_model / n_heads } else { 0 };

    let defaults: &[(&str, &str, &str, String)] = &[
        (
            "attention.head_count_kv",
            "число KV-голов",
            "считаем MHA (KV-голов столько же, сколько обычных)",
            n_heads.to_string(),
        ),
        (
            "context_length",
            "длина контекста",
            "при обучении она была больше, но KV-кэш на большее не рассчитан",
            "2048".to_string(),
        ),
        (
            "attention.layer_norm_rms_epsilon",
            "эпсилон RMS-нормы",
            "у llama-семейства он одинаковый",
            "1e-5".to_string(),
        ),
        (
            "rope.freq_base",
            "база RoPE",
            "стандартная для llama-семейства (у длинноконтекстных бывает 1e6)",
            "10000".to_string(),
        ),
        (
            "rope.dimension_count",
            "сколько измерений крутит RoPE",
            "по умолчанию — вся голова",
            head_dim.to_string(),
        ),
    ];
    for (suffix, what, why, def) in defaults {
        let key = k(suffix);
        if num(g, &key).is_some() || flt(g, &key).is_some() {
            c.params.push(param_present(key, what, why));
        } else {
            c.params.push(Param {
                key,
                what,
                why: why.to_string(),
                state: State::Default,
                used: Some(def.clone()),
                stage: Stage::Graph,
            });
        }
    }
    if has_experts {
        let key = k("expert_weights_scale");
        if flt(g, &key).is_some() {
            c.params.push(param_present(key, "масштаб весов экспертов", "qwen3moe"));
        } else {
            c.params.push(Param {
                key,
                what: "масштаб весов экспертов",
                why: "у Qwen3-MoE он равен 1.0 — так и считаем".to_string(),
                state: State::Default,
                used: Some("1.0".to_string()),
                stage: Stage::Graph,
            });
        }
    }

    // --- словарь: без него движок не соберёт даже промпт ---
    // llama.cpp пишет `tokenizer.ggml.model` (llama/gpt2), старые конвертеры —
    // `tokenizer.ggml.type`; смотрим оба, как и самий токенизатор.
    let tok_model = g
        .str_meta("tokenizer.ggml.type")
        .or_else(|| g.str_meta("tokenizer.ggml.model"));
    match tok_model {
        Some(m) => {
            let know = matches!(m, "llama" | "spm" | "sentencepiece" | "gpt2" | "bpe");
            if know {
                let mut p = param_present(
                    "tokenizer.ggml.model".to_string(),
                    "вид словаря",
                    "spm (SentencePiece, в файле `llama`) или bpe (GPT-2/Qwen)",
                );
                p.stage = Stage::Tokenizer;
                c.params.push(p);
            } else {
                c.notes.push(format!(
                    "словарь «{m}» незнаком: поддержаны spm и bpe — скорее всего файл не загрузится"
                ));
            }
        }
        None => {
            let mut p = param_absent(
                "tokenizer.ggml.model".to_string(),
                "вид словаря",
                "по нему выбирается разбор слов (spm или bpe)",
                "llama.cpp пишет этот ключ всегда; без него токенизатор не собрать",
            );
            p.stage = Stage::Tokenizer;
            c.params.push(p);
        }
    }
    if !has_key(g, "tokenizer.ggml.tokens") {
        let mut p = param_absent(
            "tokenizer.ggml.tokens".to_string(),
            "таблица токенов",
            "промпт не во что превращать",
            "положите в файл словарь (`--vocab` в конвертере llama.cpp)",
        );
        p.stage = Stage::Tokenizer;
        c.params.push(p);
    }

    // --- тензоры ---
    // У гибрида qwen3.5 другая раскладка: в линейных слоях `attn_qkv`/`ssm_*`,
    // в полных — `attn_q` с воротми, в хвосте MTP. Список плотной модели к
    // нему неприменим, поэтому спрашиваем гибридную проверку — она и говорит,
    // чего не хватает (список один, в `llama.rs`).
    let hybrid = crate::model::AnyModel::is_hybrid_arch(&arch);
    if hybrid {
        let rep = crate::llama::check_layout(g);
        for name in &rep.missing {
            c.tensors.push(TensorNeed { present: false, name: name.clone() });
        }
        for b in &rep.bad_quants {
            c.bad_quants.push(b.clone());
        }
        if let Some(note) = &rep.note {
            c.notes.push(note.clone());
        }
    }
    let need: Vec<String> = if hybrid {
        Vec::new()
    } else {
        let mut v: Vec<String> = vec!["token_embd.weight".to_string()];
        let is_moe = has_experts;
        let per_layer: Vec<&str> = if is_moe {
            LAYER_TENSORS.iter().chain(MOE_FFN).copied().collect()
        } else {
            LAYER_TENSORS.iter().chain(DENSE_FFN).copied().collect()
        };
        v.extend(per_layer.iter().map(|t| format!("blk.0.{t}")));
        if names.contains("blk.0.attn_q_norm.weight") {
            // Qwen3: per-head RMS-нормы q/k — если они есть в файле, нужны все
            v.push("blk.0.attn_q_norm.weight".to_string());
            v.push("blk.0.attn_k_norm.weight".to_string());
        }
        v
    };
    for name in need {
        c.tensors.push(TensorNeed {
            present: names.contains(name.as_str()),
            name,
        });
    }

    for t in &g.tensors {
        let ok = fulcrum_gguf::DType::from_u32(t.dtype).map(supports).unwrap_or(false);
        if !ok {
            let dt = fulcrum_gguf::DType::from_u32(t.dtype)
                .map(|d| d.name().to_string())
                .unwrap_or_else(|| format!("dtype {}", t.dtype));
            c.bad_quants.push(format!("{}: {dt}", t.name));
        }
    }

    // лишние тензоры — не мешают, но знать полезно; у гибрида свой набор имён,
    // и он уже разобран гибридной проверкой выше
    if hybrid {
        return c;
    }
    let base_of = |n: &str| {
        n.strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .map(|(_, t)| t.to_string())
    };
    for t in &g.tensors {
        let known = match base_of(&t.name) {
            Some(base) => {
                LAYER_TENSORS.contains(&base.as_str())
                    || DENSE_FFN.contains(&base.as_str())
                    || MOE_FFN.contains(&base.as_str())
                    || base == "attn_q_norm.weight"
                    || base == "attn_k_norm.weight"
            }
            None => matches!(
                t.name.as_str(),
                "token_embd.weight" | "output_norm.weight" | "output.weight"
            ),
        };
        if !known {
            c.extra.push(t.name.clone());
        }
    }

    c
}

/// Контракт файла по пути (открывает только шапку — быстро).
pub fn of_path(path: &Path) -> Result<Contract, String> {
    let g = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(check(&g))
}

fn param_present(key: String, what: &'static str, why: &'static str) -> Param {
    Param {
        key,
        what,
        why: why.to_string(),
        state: State::Present,
        used: None,
        stage: Stage::Graph,
    }
}

/// Нет в файле и подставить нечего: в `why` кладём и «зачем нужно», и «что делать».
fn param_absent(key: String, what: &'static str, why: &str, hint: &str) -> Param {
    Param {
        key,
        what,
        why: format!("{why}; что делать: {hint}"),
        state: State::Missing,
        used: None,
        stage: Stage::Graph,
    }
}
