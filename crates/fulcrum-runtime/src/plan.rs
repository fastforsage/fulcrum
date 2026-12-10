//! Планировщик размещения модели: «поместится ли, где будут эксперты, сколько
//! токенов в секунду ждать».
//!
//! Модуль считает то, что раньше приходилось держать в голове: сколько весов
//! плотной части, сколько стоит один эксперт, сколько экспертов влезает в HBM2
//! при заданном бюджете, сколько останется в RAM и во что это превращается по
//! скорости. Всё — чистая арифметика над метаданными GGUF, без загрузки весов,
//! поэтому `fulcrum inspect` на 24-гигабайтном файле работает мгновенно.
//!
//! Числа скорости — **оценка по полосе памяти**, а не замер: у неё явно указан
//! КПД ядер (`eff`), и она нужна только для того, чтобы понять, где предел.

use fulcrum_gguf::{GgufFile, Value};

/// Сколько байт в одном значении KV-кэша.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    /// `f32` — так сейчас в движке.
    F32,
    /// `q8_0` — 34 байта на 32 значения (как у llama.cpp/poly).
    Q8_0,
}

impl KvDtype {
    pub fn bytes_per_value(self) -> f64 {
        match self {
            KvDtype::F32 => 4.0,
            KvDtype::Q8_0 => 34.0 / 32.0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvDtype::F32 => "f32",
            KvDtype::Q8_0 => "q8_0",
        }
    }

    pub fn parse(s: &str) -> Option<KvDtype> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "no" => Some(KvDtype::F32),
            "q8" | "q8_0" | "q8_0_0" => Some(KvDtype::Q8_0),
            _ => None,
        }
    }
}

/// Факты о модели, добытые из шапки GGUF (веса не читаются).
#[derive(Debug, Clone, Default)]
pub struct ModelFacts {
    pub arch: String,
    pub supported_arch: bool,
    /// Предупреждение для незнакомого имени (раскладка совпала).
    pub arch_note: Option<String>,
    pub n_layers: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub d_ff_exp: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub ctx: usize,
    /// Всё, что не эксперты: attention, нормы, эмбеддинги, выход, роутеры.
    pub dense_bytes: u64,
    /// Из `dense_bytes` — только маршрутизаторы (`ffn_gate_inp`).
    pub router_bytes: u64,
    /// Один эксперт целиком: gate + up + down (в том формате, что в файле).
    pub expert_bytes: u64,
    pub n_experts_total: usize,
    pub file_bytes: u64,
    /// Форматы, которые движок не умеет деквантовать (по именам).
    pub unsupported: Vec<String>,
    /// Сколько слоёв держит KV-кэш. У гибридов (Qwen3.5/3-Next) KV есть только
    /// у слоёв с полным вниманием, остальные держат рекуррентное состояние —
    /// и считать им KV значит завысить память в разы.
    pub n_kv_layers: usize,
    /// Сколько слоёв с линейным вниманием (gated delta net).
    pub n_linear_layers: usize,
    /// Сколько блоков в хвосте файла — MTP/nextn (спекулятивные головы).
    ///
    /// Это полноценные декодер-блоки (внимание + MoE), но в основном проходе
    /// они не считаются. Если принять их за линейные слои, раскладка «30
    /// линейных + 11 полных» превращается в «31 + 10» — и KV считается не на
    /// тех слоях.
    pub n_mtp_layers: usize,
    /// Байт рекуррентного состояния всех линейных слоёв (f32): свёртка + S.
    pub linear_state_bytes: u64,
}

impl ModelFacts {
    /// Разобрать шапку: размеры тензоров, эксперты, KV.
    pub fn from_gguf(g: &GgufFile) -> Result<ModelFacts, String> {
        let arch = g
            .str_meta("general.architecture")
            .ok_or_else(|| "в GGUF нет general.architecture".to_string())?
            .to_string();
        let num = |k: &str| -> Option<u64> {
            match g.metadata.get(&format!("{arch}.{k}")) {
                Some(fulcrum_gguf::Value::U32(v)) => Some(*v as u64),
                Some(fulcrum_gguf::Value::U64(v)) => Some(*v),
                Some(fulcrum_gguf::Value::I32(v)) if *v > 0 => Some(*v as u64),
                _ => None,
            }
        };

        // тот же критерий, что и у загрузчика: отказ — только чужой граф,
        // незнакомое имя с нашей раскладкой грузится с предупреждением
        let supported_arch = crate::llama::unsupported_arch(&arch).is_none();
        let arch_note = crate::llama::arch_note(&arch);
        let mut f = ModelFacts {
            arch: arch.clone(),
            supported_arch,
            arch_note,
            n_layers: num("block_count").unwrap_or(0) as usize,
            n_expert: num("expert_count").unwrap_or(0) as usize,
            n_expert_used: num("expert_used_count").unwrap_or(0) as usize,
            d_ff_exp: num("expert_feed_forward_length").unwrap_or(0) as usize,
            d_model: num("embedding_length").unwrap_or(0) as usize,
            n_heads: num("attention.head_count").unwrap_or(0) as usize,
            n_kv: num("attention.head_count_kv").unwrap_or(0) as usize,
            ctx: num("context_length").unwrap_or(0) as usize,
            ..Default::default()
        };
        if f.n_kv == 0 {
            f.n_kv = f.n_heads;
        }

        // Эксперт — это три матрицы (gate, up, down), и в каждом слое они
        // одинакового размера. Суммируем по слою и берём максимум по слоям:
        // ни «одна матрица», ни «все слои сразу» не должны попасть в смету.
        let mut per_layer_experts: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new();

        for t in &g.tensors {
            let nbytes = t.nbytes().unwrap_or(0);
            f.file_bytes += nbytes;
            let is_expert = t.name.ends_with("_exps.weight");
            if is_expert {
                let n_exp = *t.dims.get(2).unwrap_or(&1) as usize;
                if n_exp > 1 {
                    f.n_expert = f.n_expert.max(n_exp);
                }
                let layer = t.name.split('.').nth(1).unwrap_or("0").to_string();
                *per_layer_experts.entry(layer).or_insert(0) += nbytes / n_exp.max(1) as u64;
            } else {
                f.dense_bytes += nbytes;
                if t.name.ends_with("ffn_gate_inp.weight") {
                    f.router_bytes += nbytes;
                }
            }
            if let Some(dt) = t.dtype_enum() {
                let name = dt.name().to_string();
                if !crate::backend::dequant_supported(dt) && !f.unsupported.contains(&name) {
                    f.unsupported.push(name);
                }
            } else {
                let name = format!("?({})", t.dtype);
                if !f.unsupported.contains(&name) {
                    f.unsupported.push(name);
                }
            }
        }

        // head_dim: форма attn_q — факт, метадата — запасной вариант
        f.head_dim = g
            .tensors
            .iter()
            .find(|t| t.name == "blk.0.attn_q.weight")
            .and_then(|t| t.dims.get(1))
            .map(|d| *d as usize / f.n_heads.max(1))
            .filter(|v| *v > 0)
            .or_else(|| num("attention.key_length").map(|v| v as usize))
            .unwrap_or_else(|| f.d_model / f.n_heads.max(1));

        f.expert_bytes = per_layer_experts.values().copied().max().unwrap_or(0);
        f.n_experts_total = f.n_layers * f.n_expert;

        // --- гибрид: какие слои держат KV, какие — состояние DeltaNet ---
        let n_mtp = num("nextn_predict_layers").unwrap_or(0) as usize;
        f.n_mtp_layers = n_mtp.min(f.n_layers);
        let d_conv = num("ssm.conv_kernel").unwrap_or(0) as usize;
        let head_v = num("ssm.state_size").unwrap_or(0) as usize;
        let n_v = num("ssm.time_step_rank").unwrap_or(0) as usize;
        let n_k = num("ssm.group_count").unwrap_or(0) as usize;
        let inner = num("ssm.inner_size").unwrap_or(0) as usize;
        let hybrid = d_conv > 0 && head_v > 0 && n_v > 0;
        if hybrid {
            // раскладка conv-состояния: [q(key), k(key), v(value)] по каналам
            let conv_channels = 2 * n_k * head_v + inner.max(n_v * head_v);
            let per_layer_state =
                (d_conv.saturating_sub(1) * conv_channels + head_v * head_v * n_v) as u64 * 4;
            let interval = num("full_attention_interval").unwrap_or(4).max(1);
            // recurrent_layers из файла — факт, иначе «полное внимание раз в N»
            let recur: Option<Vec<bool>> = match g.metadata.get(&format!("{arch}.attention.recurrent_layers")) {
                Some(Value::Array(v)) => Some(
                    v.iter()
                        .map(|x| match x {
                            Value::Bool(b) => *b,
                            Value::U32(n) => *n != 0,
                            Value::I32(n) => *n != 0,
                            _ => false,
                        })
                        .collect(),
                ),
                _ => None,
            };
            // MTP-блоки всегда с полным вниманием (llama.cpp: «MTP layers are
            // dense attention-only and must be flagged non-recurrent»), поэтому
            // правило «каждый N-й» применяется только к стволу.
            let trunk = f.n_layers - f.n_mtp_layers;
            for i in 0..trunk {
                let linear = match &recur {
                    Some(r) => r.get(i).copied().unwrap_or(false),
                    None => (i + 1) % interval as usize != 0,
                };
                if linear {
                    f.n_linear_layers += 1;
                    f.linear_state_bytes += per_layer_state;
                } else {
                    f.n_kv_layers += 1;
                }
            }
            f.n_kv_layers += f.n_mtp_layers; // у MTP-блока свой KV
        } else {
            f.n_kv_layers = f.n_layers;
        }
        Ok(f)
    }

    /// Байт на токен в KV-кэше для контекста `ctx`.
    pub fn kv_bytes(&self, ctx: usize, dtype: KvDtype) -> u64 {
        let per = self.n_kv_layers.max(0) as f64
            * ctx as f64
            * self.n_kv as f64
            * self.head_dim as f64
            * 2.0 // K и V
            * dtype.bytes_per_value();
        per as u64
    }
}

/// Что известно о железе (или что ему сказали).
#[derive(Debug, Clone, Copy)]
pub struct PlanOpts {
    /// Сколько всего VRAM у карты (0 — неизвестно).
    pub vram_mb: u64,
    /// Резерв под драйвер/фрагментацию, МиБ.
    pub reserve_mb: u64,
    /// Сколько RAM есть под веса (0 — неизвестно).
    pub ram_mb: u64,
    /// Контекст, под который считаем KV.
    pub ctx: usize,
    pub kv: KvDtype,
    /// Полоса HBM2, ГБ/с (MI50 — ~1024).
    pub hbm_gbps: f64,
    /// Полоса RAM, ГБ/с (DDR4-3200 dual — ~51).
    pub ram_gbps: f64,
    /// Полоса PCIe 4.0 x16, ГБ/с (реально ~25).
    pub pcie_gbps: f64,
    /// КПД ядер (доля полосы, которую реально выжимаем).
    pub eff: f64,
}

impl Default for PlanOpts {
    fn default() -> Self {
        PlanOpts {
            vram_mb: 0,
            reserve_mb: 1024,
            ram_mb: 0,
            ctx: 0,
            kv: KvDtype::Q8_0,
            hbm_gbps: 1024.0,
            ram_gbps: 51.0,
            pcie_gbps: 25.0,
            eff: 0.25,
        }
    }
}

/// Куда в итоге ляжет модель.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Все эксперты в VRAM — кэш не нужен.
    AllVram,
    /// Часть экспертов в VRAM, остальные в RAM (подкачка при промахе).
    Hybrid,
    /// В VRAM не влезает ни один эксперт, но в RAM помещается.
    RamOnly,
    /// Не помещается даже в RAM.
    TooBig,
}

impl Placement {
    pub fn name(self) -> &'static str {
        match self {
            Placement::AllVram => "всё в VRAM",
            Placement::Hybrid => "гибрид: VRAM + RAM",
            Placement::RamOnly => "только RAM (CPU)",
            Placement::TooBig => "не помещается",
        }
    }
}

/// Итог планирования.
#[derive(Debug, Clone)]
pub struct Plan {
    pub facts: ModelFacts,
    pub ctx: usize,
    pub kv: KvDtype,
    pub vram_mb: u64,
    pub reserve_mb: u64,
    pub ram_mb: u64,
    /// Плотная часть + роутеры + KV + scratch: столько VRAM занято всегда.
    pub fixed_vram: u64,
    pub scratch: u64,
    pub expert_slots: usize,
    pub experts_in_ram: usize,
    pub ram_needed: u64,
    pub placement: Placement,
    /// Байт весов, читаемых на один токен (плотная часть + k экспертов × слои).
    pub bytes_per_token: u64,
    /// Оценка ток/с при нынешнем бюджете.
    pub tps_plan: f64,
    /// Оценка ток/с, если бы всё влезло в VRAM (верхняя граница).
    pub tps_all_vram: f64,
    /// Оценка ток/с, если считать промахи на CPU (как делают гибридные движки).
    pub tps_cpu_branch: f64,
    /// Что делать, чтобы стало быстрее — в порядке ожидаемого эффекта.
    pub advice: Vec<String>,
    /// Принятые в расчёте допущения (полосы и КПД) — печатаются, чтобы оценку
    /// нельзя было принять за замер.
    pub hbm_gbps: f64,
    pub ram_gbps: f64,
    pub pcie_gbps: f64,
    pub eff: f64,
}

/// Итог проверки раскладки — чтобы веб-вкладка говорила то же, что `--check`.
#[derive(Debug, Clone, Default)]
pub struct LayoutSummary {
    pub verdict: String,
    pub reason: Option<String>,
    pub missing: Vec<String>,
    pub bad_quants: usize,
    pub extra: usize,
}

/// Что показать сверх самого плана: файл, шапка GGUF, железо.
#[derive(Debug, Default, Clone)]
pub struct PlanHeader {
    pub file: String,
    pub layout: Option<LayoutSummary>,
    pub gguf_version: u32,
    pub tensors: usize,
    pub metadata: usize,
    /// Строки вида «GPU: MI50 16 ГиБ (свободно 15.2 ГиБ)».
    pub hardware: Vec<String>,
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

const MIB: u64 = 1024 * 1024;

impl Plan {
    pub fn compute(facts: ModelFacts, o: PlanOpts) -> Plan {
        let ctx = if o.ctx > 0 { o.ctx } else { facts.ctx };
        let kv_bytes = facts.kv_bytes(ctx, o.kv);
        let scratch = 256 * MIB;
        // состояние DeltaNet живёт на карте (его читает каждый токен), поэтому
        // это такая же «постоянная» часть, как веса внимания и KV
        let fixed_vram = facts.dense_bytes + kv_bytes + facts.linear_state_bytes + scratch;

        let budget = o.vram_mb.saturating_mul(MIB).saturating_sub(o.reserve_mb * MIB);
        let expert_slots = if facts.expert_bytes == 0 {
            0
        } else {
            (budget.saturating_sub(fixed_vram) / facts.expert_bytes) as usize
        }
        .min(facts.n_experts_total);

        let experts_in_ram = facts.n_experts_total.saturating_sub(expert_slots);
        let ram_needed = facts.dense_bytes + experts_in_ram as u64 * facts.expert_bytes;

        let placement = if facts.n_experts_total == 0 {
            // плотная модель: экспертов нет, считаем по загрузке целиком
            if fixed_vram <= budget {
                Placement::AllVram
            } else if o.ram_mb == 0 || facts.file_bytes <= o.ram_mb * MIB {
                Placement::RamOnly
            } else {
                Placement::TooBig
            }
        } else if expert_slots >= facts.n_experts_total {
            Placement::AllVram
        } else if expert_slots > 0 {
            Placement::Hybrid
        } else if o.ram_mb == 0 || ram_needed <= o.ram_mb * MIB {
            Placement::RamOnly
        } else {
            Placement::TooBig
        };

        // Сколько читаем на токен: плотная часть + k экспертов в каждом слое.
        let per_token_experts = (facts.n_expert_used.max(1) * facts.n_layers) as u64
            * facts.expert_bytes;
        let bytes_per_token = facts.dense_bytes + per_token_experts;

        let gb = |b: u64| b as f64 / 1e9;
        let secs = |bytes: u64, bw_gbps: f64| {
            if bw_gbps <= 0.0 {
                f64::INFINITY
            } else {
                gb(bytes) / (bw_gbps * o.eff.max(0.01))
            }
        };

        // «Всё в VRAM»: читаем из HBM2 всё.
        let tps_all_vram = 1.0 / secs(bytes_per_token, o.hbm_gbps);

        // План: попавшие эксперты — из HBM2, промахи — либо PCIe-подкачка, либо CPU.
        let hit = if facts.n_experts_total > 0 {
            expert_slots as f64 / facts.n_experts_total as f64
        } else {
            1.0
        };
        let experts_bytes_token = per_token_experts as f64;
        let vram_part = facts.dense_bytes as f64 + experts_bytes_token * hit;
        let rest_part = experts_bytes_token * (1.0 - hit);

        let t_compute = secs(vram_part as u64, o.hbm_gbps);
        // подкачка по PCIe идёт параллельно счёту — берём максимум, не сумму
        let t_copy = if o.pcie_gbps > 0.0 {
            rest_part / (o.pcie_gbps * 1e9 * 0.8)
        } else {
            0.0
        };
        let t_plan = t_compute.max(t_copy).max(1e-9);
        let tps_plan = 1.0 / t_plan;

        // CPU-ветка (как у гибридных движков): промахи считаются на CPU,
        // упираясь в полосу RAM, — это и есть их просадка.
        let t_cpu = t_compute + if o.ram_gbps > 0.0 { rest_part / (o.ram_gbps * 1e9 * 0.8) } else { 0.0 };
        let tps_cpu_branch = 1.0 / t_cpu.max(1e-9);

        let mut advice = Vec::new();
        if !facts.supported_arch {
            advice.push(format!(
                "архитектура «{}» не поддержана — сначала граф, иначе скорость не важна",
                facts.arch
            ));
        }
        if !facts.unsupported.is_empty() {
            advice.push(format!(
                "форматы {} не читаются — пересохраните модель в Q4_K_M/Q5_K_M",
                facts.unsupported.join(", ")
            ));
        }
        if placement != Placement::AllVram && facts.n_experts_total > 0 {
            advice.push(format!(
                "экспертов в VRAM {}/{}, остальные живут в RAM: кэш экспертов + префетч — главный резерв скорости",
                expert_slots, facts.n_experts_total
            ));
            advice.push("mlock холодных экспертов: иначе диск и своп съедят весь выигрыш".to_string());
        }
        if facts.n_linear_layers > 0 {
            advice.push(format!(
                "гибрид: KV только на {} из {} слоёв, остальные держат состояние DeltaNet \
                 ({:.0} МиБ) — контекст дешевле, чем у обычного трансформера, и его можно \
                 держать в VRAM целиком",
                facts.n_kv_layers,
                facts.n_layers,
                facts.linear_state_bytes as f64 / MIB as f64
            ));
        }
        if placement == Placement::AllVram {
            advice.push("всё в VRAM: узкое место — ядро (квантованный GEMV), а не память".to_string());
        }
        if o.kv == KvDtype::F32 && facts.kv_bytes(ctx, KvDtype::Q8_0) < kv_bytes {
            advice.push(format!(
                "KV в q8_0 вместо f32 освободит {:.1} ГиБ VRAM",
                (kv_bytes - facts.kv_bytes(ctx, KvDtype::Q8_0)) as f64 / 1e9
            ));
        }
        if kv_bytes * 4 > budget.max(1) {
            advice.push(format!(
                "KV-кэш {} на {} токенов занимает {:.1} ГиБ — уменьшите --ctx или включите KV q8_0",
                o.kv.name(),
                ctx,
                kv_bytes as f64 / 1e9
            ));
        }
        if o.eff < 0.3 && placement != Placement::TooBig {
            advice.push(format!(
                "оценка предполагает КПД ядер {:.0}% — её надо подтвердить замером `bench`",
                o.eff * 100.0
            ));
        }

        Plan {
            facts,
            ctx,
            kv: o.kv,
            vram_mb: o.vram_mb,
            reserve_mb: o.reserve_mb,
            ram_mb: o.ram_mb,
            fixed_vram,
            scratch,
            expert_slots,
            experts_in_ram,
            ram_needed,
            placement,
            bytes_per_token,
            tps_plan,
            tps_all_vram,
            tps_cpu_branch,
            advice,
            hbm_gbps: o.hbm_gbps,
            ram_gbps: o.ram_gbps,
            pcie_gbps: o.pcie_gbps,
            eff: o.eff,
        }
    }

    /// JSON одним объектом — тот же, что печатает `fulcrum inspect --json`.
    /// Живёт здесь, чтобы веб-вкладка «Анализ» и CLI не расходились.
    pub fn to_json(&self, h: &PlanHeader) -> String {
        let f = &self.facts;
        let list = |v: &[String]| {
            v.iter()
                .map(|s| format!("\"{}\"", json_escape(s)))
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "{{\"file\":\"{}\",\"gguf_version\":{},\"tensors\":{},\"metadata\":{},\
\"arch\":\"{}\",\"supported_arch\":{},\"arch_note\":{},\"layout\":{},\"layers\":{},\"experts\":{},\"experts_used\":{},\
\"experts_total\":{},\"dense_bytes\":{},\"expert_bytes\":{},\"router_bytes\":{},\
\"file_bytes\":{},\"unsupported\":[{}],\"ctx\":{},\"kv\":\"{}\",\
\"vram_mb\":{},\"reserve_mb\":{},\"ram_mb\":{},\"fixed_vram\":{},\"expert_slots\":{},\
\"experts_in_ram\":{},\"ram_needed\":{},\"placement\":\"{}\",\"bytes_per_token\":{},\
\"tps_plan\":{:.2},\"tps_all_vram\":{:.2},\"tps_cpu_branch\":{:.2},\
\"eff\":{:.3},\"hardware\":[{}],\"advice\":[{}]}}",
            json_escape(&h.file),
            h.gguf_version,
            h.tensors,
            h.metadata,
            json_escape(&f.arch),
            f.supported_arch,
            match &f.arch_note {
                Some(n) => format!("\"{}\"", json_escape(n)),
                None => "null".to_string(),
            },
            match &h.layout {
                Some(l) => format!(
                    "{{\"verdict\":\"{}\",\"reason\":{},\"missing\":[{}],\"bad_quants\":{},\"extra\":{}}}",
                    json_escape(&l.verdict),
                    match &l.reason {
                        Some(r) => format!("\"{}\"", json_escape(r)),
                        None => "null".to_string(),
                    },
                    l.missing
                        .iter()
                        .map(|m| format!("\"{}\"", json_escape(m)))
                        .collect::<Vec<_>>()
                        .join(","),
                    l.bad_quants,
                    l.extra
                ),
                None => "null".to_string(),
            },
            f.n_layers,
            f.n_expert,
            f.n_expert_used,
            f.n_experts_total,
            f.dense_bytes,
            f.expert_bytes,
            f.router_bytes,
            f.file_bytes,
            list(&f.unsupported),
            self.ctx,
            self.kv.name(),
            self.vram_mb,
            self.reserve_mb,
            self.ram_mb,
            self.fixed_vram,
            self.expert_slots,
            self.experts_in_ram,
            self.ram_needed,
            self.placement.name(),
            self.bytes_per_token,
            self.tps_plan,
            self.tps_all_vram,
            self.tps_cpu_branch,
            self.eff,
            list(&h.hardware),
            list(&self.advice)
        )
    }

    pub fn expert_share(&self) -> f64 {
        if self.facts.n_experts_total == 0 {
            return 0.0;
        }
        self.expert_slots as f64 / self.facts.n_experts_total as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Модель в духе Ornith/Qwen3-35B-A3B: 41 слой, 256 экспертов (8 на токен),
    /// 1.85 МБ на эксперта (как на стенде restrata: 5452 эксперта = 10 ГБ),
    /// 1.2 ГБ плотной части и 23.7 ГБ файла.
    fn moe_facts() -> ModelFacts {
        ModelFacts {
            arch_note: None,
            arch: "qwen3moe".into(),
            supported_arch: true,
            n_layers: 41,
            n_expert: 256,
            n_expert_used: 8,
            d_ff_exp: 768,
            d_model: 2048,
            n_heads: 32,
            n_kv: 4,
            head_dim: 128,
            ctx: 8192,
            dense_bytes: (1.2 * 1e9) as u64,
            router_bytes: 21_500_000,
            expert_bytes: (1.85 * 1e6) as u64,
            n_kv_layers: 41,
            n_linear_layers: 0,
            n_mtp_layers: 0,
            linear_state_bytes: 0,
            n_experts_total: 41 * 256,
            file_bytes: (23.7 * 1e9) as u64,
            unsupported: vec![],
        }
    }

    fn gb(x: f64) -> u64 {
        (x * 1e9) as u64
    }

    #[test]
    fn sixteen_gb_card_gives_hybrid() {
        let p = Plan::compute(
            moe_facts(),
            PlanOpts { vram_mb: 16384, ram_mb: 32768, ..Default::default() },
        );
        assert_eq!(p.placement, Placement::Hybrid);
        assert!(p.expert_slots > 2000 && p.expert_slots < 10_496, "слотов: {}", p.expert_slots);
        assert!(p.expert_share() > 0.3 && p.expert_share() < 1.0);
        assert!(p.experts_in_ram > 0);
        assert!(p.ram_needed < 32768 * MIB, "в 32 ГБ RAM должно влезать");
        // гибрид медленнее «всё в VRAM», но быстрее CPU-ветки
        assert!(p.tps_plan < p.tps_all_vram, "{} против {}", p.tps_plan, p.tps_all_vram);
        assert!(p.tps_plan > p.tps_cpu_branch, "{} против {}", p.tps_plan, p.tps_cpu_branch);
    }

    #[test]
    fn thirty_two_gb_card_holds_everything() {
        let p = Plan::compute(
            moe_facts(),
            PlanOpts { vram_mb: 32768, ram_mb: 65536, ..Default::default() },
        );
        assert_eq!(p.placement, Placement::AllVram, "плотная {} + KV", p.fixed_vram);
        assert_eq!(p.expert_slots, 41 * 256, "плотная {} + KV", p.fixed_vram);
        assert_eq!(p.experts_in_ram, 0);
        assert!((p.tps_plan - p.tps_all_vram).abs() < 1e-9);
    }

    #[test]
    fn tiny_card_still_fits_ram() {
        let p = Plan::compute(
            moe_facts(),
            PlanOpts { vram_mb: 4096, ram_mb: 32768, ..Default::default() },
        );
        assert!(matches!(p.placement, Placement::RamOnly | Placement::Hybrid), "{:?}", p.placement);
        assert!(p.ram_needed <= 32768 * MIB);
    }

    #[test]
    fn too_little_ram_is_reported() {
        let p = Plan::compute(
            moe_facts(),
            PlanOpts { vram_mb: 1024, ram_mb: 4096, ..Default::default() },
        );
        assert_eq!(p.placement, Placement::TooBig);
        assert!(p.advice.iter().any(|a| a.contains("кэш экспертов")));
    }

    #[test]
    fn kv_q8_saves_vram_against_f32() {
        let f = moe_facts();
        let ctx = 131072;
        let q8 = f.kv_bytes(ctx, KvDtype::Q8_0);
        let f32b = f.kv_bytes(ctx, KvDtype::F32);
        assert!(q8 < f32b);
        assert!((f32b as f64 / 4.0 - q8 as f64).abs() / (q8 as f64) < 0.1, "q8 ≈ f32/4");

        let a = Plan::compute(f.clone(), PlanOpts { vram_mb: 16384, ctx, kv: KvDtype::Q8_0, ..Default::default() });
        let b = Plan::compute(f, PlanOpts { vram_mb: 16384, ctx, kv: KvDtype::F32, ..Default::default() });
        assert!(a.fixed_vram < b.fixed_vram);
        assert!(a.expert_slots >= b.expert_slots);
        assert!(b.advice.iter().any(|s| s.contains("q8_0")), "{:?}", b.advice);
    }

    #[test]
    fn per_token_bytes_are_dense_plus_active_experts() {
        let f = moe_facts();
        let p = Plan::compute(f.clone(), PlanOpts::default());
        let expected = f.dense_bytes + 8 * 41 * f.expert_bytes;
        assert_eq!(p.bytes_per_token, expected);
        assert!(p.bytes_per_token > gb(1.0) && p.bytes_per_token < gb(3.0), "{}", p.bytes_per_token);
    }

    #[test]
    fn speed_estimate_is_monotonic_in_bandwidth() {
        let slow = Plan::compute(
            moe_facts(),
            PlanOpts { vram_mb: 32768, hbm_gbps: 500.0, ..Default::default() },
        );
        let fast = Plan::compute(
            moe_facts(),
            PlanOpts { vram_mb: 32768, hbm_gbps: 1000.0, ..Default::default() },
        );
        assert!(fast.tps_all_vram > slow.tps_all_vram);
    }

    #[test]
    fn dense_model_has_no_experts() {
        let f = ModelFacts {
            arch: "llama".into(),
            supported_arch: true,
            n_layers: 22,
            dense_bytes: gb(4.0),
            file_bytes: gb(4.0),
            ..Default::default()
        };
        let p = Plan::compute(f, PlanOpts { vram_mb: 16384, ram_mb: 16384, ..Default::default() });
        assert_eq!(p.placement, Placement::AllVram);
        assert_eq!(p.expert_slots, 0);
        assert_eq!(p.bytes_per_token, p.facts.dense_bytes);
    }

    #[test]
    fn unsupported_formats_make_advice() {
        let mut f = moe_facts();
        f.unsupported = vec!["q3_k".into()];
        let p = Plan::compute(f, PlanOpts { vram_mb: 16384, ram_mb: 32768, ..Default::default() });
        assert!(p.advice.iter().any(|a| a.contains("q3_k")), "{:?}", p.advice);
    }
}

#[cfg(test)]
mod doc_numbers {
    use super::*;

    /// Числа, которые напечатаны в `docs/MOE.md` как пример на 16 ГБ:
    /// если они разойдутся с кодом, документация начнёт врать.
    #[test]
    fn sixteen_gb_example_matches_docs() {
        let f = ModelFacts {
            arch_note: None,
            arch: "qwen3moe".into(),
            supported_arch: true,
            n_layers: 41,
            n_expert: 256,
            n_expert_used: 8,
            d_ff_exp: 768,
            d_model: 2048,
            n_heads: 32,
            n_kv: 4,
            head_dim: 128,
            ctx: 40960,
            dense_bytes: (1.2 * 1e9) as u64,
            router_bytes: 21_500_000,
            expert_bytes: (1.85 * 1e6) as u64,
            n_kv_layers: 41,
            n_linear_layers: 0,
            n_mtp_layers: 0,
            linear_state_bytes: 0,
            n_experts_total: 41 * 256,
            file_bytes: (23.7 * 1e9) as u64,
            unsupported: vec![],
        };
        let p = Plan::compute(
            f,
            PlanOpts { vram_mb: 16384, reserve_mb: 1024, ram_mb: 32768, ctx: 8192, ..Default::default() },
        );
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        assert_eq!(p.placement, Placement::Hybrid);
        eprintln!(
            "слоты={} в_ram={} fixed={:.2} ГиБ ram_needed={:.2} ГиБ bytes/токен={:.2} ГиБ tps={:.0}/{:.0}/{:.0}",
            p.expert_slots,
            p.experts_in_ram,
            gib(p.fixed_vram),
            gib(p.ram_needed),
            gib(p.bytes_per_token),
            p.tps_plan,
            p.tps_all_vram,
            p.tps_cpu_branch
        );
        assert_eq!(p.expert_slots, 7714, "слотов");
        assert_eq!(p.experts_in_ram, 2782);
        assert!((gib(p.fixed_vram) - 1.71).abs() < 0.02, "{:.3}", gib(p.fixed_vram));
        assert!((gib(p.ram_needed) - 5.91).abs() < 0.05, "{:.3}", gib(p.ram_needed));
        assert!((gib(p.bytes_per_token) - 1.68).abs() < 0.02, "{:.3}", gib(p.bytes_per_token));
        assert!(p.tps_plan > 100.0 && p.tps_plan < 160.0, "{:.0}", p.tps_plan);
    }
}
