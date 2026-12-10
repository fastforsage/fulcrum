//! `fulcrum inspect` — «что за модель и что с ней будет на этой машине».
//!
//! Модуль отвечает на три вопроса до загрузки весов (читается только шапка
//! GGUF, поэтому 24-гигабайтный файл разбирается мгновенно):
//!
//! 1. **Что это** — архитектура, эксперты, головы, форматы весов;
//! 2. **Поместится ли** — раскладка по VRAM/RAM для заданной карты и контекста
//!    (плотная часть, KV, эксперты, `mlock`);
//! 3. **Сколько будет ток/с** — оценка по полосе памяти с явно указанным КПД,
//!    плюс «что даст больше всего скорости» списком.
//!
//! Математика — в [`fulcrum_runtime::plan`], здесь только разбор аргументов,
//! определение железа и печать (человеческая и `--json`).

use fulcrum_gguf::GgufFile;
use fulcrum_runtime::contract::{self, Contract, State};
use fulcrum_runtime::llama::{check_layout, LayoutReport, Verdict};
use fulcrum_runtime::plan::{json_escape, KvDtype, ModelFacts, Placement, Plan, PlanHeader, PlanOpts};

use crate::trunc;

/// Что попросили распечатать сверх обычного.
#[derive(Debug, Default)]
pub struct InspectOpts {
    pub json: bool,
    /// Проверить раскладку: загрузится ли файл и чего не хватает.
    pub check: bool,
    /// Дамп устройства файла: метаданные и уникальные шаблоны тензоров.
    pub layout: bool,
    pub tensors: bool,
    pub metadata: bool,
    pub plan: PlanOpts,
    /// Контекст задан вручную (`--ctx`).
    pub ctx_given: bool,
}

pub fn parse_args(args: Vec<String>) -> Result<InspectOpts, String> {
    let mut o = InspectOpts::default();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let (key, inline) = match a.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (a.clone(), None),
        };
        let mut value = |name: &str| -> Result<String, String> {
            inline
                .clone()
                .or_else(|| it.next())
                .ok_or_else(|| format!("{name}: нужно значение"))
        };
        match key.as_str() {
            "--json" => o.json = true,
            "--check" => o.check = true,
            "--layout" => o.layout = true,
            "--tensors" => o.tensors = true,
            "--metadata" => o.metadata = true,
            "--vram-mb" => {
                let v = value("--vram-mb")?;
                o.plan.vram_mb = v.parse().map_err(|_| format!("--vram-mb: не число «{v}»"))?;
            }
            "--ram-mb" => {
                let v = value("--ram-mb")?;
                o.plan.ram_mb = v.parse().map_err(|_| format!("--ram-mb: не число «{v}»"))?;
            }
            "--reserve-mb" => {
                let v = value("--reserve-mb")?;
                o.plan.reserve_mb =
                    v.parse().map_err(|_| format!("--reserve-mb: не число «{v}»"))?;
            }
            "--ctx" => {
                let v = value("--ctx")?;
                o.plan.ctx = v.parse().map_err(|_| format!("--ctx: не число «{v}»"))?;
                o.ctx_given = true;
            }
            "--kv" => {
                let v = value("--kv")?;
                o.plan.kv = KvDtype::parse(&v)
                    .ok_or_else(|| format!("--kv: ожидалось f32 или q8_0, а не «{v}»"))?;
            }
            "--eff" => {
                let v = value("--eff")?;
                o.plan.eff = v.parse().map_err(|_| format!("--eff: не число «{v}»"))?;
            }
            "--bandwidth" => {
                let v = value("--bandwidth")?;
                o.plan.hbm_gbps = v.parse().map_err(|_| format!("--bandwidth: не число «{v}»"))?;
            }
            "--ram-bandwidth" => {
                let v = value("--ram-bandwidth")?;
                o.plan.ram_gbps = v.parse().map_err(|_| format!("--ram-bandwidth: не число «{v}»"))?;
            }
            "--pcie-bandwidth" => {
                let v = value("--pcie-bandwidth")?;
                o.plan.pcie_gbps = v.parse().map_err(|_| format!("--pcie-bandwidth: не число «{v}»"))?;
            }
            "-h" | "--help" => return Err("help".to_string()),
            other => return Err(format!("неизвестный флаг {other}")),
        }
    }
    Ok(o)
}

/// VRAM карты через HIP (без ROCm — `None`) и RAM из `/proc/meminfo`.
///
/// Берём **свободное**, а не общее: на карте 16 ГБ легко увидеть 9 ГБ занятыми
/// (композитор, соседний контейнер, старая модель), и планировать под полный
/// объём — значит пообещать то, чего нет. Так же и с RAM: считаем по
/// `MemAvailable`, а не по `MemTotal`, потому что эксперты мы держим в `mlock`,
/// а не вытесняем чужой кеш.
pub fn detect_hardware(o: &mut InspectOpts) -> Vec<String> {
    let mut notes = Vec::new();
    if o.plan.vram_mb == 0 {
        match fulcrum_hip::Hip::load().and_then(|h| h.devices()) {
            Ok(devs) => match devs.first() {
                Some(d) => {
                    let total = d.vram_total / (1024 * 1024);
                    let free = d.vram_free / (1024 * 1024);
                    // некоторые драйверы отвечают нулём на «сколько свободно» —
                    // тогда честнее взять общий объём, чем ноль
                    let usable = if free > 0 && free < total { free } else { total };
                    o.plan.vram_mb = usable as u64;
                    let name = trunc(&d.name, 32);
                    notes.push(if free > 0 && free < total {
                        format!(
                            "VRAM: {name} — свободно {free} МиБ из {total} МиБ (занято {} МиБ)",
                            total - free
                        )
                    } else {
                        format!("VRAM: {name} — {total} МиБ (из HIP)")
                    });
                }
                None => notes.push("VRAM: HIP не нашёл устройств (укажите --vram-mb)".to_string()),
            },
            Err(e) => notes.push(format!(
                "VRAM: HIP недоступен ({e}) — считаю как 0, укажите --vram-mb"
            )),
        }
    }
    if o.plan.ram_mb == 0 {
        match read_meminfo() {
            Some(m) => {
                o.plan.ram_mb = m.usable();
                notes.push(format!(
                    "RAM: {} МиБ из {} МиБ (MemAvailable; занято {} МиБ)",
                    m.usable(),
                    m.total_mb,
                    m.total_mb - m.available_mb
                ));
            }
            None => notes.push("RAM: /proc/meminfo недоступен (укажите --ram-mb)".to_string()),
        }
    }
    notes
}

/// Память хоста по `/proc/meminfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemInfo {
    pub total_mb: u64,
    pub available_mb: u64,
}

impl MemInfo {
    /// Сколько можем занять: `MemAvailable`, но не больше `MemTotal`.
    pub fn usable(&self) -> u64 {
        self.available_mb.min(self.total_mb)
    }
}

/// Разбор `/proc/meminfo`: нужны `MemTotal` и `MemAvailable`.
pub fn parse_meminfo(text: &str) -> Option<MemInfo> {
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        if key != "MemTotal" && key != "MemAvailable" {
            continue;
        }
        let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok())
        else {
            continue;
        };
        match key {
            "MemTotal" => total = Some(kb / 1024),
            _ => avail = Some(kb / 1024),
        }
    }
    Some(MemInfo {
        total_mb: total?,
        // ядро старше 3.14 не знает MemAvailable — тогда верим MemFree-эре
        available_mb: avail.unwrap_or(total?),
    })
}

fn read_meminfo() -> Option<MemInfo> {
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

pub fn run(path: &str, args: Vec<String>) {
    let mut o = match parse_args(args) {
        Ok(o) => o,
        Err(e) if e == "help" => {
            out!("usage: fulcrum inspect <file.gguf | каталог> [--vram-mb N] [--ram-mb N] [--ctx N]");
            out!("                       [--kv f32|q8_0] [--reserve-mb N] [--eff 0.25]");
            out!("                       [--bandwidth GB/s] [--json] [--tensors] [--metadata] [--check] [--layout]");
    out!("  --check  — загрузится ли файл: раскладка, форматы, лишние/MTP-тензоры");
    out!("  --layout — как устроен файл: метаданные и уникальные имена тензоров");
            out!("  каталог вместо файла — сводка по всем .gguf: архитектура, раскладка, вердикт");
            out!("");
            out!("  без --vram-mb берёт объём карты из HIP, RAM — из /proc/meminfo");
            return;
        }
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(2);
        }
    };

    // Каталог — это «покажи все модели разом»: по одной строке на файл, без
    // весов, только по шапке. Удобно, когда надо понять, что вообще лежит в
    // /models и что из этого движок потянет.
    if std::path::Path::new(path).is_dir() {
        scan_models(path, &o);
        return;
    }

    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };

    if o.layout {
        print_layout_dump(path, &g);
        return;
    }
    if o.check {
        let rep = check_layout(&g);
        let c = contract::check(&g);
        if o.json {
            out!("{}", layout_json(&rep, &c));
        } else {
            print_contract(&c);
            print_layout(&rep);
        }
        return;
    }

    let hw_notes = detect_hardware(&mut o);
    let facts = match ModelFacts::from_gguf(&g) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(1);
        }
    };
    let plan = Plan::compute(facts, o.plan);

    if o.json {
        print_json(path, &g, &plan, &hw_notes);
        return;
    }

    out!("file:         {path}");
    out!(
        "gguf:         v{}, {} тензоров, {} ключей метаданных",
        g.version,
        g.tensors.len(),
        g.metadata.len()
    );
    for n in &hw_notes {
        out!("железо:       {n}");
    }
    print_engine(&plan);
    print_placement(&plan);
    print_speed(&plan);
    if !plan.advice.is_empty() {
        out!("\n== что делать ==");
        for (i, a) in plan.advice.iter().enumerate() {
            out!("  {}. {a}", i + 1);
        }
    }

    if o.metadata {
        out!("\n== metadata ==");
        let mut keys: Vec<&String> = g.metadata.keys().collect();
        keys.sort();
        for k in keys {
            // токен-таблицы — это тысячи строк, их печатаем только по запросу
            out!("  {k} = {}", g.metadata[k].display());
        }
    }
    if o.tensors {
        out!("\n== tensors ==");
        out!("  {:<44} {:<20} {:<7} {}", "name", "shape", "dtype", "bytes");
        for t in &g.tensors {
            let shape: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
            let shape = format!("[{}]", shape.join(", "));
            let dt = t
                .dtype_enum()
                .map(|d| d.name().to_string())
                .unwrap_or_else(|| format!("?({})", t.dtype));
            let nbytes = t.nbytes().map(|n| n.to_string()).unwrap_or_else(|| "quant".into());
            out!("  {:<44} {:<20} {:<7} {}", trunc(&t.name, 44), trunc(&shape, 20), dt, nbytes);
        }
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn print_engine(p: &Plan) {
    let f = &p.facts;
    out!("\n== модель ==");
    out!(
        "архитектура:  {} — {}",
        f.arch,
        if f.supported_arch {
            "граф поддержан"
        } else {
            "граф НЕ поддержан — это только смета по шапке"
        }
    );
    if f.n_expert > 0 {
        out!(
            "смесь:        экспертов {} в слое, {} на токен, ширина {}",
            f.n_expert,
            f.n_expert_used,
            f.d_ff_exp
        );
        out!(
            "экспертов:    всего {} ({:.1} МиБ каждый), плотная часть {:.2} ГиБ",
            f.n_experts_total,
            f.expert_bytes as f64 / (1024.0 * 1024.0),
            gib(f.dense_bytes)
        );
    } else {
        out!("смесь:        нет — плотная FFN");
    }
    if f.n_linear_layers > 0 {
        // Полных слоёв — за вычетом MTP: у него свой блок и свой KV, но в
        // основном проходе он не считается. Иначе «30 линейных + 10 полных»
        // читалось бы как «31 + 10».
        let full = f.n_kv_layers.saturating_sub(f.n_mtp_layers);
        out!(
            "гибрид:       {} линейных (DeltaNet) + {} полных{} — состояние \
             линейных {:.0} МиБ, KV на 32k токенов всего {:.2} ГиБ",
            f.n_linear_layers,
            full,
            if f.n_mtp_layers > 0 {
                format!(" + MTP-блок ({})", f.n_mtp_layers)
            } else {
                String::new()
            },
            f.linear_state_bytes as f64 / (1024.0 * 1024.0),
            gib(f.kv_bytes(32768, fulcrum_runtime::plan::KvDtype::F32))
        );
    }
    out!(
        "внимание:     {} голов (kv {}), head_dim {}, контекст модели {}",
        f.n_heads,
        f.n_kv,
        f.head_dim,
        f.ctx
    );
    out!(
        "вес файла:    {:.2} ГиБ; форматы: {}",
        gib(f.file_bytes),
        if f.unsupported.is_empty() {
            "все поддержаны".to_string()
        } else {
            format!("НЕ поддержаны: {}", f.unsupported.join(", "))
        }
    );
}

fn print_placement(p: &Plan) {
    out!("\n== размещение ==");
    let vram = p.vram_mb as f64 / 1024.0;
    let ram = p.ram_mb as f64 / 1024.0;
    out!(
        "бюджет:       VRAM {:.1} ГиБ (резерв {} МиБ), RAM {:.1} ГиБ",
        vram,
        p.reserve_mb,
        ram
    );
    out!(
        "занято всегда: {:.2} ГиБ — плотная {:.2} + KV {} @{} {:.2} + scratch {:.2}",
        gib(p.fixed_vram),
        gib(p.facts.dense_bytes),
        p.kv.name(),
        p.ctx,
        gib(p.facts.kv_bytes(p.ctx, p.kv)),
        gib(p.scratch)
    );
    if p.facts.n_experts_total > 0 {
        out!(
            "эксперты:      {} из {} в VRAM ({:.0} %), {} в RAM — нужно {:.2} ГиБ",
            p.expert_slots,
            p.facts.n_experts_total,
            p.expert_share() * 100.0,
            p.experts_in_ram,
            gib(p.ram_needed)
        );
    } else {
        out!(
            "эксперты:      нет (плотная модель) — вся в {}",
            if p.placement == Placement::AllVram { "VRAM" } else { "RAM" }
        );
    }
    out!("итог:         {}", p.placement.name());
    if p.placement == Placement::Hybrid {
        out!(
            "              промах кэша = подкачка эксперта по PCIe (~{:.2} мс на штуку при {:.0} ГБ/с)",
            p.facts.expert_bytes as f64 / (p.pcie_gbps * 1e9) * 1e3,
            p.pcie_gbps
        );
    }
}

fn print_speed(p: &Plan) {
    out!("\n== скорость (оценка по полосе памяти) ==");
    out!(
        "чтение/токен: {:.2} ГиБ = плотная {:.2} + эксперты {:.2}",
        gib(p.bytes_per_token),
        gib(p.facts.dense_bytes),
        gib(p.bytes_per_token - p.facts.dense_bytes)
    );
    out!(
        "оценка:       {:>5.0} ток/с при этой карте ({})",
        p.tps_plan,
        p.placement.name()
    );
    if p.facts.file_bytes < 100 * 1024 * 1024 {
        out!("              (модель крошечная: цифра справочная, она целиком в кэше L2)");
    }
    if p.facts.n_experts_total > 0 {
        out!(
            "потолок:      {:>5.0} ток/с, если все эксперты в VRAM (уменьшив квант или взяв 32 ГБ)",
            p.tps_all_vram
        );
        out!(
            "CPU-ветка:    {:>5.0} ток/с, если промахи считать на CPU (так делают гибридные движки)",
            p.tps_cpu_branch
        );
    }
    // Обратная задача: какой КПД ядер нужен под целевые ток/с. Для моделей
    // меньше сотни мегабайт она бессмысленна (всё в кэше, а не в HBM).
    if p.facts.file_bytes > 100 * 1024 * 1024 {
        let eff_for = |tps: f64| p.bytes_per_token as f64 * tps / (p.hbm_gbps * 1e9) * 100.0;
        out!(
            "цель:         чтобы выйти на 60 ток/с, ядру нужен КПД {:.0} %, на 90 ток/с — {:.0} %",
            eff_for(60.0),
            eff_for(90.0)
        );
    }
    out!(
        "допущения:    HBM {:.0} ГБ/с, RAM {:.0} ГБ/с, PCIe {:.0} ГБ/с, КПД ядер {:.0} %",
        p.hbm_gbps,
        p.ram_gbps,
        p.pcie_gbps,
        p.eff * 100.0
    );
}


/// Значение метаданных в читаемом виде (массивы — первые элементы).
fn meta_text(v: &fulcrum_gguf::Value) -> String {
    use fulcrum_gguf::Value as V;
    match v {
        V::U8(x) => x.to_string(),
        V::I8(x) => x.to_string(),
        V::U16(x) => x.to_string(),
        V::I16(x) => x.to_string(),
        V::U32(x) => x.to_string(),
        V::I32(x) => x.to_string(),
        V::U64(x) => x.to_string(),
        V::I64(x) => x.to_string(),
        V::F32(x) => format!("{x}"),
        V::F64(x) => format!("{x}"),
        V::Bool(x) => x.to_string(),
        V::Str(x) => trunc(x, 60).to_string(),
        V::Array(a) => {
            let head: Vec<String> = a.iter().take(6).map(meta_text).collect();
            format!(
                "[{}]{}",
                head.join(", "),
                if a.len() > 6 {
                    format!(" … всего {}", a.len())
                } else {
                    String::new()
                }
            )
        }
    }
}

/// Имя тензора без номера слоя: `blk.17.attn_q.weight` → `blk.*.attn_q.weight`.
fn pattern(name: &str) -> String {
    name.split('.')
        .enumerate()
        .map(|(i, p)| {
            if i > 0 && !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) {
                "*".to_string()
            } else {
                p.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Все `.gguf` в каталоге: одна сводка на файл, только по шапке.
///
/// Печатаем ровно то, что решает судьбу модели: архитектура, размеры, раскладка
/// (сколько слоёв линейных, сколько с полным вниманием, сколько экспертов),
/// набор форматов и вердикт — загрузится или нет и почему.
fn scan_models(dir: &str, o: &InspectOpts) {
    let mut files: Vec<std::path::PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false))
            .collect(),
        Err(e) => {
            eprintln!("ошибка: каталог {dir}: {e}");
            std::process::exit(1);
        }
    };
    files.sort();
    if files.is_empty() {
        out!("каталог: {dir} · .gguf не найдено");
        return;
    }
    let total: u64 = files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .sum();
    out!(
        "каталог: {dir} · моделей {} · {} всего",
        files.len(),
        size_text(total)
    );

    let mut ok = 0usize;
    let mut need_graph = 0usize;
    let mut bad = 0usize;
    for path in &files {
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let g = match GgufFile::open(path) {
            Ok(g) => g,
            Err(e) => {
                bad += 1;
                out!("");
                out!("  {}", trunc(&name, 70));
                out!("      {} · не открывается: {e}", size_text(size));
                continue;
            }
        };
        let rep = check_layout(&g);
        let facts = ModelFacts::from_gguf(&g).ok();

        // набор форматов — по уникальным dtype, короткими именами
        let mut dts: Vec<String> = g
            .tensors
            .iter()
            .filter_map(|t| t.dtype_enum().map(|d| d.name().to_string()))
            .collect();
        dts.sort();
        dts.dedup();

        let mut details = format!(
            "{} · {} · {} бл.",
            size_text(size),
            rep.arch,
            facts.as_ref().map(|f| f.n_layers).unwrap_or(rep.n_layers)
        );
        if let Some(f) = &facts {
            if f.n_linear_layers > 0 {
                let full = f.n_kv_layers.saturating_sub(f.n_mtp_layers);
                details.push_str(&format!(" ({full} полных + {} линейных", f.n_linear_layers));
                if f.n_mtp_layers > 0 {
                    details.push_str(&format!(" + {} MTP", f.n_mtp_layers));
                }
                details.push(')');
            }
            if f.n_expert > 0 {
                // общий эксперт — три матрицы (gate/up/down) ширины shexp
                let shexp_mib = ["ffn_up_shexp.weight", "ffn_gate_shexp.weight", "ffn_down_shexp.weight"]
                    .iter()
                    .filter_map(|n| {
                        g.tensors
                            .iter()
                            .find(|t| t.name.ends_with(n))
                            .and_then(|t| t.nbytes())
                    })
                    .sum::<u64>() as f64
                    / (1024.0 * 1024.0);
                details.push_str(&format!(" · {}×{} экспертов", f.n_expert, f.n_expert_used));
                if shexp_mib > 0.0 {
                    details.push_str(&format!(", общий {shexp_mib:.0} МиБ"));
                }
            } else {
                details.push_str(" · плотная FFN");
            }
        }
        details.push_str(&format!(" · {}", dts.join("/")));

        out!("");
        out!("  {}", trunc(&name, 70));
        out!("      {details}");
        let verdict = match rep.kind {
            fulcrum_runtime::llama::RejectKind::None => {
                ok += 1;
                match rep.verdict.reason() {
                    Some(note) => format!("грузится, с замечанием: {note}"),
                    None => "грузится".to_string(),
                }
            }
            fulcrum_runtime::llama::RejectKind::OtherGraph => {
                need_graph += 1;
                format!("нужен другой граф: {}", short_arch_reason(&rep.arch))
            }
            fulcrum_runtime::llama::RejectKind::ForeignHeader => {
                need_graph += 1;
                format!("нужен другой граф: шапка не по нашей схеме (arch «{}»)", rep.arch)
            }
            fulcrum_runtime::llama::RejectKind::MissingTensors => {
                need_graph += 1;
                format!(
                    "нужен другой граф: нет {} (arch «{}»)",
                    rep.missing.iter().take(2).cloned().collect::<Vec<_>>().join(", "),
                    rep.arch
                )
            }
            fulcrum_runtime::llama::RejectKind::BadQuants => {
                bad += 1;
                format!("форматы не читаем: {}", rep.bad_quants.join(", "))
            }
            fulcrum_runtime::llama::RejectKind::BrokenHeader => {
                bad += 1;
                rep.verdict.reason().unwrap_or("не грузится").to_string()
            }
        };
        out!("      вердикт: {verdict}");
        // Подробную причину печатаем отдельной строкой: в сводке она мешает,
        // но именно она говорит, что писать в графе.
        if !matches!(rep.kind, fulcrum_runtime::llama::RejectKind::None) {
            if let Some(why) = rep.verdict.reason() {
                out!("      почему: {}", trunc(why, 150));
            }
        }
        if o.json {
            out!(
                "      json: {{\"name\":\"{}\",\"arch\":\"{}\",\"loads\":{},\"bytes\":{}}}",
                name.replace('"', ""),
                rep.arch,
                rep.verdict.loads(),
                size
            );
        }
    }
    out!("");
    out!("итог: грузится {ok}, нужен другой граф {need_graph}, не читается {bad}");
}

/// Короткий ярлык «чего не хватает» по имени архитектуры: в сводке длинный
/// текст причины занимает пол-экрана и повторяется для каждой модели.
fn short_arch_reason(arch: &str) -> &'static str {
    let a = arch.to_ascii_lowercase();
    if a.starts_with("qwen3next") || a.starts_with("qwen35") || a.starts_with("qwen4") {
        "гибрид (delta net в линейных слоях)"
    } else if a.starts_with("inkling") {
        "зацикленное ядро и относительные позиции"
    } else if a.starts_with("gemma") {
        "нормы Gemma (1+w)"
    } else if a.starts_with("deepseek") {
        "MLA-внимание"
    } else {
        "граф не наш"
    }
}

/// Размер для человека: мелочь в мегабайтах, остальное в гигабайтах.
fn size_text(bytes: u64) -> String {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    if mib < 1024.0 {
        format!("{mib:.0} МиБ")
    } else {
        format!("{:.1} ГиБ", mib / 1024.0)
    }
}

/// «Как устроен файл»: всё, что нужно, чтобы понять чужую раскладку.
fn print_layout_dump(path: &str, g: &GgufFile) {
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    out!(
        "файл: {} (GGUF v{}, {} МБ, {} тензор(ов), {} ключ(ей) метаданных)",
        path,
        g.version,
        bytes / 1_048_576,
        g.tensors.len(),
        g.metadata.len()
    );

    out!("");
    out!("=== метаданные");
    let mut keys: Vec<&String> = g.metadata.keys().collect();
    keys.sort();
    for k in keys {
        let v = &g.metadata[k];
        out!("  {k} = {}", meta_text(v));
    }

    out!("");
    out!("=== тензоры (уникальные шаблоны)");
    // шаблон → (сколько, dims, dtype первого)
    let mut groups: std::collections::BTreeMap<String, (usize, Vec<u64>, u32)> = Default::default();
    for t in &g.tensors {
        let e = groups
            .entry(pattern(&t.name))
            .or_insert_with(|| (0, t.dims.clone(), t.dtype));
        e.0 += 1;
    }
    let width = groups.keys().map(|k| k.len()).max().unwrap_or(0).min(60);
    for (pat, (n, dims, dtype)) in groups {
        let dims: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
        out!(
            "  {:>3}× {:<width$}  {:<7} [{}]",
            n,
            pat,
            dtype_name(dtype),
            dims.join(", "),
            width = width
        );
    }
}

fn dtype_name(id: u32) -> String {
    match fulcrum_gguf::DType::from_u32(id) {
        Some(d) => d.name().to_string(),
        None => format!("dtype{id}"),
    }
}

/// Параметры, которые нужны нашему графу: что есть, что подставим, чего нет.
///
/// Отдельным блоком от вердикта раскладки: тензоры в файле могут быть в
/// порядке, а метадата — нет (и наоборот), и человеку полезно видеть оба.
fn print_contract(c: &Contract) {
    out!("архитектура: {}", c.arch_name());
    let (miss, def, ok) = (
        c.params_in(State::Missing).len(),
        c.params_in(State::Default).len(),
        c.params_in(State::Present).len(),
    );
    out!("параметры:    {ok} есть, {def} по умолчанию, {miss} нет");
    for p in c.params_in(State::Missing) {
        out!("  ✗ {} — {}", p.key, p.what);
        out!("      {}", p.why);
    }
    for p in c.params_in(State::Default) {
        out!(
            "  ~ {} — {}; берём {}",
            p.key,
            p.what,
            p.used.as_deref().unwrap_or("?")
        );
    }
    for p in c.params_in(State::Present) {
        out!("  ✓ {} — {}", p.key, p.what);
    }
    for n in &c.notes {
        out!("  ! {n}");
    }
    out!("");
}

fn print_layout(r: &LayoutReport) {
    let verdict = match &r.verdict {
        Verdict::Load => "ЗАГРУЗИТСЯ".to_string(),
        Verdict::LoadWithNote(_) => "ЗАГРУЗИТСЯ (с оговоркой)".to_string(),
        Verdict::Reject(_) => "НЕ ЗАГРУЗИТСЯ".to_string(),
    };
    out!(
        "arch:   {} ({}, {} слоёв)",
        r.arch,
        if r.is_moe { "MoE" } else { "плотная" },
        r.n_layers
    );
    if r.is_moe {
        out!("эксперты: {} на слой", r.n_expert);
    }
    out!("вердикт: {verdict}");
    if let Some(why) = r.verdict.reason() {
        out!("причина: {why}");
    }
    if !r.bad_quants.is_empty() {
        out!("форматы без декванта:");
        for q in r.bad_quants.iter().take(10) {
            out!("  · {q}");
        }
        if r.bad_quants.len() > 10 {
            out!("  … ещё {}", r.bad_quants.len() - 10);
        }
    }
    if !r.extra.is_empty() {
        out!(
            "лишние тензоры: {} — пропускаются (например: {})",
            r.extra.len(),
            r.extra.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
        );
    }
    if !r.verdict.loads() {
        out!("подсказка: fulcrum inspect FILE --layout покажет метаданные и имена тензоров");
    }
}

fn layout_json(r: &LayoutReport, c: &Contract) -> String {
    let list = |v: &[String]| {
        v.iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect::<Vec<_>>()
            .join(",")
    };
    format!(
        "{{\"arch\":\"{}\",\"moe\":{},\"layers\":{},\"experts\":{},\"verdict\":\"{}\",\
\"reason\":{},\"missing\":[{}],\"bad_quants\":[{}],\"extra\":[{}]}}",
        json_escape(&r.arch),
        r.is_moe,
        r.n_layers,
        r.n_expert,
        r.verdict.name(),
        match r.verdict.reason() {
            Some(x) => format!("\"{}\"", json_escape(x)),
            None => "null".to_string(),
        },
        list(&r.missing),
        list(&r.bad_quants),
        list(&r.extra)
    )
    .trim_end_matches('}')
    .to_string()
        + &format!(
            ",\"arch_known\":{},\"params\":{},\"missing_params\":[{}],\"defaulted_params\":[{}],\"contract\":\"{}\"}}",
            c.arch.is_some(),
            params_json(c),
            list(&c.missing().iter().map(|p| p.key.clone()).collect::<Vec<_>>()),
            list(&c.defaulted().iter().map(|p| p.key.clone()).collect::<Vec<_>>()),
            json_escape(&c.summary())
        )
}

fn params_json(c: &Contract) -> String {
    let items: Vec<String> = c
        .params
        .iter()
        .map(|p| {
            format!(
                "{{\"key\":\"{}\",\"state\":\"{}\",\"used\":{}}}",
                json_escape(&p.key),
                p.state.code(),
                match &p.used {
                    Some(u) => format!("\"{}\"", json_escape(u)),
                    None => "null".to_string(),
                }
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn print_json(path: &str, g: &GgufFile, p: &Plan, hw: &[String]) {
    let rep = check_layout(g);
    let h = PlanHeader {
        file: path.to_string(),
        layout: Some(fulcrum_runtime::plan::LayoutSummary {
            verdict: rep.verdict.name().to_string(),
            reason: rep.verdict.reason().map(|r| r.to_string()),
            missing: rep.missing.clone(),
            bad_quants: rep.bad_quants.len(),
            extra: rep.extra.len(),
        }),
        gguf_version: g.version,
        tensors: g.tensors.len(),
        metadata: g.metadata.len(),
        hardware: hw.to_vec(),
    };
    out!("{}", p.to_json(&h));
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO: &str = "MemTotal:       32747256 kB\n\
MemFree:         1594820 kB\n\
MemAvailable:   10473284 kB\n\
Buffers:           65536 kB\n\
HugePages_Total:       0\n";

    #[test]
    fn meminfo_takes_available_not_total() {
        let m = parse_meminfo(MEMINFO).expect("разобрали");
        assert_eq!(m.total_mb, 31_979);
        assert_eq!(m.available_mb, 10_227);
        assert_eq!(m.usable(), 10_227, "занимать можно только доступное");
    }

    #[test]
    fn available_bigger_than_total_is_clamped() {
        // так бывает в контейнерах с подменённым /proc: MemAvailable из хоста
        let m = parse_meminfo("MemTotal: 100 kB\nMemAvailable: 900 kB\n").expect("разобрали");
        assert_eq!(m.usable(), 0, "100 kB → 0 МиБ");
    }

    #[test]
    fn missing_available_falls_back_to_total() {
        let m = parse_meminfo("MemTotal: 2048 kB\n").expect("разобрали");
        assert_eq!(m.total_mb, 2);
        assert_eq!(m.usable(), 2);
    }

    #[test]
    fn garbage_and_empty_are_rejected() {
        assert!(parse_meminfo("").is_none());
        assert!(parse_meminfo("SwapTotal: 100 kB\n").is_none(), "без MemTotal не о чем говорить");
    }

    #[test]
    fn flags_parse_and_override_detection() {
        let o = parse_args(
            ["--vram-mb", "15000", "--ram-mb", "24000", "--ctx=4096", "--kv", "q8_0"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        )
        .expect("флаги");
        assert_eq!(o.plan.vram_mb, 15_000);
        assert_eq!(o.plan.ram_mb, 24_000);
        assert_eq!(o.plan.ctx, 4096);
        assert!(o.ctx_given);
        assert_eq!(o.plan.kv, KvDtype::Q8_0);
    }

    #[test]
    fn bad_values_are_named() {
        let e = parse_args(vec!["--ctx".into(), "много".into()]).unwrap_err();
        assert!(e.contains("--ctx"), "{e}");
        let e = parse_args(vec!["--kv".into(), "q5_1".into()]).unwrap_err();
        assert!(e.contains("f32") && e.contains("q8_0"), "{e}");
        let e = parse_args(vec!["--nope".into()]).unwrap_err();
        assert!(e.contains("--nope"), "{e}");
    }
}
