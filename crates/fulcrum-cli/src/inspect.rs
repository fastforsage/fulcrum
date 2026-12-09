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
use fulcrum_runtime::plan::{KvDtype, ModelFacts, Placement, Plan, PlanOpts};

use crate::trunc;

/// Что попросили распечатать сверх обычного.
#[derive(Debug, Default)]
pub struct InspectOpts {
    pub json: bool,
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
pub fn detect_hardware(o: &mut InspectOpts) -> Vec<String> {
    let mut notes = Vec::new();
    if o.plan.vram_mb == 0 {
        match fulcrum_hip::Hip::load().and_then(|h| h.devices()) {
            Ok(devs) if !devs.is_empty() => {
                let d = &devs[0];
                o.plan.vram_mb = (d.vram_total / (1024 * 1024)) as u64;
                notes.push(format!(
                    "VRAM: {} — {} МиБ (взято из HIP)",
                    d.name, o.plan.vram_mb
                ));
            }
            _ => {
                notes.push("VRAM: HIP недоступен, считаю как 0 (укажите --vram-mb)".to_string());
            }
        }
    }
    if o.plan.ram_mb == 0 {
        if let Some(mb) = read_meminfo_mb() {
            o.plan.ram_mb = mb;
            notes.push(format!("RAM: {mb} МиБ (MemTotal)"));
        }
    }
    notes
}

fn read_meminfo_mb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

pub fn run(path: &str, args: Vec<String>) {
    let mut o = match parse_args(args) {
        Ok(o) => o,
        Err(e) if e == "help" => {
            out!("usage: fulcrum inspect <file.gguf> [--vram-mb N] [--ram-mb N] [--ctx N]");
            out!("                       [--kv f32|q8_0] [--reserve-mb N] [--eff 0.25]");
            out!("                       [--bandwidth GB/s] [--json] [--tensors] [--metadata]");
            out!("");
            out!("  без --vram-mb берёт объём карты из HIP, RAM — из /proc/meminfo");
            return;
        }
        Err(e) => {
            eprintln!("ошибка: {e}");
            std::process::exit(2);
        }
    };

    let g = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("ошибка: {path}: {e}");
            std::process::exit(1);
        }
    };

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
            "поддерживается"
        } else {
            "НЕ поддерживается (умеем llama, qwen3, qwen3moe)"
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

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn print_json(path: &str, g: &GgufFile, p: &Plan, hw: &[String]) {
    let f = &p.facts;
    let unsupported: Vec<String> = f.unsupported.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
    let advice: Vec<String> = p.advice.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
    let hw: Vec<String> = hw.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
    out!(
        "{{\"file\":\"{}\",\"gguf_version\":{},\"tensors\":{},\"metadata\":{},\
\"arch\":\"{}\",\"supported_arch\":{},\"layers\":{},\"experts\":{},\"experts_used\":{},\
\"experts_total\":{},\"dense_bytes\":{},\"expert_bytes\":{},\"router_bytes\":{},\
\"file_bytes\":{},\"unsupported\":[{}],\"ctx\":{},\"kv\":\"{}\",\
\"vram_mb\":{},\"reserve_mb\":{},\"ram_mb\":{},\"fixed_vram\":{},\"expert_slots\":{},\
\"experts_in_ram\":{},\"ram_needed\":{},\"placement\":\"{}\",\"bytes_per_token\":{},\
\"tps_plan\":{:.2},\"tps_all_vram\":{:.2},\"tps_cpu_branch\":{:.2},\
\"eff\":{:.3},\"hardware\":[{}],\"advice\":[{}]}}",
        json_escape(path),
        g.version,
        g.tensors.len(),
        g.metadata.len(),
        json_escape(&f.arch),
        f.supported_arch,
        f.n_layers,
        f.n_expert,
        f.n_expert_used,
        f.n_experts_total,
        f.dense_bytes,
        f.expert_bytes,
        f.router_bytes,
        f.file_bytes,
        unsupported.join(","),
        p.ctx,
        p.kv.name(),
        p.vram_mb,
        p.reserve_mb,
        p.ram_mb,
        p.fixed_vram,
        p.expert_slots,
        p.experts_in_ram,
        p.ram_needed,
        p.placement.name(),
        p.bytes_per_token,
        p.tps_plan,
        p.tps_all_vram,
        p.tps_cpu_branch,
        p.eff,
        hw.join(","),
        advice.join(",")
    );
}
