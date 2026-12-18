//! `fulcrum doctor` — «что здесь работает, а что нет».
//!
//! Отвечает на вопрос, который возникает сразу после `docker compose up`:
//! контейнер поднялся, страница открылась — а GPU считается? а модели видны?
//! а `mlock` вообще разрешён? Каждая строка — отдельная проверка с вердиктом
//! (✅ / ⚠️ / ❌) и рецептом, если что-то не так.
//!
//! Проверки намеренно не падают: диагностика обязана досказать до конца, даже
//! если `/dev/kfd` нет вовсе. Код возврата — 1, если есть хоть один ❌.

use std::path::Path;

use fulcrum_runtime::mlock;
use fulcrum_runtime::plan::{KvDtype, ModelFacts, Plan, PlanOpts};
use fulcrum_runtime::sysinfo::{self, GpuCard};

/// Насколько всё плохо.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Ok,
    Warn,
    Bad,
}

impl Level {
    pub fn icon(self) -> &'static str {
        match self {
            Level::Ok => "✅",
            Level::Warn => "⚠️",
            Level::Bad => "❌",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Level::Ok => "ok",
            Level::Warn => "warn",
            Level::Bad => "bad",
        }
    }
}

/// Одна проверка.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub level: Level,
    /// Короткое имя проверки: «GPU», «модели», «mlock».
    pub title: String,
    /// Что именно увидели.
    pub detail: String,
    /// Что делать, если не ok.
    pub fix: Option<String>,
}

impl Check {
    pub fn ok(title: &str, detail: impl Into<String>) -> Check {
        Check { level: Level::Ok, title: title.into(), detail: detail.into(), fix: None }
    }
    pub fn warn(title: &str, detail: impl Into<String>, fix: impl Into<String>) -> Check {
        Check {
            level: Level::Warn,
            title: title.into(),
            detail: detail.into(),
            fix: Some(fix.into()),
        }
    }
    pub fn bad(title: &str, detail: impl Into<String>, fix: impl Into<String>) -> Check {
        Check {
            level: Level::Bad,
            title: title.into(),
            detail: detail.into(),
            fix: Some(fix.into()),
        }
    }

    /// Строка для терминала: `✅ GPU   card1 · 16.0 ГиБ · 39 °C`.
    pub fn line(&self) -> String {
        format!("{} {:<10} {}", self.level.icon(), self.title, self.detail)
    }

    fn json(&self) -> String {
        format!(
            "{{\"level\":\"{}\",\"title\":\"{}\",\"detail\":\"{}\",\"fix\":{}}}",
            self.level.name(),
            esc(&self.title),
            esc(&self.detail),
            match &self.fix {
                Some(f) => format!("\"{}\"", esc(f)),
                None => "null".to_string(),
            }
        )
    }
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn gib(bytes: u64) -> String {
    format!("{:.1} ГиБ", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn mib(bytes: u64) -> String {
    format!("{:.0} МиБ", bytes as f64 / (1024.0 * 1024.0))
}

/// Размер в удобных единицах: модель на 20 ГБ не должна выглядеть «0.0 ГиБ»,
/// а 34-килобайтное ядро — «0 МиБ» (именно так `doctor` и показывал `.hsaco`).
fn size(bytes: u64) -> String {
    const KIB: u64 = 1 << 10;
    if bytes >= 1 << 30 {
        gib(bytes)
    } else if bytes >= 1 << 20 {
        mib(bytes)
    } else if bytes >= KIB {
        format!("{:.0} КиБ", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} Б")
    }
}

// ---------- отдельные проверки (чистые, чтобы их можно было тестировать) ----------

/// Модели: каталог `FULCRUM_MODELS_DIR` (по умолчанию `/models`).
pub fn models_check(dir: &Path) -> Check {
    let mut files: Vec<(String, u64)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("gguf") {
                continue;
            }
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
            files.push((name, e.metadata().map(|m| m.len()).unwrap_or(0)));
        }
    }
    files.sort_by(|a, b| b.1.cmp(&a.1));

    if !dir.is_dir() {
        return Check::bad(
            "модели",
            format!("каталога {} нет", dir.display()),
            "смонтируйте его: `-v /путь/к/моделям:/models:ro` (в compose — `MODELS_DIR=...`)",
        );
    }
    if files.is_empty() {
        return Check::warn(
            "модели",
            format!("{} пуст — ни одного *.gguf", dir.display()),
            "положите .gguf рядом или задайте `MODELS_DIR=/где/лежат/модели`",
        );
    }
    let total: u64 = files.iter().map(|(_, s)| *s).sum();
    let head: Vec<String> = files
        .iter()
        .take(3)
        .map(|(n, s)| format!("{n} ({})", size(*s)))
        .collect();
    Check::ok(
        "модели",
        format!(
            "{}: {} файл(ов), {}{}",
            dir.display(),
            files.len(),
            size(total),
            if head.is_empty() { String::new() } else { format!(" · {}", head.join(", ")) }
        ),
    )
}

/// GPU: какие карты видны и какую выберет движок.
pub fn gpu_check(cards: &[GpuCard]) -> Check {
    if cards.is_empty() {
        return Check::bad(
            "GPU",
            "в sysfs нет ни одной amdgpu-карты",
            "нужен драйвер amdgpu на хосте и монтирование: `-v /sys/class/drm:/sys/class/drm:ro`",
        );
    }
    let chosen = sysinfo::pick_gpu(cards).expect("карты есть");
    let list: Vec<String> = cards.iter().map(|c| c.describe()).collect();
    let detail = format!(
        "{} (выбрана {}){}",
        list.join(", "),
        chosen.name,
        match (chosen.temp_c, chosen.power_w) {
            (Some(t), Some(p)) => format!(" · {t:.0} °C · {p:.0} Вт"),
            (Some(t), None) => format!(" · {t:.0} °C"),
            (None, Some(p)) => format!(" · {p:.0} Вт"),
            (None, None) => " · без hwmon".to_string(),
        }
    );
    if chosen.dedicated() {
        Check::ok("GPU", detail)
    } else {
        Check::warn(
            "GPU",
            format!("{detail} — ни одной дискретной карты"),
            "для расчёта нужна карта с VRAM (MI50): проверьте `rocm-smi` на хосте",
        )
    }
}

/// `/dev/kfd` и `/dev/dri` — без них HIP не поедет вообще.
pub fn devices_check(kfd: &Path, dri: &Path) -> Check {
    let kfd_ok = kfd.exists();
    let mut render = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dri) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n.starts_with("renderD") {
                render.push(n);
            }
        }
    }
    if !kfd_ok {
        return Check::bad(
            "devices",
            format!("{} нет", kfd.display()),
            "пробросьте устройства: `--device=/dev/kfd --device=/dev/dri` (в compose блок `devices`)",
        );
    }
    if render.is_empty() {
        return Check::bad(
            "devices",
            format!("{}: нет файлов renderD*", dri.display()),
            "проверьте `ls -l /dev/dri` на хосте и права групп video/render",
        );
    }
    // файл есть — а открыть можно? именно тут видно проблему с группами
    match std::fs::File::open(kfd) {
        Ok(_) => Check::ok("devices", format!("/dev/kfd открывается, {}", render.join(", "))),
        Err(e) => Check::warn(
            "devices",
            format!("/dev/kfd есть, но не открывается: {e}"),
            "права: gid групп video/render хоста в `group_add`, либо `user: \"0:0\"`",
        ),
    }
}

/// HIP: грузится ли библиотека и сколько устройств видит.
pub fn hip_check() -> Check {
    match fulcrum_hip::Hip::load() {
        Ok(hip) => {
            let ver = hip.version_string().unwrap_or_else(|| "?".to_string());
            match hip.devices() {
                Ok(devs) if !devs.is_empty() => {
                    let names: Vec<String> = devs
                        .iter()
                        .map(|d| {
                            format!("{} ({:.1} ГиБ)", d.name, d.vram_total as f64 / (1u64 << 30) as f64)
                        })
                        .collect();
                    Check::ok("HIP", format!("libamdhip64 {ver} · {}", names.join(", ")))
                }
                Ok(_) => Check::bad(
                    "HIP",
                    format!("библиотека есть ({ver}), но устройств 0"),
                    "карта не видна процессу: `/dev/kfd` (см. выше) и ROCm, собранная под gfx906",
                ),
                Err(e) => Check::warn(
                    "HIP",
                    format!("библиотека загрузилась, устройства не опросились: {e}"),
                    "часто это права на /dev/kfd; проверьте `fulcrum devices`",
                ),
            }
        }
        Err(e) => Check::bad(
            "HIP",
            format!("libamdhip64 не загрузилась: {e}"),
            "нужна ROCm с gfx906: образ `fulcrum:gfx906` (ROCm внутри) или `FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so`",
        ),
    }
}

/// rocBLAS — необязательный ускоритель **плотных f32** GEMV.
///
/// Поэтому «нет rocBLAS» — предупреждение, а не ошибка: квантованные веса
/// (IQ4_XS/Q4_K/Q6_K) всё равно считают наши `dp4a`-ядра, у rocBLAS нет шкал на
/// блок. Если же он есть, плотный путь идёт через него.
pub fn rocblas_check() -> Check {
    match fulcrum_hip::rocblas::Rocblas::load() {
        Ok(rb) => Check::ok(
            "rocBLAS",
            format!(
                "{} · {} (пойдёт на плотные f32; квантованные — мимо: нет шкал на блок)",
                rb.lib(),
                rb.version().unwrap_or_else(|| "версия не сообщается".into())
            ),
        ),
        Err(e) => Check::warn(
            "rocBLAS",
            "не найден — плотные f32 считает наше ядро (медленнее), квантованные это не задевает",
            format!("{}. Выключить принудительно: `FULCRUM_ROCBLAS=0`", e.trim_end_matches('.')),
        ),
    }
}

/// Ядро `gemv` для gfx906: есть ли `.hsaco` и та ли это архитектура.
pub fn hsaco_check(path: &Path) -> Check {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            return Check::bad(
                "hsaco",
                format!("{}: {e}", path.display()),
                "соберите ядро: `./scripts/build-hip.sh` (на хосте с ROCm) и задайте `FULCRUM_HSACO`",
            )
        }
    };
    // ISA-строка (gfx906) лежит в метаданных ELF как обычный текст
    let arch = if contains(&bytes, b"gfx906") {
        "gfx906"
    } else if contains(&bytes, b"gfx90a") {
        "gfx90a"
    } else if contains(&bytes, b"gfx1030") {
        "gfx1030"
    } else {
        "архитектура не распознана"
    };
    if arch == "gfx906" {
        Check::ok("hsaco", format!("{} · {} · {arch}", path.display(), size(bytes.len() as u64)))
    } else {
        Check::warn(
            "hsaco",
            format!("{} · {arch}", path.display()),
            "ядро собрано под другую карту: пересоберите `./scripts/build-hip.sh` на этой машине",
        )
    }
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// `mlock`: лимит и реальная попытка зафиксировать 1 МиБ.
pub fn mlock_check(limit_bytes: Option<u64>, locked_ok: bool, error: Option<&str>) -> Check {
    let limit = match limit_bytes {
        Some(0) => "без лимита".to_string(),
        Some(v) => mib(v),
        None => "лимит неизвестен".to_string(),
    };
    if locked_ok {
        Check::ok("mlock", format!("лимит {limit}, 1 МиБ фиксируется"))
    } else {
        Check::warn(
            "mlock",
            format!(
                "лимит {limit}, фиксация не удалась{}",
                error.map(|e| format!(": {e}")).unwrap_or_default()
            ),
            "`ulimit -l unlimited` или `ulimits: memlock: -1` в compose — иначе `--mlock` фиксирует 0 байт",
        )
    }
}

/// Память и своп.
pub fn ram_check(total_kib: u64, used_kib: u64, swap_used_kib: u64, swap_total_kib: u64) -> Check {
    if total_kib == 0 {
        return Check::warn("RAM", "/proc/meminfo недоступен", "в контейнере нужен /proc");
    }
    let total = gib(total_kib * 1024);
    let free = gib(total_kib.saturating_sub(used_kib) * 1024);
    let swap = if swap_total_kib == 0 {
        "свопа нет".to_string()
    } else {
        format!("своп {:.1}/{:.1} ГиБ", swap_used_kib as f64 / 1048576.0, swap_total_kib as f64 / 1048576.0)
    };
    if total_kib.saturating_sub(used_kib) < 2 * 1024 * 1024 {
        Check::warn(
            "RAM",
            format!("{free} свободно из {total}, {swap}"),
            "для модели в RAM нужно больше: закройте лишнее или уменьшите число экспертов в RAM",
        )
    } else {
        Check::ok("RAM", format!("{free} свободно из {total}, {swap}"))
    }
}

/// Модель из `FULCRUM_MODEL`: читается ли шапка и влезает ли она.
pub fn model_check(path: &Path) -> Check {
    if !path.exists() {
        return Check::bad(
            "модель",
            format!("FULCRUM_MODEL={} — файла нет", path.display()),
            "проверьте имя файла внутри `/models` (регистр!) или запустите без модели: монитор и «анализ» работают и так",
        );
    }
    let g = match fulcrum_gguf::GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => return Check::bad("модель", format!("{}: {e}", path.display()), "файл битый или это не GGUF"),
    };
    let facts = match ModelFacts::from_gguf(&g) {
        Ok(f) => f,
        Err(e) => return Check::bad("модель", format!("шапка не разобралась: {e}"), "проверьте файл: `fulcrum inspect`"),
    };
    let plan = Plan::compute(
        facts.clone(),
        PlanOpts { ctx: facts.ctx, kv: KvDtype::F32, ..Default::default() },
    );
    let moe = facts.n_experts_total > 0;
    let detail = format!(
        "{} · {} · {} · нужно RAM {}",
        facts.arch,
        if moe {
            format!("MoE, {} экспертов", facts.n_experts_total)
        } else {
            "плотная".to_string()
        },
        plan.placement.name(),
        gib(plan.ram_needed)
    );
    if facts.supported_arch {
        Check::ok("модель", detail)
    } else {
        Check::bad(
            "модель",
            format!("{detail} — архитектура не поддержана"),
            "см. `fulcrum inspect --json`; чужие графы (gemma/deepseek/phi) отвергаются намеренно",
        )
    }
}

/// Контракт модели: хватает ли файлу параметров и тензоров для нашего графа.
///
/// Отдельная проверка от `model_check` намеренно: та отвечает «влезет ли»,
/// эта — «чего не хватает». В `doctor --json` это разные строки, и по ним
/// видно, чинить надо файл или железо.
pub fn contract_check(path: &Path) -> Check {
    let c = match fulcrum_runtime::contract::of_path(path) {
        Ok(c) => c,
        Err(e) => {
            return Check::bad(
                "контракт",
                format!("шапка не прочиталась: {e}"),
                "файл битый или это не GGUF: `fulcrum inspect FILE --check`",
            )
        }
    };
    match c.error() {
        None => {
            let defaults: Vec<String> = c
                .defaulted()
                .iter()
                .map(|p| p.key.clone())
                .collect();
            let detail = if defaults.is_empty() {
                format!("{} · всё задано явно", c.summary())
            } else {
                format!("{} · по умолчанию: {}", c.summary(), defaults.join(", "))
            };
            Check::ok("контракт", detail)
        }
        Some(err) => {
            let summary = err.lines().next().unwrap_or("не подходит").to_string();
            let missing: Vec<String> = c
                .missing()
                .iter()
                .map(|p| p.key.clone())
                .chain(c.missing_tensors().iter().map(|t| t.to_string()))
                .take(6)
                .collect();
            Check::bad(
                "контракт",
                format!(
                    "{}: {}",
                    summary.trim_start_matches("файл не подходит движку: "),
                    if missing.is_empty() { "см. причину".to_string() } else { missing.join(", ") }
                ),
                "полный список и подсказки: `fulcrum inspect FILE --check`",
            )
        }
    }
}

/// Лимит `RLIMIT_MEMLOCK` процесса (КиБ) — для честного отчёта о `mlock`.
pub fn memlock_limit_bytes() -> Option<u64> {
    #[repr(C)]
    struct RLimit {
        cur: u64,
        max: u64,
    }
    extern "C" {
        fn getrlimit(resource: i32, rlim: *mut RLimit) -> i32;
    }
    const RLIMIT_MEMLOCK: i32 = 8; // linux, x86-64/aarch64
    let mut r = RLimit { cur: 0, max: 0 };
    // SAFETY: указатель на локальную структуру нужного размера.
    let rc = unsafe { getrlimit(RLIMIT_MEMLOCK, &mut r) };
    if rc != 0 {
        return None;
    }
    // RLIM_INFINITY = !0
    Some(if r.cur == u64::MAX { 0 } else { r.cur })
}

fn mlock_probe() -> (Option<u64>, bool, Option<String>) {
    let limit = memlock_limit_bytes();
    let buf = vec![0u8; 1024 * 1024];
    let ranges = [(0usize, buf.len())];
    let rep = mlock::lock_ranges(buf.as_ptr(), &ranges);
    mlock::unlock_ranges(buf.as_ptr(), &ranges);
    (limit, rep.full(), rep.error)
}

// ---------- сборка всего отчёта ----------

/// Все проверки в порядке «сначала то, без чего не поедет».
pub fn run_checks() -> Vec<Check> {
    let models_dir = std::env::var("FULCRUM_MODELS_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/models"));

    let cards = sysinfo::gpu_cards();
    let (limit, locked, err) = mlock_probe();
    let mem = sysinfo::collect_sys();

    let mut checks = vec![
        models_check(&models_dir),
        gpu_check(&cards),
        devices_check(Path::new("/dev/kfd"), Path::new("/dev/dri")),
        hip_check(),
        rocblas_check(),
        hsaco_check(&hsaco_path()),
        mlock_check(limit, locked, err.as_deref()),
        ram_check(
            mem.mem_total_kib,
            mem.mem_used_kib,
            mem.swap_used_kib,
            mem.swap_total_kib,
        ),
    ];
    if let Some(p) = std::env::var("FULCRUM_MODEL").ok().filter(|s| !s.trim().is_empty()) {
        checks.push(model_check(Path::new(&p)));
        checks.push(contract_check(Path::new(&p)));
    }
    checks
}

fn hsaco_path() -> std::path::PathBuf {
    std::env::var("FULCRUM_HSACO")
        .or_else(|_| std::env::var("FULCRUM_HIP_MODULE"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/usr/local/lib/fulcrum/gemv_f32.hsaco"))
}

fn summary(checks: &[Check]) -> String {
    let ok = checks.iter().filter(|c| c.level == Level::Ok).count();
    let warn = checks.iter().filter(|c| c.level == Level::Warn).count();
    let bad = checks.iter().filter(|c| c.level == Level::Bad).count();
    let verdict = if bad == 0 && warn == 0 {
        "всё на месте".to_string()
    } else if bad == 0 {
        format!("{warn} предупреждени(й) — работать можно")
    } else {
        format!("{bad} проблем(ы) — что-то не поедет")
    };
    format!("{ok} ok · {warn} ⚠️ · {bad} ❌ — {verdict}")
}

/// Точка входа CLI.
pub fn run(args: Vec<String>) {
    let json = args.iter().any(|a| a == "--json");
    let checks = run_checks();

    if json {
        let items: Vec<String> = checks.iter().map(|c| c.json()).collect();
        out!("{{\"checks\":[{}],\"summary\":\"{}\"}}", items.join(","), esc(&summary(&checks)));
    } else {
        out!("Fulcrum doctor — что работает, а что нет\n");
        for c in &checks {
            out!("{}", c.line());
            if let Some(fix) = &c.fix {
                if c.level != Level::Ok {
                    out!("             └─ {fix}");
                }
            }
        }
        out!("\n{}", summary(&checks));
        let bad: Vec<&Check> = checks.iter().filter(|c| c.level == Level::Bad).collect();
        if !bad.is_empty() {
            out!("\nБез этого генерации не будет:");
            for c in bad {
                out!("  · {}", c.title);
            }
        }
        out!(
            "\nПодробнее: `fulcrum inspect <файл>.gguf --ctx 8192`, `fulcrum devices`, docs/DEPLOY.md §6"
        );
    }

    if checks.iter().any(|c| c.level == Level::Bad) {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fulcrum-doctor-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn models_dir_states() {
        let d = tmp("models");
        let empty = models_check(&d);
        assert_eq!(empty.level, Level::Warn, "{:?}", empty);
        assert!(empty.detail.contains("ни одного"), "{}", empty.detail);

        std::fs::write(d.join("a.gguf"), vec![0u8; 1024]).unwrap();
        std::fs::write(d.join("b.gguf"), vec![0u8; 2048]).unwrap();
        std::fs::write(d.join("readme.txt"), b"x").unwrap();
        let ok = models_check(&d);
        assert_eq!(ok.level, Level::Ok);
        assert!(ok.detail.contains("2 файл"), "{}", ok.detail);
        // крупные первыми
        assert!(ok.detail.find("b.gguf").unwrap() < ok.detail.find("a.gguf").unwrap());

        let none = models_check(&d.join("нет-такого"));
        assert_eq!(none.level, Level::Bad);
        assert!(none.fix.unwrap().contains("MODELS_DIR"));
    }

    #[test]
    fn gpu_picks_dedicated_and_warns_without_one() {
        let apu = GpuCard {
            name: "card0".into(),
            vram_total: Some(512 << 20),
            temp_c: Some(39.0),
            ..Default::default()
        };
        let mi50 = GpuCard {
            name: "card1".into(),
            vram_total: Some(16 << 30),
            power_w: Some(120.0),
            ..Default::default()
        };
        let c = gpu_check(&[apu.clone(), mi50]);
        assert_eq!(c.level, Level::Ok);
        assert!(c.detail.contains("card1") && c.detail.contains("16.0"), "{}", c.detail);

        let only_apu = gpu_check(&[apu]);
        assert_eq!(only_apu.level, Level::Warn, "{}", only_apu.detail);

        let none = gpu_check(&[]);
        assert_eq!(none.level, Level::Bad);
    }

    #[test]
    fn devices_check_reports_missing_kfd() {
        let d = tmp("dev");
        let c = devices_check(&d.join("kfd"), &d);
        assert_eq!(c.level, Level::Bad);
        assert!(c.fix.unwrap().contains("/dev/kfd"));
    }

    #[test]
    fn hsaco_check_says_where_to_get_it() {
        let d = tmp("hsaco");
        let missing = hsaco_check(&d.join("x.hsaco"));
        assert_eq!(missing.level, Level::Bad);
        assert!(missing.fix.unwrap().contains("build-hip"));

        // «ELF» с ISA-строкой внутри
        let mut fake = vec![0x7f, b'E', b'L', b'F'];
        fake.extend_from_slice(b"....amdgcn-amd-amdhsa--gfx906....");
        std::fs::write(d.join("good.hsaco"), &fake).unwrap();
        let good = hsaco_check(&d.join("good.hsaco"));
        assert_eq!(good.level, Level::Ok, "{}", good.detail);
        assert!(good.detail.contains("gfx906"));

        std::fs::write(d.join("bad.hsaco"), b"ELF....gfx1030").unwrap();
        let bad = hsaco_check(&d.join("bad.hsaco"));
        assert_eq!(bad.level, Level::Warn);
        assert!(bad.detail.contains("gfx1030"), "{}", bad.detail);
    }

    #[test]
    fn size_of_a_kernel_is_not_zero() {
        // `.hsaco` — десятки килобайт; в МиБ с одним знаком он печатался «0 МиБ».
        assert_eq!(size(34 * 1024), "34 КиБ");
        assert_eq!(size(512), "512 Б");
        assert_eq!(size(3 << 20), "3 МиБ");
        assert_eq!(size(2 << 30), "2.0 ГиБ");
    }

    #[test]
    fn mlock_check_is_honest() {
        let ok = mlock_check(Some(64 << 20), true, None);
        assert_eq!(ok.level, Level::Ok);
        assert!(ok.detail.contains("64 МиБ"), "{}", ok.detail);

        let no = mlock_check(Some(64 << 10), false, Some("Cannot allocate memory"));
        assert_eq!(no.level, Level::Warn);
        assert!(no.detail.contains("Cannot allocate memory"));
        assert!(no.fix.unwrap().contains("memlock"));

        let unlimited = mlock_check(Some(0), true, None);
        assert!(unlimited.detail.contains("без лимита"), "{}", unlimited.detail);
    }

    #[test]
    fn ram_check_flags_low_memory() {
        let low = ram_check(30 * 1024 * 1024, 29 * 1024 * 1024, 0, 0);
        assert_eq!(low.level, Level::Warn);
        assert!(low.detail.contains("свопа нет"), "{}", low.detail);

        let fine = ram_check(30 * 1024 * 1024, 10 * 1024 * 1024, 100, 2048);
        assert_eq!(fine.level, Level::Ok);
        assert!(fine.detail.contains("своп"), "{}", fine.detail);
    }

    #[test]
    fn summary_counts_levels() {
        let checks = vec![
            Check::ok("a", "x"),
            Check::warn("b", "y", "z"),
            Check::bad("c", "w", "v"),
        ];
        let s = summary(&checks);
        assert!(s.contains("1 ok") && s.contains("1 ⚠️") && s.contains("1 ❌"), "{s}");
        assert!(s.contains("не поедет"), "{s}");
    }

    #[test]
    fn json_is_parseable_and_escapes() {
        let c = Check::warn("цитата", "он сказал \"нет\"\nи ушёл", "fix");
        let j = c.json();
        assert!(j.starts_with('{') && j.ends_with('}'), "{j}");
        assert!(!j.contains('\n'), "{j}");
        assert!(j.contains("\\\"нет\\\""), "{j}");
        assert!(j.contains("\"level\":\"warn\""), "{j}");
        assert!(Check::ok("t", "d").json().contains("\"fix\":null"));
    }

    #[test]
    fn line_starts_with_icon() {
        let l = Check::ok("GPU", "card1").line();
        assert!(l.starts_with("✅"));
        assert!(Check::bad("x", "y", "z").line().starts_with("❌"));
    }
}
