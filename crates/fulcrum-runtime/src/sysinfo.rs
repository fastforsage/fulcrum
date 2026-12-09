//! Что процесс видит про железо: карты `/sys/class/drm`, `/proc/meminfo`.
//!
//! Живёт в рантайме, а не в сервере, потому что этим пользуются двое:
//! веб-монитор (`/api/stats`) и `fulcrum doctor`. Раньше выбор карты был
//! «первый `cardN` с amdgpu-интерфейсом» — и на машине с APU (iGPU `card0`,
//! 512 МиБ) монитор показывал именно её, а не MI50.

use std::path::{Path, PathBuf};

/// Каталог sysfs с картами: `FULCRUM_DRM_DIR` или `/sys/class/drm`.
pub fn drm_dir() -> PathBuf {
    std::env::var("FULCRUM_DRM_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/sys/class/drm"))
}

pub fn read_trim(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Одна карта DRM с тем, что нам нужно для метрик.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuCard {
    pub name: String,
    pub vram_total: Option<u64>,
    pub vram_used: Option<u64>,
    pub busy_percent: Option<u32>,
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
}

impl GpuCard {
    /// Дискретная карта: у iGPU либо нет `mem_info_vram_total`, либо он мал.
    pub fn dedicated(&self) -> bool {
        self.vram_total.unwrap_or(0) >= 1 << 30
    }

    pub fn describe(&self) -> String {
        let mib = |b: Option<u64>| match b {
            Some(v) => format!("{:.1} ГиБ", v as f64 / (1024.0 * 1024.0 * 1024.0)),
            None => "VRAM н/д".to_string(),
        };
        format!("{}: {}", self.name, mib(self.vram_total))
    }
}

/// Все карты `cardN` (без коннекторов вида `card0-eDP-1`).
pub fn gpu_cards_from(drm: &Path) -> Vec<GpuCard> {
    let mut names: Vec<PathBuf> = match std::fs::read_dir(drm) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                n.starts_with("card") && !n.contains('-')
            })
            .collect(),
        Err(_) => return Vec::new(),
    };
    names.sort();

    let mut out = Vec::new();
    for card in names {
        let dev = card.join("device");
        // карта без amdgpu-интерфейсов нам не интересна вовсе
        let has_amdgpu = dev.join("gpu_busy_percent").exists()
            || dev.join("mem_info_vram_total").exists()
            || dev.join("hwmon").exists();
        if !has_amdgpu {
            continue;
        }
        let mut c = GpuCard {
            name: card
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("card?")
                .to_string(),
            vram_total: read_trim(&dev.join("mem_info_vram_total")).and_then(|s| s.parse().ok()),
            vram_used: read_trim(&dev.join("mem_info_vram_used")).and_then(|s| s.parse().ok()),
            busy_percent: read_trim(&dev.join("gpu_busy_percent")).and_then(|s| s.parse().ok()),
            temp_c: None,
            power_w: None,
        };
        if let Ok(hwmon) = std::fs::read_dir(dev.join("hwmon")) {
            for e in hwmon.flatten() {
                let h = e.path();
                if c.temp_c.is_none() {
                    c.temp_c = read_trim(&h.join("temp1_input"))
                        .and_then(|s| s.parse::<f32>().ok())
                        .map(|milli| milli / 1000.0);
                }
                if c.power_w.is_none() {
                    // у части карт есть только мгновенная мощность
                    c.power_w = read_trim(&h.join("power1_average"))
                        .or_else(|| read_trim(&h.join("power1_input")))
                        .and_then(|s| s.parse::<f64>().ok())
                        .map(|micro| (micro / 1_000_000.0) as f32);
                }
            }
        }
        out.push(c);
    }
    out
}

pub fn gpu_cards() -> Vec<GpuCard> {
    gpu_cards_from(&drm_dir())
}

/// Какую карту показывать: дискретную (по объёму VRAM), а не первую попавшуюся.
pub fn pick_gpu(cards: &[GpuCard]) -> Option<GpuCard> {
    let best = cards
        .iter()
        .max_by_key(|c| (c.dedicated(), c.vram_total.unwrap_or(0), c.busy_percent.is_some()))
        .or_else(|| cards.first())?;
    Some(best.clone())
}

/// Метрики выбранной карты — то, что отдаёт `/api/stats`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuStats {
    /// Имя карты в sysfs (`card0`, `card1`) — чтобы было видно, что показано.
    pub card: String,
    pub busy_percent: Option<u32>,
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
}

pub fn collect_gpu_from(drm: &Path) -> Option<GpuStats> {
    let c = pick_gpu(&gpu_cards_from(drm))?;
    Some(GpuStats {
        card: c.name,
        busy_percent: c.busy_percent,
        temp_c: c.temp_c,
        power_w: c.power_w,
        vram_used: c.vram_used,
        vram_total: c.vram_total,
    })
}

pub fn collect_gpu() -> Option<GpuStats> {
    collect_gpu_from(&drm_dir())
}

/// Память и загрузка из `/proc`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SysStats {
    pub gpu: Option<GpuStats>,
    pub load1: f32,
    pub mem_used_kib: u64,
    pub mem_total_kib: u64,
    pub swap_used_kib: u64,
    pub swap_total_kib: u64,
    pub uptime_s: f64,
}

/// Мем-строка `/proc/meminfo` в КиБ.
fn meminfo_kib(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.trim_start_matches(':');
        rest.split_whitespace().next().and_then(|v| v.parse().ok())
    })
}

pub fn collect_sys() -> SysStats {
    let load1 = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(0.0);

    let mi = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let total = meminfo_kib(&mi, "MemTotal").unwrap_or(0);
    let avail = meminfo_kib(&mi, "MemAvailable").unwrap_or(total);
    let swap_total = meminfo_kib(&mi, "SwapTotal").unwrap_or(0);
    let swap_free = meminfo_kib(&mi, "SwapFree").unwrap_or(0);

    let uptime_s = std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(0.0);

    SysStats {
        gpu: collect_gpu(),
        load1,
        mem_used_kib: total.saturating_sub(avail),
        mem_total_kib: total,
        swap_used_kib: swap_total.saturating_sub(swap_free),
        swap_total_kib: swap_total,
        uptime_s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_card(root: &Path, name: &str, vram: Option<u64>, busy: bool, temp: Option<u32>) {
        let dev = root.join(name).join("device");
        std::fs::create_dir_all(&dev).unwrap();
        if let Some(v) = vram {
            std::fs::write(dev.join("mem_info_vram_total"), v.to_string()).unwrap();
            std::fs::write(dev.join("mem_info_vram_used"), (v / 2).to_string()).unwrap();
        }
        if busy {
            std::fs::write(dev.join("gpu_busy_percent"), "7").unwrap();
        }
        if let Some(t) = temp {
            let h = dev.join("hwmon").join("hwmon3");
            std::fs::create_dir_all(&h).unwrap();
            std::fs::write(h.join("temp1_input"), format!("{}", t * 1000)).unwrap();
            std::fs::write(h.join("power1_input"), "123000000").unwrap();
        }
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fulcrum-sysinfo-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn picks_discrete_card_not_the_apu() {
        let d = tmp("pick");
        fake_card(&d, "card0", Some(512 * 1024 * 1024), true, Some(39));
        fake_card(&d, "card1", Some(16 << 30), false, None);
        // коннектор — не карта
        std::fs::create_dir_all(d.join("card1-DP-1")).unwrap();

        let cards = gpu_cards_from(&d);
        assert_eq!(cards.len(), 2, "{cards:?}");
        let g = collect_gpu_from(&d).expect("карта есть");
        assert_eq!(g.card, "card1", "iGPU не должен перекрывать MI50");
        assert_eq!(g.vram_total, Some(16 << 30));
        assert_eq!(g.temp_c, None);
    }

    #[test]
    fn only_apu_still_reported() {
        let d = tmp("apu");
        fake_card(&d, "card0", Some(512 * 1024 * 1024), true, Some(39));
        let g = collect_gpu_from(&d).expect("карта есть");
        assert_eq!(g.card, "card0");
        assert_eq!(g.busy_percent, Some(7));
        assert_eq!(g.temp_c, Some(39.0));
    }

    #[test]
    fn no_cards_no_metrics() {
        let d = tmp("none");
        assert!(collect_gpu_from(&d).is_none());
        assert!(gpu_cards_from(&d).is_empty());
        assert!(collect_gpu_from(&d.join("нет-такого")).is_none());
    }

    #[test]
    fn power_falls_back_to_input() {
        let d = tmp("power");
        fake_card(&d, "card0", Some(8 << 30), true, Some(45));
        let g = collect_gpu_from(&d).expect("карта есть");
        assert!((g.power_w.unwrap() - 123.0).abs() < 0.01, "{:?}", g.power_w);
    }

    #[test]
    fn meminfo_parsing() {
        let text = "MemTotal:       31960000 kB\nMemAvailable:    9000000 kB\n\
                    SwapTotal:       8000000 kB\nSwapFree:        7000000 kB\n";
        assert_eq!(meminfo_kib(text, "MemTotal"), Some(31960000));
        assert_eq!(meminfo_kib(text, "MemAvailable"), Some(9000000));
        assert_eq!(meminfo_kib(text, "SwapFree"), Some(7000000));
        assert_eq!(meminfo_kib(text, "Нет"), None);
    }

    #[test]
    fn dedicated_threshold() {
        let small = GpuCard { vram_total: Some(512 << 20), ..Default::default() };
        let big = GpuCard { vram_total: Some(16 << 30), ..Default::default() };
        assert!(!small.dedicated());
        assert!(big.dedicated());
        assert!(small.describe().contains("0.5"), "{}", small.describe());
    }
}
