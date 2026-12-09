//! Fulcrum E3-в — лёгкий веб-монитор.
//!
//! `fulcrum serve [bind]` — один TCP-листенер, два роута:
//! `/` — одна HTML-страница (карточки GPU/CPU, авто-обновление1 сек),
//! `/api/stats` — JSON из sysfs amdgpu (`gpu_busy_percent`, hwmon, VRAM)
//! и `/proc` (loadavg, meminfo, uptime). Ноль крейтов, zero deps.

use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;

// ---------- метрики ----------

#[derive(Debug, Clone, PartialEq)]
pub struct GpuStats {
    pub busy_percent: Option<u32>,
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SysStats {
    pub gpu: Option<GpuStats>,
    pub load1: f32,
    pub mem_used_kib: u64,
    pub mem_total_kib: u64,
    pub uptime_s: f64,
}

fn read_trim(path: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Первый `/sys/class/drm/cardN` с amdgpu-интерфейсом (без card0-eDP-1).
fn drm_card() -> Option<PathBuf> {
    let mut cards: Vec<PathBuf> = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.starts_with("card") && !name.contains('-')
        })
        .collect();
    cards.sort();
    cards.into_iter().find(|c| {
        c.join("device/gpu_busy_percent").exists()
            || c.join("device/mem_info_vram_total").exists()
    })
}

pub fn collect_gpu() -> Option<GpuStats> {
    let card = drm_card()?;
    let dev = card.join("device");

    let busy_percent = read_trim(&dev.join("gpu_busy_percent")).and_then(|s| s.parse().ok());

    let mut temp_c = None;
    let mut power_w = None;
    if let Ok(hwmon) = std::fs::read_dir(dev.join("hwmon")) {
        for e in hwmon.flatten() {
            let h = e.path();
            if temp_c.is_none() {
                temp_c = read_trim(&h.join("temp1_input")).and_then(|s| {
                    s.parse::<f32>().ok().map(|milli| milli / 1000.0)
                });
            }
            if power_w.is_none() {
                power_w = read_trim(&h.join("power1_average")).and_then(|s| {
                    s.parse::<f64>().ok().map(|micro| (micro / 1_000_000.0) as f32)
                });
            }
        }
    }

    let vram_used = read_trim(&dev.join("mem_info_vram_used")).and_then(|s| s.parse().ok());
    let vram_total = read_trim(&dev.join("mem_info_vram_total")).and_then(|s| s.parse().ok());

    Some(GpuStats { busy_percent, temp_c, power_w, vram_used, vram_total })
}

pub fn collect_sys() -> SysStats {
    let load1 = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(0.0);

    let (mut used, mut total) = (0u64, 0u64);
    if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
        for line in mi.lines() {
            if let Some(v) = line.strip_prefix("MemTotal:") {
                total = v.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("MemAvailable:") {
                let avail: u64 = v.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0);
                used = total.saturating_sub(avail);
            }
        }
    }

    let uptime_s = std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(0.0);

    SysStats { gpu: collect_gpu(), load1, mem_used_kib: used, mem_total_kib: total, uptime_s }
}

// ---------- JSON (вручную, без serde) ----------

fn opt_num<T: std::fmt::Display>(v: Option<T>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

pub fn stats_json(s: &SysStats) -> String {
    let gpu = match &s.gpu {
        Some(g) => format!(
            "{{\"busy\":{},\"temp_c\":{},\"power_w\":{},\"vram_used\":{},\"vram_total\":{}}}",
            opt_num(g.busy_percent),
            opt_num(g.temp_c),
            opt_num(g.power_w),
            opt_num(g.vram_used),
            opt_num(g.vram_total)
        ),
        None => "null".to_string(),
    };
    format!(
        "{{\"gpu\":{},\"cpu\":{{\"load1\":{:.2},\"mem_used_kib\":{},\"mem_total_kib\":{}}},\"uptime_s\":{:.1}}}",
        gpu, s.load1, s.mem_used_kib, s.mem_total_kib, s.uptime_s
    )
}

// ---------- HTTP ----------

pub const PAGE: &str = r#"<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fulcrum monitor</title>
<style>
body{margin:0;background:#0d1117;color:#e6edf3;font:14px/1.45 system-ui,sans-serif}
h1{font-size:15px;font-weight:600;margin:14px 16px 8px;letter-spacing:.4px}
.g{display:flex;gap:10px;padding:0 16px;flex-wrap:wrap}
.c{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 14px;min-width:150px}
.k{color:#8b949e;font-size:11px;text-transform:uppercase;letter-spacing:.6px}
.v{font-size:26px;font-weight:600;margin-top:2px;font-variant-numeric:tabular-nums}
.u{font-size:11px;color:#8b949e}
.bar{height:6px;background:#21262d;border-radius:3px;margin-top:8px;overflow:hidden}
.bar i{display:block;height:100%;background:#3fb950;border-radius:3px;transition:width .4s}
#w{background:#d29922}#r{background:#f85149}
.err{color:#f85149;padding:0 16px}
</style>
<h1>FULCRUM · monitor</h1>
<div class="g" id="cards">loading…</div>
<div class="err" id="err"></div>
<script>
const F=n=>n==null?"—":n;
const GiB=b=>b==null?"—":(b/2**30).toFixed(1)+" GiB";
function card(k,v,u,bar,cls){return `<div class="c"><div class="k">${k}</div><div class="v">${v}</div><div class="u">${u||""}</div>${bar!=null?`<div class="bar"><i id="${cls}" style="width:${bar}%"></i></div>`:""}</div>`}
async function tick(){
 try{
  const s=await(await fetch("/api/stats")).json();
  const g=s.gpu||{};
  let h="";
  if(s.gpu){
   const b=g.busy;
   h+=card("GPU load",F(b),b!=null?"%":"no amdgpu sysfs",b,b>=90?"r":b>=70?"w":"");
   h+=card("GPU temp",F(g.temp_c),"°C");
   h+=card("GPU power",F(g.power_w),"W");
   h+=card("VRAM",GiB(g.vram_used),g.vram_total?"/ "+GiB(g.vram_total):"",
     g.vram_total?100*g.vram_used/g.vram_total:null,"w");
  } else h+=card("GPU","нет данных","sysfs amdgpu не найден");
  h+=card("CPU load",s.cpu.load1.toFixed(2),"1 min avg");
  const mp=100*s.cpu.mem_used_kib/s.cpu.mem_total_kib;
  h+=card("RAM",GiB(s.cpu.mem_used_kib*1024),"/ "+GiB(s.cpu.mem_total_kib*1024),mp,"");
  const u=s.uptime_s|0;
  h+=card("Uptime",`${u/86400|0}d ${u%86400/3600|0}h ${u%3600/60|0}m`,"");
  document.getElementById("cards").innerHTML=h;
  document.getElementById("err").textContent="";
 }catch(e){document.getElementById("err").textContent="нет связи: "+e}
}
tick();setInterval(tick,1000);
</script>"#;

fn respond(stream: &mut TcpStream, code: &str, ctype: &str, body: &str) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// Обработка одного соединения (pub для тестов).
pub fn handle(stream: &mut TcpStream) -> io::Result<()> {
    let mut line = String::new();
    {
        let mut r = BufReader::new(&mut *stream);
        r.read_line(&mut line)?;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
    match path.split('?').next().unwrap_or("/") {
        "/" | "/index.html" => respond(stream, "200 OK", "text/html; charset=utf-8", PAGE),
        "/api/stats" => respond(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            &stats_json(&collect_sys()),
        ),
        "/health" => respond(stream, "200 OK", "application/json", "{\"ok\":true}"),
        _ => respond(stream, "404 Not Found", "text/plain; charset=utf-8", "404"),
    }
}

pub fn serve(bind: &str) -> io::Result<()> {
    let listener = TcpListener::bind(bind)?;
    eprintln!("fulcrum monitor → http://{bind}/");
    for stream in listener.incoming() {
        match stream {
            // поток на соединение: зависший клиент не тормозит монитор
            Ok(mut s) => {
                std::thread::spawn(move || {
                    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                    let _ = handle(&mut s);
                });
            }
            Err(e) => eprintln!("accept: {e}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn json_shape() {
        let s = SysStats {
            gpu: Some(GpuStats {
                busy_percent: Some(97),
                temp_c: Some(64.5),
                power_w: Some(130.2),
                vram_used: Some(12_345_678_901),
                vram_total: Some(17_179_869_184),
            }),
            load1: 1.25,
            mem_used_kib: 5_000_000,
            mem_total_kib: 16_000_000,
            uptime_s: 3661.0,
        };
        let j = stats_json(&s);
        assert!(j.contains("\"busy\":97"));
        assert!(j.contains("\"temp_c\":64.5"));
        assert!(j.contains("\"load1\":1.25"));
        assert!(j.contains("\"uptime_s\":3661"));
        assert!(j.starts_with('{') && j.ends_with('}'));
    }

    #[test]
    fn json_null_gpu() {
        let s = SysStats { gpu: None, load1: 0.0, mem_used_kib: 0, mem_total_kib: 1, uptime_s: 0.0 };
        let j = stats_json(&s);
        assert!(j.contains("\"gpu\":null"));
    }

    #[test]
    fn page_is_light() {
        // одна страница, без внешних ресурсов — быстрая загрузка
        assert!(PAGE.len() < 8 * 1024, "страница тяжелее8КБ: {}", PAGE.len());
        assert!(PAGE.contains("/api/stats"));
        assert!(!PAGE.contains("http://") && !PAGE.contains("https://"), "внешние ссылки");
    }

    #[test]
    fn http_routes_integration() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = s;
                let _ = handle(&mut s);
            }
        });

        let get = |path: &str| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            write!(s, "GET {path} HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
            let mut buf = String::new();
            s.read_to_string(&mut buf).unwrap();
            buf
        };

        let root = get("/");
        assert!(root.starts_with("HTTP/1.1 200"));
        assert!(root.contains("text/html"));
        assert!(root.contains("FULCRUM"));

        let api = get("/api/stats");
        assert!(api.starts_with("HTTP/1.1 200"));
        assert!(api.contains("\"gpu\"") && api.contains("\"uptime_s\""));

        let health = get("/health");
        assert!(health.contains("{\"ok\":true}"));

        let miss = get("/nope");
        assert!(miss.starts_with("HTTP/1.1 404"));
    }
}
