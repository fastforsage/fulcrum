//! Fulcrum — веб-монитор и HTTP-API генерации (E3-в → E5).
//!
//! Один TCP-листенер, без зависимостей и фреймворков:
//!
//! * `/` — одна HTML-страница (карточки GPU/CPU + форма генерации);
//! * `/api/stats` — JSON из sysfs amdgpu (`gpu_busy_percent`, hwmon, VRAM)
//!   и `/proc` (loadavg, meminfo, uptime);
//! * `/health` — `{"ok":true}`;
//! * `/v1/models` — список моделей (OpenAI-совместимый минимум);
//! * `POST /v1/completions` — генерация, `stream: true` → SSE;
//! * `GET|POST /api/generate?prompt=…&n=…&stream=1` — то же попроще, для
//!   страницы и `curl`.
//!
//! Модель поднимается только если её передали (`fulcrum serve --model …`); без
//! неё сервер остаётся монитором, а API отвечает 503 — это, а не паника.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

pub mod analyze;
pub mod engine;

pub use engine::{Engine, GenOpts};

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
    stats_json_with(s, None)
}

/// То же плюс блок `model` (id, бэкенд, потоки, ctx, ток/с последней
/// генерации) — то, что видно на странице монитора.
pub fn stats_json_with(s: &SysStats, engine: Option<&Engine>) -> String {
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
    let model = match engine {
        Some(e) => format!(
            "{{\"id\":\"{}\",\"backend\":\"{}\",\"threads\":{},\"layers\":{},\"ctx\":{},\"tokens_per_sec\":{}}}",
            engine::json_escape(&e.id),
            engine::json_escape(&e.info.backend),
            e.info.threads,
            e.info.layers,
            e.info.ctx,
            match e.last_tokens_per_sec() {
                Some(v) => format!("{v:.2}"),
                None => "null".to_string(),
            }
        ),
        None => "null".to_string(),
    };
    format!(
        "{{\"gpu\":{},\"cpu\":{{\"load1\":{:.2},\"mem_used_kib\":{},\"mem_total_kib\":{}}},\"uptime_s\":{:.1},\"model\":{}}}",
        gpu, s.load1, s.mem_used_kib, s.mem_total_kib, s.uptime_s, model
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
.p{margin:10px 16px;background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 14px}
textarea{width:100%;box-sizing:border-box;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;font:13px/1.4 ui-monospace,monospace;padding:8px;resize:vertical}
button{margin-top:8px;background:#238636;color:#fff;border:0;border-radius:6px;padding:6px 14px;font-size:13px;cursor:pointer}
button:disabled{background:#30363d;color:#8b949e;cursor:default}
#out{white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;margin-top:8px;color:#c9d1d9;min-height:1.4em}
nav{display:flex;gap:6px;padding:8px 16px 0}
nav button{margin:0;background:#161b22;border:1px solid #30363d;color:#8b949e;border-radius:6px;padding:5px 12px}
nav button.on{background:#1f6feb;border-color:#1f6feb;color:#fff}
label{display:inline-block;color:#8b949e;font-size:12px;margin:8px 12px 0 0}
input,select{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:4px 6px;font:13px ui-monospace,monospace}
input[type=number]{width:90px}
#an-res{margin:10px 16px}
.row{display:flex;justify-content:space-between;gap:12px;padding:3px 0;border-bottom:1px solid #21262d}
.row span:first-child{color:#8b949e}
.advice{margin:8px 0 0;padding-left:18px;color:#c9d1d9}
.advice li{margin:2px 0}
.warn,.warn span{color:#d29922}
.bad,.bad span{color:#f85149}
</style>
<h1>FULCRUM · monitor</h1>
<nav><button id="tab-mon" class="on">монитор</button><button id="tab-an">анализ</button></nav>
<div id="view-mon">
<div class="g" id="cards">loading…</div>
<div class="err" id="err"></div>
<div class="p" id="gen" hidden>
 <div class="k">генерация</div>
 <textarea id="prompt" rows="2">Once upon a time</textarea>
 <button id="go">сгенерировать</button>
 <div id="out"></div>
</div>
</div>
<div id="view-an" hidden>
<div class="p">
 <div class="k">модель из каталога</div>
 <label>файл <select id="an-file"></select></label>
 <button id="an-reload">обновить</button>
 <div style="margin-top:6px">
  <label>ctx <input type="number" id="an-ctx" placeholder="как в модели" min="0"></label>
  <label>kv <select id="an-kv"><option value="q8_0">q8_0</option><option value="f32">f32</option></select></label>
  <label>VRAM МиБ <input type="number" id="an-vram" placeholder="свободно"></label>
  <label>RAM МиБ <input type="number" id="an-ram" placeholder="свободно"></label>
  <button id="an-go">проанализировать</button>
 </div>
 <div id="an-err" class="err" style="padding:0"></div>
</div>
<div id="an-res"></div>
</div>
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
  if(s.model){
   h+=card("модель",s.model.id,s.model.backend+" · "+s.model.threads+" поток(ов)");
   h+=card("ток/с",s.model.tokens_per_sec==null?"—":s.model.tokens_per_sec.toFixed(2),
     s.model.tokens_per_sec==null?"ещё не генерировали":"последний запрос");
   document.getElementById("gen").hidden=false;
  }
  document.getElementById("cards").innerHTML=h;
  document.getElementById("err").textContent="";
 }catch(e){document.getElementById("err").textContent="нет связи: "+e}
}
tick();setInterval(tick,1000);
const out=document.getElementById("out"),go=document.getElementById("go");
go.onclick=async()=>{
 go.disabled=true;out.textContent="";
 const q=new URLSearchParams({prompt:document.getElementById("prompt").value,n:"64",stream:"1"});
 try{
  const r=await fetch("/api/generate?"+q);
  if(!r.ok){out.textContent=await r.text();return}
  const rd=r.body.getReader(),dec=new TextDecoder();let buf="";
  for(;;){
   const {value,done}=await rd.read();
   if(done)break;
   buf+=dec.decode(value,{stream:true});
   let i;
   while((i=buf.indexOf("\n\n"))>=0){
    const ev=buf.slice(0,i);buf=buf.slice(i+2);
    if(!ev.startsWith("data: "))continue;
    const d=ev.slice(6);
    if(d==="[DONE]")continue;
    out.textContent+=d;
   }
  }
 }catch(e){out.textContent="ошибка запроса: "+e}
 finally{go.disabled=false}
};

// ---- вкладки ----
const views={mon:document.getElementById("view-mon"),an:document.getElementById("view-an")};
function show(v){
 for(const k in views)views[k].hidden=(k!==v);
 document.getElementById("tab-mon").classList.toggle("on",v==="mon");
 document.getElementById("tab-an").classList.toggle("on",v==="an");
 if(v==="an")loadModels();
}
document.getElementById("tab-mon").onclick=()=>show("mon");
document.getElementById("tab-an").onclick=()=>show("an");

// ---- анализ ----
const anFile=document.getElementById("an-file"),anErr=document.getElementById("an-err"),
      anRes=document.getElementById("an-res"),anGo=document.getElementById("an-go");
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const row=(k,v)=>`<div class="row"><span>${esc(k)}</span><span>${v}</span></div>`;
async function loadModels(){
 anErr.textContent="";
 try{
  const j=await(await fetch("/api/models")).json();
  anFile.innerHTML=(j.models||[]).map(m=>`<option value="${esc(m.name)}">${esc(m.name)} — ${GiB(m.bytes)}</option>`).join("");
  if(!j.models||!j.models.length){anFile.innerHTML="<option value=\"\">—</option>";anErr.textContent=j.hint||"в каталоге нет .gguf"}
 }catch(e){anErr.textContent="нет связи: "+e}
}
document.getElementById("an-reload").onclick=loadModels;
anGo.onclick=async()=>{
 const q=new URLSearchParams();
 if(anFile.value)q.set("file",anFile.value);
 const ctx=document.getElementById("an-ctx").value.trim();
 const vram=document.getElementById("an-vram").value.trim();
 const ram=document.getElementById("an-ram").value.trim();
 if(ctx)q.set("ctx",ctx);
 if(vram)q.set("vram_mb",vram);
 if(ram)q.set("ram_mb",ram);
 q.set("kv",document.getElementById("an-kv").value);
 anGo.disabled=true;anErr.textContent="";anRes.textContent="считаю…";
 try{
  const r=await fetch("/api/plan?"+q);
  const j=await r.json();
  if(!r.ok||j.error){anRes.textContent="";anErr.textContent=j.error||("HTTP "+r.status);return}
  let h="";
  h+=`<div class="p"><div class="k">модель</div>`+
     row("файл",esc(j.file))+
     row("архитектура",esc(j.arch)+(j.supported_arch?"":" <span class=\"bad\">· движок не умеет</span>"))+
     (j.arch_note?`<div class="row warn"><span>заметка</span><span>${esc(j.arch_note)}</span></div>`:"")+
     row("поддержано",j.supported_arch?"<span>да</span>":"<span>нет — считать не будем</span>")+
     row("слои / эксперты",`${j.layers} / ${j.experts} (активных ${j.experts_used})`)+
     row("размер файла",GiB(j.file_bytes))+
     row("плотная часть",GiB(j.dense_bytes))+row("эксперты",GiB(j.experts_total*j.expert_bytes))+
     row("роутеры",GiB(j.router_bytes))+
     (j.unsupported&&j.unsupported.length?`<div class="row bad"><span>не поддержано</span><span>${esc(j.unsupported.join(", "))}</span></div>`:"")+
     `</div>`;
  h+=`<div class="p"><div class="k">раскладка</div>`+
     row("режим",`<b>${esc(j.placement)}</b>`)+
     row("VRAM",`${GiB(j.vram_mb*1048576)} (резерв ${j.reserve_mb} МиБ)`)+
     row("RAM",GiB(j.ram_mb*1048576))+
     row("в VRAM постоянно",GiB(j.fixed_vram))+
     row("экспертов в VRAM",`${j.expert_slots} / ${j.experts_total}`)+
     row("экспертов в RAM",j.experts_in_ram)+
     row("нужно RAM",GiB(j.ram_needed))+
     row("байт на токен",(j.bytes_per_token/1048576).toFixed(1)+" МиБ")+
     `</div>`;
  const tps=x=>x==null?"—":`${x.toFixed(1)} ток/с`;
  h+=`<div class="p"><div class="k">скорость (оценка, не замер)</div>`+
     row("при этой раскладке",`<b>${tps(j.tps_plan)}</b>`)+
     row("если всё в VRAM",tps(j.tps_all_vram))+
     row("если промахи считать на CPU",tps(j.tps_cpu_branch))+
     row("КПД полосы",(j.eff*100).toFixed(0)+"%")+
     `<div class="k" style="margin-top:10px">что даст больше всего</div><ol class="advice">`+
     (j.advice||[]).map(a=>`<li>${esc(a)}</li>`).join("")+`</ol>`+
     `<div class="k" style="margin-top:10px">допущения</div><ul class="advice">`+
     (j.hardware||[]).map(a=>`<li>${esc(a)}</li>`).join("")+`</ul></div>`;
  anRes.innerHTML=h;
 }catch(e){anRes.textContent="";anErr.textContent="ошибка запроса: "+e}
 finally{anGo.disabled=false}
};
</script>"#;

/// Разобранный HTTP-запрос: ровно то, что нужно роутеру.
struct Request {
    method: String,
    path: String,
    query: String,
    body: String,
}

fn read_request(stream: &mut TcpStream) -> io::Result<Request> {
    let mut r = BufReader::new(&mut *stream);
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "пустой запрос"));
    }
    // Пустая строка запроса (или мусор вместо неё) — это не повод рвать
    // соединение молча: показываем страницу, как старый монитор.
    if line.trim().is_empty() {
        return Ok(Request {
            method: "GET".to_string(),
            path: "/".to_string(),
            query: String::new(),
            body: String::new(),
        });
    }
    let mut it = line.split_whitespace();
    let method = it.next().unwrap_or("GET").to_string();
    let target = it.next().unwrap_or("/").to_string();
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target, String::new()),
    };

    let mut content_length = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 {
            break;
        }
        let t = h.trim_end();
        if t.is_empty() {
            break;
        }
        if let Some((name, value)) = t.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }

    let body = if content_length > 0 {
        let mut buf = vec![0u8; content_length.min(1 << 20)];
        r.read_exact(&mut buf)?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        String::new()
    };
    Ok(Request { method, path, query, body })
}

/// `a=1&b=%20` → [("a","1"),("b"," ")]
fn parse_query(q: &str) -> Vec<(String, String)> {
    q.split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (urldecode(k), urldecode(v))
        })
        .collect()
}

fn urldecode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(v) => {
                        out.push(v);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn respond(stream: &mut TcpStream, code: &str, ctype: &str, body: &str) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// Обработка одного соединения без модели — монитор (pub для тестов).
pub fn handle(stream: &mut TcpStream) -> io::Result<()> {
    handle_with(stream, None)
}

/// Обработка соединения с моделью (или без неё).
pub fn handle_with(stream: &mut TcpStream, engine: Option<&Engine>) -> io::Result<()> {
    let req = match read_request(stream) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
        Err(e) => return Err(e),
    };

    match (req.method.as_str(), req.path.as_str()) {
        (_, "/") | (_, "/index.html") => {
            respond(stream, "200 OK", "text/html; charset=utf-8", PAGE)
        }
        (_, "/api/stats") => respond(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            &stats_json_with(&collect_sys(), engine),
        ),
        (_, "/health") => respond(stream, "200 OK", "application/json", "{\"ok\":true}"),
        (_, "/api/models") => respond(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            &analyze::models_json(&analyze::models_dir()),
        ),
        (_, "/api/plan") => {
            let q = parse_query(&req.query);
            let (code, body) = analyze::plan_for(
                &analyze::models_dir(),
                &q,
                plan_defaults(),
                hardware_notes(),
            );
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                404 => "404 Not Found",
                _ => "500 Internal Server Error",
            };
            respond(stream, status, "application/json; charset=utf-8", &body)
        }
        ("GET", "/v1/models") => match engine {
            Some(e) => respond(
                stream,
                "200 OK",
                "application/json; charset=utf-8",
                &format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"fulcrum\"}}]}}",
                    engine::json_escape(&e.id),
                    e.created
                ),
            ),
            None => no_model(stream),
        },
        ("POST", "/v1/completions") => match engine {
            Some(e) => completions(stream, e, &req.body),
            None => no_model(stream),
        },
        (_, "/api/generate") => match engine {
            Some(e) => generate_simple(stream, e, &req),
            None => no_model(stream),
        },
        _ => respond(stream, "404 Not Found", "text/plain; charset=utf-8", "404"),
    }
}

/// Что подставить, если `vram_mb`/`ram_mb` не передали: свободная память
/// машины (GPU — из sysfs, RAM — из `/proc/meminfo`).
fn plan_defaults() -> fulcrum_runtime::plan::PlanOpts {
    let sys = collect_sys();
    let free_ram_mb = (sys.mem_total_kib.saturating_sub(sys.mem_used_kib) / 1024).max(512);
    let free_vram_mb = collect_gpu()
        .map(|g| {
            let total = g.vram_total.unwrap_or(0) / (1024 * 1024);
            let used = g.vram_used.unwrap_or(0) / (1024 * 1024);
            total.saturating_sub(used)
        })
        .unwrap_or(0);
    fulcrum_runtime::plan::PlanOpts {
        vram_mb: free_vram_mb,
        ram_mb: free_ram_mb,
        ..Default::default()
    }
}

/// Человеческие строки про железо — их же показывает вкладка «Анализ».
fn hardware_notes() -> Vec<String> {
    let mut v = Vec::new();
    match collect_gpu() {
        Some(g) => {
            let mib = 1024.0 * 1024.0;
            let total = g.vram_total.unwrap_or(0);
            let free = total.saturating_sub(g.vram_used.unwrap_or(0));
            v.push(format!(
                "GPU: {:.1} ГиБ всего, свободно {:.1} ГиБ",
                total as f64 / mib,
                free as f64 / mib
            ));
        }
        None => v.push("GPU: sysfs amdgpu не найден — считаем, что VRAM нет".to_string()),
    }
    let sys = collect_sys();
    v.push(format!(
        "RAM: {:.1} ГиБ доступно из {:.1} ГиБ",
        sys.mem_total_kib.saturating_sub(sys.mem_used_kib) as f64 / (1024.0 * 1024.0),
        sys.mem_total_kib as f64 / (1024.0 * 1024.0)
    ));
    v
}

fn no_model(stream: &mut TcpStream) -> io::Result<()> {
    respond(
        stream,
        "503 Service Unavailable",
        "application/json; charset=utf-8",
        "{\"error\":\"модель не загружена: запустите fulcrum serve --model model.gguf\"}",
    )
}

/// Заголовки потокового ответа: без `Content-Length`, соединение закрывается
/// после последнего куска.
fn stream_head(stream: &mut TcpStream, ctype: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n"
    )
}

fn sse_chunk(stream: &mut TcpStream, payload: &str) -> io::Result<()> {
    write!(stream, "data: {payload}\n\n")?;
    stream.flush()
}

/// `POST /v1/completions` — OpenAI-совместимый минимум.
fn completions(stream: &mut TcpStream, engine: &Engine, body: &str) -> io::Result<()> {
    let prompt = engine::json_str(body, "prompt").unwrap_or_default();
    let o = GenOpts {
        max_tokens: engine::json_num(body, "max_tokens")
            .or_else(|| engine::json_num(body, "n_predict"))
            .map(|v| v.clamp(1.0, 4096.0) as usize)
            .unwrap_or(64),
        temperature: engine::json_num(body, "temperature").unwrap_or(0.0) as f32,
        seed: engine::json_num(body, "seed").unwrap_or(42.0) as u64,
    };
    let stream_it = engine::json_bool(body, "stream").unwrap_or(false);

    if !stream_it {
        let mut text = String::new();
        let res = match engine.generate(&prompt, &o, |piece| {
            text.push_str(piece);
            true
        }) {
            Ok(r) => r,
            Err(e) => return respond(stream, "400 Bad Request", "application/json", &format!(
                "{{\"error\":\"{}\"}}",
                engine::json_escape(&e)
            )),
        };
        let body = format!(
            "{{\"id\":\"cmpl-{}\",\"object\":\"text_completion\",\"model\":\"{}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            res.prompt_tokens + res.completion_tokens,
            engine::json_escape(&engine.id),
            engine::json_escape(&text),
            res.reason,
            res.prompt_tokens,
            res.completion_tokens,
            res.prompt_tokens + res.completion_tokens
        );
        return respond(stream, "200 OK", "application/json; charset=utf-8", &body);
    }

    stream_head(stream, "text/event-stream; charset=utf-8")?;
    let mut err = None;
    let res = engine.generate(&prompt, &o, |piece| {
        let payload = format!(
            "{{\"object\":\"text_completion\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
            engine::json_escape(piece)
        );
        sse_chunk(stream, &payload).is_ok()
    });
    match res {
        Ok(r) => {
            let last = format!(
                "{{\"object\":\"text_completion\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                r.reason,
                r.prompt_tokens,
                r.completion_tokens,
                r.prompt_tokens + r.completion_tokens
            );
            let _ = sse_chunk(stream, &last);
        }
        Err(e) => {
            err = Some(e);
        }
    }
    if let Some(e) = err {
        let _ = sse_chunk(
            stream,
            &format!("{{\"error\":\"{}\"}}", engine::json_escape(&e)),
        );
    }
    let _ = sse_chunk(stream, "[DONE]");
    let _ = stream.flush();
    Ok(())
}

/// `GET|POST /api/generate` — то же, но параметрами в строке (удобно для curl
/// и для страницы монитора). `stream=1` — SSE, иначе обычный текст.
fn generate_simple(stream: &mut TcpStream, engine: &Engine, req: &Request) -> io::Result<()> {
    let q = parse_query(&req.query);
    let get = |k: &str| q.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone());
    let prompt = get("prompt")
        .or_else(|| get("q"))
        .or_else(|| engine::json_str(&req.body, "prompt"))
        .unwrap_or_default();
    let o = GenOpts {
        max_tokens: get("n")
            .or_else(|| get("max_tokens"))
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(1, 4096),
        temperature: get("temp")
            .or_else(|| get("temperature"))
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0),
        seed: get("seed").and_then(|v| v.parse::<u64>().ok()).unwrap_or(42),
    };
    let stream_it = get("stream").map(|v| v == "1" || v == "true").unwrap_or(false);

    if !stream_it {
        let mut text = String::new();
        return match engine.generate(&prompt, &o, |piece| {
            text.push_str(piece);
            true
        }) {
            Ok(_) => respond(stream, "200 OK", "text/plain; charset=utf-8", &text),
            Err(e) => respond(
                stream,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                &format!("ошибка: {e}"),
            ),
        };
    }

    stream_head(stream, "text/event-stream; charset=utf-8")?;
    let res = engine.generate(&prompt, &o, |piece| sse_chunk(stream, piece).is_ok());
    if let Err(e) = res {
        let _ = sse_chunk(stream, &format!("[ошибка: {e}]"));
    }
    let _ = sse_chunk(stream, "[DONE]");
    let _ = stream.flush();
    Ok(())
}

/// Слушать `bind`. `engine = None` — только монитор.
pub fn serve(bind: &str, engine: Option<Arc<Engine>>) -> io::Result<()> {
    let listener = TcpListener::bind(bind)?;
    match &engine {
        Some(e) => eprintln!("fulcrum → http://{bind}/  ({}), API: /v1/completions", e.describe()),
        None => eprintln!("fulcrum monitor → http://{bind}/  (без модели: только метрики)"),
    }
    for stream in listener.incoming() {
        match stream {
            // поток на соединение: зависший клиент не тормозит монитор
            Ok(mut s) => {
                let engine = engine.clone();
                std::thread::spawn(move || {
                    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                    // генерация может длиться дольше таймаута чтения: пишем без него
                    let _ = s.set_write_timeout(None);
                    let _ = handle_with(&mut s, engine.as_deref());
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
        // (вкладка «анализ» добавляет ~2 КБ: инлайн-JS, но всё ещё без CDN)
        assert!(PAGE.len() < 16 * 1024, "страница тяжелее16КБ: {}", PAGE.len());
        assert!(PAGE.contains("/api/stats"));
        assert!(PAGE.contains("/api/models") && PAGE.contains("/api/plan"));
        assert!(PAGE.contains("id=\"view-an\""), "нет вкладки анализа");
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

        let models = get("/api/models");
        assert!(models.starts_with("HTTP/1.1 200"), "{models}");
        assert!(models.contains("\"models\":["), "{models}");

        // без файла / с чужим путём — 400, и это JSON, а не паника
        let bad = get("/api/plan");
        assert!(bad.starts_with("HTTP/1.1 400"), "{bad}");
        assert!(bad.contains("\"error\""), "{bad}");
        let trav = get("/api/plan?file=..%2Fetc%2Fpasswd.gguf");
        assert!(trav.starts_with("HTTP/1.1 400"), "{trav}");

        let api = get("/api/stats");
        assert!(api.starts_with("HTTP/1.1 200"));
        assert!(api.contains("\"gpu\"") && api.contains("\"uptime_s\""));

        let health = get("/health");
        assert!(health.contains("{\"ok\":true}"));

        let miss = get("/nope");
        assert!(miss.starts_with("HTTP/1.1 404"));
    }
}
