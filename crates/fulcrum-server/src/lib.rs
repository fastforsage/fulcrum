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
use std::sync::Arc;

pub mod analyze;
pub mod downloads;
pub mod hub;
pub mod engine;

pub use engine::{Engine, GenOpts};
pub use hub::{Hub, LoadReq};

// ---------- метрики ----------

// Выбор карты и разбор `/proc` живут в рантайме: этим же пользуется
// `fulcrum doctor`. Здесь только реэкспорт, чтобы не было двух истин.
pub use fulcrum_runtime::sysinfo::{collect_gpu, collect_sys, GpuStats, SysStats};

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
            "{{\"card\":\"{}\",\"busy\":{},\"temp_c\":{},\"power_w\":{},\"vram_used\":{},\"vram_total\":{}}}",
            engine::json_escape(&g.card),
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
<title>FULCRUM</title>
<style>
:root{--bg:#0a0b0d;--card:#111317;--line:#20242c;--text:#e9ecf1;--mut:#8a93a3;--acc:#5b9dff;--ok:#3fb950;--warn:#d29922;--bad:#f85149}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:860px;margin:0 auto;padding:26px 20px 60px}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:18px}
.brand{font-size:12.5px;letter-spacing:.18em;color:var(--mut);font-weight:600}
.brand b{color:var(--text);letter-spacing:.18em}
.pill{display:inline-flex;align-items:center;gap:8px;font-size:12.5px;color:var(--mut);border:1px solid var(--line);border-radius:999px;padding:5px 12px;background:var(--card);white-space:nowrap}
.dot{width:7px;height:7px;border-radius:50%;background:var(--mut)}
.dot.ok{background:var(--ok);box-shadow:0 0 0 3px rgba(63,185,80,.16)}
.dot.bad{background:var(--warn);box-shadow:0 0 0 3px rgba(210,153,34,.16)}
nav{display:inline-flex;flex-wrap:wrap;gap:2px;background:var(--card);border:1px solid var(--line);border-radius:11px;padding:3px;margin-bottom:18px}
nav button{background:none;border:0;color:var(--mut);font:13.5px inherit;padding:6px 13px;border-radius:8px;cursor:pointer}
nav button.on{background:#1b1f27;color:var(--text)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:14px}
h2{font-size:14px;font-weight:600;margin:0 0 4px}
h2+.sub{margin-top:2px}
.sub{color:var(--mut);font-size:13px;margin:0 0 14px}
.kv{display:grid;gap:8px}
.kv>div{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:9px 12px;background:#0c0e12;border:1px solid var(--line);border-radius:10px}
.kv span{color:var(--mut);font-size:12.5px;white-space:nowrap}
code,.mono{font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}
.copy{background:none;border:1px solid var(--line);color:var(--mut);border-radius:8px;padding:4px 9px;font:12px inherit;cursor:pointer;white-space:nowrap}
.copy:hover{border-color:#2f3743;color:var(--text)}
.tabs{display:flex;gap:6px;margin:16px 0 8px}
.tabs button{background:none;border:1px solid transparent;color:var(--mut);font:12.5px inherit;padding:4px 10px;border-radius:7px;cursor:pointer}
.tabs button.on{background:#0c0e12;border-color:var(--line);color:var(--text)}
pre{margin:0;background:#0c0e12;border:1px solid var(--line);border-radius:10px;padding:12px 14px;overflow-x:auto;font:12.5px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;color:#cfd6e1}
.acts{display:flex;align-items:center;gap:10px;margin-top:12px;flex-wrap:wrap}
button.pri{background:var(--acc);color:#04101f;border:0;border-radius:9px;padding:8px 16px;font:13.5px inherit;font-weight:600;cursor:pointer}
button.pri:disabled{background:#2a3240;color:var(--mut);cursor:default}
button.ghost{background:none;border:1px solid var(--line);color:var(--text);border-radius:9px;padding:8px 14px;font:13.5px inherit;cursor:pointer}
button.ghost:hover{border-color:#2f3743}
button.danger{background:none;border:1px solid #4a2226;color:#f0a1a8;border-radius:9px;padding:8px 14px;font:13.5px inherit;cursor:pointer}
button.danger:hover{border-color:#6b2b30}
.status{font-size:12.5px;color:var(--mut)}
.status.ok{color:var(--ok)}.status.bad{color:var(--bad)}.status.warn{color:var(--warn)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:10px}
.t{background:#0c0e12;border:1px solid var(--line);border-radius:11px;padding:11px 13px}
.t .k{color:var(--mut);font-size:11px;letter-spacing:.07em;text-transform:uppercase}
.t .v{font-size:21px;font-weight:600;margin-top:3px;font-variant-numeric:tabular-nums}
.t .u{color:var(--mut);font-size:11.5px;margin-top:1px}
.bar{height:3px;background:#1b1f27;border-radius:2px;margin-top:9px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--ok);border-radius:2px;transition:width .4s}
.bar.w i{background:var(--warn)}.bar.r i{background:var(--bad)}
textarea{width:100%;background:#0c0e12;color:var(--text);border:1px solid var(--line);border-radius:10px;font:13px/1.5 ui-monospace,monospace;padding:10px 12px;resize:vertical}
.out{white-space:pre-wrap;font:13px/1.55 ui-monospace,monospace;color:#cfd6e1;margin-top:12px;min-height:1.5em}
.row{display:flex;justify-content:space-between;gap:14px;padding:5px 0;border-bottom:1px solid #171a20;font-size:13.5px}
.row:last-child{border-bottom:0}
.row span:first-child{color:var(--mut)}
.row.warn,.row.warn span{color:var(--warn)}
.row.bad,.row.bad span{color:var(--bad)}
.row.ok span:last-child{color:var(--ok)}
.advice{margin:6px 0 0;padding-left:18px;color:#cfd6e1;font-size:13.5px}
.advice li{margin:3px 0}
.fields{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
label{display:flex;flex-direction:column;gap:4px;color:var(--mut);font-size:11.5px;letter-spacing:.05em;text-transform:uppercase}
input,select{background:#0c0e12;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font:13px ui-monospace,monospace}
input[type=number]{width:104px}
select{max-width:320px}
.err{color:var(--bad);font-size:13px;margin-top:10px}
.hint{color:var(--mut);font-size:12.5px;margin-top:10px}
.dl{border:1px solid var(--line);border-radius:11px;padding:11px 13px;margin:8px 0;background:#0c0e12}
.dl-h{display:flex;justify-content:space-between;gap:10px;align-items:baseline;flex-wrap:wrap}
.dl-h b{font-size:13.5px;font-weight:600}
.dl-note{color:var(--mut);font-size:11.5px;white-space:nowrap}
.dl-why{color:var(--mut);font-size:12.5px;margin-top:3px}
.dl-f{display:flex;justify-content:space-between;gap:10px;align-items:center;margin-top:8px;flex-wrap:wrap}
.dl-meta{color:var(--mut);font-size:12px;font-variant-numeric:tabular-nums}
.dl-meta.bad{color:var(--bad)}
.dl-acts{display:flex;gap:8px}
.dl button{font:12.5px inherit;padding:5px 11px;border-radius:8px}
#logbox{height:52vh;overflow:auto;white-space:pre-wrap;word-break:break-word;font:12.5px/1.55 ui-monospace,monospace}
.big{font-size:30px;font-weight:650;font-variant-numeric:tabular-nums}
.mini{color:var(--mut);font-size:12px}
</style>
<div class="wrap">
<header>
 <div class="brand"><b>FULCRUM</b> · локальный сервер</div>
 <div class="pill"><i class="dot" id="dot"></i><span id="state">подключение…</span></div>
</header>

<nav>
 <button id="tab-mon" class="on">подключение</button>
 <button id="tab-model">модель</button>
 <button id="tab-bench">бенчмарк</button>
 <button id="tab-log">журнал</button>
 <button id="tab-an">анализ</button>
</nav>

<div id="view-mon">
 <section class="card">
  <h2>Куда подключаться</h2>
  <p class="sub">OpenAI-совместимый API. Адрес — тот же, по которому открыта эта страница; снаружи подставьте IP машины.</p>
  <div class="kv">
   <div><span>Адрес (base URL)</span><span class="mono" id="c-url">…</span><button class="copy" data-c="url">копировать</button></div>
   <div><span>Модель</span><span class="mono" id="c-model">—</span><button class="copy" data-c="model">копировать</button></div>
   <div><span>API-ключ</span><span class="mono" id="c-key">—</span><button class="copy" data-c="key">копировать</button></div>
   <div><span>Сборка</span><span class="mono" id="c-build">—</span></div>
  </div>
  <div class="tabs"><button data-t="curl" class="on">cURL</button><button data-t="py">Python</button><button data-t="js">JavaScript</button></div>
  <pre id="snippet">…</pre>
  <div class="acts">
   <button class="pri" id="test">Проверить подключение</button>
   <span class="status" id="test-out"></span>
  </div>
 </section>

 <section class="card">
  <h2>Сейчас</h2>
  <p class="sub" id="upd">обновляется каждые 2 с</p>
  <div class="grid" id="tiles">loading…</div>
 </section>

 <section class="card" id="gen" hidden>
  <h2>Проверка генерации</h2>
  <p class="sub">Тот же движок, что отвечает по API — удобно убедиться, что всё живо.</p>
  <textarea id="prompt" rows="2">Once upon a time</textarea>
  <div class="acts"><button class="pri" id="go">Сгенерировать</button><span class="status" id="go-out"></span></div>
  <div class="out" id="out"></div>
 </section>
</div>

<div id="view-model" hidden>
 <section class="card">
  <h2>Загруженная модель</h2>
  <p class="sub">Смена модели — без перезапуска: старые запросы доработают на прежней, новые пойдут на новой.</p>
  <div id="cur-model"></div>
 </section>
 <section class="card">
  <h2>Загрузить другую</h2>
  <p class="sub">Файлы из каталога моделей (<span class="mono" id="models-dir">…</span>).</p>
  <div class="fields">
   <label>файл<select id="m-file"></select></label>
   <label>ctx<input type="number" id="m-ctx" placeholder="как в модели" min="0"></label>
   <label>бэкенд<select id="m-backend"><option value="cpu">cpu</option><option value="hip">hip</option><option value="auto">auto</option></select></label>
   <label>потоков<input type="number" id="m-threads" placeholder="все ядра" min="1" max="32"></label>
   <label>VRAM, МиБ<input type="number" id="m-vram" placeholder="бюджет"></label>
  </div>
  <div class="acts">
   <button class="pri" id="m-load">Загрузить</button>
   <button class="ghost" id="m-reload">Обновить список</button>
   <button class="danger" id="m-unload">Выгрузить</button>
   <span class="status" id="m-out"></span>
  </div>
  <div class="err" id="m-err"></div>
  <p class="hint">Загрузка синхронная: пока идёт — страница ждёт. Прогресс и итог пишутся в «журнал».</p>
 </section>

 <section class="card">
  <h2>Скачать модель</h2>
  <p class="sub">Прямо с Hugging Face в каталог моделей (<span class="mono" id="dl-dir">…</span>). Прогресс виден сразу: сервер качает в фоне, файл появляется в списке выше, когда готов.</p>
  <div class="fields">
   <label style="flex:1">репозиторий<input id="dl-repo" placeholder="bartowski/Qwen2.5-7B-Instruct-GGUF" style="width:100%"></label>
   <label style="flex:1">файл<input id="dl-file" placeholder="пусто — подберём Q4_K_M" style="width:100%"></label>
   <label>&nbsp;<button class="ghost" id="dl-custom">Скачать указанное</button></label>
  </div>
  <div class="err" id="dl-err"></div>
  <div id="dl-list">…</div>
  <p class="hint" id="dl-hint"></p>
 </section>
</div>

<div id="view-bench" hidden>
 <section class="card">
  <h2>Замер скорости</h2>
  <p class="sub">Честный замер на загруженной модели: отдельно время до первого токена и скорость декода после него.</p>
  <div class="fields">
   <label>токенов<input type="number" id="b-n" value="128" min="1" max="512"></label>
   <label style="flex:1">промпт<input id="b-prompt" value="Hello" style="width:100%"></label>
  </div>
  <div class="acts"><button class="pri" id="b-go">Замерить</button><span class="status" id="b-out"></span></div>
  <div class="err" id="b-err"></div>
 </section>
 <div id="b-res"></div>
 <section class="card">
  <h2>Проверка машины</h2>
  <p class="sub">Шина хост ↔ карта и профиль текущей модели: какая доля весов <code>f</code> приезжает с хоста на каждый токен. Генерация не запускается, модель не трогается.</p>
  <div class="acts">
   <button class="ghost" id="hw-go">Проверить</button>
   <span class="status" id="hw-out"></span>
  </div>
  <div class="err" id="hw-err"></div>
  <div class="hint">По этой проверке видно, что чинить: большой <code>f</code> — попадания в VRAM (закрепление и предвыборка экспертов); маленький <code>f</code> — само ядро.</div>
 </section>
 <div id="hw-res"></div>
</div>

<div id="view-log" hidden>
 <section class="card">
  <h2>Журнал сервера</h2>
  <p class="sub">То же, что <span class="mono">docker logs</span>: загрузка и выгрузка модели, запросы, замеры, ошибки.</p>
  <div class="acts" style="margin:0 0 10px">
   <button class="ghost" id="l-pause">пауза</button>
   <button class="ghost" id="l-clear">очистить экран</button>
   <span class="status" id="l-out"></span>
  </div>
  <pre id="logbox"></pre>
 </section>
</div>

<div id="view-an" hidden>
 <section class="card">
  <h2>Раскладка по памяти</h2>
  <p class="sub">Что будет, если загрузить файл: поместится ли, сколько ждать ток/с. Веса не читаются — только шапка.</p>
  <div class="fields">
   <label>файл<select id="an-file"></select></label>
   <label>ctx<input type="number" id="an-ctx" placeholder="как в модели" min="0"></label>
   <label>kv<select id="an-kv"><option value="q8_0">q8_0</option><option value="f32">f32</option></select></label>
   <label>VRAM, МиБ<input type="number" id="an-vram" placeholder="свободно"></label>
   <label>RAM, МиБ<input type="number" id="an-ram" placeholder="свободно"></label>
  </div>
  <div class="acts"><button class="pri" id="an-go">Посчитать</button><button class="copy" id="an-reload">обновить список</button></div>
  <div class="err" id="an-err"></div>
 </section>
 <div id="an-res"></div>
</div>
</div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const F=n=>n==null?"—":n;
const GiB=b=>b==null?"—":(b/2**30).toFixed(1)+" GiB";
const row=(k,v)=>`<div class="row"><span>${esc(k)}</span><span>${v}</span></div>`;
let info={base:(location.origin+"/v1"),model:"",key:"",need:false,loaded:false,m:null};
let logSeq=0,logPaused=false;

// ---- подключение ----
async function info_load(){
 try{
  const j=await(await fetch("/api/info")).json();
  info.base=j.api_base||location.origin+"/v1";
  info.model=j.model||"";
  info.need=!!j.key_required;
  info.loaded=!!j.loaded;
  info.m=j.model_info||null;
  info.key=j.key_required?(j.key_hint||"задан"):"не требуется";
  $("c-url").textContent=info.base;
  $("c-model").textContent=info.model||"— (модель не загружена)";
  $("c-key").textContent=info.key;
  if($("c-build"))$("c-build").textContent=j.build||"—";
  $("dot").className="dot "+(j.loaded?"ok":"bad");
  $("state").textContent=j.loaded?(j.model+" · загружена"):"модель не загружена";
  $("gen").hidden=!(j.loaded&&!j.key_required);
  if(j.loaded&&j.key_required)$("upd").textContent="генерация из браузера выключена: сервер требует ключ";
  snippet();renderCurrent();
 }catch(e){$("state").textContent="нет связи";$("dot").className="dot bad"}
}
// Бэкенд по умолчанию: если у сервера есть GPU (или он запущен с
// FULCRUM_REQUIRE_GPU=1), выбираем hip, а не cpu — иначе на GPU-стенде модель
// молча считалась на процессоре и это выглядело как «GPU не работает».
let backendTouched=false;
async function pickBackend(){
 if(backendTouched)return;
 try{
  const j=await(await fetch("/api/stats")).json().catch(()=>({}));
  const sel=$("m-backend");
  if(sel&&j.gpu)sel.value="hip";
 }catch(e){}
}
let tab="curl";
function snippet(){
 const url=info.base+"/completions",m=info.model||"model",
  k=info.need?"Bearer ВАШ_КЛЮЧ":"Bearer none",kv=info.need?"ВАШ_КЛЮЧ":"none";
 if(tab==="py")return $("snippet").textContent=
`from openai import OpenAI
c = OpenAI(base_url="${info.base}", api_key="${kv}")
r = c.completions.create(model="${m}", prompt="Привет", max_tokens=64)
print(r.choices[0].text)`;
 if(tab==="js")return $("snippet").textContent=
`await fetch("${url}", {
  method: "POST",
  headers: { "Content-Type": "application/json", Authorization: "${k}" },
  body: JSON.stringify({ model: "${m}", prompt: "Привет", max_tokens: 64 })
}).then(r => r.json())`;
 $("snippet").textContent=
`curl -s ${url} \\
  -H "Content-Type: application/json" \\
  -H "Authorization: ${k}" \\
  -d '{"model":"${m}","prompt":"Привет","max_tokens":64}'`;
}
document.querySelectorAll(".tabs button").forEach(b=>b.onclick=()=>{
 document.querySelectorAll(".tabs button").forEach(x=>x.classList.toggle("on",x===b));
 tab=b.dataset.t;snippet();
});
document.querySelectorAll(".copy").forEach(b=>{
 if(!b.dataset.c)return;
 b.onclick=async()=>{
  const map={url:info.base,model:info.model,key:info.need?info.key:"none"};
  try{await navigator.clipboard.writeText(map[b.dataset.c])}catch(e){}
  const t=b.textContent;b.textContent="скопировано";setTimeout(()=>b.textContent=t,1200);
 };
});
$("test").onclick=async()=>{
 const o=$("test-out");o.className="status";o.textContent="проверяю…";
 try{
  // проверяет сам сервер: шлёт себе /v1/models с настоящим ключом.
  // Страница знает ключ только маской, поэтому проверка с неё была бы ложной.
  const r=await fetch("/api/selftest"),j=await r.json();
  if(j.ok){o.className="status ok";
   o.textContent="готово: сервер отвечает, модель "+(j.model||"—")+(j.key_ok?" (ключ принят)":"");return}
  o.className="status bad";
  o.textContent=j.status===401?"ключ не принят (401) — сверьте FULCRUM_API_KEY":"ответ "+(j.status||j.error);
 }catch(e){o.className="status bad";o.textContent="нет ответа: "+e}
};

// ---- метрики ----
const tile=(k,v,u,bar)=>`<div class="t"><div class="k">${k}</div><div class="v">${v}</div><div class="u">${u||""}</div>${bar!=null?`<div class="bar ${bar>=90?"r":bar>=70?"w":""}"><i style="width:${bar}%"></i></div>`:""}</div>`;
async function tick(){
 try{
  const s=await(await fetch("/api/stats")).json(),g=s.gpu||{};
  let h="";
  if(s.gpu){
   h+=tile("GPU",F(g.busy)+(g.busy==null?"":"%"),g.card||"",g.busy);
   h+=tile("темп.",F(g.temp_c),(g.temp_c==null?"нет датчика":"°C"));
   h+=tile("мощность",F(g.power_w),(g.power_w==null?"нет датчика":"Вт"));
   h+=tile("VRAM",GiB(g.vram_used),g.vram_total?"из "+GiB(g.vram_total):"",
     g.vram_total?100*g.vram_used/g.vram_total:null);
  }else h+=tile("GPU","нет","sysfs amdgpu не найден");
  h+=tile("CPU",s.cpu.load1.toFixed(2),"среднее за минуту");
  h+=tile("RAM",GiB(s.cpu.mem_used_kib*1024),"из "+GiB(s.cpu.mem_total_kib*1024),
    100*s.cpu.mem_used_kib/s.cpu.mem_total_kib);
  if(s.cpu.swap_total_kib)h+=tile("swap",GiB(s.cpu.swap_used_kib*1024),
    "из "+GiB(s.cpu.swap_total_kib*1024),100*s.cpu.swap_used_kib/s.cpu.swap_total_kib);
  if(s.model)h+=tile("ток/с",s.model.tokens_per_sec==null?"—":s.model.tokens_per_sec.toFixed(1),
    "последний запрос");
  const u=s.uptime_s|0;
  h+=tile("uptime",`${u/86400|0}д ${u%86400/3600|0}ч`,"");
  $("tiles").innerHTML=h;
 }catch(e){$("tiles").innerHTML=`<div class="err">нет связи: ${esc(e)}</div>`}
}
info_load();tick();pickBackend();
const msel=$("m-backend");if(msel)msel.addEventListener("change",()=>{backendTouched=true});
setInterval(tick,2000);setInterval(info_load,10000);

// ---- модель ----
function renderCurrent(){
 const m=info.m;
 if(!m){$("cur-model").innerHTML=`<div class="row bad"><span>сейчас</span><span>модель не загружена — выберите файл ниже</span></div>`;return}
 $("cur-model").innerHTML=
  row("модель",`<b>${esc(m.id)}</b>`)+
  row("формат",`${m.layers} слоёв · d=${m.d_model} · словарь ${m.vocab} (${m.tok==="bpe"?"BPE":"SPM"}) · ctx ${m.ctx}`)+
  row("бэкенд",m.backend==="hip"?`hip · CPU-потоки хоста: ${m.threads}`:`${esc(m.backend)} · ${m.threads} поток(ов)`);
}
async function loadModels(){
 try{
  const j=await(await fetch("/api/models")).json();
  $("models-dir").textContent=j.dir||"";
  const opts=(j.models||[]).map(m=>`<option value="${esc(m.name)}">${esc(m.name)} — ${GiB(m.bytes)}</option>`).join("");
  $("m-file").innerHTML=opts||'<option value="">— в каталоге нет .gguf</option>';
  // тот же список — во вкладке анализа
  $("an-file").innerHTML=opts||'<option value="">—</option>';
  if(!(j.models||[]).length)$("m-err").textContent=j.hint||"в каталоге нет .gguf";
 }catch(e){$("m-err").textContent="нет связи: "+e}
}
$("m-reload").onclick=loadModels;
$("m-load").onclick=async()=>{
 const q=new URLSearchParams();
 if($("m-file").value)q.set("file",$("m-file").value);
 const ctx=$("m-ctx").value.trim(),th=$("m-threads").value.trim(),vr=$("m-vram").value.trim();
 if(ctx)q.set("ctx",ctx);
 if(th)q.set("threads",th);
 if(vr)q.set("vram_mb",vr);
 q.set("backend",$("m-backend").value);
 const btn=$("m-load"),o=$("m-out");
 btn.disabled=true;o.className="status";o.textContent="загружаю… (файл читается с диска)";$("m-err").textContent="";
 const t0=Date.now();
 try{
  const r=await fetch("/api/model/load?"+q,{method:"POST"});
  const j=await r.json();
  if(!j.ok){o.className="status bad";o.textContent="не загрузилось";$("m-err").textContent=j.error||("HTTP "+r.status);return}
  const ms=Date.now()-t0;
  o.className="status ok";o.textContent="готово за "+(ms<1000?`${ms} мс`:`${(ms/1000).toFixed(1)} с`);
  await info_load();
  $("b-res").innerHTML="";
 }catch(e){o.className="status bad";o.textContent="нет ответа: "+e}
 finally{btn.disabled=false}
};
$("m-unload").onclick=async()=>{
 const o=$("m-out");o.className="status";o.textContent="выгружаю…";
 try{
  const j=await(await fetch("/api/model/unload",{method:"POST"})).json();
  o.className=j.unloaded?"status ok":"status warn";
  o.textContent=j.unloaded?"модель выгружена (память освобождена)":"выгружать было нечего";
  $("b-res").innerHTML="";
  await info_load();
 }catch(e){o.className="status bad";o.textContent="нет ответа: "+e}
};

// ---- скачивание моделей ----
const gb=b=>b?(b/2**30).toFixed(2)+" ГиБ":"—";
const mbps=v=>!v?"—":(v/1048576).toFixed(1)+" МБ/с";
const eta=s=>{
 if(!s)return"—";
 const h=Math.floor(s/3600),m=Math.round(s%3600/60);
 return h?`${h} ч ${m} мин`:`${Math.max(1,m)} мин`;
};
const ST={queued:"в очереди",running:"качается",done:"готово",failed:"ошибка",cancelled:"отменено"};
let dlTimer=null,dlSeenDone="";
function dlStats(j){
 const st=ST[j.state]||j.state;
 if(j.state==="running"||j.state==="queued"){
  return `<span>${j.percent.toFixed(0)}% · ${gb(j.done)}${j.total?" из "+gb(j.total):""}${j.speed_bps?" · "+mbps(j.speed_bps):""}${j.eta_s?" · осталось "+eta(j.eta_s):""}</span>`;
 }
 if(j.state==="done")return `<span>готово · ${gb(j.total)}</span>`;
 if(j.state==="failed")return `<span class="bad">${esc(j.error||"ошибка")}</span>`;
 return `<span>${esc(st)}</span>`;
}
function dlBar(j){
 const p=j.state==="done"?100:Math.max(2,j.percent||0);
 const cls=j.state==="failed"?"bar r":j.state==="done"?"bar":"bar w";
 return `<div class="${cls}"><i style="width:${p}%"></i></div>`;
}
function dlRow(o){ // o: {title,why,note,present,job,id?}
 const j=o.job;
 let acts="";
 if(j&&!["done","failed","cancelled"].includes(j.state))
  acts=`<button class="danger" data-act="cancel" data-key="${esc(j.key)}">отмена</button>`;
 else if(j)
  acts=`<button class="ghost" data-act="forget" data-key="${esc(j.key)}">убрать</button>`;
 else if(o.present)
  acts=`<span class="status ok">уже в каталоге</span>`;
 else if(o.id)
  acts=`<button class="pri" data-act="start" data-id="${esc(o.id)}">Скачать</button>`;
 const meta=j?dlStats(j):(o.present?"файл на месте":gb(o.bytes));
 return `<div class="dl">
  <div class="dl-h"><b>${esc(o.title)}</b><span class="dl-note">${esc(o.note||"")}</span></div>
  ${o.why?`<div class="dl-why">${esc(o.why)}</div>`:""}
  ${j?dlBar(j):""}
  <div class="dl-f"><span class="dl-meta${j&&j.state==="failed"?" bad":""}">${meta}</span>
   <span class="dl-acts">${acts}</span></div>
 </div>`;
}
async function loadDownloads(){
 try{
  const j=await(await fetch("/api/downloads")).json();
  $("dl-dir").textContent=j.dir||"";
  const bits=[];
  if(!j.curl)bits.push("на сервере нет curl — скачивание недоступно: поставьте curl + ca-certificates в образ (apt-get install -y curl ca-certificates / apk add curl ca-certificates) и перезапустите контейнер; официальные образы fulcrum ставят их сами");
  if(!j.writable)bits.push("каталог моделей только для чтения: в compose нужно `:/models:rw`, а не `:ro`");
  bits.push(j.token?`токен HF найден (${j.token_source})`:"токена HF нет — закрытые репозитории (Llama) ответят 403: задайте HF_TOKEN или сделайте `hf auth login` в контейнере");
  $("dl-hint").textContent=bits.join(" · ");
  const items=(j.items||[]).map(dlRow);
  const custom=(j.custom||[]).map(x=>dlRow({title:x.title||x.repo,why:"ваш репозиторий",note:x.file||"",job:x}));
  $("dl-list").innerHTML=items.join("")+(custom.length?`<div class="dl-h" style="margin-top:14px"><b>свои репозитории</b></div>`+custom.join(""):"");
  const active=(j.items||[]).some(i=>i.job&&!["done","failed","cancelled"].includes(i.job.state))
   ||(j.custom||[]).some(x=>!["done","failed","cancelled"].includes(x.state));
  // новая готовая загрузка → обновить список файлов и карточку модели
  const doneKey=(j.items||[]).filter(i=>i.job&&i.job.state==="done").map(i=>i.job.key).join(",")
   +"|"+(j.custom||[]).filter(x=>x.state==="done").map(x=>x.key).join(",");
  if(doneKey!==dlSeenDone&&doneKey.replace(/\|/g,"")!==""){
   dlSeenDone=doneKey;loadModels();
  }
  clearTimeout(dlTimer);dlTimer=setTimeout(loadDownloads,active?800:5000);
 }catch(e){
  $("dl-err").textContent="нет связи: "+e;
  clearTimeout(dlTimer);dlTimer=setTimeout(loadDownloads,5000);
 }
}
async function dlPost(url){
 $("dl-err").textContent="";
 try{
  const r=await fetch(url,{method:"POST"});
  const j=await r.json();
  if(!j.ok)$("dl-err").textContent=j.error||("HTTP "+r.status);
  await loadDownloads();
 }catch(e){$("dl-err").textContent="нет ответа: "+e}
}
$("dl-list").addEventListener("click",ev=>{
 const b=ev.target.closest("button[data-act]");
 if(!b)return;
 const act=b.dataset.act;
 if(act==="start")dlPost("/api/downloads/start?id="+encodeURIComponent(b.dataset.id));
 else if(act==="cancel")dlPost("/api/downloads/cancel?key="+encodeURIComponent(b.dataset.key));
 else if(act==="forget")dlPost("/api/downloads/cancel?key="+encodeURIComponent(b.dataset.key));
});
$("dl-custom").onclick=()=>{
 const repo=$("dl-repo").value.trim(),file=$("dl-file").value.trim();
 if(!repo){$("dl-err").textContent="укажите репозиторий в виде owner/name";return}
 const q=new URLSearchParams({repo});
 if(file)q.set("file",file);
 dlPost("/api/downloads/start?"+q);
};
loadDownloads();

// ---- бенчмарк ----
$("b-go").onclick=async()=>{
 const btn=$("b-go"),o=$("b-out"),err=$("b-err");
 const n=Math.max(1,Math.min(512,parseInt($("b-n").value)||128));
 const q=new URLSearchParams({n:String(n)});
 const p=$("b-prompt").value.trim();
 if(p)q.set("prompt",p);
 btn.disabled=true;o.className="status";o.textContent="считаю…";err.textContent="";$("b-res").innerHTML="";
 try{
  const r=await fetch("/api/bench?"+q);
  const j=await r.json();
  if(!j.ok){o.className="status bad";o.textContent="не получилось";err.textContent=j.error||("HTTP "+r.status);return}
  o.className="status ok";o.textContent="готово";
  $("b-res").innerHTML=`<section class="card">
   <h2>Результат</h2>
   <p class="sub">Замер на этой машине только что, а не оценка по полосе памяти.</p>
   <div class="grid">
    <div class="t"><div class="k">скорость ответа</div><div class="v">${j.tokens_per_sec.toFixed(1)}</div><div class="u">токенов в секунду</div></div>
    <div class="t"><div class="k">первый токен</div><div class="v">${Math.round(j.ttft_ms)}</div><div class="u">мс (обработка промпта)</div></div>
    <div class="t"><div class="k">промпт</div><div class="v">${j.prompt_tokens_per_sec.toFixed(0)}</div><div class="u">ток/с на промпте</div></div>
    <div class="t"><div class="k">токенов</div><div class="v">${j.tokens}</div><div class="u">за ${(j.elapsed_ms/1000).toFixed(1)} с</div></div>
   </div>
   <div style="margin-top:14px">
    ${row("модель",esc(j.model))}
    ${row("бэкенд",j.backend==="hip"?`hip · CPU-потоки хоста: ${j.threads}`:`${esc(j.backend)} · ${j.threads} поток(ов)`)}
    ${row("промпт",`${j.prompt_tokens} токенов`)}
    ${row("символов в ответе",j.chars)}
    ${row("почему остановилось",esc(j.reason==="length"?"дошли до лимита токенов":j.reason))}
   </div>
   ${j.backend_stats?`<p class="hint" id="b-stats">профиль бэкенда: ${esc(j.backend_stats)}</p>`:""}
   <p class="hint">Для сравнения: MI50 на Qwen3-27B Q4_K_S давала ~21 ток/с — это ориентир «хорошо» для 16 ГБ VRAM.</p>
  </section>`;
 }catch(e){o.className="status bad";o.textContent="нет ответа: "+e}
 finally{btn.disabled=false}
};

// ---- проверка машины ----
$("hw-go").onclick=async()=>{
 const btn=$("hw-go"),o=$("hw-out"),err=$("hw-err"),res=$("hw-res");
 btn.disabled=true;o.className="status";o.textContent="меряю шину…";err.textContent="";res.innerHTML="";
 try{
  const r=await fetch("/api/bench/hw");
  const j=await r.json();
  o.className=j.ok?"status ok":"status warn";
  o.textContent=j.ok?"готово":"карты нет — измерено не всё";
  err.textContent=j.pcie_error||"";
  const p=j.pcie||{};
  const num=v=>v==null?"—":v;
  res.innerHTML=`<section class="card">
   <h2>Результат проверки</h2>
   <p class="sub">Только что на этой машине: шина и попадания, без оценки «по полосе».</p>
   <div class="grid">
    <div class="t"><div class="k">хост → карта</div><div class="v">${num(p.h2d_gbs)}</div><div class="u">ГБ/с (${p.mb||0} МБ × ${p.iters||0})</div></div>
    <div class="t"><div class="k">карта → хост</div><div class="v">${num(p.d2h_gbs)}</div><div class="u">ГБ/с</div></div>
    <div class="t"><div class="k">f — весов с хоста</div><div class="v">${j.f==null?"—":j.f.toFixed(2)}</div><div class="u">доля на токен</div></div>
    <div class="t"><div class="k">попадания в VRAM</div><div class="v">${j.hits_pct==null?"—":Math.round(j.hits_pct)+"%"}</div><div class="u">GEMV из VRAM</div></div>
   </div>
   ${j.f!=null&&p.h2d_gbs?`<div style="margin-top:14px">
    ${row("мс/токен при таком f", (11+j.f*1000/p.h2d_gbs).toFixed(0)+" мс")}
    ${row("потолок скорости", (1000/(11+j.f*1000/p.h2d_gbs)).toFixed(1)+" ток/с")}
    ${row("если f опустить до 0.15", (1000/(11+0.15*1000/p.h2d_gbs)).toFixed(1)+" ток/с")}
   </div>`:""}
   ${row("rocBLAS", j.rocblas?esc(j.rocblas):"нет — плотные f32 считает своё ядро (квантованные и так мимо него)")}
   ${row("модель", esc(j.model||"—"))}
   ${j.hint?`<p class="hint">${esc(j.hint)}</p>`:""}
   ${j.profile?`<p class="hint mono">профиль: ${esc(j.profile)}</p>`:""}
  </section>`;
 }catch(e){o.className="status bad";o.textContent="нет ответа: "+e}
 finally{btn.disabled=false}
};

// ---- журнал ----
async function pollLog(){
 if(logPaused)return;
 try{
  const j=await(await fetch("/api/log?since="+logSeq)).json();
  if(j.next<logSeq){logSeq=0;$("logbox").textContent=""}
  if(j.lines&&j.lines.length){
   const box=$("logbox");
   const atBottom=box.scrollTop+box.clientHeight>=box.scrollHeight-30;
   box.textContent+=(box.textContent?"\n":"")+j.lines.join("\n");
   if(box.textContent.length>200000)box.textContent=box.textContent.slice(-150000);
   if(atBottom)box.scrollTop=box.scrollHeight;
  }
  if(typeof j.next==="number")logSeq=j.next;
  $("l-out").className="status";$("l-out").textContent=j.lines&&j.lines.length?`+${j.lines.length} строк`:"";
 }catch(e){$("l-out").className="status bad";$("l-out").textContent="нет связи: "+e}
}
$("l-pause").onclick=()=>{
 logPaused=!logPaused;
 $("l-pause").textContent=logPaused?"продолжить":"пауза";
 $("l-pause").className=logPaused?"pri":"ghost";
 if(!logPaused)pollLog();
};
$("l-clear").onclick=()=>{$("logbox").textContent=""};
setInterval(()=>{if(!$("view-log").hidden)pollLog()},1000);

// ---- вкладки ----
const views={mon:$("view-mon"),model:$("view-model"),bench:$("view-bench"),log:$("view-log"),an:$("view-an")};
function show(v){
 for(const k in views)views[k].hidden=(k!==v);
 for(const k in views)$("tab-"+k).classList.toggle("on",k===v);
 if(v==="model"||v==="an")loadModels();
 if(v==="log")pollLog();
}
for(const k in views)$("tab-"+k).onclick=()=>show(k);

// ---- анализ ----
const anErr=$("an-err"),anRes=$("an-res"),anGo=$("an-go");
$("an-reload").onclick=loadModels;
anGo.onclick=async()=>{
 const q=new URLSearchParams();
 const file=$("an-file").value;
 if(file)q.set("file",file);
 const ctx=$("an-ctx").value.trim(),vram=$("an-vram").value.trim(),ram=$("an-ram").value.trim();
 if(ctx)q.set("ctx",ctx);if(vram)q.set("vram_mb",vram);if(ram)q.set("ram_mb",ram);
 q.set("kv",$("an-kv").value);
 anGo.disabled=true;anErr.textContent="";anRes.textContent="считаю…";
 try{
  const r=await fetch("/api/plan?"+q),j=await r.json();
  if(!r.ok||j.error){anRes.textContent="";anErr.textContent=j.error||("HTTP "+r.status);return}
  let h=`<div class="card"><h2>Модель</h2>`+
   row("файл",esc(j.file))+
   row("архитектура",esc(j.arch)+(j.supported_arch?"":' <span class="bad">· движок не умеет</span>'))+
   (j.arch_note?`<div class="row warn"><span>заметка</span><span>${esc(j.arch_note)}</span></div>`:"")+
   (j.layout?`<div class="row ${j.layout.verdict==="reject"?"bad":(j.layout.verdict==="load"?"ok":"warn")}"><span>загрузка</span><span>${
     j.layout.verdict==="load"?"загрузится":(j.layout.verdict==="load-with-note"?"загрузится с оговоркой":esc(j.layout.reason||"не загрузится"))}</span></div>`:"")+
   row("слои / эксперты",`${j.layers} / ${j.experts} (активных ${j.experts_used})`)+
   row("размер файла",GiB(j.file_bytes))+
   row("плотная часть",GiB(j.dense_bytes))+row("эксперты",GiB(j.experts_total*j.expert_bytes))+
   (j.unsupported&&j.unsupported.length?`<div class="row bad"><span>не поддержано</span><span>${esc(j.unsupported.join(", "))}</span></div>`:"")+
   `</div>`;
  h+=`<div class="card"><h2>Раскладка</h2>`+
   row("режим",`<b>${esc(j.placement)}</b>`)+
   row("VRAM",`${GiB(j.vram_mb*1048576)} (резерв ${j.reserve_mb} МиБ)`)+
   row("RAM",GiB(j.ram_mb*1048576))+
   row("в VRAM постоянно",GiB(j.fixed_vram))+
   row("экспертов в VRAM",`${j.expert_slots} / ${j.experts_total}`)+
   row("нужно RAM",GiB(j.ram_needed))+
   row("байт на токен",(j.bytes_per_token/1048576).toFixed(1)+" МиБ")+
   `</div>`;
  const tps=x=>x==null?"—":`${x.toFixed(1)} ток/с`;
  h+=`<div class="card"><h2>Скорость</h2><p class="sub">Оценка по полосе памяти, не замер — для замера есть вкладка «бенчмарк».</p>`+
   row("при этой раскладке",`<b>${tps(j.tps_plan)}</b>`)+
   row("если всё в VRAM",tps(j.tps_all_vram))+
   row("если промахи считать на CPU",tps(j.tps_cpu_branch))+
   row("КПД полосы",(j.eff*100).toFixed(0)+"%")+
   `<h2 style="margin-top:16px">Что даст больше всего</h2><ol class="advice">`+
   (j.advice||[]).map(a=>`<li>${esc(a)}</li>`).join("")+`</ol>`+
   `<h2 style="margin-top:16px">Допущения</h2><ul class="advice">`+
   (j.hardware||[]).map(a=>`<li>${esc(a)}</li>`).join("")+`</ul></div>`;
  anRes.innerHTML=h;
 }catch(e){anRes.textContent="";anErr.textContent="ошибка запроса: "+e}
 finally{anGo.disabled=false}
};

// ---- генерация ----
const out=$("out"),go=$("go");
go.onclick=async()=>{
 go.disabled=true;out.textContent="";$("go-out").textContent="";
 const q=new URLSearchParams({prompt:$("prompt").value,n:"64",stream:"1"});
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
</script>

"#;

/// Разобранный HTTP-запрос: ровно то, что нужно роутеру.
struct Request {
    method: String,
    path: String,
    query: String,
    body: String,
    /// `Host` из заголовков: по нему строится адрес для подключения клиентов.
    host: String,
    /// `Authorization` как есть (или `x-api-key`) — проверяется, если задан ключ.
    auth: String,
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
            host: String::new(),
            auth: String::new(),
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
    let mut host = String::new();
    let mut auth = String::new();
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
            let v = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                content_length = v.parse().unwrap_or(0);
            } else if name.eq_ignore_ascii_case("host") {
                host = v.to_string();
            } else if name.eq_ignore_ascii_case("authorization") || name.eq_ignore_ascii_case("x-api-key") {
                auth = v.to_string();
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
    Ok(Request { method, path, query, body, host, auth })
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

/// Порт, который слушает `serve` (0 — ещё не слушаем). Нужен самопроверке:
/// честная проверка «сервер принял бы этот ключ» — это настоящий запрос к себе.
static LISTEN_PORT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

/// `/api/selftest`: дёргаем собственный `/v1/models` по loopback с настоящим
/// ключом и возвращаем то, что ответил сервер. Страница показывает ключ только
/// маской, поэтому «проверить подключение» иначе проверяло бы маску.
/// Вытащить число после подстроки (`f=0.79` → 0.79, `попаданий 62%` → 62).
///
/// Строку профиля собирает бэкенд, и дублировать его поля в JSON значило бы
/// держать два источника правды. Здесь — только чтение того, что уже написано.
fn number_after(s: &str, pat: &str) -> Option<f64> {
    let rest = &s[s.find(pat)? + pat.len()..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// `/api/bench/hw` — проверка машины без генерации: шина хост ↔ карта и профиль
/// текущей модели (`f` — доля весов, которая на токен приезжает с хоста).
///
/// Зачем отдельно от `/api/bench`: тот меряет модель (секунды, токены), а этот —
/// то, от чего скорость зависит: шину и попадания в VRAM. Ядра для замера шины
/// не нужны, поэтому проверка работает даже там, где `.hsaco` не собраны; нет
/// карты — честный `ok:false` с причиной, а не 500.
fn bench_hw(stream: &mut TcpStream, engine: Option<&Engine>) -> io::Result<()> {
    const MB: usize = 64;
    const ITERS: usize = 10;
    let mut fields: Vec<String> = Vec::new();
    let mut ok = false;
    match fulcrum_hip::Hip::load() {
        Ok(hip) => match fulcrum_runtime::hip::transfer_gbs(&hip, MB, ITERS) {
            Ok((h2d, d2h)) => {
                ok = true;
                fields.push(format!(
                    "\"pcie\":{{\"h2d_gbs\":{h2d:.2},\"d2h_gbs\":{d2h:.2},\"mb\":{MB},\"iters\":{ITERS},\
                     \"ms_f08\":{:.0},\"ms_f015\":{:.0}}}",
                    1000.0 * 0.8 / h2d,
                    1000.0 * 0.15 / h2d
                ));
            }
            Err(e) => fields.push(format!("\"pcie_error\":\"{}\"", engine::json_escape(&e))),
        },
        Err(e) => fields.push(format!(
            "\"pcie_error\":\"{}\"",
            engine::json_escape(&e.to_string())
        )),
    }

    // Профиль текущей модели: там уже есть попадания и `f`.
    let (mut f, mut hits) = (None, None);
    let mut profile = None;
    let mut model = None;
    if let Some(e) = engine {
        model = Some(e.id.clone());
        if let Some(line) = e.backend_stats() {
            f = number_after(&line, "f=");
            hits = number_after(&line, "попаданий ");
            profile = Some(line);
        }
    }
    // rocBLAS: необязательный ускоритель плотных f32-GEMV. Строкой, потому что
    // интересна и версия, и причина отсутствия.
    let rocblas = match fulcrum_hip::rocblas::Rocblas::load() {
        Ok(rb) => Some(format!(
            "{} · {}",
            rb.lib(),
            rb.version().unwrap_or_else(|| "версия не сообщается".into())
        )),
        Err(_) => None,
    };
    fields.push(format!("\"rocblas\":{}", opt_json_str(rocblas.as_deref())));
    fields.push(format!("\"model\":{}", opt_json_str(model.as_deref())));
    fields.push(format!("\"f\":{}", opt_num(f)));
    fields.push(format!("\"hits_pct\":{}", opt_num(hits)));
    fields.push(format!("\"profile\":{}", opt_json_str(profile.as_deref())));

    // Что это значит для скорости: та же формула, что в docs/DECODE-PLAN.md.
    if let Some(f) = f {
        fields.push(format!(
            "\"hint\":\"f={f:.2}: доля весов с хоста. Время токена ≈ 11 мс (веса из VRAM) + f·1 ГБ / шина. \
             f велик → чинить попадания; f мал → чинить ядро.\""
        ));
    }
    let body = format!("{{\"ok\":{ok},{}}}", fields.join(","));
    respond(stream, "200 OK", "application/json; charset=utf-8", &body)
}

fn opt_json_str(v: Option<&str>) -> String {
    match v {
        Some(s) => format!("\"{}\"", engine::json_escape(s)),
        None => "null".to_string(),
    }
}

fn selftest(stream: &mut TcpStream, engine: Option<&Engine>, key: Option<&str>) -> io::Result<()> {
    use std::sync::atomic::Ordering;
    let port = LISTEN_PORT.load(Ordering::Relaxed);
    if port == 0 {
        return respond(
            stream,
            "503 Service Unavailable",
            "application/json; charset=utf-8",
            "{\"ok\":false,\"error\":\"self-test доступен только при запуске через `fulcrum serve`\"}",
        );
    }
    let auth = match key {
        Some(k) => format!("Authorization: Bearer {k}\r\n"),
        None => String::new(),
    };
    let req = format!("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Connection: close\r\n\r\n");
    let status = std::net::TcpStream::connect(("127.0.0.1", port)).and_then(|mut c| {
        use std::io::{Read, Write};
        c.set_read_timeout(Some(std::time::Duration::from_secs(5)))?;
        c.set_write_timeout(Some(std::time::Duration::from_secs(5)))?;
        c.write_all(req.as_bytes())?;
        let mut buf = String::new();
        c.read_to_string(&mut buf)?;
        Ok(buf.lines().next().unwrap_or("").to_string())
    });
    let body = match status {
        Ok(line) if line.contains(" 200") => format!(
            "{{\"ok\":true,\"status\":200,\"model\":{},\"key_ok\":{}}}",
            match engine {
                Some(e) => format!("\"{}\"", engine::json_escape(&e.id)),
                None => "null".to_string(),
            },
            key.is_some()
        ),
        Ok(line) => format!(
            "{{\"ok\":false,\"status\":{},\"error\":\"{}\"}}",
            line.split_whitespace()
                .nth(1)
                .and_then(|c| c.parse::<u16>().ok())
                .unwrap_or(0),
            engine::json_escape(&line)
        ),
        Err(e) => format!(
            "{{\"ok\":false,\"status\":0,\"error\":\"{}\"}}",
            engine::json_escape(&e.to_string())
        ),
    };
    respond(stream, "200 OK", "application/json; charset=utf-8", &body)
}

/// Ключ доступа из `FULCRUM_API_KEY` (пустая строка = ключ не нужен).
pub fn api_key() -> Option<String> {
    std::env::var("FULCRUM_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
}

/// Совпал ли ключ из запроса с ожидаемым.
///
/// Принимаем три формы, потому что клиенты расходятся: `Authorization: Bearer X`,
/// `Authorization: X` и `x-api-key: X`.
fn key_matches(got: &str, want: &str) -> bool {
    let got = got.trim();
    let got = got.strip_prefix("Bearer ").unwrap_or(got).trim();
    got == want
}

/// Что показать в ответ на неверный ключ (формат OpenAI, чтобы клиент понял).
fn unauthorized(stream: &mut TcpStream) -> io::Result<()> {
    respond(
        stream,
        "401 Unauthorized",
        "application/json; charset=utf-8",
        "{\"error\":{\"message\":\"неверный API-ключ (FULCRUM_API_KEY)\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}",
    )
}

/// Адрес, по которому к серверу подключаться: из `Host`, а если его нет — `bind`.
fn base_url(host: &str, bind: &str) -> String {
    let h = if host.trim().is_empty() { bind } else { host.trim() };
    format!("http://{h}")
}

/// Чем собран этот бинарь: версия + хеш коммита из `FULCRUM_BUILD`.
///
/// Зачем в логе и на странице: «я пересобрал образ, а ничего не изменилось»
/// невозможно отличить от «образ не пересобрался», пока не видно, что внутри.
pub fn build_stamp() -> String {
    let v = env!("CARGO_PKG_VERSION");
    match std::env::var("FULCRUM_BUILD") {
        Ok(b) if !b.trim().is_empty() => format!("{v}+{}", b.trim()),
        _ => format!("{v}+local"),
    }
}

/// `/api/info`: всё, что нужно, чтобы подключить клиент, — одним JSON.
fn info_json(req: &Request, hub: &Hub, key: Option<&str>) -> String {
    let engine = hub.engine();
    let engine = engine.as_deref();
    let base = base_url(&req.host, "localhost:8080");
    format!(
        "{{\"build\":\"{}\",\"base_url\":\"{}\",\"api_base\":\"{}/v1\",\"model\":{},\"loaded\":{},\"model_info\":{},\"key_required\":{},\"key_hint\":\"{}\",\"endpoints\":[\"/v1/models\",\"/v1/completions\",\"/api/stats\",\"/api/log\",\"/api/bench\",\"/health\"]}}",
        engine::json_escape(&build_stamp()),
        engine::json_escape(&base),
        engine::json_escape(&base),
        match engine {
            Some(e) => format!("\"{}\"", engine::json_escape(&e.id)),
            None => "null".to_string(),
        },
        engine.is_some(),
        hub.model_json(),
        key.is_some(),
        match key {
            Some(k) => engine::json_escape(&mask_key(k)),
            None => "не требуется — можно оставить пустым или вписать любое слово".to_string(),
        }
    )
}

/// Ключ для показа на странице: первые 3 символа и хвост, чтобы узнавалось «мой ли».
fn mask_key(k: &str) -> String {
    let n = k.chars().count();
    if n <= 8 {
        "•".repeat(n.max(4))
    } else {
        let head: String = k.chars().take(3).collect();
        let tail: String = k.chars().skip(n - 3).collect();
        format!("{head}…{tail}")
    }
}

/// Обработка соединения с моделью (или без неё).
pub fn handle_with(stream: &mut TcpStream, engine: Option<Arc<Engine>>) -> io::Result<()> {
    let hub = Hub::new(engine, analyze::models_dir());
    let key = api_key();
    handle_hub(stream, &hub, key.as_deref())
}

/// То же, но состояние и ключ переданы явно (так тесты не трогают окружение).
pub fn handle_with_key(stream: &mut TcpStream, hub: &Hub, key: Option<&str>) -> io::Result<()> {
    handle_hub(stream, hub, key)
}

/// Роутер: единственное место, где решается «что на какой путь».
pub fn handle_hub(stream: &mut TcpStream, hub: &Hub, key: Option<&str>) -> io::Result<()> {
    let req = match read_request(stream) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
        Err(e) => return Err(e),
    };

    // `/v1/*` — то, чем пользуются клиенты; остальное (страница, метрики,
    // анализ) открыто: это локальный монитор, а не публичный сервис.
    if let Some(want) = key {
        let guarded = req.path.starts_with("/v1/") || req.path.starts_with("/api/generate");
        if guarded && !key_matches(&req.auth, want) {
            return unauthorized(stream);
        }
    }

    let engine = hub.engine();
    let engine = engine.as_deref();

    match (req.method.as_str(), req.path.as_str()) {
        (_, "/api/info") => respond(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            &info_json(&req, hub, key),
        ),
        (_, "/api/selftest") => selftest(stream, engine, key),
        (_, "/api/log") => {
            let q = parse_query(&req.query);
            let since = q
                .iter()
                .find(|(k, _)| k == "since")
                .and_then(|(_, v)| v.parse::<u64>().ok())
                .unwrap_or(0);
            let (next, lines) = hub.log.since(since);
            let body = format!(
                "{{\"next\":{next},\"lines\":[{}]}}",
                lines
                    .iter()
                    .map(|l| format!("\"{}\"", engine::json_escape(l)))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            respond(stream, "200 OK", "application/json; charset=utf-8", &body)
        }
        (_, "/api/model") => {
            let body = format!(
                "{{\"model\":{},\"dir\":\"{}\"}}",
                hub.model_json(),
                engine::json_escape(&analyze::models_dir().display().to_string())
            );
            respond(stream, "200 OK", "application/json; charset=utf-8", &body)
        }
        ("POST", "/api/model/load") => model_load(stream, hub, &req),
        ("POST", "/api/model/unload") => {
            let had = hub.unload();
            let body = format!("{{\"ok\":true,\"unloaded\":{},\"model\":{}}}", had, hub.model_json());
            respond(stream, "200 OK", "application/json; charset=utf-8", &body)
        }
        (_, "/api/bench") => bench(stream, hub, engine, &req),
        (_, "/api/bench/hw") => bench_hw(stream, engine),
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
        (_, "/api/downloads") => respond(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            &hub.downloads.json(),
        ),
        ("POST", "/api/downloads/start") => download_start(stream, hub, &req),
        ("POST", "/api/downloads/cancel") => download_cancel(stream, hub, &req),
        (_, "/api/models") => respond(
            stream,
            "200 OK",
            "application/json; charset=utf-8",
            &analyze::models_json(hub.models_dir()),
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
            Some(e) => completions(stream, e, hub, &req.body),
            None => no_model(stream),
        },
        (_, "/api/generate") => match engine {
            Some(e) => generate_simple(stream, e, &req),
            None => no_model(stream),
        },
        _ => respond(stream, "404 Not Found", "text/plain; charset=utf-8", "404"),
    }
}

/// `POST /api/model/load?file=…&ctx=…&backend=…&threads=…&vram_mb=…`
///
/// Модель грузится синхронно: 26 ГБ с диска — это секунды, а ответ сразу
/// говорит, что получилось (и то же самое остаётся в журнале).
fn model_load(stream: &mut TcpStream, hub: &Hub, req: &Request) -> io::Result<()> {
    let r = LoadReq::from_query(&parse_query(&req.query));
    let started = std::time::Instant::now();
    match hub.load(&r) {
        Ok(e) => {
            let body = format!(
                "{{\"ok\":true,\"model\":{},\"seconds\":{:.2}}}",
                hub.model_json(),
                started.elapsed().as_secs_f32()
            );
            let _ = e;
            respond(stream, "200 OK", "application/json; charset=utf-8", &body)
        }
        Err(msg) => {
            let body = format!(
                "{{\"ok\":false,\"error\":\"{}\"}}",
                engine::json_escape(&msg)
            );
            respond(stream, "400 Bad Request", "application/json; charset=utf-8", &body)
        }
    }
}

/// `POST /api/downloads/start?id=…` или `?repo=owner/name&file=…` — начать загрузку.
///
/// Прогресс не ждём: `curl` крутится в своём потоке, страница опрашивает
/// `GET /api/downloads`. Так соединение не висит минуты на 18-гигабайтном файле.
fn download_start(stream: &mut TcpStream, hub: &Hub, req: &Request) -> io::Result<()> {
    let q = parse_query(&req.query);
    let get = |k: &str| {
        q.iter()
            .find(|(k2, _)| k2 == k)
            .map(|(_, v)| v.trim().to_string())
            .unwrap_or_default()
    };
    let id = get("id");
    let (code, body) = if !id.is_empty() {
        match hub.downloads.start_item(&id) {
            Ok(key) => (200, format!("{{\"ok\":true,\"key\":\"{}\"}}", engine::json_escape(&key))),
            Err((code, msg)) => (
                code,
                format!("{{\"ok\":false,\"error\":\"{}\"}}", engine::json_escape(&msg)),
            ),
        }
    } else {
        match hub.downloads.start_custom(&get("repo"), &get("file")) {
            Ok(key) => (200, format!("{{\"ok\":true,\"key\":\"{}\"}}", engine::json_escape(&key))),
            Err((code, msg)) => (
                code,
                format!("{{\"ok\":false,\"error\":\"{}\"}}", engine::json_escape(&msg)),
            ),
        }
    };
    let status = match code {
        200 => "200 OK",
        400 => "400 Bad Request",
        404 => "404 Not Found",
        409 => "409 Conflict",
        503 => "503 Service Unavailable",
        _ => "500 Internal Server Error",
    };
    respond(stream, status, "application/json; charset=utf-8", &body)
}

/// `POST /api/downloads/cancel?key=…` — отменить загрузку или убрать запись.
fn download_cancel(stream: &mut TcpStream, hub: &Hub, req: &Request) -> io::Result<()> {
    let q = parse_query(&req.query);
    let key = q
        .iter()
        .find(|(k, _)| k == "key")
        .map(|(_, v)| v.trim().to_string())
        .unwrap_or_default();
    if key.is_empty() {
        return respond(
            stream,
            "400 Bad Request",
            "application/json; charset=utf-8",
            "{\"ok\":false,\"error\":\"не указан `key` загрузки\"}",
        );
    }
    let (code, body) = match hub.downloads.cancel(&key) {
        Ok(cancelled) => (
            200,
            format!("{{\"ok\":true,\"cancelled\":{cancelled}}}"),
        ),
        Err((code, msg)) => (
            code,
            format!("{{\"ok\":false,\"error\":\"{}\"}}", engine::json_escape(&msg)),
        ),
    };
    let status = match code {
        200 => "200 OK",
        400 => "400 Bad Request",
        404 => "404 Not Found",
        _ => "500 Internal Server Error",
    };
    respond(stream, status, "application/json; charset=utf-8", &body)
}

/// `GET /api/bench?n=128&prompt=…` — честный замер на загруженной модели.
///
/// Считаем то, что важно для чата: сколько ждать **первый** токен (обработка
/// промпта) и с какой скоростью идёт декод после него. Ток/с «в среднем»
/// смешивает эти две величины и потому врёт.
fn bench(stream: &mut TcpStream, hub: &Hub, engine: Option<&Engine>, req: &Request) -> io::Result<()> {
    let Some(engine) = engine else {
        return respond(
            stream,
            "503 Service Unavailable",
            "application/json; charset=utf-8",
            "{\"ok\":false,\"error\":\"модель не загружена\"}",
        );
    };
    let q = parse_query(&req.query);
    let num = |k: &str| {
        q.iter()
            .find(|(key, _)| key == k)
            .and_then(|(_, v)| v.parse::<usize>().ok())
    };
    let n = num("n").unwrap_or(128).clamp(1, 512);
    let prompt = q
        .iter()
        .find(|(k, _)| k == "prompt")
        .map(|(_, v)| v.clone())
        .filter(|v| !v.trim().is_empty())
        // короткий промпт: меряем декод, а не «сколько влезет в контекст»
        .unwrap_or_else(|| "Hello".to_string());

    let started = std::time::Instant::now();
    let mut ttft: Option<std::time::Duration> = None;
    let mut chars = 0usize;
    let opts = GenOpts {
        max_tokens: n,
        temperature: 0.0,
        seed: 42,
    };
    let res = engine.generate(&prompt, &opts, |piece| {
        if ttft.is_none() {
            ttft = Some(started.elapsed());
        }
        chars += piece.chars().count();
        true
    });
    let total = started.elapsed();
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            hub.log.push(format!("замер не удался: {e}"));
            let body = format!("{{\"ok\":false,\"error\":\"{}\"}}", engine::json_escape(&e));
            return respond(stream, "400 Bad Request", "application/json; charset=utf-8", &body);
        }
    };
    let ttft = ttft.unwrap_or(total);
    let decode = total.saturating_sub(ttft).as_secs_f32().max(1e-4);
    let tps = res.completion_tokens as f32 / decode;
    let prompt_tps = res.prompt_tokens as f32 / ttft.as_secs_f32().max(1e-4);
    hub.log.push(format!(
        "замер: {} токенов за {:.1} с · {:.1} ток/с · первый токен {:.0} мс",
        res.completion_tokens,
        total.as_secs_f32(),
        tps,
        ttft.as_secs_f32() * 1000.0
    ));
    let stats = engine.backend_stats().unwrap_or_default();
    if !stats.is_empty() {
        hub.log.push(format!("профиль бэкенда: {stats}"));
    }
    let body = format!(
        "{{\"ok\":true,\"model\":\"{}\",\"backend\":\"{}\",\"threads\":{},\"tokens\":{},\"prompt_tokens\":{},\"tokens_per_sec\":{:.2},\"prompt_tokens_per_sec\":{:.2},\"ttft_ms\":{:.0},\"elapsed_ms\":{:.0},\"chars\":{},\"reason\":\"{}\",\"backend_stats\":\"{}\"}}",
        engine::json_escape(&engine.id),
        engine::json_escape(&engine.info.backend),
        engine.info.threads,
        res.completion_tokens,
        res.prompt_tokens,
        tps,
        prompt_tps,
        ttft.as_secs_f32() * 1000.0,
        total.as_secs_f32() * 1000.0,
        chars,
        engine::json_escape(&res.reason),
        engine::json_escape(&stats)
    );
    respond(stream, "200 OK", "application/json; charset=utf-8", &body)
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
fn completions(stream: &mut TcpStream, engine: &Engine, hub: &Hub, body: &str) -> io::Result<()> {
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
        hub.log.push(format!(
            "запрос: промпт {} ток · ответ {} ток · {}",
            res.prompt_tokens,
            res.completion_tokens,
            match engine.last_tokens_per_sec() {
                Some(t) => format!("{t:.1} ток/с"),
                None => "—".to_string(),
            }
        ));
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
            hub.log.push(format!(
                "запрос (поток): промпт {} ток · ответ {} ток",
                r.prompt_tokens, r.completion_tokens
            ));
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

/// Слушать `bind`. `engine = None` — стартуем без модели (её можно загрузить
/// со страницы или через `POST /api/model/load`).
pub fn serve(bind: &str, engine: Option<Arc<Engine>>) -> io::Result<()> {
    serve_hub(bind, Hub::new(engine, analyze::models_dir()))
}

/// То же, но состоянием управляет вызывающий (тесты и встраивание).
pub fn serve_hub(bind: &str, hub: Arc<Hub>) -> io::Result<()> {
    let listener = TcpListener::bind(bind)?;
    if let Some(port) = listener.local_addr().ok().map(|a| a.port()) {
        LISTEN_PORT.store(port, std::sync::atomic::Ordering::Relaxed);
    }
    let key = api_key();
    hub.log.push(format!("Fulcrum {} · {}", build_stamp(), match hub.engine() {
        Some(e) => format!("сервер на http://{bind}/ · модель {e:?}"),
        None => format!("сервер на http://{bind}/ · без модели (загрузить можно со страницы)"),
    }));
    hub.log.push(format!(
        "каталог моделей: {} · читаем форматы: {}",
        analyze::models_dir().display(),
        fulcrum_runtime::backend::supported_formats()
    ));
    if key.is_some() {
        hub.log.push("/v1/* требует ключ из FULCRUM_API_KEY".to_string());
    }
    for stream in listener.incoming() {
        match stream {
            // поток на соединение: зависший клиент не тормозит монитор
            Ok(mut s) => {
                let hub = hub.clone();
                let key = key.clone();
                std::thread::spawn(move || {
                    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                    // генерация может длиться дольше таймаута чтения: пишем без него
                    let _ = s.set_write_timeout(None);
                    let _ = handle_hub(&mut s, &hub, key.as_deref());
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
                card: "card1".to_string(),
                busy_percent: Some(97),
                temp_c: Some(64.5),
                power_w: Some(130.2),
                vram_used: Some(12_345_678_901),
                vram_total: Some(17_179_869_184),
            }),
            load1: 1.25,
            mem_used_kib: 5_000_000,
            mem_total_kib: 16_000_000,
            swap_used_kib: 0,
            swap_total_kib: 0,
            uptime_s: 3661.0,
        };
        let j = stats_json(&s);
        assert!(j.contains("\"card\":\"card1\""), "{j}");
        assert!(j.contains("\"busy\":97"));
        assert!(j.contains("\"temp_c\":64.5"));
        assert!(j.contains("\"load1\":1.25"));
        assert!(j.contains("\"uptime_s\":3661"));
        assert!(j.starts_with('{') && j.ends_with('}'));
    }

    #[test]
    fn json_null_gpu() {
        let s = SysStats { gpu: None, mem_used_kib: 0, mem_total_kib: 1, ..Default::default() };
        let j = stats_json(&s);
        assert!(j.contains("\"gpu\":null"));
    }

    #[test]
    fn page_is_light() {
        // одна страница, без внешних ресурсов — быстрая загрузка.
        // Блок «куда подключаться» со сниппетами cURL/Python/JS добавил ~8 КБ,
        // но CDN, шрифтов и картинок по-прежнему нет: только свои HTML/CSS/JS.
        assert!(PAGE.len() < 40 * 1024, "страница тяжелее 40 КБ: {}", PAGE.len());
        assert!(PAGE.contains("/api/stats"));
        assert!(PAGE.contains("/api/models") && PAGE.contains("/api/plan"));
        // главный вопрос новичка — «куда и с каким ключом»: ответ на странице
        assert!(PAGE.contains("/api/info"), "нет адреса для подключения");
        assert!(PAGE.contains("base URL") && PAGE.contains("API-ключ"));
        assert!(PAGE.contains("id=\"view-an\""), "нет вкладки анализа");
        assert!(!PAGE.contains("http://") && !PAGE.contains("https://"), "внешние ссылки");
        // загрузка модели, журнал и замер — всё со страницы
        for id in ["view-model", "view-bench", "view-log", "/api/model/load", "/api/bench", "/api/log"] {
            assert!(PAGE.contains(id), "на странице нет {id}");
        }
    }

    #[test]
    fn api_info_tells_where_to_connect() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = s;
                let hub = Hub::new(None, analyze::models_dir());
                let _ = handle_with_key(&mut s, &hub, Some("secret-key-123"));
            }
        });
        let mut s = TcpStream::connect(addr).unwrap();
        write!(s, "GET /api/info HTTP/1.1\r\nHost: 10.0.0.5:8080\r\n\r\n").unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        assert!(buf.starts_with("HTTP/1.1 200"), "{buf}");
        // адрес берётся из Host — тот, по которому клиент реально пришёл
        assert!(buf.contains("\"api_base\":\"http://10.0.0.5:8080/v1\""), "{buf}");
        assert!(buf.contains("\"key_required\":true"), "{buf}");
        // сам ключ на страницу не отдаём: только маску, чтобы узнать «свой ли»
        assert!(buf.contains("sec…123"), "{buf}");
        assert!(!buf.contains("secret-key-123"), "ключ утёк в ответ: {buf}");
        assert!(buf.contains("\"loaded\":false"), "{buf}");
    }

    #[test]
    fn api_key_gates_v1_but_not_the_monitor() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = s;
                let hub = Hub::new(None, analyze::models_dir());
                let _ = handle_with_key(&mut s, &hub, Some("k1"));
            }
        });
        let get = |req: &str| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            write!(s, "{req}").unwrap();
            let mut buf = String::new();
            s.read_to_string(&mut buf).unwrap();
            buf
        };
        // без ключа — 401 в формате OpenAI
        let no = get("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
        assert!(no.starts_with("HTTP/1.1 401"), "{no}");
        assert!(no.contains("invalid_api_key"), "{no}");
        // неверный ключ — тоже 401
        let bad = get("GET /v1/models HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer nope\r\n\r\n");
        assert!(bad.starts_with("HTTP/1.1 401"), "{bad}");
        // верный — пускаем (модели нет, поэтому 503 от /v1, но не 401)
        let ok = get("GET /v1/models HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer k1\r\n\r\n");
        assert!(!ok.starts_with("HTTP/1.1 401"), "{ok}");
        // x-api-key тоже принимается
        let alt = get("GET /v1/models HTTP/1.1\r\nHost: t\r\nx-api-key: k1\r\n\r\n");
        assert!(!alt.starts_with("HTTP/1.1 401"), "{alt}");
        // генерация «для страницы» тоже под ключом — иначе ключ обходится
        let g = get("GET /api/generate?prompt=hi HTTP/1.1\r\nHost: t\r\n\r\n");
        assert!(g.starts_with("HTTP/1.1 401"), "{g}");
        // монитор и метрики без ключа остаются доступны
        assert!(get("GET / HTTP/1.1\r\nHost: t\r\n\r\n").starts_with("HTTP/1.1 200"));
        assert!(get("GET /api/stats HTTP/1.1\r\nHost: t\r\n\r\n").starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn key_matching_accepts_the_usual_client_shapes() {
        assert!(key_matches("Bearer abc", "abc"));
        assert!(key_matches("abc", "abc"));
        assert!(key_matches("  Bearer abc  ", "abc"));
        assert!(!key_matches("Bearer abcd", "abc"));
        assert!(!key_matches("abc", "abc "));
        // без ключа на сервере маска не врёт: короткий ключ не показываем целиком
        assert_eq!(mask_key("short"), "•••••");
        assert_eq!(mask_key("sk-abcdefgh"), "sk-…fgh");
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
