//! Загрузка/выгрузка модели, журнал и замер — то, что раньше требовало
//! перезапуска контейнера, а теперь делается кнопками на странице.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use fulcrum_server::{handle_hub, Hub};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fulcrum-modelapi-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Stand {
    addr: std::net::SocketAddr,
    #[allow(dead_code)]
    hub: std::sync::Arc<Hub>,
}

impl Stand {
    fn new(dir: PathBuf) -> Stand {
        let hub = Hub::new(None, dir);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let served = hub.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = s;
                let _ = handle_hub(&mut s, &served, None);
            }
        });
        Stand { addr, hub }
    }

    fn get(&self, path: &str) -> String {
        self.raw(&format!("GET {path} HTTP/1.1\r\nHost: t\r\n\r\n"))
    }

    fn post(&self, path: &str) -> String {
        self.raw(&format!(
            "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Length: 0\r\n\r\n"
        ))
    }

    /// POST с JSON-телом (для `/v1/chat/completions`).
    #[allow(dead_code)] // держим рядом с `post`: пригодится в следующих тестах
    fn post_body(&self, path: &str, body: &str) -> String {
        self.raw(&format!(
            "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        ))
    }

    fn raw(&self, req: &str) -> String {
        let mut c = TcpStream::connect(self.addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        c.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        c.read_to_string(&mut buf).unwrap();
        buf
    }
}

fn body(resp: &str) -> &str {
    resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("")
}

#[test]
fn model_load_unload_and_bench_from_http() {
    let d = tmpdir("full");
    let src = fulcrum_testkit::Synth::tiny().gguf().write("api-load");
    std::fs::copy(&src, d.join("tiny.gguf")).unwrap();
    let s = Stand::new(d);

    // без модели /v1 отвечает 503, а не 500 и не паникой
    assert!(s.get("/v1/models").starts_with("HTTP/1.1 503"));

    // загрузка
    let r = s.post("/api/model/load?file=tiny.gguf&ctx=16&backend=cpu&threads=2");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert!(body(&r).contains("\"ok\":true"), "{r}");
    assert!(body(&r).contains("\"layers\":2"), "{r}");

    // /api/info и /v1/models видят загруженную модель
    let info = s.get("/api/info");
    assert!(info.contains("\"loaded\":true"), "{info}");
    assert!(info.contains("\"ctx\":16"), "ctx из запроса применён: {info}");
    assert!(s.get("/v1/models").starts_with("HTTP/1.1 200"));

    // замер на живой модели: ток/с и время первого токена — числа, а не нули
    let b = s.get("/api/bench?n=8&prompt=hello");
    assert!(b.starts_with("HTTP/1.1 200"), "{b}");
    let j = body(&b);
    assert!(j.contains("\"ok\":true"), "{j}");
    assert!(j.contains("\"tokens_per_sec\":"), "{j}");
    assert!(!j.contains("\"tokens_per_sec\":0,"), "скорость не может быть нулевой: {j}");
    assert!(j.contains("\"ttft_ms\":"), "{j}");

    // журнал: загрузка, готовность и замер. Контракт модели пишется до
    // загрузки весов, чтобы в журнале было видно, чего файлу не хватает.
    let log = s.get("/api/log?since=0");
    assert!(log.contains("загрузка:") && log.contains("готово за"), "{log}");
    assert!(log.contains("контракт модели: архитектура"), "{log}");
    assert!(log.contains("замер:"), "{log}");
    let next: u64 = body(&log)
        .split("\"next\":")
        .nth(1)
        .and_then(|r| r.split(',').next())
        .and_then(|v| v.parse().ok())
        .expect("next в ответе");
    let tail = s.get(&format!("/api/log?since={next}"));
    assert!(body(&tail).contains("\"lines\":[]"), "новых строк нет: {tail}");

    // выгрузка: модель ушла, ручка снова 503
    let u = s.post("/api/model/unload");
    assert!(u.starts_with("HTTP/1.1 200"), "{u}");
    assert!(body(&u).contains("\"unloaded\":true"), "{u}");
    assert!(s.get("/v1/models").starts_with("HTTP/1.1 503"));
    // второй раз выгружать нечего — но ответ всё равно успешный
    assert!(body(&s.post("/api/model/unload")).contains("\"unloaded\":false"));
}

#[test]
fn load_reports_what_went_wrong_instead_of_dying() {
    let d = tmpdir("err");
    std::fs::write(d.join("junk.gguf"), b"not a gguf at all").unwrap();
    let s = Stand::new(d);

    let r = s.post("/api/model/load?file=nope.gguf");
    assert!(r.starts_with("HTTP/1.1 400"), "{r}");
    assert!(body(&r).contains("\"ok\":false"), "{r}");

    let r = s.post("/api/model/load?file=../etc/passwd");
    assert!(r.starts_with("HTTP/1.1 400"), "выход из каталога запрещён: {r}");

    let r = s.post("/api/model/load?file=junk.gguf");
    assert!(r.starts_with("HTTP/1.1 400"), "мусорный файл — понятная ошибка: {r}");
    // после всех отказов модель так и не появилась
    assert!(s.get("/api/info").contains("\"loaded\":false"));

    // замер без модели — 503 с подсказкой, а не «ok»
    let b = s.get("/api/bench?n=4");
    assert!(b.starts_with("HTTP/1.1 503"), "{b}");
    assert!(body(&b).contains("не загружена"), "{b}");
}

#[test]
fn load_names_every_missing_parameter_in_log_and_response() {
    // Файл без двух обязательных ключей: и в ответе, и в журнале должен быть
    // полный список, а не первое препятствие.
    let d = tmpdir("contract");
    let src = fulcrum_testkit::Synth::tiny()
        .gguf()
        .without_meta("llama.attention.head_count")
        .without_meta("llama.feed_forward_length")
        .write("api-contract-missing");
    std::fs::copy(&src, d.join("broken.gguf")).unwrap();
    let s = Stand::new(d);

    let r = s.post("/api/model/load?file=broken.gguf&backend=cpu");
    assert!(r.starts_with("HTTP/1.1 400"), "{r}");
    let b = body(&r);
    assert!(b.contains("llama.attention.head_count"), "{b}");
    assert!(b.contains("llama.feed_forward_length"), "{b}");

    let log = s.get("/api/log?since=0");
    assert!(log.contains("контракт модели: не подходит"), "{log}");
    assert!(log.contains("attention.head_count"), "{log}");
    // и модель действительно не загрузилась
    assert!(s.get("/api/info").contains("\"loaded\":false"));
}

#[test]
fn bench_switches_between_models() {
    // переключение модели без перезапуска: llama → moe (раскладка другая)
    let d = tmpdir("switch");
    let a = fulcrum_testkit::Synth::tiny().gguf().write("api-a");
    let b = fulcrum_testkit::SynthMoe::tiny().gguf().write("api-b");
    std::fs::copy(&a, d.join("dense.gguf")).unwrap();
    std::fs::copy(&b, d.join("moe.gguf")).unwrap();
    let s = Stand::new(d);

    assert!(s.post("/api/model/load?file=dense.gguf").starts_with("HTTP/1.1 200"));
    assert!(s.get("/api/info").contains("\"layers\":2"));
    // вторая загрузка поверх первой — тоже успешно, модель сменилась
    assert!(s.post("/api/model/load?file=moe.gguf").starts_with("HTTP/1.1 200"));
    let info = s.get("/api/info");
    assert!(info.contains("\"layers\":1"), "загрузилась MoE-модель: {info}");
    assert!(s.get("/api/bench?n=4").starts_with("HTTP/1.1 200"));
}

#[test]
fn bpe_model_loads_and_generates_text() {
    // Qwen-подобная модель: словарь gpt2 (BPE). Раньше такие не грузились
    // вообще — «тип gpt2 не поддерживается».
    let d = tmpdir("bpe");
    let src = fulcrum_testkit::Synth::bpe().gguf_bpe().write("api-bpe");
    std::fs::copy(&src, d.join("qwen-tiny.gguf")).unwrap();
    let s = Stand::new(d);

    let r = s.post("/api/model/load?file=qwen-tiny.gguf&ctx=32&backend=cpu&threads=2");
    assert!(r.starts_with("HTTP/1.1 200"), "BPE-модель должна грузиться: {r}");
    assert!(body(&r).contains("\"ok\":true"), "{r}");

    // замер идёт, то есть токенизатор умеет и encode, и decode
    let b = s.get("/api/bench?n=8&prompt=Hello%20world");
    assert!(b.starts_with("HTTP/1.1 200"), "{b}");
    assert!(body(&b).contains("\"ok\":true"), "{b}");

    // генерация: текст собирается обратно из BPE-байтов, а не остаётся «ĠHello»
    let e = s.hub.engine().expect("движок после загрузки");
    let res = e
        .generate(
            "Hello world",
            &fulcrum_server::GenOpts { max_tokens: 8, temperature: 0.0, seed: 1 },
            |_| true,
        )
        .expect("генерация");
    assert!(res.prompt_tokens >= 2, "промпт закодирован: {}", res.prompt_tokens);
    // промпт вернулся из токенов ровно тем же текстом — значит байтовая таблица
    // GPT-2 применяется в обе стороны
    assert!(res.text.starts_with("Hello world"), "декод промпта: {:?}", res.text);
    assert!(
        !res.text.contains('Ġ'),
        "байтовый алфавит не должен протекать в текст: {:?}",
        res.text
    );

    let u = s.post("/api/model/unload");
    assert!(body(&u).contains("\"unloaded\":true"), "{u}");
}
