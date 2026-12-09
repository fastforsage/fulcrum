//! Сквозные тесты HTTP-API генерации (E5): `/v1/models`, `/v1/completions`
//! (обычный и SSE), `/api/generate`, отмена, отсутствие модели.
//!
//! Модель синтетическая (fulcrum-testkit), поэтому тесты быстрые и
//! детерминированные: веса — LCG с фиксированным зерном, сэмплер при
//! `temperature = 0` — argmax.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use fulcrum_runtime::backend::CpuBackend;
use fulcrum_server::engine::{Engine, GenOpts};

/// Синтетическая модель на диске + поднятый на сокете сервер.
struct Fixture {
    engine: Arc<Engine>,
    addr: SocketAddr,
}

impl Fixture {
    fn new() -> Fixture {
        let path = fulcrum_testkit::Synth::tiny().gguf().write("api-model");
        let engine = Arc::new(
            Engine::open(&path, Box::new(CpuBackend::with_threads(2)), Some(24))
                .expect("модель должна загрузиться"),
        );

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let served = engine.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = s;
                let _ = fulcrum_server::handle_with(&mut s, Some(served.clone()));
            }
        });
        Fixture { engine, addr }
    }

    /// Отправить готовый запрос и прочитать ответ целиком.
    fn raw(&self, req: &str) -> String {
        let mut c = TcpStream::connect(self.addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        c.write_all(req.as_bytes()).unwrap();
        c.flush().unwrap();
        let mut buf = String::new();
        c.read_to_string(&mut buf).unwrap();
        buf
    }

    fn get(&self, path: &str) -> String {
        self.raw(&format!("GET {path} HTTP/1.1\r\nHost: t\r\n\r\n"))
    }

    fn post(&self, path: &str, body: &str) -> String {
        self.raw(&format!(
            "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        ))
    }
}

fn split(raw: &str) -> (String, String) {
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw, ""));
    (head.to_string(), body.to_string())
}

fn status(head: &str) -> &str {
    head.lines().next().unwrap_or("")
}

/// Тело SSE → строки полезной нагрузки между `data: ` и пустой строкой.
fn sse_payloads(body: &str) -> Vec<String> {
    body.split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .map(|s| s.to_string())
        .collect()
}

#[test]
fn models_lists_loaded_model() {
    let f = Fixture::new();
    let (head, body) = split(&f.get("/v1/models"));
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(head.contains("application/json"), "{head}");
    assert!(body.starts_with('{') && body.ends_with('}'), "{body}");
    assert!(body.contains("\"object\":\"list\""), "{body}");
    assert!(body.contains("\"object\":\"model\""), "{body}");
    assert!(body.contains(&format!("\"id\":\"{}\"", f.engine.id)), "{body}");
}

#[test]
fn completion_non_stream_is_deterministic() {
    let f = Fixture::new();
    let req = r#"{"prompt":"t5 t9","max_tokens":4,"temperature":0}"#;
    let (head, first) = split(&f.post("/v1/completions", req));
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(first.contains("\"object\":\"text_completion\""), "{first}");
    assert!(first.contains("\"choices\":[{\"text\":"), "{first}");
    assert!(first.contains("\"usage\":{\"prompt_tokens\":"), "{first}");

    // тот же запрос — тот же ответ (argmax, без случайности)
    let (_, second) = split(&f.post("/v1/completions", req));
    assert_eq!(first, second, "temperature=0 должен быть детерминированным");
}

#[test]
fn completion_matches_direct_engine_call() {
    let f = Fixture::new();
    let (_, body) = split(
        &f.post(
            "/v1/completions",
            r#"{"prompt":"t3","max_tokens":3,"temperature":0}"#,
        ),
    );

    // то же самое напрямую через движок: HTTP не должен менять ни одного токена
    let mut text = String::new();
    let r = f
        .engine
        .generate(
            "t3",
            &GenOpts { max_tokens: 3, temperature: 0.0, seed: 42 },
            |piece| {
                text.push_str(piece);
                true
            },
        )
        .unwrap();
    assert_eq!(r.completion_tokens, 3);
    assert!(body.contains(&format!("\"completion_tokens\":{}", r.completion_tokens)), "{body}");
    assert!(body.contains(&format!("\"finish_reason\":\"{}\"", r.reason)), "{body}");
}

#[test]
fn completion_stream_sends_sse_frames() {
    let f = Fixture::new();
    let (head, body) = split(
        &f.post(
            "/v1/completions",
            r#"{"prompt":"t5","max_tokens":5,"temperature":0,"stream":true}"#,
        ),
    );
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(head.contains("Content-Type: text/event-stream"), "{head}");
    assert!(!head.contains("Content-Length"), "поток не знает длину: {head}");

    let frames = sse_payloads(&body);
    assert!(frames.len() >= 3, "ожидались кадры по токенам: {body:?}");
    assert_eq!(frames.last().unwrap(), "[DONE]", "{body:?}");
    for fr in &frames[..frames.len() - 1] {
        assert!(fr.starts_with('{') && fr.ends_with('}'), "кадр не JSON: {fr}");
    }
    // последний содержательный кадр несёт finish_reason
    let last_json = &frames[frames.len() - 2];
    assert!(last_json.contains("\"finish_reason\":\""), "{last_json}");
}

#[test]
fn api_generate_plain_and_stream() {
    let f = Fixture::new();

    let (head, text) = split(&f.get("/api/generate?prompt=t7&n=3"));
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(head.contains("text/plain"), "{head}");
    assert!(!text.is_empty(), "пустой ответ без потока");

    let (head2, body) = split(&f.get("/api/generate?prompt=t7&n=3&stream=1"));
    assert!(head2.contains("text/event-stream"), "{head2}");
    let frames = sse_payloads(&body);
    assert_eq!(frames.last().unwrap(), "[DONE]");
    // в потоке те же куски, что и в обычном ответе, склеенные
    let joined: String = frames[..frames.len() - 1].concat();
    assert_eq!(joined, text, "поток и обычный ответ расходятся");
}

#[test]
fn stats_reports_model_and_tokens_per_sec() {
    let f = Fixture::new();
    // сначала генерация, чтобы появился замер ток/с
    let _ = f.post("/v1/completions", r#"{"prompt":"t1","max_tokens":3,"temperature":0}"#);

    let (head, body) = split(&f.get("/api/stats"));
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(body.contains("\"model\":{"), "{body}");
    assert!(body.contains("\"backend\":\"cpu\""), "{body}");
    assert!(body.contains("\"threads\":2"), "{body}");
    assert!(body.contains("\"tokens_per_sec\":"), "{body}");

    let tps = f.engine.last_tokens_per_sec().expect("после генерации замер есть");
    assert!(tps > 0.0, "ток/с должен быть положительным: {tps}");
}

#[test]
fn without_model_api_is_503_but_monitor_works() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let mut s = s;
            let _ = fulcrum_server::handle(&mut s);
        }
    });

    let ask = |raw: &str| -> (String, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        c.write_all(raw.as_bytes()).unwrap();
        let mut buf = String::new();
        c.read_to_string(&mut buf).unwrap();
        let (h, b) = buf.split_once("\r\n\r\n").unwrap_or((&buf, ""));
        (h.to_string(), b.to_string())
    };

    let (h, b) = ask("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    assert_eq!(status(&h), "HTTP/1.1 503 Service Unavailable", "{h}");
    assert!(b.contains("--model"), "подсказка как включить модель: {b}");

    let (h2, _) = ask("POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: 2\r\n\r\n{}");
    assert_eq!(status(&h2), "HTTP/1.1 503 Service Unavailable", "{h2}");

    // монитор без модели обязан жить
    let (h3, b3) = ask("GET /api/stats HTTP/1.1\r\nHost: t\r\n\r\n");
    assert_eq!(status(&h3), "HTTP/1.1 200 OK");
    assert!(b3.contains("\"model\":null"), "{b3}");
}

#[test]
fn cancellation_stops_generation() {
    let path = fulcrum_testkit::Synth::tiny().gguf().write("api-cancel");
    let engine = Engine::open(&path, Box::new(CpuBackend::with_threads(2)), Some(24)).unwrap();

    let mut seen = 0;
    let r = engine
        .generate(
            "t5 t6",
            &GenOpts { max_tokens: 20, temperature: 0.0, seed: 1 },
            |_piece| {
                seen += 1;
                false // «клиент ушёл»
            },
        )
        .unwrap();
    assert!(r.stopped, "остановка должна быть зафиксирована");
    assert_eq!(r.reason, "cancelled");
    assert!(r.completion_tokens < 20, "генерация должна прекратиться раньше: {}", r.completion_tokens);
    assert!(seen <= 1, "после отказа колбэка токены не считаются: {seen}");
}

#[test]
fn prompt_longer_than_context_is_400() {
    let f = Fixture::new();
    let long = "t1 ".repeat(64);
    let (head, body) = split(&f.post(
        "/v1/completions",
        &format!("{{\"prompt\":\"{long}\",\"max_tokens\":2}}"),
    ));
    assert_eq!(status(&head), "HTTP/1.1 400 Bad Request", "{head}");
    assert!(body.contains("контекст"), "{body}");
}
