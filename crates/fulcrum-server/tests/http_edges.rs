//! Крайние случаи HTTP-слоя монитора: разбор строки запроса, query-строка,
//! ответы 404, полнота заголовков. Тесты работают через `handle` на реальном
//! сокете — ровно так, как сервер живёт в проде.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

/// Прогоняет один запрос через `handle` и возвращает (заголовки, тело).
fn request(raw: &str) -> (String, String) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();

    let mut client = TcpStream::connect(addr).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let (mut server, _) = l.accept().unwrap();
    server.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

    client.write_all(raw.as_bytes()).unwrap();
    client.flush().unwrap();

    // сервер отвечает и закрывает соединение
    fulcrum_server::handle(&mut server).unwrap();
    drop(server);

    let mut buf = String::new();
    client.read_to_string(&mut buf).unwrap();
    let (head, body) = buf.split_once("\r\n\r\n").unwrap_or((&buf, ""));
    (head.to_string(), body.to_string())
}

fn status(head: &str) -> &str {
    head.lines().next().unwrap_or("")
}

#[test]
fn index_serves_page_with_length_and_close() {
    let (head, body) = request("GET / HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(head.contains("Content-Type: text/html; charset=utf-8"), "{head}");
    assert!(head.contains("Connection: close"), "{head}");
    // Content-Length обязан совпадать с телом, иначе клиент обрежет страницу
    let len: usize = head
        .lines()
        .find_map(|l| l.strip_prefix("Content-Length: "))
        .expect("нет Content-Length")
        .trim()
        .parse()
        .unwrap();
    assert_eq!(len, body.len(), "Content-Length не совпал с телом");
    assert!(body.contains("<!doctype html>") && body.contains("/api/stats"));
}

/// `/api/bench/hw` — проверка машины: без карты это честный `ok:false` с
/// причиной, а не 500 и не пустое тело. Страница обязана уметь её позвать.
#[test]
fn bench_hw_reports_machine_without_gpu() {
    let (head, body) = request("GET /api/bench/hw HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(status(&head), "HTTP/1.1 200 OK", "{head}");
    assert!(head.contains("application/json"), "{head}");
    assert!(body.starts_with('{') && body.ends_with('}'), "{body}");
    // либо измеренная шина, либо причина, по которой её не измерить
    assert!(
        body.contains("\"pcie\"") || body.contains("\"pcie_error\""),
        "нет ни шины, ни причины: {body}"
    );
    // на машине без ROCm библиотеки нет — это не ошибка сервера
    if !body.contains("\"pcie\"") {
        assert!(body.contains("\"ok\":false"), "{body}");
    }
    // профиля модели может не быть — поле обязано присутствовать как null
    assert!(body.contains("\"f\":"), "{body}");
    // rocBLAS: строка с версией или null — но поле есть всегда
    assert!(body.contains("\"rocblas\":"), "нет поля rocBLAS: {body}");
}

#[test]
fn page_has_machine_check_button() {
    let (_, body) = request("GET / HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(body.contains("/api/bench/hw"), "нет эндпоинта проверки на странице");
    assert!(body.contains("id=\"hw-go\""), "нет кнопки проверки");
    // карточка обязана говорить и про rocBLAS: на квантованной модели его нет,
    // и это не должно выглядеть поломкой
    assert!(body.contains("rocBLAS"), "на странице нет строки про rocBLAS");
    assert!(body.contains("j.rocblas"), "страница не читает поле rocblas");
}

#[test]
fn query_string_is_ignored() {
    let (head, body) = request("GET /health?ping=1&x=2 HTTP/1.1\r\n\r\n");
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert_eq!(body, r#"{"ok":true}"#);
}

#[test]
fn unknown_path_is_404_with_plain_body() {
    let (head, body) = request("GET /нет-такого HTTP/1.1\r\n\r\n");
    assert_eq!(status(&head), "HTTP/1.1 404 Not Found");
    assert!(head.contains("text/plain"), "{head}");
    assert_eq!(body, "404");
}

#[test]
fn method_is_not_checked_but_path_is() {
    // маршрутизация только по пути: POST на /health отдаёт тот же ответ
    let (head, body) = request("POST /health HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert_eq!(body, r#"{"ok":true}"#);
    // а POST на неизвестный путь — по-прежнему 404
    let (head, _) = request("POST /api/nope HTTP/1.1\r\n\r\n");
    assert_eq!(status(&head), "HTTP/1.1 404 Not Found");
}

#[test]
fn empty_request_falls_back_to_index() {
    // пустая строка запроса: сервер не должен падать, путь по умолчанию «/»
    let (head, body) = request("\r\n");
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(body.contains("<!doctype html>"));
}

#[test]
fn stats_endpoint_returns_json() {
    let (head, body) = request("GET /api/stats HTTP/1.1\r\n\r\n");
    assert_eq!(status(&head), "HTTP/1.1 200 OK");
    assert!(head.contains("application/json"), "{head}");
    let t = body.trim();
    assert!(t.starts_with('{') && t.ends_with('}'), "не JSON: {t}");
    assert!(t.contains("\"cpu\""), "{t}");
    assert!(!t.contains("NaN") && !t.contains("inf"), "в JSON попал NaN/Inf: {t}");
}
