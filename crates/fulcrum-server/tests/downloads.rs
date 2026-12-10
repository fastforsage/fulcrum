//! Скачивание моделей с Hugging Face: каталог, прогресс, отмена, ошибки.
//!
//! Сети здесь нет: `curl` подменяется заглушкой (`FULCRUM_CURL`), которая умеет
//! ровно то, что нужно проверить — отдать `Content-Length`, записать файл,
//! притвориться 403, HTML-страницей согласия, «медленным» каналом.
//!
//! Всё в одном тесте намеренно: сценарии меняют переменные окружения процесса
//! (`FULCRUM_CURL`, `STUB_MODE`), а тесты в одном бинарнике идут параллельно.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use fulcrum_server::{handle_hub, Hub};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fulcrum-dl-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Заглушка curl: разбирает аргументы, которые реально передаёт сервер.
fn stub_curl(dir: &Path) -> PathBuf {
    let p = dir.join("curl-stub.sh");
    let script = r#"#!/usr/bin/env bash
# STUB_MODE: ok | fail403 | html | slow | empty
out=""; url=""; head=0
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -I) head=1; shift ;;
    --config) shift 2 ;;
    --retry|--retry-delay|--connect-timeout|--max-time) shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
mode="${STUB_MODE:-ok}"
# список файлов репозитория (для своего репо без имени файла)
case "$url" in
  */api/models/*)
    printf '{"siblings":[{"rfilename":"model-Q8_0.gguf","size":64},{"rfilename":"model-Q4_K_M.gguf","lfs":{"size":4096}}]}'
    exit 0 ;;
esac
if [ "$head" = "1" ]; then
  printf 'HTTP/1.1 200 OK\r\ncontent-length: 4096\r\n\r\n'
  exit 0
fi
case "$mode" in
  fail403) echo "curl: (22) The requested URL returned error: 403" >&2; exit 22 ;;
  empty)   exit 0 ;;
  html)    printf '<html>login required</html>' > "$out"; exit 0 ;;
  slow)
    head -c 1024 /dev/zero > "$out"; sleep 5; head -c 3072 /dev/zero >> "$out"; exit 0 ;;
  *)
    sleep 0.2
    printf 'GGUF' > "$out"
    head -c 4092 /dev/zero >> "$out"
    exit 0 ;;
esac
"#;
    std::fs::write(&p, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    p
}

struct Stand {
    addr: std::net::SocketAddr,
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

    fn raw(&self, req: &str) -> String {
        let mut c = TcpStream::connect(self.addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        c.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        let _ = c.read_to_string(&mut buf);
        buf
    }
}

/// Тело HTTP-ответа (после пустой строки).
fn body(resp: &str) -> String {
    resp.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default()
}

/// Ждать, пока задание в каталоге дойдёт до терминального состояния.
fn wait_job(s: &Stand, id: &str, limit: Duration) -> String {
    let started = Instant::now();
    loop {
        let j = body(&s.get("/api/downloads"));
        let item = j.split("{\"id\":\"").find(|part| part.starts_with(id)).unwrap_or("");
        if item.contains("\"state\":\"done\"")
            || item.contains("\"state\":\"failed\"")
            || item.contains("\"state\":\"cancelled\"")
        {
            return item.to_string();
        }
        assert!(
            started.elapsed() < limit,
            "задание {id} не завершилось за {limit:?}: {j}"
        );
        std::thread::sleep(Duration::from_millis(120));
    }
}

fn wait_state(s: &Stand, needle: &str, limit: Duration) -> String {
    let started = Instant::now();
    loop {
        let j = body(&s.get("/api/downloads"));
        if j.contains(needle) {
            return j;
        }
        assert!(started.elapsed() < limit, "не дождались {needle}: {j}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn catalog_progress_cancel_and_errors() {
    let root = tmpdir("main");
    let models = root.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let stub = stub_curl(&root);

    std::env::set_var("FULCRUM_CURL", stub.to_str().unwrap());
    std::env::remove_var("STUB_MODE");
    // токен не должен утечь из окружения машины в тест
    std::env::remove_var("HF_TOKEN");
    std::env::remove_var("HUGGING_FACE_HUB_TOKEN");

    let s = Stand::new(models.clone());

    // --- 1. каталог: все пункты docs/MODELS.md, ничего не качается само ---
    let j = body(&s.get("/api/downloads"));
    assert!(j.contains("\"curl\":true"), "{j}");
    assert!(j.contains("\"writable\":true"), "{j}");
    for id in [
        "qwen25-7b",
        "mistral-7b-v03",
        "llama31-8b",
        "qwen15-moe-a27b",
        "qwen3-30b-a3b",
        "qwen25-coder-7b",
        "llama32-1b",
        "gemma3-12b",
    ] {
        assert!(j.contains(&format!("\"id\":\"{id}\"")), "нет {id} в каталоге: {j}");
    }
    assert!(j.contains("\"present\":false"), "файлов ещё нет: {j}");

    // --- 2. загрузка из каталога: прогресс → готово → файл на месте ---
    let r = s.post("/api/downloads/start?id=llama32-1b");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert!(body(&r).contains("\"ok\":true"), "{r}");
    let item = wait_job(&s, "llama32-1b", Duration::from_secs(20));
    assert!(item.contains("\"state\":\"done\""), "{item}");
    let file = models.join("Llama-3.2-1B-Instruct-Q8_0.gguf");
    assert!(file.is_file(), "файл не появился");
    let bytes = std::fs::read(&file).unwrap();
    assert_eq!(&bytes[..4], b"GGUF", "магия GGUF на месте");
    assert_eq!(bytes.len(), 4096, "размер совпал с Content-Length");
    assert!(
        !models.join("Llama-3.2-1B-Instruct-Q8_0.gguf.part").exists(),
        ".part убран после успеха"
    );
    // в журнале — и старт, и результат (страница показывает то же)
    let log = body(&s.get("/api/log?since=0"));
    assert!(log.contains("скачивание:"), "{log}");
    assert!(log.contains("скачано:"), "{log}");
    // страница видит, что файл уже есть
    assert!(body(&s.get("/api/downloads")).contains("\"present\":true"));

    // --- 3. повторный запуск не качает заново ---
    let r = s.post("/api/downloads/start?id=llama32-1b");
    assert!(r.starts_with("HTTP/1.1 409"), "файл уже есть: {r}");
    assert!(body(&r).contains("уже есть"), "{r}");

    // --- 4. отмена посреди загрузки ---
    std::env::set_var("STUB_MODE", "slow");
    assert!(s.post("/api/downloads/start?id=qwen25-7b").starts_with("HTTP/1.1 200"));
    // прогресс живой: заглушка уже отдала 1024 из 4096 байт и «зависла»,
    // значит percent должен быть строго между 0 и 100
    let started = Instant::now();
    loop {
        let j = body(&s.get("/api/downloads"));
        let seg = j
            .split("\"id\":\"")
            .find(|p| p.starts_with("qwen25-7b"))
            .unwrap_or("");
        let pct = seg
            .split("\"percent\":")
            .nth(1)
            .and_then(|t| t.split(',').next())
            .and_then(|t| t.trim().parse::<f64>().ok());
        if let Some(pct) = pct {
            if pct > 0.0 && pct < 100.0 {
                assert!(seg.contains("\"state\":\"running\""), "{seg}");
                assert!(seg.contains("\"speed_bps\":") && seg.contains("\"eta_s\":"));
                break;
            }
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "прогресс не идёт: {j}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let r = s.post("/api/downloads/cancel?key=cat:qwen25-7b");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert!(body(&r).contains("\"cancelled\":true"), "{r}");
    let item = wait_job(&s, "qwen25-7b", Duration::from_secs(10));
    assert!(item.contains("\"state\":\"cancelled\""), "{item}");
    assert!(
        !models.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf.part").exists(),
        "отмена убирает .part"
    );

    // --- 5. 403 от HF: понятный текст, а не «curl: (22)» ---
    std::env::set_var("STUB_MODE", "fail403");
    assert!(s.post("/api/downloads/start?id=mistral-7b-v03").starts_with("HTTP/1.1 200"));
    let item = wait_job(&s, "mistral-7b-v03", Duration::from_secs(20));
    assert!(item.contains("\"state\":\"failed\""), "{item}");
    assert!(item.contains("403") || item.contains("токен"), "{item}");

    // --- 6. вместо файла пришла HTML-страница согласия ---
    std::env::set_var("STUB_MODE", "html");
    assert!(s.post("/api/downloads/start?id=llama31-8b").starts_with("HTTP/1.1 200"));
    let item = wait_job(&s, "llama31-8b", Duration::from_secs(20));
    assert!(item.contains("\"state\":\"failed\""), "{item}");
    assert!(item.contains("не GGUF"), "{item}");

    // --- 7. свой репозиторий без имени файла: имя подбирается по списку ---
    std::env::remove_var("STUB_MODE");
    let r = s.post("/api/downloads/start?repo=someone/tiny-gguf");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    // ждём свой (не каталожный) пункт — и именно с автоподобранным именем
    let j = wait_state(
        &s,
        "\"key\":\"repo:someone/tiny-gguf:\",\"title\":\"someone/tiny-gguf\",\"repo\":\"someone/tiny-gguf\",\
         \"file\":\"model-Q4_K_M.gguf\",\"state\":\"done\"",
        Duration::from_secs(20),
    );
    assert!(
        models.join("model-Q4_K_M.gguf").is_file(),
        "выбран Q4_K_M, а не первый попавшийся: {j}"
    );
    // запись о своём репозитории видна отдельным блоком и убирается
    assert!(body(&s.get("/api/downloads")).contains("\"custom\":[{"));
    let r = s.post("/api/downloads/cancel?key=repo:someone/tiny-gguf:");
    assert!(r.starts_with("HTTP/1.1 200"), "убрать законченную: {r}");
    assert!(body(&r).contains("\"cancelled\":false"), "{r}");

    // --- 8. проверки ввода: чужая схема, выход из каталога, неизвестный id ---
    let r = s.post("/api/downloads/start?repo=evil.example/x");
    assert!(r.starts_with("HTTP/1.1 400"), "{r}");
    let r = s.post("/api/downloads/start?repo=owner/name&file=../../etc/passwd");
    assert!(r.starts_with("HTTP/1.1 400"), "{r}");
    let r = s.post("/api/downloads/start?file=model.gguf");
    assert!(r.starts_with("HTTP/1.1 400"), "repo обязателен: {r}");
    let r = s.post("/api/downloads/start?id=no-such-model");
    assert!(r.starts_with("HTTP/1.1 404"), "{r}");
    let r = s.post("/api/downloads/cancel?key=nope");
    assert!(r.starts_with("HTTP/1.1 404"), "{r}");

    // --- 9. нет curl — говорим об этом сразу, а не после «ничего не вышло» ---
    std::env::set_var("FULCRUM_CURL", "/nonexistent/curl");
    let r = s.post("/api/downloads/start?id=qwen25-coder-7b");
    assert!(r.starts_with("HTTP/1.1 503"), "{r}");
    assert!(body(&r).contains("curl"), "{r}");
    assert!(body(&s.get("/api/downloads")).contains("\"curl\":false"));

    // --- 10. каталог только для чтения: подсказка про :ro → :rw ---
    std::env::set_var("FULCRUM_CURL", stub.to_str().unwrap());
    let ro = root.join("models-ro");
    std::fs::create_dir_all(&ro).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o500)).unwrap();
    }
    let s2 = Stand::new(ro.clone());
    let j = body(&s2.get("/api/downloads"));
    if cfg!(unix) && libc_geteuid() != 0 {
        assert!(j.contains("\"writable\":false"), "{j}");
        let r = s2.post("/api/downloads/start?id=llama32-1b");
        assert!(r.starts_with("HTTP/1.1 409"), "{r}");
        assert!(body(&r).contains("rw"), "подсказка про монтирование: {r}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o700));
    }

    // --- 11. страница: вкладка «модель» умеет скачивание ---
    let page = body(&s.get("/"));
    for needle in [
        "Скачать модель",
        "dl-list",       // список карточек с прогрессом
        "dl-custom",     // поле «свой репозиторий»
        "/api/downloads",// опрос состояния
        "HF_TOKEN",      // подсказка про токен
        "dl-dir",        // куда кладём файлы
    ] {
        assert!(page.contains(needle), "на странице нет {needle}");
    }
    assert!(page.contains("dlBar") && page.contains("dlStats"), "нет отрисовки прогресса");

    // задание из шага 3 (уже есть) уберём, чтобы не мешало другим прогонам
    let _ = s.post("/api/downloads/cancel?key=cat:llama32-1b");
    let _ = s.hub;
}

/// Эффективный uid без libc: читаем `/proc/self/status` (второе поле `Uid:`).
#[cfg(unix)]
fn libc_geteuid() -> u32 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Uid:"))
                .and_then(|l| l.split_whitespace().nth(2))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(1000)
}
