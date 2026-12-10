//! Состояние сервера: загруженная модель, журнал событий и замеры.
//!
//! До этого модель выбиралась один раз при старте (`--model`), и поменять её
//! можно было только перезапуском контейнера. Теперь моделью управляет
//! [`Hub`]: её можно загрузить и выгрузить из веб-интерфейса, а каждый шаг
//! попадает в журнал, который видно в браузере и в `docker logs`.
//!
//! Модель лежит за `RwLock`: читатели (HTTP-запросы) берут `Arc<Engine>` и
//! отпускают замок сразу, поэтому долгая генерация не блокирует выгрузку —
//! выгрузка дождётся только смены `Arc`, а уже начатая генерация доработает
//! на своей копии и освободит память, когда закончит.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::engine::Engine;

/// Журнал событий сервера: кольцевой буфер с номерами строк.
///
/// Номер нужен, чтобы страница забирала только новое (`/api/log?since=N`),
/// а не весь журнал каждую секунду.
pub struct Log {
    seq: AtomicU64,
    lines: Mutex<VecDeque<(u64, String)>>,
}

impl Default for Log {
    fn default() -> Self {
        Log::new()
    }
}

impl Log {
    pub fn new() -> Log {
        Log {
            seq: AtomicU64::new(0),
            lines: Mutex::new(VecDeque::with_capacity(512)),
        }
    }

    /// Записать строку. Одновременно печатаем в stderr: `docker logs` должен
    /// показывать то же, что вкладка «журнал», иначе журнал бесполезен.
    pub fn push(&self, msg: impl AsRef<str>) {
        let msg = msg.as_ref().to_string();
        let stamp = clock();
        let n = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        eprintln!("{stamp} {msg}");
        if let Ok(mut q) = self.lines.lock() {
            q.push_back((n, format!("{stamp} {msg}")));
            while q.len() > 500 {
                q.pop_front();
            }
        }
    }

    /// Строки после `since`. Возвращает `(следующий номер, строки)`.
    pub fn since(&self, since: u64) -> (u64, Vec<String>) {
        let next = self.seq.load(Ordering::Relaxed);
        let q = match self.lines.lock() {
            Ok(q) => q,
            Err(_) => return (next, Vec::new()),
        };
        let lines = q
            .iter()
            .filter(|(n, _)| *n > since)
            .map(|(_, s)| s.clone())
            .collect();
        (next, lines)
    }

    /// Сколько строк всего (для тестов и `/api/log` без `since`).
    pub fn len(&self) -> usize {
        self.lines.lock().map(|q| q.len()).unwrap_or(0)
    }
}

/// `12:03:41` — время в журнале без даты: сервер живёт часами, не годами.
fn clock() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let s = secs % 86_400;
    format!("{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

/// Что просили загрузить.
#[derive(Debug, Clone, Default)]
pub struct LoadReq {
    pub file: String,
    pub ctx: Option<usize>,
    /// `cpu`, `hip` или `auto` (по умолчанию).
    pub backend: String,
    pub threads: Option<usize>,
    pub vram_mb: Option<usize>,
}

impl LoadReq {
    /// Разобрать из query-строки страницы.
    pub fn from_query(q: &[(String, String)]) -> LoadReq {
        let get = |k: &str| {
            q.iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let num = |k: &str| get(k).and_then(|v| v.parse::<usize>().ok());
        LoadReq {
            file: get("file").unwrap_or_default(),
            ctx: num("ctx"),
            backend: get("backend").unwrap_or_else(default_load_backend),
            threads: num("threads"),
            vram_mb: num("vram_mb"),
        }
    }
}

/// Чем грузить модель, если в запросе не сказано: на GPU-only стенде — hip,
/// иначе cpu (странице удобнее не знать про FULCRUM_REQUIRE_GPU).
fn default_load_backend() -> String {
    match std::env::var("FULCRUM_REQUIRE_GPU") {
        Ok(v) if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes") => {
            "hip".to_string()
        }
        _ => "cpu".to_string(),
    }
}

/// Сколько потоков взять, если не задано.
fn resolve_threads(want: Option<usize>) -> usize {
    want.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    })
    .clamp(1, 32)
}

/// GPU-бэкенд: те же правила, что у `fulcrum serve --backend hip`.
fn hip_backend(vram_mb: Option<usize>) -> Result<Box<dyn fulcrum_runtime::backend::Backend>, String> {
    let hip = fulcrum_hip::Hip::load().map_err(|e| e.to_string())?;
    let path = std::env::var("FULCRUM_HSACO")
        .or_else(|_| std::env::var("FULCRUM_HIP_MODULE"))
        .map_err(|_| {
            "не заданы ядра gfx906: FULCRUM_HIP_MODULE=… (см. docs/HIP.md)".to_string()
        })?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let b = fulcrum_runtime::hip::HipBackend::open_with_hip(hip, &bytes)?;
    Ok(Box::new(match vram_mb {
        Some(mb) => b.with_vram_budget(mb),
        None => b,
    }))
}

/// Состояние сервера, общее для всех соединений.
pub struct Hub {
    engine: RwLock<Option<Arc<Engine>>>,
    /// `Arc`, а не голый `Log`: менеджер загрузок пишет в тот же журнал из
    /// своего потока, и «кто чем владеет» должен быть честным.
    pub log: Arc<Log>,
    models_dir: PathBuf,
    /// Скачивание моделей с Hugging Face (вкладка «модель»).
    pub downloads: Arc<crate::downloads::Manager>,
    /// Один загрузчик за раз: два клика «загрузить» не должны тянуть файл дважды.
    loading: Mutex<()>,
}

impl Hub {
    pub fn new(engine: Option<Arc<Engine>>, models_dir: PathBuf) -> Arc<Hub> {
        let log = Arc::new(Log::new());
        let downloads = crate::downloads::Manager::new(models_dir.clone(), log.clone());
        let hub = Arc::new(Hub {
            engine: RwLock::new(engine),
            log,
            models_dir,
            loading: Mutex::new(()),
            downloads,
        });
        if let Some(e) = hub.engine() {
            hub.log.push(format!("модель загружена: {}", e.describe()));
        }
        hub
    }

    pub fn engine(&self) -> Option<Arc<Engine>> {
        self.engine.read().ok().and_then(|g| g.clone())
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Загрузить модель из каталога моделей. `Err` — текст для человека.
    pub fn load(&self, r: &LoadReq) -> Result<Arc<Engine>, String> {
        let _one = self.loading.lock().map_err(|_| "загрузчик занят".to_string())?;
        let path = crate::analyze::resolve(&self.models_dir, &r.file)
            .map_err(|f| f.1.clone())?;
        let kind = r.backend.to_ascii_lowercase();
        self.log.push(format!(
            "загрузка: {} (backend {}, ctx {}, потоков {})",
            path.display(),
            kind,
            r.ctx.map(|c| c.to_string()).unwrap_or_else(|| "как в модели".into()),
            resolve_threads(r.threads)
        ));

        // Контракт модели читаем до загрузки: в журнале окажется полный список
        // того, чего файлу не хватает для нашего графа, — а не одна строка
        // ошибки после многосекундного чтения весов. Шапка читается мгновенно.
        match fulcrum_runtime::contract::of_path(&path) {
            Ok(c) => {
                for line in c.log_lines() {
                    self.log.push(line);
                }
            }
            Err(e) => self.log.push(format!("шапка GGUF не прочитана: {e}")),
        }

        let backend: Box<dyn fulcrum_runtime::backend::Backend> = match kind.as_str() {
            "hip" | "gpu" => hip_backend(r.vram_mb).map_err(|e| {
                self.log.push(format!("ошибка GPU: {e}"));
                e
            })?,
            "auto" => match hip_backend(r.vram_mb) {
                Ok(b) => b,
                Err(e) => {
                    self.log.push(format!("GPU недоступен ({e}) — работаю на CPU"));
                    Box::new(fulcrum_runtime::backend::CpuBackend::with_threads(
                        resolve_threads(r.threads),
                    ))
                }
            },
            _ => Box::new(fulcrum_runtime::backend::CpuBackend::with_threads(
                resolve_threads(r.threads),
            )),
        };

        let started = std::time::Instant::now();
        let engine = Engine::open(&path, backend, r.ctx).map_err(|e| {
            self.log.push(format!("не загрузилось: {e}"));
            e
        })?;
        let engine = Arc::new(engine);
        // Меняем модель под замком на запись: новые запросы увидят уже её,
        // начатые доработают на старой (их `Arc` живёт до конца генерации).
        if let Ok(mut g) = self.engine.write() {
            *g = Some(engine.clone());
        }
        self.log.push(format!(
            "готово за {:.1} с: {}",
            started.elapsed().as_secs_f32(),
            engine.describe()
        ));
        Ok(engine)
    }

    /// Выгрузить модель. `true` — если было что выгружать.
    pub fn unload(&self) -> bool {
        let had = match self.engine.write() {
            Ok(mut g) => g.take().map(|e| e.id.clone()),
            Err(_) => None,
        };
        match had {
            Some(id) => {
                self.log.push(format!("модель выгружена: {id}"));
                true
            }
            None => false,
        }
    }

    /// JSON про текущую модель (для `/api/info` и `/api/model`).
    pub fn model_json(&self) -> String {
        match self.engine() {
            Some(e) => format!(
                "{{\"id\":\"{}\",\"backend\":\"{}\",\"tok\":\"{}\",\"threads\":{},\"layers\":{},\"d_model\":{},\"vocab\":{},\"ctx\":{}}}",
                crate::engine::json_escape(&e.id),
                crate::engine::json_escape(&e.info.backend),
                e.tokenizer_kind(),
                e.info.threads,
                e.info.layers,
                e.info.d_model,
                e.info.vocab,
                e.info.ctx
            ),
            None => "null".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fulcrum-hub-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn log_keeps_order_and_gives_only_new_lines() {
        let l = Log::new();
        l.push("первая");
        l.push("вторая");
        let (next, lines) = l.since(0);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].ends_with("первая") && lines[1].ends_with("вторая"));
        let (next2, more) = l.since(next);
        assert_eq!(next2, next);
        assert!(more.is_empty(), "новых строк быть не должно: {more:?}");
        l.push("третья");
        let (_, more) = l.since(next);
        assert_eq!(more.len(), 1);
        assert!(more[0].ends_with("третья"));
    }

    #[test]
    fn log_is_a_ring_but_numbers_keep_growing() {
        let l = Log::new();
        for i in 0..600 {
            l.push(format!("строка {i}"));
        }
        assert_eq!(l.len(), 500, "буфер ограничен");
        let (next, lines) = l.since(0);
        assert_eq!(next, 600);
        assert_eq!(lines.len(), 500);
        assert!(lines.last().unwrap().ends_with("строка 599"));
    }

    #[test]
    fn load_and_unload_change_the_current_model() {
        let d = tmpdir("load");
        let src = fulcrum_testkit::Synth::tiny().gguf().write("hub-model");
        std::fs::copy(&src, d.join("m.gguf")).unwrap();
        let hub = Hub::new(None, d.clone());

        assert!(hub.engine().is_none());
        assert_eq!(hub.model_json(), "null");

        let e = hub.load(&LoadReq { file: "m.gguf".into(), ..Default::default() }).unwrap();
        assert_eq!(e.info.layers, 2);
        assert!(hub.engine().is_some());
        assert!(hub.model_json().contains("\"layers\":2"));
        // в журнале видно и загрузку, и готовность
        let (_, lines) = hub.log.since(0);
        assert!(lines.iter().any(|l| l.contains("загрузка:")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("готово за")), "{lines:?}");

        assert!(hub.unload());
        assert!(hub.engine().is_none());
        assert!(!hub.unload(), "второй раз выгружать нечего");
        let (_, lines) = hub.log.since(0);
        assert!(lines.iter().any(|l| l.contains("выгружена")), "{lines:?}");
    }

    #[test]
    fn load_rejects_foreign_paths_and_bad_files() {
        let d = tmpdir("bad");
        let hub = Hub::new(None, d.clone());
        let e = hub.load(&LoadReq { file: "../secret.gguf".into(), ..Default::default() });
        assert!(e.is_err(), "выход из каталога запрещён");
        let e = hub.load(&LoadReq { file: "nope.gguf".into(), ..Default::default() });
        assert!(e.unwrap_err().contains("nope.gguf"));
        // мусор вместо GGUF — понятная ошибка, а не паника
        std::fs::write(d.join("junk.gguf"), b"not a gguf").unwrap();
        let e = hub.load(&LoadReq { file: "junk.gguf".into(), ..Default::default() });
        assert!(e.is_err());
        assert!(hub.engine().is_none(), "после отказа модель не появилась");
    }
}
