//! Вкладка «модель» → «Скачать модель»: загрузка GGUF с Hugging Face с прогрессом.
//!
//! Почему через `curl`, а не «своим HTTPS»: сервер намеренно живёт без внешних
//! крейтов (std-only TCP), а TLS с нуля — это не та задача, ради которой стоит
//! тащить в проект rustls. `curl` есть в образе и на любой машине, где вообще
//! запускают ROCm; если его нет — вкладка честно скажет об этом, а не упадёт.
//!
//! Что здесь есть:
//!
//! * **каталог** — список моделей из `docs/MODELS.md` (по одной на проверяемое
//!   свойство: плотная/MoE, SPM/BPE, негативный тест), с размерами и «зачем»;
//! * **свой репозиторий** — `owner/name` + имя файла; имя можно не указывать,
//!   тогда оно находится по списку файлов репозитория (берём `Q4_K_M`);
//! * **прогресс** — байты/проценты/скорость/остаток, считается по размеру
//!   `.part`-файла, поэтому виден и при медленном канале, и после обрыва;
//! * **докачка** — `curl -C -`; повторный запуск продолжает с места обрыва;
//! * **отмена** — убивает процесс и убирает `.part`, а не оставляет мусор;
//! * **токен** — `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`, файл `hf auth login`
//!   (`$HF_HOME/token`, `~/.cache/huggingface/token`, `/root/...`,
//!   `/models/.hf-token`). В командную строку токен не попадает: он пишется в
//!   временный конфиг curl с правами 0600 и удаляется после загрузки.
//!
//! Имя файла на диске не может выйти за каталог моделей: `repo` — строго
//! `owner/name`, `file` — только базовое имя `*.gguf`. Каталог может быть
//! смонтирован только для чтения — тогда мы говорим об этом прямо, вместо
//! «curl exited with 23».

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::hub::Log;

/// Одна модель в каталоге: что качаем и что этим проверяем.
pub struct Item {
    /// Короткий id для API/страницы.
    pub id: &'static str,
    /// Заголовок карточки.
    pub title: &'static str,
    /// Репозиторий на HF (`owner/name`).
    pub repo: &'static str,
    /// Имя файла в репозитории.
    pub file: &'static str,
    /// Ожидаемый размер (для прогресса до первого байта).
    pub bytes: u64,
    /// Зачем эта модель: какое свойство движка она проверяет.
    pub why: &'static str,
    /// Пометка: объём VRAM, «негативный тест», «быстрый смоук».
    pub note: &'static str,
}

/// Каталог — один в один таблица из `docs/MODELS.md` §4.
///
/// Держим в коде, а не в JSON-файле: список короткий, а расхождение с
/// документацией ловится тестом (`catalog_is_documented`).
pub const CATALOG: &[Item] = &[
    Item {
        id: "qwen25-7b",
        title: "Qwen2.5-7B-Instruct · Q4_K_M",
        repo: "bartowski/Qwen2.5-7B-Instruct-GGUF",
        file: "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        bytes: 4_683_073_056,
        why: "плотная модель, BPE-словарь qwen2, GQA: базовый случай",
        note: "≈4.7 ГБ · 16 ГБ VRAM",
    },
    Item {
        id: "mistral-7b-v03",
        title: "Mistral-7B-Instruct-v0.3 · Q4_K_M",
        repo: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        file: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        bytes: 4_371_048_064,
        why: "плотная модель с SentencePiece-словарём: второй вид токенизатора",
        note: "≈4.4 ГБ · 16 ГБ VRAM",
    },
    Item {
        id: "llama31-8b",
        title: "Llama-3.1-8B-Instruct · Q4_K_M",
        repo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        bytes: 4_920_000_000,
        why: "BPE с пре-токенизатором llama3 и gated-репозиторий (нужен токен HF)",
        note: "≈4.9 ГБ · нужен токен",
    },
    Item {
        id: "qwen15-moe-a27b",
        title: "Qwen1.5-MoE-A2.7B-Chat · Q4_K_M",
        repo: "bartowski/Qwen1.5-MoE-A2.7B-Chat-GGUF",
        file: "Qwen1.5-MoE-A2.7B-Chat-Q4_K_M.gguf",
        bytes: 8_500_000_000,
        why: "MoE (qwen2moe, 60 экспертов): роутер, top-k, эксперты в VRAM",
        note: "≈8.5 ГБ · влезает в 16 ГБ",
    },
    Item {
        id: "qwen3-30b-a3b",
        title: "Qwen3-30B-A3B · Q4_K_M",
        repo: "unsloth/Qwen3-30B-A3B-GGUF",
        file: "Qwen3-30B-A3B-Q4_K_M.gguf",
        bytes: 18_600_000_000,
        why: "MoE 128 экспертов, top-8: главный случай для MI50 32 ГБ",
        note: "≈18 ГБ · только 32 ГБ",
    },
    Item {
        id: "qwen25-coder-7b",
        title: "Qwen2.5-Coder-7B-Instruct · Q4_K_M",
        repo: "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
        file: "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        bytes: 4_683_073_056,
        why: "код: своя BPE-таблица мержей, проверка на текстах с отступами",
        note: "≈4.7 ГБ · 16 ГБ VRAM",
    },
    Item {
        id: "llama32-1b",
        title: "Llama-3.2-1B-Instruct · Q8_0",
        repo: "bartowski/Llama-3.2-1B-Instruct-GGUF",
        file: "Llama-3.2-1B-Instruct-Q8_0.gguf",
        bytes: 1_320_000_000,
        why: "быстрый смоук на 1.3 ГБ: контракт, токенизатор, генерация за секунды",
        note: "≈1.3 ГБ · быстрый тест",
    },
    Item {
        id: "gemma3-12b",
        title: "Gemma-3-12B-it · Q4_K_M",
        repo: "bartowski/google_gemma-3-12b-it-GGUF",
        file: "google_gemma-3-12b-it-Q4_K_M.gguf",
        bytes: 7_300_000_000,
        why: "негативный тест: чужая архитектура должна дать внятный отказ",
        note: "≈7.3 ГБ · ожидаем отказ",
    },
];

/// Состояние загрузки.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// В очереди (ждём слота или разрешения имени файла).
    Queued,
    /// Качается.
    Running,
    /// Готово: файл на месте.
    Done,
    /// Ошибка: текст в `error`.
    Failed,
    /// Отменено пользователем.
    Cancelled,
}

impl State {
    pub fn code(&self) -> &'static str {
        match self {
            State::Queued => "queued",
            State::Running => "running",
            State::Done => "done",
            State::Failed => "failed",
            State::Cancelled => "cancelled",
        }
    }
    pub fn finished(&self) -> bool {
        matches!(self, State::Done | State::Failed | State::Cancelled)
    }
}

/// Одна загрузка. Поля меняются из потока-наблюдателя, поэтому живёт под `Mutex`.
pub struct Job {
    pub key: String,
    pub title: String,
    pub repo: String,
    /// Имя файла; пустое — разрешаем по списку файлов репозитория.
    pub file: String,
    pub total: u64,
    pub done: u64,
    pub state: State,
    pub error: Option<String>,
    /// Байт в секунду по последнему интервалу.
    pub speed_bps: f64,
    pub started: f64,
    pub finished: Option<f64>,
    child: Option<Child>,
    /// Временный конфиг curl с токеном — удаляем, когда процесс закончился.
    secret: Option<PathBuf>,
}

impl Job {
    fn new(key: String, title: String, repo: String, file: String) -> Job {
        Job {
            key,
            title,
            repo,
            file,
            total: 0,
            done: 0,
            state: State::Queued,
            error: None,
            speed_bps: 0.0,
            started: now(),
            finished: None,
            child: None,
            secret: None,
        }
    }

    /// Осталось секунд (0 — если размер или скорость неизвестны).
    pub fn eta_s(&self) -> u64 {
        if self.total == 0 || self.speed_bps <= 0.0 {
            return 0;
        }
        let left = self.total.saturating_sub(self.done) as f64;
        (left / self.speed_bps).max(0.0) as u64
    }

    pub fn percent(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        (self.done as f64 * 100.0 / self.total as f64).min(100.0)
    }
}

/// Сколько одновременных загрузок разрешаем: канал один, а очередь из десяти
/// `curl` только мешает друг другу.
const MAX_ACTIVE: usize = 3;

/// Менеджер загрузок: каталог + живые задания + журнал.
pub struct Manager {
    jobs: Mutex<Vec<Arc<Mutex<Job>>>>,
    log: Arc<Log>,
    /// Каталог моделей (`FULCRUM_MODELS_DIR`).
    dir: PathBuf,
}

impl Manager {
    pub fn new(dir: PathBuf, log: Arc<Log>) -> Arc<Manager> {
        Arc::new(Manager {
            jobs: Mutex::new(Vec::new()),
            log,
            dir,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn jobs(&self) -> Vec<Arc<Mutex<Job>>> {
        self.jobs.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Запустить загрузку из каталога по `id`.
    pub fn start_item(&self, id: &str) -> Result<String, (u16, String)> {
        let item = CATALOG
            .iter()
            .find(|i| i.id == id)
            .ok_or_else(|| (404, format!("нет такой модели в каталоге: {id}")))?;
        self.start(
            format!("cat:{}", item.id),
            item.title.to_string(),
            item.repo.to_string(),
            item.file.to_string(),
        )
    }

    /// Запустить загрузку своего репозитория: `repo` = `owner/name`,
    /// `file` — имя файла (пустое — подберём).
    pub fn start_custom(&self, repo: &str, file: &str) -> Result<String, (u16, String)> {
        let repo = repo.trim();
        let file = file.trim();
        check_repo(repo)?;
        if !file.is_empty() {
            check_file(file)?;
        }
        let title = if file.is_empty() {
            repo.to_string()
        } else {
            format!("{repo} · {file}")
        };
        self.start(
            format!("repo:{repo}:{file}"),
            title,
            repo.to_string(),
            file.to_string(),
        )
    }

    fn start(
        &self,
        key: String,
        title: String,
        repo: String,
        file: String,
    ) -> Result<String, (u16, String)> {
        // каталог должен быть записываемым: иначе скачивать некуда
        if let Err(e) = writable(&self.dir) {
            return Err((409, e));
        }
        // Файл уже на месте — качать заново не надо (и затирать чужой файл тоже).
        if !file.is_empty() && self.dir.join(&file).exists() {
            return Err((
                409,
                format!(
                    "файл уже есть: {file} в {} — откройте список моделей выше или удалите \
                     файл, если нужна свежая копия",
                    self.dir.display()
                ),
            ));
        }
        if which_curl().is_none() {
            return Err((
                503,
                "на сервере нет `curl` — скачивание недоступно. Поставьте `curl` и \
                 `ca-certificates` в образ (`apt-get install -y curl ca-certificates` в \
                 Debian/Ubuntu, `apk add curl ca-certificates` в Alpine) и перезапустите \
                 контейнер. Официальные образы fulcrum (runtime, tiny, gfx906) ставят его \
                 сами — значит база своя (цель `ext`) и в ней нет ни curl, ни пакетного \
                 менеджера. Пока curl нет: положите файл в каталог моделей на хосте."
                    .to_string(),
            ));
        }
        let mut jobs = self
            .jobs
            .lock()
            .map_err(|_| (500, "менеджер загрузок занят".to_string()))?;
        if let Some(j) = jobs
            .iter()
            .find(|j| j.lock().map(|g| g.key == key && !g.state.finished()).unwrap_or(false))
        {
            let j = j.lock().unwrap();
            return Err((
                409,
                format!("уже качается: {} ({})", j.title, j.state.code()),
            ));
        }
        let active = jobs
            .iter()
            .filter(|j| j.lock().map(|g| !g.state.finished()).unwrap_or(false))
            .count();
        if active >= MAX_ACTIVE {
            return Err((
                409,
                format!("уже {active} загрузки — дождитесь окончания одной из них"),
            ));
        }
        let job = Arc::new(Mutex::new(Job::new(key.clone(), title.clone(), repo, file)));
        jobs.push(job.clone());
        drop(jobs);

        self.log.push(format!("скачивание: {title}"));
        let dir = self.dir.clone();
        let log = self.log.clone();
        std::thread::spawn(move || run(job, dir, log));
        Ok(key)
    }

    /// Отменить загрузку (или убрать запись о законченной).
    pub fn cancel(&self, key: &str) -> Result<bool, (u16, String)> {
        let jobs = self.jobs();
        let found = jobs.iter().find(|j| j.lock().map(|g| g.key == key).unwrap_or(false));
        let Some(job) = found else {
            return Err((404, format!("нет загрузки с ключом {key}")));
        };
        {
            let mut g = job.lock().map_err(|_| (500, "задание занято".to_string()))?;
            if g.state.finished() {
                // законченную запись просто убираем из списка
                drop(g);
                if let Ok(mut all) = self.jobs.lock() {
                    all.retain(|j| j.lock().map(|x| x.key != key).unwrap_or(false));
                }
                cleanup(job); // запись уходит из списка — временный конфиг с токеном тоже
                return Ok(false);
            }
            if let Some(child) = g.child.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
            g.state = State::Cancelled;
            g.finished = Some(now());
            g.speed_bps = 0.0;
            g.error = None;
            // `.part` убираем здесь же, а не «когда-нибудь в наблюдателе»:
            // пользователь нажал «отмена» — мусора быть не должно сразу.
            if !g.file.is_empty() {
                let _ = std::fs::remove_file(self.dir.join(format!("{}.part", g.file)));
            }
        }
        let title = job.lock().map(|g| g.title.clone()).unwrap_or_default();
        self.log.push(format!("скачивание отменено: {title}"));
        cleanup(job); // токену в /tmp делать больше нечего
        Ok(true)
    }

    /// JSON для страницы: каталог (с состоянием «есть/качается»), живые задания
    /// и то, что нужно знать до старта (curl, токен, запись в каталог).
    pub fn json(&self) -> String {
        let jobs = self.jobs();
        let snap: Vec<(String, String)> = jobs
            .iter()
            .filter_map(|j| j.lock().ok().map(|g| (g.key.clone(), job_json(&g))))
            .collect();
        let find = |key: &str| -> Option<String> {
            snap.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
        };
        // какие файлы уже лежат в каталоге — чтобы кнопка стала «уже есть»
        let present: Vec<String> = std::fs::read_dir(&self.dir)
            .map(|rd| {
                rd.flatten()
                    .filter_map(|e| e.file_name().to_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let items: Vec<String> = CATALOG
            .iter()
            .map(|i| {
                let job = find(&format!("cat:{}", i.id));
                let have = present.iter().any(|p| p == i.file);
                format!(
                    "{{\"id\":\"{}\",\"title\":\"{}\",\"repo\":\"{}\",\"file\":\"{}\",\
                     \"bytes\":{},\"why\":\"{}\",\"note\":\"{}\",\"present\":{},\"job\":{}}}",
                    i.id,
                    esc(i.title),
                    esc(i.repo),
                    esc(i.file),
                    i.bytes,
                    esc(i.why),
                    esc(i.note),
                    have,
                    job.unwrap_or_else(|| "null".to_string())
                )
            })
            .collect();
        // свои репозитории: всё, что не из каталога
        let custom: Vec<String> = snap
            .iter()
            .filter(|(k, _)| !k.starts_with("cat:"))
            .map(|(_, v)| v.clone())
            .collect();
        let (curl, token) = (which_curl().is_some(), hf_token());
        format!(
            "{{\"dir\":\"{}\",\"writable\":{},\"curl\":{},\"token\":{},\"token_source\":{},\
             \"items\":[{}],\"custom\":[{}]}}",
            esc(&self.dir.display().to_string()),
            writable(&self.dir).is_ok(),
            curl,
            token.is_some(),
            match &token {
                Some((_, src)) => format!("\"{}\"", esc(src)),
                None => "null".to_string(),
            },
            items.join(","),
            custom.join(",")
        )
    }
}

fn job_json(j: &Job) -> String {
    format!(
        "{{\"key\":\"{}\",\"title\":\"{}\",\"repo\":\"{}\",\"file\":\"{}\",\"state\":\"{}\",\
         \"total\":{},\"done\":{},\"percent\":{:.1},\"speed_bps\":{:.0},\"eta_s\":{},\
         \"error\":{},\"started\":{:.0},\"finished\":{}}}",
        esc(&j.key),
        esc(&j.title),
        esc(&j.repo),
        esc(&j.file),
        j.state.code(),
        j.total,
        j.done,
        j.percent(),
        j.speed_bps,
        j.eta_s(),
        match &j.error {
            Some(e) => format!("\"{}\"", esc(e)),
            None => "null".to_string(),
        },
        j.started,
        match j.finished {
            Some(f) => format!("{f:.0}"),
            None => "null".to_string(),
        }
    )
}

/// Тело потока-загрузчика: разрешить имя → узнать размер → качать → проверить.
fn run(job: Arc<Mutex<Job>>, dir: PathBuf, log: Arc<Log>) {
    let (repo, want_file) = {
        let g = match job.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        (g.repo.clone(), g.file.clone())
    };
    let token = hf_token().map(|(t, _)| t);

    // 1. Имя файла: если не задано — спросим список файлов репозитория.
    let file = if want_file.is_empty() {
        match pick_file(&repo, token.as_deref()) {
            Ok(f) => f,
            Err(e) => return fail(&job, &log, e, &dir),
        }
    } else {
        want_file
    };
    if let Ok(mut g) = job.lock() {
        g.file = file.clone();
    }
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}?download=true");
    let final_path = dir.join(&file);
    let part_path = dir.join(format!("{file}.part"));

    // 2. Размер: HEAD по прямой ссылке (после редиректа на CDN).
    let total = head_len(&url, token.as_deref()).unwrap_or(0);
    if let Ok(mut g) = job.lock() {
        g.total = total;
        g.state = State::Running;
    }

    // 3. curl с токеном из временного конфига (в argv токена нет).
    let secret = match write_secret(token.as_deref()) {
        Ok(s) => s,
        Err(e) => return fail(&job, &log, format!("не смог подготовить токен: {e}"), &dir),
    };
    if let Ok(mut g) = job.lock() {
        g.secret = secret.clone();
    }
    let mut cmd = Command::new(curl_bin());
    cmd.arg("-L") // редирект на CDN
        .arg("--fail") // 404 → код 22, а не html в файл
        .arg("--retry")
        .arg("3")
        .arg("--retry-delay")
        .arg("2")
        .arg("-C")
        .arg("-") // докачка с места обрыва
        .arg("--connect-timeout")
        .arg("20")
        .arg("--silent")
        .arg("--show-error")
        .arg("-o")
        .arg(&part_path)
        .arg(&url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Some(conf) = &secret {
        cmd.arg("--config").arg(conf);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return fail(&job, &log, format!("не смог запустить curl: {e}"), &dir),
    };
    let stderr = child.stderr.take();
    if let Ok(mut g) = job.lock() {
        g.child = Some(child);
    }

    // 4. Наблюдение: размер `.part` каждые 250 мс — из него и прогресс, и скорость.
    let mut last = Instant::now();
    let mut last_bytes = 0u64;
    loop {
        std::thread::sleep(Duration::from_millis(250));
        let done = std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        let dt = last.elapsed().as_secs_f64().max(0.001);
        let mut finished: Option<Option<i32>> = None;
        if let Ok(mut g) = job.lock() {
            g.done = done;
            // Скорость обновляем только когда байты пришли. Иначе короткая
            // пауза сети «разгоняла» остаток до минут на ровном месте:
            // сглаживание с нулём тянет оценку вниз, а ETA — вверх.
            if done > last_bytes {
                let inst = (done - last_bytes) as f64 / dt;
                g.speed_bps = if g.speed_bps == 0.0 { inst } else { g.speed_bps * 0.7 + inst * 0.3 };
            }
            if let Some(c) = g.child.as_mut() {
                match c.try_wait() {
                    Ok(Some(st)) => {
                        finished = Some(st.code());
                        g.child = None;
                    }
                    Ok(None) => {}
                    Err(_) => {
                        finished = Some(Some(-1));
                        g.child = None;
                    }
                }
            }
        }
        last = Instant::now();
        last_bytes = done;
        if let Some(code) = finished {
            let cancelled = job.lock().map(|g| g.state == State::Cancelled).unwrap_or(false);
            if cancelled {
                let _ = std::fs::remove_file(&part_path);
                cleanup(&job);
                return;
            }
            let err = read_stderr(stderr);
            return finish(&job, &log, code, &part_path, &final_path, err, &dir);
        }
        // отмена могла прийти, пока curl ещё не завершился сам
        if let Ok(g) = job.lock() {
            if g.state == State::Cancelled {
                drop(g);
                let _ = std::fs::remove_file(&part_path);
                cleanup(&job);
                return;
            }
        }
    }
}

/// Финал: проверить код, размер и магию GGUF, переименовать `.part` → файл.
fn finish(
    job: &Arc<Mutex<Job>>,
    log: &Arc<Log>,
    code: Option<i32>,
    part: &Path,
    final_path: &Path,
    stderr: String,
    dir: &Path,
) {
    let done = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let total = job.lock().map(|g| g.total).unwrap_or(0);
    let ok_code = code == Some(0);
    if !ok_code {
        let hint = curl_hint(code, &stderr);
        let _ = std::fs::remove_file(part);
        return fail(job, log, hint, dir);
    }
    if done == 0 {
        let _ = std::fs::remove_file(part);
        return fail(job, log, "скачалось 0 байт — ссылка устарела или репозиторий закрыт".into(), dir);
    }
    if !is_gguf(part) {
        // Самый частый случай «скачалось меньше»: вместо модели пришла
        // HTML-страница согласия или редирект на логин. Совет — про токен.
        let _ = std::fs::remove_file(part);
        return fail(
            job,
            log,
            format!(
                "скачалось не GGUF ({} байт вместо {}) — вместо файла пришла страница \
                 (логин/согласие/ошибка). Нужен токен HF (HF_TOKEN или `hf auth login`) \
                 и принятое согласие репозитория",
                done,
                if total > 0 { total.to_string() } else { "?".to_string() }
            ),
            dir,
        );
    }
    if total > 0 && done < total {
        // настоящая модель, но канал оборвался: `.part` оставляем, докачаем
        return fail(
            job,
            log,
            format!(
                "недокачано: {} из {} байт — файл .part оставлен, повторный запуск продолжит",
                done, total
            ),
            dir,
        );
    }
    if final_path.exists() {
        let _ = std::fs::remove_file(part);
        return fail(
            job,
            log,
            format!("файл уже есть: {}", final_path.display()),
            dir,
        );
    }
    if let Err(e) = std::fs::rename(part, final_path) {
        return fail(job, log, format!("не смог переименовать .part: {e}"), dir);
    }
    if let Ok(mut g) = job.lock() {
        g.state = State::Done;
        g.done = done;
        g.total = done;
        g.speed_bps = 0.0;
        g.finished = Some(now());
    }
    cleanup(job);
    log.push(format!(
        "скачано: {} ({:.2} ГиБ) — файл в {}",
        final_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("?"),
        done as f64 / (1u64 << 30) as f64,
        dir.display()
    ));
}

fn fail(job: &Arc<Mutex<Job>>, log: &Arc<Log>, msg: String, _dir: &Path) {
    let title = if let Ok(mut g) = job.lock() {
        g.state = State::Failed;
        g.speed_bps = 0.0;
        g.finished = Some(now());
        g.error = Some(msg.clone());
        g.title.clone()
    } else {
        String::from("?")
    };
    cleanup(job);
    log.push(format!("скачивание не удалось ({title}): {msg}"));
}

/// Убрать временный конфиг с токеном.
fn cleanup(job: &Arc<Mutex<Job>>) {
    let secret = job.lock().ok().and_then(|mut g| g.secret.take());
    if let Some(p) = secret {
        let _ = std::fs::remove_file(p);
    }
}

fn read_stderr(mut stderr: Option<std::process::ChildStderr>) -> String {
    use std::io::Read;
    let mut buf = String::new();
    if let Some(e) = stderr.as_mut() {
        let _ = e.read_to_string(&mut buf);
    }
    buf.trim().to_string()
}

/// Человеческий текст вместо «curl: (22)».
fn curl_hint(code: Option<i32>, stderr: &str) -> String {
    let short: String = stderr.lines().next_back().unwrap_or("").chars().take(200).collect();
    match code {
        Some(22) => format!(
            "сервер ответил ошибкой (404/403): файла нет по этому имени или репозиторий \
             требует токен. Ответ curl: {short}"
        ),
        Some(23) => "не смог записать файл: каталог моделей только для чтения или кончилось место".to_string(),
        Some(28) => "истекло время ожидания — проверьте сеть".to_string(),
        Some(6) => "не разрешается имя huggingface.co — нет DNS/сети".to_string(),
        Some(35) => "сбой TLS — проверьте системное время и ca-certificates".to_string(),
        Some(c) => format!("curl завершился с кодом {c}: {short}"),
        None => format!("curl убит сигналом: {short}"),
    }
}

fn is_gguf(p: &Path) -> bool {
    use std::io::Read;
    let mut f = match std::fs::File::open(p) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut head = [0u8; 4];
    f.read_exact(&mut head).is_ok() && &head == b"GGUF"
}

fn writable(dir: &Path) -> Result<(), String> {
    if !dir.exists() {
        return Err(format!(
            "каталога моделей нет: {} — создайте его или задайте FULCRUM_MODELS_DIR",
            dir.display()
        ));
    }
    let probe = dir.join(".fulcrum-write-test");
    match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            Ok(())
        }
        Err(e) => Err(format!("в каталог {} нельзя писать ({e}). {}", dir.display(), diagnosis(dir))),
    }
}

/// Почему именно нельзя писать и что ровно сделать.
///
/// Раньше здесь был один совет «замените :ro на :rw» — и он не помогал, когда
/// монтирование уже rw, а uid контейнера (10001) не совпадает с владельцем
/// каталога на хосте (обычно 1000). Гадать не нужно: смонтирован ли каталог
/// только для чтения, видно в `/proc/self/mountinfo`, владельца — в `stat`.
fn diagnosis(dir: &Path) -> String {
    if is_read_only_mount(dir) {
        return "Каталог смонтирован только для чтения. В docker-compose.gfx906.yml \
                замените `:/models:ro` на `:/models:rw` и пересоздайте контейнер: \
                `docker compose -f docker-compose.gfx906.yml up -d --force-recreate`."
            .to_string();
    }
    let euid = libc_geteuid();
    let (owner_uid, owner_gid, mode) = owner_of(dir);
    let euid_s = if euid == 0 { "0 (root)".to_string() } else { euid.to_string() };
    let hint = format!(
        "Каталог принадлежит uid {owner_uid}:{owner_gid} (права {:o}), а процесс работает \
         под uid {euid_s}.",
        mode & 0o7777
    );
    if owner_uid != euid {
        // строки с ${...} держим отдельно: в format! фигурные скобки пришлось
        // бы экранировать, и текст команды перестаёт быть копируемым глазами
        const COMPOSE_USER: &str = "user: \"${PUID:-1000}:${PGID:-1000}\"";
        const RUN_AS_ME: &str = "PUID=$(id -u) PGID=$(id -g) MODELS_DIR=/home/admin/models docker compose -f docker-compose.gfx906.yml up -d --force-recreate";
        format!(
            "{hint} Проще всего — запустить контейнер под собой: в docker-compose.gfx906.yml \
             уже есть `{COMPOSE_USER}`, поэтому достаточно передать ваши номера: \
             `{RUN_AS_ME}`. Либо один раз разрешить запись всем: `chmod 777 {}`.",
            dir.display()
        )
    } else {
        format!(
            "{hint} Права на запись нет: `chmod u+rwx {}` (или `chmod 777`).",
            dir.display()
        )
    }
}

/// Смонтирован ли каталог (или его предок) только для чтения.
fn is_read_only_mount(dir: &Path) -> bool {
    let Ok(info) = std::fs::read_to_string("/proc/self/mountinfo") else {
        return false;
    };
    let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let mut best: Option<bool> = None;
    let mut best_len = 0;
    for line in info.lines() {
        // «36 25 0:32 / /models ro,relatime - ext4 /dev/sda1 rw»
        let Some((left, right)) = line.split_once(" - ") else { continue };
        let fields: Vec<&str> = left.split(' ').collect();
        if fields.len() < 6 {
            continue;
        }
        let mnt = PathBuf::from(fields[4]);
        if !dir.starts_with(&mnt) {
            continue;
        }
        let ro = fields[5].split(',').any(|o| o == "ro")
            || right.split(' ').nth(2).map(|o| o.split(',').any(|x| x == "ro")) == Some(true);
        let len = mnt.components().count();
        if len >= best_len {
            best_len = len;
            best = Some(ro);
        }
    }
    best.unwrap_or(false)
}

fn owner_of(dir: &Path) -> (u32, u32, u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let Ok(m) = std::fs::metadata(dir) {
            return (m.uid(), m.gid(), m.mode());
        }
    }
    (0, 0, 0o755)
}

#[cfg(unix)]
fn libc_geteuid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid(2) без аргументов, без побочных эффектов, всегда успешен.
    unsafe { geteuid() }
}
#[cfg(not(unix))]
fn libc_geteuid() -> u32 {
    0
}

/// `owner/name` — и ничего больше: ни схемы, ни лишних слэшей, ни `..`.
pub fn check_repo(repo: &str) -> Result<(), (u16, String)> {
    let bad = || {
        (
            400,
            "`repo` — в виде `owner/name` из huggingface.co (буквы, цифры, `-`, `_`, `.`)".to_string(),
        )
    };
    let mut parts = repo.split('/');
    let (o, n, extra) = (parts.next(), parts.next(), parts.next());
    let (o, n) = match (o, n, extra) {
        (Some(o), Some(n), None) => (o, n),
        _ => return Err(bad()),
    };
    // Имя владельца на HF — буквы/цифры/`-`/`_`, без точек: `evil.example/x`
    // и прочие «похожие на хост» строки отсекаем сразу, ещё до сети.
    let ok = |s: &str, dot: bool| {
        !s.is_empty()
            && !s.starts_with('.')
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_') || (dot && c == '.'))
    };
    if !ok(o, false) || !ok(n, true) {
        return Err(bad());
    }
    Ok(())
}

/// Имя файла: базовое имя `*.gguf`, без слэшей и `..`.
pub fn check_file(file: &str) -> Result<(), (u16, String)> {
    let bad = || {
        (
            400,
            "`file` — только имя файла в репозитории, заканчивающееся на .gguf".to_string(),
        )
    };
    if file.contains('/') || file.contains('\\') || file.contains("..") || !file.ends_with(".gguf") {
        return Err(bad());
    }
    if file.starts_with('.') || file.len() > 200 {
        return Err(bad());
    }
    Ok(())
}

/// Токен HF: переменные окружения, затем файлы, которые пишет `hf auth login`.
///
/// Возвращаем и источник — чтобы страница сказала, откуда он взялся (и не
/// показывала сам токен никогда).
pub fn hf_token() -> Option<(String, String)> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = std::env::var(var) {
            let v = v.trim().to_string();
            if !v.is_empty() {
                return Some((v, var.to_string()));
            }
        }
    }
    let mut paths: Vec<(PathBuf, String)> = Vec::new();
    if let Ok(hf) = std::env::var("HF_HOME") {
        paths.push((PathBuf::from(hf).join("token"), "HF_HOME/token".into()));
    }
    if let Ok(home) = std::env::var("HOME") {
        paths.push((
            PathBuf::from(&home).join(".cache/huggingface/token"),
            "~/.cache/huggingface/token".into(),
        ));
    }
    paths.push((
        PathBuf::from("/root/.cache/huggingface/token"),
        "/root/.cache/huggingface/token".into(),
    ));
    paths.push((PathBuf::from("/models/.hf-token"), "/models/.hf-token".into()));
    for (p, how) in paths {
        if let Ok(s) = std::fs::read_to_string(&p) {
            let s = s.trim().to_string();
            if !s.is_empty() {
                return Some((s, how));
            }
        }
    }
    None
}

/// Конфиг curl с заголовком авторизации: токен не попадает в `ps`.
fn write_secret(token: Option<&str>) -> Result<Option<PathBuf>, std::io::Error> {
    let Some(token) = token else {
        return Ok(None);
    };
    let path = std::env::temp_dir().join(format!("fulcrum-hf-{}-{}.conf", std::process::id(), now_millis()));
    let mut f = std::fs::File::create(&path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = f.set_permissions(std::fs::Permissions::from_mode(0o600));
    }
    writeln!(f, "header = \"Authorization: Bearer {token}\"")?;
    Ok(Some(path))
}

fn curl_bin() -> String {
    std::env::var("FULCRUM_CURL").unwrap_or_else(|_| "curl".to_string())
}

/// Есть ли curl в системе (ищем в PATH вручную: std не умеет `which`).
pub fn which_curl() -> Option<PathBuf> {
    let bin = curl_bin();
    let p = PathBuf::from(&bin);
    if p.components().count() > 1 {
        return if p.is_file() { Some(p) } else { None };
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let cand = dir.join(&bin);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    // PATH бывает урезан (systemd, `docker exec` без профиля) — смотрим и так.
    for dir in ["/usr/bin", "/usr/local/bin", "/bin", "/usr/sbin", "/sbin"] {
        let cand = Path::new(dir).join(&bin);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn curl_out(args: &[&str], token: Option<&str>) -> Result<String, String> {
    let mut cmd = Command::new(curl_bin());
    cmd.args(args)
        .arg("--silent")
        .arg("--show-error")
        .arg("--max-time")
        .arg("30")
        .stdin(Stdio::null());
    let secret = write_secret(token).map_err(|e| e.to_string())?;
    if let Some(conf) = &secret {
        cmd.arg("--config").arg(conf);
    }
    let out = cmd.output();
    if let Some(conf) = secret {
        let _ = std::fs::remove_file(conf);
    }
    let out = out.map_err(|e| format!("не смог запустить curl: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!("curl: {err}"));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Размер файла по HEAD-запросу. `None` — сервер не сказал (не ошибка: прогресс
/// тогда покажет только скачанное).
pub fn head_len(url: &str, token: Option<&str>) -> Option<u64> {
    let out = curl_out(&["-I", "-L", url], token).ok()?;
    // content-length приходит и от редиректа, и от CDN: берём максимум
    let mut best = 0u64;
    for line in out.lines() {
        let l = line.to_ascii_lowercase();
        if let Some(v) = l.strip_prefix("content-length:") {
            if let Ok(n) = v.trim().parse::<u64>() {
                best = best.max(n);
            }
        }
    }
    (best > 0).then_some(best)
}

/// Список файлов репозитория (имя, размер) через API HF.
pub fn hf_files(repo: &str, token: Option<&str>) -> Result<Vec<(String, u64)>, String> {
    check_repo(repo).map_err(|(_, m)| m)?;
    let url = format!("https://huggingface.co/api/models/{repo}?blobs=true");
    let body = curl_out(&["-L", &url], token)
        .map_err(|e| format!("список файлов {repo} не получен: {e}"))?;
    let mut out = Vec::new();
    let mut rest = body.as_str();
    while let Some(at) = rest.find("\"rfilename\":\"") {
        let tail = &rest[at + "\"rfilename\":\"".len()..];
        let Some(end) = tail.find('"') else { break };
        let name = tail[..end].to_string();
        // размер этого файла — в пределах его объекта
        let slice_end = tail[end..].find("\"rfilename\"").map(|i| end + i).unwrap_or(tail.len());
        let obj = &tail[end..slice_end];
        let mut size = 0u64;
        let mut o = obj;
        while let Some(i) = o.find("\"size\":") {
            o = &o[i + 7..];
            let num: String = o.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = num.parse::<u64>() {
                size = size.max(n);
            }
        }
        out.push((name, size));
        rest = &tail[end..];
    }
    if out.is_empty() {
        return Err(format!(
            "в репозитории {repo} не нашлось файлов — проверьте имя (для закрытых нужен токен)"
        ));
    }
    Ok(out)
}

/// Подобрать файл: точное совпадение не требуется — берём `Q4_K_M`, иначе
/// первый `*.gguf`, который не является куском многочастной загрузки.
fn pick_file(repo: &str, token: Option<&str>) -> Result<String, String> {
    let files = hf_files(repo, token)?;
    let gguf: Vec<&(String, u64)> = files
        .iter()
        .filter(|(n, _)| {
            n.ends_with(".gguf")
                && !n.contains("-0000") // части сплита
                && !n.to_ascii_lowercase().contains("iq2_")
                && !n.to_ascii_lowercase().contains("iq3_")
                && !n.to_ascii_lowercase().contains("iq4_") // кодбуки мы не умеем
        })
        .collect();
    if gguf.is_empty() {
        return Err(format!("в {repo} нет .gguf, которые мы умеем (IQ-кванты не поддержаны)"));
    }
    let prefer = ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0"];
    for p in prefer {
        if let Some((n, _)) = gguf.iter().find(|(n, _)| n.contains(p)) {
            return Ok(n.clone());
        }
    }
    Ok(gguf[0].0.clone())
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn now_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Каталог на странице и таблица в `docs/MODELS.md` не должны разъезжаться:
    /// это тот же список, что читает человек, и расхождение — баг документации.
    #[test]
    fn catalog_is_documented() {
        const DOC: &str = include_str!("../../../docs/MODELS.md");
        let table = DOC
            .split("## 4.")
            .nth(1)
            .and_then(|s| s.split("\n## ").next())
            .expect("в docs/MODELS.md нет §4 с таблицей моделей");
        let mut documented = 0;
        for line in table.lines() {
            if !line.starts_with("| ") {
                continue;
            }
            // в строке бывает не одна пара обратных кавычек (`llama3`, `qwen2moe`):
            // репозиторий — та, в которой есть `/`
            let Some(repo) = line.split('`').skip(1).step_by(2).find(|c| c.contains('/')) else {
                continue;
            };
            documented += 1;
            assert!(
                CATALOG.iter().any(|i| i.repo == repo),
                "в docs/MODELS.md есть {repo}, а в каталоге страницы — нет"
            );
        }
        assert_eq!(documented, CATALOG.len(), "строк в §4: {documented}, карточек: {}", CATALOG.len());
        for it in CATALOG {
            assert!(!it.title.is_empty() && !it.why.is_empty() && !it.note.is_empty());
            assert!(it.bytes > 0 && it.file.ends_with(".gguf"), "{}", it.id);
            check_file(it.file).expect("файл каталога обязан проходить проверку имени");
            check_repo(it.repo).expect("репозиторий каталога обязан проходить проверку");
        }
    }

    /// Мусор в `repo`/`file` отсекается до сети: иначе `../` уехал бы в путь файла.
    #[test]
    fn input_is_checked_before_network() {
        for ok in [
            "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "unsloth/Qwen3-30B-A3B-GGUF",
            "a_b/c.d",
        ] {
            assert!(check_repo(ok).is_ok(), "должно приниматься: {ok}");
        }
        for bad in [
            "", "nope", "a/b/c", "../x", "evil.example/x", "a/../b", "a b/c", "/x", "x/",
        ] {
            assert!(check_repo(bad).is_err(), "должно отклоняться: {bad}");
        }
        for ok in ["model-Q4_K_M.gguf", "a.gguf"] {
            assert!(check_file(ok).is_ok(), "должно приниматься: {ok}");
        }
        for bad in ["", "model.bin", "../x.gguf", "sub/x.gguf", "x\\y.gguf", ".gguf"] {
            assert!(check_file(bad).is_err(), "должно отклоняться: {bad}");
        }
    }

    /// Отказ должен называть uid и готовую команду, а не «замените :ro на :rw»
    /// (этот совет не помогал: монтирование уже было rw, но uid не совпадал).
    #[test]
    fn unwritable_dir_explains_who_owns_it() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("fulcrum-ro-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let err = writable(&dir).expect_err("в 0555 писать нельзя (кроме root)");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let _ = std::fs::remove_dir(&dir);
        if libc_geteuid() == 0 {
            return; // root пишет всюду: проверять нечего
        }
        assert!(
            err.contains("uid") || err.contains("только для чтения"),
            "нет диагноза: {err}"
        );
        assert!(
            err.contains("chmod") || err.contains("PUID") || err.contains(":rw"),
            "нет готового действия: {err}"
        );
    }
}
