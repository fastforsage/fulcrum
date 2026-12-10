//! Вкладка «Анализ»: то же, что `fulcrum inspect`, но в браузере.
//!
//! Сервер только читает **шапку** GGUF (24-гигабайтный файл разбирается
//! мгновенно) и считает план раскладки из `fulcrum_runtime::plan`. Модель при
//! этом не загружается, GPU не трогается — вкладкой можно пользоваться на
//! работающем сервере.
//!
//! Каталог с моделями — `FULCRUM_MODELS_DIR` (по умолчанию `/models`, как в
//! `docker-compose.yml`). Имя файла из запроса не может выйти за его пределы:
//! только `*.gguf`, только базовое имя.

use std::path::{Path, PathBuf};

use fulcrum_gguf::GgufFile;
use fulcrum_runtime::plan::{json_escape, KvDtype, ModelFacts, Plan, PlanHeader, PlanOpts};

/// Где искать модели.
pub fn models_dir() -> PathBuf {
    match std::env::var("FULCRUM_MODELS_DIR") {
        Ok(d) if !d.is_empty() => PathBuf::from(d),
        _ => PathBuf::from("/models"),
    }
}

/// Список моделей: `{"dir":"/models","models":[{"name":"a.gguf","bytes":123}]}`.
///
/// Сортируем по размеру — большие (MoE) обычно интереснее первыми.
pub fn models_json(dir: &Path) -> String {
    let mut found: Vec<(String, u64)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("gguf") {
                continue;
            }
            let name = match p.file_name().and_then(|s| s.to_str()) {
                Some(n) => n.to_string(),
                None => continue,
            };
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            found.push((name, size));
        }
    }
    found.sort_by(|a, b| b.1.cmp(&a.1));
    let items: Vec<String> = found
        .iter()
        .map(|(n, s)| format!("{{\"name\":\"{}\",\"bytes\":{s}}}", json_escape(n)))
        .collect();
    let hint = if found.is_empty() {
        format!(",\"hint\":\"{}\"", json_escape(&empty_hint(dir)))
    } else {
        String::new()
    };
    format!(
        "{{\"dir\":\"{}\",\"models\":[{}]{hint}}}",
        json_escape(&dir.display().to_string()),
        items.join(",")
    )
}

/// Подсказка, когда моделей не нашлось: что именно мы смотрим и что с этим делать.
///
/// Три частые причины, и все три надо назвать по отдельности: каталога нет,
/// каталог есть но пуст, каталог есть и в нём файлы — только не `.gguf`
/// (например, смонтировали не тот каталог). И главное: путь `/models` — это
/// путь **внутри контейнера**, слева в `-v` должен стоять хостовый каталог.
/// Куда смонтирован каталог на хосте — по `/proc/self/mountinfo`.
///
/// Зачем: «в /models 2 файл(ов), но ни одного *.gguf» чаще всего значит, что
/// в контейнер уехал не тот каталог (`./models` рядом с compose вместо
/// `/home/admin/models`). Видно это только по источнику монтирования, а он
/// известен лишь изнутри — вот он и печатается.
fn mount_source(mountinfo: &str, dir: &Path) -> Option<String> {
    let want = dir.to_string_lossy();
    let mut best: Option<(usize, String)> = None;
    for line in mountinfo.lines() {
        let (left, right) = line.split_once(" - ")?;
        let left: Vec<&str> = left.split_whitespace().collect();
        let right: Vec<&str> = right.split_whitespace().collect();
        if left.len() < 5 || right.len() < 2 {
            continue;
        }
        let point = left[4].replace("\\040", " ");
        // у bind-монтирования (наш случай) хостовый каталог лежит в «корне»
        // монтирования (поле 4), а не в источнике: там имя устройства
        // (`/dev/sda5`) или `tmpfs`. Берём корень, если он не «/».
        let root = left[3].replace("\\040", " ");
        let source = if root != "/" {
            root
        } else {
            right[1].replace("\\040", " ")
        };
        // вложенные монтирования: берём самое длинное совпадение
        let fits = want == point
            || (want.starts_with(&point) && point.len() > 1 && want[point.len()..].starts_with('/'));
        if fits && best.as_ref().map(|(l, _)| point.len() > *l).unwrap_or(true) {
            best = Some((point.len(), source));
        }
    }
    best.map(|(_, s)| s)
}

fn empty_hint(dir: &Path) -> String {
    let entries: Vec<String> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.file_name().to_str().map(|s| s.to_string()))
                .take(40)
                .collect()
        })
        .unwrap_or_default();
    let what = if !dir.exists() {
        format!("каталога {} в контейнере нет", dir.display())
    } else if entries.is_empty() {
        format!("{} пуст", dir.display())
    } else {
        format!(
            "в {} {} файл(ов), но ни одного *.gguf",
            dir.display(),
            entries.len()
        )
    };
    let from = match std::env::var("FULCRUM_MODELS_DIR") {
        Ok(v) if !v.is_empty() => format!("путь задан в FULCRUM_MODELS_DIR={v}"),
        _ => "FULCRUM_MODELS_DIR не задан, поэтому берём /models".to_string(),
    };
    let mounted = std::fs::read_to_string("/proc/self/mountinfo")
        .ok()
        .and_then(|mi| mount_source(&mi, dir))
        .map(|src| {
            format!(
                " Сейчас в {} смонтирован хостовый {src} — если модели лежат в другом каталоге, \
                 пересоздайте контейнер с `MODELS_DIR=<нужный каталог>`.",
                dir.display()
            )
        })
        .unwrap_or_default();
    format!(
        "{what} ({from}).{mounted} {} — это каталог ВНУТРИ контейнера: смонтируйте в него каталог \
         с моделями с хоста, `-v <каталог на хосте>:{}:rw` (слева — хостовый путь, там где \
         лежат .gguf; справа — то, что видит контейнер), и проверьте: `docker exec <имя> \
         ls {}`. Другой каталог внутри контейнера задаётся `-e FULCRUM_MODELS_DIR=...`. \
         Или просто скачайте нужную модель на этой же странице — «Скачать модель».",
        dir.display(),
        dir.display(),
        dir.display()
    )
}

/// Ошибка запроса: код и JSON.
pub struct Failure(pub u16, pub String);

fn fail(code: u16, msg: &str) -> Failure {
    Failure(code, format!("{{\"error\":\"{}\"}}", json_escape(msg)))
}

/// Имя файла из запроса → путь; `None`, если имя пытается выйти из каталога.
pub fn resolve(dir: &Path, file: &str) -> Result<PathBuf, Failure> {
    if file.is_empty() {
        return Err(fail(400, "не указан `file`"));
    }
    if file.contains('/') || file.contains('\\') || file.contains("..") {
        return Err(fail(400, "`file` — только имя файла в каталоге моделей"));
    }
    if !file.ends_with(".gguf") {
        return Err(fail(400, "`file` должен заканчиваться на .gguf"));
    }
    let p = dir.join(file);
    if !p.is_file() {
        return Err(fail(
            404,
            &format!("нет файла {} в {}", file, dir.display()),
        ));
    }
    Ok(p)
}

fn num(q: &[(String, String)], key: &str) -> Option<u64> {
    q.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| v.parse().ok())
}

fn kv(q: &[(String, String)]) -> Result<KvDtype, Failure> {
    match q.iter().find(|(k, _)| k == "kv").map(|(_, v)| v.as_str()) {
        None | Some("") => Ok(KvDtype::F32),
        Some(v) => KvDtype::parse(v).ok_or_else(|| fail(400, "`kv`: ожидалось f32 или q8_0")),
    }
}

/// План для выбранного файла: `(код, JSON)`.
///
/// `vram_mb`/`ram_mb` по умолчанию подставляют вызывающие (сервер знает
/// свободную память); здесь — только разбор запроса и расчёт.
pub fn plan_for(
    dir: &Path,
    q: &[(String, String)],
    defaults: PlanOpts,
    mut hardware: Vec<String>,
) -> (u16, String) {
    let file = q
        .iter()
        .find(|(k, _)| k == "file")
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    let path = match resolve(dir, &file) {
        Ok(p) => p,
        Err(Failure(code, body)) => return (code, body),
    };
    let g = match GgufFile::open(&path) {
        Ok(g) => g,
        Err(e) => return (500, fail(500, &format!("{file}: {e}")).1),
    };
    let facts = match ModelFacts::from_gguf(&g) {
        Ok(f) => f,
        Err(e) => return (500, format!("{{\"error\":\"{}\"}}", json_escape(&e))),
    };

    let mut o = defaults;
    if let Some(v) = num(q, "vram_mb") {
        o.vram_mb = v;
    }
    if let Some(v) = num(q, "ram_mb") {
        o.ram_mb = v;
    }
    if let Some(v) = num(q, "reserve_mb") {
        o.reserve_mb = v;
    }
    if let Some(v) = num(q, "ctx") {
        o.ctx = v as usize;
    }
    o.kv = match kv(q) {
        Ok(v) => v,
        Err(Failure(code, body)) => return (code, body),
    };
    if let Some(e) = q
        .iter()
        .find(|(k, _)| k == "eff")
        .and_then(|(_, v)| v.parse::<f64>().ok())
    {
        o.eff = e;
    }

    hardware.push(format!(
        "контекст {} · kv {} · допущение эффективности {:.0}%",
        if o.ctx > 0 { o.ctx as u64 } else { facts.ctx as u64 },
        o.kv.name(),
        o.eff * 100.0
    ));
    let plan = Plan::compute(facts, o);
    let rep = fulcrum_runtime::llama::check_layout(&g);
    let layout = fulcrum_runtime::plan::LayoutSummary {
        verdict: rep.verdict.name().to_string(),
        reason: rep.verdict.reason().map(|r| r.to_string()),
        missing: rep.missing.clone(),
        bad_quants: rep.bad_quants.len(),
        extra: rep.extra.len(),
    };
    let h = PlanHeader {
        file: file.clone(),
        layout: Some(layout),
        gguf_version: g.version,
        tensors: g.tensors.len(),
        metadata: g.metadata.len(),
        hardware,
    };
    (200, plan.to_json(&h))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fulcrum-analyze-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn empty_dir_says_where_to_look() {
        let d = tmpdir("empty");
        let j = models_json(&d);
        assert!(j.contains("\"models\":[]"), "{j}");
        assert!(j.contains("пуст"), "говорим прямо, что каталог пуст: {j}");
        assert!(
            j.contains("внутри контейнера"),
            "`/models` — путь внутри контейнера, это и надо объяснить: {j}"
        );
        assert!(j.contains("-v "), "подсказываем монтирование: {j}");
        assert!(
            !j.contains("$PWD") && !j.contains("PWD"),
            "в `docker run -v` слева хостовый путь, а `$PWD` — это загадка для читателя: {j}"
        );
        assert!(j.contains("docker exec"), "как проверить, что видит контейнер: {j}");

        // каталога нет вовсе — это другой диагноз, и назван он должен быть иначе
        let gone = d.join("nope");
        let j = models_json(&gone);
        assert!(j.contains("нет") && !j.contains("пуст"), "{j}");

        // смонтировали не тот каталог: файлы есть, но не модели
        std::fs::write(d.join("notes.txt"), b"x").unwrap();
        let j = models_json(&d);
        assert!(j.contains("ни одного *.gguf") && j.contains("1 файл"), "{j}");
    }

    #[test]
    fn lists_only_gguf_sorted_by_size() {
        let d = tmpdir("list");
        std::fs::write(d.join("small.gguf"), vec![0u8; 4]).unwrap();
        std::fs::write(d.join("big.gguf"), vec![0u8; 64]).unwrap();
        std::fs::write(d.join("notes.txt"), b"x").unwrap();
        let j = models_json(&d);
        assert!(j.contains("\"big.gguf\""), "{j}");
        assert!(!j.contains("notes.txt"), "{j}");
        assert!(j.find("big.gguf").unwrap() < j.find("small.gguf").unwrap());
    }

    #[test]
    fn traversal_is_rejected() {
        let d = tmpdir("trav");
        for bad in ["../etc/passwd.gguf", "sub/a.gguf", "a\\b.gguf", "model.bin", ""] {
            let e = resolve(&d, bad).err().expect(bad);
            assert!(e.0 == 400, "{bad}: {}", e.1);
        }
        let e = resolve(&d, "gone.gguf").err().expect("нет файла");
        assert_eq!(e.0, 404);
    }

    #[test]
    fn plan_for_a_real_gguf() {
        let d = tmpdir("plan");
        let path = fulcrum_testkit::SynthMoe::tiny().gguf().write("analyze-model");
        std::fs::copy(&path, d.join("moe.gguf")).unwrap();
        let q = vec![
            ("file".to_string(), "moe.gguf".to_string()),
            ("ctx".to_string(), "512".to_string()),
            ("vram_mb".to_string(), "2048".to_string()),
        ];
        let (code, body) = plan_for(&d, &q, PlanOpts::default(), vec!["тест".into()]);
        assert_eq!(code, 200, "{body}");
        assert!(body.contains("\"experts\":4"), "{body}");
        assert!(body.contains("\"ctx\":512"), "{body}");
        assert!(body.contains("\"vram_mb\":2048"), "{body}");
        assert!(body.contains("\"тест\""), "{body}");
        // вердикт загрузки — тот же, что у `inspect --check`
        assert!(body.contains("\"layout\":{\"verdict\":\"load\""), "{body}");

        let bad = vec![("file".to_string(), "moe.gguf".to_string())];
        let (code, body) = plan_for(&d, &bad, PlanOpts::default(), vec![]);
        assert_eq!(code, 200, "без явного kv — f32 по умолчанию: {body}");
        assert!(body.contains("\"kv\":\"f32\""), "{body}");

        let miss = vec![("file".to_string(), "nope.gguf".to_string())];
        assert_eq!(plan_for(&d, &miss, PlanOpts::default(), vec![]).0, 404);
    }

    #[test]
    fn runner_reports_foreign_and_unknown_archs() {
        let d = tmpdir("arch");
        for (name, arch) in [("gemma", "gemma"), ("weird", "exaone")] {
            let src = fulcrum_testkit::Synth::tiny().gguf_as(arch).write(name);
            std::fs::copy(&src, d.join(format!("{name}.gguf"))).unwrap();
            let q = vec![("file".to_string(), format!("{name}.gguf"))];
            let (code, body) = plan_for(&d, &q, PlanOpts::default(), vec![]);
            assert_eq!(code, 200, "{body}");
            if arch == "gemma" {
                assert!(body.contains("\"supported_arch\":false"), "{body}");
                assert!(body.contains("\"verdict\":\"reject\""), "{body}");
                assert!(body.contains("\"arch_note\":null"), "{body}");
            } else {
                // раскладка наша, имя незнакомо — грузим, но предупреждаем
                assert!(body.contains("\"supported_arch\":true"), "{body}");
                assert!(body.contains("незнакома"), "{body}");
            }
        }
    }
}

#[cfg(test)]
mod mount_tests {
    use super::mount_source;
    use std::path::Path;

    const INFO: &str = "\
22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw
30 22 8:5 /home/admin/projects/fulcrum/models /models rw,relatime shared:2 - ext4 /dev/sda5 rw
31 22 0:40 / /proc rw - proc proc rw
32 30 8:5 /home/admin/models /models/sub rw - ext4 /dev/sda5 rw
";

    /// Источник монтирования — единственное, чем можно объяснить «в /models не
    /// те файлы»: показываем хостовый путь, а не только путь в контейнере.
    #[test]
    fn mount_source_finds_the_host_directory() {
        assert_eq!(
            mount_source(INFO, Path::new("/models")).as_deref(),
            Some("/home/admin/projects/fulcrum/models")
        );
        // вложенное монтирование перекрывает внешнее
        assert_eq!(
            mount_source(INFO, Path::new("/models/sub")).as_deref(),
            Some("/home/admin/models")
        );
    }

    #[test]
    fn mount_source_is_none_for_unmounted_paths() {
        assert_eq!(mount_source(INFO, Path::new("/other/place")), None);
        assert_eq!(mount_source("", Path::new("/models")), None);
        assert_eq!(mount_source("мусор\nещё мусор", Path::new("/models")), None);
    }

    /// Пробелы в путях docker экранирует как `\040` — иначе путь рвётся.
    #[test]
    fn mount_source_unescapes_spaces() {
        let info = "40 22 8:5 /home/admin/my\\040models /models rw - ext4 /dev/sda5 rw\n";
        assert_eq!(
            mount_source(info, Path::new("/models")).as_deref(),
            Some("/home/admin/my models")
        );
    }
}
