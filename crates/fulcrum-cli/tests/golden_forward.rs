//! Регрессионные тесты «золотых» выводов.
//!
//! Гоняем CLI на синтетической модели (одной и той же на всех машинах) и
//! сравниваем вывод с эталоном из `tests/data/`. Любое изменение численного
//! поведения — декванта, RoPE, attention, порядка операций — немедленно
//! проявится здесь, даже если отдельные юнит-тесты остаются зелёными.
//!
//! Обновить эталон после *согласованного* изменения поведения:
//!
//! ```text
//! FULCRUM_BLESS=1 cargo test -p fulcrum-cli --test golden_forward
//! ```
//!
//! Эталон пересоздаётся только в рабочем дереве, и его диффы обязательно
//! смотрят глазами при ревью.

use std::path::{Path, PathBuf};
use std::process::Command;

use fulcrum_testkit::Synth;

const BIN: &str = env!("CARGO_BIN_EXE_fulcrum");

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn run(args: &[&str]) -> String {
    let out = Command::new(BIN)
        .args(args)
        .output()
        .expect("не удалось запустить бинарник fulcrum");
    assert!(
        out.status.success(),
        "CLI упал на {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n")
}

/// Сравнить с эталоном; при `FULCRUM_BLESS=1` — перезаписать.
fn check_golden(name: &str, actual: &str) {
    let path = data_dir().join(name);
    if std::env::var_os("FULCRUM_BLESS").is_some() {
        std::fs::create_dir_all(data_dir()).unwrap();
        std::fs::write(&path, actual).unwrap();
        eprintln!("эталон перезаписан: {}", path.display());
        return;
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "нет эталона {}: {e}\nсоздать: FULCRUM_BLESS=1 cargo test -p fulcrum-cli --test golden_forward",
            path.display()
        )
    });
    if want == actual {
        return;
    }
    // показываем первую разошедшуюся строку — по ней обычно сразу видно причину
    let (w, a): (Vec<&str>, Vec<&str>) = (want.lines().collect(), actual.lines().collect());
    let mut msg = format!("эталон {name} разошёлся:\n");
    for i in 0..w.len().max(a.len()) {
        let (wl, al) = (w.get(i).copied().unwrap_or("<нет>"), a.get(i).copied().unwrap_or("<нет>"));
        if wl != al {
            msg.push_str(&format!("  строка {}:\n   эталон: {wl}\n   сейчас: {al}\n", i + 1));
        }
    }
    msg.push_str("если изменение поведения ожидаемое — пересоздайте эталон: FULCRUM_BLESS=1 cargo test ...");
    panic!("{msg}");
}

#[test]
fn golden_logits_on_synthetic_model() {
    // один и тот же промпт из трёх токенов: first8 показывает «форму» логитов,
    // top5 — устойчивость ранжирования
    let path = Synth::tiny().gguf().write("golden-logits");
    let out = run(&["logits", path.to_str().unwrap(), "3,17,42"]);
    check_golden("synthetic_logits.txt", &out);
}

#[test]
fn golden_tensor_row_stats() {
    // строка эмбеддинга: покрывает чтение файла, выравнивание и печать чисел
    let path = Synth::tiny().gguf().write("golden-tensor");
    let out = run(&["tensor", path.to_str().unwrap(), "token_embd.weight", "5"]);
    check_golden("synthetic_tensor_row.txt", &out);
}

#[test]
fn golden_tokenize_ids() {
    let path = Synth::tiny().gguf().write("golden-tokenize");
    let out = run(&["tokenize", path.to_str().unwrap(), "t3 t17"]);
    check_golden("synthetic_tokenize.txt", &out);
}

#[test]
fn golden_greedy_generation() {
    // детерминированная жадная генерация: ловит дрейф сэмплера и KV-cache
    let path = Synth::tiny().gguf().write("golden-generate");
    let out = run(&[
        "generate",
        path.to_str().unwrap(),
        "t7",
        "--n",
        "8",
        "--greedy",
        "--show-ids",
    ]);
    check_golden("synthetic_generate.txt", &out);
}
