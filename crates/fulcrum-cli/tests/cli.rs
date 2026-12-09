//! Сквозные тесты CLI: запускаем собранный бинарник на синтетической модели.
//!
//! Проверяются код возврата, текстовые форматы вывода и отказы — то, чем
//! пользуются скрипты и CI, и что нельзя проверить юнит-тестами функций.

use std::path::PathBuf;
use std::process::{Command, Output};

use fulcrum_testkit::Synth;

const BIN: &str = env!("CARGO_BIN_EXE_fulcrum");

/// Синтетическая модель, один раз собираемая на тест.
fn model(tag: &str) -> PathBuf {
    Synth::tiny().gguf().write(tag)
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .output()
        .expect("не удалось запустить бинарник fulcrum")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn help_exits_zero_and_lists_commands() {
    let o = run(&["--help"]);
    assert!(o.status.success(), "код возврата: {:?}", o.status.code());
    let out = stdout(&o);
    for cmd in ["inspect", "tokenize", "generate", "logits", "tensor", "serve"] {
        assert!(out.contains(cmd), "в подсказке нет команды {cmd}:\n{out}");
    }
}

#[test]
fn unknown_command_exits_with_usage_error() {
    let o = run(&["frobnicate", "x"]);
    assert_eq!(o.status.code(), Some(2), "ожидали exit 2");
    assert!(stderr(&o).contains("usage:"));
}

#[test]
fn inspect_prints_header_and_tensor_table() {
    let path = model("cli-inspect");
    let o = run(&["inspect", path.to_str().unwrap()]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("gguf version: 3"), "{out}");
    assert!(out.contains("tensors:      20"), "{out}");
    assert!(out.contains("token_embd.weight"), "{out}");
    assert!(out.contains("blk.1.ffn_down.weight"), "{out}");
    assert!(out.contains("general.architecture = llama"), "{out}");
}

#[test]
fn inspect_missing_file_exits_one() {
    let o = run(&["inspect", "/nonexistent/model.gguf"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains("ошибка"));
}

#[test]
fn tokenize_prints_ids_and_tokens() {
    let path = model("cli-tokenize");
    let o = run(&["tokenize", path.to_str().unwrap(), "t3 t17"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("vocab:    64"), "{out}");
    assert!(out.contains("bos/eos:  Some(1) / Some(2)"), "{out}");
    assert!(out.contains("ids:"), "{out}");
    assert!(out.contains("decode:"), "{out}");
}

#[test]
fn logits_prints_first8_and_top5() {
    let path = model("cli-logits");
    let o = run(&["logits", path.to_str().unwrap(), "3,17,42"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("ids: 3,17,42"), "{out}");
    assert!(out.contains("first8:"), "{out}");
    assert!(out.contains("top5:"), "{out}");
    // ровно 5 элементов в top5
    let top = out.lines().find(|l| l.starts_with("top5:")).unwrap();
    assert_eq!(top.matches('[').count(), 5, "в top5 не 5 записей: {top}");
}

#[test]
fn logits_without_ids_exits_two() {
    let path = model("cli-logits-bad");
    // запятые без чисел → пустой список id
    let o = run(&["logits", path.to_str().unwrap(), ",,,"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(stderr(&o).contains("нужен список id"));
}

#[test]
fn tensor_prints_row_stats() {
    let path = model("cli-tensor");
    let o = run(&["tensor", path.to_str().unwrap(), "token_embd.weight", "5"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("dtype f32"), "имя dtype печатается строчными: {out}");
    assert!(out.contains("rows 64"), "{out}");
    assert!(out.contains("mean "), "{out}");
}

#[test]
fn tensor_unknown_name_exits_one() {
    let path = model("cli-tensor-missing");
    let o = run(&["tensor", path.to_str().unwrap(), "нет.такого"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains("нет тензора"));
}

#[test]
fn generate_runs_on_synthetic_model() {
    // жадная генерация 4 токенов: главное — не падаем и печатаем промпт
    let path = model("cli-generate");
    let o = run(&[
        "generate",
        path.to_str().unwrap(),
        "t5",
        "--n",
        "4",
        "--greedy",
    ]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("t5"), "в выводе нет промпта: {out:?}");
    assert!(stderr(&o).contains("модель: 2 слоёв"), "{}", stderr(&o));
}

#[test]
fn generate_is_reproducible_with_fixed_seed() {
    let path = model("cli-generate-seed");
    let args = ["generate", path.to_str().unwrap(), "t7", "--n", "6", "--seed", "1234", "--temp", "0.9"];
    let a = run(&args);
    let b = run(&args);
    assert!(a.status.success(), "stderr: {}", stderr(&a));
    assert_eq!(stdout(&a), stdout(&b), "при фиксированном seed вывод обязан совпадать");
}

#[test]
fn broken_pipe_is_not_a_panic() {
    // `fulcrum inspect model.gguf | head` — обычный сценарий; процесс не должен
    // паниковать на EPIPE. Берём модель с тысячами тензоров, чтобы вывод заведомо
    // не влез в буфер пайпа.
    let mut b = fulcrum_testkit::GgufBuilder::new().llama_config(8, 0, 1, 1, 8, 4, 8);
    for i in 0..3000 {
        b = b.tensor_f32(&format!("t.{i}"), &[1], &[i as f32]);
    }
    let path = b.write("cli-broken-pipe");

    let mut child = Command::new(BIN)
        .args(["inspect", path.to_str().unwrap()])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("не удалось запустить бинарник");
    let mut so = child.stdout.take().unwrap();
    let mut buf = [0u8; 64];
    let _ = std::io::Read::read(&mut so, &mut buf).expect("нет вывода");
    drop(so); // закрываем читающий конец → у писателя EPIPE

    let out = child.wait_with_output().expect("нет статуса");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("panicked"), "паника на закрытом пайпе: {err}");
    assert!(out.status.success(), "код возврата {:?}", out.status.code());
}

// --- E4: выбор устройства -------------------------------------------------

#[test]
fn devices_reports_cpu_fallback_or_gpu() {
    let o = run(&["devices"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("== HIP =="), "{out}");
    // либо список устройств, либо честное объяснение, почему GPU нет
    assert!(
        out.contains("устройств") || out.contains("GPU: нет"),
        "непонятный вывод devices:\n{out}"
    );
    if out.contains("GPU: нет") {
        assert!(out.contains("CPU"), "нет упоминания CPU-пути:\n{out}");
        assert!(out.contains("FULCRUM_HIP_LIB"), "{out}");
    }
}

#[test]
fn generate_backend_cpu_is_explicit_and_quiet() {
    let path = model("cli-backend-cpu");
    let o = run(&[
        "generate",
        path.to_str().unwrap(),
        "hi",
        "--n",
        "4",
        "--backend",
        "cpu",
    ]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    assert!(stderr(&o).contains("бэкенд cpu"), "{}", stderr(&o));
    assert!(!stderr(&o).contains("GPU:"), "лишний шум про GPU: {}", stderr(&o));
}

#[test]
fn generate_backend_auto_falls_back_to_cpu_with_explanation() {
    let path = model("cli-backend-auto");
    let o = run(&[
        "generate",
        path.to_str().unwrap(),
        "hi",
        "--n",
        "4",
        "--backend",
        "auto",
    ]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let err = stderr(&o);
    // на машине с GPU будет "GPU: <карта>", без GPU — откат с причиной
    assert!(
        err.contains("бэкенд cpu") || err.contains("бэкенд hip"),
        "{err}"
    );
    if err.contains("бэкенд cpu") {
        assert!(err.contains("GPU недоступен"), "{err}");
    }
}

#[test]
fn generate_backend_hip_without_gpu_fails_loudly() {
    let path = model("cli-backend-hip");
    let o = run(&[
        "generate",
        path.to_str().unwrap(),
        "hi",
        "--n",
        "2",
        "--backend",
        "hip",
    ]);
    // Явный запрос GPU не должен молча превращаться в CPU.
    if o.status.success() {
        assert!(stderr(&o).contains("бэкенд hip"), "{}", stderr(&o));
        return;
    }
    assert_eq!(o.status.code(), Some(1), "stderr: {}", stderr(&o));
    let err = stderr(&o);
    assert!(err.contains("ошибка GPU"), "{err}");
    assert!(
        err.contains("libamdhip64") || err.contains("hsaco") || err.contains("FULCRUM_HIP_MODULE"),
        "{err}"
    );
}

#[test]
fn unknown_backend_flag_value_defaults_to_cpu() {
    let path = model("cli-backend-typo");
    let o = run(&[
        "generate",
        path.to_str().unwrap(),
        "hi",
        "--n",
        "3",
        "--backend",
        "cuda",
    ]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    assert!(stderr(&o).contains("бэкенд cpu"), "{}", stderr(&o));
}

#[test]
fn help_mentions_devices_and_backend_flag() {
    let out = stdout(&run(&["--help"]));
    assert!(out.contains("devices"), "{out}");
    assert!(out.contains("--backend cpu|hip|auto"), "{out}");
    assert!(out.contains("--hsaco"), "{out}");
}

// --- E4-б/в: бенчмарк и бюджет VRAM -------------------------------------

#[test]
fn bench_cpu_measures_and_checks_result() {
    let o = run(&["bench", "--size", "256", "--iters", "2"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("устройство: cpu"), "{out}");
    assert!(out.contains("Гфлоп/с"), "{out}");
    assert!(out.contains("проверка:   ok"), "результат не сошёлся:\n{out}");
}

#[test]
fn bench_hip_without_gpu_exits_one() {
    let o = run(&["bench", "--device", "hip", "--size", "128"]);
    if o.status.success() {
        // на машине с картой — просто убеждаемся, что замер состоялся
        assert!(stdout(&o).contains("устройство: hip"), "{}", stdout(&o));
        return;
    }
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains("ошибка GPU"), "{}", stderr(&o));
}

#[test]
fn bench_rejects_absurd_size() {
    let o = run(&["bench", "--size", "10"]);
    assert_eq!(o.status.code(), Some(2), "stderr: {}", stderr(&o));
    assert!(stderr(&o).contains("64…16384"), "{}", stderr(&o));
}

#[test]
fn vram_budget_flag_is_accepted() {
    // на CPU флаг безвреден: он про GPU-кэш весов
    let path = model("cli-vram-mb");
    let o = run(&[
        "generate",
        path.to_str().unwrap(),
        "hi",
        "--n",
        "3",
        "--backend",
        "cpu",
        "--vram-mb",
        "64",
    ]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    assert!(!stderr(&o).contains("в VRAM"), "на CPU не должно быть VRAM: {}", stderr(&o));
}

#[test]
fn bench_is_listed_in_help() {
    assert!(stdout(&run(&["--help"])).contains("fulcrum bench"));
}
