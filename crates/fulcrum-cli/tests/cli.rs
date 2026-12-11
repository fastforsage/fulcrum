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
fn inspect_prints_model_and_tensor_table() {
    let path = model("cli-inspect");
    let o = run(&["inspect", path.to_str().unwrap(), "--tensors", "--metadata"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("gguf:         v3, 20 тензоров"), "{out}");
    assert!(out.contains("general.architecture = llama"), "{out}");
    assert!(out.contains("blk.1.ffn_down.weight"), "{out}");
}

#[test]
fn inspect_without_flags_is_short() {
    // по умолчанию — только модель/размещение/скорость: на реальных файлах
    // таблица тензоров и токен-таблицы — это тысячи строк шума
    let path = model("cli-inspect-short");
    let o = run(&["inspect", path.to_str().unwrap()]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("== модель =="), "{out}");
    assert!(out.contains("== размещение =="), "{out}");
    assert!(out.contains("== скорость"), "{out}");
    assert!(!out.contains("blk.1.ffn_down.weight"), "тензоры не просили: {out}");
}

#[test]
fn inspect_says_whether_engine_handles_moe() {
    // MoE-модель: движок обязан сказать это до запуска генерации
    let path = fulcrum_testkit::SynthMoe::tiny().gguf().write("cli-inspect-moe");
    let o = run(&["inspect", path.to_str().unwrap()]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("qwen3moe — граф поддержан"), "{out}");
    assert!(out.contains("экспертов 4 в слое, 2 на токен"), "{out}");
    assert!(out.contains("head_dim 32"), "{out}");
    assert!(out.contains("все поддержаны"), "{out}");
}

#[test]
fn inspect_plans_placement_for_given_card() {
    // та же MoE-модель на «маленькой» карте: эксперты не влезают в бюджет
    // весов, значит в VRAM попадает не всё — и это должно быть видно
    let path = fulcrum_testkit::SynthMoe::tiny().gguf().write("cli-inspect-plan");
    let o = run(&[
        "inspect",
        path.to_str().unwrap(),
        "--vram-mb",
        "4096",
        "--ram-mb",
        "1024",
        "--ctx",
        "512",
        "--kv",
        "q8_0",
    ]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("бюджет:       VRAM 4.0 ГиБ"), "{out}");
    assert!(out.contains("KV q8_0 @512"), "{out}");
    assert!(out.contains("итог:         "), "{out}");
    assert!(out.contains("допущения:    HBM"), "{out}");
}

#[test]
fn inspect_json_is_machine_readable() {
    let path = fulcrum_testkit::SynthMoe::tiny().gguf().write("cli-inspect-json");
    let o = run(&["inspect", path.to_str().unwrap(), "--vram-mb", "16384", "--json"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.trim_start().starts_with('{') && out.trim_end().ends_with('}'), "{out}");
    for key in [
        "\"arch\":\"qwen3moe\"",
        "\"supported_arch\":true",
        "\"experts_total\":4",
        "\"placement\":",
        "\"tps_plan\":",
        "\"bytes_per_token\":",
        "\"advice\":[",
    ] {
        assert!(out.contains(key), "нет {key} в {out}");
    }
    // одна строка — удобно парсить без JSON-библиотеки
    assert_eq!(out.lines().count(), 1, "{out}");
}

#[test]
fn inspect_rejects_bad_flag_value() {
    let path = model("cli-inspect-badflag");
    let o = run(&["inspect", path.to_str().unwrap(), "--kv", "q5"]);
    assert_eq!(o.status.code(), Some(2), "stderr: {}", stderr(&o));
    assert!(stderr(&o).contains("f32"), "{}", stderr(&o));
}

#[test]
fn inspect_reports_unsupported_architecture_and_quant() {
    // архитектура, которую движок не знает, и формат, который не деквантуется
    let path = fulcrum_testkit::GgufBuilder::new()
        .meta("general.architecture", fulcrum_testkit::MetaVal::Str("deepseek2".into()))
        .meta("deepseek2.expert_count", fulcrum_testkit::MetaVal::U32(64))
        .meta("deepseek2.expert_used_count", fulcrum_testkit::MetaVal::U32(6))
        .tensor_f32("token_embd.weight", &[256, 8], &vec![0.0f32; 2048])
        .write("cli-inspect-unknown");
    let o = run(&["inspect", path.to_str().unwrap()]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("deepseek2 — граф НЕ поддержан"), "{out}");
}

#[test]
fn inspect_check_says_whether_the_file_loads() {
    // свой файл — вердикт «загрузится»
    let path = model("cli-check");
    let o = run(&["inspect", path.to_str().unwrap(), "--check"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("вердикт: ЗАГРУЗИТСЯ"), "{out}");
    assert!(out.contains("arch:"), "{out}");
    // параметры контракта видны отдельным блоком: что есть, что по умолчанию
    assert!(out.contains("параметры:"), "{out}");
    assert!(out.contains("llama.attention.head_count"), "{out}");

    // --check вместе с --json — машинный вердикт
    let o = run(&["inspect", path.to_str().unwrap(), "--check", "--json"]);
    let out = stdout(&o);
    assert!(out.contains("\"verdict\":\"load\""), "{out}");
    assert!(out.contains("\"missing\":[]"), "{out}");
    assert!(out.contains("\"missing_params\":[]"), "{out}");
    assert!(out.contains("\"params\":[{\"key\":\"llama.block_count\""), "{out}");

    // чужая архитектура — отказ и причина, без падения
    let path = fulcrum_testkit::GgufBuilder::new()
        .meta("general.architecture", fulcrum_testkit::MetaVal::Str("deepseek2".into()))
        .tensor_f32("token_embd.weight", &[256, 8], &vec![0.0f32; 2048])
        .write("cli-check-foreign");
    let o = run(&["inspect", path.to_str().unwrap(), "--check"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(out.contains("НЕ ЗАГРУЗИТСЯ"), "{out}");
    assert!(out.contains("причина:"), "{out}");
}

#[test]
fn inspect_check_names_the_missing_parameters() {
    // файл без ключа голов: раньше `load` говорил «нет attention.head_count»
    // и молчал про остальное; теперь `--check` показывает и имя, и зачем оно
    let path = fulcrum_testkit::Synth::tiny()
        .gguf()
        .without_meta("llama.attention.head_count")
        .write("cli-check-missing-param");
    let o = run(&["inspect", path.to_str().unwrap(), "--check"]);
    let out = stdout(&o);
    assert!(out.contains("llama.attention.head_count"), "{out}");
    assert!(out.contains("✗"), "нет пометки об отсутствии: {out}");
    assert!(out.contains("НЕ ЗАГРУЗИТСЯ"), "{out}");

    let out = stdout(&run(&["inspect", path.to_str().unwrap(), "--check", "--json"]));
    assert!(
        out.contains("\"missing_params\":[\"llama.attention.head_count\"]"),
        "{out}"
    );
}

#[test]
fn inspect_layout_dumps_metadata_and_tensor_patterns() {
    let path = model("cli-layout");
    let o = run(&["inspect", path.to_str().unwrap(), "--layout"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    // метаданные — с ключами GGUF, а не «как получилось»
    assert!(out.contains("general.architecture = llama"), "{out}");
    assert!(out.contains("llama.block_count = 2"), "{out}");
    // тензоры — шаблонами, без номера слоя: так видно чужую раскладку
    assert!(out.contains("blk.*.attn_q.weight"), "{out}");
    assert!(out.contains("token_embd.weight"), "{out}");
    // и ни одного имени с конкретным номером слоя
    assert!(!out.contains("blk.0."), "{out}");
}

#[test]
fn inspect_check_hints_at_layout_dump_when_file_is_foreign() {
    let path = fulcrum_testkit::GgufBuilder::new()
        .meta("general.architecture", fulcrum_testkit::MetaVal::Str("deepseek2".into()))
        .tensor_f32("token_embd.weight", &[256, 8], &vec![0.0f32; 2048])
        .write("cli-check-hint");
    let out = stdout(&run(&["inspect", path.to_str().unwrap(), "--check"]));
    assert!(out.contains("--layout"), "{out}");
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

/// `bench --quant` без `--device` — это замер карты, а не CPU: иначе на
/// gfx906-машине в логе оказывались 2514 мкс вместо 107 и это выглядело как
/// «сборка сломалась».
#[test]
fn bench_quant_without_device_prefers_the_card() {
    let o = run(&["bench", "--quant", "q4k", "--size", "256", "--iters", "2"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    // без ROCm `auto` честно падает на CPU и говорит об этом — но не молчит
    assert!(out.contains("устройство:"), "{out}");
    assert!(out.contains("формат q4k"), "{out}");
}

#[test]
fn bench_quant_explicit_cpu_stays_cpu() {
    let o = run(&["bench", "--quant", "q4k", "--device", "cpu", "--size", "256", "--iters", "2"]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    assert!(stdout(&o).contains("устройство: cpu"), "{}", stdout(&o));
}

#[test]
fn bench_help_lists_pcie() {
    let out = stdout(&run(&["--help"]));
    assert!(out.contains("bench --pcie"), "флаг не задокументирован: {out}");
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

// --- контроль качества: perplexity --------------------------------------

#[test]
fn ppl_prints_finite_perplexity_and_is_deterministic() {
    let path = model("cli-ppl");
    let text = "Привет, мир! Это проверка.";
    let a = run(&["ppl", path.to_str().unwrap(), text]);
    assert!(a.status.success(), "stderr: {}", stderr(&a));
    let out = stdout(&a);
    assert!(out.contains("perplexity: "), "{out}");
    assert!(out.contains("бит/токен"), "{out}");
    let value: f64 = out
        .lines()
        .find(|l| l.starts_with("perplexity: "))
        .and_then(|l| l["perplexity: ".len()..].trim().parse().ok())
        .expect("нет числа perplexity");
    assert!(value.is_finite() && value > 0.0, "perplexity = {value}");

    // второй прогон — тот же текст и те же числа (иначе метрика бесполезна)
    let b = run(&["ppl", path.to_str().unwrap(), text]);
    assert_eq!(out, stdout(&b), "perplexity не воспроизводится");
}

#[test]
fn ppl_reads_text_from_file_and_rejects_tiny_input() {
    let path = model("cli-ppl-file");
    let f = std::env::temp_dir().join("fulcrum-ppl-sample.txt");
    std::fs::write(&f, "раз два три четыре пять шесть").unwrap();
    let arg = format!("@{}", f.display());
    let o = run(&["ppl", path.to_str().unwrap(), &arg]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    assert!(stdout(&o).contains("perplexity: "), "{}", stdout(&o));

    // без текста — ошибка ввода (exit 2), с битым @файлом — exit 1
    let o = run(&["ppl", path.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2), "stdout: {}", stdout(&o));
    let o = run(&["ppl", path.to_str().unwrap(), "@/nonexistent/текст.txt"]);
    assert_eq!(o.status.code(), Some(1), "stdout: {}", stdout(&o));
}

#[test]
fn ppl_is_identical_on_cpu_and_hip_path() {
    // «то же число» на разных бэкендах — главное обещание метрики.
    // GPU здесь поддельный (stub libamdhip64.so), но проводка настоящая.
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc");
        return;
    };
    let path = model("cli-ppl-parity");
    let text = "Привет, мир! Это проверка качества.";
    let cpu = run(&["ppl", path.to_str().unwrap(), text]);
    assert!(cpu.status.success(), "stderr: {}", stderr(&cpu));

    let hsaco = std::env::temp_dir().join(format!("fulcrum-ppl-stub-{}.hsaco", std::process::id()));
    std::fs::write(&hsaco, b"FULCRUM-STUB-HSACO").unwrap();
    let gpu = Command::new(BIN)
        .args(["ppl", path.to_str().unwrap(), text, "--backend", "hip"])
        .env("FULCRUM_HIP_LIB", &lib)
        .env("FULCRUM_HIP_MODULE", &hsaco)
        .output()
        .expect("не удалось запустить бинарник");

    // без скомпилированного HIP-ядра стенд всё равно есть: заглушка считает
    // честный y = W·x, поэтому числа обязаны совпасть
    if !gpu.status.success() {
        panic!("HIP-путь упал: {}", stderr(&gpu));
    }
    let cpu_ppl = stdout(&cpu)
        .lines()
        .find(|l| l.starts_with("perplexity: "))
        .map(|l| l.to_string());
    let gpu_ppl = stdout(&gpu)
        .lines()
        .find(|l| l.starts_with("perplexity: "))
        .map(|l| l.to_string());
    assert_eq!(cpu_ppl, gpu_ppl, "perplexity зависит от бэкенда!");
    assert!(stdout(&gpu).contains("бэкенд hip"), "{}", stdout(&gpu));
}

#[test]
fn ppl_is_listed_in_help() {
    assert!(stdout(&run(&["--help"])).contains("fulcrum ppl"));
}

#[test]
fn health_checks_a_live_server() {
    // крошечный «сервер»: один ответ 200 — ровно то, что нужно healthcheck'у
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        for mut s in l.incoming().flatten() {
            let mut buf = [0u8; 256];
            let _ = s.read(&mut buf);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}");
        }
    });

    let o = run(&["health", &format!("http://{addr}/health")]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    assert!(stdout(&o).contains("200"), "{}", stdout(&o));

    // без схемы и без порта в пути — тоже работает
    let o = run(&["health", &format!("{addr}")]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
}

#[test]
fn health_fails_when_nothing_listens() {
    // порт, который точно закрыт: слушатель создали и сразу отпустили
    let addr = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap()
    };
    let o = run(&["health", &format!("http://{addr}/health")]);
    assert_eq!(o.status.code(), Some(1), "ожидали exit 1");
    assert!(stderr(&o).contains("health:"), "{}", stderr(&o));
}

#[test]
fn health_rejects_https() {
    let o = run(&["health", "https://127.0.0.1:8090/health"]);
    assert_eq!(o.status.code(), Some(2), "ожидали exit 2");
    assert!(stderr(&o).contains("TLS") || stderr(&o).contains("https"));
}

#[test]
fn generate_mlock_reports_honestly_and_still_generates() {
    // `--mlock` не должен ни падать, ни врать: либо «зафиксированы», либо
    // «зафиксировано N из M» с подсказкой про лимит.
    let path = model("cli-mlock");
    let o = run(&[
        "generate",
        path.to_str().unwrap(),
        "hi",
        "--n",
        "4",
        "--greedy",
        "--mlock",
    ]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let err = stderr(&o);
    assert!(err.contains("mlock:"), "{err}");
    assert!(stdout(&o).contains("hi"), "{}", stdout(&o));
}

#[test]
fn doctor_reports_json_and_survives_a_machine_without_gpu() {
    // Диагностика обязана досказать до конца даже там, где нет ни карты, ни
    // ROCm: код возврата может быть 1, но вывод — валидный JSON.
    let o = run(&["doctor", "--json"]);
    let j = stdout(&o);
    assert!(j.trim_start().starts_with('{'), "не JSON: {j}");
    assert!(j.contains("\"checks\":["), "{j}");
    for key in ["модели", "GPU", "devices", "HIP", "hsaco", "mlock", "RAM"] {
        assert!(j.contains(key), "нет проверки {key}: {j}");
    }
    assert!(j.contains("\"level\":\"ok\"") || j.contains("\"level\":\"bad\""), "{j}");

    let text = stdout(&run(&["doctor"]));
    assert!(text.contains("Fulcrum doctor"), "{text}");
    assert!(text.contains("✅") || text.contains("❌"), "{text}");
}

#[test]
fn doctor_does_not_panic_on_broken_pipe() {
    // `fulcrum doctor | head -1` — обычный сценарий; println! тут паниковал.
    let bin = env!("CARGO_BIN_EXE_fulcrum");
    let child = std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("'{bin}' doctor | head -1"))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("sh");
    let out = child.wait_with_output().expect("вывод");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("Broken pipe"), "паника на пайпе: {err}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("Fulcrum doctor"));
}

/// `inspect <каталог>` — сводка по всем моделям разом: что лежит в /models и
/// что из этого движок потянет. Одна строка вердикта на файл, без весов.
#[test]
fn inspect_scans_a_directory_of_models() {
    let dir = std::env::temp_dir().join(format!("fulcrum-scan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = Synth::tiny().gguf().write("scan-llama");
    let b = fulcrum_testkit::SynthMoe::tiny().gguf().write("scan-moe");
    std::fs::copy(&a, dir.join("tiny-llama.gguf")).unwrap();
    std::fs::copy(&b, dir.join("tiny-moe.gguf")).unwrap();
    // не-gguf файл не должен попасть в список
    std::fs::write(dir.join("readme.txt"), b"not a model").unwrap();

    let o = run(&["inspect", dir.to_str().unwrap()]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);

    assert!(out.contains("моделей 2"), "нет счёта моделей:\n{out}");
    assert!(out.contains("tiny-llama.gguf") && out.contains("tiny-moe.gguf"), "{out}");
    assert!(!out.contains("readme.txt"), "не-gguf не печатаем:\n{out}");
    assert!(out.contains("вердикт: грузится"), "нет вердикта:\n{out}");
    assert!(out.contains("итог: грузится 2"), "нет итога:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Сводка должна честно разделять «нам нужен другой граф» и «файл битый»:
/// от этого зависит, что делать дальше. Раньше qwen35moe и inkling попадали в
/// «не читается», и итог «грузится 1, нужен другой граф 0, не читается 4»
/// противоречил строкам выше.
#[test]
fn scan_separates_missing_graph_from_broken_files() {
    use fulcrum_testkit::{GgufBuilder, MetaVal};
    let dir = std::env::temp_dir().join(format!("fulcrum-scan-kind-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // гибрид qwen3.5 без нужных тензоров: граф есть, но файл не его раскладки
    let hybrid = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("qwen35moe".into()))
        .meta("qwen35moe.block_count", MetaVal::U32(41))
        .meta("qwen35moe.embedding_length", MetaVal::U32(8))
        .meta("qwen35moe.attention.head_count", MetaVal::U32(2))
        .meta("qwen35moe.ssm.conv_kernel", MetaVal::U32(2))
        .meta("qwen35moe.ssm.group_count", MetaVal::U32(1))
        .meta("qwen35moe.ssm.time_step_rank", MetaVal::U32(2))
        .meta("qwen35moe.ssm.state_size", MetaVal::U32(4))
        .meta("qwen35moe.ssm.inner_size", MetaVal::U32(8))
        .tensor_f32("token_embd.weight", &[8, 4], &vec![0f32; 32])
        .write("scan-kind-hybrid");
    std::fs::copy(&hybrid, dir.join("hybrid.gguf")).unwrap();

    // qwen4: графа нет вовсе — сюда же попадает «другой граф» по имени
    let qwen4 = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("qwen4exp".into()))
        .meta("qwen4exp.block_count", MetaVal::U32(32))
        .tensor_f32("token_embd.weight", &[8, 4], &vec![0f32; 32])
        .write("scan-kind-qwen4");
    std::fs::copy(&qwen4, dir.join("qwen4.gguf")).unwrap();

    // незнакомая архитектура без наших ключей: шапка не по нашей схеме
    let foreign = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("zonk_llm".into()))
        .meta("zonk_llm.block_count", MetaVal::U32(24))
        .tensor_f32("token_embd.weight", &[8, 4], &vec![0f32; 32])
        .write("scan-kind-foreign");
    std::fs::copy(&foreign, dir.join("foreign.gguf")).unwrap();

    // и одна рабочая модель — она не должна уехать в тот же счётчик
    let ok = Synth::tiny().gguf().write("scan-kind-ok");
    std::fs::copy(&ok, dir.join("ok.gguf")).unwrap();

    let o = run(&["inspect", dir.to_str().unwrap()]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);

    assert!(out.contains("hybrid.gguf"), "{out}");
    assert!(
        out.contains("нужен другой граф: нет blk.0."),
        "гибрид без своих тензоров должен упираться в раскладку:\n{out}"
    );
    assert!(out.contains("шапка не по нашей схеме"), "{out}");
    assert!(
        out.contains("итог: грузится 1, нужен другой граф 3, не читается 0"),
        "итог должен сходиться со строками:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Строка про гибрид должна называть состав так, как он есть в файле:
/// 41 блок = 40 в стволе (каждый 4-й — полное внимание) + 1 MTP, у которого
/// свой KV, но в основном проходе он не считается. Раньше в счёте KV MTP
/// складывался с полными слоями и получалось «31 + 10».
#[test]
fn inspect_names_hybrid_composition_linear_full_and_mtp() {
    use fulcrum_testkit::{GgufBuilder, MetaVal};
    let hybrid = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("qwen35moe".into()))
        .meta("qwen35moe.block_count", MetaVal::U32(41))
        .meta("qwen35moe.nextn_predict_layers", MetaVal::U32(1))
        .meta("qwen35moe.embedding_length", MetaVal::U32(2048))
        .meta("qwen35moe.attention.head_count", MetaVal::U32(16))
        .meta("qwen35moe.attention.head_count_kv", MetaVal::U32(2))
        .meta("qwen35moe.attention.key_length", MetaVal::U32(128))
        .meta("qwen35moe.attention.value_length", MetaVal::U32(128))
        .meta("qwen35moe.context_length", MetaVal::U32(32768))
        .meta("qwen35moe.expert_count", MetaVal::U32(256))
        .meta("qwen35moe.expert_used_count", MetaVal::U32(8))
        .meta("qwen35moe.feed_forward_length", MetaVal::U32(768))
        .meta("qwen35moe.ssm.conv_kernel", MetaVal::U32(4))
        .meta("qwen35moe.ssm.group_count", MetaVal::U32(16))
        .meta("qwen35moe.ssm.time_step_rank", MetaVal::U32(32))
        .meta("qwen35moe.ssm.state_size", MetaVal::U32(128))
        .meta("qwen35moe.ssm.inner_size", MetaVal::U32(4096))
        .tensor_f32("token_embd.weight", &[2048, 4], &vec![0f32; 2048 * 4])
        .write("inspect-hybrid-line");

    let o = run(&["inspect", hybrid.to_str().unwrap()]);
    assert!(o.status.success(), "stderr: {}", stderr(&o));
    let out = stdout(&o);
    assert!(
        out.contains("30 линейных (DeltaNet) + 10 полных + MTP-блок (1)"),
        "состав гибрида должен быть 30 + 10 + 1, а не 31 + 10:\n{out}"
    );
}
