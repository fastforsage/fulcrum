//! Демо-модель: крошечный валидный GGUF без скачивания весов.
//!
//! Зачем: показать весь конвейер (`inspect → tokenize → generate → logits`)
//! за пару секунд и без интернета. Веса **синтетические** (детерминированный
//! LCG), поэтому текст бессмысленный — проверяется механика, а не качество.
//!
//! ```bash
//! cargo run --release --example demo_model -- models/demo-tiny.gguf
//! ./target/release/fulcrum generate models/demo-tiny.gguf "Привет, мир" --n 16 --greedy
//! ```

use std::path::PathBuf;

use fulcrum_testkit::Synth;

/// Словарь из настоящих слов: вывод `generate` выглядит как текст.
const TOKENS: &[&str] = &[
    "<unk>", "<s>", "</s>", "▁Привет", "▁мир", "▁это", "▁демо", "▁движка", "▁Fulcrum",
    "▁работает", "▁на", "▁CPU", "▁без", "▁GPU", "▁и", "▁в", "▁докере", "▁.", "▁,",
    "▁токен", "▁модель", "▁синтетическая", "▁KV", "▁cache", "▁внутри", "▁памяти", "▁за",
    "▁секунду", "▁быстро", "▁медленно", "▁эталон", "▁тест", "▁GGUF", "▁квант", "▁Q4_K",
    "▁IQ2_XXS", "▁слой", "▁внимание", "▁словарь", "▁промпт", "▁ответ", "▁да", "▁нет",
    "▁здесь", "▁будет", "▁текст", "▁про", "▁но", "▁что", "▁как", "▁этот", "▁монитор",
    "▁порт", "▁8090", "▁Docker", "▁образ", "▁alpine", "▁статический", "▁бинарь", "▁Rust",
    "▁std", "▁зависимостей", "▁ноль", "▁!", "▁?",
    // те же слова без «▁»: нужны, чтобы `tokenize` (без dummy-префикса)
    // находил первое слово, а не рассыпал его в <unk>
    "Привет", "мир", "это", "Fulcrum", "Docker", "Rust", "монитор", "модель", ",", ".",
];

fn main() {
    let out = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/demo-tiny.gguf"));
    if let Some(dir) = out.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).expect("не удалось создать каталог");
        }
    }

    let tokens: Vec<String> = TOKENS.iter().map(|s| s.to_string()).collect();
    let spec = Synth {
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv: 2,
        d_ff: 128,
        n_vocab: tokens.len() as u64,
        ctx: 64,
    };
    let bytes = spec.gguf_with_tokens(tokens).build();
    std::fs::write(&out, &bytes).expect("не удалось записать модель");

    println!("демо-модель: {}", out.display());
    println!(
        "  {} КБ, {} слоёв, d={}, головы {}/{} kv, словарь {}, ctx {}",
        bytes.len() / 1024,
        spec.n_layers,
        spec.d_model,
        spec.n_heads,
        spec.n_kv,
        spec.n_vocab,
        spec.ctx
    );
    println!("  веса синтетические: текст бессмысленный, конвейер — настоящий");
    println!("\nдальше:");
    println!("  ./target/release/fulcrum inspect {}", out.display());
    println!("  ./target/release/fulcrum tokenize {} \"Привет, мир\"", out.display());
    println!(
        "  ./target/release/fulcrum generate {} \"Привет, мир\" --n 16 --greedy",
        out.display()
    );
}
