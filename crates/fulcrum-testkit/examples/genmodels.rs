//! Разложить синтетические GGUF по каталогу — для ручной проверки UI:
//!
//! ```text
//! cargo run -p fulcrum-testkit --example genmodels -- /tmp/models
//! FULCRUM_MODELS_DIR=/tmp/models cargo run -p fulcrum-cli -- serve 0.0.0.0:8181
//! ```
//!
//! Три файла: MoE (4 эксперта), плотная llama и `gemma` (её движок обязан
//! отвергать — во вкладке «Анализ» это видно как «не поддержано»).
fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "/tmp/models".to_string());
    std::fs::create_dir_all(&dir).expect("каталог");
    let put = |name: &str, src: std::path::PathBuf| {
        let dst = std::path::Path::new(&dir).join(name);
        std::fs::copy(&src, &dst).expect("копирование");
        println!("{name}");
    };
    put("moe-tiny.gguf", fulcrum_testkit::SynthMoe::tiny().gguf().write("genmoe"));
    put("llama-tiny.gguf", fulcrum_testkit::Synth::tiny().gguf().write("genllama"));
    put("gemma-tiny.gguf", fulcrum_testkit::Synth::tiny().gguf_as("gemma").write("gengemma"));
}
