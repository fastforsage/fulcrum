//! Собрать синтетическую BPE-модель: `cargo run -p fulcrum-testkit --example mk_bpe -- out.gguf`
fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "bpe-tiny.gguf".into());
    let s = fulcrum_testkit::Synth::bpe();
    std::fs::write(&path, s.gguf_bpe().build()).unwrap();
    eprintln!("{}: словарь {}, {} слоёв", path, s.n_vocab, s.n_layers);
}
