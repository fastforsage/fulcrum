//! Контракт модели: «чего не хватает» одним списком, до чтения весов.
//!
//! Проверяем три вещи, каждая из которых раньше ломалась:
//!
//! 1. отсутствие нескольких ключей сообщается **разом**, а не по одному за
//!    перезапуск (`нет embedding_length` → перезапуск → `нет head_count`…);
//! 2. ключи, для которых есть умолчание, попадают в лог как умолчания, а не
//!    подставляются молча;
//! 3. чужая архитектура — это не «нет ключа», а внятная причина отказа.

use fulcrum_gguf::GgufFile;
use fulcrum_runtime::contract::{self, State};
use fulcrum_runtime::llama::LlamaModel;
use fulcrum_testkit::*;

const D: u64 = 32;
const NH: u64 = 4;
const NKV: u64 = 2;
const FF: u64 = 64;
const VOCAB: u64 = 48;
const LAYERS: u64 = 2;
const CTX: u64 = 16;

fn norm() -> Vec<f32> {
    lcg_f32(D as usize, 7).iter().map(|v| 1.0 + 0.5 * v).collect()
}

/// Полный чекпоинт llama: только он и нужен, чтобы «всё на месте».
fn full() -> GgufBuilder {
    let e = lcg_f32((D * VOCAB) as usize, 11);
    let toks: Vec<String> = (0..VOCAB).map(|i| format!("t{i}")).collect();
    let mut b = GgufBuilder::new()
        .llama_config(D, LAYERS, NH, NKV, FF, VOCAB, CTX)
        .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
        .meta("tokenizer.ggml.tokens", MetaVal::StrArray(toks))
        .tensor_f32("token_embd.weight", &[D, VOCAB], &e)
        .tensor_f32("output_norm.weight", &[D], &norm());
    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}");
        let s = i as u64;
        b = b
            .tensor_f32(&p("attn_norm.weight"), &[D], &norm())
            .tensor_f32(&p("ffn_norm.weight"), &[D], &norm())
            .tensor_f32(&p("attn_q.weight"), &[D, D], &lcg_f32((D * D) as usize, 100 + s))
            .tensor_f32(&p("attn_k.weight"), &[D, NKV * (D / NH)], &lcg_f32((D * NKV * (D / NH)) as usize, 200 + s))
            .tensor_f32(&p("attn_v.weight"), &[D, NKV * (D / NH)], &lcg_f32((D * NKV * (D / NH)) as usize, 300 + s))
            .tensor_f32(&p("attn_output.weight"), &[D, D], &lcg_f32((D * D) as usize, 400 + s))
            .tensor_f32(&p("ffn_gate.weight"), &[D, FF], &lcg_f32((D * FF) as usize, 500 + s))
            .tensor_f32(&p("ffn_up.weight"), &[D, FF], &lcg_f32((D * FF) as usize, 600 + s))
            .tensor_f32(&p("ffn_down.weight"), &[FF, D], &lcg_f32((D * FF) as usize, 700 + s));
    }
    b
}

fn open(b: GgufBuilder, tag: &str) -> GgufFile {
    let p = b.write(tag);
    GgufFile::open(&p).expect("файл должен открываться")
}

#[test]
fn healthy_model_has_no_complaints() {
    let g = open(full(), "contract-ok");
    let c = contract::check(&g);
    assert!(c.ok(), "{:?}", c.error());
    assert_eq!(c.arch.as_deref(), Some("llama"));
    assert!(c.missing().is_empty());
    assert!(c.defaulted().is_empty(), "всё задано явно");
    assert!(c.missing_tensors().is_empty());
    let line = c.log_lines().join(" | ");
    assert!(line.contains("контракт модели: архитектура «llama»"), "{line}");
    assert!(line.contains("10/10"), "{line}");
}

#[test]
fn all_missing_keys_are_reported_at_once() {
    // три обязательных ключа выкинуты: о каждом надо сказать сразу
    let b = full()
        .without_meta("llama.embedding_length")
        .without_meta("llama.attention.head_count")
        .without_meta("llama.feed_forward_length");
    let g = open(b, "contract-missing");
    let c = contract::check(&g);
    assert!(!c.ok());
    let err = c.error().expect("ошибка должна быть");
    for key in [
        "llama.embedding_length",
        "llama.attention.head_count",
        "llama.feed_forward_length",
    ] {
        assert!(err.contains(key), "в ошибке нет {key}:\n{err}");
    }
    assert!(err.contains("параметров нет: 3"), "{err}");
    // и загрузка падает тем же текстом, а не «нет embedding_length» по одной строке
    let p = full()
        .without_meta("llama.embedding_length")
        .without_meta("llama.attention.head_count")
        .write("contract-missing-load");
    let e = match LlamaModel::load(&p) {
        Ok(_) => panic!("не должно загрузиться"),
        Err(e) => e,
    };
    assert!(e.contains("llama.embedding_length") && e.contains("llama.attention.head_count"), "{e}");
}

#[test]
fn defaults_are_named_in_the_log_not_applied_silently() {
    let b = full()
        .without_meta("llama.context_length")
        .without_meta("llama.rope.freq_base")
        .without_meta("llama.attention.head_count_kv");
    let g = open(b, "contract-defaults");
    let c = contract::check(&g);
    assert!(c.ok(), "умолчания не мешают загрузке: {:?}", c.error());
    let def: Vec<&str> = c.defaulted().iter().map(|p| p.key.as_str()).collect();
    assert!(def.contains(&"llama.context_length"), "{def:?}");
    assert!(def.contains(&"llama.rope.freq_base"), "{def:?}");
    assert!(def.contains(&"llama.attention.head_count_kv"), "{def:?}");
    // KV-голов по умолчанию столько же, сколько обычных
    let kv = c
        .defaulted()
        .into_iter()
        .find(|p| p.key.ends_with("head_count_kv"))
        .unwrap();
    assert_eq!(kv.used.as_deref(), Some("4"));
    let line = c.log_lines().join(" | ");
    assert!(line.contains("context_length=2048"), "{line}");
    assert!(line.contains("rope.freq_base=10000"), "{line}");
}

#[test]
fn foreign_architecture_is_a_reason_not_a_missing_key() {
    let b = full().meta("general.architecture", MetaVal::Str("gemma".into()));
    let g = open(b, "contract-gemma");
    let c = contract::check(&g);
    assert!(!c.ok());
    let err = c.error().unwrap();
    assert!(err.contains("не поддерживается"), "{err}");
    assert!(err.contains("gemma"), "{err}");
    assert!(
        !err.contains("нет general.architecture"),
        "ключ-то есть, дело в значении: {err}"
    );
}

#[test]
fn no_architecture_key_at_all_is_named() {
    let b = full().without_meta("general.architecture");
    let g = open(b, "contract-noarch");
    let c = contract::check(&g);
    assert!(!c.ok());
    let err = c.error().unwrap();
    assert!(err.contains("general.architecture"), "{err}");
}

#[test]
fn missing_tensor_is_reported_with_its_name() {
    let b = full().without_tensor("blk.0.ffn_down.weight");
    let g = open(b, "contract-tensor");
    let c = contract::check(&g);
    assert!(!c.ok());
    assert!(c.missing_tensors().contains(&"blk.0.ffn_down.weight"));
    assert!(c.error().unwrap().contains("blk.0.ffn_down.weight"));
}

#[test]
fn moe_requires_expert_keys() {
    let s = SynthMoe::tiny();
    let g = open(s.gguf(), "contract-moe-ok");
    let c = contract::check(&g);
    assert!(c.ok(), "{:?}", c.error());

    let arch = c.arch.clone().unwrap();
    let g = open(
        s.gguf().without_meta(&format!("{arch}.expert_used_count")),
        "contract-moe-missing",
    );
    let c = contract::check(&g);
    let err = c.error().expect("без expert_used_count MoE не грузится");
    assert!(err.contains("expert_used_count"), "{err}");
}

#[test]
fn tokenizer_is_part_of_the_contract() {
    let b = full().without_meta("tokenizer.ggml.model");
    let g = open(b, "contract-notok");
    let c = contract::check(&g);
    assert!(!c.ok());
    let err = c.error().unwrap();
    assert!(err.contains("tokenizer.ggml.model"), "{err}");
}

#[test]
fn missing_vocab_does_not_block_weights() {
    // `logits`/`ppl` на готовых токенах словарь не нужен: граф обязан грузиться,
    // но полный контракт при этом честно говорит, что словаря нет.
    let b = full()
        .without_meta("tokenizer.ggml.model")
        .without_meta("tokenizer.ggml.tokens");
    let p = b.write("contract-novocab");
    let g = GgufFile::open(&p).unwrap();
    let c = contract::check(&g);
    assert!(!c.ok(), "для генерации словарь обязателен");
    assert!(c.model_error().is_none(), "{:?}", c.model_error());
    assert_eq!(c.missing_in(fulcrum_runtime::contract::Stage::Tokenizer).len(), 2);
    LlamaModel::load(&p).expect("веса без словаря грузятся");
}

#[test]
fn states_are_visible_for_inspect() {
    let g = open(
        full()
            .without_meta("llama.context_length")
            .without_meta("llama.block_count"),
        "contract-states",
    );
    let c = contract::check(&g);
    let miss: Vec<&str> = c.params_in(State::Missing).iter().map(|p| p.key.as_str()).collect();
    assert_eq!(miss, vec!["llama.block_count"], "{miss:?}");
    assert_eq!(c.params_in(State::Default).len(), 1);
    assert!(c.params_in(State::Present).len() >= 5);
    // сводка годится для одной строки в `inspect --check`
    assert!(c.summary().contains("не подходит"), "{}", c.summary());
}
