//! Крайние случаи SPM-токенизатора: byte-fallback, спец-токены, префикс
//! и отказы на чужих словарях. Собираем GGUF через `fulcrum-testkit`,
//! чтобы не тащить сюда ручную сборку байтов.

use fulcrum_gguf::GgufFile;
use fulcrum_testkit::*;
use fulcrum_tokenizer::{Error, Tokenizer};

const BOS: u32 = 1;
const EOS: u32 = 2;
const UNK: u32 = 0;

/// Словарь: спец-токены, два слова, пробел и байтовые токены для «é».
fn vocab(with_bos: bool) -> Vec<String> {
    let mut v = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        "▁Привет".to_string(),
        "▁мир".to_string(),
        "мир".to_string(),
        "П".to_string(),
        "▁".to_string(),
        "<0xC3>".to_string(),
        "<0xA9>".to_string(),
    ];
    if !with_bos {
        // убираем <s> из словаря: bos_token_id будет указывать в пустоту
        v.remove(1 as usize);
    }
    v
}

fn tokenizer(with_bos: bool) -> Tokenizer {
    let toks = vocab(with_bos);
    let mut b = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("llama".into()))
        .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
        .meta("tokenizer.ggml.tokens", MetaVal::StrArray(toks))
        .meta("tokenizer.ggml.unknown_token_id", MetaVal::U32(UNK))
        .meta("tokenizer.ggml.eos_token_id", MetaVal::U32(EOS))
        .meta("tokenizer.chat_template", MetaVal::Str("{{ messages }}".into()));
    if with_bos {
        b = b.meta("tokenizer.ggml.bos_token_id", MetaVal::U32(BOS));
    }
    let path = b.write(&format!("tok-{with_bos}"));
    let g = GgufFile::open(&path).unwrap();
    Tokenizer::from_gguf(&g).expect("словарь должен читаться")
}

fn ids(t: &Tokenizer, pieces: &[&str]) -> Vec<u32> {
    pieces
        .iter()
        .map(|p| {
            (0..t.vocab_size() as u32)
                .find(|&i| t.token_str(i) == Some(*p))
                .unwrap_or_else(|| panic!("в словаре нет {p:?}"))
        })
        .collect()
}

#[test]
fn encodes_and_decodes_multibyte_text() {
    let t = tokenizer(true);
    assert_eq!(t.vocab_size(), 10);
    // без «dummy prefix» первого «▁» нет — слово целиком не совпадёт
    let enc = t.encode_prefixed("Привет мир", false).unwrap();
    assert_eq!(enc, ids(&t, &["▁Привет", "▁мир"]));
    // dummy-префикс остаётся пробелом при обратном переводе (как в llama.cpp,
    // где его срезают отдельно)
    assert_eq!(t.decode(&enc), " Привет мир");
    assert_eq!(t.decode(&ids(&t, &["▁Привет"])), " Привет");

    // без dummy-префикса первое слово берётся без «▁»
    let plain = t.encode("мир", false).unwrap();
    assert_eq!(plain, ids(&t, &["мир"]));
    let pref = t.encode_prefixed("мир", false).unwrap();
    assert_eq!(pref, ids(&t, &["▁мир"]));
}

#[test]
fn byte_fallback_covers_chars_missing_from_vocab() {
    let t = tokenizer(true);
    // «é» нет в словаре, но есть байтовые токены C3 A9
    let enc = t.encode("Пé", false).unwrap();
    assert_eq!(enc, ids(&t, &["П", "<0xC3>", "<0xA9>"]));
    assert_eq!(t.decode(&enc), "Пé");
}

#[test]
fn unknown_byte_without_token_id_falls_back_to_unk() {
    let t = tokenizer(true);
    // «Ж» (D0 96) в словаре отсутствует вместе с байтовыми токенами
    let enc = t.encode("Ж", false).unwrap();
    assert_eq!(enc, vec![UNK, UNK], "оба байта должны стать <unk>");
    // <unk> — спец-токен, decode его молча пропускает
    assert_eq!(t.decode(&enc), "");
}

#[test]
fn bos_is_added_only_if_id_exists() {
    let with = tokenizer(true);
    assert_eq!(with.encode("мир", true).unwrap()[0], BOS);

    let without = tokenizer(false);
    let enc = without.encode("мир", true).unwrap();
    assert!(
        !enc.contains(&BOS),
        "bos добавлен, хотя bos_token_id не задан: {enc:?}"
    );
    // и yes: без <s> в словаре eos остаётся
    assert_eq!(without.eos_id, Some(EOS));
}

#[test]
fn special_tokens_never_match_as_text() {
    let t = tokenizer(true);
    // текст «<s>» не должен превратиться в спец-токен BOS
    let enc = t.encode("<s>", false).unwrap();
    assert!(!enc.contains(&BOS), "спец-токен подставился из текста: {enc:?}");
    // даже если бы он был в словаре — matching его пропускает
    assert_eq!(ids(&t, &["<s>"]), vec![BOS]);
}

#[test]
fn decode_skips_specials_and_unknown_ids() {
    let t = tokenizer(true);
    let ws = ids(&t, &["▁мир"]);
    let text = t.decode(&[BOS, ws[0], EOS, 999, 12345]);
    assert_eq!(text, " мир");
}

#[test]
fn rejects_broken_vocabularies() {
    // gpt2 без массива токенов — это Missing, а не «тип не поддержан»
    let path = GgufBuilder::new()
        .meta("tokenizer.ggml.model", MetaVal::Str("gpt2".into()))
        .write("tok-bpe");
    let g = GgufFile::open(&path).unwrap();
    assert!(matches!(Tokenizer::from_gguf(&g), Err(Error::Missing(_))));

    // а вот BERT-овский wordpiece мы не умеем — говорим честно
    let path = GgufBuilder::new()
        .meta("tokenizer.ggml.model", MetaVal::Str("bert".into()))
        .meta("tokenizer.ggml.tokens", MetaVal::Str("x".into()))
        .write("tok-bert");
    let g = GgufFile::open(&path).unwrap();
    match Tokenizer::from_gguf(&g) {
        Err(Error::Unsupported(msg)) => assert!(msg.contains("bert"), "{msg}"),
        other => panic!("ожидали Unsupported, получили {other:?}"),
    }

    // нет массива токенов
    let path = GgufBuilder::new()
        .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
        .write("tok-empty");
    let g = GgufFile::open(&path).unwrap();
    assert!(matches!(Tokenizer::from_gguf(&g), Err(Error::Missing(_))));

    // токены не массив строк
    let path = GgufBuilder::new()
        .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
        .meta("tokenizer.ggml.tokens", MetaVal::U32(3))
        .write("tok-bad-type");
    let g = GgufFile::open(&path).unwrap();
    assert!(matches!(Tokenizer::from_gguf(&g), Err(Error::Type(_))));
}

#[test]
fn chat_template_is_preserved() {
    assert_eq!(tokenizer(true).chat_template.as_deref(), Some("{{ messages }}"));
}

#[test]
fn malformed_byte_token_stays_literal_text() {
    // «<0xZZ>» — не байтовый токен: он должен выводиться как обычный текст
    let path = GgufBuilder::new()
        .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
        .meta("tokenizer.ggml.tokens", MetaVal::StrArray(vec!["<0xZZ>".into()]))
        .write("tok-bad-hex");
    let g = GgufFile::open(&path).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(t.decode(&[0]), "<0xZZ>");
    // и «<0x41>» — это байт 'A', а не четыре символа
    let path = GgufBuilder::new()
        .meta("tokenizer.ggml.model", MetaVal::Str("llama".into()))
        .meta("tokenizer.ggml.tokens", MetaVal::StrArray(vec!["<0x41>".into()]))
        .write("tok-hex");
    let g = GgufFile::open(&path).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(t.decode(&[0]), "A");
}
