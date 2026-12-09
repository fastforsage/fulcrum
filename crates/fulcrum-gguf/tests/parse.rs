//! Интеграционные тесты читателя GGUF: на файлах, собранных `fulcrum-testkit`.
//!
//! Проверяем то, на чём легко обжечься: выравнивание data-секции, смещения
//! тензоров, типы метаданных, размеры квантованных тензоров и отказы на
//! битых/неподдерживаемых файлах.

use fulcrum_gguf::{GgufFile, Value, DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION};
use fulcrum_testkit::*;

fn open(b: &GgufBuilder, tag: &str) -> GgufFile {
    let path = b.write(tag);
    GgufFile::open(&path).expect("файл должен открыться")
}

#[test]
fn metadata_types_roundtrip() {
    let g = open(
        &GgufBuilder::new()
            .meta("s", MetaVal::Str("привет".into()))
            .meta("u32", MetaVal::U32(7))
            .meta("f32", MetaVal::F32(0.5))
            .meta("b", MetaVal::Bool(true))
            .meta("arr", MetaVal::StrArray(vec!["a".into(), "b".into()]))
            .meta("nums", MetaVal::U32Array(vec![1, 2, 3]))
            .tensor_f32("w", &[2, 2], &[0.0, 1.0, 2.0, 3.0]),
        "meta-types",
    );
    assert_eq!(g.version, GGUF_VERSION);
    assert_eq!(g.str_meta("s"), Some("привет"));
    assert_eq!(g.metadata.get("u32"), Some(&Value::U32(7)));
    assert_eq!(g.metadata.get("f32"), Some(&Value::F32(0.5)));
    assert_eq!(g.metadata.get("b"), Some(&Value::Bool(true)));
    match g.metadata.get("arr") {
        Some(Value::Array(items)) => {
            let strs: Vec<&str> = items.iter().filter_map(|v| v.as_str()).collect();
            assert_eq!(strs, vec!["a", "b"]);
        }
        other => panic!("ожидали массив строк, получили {other:?}"),
    }
    match g.metadata.get("nums") {
        Some(Value::Array(items)) => assert_eq!(items.len(), 3),
        other => panic!("ожидали массив u32, получили {other:?}"),
    }
    // отсутствующий ключ — не паника, а None
    assert_eq!(g.str_meta("нет-такого"), None);
}

#[test]
fn data_offset_follows_alignment_from_metadata() {
    // general.alignment = 1024 — именно на этом мы когда-то ловили NaN
    for align in [32u64, 64, 1024] {
        let g = open(
            &GgufBuilder::new()
                .alignment(align)
                .meta("general.alignment", MetaVal::U32(align as u32))
                .meta("general.architecture", MetaVal::Str("llama".into()))
                .tensor_f32("w", &[4, 1], &[1.0, 2.0, 3.0, 4.0]),
            &format!("align{align}"),
        );
        assert_eq!(g.alignment, align);
        assert_eq!(g.data_offset % align, 0, "data_offset не выровнен");
        assert_eq!(g.tensors[0].offset, 0);
    }
}

#[test]
fn two_tensors_read_back_with_own_offsets() {
    let a: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..16).map(|i| -(i as f32)).collect();
    let path = GgufBuilder::new()
        .tensor_f32("first", &[4, 4], &a)
        .tensor_f32("second", &[4, 4], &b)
        .write("two-tensors");

    let mut g = GgufFile::open(&path).unwrap();
    assert_eq!(g.tensors.len(), 2);
    // у второго тензора смещение не ноль, и оно кратно выравниванию
    assert!(g.tensors[1].offset > 0);
    assert_eq!(g.tensors[1].offset % g.alignment, 0);

    let mut buf = [0u8; 64];
    g.read_tensor(1, &mut buf).unwrap();
    let vals: Vec<f32> = buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals, b, "второй тензор читается не со своего смещения");
}

#[test]
fn quantized_tensor_sizes_match_ggml() {
    // 256 значений на блок: Q2_K 84 Б, Q4_K 144, Q5_K 176, IQ2_XXS 66
    let cases = [
        (DT_Q2_K, 84u64),
        (DT_Q4_K, 144),
        (DT_Q5_K, 176),
        (DT_IQ2_XXS, 66),
    ];
    for (dtype, block_bytes) in cases {
        let dims = [256u64, 2]; // 2 строки по 256
        let data = vec![0u8; (block_bytes * 2) as usize];
        let path = GgufBuilder::new()
            .tensor_raw("q", &dims, dtype, data)
            .write(&format!("quant{dtype}"));
        let g = GgufFile::open(&path).unwrap();
        let t = &g.tensors[0];
        assert_eq!(t.numel(), 512);
        assert_eq!(t.nbytes(), Some(block_bytes * 2), "dtype {dtype}");
        assert_eq!(
            t.dtype_enum().unwrap().row_bytes(256),
            Some(block_bytes),
            "row_bytes(256) для dtype {dtype}"
        );
    }
}

#[test]
fn rejects_unknown_version() {
    let path = GgufBuilder::new()
        .version(99)
        .tensor_f32("w", &[2], &[1.0, 2.0])
        .write("bad-version");
    let err = GgufFile::open(&path).expect_err("версия 99 должна быть отвергнута");
    let msg = err.to_string();
    assert!(msg.contains("версия"), "неожиданная ошибка: {msg}");
}

#[test]
fn rejects_foreign_magic() {
    let mut bytes = GgufBuilder::new().tensor_f32("w", &[2], &[1.0, 2.0]).build();
    bytes[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let path = write_tmp("bad-magic", &bytes);
    let err = GgufFile::open(&path).expect_err("чужой magic должен быть отвергнут");
    assert!(err.to_string().contains("GGUF"));
}

#[test]
fn truncated_file_is_error_not_panic() {
    let bytes = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("llama".into()))
        .tensor_f32("w", &[4, 4], &lcg_f32(16, 7))
        .build();
    // обрезаем в середине таблицы тензоров
    let cut = &bytes[..bytes.len() / 3];
    let path = write_tmp("truncated", cut);
    assert!(GgufFile::open(&path).is_err(), "обрезанный файл должен давать ошибку");
}

#[test]
fn default_alignment_is_32_when_metadata_absent() {
    let g = open(
        &GgufBuilder::new()
            .alignment(32)
            .tensor_f32("w", &[2], &[1.0, 2.0]),
        "no-align-key",
    );
    assert_eq!(g.alignment, DEFAULT_ALIGNMENT);
    assert_eq!(GGUF_MAGIC, 0x4655_4747);
}

#[test]
fn value_display_is_human_readable() {
    assert_eq!(Value::U32(3).display(), "3");
    assert_eq!(Value::Bool(false).display(), "false");
    assert_eq!(Value::Str("x".into()).display(), "x");
}
