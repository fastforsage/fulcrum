//! Fulcrum E0 — читатель GGUF v3.
//!
//! Формат: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
//! ```text
//! magic "GGUF" | version u32 | n_tensors u64 | n_meta u64
//! metadata: (key, type, value)*
//! tensor info: (name, n_dims, dims*, dtype, offset)*
//! padding → general.alignment (default 1024, от начала файла)
//! data section
//! ```
//! На E0 читаем только шапку/метаданье/таблицу тензоров (килобайты) —
//! тензоры (десятки ГБ) не трогаем: к ним seek по offset (E2).

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE
pub const GGUF_VERSION: u32 = 3;
/// Дефолт из спецификации GGUF (llama.cpp: `GGUF_DEFAULT_ALIGNMENT`).
/// Файл без `general.alignment` — это 32, а не 1024: иначе все тензоры
/// читаются со сдвигом (проверено на реальной TinyLlama).
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Типы данных GGUF (значения — по спецификации).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(non_camel_case_types)] // имена обязаны совпадать с ggml: Q4_K, IQ2_XXS
pub enum DType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
}

impl DType {
    pub fn from_u32(v: u32) -> Option<DType> {
        Some(match v {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::Q4_0,
            3 => DType::Q4_1,
            6 => DType::Q5_0,
            7 => DType::Q5_1,
            8 => DType::Q8_0,
            9 => DType::Q8_1,
            10 => DType::Q2_K,
            11 => DType::Q3_K,
            12 => DType::Q4_K,
            13 => DType::Q5_K,
            14 => DType::Q6_K,
            15 => DType::Q8_K,
            16 => DType::IQ2_XXS,
            17 => DType::IQ2_XS,
            18 => DType::IQ3_XXS,
            19 => DType::IQ1_S,
            20 => DType::IQ4_NL,
            21 => DType::IQ3_S,
            22 => DType::IQ2_S,
            23 => DType::IQ4_XS,
            24 => DType::I8,
            25 => DType::I16,
            26 => DType::I32,
            27 => DType::I64,
            28 => DType::F64,
            29 => DType::IQ1_M,
            30 => DType::BF16,
            34 => DType::TQ1_0,
            35 => DType::TQ2_0,
            39 => DType::MXFP4,
            _ => return None,
        })
    }

    /// Байт на блок/элемент; None — квантовый тип, размер посчитает E2.
    pub fn bytes(self) -> Option<u64> {
        Some(match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::F64 => 8,
            DType::I8 => 1,
            DType::I16 => 2,
            DType::I32 => 4,
            DType::I64 => 8,
            _ => return None,
        })
    }

    /// Блочная раскладка: (элементов в блоке, байт в блоке).
    /// Деквант k-квантов и IQ — `fulcrum_kernels::quant`.
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            DType::F32 => (1, 4),
            DType::F16 | DType::BF16 => (1, 2),
            DType::F64 | DType::I64 => (1, 8),
            DType::I8 => (1, 1),
            DType::I16 => (1, 2),
            DType::I32 => (1, 4),
            DType::Q4_0 => (32, 18),
            DType::Q4_1 => (32, 20),
            DType::Q5_0 => (32, 22),
            DType::Q5_1 => (32, 24),
            DType::Q8_0 => (32, 34),
            DType::Q8_1 => (32, 36),
            DType::Q2_K => (256, 84),
            DType::Q3_K => (256, 110),
            DType::Q4_K => (256, 144),
            DType::Q5_K => (256, 176),
            DType::Q6_K => (256, 210),
            DType::Q8_K => (256, 292),
            DType::IQ2_XXS => (256, 66),
            DType::IQ2_XS => (256, 74),
            DType::IQ3_XXS => (256, 98),
            DType::IQ1_S => (256, 50),
            DType::IQ4_NL => (32, 18),
            DType::IQ3_S => (256, 110),
            DType::IQ2_S => (256, 82),
            DType::IQ4_XS => (256, 136),
            DType::IQ1_M => (256, 56),
            DType::TQ1_0 => (256, 54),
            DType::TQ2_0 => (256, 66),
            DType::MXFP4 => (32, 17),
        })
    }

    /// Байт на одну строку из `n` элементов (n кратно блоку).
    pub fn row_bytes(self, n: u64) -> Option<u64> {
        let (be, bb) = self.block()?;
        (n % be == 0).then(|| n / be * bb)
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Q4_0 => "q4_0",
            DType::Q4_1 => "q4_1",
            DType::Q5_0 => "q5_0",
            DType::Q5_1 => "q5_1",
            DType::Q8_0 => "q8_0",
            DType::Q8_1 => "q8_1",
            DType::Q2_K => "q2_k",
            DType::Q3_K => "q3_k",
            DType::Q4_K => "q4_k",
            DType::Q5_K => "q5_k",
            DType::Q6_K => "q6_k",
            DType::Q8_K => "q8_k",
            DType::IQ2_XXS => "iq2_xxs",
            DType::IQ2_XS => "iq2_xs",
            DType::IQ3_XXS => "iq3_xxs",
            DType::IQ4_NL => "iq4_nl",
            DType::IQ4_XS => "iq4_xs",
            DType::I8 => "i8",
            DType::I16 => "i16",
            DType::I32 => "i32",
            DType::F64 => "f64",
            DType::I64 => "i64",
            DType::BF16 => "bf16",
            DType::IQ1_S => "iq1_s",
            DType::IQ1_M => "iq1_m",
            DType::IQ2_S => "iq2_s",
            DType::IQ3_S => "iq3_s",
            DType::TQ1_0 => "tq1_0",
            DType::TQ2_0 => "tq2_0",
            DType::MXFP4 => "mxfp4",
        }
    }
}

/// Значение метаданных GGUF.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Человекочитаемое представление для `inspect`.
    pub fn display(&self) -> String {
        match self {
            Value::U8(v) => v.to_string(),
            Value::I8(v) => v.to_string(),
            Value::U16(v) => v.to_string(),
            Value::I16(v) => v.to_string(),
            Value::U32(v) => v.to_string(),
            Value::I32(v) => v.to_string(),
            Value::F32(v) => v.to_string(),
            Value::Bool(v) => v.to_string(),
            Value::Str(s) => s.clone(),
            Value::U64(v) => v.to_string(),
            Value::I64(v) => v.to_string(),
            Value::F64(v) => v.to_string(),
            Value::Array(items) => {
                let parts: Vec<String> = items.iter().take(8).map(|v| v.display()).collect();
                let suffix = if items.len() > 8 { format!(", …+{}", items.len() - 8) } else { String::new() };
                format!("[{}{}]", parts.join(", "), suffix)
            }
        }
    }
}

/// Описание одного тенсора (без данных).
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub offset: u64, // от начала data-секции
}

impl TensorInfo {
    pub fn dtype_enum(&self) -> Option<DType> {
        DType::from_u32(self.dtype)
    }

    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Размер данных в байтах (с учётом блочных квантов), если тип известен.
    pub fn nbytes(&self) -> Option<u64> {
        self.dtype_enum()?.row_bytes(self.numel())
    }
}

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Открытый GGUF: шапка, метаданье, таблица тензоров + файл для seek к данным.
#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64, // абсолютный сдвиг data-секции
    pub alignment: u64,
    reader: BufReader<File>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> io::Result<GgufFile> {
        let file = File::open(path.as_ref())?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let magic = read_u32(&mut r)?;
        if magic != GGUF_MAGIC {
            return Err(err(format!("не GGUF (magic=0x{magic:08x})")));
        }
        let version = read_u32(&mut r)?;
        if version < 1 || version > 3 {
            return Err(err(format!("неподдерживаемая версия GGUF: {version}")));
        }
        let n_tensors = read_u64(&mut r)?;
        let n_meta = read_u64(&mut r)?;

        let mut metadata = HashMap::new();
        for _ in 0..n_meta {
            let key = read_string(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let value = read_value(&mut r, vtype)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(n_tensors.min(1 << 20) as usize);
        for _ in 0..n_tensors {
            let name = read_string(&mut r)?;
            let n_dims = read_u32(&mut r)?;
            let mut dims = Vec::with_capacity(n_dims.min(64) as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut r)?);
            }
            let dtype = read_u32(&mut r)?;
            let offset = read_u64(&mut r)?;
            tensors.push(TensorInfo { name, dims, dtype, offset });
        }

        let alignment = match metadata.get("general.alignment") {
            Some(Value::U32(v)) if *v > 0 => *v as u64,
            Some(Value::U64(v)) if *v > 0 => *v,
            _ => DEFAULT_ALIGNMENT,
        };

        // data-секция: выравнивание счёта от начала файла
        let pos = r.stream_position()?;
        let data_offset = pos.div_ceil(alignment) * alignment;
        r.seek(SeekFrom::Start(data_offset))?;

        Ok(GgufFile {
            version,
            metadata,
            tensors,
            data_offset,
            alignment,
            reader: r,
        })
    }

    pub fn str_meta(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    /// Прочитать тензор целиком в buf (len == nbytes); seek по offset.
    pub fn read_tensor(&mut self, idx: usize, buf: &mut [u8]) -> io::Result<()> {
        let t = self.tensors.get(idx).ok_or_else(|| err(format!("нет тенсора #{idx}")))?;
        let n = t.nbytes().ok_or_else(|| err(format!("квантовый тип у «{}» — E2", t.name)))?;
        if buf.len() as u64 != n {
            return Err(err(format!("буфер {} ≠ {} байт", buf.len(), n)));
        }
        self.reader.seek(SeekFrom::Start(self.data_offset + t.offset))?;
        self.reader.read_exact(buf)?;
        Ok(())
    }
}

// ---------- чтение примитивов (little-endian) ----------

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > 1 << 30 {
        return Err(err(format!("подозрительная длина строки: {len}")));
    }
    let mut b = vec![0u8; len as usize];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|e| err(format!("строка не UTF-8: {e}")))
}

fn read_value<R: Read>(r: &mut R, vtype: u32) -> io::Result<Value> {
    Ok(match vtype {
        0 => Value::U8(read_u8(r)?),
        1 => Value::I8(read_u8(r)? as i8),
        2 => Value::U16(read_u16(r)?),
        3 => Value::I16(read_u16(r)? as i16),
        4 => Value::U32(read_u32(r)?),
        5 => Value::I32(read_u32(r)? as i32),
        6 => Value::F32(f32::from_le_bytes(read_arr4(r)?)),
        7 => Value::Bool(read_u8(r)? != 0),
        8 => Value::Str(read_string(r)?),
        9 => {
            let etype = read_u32(r)?;
            let n = read_u64(r)?;
            if n > 1 << 24 {
                return Err(err(format!("подозрительный размер массива: {n}")));
            }
            let mut items = Vec::with_capacity(n.min(1 << 16) as usize);
            for _ in 0..n {
                items.push(read_value(r, etype)?);
            }
            Value::Array(items)
        }
        10 => Value::U64(read_u64(r)?),
        11 => Value::I64(read_u64(r)? as i64),
        12 => Value::F64(f64::from_le_bytes(read_arr8(r)?)),
        t => return Err(err(format!("неизвестный тип метаданных: {t}"))),
    })
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_arr4<R: Read>(r: &mut R) -> io::Result<[u8; 4]> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn read_arr8<R: Read>(r: &mut R) -> io::Result<[u8; 8]> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn put_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_str(b: &mut Vec<u8>, s: &str) {
        put_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    /// Синтетический валидный GGUF:2 метаданных + один4×4 f32-тензор.
    fn build_synthetic() -> Vec<u8> {
        let mut b = Vec::new();
        put_u32(&mut b, GGUF_MAGIC);
        put_u32(&mut b, GGUF_VERSION);
        put_u64(&mut b, 1); // n_tensors
        put_u64(&mut b, 3); // n_meta
        // general.architecture = "llama" (str, type8)
        put_str(&mut b, "general.architecture");
        put_u32(&mut b, 8);
        put_str(&mut b, "llama");
        // general.name = "synthetic"
        put_str(&mut b, "general.name");
        put_u32(&mut b, 8);
        put_str(&mut b, "synthetic");
        // test.flag = true (bool, type7)
        put_str(&mut b, "test.flag");
        put_u32(&mut b, 7);
        b.push(1);
        // тензор "weight"2-D [4,4], f32, offset0
        put_str(&mut b, "weight");
        put_u32(&mut b, 2);
        put_u64(&mut b, 4);
        put_u64(&mut b, 4);
        put_u32(&mut b, 0); // F32
        put_u64(&mut b, 0);
        // padding до выравнивания (дефолт 32)
        while b.len() % DEFAULT_ALIGNMENT as usize != 0 {
            b.push(0);
        }
        // data:16 × f32 =64 байта
        for i in 0..16u32 {
            b.extend_from_slice(&(i as f32).to_le_bytes());
        }
        b
    }

    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn write_tmp(bytes: &[u8]) -> std::path::PathBuf {
        // тесты бегут параллельно в одном процессе — имя должно быть уникальным
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "fulcrum-test-{}-{n}.gguf",
            std::process::id()
        ));
        let mut f = File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        path
    }

    #[test]
    fn parse_header_metadata_tensors() {
        let bytes = build_synthetic();
        let path = write_tmp(&bytes);
        let g = GgufFile::open(&path).unwrap();
        assert_eq!(g.version, GGUF_VERSION);
        assert_eq!(g.str_meta("general.architecture"), Some("llama"));
        assert_eq!(g.str_meta("general.name"), Some("synthetic"));
        assert_eq!(g.metadata.get("test.flag"), Some(&Value::Bool(true)));
        assert_eq!(g.tensors.len(), 1);
        let t = &g.tensors[0];
        assert_eq!(t.name, "weight");
        assert_eq!(t.dims, vec![4, 4]);
        assert_eq!(t.dtype_enum(), Some(DType::F32));
        assert_eq!(t.numel(), 16);
        assert_eq!(t.nbytes(), Some(64));
        assert_eq!(g.data_offset % DEFAULT_ALIGNMENT, 0);
        assert_eq!(g.data_offset as usize, bytes.len() - 64);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn read_tensor_roundtrip() {
        let path = write_tmp(&build_synthetic());
        let mut g = GgufFile::open(&path).unwrap();
        let mut buf = vec![0u8; 64];
        g.read_tensor(0, &mut buf).unwrap();
        let v0 = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let v15 = f32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]);
        assert_eq!(v0, 0.0);
        assert_eq!(v15, 15.0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn reject_bad_magic() {
        let mut bad = build_synthetic();
        bad[0] = b'X';
        let path = write_tmp(&bad);
        let e = GgufFile::open(&path).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        assert!(e.to_string().contains("не GGUF"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn dtype_names_and_bytes() {
        assert_eq!(DType::from_u32(12), Some(DType::Q4_K));
        // редкие форматы тоже узнаются — чтобы сказать «не поддержан, возьмите
        // Q4_K_M», а не «неизвестный тип 21»
        assert_eq!(DType::from_u32(21), Some(DType::IQ3_S));
        assert_eq!(DType::from_u32(22), Some(DType::IQ2_S));
        assert_eq!(DType::from_u32(39), Some(DType::MXFP4));
        // номера как в ggml: 27 — I64, 28 — F64 (было перепутано)
        assert_eq!(DType::from_u32(27), Some(DType::I64));
        assert_eq!(DType::from_u32(28), Some(DType::F64));
        assert_eq!(DType::from_u32(999), None);
        assert_eq!(DType::F16.bytes(), Some(2));
        assert_eq!(DType::Q4_K.bytes(), None); // квант — E2
        assert_eq!(DType::Q6_K.name(), "q6_k");
    }
}
