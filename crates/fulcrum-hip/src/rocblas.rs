//! rocBLAS через `dlopen` — плотные f32-умножения на карте.
//!
//! Зачем отдельно от [`crate::Hip`]: у rocBLAS своя библиотека, своя версия и
//! своё поведение, когда её нет. Движок обязан работать без неё (как и без
//! ROCm): отсутствие библиотеки — это `Err` с причиной, а не паника.
//!
//! Чего rocBLAS **не** умеет: блочно-квантованных весов. У IQ4_XS/Q4_K/Q6_K
//! своя шкала на каждые 32 значения (`d·sc`), а rocBLAS получает матрицу как
//! есть — применить построчные шкалы ему нечем. Поэтому GEMV по байтам файла
//! остаётся на наших ядрах (`gemv_quant`, `gemv_quant_i8`), а rocBLAS работает
//! там, где веса уже плотные f32: формат F32 из файла и путь «деквант на CPU →
//! VRAM без раздувания» для форматов без ядра.
//!
//! Что здесь есть: `rocblas_create_handle`, `set_stream`, `sgemv`,
//! `get_version_string`, `destroy_handle` — больше горячему пути не нужно.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;

const RTLD_NOW: i32 = 2;
const RTLD_GLOBAL: i32 = 0x100;

#[cfg_attr(target_env = "gnu", link(name = "dl"))]
extern "C" {
    fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

type RocblasStatus = i32;
type RocblasHandle = *mut c_void;
/// `rocblas_operation`: none = 111, transpose = 112, conjugate = 113.
type RocblasOperation = i32;
type RocblasInt = i32;

const OP_NONE: RocblasOperation = 111;
const OP_TRANSPOSE: RocblasOperation = 112;
const STATUS_SUCCESS: RocblasStatus = 0;

type FnCreate = unsafe extern "C" fn(*mut RocblasHandle) -> RocblasStatus;
type FnDestroy = unsafe extern "C" fn(RocblasHandle) -> RocblasStatus;
type FnSetStream = unsafe extern "C" fn(RocblasHandle, *mut c_void) -> RocblasStatus;
type FnVersion = unsafe extern "C" fn(*mut c_char, usize) -> RocblasStatus;
type FnStatusString = unsafe extern "C" fn(RocblasStatus) -> *const c_char;
/// `y = alpha·op(A)·x + beta·y`
type FnSGemv = unsafe extern "C" fn(
    RocblasHandle,
    RocblasOperation,
    RocblasInt,
    RocblasInt,
    *const f32,
    *const f32,
    RocblasInt,
    *const f32,
    RocblasInt,
    *const f32,
    *mut f32,
    RocblasInt,
) -> RocblasStatus;

struct Fns {
    create: FnCreate,
    destroy: FnDestroy,
    set_stream: FnSetStream,
    sgemv: FnSGemv,
    version: Option<FnVersion>,
    status_string: Option<FnStatusString>,
}

/// Открытая rocBLAS. Ошибки — строки по-русски: вызывающий кладёт их в
/// профиль/`doctor`, а не падает.
pub struct Rocblas {
    /// Держим хэндл `dlopen`, чтобы библиотека не выгрузилась (как в `Hip`).
    #[allow(dead_code)]
    lib_handle: *mut c_void,
    lib: String,
    f: Fns,
    handle: RocblasHandle,
}

// SAFETY: хэндл rocBLAS неизменяем после создания, сами вызовы библиотека
// сериализует внутренним мьютексом; наш бэкенд дополнительно держит кэш под
// мьютексом, поэтому одновременно в rocBLAS попадает один вызов.
unsafe impl Send for Rocblas {}
unsafe impl Sync for Rocblas {}

impl fmt::Debug for Rocblas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rocblas").field("lib", &self.lib).finish()
    }
}

impl Rocblas {
    /// Открыть библиотеку (или сказать, почему не вышло).
    ///
    /// Порядок: `FULCRUM_ROCBLAS_LIB` → soname в системе → каталоги ROCm.
    pub fn load() -> Result<Rocblas, String> {
        let mut reasons: Vec<String> = Vec::new();
        for cand in candidates() {
            match Self::load_lib(&cand) {
                Ok(r) => return Ok(r),
                Err(e) => reasons.push(e),
            }
        }
        // Одинаковые причины не повторяем, а длинный список всё равно не
        // прочтут: первые две причины отвечают на вопрос «почему».
        reasons.dedup();
        reasons.truncate(2);
        let why = if reasons.is_empty() {
            "ни одного кандидата не проверили".to_string()
        } else {
            reasons.join("; ")
        };
        Err(format!(
            "rocBLAS не найден: {why}. Он идёт в комплекте ROCm \
             (/opt/rocm/lib/librocblas.so); без него плотные f32-GEMV считает наше ядро"
        ))
    }

    /// Открыть конкретный файл (нужно тестам и `FULCRUM_ROCBLAS_LIB`).
    pub fn load_lib(path: &str) -> Result<Rocblas, String> {
        let cpath = CString::new(path).map_err(|_| format!("{path}: в пути нулевой байт"))?;
        // SAFETY: C-строка живёт до конца вызова; RTLD_NOW|RTLD_GLOBAL —
        // стандартный режим для библиотек, которым нужны символы зависимостей.
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if handle.is_null() {
            // SAFETY: dlerror отдаёт статическую строку или NULL.
            let why = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "dlopen вернул NULL без текста".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            // dlerror обычно сам называет файл — не повторяем его дважды.
            return Err(if why.contains(path) { why } else { format!("{path}: {why}") });
        }
        let sym = |name: &str| -> Result<*mut c_void, String> {
            let cname = CString::new(name).expect("имя символа без нулей");
            // SAFETY: имя — валидная C-строка, хэндл получен из dlopen выше.
            let p = unsafe { dlsym(handle, cname.as_ptr()) };
            if p.is_null() {
                Err(format!("{path}: нет символа {name}"))
            } else {
                Ok(p)
            }
        };
        // SAFETY: символов ниже ждём ровно таких сигнатур — они из rocblas.h.
        let f = unsafe {
            Fns {
                create: std::mem::transmute::<*mut c_void, FnCreate>(sym("rocblas_create_handle")?),
                destroy: std::mem::transmute::<*mut c_void, FnDestroy>(sym(
                    "rocblas_destroy_handle",
                )?),
                set_stream: std::mem::transmute::<*mut c_void, FnSetStream>(sym(
                    "rocblas_set_stream",
                )?),
                sgemv: std::mem::transmute::<*mut c_void, FnSGemv>(sym("rocblas_sgemv")?),
                version: sym("rocblas_get_version_string")
                    .ok()
                    .map(|p| std::mem::transmute::<*mut c_void, FnVersion>(p)),
                status_string: sym("rocblas_status_to_string")
                    .ok()
                    .map(|p| std::mem::transmute::<*mut c_void, FnStatusString>(p)),
            }
        };
        let mut blas: RocblasHandle = std::ptr::null_mut();
        // SAFETY: сигнатура из rocblas.h; указатель на хэндл валиден.
        let rc = unsafe { (f.create)(&mut blas) };
        if rc != STATUS_SUCCESS || blas.is_null() {
            return Err(format!("{path}: rocblas_create_handle вернул {rc}"));
        }
        Ok(Rocblas { lib_handle: handle, lib: path.to_string(), f, handle: blas })
    }

    /// Какой файл открыли (для лога: видно, что это именно rocBLAS, а не что-то
    /// похожее по имени).
    pub fn lib(&self) -> &str {
        &self.lib
    }

    /// Версия из самой библиотеки (`rocblas_get_version_string`). `None` — она
    /// этого символа не отдаёт (старая сборка): не повод не работать.
    pub fn version(&self) -> Option<String> {
        let f = self.f.version?;
        let mut buf = [0 as c_char; 128];
        // SAFETY: буфер и его длина переданы по контракту rocblas.h.
        let rc = unsafe { f(buf.as_mut_ptr(), buf.len()) };
        if rc != STATUS_SUCCESS {
            return None;
        }
        // SAFETY: библиотека обязана закрыть строку нулём; читаем до него.
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        let s = s.trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    /// Привязать rocBLAS к нашему потоку: иначе он считает в потоке по
    /// умолчанию, и порядок «ядро → копия `y`» перестаёт быть тем, что видит
    /// хост. `null` — вернуть поток по умолчанию.
    pub fn set_stream(&self, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: хэндл создан в load_lib и жив до Drop; stream — из HIP.
        let rc = unsafe { (self.f.set_stream)(self.handle, stream) };
        if rc == STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("rocblas_set_stream: {}", self.status_text(rc)))
        }
    }

    /// `y = A·x`, где `A` — **построчно** `n_out × n_in` в памяти карты.
    ///
    /// rocBLAS работает со столбцами, поэтому та же память описывается как
    /// матрица `n_in × n_out` с `lda = n_in`, и берётся `op = transpose`:
    /// `y(n_out) = A(n_in × n_out)ᵀ · x(n_in)`. Ни копий, ни перекладки.
    pub fn sgemv(
        &self,
        n_out: usize,
        n_in: usize,
        a: *const c_void,
        x: *const c_void,
        y: *mut c_void,
    ) -> Result<(), String> {
        if n_out == 0 || n_in == 0 {
            return Err("rocblas_sgemv: пустая матрица".into());
        }
        let (m, n) = (n_in as RocblasInt, n_out as RocblasInt);
        if m <= 0 || n <= 0 || n_in as i64 * n_out as i64 > i32::MAX as i64 {
            return Err(format!("rocblas_sgemv: размер {n_out}×{n_in} не влезает в rocblas_int"));
        }
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // SAFETY: `a` — n_out·n_in f32 (построчно, lda = n_in), `x` — n_in f32,
        // `y` — n_out f32 в памяти карты; всё это гарантирует вызывающий
        // (кэш весов держит буфер нужного размера).
        let rc = unsafe {
            (self.f.sgemv)(
                self.handle,
                OP_TRANSPOSE,
                m,
                n,
                &alpha,
                a as *const f32,
                m,
                x as *const f32,
                1,
                &beta,
                y as *mut f32,
                1,
            )
        };
        if rc == STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("rocblas_sgemv {n_out}×{n_in}: {}", self.status_text(rc)))
        }
    }

    /// То же, но без перестановки: `y = A·x` для A, уже лежащей по столбцам.
    /// Нужно для `bench`: сравнить оба описания одной и той же памяти.
    pub fn sgemv_colmajor(
        &self,
        n_out: usize,
        n_in: usize,
        a: *const c_void,
        x: *const c_void,
        y: *mut c_void,
    ) -> Result<(), String> {
        let (m, n) = (n_out as RocblasInt, n_in as RocblasInt);
        if m <= 0 || n <= 0 {
            return Err("rocblas_sgemv: пустая матрица".into());
        }
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // SAFETY: см. sgemv — раскладка проверена вызывающим.
        let rc = unsafe {
            (self.f.sgemv)(
                self.handle,
                OP_NONE,
                m,
                n,
                &alpha,
                a as *const f32,
                m,
                x as *const f32,
                1,
                &beta,
                y as *mut f32,
                1,
            )
        };
        if rc == STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("rocblas_sgemv(N) {n_out}×{n_in}: {}", self.status_text(rc)))
        }
    }

    fn status_text(&self, rc: RocblasStatus) -> String {
        match self.f.status_string {
            // SAFETY: функция сама отдаёт статическую строку для любого кода.
            Some(f) => unsafe {
                let p = f(rc);
                if p.is_null() {
                    format!("код {rc}")
                } else {
                    format!("код {rc} ({})", CStr::from_ptr(p).to_string_lossy())
                }
            },
            None => format!("код {rc}"),
        }
    }
}

impl Drop for Rocblas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: хэндл создан в load_lib и уничтожается ровно один раз.
            unsafe { (self.f.destroy)(self.handle) };
        }
        // Библиотеку не выгружаем: на неё могут ссылаться другие хэндлы
        // (несколько бэкендов в одном процессе — это тесты).
    }
}

/// Кандидаты на `librocblas.so` в порядке проверки.
fn candidates() -> Vec<String> {
    if let Ok(p) = std::env::var("FULCRUM_ROCBLAS_LIB") {
        if !p.is_empty() {
            return vec![p];
        }
    }
    let mut out: Vec<String> = vec![
        "librocblas.so".to_string(),
        "librocblas.so.4".to_string(),
        "librocblas.so.3".to_string(),
        "librocblas.so.2".to_string(),
        "librocblas.so.1".to_string(),
    ];
    for dir in crate::scan_roots() {
        for cand in scan_dir(&dir) {
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }
    out
}

/// `librocblas.so*` в каталоге: сначала soname, потом версии по убыванию —
/// ровно как для `libamdhip64.so` (симлинка может не быть, а версия есть).
fn scan_dir(dir: &std::path::Path) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut plain: Option<String> = None;
    let mut versioned: Vec<(Vec<u32>, String)> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(suffix) = name.strip_prefix("librocblas.so") else { continue };
        if e.metadata().map(|m| m.is_dir()).unwrap_or(true) {
            continue;
        }
        let full = dir.join(&name).to_string_lossy().to_string();
        if suffix.is_empty() {
            plain = Some(full);
        } else if let Some(rest) = suffix.strip_prefix('.') {
            let ver: Vec<u32> = rest.split('.').filter_map(|n| n.parse().ok()).collect();
            versioned.push((ver, full));
        }
    }
    versioned.sort_by(|a, b| b.0.cmp(&a.0));
    let mut out: Vec<String> = plain.into_iter().collect();
    out.extend(versioned.into_iter().map(|(_, p)| p));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_library_says_what_to_install() {
        let e = Rocblas::load_lib("/nonexistent/librocblas.so").unwrap_err();
        assert!(e.contains("librocblas"), "{e}");
        assert!(e.contains("/nonexistent"), "{e}");
    }

    #[test]
    fn foreign_library_is_an_error_not_a_panic() {
        // libc есть, rocBLAS-символов в ней нет
        let e = Rocblas::load_lib("libc.so.6").unwrap_err();
        assert!(e.contains("нет символа"), "{e}");
    }

    #[test]
    fn candidates_start_with_the_soname_and_honour_the_env() {
        // без переменной окружения первый кандидат — soname, а не путь
        std::env::remove_var("FULCRUM_ROCBLAS_LIB");
        let c = candidates();
        assert_eq!(c.first().map(String::as_str), Some("librocblas.so"), "{c:?}");
        std::env::set_var("FULCRUM_ROCBLAS_LIB", "/tmp/x/librocblas.so");
        let c = candidates();
        assert_eq!(c, vec!["/tmp/x/librocblas.so".to_string()]);
        std::env::remove_var("FULCRUM_ROCBLAS_LIB");
    }
}
