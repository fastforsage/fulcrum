//! HIP через `dlopen` — без ROCm на этапе сборки.
//!
//! Зачем так: движок должен собираться и работать на машине **без** ROCm
//! (`cargo build --release` на чистом образе, Docker на musl, CI без GPU).
//! Поэтому `libamdhip64.so` не линкуется, а ищется в рантайме: если её нет —
//! возвращаем понятную ошибку, и CPU-путь продолжает работать.
//!
//! Что здесь есть:
//! * `Hip::load` — открыть библиотеку, разрешить символы, позвать `hipInit`;
//! * `Hip::probe` — версия рантайма, список устройств (имя, CU/CU, VRAM);
//! * `Buffer`/`Module`/`Kernel` — память, HSACO-модуль, запуск ядра;
//! * ошибки на русском с именем функции и текстом из `hipGetErrorString`.
//!
//! Чего здесь нет: самих ядер. Код для gfx906 собирается `hipcc --genco`
//! в `.hsaco` и грузится через `Hip::module` (см. docs/HIP.md).

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;

pub mod rocblas;

// ------------------------------------------------------------------ dlopen

const RTLD_NOW: i32 = 2;
const RTLD_GLOBAL: i32 = 0x100;

#[cfg_attr(target_env = "gnu", link(name = "dl"))]
extern "C" {
    fn dlopen(file: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlerror() -> *mut c_char;
}

/// Что не так с HIP. Все варианты — «мягкие»: вызывающий решает, падать или
/// откатываться на CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Библиотека не найдена ни по одному из путей.
    LibNotFound { candidates: Vec<String> },
    /// Библиотека есть, но не открылась (нет зависимостей, битый файл).
    OpenFailed { lib: String, reason: String },
    /// Открылась, но в ней нет нужных символов — это не HIP или версия не та.
    MissingSymbols { lib: String, missing: Vec<&'static str> },
    /// `hipInit`/`hipGetDeviceCount` и т.п. вернули ошибку.
    Call { func: &'static str, code: i32, msg: String },
    /// Устройств нет (например, контейнер без `/dev/kfd`).
    NoDevices,
    /// Модуль/ядро не загрузились.
    Module(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::LibNotFound { candidates } => {
                let hint = if candidates.iter().any(|c| c.starts_with("/opt/rocm")) {
                    " Похоже, /opt/rocm не смонтирован: -v /opt/rocm:/opt/rocm:ro"
                } else {
                    ""
                };
                write!(
                    f,
                    "libamdhip64.so не найдена (искали: {}). ROCm не виден из процесса: \
                     /opt/rocm не смонтирован, или в базе нет ROCm. Для gfx906 есть готовый \
                     образ с ROCm внутри (`docker build -t fulcrum:gfx906 .`), для своего ROCm — \
                     `-v /opt/rocm:/opt/rocm:ro` и LD_LIBRARY_PATH=/opt/rocm/lib, либо путь \
                     напрямую: FULCRUM_HIP_LIB=/opt/rocm/lib/libamdhip64.so.{hint}",
                    candidates.join(", ")
                )
            }
            Error::OpenFailed { lib, reason } => {
                // dlerror говорит правду, но не подсказывает, что делать. Три
                // самых частых случая на железе — с готовым рецептом.
                let hint = if reason.contains("нет зависимости") {
                    " — этой библиотеки нет ни в /opt/rocm, ни в системе образа: она из \
                     хост-дистрибутива. Либо смонтируйте её \
                     (`-v /usr/lib64/libfmt.so.12:/usr/lib64/libfmt.so.12:ro`, путь \
                     подскажет `ldd` на хосте), либо соберите образ с ROCm внутри: \
                     `docker build -t fulcrum:gfx906 .`"
                } else if reason.contains("GLIBC_") || reason.contains("version `") {
                    " — ROCm собран под другую glibc: соберите образ на базе своей ROCm \
                     (`docker build -t fulcrum:gfx906 .`) или поставьте ROCm под вашу систему"
                } else if reason.contains("cannot open shared object file") {
                    if std::env::var("LD_LIBRARY_PATH").map_or(false, |v| v.contains("/opt/rocm")) {
                        " — LD_LIBRARY_PATH уже указывает на /opt/rocm, значит зависимости \
                         там нет: она из системы хоста. Смонтируйте её или соберите образ \
                         с ROCm внутри (`docker build -t fulcrum:gfx906 .`)"
                    } else {
                        " — не хватает зависимостей ROCm: добавьте LD_LIBRARY_PATH=/opt/rocm/lib \
                         и проверьте, что /opt/rocm смонтирован целиком"
                    }
                } else if reason.contains("битый симлинк") {
                    " — проверьте, что внутри смонтированного каталога лежит файл \
                     libamdhip64.so.<версия> (docker cp копирует симлинки как есть)"
                } else if reason.contains("invalid ELF header") || reason.contains("wrong ELF") {
                    " — это не разделяемая библиотека x86_64 (архитектура или битый файл)"
                } else {
                    ""
                };
                write!(f, "не удалось открыть {lib}: {reason}{hint}")
            }
            Error::MissingSymbols { lib, missing } => write!(
                f,
                "в {lib} нет символов HIP: {} — это не libamdhip64 или слишком старая сборка",
                missing.join(", ")
            ),
            Error::Call { func, code, msg } => {
                write!(f, "{func} вернула {code} ({msg})")
            }
            Error::NoDevices => write!(
                f,
                "HIP-устройств нет (нет /dev/kfd или драйвера amdgpu)"
            ),
            Error::Module(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for Error {}

// ------------------------------------------------------------- HIP-функции

type HipError = i32;
type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HipStreamT = *mut c_void;

/// `hipMemcpyKind`: 1 = host→device, 2 = device→host.
const MEMCPY_H2D: i32 = 1;
const MEMCPY_D2H: i32 = 2;

/// `hipHostMallocDefault` (0) — обычная закреплённая память хоста.
const HOST_MALLOC_DEFAULT: u32 = 0;

/// Атрибуты из `hipDeviceAttribute_t` (значения стабильны с HIP 3).
/// Запасные характеристики для карт, где ROCm не отдаёт CU/warp/частоту.
///
/// Значения из паспорта карты (gfx906 и ближайшие), а не «угадайка»: лучше
/// назвать 60 CU для MI50, чем напечатать «0 CU, ~0.0 Тфлоп/с» и заставить
/// человека искать поломку там, где её нет.
fn known_gpu(name: &str) -> Option<(i32, i32, i32)> {
    let n = name.to_ascii_lowercase();
    if n.contains("mi50") || n.contains("radeon pro vii") {
        Some((60, 64, 1_725_000))
    } else if n.contains("mi60") {
        Some((64, 64, 1_800_000))
    } else if n.contains("mi100") {
        Some((120, 64, 1_502_000))
    } else if n.contains("mi210") || n.contains("mi250") {
        Some((104, 64, 1_700_000))
    } else {
        None
    }
}

/// Дополнить нулевые/отрицательные атрибуты значениями из таблицы.
fn fill_known(name: &str, cu: i32, warp: i32, clk_khz: i32) -> (i32, i32, i32) {
    let bad = |v: i32| v <= 0;
    if !(bad(cu) || bad(warp) || bad(clk_khz)) {
        return (cu, warp, clk_khz);
    }
    match known_gpu(name) {
        Some((k_cu, k_warp, k_clk)) => (
            if bad(cu) { k_cu } else { cu },
            if bad(warp) { k_warp } else { warp },
            if bad(clk_khz) { k_clk } else { clk_khz },
        ),
        None => (cu.max(0), warp.max(0), clk_khz.max(0)),
    }
}

const ATTR_MAX_THREADS_PER_BLOCK: i32 = 1;
const ATTR_WARP_SIZE: i32 = 10;
const ATTR_CLOCK_RATE: i32 = 13;
const ATTR_MULTIPROCESSOR_COUNT: i32 = 16;

/// Обязательные символы: без любого из них путь бесполезен.
const REQUIRED: &[&str] = &[
    "hipInit",
    "hipRuntimeGetVersion",
    "hipGetErrorString",
    "hipGetLastError",
    "hipGetDeviceCount",
    "hipDeviceGetName",
    "hipDeviceGetAttribute",
    "hipMemGetInfo",
    "hipMalloc",
    "hipFree",
    "hipMemcpy",
    "hipDeviceSynchronize",
    "hipModuleLoadData",
    "hipModuleUnload",
    "hipModuleGetFunction",
    "hipModuleLaunchKernel",
];

type FnInit = unsafe extern "C" fn(u32) -> HipError;
type FnRuntimeVersion = unsafe extern "C" fn(*mut i32) -> HipError;
type FnErrorString = unsafe extern "C" fn(HipError) -> *const c_char;
type FnLastError = unsafe extern "C" fn() -> HipError;
type FnDeviceCount = unsafe extern "C" fn(*mut i32) -> HipError;
type FnDeviceName = unsafe extern "C" fn(*mut c_char, i32, i32) -> HipError;
type FnDeviceAttr = unsafe extern "C" fn(*mut i32, i32, i32) -> HipError;
type FnMemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> HipError;
type FnMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError;
type FnFree = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> HipError;
type FnSync = unsafe extern "C" fn() -> HipError;
type FnModuleLoad = unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipError;
type FnModuleUnload = unsafe extern "C" fn(HipModule) -> HipError;
type FnGetFunction = unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError;
pub type FnHostMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> HipError;
type FnHostFree = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnMemcpyAsync = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, HipStreamT) -> HipError;
type FnStreamCreate = unsafe extern "C" fn(*mut HipStreamT) -> HipError;
type FnStreamSync = unsafe extern "C" fn(HipStreamT) -> HipError;
type FnStreamDestroy = unsafe extern "C" fn(HipStreamT) -> HipError;

type FnLaunch = unsafe extern "C" fn(
    HipFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    HipStreamT,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipError;

struct Fns {
    error_string: FnErrorString,
    last_error: FnLastError,
    device_count: FnDeviceCount,
    device_name: FnDeviceName,
    device_attr: FnDeviceAttr,
    mem_info: FnMemInfo,
    malloc: FnMalloc,
    free: FnFree,
    memcpy: FnMemcpy,
    sync: FnSync,
    module_load: FnModuleLoad,
    module_unload: FnModuleUnload,
    get_function: FnGetFunction,
    launch: FnLaunch,
    // Необязательные символы: без них работает «медленный, но верный» путь
    // через постраничную память и `hipDeviceSynchronize` (так было до появления
    // быстрого транспорта). Все `None` — обычная ситуация на старых HIP.
    host_malloc: Option<FnHostMalloc>,
    host_free: Option<FnHostFree>,
    memcpy_async: Option<FnMemcpyAsync>,
    stream_create: Option<FnStreamCreate>,
    stream_sync: Option<FnStreamSync>,
    stream_destroy: Option<FnStreamDestroy>,
}

/// Открытая библиотека HIP.
pub struct Hip {
    /// Хэндл dlopen держим, чтобы библиотека не выгрузилась (см. комментарий
    /// про отсутствие `dlclose` ниже).
    #[allow(dead_code)]
    handle: *mut c_void,
    lib: String,
    f: Fns,
    /// Версия рантайма (как `HIP_VERSION`), если её отдаёт библиотека.
    pub runtime_version: Option<i32>,
    device_count: i32,
}

// Библиотека HIP потокобезопасна сама по себе; указатели на функции неизменны.
unsafe impl Send for Hip {}
unsafe impl Sync for Hip {}

impl fmt::Debug for Hip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hip")
            .field("lib", &self.lib)
            .field("runtime_version", &self.runtime_version)
            .field("device_count", &self.device_count)
            .finish()
    }
}

/// Кандидаты на `libamdhip64.so` в порядке проверки.
fn candidates() -> Vec<String> {
    if let Ok(p) = std::env::var("FULCRUM_HIP_LIB") {
        if !p.is_empty() {
            return vec![p];
        }
    }
    // Сначала имя без пути: если библиотека в ldconfig/LD_LIBRARY_PATH, dlopen
    // по soname — самый правильный способ (зависимости подтянутся как обычно).
    let mut out: Vec<String> = vec![
        "libamdhip64.so".to_string(),
        "libamdhip64.so.7".to_string(),
        "libamdhip64.so.6".to_string(),
        "libamdhip64.so.5".to_string(),
    ];
    for path in scan_roots() {
        for cand in scan_dir(&path) {
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }
    out
}

/// Где вообще может лежать ROCm. Порядок — от «там, где обычно» к «на всякий случай».
pub(crate) fn scan_roots() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push = |d: PathBuf| {
        if !dirs.contains(&d) {
            dirs.push(d);
        }
    };
    for var in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"] {
        if let Ok(v) = std::env::var(var) {
            if !v.is_empty() {
                push(PathBuf::from(&v).join("lib"));
                push(PathBuf::from(&v).join("lib64"));
            }
        }
    }
    if let Ok(v) = std::env::var("LD_LIBRARY_PATH") {
        for d in std::env::split_paths(&v) {
            push(d);
        }
    }
    push(PathBuf::from("/opt/rocm/lib"));
    push(PathBuf::from("/opt/rocm/lib64"));
    // рядышком бывают версионные каталоги: /opt/rocm-6.2.4/lib
    if let Ok(rd) = std::fs::read_dir("/opt") {
        let mut versions: Vec<PathBuf> = rd
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("rocm-"))
            .map(|e| e.path())
            .collect();
        versions.sort();
        versions.reverse();
        for v in versions {
            push(v.join("lib"));
            // часть сборок ROCm кладёт библиотеки в lib64
            push(v.join("lib64"));
        }
    }
    push(PathBuf::from("/usr/local/lib"));
    push(PathBuf::from("/usr/lib64"));
    push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
    dirs
}

/// `libamdhip64.so*` в каталоге: сначала неверсионированный (soname), потом
/// версии по убыванию. Бывает и так, что симлинка `libamdhip64.so` нет вовсе —
/// тогда `dlopen("/opt/rocm/lib/libamdhip64.so")` не работает, а версия есть.
fn scan_dir(dir: &std::path::Path) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut plain: Option<String> = None;
    let mut versioned: Vec<(Vec<u32>, String)> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(suffix) = name.strip_prefix("libamdhip64.so") else { continue };
        let Ok(meta) = e.metadata() else { continue };
        if meta.is_dir() {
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

/// `dlerror` про «нет самого файла» (а не про сломанную зависимость).
///
/// `dlopen("libamdhip64.so")` без пути пишет `libamdhip64.so: cannot open shared
/// object file: No such file or directory`. Если же не хватает зависимости,
/// первым в сообщении будет **её** имя: `libhsa-runtime64.so.1: cannot open …`.
/// Несовпадение glibc — `…: version `GLIBC_2.38' not found`, это не «нет файла».
fn is_missing_self(reason: &str, target: &str) -> bool {
    if reason.contains("version `") || reason.contains("invalid ELF") || reason.contains("wrong ELF") {
        return false;
    }
    let named = reason.split(':').next().unwrap_or("").trim();
    (named == target || named.ends_with(target)) && reason.contains("No such file")
}

/// Куда ROCm складывает библиотеки: раскладка менялась от версии к версии,
/// а часть зависимостей (например `libfmt`) в одних сборках лежит в системе.
const ROCM_LIB_DIRS: &[&str] = &[
    "lib",
    "lib64",
    "lib/llvm/lib",
    "lib/rocm_sysdeps/lib",
    "lib/host-math/lib",
    "lib/rocm-libraries",
];

/// Имя отсутствующей **зависимости** из `dlerror`, если сообщение про неё.
///
/// `libfmt.so.12: cannot open shared object file: No such file or directory`
/// → `libfmt.so.12`. Про сам файл (`…/libamdhip64.so: cannot open …`) и про
/// glibc (`version `GLIBC_2.38' not found`) — `None`: это не зависимость.
fn missing_dep(reason: &str) -> Option<String> {
    if reason.contains("version `") || reason.contains("нет зависимости") {
        return None;
    }
    let named = reason.split(':').next()?.trim();
    if named.starts_with("lib") && named.contains(".so") && !named.contains('/') {
        return Some(named.to_string());
    }
    None
}

/// Найти файл зависимости: рядом с библиотекой, в каталогах ROCm и в системе.
/// Найдём — загрузим сами: `dlopen` учитывает уже загруженные библиотеки.
fn find_dep(dep: &str, lib_path: &str) -> Option<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Some(parent) = std::path::Path::new(lib_path).parent() {
        dirs.push(parent.to_path_buf());
    }
    for d in ROCM_LIB_DIRS {
        dirs.push(std::path::Path::new("/opt/rocm").join(d));
    }
    for d in ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/lib64", "/lib"] {
        dirs.push(std::path::PathBuf::from(d));
    }
    dirs.into_iter().map(|d| d.join(dep)).find(|p| p.exists())
}

/// Загрузить зависимость глобально, чтобы следующая попытка открыть
/// `libamdhip64.so` нашла её уже загруженной. Хэндл намеренно не закрываем.
fn open_global(path: &std::path::Path) -> bool {
    let Ok(c) = CString::new(path.to_string_lossy().as_bytes()) else {
        return false;
    };
    !unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL) }.is_null()
}

/// «Ценность» ошибки для выбора лучшего сообщения: чем больше, тем полезнее.
fn e_rank(e: &Error) -> u8 {
    match e {
        Error::MissingSymbols { .. } => 3,
        Error::OpenFailed { .. } => 2,
        _ => 1,
    }
}

/// Стоит ли заменить `prev` на `new` (сообщение информативнее).
fn worth(new_rank: u8, prev: &Error) -> bool {
    new_rank > e_rank(prev)
}

impl Hip {
    /// Загрузить HIP: `FULCRUM_HIP_LIB`, затем стандартные имена и `/opt/rocm`.
    ///
    /// Из всех неудач возвращается **самая осмысленная**: «нет символов» лучше
    /// «не открылась», а «не открылась, потому что нет зависимостей / другая
    /// glibc» лучше «не найдена». Иначе пользователь видит «не найдена» там,
    /// где библиотека лежит, но не грузится, и идёт искать не то.
    pub fn load() -> Result<Hip, Error> {
        let cands = candidates();
        let mut last: Option<Error> = None;
        for lib in &cands {
            match Hip::load_lib(lib) {
                Ok(h) => return Ok(h),
                Err(e) => {
                    if last.as_ref().map_or(true, |prev| worth(e_rank(&e), prev)) {
                        last = Some(e);
                    }
                }
            }
        }
        Err(last.unwrap_or(Error::LibNotFound { candidates: cands }))
    }

    /// Загрузить конкретную библиотеку (для тестов и `FULCRUM_HIP_LIB`).
    pub fn load_lib(path: &str) -> Result<Hip, Error> {
        let cpath = CString::new(path).map_err(|_| Error::OpenFailed {
            lib: path.to_string(),
            reason: "в пути есть нулевой байт".to_string(),
        })?;
        // SAFETY: dlopen ожидает C-строку; RTLD_NOW|RTLD_GLOBAL — стандартный
        // режим для драйверных библиотек (нужны символы из зависимостей).
        // Путь с «/» проверяем по файловой системе: dlopen в случае симлинка,
        // зависимостей и несовпадения glibc говорит одно и то же «No such file
        // or directory» (или «not found»), и раньше **любая** такая ошибка
        // превращалась в «библиотека не найдена» — вместе с настоящей причиной.
        if path.contains('/') {
            if std::fs::symlink_metadata(path).is_err() {
                return Err(Error::LibNotFound { candidates: vec![path.to_string()] });
            }
            if !std::path::Path::new(path).exists() {
                return Err(Error::OpenFailed {
                    lib: path.to_string(),
                    reason: "битый симлинк: цель отсутствует".to_string(),
                });
            }
        }

        let mut handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        let mut reason = String::new();
        // Не хватает зависимости (типичный случай — ROCm с хоста, которой нужен
        // libfmt из хост-дистрибутива, а в образе его нет)? Ищем файл сами и
        // подгружаем глобально; до четырёх шагов — зависимости бывают цепочкой.
        for _ in 0..4 {
            if !handle.is_null() {
                break;
            }
            reason = unsafe { dl_error() }.unwrap_or_else(|| "dlopen вернул NULL".to_string());
            let Some(dep) = missing_dep(&reason) else { break };
            match find_dep(&dep, path) {
                Some(found) => {
                    open_global(&found);
                    handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
                }
                None => {
                    reason = format!(
                        "нет зависимости {dep} — {reason}; искали рядом с библиотекой, \
                         в /opt/rocm/{{lib,lib64,lib/llvm/lib,…}} и в /usr/lib*"
                    );
                    break;
                }
            }
        }
        if handle.is_null() {
            let reason = if reason.is_empty() {
                unsafe { dl_error() }.unwrap_or_else(|| "dlopen вернул NULL".to_string())
            } else {
                reason
            };
            // имя без «/» ищем через загрузчик: «нет файла» — только если
            // dlerror называет именно его, а не отсутствующую зависимость
            let self_missing = !path.contains('/') && is_missing_self(&reason, path);
            return Err(if self_missing {
                Error::LibNotFound { candidates: vec![path.to_string()] }
            } else {
                Error::OpenFailed { lib: path.to_string(), reason }
            });
        }

        // Сначала проверяем наличие всех обязательных символов: так ошибка
        // перечисляет сразу всё, что не так, а не первое попавшееся.
        let mut missing = Vec::new();
        for name in REQUIRED {
            if unsafe { dl_sym(handle, name) }.is_none() {
                missing.push(*name);
            }
        }
        if !missing.is_empty() {
            // SAFETY: handle открыт выше и ещё не закрыт — закрываем, чтобы не течь
            unsafe {
                dlclose(handle);
            }
            return Err(Error::MissingSymbols { lib: path.to_string(), missing });
        }

        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let p = unsafe { dl_sym(handle, $name) }.expect("наличие проверено выше");
                // SAFETY: сигнатуры объявлены в hip_runtime_api.h; проверить тип
                // в рантайме нельзя — это контракт ABI HIP, и его нарушение
                // возможно только на несовместимой библиотеке.
                unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
            }};
        }

        // Необязательный символ: `None`, если библиотека его не отдаёт.
        macro_rules! opt_sym {
            ($name:literal, $ty:ty) => {{
                unsafe { dl_sym(handle, $name) }
                    // SAFETY: то же, что у `sym!`, но символа может не быть.
                    .map(|p| unsafe { std::mem::transmute::<*mut c_void, $ty>(p) })
            }};
        }

        let f = Fns {
            error_string: sym!("hipGetErrorString", FnErrorString),
            last_error: sym!("hipGetLastError", FnLastError),
            device_count: sym!("hipGetDeviceCount", FnDeviceCount),
            device_name: sym!("hipDeviceGetName", FnDeviceName),
            device_attr: sym!("hipDeviceGetAttribute", FnDeviceAttr),
            mem_info: sym!("hipMemGetInfo", FnMemInfo),
            malloc: sym!("hipMalloc", FnMalloc),
            free: sym!("hipFree", FnFree),
            memcpy: sym!("hipMemcpy", FnMemcpy),
            sync: sym!("hipDeviceSynchronize", FnSync),
            module_load: sym!("hipModuleLoadData", FnModuleLoad),
            module_unload: sym!("hipModuleUnload", FnModuleUnload),
            get_function: sym!("hipModuleGetFunction", FnGetFunction),
            launch: sym!("hipModuleLaunchKernel", FnLaunch),
            host_malloc: opt_sym!("hipHostMalloc", FnHostMalloc),
            host_free: opt_sym!("hipHostFree", FnHostFree),
            memcpy_async: opt_sym!("hipMemcpyAsync", FnMemcpyAsync),
            stream_create: opt_sym!("hipStreamCreate", FnStreamCreate),
            stream_sync: opt_sym!("hipStreamSynchronize", FnStreamSync),
            stream_destroy: opt_sym!("hipStreamDestroy", FnStreamDestroy),
        };
        let init: FnInit = sym!("hipInit", FnInit);
        let version_fn: FnRuntimeVersion = sym!("hipRuntimeGetVersion", FnRuntimeVersion);

        let mut hip = Hip { handle, lib: path.to_string(), f, runtime_version: None, device_count: 0 };

        // SAFETY: сигнатуры совпадают с HIP; 0 — флаги «по умолчанию».
        let rc = unsafe { init(0) };
        if rc != 0 {
            return Err(hip.call_error("hipInit", rc));
        }
        let mut version = 0i32;
        // SAFETY: указатель на локальную переменную, HIP пишет туда одно int.
        if unsafe { version_fn(&mut version) } == 0 {
            hip.runtime_version = Some(version);
        }
        let mut count = 0i32;
        // SAFETY: то же — out-параметр.
        let rc = unsafe { (hip.f.device_count)(&mut count) };
        if rc != 0 {
            return Err(hip.call_error("hipGetDeviceCount", rc));
        }
        hip.device_count = count;
        Ok(hip)
    }

    /// Путь, с которого загрузились.
    pub fn lib_path(&self) -> &str {
        &self.lib
    }

    /// Версия в виде «6.1.2», если известна.
    pub fn version_string(&self) -> Option<String> {
        self.runtime_version.map(|v| {
            format!("{}.{}.{}", v / 10000000, (v / 100000) % 100, v % 100000)
        })
    }

    /// Сколько устройств видит рантайм.
    pub fn device_count(&self) -> i32 {
        self.device_count
    }

    fn call_error(&self, func: &'static str, code: i32) -> Error {
        let mut msg = format!("код {code}");
        // SAFETY: hipGetErrorString возвращает статическую C-строку.
        let p = unsafe { (self.f.error_string)(code) };
        if !p.is_null() {
            if let Ok(s) = unsafe { CStr::from_ptr(p) }.to_str() {
                msg = s.to_string();
            }
        }
        let _ = unsafe { (self.f.last_error)() };
        Error::Call { func, code, msg }
    }

    /// Список устройств: имя, CU, warp, частота, VRAM.
    pub fn devices(&self) -> Result<Vec<DeviceInfo>, Error> {
        if self.device_count <= 0 {
            return Err(Error::NoDevices);
        }
        let mut out = Vec::with_capacity(self.device_count as usize);
        for i in 0..self.device_count {
            let mut name = [0 as c_char; 256];
            // SAFETY: буфер принадлежит нам, длина передана честно.
            let rc = unsafe { (self.f.device_name)(name.as_mut_ptr(), 256, i) };
            if rc != 0 {
                return Err(self.call_error("hipDeviceGetName", rc));
            }
            // SAFETY: HIP гарантирует NUL-терминацию в пределах буфера.
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_string();

            let attr = |a: i32| -> i32 {
                let mut v = 0i32;
                // SAFETY: out-параметр типа int.
                if unsafe { (self.f.device_attr)(&mut v, a, i) } == 0 {
                    v
                } else {
                    0
                }
            };
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: два out-параметра size_t, оба локальные.
            let rc = unsafe { (self.f.mem_info)(&mut free, &mut total) };
            if rc != 0 {
                return Err(self.call_error("hipMemGetInfo", rc));
            }
            // Часть ROCm-сборок не отдаёт CUDA-совместимые атрибуты (0 или
            // ошибка) — тогда CU/warp/частота берутся из таблицы по имени карты.
            // Врать нулями хуже: «0 CU, ~0 Тфлоп/с» читается как «карта мертва».
            let (cu, warp, clk) = fill_known(
                &name,
                attr(ATTR_MULTIPROCESSOR_COUNT),
                attr(ATTR_WARP_SIZE),
                attr(ATTR_CLOCK_RATE),
            );
            out.push(DeviceInfo {
                index: i,
                name,
                multiprocessors: cu,
                max_threads_per_block: attr(ATTR_MAX_THREADS_PER_BLOCK),
                warp_size: warp,
                clock_khz: clk,
                vram_total: total,
                vram_free: free,
            });
        }
        Ok(out)
    }

    /// Выделить память на устройстве.
    pub fn alloc(&self, bytes: usize) -> Result<Buffer, Error> {
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: out-параметр; HIP либо вернёт указатель, либо код ошибки.
        let rc = unsafe { (self.f.malloc)(&mut p, bytes.max(1)) };
        if rc != 0 || p.is_null() {
            return Err(self.call_error("hipMalloc", rc));
        }
        Ok(Buffer { ptr: p, size: bytes, free: self.f.free })
    }

    /// host → device.
    pub fn copy_h2d(&self, dst: &Buffer, src: &[u8]) -> Result<(), Error> {
        if src.len() > dst.size {
            return Err(Error::Module(format!(
                "copy_h2d: {} байт не влезает в буфер на {}",
                src.len(),
                dst.size
            )));
        }
        // SAFETY: dst.ptr валиден и >= src.len(), src — живой срез.
        let rc = unsafe {
            (self.f.memcpy)(dst.ptr, src.as_ptr() as *const c_void, src.len(), MEMCPY_H2D)
        };
        if rc != 0 {
            return Err(self.call_error("hipMemcpy(H2D)", rc));
        }
        Ok(())
    }

    /// device → host.
    pub fn copy_d2h(&self, dst: &mut [u8], src: &Buffer) -> Result<(), Error> {
        if dst.len() > src.size {
            return Err(Error::Module(format!(
                "copy_d2h: {} байт больше буфера {}",
                dst.len(),
                src.size
            )));
        }
        // SAFETY: границы проверены выше, оба буфера живые.
        let rc = unsafe {
            (self.f.memcpy)(dst.as_mut_ptr() as *mut c_void, src.ptr, dst.len(), MEMCPY_D2H)
        };
        if rc != 0 {
            return Err(self.call_error("hipMemcpy(D2H)", rc));
        }
        Ok(())
    }

    /// Есть ли быстрый транспорт: закреплённая память + асинхронные копии + поток.
    ///
    /// Зачем: `hipMemcpy` из постраничной памяти на каждый GEMV — это ~1100 мкс
    /// на матрицу в 800 КБ (≈740 МБ/с: драйвер сначала копирует в свой
    /// промежуточный буфер и синхронизируется). С закреплённым буфером и одной
    /// асинхронной копией та же матрица уходит за ~150–200 мкс. На MoE-модели,
    /// где за токен подгружается несколько десятков матриц, это треть времени.
    pub fn fast_transport(&self) -> bool {
        self.f.host_malloc.is_some()
            && self.f.host_free.is_some()
            && self.f.memcpy_async.is_some()
            && self.f.stream_create.is_some()
            && self.f.stream_sync.is_some()
    }

    /// Чего именно не хватает для быстрого транспорта (для лога, не для отказа).
    pub fn fast_transport_missing(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (present, name) in [
            (self.f.host_malloc.is_some(), "hipHostMalloc"),
            (self.f.host_free.is_some(), "hipHostFree"),
            (self.f.memcpy_async.is_some(), "hipMemcpyAsync"),
            (self.f.stream_create.is_some(), "hipStreamCreate"),
            (self.f.stream_sync.is_some(), "hipStreamSynchronize"),
        ] {
            if !present {
                out.push(name);
            }
        }
        out
    }

    /// Закреплённая (page-locked) память хоста: копии из неё идут DMA-ом.
    pub fn pinned(&self, bytes: usize) -> Result<PinnedHost, Error> {
        let malloc = self
            .f
            .host_malloc
            .ok_or_else(|| Error::Module("hipHostMalloc нет в этой HIP".into()))?;
        let free = self
            .f
            .host_free
            .ok_or_else(|| Error::Module("hipHostFree нет в этой HIP".into()))?;
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: out-параметр; HIP либо вернёт указатель, либо код ошибки.
        let rc = unsafe { malloc(&mut p, bytes.max(1), HOST_MALLOC_DEFAULT) };
        if rc != 0 || p.is_null() {
            return Err(self.call_error("hipHostMalloc", rc));
        }
        Ok(PinnedHost { ptr: p, size: bytes, free })
    }

    /// Поток: копии и ядра в нём выполняются по порядку, а синхронизация —
    /// одна на всю цепочку (`hipStreamSynchronize`), а не после каждого шага.
    pub fn stream(&self) -> Result<HipStream, Error> {
        let create = self
            .f
            .stream_create
            .ok_or_else(|| Error::Module("hipStreamCreate нет в этой HIP".into()))?;
        let sync = self
            .f
            .stream_sync
            .ok_or_else(|| Error::Module("hipStreamSynchronize нет в этой HIP".into()))?;
        let destroy = self
            .f
            .stream_destroy
            .ok_or_else(|| Error::Module("hipStreamDestroy нет в этой HIP".into()))?;
        let mut h: HipStreamT = std::ptr::null_mut();
        // SAFETY: out-параметр.
        let rc = unsafe { create(&mut h) };
        if rc != 0 || h.is_null() {
            return Err(self.call_error("hipStreamCreate", rc));
        }
        Ok(HipStream { handle: h, sync, destroy, error_string: self.f.error_string })
    }

    /// host → device асинхронно, в потоке `st`. Байт `offset..offset+src.len()`
    /// буфера `dst` — так матрица уезжает кусками через один закреплённый буфер.
    pub fn copy_h2d_at(
        &self,
        dst: &Buffer,
        offset: usize,
        src: &[u8],
        st: &HipStream,
    ) -> Result<(), Error> {
        let cp = self
            .f
            .memcpy_async
            .ok_or_else(|| Error::Module("hipMemcpyAsync нет в этой HIP".into()))?;
        if offset.saturating_add(src.len()) > dst.size {
            return Err(Error::Module(format!(
                "copy_h2d_at: {} байт по смещению {offset} не влезает в буфер на {}",
                src.len(),
                dst.size
            )));
        }
        let p = unsafe { (dst.ptr as *mut u8).add(offset) as *mut c_void };
        // SAFETY: границы проверены, src живой до вызова (async-копия из
        // закреплённой памяти завершается до конца вызова для pageable-источника
        // и упорядочена потоком для закреплённого).
        let rc = unsafe { cp(p, src.as_ptr() as *const c_void, src.len(), MEMCPY_H2D, st.handle) };
        if rc != 0 {
            return Err(self.call_error("hipMemcpyAsync(H2D)", rc));
        }
        Ok(())
    }

    /// device → host асинхронно, в потоке `st`.
    pub fn copy_d2h_async(&self, dst: &mut [u8], src: &Buffer, st: &HipStream) -> Result<(), Error> {
        let cp = self
            .f
            .memcpy_async
            .ok_or_else(|| Error::Module("hipMemcpyAsync нет в этой HIP".into()))?;
        if dst.len() > src.size {
            return Err(Error::Module(format!(
                "copy_d2h_async: {} байт больше буфера {}",
                dst.len(),
                src.size
            )));
        }
        // SAFETY: границы проверены, dst живой и не переиспользуется до sync.
        let rc = unsafe {
            cp(
                dst.as_mut_ptr() as *mut c_void,
                src.ptr,
                dst.len(),
                MEMCPY_D2H,
                st.handle,
            )
        };
        if rc != 0 {
            return Err(self.call_error("hipMemcpyAsync(D2H)", rc));
        }
        Ok(())
    }

    /// Дождаться выполнения всех ядер в очереди по умолчанию.
    pub fn sync(&self) -> Result<(), Error> {
        // SAFETY: без аргументов.
        let rc = unsafe { (self.f.sync)() };
        if rc != 0 {
            return Err(self.call_error("hipDeviceSynchronize", rc));
        }
        Ok(())
    }

    /// Загрузить HSACO-код (`.hsaco`, gfx906) как модуль.
    pub fn module(&self, image: &[u8]) -> Result<Module, Error> {
        if image.is_empty() {
            return Err(Error::Module("пустой HSACO-образ".to_string()));
        }
        let mut m: HipModule = std::ptr::null_mut();
        // SAFETY: HIP читает образ синхронно при загрузке; образ остаётся жив
        // на всё время вызова.
        let rc = unsafe { (self.f.module_load)(&mut m, image.as_ptr() as *const c_void) };
        if rc != 0 || m.is_null() {
            return Err(self.call_error("hipModuleLoadData", rc));
        }
        Ok(Module {
            handle: m,
            unload: self.f.module_unload,
            get_function: self.f.get_function,
            launch: self.f.launch,
        })
    }
}

// Библиотеку HIP намеренно **не выгружаем**.
//
// `dlclose` здесь — источник SIGSEGV: `Buffer`, `Module` и `Kernel` держат
// указатели на функции из этой библиотеки и переживают `Hip` (например, кэш
// буферов в `HipBackend` уничтожается после поля с рантаймом). Выгружать
// драйверную библиотеку, пока живы её объекты, нельзя, а порядок разрушения
// полей задаёт компилятор. Поэтому, как и CUDA-рантайм, оставляем библиотеку
// загруженной до конца процесса — ОС освободит её сама.
impl Hip {
    /// Явная выгрузка не поддерживается, но метод есть для читаемости кода,
    /// который ожидает «закрыть рантайм».
    pub fn leak_library(&self) {}
}

/// Описание устройства.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: i32,
    pub name: String,
    pub multiprocessors: i32,
    pub max_threads_per_block: i32,
    pub warp_size: i32,
    pub clock_khz: i32,
    pub vram_total: usize,
    pub vram_free: usize,
}

impl DeviceInfo {
    /// Грубая оценка: пиковый FP32 ≈ 2 × CU × 64 × 2 × частота (FMA = 2 flop).
    pub fn fp32_gflops(&self) -> f64 {
        let lanes = self.max_threads_per_block.min(256) as f64;
        let cu = self.multiprocessors as f64;
        let clk = self.clock_khz as f64 * 1e3;
        if cu <= 0.0 || clk <= 0.0 {
            return 0.0;
        }
        // gfx906: 64 FP32-линии на CU
        let per_cu = 64f64.max(lanes / 4.0);
        2.0 * cu * per_cu * clk / 1e9
    }
}

/// Закреплённая память хоста (`hipHostMalloc`).
///
/// Обычная `Vec<u8>` для PCIe — худший вариант: драйверу нельзя отдать её
/// напрямую, он копирует данные в свой скрытый закреплённый буфер и ждёт. Отсюда
/// и 740 МБ/с на 800-килобайтной матрице вместо ~6 ГБ/с.
pub struct PinnedHost {
    ptr: *mut c_void,
    size: usize,
    free: FnHostFree,
}

// SAFETY: закреплённая память — обычная память процесса, к которой обращаемся
// только мы; HIP лишь фиксирует её страницы.
unsafe impl Send for PinnedHost {}
unsafe impl Sync for PinnedHost {}

impl fmt::Debug for PinnedHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PinnedHost({:p}, {} Б)", self.ptr, self.size)
    }
}

impl PinnedHost {
    pub fn len(&self) -> usize {
        self.size
    }
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
    /// Срез для записи перед отправкой на устройство.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr выделен hipHostMalloc на size байт и жив, пока жив self;
        // &mut self гарантирует уникальность.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.size) }
    }
    /// Срез для чтения после копии с устройства.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: то же, но по разделяемой ссылке — содержимое пишет только HIP.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.size) }
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: ptr получен из hipHostMalloc этого рантайма.
            unsafe {
                (self.free)(self.ptr);
            }
        }
    }
}

/// Поток HIP (`hipStream_t`): очередь копий и ядер с одной точкой синхронизации.
pub struct HipStream {
    handle: HipStreamT,
    sync: FnStreamSync,
    destroy: FnStreamDestroy,
    error_string: FnErrorString,
}

// SAFETY: хэндл потока неизменяем; HIP сам синхронизирует внутренние вызовы,
// а наш бэкенд держит поток под мьютексом кэша.
unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl fmt::Debug for HipStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HipStream({:p})", self.handle)
    }
}

impl HipStream {
    /// Сырой хэндл `hipStream_t`: нужен чужим библиотекам (rocBLAS), которые
    /// тоже умеют считать в нашем потоке.
    pub fn raw(&self) -> *mut c_void {
        self.handle
    }

    /// Дождаться, пока в потоке выполнятся все поставленные копии и ядра.
    pub fn sync(&self) -> Result<(), Error> {
        // SAFETY: хэндл получен из hipStreamCreate и ещё не уничтожен.
        let rc = unsafe { (self.sync)(self.handle) };
        if rc != 0 {
            return Err(Error::Call {
                func: "hipStreamSynchronize",
                code: rc,
                // SAFETY: HIP возвращает C-строку, живущую до следующего вызова.
                msg: unsafe { CStr::from_ptr((self.error_string)(rc)) }
                    .to_string_lossy()
                    .to_string(),
            });
        }
        Ok(())
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: хэндл из hipStreamCreate; ядра к этому моменту
            // синхронизированы вызывающим.
            unsafe {
                (self.destroy)(self.handle);
            }
        }
    }
}

/// Буфер в памяти устройства; освобождается в `Drop`.
pub struct Buffer {
    ptr: *mut c_void,
    size: usize,
    free: FnFree,
}

// SAFETY: указатель на память устройства, к которой обращается только HIP;
// сам по себе он не даёт доступа к памяти процесса. Синхронизацию вызовов
// делает наш кэш буферов (Mutex в HipBackend).
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl fmt::Debug for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Buffer({:p}, {} Б)", self.ptr, self.size)
    }
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.size
    }
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Адрес памяти устройства — нужен как аргумент ядра
    /// (`hipModuleLaunchKernel` принимает именно указатели).
    pub fn device_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: ptr получен из hipMalloc этого же рантайма.
            unsafe {
                (self.free)(self.ptr);
            }
        }
    }
}

/// Загруженный HSACO-модуль.
pub struct Module {
    handle: HipModule,
    unload: FnModuleUnload,
    get_function: FnGetFunction,
    launch: FnLaunch,
}

// HIP-хэндлы неизменяемы после создания, а вызовы HIP потокобезопасны
// (это гарантирует сам рантайм: у него внутренняя синхронизация).
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl fmt::Debug for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Module({:p})", self.handle)
    }
}

impl Module {
    /// Найти ядро по имени (extern "C" в исходнике ядра).
    pub fn kernel(&self, name: &str) -> Result<Kernel, Error> {
        let cname = CString::new(name).map_err(|_| Error::Module("имя ядра с NUL".into()))?;
        let mut f: HipFunction = std::ptr::null_mut();
        // SAFETY: строковое имя живёт до конца вызова.
        let rc = unsafe { (self.get_function)(&mut f, self.handle, cname.as_ptr()) };
        if rc != 0 || f.is_null() {
            return Err(Error::Module(format!(
                "в модуле нет ядра «{name}» (код {rc}); соберён ли .hsaco под gfx906?"
            )));
        }
        Ok(Kernel { func: f, launch: self.launch })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle получен из hipModuleLoadData.
            unsafe {
                (self.unload)(self.handle);
            }
        }
    }
}

/// Ядро из модуля.
#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    func: HipFunction,
    launch: FnLaunch,
}

unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    /// Запустить ядро. `params` — массив указателей на аргументы (как в HIP C).
    ///
    /// ```ignore
    /// let mut p_w = w.as_ptr(); let mut p_n = 64i32;
    /// let mut params = [&mut p_w as *mut _ as *mut c_void, &mut p_n as *mut _ as *mut c_void];
    /// kern.launch((64, 1, 1), (1, 1, 1), 0, &mut params)?;
    /// ```
    pub fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), Error> {
        self.launch_on(None, grid, block, shared, params)
    }

    /// То же, но в конкретном потоке: `None` — очередь по умолчанию.
    ///
    /// Поток нужен, чтобы цепочка «копия x → ядро → копия y» шла по порядку
    /// и ждала один раз (`hipStreamSynchronize`), а не после каждого шага.
    pub fn launch_on(
        &self,
        stream: Option<&HipStream>,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), Error> {
        // SAFETY: все аргументы — значения; params живёт на время вызова.
        let rc = unsafe {
            (self.launch)(
                self.func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared,
                stream.map_or(std::ptr::null_mut(), |s| s.handle),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(Error::Call {
                func: "hipModuleLaunchKernel",
                code: rc,
                msg: format!("запуск ядра отклонён (код {rc})"),
            });
        }
        Ok(())
    }
}

// --------------------------------------------------------------- утилиты dl

unsafe fn dl_error() -> Option<String> {
    // SAFETY: dlerror возвращает C-строку или NULL и сбрасывает состояние.
    let p = unsafe { dlerror() };
    if p.is_null() {
        return None;
    }
    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().trim().to_string())
}

unsafe fn dl_sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
    let cname = CString::new(name).ok()?;
    // SAFETY: handle открыт dlopen, имя — валидная C-строка.
    let p = unsafe { dlsym(handle, cname.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(p)
    }
}

/// Есть ли вообще смысл пытаться (быстрый тест для CLI и логов).
pub fn available() -> Result<Hip, Error> {
    Hip::load()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_library_is_a_soft_error() {
        let e = Hip::load_lib("/nonexistent/libamdhip64.so").unwrap_err();
        let msg = e.to_string();
        assert!(
            msg.contains("не найдена") || msg.contains("не удалось открыть"),
            "неожиданная ошибка: {msg}"
        );
    }

    /// Подсказка обязана называть работающую команду: стадии `--target gfx906`
    /// в Dockerfile больше нет (один образ), и совет вёл в никуда.
    #[test]
    fn missing_lib_hint_names_a_working_command() {
        let e = Error::LibNotFound {
            candidates: vec!["/opt/rocm/lib/libamdhip64.so".to_string()],
        };
        let msg = e.to_string();
        assert!(!msg.contains("--target"), "стадии gfx906 больше нет: {msg}");
        assert!(msg.contains("docker build -t fulcrum:gfx906 ."), "{msg}");
        assert!(msg.contains("FULCRUM_HIP_LIB"), "{msg}");
        // рецепт монтирования есть всегда, а «похоже, /opt/rocm не смонтирован» —
        // только когда его и правда искали
        assert!(msg.contains("-v /opt/rocm:/opt/rocm:ro"), "{msg}");
        assert!(msg.contains("Похоже, /opt/rocm не смонтирован"), "{msg}");
        let no_rocm = Error::LibNotFound { candidates: vec!["libamdhip64.so".to_string()] };
        let msg2 = no_rocm.to_string();
        assert!(!msg2.contains("Похоже, /opt/rocm"), "{msg2}");
    }

    #[test]
    fn foreign_library_reports_missing_symbols() {
        // libc точно есть, но HIP-символов в ней нет — сообщение должно быть
        // про символы, а не про «библиотека не найдена»
        let e = Hip::load_lib("libc.so.6").unwrap_err();
        match e {
            Error::MissingSymbols { ref missing, .. } => {
                assert!(missing.contains(&"hipInit"), "{missing:?}");
                assert!(e.to_string().contains("символов HIP"));
            }
            // на musl/иной libc файла может не быть — тогда это LibNotFound
            Error::LibNotFound { .. } => {}
            other => panic!("ожидали MissingSymbols, получили {other:?}"),
        }
    }

    #[test]
    fn version_decoding() {
        // 6.1.2 в терминах HIP_VERSION
        let v = 6 * 10_000_000 + 1 * 100_000 + 2;
        assert_eq!(
            format!("{}.{}.{}", v / 10000000, (v / 100000) % 100, v % 100000),
            "6.1.2"
        );
    }

    #[test]
    fn fp32_estimate_is_sane_for_mi50() {
        // MI50: 60 CU, 1725 МГц → ~13.3 TFLOPS FP32
        let d = DeviceInfo {
            index: 0,
            name: "MI50".into(),
            multiprocessors: 60,
            max_threads_per_block: 1024,
            warp_size: 64,
            clock_khz: 1_725_000,
            vram_total: 32 << 30,
            vram_free: 30 << 30,
        };
        let g = d.fp32_gflops();
        assert!((12_000.0..15_000.0).contains(&g), "оценка {g} Гфлоп/с");
    }
}

#[cfg(test)]
mod diag_tests {
    use super::*;

    #[test]
    fn missing_file_vs_missing_dependency() {
        // нет самого файла — это «не найдена»
        assert!(is_missing_self(
            "libamdhip64.so: cannot open shared object file: No such file or directory",
            "libamdhip64.so"
        ));
        // нет зависимости — это НЕ «не найдена»: dlerror называет другую библиотеку
        assert!(!is_missing_self(
            "libhsa-runtime64.so.1: cannot open shared object file: No such file or directory",
            "libamdhip64.so.7"
        ));
        // несовпадение glibc — тоже не «не найдена»
        assert!(!is_missing_self(
            "/opt/rocm/lib/libamdhip64.so.7: version `GLIBC_2.38' not found (required by /opt/rocm/lib/libamdhip64.so.7)",
            "libamdhip64.so.7"
        ));
    }

    #[test]
    fn dangling_symlink_says_so() {
        // ровно этот случай бывает при монтировании ROCm: симлинк есть, цели нет
        let dir = fulcrum_testkit::temp_path("hip-dangling");
        std::fs::create_dir_all(&dir).unwrap();
        let link = dir.join("libamdhip64.so");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(dir.join("libamdhip64.so.7"), &link).unwrap();

        let e = Hip::load_lib(link.to_str().unwrap()).unwrap_err();
        let msg = e.to_string();
        assert!(matches!(e, Error::OpenFailed { .. }), "{e:?}");
        assert!(msg.contains("битый симлинк"), "{msg}");
        std::fs::remove_file(&link).ok();
    }

    #[test]
    fn glibc_mismatch_has_actionable_hint() {
        let e = Error::OpenFailed {
            lib: "/opt/rocm/lib/libamdhip64.so.7".into(),
            reason: "version `GLIBC_2.38' not found (required by …)".into(),
        };
        let msg = e.to_string();
        assert!(msg.contains("GLIBC_2.38"), "{msg}");
        assert!(msg.contains("gfx906"), "ожидали подсказку про образ: {msg}");
    }

    #[test]
    fn missing_dependency_has_ld_library_path_hint() {
        let e = Error::OpenFailed {
            lib: "/opt/rocm/lib/libamdhip64.so.7".into(),
            reason: "libhsa-runtime64.so.1: cannot open shared object file: No such file or directory".into(),
        };
        let msg = e.to_string();
        assert!(msg.contains("LD_LIBRARY_PATH"), "{msg}");
    }

    #[test]
    fn missing_dep_is_parsed_from_dlerror() {
        // ровно этот текст пришёл с железа: ROCm с хоста требует libfmt
        assert_eq!(
            missing_dep("libfmt.so.12: cannot open shared object file: No such file or directory"),
            Some("libfmt.so.12".to_string())
        );
        // «нет самого файла» разбирается так же, но вызывающий отбрасывает имя,
        // которое совпадает с запрошенной библиотекой (см. `ends_with` в load_lib)
        assert_eq!(
            missing_dep("libamdhip64.so: cannot open shared object file: No such file"),
            Some("libamdhip64.so".to_string())
        );
        // про glibc — не зависимость
        assert_eq!(missing_dep("libc.so.6: version `GLIBC_2.38' not found"), None);
        // путь вместо имени — это не «нет зависимости»
        assert_eq!(missing_dep("/opt/rocm/lib/libfoo.so.1: cannot open shared object file"), None);
    }

    #[test]
    fn dependency_next_to_library_is_found() {
        let dir = fulcrum_testkit::temp_path("hip-dep");
        std::fs::create_dir_all(&dir).unwrap();
        let dep = dir.join("libfmt.so.12");
        std::fs::write(&dep, b"not a real lib").unwrap();
        let lib = dir.join("libamdhip64.so.7");

        let found = find_dep("libfmt.so.12", lib.to_str().unwrap()).expect("рядом лежит");
        assert_eq!(found, dep);
        assert!(find_dep("libnope.so.99", lib.to_str().unwrap()).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn absent_dependency_points_to_image_with_rocm() {
        let e = Error::OpenFailed {
            lib: "/opt/rocm/lib/libamdhip64.so.7".into(),
            reason: "нет зависимости libfmt.so.12 — libfmt.so.12: cannot open shared object file"
                .into(),
        };
        let msg = e.to_string();
        assert!(msg.contains("libfmt.so.12"), "{msg}");
        assert!(msg.contains("хост-дистрибутива"), "{msg}");
        assert!(msg.contains("gfx906"), "ожидали рецепт: {msg}");
    }

    #[test]
    fn missing_attributes_come_from_the_card_table() {
        // ROCm не отдал ничего: подставляем паспортные числа карты
        assert_eq!(
            fill_known("AMD Radeon Pro VII", 0, 0, 0),
            (60, 64, 1_725_000)
        );
        assert_eq!(fill_known("AMD Instinct MI60", 0, 0, 0), (64, 64, 1_800_000));
        // что ROCm отдал — не трогаем
        assert_eq!(fill_known("AMD Radeon Pro VII", 60, 64, 1_700_000), (60, 64, 1_700_000));
        // незнакомая карта: лучше «нет данных» (0), чем выдуманное число
        assert_eq!(fill_known("AMD Radeon Graphics", 0, 0, 0), (0, 0, 0));
        assert_eq!(known_gpu("mi50"), Some((60, 64, 1_725_000)));
        assert_eq!(known_gpu("неизвестная"), None);
    }

    #[test]
    fn versioned_library_is_found_without_symlink() {
        // Частая картина на «своём» ROCm: файл есть, а симлинка
        // libamdhip64.so нет — dlopen по неверсионированному имени не сработает.
        let d = std::env::temp_dir().join(format!("fulcrum-hip-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("libamdhip64.so.7.2.4"), b"x").unwrap();
        std::fs::write(d.join("libamdhip64.so.6.0.0"), b"x").unwrap();
        std::fs::write(d.join("libhsa-runtime64.so.1"), b"x").unwrap();
        let got = scan_dir(&d);
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(
            got[0].ends_with("libamdhip64.so.7.2.4"),
            "свежая версия идёт первой: {got:?}"
        );
        assert!(got[1].ends_with("libamdhip64.so.6.0.0"), "{got:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn not_found_mentions_mount_hint() {
        let e = Error::LibNotFound {
            candidates: vec!["/opt/rocm/lib/libamdhip64.so".into()],
        };
        assert!(e.to_string().contains("смонтирован"), "{e}");
    }
}
