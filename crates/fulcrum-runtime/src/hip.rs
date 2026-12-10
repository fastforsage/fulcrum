//! HIP-бэкенд (E4-а/б): GEMV на устройстве через `dlopen`-обвязку `fulcrum-hip`.
//!
//! Что делает:
//! * при открытии — находит `libamdhip64.so`, берёт устройство 0, грузит
//!   HSACO-модуль (`hipModuleLoadData`) и достаёт из него ядро `gemv_f32`;
//! * на каждый `gemv` — держит веса в VRAM: загрузка один раз, повторные токены
//!   платят только за `x`, запуск ядра и чтение `y`.
//!
//! Квантованные веса (E4-б) на первом токене деквантуются **на CPU** в плотный
//! f32 и уезжают в VRAM ([`docs/HIP.md`] §7). Это честный компромисс: ядро
//! декванта ещё не написано, зато загрузка квантованной модели на GPU уже
//! работает и проверяется паритетом с CPU. Плата — VRAM: `n_out·n_in·4` байт на
//! матрицу, поэтому кэш ограничен бюджетом (`FULCRUM_VRAM_MB`, а если он не
//! задан — [`auto_budget_bytes`] от свободной VRAM карты), а матрицы, которые в
//! бюджет не влезли, считаются через стейджинг-буфер без кэширования: результат
//! верный, но каждый токен снова платит за PCIe. Именно этот случай показывает
//! встроенный профиль ([`Stats`]) и подсказывает поднять бюджет.
//!
//! ABI ядра `gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out)`:
//! `grid = ceil(n_out / 64)`, `block = 64`, одна рабочая единица на строку,
//! `w` — row-major `n_out × n_in`. Тот же контракт реализован в тестовой
//! заглушке `crates/fulcrum-testkit/src/hip_stub.c`, поэтому проводка
//! проверяется в CI без видеокарты.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fulcrum_gguf::DType;
use fulcrum_hip::{Buffer, DeviceInfo, Hip, Kernel, Module};

use crate::backend::{dequant_row, dequant_supported, Backend, Gemv};

/// Ядро в HSACO и размер блока (кратен волне gfx906: 64).
pub const KERNEL_NAME: &str = "gemv_f32";
/// Ядро для квантованных весов (тот же модуль, другое имя).
pub const KERNEL_QUANT: &str = "gemv_quant";
/// Потоков в блоке: 4 волны по 64. Одна волна ведёт одну строку матрицы,
/// поэтому блок закрывает 4 строки за запуск.
pub const BLOCK: u32 = 256;
/// Размер волны gfx906 (CDNA1).
pub const WAVE: u32 = 64;
/// Сколько строк матрицы считает один блок.
pub const ROWS_PER_BLOCK: u32 = BLOCK / WAVE;

/// Устаревший фиксированный бюджет (МиБ). Оставлен для совместимости: по
/// умолчанию бюджет считается от свободной VRAM ([`auto_budget_bytes`]), а
/// `FULCRUM_VRAM_MB` его переопределяет.
pub const DEFAULT_VRAM_MB: usize = 4096;

/// Ключ кэша: (адрес весов в памяти модели, длина, формат).
///
/// Адрес годится, потому что `Vec<u8>` с файлом модели создаётся один раз при
/// загрузке и не перевыделяется: у каждой матрицы свой срез.
type Key = (usize, usize, u32);

struct Entry {
    buf: Arc<Buffer>,
    bytes: usize,
}

/// Состояние VRAM под один бэкенд.
struct Cache {
    /// Плотные f32-матрицы в VRAM.
    weights: HashMap<Key, Entry>,
    /// Порядок для вытеснения: спереди — самая давняя матрица.
    order: VecDeque<Key>,
    used: usize,
    budget: usize,
    /// Матрицы, не влезшие в бюджет: один переиспользуемый буфер.
    staging: Option<(usize, Arc<Buffer>)>,
    /// Слоты `x` и `y` (размеры меняются только при смене слоя).
    x: Option<(usize, Buffer)>,
    y: Option<(usize, Buffer)>,
    /// Хост-буфер для декванта (чтобы не выделять десятки МБ на каждый токен).
    scratch: Vec<f32>,
}

impl Cache {
    fn new(budget: usize) -> Cache {
        Cache {
            weights: HashMap::new(),
            order: VecDeque::new(),
            used: 0,
            budget,
            staging: None,
            x: None,
            y: None,
            scratch: Vec::new(),
        }
    }

    /// Взять матрицу из кэша (и отметить её как «свежую»).
    fn get(&mut self, key: &Key) -> Option<Arc<Buffer>> {
        let buf = self.weights.get(key).map(|e| Arc::clone(&e.buf))?;
        self.order.retain(|k| k != key);
        self.order.push_back(*key);
        Some(buf)
    }

    /// Вытеснить самые давние матрицы, пока не освободится `bytes`.
    fn evict_for(&mut self, bytes: usize) {
        let plan = eviction_plan(&self.order, self.used, self.budget, bytes, |k| {
            self.weights.get(k).map(|e| e.bytes).unwrap_or(0)
        });
        for key in plan {
            if let Some(e) = self.weights.remove(&key) {
                self.used -= e.bytes;
            }
            self.order.retain(|k| *k != key);
        }
    }

    /// Положить плотную f32-матрицу в VRAM: в кэш, если влезает, иначе в
    /// стейджинг-буфер (считать будет можно, но следующий токен снова пошлёт
    /// данные по PCIe).
    fn place(
        &mut self,
        key: Key,
        bytes: usize,
        hip: &Hip,
        data: &[u8],
    ) -> Result<(Arc<Buffer>, bool), String> {
        debug_assert_eq!(bytes, data.len());
        if bytes <= self.budget {
            self.evict_for(bytes);
            if self.used + bytes <= self.budget {
                let buf = Arc::new(hip.alloc(bytes).map_err(|e| e.to_string())?);
                hip.copy_h2d(&buf, data).map_err(|e| e.to_string())?;
                self.used += bytes;
                self.weights.insert(key, Entry { buf: Arc::clone(&buf), bytes });
                self.order.push_back(key);
                return Ok((buf, true));
            }
        }
        // Не влезло: счётчик покажет, что каждый токен снова платит за PCIe.
        let buf = self.staging(bytes, hip)?;
        hip.copy_h2d(&buf, data).map_err(|e| e.to_string())?;
        Ok((buf, false))
    }

    fn staging(&mut self, bytes: usize, hip: &Hip) -> Result<Arc<Buffer>, String> {
        if let Some((cap, buf)) = &self.staging {
            if *cap >= bytes {
                return Ok(Arc::clone(buf));
            }
        }
        // Растим с запасом: смена размера — это новая аллокация в VRAM.
        let cap = bytes.max(1 << 20);
        let buf = Arc::new(hip.alloc(cap).map_err(|e| e.to_string())?);
        self.staging = Some((cap, Arc::clone(&buf)));
        Ok(buf)
    }

    /// Слот фиксированного размера (x/y): переиспользуется, если размер тот же.
    fn slot<'a>(
        slot: &'a mut Option<(usize, Buffer)>,
        size: usize,
        hip: &Hip,
    ) -> Result<&'a Buffer, String> {
        let reuse = matches!(slot.as_ref(), Some((s, _)) if *s == size);
        if !reuse {
            let buf = hip.alloc(size).map_err(|e| e.to_string())?;
            *slot = Some((size, buf));
        }
        Ok(&slot.as_ref().expect("слот только что заполнен").1)
    }
}

/// Какие матрицы вытеснить, чтобы освободить `need` байт (чистая арифметика,
/// поэтому и тестируется без HIP).
fn eviction_plan(
    order: &VecDeque<Key>,
    used: usize,
    budget: usize,
    need: usize,
    size_of: impl Fn(&Key) -> usize,
) -> Vec<Key> {
    let mut out = Vec::new();
    let mut freed = 0usize;
    if need > budget {
        return out;
    }
    for key in order {
        if used + need <= budget + freed {
            break;
        }
        freed += size_of(key);
        out.push(*key);
    }
    out
}

/// Что происходит на горячем пути: без этих чисел «1.9 ток/с» — загадка.
#[derive(Default, Clone, Copy)]
pub struct Stats {
    /// Сколько раз позвали `gemv` (≈ матриц на токен).
    pub gemv: u64,
    /// Матрица уже была в VRAM.
    pub hits: u64,
    /// Матрица загружалась (первый раз или после вытеснения).
    pub loads: u64,
    /// Загрузки, которые не кэшируются вовсе (матрица больше бюджета).
    pub staging: u64,
    /// Байт, уехавших по PCIe при загрузке весов.
    pub upload_bytes: u64,
    /// Миллисекунды: деквант+загрузка весов, запуск ядра, обмен x/y.
    pub ms_upload: f64,
    pub ms_kernel: f64,
    pub ms_copy: f64,
    /// Сколько GEMV ушло в квантованное ядро (веса в VRAM те же байты, что в файле).
    pub quant_gemv: u64,
}

impl Stats {
    /// Человеческая строка для лога и страницы: видно, где время.
    pub fn line(&self) -> String {
        let mut out = format!(
            "gemv {} · кэш {} попаданий / {} загрузок ({:.0} МБ по PCIe) · \
             загрузка весов {:.0} мс, ядро {:.0} мс, обмен x/y {:.0} мс",
            self.gemv,
            self.hits,
            self.loads,
            self.upload_bytes as f64 / (1024.0 * 1024.0),
            self.ms_upload,
            self.ms_kernel,
            self.ms_copy
        );
        if self.quant_gemv > 0 {
            out.push_str(&format!(
                " · квантованных GEMV {} (веса в VRAM без раздувания в f32)",
                self.quant_gemv
            ));
        }
        if self.staging > 0 {
            out.push_str(&format!(
                " · {} матриц не влезли в бюджет VRAM → каждый токен перекачивает их заново \
                 (поднимите FULCRUM_VRAM_MB)",
                self.staging
            ));
        }
        out
    }
}

/// Авто-бюджет кэша весов: «сколько реально свободно», а не фиксированные 4 ГиБ.
///
/// Зачем: Q8_0-модель после декванта в f32 занимает в 4 раза больше, и при
/// старом дефолте половина матриц не влезала — каждая платила PCIe на каждом
/// токене, а выглядело это как «GPU в 10 раз медленнее CPU».
pub fn auto_budget_bytes(free: usize, total: usize) -> usize {
    const MIN: usize = 512 << 20;
    let usable = if free > 0 { free } else { total };
    // 15% оставляем карте под контекст/мелочи, чтобы не ловить OOM в чужом
    // процессе и не отбирать VRAM у самой модели.
    let budget = usable - usable / 7;
    budget.max(MIN.min(usable)).min(usable.max(MIN))
}

/// GPU-бэкенд.
pub struct HipBackend {
    hip: Hip,
    device: DeviceInfo,
    // Модуль должен жить, пока живы ядра из него.
    _module: Module,
    kernel: Kernel,
    /// Ядро для квантованных весов. `None` — модуль его не содержит, тогда
    /// работает старый путь (деквант на CPU и плотные f32 в VRAM).
    kernel_quant: Option<Kernel>,
    cache: Mutex<Cache>,
    stats: Mutex<Stats>,
}

impl std::fmt::Debug for HipBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBackend")
            .field("device", &self.device.name)
            .field("lib", &self.hip.lib_path())
            .field("cached_bytes", &self.cached_bytes())
            .finish()
    }
}

impl HipBackend {
    /// Открыть GPU по стандартным путям и загрузить HSACO-модуль.
    pub fn open(hsaco: &[u8]) -> Result<HipBackend, String> {
        let hip = Hip::load().map_err(|e| e.to_string())?;
        Self::open_with_hip(hip, hsaco)
    }

    /// Открыть уже загруженный HIP (нужно для тестов на заглушке и для
    /// случаев, когда библиотеку выбирают вручную через `FULCRUM_HIP_LIB`).
    pub fn open_with_hip(hip: Hip, hsaco: &[u8]) -> Result<HipBackend, String> {
        let devices = hip.devices().map_err(|e| e.to_string())?;
        let device = devices
            .into_iter()
            .next()
            .ok_or_else(|| "HIP не вернул ни одного устройства".to_string())?;
        let module = hip.module(hsaco).map_err(|e| e.to_string())?;
        let kernel = module.kernel(KERNEL_NAME).map_err(|e| e.to_string())?;
        // новое ядро не обязательно: старый hsaco (и заглушка) живут без него
        let kernel_quant = module.kernel(KERNEL_QUANT).ok();
        let budget = match std::env::var("FULCRUM_VRAM_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
        {
            Some(mb) => mb * 1024 * 1024,
            // Не задано — берём столько, сколько карта реально может отдать:
            // фиксированные DEFAULT_VRAM_MB на 16-гигабайтной карте означали
            // «половина модели не кэшируется» и лишний PCIe на каждом токене.
            None => auto_budget_bytes(device.vram_free, device.vram_total),
        };
        Ok(HipBackend {
            hip,
            device,
            _module: module,
            kernel,
            kernel_quant,
            cache: Mutex::new(Cache::new(budget)),
            stats: Mutex::new(Stats::default()),
        })
    }

    /// Ограничить кэш весов (в МиБ). Веса сверх бюджета считаются через
    /// стейджинг, без кэширования: медленнее, но корректно.
    pub fn with_vram_budget(self, mb: usize) -> HipBackend {
        if let Ok(mut c) = self.cache.lock() {
            c.budget = mb.max(1) * 1024 * 1024;
            c.evict_for(0);
        }
        self
    }

    /// Описание устройства (для логов и `fulcrum devices`).
    pub fn device(&self) -> &DeviceInfo {
        &self.device
    }

    /// Сколько байт весов сейчас лежит в VRAM (для логов и тестов).
    pub fn cached_bytes(&self) -> usize {
        self.cache.lock().map(|c| c.used).unwrap_or(0)
    }

    /// Бюджет кэша весов в байтах.
    pub fn vram_budget(&self) -> usize {
        self.cache.lock().map(|c| c.budget).unwrap_or(0)
    }

    /// Строка для stderr: «AMD Instinct MI50, 60 CU, 32 ГиБ».
    pub fn describe(&self) -> String {
        let specs = if self.device.multiprocessors > 0 && self.device.clock_khz > 0 {
            format!(
                "{} CU, ~{:.1} Тфлоп/с FP32",
                self.device.multiprocessors,
                self.device.fp32_gflops() / 1000.0
            )
        } else {
            "CU не сообщаются".to_string()
        };
        format!(
            "{} ({}, {:.0} ГиБ VRAM, кэш весов {:.1} ГиБ), HIP {}",
            self.device.name,
            specs,
            self.device.vram_total as f64 / (1u64 << 30) as f64,
            self.vram_budget() as f64 / (1u64 << 30) as f64,
            self.hip.version_string().unwrap_or_else(|| "?".into()),
        )
    }

    /// Плотные f32-байты матрицы: как есть для F32, деквант для остальных.
    ///
    /// Возвращает `None`, если данные остались в `g.rows` (F32 — копировать
    /// нечего, шлём прямо из памяти модели), и `Some(len)` после декванта в
    /// `scratch` (тогда вызывающий берёт `&scratch[..len]`).
    fn dense_prepare(
        g: &Gemv<'_>,
        in_dim: usize,
        scratch: &mut Vec<f32>,
    ) -> Result<Option<usize>, String> {
        if g.dtype == DType::F32 {
            return Ok(None);
        }
        let n = g.n_out * in_dim;
        scratch.clear();
        scratch.resize(n, 0.0);
        for (r, chunk) in scratch.chunks_mut(in_dim).enumerate() {
            let row = &g.rows[r * g.row_bytes..(r + 1) * g.row_bytes];
            dequant_row(g.dtype, row, chunk)
                .map_err(|e| format!("{}: строка {r}: {e}", g.name))?;
        }
        Ok(Some(n))
    }

    /// GEMV по квантованным строкам: в VRAM лежат те же байты, что в файле.
    fn gemv_quant_kernel(&self, kq: &Kernel, g: &Gemv<'_>, y: &mut [f32]) -> Result<(), String> {
        let in_dim = g.in_dim();
        let key: Key = (g.rows.as_ptr() as usize, g.rows.len(), g.dtype as u32);
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| "кэш буферов отравлен".to_string())?;

        let t_load = Instant::now();
        let (wbuf, cached, fresh) = match cache.get(&key) {
            Some(buf) => (buf, true, false),
            None => {
                let (buf, cached) = cache.place(key, g.rows.len(), &self.hip, g.rows)?;
                (buf, cached, true)
            }
        };
        let ms_load = t_load.elapsed().as_secs_f64() * 1000.0;

        let t_copy = Instant::now();
        let xbuf = Cache::slot(&mut cache.x, std::mem::size_of_val(g.x), &self.hip)?;
        self.hip
            .copy_h2d(xbuf, as_bytes(g.x))
            .map_err(|e| e.to_string())?;
        let xptr = xbuf.device_ptr();
        let ybuf = Cache::slot(&mut cache.y, g.n_out * 4, &self.hip)?;
        let ms_copy_in = t_copy.elapsed().as_secs_f64() * 1000.0;

        let mut p_w = wbuf.device_ptr();
        let mut p_x = xptr;
        let mut p_y = ybuf.device_ptr();
        let mut p_in = in_dim as i32;
        let mut p_out = g.n_out as i32;
        let mut p_dtype = g.dtype as u32 as i32;
        let mut p_row = g.row_bytes as i32;
        let mut params: [*mut std::ffi::c_void; 7] = [
            &mut p_w as *mut _ as *mut _,
            &mut p_x as *mut _ as *mut _,
            &mut p_y as *mut _ as *mut _,
            &mut p_in as *mut _ as *mut _,
            &mut p_out as *mut _ as *mut _,
            &mut p_dtype as *mut _ as *mut _,
            &mut p_row as *mut _ as *mut _,
        ];
        let grid = (g.n_out as u32).div_ceil(ROWS_PER_BLOCK);
        let t_kernel = Instant::now();
        kq.launch((grid, 1, 1), (BLOCK, 1, 1), 0, &mut params)
            .map_err(|e| format!("{}: {e}", g.name))?;
        self.hip.sync().map_err(|e| e.to_string())?;
        let ms_kernel = t_kernel.elapsed().as_secs_f64() * 1000.0;

        let t_d2h = Instant::now();
        self.hip
            .copy_d2h(as_bytes_mut(&mut y[..g.n_out]), ybuf)
            .map_err(|e| format!("{}: {e}", g.name))?;
        let ms_copy = ms_copy_in + t_d2h.elapsed().as_secs_f64() * 1000.0;

        if let Ok(mut st) = self.stats.lock() {
            st.gemv += 1;
            if cached {
                st.hits += 1;
            } else {
                st.staging += 1;
            }
            if fresh {
                st.loads += 1;
                st.ms_upload += ms_load;
                st.upload_bytes += wbuf.len() as u64;
            }
            st.ms_kernel += ms_kernel;
            st.ms_copy += ms_copy;
            st.quant_gemv += 1;
        }
        Ok(())
    }
}

/// Сколько значений в блоке у форматов, которые разбирает `gemv_quant`.
///
/// `None` — формат идёт старым путём (деквант на CPU → плотный f32). Q4_K,
/// Q5_K, Q6_K и IQ4_XS здесь потому, что именно они лежат в рабочих файлах
/// (APEX/UD-кванты 35B): без них веса раздувались бы в 4–8 раз и не влезали
/// в 32 ГБ HBM.
pub fn quant_block(dtype: DType) -> Option<usize> {
    match dtype {
        DType::Q8_0 => Some(32),
        DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::IQ4_XS => Some(256),
        _ => None,
    }
}

impl Backend for HipBackend {
    fn name(&self) -> &'static str {
        "hip"
    }

    fn supports(&self, dtype: DType) -> bool {
        // E4-б: поддерживаются все форматы, которые умеет CPU-деквант — веса
        // деквантуются на CPU и уезжают в VRAM плотными (см. docs/HIP.md §7).
        dequant_supported(dtype)
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn vram_used(&self) -> usize {
        self.cached_bytes()
    }

    /// Сколько потоков CPU считает то, что осталось на хосте (внимание, нормы,
    /// сэмплинг). Ноль здесь выглядел как «ничего не работает» — пишем правду.
    fn threads(&self) -> usize {
        std::env::var("FULCRUM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            })
            .clamp(1, 32)
    }

    fn stats_line(&self) -> Option<String> {
        Some(self.stats.lock().map(|s| s.line()).unwrap_or_default())
    }

    fn gemv(&self, g: &Gemv<'_>, y: &mut [f32]) -> Result<(), String> {
        g.validate()?;
        if !self.supports(g.dtype) {
            return Err(format!(
                "{}: формат {} не поддержан — читаем: {}",
                g.name,
                g.dtype.name(),
                fulcrum_kernels::quant::supported_list()
            ));
        }
        if y.len() < g.n_out {
            return Err(format!("{}: y короче, чем n_out", g.name));
        }

        // Квантованные веса (Q8_0/Q6_K) не раздуваем в f32: гоняем ядро прямо
        // по байтам файла. 22 ГБ модели в f32 стали бы 88 ГБ — это и был стоп.
        if let Some(kq) = &self.kernel_quant {
            // Ядро читает строку блоками целиком: если ширина на блок не
            // делится, честнее деквантовать на CPU, чем вернуть половину суммы.
            if let Some(block) = quant_block(g.dtype) {
                if g.in_dim() % block == 0 {
                    return self.gemv_quant_kernel(kq, g, y);
                }
            }
        }

        let in_dim = g.in_dim();
        let key: Key = (g.rows.as_ptr() as usize, g.rows.len(), g.dtype as u32);
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| "кэш буферов отравлен".to_string())?;

        // Тайминги: без них «1.9 ток/с» невозможно объяснить.
        let t_load = Instant::now();
        let (wbuf, cached, fresh) = match cache.get(&key) {
            Some(buf) => (buf, true, false),
            None => {
                let mut scratch = std::mem::take(&mut cache.scratch);
                let placed = match HipBackend::dense_prepare(g, in_dim, &mut scratch)? {
                    None => cache.place(key, g.rows.len(), &self.hip, g.rows),
                    Some(n) => {
                        let nbytes = n * 4;
                        cache.place(key, nbytes, &self.hip, as_bytes(&scratch[..n]))
                    }
                };
                cache.scratch = scratch;
                let (buf, cached) = placed?;
                (buf, cached, true)
            }
        };
        let ms_load = t_load.elapsed().as_secs_f64() * 1000.0;

        let x_bytes = std::mem::size_of_val(g.x);
        let y_bytes = g.n_out * 4;
        let t_copy = Instant::now();
        let xbuf = Cache::slot(&mut cache.x, x_bytes, &self.hip)?;
        let copied = self.hip.copy_h2d(xbuf, as_bytes(g.x));
        let xptr = xbuf.device_ptr();
        copied.map_err(|e| e.to_string())?;
        let ybuf = Cache::slot(&mut cache.y, y_bytes, &self.hip)?;
        let ms_before_kernel = t_copy.elapsed().as_secs_f64() * 1000.0;

        // Аргументы ядра: адреса значений (контракт hipModuleLaunchKernel).
        let mut p_w = wbuf.device_ptr();
        let mut p_x = xptr;
        let mut p_y = ybuf.device_ptr();
        let mut p_in = in_dim as i32;
        let mut p_out = g.n_out as i32;
        let mut params: [*mut std::ffi::c_void; 5] = [
            &mut p_w as *mut _ as *mut _,
            &mut p_x as *mut _ as *mut _,
            &mut p_y as *mut _ as *mut _,
            &mut p_in as *mut _ as *mut _,
            &mut p_out as *mut _ as *mut _,
        ];
        let grid = (g.n_out as u32).div_ceil(ROWS_PER_BLOCK);
        let t_kernel = Instant::now();
        self.kernel
            .launch((grid, 1, 1), (BLOCK, 1, 1), 0, &mut params)
            .map_err(|e| format!("{}: {e}", g.name))?;
        self.hip.sync().map_err(|e| e.to_string())?;
        let ms_kernel = t_kernel.elapsed().as_secs_f64() * 1000.0;
        let t_d2h = Instant::now();
        self.hip
            .copy_d2h(as_bytes_mut(&mut y[..g.n_out]), ybuf)
            .map_err(|e| format!("{}: {e}", g.name))?;
        let ms_copy = ms_before_kernel + t_d2h.elapsed().as_secs_f64() * 1000.0;

        // Учёт: где время и сколько уехало по PCIe (см. `Backend::stats_line`).
        if let Ok(mut st) = self.stats.lock() {
            st.gemv += 1;
            if cached {
                st.hits += 1;
            } else {
                st.staging += 1;
            }
            if fresh {
                st.loads += 1;
                st.ms_upload += ms_load;
                st.upload_bytes += wbuf.len() as u64;
            }
            st.ms_kernel += ms_kernel;
            st.ms_copy += ms_copy;
        }
        Ok(())
    }

}

fn as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: POD-срез, выравнивание не требуется для чтения как u8,
    // длина берётся из size_of_val (точно байт).
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: то же, но эксклюзивный срез — пересечений нет.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Квантованный путь включается только для тех форматов, которые ядро
    /// действительно разбирает: иначе получили бы нули вместо логитов.
    #[test]
    fn quant_kernel_covers_the_formats_it_claims() {
        use fulcrum_gguf::DType;
        // рабочие файлы 35B: эксперты и внимание в IQ4_XS / Q4_K, хвост — Q5_K/Q6_K
        for d in [DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_XS] {
            assert_eq!(quant_block(d), Some(256), "{d:?}");
        }
        assert_eq!(quant_block(DType::Q8_0), Some(32));

        // блок ядра не должен быть мельче блока формата: иначе лейн прочитает
        // часть блока и посчитает половину суммы
        for d in [DType::Q4_K, DType::Q5_K, DType::Q6_K, DType::IQ4_XS, DType::Q8_0] {
            let (per_block, _) = d.block().expect("у квантованного формата есть блок");
            assert_eq!(per_block as usize, quant_block(d).unwrap(), "{d:?}");
        }
        for d in [DType::F32, DType::F16, DType::Q2_K, DType::IQ2_XXS, DType::Q3_K] {
            assert_eq!(quant_block(d), None, "{d:?} должен идти старым путём");
        }
    }

    #[test]
    fn block_and_kernel_names_are_stable() {
        // имена и форма блока — часть ABI с .hsaco и с заглушкой в тестах
        assert_eq!(KERNEL_NAME, "gemv_f32");
        assert_eq!(BLOCK, 256);
        assert_eq!(WAVE, 64);
        assert_eq!(ROWS_PER_BLOCK, 4);
    }

    /// Сетка считается по строкам на блок, а не по потокам: 4 строки на блок.
    /// Раньше здесь было `div_ceil(BLOCK)` — под «строка на поток».
    #[test]
    fn grid_covers_all_rows() {
        for n in [1usize, 3, 4, 5, 63, 64, 199, 32000, 128256] {
            let grid = (n as u32).div_ceil(ROWS_PER_BLOCK);
            assert!(
                grid as usize * ROWS_PER_BLOCK as usize >= n,
                "сетка {grid} не покрывает {n} строк"
            );
            // и не раздувается: лишних блоков не больше одного
            let covered_less_one = (grid as usize - 1) * ROWS_PER_BLOCK as usize;
            assert!(covered_less_one < n, "n={n}");
        }
    }

    #[test]
    fn eviction_frees_the_oldest_first() {
        let order: VecDeque<Key> = [(0, 0, 0), (1, 0, 0), (2, 0, 0)].into_iter().collect();
        // бюджет 100, занято 80, нужно ещё 40 → мало вытеснить одну (80+40-20=100)
        let plan = eviction_plan(&order, 80, 100, 40, |_| 20);
        assert_eq!(plan, vec![(0, 0, 0)]);
        // 80 + 60 = 140 > 100: двух по 20 Б хватает (140 − 40 = 100)
        let plan = eviction_plan(&order, 80, 100, 60, |_| 20);
        assert_eq!(plan, vec![(0, 0, 0), (1, 0, 0)]);
        let plan = eviction_plan(&order, 80, 100, 100, |_| 20);
        assert_eq!(plan, vec![(0, 0, 0), (1, 0, 0), (2, 0, 0)]);
        // то, что больше бюджета, кэшировать нельзя вообще — план пуст
        assert!(eviction_plan(&order, 0, 100, 200, |_| 20).is_empty());
    }

    #[test]
    fn auto_budget_takes_the_free_vram_not_a_constant() {
        // 16 ГиБ свободно → около 13.7 ГиБ, а не 4 ГиБ по умолчанию
        let b = auto_budget_bytes(16 << 30, 16 << 30);
        assert!(b > 12 << 30 && b < 16 << 30, "{b}");
        // маленькая карта: не уходим ниже 512 МиБ и не больше свободного
        let small = auto_budget_bytes(600 << 20, 2 << 30);
        assert!(small >= 512 << 20 && small <= 600 << 20, "{small}");
        // свободного не сообщили — считаем от полного объёма
        assert!(auto_budget_bytes(0, 8 << 30) > 6 << 30);
    }

    #[test]
    fn stats_line_names_the_bottleneck() {
        let mut s = Stats::default();
        s.gemv = 112;
        s.hits = 100;
        s.loads = 12;
        s.staging = 12;
        s.upload_bytes = 768 << 20;
        s.ms_kernel = 180.0;
        let line = s.line();
        assert!(line.contains("gemv 112"), "{line}");
        assert!(line.contains("768 МБ"), "{line}");
        assert!(line.contains("FULCRUM_VRAM_MB"), "подсказка про бюджет: {line}");
        // без стейджинга — без паники на «нет матриц»
        let clean = Stats { staging: 0, ..Stats::default() };
        assert!(!clean.line().contains("FULCRUM_VRAM_MB"));
    }

    #[test]
    fn cache_starts_empty_with_budget() {
        let c = Cache::new(1024);
        assert_eq!(c.budget, 1024);
        assert_eq!(c.used, 0);
        assert!(c.weights.is_empty());
    }
}
