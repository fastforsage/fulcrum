//! Абстракция вычислительного бэкенда (E4).
//!
//! Всё «тяжёлое» в форварде — это `y = W·x`, где `W` лежит в файле модели в
//! квантованном виде. Таких операций на токен ~9·L + 1 (TinyLlama: 199), и
//! именно они определяют скорость. Поэтому шов между CPU и GPU проходит
//! **здесь**: модель знает только `trait Backend`, а конкретная реализация
//! решает, чем считать — скалярным Rust-кодом или HIP-ядром на gfx906.
//!
//! Правило этапа E4: CPU-путь остаётся **эталоном** и не меняет чисел. Пока
//! GPU-ядро не совпало с CPU в допуске, оно не включается.

use fulcrum_gguf::DType;


/// Один вызов GEMV: `y[r] = dot(rows[r], x)` для `r = 0..n_out`.
///
/// `rows` — непрерывный кусок файла модели: `n_out` строк по `row_bytes`.
/// Срез даёт бэкенду и данные, и адрес (по нему GPU-реализация кэширует
/// загруженные в VRAM веса: веса модели в памяти не двигаются).
pub struct Gemv<'a> {
    /// Имя тензора — только для сообщений об ошибках.
    pub name: &'a str,
    pub dtype: DType,
    pub rows: &'a [u8],
    pub row_bytes: usize,
    pub n_out: usize,
    pub x: &'a [f32],
}

impl Gemv<'_> {
    pub fn in_dim(&self) -> usize {
        self.x.len()
    }

    /// Проверка раскладки: бэкенд не должен доверять вызывающему.
    pub fn validate(&self) -> Result<(), String> {
        if self.rows.len() != self.row_bytes * self.n_out {
            return Err(format!(
                "{}: строки весят {} Б, а ожидалось {}×{}",
                self.name,
                self.rows.len(),
                self.n_out,
                self.row_bytes
            ));
        }
        if self.row_bytes == 0 || self.n_out == 0 || self.x.is_empty() {
            return Err(format!("{}: пустая матрица или вектор", self.name));
        }
        Ok(())
    }
}

/// Один GEMV внутри пакета: матрица (`g`), куда положить результат (`y`).
///
/// Пакет нужен, чтобы независимые GEMV одного слоя уходили на устройство
/// **одним запуском**: QKV читает один и тот же `x`, gate/up всех выбранных
/// экспертов — тоже. На MoE-модели это 1321 запуск на токен против ~120 и
/// столько же точек синхронизации. Числа не меняются: каждая строка считается
/// тем же ядром с тем же порядком суммирования.
pub struct GemvJob<'a> {
    pub g: Gemv<'a>,
    pub y: &'a mut [f32],
}

impl<'a> GemvJob<'a> {
    pub fn new(g: Gemv<'a>, y: &'a mut [f32]) -> GemvJob<'a> {
        GemvJob { g, y }
    }
}

/// Вычислительный бэкенд.
///
/// Требования: `Send + Sync` (модель могут гонять из разных потоков),
/// без паник на ошибках драйвера — только `Err` с текстом на русском.
pub trait Backend: Send + Sync {
    /// Короткое имя для логов: `cpu`, `hip`.
    fn name(&self) -> &'static str;

    /// Умеет ли бэкенд этот формат весов. Проверяется **при загрузке модели**,
    /// чтобы не узнать о неподдержке на 30-й секунде генерации.
    fn supports(&self, dtype: DType) -> bool;

    /// `y = W·x`. `y` имеет длину `n_out`.
    fn gemv(&self, g: &Gemv<'_>, y: &mut [f32]) -> Result<(), String>;

    /// Пакет GEMV: по умолчанию — по очереди.
    ///
    /// Бэкенд вправе слить пакет в один запуск ядра (это делает HIP, когда
    /// матрицы одного формата и ширины). Контракт: после возврата все `y`
    /// заполнены; порядок обхода — слева направо.
    fn gemv_many(&self, jobs: &mut [GemvJob<'_>]) -> Result<(), String> {
        for j in jobs.iter_mut() {
            self.gemv(&j.g, j.y)?;
        }
        Ok(())
    }

    /// true — данные считаются на GPU (для логов и выбора стратегии).
    fn is_gpu(&self) -> bool {
        false
    }

    /// Сколько байт весов лежит в памяти устройства (CPU — всегда 0).
    fn vram_used(&self) -> usize {
        0
    }

    /// Сколько байт вообще разрешено занять кэшу весов (CPU — 0, «без лимита
    /// не бывает»: у GPU это VRAM минус KV).
    fn vram_budget(&self) -> usize {
        0
    }

    /// Сколько потоков/ядер занято (CPU) или 0 (у GPU свой планировщик).
    fn threads(&self) -> usize {
        0
    }

    /// Диагностика горячего пути: где время и сколько данных уехало по PCIe.
    /// `None` — бэкенду нечего сказать (CPU).
    fn stats_line(&self) -> Option<String> {
        None
    }

    /// Завести KV-кэш под `layers` слоёв полного внимания: `ctx` позиций по
    /// `kv_dim` значений, в памяти устройства.
    ///
    /// По умолчанию не поддержано — тогда модель считает внимание на CPU ровно
    /// так же, как раньше ([`Self::kv_append`] и [`Self::attn_decode`] не
    /// зовутся). Реализация обязана вернуть `Ok` отсюда, иначе модель даже не
    /// попробует увести внимание на карту.
    fn kv_init(&self, _layers: usize, _kv_dim: usize, _ctx: usize) -> Result<(), String> {
        Err("внимание на устройстве не поддержано".into())
    }

    /// Дописать строку `k`/`v` слоя `layer` в позицию `pos`. Оба среза —
    /// ровно `kv_dim` значений (все головы KV подряд).
    fn kv_append(&self, _layer: usize, _pos: usize, _k: &[f32], _v: &[f32]) -> Result<(), String> {
        Err("внимание на устройстве не поддержано".into())
    }

    /// Внимание одного токена: `q` (`n_heads·dh`), кэш слоя до `n_pos`
    /// (включительно) → `out` (`n_heads·dh`). Гейт и всё остальное — на хосте.
    #[allow(clippy::too_many_arguments)]
    fn attn_decode(
        &self,
        _layer: usize,
        _q: &[f32],
        _n_heads: usize,
        _n_kv: usize,
        _dh: usize,
        _n_pos: usize,
        _scale: f32,
        _out: &mut [f32],
    ) -> Result<(), String> {
        Err("внимание на устройстве не поддержано".into())
    }

    /// В каком виде бэкенд подаёт активации: `"f32"` (по умолчанию) или
    /// `"q8_1"` — целочисленное ядро с 8-битными активациями. Второе меняет
    /// точность (и это нормально для Q4_K), но об этом надо знать: `bench` и
    /// `ppl` — как раз чтобы увидеть разницу своими глазами.
    fn activation_format(&self) -> &'static str {
        "f32"
    }
}

/// Сколько потоков брать по умолчанию: все ядра, но не больше 32 (дальше
/// выигрыша нет, а переключения контекста начинают мешать).
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 32)
}

/// Сколько потоков использовать: аргумент, иначе `FULCRUM_THREADS`, иначе все
/// ядра.
pub fn resolve_threads(requested: Option<usize>) -> usize {
    requested
        .or_else(|| std::env::var("FULCRUM_THREADS").ok().and_then(|v| v.parse().ok()))
        .filter(|n| *n > 0)
        .map(|n| n.min(32))
        .unwrap_or_else(default_threads)
}

/// CPU-бэкенд: деквант строки + dot. Числа задаёт `fulcrum_kernels::simd`
/// (AVX2, если процессор умеет; иначе — прежний скалярный цикл).
///
/// `threads > 1` делит **строки** матрицы между потоками, а не сумму внутри
/// строки. Каждая строка считается одним и тем же ядром с одним и тем же
/// порядком операций, поэтому результат **бит-в-бит** совпадает с
/// однопоточным (тест `threads_do_not_change_numbers`). Потоки берутся из
/// общего пула (`crate::pool`), а не создаются на вызов.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuBackend {
    /// Сколько потоков использовать в GEMV (1 — последовательно).
    pub threads: usize,
}

impl Default for CpuBackend {
    fn default() -> Self {
        CpuBackend { threads: default_threads() }
    }
}

impl CpuBackend {
    /// Явное число потоков (0 и 1 означают «последовательно»).
    pub fn with_threads(threads: usize) -> Self {
        CpuBackend { threads: threads.max(1) }
    }

    /// Сколько потоков реально будет использовано для `n_out` строк.
    fn workers(&self, n_out: usize) -> usize {
        self.threads.min(n_out.max(1)).max(1)
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn supports(&self, dtype: DType) -> bool {
        dequant_supported(dtype)
    }

    fn gemv(&self, g: &Gemv<'_>, y: &mut [f32]) -> Result<(), String> {
        g.validate()?;
        if y.len() < g.n_out {
            return Err(format!("{}: y короче, чем n_out", g.name));
        }
        if !self.supports(g.dtype) {
            return Err(format!(
                "{}: формат {} не поддержан — читаем: {}",
                g.name,
                g.dtype.name(),
                fulcrum_kernels::quant::supported_list()
            ));
        }

        let workers = self.workers(g.n_out);
        if workers == 1 || g.n_out * g.row_bytes < PARALLEL_MIN_BYTES {
            return rows_dot(g, &mut y[..g.n_out], 0);
        }

        // Делим строки, а не сумму внутри строки: арифметика каждой строки
        // остаётся прежней, поэтому результат бит-в-бит равен однопоточному
        // (тест `threads_do_not_change_numbers`). Потоки берём из общего пула:
        // `thread::spawn` на каждый вызов на MoE-модели стоил бы дороже работы.
        let per = g.n_out.div_ceil(workers);
        let rows = g.rows.as_ptr() as usize;
        let x = g.x.as_ptr() as usize;
        let x_len = g.in_dim();
        let y_addr = y.as_mut_ptr() as usize;
        let (row_bytes, dtype) = (g.row_bytes, g.dtype);
        let errs: ErrSlot = Default::default();
        let mut batch: Vec<crate::pool::Job> = Vec::with_capacity(workers);
        let mut first = 0usize;
        while first < g.n_out {
            let n = per.min(g.n_out - first);
            let slot = std::sync::Arc::clone(&errs);
            batch.push(Box::new(move || {
                // SAFETY: задания берут непересекающиеся диапазоны строк `y`,
                // `x` общий только на чтение, всё живёт до возврата пула.
                let r = unsafe {
                    rows_dot_ptr(
                        rows as *const u8,
                        row_bytes,
                        dtype,
                        x as *const f32,
                        x_len,
                        (y_addr as *mut f32).add(first),
                        n,
                        first,
                    )
                };
                if let Err(e) = r {
                    note_err(&slot, first, e);
                }
            }));
            first += n;
        }
        crate::pool::global().run(batch);
        // Ошибку забираем отдельным оператором: `match` на временной защите
        // мьютекса продлевал бы заимствование до конца блока (E0597).
        let failed = errs.lock().unwrap_or_else(|p| p.into_inner()).take();
        match failed {
            Some((_, e)) => Err(format!("{}: {e}", g.name)),
            None => Ok(()),
        }
    }

    fn threads(&self) -> usize {
        self.threads
    }

    /// Пакет GEMV: делим **задания**, а не строки внутри задания.
    ///
    /// Зачем: на MoE-слое за токен ~960 матриц по 0.5–1 МБ (gate/up/down
    /// каждого эксперта). Дефолтная реализация звала `gemv` по очереди, а тот
    /// на каждый вызов создавал потоки — это десятки микросекунд на матрицу,
    /// то есть десятки миллисекунд на токен чисто на `std::thread::spawn`.
    /// Здесь одно задание пула на группу матриц: потоков столько же, а побудка
    /// дешевле создания.
    fn gemv_many(&self, jobs: &mut [GemvJob<'_>]) -> Result<(), String> {
        for j in jobs.iter() {
            j.g.validate()?;
            if j.y.len() < j.g.n_out {
                return Err(format!("{}: y короче, чем n_out", j.g.name));
            }
            if !self.supports(j.g.dtype) {
                return Err(format!(
                    "{}: формат {} не поддержан — читаем: {}",
                    j.g.name,
                    j.g.dtype.name(),
                    fulcrum_kernels::quant::supported_list()
                ));
            }
        }
        let workers = self.workers(jobs.len());
        let total: usize = jobs.iter().map(|j| j.g.n_out * j.g.row_bytes).sum();
        if workers == 1 || total < PARALLEL_MIN_BYTES {
            for j in jobs.iter_mut() {
                let n = j.g.n_out;
                rows_dot(&j.g, &mut j.y[..n], 0)?;
            }
            return Ok(());
        }

        // Описание работы — простые числа и адреса, чтобы задание пула было
        // `'static`; сами срезы живут до возврата `run`.
        #[derive(Clone, Copy)]
        struct Task {
            idx: usize,
            rows: usize,
            row_bytes: usize,
            dtype: DType,
            x: usize,
            x_len: usize,
            y: usize,
            n_out: usize,
        }
        let tasks: Vec<Task> = jobs
            .iter_mut()
            .enumerate()
            .map(|(idx, j)| Task {
                idx,
                rows: j.g.rows.as_ptr() as usize,
                row_bytes: j.g.row_bytes,
                dtype: j.g.dtype,
                x: j.g.x.as_ptr() as usize,
                x_len: j.g.in_dim(),
                y: j.y.as_mut_ptr() as usize,
                n_out: j.g.n_out,
            })
            .collect();
        let tasks = std::sync::Arc::new(tasks);
        let errs: ErrSlot = Default::default();
        let per = tasks.len().div_ceil(workers);
        let mut batch: Vec<crate::pool::Job> = Vec::with_capacity(workers);
        let mut start = 0usize;
        while start < tasks.len() {
            let end = (start + per).min(tasks.len());
            let t = std::sync::Arc::clone(&tasks);
            let slot = std::sync::Arc::clone(&errs);
            batch.push(Box::new(move || {
                for k in start..end {
                    let task = &t[k];
                    // SAFETY: у каждого задания свой `y` (проверено выше), `x`
                    // общий только на чтение.
                    let r = unsafe {
                        rows_dot_ptr(
                            task.rows as *const u8,
                            task.row_bytes,
                            task.dtype,
                            task.x as *const f32,
                            task.x_len,
                            task.y as *mut f32,
                            task.n_out,
                            0,
                        )
                    };
                    if let Err(e) = r {
                        note_err(&slot, task.idx, e);
                        return;
                    }
                }
            }));
            start = end;
        }
        crate::pool::global().run(batch);
        let failed = errs.lock().unwrap_or_else(|p| p.into_inner()).take();
        match failed {
            Some((idx, e)) => Err(format!("{}: {e}", jobs[idx].g.name)),
            None => Ok(()),
        }
    }
}

/// GEMV для строк `first..first+y.len()` — общее тело однопоточного и
/// многопоточного пути, поэтому они не могут разойтись в числах.
///
/// Считает `fulcrum_kernels::simd`: на x86_64 с AVX2 ниббл-коды раскрываются
/// прямо в регистры и идут в `vfmadd`, без промежуточного f32-буфера на строку.
/// Выключается `FULCRUM_SIMD=0` (тогда — прежний скалярный путь, тот же ответ
/// с точностью до порядка суммирования внутри строки).
fn rows_dot(g: &Gemv<'_>, y: &mut [f32], first: usize) -> Result<(), String> {
    // SAFETY: `y` — свой диапазон строк, `g.rows` покрывает `n_out` строк
    // (проверено `Gemv::validate`), `g.x` длиной `in_dim()`.
    unsafe {
        rows_dot_ptr(
            g.rows.as_ptr(),
            g.row_bytes,
            g.dtype,
            g.x.as_ptr(),
            g.in_dim(),
            y.as_mut_ptr(),
            y.len(),
            first,
        )
    }
}

/// То же тело, но по указателям: так задание пула остаётся `'static`, а
/// непересечение диапазонов гарантирует вызывающий (см. `Pool::run`).
///
/// # Safety
///
/// `rows` покрывает `first + n` строк по `row_bytes`; `x` — `x_len` значений;
/// `y` — `n` значений, не пересекающихся с другими заданиями того же вызова;
/// всё это живёт до возврата `Pool::run`.
unsafe fn rows_dot_ptr(
    rows: *const u8,
    row_bytes: usize,
    dtype: DType,
    x: *const f32,
    x_len: usize,
    y: *mut f32,
    n: usize,
    first: usize,
) -> Result<(), String> {
    let x = std::slice::from_raw_parts(x, x_len);
    for j in 0..n {
        let r = first + j;
        let row = std::slice::from_raw_parts(rows.add(r * row_bytes), row_bytes);
        let v = fulcrum_kernels::simd::dot_row(dtype, row, x)
            .map_err(|e| format!("строка {r}: {e}"))?;
        *y.add(j) = v;
    }
    Ok(())
}

/// Порог, ниже которого пул не будим: на матрицу в 8 строк накладные расходы
/// на побудку потоков больше самой работы.
const PARALLEL_MIN_BYTES: usize = 64 * 1024;

/// Общий сбор ошибок из заданий пула: первая ошибка важнее остальных.
type ErrSlot = std::sync::Arc<std::sync::Mutex<Option<(usize, String)>>>;

fn note_err(slot: &ErrSlot, idx: usize, e: String) {
    let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
    if guard.is_none() {
        *guard = Some((idx, e));
    }
}

/// Умеем ли деквантовать этот формат (одно место правды для всех бэкендов).
///
/// GPU-путь использует ту же функцию: пока ядро декванта не написано, веса
/// деквантуются на CPU и уезжают в VRAM уже плотными (`docs/HIP.md` §7).
pub fn dequant_supported(dtype: DType) -> bool {
    fulcrum_kernels::quant::supported(dtype as u32)
}

/// Какие форматы весов движок читает — одной строкой для подсказок и логов.
pub fn supported_formats() -> String {
    fulcrum_kernels::quant::supported_list()
}

/// Деквант одной строки (или её куска по 256 значений) в f32.
///
/// Используется и CPU-бэкендом, и загрузкой эмбеддингов/норм.
pub(crate) fn dequant_row(dtype: DType, row: &[u8], y: &mut [f32]) -> Result<(), String> {
    fulcrum_kernels::quant::dequant_row_by_id(dtype as u32, row, y)
        .map_err(|e| format!("формат {}: {e}", dtype.name()))
}


#[cfg(test)]
mod tests {
    use super::*;

    fn gemv<'a>(rows: &'a [u8], dtype: DType, n_out: usize, row_bytes: usize, x: &'a [f32]) -> Gemv<'a> {
        Gemv { name: "w", dtype, rows, row_bytes, n_out, x }
    }

    #[test]
    fn cpu_backend_gemv_f32_matches_manual() {
        let w: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = [1.0f32, 1.0, 2.0];
        let mut y = [0f32; 2];
        CpuBackend::default()
            .gemv(&gemv(&bytes, DType::F32, 2, 12, &x), &mut y)
            .unwrap();
        // [1,2,3]·[1,1,2] = 9; [4,5,6]·[1,1,2] = 21
        assert_eq!(y, [9.0, 21.0]);
    }

    #[test]
    fn cpu_backend_rejects_bad_layout() {
        let bytes = vec![0u8; 10];
        let x = [1.0f32, 2.0];
        let mut y = [0f32; 2];
        let err = CpuBackend::default()
            .gemv(&gemv(&bytes, DType::F32, 2, 12, &x), &mut y)
            .unwrap_err();
        assert!(err.contains("строки весят"), "{err}");

        // формат, которого мы не умеем (IQ2_XS), обязан отвергаться с текстом
        let err = CpuBackend::default()
            .gemv(&gemv(&bytes, DType::IQ2_XS, 1, 10, &x), &mut y)
            .unwrap_err();
        assert!(err.contains("не поддержан"), "{err}");
    }

    #[test]
    fn supports_matches_dequant_capabilities() {
        // «любые кванты»: все ходовые форматы GGUF, кроме IQ-кодбуков
        for dt in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q8_0,
            DType::Q2_K,
            DType::Q3_K,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
            DType::Q8_K,
            DType::IQ2_XXS,
        ] {
            assert!(CpuBackend::default().supports(dt), "{}", dt.name());
        }
        for dt in [DType::IQ2_XS, DType::IQ3_XXS, DType::Q8_1] {
            assert!(!CpuBackend::default().supports(dt), "{}", dt.name());
        }
        assert_eq!(CpuBackend::default().name(), "cpu");
        assert!(!CpuBackend::default().is_gpu());
    }
}
