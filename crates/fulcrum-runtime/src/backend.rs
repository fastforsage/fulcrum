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

use fulcrum_kernels::quant::QK_K;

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

/// CPU-эталон: скалярный деквант строки + dot, ровно тот же порядок операций,
/// что был до появления `trait Backend` (это важно: числа не должны меняться).
///
/// `threads > 1` делит **строки** матрицы между потоками. Каждая строка
/// по-прежнему считается одним и тем же скалярным циклом `i = 0..n`, поэтому
/// результат **бит-в-бит** совпадает с однопоточным — в отличие от SIMD, где
/// меняется порядок суммирования.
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
        if workers == 1 {
            return rows_dot(g, &mut y[..g.n_out], 0);
        }

        // Делим строки, а не сумму внутри строки: арифметика каждой строки
        // остаётся прежней, поэтому результат бит-в-бит равен однопоточному
        // (тест `threads_do_not_change_numbers`).
        let per = g.n_out.div_ceil(workers);
        std::thread::scope(|scope| -> Result<(), String> {
            let mut handles = Vec::with_capacity(workers);
            for (chunk_i, chunk) in y[..g.n_out].chunks_mut(per).enumerate() {
                let first = chunk_i * per;
                handles.push(scope.spawn(move || rows_dot(g, chunk, first)));
            }
            let mut first_err: Option<String> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        first_err.get_or_insert(e);
                    }
                    Err(_) => {
                        first_err.get_or_insert_with(|| "поток GEMV упал (panic)".to_string());
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        })
    }

    fn threads(&self) -> usize {
        self.threads
    }
}

/// Скалярный GEMV для строк `first..first+y.len()` — общее тело однопоточного и
/// многопоточного пути, поэтому они не могут разойтись в числах.
fn rows_dot(g: &Gemv<'_>, y: &mut [f32], first: usize) -> Result<(), String> {
    let d = g.in_dim();
    let mut buf = vec![0f32; d.max(QK_K)];
    for (j, out) in y.iter_mut().enumerate() {
        let r = first + j;
        let start = r * g.row_bytes;
        let row = &g.rows[start..start + g.row_bytes];
        let vals = &mut buf[..d];
        dequant_row(g.dtype, row, vals).map_err(|e| format!("{}: строка {r}: {e}", g.name))?;
        let mut acc = 0f32;
        for i in 0..d {
            acc += vals[i] * g.x[i];
        }
        *out = acc;
    }
    Ok(())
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
