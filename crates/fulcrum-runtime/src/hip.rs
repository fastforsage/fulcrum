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

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fulcrum_gguf::DType;
use fulcrum_hip::rocblas::Rocblas;
use fulcrum_hip::{Buffer, DeviceInfo, Hip, HipStream, Kernel, Module, PinnedHost};

use crate::backend::{dequant_row, dequant_supported, Backend, Gemv, GemvJob};

/// Ядро в HSACO и размер блока (кратен волне gfx906: 64).
pub const KERNEL_NAME: &str = "gemv_f32";
/// Ядро для квантованных весов (тот же модуль, другое имя).
pub const KERNEL_QUANT: &str = "gemv_quant";
/// То же ядро, но `x` сначала кладётся в LDS: глобальных чтений `x` в 7 раз
/// больше, чем весов, и все они шли в L2 (см. комментарий в `gemv_f32.hip`).
pub const KERNEL_QUANT_LDS: &str = "gemv_quant_lds";
/// Пакет матриц одним запуском: QKV, gate/up всех экспертов, down.
pub const KERNEL_QUANT_SET: &str = "gemv_quant_set";
/// Тот же пакет с `x` из глобальной памяти (широкие матрицы, `FULCRUM_GEMV_LDS=0`).
pub const KERNEL_QUANT_SET_G: &str = "gemv_quant_set_g";
/// Квантованные веса × q8_1 через `dp4a`: веса и активация целые.
///
/// Одно ядро на все форматы (`dtype` приходит аргументом), потому что раскладка
/// лейнов у Q4_K/Q5_K/Q6_K/IQ4_XS одна и та же — см. `quant_i8_row_dot`.
pub const KERNEL_I8: &str = "gemv_quant_i8";
/// То же, пачкой матриц.
pub const KERNEL_I8_SET: &str = "gemv_quant_i8_set";
/// Внимание одного токена по KV-кэшу в VRAM.
pub const KERNEL_ATTN: &str = "attn_decode";
/// Сколько значений на лейн держит `attn_decode` (dh ≤ 4·волна = 256).
pub const ATTN_MAX_HEAD_DIM: usize = 256;
/// Сколько матриц влезает в один запуск (совпадает с `MAX_SET` в ядре).
pub const MAX_SET: usize = 16;

/// Аргументы `gemv_quant_set` — раскладка обязана совпадать с `struct QuantSet`
/// из `gemv_f32.hip` байт-в-байт: три массива указателей, `n_out` и накопительные
/// номера блоков.
#[repr(C)]
#[derive(Default)]
struct SetArgs {
    w: [*mut std::ffi::c_void; MAX_SET],
    x: [*mut std::ffi::c_void; MAX_SET],
    y: [*mut std::ffi::c_void; MAX_SET],
    n_out: [i32; MAX_SET],
    first_block: [i32; MAX_SET + 1],
}
/// Сколько байт LDS разрешено занять под `x` (у gfx906 64 КБ на CU, и на блок
/// их жалко целиком: при 32 КБ на CU остаётся два блока, то есть 8 волн).
pub const LDS_CAP: usize = 32 << 10;
/// Потоков в блоке: 4 волны по 64. Одна волна ведёт одну строку матрицы,
/// поэтому блок закрывает 4 строки за запуск.
pub const BLOCK: u32 = 256;
/// Размер волны gfx906 (Vega 20, GCN 5.1). Это свойство GFX9, а не настройка:
/// на RDNA (gfx10+) волна 32, и ядро там нужно портировать — `.hip` падает с
/// `#error` при сборке под волну 32, а не считает тихо неверно.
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
    /// Метка последнего обращения. Монотонно растёт на каждом `get`: сравнение
    /// двух чисел даёт «давность» без обхода очереди.
    tick: u64,
    /// Сколько раз матрицу спрашивали. У MoE роутер выбирает экспертов
    /// неравномерно, и «горячие» должны оставаться в VRAM: чисто LRU при
    /// бюджете меньше рабочего набора каждый токен выбивает всех подряд
    /// (классическое прокручивание цикла), и попадания падают до нуля.
    freq: u32,
    /// Матрица читается **каждый** токен (плотная часть графа: внимание,
    /// роутеры, общий эксперт, голова, эмбеддинги) — её нельзя вытеснять.
    ///
    /// Без этого флага LFU честно вытесняет «редчайшую» матрицу, а ею
    /// оказывается та, что понадобится в следующем же слое: при рабочем
    /// наборе больше бюджета попадания падают до нуля, `f` → 0.8, и токен
    /// стоит 200 мс вместо 12. Плотная часть — это ~0.9 ГБ из 23.7 ГБ, она
    /// влезает в любой бюджет, а на токен даёт 65% активных байт.
    pinned: bool,
}

/// Быстрый транспорт «хост ↔ устройство».
///
/// Зачем отдельный тип: раньше на каждый GEMV приходилось по два постраничных
/// `hipMemcpy` (~20 мкс шт. на 8–32 КБ) и `hipDeviceSynchronize`. На модели, где
/// за токен 1300 матриц, это 50 мс на токен только на обмен мелкими векторами —
/// и ещё по ~1.1 мс на каждую подгруженную матрицу (740 МБ/с вместо 6 ГБ/с).
///
/// Здесь:
/// * `x`/`y` лежат в закреплённой (page-locked) памяти — копии идут DMA-ом;
/// * веса грузятся кусками через закреплённый буфер `w`;
/// * всё это в одном потоке: `копия x → ядро → копия y` и **одна**
///   `hipStreamSynchronize` на GEMV.
/// KV-кэш слоёв полного внимания в VRAM: `[ctx][kv_dim]` f32 на слой, плюс
/// буферы под `q` и `y` одного шага внимания.
///
/// f32, а не q8_0: сюда приезжает ровно одна строка за токен (килобайты), а
/// читается кэш на скорости HBM — при ctx 4К это десятки микросекунд. Сначала
/// надо убедиться замерами, что внимание вообще ушло с хоста, и только потом
/// сжимать кэш: ошибка в раскладке q8_0 испортила бы текст тихо.
struct KvDev {
    k: Vec<Buffer>,
    v: Vec<Buffer>,
    kv_dim: usize,
    ctx: usize,
    qslot: Slot,
    yslot: Slot,
    /// Сколько байт кэш занимает в VRAM (это вычтено из бюджета кэша весов).
    bytes: usize,
}

struct Transport {
    stream: HipStream,
    /// Закреплённый буфер под `x` (растёт по мере надобности).
    x: PinnedHost,
    /// Закреплённый буфер под `y`.
    y: PinnedHost,
    /// Закреплённый буфер под загрузку весов (один кусок матрицы).
    w: PinnedHost,
    /// Сколько байт загрузки весов прошло через `x`/`y`/`w` (для лога).
    pinned_bytes: usize,
}

impl Transport {
    /// Открыть транспорт, если HIP умеет закреплённую память и асинхронные копии.
    fn open(hip: &Hip) -> Option<Transport> {
        if !hip.fast_transport() {
            return None;
        }
        let stream = hip.stream().ok()?;
        Some(Transport {
            stream,
            x: hip.pinned(64 << 10).ok()?,
            y: hip.pinned(1 << 20).ok()?,
            w: hip.pinned(16 << 20).ok()?,
            pinned_bytes: 0,
        })
    }

    /// Загрузить матрицу на устройство: кусками из закреплённого буфера.
    fn upload(&mut self, dst: &Buffer, data: &[u8], hip: &Hip) -> Result<(), String> {
        let chunk = self.w.len().max(1);
        for (i, part) in data.chunks(chunk).enumerate() {
            self.w.as_mut_slice()[..part.len()].copy_from_slice(part);
            hip.copy_h2d_at(dst, i * chunk, &self.w.as_slice()[..part.len()], &self.stream)
                .map_err(|e| e.to_string())?;
            // Буфер один: следующий кусок затирает его, поэтому ждём копию.
            self.stream.sync().map_err(|e| e.to_string())?;
        }
        self.pinned_bytes += data.len();
        Ok(())
    }

    /// Убедиться, что закреплённый буфер не меньше `bytes` (перевыделяем с запасом).
    fn ensure(slot: &mut PinnedHost, bytes: usize, hip: &Hip) -> Result<(), String> {
        if slot.len() >= bytes {
            return Ok(());
        }
        let want = bytes.next_power_of_two().max(64 << 10);
        *slot = hip.pinned(want).map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// Состояние VRAM под один бэкенд.
struct Cache {
    /// Плотные f32-матрицы в VRAM. Давность и частота лежат в самих записях —
    /// см. [`Entry::tick`].
    ///
    /// Раньше рядом жили `VecDeque<Key> order` и `HashMap<Key, u32> freq`, и
    /// `get` делал `order.retain(|k| k != key)`. На 35B-модели в бюджет
    /// 12.8 ГиБ влезает ~16 тысяч матриц, то есть одно попадание стоило
    /// 16 тысяч сравнений, а GEMV за токен — 1311. Второй раз это же место
    /// платило за сортировку 16 тысяч кандидатов на каждом вытеснении (их
    /// сотни за токен). В профиле это выглядело как «загрузка весов 170 мс»,
    /// хотя по PCIe ехало всего 186 МБ (19 мс при 10 ГБ/с).
    weights: HashMap<Key, Entry>,
    /// Счётчик обращений: `tick` каждой записи — его значение в момент
    /// последнего `get`. Растёт монотонно, сравнение чисел = сравнение давности.
    clock: u64,
    used: usize,
    budget: usize,
    /// Сколько байт занято закреплёнными (невытесняемыми) матрицами.
    pinned_bytes: usize,
    /// Матрицы, не влезшие в бюджет: один переиспользуемый буфер.
    staging: Option<(usize, Arc<Buffer>)>,
    /// Слоты `x` и `y` (размеры меняются только при смене слоя).
    x: Slot,
    y: Slot,
    /// Слоты под пакет GEMV: своя пара на каждую матрицу пакета.
    xs: Vec<Slot>,
    ys: Vec<Slot>,
    /// Свободные буферы устройства по размеру: на MoE-модели матрицы одного
    /// тензора одинаковы, поэтому `hipMalloc`/`hipFree` на каждом вытеснении
    /// (а это десятки раз за токен) — чистая потеря времени.
    pool: HashMap<usize, Vec<Buffer>>,
    /// Сколько байт держим в пуле (чтобы он не съел бюджет).
    pooled: usize,
    /// Быстрый транспорт; `None` — HIP без закреплённой памяти (старый путь).
    tp: Option<Transport>,
    /// Хост-буфер для декванта (чтобы не выделять десятки МБ на каждый токен).
    scratch: Vec<f32>,
}

/// Слот обмена фиксированного назначения (`x` или `y`) для одного потока.
///
/// Буфер отдаётся **по владению** на время GEMV и возвращается обратно: так на
/// горячем пути нет ни аллокаций, ни борьбы заимствований с остальными полями
/// кэша (`tp`, `pool`, счётчики).
#[derive(Default)]
struct Slot {
    buf: Option<Buffer>,
}

impl Slot {
    /// Взять буфер размером не меньше `size` (растёт один раз, дальше переиспользуется).
    fn take(&mut self, size: usize, hip: &Hip) -> Result<Buffer, String> {
        match self.buf.take() {
            Some(b) if b.len() >= size => Ok(b),
            _ => hip.alloc(size).map_err(|e| e.to_string()),
        }
    }

    /// Вернуть буфер: держим самый большой — он точно понадобится снова.
    fn put(&mut self, buf: Buffer) {
        if self.buf.as_ref().map_or(true, |cur| buf.len() > cur.len()) {
            self.buf = Some(buf);
        }
    }
}

impl Cache {
    fn new(budget: usize) -> Cache {
        Cache {
            weights: HashMap::new(),
            clock: 0,
            used: 0,
            budget,
            pinned_bytes: 0,
            staging: None,
            x: Slot::default(),
            y: Slot::default(),
            xs: Vec::new(),
            ys: Vec::new(),
            pool: HashMap::new(),
            pooled: 0,
            tp: None,
            scratch: Vec::new(),
        }
    }

    /// Взять буфер устройства: из пула того же размера или новый.
    fn take_buf(&mut self, bytes: usize, hip: &Hip) -> Result<Buffer, String> {
        if let Some(v) = self.pool.get_mut(&bytes) {
            if let Some(buf) = v.pop() {
                self.pooled -= bytes;
                return Ok(buf);
            }
        }
        hip.alloc(bytes).map_err(|e| e.to_string())
    }

    /// Вернуть буфер в пул (или отдать драйверу, если пул распух).
    fn give_buf(&mut self, buf: Buffer) {
        const POOL_CAP: usize = 2 << 30;
        let bytes = buf.len();
        if self.pooled + bytes > POOL_CAP {
            return;
        }
        // на каждый размер — не больше четырёх: хватает на «вытеснили и снова
        // понадобилось», а память не копится
        let slot = self.pool.entry(bytes).or_default();
        if slot.len() < 4 {
            self.pooled += bytes;
            slot.push(buf);
        }
    }

    /// Загрузить данные матрицы в буфер устройства (быстрым путём, если есть).
    fn upload(&mut self, dst: &Buffer, data: &[u8], hip: &Hip) -> Result<(), String> {
        match self.tp.as_mut() {
            Some(tp) => tp.upload(dst, data, hip),
            None => hip.copy_h2d(dst, data).map_err(|e| e.to_string()),
        }
    }

    /// Взять матрицу из кэша (и отметить её как «свежую»).
    ///
    /// O(1): две записи в найденную запись, без обхода остальных матриц. Это
    /// горячий путь — 1311 вызовов на токен у 35B-модели.
    fn get(&mut self, key: &Key) -> Option<Arc<Buffer>> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        let e = self.weights.get_mut(key)?;
        e.tick = tick;
        e.freq = e.freq.saturating_add(1);
        Some(Arc::clone(&e.buf))
    }

    /// Вытеснить самые давние матрицы, пока не освободится `bytes`.
    ///
    /// Освободившиеся буферы уходят в пул, а не в `hipFree`: на MoE-модели
    /// вытеснение случается десятки раз за токен, и аллокация на горячем пути
    /// стоила дороже самого ядра.
    fn evict_for(&mut self, bytes: usize) {
        // Один проход по кэшу на пачку жертв вместо «собрать всех кандидатов и
        // отсортировать». Свобождается обычно 1–2 матрицы, а проход по 16
        // тысячам записей дешевле сортировки в разы (см. `worst_batch`).
        let mut left = self.used.saturating_add(bytes).saturating_sub(self.budget);
        while left > 0 {
            let victims = worst_batch(
                self.weights
                    .iter()
                    .map(|(k, e)| (e.freq, e.tick, *k, e.bytes, e.pinned)),
                BATCH,
            );
            if victims.is_empty() {
                break;
            }
            for (key, size) in victims {
                if let Some(e) = self.weights.remove(&key) {
                    self.used -= e.bytes;
                    if e.pinned {
                        self.pinned_bytes = self.pinned_bytes.saturating_sub(e.bytes);
                    }
                    let _ = size;
                    left = left.saturating_sub(e.bytes);
                    if let Ok(buf) = Arc::try_unwrap(e.buf) {
                        self.give_buf(buf);
                    }
                }
            }
        }
    }

    /// Сколько байт можно закрепить под «горячие» матрицы.
    ///
    /// Половина бюджета: плотная часть графа (0.9 ГБ у 35B-модели) всегда
    /// сильно меньше, а вторая половина должна остаться экспертам — иначе
    /// закрепление превращается в «вытеснять нечего» и освобождать место
    /// становится не из чего.
    fn pin_limit(&self) -> usize {
        self.budget / 2
    }

    /// Положить матрицу в VRAM: в кэш, если влезает, иначе в стейджинг-буфер
    /// (считать будет можно, но следующий токен снова пошлёт данные по PCIe).
    ///
    /// `hot` — матрица читается каждый токен, её нельзя вытеснять (см.
    /// [`is_hot`]). Если места под закреплённое уже нет, закрепление уступает:
    /// вытесняемая копия всё равно лучше потока по PCIe на каждом токене.
    fn place(
        &mut self,
        key: Key,
        bytes: usize,
        hip: &Hip,
        data: &[u8],
        hot: bool,
    ) -> Result<(Arc<Buffer>, bool), String> {
        debug_assert_eq!(bytes, data.len());
        if bytes <= self.budget {
            // Закрепляем, пока помещается в свою долю бюджета.
            let mut pin = hot && self.pinned_bytes.saturating_add(bytes) <= self.pin_limit();
            for _ in 0..2 {
                self.evict_for(bytes);
                if self.used + bytes <= self.budget {
                    let buf = self.take_buf(bytes, hip)?;
                    self.upload(&buf, data, hip)?;
                    let buf = Arc::new(buf);
                    self.used += bytes;
                    if pin {
                        self.pinned_bytes += bytes;
                    }
                    self.clock = self.clock.wrapping_add(1);
                    let tick = self.clock;
                    self.weights.insert(
                        key,
                        Entry { buf: Arc::clone(&buf), bytes, tick, freq: 1, pinned: pin },
                    );
                    return Ok((buf, true));
                }
                if !pin {
                    break;
                }
                // Место занято другими закреплёнными — уступаем: лучше
                // вытесняемая копия, чем поток по PCIe на каждом токене.
                pin = false;
            }
        }
        // Не влезло: счётчик покажет, что каждый токен снова платит за PCIe.
        let buf = self.staging(bytes, hip)?;
        self.upload(&buf, data, hip)?;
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
}

/// Сколько жертв ищем за один проход по кэшу.
///
/// Свобождается обычно 1–2 матрицы; пачка нужна, чтобы редкий случай «нужно
/// освободить много» не превращался в N проходов по всему кэшу.
const BATCH: usize = 8;

/// K самых «дешёвых» на выброс матриц за один проход: сначала самые редкие,
/// при равной частоте — самые давние (меньший `tick`).
///
/// Чистая функция (никакого HIP): вход — `(частота, давность, ключ, байты)`,
/// выход — ключи в порядке вытеснения, не больше `limit`. Внутри — вставка в
/// маленький отсортированный список, то есть O(n·limit) сравнений и ни одной
/// сортировки/аллокации на весь кэш. Прежняя версия собирала вектор из всех
/// кандидатов и сортировала его на каждом вытеснении: на 16 тысячах матриц это
/// 1–2 мс, а вытеснений на токен — сотни.
fn worst_batch(
    entries: impl Iterator<Item = (u32, u64, Key, usize, bool)>,
    limit: usize,
) -> Vec<(Key, usize)> {
    let limit = limit.max(1);
    let mut worst: Vec<(u32, u64, Key, usize, bool)> = Vec::with_capacity(limit);
    for cand in entries {
        // Закреплённое не вытесняется ни при каких обстоятельствах: именно
        // этого не хватало, когда `f` держался на 0.8 при запасе VRAM.
        if cand.4 {
            continue;
        }
        if worst.len() == limit {
            let last = worst[limit - 1];
            if (last.0, last.1) <= (cand.0, cand.1) {
                // хуже уже отобранных не станет — даже не ищем место
                continue;
            }
        }
        let mut pos = worst.len();
        while pos > 0 && (worst[pos - 1].0, worst[pos - 1].1) > (cand.0, cand.1) {
            pos -= 1;
        }
        worst.insert(pos, cand);
        if worst.len() > limit {
            worst.pop();
        }
    }
    worst.into_iter().map(|(_, _, key, bytes, _)| (key, bytes)).collect()
}

/// Читается ли матрица **каждый** токен.
///
/// Эксперты — «масса»: за слой роутер берёт 8 из 256, поэтому их и должен
/// вытеснять LFU (там же и попадания ищутся). Всё остальное в графе
/// qwen35moe читается на каждом токене: проекции внимания (`attn_*`,
/// `ssm_*`), роутеры (`ffn_gate_inp*`), общий эксперт (`ffn_*_shexp`),
/// голова (`output`), эмбеддинги (`token_embd`), MTP (`nextn.*`).
///
/// У плотных графов `_exps` не бывает вовсе — там закрепляется всё, что
/// вообще влезло, и это правильно: если модель помещается в VRAM целиком,
/// вытеснять нечего и `f` = 0.
fn is_hot(name: &str) -> bool {
    !name.ends_with("_exps.weight")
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
    /// Из них легли в стейджинг-буфер, а не в кэш (матрица больше бюджета).
    /// Это подмножество `loads`, а не отдельная категория.
    pub staging: u64,
    /// Байт, уехавших по PCIe при загрузке весов.
    pub upload_bytes: u64,
    /// Сколько байт весов всего прочитали GEMV (включая попадания в VRAM).
    ///
    /// Вместе с `upload_bytes` даёт `f` — долю весов, которая на токен
    /// приезжает с хоста. Это главная величина для скорости: при `f = 0.8`
    /// никакие оптимизации ядра уже не помогают.
    pub read_bytes: u64,
    /// Миллисекунды: деквант+загрузка весов, запуск ядра, обмен x/y.
    pub ms_upload: f64,
    /// Из `ms_upload` — только сами копии в VRAM. Разница с `ms_upload` — это
    /// поиск в кэше и обслуживание вытеснения; 170 мс/токен такой разницы
    /// означают не шину, а книжку учёта.
    pub ms_h2d: f64,
    pub ms_kernel: f64,
    pub ms_copy: f64,
    /// Сколько GEMV ушло в квантованное ядро (веса в VRAM те же байты, что в файле).
    pub quant_gemv: u64,
    /// Включён ли быстрый транспорт (закреплённая память + поток).
    pub fast: bool,
    /// Сколько GEMV посчитано LDS-ядром (x из LDS, а не из L2).
    pub lds_gemv: u64,
    /// Сколько раз матрицы сливались в один запуск и на сколько запусков меньше.
    pub set_calls: u64,
    pub launches_saved: u64,
    /// Сколько GEMV посчитано целочисленным ядром (Q4_K × q8_1, `dp4a`).
    pub int8_gemv: u64,
    /// Сколько плотных f32-GEMV отдано rocBLAS. Квантованные сюда не попадают
    /// никогда: у rocBLAS нет построчных шкал.
    pub rocblas_gemv: u64,
    /// rocBLAS вообще загружен. Отдельно от счётчика: «загружен и ни разу не
    /// позван» — это нормальное состояние квантованной модели, и о нём надо
    /// сказать в профиле, иначе выглядит, будто библиотека лежит рядом зря.
    pub rocblas_on: bool,
    /// Внимание одного токена на карте: сколько раз и сколько миллисекунд.
    pub attn_calls: u64,
    pub ms_attn: f64,
    /// KV-кэш в VRAM (байты).
    pub kv_bytes: usize,
    /// Сколько весов закреплено в VRAM (не вытесняется никогда) и сколько
    /// всего разрешено закрепить.
    pub pinned_bytes: usize,
    pub pin_limit: usize,
}

impl Stats {
    /// Человеческая строка для лога и страницы: видно, где время.
    pub fn line(&self) -> String {
        let mut out = format!(
            "gemv {} · кэш {} попаданий / {} загрузок ({:.0} МБ по PCIe) · \
             загрузка весов {:.0} мс (копии {:.0} мс), ядро {:.0} мс, обмен x/y {:.0} мс",
            self.gemv,
            self.hits,
            self.loads,
            self.upload_bytes as f64 / (1024.0 * 1024.0),
            self.ms_upload,
            self.ms_h2d,
            self.ms_kernel,
            self.ms_copy
        );
        // Попадания и `f`: без них «5 ток/с» не отличить от «ядро медленное».
        // `staging` — подмножество `loads`, поэтому в знаменателе его нет.
        let calls = self.hits + self.loads;
        if calls > 0 {
            let hit = self.hits as f64 * 100.0 / calls as f64;
            let f = self.upload_bytes as f64 / self.read_bytes.max(1) as f64;
            out.push_str(&format!(
                " · попаданий {hit:.0}% · с хоста {:.2} ГБ из {:.2} ГБ (f={f:.2})",
                self.upload_bytes as f64 / (1u64 << 30) as f64,
                self.read_bytes as f64 / (1u64 << 30) as f64
            ));
        }
        if self.pinned_bytes > 0 {
            out.push_str(&format!(
                " · закреплено {:.0} МБ из {:.0} МБ под горячее (не вытесняется)",
                self.pinned_bytes as f64 / (1024.0 * 1024.0),
                self.pin_limit as f64 / (1024.0 * 1024.0)
            ));
        }
        if self.quant_gemv > 0 {
            out.push_str(&format!(
                " · квантованных GEMV {} (веса в VRAM без раздувания в f32)",
                self.quant_gemv
            ));
        }
        if self.lds_gemv > 0 {
            out.push_str(&format!(" · LDS-ядро {}", self.lds_gemv));
        }
        if self.set_calls > 0 {
            out.push_str(&format!(
                " · пакетов {} (−{} запусков)",
                self.set_calls, self.launches_saved
            ));
        }
        if self.kv_bytes > 0 {
            out.push_str(&format!(
                " · KV в VRAM {:.0} МБ",
                self.kv_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
        if self.attn_calls > 0 {
            out.push_str(&format!(
                " · внимание на карте {} вызовов ({:.1} мс)",
                self.attn_calls, self.ms_attn
            ));
        }
        if self.int8_gemv > 0 {
            out.push_str(&format!(
                " · int8-ядро {} (веса × q8_1, dp4a: Q4_K/Q5_K/Q6_K/IQ4_XS; \
                 FULCRUM_GEMV_INT8=0 — обратно на float)",
                self.int8_gemv
            ));
        }
        if self.rocblas_gemv > 0 {
            out.push_str(&format!(
                " · rocBLAS {} GEMV (плотные f32; FULCRUM_ROCBLAS=0 — обратно на своё ядро)",
                self.rocblas_gemv
            ));
        } else if self.rocblas_on {
            // Библиотека есть, но звать её не с чем: квантованные веса она не
            // умеет. Молчать об этом — значит оставлять вопрос «а rocBLAS-то
            // работает?» без ответа.
            out.push_str(
                " · rocBLAS загружен, но GEMV через него 0: все веса квантованы, \
                 таких ядер у rocBLAS нет",
            );
        }
        out.push_str(if self.fast {
            " · транспорт: pinned+stream (одна синхронизация на GEMV)"
        } else {
            " · транспорт: постраничный (нет hipHostMalloc/hipMemcpyAsync — медленный путь)"
        });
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
    /// Вариант с LDS. `None` — в .hsaco его нет (старая сборка ядра).
    kernel_quant_lds: Option<Kernel>,
    /// Пакетный вариант. `None` — ядро старое, пакет считается по очереди.
    kernel_quant_set: Option<Kernel>,
    /// Пакет без LDS (когда `x` не влезает или LDS выключен).
    kernel_quant_set_g: Option<Kernel>,
    /// Целочисленное ядро Q4_K × q8_1 (`dp4a`), поштучно и пачкой.
    kernel_i8: Option<Kernel>,
    kernel_i8_set: Option<Kernel>,
    /// Включён ли int8-путь активаций (`FULCRUM_GEMV_INT8`, по умолчанию да).
    int8: bool,
    /// Разрешить int8 и для форматов, которые на карте расходятся с float
    /// (`FULCRUM_GEMV_INT8_FORCE=1`): Q6_K и IQ4_XS.
    i8_force: bool,
    /// rocBLAS, если библиотека нашлась: считает плотные f32-GEMV. Блочно-
    /// квантованные веса он не умеет — у него нет построчных шкал, поэтому
    /// этот путь трогает только `!quant`.
    rocblas: Option<Rocblas>,
    /// Почему rocBLAS не используется (для профиля и `doctor`): «нет
    /// библиотеки», «выключен FULCRUM_ROCBLAS=0».
    rocblas_note: Option<String>,
    /// Ядро внимания одного токена.
    kernel_attn: Option<Kernel>,
    /// KV-кэш слоёв полного внимания в VRAM (`kv_init`).
    kv: Mutex<Option<KvDev>>,
    /// Брать ли LDS-вариант, когда он есть и `x` влезает в LDS.
    lds: bool,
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
        let kernel_quant_lds = module.kernel(KERNEL_QUANT_LDS).ok();
        let kernel_quant_set = module.kernel(KERNEL_QUANT_SET).ok();
        let kernel_quant_set_g = module.kernel(KERNEL_QUANT_SET_G).ok();
        let kernel_i8 = module.kernel(KERNEL_I8).ok();
        let kernel_i8_set = module.kernel(KERNEL_I8_SET).ok();
        let kernel_attn = module.kernel(KERNEL_ATTN).ok();
        // Выключатель для A/B на железе: FULCRUM_GEMV_LDS=0 → вариант через
        // глобальную память. Остальные значения — авто (LDS, если влезает).
        let lds = std::env::var("FULCRUM_GEMV_LDS")
            .map(|v| v != "0" && v != "false" && v != "no")
            .unwrap_or(true);
        // int8-активации (квантованные веса × q8_1 через dp4a). Включены, если
        // ядро есть: это и есть рабочий путь 35B-модели. `FULCRUM_GEMV_INT8=0`
        // возвращает float-ядро — для A/B и для проверки, что числа сходятся.
        let int8 = std::env::var("FULCRUM_GEMV_INT8")
            .map(|v| v != "0" && v != "false" && v != "no")
            .unwrap_or(true)
            && kernel_i8.is_some();
        // Q6_K и IQ4_XS в int8-ядро по умолчанию **не** идут: на живой
        // Radeon Pro VII `bench --quant all` показал у них 321 и 261 строку из
        // 4096 с расхождением до 7× и 4.5×, хотя на заглушке (g++) те же ядра
        // сходятся. Пока причина не найдена, честнее считать их float-ядром
        // (оно сверено с CPU), чем быстро и неверно. Этот флаг — чтобы
        // воспроизвести расхождение и чтобы тесты на заглушке видели int8.
        let i8_force = std::env::var("FULCRUM_GEMV_INT8_FORCE")
            .map(|v| v != "0" && v != "false" && v != "no")
            .unwrap_or(false);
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
        // Быстрый транспорт поднимаем, только если HIP умеет закреплённую
        // память и асинхронные копии; иначе — прежний постраничный путь.
        let transport = Transport::open(&hip);
        let fast = transport.is_some();
        // rocBLAS — необязательный ускоритель плотных f32-умножений. Выключатель
        // FULCRUM_ROCBLAS=0 нужен для A/B на железе: числа обязаны быть
        // сравнимыми, а не «стало лучше».
        let (rocblas, rocblas_note) = if std::env::var("FULCRUM_ROCBLAS")
            .map(|v| v == "0" || v == "false" || v == "no")
            .unwrap_or(false)
        {
            (None, Some("выключен FULCRUM_ROCBLAS=0".to_string()))
        } else {
            match Rocblas::load() {
                Ok(rb) => {
                    // Считать он должен в нашем потоке, иначе порядок
                    // «ядро → копия y» перестаёт быть тем, что видит хост.
                    if let Some(tp) = transport.as_ref() {
                        let _ = rb.set_stream(tp.stream.raw());
                    }
                    (Some(rb), None)
                }
                Err(e) => (None, Some(e)),
            }
        };
        let rocblas_on_flag = rocblas.is_some();
        let mut cache = Cache::new(budget);
        cache.tp = transport;
        Ok(HipBackend {
            hip,
            device,
            _module: module,
            kernel,
            kernel_quant,
            kernel_quant_lds,
            kernel_quant_set,
            kernel_quant_set_g,
            kernel_i8,
            kernel_i8_set,
            kernel_attn,
            kv: Mutex::new(None),
            int8,
            i8_force,
            rocblas,
            rocblas_note,
            lds,
            cache: Mutex::new(cache),
            stats: Mutex::new(Stats {
                fast,
                rocblas_on: rocblas_on_flag,
                ..Stats::default()
            }),
        })
    }

    /// Включить/выключить LDS-вариант квантованного ядра (A/B на железе).
    ///
    /// Числа от этого не меняются — меняется только источник `x` (LDS против
    /// L2). Поэтому переключатель можно ставить по результату `fulcrum bench`.
    pub fn with_gemv_lds(mut self, on: bool) -> HipBackend {
        self.lds = on;
        self
    }

    /// int8-активации для Q4_K (`FULCRUM_GEMV_INT8=0` выключает их из окружения;
    /// здесь то же самое для тестов: сверка форматов идёт на float-пути, а
    /// int8 проверяется отдельно, со своим допуском).
    pub fn with_gemv_int8(mut self, on: bool) -> HipBackend {
        self.int8 = on && self.kernel_i8.is_some();
        self
    }

    /// Разрешить int8 и для Q6_K/IQ4_XS. Нужен тестам на заглушке (`dp4a`
    /// там считается переносимым кодом и сходится) — на карте эти два формата
    /// пока выключены, см. [`i8_formats`].
    pub fn with_gemv_int8_all_formats(mut self, on: bool) -> HipBackend {
        self.i8_force = on;
        self
    }

    /// Идёт ли этот формат в целочисленное ядро у этого бэкенда.
    fn i8_for(&self, dtype: DType) -> bool {
        self.int8 && i8_formats(dtype, self.i8_force)
    }

    /// Включить/выключить rocBLAS для A/B (`FULCRUM_ROCBLAS=0` делает то же из
    /// окружения). Выключение при отсутствии библиотеки — не ошибка.
    pub fn with_rocblas(mut self, on: bool) -> HipBackend {
        if on && self.rocblas.is_none() {
            match Rocblas::load() {
                Ok(rb) => {
                    if let Ok(c) = self.cache.lock() {
                        if let Some(tp) = c.tp.as_ref() {
                            let _ = rb.set_stream(tp.stream.raw());
                        }
                    }
                    self.rocblas = Some(rb);
                    self.rocblas_note = None;
                }
                Err(e) => self.rocblas_note = Some(e),
            }
        } else if !on {
            self.rocblas = None;
            self.rocblas_note = Some("выключен для A/B".to_string());
        }
        self.sync_rocblas_flag()
    }

    /// Флаг «rocBLAS загружен» в профиле должен совпадать с полем `rocblas`:
    /// иначе профиль говорит «ни разу не звали», а библиотеки нет вовсе.
    fn sync_rocblas_flag(mut self) -> HipBackend {
        if let Ok(mut st) = self.stats.lock() {
            st.rocblas_on = self.rocblas.is_some();
            if st.rocblas_on {
                st.rocblas_gemv = 0;
            }
        }
        self
    }

    /// Открыть конкретную библиотеку rocBLAS — тестам (заглушка) и сборкам,
    /// где путь известен, а soname не находится.
    pub fn with_rocblas_lib(mut self, path: &str) -> HipBackend {
        match Rocblas::load_lib(path) {
            Ok(rb) => {
                if let Ok(c) = self.cache.lock() {
                    if let Some(tp) = c.tp.as_ref() {
                        let _ = rb.set_stream(tp.stream.raw());
                    }
                }
                self.rocblas = Some(rb);
                self.rocblas_note = None;
            }
            Err(e) => {
                self.rocblas = None;
                self.rocblas_note = Some(e);
            }
        }
        self.sync_rocblas_flag()
    }

    /// Что с rocBLAS: `Some("rocBLAS 4.0.0 (librocblas.so.4)")` или причина отказа.
    pub fn rocblas_status(&self) -> String {
        match (&self.rocblas, &self.rocblas_note) {
            (Some(rb), _) => {
                let ver = rb.version().unwrap_or_else(|| "версия не сообщается".into());
                format!("rocBLAS {ver} ({})", rb.lib())
            }
            (None, Some(note)) => format!("rocBLAS нет: {note}"),
            (None, None) => "rocBLAS нет".to_string(),
        }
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
        let rocblas = match self.rocblas.as_ref() {
            Some(rb) => format!(
                ", rocBLAS {} (плотные f32)",
                rb.version().unwrap_or_else(|| "есть".into())
            ),
            None => String::new(),
        };
        format!(
            "{} ({}, {:.0} ГиБ VRAM, кэш весов {:.1} ГиБ), HIP {}{rocblas}",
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

    /// Общая часть обоих GEMV: загрузить веса, прогнать ядро, забрать `y`.
    ///
    /// `quant` — какие аргументы готовить (7 для `gemv_quant`, 5 для `gemv_f32`).
    /// `i8` — ядро ждёт упакованный q8_1 вместо `x` в f32.
    fn run_gemv(
        &self,
        kern: &Kernel,
        shared: u32,
        g: &Gemv<'_>,
        y: &mut [f32],
        quant: bool,
        i8: bool,
    ) -> Result<(), String> {
        let in_dim = g.in_dim();
        let key: Key = (g.rows.as_ptr() as usize, g.rows.len(), g.dtype as u32);
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| "кэш буферов отравлен".to_string())?;

        // ---- 1. веса в VRAM (или деквант на CPU для форматов без ядра)
        let t_load = Instant::now();
        let mut ms_h2d = 0.0;
        let (wbuf, cached, fresh) = match cache.get(&key) {
            Some(buf) => (buf, true, false),
            None => {
                let hot = is_hot(g.name);
                let placed = if quant {
                    cache.place(key, g.rows.len(), &self.hip, g.rows, hot)
                } else {
                    let mut scratch = std::mem::take(&mut cache.scratch);
                    let placed = match HipBackend::dense_prepare(g, in_dim, &mut scratch) {
                        Ok(None) => cache.place(key, g.rows.len(), &self.hip, g.rows, hot),
                        Ok(Some(n)) => {
                            let nb = n * 4;
                            cache.place(key, nb, &self.hip, as_bytes(&scratch[..n]), hot)
                        }
                        Err(e) => {
                            cache.scratch = scratch;
                            return Err(e);
                        }
                    };
                    cache.scratch = scratch;
                    placed
                };
                let (buf, cached) = placed?;
                ms_h2d = t_load.elapsed().as_secs_f64() * 1000.0;
                (buf, cached, true)
            }
        };
        let ms_load = t_load.elapsed().as_secs_f64() * 1000.0;

        // ---- 2. x на устройство, ядро, y обратно.
        //
        // Порядок важен для быстрого пути: копия x → запуск → копия y идут в
        // одном потоке, поэтому ждём один раз в конце, а не после каждого шага.
        // В int8-ядро `x` едет не как f32, а упакованным q8_1: вчетверо меньше
        // по PCIe и уже готовым к `dp4a`.
        let packed = if i8 { Some(pack_q8_1(g.x)) } else { None };
        let xb: &[u8] = match &packed {
            Some(p) => p,
            None => as_bytes(g.x),
        };
        let x_bytes = xb.len();
        let y_bytes = g.n_out * 4;
        let t_copy = Instant::now();
        let xbuf = cache.x.take(x_bytes, &self.hip)?;
        match cache.tp.as_mut() {
            Some(tp) => {
                let Transport { stream, x: px, .. } = tp;
                Transport::ensure(px, x_bytes, &self.hip)?;
                px.as_mut_slice()[..x_bytes].copy_from_slice(xb);
                self.hip
                    .copy_h2d_at(&xbuf, 0, &px.as_slice()[..x_bytes], stream)
                    .map_err(|e| e.to_string())?;
            }
            None => self.hip.copy_h2d(&xbuf, xb).map_err(|e| e.to_string())?,
        }
        let ybuf = cache.y.take(y_bytes, &self.hip)?;
        let ms_copy_in = t_copy.elapsed().as_secs_f64() * 1000.0;

        // Плотные f32-веса: `y = W·x` — это ровно `sgemv`, и rocBLAS считает
        // его лучше нашего ядра (на 4096×4096 — 27.2 ГБ/с у нас против сотен у
        // него). Квантованных весов это не касается: у rocBLAS нет построчных
        // шкал, там остаются наши ядра.
        let mut used_rocblas = false;
        if !quant {
            if let Some(rb) = self.rocblas.as_ref() {
                rb.sgemv(g.n_out, in_dim, wbuf.device_ptr(), xbuf.device_ptr(), ybuf.device_ptr())
                    .map_err(|e| format!("{}: {e}", g.name))?;
                used_rocblas = true;
            }
        }

        let grid = (g.n_out as u32).div_ceil(ROWS_PER_BLOCK);
        if !used_rocblas {
            let mut p_w = wbuf.device_ptr();
            let mut p_x = xbuf.device_ptr();
            let mut p_y = ybuf.device_ptr();
            let mut p_in = in_dim as i32;
            let mut p_out = g.n_out as i32;

            // У ядер по байтам файла (`gemv_quant`, `gemv_quant_lds`, `gemv_quant_i8`)
            // семь аргументов: формат и ширина строки. Пять — только у `gemv_f32`,
            // который ждёт плотные f32. Флаг `quant` решает, что делать с весами, и
            // он же задаёт число аргументов.
            if quant {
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
                match cache.tp.as_ref() {
                    Some(tp) => {
                        kern.launch_on(Some(&tp.stream), (grid, 1, 1), (BLOCK, 1, 1), shared, &mut params)
                    }
                    None => kern.launch((grid, 1, 1), (BLOCK, 1, 1), shared, &mut params),
                }
                .map_err(|e| format!("{}: {e}", g.name))?;
            } else {
                let mut params: [*mut std::ffi::c_void; 5] = [
                    &mut p_w as *mut _ as *mut _,
                    &mut p_x as *mut _ as *mut _,
                    &mut p_y as *mut _ as *mut _,
                    &mut p_in as *mut _ as *mut _,
                    &mut p_out as *mut _ as *mut _,
                ];
                match cache.tp.as_ref() {
                    Some(tp) => {
                        kern.launch_on(Some(&tp.stream), (grid, 1, 1), (BLOCK, 1, 1), shared, &mut params)
                    }
                    None => kern.launch((grid, 1, 1), (BLOCK, 1, 1), shared, &mut params),
                }
                .map_err(|e| format!("{}: {e}", g.name))?;
            }
        }

        // В быстром пути `launch` только ставит ядро в очередь: настоящая работа
        // GPU ждёт в `stream.sync()` ниже. Поэтому «ядро» считаем от запуска до
        // синхронизации — иначе профиль показывал бы 0 мс там, где 40 мс.

        // ---- 3. y обратно.
        let out = &mut y[..g.n_out];
        let ms_kernel;
        let ms_copy;
        let t_gpu = Instant::now();
        match cache.tp.as_mut() {
            Some(tp) => {
                let Transport { stream, y: py, .. } = tp;
                Transport::ensure(py, y_bytes, &self.hip)?;
                self.hip
                    .copy_d2h_async(&mut py.as_mut_slice()[..y_bytes], &ybuf, stream)
                    .map_err(|e| format!("{}: {e}", g.name))?;
                // Одна синхронизация на весь GEMV: ждём и ядро, и копию.
                stream.sync().map_err(|e| e.to_string())?;
                ms_kernel = t_gpu.elapsed().as_secs_f64() * 1000.0;
                let t_pull = Instant::now();
                // SAFETY: закреплённый буфер выровнен и содержит ровно `y_bytes`
                // байт, которые записала D2H-копия выше.
                let got: &[f32] = unsafe {
                    std::slice::from_raw_parts(py.as_slice().as_ptr() as *const f32, g.n_out)
                };
                out.copy_from_slice(got);
                ms_copy = ms_copy_in + t_pull.elapsed().as_secs_f64() * 1000.0;
            }
            None => {
                // Медленный путь: ядро в очереди по умолчанию, ждём его, затем
                // постраничная D2H (синхронная, как и раньше).
                self.hip.sync().map_err(|e| e.to_string())?;
                ms_kernel = t_gpu.elapsed().as_secs_f64() * 1000.0;
                let t_cp = Instant::now();
                self.hip
                    .copy_d2h(as_bytes_mut(out), &ybuf)
                    .map_err(|e| format!("{}: {e}", g.name))?;
                ms_copy = ms_copy_in + t_cp.elapsed().as_secs_f64() * 1000.0;
            }
        }

        cache.x.put(xbuf);
        cache.y.put(ybuf);

        if let Ok(mut st) = self.stats.lock() {
            st.gemv += 1;
            st.read_bytes += g.rows.len() as u64;
            // Попадание — это только `cache.get`. Загрузка, которая легла в
            // кэш, раньше считалась попаданием: в профиле выходило «99%
            // попаданий / 121 загрузка», и по такому счёту `f` врал.
            if fresh {
                st.loads += 1;
                st.ms_upload += ms_load;
                st.ms_h2d += ms_h2d;
                st.upload_bytes += wbuf.len() as u64;
                if !cached {
                    st.staging += 1;
                }
            } else {
                st.hits += 1;
            }
            st.ms_kernel += ms_kernel;
            st.ms_copy += ms_copy;
            if quant {
                st.quant_gemv += 1;
            }
            if i8 {
                st.int8_gemv += 1;
            } else if quant && shared > 0 {
                st.lds_gemv += 1;
            }
            if used_rocblas {
                st.rocblas_gemv += 1;
            }
        }
        Ok(())
    }
}

impl HipBackend {
    /// Пакет по очереди: то, что было до появления пакетного ядра.
    fn gemv_many_one_by_one(&self, jobs: &mut [GemvJob<'_>]) -> Result<(), String> {
        for j in jobs.iter_mut() {
            self.gemv(&j.g, j.y)?;
        }
        Ok(())
    }

    /// Пакет GEMV одним запуском: `gemv_quant_set`.
    ///
    /// Что даёт: на MoE-слое было `2·k + 1` запусков (gate/up каждого эксперта
    /// плюс down каждого), стало два — один на все gate/up (у них общий `x`) и
    /// один на все down (у каждого свой `x`). Синхронизация одна на пакет.
    /// `lds` — ядро само кладёт `x` в разделяемую память; `i8` — `x` упакован
    /// в q8_1 (int8-ядро). Оба флага влияют только на то, что именно уезжает
    /// в `x` и с каким `shared` запускается ядро.
    fn run_set(
        &self,
        kern: &Kernel,
        jobs: &mut [GemvJob<'_>],
        in_dim: usize,
        lds: bool,
        i8: bool,
    ) -> Result<(), String> {
        let n = jobs.len();
        let dtype = jobs[0].g.dtype;
        let row_bytes = jobs[0].g.row_bytes;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| "кэш буферов отравлен".to_string())?;

        // ---- 1. веса всех матриц пакета в VRAM
        let t_load = Instant::now();
        let mut wbufs: Vec<Arc<Buffer>> = Vec::with_capacity(n);
        let mut fresh = 0usize;
        let mut staged = 0usize;
        let mut hits = 0usize;
        let mut upload_bytes = 0usize;
        let mut read_bytes = 0usize;
        let mut ms_h2d = 0.0;
        for j in jobs.iter() {
            let g = &j.g;
            read_bytes += g.rows.len();
            let key: Key = (g.rows.as_ptr() as usize, g.rows.len(), g.dtype as u32);
            match cache.get(&key) {
                Some(buf) => {
                    hits += 1;
                    wbufs.push(buf);
                }
                None => {
                    let t_h2d = Instant::now();
                    let (buf, cached) =
                        cache.place(key, g.rows.len(), &self.hip, g.rows, is_hot(g.name))?;
                    ms_h2d += t_h2d.elapsed().as_secs_f64() * 1000.0;
                    fresh += 1;
                    if !cached {
                        staged += 1;
                    }
                    upload_bytes += buf.len();
                    wbufs.push(buf);
                }
            }
        }
        let ms_load = t_load.elapsed().as_secs_f64() * 1000.0;

        // ---- 2. `x` каждой матрицы на устройство (одинаковые x — один раз)
        let t_copy = Instant::now();
        let mut args = SetArgs::default();
        // Адрес `x` → указатель на устройстве: у QKV и у gate/up всех экспертов
        // `x` один и тот же, поэтому копия одна на пакет, а не по штуке.
        let mut sent: Vec<(*const f32, *mut std::ffi::c_void)> = Vec::new();
        let mut xkeep: Vec<(usize, Buffer)> = Vec::new();
        // Упакованные q8_1 живут до конца запуска: ядро читает их с карты.
        let mut packed_keep: Vec<Vec<u8>> = Vec::new();
        for (i, j) in jobs.iter().enumerate() {
            let g = &j.g;
            if let Some((_, ptr)) = sent.iter().find(|(p, _)| *p == g.x.as_ptr()) {
                args.x[i] = *ptr;
                continue;
            }
            let xb: &[u8] = if i8 {
                packed_keep.push(pack_q8_1(g.x));
                &packed_keep[packed_keep.len() - 1]
            } else {
                as_bytes(g.x)
            };
            // Слоты `x` переиспользуются по номеру внутри пакета: иначе они
            // копились бы по одному за запуск (а в слоте живёт видеопамять).
            let slot = xkeep.len();
            if cache.xs.len() <= slot {
                cache.xs.push(Slot::default());
            }
            let x_bytes = xb.len();
            let xbuf = cache.xs[slot].take(x_bytes, &self.hip)?;
            match cache.tp.as_mut() {
                Some(tp) => {
                    let Transport { stream, x: px, .. } = tp;
                    Transport::ensure(px, x_bytes, &self.hip)?;
                    px.as_mut_slice()[..x_bytes].copy_from_slice(xb);
                    self.hip
                        .copy_h2d_at(&xbuf, 0, &px.as_slice()[..x_bytes], stream)
                        .map_err(|e| e.to_string())?;
                }
                None => self.hip.copy_h2d(&xbuf, xb).map_err(|e| e.to_string())?,
            }
            args.x[i] = xbuf.device_ptr();
            sent.push((g.x.as_ptr(), xbuf.device_ptr()));
            xkeep.push((slot, xbuf));
        }

        // ---- 3. слоты `y`
        let mut ybufs: Vec<Buffer> = Vec::with_capacity(n);
        let mut y_bytes_total = 0usize;
        for (i, j) in jobs.iter().enumerate() {
            let y_bytes = j.g.n_out * 4;
            if cache.ys.len() <= i {
                cache.ys.push(Slot::default());
            }
            let ybuf = cache.ys[i].take(y_bytes, &self.hip)?;
            args.y[i] = ybuf.device_ptr();
            y_bytes_total += y_bytes;
            ybufs.push(ybuf);
        }
        let ms_copy_in = t_copy.elapsed().as_secs_f64() * 1000.0;

        // ---- 4. аргументы и один запуск
        let mut blocks = 0i32;
        for (i, j) in jobs.iter().enumerate() {
            args.w[i] = wbufs[i].device_ptr();
            args.n_out[i] = j.g.n_out as i32;
            args.first_block[i] = blocks;
            blocks += (j.g.n_out as u32).div_ceil(ROWS_PER_BLOCK) as i32;
        }
        args.first_block[n] = blocks;

        // ВАЖНО: аргумент-структура передаётся **по адресу самой структуры**.
        // Здесь раньше был адрес переменной-указателя, и ядро читало вместо
        // `QuantSet` стек вокруг неё: `n_in` приходил мусором (запись в LDS за
        // границей), а `s.w[m]` — нулём (падение GPU на адресе 0x0). Заглушка
        // HIP читала те же восемь байт и «соглашалась», поэтому тесты молчали.
        let p_set = &mut args as *mut SetArgs as *mut std::ffi::c_void;
        let mut p_nmat = n as i32;
        let mut p_in = in_dim as i32;
        let mut p_dtype = dtype as u32 as i32;
        let mut p_row = row_bytes as i32;
        let mut params: [*mut std::ffi::c_void; 5] = [
            p_set,
            &mut p_nmat as *mut _ as *mut _,
            &mut p_in as *mut _ as *mut _,
            &mut p_dtype as *mut _ as *mut _,
            &mut p_row as *mut _ as *mut _,
        ];
        let shared = if lds { (in_dim * 4) as u32 } else { 0 };
        let grid = (blocks.max(1) as u32, 1, 1);

        let ms_kernel;
        let ms_copy;
        match cache.tp.as_mut() {
            Some(tp) => {
                let Transport { stream, y: py, .. } = tp;
                kern.launch_on(Some(stream), grid, (BLOCK, 1, 1), shared, &mut params)
                    .map_err(|e| format!("пакет GEMV: {e}"))?;
                // Все `y` забираем одной пачкой: копии встают в очередь потока,
                // синхронизация — одна на пакет.
                Transport::ensure(py, y_bytes_total, &self.hip)?;
                let t_wait = Instant::now();
                let mut off = 0usize;
                for (i, j) in jobs.iter().enumerate() {
                    let y_bytes = j.g.n_out * 4;
                    let dst = &mut py.as_mut_slice()[off..off + y_bytes];
                    self.hip
                        .copy_d2h_async(dst, &ybufs[i], stream)
                        .map_err(|e| format!("{}: {e}", j.g.name))?;
                    off += y_bytes;
                }
                stream.sync().map_err(|e| e.to_string())?;
                ms_kernel = t_wait.elapsed().as_secs_f64() * 1000.0;
                let t_pull = Instant::now();
                let mut off = 0usize;
                for j in jobs.iter_mut() {
                    let n_out = j.g.n_out;
                    let y_bytes = n_out * 4;
                    // SAFETY: закреплённый буфер выровнен, `y_bytes` записала D2H выше.
                    let got: &[f32] = unsafe {
                        std::slice::from_raw_parts(
                            py.as_slice()[off..].as_ptr() as *const f32,
                            n_out,
                        )
                    };
                    j.y[..n_out].copy_from_slice(got);
                    off += y_bytes;
                }
                ms_copy = ms_copy_in + t_pull.elapsed().as_secs_f64() * 1000.0;
            }
            None => {
                let t_k = Instant::now();
                kern.launch(grid, (BLOCK, 1, 1), shared, &mut params)
                    .map_err(|e| format!("пакет GEMV: {e}"))?;
                self.hip.sync().map_err(|e| e.to_string())?;
                ms_kernel = t_k.elapsed().as_secs_f64() * 1000.0;
                let t_pull = Instant::now();
                for (i, j) in jobs.iter_mut().enumerate() {
                    let n_out = j.g.n_out;
                    self.hip
                        .copy_d2h(as_bytes_mut(&mut j.y[..n_out]), &ybufs[i])
                        .map_err(|e| format!("{}: {e}", j.g.name))?;
                }
                ms_copy = ms_copy_in + t_pull.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // Буферы возвращаются в слоты: после синхронизации их адреса из `args`
        // уже не нужны, а аллокаций на следующем пакете не будет.
        for (slot, buf) in xkeep {
            cache.xs[slot].put(buf);
        }
        for (i, buf) in ybufs.into_iter().enumerate() {
            cache.ys[i].put(buf);
        }

        if let Ok(mut st) = self.stats.lock() {
            st.gemv += n as u64;
            st.hits += hits as u64;
            st.loads += fresh as u64;
            st.staging += staged as u64;
            st.ms_h2d += ms_h2d;
            st.upload_bytes += upload_bytes as u64;
            st.read_bytes += read_bytes as u64;
            st.ms_upload += ms_load;
            st.ms_kernel += ms_kernel;
            st.ms_copy += ms_copy;
            st.quant_gemv += n as u64;
            if i8 {
                st.int8_gemv += n as u64;
            } else if shared > 0 {
                st.lds_gemv += n as u64;
            }
            st.set_calls += 1;
            st.launches_saved += (n - 1) as u64;
        }
        Ok(())
    }
}

/// Замер шины хост ↔ карта: сколько ГБ/с реально даёт H2D и D2H.
///
/// Зачем: на скорости токена доля `f` (какая часть весов на токен приезжает с
/// хоста — см. `Stats::read_bytes`) умножается именно на эту скорость. Без
/// замера приходится предполагать, а предположение вдвое меняет прогноз:
/// при 12 ГБ/с 0.8 ГБ с хоста — это 69 мс, при 6 ГБ/с — уже 140 мс.
///
/// Копия идёт на закреплённой памяти и в один поток устройства: это ровно тот
/// путь, каким едут веса на горячем пути (`copy_h2d_at`).
pub fn transfer_gbs(hip: &Hip, mb: usize, iters: usize) -> Result<(f64, f64), String> {
    let bytes = mb.max(1) * (1 << 20);
    let iters = iters.max(1);
    let dst = hip.alloc(bytes).map_err(|e| e.to_string())?;
    let mut host = hip.pinned(bytes).map_err(|e| e.to_string())?;
    for (i, b) in host.as_mut_slice().iter_mut().enumerate() {
        *b = (i & 0x7F) as u8;
    }
    // Прогрев: первый запуск тянет за собой создание контекста и таблиц.
    hip.copy_h2d(&dst, host.as_slice()).map_err(|e| e.to_string())?;
    hip.sync().map_err(|e| e.to_string())?;

    let t = Instant::now();
    for _ in 0..iters {
        hip.copy_h2d(&dst, host.as_slice()).map_err(|e| e.to_string())?;
    }
    hip.sync().map_err(|e| e.to_string())?;
    let h2d = (bytes * iters) as f64 / t.elapsed().as_secs_f64() / 1e9;

    let t = Instant::now();
    for _ in 0..iters {
        hip.copy_d2h(host.as_mut_slice(), &dst).map_err(|e| e.to_string())?;
    }
    hip.sync().map_err(|e| e.to_string())?;
    let d2h = (bytes * iters) as f64 / t.elapsed().as_secs_f64() / 1e9;
    Ok((h2d, d2h))
}

/// Упакованный q8_1 для int8-ядра: `[int8 q[n]] [f32 d[n/32]] [f32 s[n/32]]`.
///
/// Шкала — на каждые 32 значения: `d = max|x| / 127`, `q = round(x / d)` в
/// `-127..127`, `s` — сумма **настоящих** `x` по подблоку (член `dmin·m` у Q4_K
/// считается по ней, поэтому квантование его не портит). Раскладка совпадает с
/// тем, что читает `q4k_i8_row_dot` в `gemv_f32.hip`, и с заглушкой в тестах.
pub fn pack_q8_1(x: &[f32]) -> Vec<u8> {
    let n = x.len();
    let nb = n.div_ceil(32);
    let mut out = vec![0u8; n + nb * 8];
    let (q, rest) = out.split_at_mut(n);
    let (d, s) = rest.split_at_mut(nb * 4);
    for b in 0..nb {
        let lo = b * 32;
        let hi = (lo + 32).min(n);
        let mut mx = 0f32;
        let mut sum = 0f32;
        for v in &x[lo..hi] {
            mx = mx.max(v.abs());
            sum += v;
        }
        let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        for i in lo..hi {
            let v = (x[i] / scale).round().clamp(-127.0, 127.0) as i8;
            q[i] = v as u8;
        }
        d[b * 4..b * 4 + 4].copy_from_slice(&scale.to_le_bytes());
        s[b * 4..b * 4 + 4].copy_from_slice(&sum.to_le_bytes());
    }
    out
}

/// Форматы, у которых есть int8-раскладка (`quant_i8_row_dot` в `gemv_f32.hip`).
///
/// Критерий один: код значения помещается в int8, а шкала вынесена отдельно.
/// Так устроены все четыре формата рабочих файлов (APEX/UD-кванты 35B). Q8_0
/// сюда не входит: у него шкала на 32 значения и 8-битный код, то есть int8
/// ничего не экономит — он уже int8.
pub fn i8_supported(dtype: DType) -> bool {
    let force = std::env::var("FULCRUM_GEMV_INT8_FORCE")
        .map(|v| v != "0" && v != "false" && v != "no")
        .unwrap_or(false);
    i8_formats(dtype, force)
}

/// Какие форматы доверены int8-ядру (`dp4a`).
///
/// `force` — из `FULCRUM_GEMV_INT8_FORCE=1`. Q6_K и IQ4_XS выключены по
/// умолчанию, потому что **на карте** они расходятся с float-путём:
/// `bench --quant all` на Radeon Pro VII (rocBLAS 5.7, HIP 7.16) дал
/// `Q6_K 321 строк расходятся (макс. откл. 7.0)` и
/// `IQ4_XS 261 строк расходятся (макс. откл. 4.5)`, тогда как Q4_K и Q5_K
/// держатся 6.5e-4 и 5.3e-4. На заглушке и в `scripts/tests/hip-kernel-i8.sh`
/// (g++) все четыре формата сходятся, то есть дело не в раскладке, а в чём-то,
/// что проявляется только в коде, собранном hipcc.
pub fn i8_formats(dtype: DType, force: bool) -> bool {
    match dtype {
        DType::Q4_K | DType::Q5_K => true,
        DType::Q6_K | DType::IQ4_XS => force,
        _ => false,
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

    fn vram_budget(&self) -> usize {
        HipBackend::vram_budget(self)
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
        // Порядок блокировок фиксирован: сначала кэш, потом счётчики. Иначе
        // профиль мог бы встать против горячего пути.
        let (pinned, limit) = self
            .cache
            .lock()
            .map(|c| (c.pinned_bytes, c.pin_limit()))
            .unwrap_or((0, 0));
        let mut st = self.stats.lock().ok()?;
        st.pinned_bytes = pinned;
        st.pin_limit = limit;
        Some(st.line())
    }

    /// Активации для Q4_K считаются в int8 (`q8_1`), а не в f32: это меняет
    /// точность, и об этом надо говорить вслух (`fulcrum bench` печатает).
    /// KV-кэш слоёв полного внимания в VRAM.
    ///
    /// Требует быстрого транспорта: строка `k`/`v` дописывается в поток, в
    /// котором потом идёт ядро внимания (одна синхронизация на слой). Без
    /// закреплённой памяти копии стали бы постраничными с синхронизацией на
    /// каждом слое — это не быстрее хоста, поэтому тогда честно отказываемся.
    fn kv_init(&self, layers: usize, kv_dim: usize, ctx: usize) -> Result<(), String> {
        // Нужен и выключатель: на карте 16 ГиБ KV под 128K контекста может не
        // поместиться вместе с весами, а иногда просто надо сравнить с хостом.
        if std::env::var("FULCRUM_KV_HOST").is_ok_and(|v| v != "0" && v != "false" && v != "no") {
            return Err("FULCRUM_KV_HOST: внимание оставлено на хосте".into());
        }
        if self.kernel_attn.is_none() {
            return Err(format!("в .hsaco нет ядра {KERNEL_ATTN} (пересоберите образ)"));
        }
        if layers == 0 || kv_dim == 0 || ctx == 0 {
            return Err("KV: пустые размеры".into());
        }
        let bytes = kv_dim
            .checked_mul(ctx)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "KV: слишком большой кэш".to_string())?;
        {
            let cache = self
                .cache
                .lock()
                .map_err(|_| "кэш буферов отравлен".to_string())?;
            if cache.tp.is_none() {
                return Err("KV: нужен закреплённый транспорт (hipHostMalloc/hipMemcpyAsync)".into());
            }
        }
        let mut k = Vec::with_capacity(layers);
        let mut v = Vec::with_capacity(layers);
        for _ in 0..layers {
            k.push(self.hip.alloc(bytes).map_err(|e| e.to_string())?);
            v.push(self.hip.alloc(bytes).map_err(|e| e.to_string())?);
        }
        let total = bytes * layers * 2;
        let mut guard = self.kv.lock().map_err(|_| "KV: отравлен мьютекс".to_string())?;
        // VRAM у карты одна: что занял KV, того не хватит весам. Возвращаем в
        // бюджет старый кэш и вычитаем новый — иначе веса молча полезут в
        // стейджинг и каждый токен начнёт перекачиваться по PCIe.
        if let Ok(mut cache) = self.cache.lock() {
            if let Some(old) = guard.as_ref() {
                cache.budget = cache.budget.saturating_add(old.bytes);
            }
            cache.budget = cache.budget.saturating_sub(total);
        }
        *guard = Some(KvDev {
            k,
            v,
            kv_dim,
            ctx,
            qslot: Slot::default(),
            yslot: Slot::default(),
            bytes: total,
        });
        if let Ok(mut st) = self.stats.lock() {
            st.kv_bytes = total;
        }
        Ok(())
    }

    fn kv_append(&self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        let mut guard = self
            .kv
            .lock()
            .map_err(|_| "KV: отравлен мьютекс".to_string())?;
        let dev = guard.as_mut().ok_or_else(|| "KV не заведён".to_string())?;
        if k.len() != dev.kv_dim || v.len() != dev.kv_dim {
            return Err(format!(
                "KV: строка {} значений, а кэш ждёт {}",
                k.len(),
                dev.kv_dim
            ));
        }
        if pos >= dev.ctx {
            return Err(format!("KV: позиция {pos} за пределами ctx={}", dev.ctx));
        }
        let bytes = dev.kv_dim * 4;
        let off = pos * bytes;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| "кэш буферов отравлен".to_string())?;
        let tp = cache
            .tp
            .as_mut()
            .ok_or_else(|| "KV: транспорт пропал".to_string())?;
        // Строка k, затем строка v: оба копирования — в поток ядра, поэтому
        // отдельная синхронизация тут не нужна (её сделает attn_decode).
        for (dst, src) in [(&dev.k[layer], k), (&dev.v[layer], v)] {
            Transport::ensure(&mut tp.x, bytes, &self.hip)?;
            tp.x.as_mut_slice()[..bytes].copy_from_slice(as_bytes(src));
            self.hip
                .copy_h2d_at(dst, off, &tp.x.as_slice()[..bytes], &tp.stream)
                .map_err(|e| format!("KV: {e}"))?;
        }
        Ok(())
    }

    fn attn_decode(
        &self,
        layer: usize,
        q: &[f32],
        n_heads: usize,
        n_kv: usize,
        dh: usize,
        n_pos: usize,
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let kern = self
            .kernel_attn
            .as_ref()
            .ok_or_else(|| format!("в .hsaco нет ядра {KERNEL_ATTN}"))?;
        if dh > ATTN_MAX_HEAD_DIM {
            return Err(format!("внимание на карте: head_dim {dh} > {ATTN_MAX_HEAD_DIM}"));
        }
        let need = n_heads * dh;
        if q.len() < need || out.len() < need {
            return Err("внимание: q/out короче n_heads·dh".into());
        }
        let mut guard = self
            .kv
            .lock()
            .map_err(|_| "KV: отравлен мьютекс".to_string())?;
        let dev = guard.as_mut().ok_or_else(|| "KV не заведён".to_string())?;
        if layer >= dev.k.len() {
            return Err(format!("внимание: слоя {layer} нет в KV ({})", dev.k.len()));
        }
        let n_pos = n_pos.min(dev.ctx);
        if n_pos == 0 {
            out[..need].iter_mut().for_each(|v| *v = 0.0);
            return Ok(());
        }

        let qb = need * 4;
        let t0 = Instant::now();
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| "кэш буферов отравлен".to_string())?;
        let qbuf = dev.qslot.take(qb, &self.hip)?;
        let ybuf = dev.yslot.take(qb, &self.hip)?;
        let tp = cache
            .tp
            .as_mut()
            .ok_or_else(|| "KV: транспорт пропал".to_string())?;
        Transport::ensure(&mut tp.x, qb, &self.hip)?;
        tp.x.as_mut_slice()[..qb].copy_from_slice(as_bytes(&q[..need]));
        self.hip
            .copy_h2d_at(&qbuf, 0, &tp.x.as_slice()[..qb], &tp.stream)
            .map_err(|e| format!("внимание: q → {e}"))?;

        let mut p_q = qbuf.device_ptr();
        let mut p_k = dev.k[layer].device_ptr();
        let mut p_v = dev.v[layer].device_ptr();
        let mut p_y = ybuf.device_ptr();
        let mut p_heads = n_heads as i32;
        let mut p_nkv = n_kv as i32;
        let mut p_dh = dh as i32;
        let mut p_pos = n_pos as i32;
        let mut p_scale = scale;
        let mut params: [*mut std::ffi::c_void; 9] = [
            &mut p_q as *mut _ as *mut _,
            &mut p_k as *mut _ as *mut _,
            &mut p_v as *mut _ as *mut _,
            &mut p_y as *mut _ as *mut _,
            &mut p_heads as *mut _ as *mut _,
            &mut p_nkv as *mut _ as *mut _,
            &mut p_dh as *mut _ as *mut _,
            &mut p_pos as *mut _ as *mut _,
            &mut p_scale as *mut _ as *mut _,
        ];
        // Один блок (волна) на голову: головы независимы, а карта на 35B и так
        // занята GEMV-пакетами.
        kern.launch_on(
            Some(&tp.stream),
            (n_heads as u32, 1, 1),
            (WAVE, 1, 1),
            0,
            &mut params,
        )
        .map_err(|e| format!("внимание: {e}"))?;

        Transport::ensure(&mut tp.y, qb, &self.hip)?;
        self.hip
            .copy_d2h_async(&mut tp.y.as_mut_slice()[..qb], &ybuf, &tp.stream)
            .map_err(|e| format!("внимание: y → {e}"))?;
        tp.stream.sync().map_err(|e| e.to_string())?;
        out[..need].copy_from_slice(unsafe {
            std::slice::from_raw_parts(tp.y.as_slice()[..qb].as_ptr() as *const f32, need)
        });
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        dev.qslot.put(qbuf);
        dev.yslot.put(ybuf);
        drop(cache);
        if let Ok(mut st) = self.stats.lock() {
            st.attn_calls += 1;
            st.ms_attn += ms;
        }
        Ok(())
    }

    fn activation_format(&self) -> &'static str {
        if self.int8 && self.kernel_i8.is_some() {
            "q8_1"
        } else {
            "f32"
        }
    }

    /// Пакет GEMV: если матрицы одного формата и ширины и ядро пакета есть в
    /// `.hsaco` — один запуск на весь пакет, иначе по очереди (старое поведение).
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
        let first = &jobs[0].g;
        let in_dim = first.in_dim();
        // Пакет держится на двух условиях: формат с ядром и все матрицы одной
        // ширины и раскладки (в одном запуске — один `row_bytes` и `dtype`).
        let uniform = jobs.iter().all(|j| {
            j.g.dtype == first.dtype
                && j.g.row_bytes == first.row_bytes
                && j.g.in_dim() == in_dim
        });
        let quantized = quant_block(first.dtype)
            .map(|b| in_dim % b == 0)
            .unwrap_or(false);
        if !uniform || !quantized {
            return self.gemv_many_one_by_one(jobs);
        }
        // Квантованные форматы с int8-раскладкой уходят в целочисленное ядро:
        // пакет — тоже (ядро различает формат по `dtype`, поэтому один запуск
        // может обслужить только матрицы одного формата — это уже проверено
        // выше через `uniform`).
        if self.i8_for(first.dtype) && in_dim % 256 == 0 {
            if let Some(kern) = &self.kernel_i8_set {
                for chunk in jobs.chunks_mut(MAX_SET) {
                    self.run_set(kern, chunk, in_dim, false, true)?;
                }
                return Ok(());
            }
        }
        // LDS-вариант берём, когда `x` в него влезает и он не выключен; иначе —
        // пакет без LDS (пакетирование важнее, чем источник `x`).
        let lds = self.lds && in_dim * 4 <= LDS_CAP;
        let kern = match (lds, &self.kernel_quant_set, &self.kernel_quant_set_g) {
            (true, Some(k), _) => k,
            (_, _, Some(k)) => k,
            (_, Some(k), None) => k,
            _ => return self.gemv_many_one_by_one(jobs),
        };
        // Больше MAX_SET матриц за раз билдер не отдаёт, но бэкенд не доверяет.
        for chunk in jobs.chunks_mut(MAX_SET) {
            self.run_set(kern, chunk, in_dim, lds, false)?;
        }
        Ok(())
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

        // Квантованные веса × q8_1: целочисленное ядро (`dp4a`). Веса уже
        // 4–6-битные, поэтому самое дорогое в этом ядре — поток x; в int8 его
        // вчетверо меньше, а умножение со сложением считает одна инструкция на
        // четыре значения.
        if self.i8_for(g.dtype) && g.in_dim() % 256 == 0 {
            if let Some(kern) = &self.kernel_i8 {
                return self.run_gemv(kern, 0, g, y, true, true);
            }
        }

        // Квантованные веса (Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS) не раздуваем в f32:
        // гоняем ядро прямо по байтам файла. 22 ГБ модели в f32 стали бы 88 ГБ.
        if let Some(kq) = &self.kernel_quant {
            // Ядро читает строку блоками целиком: если ширина на блок не
            // делится, честнее деквантовать на CPU, чем вернуть половину суммы.
            if let Some(block) = quant_block(g.dtype) {
                if g.in_dim() % block == 0 {
                    let (kern, shared) = match &self.kernel_quant_lds {
                        Some(kl) if self.lds && g.in_dim() * 4 <= LDS_CAP => {
                            (kl, (g.in_dim() * 4) as u32)
                        }
                        _ => (kq, 0),
                    };
                    return self.run_gemv(kern, shared, g, y, true, false);
                }
            }
        }
        self.run_gemv(&self.kernel, 0, g, y, false, false)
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

    /// Вход для `worst_batch`: `(частота, давность, ключ, байты, закреплено)`.
    fn cand(freq: u32, tick: u64, key: Key, bytes: usize) -> (u32, u64, Key, usize, bool) {
        (freq, tick, key, bytes, false)
    }

    /// Плотные матрицы закрепляются, эксперты — нет: их и должен вытеснять LFU.
    #[test]
    fn hot_set_is_dense_only() {
        for name in [
            "blk.0.attn_qkv.weight",
            "blk.3.attn_q.weight",
            "blk.0.ssm_out.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_inp_shexp.weight",
            "blk.0.ffn_up_shexp.weight",
            "token_embd.weight",
            "output.weight",
            "blk.40.nextn.eh_proj.weight",
        ] {
            assert!(is_hot(name), "{name} читается каждый токен");
        }
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.7.ffn_up_exps.weight",
            "blk.39.ffn_down_exps.weight",
        ] {
            assert!(!is_hot(name), "{name} — 8 из 256, его вытеснять можно");
        }
    }

    /// Закреплённая матрица не вытесняется даже когда она «самая редкая»:
    /// иначе плотная часть уходит по PCIe на каждом токене (f → 0.8).
    #[test]
    fn pinned_weights_are_never_evicted() {
        // плотная: частота 1 (её не зовут между слоями), но закреплена
        let cache = [
            (1u32, 0u64, (0usize, 1usize, 0u32), 10usize, true),
            cand(5, 1, (1, 2, 0), 20),
            cand(5, 2, (2, 3, 0), 20),
        ];
        let victims = worst_batch(cache.iter().copied(), 8);
        assert_eq!(
            victims,
            vec![((1, 2, 0), 20), ((2, 3, 0), 20)],
            "закреплённая (0) осталась, вытеснены только эксперты"
        );
        // всё закреплено — освобождать нечего, а не паника
        let all_pinned = [(1u32, 0u64, (0usize, 1usize, 0u32), 10usize, true)];
        assert!(worst_batch(all_pinned.iter().copied(), 4).is_empty());
    }

    #[test]
    fn eviction_frees_the_oldest_first() {
        // частоты равны → порядок решает давность (меньше `tick` — раньше уйдёт)
        let cache = [
            cand(1, 0, (0, 0, 0), 20),
            cand(1, 1, (1, 0, 0), 20),
            cand(1, 2, (2, 0, 0), 20),
        ];
        let one = worst_batch(cache.iter().copied(), 1);
        assert_eq!(one, vec![((0, 0, 0), 20)], "освобождаем одну — самую давнюю");
        let two = worst_batch(cache.iter().copied(), 2);
        assert_eq!(two, vec![((0, 0, 0), 20), ((1, 0, 0), 20)]);
        let all = worst_batch(cache.iter().copied(), 8);
        assert_eq!(all.len(), 3, "жертв больше, чем матриц, не бывает");
        assert!(worst_batch(std::iter::empty(), 8).is_empty());
    }

    /// Бюджет меньше рабочего набора — и чистое LRU прокручивает весь набор:
    /// каждый токен выбивает всех подряд, попаданий ноль. Роутер MoE выбирает
    /// экспертов неравномерно, поэтому вытеснять надо самых редких.
    #[test]
    fn eviction_keeps_the_hot_matrix_even_if_it_is_oldest() {
        let cache = [
            cand(500, 0, (7, 1, 0), 20), // «горячий» эксперт, но по LRU самый давний
            cand(3, 1, (8, 1, 0), 20),
            cand(1, 2, (9, 1, 0), 20),
        ];
        let one = worst_batch(cache.iter().copied(), 1);
        assert_eq!(one, vec![((9, 1, 0), 20)], "вытесняется самый редкий");
        let two = worst_batch(cache.iter().copied(), 2);
        assert_eq!(two, vec![((9, 1, 0), 20), ((8, 1, 0), 20)]);
        assert!(!two.iter().any(|(k, _)| *k == (7, 1, 0)), "горячий должен остаться");
    }

    /// Выбор жертв не должен стоить как сортировка всего кэша: на 35B-модели в
    /// бюджет 12.8 ГиБ влезает ~16 тысяч матриц, и вытеснение случается сотни
    /// раз за токен. Старая версия собирала всех кандидатов и сортировала их —
    /// 1–2 мс на каждое вытеснение, то есть сотни миллисекунд на токен.
    #[test]
    fn victim_pick_is_cheaper_than_sorting_the_whole_cache() {
        use std::time::Instant;
        let n = 16_000usize;
        let entries: Vec<(u32, u64, Key, usize, bool)> = (0..n)
            .map(|i| ((i % 7) as u32, i as u64, (i, 4096, 14), 8192, i % 64 == 0))
            .collect();

        let rounds = 30;
        let t_new = Instant::now();
        for _ in 0..rounds {
            let v = worst_batch(entries.iter().copied(), BATCH);
            assert_eq!(v.len(), BATCH);
        }
        let new = t_new.elapsed();

        // эталон «как было»: собрать всех кандидатов и отсортировать
        let t_old = Instant::now();
        for _ in 0..rounds {
            let mut cands = entries.clone();
            cands.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
            cands.truncate(BATCH);
        }
        let old = t_old.elapsed();

        assert!(
            new * 3 < old,
            "выбор жертв {new:?} против сортировки {old:?} — разница меньше трёх раз"
        );
    }

    /// Попадание в кэш — это `cache.get`, а не «легло в кэш после загрузки».
    /// Старый счёт давал «171741 попаданий / 121 загрузку», то есть 99%
    /// попаданий при f≈0.17 — по такому профилю лечили не то место.
    #[test]
    fn stats_line_counts_hits_and_loads_separately() {
        let s = Stats {
            gemv: 1000,
            hits: 800,
            loads: 195,
            staging: 5, // подмножество loads: не отдельная категория
            read_bytes: 1000,
            upload_bytes: 170,
            ms_upload: 170.0,
            ms_h2d: 19.0,
            ..Stats::default()
        };
        let line = s.line();
        assert!(line.contains("800 попаданий / 195 загрузок"), "{line}");
        assert!(line.contains("попаданий 80%"), "{line}");
        assert!(line.contains("f=0.17"), "{line}");
        assert!(line.contains("копии 19 мс"), "видно, сколько из «загрузки весов» — копии: {line}");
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

    /// Строка профиля обязана называть `f` — долю весов с хоста: по ней видно,
    /// упёрлись мы в шину (f велик) или в ядро (f мал). Без этого «5 ток/с»
    /// лечится наугад.
    #[test]
    fn stats_line_reports_host_fraction() {
        let s = Stats {
            gemv: 100,
            hits: 40,
            loads: 60,
            staging: 0,
            read_bytes: 1024,
            upload_bytes: 768,
            ..Stats::default()
        };
        let line = s.line();
        assert!(line.contains("попаданий 40%"), "{line}");
        assert!(line.contains("f=0.75"), "{line}");
        // ничего не читали — не делим на ноль и не врём про попадания
        let empty = Stats::default();
        assert!(!empty.line().contains("f="), "{}", empty.line());
    }

    /// Квантованная модель — это не «rocBLAS сломался», а «ему нечего считать».
    /// Профиль обязан сказать это вслух: иначе библиотека выглядит как деталь,
    /// положенная рядом и забытая.
    #[test]
    fn stats_line_says_when_rocblas_has_nothing_to_do() {
        let loaded_unused = Stats {
            rocblas_on: true,
            rocblas_gemv: 0,
            gemv: 1000,
            hits: 1000,
            read_bytes: 1 << 20,
            ..Stats::default()
        };
        let line = loaded_unused.line();
        assert!(line.contains("rocBLAS загружен, но GEMV через него 0"), "{line}");
        assert!(!line.contains("rocBLAS 0 GEMV"), "{line}");

        let used = Stats { rocblas_on: true, rocblas_gemv: 3, ..Stats::default() };
        let line = used.line();
        assert!(line.contains("rocBLAS 3 GEMV"), "{line}");
        assert!(!line.contains("ничего"), "{line}");

        // библиотеки нет — про неё и не вспоминаем
        let off = Stats { rocblas_on: false, ..Stats::default() };
        assert!(!off.line().contains("rocBLAS"), "{}", off.line());
    }

    #[test]
    fn int8_is_only_for_formats_that_agree_on_hardware() {
        // Q4_K и Q5_K сверены на карте (`bench --quant all`): 6.5e-4 и 5.3e-4.
        assert!(i8_formats(DType::Q4_K, false));
        assert!(i8_formats(DType::Q5_K, false));
        // Q6_K и IQ4_XS расходятся — до выяснения идут float-ядром.
        assert!(!i8_formats(DType::Q6_K, false));
        assert!(!i8_formats(DType::IQ4_XS, false));
        // FULCRUM_GEMV_INT8_FORCE=1 — способ воспроизвести расхождение.
        assert!(i8_formats(DType::Q6_K, true));
        assert!(i8_formats(DType::IQ4_XS, true));
        // Чужие форматы в int8-ядро не попадали и не попадают.
        assert!(!i8_formats(DType::F32, true));
        assert!(!i8_formats(DType::Q8_0, true));
    }

    #[test]
    fn cache_starts_empty_with_budget() {
        let c = Cache::new(1024);
        assert_eq!(c.budget, 1024);
        assert_eq!(c.used, 0);
        assert!(c.weights.is_empty());
    }
}
