//! `mlock` весов: эксперты должны лежать в RAM, а не уезжать в своп.
//!
//! Смысл: в гибридной схеме холодные эксперты живут в RAM и читаются на
//! каждом промахе кэша. Если ядро вытеснит их в своп (или просто выкинет из
//! page cache), чтение превращается в диск — и весь выигрыш от кэша исчезает.
//! `mlock` фиксирует страницы в физической памяти: `VmSwap: 0` в
//! `/proc/<pid>/status`, 0 Б/с с диска.
//!
//! Лимит `RLIMIT_MEMLOCK` по умолчанию — 64 КиБ, поэтому блокировка честно
//! может не удаться. Это не повод падать: возвращаем [`Report`] с тем, сколько
//! удалось зафиксировать, и с текстом, что подкрутить.

use std::ffi::c_void;

extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> i32;
    fn munlock(addr: *const c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

/// `MADV_WILLNEED`: «прочитай это скоро» — асинхронный префетч с диска.
const MADV_WILLNEED: i32 = 3;

/// Что получилось.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Сколько байт просили зафиксировать.
    pub requested: u64,
    /// Сколько реально зафиксировано (по удачным диапазонам).
    pub locked: u64,
    /// Сколько диапазонов обрабатывали.
    pub ranges: usize,
    /// Текст ошибки, если `mlock` отказал (например, лимит `RLIMIT_MEMLOCK`).
    pub error: Option<String>,
}

impl Report {
    pub fn full(&self) -> bool {
        self.requested > 0 && self.locked == self.requested
    }

    /// Человеческая строка для лога: без вранья про успех.
    pub fn describe(&self) -> String {
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        if self.requested == 0 {
            return "mlock: нечего фиксировать (нет экспертов)".to_string();
        }
        match &self.error {
            None => format!(
                "mlock: {:.1} МиБ в {} диапазонах зафиксированы в RAM",
                mib(self.locked),
                self.ranges
            ),
            Some(e) => format!(
                "mlock: зафиксировано {:.1} из {:.1} МиБ — {e}",
                mib(self.locked),
                mib(self.requested)
            ),
        }
    }
}

/// Подсказка, что делать с отказом `mlock` (одинаковая для CLI и тестов).
pub fn advice() -> &'static str {
    "поднимите лимит: `ulimit -l unlimited` в шелле или `ulimits: memlock: -1` в compose"
}

fn page() -> usize {
    // размер страницы не спрашиваем у libc: 4 КиБ верно для x86-64 и aarch64
    // с 4К-страницами, а `mlock` требует лишь выравнивания по странице
    4096
}

/// Выровнять диапазон по страницам, не выходя за границы буфера.
fn align(off: usize, len: usize, total: usize) -> (usize, usize) {
    let page = page();
    let start = off & !(page - 1);
    let end = off.saturating_add(len).min(total);
    let end = end.saturating_add(page - 1) & !(page - 1);
    (start, end.min(total.max(page)))
}

/// Асинхронный префетч диапазонов с диска (`madvise(WILLNEED)`).
pub fn willneed(base: *const u8, ranges: &[(usize, usize)]) {
    for &(off, len) in ranges {
        if len == 0 {
            continue;
        }
        // SAFETY: адрес внутри живого отображения/буфера, длину не выходим.
        unsafe {
            madvise(base.add(off) as *mut c_void, len, MADV_WILLNEED);
        }
    }
}

/// Зафиксировать диапазоны `(смещение, длина)` буфера в физической памяти.
pub fn lock_ranges(base: *const u8, ranges: &[(usize, usize)]) -> Report {
    let total = ranges.iter().map(|(o, l)| o + l).max().unwrap_or(0);
    // сначала выравниваем: `mlock` требует границ страниц, и в отчёте должно
    // быть ровно то, что мы просили у ядра
    let aligned: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|(_, l)| *l > 0)
        .map(|&(off, len)| align(off, len, total))
        .filter(|(start, end)| end > start)
        .collect();

    let mut rep = Report {
        requested: aligned.iter().map(|(s, e)| (e - s) as u64).sum(),
        ranges: aligned.len(),
        ..Default::default()
    };

    for (start, end) in aligned {
        // SAFETY: адрес и длина — внутри буфера вызывающего.
        let rc = unsafe { mlock(base.add(start) as *const c_void, end - start) };
        if rc == 0 {
            rep.locked += (end - start) as u64;
        } else {
            let e = std::io::Error::last_os_error();
            rep.error.get_or_insert_with(|| format!("{e} — {}", advice()));
        }
    }
    rep
}

/// Снять фиксацию (нужно, чтобы тесты не копили заблокированную память).
pub fn unlock_ranges(base: *const u8, ranges: &[(usize, usize)]) {
    let total = ranges.iter().map(|(o, l)| o + l).max().unwrap_or(0);
    for &(off, len) in ranges {
        let (start, end) = align(off, len, total);
        if end > start {
            // SAFETY: тот же буфер, что и в `lock_ranges`.
            unsafe {
                munlock(base.add(start) as *const c_void, end - start);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_page_aligned_and_bounded() {
        let (start, end) = align(10, 100, 4096);
        assert_eq!(start, 0);
        assert_eq!(end, 4096);

        let (start, end) = align(4096, 10, 8192);
        assert_eq!(start, 4096);
        assert_eq!(end, 8192);

        // диапазон больше буфера не должен «убегать» за его пределы
        let (start, end) = align(4000, 1000, 4096);
        assert_eq!(start, 0);
        assert!(end <= 4096, "{end}");
    }

    #[test]
    fn empty_input_is_a_noop() {
        let buf = vec![0u8; 4096];
        let rep = lock_ranges(buf.as_ptr(), &[]);
        assert_eq!(rep.requested, 0);
        assert!(rep.describe().contains("нечего"));
    }

    #[test]
    fn lock_either_works_or_explains_itself() {
        // 64 КиБ страниц хватает почти везде; если лимит меньше — ждём текст
        let buf = vec![0u8; 16 * 4096];
        let ranges = [(0, buf.len())];
        let rep = lock_ranges(buf.as_ptr(), &ranges);
        if rep.full() {
            assert!(rep.error.is_none());
            assert!(rep.describe().contains("зафиксированы"));
        } else {
            let e = rep.error.as_ref().expect("отказ обязан быть объяснён");
            assert!(e.contains("ulimit") || e.contains("memlock"), "{e}");
        }
        unlock_ranges(buf.as_ptr(), &ranges);
    }

    #[test]
    fn partial_report_is_honest() {
        let rep = Report {
            requested: 10 << 20,
            locked: 4 << 20,
            ranges: 3,
            error: Some("Cannot allocate memory".into()),
        };
        assert!(!rep.full());
        let s = rep.describe();
        assert!(s.contains("4.0") && s.contains("10.0"), "{s}");
    }
}
