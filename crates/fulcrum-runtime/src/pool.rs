//! Постоянный пул потоков для CPU-GEMV.
//!
//! Зачем: `std::thread::scope` создаёт потоки на каждый вызов. На MoE-слое
//! GEMV зовётся десятки раз (пакеты gate/up, down, общий эксперт, внимание), и
//! на токен набегает порядка тысячи `spawn` — это десятки миллисекунд только
//! на `clone(2)`, при том что весь бюджет токена на цели — 10 мс.
//!
//! Здесь потоки создаются один раз и ждут заданий на условии. Задание —
//! `Box<dyn FnOnce() + Send>`; само задание описывает, какие строки и какие
//! срезы `x`/`y` ему принадлежат, поэтому потоки не делят ни одного
//! изменяемого объекта (см. `backend::rows_dot_ptr`).
//!
//! Пул общий на процесс: бэкендов может быть несколько (тесты, CLI), а потоков
//! в системе — столько, сколько ядер.
//!
//! `FULCRUM_POOL=0` выключает пул: задания выполняются по очереди в вызывающем
//! потоке. Числа от этого не меняются (деление по строкам, не по сумме), и это
//! оставляет путь отхода, если что-то пойдёт не так.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Одно задание пула.
pub type Job = Box<dyn FnOnce() + Send + 'static>;

/// Состояние: очередь заданий и счётчик невыполненных.
struct State {
    queue: VecDeque<Job>,
    /// Сколько заданий выдано, но ещё не выполнено. `run` ждёт нуля.
    pending: usize,
    stop: bool,
}

impl State {
    fn new() -> State {
        State { queue: VecDeque::new(), pending: 0, stop: false }
    }
}

/// Пул потоков с общей очередью.
pub struct Pool {
    state: Arc<Mutex<State>>,
    /// Будим рабочих, когда появилось задание.
    has_work: Arc<Condvar>,
    /// Будим вызывающего, когда `pending` дошёл до нуля.
    all_done: Arc<Condvar>,
    threads: Vec<JoinHandle<()>>,
    /// Сколько потоков реально создано (0 — выключен, работаем на месте).
    size: usize,
}

impl Pool {
    /// Пул из `threads` рабочих потоков (0 — без потоков, только на месте).
    pub fn new(threads: usize) -> Pool {
        let threads = threads.min(32);
        let state = Arc::new(Mutex::new(State::new()));
        let has_work = Arc::new(Condvar::new());
        let all_done = Arc::new(Condvar::new());
        let mut handles = Vec::with_capacity(threads);
        for i in 0..threads {
            let st = Arc::clone(&state);
            let hw = Arc::clone(&has_work);
            let ad = Arc::clone(&all_done);
            match std::thread::Builder::new()
                .name(format!("fulcrum-gemv-{i}"))
                .spawn(move || worker(st, hw, ad))
            {
                Ok(h) => handles.push(h),
                // Не смогли создать поток — это не повод падать: меньше
                // параллелизма, числа те же.
                Err(_) => break,
            }
        }
        let size = handles.len();
        Pool { state, has_work, all_done, threads: handles, size }
    }

    /// Сколько рабочих потоков у пула.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Выполнить задания и дождаться всех.
    ///
    /// Вызывать из рабочего потока пула нельзя: все рабочие окажутся заняты
    /// ожиданием. Задания в `backend` этого не делают.
    pub fn run(&self, jobs: Vec<Job>) {
        if jobs.is_empty() {
            return;
        }
        if self.size == 0 {
            for job in jobs {
                job();
            }
            return;
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.pending += jobs.len();
            st.queue.extend(jobs);
            self.has_work.notify_all();
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.pending > 0 {
            st = self.all_done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
            self.has_work.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pool({} потоков)", self.size)
    }
}

fn worker(state: Arc<Mutex<State>>, has_work: Arc<Condvar>, all_done: Arc<Condvar>) {
    loop {
        let job = {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            while st.queue.is_empty() && !st.stop {
                st = has_work.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.stop && st.queue.is_empty() {
                return;
            }
            st.queue.pop_front()
        };
        let Some(job) = job else { continue };
        // Паника в задании не должна убивать поток пула: иначе `pending` не
        // уменьшится и `run` будет ждать вечно. Ошибку задания вызывающий
        // получает через свой слот, а не через панику.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending -= 1;
        if st.pending == 0 {
            all_done.notify_all();
        }
    }
}

/// Включён ли пул (`FULCRUM_POOL=0` — выключен).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("FULCRUM_POOL").is_ok_and(|v| v == "0" || v == "false" || v == "no")
    })
}

/// Пул процесса: создаётся при первом обращении, размер — из числа ядер.
pub fn global() -> &'static Pool {
    static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        if !enabled() {
            return Pool::new(0);
        }
        Pool::new(crate::backend::resolve_threads(None))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn runs_every_job_once() {
        let pool = Pool::new(3);
        let hits = Arc::new(AtomicUsize::new(0));
        let mut jobs: Vec<Job> = Vec::new();
        for _ in 0..50 {
            let h = Arc::clone(&hits);
            jobs.push(Box::new(move || {
                h.fetch_add(1, Ordering::SeqCst);
            }));
        }
        pool.run(jobs);
        assert_eq!(hits.load(Ordering::SeqCst), 50);
    }

    /// `run` не возвращается, пока задания не выполнены: после возврата данные,
    /// на которые они ссылались по указателю, можно читать.
    #[test]
    fn run_is_synchronous() {
        let pool = Pool::new(4);
        let data: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
        let mut jobs: Vec<Job> = Vec::new();
        for (i, cell) in data.iter().enumerate() {
            let addr = cell as *const AtomicUsize as usize;
            jobs.push(Box::new(move || {
                let cell = unsafe { &*(addr as *const AtomicUsize) };
                cell.store(i + 1, Ordering::SeqCst);
            }));
        }
        pool.run(jobs);
        for (i, cell) in data.iter().enumerate() {
            assert_eq!(cell.load(Ordering::SeqCst), i + 1);
        }
    }

    /// Пул без потоков — это «выполнить по очереди», а не «ничего не делать».
    #[test]
    fn zero_workers_runs_inline() {
        let pool = Pool::new(0);
        assert_eq!(pool.size(), 0);
        let hits = Arc::new(AtomicUsize::new(0));
        let h = Arc::clone(&hits);
        pool.run(vec![Box::new(move || {
            h.fetch_add(1, Ordering::SeqCst);
        })]);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }
}
