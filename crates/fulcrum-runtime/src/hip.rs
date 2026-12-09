//! HIP-бэкенд (E4-а): GEMV на устройстве через `dlopen`-обвязку `fulcrum-hip`.
//!
//! Что делает:
//! * при открытии — находит `libamdhip64.so`, берёт устройство 0, грузит
//!   HSACO-модуль (`hipModuleLoadData`) и достаёт из него ядро `gemv_f32`;
//! * на каждый `gemv` — загружает веса в VRAM **один раз** (кэш по адресу
//!   тензора: модель в памяти не двигается), гоняет ядро, читает результат.
//!
//! Что пока не делает (E4-б): квантованные ядра. Сейчас `supports` true только
//! для `F32`, поэтому загрузка квантованной модели с `--backend hip` честно
//! откажется с текстом «hip не умеет Q4_K …», а не посчитает мусор.
//!
//! ABI ядра `gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out)`:
//! `grid = ceil(n_out / 64)`, `block = 64`, одна рабочая единица на строку,
//! `w` — row-major `n_out × n_in`. Тот же контракт реализован в тестовой
//! заглушке `crates/fulcrum-testkit/src/hip_stub.c`, поэтому проводка
//! проверяется в CI без видеокарты.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use fulcrum_gguf::DType;
use fulcrum_hip::{Buffer, DeviceInfo, Hip, Kernel, Module};

use crate::backend::{Backend, Gemv};

/// Ядро в HSACO и размер блока (кратен волне gfx906: 64).
pub const KERNEL_NAME: &str = "gemv_f32";
pub const BLOCK: u32 = 64;

/// Кэш буферов устройства.
#[derive(Default)]
struct Cache {
    /// Веса: (адрес тензора в файле, длина) → буфер в VRAM.
    weights: HashMap<(usize, usize), Arc<Buffer>>,
    x: Option<(usize, Buffer)>,
    y: Option<(usize, Buffer)>,
}

impl Cache {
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

/// GPU-бэкенд.
pub struct HipBackend {
    hip: Hip,
    device: DeviceInfo,
    // Модуль должен жить, пока живы ядра из него.
    _module: Module,
    kernel: Kernel,
    cache: Mutex<Cache>,
}

impl std::fmt::Debug for HipBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBackend")
            .field("device", &self.device.name)
            .field("lib", &self.hip.lib_path())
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
        Ok(HipBackend { hip, device, _module: module, kernel, cache: Mutex::new(Cache::default()) })
    }

    /// Описание устройства (для логов и `fulcrum devices`).
    pub fn device(&self) -> &DeviceInfo {
        &self.device
    }

    /// Строка для stderr: «AMD Instinct MI50, 60 CU, 32 ГиБ».
    pub fn describe(&self) -> String {
        format!(
            "{} ({} CU, {:.0} ГиБ VRAM, ~{:.1} Тфлоп/с FP32), HIP {}",
            self.device.name,
            self.device.multiprocessors,
            self.device.vram_total as f64 / (1u64 << 30) as f64,
            self.device.fp32_gflops() / 1000.0,
            self.hip.version_string().unwrap_or_else(|| "?".into()),
        )
    }
}

impl Backend for HipBackend {
    fn name(&self) -> &'static str {
        "hip"
    }

    fn supports(&self, dtype: DType) -> bool {
        // E4-а: только плотный f32 (ядро gemv_f32). Кванты — E4-б.
        matches!(dtype, DType::F32)
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn gemv(&self, g: &Gemv<'_>, y: &mut [f32]) -> Result<(), String> {
        g.validate()?;
        if !self.supports(g.dtype) {
            return Err(format!(
                "{}: на GPU пока только F32 (получено {})",
                g.name,
                g.dtype.name()
            ));
        }
        if y.len() < g.n_out {
            return Err(format!("{}: y короче, чем n_out", g.name));
        }

        let mut cache = self.cache.lock().map_err(|_| "кэш буферов отравлен".to_string())?;
        let key = (g.rows.as_ptr() as usize, g.rows.len());
        let wbuf = match cache.weights.get(&key) {
            Some(b) => Arc::clone(b),
            None => {
                let b = Arc::new(self.hip.alloc(g.rows.len()).map_err(|e| e.to_string())?);
                self.hip.copy_h2d(&b, g.rows).map_err(|e| e.to_string())?;
                cache.weights.insert(key, Arc::clone(&b));
                b
            }
        };

        let x_bytes = std::mem::size_of_val(g.x);
        let y_bytes = g.n_out * 4;
        let Cache { x: xslot, y: yslot, .. } = &mut *cache;
        let xbuf = Cache::slot(xslot, x_bytes, &self.hip)?;
        self.hip.copy_h2d(xbuf, as_bytes(g.x)).map_err(|e| e.to_string())?;
        let ybuf = Cache::slot(yslot, y_bytes, &self.hip)?;

        // Аргументы ядра: адреса значений (контракт hipModuleLaunchKernel).
        let mut p_w = wbuf.device_ptr();
        let mut p_x = xbuf.device_ptr();
        let mut p_y = ybuf.device_ptr();
        let mut p_in = g.in_dim() as i32;
        let mut p_out = g.n_out as i32;
        let mut params: [*mut std::ffi::c_void; 5] = [
            &mut p_w as *mut _ as *mut _,
            &mut p_x as *mut _ as *mut _,
            &mut p_y as *mut _ as *mut _,
            &mut p_in as *mut _ as *mut _,
            &mut p_out as *mut _ as *mut _,
        ];
        let grid = (g.n_out as u32).div_ceil(BLOCK);
        self.kernel
            .launch((grid, 1, 1), (BLOCK, 1, 1), 0, &mut params)
            .map_err(|e| format!("{}: {e}", g.name))?;
        self.hip.sync().map_err(|e| e.to_string())?;
        self.hip
            .copy_d2h(as_bytes_mut(y), ybuf)
            .map_err(|e| format!("{}: {e}", g.name))?;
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

    #[test]
    fn block_and_kernel_names_are_stable() {
        // имена — часть ABI с .hsaco и с заглушкой в тестах
        assert_eq!(KERNEL_NAME, "gemv_f32");
        assert_eq!(BLOCK, 64);
    }

    #[test]
    fn grid_covers_all_rows() {
        for n in [1usize, 63, 64, 65, 199, 32000] {
            let grid = (n as u32).div_ceil(BLOCK);
            assert!(grid as usize * BLOCK as usize >= n, "n={n}");
        }
    }
}
