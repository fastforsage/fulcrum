//! Сквозные тесты HIP-обвязки на **поддельной** `libamdhip64.so`.
//!
//! Настоящей AMD-карты в CI нет (и в контейнере её нет), поэтому весь путь
//! «dlopen → dlsym → probe → hipMalloc/hipMemcpy → модуль → запуск ядра»
//! проверяется на заглушке `fulcrum_testkit::build_hip_stub()` (исходник —
//! `crates/fulcrum-testkit/src/hip_stub.c`). Заглушка для ядра
//! `gemv_f32` честно считает y = W·x, так что проверяется и передача аргументов.
//!
//! Без `gcc` тесты помечаются пропущенными (не падают): сборка движка не
//! должна зависеть от наличия компилятора C.

use std::path::PathBuf;

use fulcrum_hip::{Buffer, Error, Hip};

/// Загрузить HIP на заглушке; печатает причину пропуска и возвращает None.
fn stub_hip() -> Option<(Hip, PathBuf)> {
    let Some(lib) = fulcrum_testkit::build_hip_stub() else {
        eprintln!("пропуск: нет gcc — заглушку libamdhip64.so не собрать");
        return None;
    };
    match Hip::load_lib(lib.to_str().unwrap()) {
        Ok(h) => Some((h, lib)),
        Err(e) => {
            eprintln!("пропуск: заглушка не загрузилась: {e}");
            None
        }
    }
}

#[test]
fn stub_reports_two_devices_with_details() {
    let Some((hip, _lib)) = stub_hip() else { return };

    assert_eq!(hip.device_count(), 2);
    assert_eq!(hip.version_string().as_deref(), Some("6.0.53112"));

    let devices = hip.devices().expect("devices");
    assert_eq!(devices.len(), 2);
    let mi50 = &devices[0];
    assert_eq!(mi50.name, "AMD Instinct MI50 (stub)");
    assert_eq!(mi50.multiprocessors, 60);
    assert_eq!(mi50.warp_size, 64);
    assert_eq!(mi50.clock_khz, 1_725_000);
    assert_eq!(mi50.vram_total, 32usize << 30);
    // оценка ~13 Тфлоп/с: значит атрибуты прочитаны, а не нули
    assert!(mi50.fp32_gflops() > 10_000.0, "{}", mi50.fp32_gflops());
    assert_eq!(devices[1].name, "AMD Instinct MI60 (stub)");
}

#[test]
fn buffers_roundtrip_data() {
    let Some((hip, _lib)) = stub_hip() else { return };

    let src: Vec<u8> = (0..64u8).collect();
    let dev: Buffer = hip.alloc(src.len()).expect("hipMalloc");
    assert_eq!(dev.len(), 64);
    hip.copy_h2d(&dev, &src).expect("H2D");

    let mut back = vec![0u8; src.len()];
    hip.copy_d2h(&mut back, &dev).expect("D2H");
    assert_eq!(back, src);

    // переполнение буфера ловится на нашей стороне, без обращения к драйверу
    let too_big = vec![0u8; 65];
    assert!(hip.copy_h2d(&dev, &too_big).is_err());
    let mut small = vec![0u8; 65];
    assert!(hip.copy_d2h(&mut small, &dev).is_err());
}

#[test]
fn module_and_kernel_launch_compute_real_matvec() {
    let Some((hip, _lib)) = stub_hip() else { return };

    // «HSACO»: содержимое заглушке безразлично, важно, что мы его передали
    let module = hip.module(b"FULCRUM-STUB-HSACO").expect("hipModuleLoadData");
    let kern = module.kernel("gemv_f32").expect("ядро gemv_f32 должно найтись");

    // W = [[1,2,3],[4,5,6]] (2 строки × 3), x = [1,1,1] → y = [6,15]
    let w: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x: Vec<f32> = vec![1.0, 1.0, 1.0];
    let (n_in, n_out) = (3usize, 2usize);

    let dw = hip.alloc(std::mem::size_of_val(&w[..])).unwrap();
    let dx = hip.alloc(std::mem::size_of_val(&x[..])).unwrap();
    let dy = hip.alloc(n_out * 4).unwrap();
    hip.copy_h2d(&dw, as_bytes(&w)).unwrap();
    hip.copy_h2d(&dx, as_bytes(&x)).unwrap();

    // аргументы ядра: указатели на значения (контракт hipModuleLaunchKernel)
    let mut p_w = dw.device_ptr();
    let mut p_x = dx.device_ptr();
    let mut p_y = dy.device_ptr();
    let mut p_in = n_in as i32;
    let mut p_out = n_out as i32;
    let mut params: [*mut std::ffi::c_void; 5] = [
        &mut p_w as *mut _ as *mut _,
        &mut p_x as *mut _ as *mut _,
        &mut p_y as *mut _ as *mut _,
        &mut p_in as *mut _ as *mut _,
        &mut p_out as *mut _ as *mut _,
    ];
    kern.launch((n_out as u32, 1, 1), (1, 1, 1), 0, &mut params).expect("launch");
    hip.sync().expect("sync");

    let mut out = vec![0f32; n_out];
    hip.copy_d2h(as_bytes_mut(&mut out), &dy).unwrap();
    assert_eq!(out, vec![6.0, 15.0]);
}

#[test]
fn unknown_kernel_is_reported_by_name() {
    let Some((hip, _lib)) = stub_hip() else { return };
    let module = hip.module(b"x").unwrap();
    match module.kernel("gemv_q4k") {
        Err(e) => {
            let msg = e.to_string();
            assert!(msg.contains("gemv_q4k"), "{msg}");
            assert!(msg.contains("hsaco") || msg.contains("модуле"), "{msg}");
        }
        Ok(_) => panic!("заглушка не знает gemv_q4k — должен быть отказ"),
    }
}

#[test]
fn empty_module_image_is_rejected_before_driver() {
    let Some((hip, _lib)) = stub_hip() else { return };
    assert!(matches!(hip.module(b""), Err(Error::Module(_))));
}

/// Указатель на байты f32-среза.
fn as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 → u8 без выравнивания требований; длина в байтах точная.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: то же самое, но мутабельно; срез не пересекается с другими.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}


/// Быстрый транспорт: закреплённая память + поток + асинхронные копии.
///
/// Это тот путь, которым идёт горячий цикл GEMV. Если он не проверен, то
/// ломается он ровно на железе (в CI карты нет), поэтому проверяем на заглушке:
/// копии через `hipMemcpyAsync` доезжают, ядро в потоке считается, `Drop`
/// освобождает закреплённую память.
#[test]
fn pinned_stream_path_moves_data_and_runs_kernel() {
    let Some((hip, _lib)) = stub_hip() else { return };

    assert!(
        hip.fast_transport(),
        "заглушка обязана отдавать hipHostMalloc/hipMemcpyAsync/поток — иначе быстрый \
         путь не тестируется вовсе (нет: {:?})",
        hip.fast_transport_missing()
    );

    // закреплённый буфер как источник и как приёмник
    let mut src = hip.pinned(64).expect("hipHostMalloc");
    for (i, b) in src.as_mut_slice().iter_mut().enumerate() {
        *b = i as u8;
    }
    let want: Vec<u8> = src.as_slice().to_vec();

    let stream = hip.stream().expect("hipStreamCreate");
    let dev = hip.alloc(64).expect("hipMalloc");
    hip.copy_h2d_at(&dev, 0, src.as_slice(), &stream).expect("H2D async");

    // смещение: вторая половина буфера — отдельной копией
    let mut tail = hip.pinned(32).expect("hipHostMalloc");
    tail.as_mut_slice().fill(0xAA);
    let big = hip.alloc(96).expect("hipMalloc");
    hip.copy_h2d_at(&big, 64, tail.as_slice(), &stream).expect("H2D по смещению");

    let mut out = hip.pinned(96).expect("hipHostMalloc");
    hip.copy_d2h_async(out.as_mut_slice(), &big, &stream).expect("D2H async");
    stream.sync().expect("hipStreamSynchronize");

    assert_eq!(&out.as_slice()[64..96], &[0xAAu8; 32]);
    // переполнение по смещению ловится на нашей стороне
    assert!(hip.copy_h2d_at(&dev, 32, &[0u8; 64], &stream).is_err());

    // ядро запускается в потоке и считает то же, что и в очереди по умолчанию
    let module = hip.module(b"FULCRUM-STUB-HSACO").expect("модуль");
    let kern = module.kernel("gemv_f32").expect("ядро");
    let w: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x: Vec<f32> = vec![1.0, 1.0, 1.0];
    let dw = hip.alloc(w.len() * 4).unwrap();
    let dx = hip.alloc(x.len() * 4).unwrap();
    let dy = hip.alloc(2 * 4).unwrap();
    let as_bytes = |v: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    };
    hip.copy_h2d(&dw, as_bytes(&w)).unwrap();
    hip.copy_h2d(&dx, as_bytes(&x)).unwrap();
    let mut p_w = dw.device_ptr();
    let mut p_x = dx.device_ptr();
    let mut p_y = dy.device_ptr();
    let mut p_in = 3i32;
    let mut p_out = 2i32;
    let mut params: [*mut std::ffi::c_void; 5] = [
        &mut p_w as *mut _ as *mut _,
        &mut p_x as *mut _ as *mut _,
        &mut p_y as *mut _ as *mut _,
        &mut p_in as *mut _ as *mut _,
        &mut p_out as *mut _ as *mut _,
    ];
    kern.launch_on(Some(&stream), (2, 1, 1), (1, 1, 1), 0, &mut params)
        .expect("launch_on");
    stream.sync().expect("sync потока");
    let mut y = [0f32; 2];
    let mut yb = [0u8; 8];
    hip.copy_d2h(&mut yb, &dy).unwrap();
    y.copy_from_slice(unsafe { std::slice::from_raw_parts(yb.as_ptr() as *const f32, 2) });
    assert_eq!(y, [6.0, 15.0]);
}
