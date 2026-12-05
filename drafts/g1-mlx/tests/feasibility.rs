use std::fs;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::Instant;

use mlx_rs::fast::{self, ScaledDotProductAttentionMask};
use mlx_rs::{Array, Device, Dtype, Stream, memory, random, transforms, with_stream};

fn bf16(data: &[f32], shape: &[i32]) -> Array {
    Array::from_slice(data, shape)
        .as_dtype(Dtype::Bfloat16)
        .unwrap()
}

fn synchronize(stream: &Stream) {
    // SAFETY: the live Stream owns the handle. Synchronize borrows it without taking
    // ownership. This runs on the same thread that creates the stream and submits work.
    let status = unsafe { mlx_sys::mlx_synchronize(stream.as_ptr()) };
    assert_eq!(status, 0, "MLX stream synchronization failed");
}

fn check_bf16(actual: &Array, shape: &[i32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.dtype(), Dtype::Bfloat16);
    assert_eq!(actual.shape(), shape);
    actual.eval().unwrap();
    let float_array = actual.as_dtype(Dtype::Float32).unwrap();
    float_array.eval().unwrap();
    let values = float_array.try_as_slice::<f32>().unwrap();
    assert_eq!(values.len(), expected.len());
    println!(
        "BF16 {shape:?}, first values = {:?}",
        &values[..values.len().min(8)]
    );
    for (&value, &reference) in values.iter().zip(expected) {
        assert!(
            (value - reference).abs() <= tolerance,
            "{value} vs {reference}"
        );
    }
}

fn tensor_ops() {
    let left = bf16(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let right = bf16(&[2., 0., 1., -1., 3., 2.], &[3, 2]);
    let product = left.matmul(&right).unwrap();
    check_bf16(&product, &[2, 2], &[13., 4., 31., 7.], 0.0);

    let input = bf16(&[1., 3.], &[1, 2]);
    let eps = 1e-5;
    let rms = fast::rms_norm(&input, None, eps).unwrap();
    let divisor = (5.0 + eps).sqrt();
    check_bf16(&rms, &[1, 2], &[1.0 / divisor, 3.0 / divisor], 0.008);
    let layer = fast::layer_norm(&input, None, None, eps).unwrap();
    check_bf16(&layer, &[1, 2], &[-1., 1.], 0.008);

    let input = bf16(&[1., 0., 1., 0.], &[1, 1, 4]);
    let rope = fast::rope(&input, 4, true, 10_000.0, 1.0, 1, None).unwrap();
    let (sin_fast, cos_fast) = 1.0_f32.sin_cos();
    let (sin_slow, cos_slow) = 0.01_f32.sin_cos();
    check_bf16(
        &rope,
        &[1, 1, 4],
        &[cos_fast, sin_fast, cos_slow, sin_slow],
        0.008,
    );

    let mut query = [0.0; 64];
    query[0] = 2.0;
    let mut keys = [0.0; 128];
    keys[64] = 4.0;
    let mut values = [2.0; 128];
    values[64..].fill(6.0);
    let attention = fast::scaled_dot_product_attention(
        bf16(&query, &[1, 1, 1, 64]),
        bf16(&keys, &[1, 1, 2, 64]),
        bf16(&values, &[1, 1, 2, 64]),
        0.125,
        None::<ScaledDotProductAttentionMask<'_>>,
        None,
    )
    .unwrap();
    let e = 1.0_f32.exp();
    check_bf16(
        &attention,
        &[1, 1, 1, 64],
        &[(2.0 + 6.0 * e) / (1.0 + e); 64],
        0.025,
    );
}

fn noise(seed: u64) -> Array {
    let key = random::key(seed).unwrap();
    random::normal::<f32>(&[4, 8][..], None, None, &key)
        .unwrap()
        .as_dtype(Dtype::Bfloat16)
        .unwrap()
}

fn words(array: &Array) -> Vec<u16> {
    assert_eq!(array.dtype(), Dtype::Bfloat16);
    let bits = array.view_dtype(Dtype::Uint16).unwrap();
    bits.eval().unwrap();
    bits.try_as_slice::<u16>().unwrap().to_vec()
}

fn evaluate_loaded(path: &Path, stream: &Stream) -> std::collections::HashMap<String, Array> {
    with_stream(stream, || {
        let arrays = Array::load_safetensors(path).unwrap();
        transforms::eval(arrays.values()).unwrap();
        synchronize(stream);
        arrays
    })
}

fn safetensors(load_stream: &Stream) {
    let directory = tempfile::tempdir().unwrap();
    let original = noise(42);
    let bits = words(&original);
    assert_eq!(bits, words(&noise(42)));
    assert_ne!(bits, words(&noise(43)));
    println!("seed 42 BF16 words = {bits:04x?}");

    let saved = directory.path().join("noise.safetensors");
    Array::save_safetensors([("noise", &original)], None, &saved).unwrap();
    let reloaded = evaluate_loaded(&saved, load_stream);
    assert_eq!(reloaded.len(), 1);
    assert_eq!(reloaded["noise"].shape(), &[4, 8]);
    assert_eq!(bits, words(&reloaded["noise"]));

    // Author the fixture independently of MLX's writer. The payload is
    // BF16 [1.0, -2.0, 3.0, 0.5] in little-endian order.
    let header = br#"{"weights":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
    let payload: [u16; 4] = [0x3f80, 0xc000, 0x4040, 0x3f00];
    let header_size = header.len().next_multiple_of(8);
    let mut file = (header_size as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.resize(8 + header_size, b' ');
    file.extend(payload.into_iter().flat_map(u16::to_le_bytes));
    let path = directory.path().join("synthetic.safetensors");
    fs::write(&path, file).unwrap();
    let loaded = evaluate_loaded(&path, load_stream);
    assert_eq!(loaded.len(), 1);
    let weights = &loaded["weights"];
    assert_eq!(weights.shape(), &[2, 2]);
    assert_eq!(words(weights), payload);
    let product = weights.matmul(bf16(&[2.0, 3.0], &[2, 1])).unwrap();
    check_bf16(&product, &[2, 1], &[-4.0, 7.5], 0.0);
}

fn region_file(address: usize) -> Option<Vec<u8>> {
    let mut buffer = [0; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: query this process with a writable buffer of the supplied length.
    // The address is only queried by the kernel, never dereferenced here.
    let length = unsafe {
        libc::proc_regionfilename(
            libc::getpid(),
            address as u64,
            buffer.as_mut_ptr().cast(),
            buffer.len() as u32,
        )
    };
    if length <= 0 {
        return None;
    }
    let end = buffer.iter().position(|&byte| byte == 0).unwrap();
    Some(buffer[..end].to_vec())
}

fn mapped_control(path: &Path, offset: usize, length: usize) -> Option<Vec<u8>> {
    let file = fs::File::open(path).unwrap();
    // SAFETY: the fixture is immutable while mapped and the caller supplies
    // its full file length and an in-bounds offset. This never borrows bytes
    // from the mapping. The region query returns an owned path before unmap.
    unsafe {
        let mapping = libc::mmap(
            std::ptr::null_mut(),
            length,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        );
        assert_ne!(mapping, libc::MAP_FAILED);
        let source = region_file(mapping.addr() + offset);
        assert_eq!(libc::munmap(mapping, length), 0);
        source
    }
}

fn safetensors_storage(load_stream: &Stream, consumer_stream: &Stream) {
    const WORDS: usize = 512 * 1024;
    const BYTES: usize = WORDS * size_of::<u16>();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.safetensors");
    let header = format!(
        r#"{{"weights":{{"dtype":"BF16","shape":[1024,512],"data_offsets":[0,{BYTES}]}}}}"#
    );
    // Align the payload to an Apple Silicon page so header alignment cannot
    // explain a destination allocation.
    let offset = 16 * 1024;
    let mut file = ((offset - 8) as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(offset, b' ');
    file.resize(offset + BYTES, 0);
    file[offset..offset + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
    file[offset + BYTES - 2..].copy_from_slice(&0x4000_u16.to_le_bytes());
    fs::write(&path, &file).unwrap();
    let mapped_path = mapped_control(&path, offset, file.len());
    let canonical_path = fs::canonicalize(&path).unwrap();
    assert_eq!(
        mapped_path.as_deref(),
        Some(canonical_path.as_os_str().as_bytes()),
        "the self-query must detect an actual file mapping"
    );
    drop(file);

    if load_stream != consumer_stream {
        let direct = Array::load_safetensors(&path).unwrap();
        let error = direct["weights"].eval().expect_err("direct GPU file load");
        assert!(
            error
                .to_string()
                .contains("[Load::eval_gpu] Not implemented")
        );
        println!("Safetensors direct GPU file load rejected: {error}");
    }

    synchronize(consumer_stream);
    synchronize(load_stream);
    memory::clear_cache().unwrap();
    let baseline = memory::active_memory().unwrap();
    let (weights, opened) = with_stream(load_stream, || {
        let mut loaded = Array::load_safetensors(&path).unwrap();
        let weights = loaded.remove("weights").unwrap();
        let opened = memory::active_memory().unwrap() - baseline;
        weights.eval().unwrap();
        synchronize(load_stream);
        (weights, opened)
    });
    assert_eq!(weights.dtype(), Dtype::Bfloat16);
    assert_eq!(weights.nbytes(), BYTES);
    assert_eq!(opened, 0, "opening should leave the payload lazy");
    let evaluated = memory::active_memory().unwrap() - baseline;
    assert_eq!(evaluated, BYTES, "expected one payload-sized MLX buffer");

    memory::reset_peak_memory().unwrap();
    let sum = weights.sum(None).unwrap();
    sum.eval().unwrap();
    synchronize(consumer_stream);
    let consumed = memory::active_memory().unwrap() - baseline;
    let peak = memory::peak_memory().unwrap() - baseline;
    assert_eq!(sum.item_cast::<f32>(), 3.0);
    assert!(
        peak < 2 * BYTES,
        "consumer allocated another payload-sized buffer"
    );
    // SAFETY: this borrows an evaluated, contiguous BF16 array. The handle
    // stays live through the region query and the pointer is never dereferenced.
    let pointer = unsafe { mlx_sys::mlx_array_data_bfloat16(weights.as_ptr()) };
    assert!(!pointer.is_null());
    let loaded_path = region_file(pointer.addr());
    assert_ne!(loaded_path, mapped_path);
    println!(
        "Safetensors bytes: payload={BYTES}, opened={opened}, evaluated={evaluated}, consumed={consumed}, consumption_peak={peak}"
    );
    println!(
        "Safetensors VM backing: positive control=source file, loaded payload={}",
        if loaded_path.is_none() {
            "anonymous"
        } else {
            "different file"
        }
    );
}

fn completed_matmul(stream: &Stream) {
    let input = Array::ones::<f32>(&[512, 512])
        .unwrap()
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
    input.eval().unwrap();
    synchronize(stream);
    let output = input.matmul(&input).unwrap();
    assert_eq!(output.dtype(), Dtype::Bfloat16);

    let start = Instant::now();
    transforms::async_eval([&output]).unwrap();
    let submitted = start.elapsed();
    synchronize(stream);
    let completed = start.elapsed();

    // Read back after measuring the completion boundary.
    let output_f32 = output.as_dtype(Dtype::Float32).unwrap();
    output_f32.eval().unwrap();
    let values = output_f32.try_as_slice::<f32>().unwrap();
    assert_eq!(values.len(), 512 * 512);
    assert!(values.iter().all(|&value| value == 512.0));
    println!("BF16 512×512 matmul: submitted {submitted:?}, completed {completed:?}");
}

#[test]
fn native_cpu() {
    assert_eq!(std::env::consts::ARCH, "aarch64");
    let stream = Stream::new_with_device(&Device::cpu());
    with_stream(&stream, || {
        tensor_ops();
        safetensors(&stream);
        safetensors_storage(&stream, &stream);
        completed_matmul(&stream);
        allocator_lifecycle(&stream);
    });
}

fn allocator_lifecycle(stream: &Stream) {
    synchronize(stream);
    memory::clear_cache().unwrap();
    memory::reset_peak_memory().unwrap();
    let baseline = memory::active_memory().unwrap();
    let initial_peak = memory::peak_memory().unwrap();
    let key = random::key(11).unwrap();
    let buffer = random::normal::<f32>(&[1024, 1024][..], None, None, &key).unwrap();
    buffer.eval().unwrap();
    synchronize(stream);
    let active = memory::active_memory().unwrap();
    let peak = memory::peak_memory().unwrap();
    assert!(active >= baseline + 4 * 1024 * 1024);
    assert!(peak >= active);
    assert!(peak > initial_peak);

    drop(buffer);
    drop(key);
    synchronize(stream);
    let released = memory::active_memory().unwrap();
    let cached = memory::cache_memory().unwrap();
    memory::clear_cache().unwrap();
    let cleared = memory::cache_memory().unwrap();
    memory::reset_peak_memory().unwrap();
    let reset_peak = memory::peak_memory().unwrap();
    assert!(released <= baseline);
    assert_eq!(cleared, 0);
    assert!(reset_peak <= released);
    assert!(reset_peak < peak);
    println!(
        "allocator bytes: baseline={baseline}, active={active}, peak={peak}, released={released}, cached={cached}, cleared={cleared}, reset_peak={reset_peak}"
    );
}

#[test]
#[cfg(feature = "metal")]
#[ignore = "opt-in on the M5 Pro reference Mac with RESUT_GPU_TESTS=1"]
fn reference_gpu() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let gpu = Device::gpu();
    let stream = Stream::new_with_device(&gpu);
    let cpu_stream = Stream::new_with_device(&Device::cpu());
    assert_eq!(stream.device().unwrap(), gpu);
    with_stream(&stream, || {
        tensor_ops();
        safetensors(&cpu_stream);
        safetensors_storage(&cpu_stream, &stream);
        completed_matmul(&stream);
        allocator_lifecycle(&stream);
    });
}

#[cfg(feature = "metal")]
fn metal_buffer_limit() -> usize {
    use mlx_sys::*;

    let mut limit = 0;
    // SAFETY: this block owns the native device and info handles, passes valid
    // out pointers and a NUL-terminated key, and frees both handles before
    // asserting any result. GPU index 0 matches Device::gpu() in this probe.
    let (info_status, size_status, free_info, free_device) = unsafe {
        let device = mlx_device_new_type(mlx_device_type__MLX_GPU, 0);
        let mut info = mlx_device_info_new();
        let info_status = mlx_device_info_get(&mut info, device);
        let size_status = if info_status == 0 {
            mlx_device_info_get_size(&mut limit, info, c"max_buffer_length".as_ptr())
        } else {
            info_status
        };
        (
            info_status,
            size_status,
            mlx_device_info_free(info),
            mlx_device_free(device),
        )
    };
    assert_eq!(
        (info_status, size_status, free_info, free_device),
        (0, 0, 0, 0)
    );
    assert!(limit > 0);
    limit
}

#[test]
#[cfg(feature = "metal")]
#[ignore = "opt-in on the M5 Pro reference Mac with RESUT_GPU_TESTS=1"]
fn reference_gpu_oversize() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::Command;

    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    let child_flag = "RESUT_G1_OVERSIZE_CHILD";
    if std::env::var_os(child_flag).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "reference_gpu_oversize",
                "--ignored",
                "--nocapture",
            ])
            .env(child_flag, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        println!("oversize child status: {}\n{stdout}{stderr}", output.status);
        let request = stdout
            .lines()
            .find_map(|line| line.strip_prefix("oversize request: "))
            .expect("child failed before submitting the oversized request");
        let (requested, limit) = request.split_once(" bytes, limit: ").unwrap();
        let limit = limit.strip_suffix(" bytes").unwrap();
        let diagnostic = format!(
            "Attempting to allocate {requested} bytes which is greater than the maximum allowed buffer size of {limit} bytes"
        );
        assert!(stdout.contains(&diagnostic) || stderr.contains(&diagnostic));
        const SIGABRT: i32 = 6;
        if !output.status.success() {
            assert_eq!(output.status.signal(), Some(SIGABRT));
            let stream = Stream::new_with_device(&Device::gpu());
            with_stream(&stream, || completed_matmul(&stream));
            println!("fresh-process Metal matmul passed after child abort");
        }
        return;
    }

    let gpu = Device::gpu();
    let stream = Stream::new_with_device(&gpu);
    assert_eq!(stream.device().unwrap(), gpu);
    let limit = metal_buffer_limit();
    let columns = 4096;
    let row_bytes = columns * size_of::<f32>();
    let rows = limit / row_bytes + 1;
    let bytes = rows.checked_mul(row_bytes).unwrap();
    assert!(bytes > limit && bytes - limit <= row_bytes);
    let shape = [
        i32::try_from(rows).unwrap(),
        i32::try_from(columns).unwrap(),
    ];
    with_stream(&stream, || {
        let scalar = Array::from_f32(1.0);
        let broadcast = mlx_rs::ops::broadcast_to(&scalar, &shape).unwrap();
        assert_eq!(broadcast.nbytes(), bytes);
        let array = broadcast.contiguous().unwrap();
        assert_eq!(array.nbytes(), bytes);
        println!("oversize request: {bytes} bytes, limit: {limit} bytes");
        let error = array
            .eval()
            .expect_err("oversize Metal buffer was evaluated");
        println!("synchronous error: {error}");
        drop(array);
        drop(broadcast);
        drop(scalar);
        completed_matmul(&stream);
        println!("same-process Metal matmul passed after rejection");
    });
}
