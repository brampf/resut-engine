//! Load checked tensor ranges as file-backed views or directly into MLX buffers.

mod direct;

use std::{
    collections::HashMap,
    ffi::c_void,
    fs::File,
    io,
    os::fd::AsRawFd,
    ptr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use mlx_rs::{Array, Device, with_device};
use resut_model_store::{WeightRange, WeightShard};

use resut_model_mlx::{Result, invalid, ops::Weights};

pub fn load(shards: &[WeightShard]) -> Result<Weights> {
    load_shards(shards.iter(), mapped_or_buffered, || Ok(()))
}

pub fn cached(
    weights: &resut_model_store::CachedWeights,
    role: resut_contracts::ComponentRole,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Weights> {
    load_shards(weights.shards(role), mapped_or_buffered, checkpoint)
}

/// Read tensors in file order into their final, MLX-owned allocations.
pub fn load_direct<'a>(
    shards: impl Iterator<Item = &'a WeightShard>,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Weights> {
    load_shards(shards, direct::tensor, checkpoint)
}

fn load_shards<'a>(
    shards: impl Iterator<Item = &'a WeightShard>,
    read: impl Fn(&WeightShard, usize) -> Result<Array>,
    checkpoint: impl FnMut() -> Result<()>,
) -> Result<Weights> {
    let tensors = shards.flat_map(|shard| {
        shard
            .tensors()
            .iter()
            .enumerate()
            .map(move |(i, range)| (range.name.as_str(), (shard, i)))
    });
    load_tensors(tensors, |(shard, i)| read(shard, i), checkpoint)
}

fn load_tensors<'a, T>(
    tensors: impl Iterator<Item = (&'a str, T)>,
    mut read: impl FnMut(T) -> Result<Array>,
    mut checkpoint: impl FnMut() -> Result<()>,
) -> Result<Weights> {
    let mut weights = HashMap::new();

    for (name, tensor) in tensors {
        checkpoint()?;
        let array = read(tensor)?;
        if weights.insert(name.to_owned(), array).is_some() {
            return Err(invalid(format!("duplicate coefficient {name}")));
        }
    }
    Ok(Weights::from_named_arrays(weights))
}

fn mapped_or_buffered(shard: &WeightShard, index: usize) -> Result<Array> {
    if let Some(file) = shard.mapped_file() {
        tensor(file, &shard.tensors()[index])
    } else {
        buffered(shard, index)
    }
}

fn buffered(shard: &WeightShard, index: usize) -> Result<Array> {
    use resut_contracts::DType;
    let range = &shard.tensors()[index];
    let elements = range.shape.iter().map(|&n| n as usize).product();
    with_device(Device::cpu(), || {
        if range.dtype == DType::F32 && !range.cast {
            let values =
                shard.read_tensor(index, Vec::with_capacity(elements), |values, bytes| {
                    values.extend(
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&b| f32::from_le_bytes(b)),
                    )
                })?;
            Ok(Array::from_slice(&values, &range.shape))
        } else if range.dtype == DType::Bf16 || range.cast {
            let values =
                shard.read_tensor(index, Vec::with_capacity(elements), |values, bytes| {
                    values.extend(
                        bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&b| half::bf16::from_bits(u16::from_le_bytes(b))),
                    )
                })?;
            Ok(Array::from_slice(&values, &range.shape))
        } else {
            Err(invalid("unexpected active weight type"))
        }
    })
}

fn tensor(file: &File, range: &WeightRange) -> Result<Array> {
    with_device(Device::cpu(), || map_tensor(file, range))
}

fn map_tensor(file: &File, range: &WeightRange) -> Result<Array> {
    // SAFETY: sysconf has no pointer arguments.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
    if page == 0 {
        return Err(invalid("system page size is zero"));
    }
    let skip = range.start % page;
    let offset = libc::off_t::try_from(range.start - skip)?;
    let len = usize::try_from(range.len + skip)?;
    let base_shape = [i32::try_from(len / 2)?];
    let mut stride = 1_i64;
    let mut strides = vec![0; range.shape.len()];
    for (&dim, axis_stride) in range.shape.iter().zip(&mut strides).rev() {
        *axis_stride = stride;
        stride *= i64::from(dim);
    }

    // SAFETY: the sealed shard is open read-only, offset is page-aligned,
    // and its validated header bounds the mapping within the file.
    let address = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            offset,
        )
    };
    if address == libc::MAP_FAILED {
        return Err(io::Error::last_os_error().into());
    }
    let released = Arc::new(AtomicBool::new(false));
    let payload = Box::into_raw(Box::new(Mapping {
        address,
        len,
        released: Arc::clone(&released),
    }))
    .cast::<c_void>();

    // SAFETY: the page-aligned base covers base_shape BF16 elements.
    // MLX owns payload after successful construction and invokes release
    // after the last array or view using the mapping is released.
    let handle = unsafe {
        mlx_sys::mlx_array_new_data_managed_payload(
            address,
            base_shape.as_ptr(),
            1,
            mlx_sys::mlx_dtype__MLX_BFLOAT16,
            payload,
            Some(release),
        )
    };
    if handle.ctx.is_null() {
        if !released.load(Ordering::Acquire) {
            // SAFETY: no handle retained the payload on this failure.
            unsafe { release(payload) };
        }
        return Err(invalid("MLX could not map the BF16 weight"));
    }
    // SAFETY: handle is a valid, independently owned MLX array handle.
    let base = unsafe { Array::from_ptr(handle) };
    Ok(base.as_strided(
        range.shape.as_slice(),
        strides.as_slice(),
        (skip / 2) as usize,
    )?)
}

struct Mapping {
    address: *mut c_void,
    len: usize,
    released: Arc<AtomicBool>,
}

unsafe extern "C" fn release(payload: *mut c_void) {
    // SAFETY: MLX passes back the unique boxed payload. The mapping remains
    // valid until this callback, including while any lazy views hold it.
    let mapping = unsafe { Box::from_raw(payload.cast::<Mapping>()) };
    mapping.released.store(true, Ordering::Release);
    // SAFETY: this is the original mmap address and length, released once.
    unsafe { libc::munmap(mapping.address, mapping.len) };
}

#[cfg(test)]
mod tests {
    use std::io::{Seek, SeekFrom, Write};

    use super::*;

    #[test]
    fn cancellation_and_pressure_stop_loading_between_tensors() {
        for kind in [io::ErrorKind::Interrupted, io::ErrorKind::OutOfMemory] {
            let reads = std::cell::Cell::new(0);
            let result = load_tensors(
                [("first", 1), ("second", 2)].into_iter(),
                |value| {
                    reads.set(reads.get() + 1);
                    Ok(Array::from_int(value))
                },
                || {
                    if reads.get() != 0 {
                        return Err(io::Error::from(kind).into());
                    }
                    Ok(())
                },
            );
            let error = result.err().expect("checkpoint should abort loading");
            assert_eq!(error.downcast_ref::<io::Error>().unwrap().kind(), kind);
            assert_eq!(reads.get(), 1);
        }
    }

    #[test]
    fn bf16_view_preserves_bits_and_lives_past_the_shard_handle() {
        // SAFETY: sysconf has no pointer arguments.
        let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let start = page + 18;
        let bits = [0x3f80_u16, 0x8000, 0x0001, 0xc010];
        let mut shard = tempfile::NamedTempFile::new().unwrap();
        shard.as_file_mut().seek(SeekFrom::Start(start)).unwrap();
        for value in bits {
            shard.as_file_mut().write_all(&value.to_le_bytes()).unwrap();
        }
        let read_only = File::open(shard.path()).unwrap();
        let view = tensor(
            &read_only,
            &WeightRange {
                name: "weights".into(),
                shape: vec![2, 2],
                start,
                len: 8,
                dtype: resut_contracts::DType::Bf16,
                cast: false,
            },
        )
        .unwrap();
        drop(read_only);
        drop(shard);
        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(
            view.try_as_slice::<half::bf16>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            bits,
        );
    }
}
