//! Fill MLX-owned storage from checked Safetensors ranges.
use std::{ffi::c_void, mem::MaybeUninit, ptr};

use mlx_rs::{Array, Device, with_device};
use resut_contracts::DType;
use resut_model_mlx::{Result, invalid};
use resut_model_store::{WeightRange, WeightShard};

pub(super) fn tensor(shard: &WeightShard, index: usize) -> Result<Array> {
    let range = &shard.tensors()[index];
    with_device(Device::cpu(), || {
        // SAFETY: the reader initializes the whole slice on success and keeps
        // the allocation private until the identity fence passes.
        unsafe { filled(range, |dst| Ok(shard.read_tensor_into(index, dst)?)) }
    })
}

unsafe extern "C" {
    fn resut_mlx_weight_buffer(
        shape: *const i32,
        rank: usize,
        bytes: usize,
        bf16: bool,
        destination: *mut *mut c_void,
    ) -> mlx_sys::mlx_array;
}

/// The fill callback must initialize every byte on success and cannot publish the array.
unsafe fn filled(
    range: &WeightRange,
    fill: impl FnOnce(&mut [MaybeUninit<u8>]) -> Result<()>,
) -> Result<Array> {
    let width = match range.dtype {
        DType::Bf16 => 2,
        DType::F32 => 4,
        _ => return Err(invalid("unexpected direct weight type")),
    };
    let bytes = usize::try_from(range.len)?;
    let size = range.shape.iter().try_fold(width, |size: usize, &dim| {
        size.checked_mul(usize::try_from(dim).ok()?)
    });
    if size != Some(bytes) || bytes == 0 || bytes > isize::MAX as usize {
        return Err(invalid("invalid direct weight size"));
    }
    let mut dst = ptr::null_mut();
    // SAFETY: MLX reads the supplied shape synchronously and returns an owned
    // array and its exclusive, writable allocation of validated size.
    let handle = unsafe {
        resut_mlx_weight_buffer(
            range.shape.as_ptr(),
            range.shape.len(),
            bytes,
            width == 2,
            &mut dst,
        )
    };
    if handle.ctx.is_null() {
        return Err(invalid("MLX could not allocate the direct weight"));
    }
    // SAFETY: the successful result is an owned array. No other handle or
    // scheduled work sees the allocation while fill has exclusive access.
    let array = unsafe { Array::from_ptr(handle) };
    fill(unsafe { std::slice::from_raw_parts_mut(dst.cast(), bytes) })?;
    Ok(array)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_allocation_preserves_bf16_and_f32_bits() {
        with_device(Device::cpu(), || {
            for (dtype, len) in [(DType::Bf16, 8), (DType::F32, 16)] {
                let range = WeightRange {
                    name: "weights".into(),
                    shape: vec![2, 2],
                    start: 0,
                    len,
                    dtype,
                    cast: false,
                };
                // SAFETY: the test initializes the entire destination.
                let a = unsafe {
                    filled(&range, |dst| {
                        for (i, byte) in dst.iter_mut().enumerate() {
                            byte.write(i as u8);
                        }
                        Ok(())
                    })
                }
                .unwrap();
                assert_eq!(a.shape(), &[2, 2]);
                if dtype == DType::Bf16 {
                    let bits = a.try_as_slice::<half::bf16>().unwrap();
                    assert_eq!(bits[3].to_bits(), 0x0706);
                } else {
                    let bits = a.try_as_slice::<f32>().unwrap();
                    assert_eq!(bits[3].to_bits(), 0x0f0e_0d0c);
                }
            }
        });
    }
    #[test]
    fn failed_fill_never_returns_the_partially_initialized_array() {
        let range = WeightRange {
            name: "weights".into(),
            shape: vec![2],
            start: 0,
            len: 4,
            dtype: DType::Bf16,
            cast: false,
        };
        // SAFETY: the partial write reports failure, so no array may escape.
        let result = unsafe {
            filled(&range, |dst| {
                dst[0].write(0x80);
                Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into())
            })
        };
        let error = result.unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
    }
}
