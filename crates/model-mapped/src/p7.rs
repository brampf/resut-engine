//! Branch-local staged weight experiment. Only participating adapters use it.
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    mem::MaybeUninit,
    ptr,
    sync::OnceLock,
};

use mlx_rs::{Array, Device, with_device};
use resut_contracts::{ComponentRole, DType};
use resut_model_mlx::{Result, invalid, ops::Weights};
use resut_model_store::{WeightRange, WeightShard};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Mapped,
    Keep,
    Buffered,
    KeepBuffered,
    Preread,
}

impl Variant {
    pub fn buffered(self) -> bool {
        matches!(self, Self::Buffered | Self::KeepBuffered)
    }

    fn keep(self) -> bool {
        matches!(self, Self::Keep | Self::KeepBuffered)
    }

    fn selected() -> Result<Self> {
        static VARIANT: OnceLock<std::result::Result<Variant, &'static str>> = OnceLock::new();
        (*VARIANT.get_or_init(|| match std::env::var("RESUT_P7_VARIANT") {
            Err(std::env::VarError::NotPresent) => Ok(Self::Mapped),
            Ok(value) => match value.as_str() {
                "mapped" => Ok(Self::Mapped),
                "keep" => Ok(Self::Keep),
                "buffered" => Ok(Self::Buffered),
                "keep-buffered" => Ok(Self::KeepBuffered),
                "preread" => Ok(Self::Preread),
                _ => Err("invalid RESUT_P7_VARIANT"),
            },
            Err(_) => Err("invalid RESUT_P7_VARIANT"),
        }))
        .map_err(invalid)
    }

    pub(super) fn tensor(self, shard: &WeightShard, index: usize) -> Result<Array> {
        let range = &shard.tensors()[index];
        if self.buffered() && !range.cast {
            return with_device(Device::cpu(), || {
                // SAFETY: read_tensor_into initializes the entire byte slice on
                // success and never reads from it or publishes the array.
                unsafe { filled(range, |dst| Ok(shard.read_tensor_into(index, dst)?)) }
            });
        }
        if let Some(file) = shard.mapped_file() {
            if self == Self::Preread {
                shard.read_tensor(index, |_| {})?;
            }
            return super::tensor(file, range);
        }
        super::buffered(shard, index)
    }
}

/// The worker owns these weights with the verified pipeline handle.
pub struct StagedWeights {
    variant: Variant,
    keep_this_job: Cell<bool>,
    kept: RefCell<[Option<Weights>; 2]>,
}

impl StagedWeights {
    pub fn new() -> Result<Self> {
        let variant = Variant::selected()?;
        Ok(Self {
            variant,
            keep_this_job: Cell::new(variant.keep()),
            kept: RefCell::default(),
        })
    }

    pub fn begin_job(&self) {
        self.keep_this_job.set(self.variant.keep());
    }

    /// Live stages own their array handles through the evaluated stage boundary.
    pub fn release(&self) -> bool {
        if !self.variant.keep() {
            return false;
        }
        self.keep_this_job.set(false);
        let mut kept = self.kept.borrow_mut();
        let released = kept.iter().any(Option::is_some);
        *kept = [None, None];
        released
    }

    pub fn component(
        &self,
        role: ComponentRole,
        retain: bool,
        load: impl FnOnce(Variant) -> Result<Weights>,
    ) -> Result<Weights> {
        let slot = match role {
            ComponentRole::TextEncoder if retain => 0,
            ComponentRole::Transformer if retain => 1,
            _ => return load(self.variant),
        };
        if !self.keep_this_job.get() {
            return load(self.variant);
        }
        if let Some(kept) = &self.kept.borrow()[slot] {
            return Ok(kept.clone());
        }
        // Loading calls back into the worker for pressure and cancellation.
        let weights = load(self.variant)?;
        if self.keep_this_job.get() {
            self.kept.borrow_mut()[slot] = Some(weights.clone());
        }
        Ok(weights)
    }
}

unsafe extern "C" {
    fn resut_p7_buffer(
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
        resut_p7_buffer(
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
    fn pressure_discards_kept_weights_and_prevents_reinsertion_in_this_job() {
        let staged = StagedWeights {
            variant: Variant::Keep,
            keep_this_job: Cell::new(true),
            kept: RefCell::default(),
        };
        let empty = |_| Ok(Weights::from_named_arrays(Default::default()));
        staged
            .component(ComponentRole::TextEncoder, true, empty)
            .unwrap();
        staged
            .component(ComponentRole::Transformer, true, |variant| {
                assert!(staged.release());
                empty(variant)
            })
            .unwrap();
        assert!(!staged.release());
        staged.begin_job();
        staged
            .component(ComponentRole::Transformer, true, empty)
            .unwrap();
        staged
            .component(ComponentRole::Transformer, true, |_| panic!("cache miss"))
            .unwrap();
        assert!(staged.release());
    }
}
