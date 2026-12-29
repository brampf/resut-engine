//! Scoped selection of the pinned MLX FP32 product kernels.
use mlx_rs::{Device, Stream, with_stream};
use std::sync::atomic::{AtomicBool, Ordering};

pub const ACCELERATED_FP32_PRODUCTS: &str = "accelerated_fp32_products";

#[derive(Clone, Copy)]
pub enum Fp32Products {
    Exact,
    Accelerated,
}

unsafe extern "C" {
    fn resut_mlx_set_accelerated_fp32_products(enabled: bool) -> bool;
}

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Select products for synchronous work on a dedicated MLX stream.
/// The caller must exclusively own MLX product evaluation in the process for
/// this scope. Evaluate or drop all graphs before returning, including any
/// arrays passed to observers. No lazy graphs may escape through the result.
pub fn with_fp32_products<T>(device: Device, mode: Fp32Products, work: impl FnOnce() -> T) -> T {
    let stream = Stream::new_with_device(&device);
    assert!(
        !ACTIVE.swap(true, Ordering::AcqRel),
        "overlapping or nested FP32 product scopes"
    );
    // SAFETY: the patched native function exchanges an atomic bool and cannot
    // throw. The caller has exclusive use of MLX products for the scope.
    unsafe { resut_mlx_set_accelerated_fp32_products(matches!(mode, Fp32Products::Accelerated)) };
    let guard = RestoreExact(stream);
    with_stream(&guard.0, work)
}

struct RestoreExact(Stream);

impl Drop for RestoreExact {
    fn drop(&mut self) {
        // Work-local graphs have dropped by now. Drain the still-live stream
        // before restoring exact products, including during unwinding.
        // SAFETY: the guard owns this stream handle and the C API catches MLX
        // exceptions. A failed drain cannot establish a safe handoff.
        unsafe {
            if mlx_sys::mlx_synchronize(self.0.as_ptr()) != 0 {
                eprintln!("Failed to synchronize the MLX FP32 product scope");
                std::process::abort();
            }
            resut_mlx_set_accelerated_fp32_products(false);
        }
        ACTIVE.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io, panic::catch_unwind};

    // Keep probes in one test because the native selection is process-wide.
    #[test]
    fn product_scope_restores_exact_on_every_exit() {
        fn assert_native_setting(expected: bool) {
            // SAFETY: the test owns the product scope and uses only the CPU.
            assert_eq!(
                unsafe { resut_mlx_set_accelerated_fp32_products(expected) },
                expected
            );
        }

        assert_native_setting(false);
        with_fp32_products(Device::cpu(), Fp32Products::Exact, || {
            assert_native_setting(false)
        });
        with_fp32_products(Device::cpu(), Fp32Products::Accelerated, || {
            assert_native_setting(true)
        });
        assert_native_setting(false);
        for kind in [
            io::ErrorKind::Other,
            io::ErrorKind::Interrupted,
            io::ErrorKind::TimedOut,
        ] {
            let error = with_fp32_products(Device::cpu(), Fp32Products::Accelerated, || {
                assert_native_setting(true);
                Err::<(), _>(io::Error::from(kind))
            });
            assert_eq!(error.unwrap_err().kind(), kind);
            assert_native_setting(false);
        }
        assert!(
            catch_unwind(|| {
                with_fp32_products(Device::cpu(), Fp32Products::Accelerated, || {
                    panic!("test unwind")
                })
            })
            .is_err()
        );
        assert_native_setting(false);
        with_fp32_products(Device::cpu(), Fp32Products::Accelerated, || {
            assert!(
                catch_unwind(|| with_fp32_products(Device::cpu(), Fp32Products::Exact, || ()))
                    .is_err()
            );
            assert!(
                std::thread::spawn(|| with_fp32_products(
                    Device::cpu(),
                    Fp32Products::Exact,
                    || ()
                ))
                .join()
                .is_err()
            );
            assert_native_setting(true);
        });
        assert_native_setting(false);
    }
}
