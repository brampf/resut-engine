#[path = "../../../tests/support/fp32_products.rs"]
mod probe;

use mlx_rs::{Device, Dtype, with_device};
use resut_model_mlx::precision::{Fp32Products, with_fp32_products};

#[test]
#[ignore = "RESUT_GPU_TESTS=1 and Metal hardware with accelerated FP32 products"]
fn fp32_products_switch_and_restore_on_metal() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    with_device(Device::gpu(), || {
        let (input32, exact32) = probe::identity_product(Dtype::Float32);
        assert_eq!(input32, exact32);
        let (input16, exact16) = probe::identity_product(Dtype::Bfloat16);
        assert_eq!(input16, exact16);
        with_fp32_products(Device::gpu(), Fp32Products::Accelerated, || {
            let (_, accelerated32) = probe::identity_product(Dtype::Float32);
            assert!(accelerated32 != exact32, "FP32 product bits did not change");
            let (_, accelerated16) = probe::identity_product(Dtype::Bfloat16);
            assert_eq!(accelerated16, exact16);
        });
        assert_eq!(probe::identity_product(Dtype::Float32).1, exact32);
        assert_eq!(probe::identity_product(Dtype::Bfloat16).1, exact16);
    });
}
