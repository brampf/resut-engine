use half::bf16;
use mlx_rs::{Array, Device, Dtype, with_device};
use resut_flux::{Geometry, Schedule};

#[test]
#[ignore = "set RESUT_GPU_TESTS=1 and select the opt-in tier on the reference Mac"]
fn metal_bf16_matmul_and_euler_boundaries() {
    assert_eq!(std::env::var("RESUT_GPU_TESTS").as_deref(), Ok("1"));
    with_device(Device::gpu(), || {
        let a = Array::from_slice(&[1.0, 2.0, 3.0, 4.0].map(bf16::from_f32), &[2, 2]);
        let product = a.matmul(&a).unwrap();
        assert_eq!(product.dtype(), Dtype::Bfloat16);
        assert_eq!(
            product.as_slice::<bf16>(),
            &[7.0, 10.0, 15.0, 22.0].map(bf16::from_f32)
        );
        let schedule = Schedule::new(Geometry::new(256, 256).unwrap(), 4).unwrap();
        let delta = schedule.sigmas[1] - schedule.sigmas[0];
        let updated = schedule
            .update(0, schedule.timesteps[0], &a, &product)
            .unwrap();
        let expected = [1.0, 2.0, 3.0, 4.0]
            .into_iter()
            .zip([7.0, 10.0, 15.0, 22.0])
            .map(|(x, v)| bf16::from_f32(x + bf16::from_f32(delta * v).to_f32()))
            .collect::<Vec<_>>();
        assert_eq!(updated.as_slice::<bf16>(), expected);
        assert!(
            schedule
                .update(1, schedule.timesteps[0], &a, &product)
                .is_err()
        );
    });
}
