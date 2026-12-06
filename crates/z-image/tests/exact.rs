mod common;

use mlx_rs::{Device, with_device};
use resut_z_image::{Geometry, Schedule};

use common::{digest, exact_schedule, fixture, floats_bytes, geometry, root};

#[test]
fn schedule_and_small_noise_fixtures_are_bit_exact() {
    with_device(Device::cpu(), || {
        for (name, case) in fixture()["cases"].as_object().unwrap() {
            let schedule = Schedule::new(case["steps"].as_u64().unwrap() as u16).unwrap();
            exact_schedule(case, &schedule);
            for (step, &time) in schedule.timesteps.iter().enumerate() {
                let meta = &case["stages"][format!("model_time_{step:02}")];
                if !meta.is_null() {
                    let actual = Schedule::model_time(time);
                    assert_eq!(
                        digest(floats_bytes(actual.as_slice())),
                        meta["sha256"],
                        "{name}/{step}"
                    );
                }
            }

            let meta = &case["stages"]["initial_noise"];
            if let Some(file) = meta["file"].as_str() {
                let bytes =
                    std::fs::read(root().join("tests/fixtures/reference").join(file)).unwrap();
                let noise = geometry(case).noise_from_bytes(&bytes).unwrap();
                assert_eq!(digest(&bytes), meta["sha256"], "{name}");
                assert_eq!(floats_bytes(noise.as_slice()), bytes, "{name}");
            }
        }
    });
}

#[test]
fn malformed_noise_and_geometry_are_rejected() {
    assert!(Geometry::new(17, 16).is_err());
    let geometry = Geometry::new(16, 16).unwrap();
    assert!(geometry.noise_from_bytes(&[0; 255]).is_err());
    let mut bytes = [0; 256];
    bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(geometry.noise_from_bytes(&bytes).is_err());
    assert!(Schedule::new(1).is_err());
}
