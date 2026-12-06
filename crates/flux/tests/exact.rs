mod common;

use half::bf16;
use mlx_rs::{Device, with_device};
use resut_flux::{Geometry, Schedule, text_positions};
use serde_json::Value;

use common::{digest, fixture, geometry, root};

fn ints(values: impl IntoIterator<Item = i32>) -> String {
    digest(
        values
            .into_iter()
            .flat_map(|x| i64::from(x).to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn floats(values: &[f32]) -> String {
    digest(
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

#[test]
fn packed_positions_and_schedules_match_all_three_cases() {
    with_device(Device::cpu(), || {
        for (name, case) in fixture()["cases"].as_object().unwrap() {
            let stages = &case["stages"];
            let geometry = geometry(case);
            assert_eq!(
                ints(geometry.image_positions().into_iter().flatten()),
                stages["image_positions"]["sha256"],
                "{name} image positions"
            );
            assert_eq!(
                ints(text_positions().into_iter().flatten()),
                stages["text_positions"]["sha256"],
                "{name} text positions"
            );
            let schedule = Schedule::new(geometry, case["steps"].as_u64().unwrap() as u16).unwrap();
            assert_eq!(
                floats(&schedule.timesteps),
                stages["timesteps"]["sha256"],
                "{name} timesteps"
            );
            assert_eq!(
                floats(&schedule.sigmas),
                stages["sigmas"]["sha256"],
                "{name} sigmas"
            );
            for step in [0, 2, 3] {
                let key = format!("model_time_{step:02}");
                let time = Schedule::model_time(schedule.timesteps[step]);
                let time_bits = time.as_slice::<bf16>()[0].to_bits();
                assert_eq!(
                    digest(time_bits.to_le_bytes()),
                    stages[key]["sha256"],
                    "{name} step {step}"
                );
            }
        }
        assert!(Geometry::new(0, 256).is_err());
        assert!(Geometry::new(255, 256).is_err());
        assert!(Schedule::new(Geometry::new(256, 256).unwrap(), 0).is_err());
    });
}

#[test]
fn serialized_small_case_noise_preserves_the_original_bf16_bits() {
    with_device(Device::cpu(), || {
        let cases = fixture();
        for name in ["pear", "boat"] {
            let case = &cases["cases"][name];
            let stage = &case["stages"]["initial_noise"];
            let path = root()
                .join("tests/fixtures/reference")
                .join(stage["file"].as_str().unwrap());
            let bytes = std::fs::read(path).unwrap();
            let geometry = geometry(case);
            let noise = geometry.noise_from_bytes(&bytes).unwrap();
            let actual: Vec<_> = noise
                .as_slice::<bf16>()
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            let shape: Vec<_> = stage["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(Value::as_i64)
                .map(|v| v.unwrap() as i32)
                .collect();
            assert_eq!(noise.shape(), shape);
            assert_eq!(actual, bytes);
            assert_eq!(digest(actual), stage["sha256"]);
            assert!(geometry.noise_from_bytes(&bytes[2..]).is_err());
            let mut nonfinite = bytes;
            nonfinite[..2].copy_from_slice(&0x7f80_u16.to_le_bytes());
            assert!(geometry.noise_from_bytes(&nonfinite).is_err());
        }
    });
}
