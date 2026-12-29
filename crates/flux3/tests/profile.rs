use resut_contracts::{DType, ErrorCode, GenerationRequest, ModelState, Profile};
use resut_flux3::{
    Geometry, TEXT_LIMIT,
    service::{PROFILE, text_allowance},
};
use resut_model_mlx::precision::Fp32Products;
use serde_json::json;

fn request(w: u64, h: u64, parameters: serde_json::Value) -> GenerationRequest {
    serde_json::from_value(json!({
        "request_revision":1,"task":"text_to_image","model":PROFILE.model,"revision":PROFILE.revision,
        "prompt":"  cup on a table\n","width":w,"height":h,"seed":"0123456789abcdef",
        "profile":"reference","parameters":parameters
    })).unwrap()
}

#[test]
fn discovery_and_effective_settings_describe_the_distilled_profile() {
    let cap = PROFILE.capability(ModelState::Absent, None);
    assert_eq!(cap.max_prompt_tokens.unwrap().get(), 8192);
    assert_eq!(cap.steps.min.get(), 16);
    assert_eq!(cap.steps.max.get(), 16);
    assert_eq!(cap.guidance, None);
    assert_eq!(cap.precision, [DType::Bf16]);
    assert_eq!(cap.profiles, [Profile::Reference]);
    assert_eq!(cap.max_image_area.unwrap().get(), 4_194_304);
    assert_eq!(cap.width, cap.height);
    assert_eq!(
        (
            cap.width.min.get(),
            cap.width.max.get(),
            cap.width.multiple_of.get()
        ),
        (256, 2560, 16)
    );
    for (w, h) in [
        (256, 256),
        (256, 320),
        (1024, 1008),
        (1280, 720),
        (1344, 768),
        (1536, 1024),
        (1920, 1088),
        (1440, 2560),
        (2560, 1440),
        (2048, 2048),
    ] {
        let r = request(w, h, json!({}));
        let s = PROFILE.settings(&r, None).unwrap();
        assert_eq!(s.steps.get(), 16);
        assert_eq!(s.guidance.get(), 0.);
        assert_eq!(s.scheduler.as_str(), "flux3_flow_map");
        assert_eq!(s.seed, r.seed);
        assert_eq!(s.precision.len(), 5);
        for c in s.precision {
            let expected = match c.component.as_str() {
                "text_encoder" | "denoiser" => (DType::Bf16, DType::F32),
                "scheduler" | "vae" | "pixels" => (DType::F32, DType::F32),
                _ => panic!(),
            };
            assert_eq!((c.weights, c.arithmetic), expected);
            assert_eq!(c.accumulator, DType::F32);
        }
    }
}

#[test]
fn effective_products_follow_image_area() {
    for (width, height, accelerated) in [
        (256, 256, true),
        (1920, 1088, true),
        (1088, 1920, true),
        (2560, 816, true),
        (1920, 1104, false),
        (2560, 1440, false),
        (1440, 2560, false),
        (2048, 2048, false),
    ] {
        assert_eq!(
            matches!(
                PROFILE.fp32_products(width, height),
                Fp32Products::Accelerated
            ),
            accelerated,
            "{width}x{height}"
        );
        let settings = PROFILE
            .settings(&request(width, height, json!({})), None)
            .unwrap();
        let expected = if accelerated {
            json!({"accelerated_fp32_products": true})
        } else {
            json!({})
        };
        assert_eq!(
            serde_json::to_value(&settings.optimizations).unwrap(),
            expected,
            "{width}x{height}"
        );
    }
}

#[test]
fn invalid_options_and_dimensions_are_rejected_without_assets() {
    for (field, params) in [
        ("guidance", json!({"guidance":0})),
        ("guidance", json!({"guidance":1})),
        ("steps", json!({"steps":15})),
        ("steps", json!({"steps":17})),
        ("scheduler", json!({"scheduler":"flux2_euler"})),
        (
            "optimizations",
            json!({"optimizations":{"accelerated_fp32_products":false}}),
        ),
        ("precision", json!({"precision":"u4"})),
        ("precision", json!({"precision":"u8"})),
        ("precision", json!({"precision":"f16"})),
    ] {
        let error = PROFILE
            .settings(&request(256, 256, params), None)
            .unwrap_err();
        assert_eq!(
            error.context.field.unwrap().as_str(),
            format!("/parameters/{field}")
        );
        assert_eq!(
            error.code,
            if field == "steps" {
                ErrorCode::InvalidInput
            } else {
                ErrorCode::UnsupportedCapability
            }
        );
    }
    for (w, h) in [
        (255, 256),
        (256, 240),
        (1920, 1080),
        (1000, 512),
        (2576, 256),
        (256, 2576),
        (2560, 1648),
        (2064, 2048),
    ] {
        assert!(PROFILE.settings(&request(w, h, json!({})), None).is_err());
    }
}

#[test]
fn low_seed_word_and_padded_workspace() {
    let g = Geometry::new(256, 256).unwrap();
    assert_eq!(g.noise(42), g.noise((1 << 32) + 42));
    assert_ne!(g.noise(42), g.noise(43));
    assert!(text_allowance(80) < text_allowance(160));
    assert!(text_allowance(160) < text_allowance(TEXT_LIMIT));
}

#[test]
fn fp32_admission_covers_widening_and_keeps_default_budget_headroom() {
    // Includes fallback loading even if the sealed tensor views are unavailable.
    let converted = 17_192_561_420_u64;
    let transformer = 9_756_533_120_u64;
    for (w, h) in [
        (256, 256),
        (1024, 1024),
        (2560, 1440),
        (1440, 2560),
        (2048, 2048),
    ] {
        let image_plan = converted + PROFILE.activation_bytes(w, h, DType::Bf16);
        let plan = image_plan + text_allowance(TEXT_LIMIT) + resut_model_mlx::service::CACHE_BYTES;
        assert!(image_plan >= 3 * transformer);
        assert!(plan < 48 << 30);
        // After the transformer drops, cover the whole decoder including
        // its weights, even without the text or allocator reserves.
        assert!(image_plan >= (2 << 30) + 10 * 1024 * w * h);
    }
}

#[test]
fn every_aligned_pair_matches_the_advertised_area_limit() {
    let cap = PROFILE.capability(ModelState::Absent, None);
    let mut r = request(256, 256, json!({}));
    for w in (256..=2560).step_by(16) {
        for h in (256..=2560).step_by(16) {
            r.width = resut_contracts::Positive::new(w).unwrap();
            r.height = resut_contracts::Positive::new(h).unwrap();
            assert_eq!(
                PROFILE.settings(&r, None).is_ok(),
                w * h <= cap.max_image_area.unwrap().get(),
                "{w}x{h}"
            );
        }
    }
}
