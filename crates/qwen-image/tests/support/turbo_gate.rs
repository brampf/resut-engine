//! User-approved Turbo limits for the pinned T2 evidence.
use super::TURBO_MANIFEST_SHA256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Exception,
    Fail,
}

pub struct Limits(toml::Value);

impl Limits {
    pub fn load() -> Self {
        let limits = Self(
            toml::from_str(include_str!(
                "../../../../docs/validation/tolerances-qwen-turbo.toml"
            ))
            .unwrap(),
        );
        assert_eq!(
            limits.0["manifest_sha256"].as_str(),
            Some(TURBO_MANIFEST_SHA256)
        );
        limits
    }

    pub fn fp32(&self, observed: f64, baseline: f64) -> (f64, Verdict) {
        evaluate(
            observed,
            baseline,
            self.0["fp32_multiplier"].as_float().unwrap(),
            None,
        )
    }

    pub fn isolated(
        &self,
        case: &str,
        stage: &str,
        metric: &str,
        observed: f64,
        baseline: f64,
    ) -> (f64, Verdict) {
        let exception = &self.0["isolated_exception"];
        let ceiling = if exception["case"].as_str() == Some(case)
            && exception["stage"].as_str() == Some(stage)
        {
            exception["ceilings"]
                .get(metric)
                .map(|value| value.as_float().unwrap())
        } else {
            None
        };
        evaluate(
            observed,
            baseline,
            self.0["isolated_bf16_multiplier"].as_float().unwrap(),
            ceiling,
        )
    }
}

fn evaluate(observed: f64, baseline: f64, multiplier: f64, ceiling: Option<f64>) -> (f64, Verdict) {
    assert!(baseline.is_finite() && baseline >= 0.);
    assert!(multiplier.is_finite() && multiplier > 0.);
    let limit = baseline * multiplier;
    let verdict = if !observed.is_finite() || observed < 0. {
        Verdict::Fail
    } else if observed <= limit {
        Verdict::Pass
    } else if ceiling.is_some_and(|cap| observed <= cap) {
        Verdict::Exception
    } else {
        Verdict::Fail
    };
    (limit, verdict)
}

#[test]
fn turbo_fp32_enforces_the_ceiling_and_exact_zero_baseline() {
    let limits = Limits::load();
    assert_eq!(limits.fp32(0.05, 1.), (0.05, Verdict::Pass));
    assert_eq!(limits.fp32(0.05_f64.next_up(), 1.).1, Verdict::Fail);
    assert_eq!(limits.fp32(0., 0.), (0., Verdict::Pass));
    assert_eq!(limits.fp32(0_f64.next_up(), 0.).1, Verdict::Fail);
}

#[test]
fn turbo_isolated_exceptions_are_scoped_and_capped() {
    let limits = Limits::load();
    assert_eq!(
        limits.isolated("pear", "text_encoder", "rmse", 1.25, 1.),
        (1.25, Verdict::Pass)
    );
    for (metric, ceiling) in [
        ("max_absolute", 3.2109375_f64),
        ("cosine_distance", 1.534378108815737e-3),
        ("max_channel_relative_l2", 0.10677959610270629),
        ("p99_channel_relative_l2", 0.10523451920295386),
    ] {
        let check = |case, stage, metric, value| {
            limits.isolated(case, stage, metric, value, ceiling / 2.).1
        };
        assert_eq!(
            check("native", "denoiser_01", metric, ceiling),
            Verdict::Exception
        );
        assert_eq!(
            check("native", "denoiser_01", metric, ceiling.next_up()),
            Verdict::Fail
        );
        assert_eq!(
            check("native", "denoiser_02", metric, ceiling),
            Verdict::Fail
        );
        assert_eq!(
            check("repairs", "denoiser_01", metric, ceiling),
            Verdict::Fail
        );
        assert_eq!(
            check("native", "denoiser_01", "rmse", ceiling),
            Verdict::Fail
        );
    }
}
