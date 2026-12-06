use std::{fmt::Debug, fs, path::Path};

use resut_contracts::*;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::json;

fn assert_matrix<State, Transition>(
    family: &str,
    states: &[State],
    matrix: &[&str],
    construct: impl Fn(State, State) -> Option<Transition>,
) where
    State: Copy + Debug + Serialize,
    Transition: Debug + DeserializeOwned + Serialize,
{
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../schemas/v1/{family}-transition.schema.json"));
    let schema = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let validator = jsonschema::draft202012::new(&schema).unwrap();
    assert_eq!(states.len(), matrix.len());
    for (&from, row) in states.iter().zip(matrix) {
        assert_eq!(states.len(), row.len());
        for (&to, expected) in states.iter().zip(row.bytes()) {
            assert!(matches!(expected, b'Y' | b'-'));
            let allowed = expected == b'Y';
            let pair = json!({"from": from, "to": to});
            assert_eq!(
                validator.is_valid(&pair),
                allowed,
                "schema {from:?} → {to:?}"
            );
            let decoded = serde_json::from_value::<Transition>(pair.clone());
            assert_eq!(decoded.is_ok(), allowed, "decode {from:?} → {to:?}");
            let transition = construct(from, to);
            assert_eq!(transition.is_some(), allowed, "construct {from:?} → {to:?}");
            if let Some(transition) = transition {
                assert_eq!(serde_json::to_value(transition).unwrap(), pair);
            }
        }
    }
}

#[test]
fn all_49_job_state_pairs() {
    use JobState::*;
    let states = [
        Queued,
        Running,
        Cancelling,
        Succeeded,
        Failed,
        Cancelled,
        Interrupted,
    ];
    assert_eq!(JobState::ALL, states);
    assert_matrix(
        "job",
        &states,
        &[
            "-Y--YYY", "--YYY-Y", "-----YY", "-------", "-------", "-------", "-------",
        ],
        JobTransition::new,
    );
    assert_eq!(
        states
            .into_iter()
            .filter(|state| state.is_terminal())
            .collect::<Vec<_>>(),
        [Succeeded, Failed, Cancelled, Interrupted]
    );
}

#[test]
fn all_36_model_state_pairs() {
    use ModelState::*;
    let states = [Absent, Available, Loading, Resident, Unloading, Error];
    assert_eq!(ModelState::ALL, states);
    assert_matrix(
        "model",
        &states,
        &["-Y----", "Y-Y--Y", "-Y-Y-Y", "----YY", "-Y---Y", "YY----"],
        ModelTransition::new,
    );
}

#[test]
fn all_25_daemon_state_pairs() {
    use DaemonState::*;
    let states = [Stopped, Starting, Ready, Draining, Stopping];
    assert_eq!(DaemonState::ALL, states);
    assert_matrix(
        "daemon",
        &states,
        &["-Y---", "Y-Y--", "Y--Y-", "Y-Y-Y", "Y----"],
        DaemonTransition::new,
    );
}
