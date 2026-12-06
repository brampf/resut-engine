use serde::{Deserialize, Deserializer, Serialize, de};

macro_rules! state_machine {
    ($state:ident, $transition:ident { $($from:ident => [$($to:ident),*]),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[cfg_attr(any(test, feature = "schema"), derive(schemars::JsonSchema))]
        #[serde(rename_all = "snake_case")]
        pub enum $state {
            $($from),+
        }

        impl $state {
            pub const ALL: &'static [Self] = &[$(Self::$from),+];

            pub const fn successors(self) -> &'static [Self] {
                match self {
                    $(Self::$from => &[$(Self::$to),*]),+
                }
            }

            pub fn can_transition_to(self, next: Self) -> bool {
                self.successors().contains(&next)
            }
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
        pub struct $transition {
            from: $state,
            to: $state,
        }

        impl $transition {
            pub fn new(from: $state, to: $state) -> Option<Self> {
                from.can_transition_to(to).then_some(Self { from, to })
            }

            pub const fn from(self) -> $state {
                self.from
            }

            pub const fn to(self) -> $state {
                self.to
            }
        }

        impl<'de> Deserialize<'de> for $transition {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Endpoints {
                    from: $state,
                    to: $state,
                }

                let Endpoints { from, to } = Endpoints::deserialize(deserializer)?;
                Self::new(from, to).ok_or_else(|| de::Error::custom("forbidden transition"))
            }
        }

        #[cfg(any(test, feature = "schema"))]
        impl schemars::JsonSchema for $transition {
            fn schema_name() -> std::borrow::Cow<'static, str> {
                stringify!($transition).into()
            }

            fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
                let mut edges = Vec::new();
                for &from in $state::ALL {
                    if !from.successors().is_empty() {
                        edges.push(serde_json::json!({
                            "properties": {
                                "from": {"const": from},
                                "to": {"enum": from.successors()}
                            }
                        }));
                    }
                }
                let state = generator.subschema_for::<$state>();
                schemars::json_schema!({
                    "type": "object",
                    "properties": { "from": state, "to": state },
                    "required": ["from", "to"],
                    "additionalProperties": false,
                    "oneOf": edges
                })
            }
        }
    };
}

state_machine!(JobState, JobTransition {
    Queued => [Running, Failed, Cancelled, Interrupted],
    Running => [Cancelling, Succeeded, Failed, Interrupted],
    Cancelling => [Cancelled, Interrupted],
    Succeeded => [],
    Failed => [],
    Cancelled => [],
    Interrupted => [],
});

impl JobState {
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::Interrupted
        )
    }
}

state_machine!(ModelState, ModelTransition {
    Absent => [Available],
    Available => [Absent, Loading, Error],
    Loading => [Resident, Available, Error],
    Resident => [Unloading, Error],
    Unloading => [Available, Error],
    Error => [Absent, Available],
});

state_machine!(DaemonState, DaemonTransition {
    Stopped => [Starting],
    Starting => [Ready, Stopped],
    Ready => [Draining, Stopped],
    Draining => [Ready, Stopping, Stopped],
    Stopping => [Stopped],
});
