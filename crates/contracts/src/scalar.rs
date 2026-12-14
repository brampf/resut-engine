use std::fmt;
use std::num::NonZeroU32;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Deserializer, Serialize, de};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidScalar(&'static str);

impl fmt::Display for InvalidScalar {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid {}", self.0)
    }
}

impl std::error::Error for InvalidScalar {}

macro_rules! text {
    ($name:ident, $min:literal, $max:literal, $pattern:expr) => {
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(value: String) -> Result<Self, InvalidScalar> {
                static PATTERN: LazyLock<Regex> =
                    LazyLock::new(|| Regex::new($pattern).expect("contract regex is valid"));
                let length = value.chars().count();
                if ($min..=$max).contains(&length) && PATTERN.is_match(&value) {
                    Ok(Self(value))
                } else {
                    Err(InvalidScalar(stringify!($name)))
                }
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                Self::new(String::deserialize(deserializer)?).map_err(de::Error::custom)
            }
        }

        #[cfg(any(test, feature = "schema"))]
        impl schemars::JsonSchema for $name {
            fn schema_name() -> std::borrow::Cow<'static, str> {
                stringify!($name).into()
            }

            fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
                schemars::json_schema!({
                    "type": "string", "minLength": $min, "maxLength": $max, "pattern": $pattern
                })
            }
        }
    };
}

text!(Identifier, 1, 128, r"^[A-Za-z0-9][A-Za-z0-9_.-]*$");
text!(
    ModelId,
    3,
    256,
    r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$"
);
text!(GitHash, 40, 40, r"^[a-f0-9]{40}$");
text!(Sha256, 64, 64, r"^[a-f0-9]{64}$");
text!(
    ReleasePublicKey,
    44,
    44,
    r"^[A-Za-z0-9+/]{42}[AEIMQUYcgkosw048]=$"
);
text!(Seed, 16, 16, r"^[a-f0-9]{16}$");
text!(Prompt, 0, 16384, r"^[^\x00]*$");
text!(Message, 1, 4096, r"^[^\x00]*$");
text!(AbsolutePath, 2, 1024, r"^/[^/\x00\r\n][^\x00\r\n]*$");
text!(
    PortablePath,
    1,
    240,
    r"^[A-Za-z0-9_-]([A-Za-z0-9_.-]*[A-Za-z0-9_-])?(/[A-Za-z0-9_-]([A-Za-z0-9_.-]*[A-Za-z0-9_-])?)*$"
);
text!(
    MimeType,
    3,
    128,
    r"^[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*$"
);
text!(
    SemVer,
    5,
    128,
    concat!(
        r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)",
        r"(-(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)",
        r"(\.(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?",
        r"(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$"
    )
);

/// Largest integer that can be represented exactly by all supported JSON consumers.
pub const MAX_SAFE_INTEGER: u64 = 9_007_199_254_740_991;

macro_rules! integer {
    ($name:ident, $min:expr, $max:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
        #[serde(transparent)]
        pub struct $name(u64);

        impl $name {
            pub fn new(value: u64) -> Result<Self, InvalidScalar> {
                if ($min..=$max).contains(&value) {
                    Ok(Self(value))
                } else {
                    Err(InvalidScalar(stringify!($name)))
                }
            }

            pub const fn get(self) -> u64 {
                self.0
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let value = f64::deserialize(deserializer)?;
                // JSON Schema defines integers by numeric value, so 1.0 and 1e0 are integers.
                if value < ($min as f64) || value > ($max as f64) || value.fract() != 0.0 {
                    return Err(de::Error::custom(InvalidScalar(stringify!($name))));
                }
                Ok(Self(value as u64))
            }
        }

        #[cfg(any(test, feature = "schema"))]
        impl schemars::JsonSchema for $name {
            fn schema_name() -> std::borrow::Cow<'static, str> {
                stringify!($name).into()
            }

            fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
                schemars::json_schema!({ "type": "integer", "minimum": $min, "maximum": $max })
            }
        }
    };
}

integer!(Count, u64::MIN, MAX_SAFE_INTEGER);
integer!(Positive, 1, MAX_SAFE_INTEGER);
integer!(Revision1, 1, 1);
integer!(Revision2, 2, 2);
integer!(MeasurementTtl, 1, 3600);
integer!(InterfaceRevision, 1, NonZeroU32::MAX.get() as u64);

impl Revision2 {
    pub const V2: Self = Self(2);
}

impl Revision1 {
    pub const V1: Self = Self(1);
}

/// A finite JSON number with a JSON Schema `number` representation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(transparent)]
pub struct FiniteNumber(f64);

impl FiniteNumber {
    pub fn new(value: f64) -> Result<Self, InvalidScalar> {
        if value.is_finite() {
            Ok(Self(value))
        } else {
            Err(InvalidScalar("finite number"))
        }
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for FiniteNumber {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(f64::deserialize(deserializer)?).map_err(de::Error::custom)
    }
}

#[cfg(any(test, feature = "schema"))]
impl schemars::JsonSchema for FiniteNumber {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "FiniteNumber".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({ "type": "number" })
    }
}
