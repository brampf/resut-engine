//! Strict JSON object decoding at file and transport boundaries.

use std::{collections::HashSet, fmt};

use serde::{
    Deserialize, Deserializer,
    de::{self, DeserializeOwned, MapAccess, SeqAccess, Visitor},
};

/// Rejects positional objects and duplicate members at any nesting depth before
/// decoding into a contract type. Callers must bound the input bytes.
pub fn decode_object<T: DeserializeOwned>(bytes: &[u8]) -> serde_json::Result<T> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    deserializer.deserialize_map(UniqueMembers)?;
    deserializer.end()?;
    serde_json::from_slice(bytes)
}

struct UniqueMembers;

impl<'de> Visitor<'de> for UniqueMembers {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("JSON with unique object members")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(de::Error::custom(format_args!("duplicate member {key:?}")));
            }
            map.next_value::<CheckedValue>()?;
        }
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence.next_element::<CheckedValue>()?.is_some() {}
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
}

struct CheckedValue;

impl<'de> Deserialize<'de> for CheckedValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(UniqueMembers)?;
        Ok(Self)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::decode_object;

    #[test]
    fn only_a_single_object_with_unique_members_is_accepted() {
        let valid = br#" {"a": [{"a": 1, "b": -2, "c": 1.2}, {"a": null}], "b": true} "#;
        assert!(decode_object::<Value>(valid).is_ok());
        for malformed in [
            "[]",
            "null",
            "1",
            "\"hello\"",
            "{} {}",
            "{\"a\": 1, \"a\": 2}",
            r#"{"a":[{"a":1,"\u0061":2}]}"#,
            "\u{feff}{}",
        ] {
            assert!(decode_object::<Value>(malformed.as_bytes()).is_err());
        }
    }
}
