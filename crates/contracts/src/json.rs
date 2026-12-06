//! Strict JSON object decoding at file and transport boundaries.

use std::{collections::HashSet, fmt};

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, DeserializeOwned, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;

/// Decodes a contract object with unique members and rejects positional struct
/// arrays at every depth. Callers must bound the input bytes and use types
/// with the wire shape described by [`decode_object_value`].
pub fn decode_object<T: DeserializeOwned + Serialize>(bytes: &[u8]) -> serde_json::Result<T> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    deserializer.deserialize_map(UniqueMembers)?;
    deserializer.end()?;
    decode_object_value(&serde_json::from_slice(bytes)?)
}

/// Decodes an object after a caller has checked its version. Parse wire bytes
/// with `decode_object::<Value>` first so duplicate members are rejected.
/// Contract types must preserve wire field names and array order when
/// serialized. Default fields may be omitted.
pub fn decode_object_value<T: DeserializeOwned + Serialize>(
    input: &Value,
) -> serde_json::Result<T> {
    if !input.is_object() {
        return Err(de::Error::custom("expected a JSON object"));
    }

    let decoded = T::deserialize(input)?;
    // Tagged enums can buffer nested fields before asking Serde to decode
    // them. Compare the wire shape after decoding to cover those fields too.
    let encoded = serde_json::to_value(&decoded)?;
    if let Some(path) = positional_array(input, Some(&encoded)) {
        return Err(de::Error::custom(format_args!(
            "unexpected positional array at {path}"
        )));
    }
    Ok(decoded)
}

fn positional_array(input: &Value, encoded: Option<&Value>) -> Option<String> {
    match input {
        Value::Array(values) => match encoded {
            Some(Value::Array(encoded)) => values.iter().enumerate().find_map(|(index, value)| {
                positional_array(value, encoded.get(index)).map(|path| format!("/{index}{path}"))
            }),
            // Some contract fields omit a valid empty array on serialization.
            None if values.is_empty() => None,
            _ => Some(String::new()),
        },
        Value::Object(fields) => fields.iter().find_map(|(key, value)| {
            positional_array(value, encoded.and_then(|encoded| encoded.get(key)))
                .map(|path| format!("/{}{path}", key.replace('~', "~0").replace('/', "~1")))
        }),
        _ => None,
    }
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
