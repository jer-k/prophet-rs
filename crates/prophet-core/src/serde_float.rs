//! Statistics that may not be finite. Text formats such as JSON have no NaN or infinity, so
//! those values are written as `"NaN"`, `"Infinity"` or `"-Infinity"` there.

use serde::de::{Error, Unexpected};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

struct Float(f64);

impl Serialize for Float {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    if self.0.is_finite() || !serializer.is_human_readable() {
      return serializer.serialize_f64(self.0);
    }

    serializer.serialize_str(if self.0.is_nan() {
      "NaN"
    } else if self.0 > 0.0 {
      "Infinity"
    } else {
      "-Infinity"
    })
  }
}

impl<'de> Deserialize<'de> for Float {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Text {
      Number(f64),
      Name(String),
    }

    if !deserializer.is_human_readable() {
      return f64::deserialize(deserializer).map(Self);
    }

    match Text::deserialize(deserializer)? {
      Text::Number(value) => Ok(Self(value)),
      Text::Name(name) => match name.as_str() {
        "NaN" => Ok(Self(f64::NAN)),
        "Infinity" => Ok(Self(f64::INFINITY)),
        "-Infinity" => Ok(Self(f64::NEG_INFINITY)),
        _ => Err(D::Error::invalid_value(
          Unexpected::Str(&name),
          &"a number, `NaN`, `Infinity` or `-Infinity`",
        )),
      },
    }
  }
}

pub(crate) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
  Float(*value).serialize(serializer)
}

pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
  Float::deserialize(deserializer).map(|value| value.0)
}

pub(crate) mod optional {
  use super::*;

  pub(crate) fn serialize<S: Serializer>(
    value: &Option<f64>,
    serializer: S,
  ) -> Result<S::Ok, S::Error> {
    value.map(Float).serialize(serializer)
  }

  pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
  ) -> Result<Option<f64>, D::Error> {
    Ok(Option::<Float>::deserialize(deserializer)?.map(|value| value.0))
  }
}
