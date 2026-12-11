//! Trusted, generated reference-fixture projections shared by numerical tests.

use serde_json::Value;

use crate::calendar::DAY_MS;
use crate::mixed_map::ComponentMode;
use crate::target_scaling::ScalingMode;

pub(crate) fn numbers(value: &Value) -> Vec<f64> {
  value
    .as_array()
    .unwrap()
    .iter()
    .map(|value| value.as_f64().unwrap())
    .collect()
}

pub(crate) fn scaling_mode(value: &Value) -> ScalingMode {
  match value.as_str().unwrap() {
    "absmax" => ScalingMode::AbsMax,
    "minmax" => ScalingMode::MinMax,
    _ => panic!("generated fixture must declare a known scaling mode"),
  }
}

pub(crate) fn modes(value: &Value) -> Vec<ComponentMode> {
  value
    .as_array()
    .unwrap()
    .iter()
    .map(|value| match value.as_str().unwrap() {
      "additive" => ComponentMode::Additive,
      "multiplicative" => ComponentMode::Multiplicative,
      _ => panic!("generated fixture must declare a known mode"),
    })
    .collect()
}

/// Epoch milliseconds of a fixture's `YYYY-MM-DDTHH:MM:SS.mmmZ` timestamp.
pub(crate) fn epoch(value: &Value) -> i64 {
  let text = value.as_str().unwrap();
  let part = |range: std::ops::Range<usize>| text[range].parse::<i64>().unwrap();
  let (year, month, day) = (part(0..4), part(5..7), part(8..10));

  // Howard Hinnant's `days_from_civil`.
  let year = if month <= 2 { year - 1 } else { year };
  let era = year.div_euclid(400);
  let year_of_era = year.rem_euclid(400);
  let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
  let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
  let days = era * 146_097 + day_of_era - 719_468;

  days * DAY_MS
    + part(11..13) * 3_600_000
    + part(14..16) * 60_000
    + part(17..19) * 1000
    + part(20..23)
}

pub(crate) fn epochs(value: &Value) -> Vec<i64> {
  value.as_array().unwrap().iter().map(epoch).collect()
}
