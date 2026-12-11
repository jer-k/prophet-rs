use serde_json::Value;

use super::*;
use crate::reference_fixtures::{epoch, epochs};

#[test]
fn matches_all_python_future_timestamp_fixtures() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../../integration/fixtures/prophet-1.4.0/future-timestamps.json"
  ))
  .unwrap();

  for case in fixture["cases"].as_array().unwrap() {
    let history = epochs(&case["trainingTimestamps"]);
    let periods = case["periods"].as_u64().unwrap() as usize;
    let frequency = match case["freq"].as_str().unwrap() {
      "h" => Frequency::Hourly,
      "D" => Frequency::Daily,
      "W" | "W-SUN" => Frequency::Weekly(Weekday::Sunday),
      "W-MON" => Frequency::Weekly(Weekday::Monday),
      "W-WED" => Frequency::Weekly(Weekday::Wednesday),
      "W-SAT" => Frequency::Weekly(Weekday::Saturday),
      "MS" => Frequency::MonthStart,
      "ME" => Frequency::MonthEnd,
      _ => unreachable!(),
    };

    let expected = epochs(&case["expectedTimestamps"]);
    let future = &expected[expected.len() - periods..];
    assert_eq!(
      future_timestamps(&history, periods, frequency).unwrap(),
      future,
      "{}",
      case["id"]
    );
  }
}

#[test]
fn handles_pre_epoch_weeks_and_gregorian_centuries() {
  let time = |text| epoch(&Value::from(text));
  assert_eq!(
    future_timestamps(&[-1], 2, Frequency::Weekly(Weekday::Wednesday)).unwrap(),
    [7 * DAY_MS - 1, 14 * DAY_MS - 1],
  );

  for (year, day) in [(1900, 28), (2000, 29), (2100, 28)] {
    let anchor = time(format!("{year}-01-31T18:00:00.123Z"));
    let february = time(format!("{year}-02-{day}T18:00:00.123Z"));

    assert_eq!(
      future_timestamps(&[anchor], 1, Frequency::MonthEnd).unwrap(),
      [february]
    );
  }
}

#[test]
fn handles_timestamp_bounds_and_rejects_overflow() {
  assert_eq!(
    future_timestamps(&[], 1, Frequency::Daily),
    Err(Error::EmptyHistory)
  );

  for frequency in [
    Frequency::Hourly,
    Frequency::Daily,
    Frequency::Weekly(Weekday::Thursday),
    Frequency::MonthStart,
    Frequency::MonthEnd,
  ] {
    assert_eq!(
      future_timestamps(&[i64::MAX], 1, frequency),
      Err(Error::TimestampOverflow)
    );
    assert_eq!(
      future_timestamps(&[i64::MIN], usize::MAX, frequency),
      Err(Error::AllocationFailed)
    );
    assert!(
      future_timestamps(&[i64::MAX], 0, frequency)
        .unwrap()
        .is_empty()
    );

    let future = future_timestamps(&[i64::MIN], 2, frequency).unwrap();
    assert!(i64::MIN < future[0] && future[0] < future[1]);
  }
}
