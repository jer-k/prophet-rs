use std::collections::BTreeSet;

use prophet_core::diagnostics::{CrossValidation, cross_validate};
use prophet_core::prophet::{
  BuiltIn, Changepoints, ComponentMode, Growth, Holiday, IntervalOptions, Prophet, Rows, Sampling,
};
use prophet_holidays::country_holidays;
use serde_json::Value;

fn fixture() -> Value {
  serde_json::from_str(include_str!(
    "../../prophet-core/tests/fixtures/prophet-1.4.0/country-holidays.json"
  ))
  .unwrap()
}

fn epoch(date: &Value) -> i64 {
  let text = date.as_str().unwrap();
  assert!(text.len() == 10 || &text[10..] == "T00:00:00.000Z");
  let part = |range: std::ops::Range<usize>| text[range].parse::<i64>().unwrap();
  let (year, month, day) = (part(0..4), part(5..7), part(8..10));

  let year = year - i64::from(month <= 2);
  let days = year * 365 + year / 4 - year / 100 + year / 400;
  let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
  (days + day_of_year - 719_468) * 86_400_000
}

fn timestamps(rows: &[Value]) -> Vec<i64> {
  rows.iter().map(|row| epoch(&row["timestamp"])).collect()
}

fn column(rows: &[Value], key: &str) -> Vec<f64> {
  rows.iter().map(|row| row[key].as_f64().unwrap()).collect()
}

fn names(values: &Value) -> Vec<&str> {
  values
    .as_array()
    .unwrap()
    .iter()
    .map(|value| value.as_str().unwrap())
    .collect()
}

fn numbers(values: &Value) -> Vec<f64> {
  values
    .as_array()
    .unwrap()
    .iter()
    .map(|value| value.as_f64().unwrap())
    .collect()
}

fn assert_features(
  model: &Prophet,
  case: &Value,
  country: &str,
  history: &[i64],
  prediction: &[i64],
) {
  let id = case["id"].as_str().unwrap();
  let expected = &case["expected"];
  let event_names: BTreeSet<_> = model
    .holidays
    .iter()
    .map(|holiday| holiday.name.as_str())
    .collect();
  assert_eq!(
    event_names.iter().copied().collect::<Vec<_>>(),
    names(&expected["eventNames"]),
    "{id}"
  );

  let prediction_holidays = country_holidays(country, prediction).unwrap();
  let ignored: Vec<_> = prediction_holidays
    .iter()
    .map(|holiday| holiday.name.as_str())
    .filter(|name| !event_names.contains(name))
    .collect();
  assert_eq!(ignored, names(&expected["ignoredCountryNames"]), "{id}");

  let mut columns = Vec::new();
  for holiday in &model.holidays {
    assert_eq!((holiday.lower_window, holiday.upper_window), (0, 0), "{id}");
    columns.push((format!("{}_delim_+0", holiday.name), holiday));
  }
  columns.sort_by(|left, right| left.0.cmp(&right.0));
  columns.dedup_by(|left, right| left.0 == right.0);
  let column_names: Vec<_> = columns.iter().map(|(name, _)| name.as_str()).collect();
  assert_eq!(column_names, names(&expected["columnNames"]), "{id}");

  let priors: Vec<_> = columns
    .iter()
    .map(|(_, holiday)| holiday.prior_scale.unwrap_or(model.holidays_prior_scale))
    .collect();
  assert_eq!(priors, numbers(&expected["priorScales"]), "{id}");

  for (timestamps, key) in [
    (history, "trainingRowMajor"),
    (prediction, "predictionRowMajor"),
  ] {
    let row_major: Vec<_> = timestamps
      .iter()
      .flat_map(|timestamp| {
        columns.iter().map(|(_, holiday)| {
          f64::from(
            model
              .holidays
              .iter()
              .any(|event| event.name == holiday.name && event.dates.contains(timestamp)),
          )
        })
      })
      .collect();
    assert_eq!(row_major, numbers(&expected[key]), "{id}: {key}");
  }
}

#[test]
fn calendar_names_and_dates_match_python_features() {
  for case in fixture()["featureCases"].as_array().unwrap() {
    let history = timestamps(case["observations"].as_array().unwrap());
    let prediction: Vec<_> = case["predictionTimestamps"]
      .as_array()
      .unwrap()
      .iter()
      .map(epoch)
      .collect();
    let country = case["country"].as_str().unwrap();
    let mut model = Prophet::default();
    model.holidays = country_holidays(country, &history).unwrap();
    assert_features(&model, case, country, &history, &prediction);
  }
}

#[test]
fn cross_validation_selects_country_names_by_training_year_and_keeps_custom_names() {
  const DAY: i64 = 86_400_000;
  const NAME: &str = "Juneteenth National Independence Day";
  let january_2020 = epoch(&Value::from("2020-01-01"));
  let december_2020 = epoch(&Value::from("2020-12-31"));
  let january_2021 = december_2020 + DAY;
  let juneteenth = epoch(&Value::from("2021-06-19"));
  let history: Vec<_> = (january_2020..=january_2021)
    .step_by(DAY as usize)
    .chain([juneteenth])
    .collect();
  let values: Vec<_> = (0..history.len())
    .map(|row| 30.0 + 0.25 * (row % 7) as f64)
    .collect();
  let rows = Rows::new(&history);
  let mut model = Prophet::default();
  model.growth = Growth::Flat;
  model.changepoints = Changepoints::At(Vec::new());
  model.yearly = BuiltIn::Off;
  model.weekly = BuiltIn::Off;
  model.daily = BuiltIn::Off;
  model.holidays_prior_scale = 0.5;
  model.sampling = Some(Sampling::new(120, 5));
  model.holidays = country_holidays("US", &history).unwrap();
  assert!(model.holidays.iter().any(|holiday| holiday.name == NAME));

  let mut options = CrossValidation::new(170 * DAY);
  options.cutoffs = Some(vec![december_2020]);
  options.intervals = Some(IntervalOptions::new(1_000, 0.8, 5));
  let earlier = cross_validate(&model, &rows, &values, &options).unwrap();

  let mut manual_fold = model.clone();
  manual_fold.holidays = country_holidays("US", &[december_2020]).unwrap();
  assert_eq!(
    earlier,
    cross_validate(&manual_fold, &rows, &values, &options).unwrap()
  );
  let early_juneteenth = earlier
    .iter()
    .find(|row| row.timestamp == juneteenth)
    .unwrap();
  let (lower, upper) = early_juneteenth.interval.unwrap();
  // Python Prophet 1.4.0 with holidays 0.104, the same training series and 80% bounds.
  // Independent samplers use different draws.
  assert!((lower - 30.14).abs() < 0.35, "lower: {lower}");
  assert!((upper - 31.39).abs() < 0.35, "upper: {upper}");

  options.horizon_ms = juneteenth - january_2021;
  options.cutoffs = Some(vec![january_2021]);
  let later = cross_validate(&model, &rows, &values, &options).unwrap();
  let (lower, upper) = later[0].interval.unwrap();
  assert!(
    upper - lower > 10.0,
    "same-year interval: [{lower}, {upper}]"
  );

  options.horizon_ms = 170 * DAY;
  options.cutoffs = Some(vec![december_2020]);
  // A user-provided event with a future-only name is part of every fold's design.
  manual_fold.holidays.push(Holiday::new(NAME, [juneteenth]));
  let custom = cross_validate(&manual_fold, &rows, &values, &options).unwrap();
  let custom_juneteenth = custom
    .iter()
    .find(|row| row.timestamp == juneteenth)
    .unwrap();
  let (lower, upper) = custom_juneteenth.interval.unwrap();
  assert!(upper - lower > 10.0, "custom interval: [{lower}, {upper}]");
}

#[test]
fn country_and_custom_holidays_match_python_forecasts() {
  for case in fixture()["fittedCases"].as_array().unwrap() {
    let id = case["id"].as_str().unwrap();
    let country = case["country"].as_str().unwrap();
    let observations = case["observations"].as_array().unwrap();
    let prediction_rows = case["predictionRows"].as_array().unwrap();
    let history = timestamps(observations);
    let prediction = timestamps(prediction_rows);
    let growth = match case["growth"].as_str().unwrap() {
      "linear" => Growth::Linear,
      "flat" => Growth::Flat,
      "logistic" => Growth::Logistic,
      other => panic!("unsupported growth {other}"),
    };
    let mode = match case["mode"].as_str().unwrap() {
      "additive" => ComponentMode::Additive,
      "multiplicative" => ComponentMode::Multiplicative,
      other => panic!("unsupported holiday mode {other}"),
    };

    let mut holidays = country_holidays(country, &history).unwrap();
    for event in case["events"].as_array().unwrap() {
      let mut holiday = Holiday::new(event["name"].as_str().unwrap(), vec![epoch(&event["date"])]);
      holiday.prior_scale = Some(event["priorScale"].as_f64().unwrap());
      holidays.push(holiday);
    }
    let mut model = Prophet::default();
    model.growth = growth;
    model.changepoints = Changepoints::At(Vec::new());
    model.yearly = BuiltIn::Off;
    model.weekly = BuiltIn::Off;
    model.daily = BuiltIn::Off;
    model.holidays = holidays;
    model.holidays_mode = Some(mode);
    assert_features(&model, case, country, &history, &prediction);

    let mut training = Rows::new(&history);
    let mut future = Rows::new(&prediction);
    let (capacity, floor, future_capacity, future_floor);
    if growth == Growth::Logistic {
      capacity = column(observations, "capacity");
      floor = column(observations, "floor");
      training = training.capacity(&capacity).floor(&floor);
      future_capacity = column(prediction_rows, "capacity");
      future_floor = column(prediction_rows, "floor");
      future = future.capacity(&future_capacity).floor(&future_floor);
    }

    let fitted = model
      .fit(&training, &column(observations, "value"))
      .unwrap();
    let forecast = fitted.predict(&future).unwrap();
    let absolute = case["tolerance"]["absolute"].as_f64().unwrap();
    let relative = case["tolerance"]["relative"].as_f64().unwrap();
    for (key, actual) in [
      ("value", forecast.yhat),
      ("trend", forecast.trend),
      ("additive", forecast.additive),
      ("multiplicative", forecast.multiplicative),
    ] {
      let expected = case["expected"][key].as_array().unwrap();
      assert_eq!(actual.len(), expected.len(), "{id}: {key}");
      for (row, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        let expected = expected.as_f64().unwrap();
        assert!(
          (actual - expected).abs() <= absolute + relative * expected.abs(),
          "{id}: {key} row {row}: {actual} vs {expected}"
        );
      }
    }
  }
}
