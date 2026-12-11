use serde_json::Value;

use super::*;
use crate::reference_fixtures::numbers;

/// Epoch milliseconds of a fixture's `YYYY-MM-DDTHH:MM:SS.mmmZ` timestamp.
fn epoch(value: &Value) -> i64 {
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

fn epochs(value: &Value) -> Vec<i64> {
  value.as_array().unwrap().iter().map(epoch).collect()
}

fn days(range: std::ops::Range<i64>) -> Vec<i64> {
  range.map(|day| day * DAY_MS).collect()
}

/// A history with a trend and a weekly pattern.
fn sales(count: i64) -> Vec<f64> {
  (0..count)
    .map(|day| 100.0 + 0.5 * day as f64 + (day % 7) as f64 * 4.0)
    .collect()
}

fn component<'a>(forecast: &'a Forecast, name: &str) -> &'a [f64] {
  &forecast
    .components
    .iter()
    .find(|component| component.name == name)
    .unwrap()
    .values
}

#[test]
fn matches_python_linear_fits() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../../integration/fixtures/prophet-1.4.0/linear-map-fit.json"
  ))
  .unwrap();

  for case in fixture["cases"].as_array().unwrap() {
    let observations = case["observations"].as_array().unwrap();
    let timestamps: Vec<i64> = observations
      .iter()
      .map(|row| epoch(&row["timestamp"]))
      .collect();
    let values: Vec<f64> = observations
      .iter()
      .map(|row| row["value"].as_f64().unwrap())
      .collect();

    let model = Prophet {
      changepoints: Changepoints::At(epochs(&case["changepointTimestamps"])),
      changepoint_prior_scale: case["settings"]["changepointPriorScale"].as_f64().unwrap(),
      yearly: BuiltIn::Off,
      weekly: BuiltIn::Off,
      daily: BuiltIn::Off,
      ..Prophet::default()
    }
    .fit(&Rows::new(&timestamps), &values)
    .unwrap();

    let future = epochs(&case["predictionTimestamps"]);
    let forecast = model.predict(&Rows::new(&future)).unwrap();
    let tolerance = case["tolerance"]["forecastAbsolute"].as_f64().unwrap();
    let expected = numbers(&case["expected"]["trend"]);

    assert_eq!(forecast.yhat.len(), expected.len(), "{}", case["id"]);
    for (actual, expected) in forecast.yhat.iter().zip(&expected) {
      assert!((actual - expected).abs() <= tolerance, "{}", case["id"]);
    }
  }
}

#[test]
fn resolves_built_in_seasonalities_like_python() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../../integration/fixtures/prophet-1.4.0/seasonality-resolution.json"
  ))
  .unwrap();
  let setting = |value: &Value| match value {
    Value::String(_) => BuiltIn::Auto,
    Value::Bool(true) => BuiltIn::On,
    Value::Bool(false) => BuiltIn::Off,
    order => BuiltIn::Order(order.as_u64().unwrap() as usize),
  };

  for case in fixture["cases"].as_array().unwrap() {
    let controls = &case["upstreamControls"];
    let custom: Vec<Seasonality> = case["configurationMapping"]["effectProphetCustomSeasonalities"]
      .as_array()
      .unwrap()
      .iter()
      .map(|entry| Seasonality {
        name: entry["name"].as_str().unwrap().to_owned(),
        period_days: entry["periodDays"].as_f64().unwrap(),
        fourier_order: entry["fourierOrder"].as_u64().unwrap() as usize,
        prior_scale: entry["priorScale"].as_f64(),
        mode: None,
      })
      .collect();
    let custom_count = custom.len();
    let prophet = Prophet {
      yearly: setting(&controls["yearly"]),
      weekly: setting(&controls["weekly"]),
      daily: setting(&controls["daily"]),
      seasonalities: custom,
      ..Prophet::default()
    };

    let resolved: Vec<_> = prophet
      .resolve_seasonalities(&epochs(&case["trainingTimestamps"]))
      .into_iter()
      .skip(custom_count)
      .map(|entry| {
        (
          entry.name,
          entry.spec.period_days,
          entry.spec.fourier_order as u64,
          entry.spec.prior_scale,
        )
      })
      .collect();
    let expected: Vec<_> = case["expectedEnabled"]
      .as_array()
      .unwrap()
      .iter()
      .map(|entry| {
        (
          entry["name"].as_str().unwrap().to_owned(),
          entry["periodDays"].as_f64().unwrap(),
          entry["fourierOrder"].as_u64().unwrap(),
          entry["priorScale"].as_f64().unwrap(),
        )
      })
      .collect();

    assert_eq!(resolved, expected, "{}", case["id"]);
  }
}

#[test]
fn standardizes_regressors_exactly_like_pandas() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../../integration/fixtures/prophet-1.4.0/regressor-standardization.json"
  ))
  .unwrap();

  for case in fixture["cases"].as_array().unwrap() {
    for expected in case["regressors"].as_array().unwrap() {
      let name = expected["name"].as_str().unwrap();
      let values: Vec<f64> = case["observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["regressors"][name].as_f64().unwrap())
        .collect();
      let regressor = Regressor {
        standardize: match expected["standardization"].as_str().unwrap() {
          "auto" => Standardize::Auto,
          "always" => Standardize::Always,
          "never" => Standardize::Never,
          other => panic!("unknown standardization {other}"),
        },
        ..Regressor::new(name)
      };

      assert_eq!(
        standardization(&regressor, &values),
        Ok((
          expected["mean"].as_f64().unwrap(),
          expected["standardDeviation"].as_f64().unwrap()
        )),
        "{} {name}",
        case["id"]
      );
    }
  }
}

#[test]
fn fits_the_same_model_whatever_the_row_order() {
  let timestamps = days(0..150);
  let values = sales(150);
  let price: Vec<f64> = (0..150).map(|day| f64::from(day * 37 % 11)).collect();
  let prophet = Prophet {
    regressors: vec![Regressor::new("price")],
    ..Prophet::default()
  };

  let reversed = |values: &[f64]| values.iter().rev().copied().collect::<Vec<_>>();
  let backwards: Vec<i64> = timestamps.iter().rev().copied().collect();

  let ordered = prophet
    .fit(&Rows::new(&timestamps).regressor("price", &price), &values)
    .unwrap();
  let unordered = prophet
    .fit(
      &Rows::new(&backwards).regressor("price", &reversed(&price)),
      &reversed(&values),
    )
    .unwrap();

  assert_eq!(ordered, unordered);
}

#[test]
fn applies_holidays_only_on_their_days() {
  let timestamps = days(0..140);
  let mut values = sales(140);

  for day in [30, 60, 90] {
    values[day] += 80.0;
    values[day + 1] += 40.0;
  }

  let model = Prophet {
    holidays: vec![Holiday {
      upper_window: 1,
      ..Holiday::new("launch", [30, 60, 90, 150].map(|day| day * DAY_MS + 7))
    }],
    ..Prophet::default()
  }
  .fit(&Rows::new(&timestamps), &values)
  .unwrap();

  let forecast = model.predict(&Rows::new(&days(149..153))).unwrap();
  let effect = component(&forecast, "launch");

  assert_eq!(effect[0], 0.0);
  assert!((effect[1] - 80.0).abs() < 5.0, "{effect:?}");
  assert!((effect[2] - 40.0).abs() < 5.0, "{effect:?}");
  assert_eq!(effect[3], 0.0);
}

#[test]
fn simulates_repeatable_intervals_around_the_forecast() {
  let timestamps = days(0..150);
  let model = Prophet::default()
    .fit(&Rows::new(&timestamps), &sales(150))
    .unwrap();
  let future = days(150..180);
  let rows = Rows::new(&future);
  let options = IntervalOptions::default();

  let (forecast, intervals) = model.predict_with_intervals(&rows, options).unwrap();

  assert_eq!(forecast, model.predict(&rows).unwrap());
  assert_eq!(
    intervals,
    model.predict_with_intervals(&rows, options).unwrap().1
  );
  for row in 0..future.len() {
    assert!(intervals.yhat_lower[row] < forecast.yhat[row]);
    assert!(forecast.yhat[row] < intervals.yhat_upper[row]);
    assert!(intervals.trend_lower[row] <= intervals.trend_upper[row]);
  }
}

#[test]
fn explains_unusable_input() {
  let timestamps = days(0..20);
  let values = sales(20);
  let rows = Rows::new(&timestamps);
  let with_price = Prophet {
    regressors: vec![Regressor::new("price")],
    ..Prophet::default()
  };
  let with_holidays = |holidays| Prophet {
    holidays,
    ..Prophet::default()
  };

  assert_eq!(
    Prophet::default().fit(&rows, &values[1..]).unwrap_err(),
    Error::LengthMismatch {
      name: "values".to_owned(),
      expected: 20,
      actual: 19
    }
  );
  assert_eq!(
    with_price.fit(&rows, &values).unwrap_err(),
    Error::MissingRegressor("price".to_owned())
  );
  assert_eq!(
    with_price
      .fit(&rows.clone().regressor("price", &[f64::NAN; 20]), &values)
      .unwrap_err(),
    Error::InvalidRegressor("price".to_owned())
  );
  assert_eq!(
    with_holidays(vec![Holiday {
      lower_window: 1,
      ..Holiday::new("launch", vec![0])
    }])
    .fit(&rows, &values)
    .unwrap_err(),
    Error::InvalidHoliday("launch".to_owned())
  );
  assert_eq!(
    with_holidays(vec![Holiday::new("weekly", vec![0])])
      .fit(&rows, &values)
      .unwrap_err(),
    Error::DuplicateName("weekly".to_owned())
  );
  assert_eq!(
    Prophet::default()
      .fit(&Rows::new(&[0]), &[1.0])
      .unwrap_err(),
    Error::Fit(PiecewiseMapError::InsufficientObservations)
  );
}
