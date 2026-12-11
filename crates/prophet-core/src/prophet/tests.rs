use serde_json::Value;

use super::*;
use crate::reference_fixtures::{numbers, scaling_mode};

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
fn matches_python_logistic_fits() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../../integration/fixtures/prophet-1.4.0/logistic-map.json"
  ))
  .unwrap();

  let bounds = |rows: &Value| {
    let rows = rows.as_array().unwrap();
    let timestamps: Vec<_> = rows.iter().map(|row| epoch(&row["timestamp"])).collect();
    let capacities: Vec<_> = rows
      .iter()
      .map(|row| row["capacity"].as_f64().unwrap())
      .collect();
    let floors: Vec<_> = rows
      .iter()
      .map(|row| row["floor"].as_f64().unwrap())
      .collect();

    (timestamps, capacities, floors)
  };

  for case in fixture["fittedCases"].as_array().unwrap() {
    let (timestamps, capacities, floors) = bounds(&case["observations"]);
    let values: Vec<_> = case["observations"]
      .as_array()
      .unwrap()
      .iter()
      .map(|row| row["value"].as_f64().unwrap())
      .collect();
    let settings = &case["settings"];
    let model = Prophet {
      growth: Growth::Logistic,
      changepoints: Changepoints::At(vec![epoch(&settings["changepointTimestamp"])]),
      changepoint_prior_scale: settings["changepointPriorScale"].as_f64().unwrap(),
      yearly: BuiltIn::Off,
      weekly: BuiltIn::Off,
      daily: BuiltIn::Off,
      scaling: scaling_mode(&case["scaling"]),
      ..Prophet::default()
    }
    .fit(
      &Rows::new(&timestamps).capacity(&capacities).floor(&floors),
      &values,
    )
    .unwrap();

    let (timestamps, capacities, floors) = bounds(&case["predictionRows"]);
    let forecast = model
      .predict(&Rows::new(&timestamps).capacity(&capacities).floor(&floors))
      .unwrap();
    let tolerance = case["tolerance"]["forecastAbsolute"].as_f64().unwrap();

    for (actual, field) in [(forecast.trend, "trend"), (forecast.yhat, "value")] {
      let expected = numbers(&case["expected"][field]);
      assert_eq!(actual.len(), expected.len(), "{} {field}", case["id"]);
      for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
          (actual - expected).abs() <= tolerance,
          "{} {field} row {row}: {actual} vs {expected}",
          case["id"]
        );
      }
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
fn fits_the_same_logistic_model_whatever_the_row_order() {
  let timestamps = days(0..20);
  let values = sales(20);
  let capacities: Vec<_> = (0..20).map(|day| 150.0 + f64::from(day)).collect();
  let floors: Vec<_> = (0..20).map(f64::from).collect();
  let prophet = Prophet {
    growth: Growth::Logistic,
    scaling: ScalingMode::MinMax,
    ..Prophet::default()
  };

  let reversed = |values: &[f64]| values.iter().rev().copied().collect::<Vec<_>>();
  let backwards: Vec<_> = timestamps.iter().rev().copied().collect();
  let ordered = prophet
    .fit(
      &Rows::new(&timestamps).capacity(&capacities).floor(&floors),
      &values,
    )
    .unwrap();
  let unordered = prophet
    .fit(
      &Rows::new(&backwards)
        .capacity(&reversed(&capacities))
        .floor(&reversed(&floors)),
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

#[test]
fn explains_invalid_logistic_bounds_at_fit_and_prediction() {
  let timestamps = days(0..20);
  let values = sales(20);
  let rows = Rows::new(&timestamps);
  let bounded = rows.clone().capacity(&[200.0; 20]);
  let explicit = bounded.clone().floor(&[10.0; 20]);
  let prophet = Prophet {
    growth: Growth::Logistic,
    scaling: ScalingMode::MinMax,
    ..Prophet::default()
  };
  let model = prophet.fit(&explicit, &values).unwrap();

  for (rows, expected) in [
    (rows.clone(), Error::MissingCapacity),
    (
      rows.clone().capacity(&[200.0; 19]),
      Error::LengthMismatch {
        name: "capacity".to_owned(),
        expected: 20,
        actual: 19,
      },
    ),
    (
      bounded.clone().floor(&[10.0; 21]),
      Error::LengthMismatch {
        name: "floor".to_owned(),
        expected: 20,
        actual: 21,
      },
    ),
    (
      rows.clone().capacity(&[f64::INFINITY; 20]),
      Error::InvalidLogisticColumn("capacity"),
    ),
    (
      bounded.clone().floor(&[f64::NAN; 20]),
      Error::InvalidLogisticColumn("floor"),
    ),
    (
      bounded.clone().floor(&[200.0; 20]),
      Error::CapacityNotAboveFloor,
    ),
  ] {
    assert_eq!(prophet.fit(&rows, &values).unwrap_err(), expected);
    assert_eq!(model.predict(&rows).unwrap_err(), expected);
  }

  assert_eq!(model.predict(&bounded).unwrap_err(), Error::MissingFloor);
  let model = prophet.fit(&bounded, &values).unwrap();
  let forecast = model.predict(&bounded).unwrap();
  assert!(
    forecast
      .trend
      .iter()
      .all(|&trend| values[0] < trend && trend < 200.0)
  );
  assert_eq!(
    model.predict(&explicit).unwrap_err(),
    Error::UnexpectedFloor
  );

  let capacities_at_floor = [values[0]; 20];
  let at_implicit_floor = rows.capacity(&capacities_at_floor);
  assert_eq!(
    prophet.fit(&at_implicit_floor, &values).unwrap_err(),
    Error::CapacityNotAboveFloor
  );
  assert_eq!(
    model.predict(&at_implicit_floor).unwrap_err(),
    Error::CapacityNotAboveFloor
  );
}

#[test]
fn ignores_logistic_columns_for_linear_and_flat_growth() {
  let timestamps = days(0..20);
  let values = sales(20);
  let rows = Rows::new(&timestamps);
  let with_bounds = rows.clone().capacity(&[f64::NAN]).floor(&[]);

  for growth in [Growth::Linear, Growth::Flat] {
    let prophet = Prophet {
      growth,
      changepoints: Changepoints::At(vec![]),
      weekly: BuiltIn::Off,
      ..Prophet::default()
    };
    let model = prophet.fit(&rows, &values).unwrap();

    assert_eq!(model, prophet.fit(&with_bounds, &values).unwrap());
    assert_eq!(
      model.predict(&rows).unwrap(),
      model.predict(&with_bounds).unwrap()
    );
  }
}

#[test]
fn rejects_invalid_trend_half_lives() {
  let timestamps = days(0..20);

  for value in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
    let prophet = Prophet {
      trend_half_life_days: Some(value),
      ..Prophet::default()
    };

    assert_eq!(
      prophet
        .fit(&Rows::new(&timestamps), &sales(20))
        .unwrap_err(),
      Error::InvalidTrendHalfLife
    );
  }
}

#[test]
fn damps_logistic_forecasts_and_intervals_toward_the_last_fitted_trend() {
  let timestamps = days(0..40);
  let capacity: Vec<_> = (0..40).map(|day| 100.0 + 0.25 * f64::from(day)).collect();
  let floor: Vec<_> = (0..40).map(|day| -10.0 + 0.1 * f64::from(day)).collect();
  let add: Vec<_> = (0..40).map(|day| f64::from(day % 2)).collect();
  let mult: Vec<_> = (0..40).map(|day| f64::from(day % 3 == 1)).collect();
  let values: Vec<_> = (0_usize..40)
    .map(|day| {
      let eta = -2.5 + 0.045 * day as f64 + 0.055 * day.saturating_sub(14) as f64;
      let trend = floor[day] + (capacity[day] - floor[day]) / (1.0 + (-eta).exp());

      trend * (1.0 + 0.2 * mult[day]) + 8.0 * add[day] + ((day % 7) as f64 - 3.0) * 0.08
    })
    .collect();
  let prophet = Prophet {
    growth: Growth::Logistic,
    scaling: ScalingMode::MinMax,
    changepoints: Changepoints::At(vec![14 * DAY_MS]),
    changepoint_prior_scale: 1.0,
    yearly: BuiltIn::Off,
    weekly: BuiltIn::Off,
    daily: BuiltIn::Off,
    regressors: vec![
      Regressor::new("add"),
      Regressor {
        mode: Some(ComponentMode::Multiplicative),
        ..Regressor::new("mult")
      },
    ],
    ..Prophet::default()
  };
  let train = Rows::new(&timestamps)
    .capacity(&capacity)
    .floor(&floor)
    .regressor("add", &add)
    .regressor("mult", &mult);
  let undamped = prophet.fit(&train, &values).unwrap();
  let level = undamped.predict(&train).unwrap().trend[39];

  let reversed = |values: &[f64]| values.iter().rev().copied().collect::<Vec<_>>();
  let backwards: Vec<_> = timestamps.iter().rev().copied().collect();
  let damped = Prophet {
    trend_half_life_days: Some(10.0),
    ..prophet
  }
  .fit(
    &Rows::new(&backwards)
      .capacity(&reversed(&capacity))
      .floor(&reversed(&floor))
      .regressor("add", &reversed(&add))
      .regressor("mult", &reversed(&mult)),
    &reversed(&values),
  )
  .unwrap();

  let future = [59, 38, 49, 39].map(|day| day * DAY_MS);
  let rows = Rows::new(&future)
    .capacity(&[140.0; 4])
    .floor(&[-15.0; 4])
    .regressor("add", &[1.0; 4])
    .regressor("mult", &[1.0; 4]);
  let options = IntervalOptions::default();
  let (plain, plain_intervals) = undamped.predict_with_intervals(&rows, options).unwrap();
  let (forecast, intervals) = damped.predict_with_intervals(&rows, options).unwrap();

  assert_eq!(forecast, damped.predict(&rows).unwrap());
  assert!((plain.trend[3] - level).abs() > 1.0);
  assert!(forecast.additive[0] > 1.0 && forecast.multiplicative[0] > 0.1);
  assert_eq!(forecast.components, plain.components);
  for row in [1, 3] {
    assert_eq!(forecast.trend[row], plain.trend[row]);
    assert_eq!(forecast.yhat[row], plain.yhat[row]);
    assert_eq!(intervals.trend_lower[row], plain_intervals.trend_lower[row]);
    assert_eq!(intervals.trend_upper[row], plain_intervals.trend_upper[row]);
    assert_eq!(intervals.yhat_lower[row], plain_intervals.yhat_lower[row]);
    assert_eq!(intervals.yhat_upper[row], plain_intervals.yhat_upper[row]);
  }
  for (row, factor) in [(2, 0.5), (0, 0.25)] {
    assert!((forecast.trend[row] - (level + factor * (plain.trend[row] - level))).abs() < 1e-12);
    assert_eq!(
      forecast.yhat[row],
      forecast.trend[row] * (1.0 + forecast.multiplicative[row]) + forecast.additive[row]
    );
  }

  let plain_width = plain_intervals.trend_upper[0] - plain_intervals.trend_lower[0];
  let width = intervals.trend_upper[0] - intervals.trend_lower[0];
  assert!(plain_width > 0.0);
  assert!((width - 0.25 * plain_width).abs() < 1e-12);
  assert!(
    intervals.yhat_upper[0] - intervals.yhat_lower[0]
      < plain_intervals.yhat_upper[0] - plain_intervals.yhat_lower[0]
  );
}

#[test]
fn damps_linear_growth_and_keeps_flat_growth_constant() {
  let timestamps = days(0..21);
  let train = Rows::new(&timestamps);
  let future = [19, 20, 30, 40].map(|day| day * DAY_MS);
  let rows = Rows::new(&future);
  let values = sales(21);

  for growth in [Growth::Linear, Growth::Flat] {
    let prophet = Prophet {
      growth,
      changepoints: Changepoints::At(vec![]),
      weekly: BuiltIn::Off,
      ..Prophet::default()
    };
    let undamped = prophet
      .fit(&train, &values)
      .unwrap()
      .predict(&rows)
      .unwrap();
    let damped = Prophet {
      trend_half_life_days: Some(10.0),
      ..prophet
    }
    .fit(&train, &values)
    .unwrap()
    .predict(&rows)
    .unwrap();

    assert_eq!(damped.trend[..2], undamped.trend[..2]);
    let level = undamped.trend[1];

    if growth == Growth::Linear {
      assert!((undamped.trend[3] - level).abs() > 1.0);
    }

    for (row, factor) in [(2, 0.5), (3, 0.25)] {
      assert!((damped.trend[row] - (level + factor * (undamped.trend[row] - level))).abs() < 1e-12);
    }
  }
}
