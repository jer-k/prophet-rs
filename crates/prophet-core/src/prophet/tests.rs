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
        condition: None,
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

  assert!(model.diagnostics().is_none());
  assert!(intervals.components.is_empty());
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

fn fixture_seasonalities(case: &Value) -> Vec<Seasonality> {
  case["seasonalities"]
    .as_array()
    .unwrap()
    .iter()
    .map(|entry| Seasonality {
      name: entry["name"].as_str().unwrap().to_owned(),
      period_days: entry["periodDays"].as_f64().unwrap(),
      fourier_order: entry["fourierOrder"].as_u64().unwrap() as usize,
      prior_scale: entry["priorScale"].as_f64(),
      mode: None,
      condition: entry["conditionName"].as_str().map(str::to_owned),
    })
    .collect()
}

fn fixture_conditions(
  seasonalities: &[Seasonality],
  rows: &[Value],
) -> BTreeMap<String, Vec<bool>> {
  let names: BTreeSet<_> = seasonalities
    .iter()
    .filter_map(|seasonality| seasonality.condition.as_deref())
    .collect();

  names
    .into_iter()
    .map(|name| {
      let column = rows
        .iter()
        .map(|row| row[name].as_bool().unwrap())
        .collect();

      (name.to_owned(), column)
    })
    .collect()
}

fn with_conditions<'a>(rows: Rows<'a>, conditions: &'a BTreeMap<String, Vec<bool>>) -> Rows<'a> {
  conditions
    .iter()
    .fold(rows, |rows, (name, values)| rows.condition(name, values))
}

#[test]
fn conditional_predictions_match_fixed_coefficient_fixtures() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../../integration/fixtures/prophet-1.4.0/conditional-seasonality.json"
  ))
  .unwrap();

  for case in fixture["cases"].as_array().unwrap() {
    let seasonalities = fixture_seasonalities(case);
    let timestamps = epochs(&case["timestamps"]);
    let conditions = fixture_conditions(&seasonalities, case["conditionRows"].as_array().unwrap());
    let rows = with_conditions(Rows::new(&timestamps), &conditions);
    let mut model = Prophet {
      growth: Growth::Flat,
      yearly: BuiltIn::Off,
      weekly: BuiltIn::Off,
      daily: BuiltIn::Off,
      seasonalities,
      ..Prophet::default()
    }
    .fit(&rows, &vec![1.0; timestamps.len()])
    .unwrap();

    let coefficients = numbers(&case["coefficients"]);
    // The fixture specifies known coefficients, which the public API cannot load.
    let Model::Mixed(point) = &mut model.model else {
      panic!("expected a flat model");
    };
    point.coefficients = coefficients;
    let forecast = model.predict(&rows).unwrap();
    let absolute = case["tolerance"]["absolute"].as_f64().unwrap();
    let relative = case["tolerance"]["relative"].as_f64().unwrap();
    let expected = numbers(&case["expected"]["componentsRowMajor"]);
    let width = forecast.components.len();

    assert_eq!(expected.len(), timestamps.len() * width);
    for (row, expected_row) in expected.chunks_exact(width).enumerate() {
      for (part, &expected) in forecast.components.iter().zip(expected_row) {
        let actual = part.values[row];
        assert!(
          (actual - expected).abs() <= absolute + relative * expected.abs(),
          "{} {} row {row}: {actual} vs {expected}",
          case["id"],
          part.name,
        );
      }
    }
  }
}

#[test]
fn fits_and_predicts_conditional_seasonalities_like_python() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../../integration/fixtures/prophet-1.4.0/conditional-map-fit.json"
  ))
  .unwrap();

  for case in fixture["cases"].as_array().unwrap() {
    let seasonalities = fixture_seasonalities(case);
    let observations = case["observations"].as_array().unwrap();
    let predictions = case["predictionRows"].as_array().unwrap();
    let column = |rows: &[Value], field: &str| -> Vec<Value> {
      rows.iter().map(|row| row[field].clone()).collect()
    };
    let train_dates: Vec<_> = observations
      .iter()
      .map(|row| epoch(&row["timestamp"]))
      .collect();
    let future_dates: Vec<_> = predictions
      .iter()
      .map(|row| epoch(&row["timestamp"]))
      .collect();
    let values: Vec<_> = observations
      .iter()
      .map(|row| row["value"].as_f64().unwrap())
      .collect();
    let train_conditions = fixture_conditions(&seasonalities, &column(observations, "conditions"));
    let future_conditions = fixture_conditions(&seasonalities, &column(predictions, "conditions"));
    let mut train = with_conditions(Rows::new(&train_dates), &train_conditions);
    let mut future = with_conditions(Rows::new(&future_dates), &future_conditions);

    let regressors: Vec<_> = case["regressors"]
      .as_array()
      .unwrap()
      .iter()
      .map(|entry| {
        assert_eq!(entry["standardization"], "never");

        Regressor {
          prior_scale: entry["priorScale"].as_f64(),
          standardize: Standardize::Never,
          ..Regressor::new(entry["name"].as_str().unwrap())
        }
      })
      .collect();
    let regressor_columns = |rows: &[Value]| -> Vec<Vec<f64>> {
      regressors
        .iter()
        .map(|regressor| {
          rows
            .iter()
            .map(|row| row["regressors"][&regressor.name].as_f64().unwrap())
            .collect()
        })
        .collect()
    };
    let train_columns = regressor_columns(observations);
    let future_columns = regressor_columns(predictions);

    for ((regressor, train_column), future_column) in
      regressors.iter().zip(&train_columns).zip(&future_columns)
    {
      train = train.regressor(&regressor.name, train_column);
      future = future.regressor(&regressor.name, future_column);
    }

    let holidays = case["events"]
      .as_array()
      .unwrap()
      .iter()
      .map(|entry| {
        let date = entry["date"].as_str().unwrap();
        let midnight = epoch(&Value::String(format!("{date}T00:00:00.000Z")));

        Holiday {
          prior_scale: entry["priorScale"].as_f64(),
          ..Holiday::new(entry["name"].as_str().unwrap(), [midnight])
        }
      })
      .collect();
    let settings = &case["settings"];
    let fitted = Prophet {
      changepoints: Changepoints::At(epochs(&settings["changepointTimestamps"])),
      changepoint_prior_scale: settings["changepointPriorScale"].as_f64().unwrap(),
      yearly: BuiltIn::Off,
      weekly: BuiltIn::Off,
      daily: BuiltIn::Off,
      seasonalities,
      holidays,
      regressors: regressors.clone(),
      ..Prophet::default()
    }
    .fit(&train, &values)
    .unwrap();

    let forecast = fitted.predict(&future).unwrap();
    let expected = &case["expected"];
    let tolerance = &case["tolerance"];
    let check = |actual: &[f64], expected: &[f64], tolerance: f64, name: &str| {
      assert_eq!(actual.len(), expected.len(), "{} {name}", case["id"]);

      for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
          (actual - expected).abs() <= tolerance,
          "{} {name} row {row}: {actual} vs {expected}",
          case["id"],
        );
      }
    };

    for (actual, name) in [(&forecast.yhat, "value"), (&forecast.trend, "trend")] {
      check(
        actual,
        &numbers(&expected[name]),
        tolerance["forecastAbsolute"].as_f64().unwrap(),
        name,
      );
    }

    let component_tolerance = tolerance["componentAbsolute"].as_f64().unwrap();
    check(
      &forecast.additive,
      &numbers(&expected["additive"]),
      component_tolerance,
      "additive",
    );
    let component_names = expected["componentNames"].as_array().unwrap();
    let components = numbers(&expected["componentsRowMajor"]);
    let width = component_names.len();

    assert_eq!(forecast.components.len(), width);
    for (index, (component, expected_name)) in
      forecast.components.iter().zip(component_names).enumerate()
    {
      assert_eq!(component.name, expected_name.as_str().unwrap());
      let expected: Vec<_> = components
        .iter()
        .skip(index)
        .step_by(width)
        .copied()
        .collect();
      check(
        &component.values,
        &expected,
        component_tolerance,
        &component.name,
      );
    }
  }
}

#[test]
fn validates_only_used_conditions_and_preserves_them_when_sorting_or_damping() {
  let timestamps = days(0..24);
  let mut values = sales(24);
  let mut active: Vec<_> = (0..24).map(|day| day % 3 != 1).collect();
  let rows = Rows::new(&timestamps);
  let conditioned = rows.clone().condition("open", &active);
  let with_extra = conditioned.clone().condition("unused", &[]);
  let prophet = Prophet {
    trend_half_life_days: Some(8.0),
    weekly: BuiltIn::Off,
    seasonalities: vec![Seasonality {
      name: "weekly-open".to_owned(),
      period_days: 7.0,
      fourier_order: 1,
      prior_scale: None,
      mode: None,
      condition: Some("open".to_owned()),
    }],
    ..Prophet::default()
  };
  let model = prophet.fit(&conditioned, &values).unwrap();
  assert_eq!(model, prophet.fit(&with_extra, &values).unwrap());
  let forecast = model.predict(&conditioned).unwrap();
  assert_eq!(forecast, model.predict(&with_extra).unwrap());

  for (&active, &value) in active.iter().zip(component(&forecast, "weekly-open")) {
    if !active {
      assert_eq!(value, 0.0);
    }
  }
  assert!(
    component(&forecast, "weekly-open")
      .iter()
      .any(|&value| value != 0.0)
  );

  for (rows, expected) in [
    (rows.clone(), Error::MissingCondition("open".to_owned())),
    (
      rows.condition("open", &[true]),
      Error::LengthMismatch {
        name: "open".to_owned(),
        expected: 24,
        actual: 1,
      },
    ),
  ] {
    assert_eq!(prophet.fit(&rows, &values).unwrap_err(), expected);
    assert_eq!(model.predict(&rows).unwrap_err(), expected);
  }

  let backwards: Vec<_> = timestamps.iter().rev().copied().collect();
  values.reverse();
  active.reverse();
  let reversed = Rows::new(&backwards).condition("open", &active);
  assert_eq!(model, prophet.fit(&reversed, &values).unwrap());

  let mut reversed_forecast = model.predict(&reversed).unwrap().yhat;
  reversed_forecast.reverse();
  assert_eq!(forecast.yhat, reversed_forecast);
}

#[test]
fn posterior_forecasts_and_component_ranges_repeat_for_all_growth_modes() {
  let timestamps = days(0..36);
  let capacity = [120.0; 36];
  let floor = [10.0; 36];
  let open: Vec<_> = (0..36).map(|day| day % 3 != 1).collect();
  let promotion: Vec<_> = (0..36).map(|day| f64::from(day % 5 == 0)).collect();
  let train = Rows::new(&timestamps)
    .capacity(&capacity)
    .floor(&floor)
    .condition("open", &open)
    .regressor("promotion", &promotion);
  let future = [38 * DAY_MS, 36 * DAY_MS, 37 * DAY_MS];
  let future_open = [true, false, true];
  let rows = Rows::new(&future)
    .capacity(&[121.0, 119.0, 122.0])
    .floor(&[11.0, 9.0, 10.0])
    .condition("open", &future_open)
    .regressor("promotion", &[0.0, 1.0, 0.0]);
  let options = IntervalOptions {
    samples: 127,
    width: 0.95,
    seed: 5,
  };

  for growth in [Growth::Linear, Growth::Flat, Growth::Logistic] {
    let prophet = Prophet {
      growth,
      scaling: ScalingMode::MinMax,
      changepoints: Changepoints::At(vec![timestamps[18]]),
      yearly: BuiltIn::Off,
      weekly: BuiltIn::Off,
      daily: BuiltIn::Off,
      seasonalities: vec![Seasonality {
        name: "weekly-open".to_owned(),
        period_days: 7.0,
        fourier_order: 1,
        prior_scale: Some(2.0),
        mode: None,
        condition: Some("open".to_owned()),
      }],
      holidays: vec![Holiday {
        upper_window: 1,
        ..Holiday::new("launch", [timestamps[12], timestamps[27], future[1]])
      }],
      regressors: vec![Regressor {
        mode: Some(ComponentMode::Multiplicative),
        ..Regressor::new("promotion")
      }],
      sampling: Some(Sampling {
        chains: 2,
        warmup: Some(35),
        ..Sampling::new(33, 3)
      }),
      ..Prophet::default()
    };
    let values: Vec<_> = (0..36)
      .map(|day| {
        let time = day as f64 / 35.0;
        let baseline = match growth {
          Growth::Linear => 30.0 + 55.0 * time,
          Growth::Flat => 55.0,
          Growth::Logistic => 10.0 + 110.0 / (1.0 + (-7.0 * (time - 0.4)).exp()),
        };
        let weekly = (std::f64::consts::TAU * day as f64 / 7.0).sin();
        let noise = ((day * 37 % 11) as f64 - 5.0) * 0.5;

        baseline * (1.0 + 0.03 * promotion[day]) + weekly * f64::from(open[day]) + noise
      })
      .collect();
    let fitted = prophet.fit(&train, &values).unwrap();
    let repeated = prophet.fit(&train, &values).unwrap();
    let diagnostics = fitted.diagnostics().unwrap();
    let repeated_diagnostics = repeated.diagnostics().unwrap();
    let (forecast, intervals) = fitted.predict_with_intervals(&rows, options).unwrap();

    assert_eq!(diagnostics.step_sizes.len(), 2);
    assert_eq!(diagnostics.step_sizes, repeated_diagnostics.step_sizes);
    assert_eq!(
      diagnostics.mean_accept_stat,
      repeated_diagnostics.mean_accept_stat
    );
    assert_eq!(forecast, fitted.predict(&rows).unwrap());
    assert_eq!(
      (forecast.clone(), intervals.clone()),
      repeated.predict_with_intervals(&rows, options).unwrap(),
      "{growth:?}",
    );
    assert_eq!(intervals.components.len(), 3);

    for (component, point) in intervals.components.iter().zip(&forecast.components) {
      assert_eq!(component.name, point.name);
      assert_eq!(component.lower.len(), future.len());
      assert_eq!(component.upper.len(), future.len());
    }

    for (row, &open) in future_open.iter().enumerate() {
      let point = forecast.yhat[row];
      let lower = intervals.yhat_lower[row];
      let upper = intervals.yhat_upper[row];
      assert!(
        lower < point && point < upper,
        "{growth:?} row {row}: [{lower}, {upper}] vs {point}"
      );
      assert!(intervals.trend_lower[row] <= intervals.trend_upper[row]);

      for component in &intervals.components {
        assert!(
          component.lower[row] <= component.upper[row],
          "{growth:?} {}",
          component.name
        );
      }

      if !open {
        assert_eq!(intervals.components[0].lower[row], 0.0);
        assert_eq!(intervals.components[0].upper[row], 0.0);
      }
    }
  }
}

#[test]
fn public_posterior_matches_direct_kernel_fit_and_prediction() {
  use crate::mixed_mcmc::{McmcSettings, fit_mixed_mcmc};
  use crate::posterior_uncertainty::{
    ComponentColumns, DrawCoefficients, PosteriorDraws, PosteriorRows, PosteriorSimulation,
    PosteriorTrend, posterior_component_intervals, simulate_posterior,
  };

  let dates = days(0..24);
  let timestamps = as_numbers(&dates);
  let values = sales(24);
  let changepoints = [timestamps[12]];
  let promotion: Vec<_> = (0..24).map(|day| f64::from(day % 3 == 0)).collect();
  let modes = [ComponentMode::Additive];
  let sampling = Sampling::new(25, 13);
  let settings = McmcSettings {
    chains: 4,
    draws: 12,
    warmup: 12,
    seed: 13,
  };
  let model = Prophet {
    changepoints: Changepoints::At(vec![dates[12]]),
    weekly: BuiltIn::Off,
    regressors: vec![Regressor::new("promotion")],
    sampling: Some(sampling),
    ..Prophet::default()
  }
  .fit(
    &Rows::new(&dates).regressor("promotion", &promotion),
    &values,
  )
  .unwrap();
  let masks = |row_count| SeasonalityMaskView {
    row_count,
    component_count: 0,
    values: &[],
  };
  let layout = AdditionalFeatureLayoutView {
    prior_scales: &[10.0],
    component_offsets: &[0],
    component_counts: &[1],
  };
  let direct = fit_mixed_mcmc(
    &timestamps,
    &values,
    MixedTrendInput::Linear {
      changepoints: &changepoints,
    },
    &[],
    masks(timestamps.len()),
    FeatureMatrixView {
      row_count: promotion.len(),
      column_count: 1,
      values: &promotion,
    },
    layout,
    &modes,
    0.05,
    ScalingMode::AbsMax,
    settings,
    None,
  )
  .unwrap();
  let MixedTrendModel::Linear(trend) = &direct.mean.trend else {
    panic!("expected a linear trend");
  };
  let future_dates = days(23..26);
  let future = as_numbers(&future_dates);
  let feature_values = [0.0, 1.0, 0.0];
  let rows = Rows::new(&future_dates).regressor("promotion", &feature_values);
  let options = IntervalOptions {
    samples: 61,
    width: 0.9,
    seed: 7,
  };
  let (forecast, intervals) = model.predict_with_intervals(&rows, options).unwrap();
  let direct_forecast = predict_mixed_map(
    &future,
    direct.mean.target_scaling,
    &direct.mean.trend,
    direct.mean.noise_scale,
    &[],
    &[],
    masks(future.len()),
    FeatureMatrixView {
      row_count: future.len(),
      column_count: 1,
      values: &feature_values,
    },
    layout,
    &direct.mean.additional_coefficients,
    &modes,
  )
  .unwrap();
  let PosteriorSimulation::Intervals(direct_intervals) = simulate_posterior(
    PosteriorDraws {
      trend: PosteriorTrend::Linear {
        time_origin: trend.time_origin,
        time_scale: trend.time_scale,
        changepoints: &changepoints,
        scaling: direct.mean.target_scaling,
      },
      count: direct.draw_count,
      values: &direct.draws,
      modes: &modes,
    },
    PosteriorRows {
      timestamps: &future,
      features: &feature_values,
      offsets: None,
    },
    SimulationOptions {
      samples: options.samples,
      interval_width: options.width,
      seed: options.seed,
    },
    false,
  )
  .unwrap() else {
    panic!("expected intervals");
  };
  let direct_ranges = posterior_component_intervals(
    DrawCoefficients {
      count: direct.draw_count,
      values: &direct.draws,
      trend_width: 3,
      modes: &modes,
    },
    &future,
    &feature_values,
    ComponentColumns {
      starts: &[0],
      counts: &[1],
    },
    options.width,
  )
  .unwrap();

  assert_eq!(direct.draw_count, 48);
  assert_eq!(
    model.diagnostics().unwrap().step_sizes,
    direct.diagnostics.unwrap().step_sizes,
  );

  for (row, forecast_row) in direct_forecast
    .values()
    .as_chunks::<5>()
    .0
    .iter()
    .enumerate()
  {
    assert_eq!(
      [
        forecast.trend[row],
        forecast.additive[row],
        forecast.multiplicative[row],
        forecast.yhat[row],
        forecast.components[0].values[row]
      ],
      *forecast_row,
    );
    assert_eq!(
      [
        intervals.trend_lower[row],
        intervals.trend_upper[row],
        intervals.yhat_lower[row],
        intervals.yhat_upper[row]
      ],
      direct_intervals.values[row * 4..(row + 1) * 4],
    );
    assert_eq!(
      [
        intervals.components[0].lower[row],
        intervals.components[0].upper[row]
      ],
      direct_ranges[row * 6 + 4..(row + 1) * 6],
    );
  }
}

#[test]
fn constant_mixed_targets_keep_one_draw_without_sampling() {
  let timestamps = days(0..24);
  let rows = Rows::new(&timestamps);
  let options = IntervalOptions {
    samples: 17,
    seed: 10,
    ..IntervalOptions::default()
  };
  let values = [4.0; 24];

  for growth in [Growth::Linear, Growth::Flat] {
    let map = Prophet {
      growth,
      ..Prophet::default()
    };
    let (expected, map_intervals) = map
      .fit(&rows, &values)
      .unwrap()
      .predict_with_intervals(&rows, options)
      .unwrap();
    let model = Prophet {
      sampling: Some(Sampling::new(2, 8)),
      ..map
    }
    .fit(&rows, &values)
    .unwrap();
    let (forecast, intervals) = model.predict_with_intervals(&rows, options).unwrap();

    assert!(model.diagnostics().is_none());
    assert_eq!(forecast, expected);
    assert_eq!(intervals.yhat_lower, map_intervals.yhat_lower);
    assert_eq!(intervals.yhat_upper, map_intervals.yhat_upper);
    assert_eq!(intervals.trend_lower, map_intervals.trend_lower);
    assert_eq!(intervals.trend_upper, map_intervals.trend_upper);
    assert_eq!(intervals.components.len(), 1);
    assert_eq!(intervals.components[0].lower, vec![0.0; timestamps.len()]);
    assert_eq!(intervals.components[0].upper, vec![0.0; timestamps.len()]);
  }
}

#[test]
fn rejects_invalid_sampling_settings_and_trend_damping() {
  use crate::mixed_mcmc::{MAX_CHAINS, MAX_DRAWS, MAX_WARMUP};

  let timestamps = days(0..20);
  let values = sales(20);
  let rows = Rows::new(&timestamps).capacity(&[200.0; 20]);
  let defaults = Sampling::new(2, 0);

  for growth in [Growth::Linear, Growth::Flat, Growth::Logistic] {
    for settings in [
      Sampling::new(1, 0),
      Sampling::new(2 * MAX_DRAWS, 0),
      Sampling::new(usize::MAX, 0),
      Sampling {
        chains: 0,
        ..defaults
      },
      Sampling {
        chains: MAX_CHAINS + 1,
        ..defaults
      },
      Sampling {
        warmup: Some(MAX_WARMUP + 1),
        ..defaults
      },
    ] {
      let error = Prophet {
        growth,
        sampling: Some(settings),
        ..Prophet::default()
      }
      .fit(&rows, &values)
      .unwrap_err();

      assert_eq!(error, Error::Sampling(McmcError::SamplingLimit));
      assert!(error.to_string().contains("posterior sampling settings"));
    }

    let error = Prophet {
      growth,
      sampling: Some(defaults),
      trend_half_life_days: Some(7.0),
      ..Prophet::default()
    }
    .fit(&rows, &values)
    .unwrap_err();

    assert_eq!(error, Error::SamplingWithTrendHalfLife);
    assert!(error.to_string().contains("trend half-life"));
  }
}
