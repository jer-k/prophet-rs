use serde_json::Value;

use super::*;
use crate::prophet::{BuiltIn, Holiday, Regressor, Seasonality};
use crate::reference_fixtures::{epoch, epochs};

fn days(count: i64) -> Vec<i64> {
  (0..count).map(|day| day * DAY_MS).collect()
}

fn unseasonal() -> Prophet {
  Prophet {
    yearly: BuiltIn::Off,
    weekly: BuiltIn::Off,
    daily: BuiltIn::Off,
    ..Prophet::default()
  }
}

#[test]
fn matches_all_python_cutoff_fixtures() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../tests/fixtures/prophet-1.4.0/evaluation-cutoffs.json"
  ))
  .unwrap();

  for case in fixture["cases"].as_array().unwrap() {
    let mut timestamps = epochs(&case["trainingTimestamps"]);
    let horizon = case["horizonMs"].as_i64().unwrap();
    let initial = case["initialMs"].as_i64().unwrap();
    let period = case["periodMs"].as_i64().unwrap();
    timestamps.reverse();

    let cutoffs = generate_cutoffs(&timestamps, horizon, initial, period).unwrap();
    assert_eq!(cutoffs, epochs(&case["expectedCutoffs"]), "{}", case["id"]);

    for (cutoff, counts) in cutoffs
      .into_iter()
      .zip(case["expectedFoldCounts"].as_array().unwrap())
    {
      let train = timestamps.iter().filter(|&&t| t <= cutoff).count();
      let assess = timestamps
        .iter()
        .filter(|&&t| t > cutoff && t <= cutoff + horizon)
        .count();
      assert_eq!(train as u64, counts["training"].as_u64().unwrap());
      assert_eq!(assess as u64, counts["assessment"].as_u64().unwrap());
    }
  }
}

#[test]
fn linear_folds_match_manual_refits_and_interval_seeds() {
  let timestamps = days(65);
  let regressor: Vec<_> = (0..65)
    .map(|day| f64::from(day * day % 101) / 11.0)
    .collect();
  let condition: Vec<_> = (0..65).map(|day| day % 5 < 3).collect();
  let holiday = Holiday::new("sale", [timestamps[14], timestamps[33], timestamps[53]]);
  let values: Vec<_> = (0..65)
    .map(|day| {
      let i = day as usize;
      let repeat = if condition[i] {
        f64::from(day % 7)
      } else {
        0.0
      };

      80.0
        + 0.5 * f64::from(day)
        + repeat
        + 2.0 * regressor[i]
        + if holiday.dates.contains(&timestamps[i]) {
          4.0
        } else {
          0.0
        }
    })
    .collect();
  let seasonalities = vec![Seasonality {
    name: "sale_week".to_owned(),
    period_days: 7.0,
    fourier_order: 2,
    condition: Some("promoted".to_owned()),
    mode: None,
    prior_scale: None,
  }];
  let model = Prophet {
    regressors: vec![Regressor::new("traffic")],
    seasonalities,
    holidays: vec![holiday],
    changepoints: Changepoints::At([6, 30, 35, 51, 59].map(|i| timestamps[i]).to_vec()),
    scaling: ScalingMode::MinMax,
    ..unseasonal()
  };
  let intervals = IntervalOptions {
    samples: 40,
    seed: u32::MAX,
    ..IntervalOptions::default()
  };
  let options = CrossValidation {
    cutoffs: Some(vec![timestamps[51], timestamps[30]]),
    intervals: Some(intervals),
    ..CrossValidation::new(5 * DAY_MS)
  };

  let rows = Rows::new(&timestamps)
    .regressor("traffic", &regressor)
    .condition("promoted", &condition);
  let actual = cross_validate(&model, &rows, &values, &options).unwrap();

  let reversed_timestamps: Vec<_> = timestamps.iter().copied().rev().collect();
  let reversed_values: Vec<_> = values.iter().copied().rev().collect();
  let reversed_regressor: Vec<_> = regressor.iter().copied().rev().collect();
  let reversed_condition: Vec<_> = condition.iter().copied().rev().collect();
  let reversed = Rows::new(&reversed_timestamps)
    .regressor("traffic", &reversed_regressor)
    .condition("promoted", &reversed_condition);
  assert_eq!(
    cross_validate(&model, &reversed, &reversed_values, &options).unwrap(),
    actual
  );

  let mut expected = Vec::new();
  for (cutoff, points, seed) in [
    (
      51,
      vec![timestamps[6], timestamps[30], timestamps[35]],
      u32::MAX,
    ),
    (30, vec![timestamps[6]], 0),
  ] {
    let train = 0..cutoff + 1;
    let assess = cutoff + 1..cutoff + 6;
    let train_rows = Rows::new(&timestamps[train.clone()])
      .regressor("traffic", &regressor[train.clone()])
      .condition("promoted", &condition[train.clone()]);
    let assess_rows = Rows::new(&timestamps[assess.clone()])
      .regressor("traffic", &regressor[assess.clone()])
      .condition("promoted", &condition[assess.clone()]);
    let fitted = Prophet {
      scaling: ScalingMode::AbsMax,
      changepoints: Changepoints::At(points),
      ..model.clone()
    }
    .fit(&train_rows, &values[train])
    .unwrap();
    let (forecast, bands) = fitted
      .predict_with_intervals(&assess_rows, IntervalOptions { seed, ..intervals })
      .unwrap();

    for (index, row) in assess.enumerate() {
      expected.push(CrossValidationRow {
        cutoff: timestamps[cutoff],
        timestamp: timestamps[row],
        actual: values[row],
        yhat: forecast.yhat[index],
        interval: Some((bands.yhat_lower[index], bands.yhat_upper[index])),
      });
    }
  }

  assert_eq!(actual, expected);
}

#[test]
fn logistic_folds_refit_with_each_rows_capacity_and_floor() {
  let timestamps = days(45);
  let capacity: Vec<_> = (0..45).map(|day| f64::from(100 + 2 * (day % 9))).collect();
  let floor: Vec<_> = (0..45).map(|day| f64::from(10 + day % 3)).collect();
  let values: Vec<_> = (0..45)
    .map(|i| {
      let t = i as f64 / 44.0;

      floor[i] + (capacity[i] - floor[i]) / (1.0 + (-7.0 * (t - 0.4)).exp()) + (i % 4) as f64 / 4.0
    })
    .collect();
  let model = Prophet {
    growth: Growth::Logistic,
    changepoints: Changepoints::Automatic {
      count: 2,
      range: 0.8,
    },
    ..unseasonal()
  };
  let options = CrossValidation {
    scaling: ScalingMode::MinMax,
    cutoffs: Some(vec![timestamps[21], timestamps[34]]),
    ..CrossValidation::new(4 * DAY_MS)
  };
  let rows = Rows::new(&timestamps).capacity(&capacity).floor(&floor);
  let actual = cross_validate(&model, &rows, &values, &options).unwrap();

  let mut expected = Vec::new();
  for cutoff in [21, 34] {
    let train = 0..cutoff + 1;
    let assess = cutoff + 1..cutoff + 5;
    let train_rows = Rows::new(&timestamps[train.clone()])
      .capacity(&capacity[train.clone()])
      .floor(&floor[train.clone()]);
    let assess_rows = Rows::new(&timestamps[assess.clone()])
      .capacity(&capacity[assess.clone()])
      .floor(&floor[assess.clone()]);
    let forecast = Prophet {
      scaling: ScalingMode::MinMax,
      ..model.clone()
    }
    .fit(&train_rows, &values[train])
    .unwrap()
    .predict(&assess_rows)
    .unwrap();

    for (row, yhat) in assess.zip(forecast.yhat) {
      expected.push(CrossValidationRow {
        cutoff: timestamps[cutoff],
        timestamp: timestamps[row],
        actual: values[row],
        yhat,
        interval: None,
      });
    }
  }

  assert_eq!(actual, expected);
}

#[test]
fn resolves_auto_yearly_on_full_history_and_uses_it_in_short_folds() {
  let timestamps: Vec<_> = (0..=750).step_by(15).map(|day| day * DAY_MS).collect();
  let values: Vec<_> = timestamps
    .iter()
    .enumerate()
    .map(|(i, &timestamp)| {
      let cycle = timestamp as f64 / DAY_MS as f64 / 365.25 * std::f64::consts::TAU;

      60.0 + 12.0 * cycle.sin() + (i % 7) as f64 / 3.0
    })
    .collect();
  let model = Prophet {
    yearly: BuiltIn::Auto,
    changepoints: Changepoints::At(Vec::new()),
    ..unseasonal()
  };
  let cutoff = 40;
  let options = CrossValidation {
    cutoffs: Some(vec![timestamps[cutoff]]),
    ..CrossValidation::new(30 * DAY_MS)
  };
  let actual = cross_validate(&model, &Rows::new(&timestamps), &values, &options).unwrap();

  let train = Rows::new(&timestamps[..=cutoff]);
  let assess = Rows::new(&timestamps[cutoff + 1..cutoff + 3]);
  let train_values = &values[..=cutoff];
  let auto = model
    .fit(&train, train_values)
    .unwrap()
    .predict(&assess)
    .unwrap();
  let enabled = Prophet {
    yearly: BuiltIn::On,
    ..model.clone()
  };
  let yearly = enabled
    .fit(&train, train_values)
    .unwrap()
    .predict(&assess)
    .unwrap();

  assert!(auto.components.is_empty());
  assert_eq!(yearly.components[0].name, "yearly");
  assert!((auto.yhat[0] - yearly.yhat[0]).abs() > 1.0);
  assert_eq!(
    actual.into_iter().map(|row| row.yhat).collect::<Vec<_>>(),
    yearly.yhat
  );

  let defaults = CrossValidation::new(61 * DAY_MS);
  let resolved = model.with_resolved_seasonalities(&timestamps);
  let cutoffs = plan_cutoffs(&timestamps, &resolved, &defaults).unwrap();
  assert!(cutoffs[0] >= 365 * DAY_MS + DAY_MS / 4);
  assert!(cutoffs[0] < 396 * DAY_MS);
  assert_eq!(cutoffs[1] - cutoffs[0], defaults.horizon_ms / 2);
}

#[test]
fn drops_nan_targets_before_planning_and_selecting_columns() {
  let clean_timestamps = days(15);
  let clean_values: Vec<_> = (0..15).map(|day| f64::from(25 + day + day % 5)).collect();
  let clean_regressors: Vec<_> = (0..15).map(|day| f64::from(day % 3)).collect();
  let model = Prophet {
    regressors: vec![Regressor::new("x")],
    ..unseasonal()
  };
  let options = CrossValidation::new(2 * DAY_MS);
  let clean = Rows::new(&clean_timestamps).regressor("x", &clean_regressors);
  let expected = cross_validate(&model, &clean, &clean_values, &options).unwrap();

  let mut timestamps = clean_timestamps;
  let mut values = clean_values;
  let mut regressors = clean_regressors;
  for timestamp in [-100 * DAY_MS, 7 * DAY_MS + 1, 800 * DAY_MS] {
    timestamps.push(timestamp);
    values.push(f64::NAN);
    regressors.push(f64::INFINITY);
  }
  let rows = Rows::new(&timestamps).regressor("x", &regressors);

  assert_eq!(
    cross_validate(&model, &rows, &values, &options).unwrap(),
    expected
  );
}

#[test]
fn cutoff_defaults_round_half_milliseconds_up() {
  let timestamps: Vec<_> = (0..=40).collect();
  let cutoffs = plan_cutoffs(&timestamps, &unseasonal(), &CrossValidation::new(5)).unwrap();

  assert_eq!(cutoffs, [17, 20, 23, 26, 29, 32, 35]);
  assert_eq!(
    generate_cutoffs(&[i64::MIN, i64::MAX], i64::MAX, 0, i64::MAX).unwrap(),
    [0]
  );
}

#[test]
fn rejects_a_period_in_days_when_it_produces_too_many_millisecond_cutoffs() {
  let dates = [0, 10 * DAY_MS, 20 * DAY_MS];
  assert_eq!(
    generate_cutoffs(&dates, 10 * DAY_MS, 0, 7),
    Err(Error::TooManyCutoffs)
  );

  // A large gap skips cutoffs that have no assessment rows.
  assert_eq!(
    generate_cutoffs(&[0, 20 * DAY_MS], 1, 0, 1),
    Ok(vec![20 * DAY_MS - 1])
  );
}

#[test]
fn rejects_invalid_cutoff_generation_inputs() {
  let dates = [0, 3, 5];
  for (dates, horizon, initial, period, expected) in [
    (&[][..], 1, 1, 1, Error::EmptyHistory),
    (&dates[..], 0, 1, 1, Error::InvalidHorizon),
    (&dates[..], 1, 1, 0, Error::InvalidPeriod),
    (&dates[..], 1, -1, 1, Error::InvalidInitial),
    (&dates[..], 6, 1, 1, Error::HorizonExceedsHistory),
    (&dates[..], 4, 2, 1, Error::InsufficientInitialHistory),
  ] {
    assert_eq!(
      generate_cutoffs(dates, horizon, initial, period),
      Err(expected)
    );
  }
}

#[test]
fn rejects_bad_explicit_cutoffs_and_identifies_failed_folds() {
  let dates = [0, 5, 15, 25];
  let values = [2.0, 5.0, 11.0, 12.0];
  let rows = Rows::new(&dates);
  let model = unseasonal();
  for (cutoffs, error) in [
    (vec![], Error::EmptyCutoffs),
    (vec![15, 0], Error::CutoffTooEarly(0)),
    (vec![15, 22], Error::CutoffTooLate(22)),
    (
      vec![1],
      Error::Fold {
        cutoff: 1,
        source: ModelError::Fit(PiecewiseMapError::InsufficientObservations),
      },
    ),
    (vec![5], Error::EmptyAssessment(5)),
  ] {
    let options = CrossValidation {
      cutoffs: Some(cutoffs),
      ..CrossValidation::new(4)
    };
    assert_eq!(cross_validate(&model, &rows, &values, &options), Err(error));
  }

  let options = CrossValidation {
    cutoffs: Some(vec![12]),
    ..CrossValidation::new(4)
  };
  let error = cross_validate(&model, &rows, &values[..1], &options).unwrap_err();
  assert!(matches!(
    error,
    Error::History(ModelError::LengthMismatch { .. })
  ));

  let with_regressor = Prophet {
    regressors: vec![Regressor::new("x")],
    ..model.clone()
  };
  let error = cross_validate(&with_regressor, &rows, &values, &options).unwrap_err();
  assert_eq!(
    error,
    Error::Fold {
      cutoff: 12,
      source: ModelError::MissingRegressor("x".to_owned())
    }
  );
  assert!(error.to_string().contains("cutoff 12"));
  assert!(std::error::Error::source(&error).is_some());

  let invalid_intervals = CrossValidation {
    intervals: Some(IntervalOptions {
      samples: 0,
      ..IntervalOptions::default()
    }),
    ..options
  };
  let error = cross_validate(&model, &rows, &values, &invalid_intervals).unwrap_err();
  assert!(matches!(
    error,
    Error::Fold {
      cutoff: 12,
      source: ModelError::Intervals(_)
    }
  ));
}

#[test]
fn matches_python_metric_fixtures_bit_for_bit() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../tests/fixtures/prophet-1.4.0/evaluation-metrics.json"
  ))
  .unwrap();
  let first_cutoff = epoch(&Value::from("2024-01-01T00:00:00.000Z"));
  let mut checked = 0;

  for case in fixture["cases"].as_array().unwrap() {
    let unit = if case["horizon"] == "calendar-month" {
      HorizonUnit::CalendarMonths
    } else {
      HorizonUnit::Elapsed
    };
    let key = if unit == HorizonUnit::Elapsed {
      "horizonMs"
    } else {
      "horizonMonths"
    };
    let rows: Vec<_> = case["rows"]
      .as_array()
      .unwrap()
      .iter()
      .map(|row| {
        let cutoff = first_cutoff + row["fold"].as_i64().unwrap() * 7 * DAY_MS;

        CrossValidationRow {
          cutoff,
          timestamp: cutoff + row["horizonMs"].as_i64().unwrap(),
          actual: row["actual"].as_f64().unwrap(),
          yhat: row["predicted"].as_f64().unwrap(),
          interval: Some((
            row["lower"].as_f64().unwrap(),
            row["upper"].as_f64().unwrap(),
          )),
        }
      })
      .collect();

    for expected in case["aggregations"].as_array().unwrap() {
      let aggregation = &expected["aggregation"];
      let rolling_window = match aggregation["kind"].as_str().unwrap() {
        "rows" => -1.0,
        "horizons" => 0.0,
        "overall" => 1.0,
        "rolling" if aggregation["window"]["kind"] == "fraction" => {
          aggregation["window"]["value"].as_f64().unwrap()
        }
        "rolling" => continue,
        _ => unreachable!(),
      };
      let label = format!("{} {aggregation}", case["id"]);
      let mut expected: Vec<_> = expected["points"].as_array().unwrap().iter().collect();
      if rolling_window < 0.0 {
        expected
          .sort_by_key(|point| (point[key].as_i64().unwrap(), point["row"].as_u64().unwrap()));
      }

      let actual = performance_metrics(&rows, rolling_window, unit).unwrap();
      assert_eq!(actual.len(), expected.len(), "{label}");
      for (index, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert_eq!(
          actual.horizon,
          expected[key].as_i64().unwrap(),
          "{label} point {index}"
        );
        let scores = &expected["scores"];

        for (name, actual) in [
          ("mse", Some(actual.mse)),
          ("rmse", Some(actual.rmse)),
          ("mae", Some(actual.mae)),
          ("mape", actual.mape),
          ("mdape", Some(actual.mdape)),
          ("smape", Some(actual.smape)),
          ("coverage", actual.coverage),
        ] {
          let expected = scores[name].as_f64();
          if name == "mdape" && expected.is_none() {
            continue;
          }
          assert_eq!(
            actual.map(f64::to_bits),
            expected.map(f64::to_bits),
            "{label} point {index} {name}: {actual:?} vs {expected:?}",
          );
        }
      }
      checked += 1;
    }
  }

  assert_eq!(checked, 26);
}

#[test]
fn zero_actuals_preserve_python_mdape_and_smape() {
  let zero = CrossValidationRow {
    cutoff: 0,
    timestamp: 1,
    actual: 0.0,
    yhat: 0.0,
    interval: Some((0.0, 0.0)),
  };
  let rows = [
    zero,
    CrossValidationRow {
      yhat: 1.0,
      interval: None,
      ..zero
    },
  ];
  let raw = performance_metrics(&rows, -0.01, HorizonUnit::Elapsed).unwrap();

  assert!(raw[0].mdape.is_nan());
  assert_eq!(raw[1].mdape, f64::INFINITY);
  assert_eq!(raw[0].smape, 0.0);
  assert_eq!(raw[1].smape, 2.0);
  assert!(
    raw
      .iter()
      .all(|point| point.mape.is_none() && point.coverage.is_none())
  );

  let overall = performance_metrics(&rows, 1.0, HorizonUnit::Elapsed).unwrap();
  assert!(overall[0].mdape.is_nan());
  let overall = performance_metrics(&rows[1..], 1.0, HorizonUnit::Elapsed).unwrap();
  assert_eq!(overall[0].mdape, f64::INFINITY);
}

#[test]
fn rejects_invalid_metrics_inputs() {
  let row = CrossValidationRow {
    cutoff: i64::MIN,
    timestamp: i64::MAX,
    actual: 1.0,
    yhat: 1.0,
    interval: None,
  };
  assert_eq!(
    performance_metrics(&[row], f64::NAN, HorizonUnit::Elapsed),
    Err(Error::InvalidRollingWindow)
  );
  assert_eq!(
    performance_metrics(&[row], 0.0, HorizonUnit::Elapsed),
    Err(Error::HorizonOverflow { row: 0 })
  );
  let invalid = CrossValidationRow {
    yhat: f64::INFINITY,
    ..row
  };
  assert_eq!(
    performance_metrics(&[invalid], 0.0, HorizonUnit::CalendarMonths),
    Err(Error::InvalidMetricRow { row: 0 })
  );
  assert!(
    performance_metrics(&[], 0.0, HorizonUnit::Elapsed)
      .unwrap()
      .is_empty()
  );
}

#[test]
fn regression_rolling_mse_cannot_be_negative() {
  let rows = [1.0, 1.0, 1.1, 3.0]
    .into_iter()
    .enumerate()
    .map(|(i, yhat)| CrossValidationRow {
      cutoff: 0,
      timestamp: i as i64 + 1,
      actual: 1.0,
      yhat,
      interval: None,
    })
    .collect::<Vec<_>>();
  let scores = performance_metrics(&rows, 0.5, HorizonUnit::Elapsed).unwrap();

  assert_eq!(scores[0].horizon, 2);
  assert_eq!(scores[0].mse, 0.0);
  assert_eq!(scores[0].rmse, 0.0);
}

#[test]
fn fits_regressor_standardization_from_each_folds_training_rows() {
  let dates = days(14);
  let regressor = [
    5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 3.0, 7.0, 4.0, 6.0, 2.0, 8.0,
  ];
  let target: Vec<_> = (0..14)
    .map(|day| 2.0 + f64::from(day % 3) + regressor[day as usize])
    .collect();
  let mut setting = Regressor::new("price");
  setting.standardize = crate::prophet::Standardize::Always;
  let mut model = unseasonal();
  model.growth = Growth::Flat;
  model.changepoints = Changepoints::At(vec![]);
  model.regressors.push(setting);

  let rows = Rows::new(&dates).regressor("price", &regressor);
  let mut options = CrossValidation::new(2 * DAY_MS);
  options.cutoffs = Some(vec![dates[7]]);
  let result = cross_validate(&model, &rows, &target, &options).unwrap();

  // The training column is constant, so the fold uses the identity transform.
  model.regressors[0].standardize = crate::prophet::Standardize::Never;
  let train = Rows::new(&dates[..8]).regressor("price", &regressor[..8]);
  let future = Rows::new(&dates[8..10]).regressor("price", &regressor[8..10]);
  let expected = model
    .fit(&train, &target[..8])
    .unwrap()
    .predict(&future)
    .unwrap();
  assert_eq!(
    result.iter().map(|row| row.yhat).collect::<Vec<_>>(),
    expected.yhat
  );
  assert_ne!(result[0].yhat, result[1].yhat);
}

#[test]
fn median_window_preserves_input_order_for_repeated_horizons() {
  let mut rows =
    [(1, 1.0), (2, 2.0), (1, 9.0), (2, 3.0)].map(|(horizon, yhat)| CrossValidationRow {
      cutoff: 0,
      timestamp: horizon,
      actual: 1.0,
      yhat,
      interval: None,
    });
  let scores = performance_metrics(&rows, 0.75, HorizonUnit::Elapsed).unwrap();

  assert_eq!((scores[0].horizon, scores[0].mdape), (2, 2.0));

  rows.swap(0, 2);
  let reordered = performance_metrics(&rows, 0.75, HorizonUnit::Elapsed).unwrap();
  assert_eq!((reordered[0].horizon, reordered[0].mdape), (2, 1.0));
}
