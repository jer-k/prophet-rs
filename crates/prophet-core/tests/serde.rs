#![cfg(feature = "serde")]

use serde_json::{Value, json};

use prophet_core::diagnostics::{
  CrossValidation, CrossValidationRow, HorizonUnit, PerformanceMetrics, performance_metrics,
};
use prophet_core::prophet::{
  BuiltIn, Changepoints, ComponentMode, FittedProphet, Growth, Holiday, IntervalOptions, Prophet,
  Regressor, Rows, Sampling, ScalingMode, Seasonality,
};

const DAY: i64 = 86_400_000;

// Lock the v1 format independently of whatever the current serializer produces.
const VERSION_ONE: &str = r#"{
  "version": 1,
  "trend": {"Linear": {
    "intercept": 2.0, "slope": 4.0, "target_offset": 3.0, "target_scale": 5.0,
    "segments": {"origin": 0.0, "scale": 10.0, "changepoints": [2.0, 7.0], "deltas": [-3.0, 5.0]}
  }},
  "noise_scale": 0.25,
  "seasonal_coefficients": [],
  "additional_coefficients": [5.0, -2.0, 4.0],
  "seasonalities": [],
  "holidays": [
    {"name": "launch", "days": [0], "mode": "Additive"},
    {"name": "launch", "days": [1], "mode": "Additive"}
  ],
  "regressors": [{"name": "sales", "mean": 2.0, "deviation": 2.0, "mode": "Multiplicative"}],
  "damping": null,
  "posterior": null
}"#;

#[test]
fn version_one_keeps_loading_and_forecasting() {
  let fitted: FittedProphet = serde_json::from_str(VERSION_ONE).unwrap();
  let rows = Rows::new(&[0, 10, 20]).regressor("sales", &[2.0, 3.0, 1.0]);
  let forecast = fitted.predict(&rows).unwrap();

  assert_bits(&forecast.trend, &[5.0, 8.1, 14.1]);
  assert_bits(&forecast.additive, &[5.0; 3]);
  assert_bits(&forecast.multiplicative, &[0.0, 2.0, -2.0]);
  assert_bits(&forecast.yhat, &[10.0, 8.1 * 3.0 + 5.0, -14.1 + 5.0]);
  assert_eq!(forecast.components[0].name, "launch");
  assert_eq!(forecast.components[1].name, "sales");
  assert!(fitted.diagnostics().is_none());
  assert_eq!(
    serde_json::to_value(fitted).unwrap(),
    serde_json::from_str::<Value>(VERSION_ONE).unwrap()
  );
}

#[test]
fn forecast_and_intervals_round_trip() {
  let timestamps: Vec<_> = (0..36).map(|day| day * DAY).collect();
  let capacity = [120.0; 36];
  let floor = [10.0; 36];
  let open: Vec<_> = (0..36).map(|day| day % 3 != 1).collect();
  let sales: Vec<_> = (0..36).map(|day| f64::from(day % 5) / 3.0).collect();
  let train = Rows::new(&timestamps)
    .condition("open", &open)
    .regressor("sales", &sales);
  let future = [38 * DAY, 34 * DAY, 36 * DAY];
  let rows = Rows::new(&future)
    .condition("open", &[true, false, true])
    .regressor("sales", &[1.5, 2.0, -1.0]);

  let mut saw_finite_diagnostics = false;
  let mut saw_undefined_diagnostics = false;
  for (growth, explicit) in [
    (Growth::Linear, false),
    (Growth::Flat, false),
    (Growth::Logistic, false),
    (Growth::Logistic, true),
  ] {
    let mut train = train.clone();
    let mut rows = rows.clone();

    if growth == Growth::Logistic {
      train = train.capacity(&capacity);
      rows = rows.capacity(&[121.0, 119.0, 122.0]);
    }
    if explicit {
      train = train.floor(&floor);
      rows = rows.floor(&[11.0, 9.0, 10.0]);
    }

    let values: Vec<_> = (0..36)
      .map(|day| {
        let time = day as f64 / 35.0;
        let baseline = match growth {
          Growth::Linear => 30.0 + 55.0 * time,
          Growth::Flat => 55.0,
          Growth::Logistic => 10.0 + 110.0 / (1.0 + (-7.0 * (time - 0.4)).exp()),
          _ => unreachable!("test only covers linear, flat and logistic growth"),
        };
        let weekly = (std::f64::consts::TAU * day as f64 / 7.0).sin();
        let noise = ((day * 37 % 11) as f64 - 5.0) * 0.5;

        baseline * (1.0 + 0.03 * sales[day]) + weekly * f64::from(open[day]) + noise
      })
      .collect();

    // Short chains leave ESS undefined. Longer chains also exercise finite diagnostics.
    for (half_life, draws) in [(None, 0), (Some(2.7), 0), (None, 6), (None, 16)] {
      let mut seasonal = Seasonality::new("weekly-open", 7.0, 1);
      seasonal.prior_scale = Some(2.0);
      seasonal.mode = Some(ComponentMode::Multiplicative);
      seasonal.condition = Some("open".to_owned());

      let mut holiday = Holiday::new("launch", [timestamps[12], timestamps[27], future[2]]);
      holiday.upper_window = 1;

      let mut regressor = Regressor::new("sales");
      regressor.mode = Some(ComponentMode::Multiplicative);

      let mut config = Prophet::default();
      config.growth = growth;
      config.trend_half_life_days = half_life;
      config.scaling = ScalingMode::MinMax;
      config.changepoints = Changepoints::At(vec![timestamps[9], timestamps[18]]);
      config.yearly = BuiltIn::Off;
      config.weekly = BuiltIn::On;
      config.daily = BuiltIn::Off;
      config.seasonalities = vec![seasonal];
      config.holidays = vec![holiday];
      config.regressors = vec![regressor];
      config.sampling = (draws != 0).then(|| {
        let mut sampling = Sampling::new(2 * draws, 3);
        sampling.chains = 2;
        sampling.warmup = Some(35);

        sampling
      });
      assert_data_round_trip(&config);
      let fitted = config.fit(&train, &values).unwrap();
      let saved = serde_json::to_vec(&fitted).unwrap();
      let loaded: FittedProphet = serde_json::from_slice(&saved).unwrap();
      let options = IntervalOptions::new(47, 0.93, 5);
      assert_data_round_trip(&options);

      let (expected, expected_intervals) = fitted.predict_with_intervals(&rows, options).unwrap();
      let (actual, actual_intervals) = loaded.predict_with_intervals(&rows, options).unwrap();
      // JSON's float representation distinguishes all finite floats, including signed zero.
      // Use serialized bytes to compare every value, component name and interval.
      assert_eq!(
        serde_json::to_vec(&actual).unwrap(),
        serde_json::to_vec(&expected).unwrap()
      );
      assert_eq!(
        serde_json::to_vec(&actual_intervals).unwrap(),
        serde_json::to_vec(&expected_intervals).unwrap()
      );
      assert_eq!(
        serde_json::to_vec(&loaded.predict(&rows).unwrap()).unwrap(),
        serde_json::to_vec(&expected).unwrap()
      );
      assert_data_round_trip(&actual);
      assert_data_round_trip(&actual_intervals);

      if draws == 0 {
        assert!(fitted.diagnostics().is_none());
        assert!(loaded.diagnostics().is_none());
        continue;
      }

      let expected = fitted.diagnostics().unwrap();
      let actual = loaded.diagnostics().unwrap();
      assert_eq!(actual.divergences, expected.divergences);
      assert_eq!(actual.warmup_divergences, expected.warmup_divergences);
      assert_eq!(actual.max_depth_hits, expected.max_depth_hits);
      assert_bits(&actual.step_sizes, &expected.step_sizes);
      assert_bits(&[actual.mean_accept_stat], &[expected.mean_accept_stat]);
      for (actual, expected) in [
        (actual.max_rhat, expected.max_rhat),
        (actual.min_ess_bulk, expected.min_ess_bulk),
        (actual.min_ess_tail, expected.min_ess_tail),
      ] {
        if expected.is_nan() {
          assert!(actual.is_nan());
          saw_undefined_diagnostics = true;
        } else {
          assert_bits(&[actual], &[expected]);
          saw_finite_diagnostics |= expected.is_finite();
        }
      }
    }
  }

  assert!(saw_finite_diagnostics && saw_undefined_diagnostics);
}

#[test]
fn shortcut_draw_round_trips_without_diagnostics() {
  let dates = [0, DAY, 2 * DAY];
  let rows = Rows::new(&dates);
  let mut config = Prophet::default();
  config.sampling = Some(Sampling::new(2, 8));
  let fitted = config.fit(&rows, &[4.0; 3]).unwrap();
  let value = serde_json::to_value(&fitted).unwrap();
  assert_eq!(value["posterior"]["count"], 1);

  let loaded: FittedProphet = serde_json::from_value(value).unwrap();
  let mut options = IntervalOptions::default();
  options.samples = 19;
  assert!(loaded.diagnostics().is_none());
  assert_eq!(
    loaded.predict_with_intervals(&rows, options).unwrap(),
    fitted.predict_with_intervals(&rows, options).unwrap()
  );
}

#[test]
fn invalid_format_and_corrupt_state_return_errors() {
  let v1: Value = serde_json::from_str(VERSION_ONE).unwrap();
  let changed_version = VERSION_ONE.replace(r#""version": 1"#, r#""version": 200"#);
  let error = serde_json::from_str::<FittedProphet>(&changed_version).unwrap_err();
  assert!(
    error
      .to_string()
      .contains("unsupported fitted Prophet format version 200")
  );
  assert!(serde_json::from_str::<FittedProphet>(&VERSION_ONE[..VERSION_ONE.len() - 2]).is_err());
  assert!(serde_json::from_str::<FittedProphet>(&VERSION_ONE.replace("0.25", "1e999")).is_err());

  let mut without_nulls = v1.clone();
  without_nulls
    .as_object_mut()
    .unwrap()
    .retain(|_, value| !value.is_null());
  assert_eq!(
    serde_json::from_value::<FittedProphet>(without_nulls).unwrap(),
    serde_json::from_value::<FittedProphet>(v1.clone()).unwrap()
  );

  let mut missing = v1.clone();
  missing.as_object_mut().unwrap().remove("noise_scale");
  assert!(serde_json::from_value::<FittedProphet>(missing).is_err());

  for (label, pointer, replacement) in [
    (
      "short coefficients",
      "/additional_coefficients",
      json!([5.0, -2.0]),
    ),
    (
      "negative target scale",
      "/trend/Linear/target_scale",
      json!(-1.0),
    ),
    (
      "zero time scale",
      "/trend/Linear/segments/scale",
      json!(0.0),
    ),
    ("null noise", "/noise_scale", Value::Null),
    ("zero noise", "/noise_scale", json!(0.0)),
    (
      "wrong deltas",
      "/trend/Linear/segments/deltas",
      json!([-3.0]),
    ),
    (
      "unsorted changepoints",
      "/trend/Linear/segments/changepoints",
      json!([7.0, 2.0]),
    ),
    (
      "out of bounds changepoints",
      "/trend/Linear/segments/changepoints",
      json!([2.0, 11.0]),
    ),
    ("wrong holiday count", "/holidays", json!([])),
    ("wrong regressor count", "/regressors", json!([])),
    ("wrong mode", "/holidays/1/mode", json!("Multiplicative")),
    ("reserved name", "/regressors/0/name", json!("trend")),
    ("duplicate name", "/regressors/0/name", json!("launch")),
    (
      "zero regressor deviation",
      "/regressors/0/deviation",
      json!(0.0),
    ),
    (
      "unsupported offsets",
      "/regressors/0",
      json!({"name":"sales","mean":2.0,"deviation":2.0,"mode":"Multiplicative","offset":9}),
    ),
    (
      "huge Fourier order",
      "/seasonalities",
      json!([{"name":"weekly","period_days":7.0,"fourier_order":usize::MAX,"mode":"Additive","condition":null}]),
    ),
    (
      "invalid condition",
      "/seasonalities",
      json!([{"name":"weekly","period_days":7.0,"fourier_order":1,"mode":"Additive","condition":"floor"}]),
    ),
    (
      "huge draw count",
      "/posterior",
      json!({"count":usize::MAX,"draws":[],"diagnostics":null}),
    ),
    (
      "wrong draw width",
      "/posterior",
      json!({"count":1,"draws":[1.0],"diagnostics":null}),
    ),
    (
      "nonpositive draw noise",
      "/posterior",
      json!({"count":1,"draws":[2.0,4.0,-3.0,5.0,0.0,5.0,-2.0,4.0],"diagnostics":null}),
    ),
    (
      "wrong damping endpoint",
      "/damping",
      json!({"end":1,"level":4.0,"half_life_days":1.0}),
    ),
    (
      "wrong half life",
      "/damping",
      json!({"end":10,"level":4.0,"half_life_days":-1.0}),
    ),
  ] {
    let mut invalid = v1.clone();
    *invalid.pointer_mut(pointer).unwrap() = replacement;
    if label == "invalid condition" {
      invalid["seasonal_coefficients"] = json!([0.0, 0.0]);
    }
    assert!(
      serde_json::from_value::<FittedProphet>(invalid).is_err(),
      "{label}"
    );
  }
}

#[test]
fn corrupted_logistic_metadata_and_sampler_health_are_rejected() {
  let train_dates: Vec<_> = (0..20).map(|day| day * DAY).collect();
  let targets: Vec<_> = (0..20).map(|day| 2.0 + f64::from(day) / 3.0).collect();
  let mut sampling = Sampling::new(6, 5);
  sampling.chains = 2;
  sampling.warmup = Some(9);

  let mut config = Prophet::default();
  config.growth = Growth::Logistic;
  config.changepoints = Changepoints::At(vec![train_dates[3], train_dates[6]]);
  config.weekly = BuiltIn::Off;
  config.sampling = Some(sampling);
  let fitted = config
    .fit(&Rows::new(&train_dates).capacity(&[15.0; 20]), &targets)
    .unwrap();
  let saved = serde_json::to_value(&fitted).unwrap();

  for (pointer, replacement) in [
    (
      "/trend/Logistic/segments/changepoints",
      json!([6 * DAY, 3 * DAY]),
    ),
    ("/trend/Logistic/segments/deltas", json!([0.5])),
    ("/trend/Logistic/implicit_floor", json!("Infinity")),
    ("/posterior/diagnostics", Value::Null),
    ("/posterior/diagnostics/divergences", json!(99)),
    ("/posterior/diagnostics/step_sizes", json!([0.0, 1.0])),
    ("/posterior/diagnostics/min_ess_bulk", Value::Null),
  ] {
    let mut invalid = saved.clone();
    *invalid.pointer_mut(pointer).unwrap() = replacement;
    assert!(
      serde_json::from_value::<FittedProphet>(invalid).is_err(),
      "{pointer}"
    );
  }
}

#[test]
fn plain_diagnostics_data_round_trips() {
  let mut config = CrossValidation::new(3 * DAY);
  config.intervals = Some(IntervalOptions::default());
  assert_data_round_trip(&config);
  let rows = [
    CrossValidationRow {
      cutoff: 0,
      timestamp: DAY,
      actual: 0.0,
      yhat: 0.0,
      interval: None,
    },
    CrossValidationRow {
      cutoff: 0,
      timestamp: 2 * DAY,
      actual: 0.0,
      yhat: 1.0,
      interval: Some((0.0, 2.0)),
    },
  ];
  assert_data_round_trip(&rows);
  let scores = performance_metrics(&rows, -1.0, HorizonUnit::Elapsed).unwrap();
  let loaded: Vec<PerformanceMetrics> =
    serde_json::from_str(&serde_json::to_string(&scores).unwrap()).unwrap();

  let json = serde_json::to_value(scores[1]).unwrap();
  assert_eq!(json["mse"], json!(1.0));
  assert_eq!(json["mdape"], json!("Infinity"));
  assert!(scores[0].mdape.is_nan() && loaded[0].mdape.is_nan());
  assert_eq!(scores[1].mdape, f64::INFINITY);
  assert_eq!(scores[1], loaded[1]);

  let extreme = CrossValidationRow {
    actual: 1e-7,
    yhat: f64::MAX,
    ..rows[0]
  };
  let extreme_scores = performance_metrics(&[extreme], -1.0, HorizonUnit::Elapsed).unwrap();
  assert_eq!(extreme_scores[0].mape, Some(f64::INFINITY));
  assert_data_round_trip(&extreme_scores);
}

fn assert_bits(actual: &[f64], expected: &[f64]) {
  let bits = |values: &[f64]| {
    values
      .iter()
      .map(|value| value.to_bits())
      .collect::<Vec<_>>()
  };

  assert_eq!(bits(actual), bits(expected));
}

fn assert_data_round_trip<T>(data: &T)
where
  T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
  let json = serde_json::to_string(data).unwrap();
  assert_eq!(&serde_json::from_str::<T>(&json).unwrap(), data);
}
