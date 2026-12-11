use serde_json::Value;

use crate::additional_features::{
  AdditionalFeatureLayoutView, FeatureMatrixView, SeasonalityMaskView, unconditional_masks,
};
use crate::logistic_map::fit_logistic_map;
use crate::map_objective::{StanFlatObjective, StanLinearObjective};
use crate::mixed_map::{
  ComponentMode, MixedFitInput, MixedTrendInput, normalized_changepoints, prepare_mixed_fit,
};
use crate::piecewise_map::{MapTermination, resolve_automatic_changepoints};
use crate::reference_fixtures::{epoch, numbers};
use crate::seasonality::SeasonalitySpec;
use crate::stan::linear_optimizer::{
  Initialization, LinearOptimizationSummary, LinearOptimizerChoice, LinearOptimizerOptions,
  LinearTermination, StanMapObjective, WarmStart, optimize_map,
};
use crate::target_scaling::ScalingMode;

fn fixture_state(value: &Value) -> WarmStart {
  WarmStart::parse(
    value["k"].as_f64().unwrap(),
    value["m"].as_f64().unwrap(),
    value["sigmaObs"].as_f64().unwrap(),
    numbers(&value["delta"]),
    numbers(&value["beta"]),
  )
  .unwrap()
}

fn compare(label: &str, actual: &WarmStart, expected: &WarmStart, tolerance: f64) {
  let assert_value = |name: &str, actual: f64, expected: f64| {
    assert!(
      (actual - expected).abs() <= tolerance,
      "{label} {name}: {actual} versus {expected} (tolerance {tolerance:e})",
    );
  };
  assert_value("k", actual.k, expected.k);
  assert_value("m", actual.m, expected.m);
  assert_value("sigma_obs", actual.sigma_obs, expected.sigma_obs);
  for (name, actual, expected) in [
    ("delta", &actual.delta, &expected.delta),
    ("beta", &actual.beta, &expected.beta),
  ] {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
      assert_value(name, actual, expected);
    }
  }
}

fn fit_reference(
  case: &Value,
  fixture: &Value,
  warm: Option<WarmStart>,
) -> (WarmStart, LinearOptimizationSummary) {
  let rows = fixture["observations"].as_array().unwrap();
  let timestamps: Vec<_> = rows
    .iter()
    .map(|row| epoch(&row["timestamp"]) as f64)
    .collect();
  let values: Vec<_> = rows
    .iter()
    .map(|row| row["value"].as_f64().unwrap())
    .collect();
  let count = fixture["changepointCount"].as_u64().unwrap() as usize;
  let points = resolve_automatic_changepoints(&timestamps, count, 0.8).unwrap();
  let weekly = [SeasonalitySpec {
    period_days: 7.0,
    fourier_order: 3,
    prior_scale: 10.0,
  }];
  let seasonalities = if fixture["weekly"].as_bool().unwrap() {
    &weekly[..]
  } else {
    &[]
  };
  let mode = match case["seasonalityMode"].as_str().unwrap() {
    "additive" => ComponentMode::Additive,
    "multiplicative" => ComponentMode::Multiplicative,
    mode => panic!("unexpected seasonality mode {mode}"),
  };
  let modes = &vec![mode; seasonalities.len() * 6];
  let mask = unconditional_masks(rows.len(), seasonalities.len()).unwrap();
  let masks = SeasonalityMaskView {
    row_count: rows.len(),
    component_count: seasonalities.len(),
    values: &mask,
  };
  let features = FeatureMatrixView {
    row_count: rows.len(),
    column_count: 0,
    values: &[],
  };
  let layout = AdditionalFeatureLayoutView {
    prior_scales: &[],
    component_offsets: &[],
    component_counts: &[],
  };

  let max_iterations = fixture["maxIterations"].as_u64().unwrap_or(10_000) as usize;
  let options =
    LinearOptimizerOptions::parse(max_iterations, LinearOptimizerChoice::Newton).unwrap();
  let options = match warm {
    Some(warm) => options.with_warm_start(warm),
    None => options,
  };
  let growth = case["growth"].as_str().unwrap();
  if growth == "logistic" {
    let capacities: Vec<_> = rows
      .iter()
      .map(|row| row["capacity"].as_f64().unwrap())
      .collect();
    let fit = fit_logistic_map(
      &timestamps,
      &values,
      &capacities,
      None,
      &points,
      seasonalities,
      masks,
      features,
      layout,
      modes,
      0.05,
      options,
      ScalingMode::AbsMax,
    )
    .unwrap();
    let MapTermination::Stan(summary) = fit.summary.termination else {
      panic!("expected Newton completion");
    };

    return (
      WarmStart::parse(
        fit.parameters.rate,
        fit.parameters.offset,
        fit.noise_scale / fit.scaling.scale,
        fit.parameters.deltas,
        fit
          .coefficients
          .into_iter()
          .zip(modes)
          .map(|(beta, mode)| match mode {
            ComponentMode::Additive => beta / fit.scaling.scale,
            ComponentMode::Multiplicative => beta,
          })
          .collect(),
      )
      .unwrap(),
      summary,
    );
  }

  let trend = match growth {
    "linear" => MixedTrendInput::Linear {
      changepoints: &points,
    },
    "flat" => MixedTrendInput::Flat {
      changepoints: &points,
    },
    _ => panic!("unexpected growth {growth}"),
  };
  let MixedFitInput::Prepared(prepared) = prepare_mixed_fit(
    &timestamps,
    &values,
    trend,
    seasonalities,
    masks,
    features,
    layout,
    modes,
    0.05,
    ScalingMode::AbsMax,
  )
  .unwrap() else {
    panic!("expected a nonconstant fixture");
  };

  // Compare before the fitted model drops flat's prior-only state and the dummy beta.
  match trend {
    MixedTrendInput::Linear { .. } => {
      let points = normalized_changepoints(&timestamps, &points);
      let objective = StanLinearObjective::new(
        &prepared.design,
        &prepared.target,
        &points,
        &prepared.feature_priors,
        modes,
        0.05,
      )
      .unwrap();

      optimizer_state(&objective, options)
    }
    MixedTrendInput::Flat { .. } => {
      let objective = StanFlatObjective::new(
        &prepared.design,
        &prepared.target,
        points.len(),
        &prepared.feature_priors,
        modes,
        0.05,
      )
      .unwrap();

      optimizer_state(&objective, options)
    }
  }
}

fn optimizer_state(
  objective: &impl StanMapObjective,
  options: LinearOptimizerOptions,
) -> (WarmStart, LinearOptimizationSummary) {
  let fit = optimize_map(objective, options).unwrap();
  let sigma = objective.sigma_index();
  let parameters = &fit.parameters;

  (
    WarmStart::parse(
      parameters[0],
      parameters[1],
      crate::stan::math::exp(parameters[sigma]),
      parameters[2..sigma].to_vec(),
      parameters[sigma + 1..].to_vec(),
    )
    .unwrap(),
    fit.summary(),
  )
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn warm_start_matches_python() {
  let fixture: Value = serde_json::from_str(include_str!(
    "../../../integration/fixtures/prophet-1.4.0/warm-start.json"
  ))
  .unwrap();
  let tolerance = fixture["tolerances"]["parameterAbsolute"].as_f64().unwrap();
  let cases = fixture["cases"].as_array().unwrap();

  assert_eq!(cases.len(), 8);

  for case in cases {
    let name = case["id"].as_str().unwrap();
    let start = fixture_state(&case["warmStart"]);
    let (prefix, prefix_summary) = fit_reference(case, &case["first"], None);
    if case["growth"] == "logistic" {
      compare(&format!("{name} tight prefix"), &prefix, &start, 1e-12);
    }

    compare(&format!("{name} prefix"), &prefix, &start, tolerance);
    assert_eq!(
      prefix_summary.initialization,
      Initialization::Default,
      "{name}"
    );

    let (cold, cold_summary) = fit_reference(case, &case["second"], None);
    let (warm, warm_summary) = fit_reference(case, &case["second"], Some(start));
    compare(
      &format!("{name} cold"),
      &cold,
      &fixture_state(&case["expected"]["cold"]),
      tolerance,
    );
    compare(
      &format!("{name} warm"),
      &warm,
      &fixture_state(&case["expected"]["warm"]),
      tolerance,
    );
    assert_eq!(
      cold_summary.initialization,
      Initialization::Default,
      "{name}"
    );
    assert_eq!(
      warm_summary.initialization,
      Initialization::WarmStart {
        delta: name != "delta-length-mismatch",
        beta: name != "beta-length-mismatch",
      },
      "{name}"
    );

    if case["second"]["maxIterations"] == 2 {
      for summary in [cold_summary, warm_summary] {
        assert_eq!(summary.iterations, 2, "{name}");
        assert_eq!(
          summary.termination,
          LinearTermination::IterationLimit,
          "{name}"
        );
      }
    }
  }
}
