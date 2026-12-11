use prophet_core::diagnostics::{
  CrossValidationRow, HorizonUnit, cross_validate, performance_metrics,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::input::{Case, Columns, Dataset, History, Workload};
use crate::{Result, ensure};

fn window(workload: &Workload) -> Result<f64> {
  match workload.metric_aggregation.as_deref() {
    Some("overall") => Ok(1.0),
    Some("horizons") => Ok(0.0),
    Some("rolling") => Ok(0.5),
    _ => Err("missing or invalid metric aggregation".into()),
  }
}

pub fn evaluate(
  case: &Case,
  history: &History,
  intervals: bool,
) -> Result<Vec<CrossValidationRow>> {
  Ok(cross_validate(
    &case.workload.options(&history.columns.timestamps)?,
    &history.columns.rows(),
    &history.values,
    &case.workload.evaluation(intervals)?,
  )?)
}

pub fn plan(case: &Case, history: &Columns) -> Result<(Vec<i64>, usize, usize)> {
  let options = case.workload.evaluation(false)?;
  let cutoffs = options
    .cutoffs
    .ok_or("benchmark evaluation requires explicit cutoffs")?;
  let mut timestamps = history.timestamps.clone();
  timestamps.sort_unstable();
  let mut training = 0;
  let mut assessment = 0;
  for cutoff in &cutoffs {
    let prefix = timestamps.partition_point(|time| time <= cutoff);
    let end = cutoff
      .checked_add(options.horizon_ms)
      .ok_or("evaluation horizon overflows")?;
    training += prefix;
    assessment += timestamps.partition_point(|time| *time <= end) - prefix;
  }
  Ok((cutoffs, training, assessment))
}

pub fn metrics(rows: &[CrossValidationRow], workload: &Workload, monthly: bool) -> Result<()> {
  let unit = if monthly {
    HorizonUnit::CalendarMonths
  } else {
    HorizonUnit::Elapsed
  };
  std::hint::black_box(performance_metrics(rows, window(workload)?, unit)?);
  Ok(())
}

pub fn correctness(case: &Case, dataset: &Dataset, run: usize) -> Result<Value> {
  let history = dataset.history()?;
  let (cutoffs, training, assessment) = plan(case, &history.columns)?;
  let rows = evaluate(case, &history, false)?;
  ensure(
    rows.len() == assessment
      && rows
        .iter()
        .all(|row| row.actual.is_finite() && row.yhat.is_finite()),
    "invalid evaluation point rows",
  )?;

  if case
    .phases
    .iter()
    .any(|phase| phase == "evaluation-intervals")
  {
    let intervals = evaluate(case, &history, true)?;
    ensure(
      intervals.len() == rows.len()
        && intervals.iter().zip(&rows).all(|(bounds, point)| {
          bounds.cutoff == point.cutoff
            && bounds.timestamp == point.timestamp
            && bounds.actual == point.actual
            && bounds.interval.is_some_and(|(lower, upper)| {
              lower.is_finite() && upper.is_finite() && lower <= upper
            })
        }),
      "evaluation intervals failed identity, dimension or bound checks",
    )?;
  }

  let mae = performance_metrics(&rows, 1.0, HorizonUnit::Elapsed)?
    .first()
    .ok_or("missing overall evaluation metrics")?
    .mae;
  let rows: Vec<_> = rows.iter().map(|row| json!({
    "cutoff": row.cutoff, "timestamp": row.timestamp, "actual": row.actual, "predicted": row.yhat,
  })).collect();
  Ok(json!({
    "caseId": case.id, "run": run, "status": "locally-passed",
    "modelKind": case.workload.configuration.growth.unwrap_or_default().name(),
    "changepointTimestamps": [], "seasonalities": [], "events": [], "regressors": [], "forecasts": [],
    "evaluation": { "cutoffs": cutoffs, "trainingRows": training, "assessmentRows": assessment, "rows": rows, "mae": mae },
  }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricRequest {
  aggregation: String,
  evaluation: MetricEvaluation,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MetricEvaluation {
  rows: Vec<MetricRow>,
  metric_parity: Vec<MetricEvidence>,
}

#[derive(Deserialize)]
struct MetricRow {
  cutoff: i64,
  timestamp: i64,
  actual: f64,
  predicted: f64,
}

#[derive(Deserialize)]
struct MetricEvidence {
  horizon: String,
  metrics: Vec<String>,
  order: Vec<usize>,
  points: Vec<MetricPoint>,
}

#[derive(Deserialize)]
struct MetricPoint {
  horizon: i64,
  scores: Vec<f64>,
}

pub fn metric_parity(request: MetricRequest) -> Result<Option<String>> {
  let window = match request.aggregation.as_str() {
    "overall" => 1.0,
    "horizons" => 0.0,
    "rolling" => 0.5,
    _ => return Err("invalid metric aggregation".into()),
  };
  let mut horizons = [false; 2];
  for evidence in request.evaluation.metric_parity {
    let (index, unit) = match evidence.horizon.as_str() {
      "duration" => (0, HorizonUnit::Elapsed),
      "calendar-month" => (1, HorizonUnit::CalendarMonths),
      _ => return Ok(Some(format!("unknown metric horizon {}", evidence.horizon))),
    };
    if std::mem::replace(&mut horizons[index], true) {
      return Ok(Some(format!(
        "repeated metric horizon {}",
        evidence.horizon
      )));
    }

    const SHARED: [&str; 4] = ["mae", "rmse", "smape", "mdape"];
    const UNSUPPORTED: [&str; 8] = [
      "pinball75",
      "root_mse",
      "wape",
      "ape_q0",
      "ape_q30",
      "ape_q50",
      "ape_q90",
      "ape_q100",
    ];
    let mut columns = [None; SHARED.len()];
    for (column, name) in evidence.metrics.iter().enumerate() {
      if let Some(index) = SHARED.iter().position(|metric| metric == name) {
        if columns[index].replace(column).is_some() {
          return Ok(Some(format!("{} repeats metric {name}", evidence.horizon)));
        }
      } else if !UNSUPPORTED.contains(&name.as_str()) {
        return Ok(Some(format!(
          "{} has unknown metric {name}",
          evidence.horizon
        )));
      }
    }
    let [Some(mae), Some(rmse), Some(smape), Some(mdape)] = columns else {
      return Ok(Some(format!(
        "{} is missing shared metrics",
        evidence.horizon
      )));
    };

    let mut indexes = evidence.order.clone();
    indexes.sort_unstable();
    if !indexes.into_iter().eq(0..request.evaluation.rows.len()) {
      return Ok(Some("invalid Python row order".into()));
    }

    let rows: Vec<_> = evidence
      .order
      .iter()
      .map(|&index| {
        let row = &request.evaluation.rows[index];
        CrossValidationRow {
          cutoff: row.cutoff,
          timestamp: row.timestamp,
          actual: row.actual,
          yhat: row.predicted,
          interval: None,
        }
      })
      .collect();
    let scores = performance_metrics(&rows, window, unit)?;
    if scores.len() != evidence.points.len() {
      return Ok(Some(format!(
        "prophet-rs {} metric horizon count differs from Python",
        evidence.horizon
      )));
    }
    for (score, expected) in scores.iter().zip(&evidence.points) {
      if score.horizon != expected.horizon {
        return Ok(Some(format!(
          "prophet-rs {} metric horizon {} differs from Python {}",
          evidence.horizon, score.horizon, expected.horizon
        )));
      }
      if expected.scores.len() != evidence.metrics.len() {
        return Ok(Some("invalid Python metric projection".into()));
      }
      let computed = [score.mae, score.rmse, score.smape, score.mdape];
      for ((metric, rust), column) in SHARED
        .into_iter()
        .zip(computed)
        .zip([mae, rmse, smape, mdape])
      {
        let python = expected.scores[column];
        if rust.to_bits() != python.to_bits() {
          return Ok(Some(format!(
            "prophet-rs {} {metric} at horizon {} differs from Python: {rust:.17e} vs {python:.17e}",
            evidence.horizon, score.horizon
          )));
        }
      }
    }
  }
  if horizons != [true, true] {
    return Ok(Some(
      "metric evidence must include duration and calendar-month horizons".into(),
    ));
  }

  Ok(None)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn requires_each_shared_metric_in_both_horizon_units() {
    let check = |elapsed: &[&str], monthly: Option<&[&str]>| {
      let evidence = |horizon, value, metrics: &[&str]| {
        json!({
          "horizon": horizon, "order": [0], "metrics": metrics,
          "points": [{ "horizon": value, "scores": vec![0.0; metrics.len()] }]
        })
      };
      let mut projections = vec![evidence("duration", DAY, elapsed)];
      projections.extend(monthly.map(|columns| evidence("calendar-month", 0, columns)));
      let request = serde_json::from_value(json!({
        "aggregation": "overall",
        "evaluation": {
          "rows": [{ "cutoff": 0, "timestamp": DAY, "actual": 2.0, "predicted": 2.0 }],
          "metricParity": projections,
        },
      }))
      .unwrap();

      metric_parity(request).unwrap()
    };

    const DAY: i64 = crate::input::DAY_MS;
    let shared = ["mae", "rmse", "smape", "mdape"];
    assert_eq!(
      check(
        &shared,
        Some(&["mae", "pinball75", "rmse", "smape", "mdape"])
      ),
      None
    );
    assert!(check(&shared, Some(&["renamed", "rmse", "smape", "mdape"])).is_some());
    assert!(check(&shared, Some(&["mae", "mae", "rmse", "smape", "mdape"])).is_some());
    assert!(check(&shared, Some(&["pinball75", "rmse", "smape", "mdape"])).is_some());
    assert!(check(&shared, None).is_some());
  }
}
