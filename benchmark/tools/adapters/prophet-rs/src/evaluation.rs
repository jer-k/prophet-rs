use prophet_core::diagnostics::{
  CrossValidationRow, HorizonUnit, cross_validate, performance_metrics,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::input::{Case, Dataset, Input, Workload};
use crate::{Result, ensure};

fn window(workload: &Workload) -> Result<f64> {
  match workload.metric_aggregation.as_deref() {
    Some("overall") => Ok(1.0),
    Some("horizons") => Ok(0.0),
    Some("rolling") => Ok(0.5),
    _ => Err("missing or invalid metric aggregation".into()),
  }
}

pub fn evaluate(case: &Case, input: &Input, intervals: bool) -> Result<Vec<CrossValidationRow>> {
  Ok(cross_validate(
    &case.workload.options(&input.history.timestamps)?,
    &input.history.rows(),
    &input.values,
    &case.workload.evaluation(intervals)?,
  )?)
}

pub fn plan(case: &Case, input: &Input) -> Result<(Vec<i64>, usize, usize)> {
  let options = case.workload.evaluation(false)?;
  let cutoffs = options
    .cutoffs
    .ok_or("benchmark evaluation requires explicit cutoffs")?;
  let mut timestamps = input.history.timestamps.clone();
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
  let input = Input::new(dataset)?;
  let (cutoffs, training, assessment) = plan(case, &input)?;
  let rows = evaluate(case, &input, false)?;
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
    let intervals = evaluate(case, &input, true)?;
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

  let mae = rows
    .iter()
    .map(|row| (row.actual - row.yhat).abs())
    .sum::<f64>()
    / rows.len() as f64;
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
  for evidence in request.evaluation.metric_parity {
    let unit = match evidence.horizon.as_str() {
      "duration" => HorizonUnit::Elapsed,
      "calendar-month" => HorizonUnit::CalendarMonths,
      _ => return Err("invalid metric horizon".into()),
    };
    let mut indexes = evidence.order.clone();
    indexes.sort_unstable();
    ensure(
      indexes.into_iter().eq(0..request.evaluation.rows.len()),
      "invalid Python row order",
    )?;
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
      ensure(
        expected.scores.len() == evidence.metrics.len(),
        "invalid Python metric projection",
      )?;
      for (metric, &python) in evidence.metrics.iter().zip(&expected.scores) {
        let rust = match metric.as_str() {
          "mae" => score.mae,
          "rmse" => score.rmse,
          "smape" => score.smape,
          "mdape" => score.mdape,
          // Python also reports the upstream custom metrics, which the Rust API does not expose.
          _ => continue,
        };
        if rust.to_bits() != python.to_bits() {
          return Ok(Some(format!(
            "prophet-rs {} {metric} at horizon {} differs from Python: {rust:.17e} vs {python:.17e}",
            evidence.horizon, score.horizon
          )));
        }
      }
    }
  }
  Ok(None)
}
