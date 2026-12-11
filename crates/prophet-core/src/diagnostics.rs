//! Rolling-origin cross-validation and forecast accuracy metrics.

use std::collections::BTreeSet;
use std::fmt;

use crate::calendar::{DAY_MS, year};
use crate::piecewise_map::PiecewiseMapError;
use crate::prophet::{
  Changepoints, Error as ModelError, Growth, IntervalOptions, Prophet, Rows, ScalingMode,
};

mod metrics;
pub use metrics::{HorizonUnit, PerformanceMetrics, performance_metrics};

const MAX_GENERATED_CUTOFFS: usize = 100_000;

/// Settings for refitting and assessing the model at historical cutoffs.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct CrossValidation {
  pub horizon_ms: i64,
  /// Spacing for generated cutoffs. Defaults to half the horizon, rounded up to a millisecond.
  pub period_ms: Option<i64>,
  /// Minimum time before the first generated cutoff. Defaults to the larger of three horizons
  /// and the longest resolved seasonality period.
  pub initial_ms: Option<i64>,
  /// Explicit cutoffs, evaluated in the supplied order.
  pub cutoffs: Option<Vec<i64>>,
  /// Defaults to AbsMax, as Python Prophet 1.4.0 does when copying a model for each fold.
  pub scaling: ScalingMode,
  /// When supplied, the seed for a fold is this seed plus the zero-based fold index, wrapping at 32 bits.
  pub intervals: Option<IntervalOptions>,
}

impl CrossValidation {
  /// Folds use the scaling in these options, which defaults to `AbsMax` as in Python Prophet.
  #[must_use]
  pub fn new(horizon_ms: i64) -> Self {
    Self {
      horizon_ms,
      period_ms: None,
      initial_ms: None,
      cutoffs: None,
      scaling: ScalingMode::AbsMax,
      intervals: None,
    }
  }
}

/// One historical forecast and its observed target.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossValidationRow {
  pub cutoff: i64,
  pub timestamp: i64,
  pub actual: f64,
  pub yhat: f64,
  /// Optional lower and upper prediction bounds.
  pub interval: Option<(f64, f64)>,
}

/// Why cross-validation or metric calculation failed.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
  EmptyHistory,
  InvalidHorizon,
  InvalidPeriod,
  InvalidInitial,
  HorizonExceedsHistory,
  InsufficientInitialHistory,
  TooManyCutoffs,
  AllocationFailed,
  EmptyCutoffs,
  CutoffTooEarly(i64),
  CutoffTooLate(i64),
  EmptyAssessment(i64),
  History(ModelError),
  Fold { cutoff: i64, source: ModelError },
  InvalidRollingWindow,
  HorizonOverflow { row: usize },
  InvalidMetricRow { row: usize },
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::EmptyHistory => {
        f.write_str("cutoff generation requires at least one historical timestamp")
      }
      Self::InvalidHorizon => f.write_str("forecast horizon must be positive"),
      Self::InvalidPeriod => f.write_str("cutoff period must be positive"),
      Self::InvalidInitial => f.write_str("initial window must be zero or positive"),
      Self::HorizonExceedsHistory => f.write_str("history is shorter than the forecast horizon"),
      Self::InsufficientInitialHistory => {
        f.write_str("history does not cover the initial window and forecast horizon")
      }
      Self::TooManyCutoffs => write!(
        f,
        "more than {MAX_GENERATED_CUTOFFS} generated cutoffs; increase the period in milliseconds"
      ),
      Self::AllocationFailed => f.write_str("could not allocate the generated cutoffs"),
      Self::EmptyCutoffs => f.write_str("at least one explicit cutoff is required"),
      Self::CutoffTooEarly(cutoff) => write!(
        f,
        "cutoff {cutoff} must be later than the first historical timestamp"
      ),
      Self::CutoffTooLate(cutoff) => write!(
        f,
        "cutoff {cutoff} must be at most the last historical timestamp minus the horizon"
      ),
      Self::EmptyAssessment(cutoff) => write!(
        f,
        "cutoff {cutoff} has no observations within the forecast horizon"
      ),
      Self::History(source) => write!(f, "invalid cross-validation history ({source})"),
      Self::Fold { cutoff, source } => {
        write!(f, "cross-validation failed at cutoff {cutoff} ({source})")
      }
      Self::InvalidRollingWindow => f.write_str("rolling window must be finite"),
      Self::HorizonOverflow { row } => write!(
        f,
        "elapsed horizon for row {row} exceeds the millisecond range"
      ),
      Self::InvalidMetricRow { row } => {
        write!(f, "actual and prediction for row {row} must both be finite")
      }
    }
  }
}

impl std::error::Error for Error {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    match self {
      Self::History(source) | Self::Fold { source, .. } => Some(source),
      _ => None,
    }
  }
}

/// Generate cutoffs in increasing order, moving back by `period_ms` from the last date
/// minus the horizon. Cutoffs in gaps are shifted back to reach an observation.
///
/// Generation is limited to 100,000 cutoffs and returns [`Error::TooManyCutoffs`] beyond that.
pub fn generate_cutoffs(
  timestamps: &[i64],
  horizon_ms: i64,
  initial_ms: i64,
  period_ms: i64,
) -> Result<Vec<i64>, Error> {
  let mut sorted = Vec::new();
  sorted
    .try_reserve_exact(timestamps.len())
    .map_err(|_| Error::AllocationFailed)?;
  sorted.extend_from_slice(timestamps);
  sorted.sort_unstable();

  generate_sorted_cutoffs(&sorted, horizon_ms, i128::from(initial_ms), period_ms)
}

fn generate_sorted_cutoffs(
  sorted: &[i64],
  horizon_ms: i64,
  initial_ms: i128,
  period_ms: i64,
) -> Result<Vec<i64>, Error> {
  if horizon_ms <= 0 {
    return Err(Error::InvalidHorizon);
  }
  if period_ms <= 0 {
    return Err(Error::InvalidPeriod);
  }
  if initial_ms < 0 {
    return Err(Error::InvalidInitial);
  }

  let [first, ..] = sorted else {
    return Err(Error::EmptyHistory);
  };
  let first = i128::from(*first);
  let horizon = i128::from(horizon_ms);
  let mut cutoff = i128::from(sorted[sorted.len() - 1]) - horizon;
  if cutoff < first {
    return Err(Error::HorizonExceedsHistory);
  }

  let boundary = first + initial_ms;
  let mut cutoffs = Vec::new();
  while cutoff >= boundary {
    if cutoffs.len() == MAX_GENERATED_CUTOFFS {
      return Err(Error::TooManyCutoffs);
    }
    cutoffs
      .try_reserve(1)
      .map_err(|_| Error::AllocationFailed)?;

    // Every retained cutoff is within the history's timestamp range.
    cutoffs.push(cutoff as i64);
    cutoff -= i128::from(period_ms);

    if cutoff >= boundary && cutoff > first {
      let end = cutoff + horizon;
      let next = sorted.partition_point(|&timestamp| i128::from(timestamp) <= cutoff);
      if i128::from(sorted[next]) > end {
        cutoff = i128::from(sorted[next - 1]) - horizon;
      }
    }
  }

  if cutoffs.is_empty() {
    return Err(Error::InsufficientInitialHistory);
  }

  cutoffs.reverse();

  Ok(cutoffs)
}

/// Refit on each cutoff's history and predict observations within its horizon.
///
/// NaN targets are omitted. Within a fold, predictions are in timestamp order.
/// Folds use the scaling in `options`, which defaults to `AbsMax` as in Python Prophet.
/// Regressor standardization uses each fold's training rows. Python Prophet can retain
/// the full model's statistics when a regressor is constant within a fold.
/// Country holiday names are selected from the fold's training years. Custom holidays
/// remain available in every fold, including those with dates after its cutoff.
///
/// ```
/// use prophet_core::diagnostics::{CrossValidation, cross_validate};
/// use prophet_core::prophet::{Changepoints, Prophet, Rows};
///
/// const DAY: i64 = 86_400_000;
/// let timestamps: Vec<i64> = (0..10).map(|day| day * DAY).collect();
/// let values: Vec<f64> = (0..10).map(|day| f64::from(30 + day + day % 3)).collect();
/// let mut model = Prophet::default();
/// model.changepoints = Changepoints::At(vec![]);
/// let results = cross_validate(&model, &Rows::new(&timestamps), &values,
///   &CrossValidation::new(2 * DAY))?;
/// assert_eq!(results.len(), 4);
/// # Ok::<(), prophet_core::diagnostics::Error>(())
/// ```
pub fn cross_validate(
  model: &Prophet,
  rows: &Rows<'_>,
  values: &[f64],
  options: &CrossValidation,
) -> Result<Vec<CrossValidationRow>, Error> {
  let order = rows.training_order(values).map_err(Error::History)?;
  let sorted: Vec<_> = order.iter().map(|&row| rows.timestamps[row]).collect();
  let mut model = model.with_resolved_seasonalities(&sorted);
  model.scaling = options.scaling;

  let has_country_holidays = model
    .holidays
    .iter()
    .any(|holiday| holiday.country_calendar_years.is_some());
  let custom_holiday_names: BTreeSet<_> = model
    .holidays
    .iter()
    .filter(|holiday| holiday.country_calendar_years.is_none())
    .map(|holiday| holiday.name.as_str())
    .collect();
  let cutoffs = plan_cutoffs(&sorted, &model, options)?;
  let mut result = Vec::new();
  for (index, cutoff) in cutoffs.into_iter().enumerate() {
    let end = i128::from(cutoff) + i128::from(options.horizon_ms);
    let training = sorted.partition_point(|&timestamp| timestamp <= cutoff);
    let assessment = sorted.partition_point(|&timestamp| i128::from(timestamp) <= end);
    let failure = |source| Error::Fold { cutoff, source };
    if training < 2 {
      return Err(failure(ModelError::Fit(
        PiecewiseMapError::InsufficientObservations,
      )));
    }

    let mut fold = model.clone();
    if let Changepoints::At(points) = &mut fold.changepoints {
      points.retain(|&point| point < sorted[training - 1]);
    }

    if has_country_holidays {
      let training_years: BTreeSet<_> = sorted[..training].iter().copied().map(year).collect();
      fold.holidays.retain(|holiday| {
        custom_holiday_names.contains(holiday.name.as_str())
          || holiday
            .country_calendar_years
            .as_ref()
            .is_some_and(|years| years.iter().any(|year| training_years.contains(year)))
      });
    }

    let fitted = fold
      .fit_selected(rows, values, Some(&order[..training]))
      .map_err(failure)?;

    let assess = &order[training..assessment];
    if assess.is_empty() {
      return Err(Error::EmptyAssessment(cutoff));
    }

    fitted
      .check_prediction_size(assess.len())
      .map_err(failure)?;
    let assess_rows = SelectedRows::new(&fold, rows, assess).map_err(failure)?;
    let assess_rows = assess_rows.view();
    let (forecast, intervals) = if let Some(mut intervals) = options.intervals {
      intervals.seed = intervals.seed.wrapping_add(index as u32);
      let (forecast, intervals) = fitted
        .predict_with_intervals(&assess_rows, intervals)
        .map_err(failure)?;

      (forecast, Some(intervals))
    } else {
      (fitted.predict(&assess_rows).map_err(failure)?, None)
    };

    for (index, (&row, yhat)) in assess.iter().zip(forecast.yhat).enumerate() {
      result.push(CrossValidationRow {
        cutoff,
        timestamp: rows.timestamps[row],
        actual: values[row],
        yhat,
        interval: intervals
          .as_ref()
          .map(|bounds| (bounds.yhat_lower[index], bounds.yhat_upper[index])),
      });
    }
  }

  Ok(result)
}

fn plan_cutoffs(
  sorted: &[i64],
  model: &Prophet,
  options: &CrossValidation,
) -> Result<Vec<i64>, Error> {
  let horizon = options.horizon_ms;
  if horizon <= 0 {
    return Err(Error::InvalidHorizon);
  }

  if let Some(cutoffs) = &options.cutoffs {
    let first = cutoffs.iter().min().ok_or(Error::EmptyCutoffs)?;
    if *first <= sorted[0] {
      return Err(Error::CutoffTooEarly(*first));
    }

    let latest = i128::from(sorted[sorted.len() - 1]) - i128::from(horizon);
    if let Some(&last) = cutoffs
      .iter()
      .max()
      .filter(|&&last| i128::from(last) > latest)
    {
      return Err(Error::CutoffTooLate(last));
    }

    return Ok(cutoffs.clone());
  }

  let initial = options.initial_ms.map(i128::from).unwrap_or_else(|| {
    let longest = model
      .seasonalities
      .iter()
      .map(|s| s.period_days)
      .fold(0.0, f64::max);
    let seasonality_ms = i128::from((longest * DAY_MS as f64).ceil() as u64);

    (3 * i128::from(horizon)).max(seasonality_ms)
  });
  let period = options.period_ms.unwrap_or(horizon / 2 + horizon % 2);

  generate_sorted_cutoffs(sorted, horizon, initial, period)
}

struct SelectedRows<'a> {
  timestamps: Vec<i64>,
  regressors: Vec<(&'a str, Vec<f64>)>,
  conditions: Vec<(&'a str, Vec<bool>)>,
  capacity: Option<Vec<f64>>,
  floor: Option<Vec<f64>>,
}

impl<'a> SelectedRows<'a> {
  fn new(model: &'a Prophet, rows: &Rows<'_>, order: &[usize]) -> Result<Self, ModelError> {
    let timestamps = select(rows.timestamps, order);
    let regressors = model
      .regressors
      .iter()
      .map(|regressor| {
        let name = regressor.name.as_str();

        Ok((name, select(rows.column(name, Some(order))?, order)))
      })
      .collect::<Result<_, ModelError>>()?;
    let conditions = model
      .seasonalities
      .iter()
      .filter_map(|s| s.condition.as_deref())
      .map(|name| Ok((name, select(rows.condition_column(name)?, order))))
      .collect::<Result<_, ModelError>>()?;
    let (capacity, floor) = if model.growth == Growth::Logistic {
      let bounds = rows.logistic_bounds(Some(order))?;

      (
        Some(select(bounds.capacity, order)),
        bounds.floor.map(|floor| select(floor, order)),
      )
    } else {
      (None, None)
    };

    Ok(Self {
      timestamps,
      regressors,
      conditions,
      capacity,
      floor,
    })
  }

  fn view(&self) -> Rows<'_> {
    let mut rows = Rows::new(&self.timestamps);
    for (name, values) in &self.regressors {
      rows = rows.regressor(name, values);
    }
    for (name, values) in &self.conditions {
      rows = rows.condition(name, values);
    }
    if let Some(values) = &self.capacity {
      rows = rows.capacity(values);
    }
    if let Some(values) = &self.floor {
      rows = rows.floor(values);
    }

    rows
  }
}

fn select<T: Copy>(column: &[T], order: &[usize]) -> Vec<T> {
  order.iter().map(|&row| column[row]).collect()
}

#[cfg(test)]
mod tests;
