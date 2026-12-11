//! Prophet's forecasting procedure: model configuration, fitting and prediction.
//!
//! Timestamps are epoch milliseconds read as naive (timezone-free) times, as Python Prophet
//! reads `ds`. Shift local times yourself before passing them in.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::additional_features::{
  AdditionalFeatureLayoutView, FeatureMatrixView, SeasonalityMaskView, unconditional_masks,
};
use crate::calendar::DAY_MS;
use crate::fourier::{checked_element_count, coefficient_count};
use crate::logistic_map::{
  LogisticMapModel, LogisticParameters, fit_logistic_map, predict_logistic_map,
};
pub use crate::map_objective::MapObjectiveError;
use crate::map_objective::{linear_design_columns, stan_parameter_count};
pub use crate::map_uncertainty::SimulationError;
use crate::map_uncertainty::{
  PredictiveIntervals, SimulationOptions, SimulationRows, SimulationTrend, TrendDamping,
  checked_interval_budget, simulate_intervals,
};
pub use crate::mixed_map::ComponentMode;
use crate::mixed_map::{
  MixedMapModel, MixedTrendInput, MixedTrendModel, fit_mixed_map, is_constant_target,
  parse_seasonalities, predict_mixed_map,
};
pub use crate::mixed_mcmc::{McmcDiagnostics, McmcError};
use crate::pairwise_sum::pairwise_sum;
use crate::piecewise_map::{
  DEFAULT_CHANGEPOINT_COUNT, DEFAULT_CHANGEPOINT_RANGE, resolve_automatic_changepoints,
};
pub use crate::piecewise_map::{PiecewiseMapError, PiecewiseMapPredictionError};
use crate::seasonality::SeasonalitySpec;
pub use crate::stan::linear_optimizer::LinearOptimizationError;
use crate::stan::linear_optimizer::LinearOptimizerOptions;
pub use crate::stan::nuts::NutsError;
pub use crate::stan::optimizer::StanOptimizerError;
pub use crate::target_scaling::ScalingMode;
use crate::target_scaling::{
  LogisticFloorPolicy, LogisticScaling, TargetScaling, TargetScalingError, resolve_logistic_scaling,
};

mod posterior;
#[cfg(feature = "serde")]
mod saved;
#[cfg(test)]
mod tests;

use posterior::Posterior;

const FEATURE_DELIMITER: &str = "_delim_";

/// Prophet's fixed output columns before the named components.
const FIXED_COLUMNS: usize = 4;

/// Trend shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Growth {
  Linear,
  Flat,
  Logistic,
}

/// How a built-in seasonality is chosen.
///
/// `On` and `Order` replace a custom seasonality of the same name, while `Auto` keeps it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BuiltIn {
  /// Prophet decides from the history's length and spacing.
  Auto,
  Off,
  /// Always on, with Prophet's default Fourier order.
  On,
  /// Always on, with this Fourier order.
  Order(usize),
}

/// A custom repeating pattern. `None` takes the model's default.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Seasonality {
  pub name: String,
  pub period_days: f64,
  pub fourier_order: usize,
  pub prior_scale: Option<f64>,
  pub mode: Option<ComponentMode>,
  /// Row condition that enables this seasonality. `None` enables it on every row.
  pub condition: Option<String>,
}

impl Seasonality {
  /// Create a seasonality using the model's default mode and prior scale.
  #[must_use]
  pub fn new(name: impl Into<String>, period_days: f64, fourier_order: usize) -> Self {
    Self {
      name: name.into(),
      period_days,
      fourier_order,
      prior_scale: None,
      mode: None,
      condition: None,
    }
  }
}

/// A holiday or event, with any time on each of its days.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Holiday {
  pub name: String,
  pub dates: Vec<i64>,
  /// Days before each date to include, zero or negative.
  pub lower_window: i64,
  /// Days after each date to include, zero or positive.
  pub upper_window: i64,
  /// `None` takes the model's `holidays_prior_scale`.
  pub prior_scale: Option<f64>,
  #[cfg_attr(
    feature = "serde",
    serde(default, skip_serializing_if = "Option::is_none")
  )]
  pub(crate) country_calendar_years: Option<Vec<i64>>,
}

impl Holiday {
  /// Define a custom holiday whose dates are available to every fit, including CV folds.
  pub fn new(name: impl Into<String>, dates: impl Into<Vec<i64>>) -> Self {
    Self {
      name: name.into(),
      dates: dates.into(),
      lower_window: 0,
      upper_window: 0,
      prior_scale: None,
      country_calendar_years: None,
    }
  }

  /// Define a generated country holiday with the calendar years that contain its name.
  ///
  /// Cross-validation uses those years to select country holiday names for each fold.
  /// Supply all dates from the snapshot so a selected name can contribute to predictions
  /// in future years. The `prophet-holidays` crate uses this constructor automatically.
  pub fn from_country_calendar(
    name: impl Into<String>,
    dates: impl Into<Vec<i64>>,
    years: impl Into<Vec<i64>>,
  ) -> Self {
    Self {
      country_calendar_years: Some(years.into()),
      ..Self::new(name, dates)
    }
  }
}

/// Whether a regressor is centered and scaled before fitting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Standardize {
  /// Standardize unless the values are constant or only zeros and ones.
  Auto,
  /// Standardize unless the values are constant.
  Always,
  Never,
}

/// An extra numeric input. `None` takes the model's default.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Regressor {
  pub name: String,
  pub prior_scale: Option<f64>,
  pub standardize: Standardize,
  pub mode: Option<ComponentMode>,
}

impl Regressor {
  pub fn new(name: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      prior_scale: None,
      standardize: Standardize::Auto,
      mode: None,
    }
  }
}

/// Where the trend may bend.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Changepoints {
  /// Up to `count` points spread over the first `range` of the history.
  Automatic { count: usize, range: f64 },
  /// Exactly these timestamps.
  At(Vec<i64>),
}

/// Rows to fit or predict, with one value per timestamp for each supplied column.
#[derive(Clone, Debug, Default)]
pub struct Rows<'a> {
  pub(crate) timestamps: &'a [i64],
  regressors: BTreeMap<&'a str, &'a [f64]>,
  conditions: BTreeMap<&'a str, &'a [bool]>,
  capacity: Option<&'a [f64]>,
  floor: Option<&'a [f64]>,
}

impl<'a> Rows<'a> {
  #[must_use]
  pub fn new(timestamps: &'a [i64]) -> Self {
    Self {
      timestamps,
      ..Self::default()
    }
  }

  /// Supply one value per row, replacing any column with the same name.
  #[must_use]
  pub fn regressor(mut self, name: &'a str, values: &'a [f64]) -> Self {
    self.regressors.insert(name, values);
    self
  }

  /// Supply one boolean per row, replacing any condition with the same name.
  #[must_use]
  pub fn condition(mut self, name: &'a str, values: &'a [bool]) -> Self {
    self.conditions.insert(name, values);
    self
  }

  /// Set the required logistic capacities in output units.
  #[must_use]
  pub fn capacity(mut self, values: &'a [f64]) -> Self {
    self.capacity = Some(values);
    self
  }

  /// Set explicit logistic floors in output units. Supply these at prediction if used at fit.
  #[must_use]
  pub fn floor(mut self, values: &'a [f64]) -> Self {
    self.floor = Some(values);
    self
  }

  pub(crate) fn training_order(&self, values: &[f64]) -> Result<Vec<usize>, Error> {
    self.check_length("values", values.len())?;

    let mut order: Vec<usize> = (0..values.len())
      .filter(|&row| !values[row].is_nan())
      .collect();
    if order.len() < 2 {
      return Err(Error::Fit(PiecewiseMapError::InsufficientObservations));
    }

    if values.iter().any(|value| value.is_infinite()) {
      return Err(Error::Fit(PiecewiseMapError::InvalidObservation));
    }

    order.sort_by_key(|&row| self.timestamps[row]);

    Ok(order)
  }

  /// One regressor's values, checked against the row count.
  pub(crate) fn column(&self, name: &str, order: Option<&[usize]>) -> Result<&'a [f64], Error> {
    let values = self
      .regressors
      .get(name)
      .copied()
      .ok_or_else(|| Error::MissingRegressor(name.to_owned()))?;

    self.check_column(name, values, order, || {
      Error::InvalidRegressor(name.to_owned())
    })?;

    Ok(values)
  }

  fn check_column(
    &self,
    name: &str,
    values: &[f64],
    order: Option<&[usize]>,
    invalid: impl FnOnce() -> Error,
  ) -> Result<(), Error> {
    self.check_length(name, values.len())?;

    let has_invalid = match order {
      Some(order) => order.iter().any(|&row| !values[row].is_finite()),
      None => values.iter().any(|value| !value.is_finite()),
    };

    if has_invalid {
      return Err(invalid());
    }

    Ok(())
  }

  pub(crate) fn condition_column(&self, name: &str) -> Result<&'a [bool], Error> {
    let values = self
      .conditions
      .get(name)
      .copied()
      .ok_or_else(|| Error::MissingCondition(name.to_owned()))?;

    self.check_length(name, values.len())?;

    Ok(values)
  }

  fn check_length(&self, name: &str, actual: usize) -> Result<(), Error> {
    if actual != self.timestamps.len() {
      return Err(Error::LengthMismatch {
        name: name.to_owned(),
        expected: self.timestamps.len(),
        actual,
      });
    }

    Ok(())
  }

  pub(crate) fn logistic_bounds(
    &self,
    order: Option<&[usize]>,
  ) -> Result<LogisticBounds<'a>, Error> {
    let capacity = self.capacity.ok_or(Error::MissingCapacity)?;
    self.check_column("capacity", capacity, order, || {
      Error::InvalidLogisticColumn("capacity")
    })?;

    if let Some(floor) = self.floor {
      self.check_column("floor", floor, order, || {
        Error::InvalidLogisticColumn("floor")
      })?;
    }

    Ok(LogisticBounds {
      capacity,
      floor: self.floor,
    })
  }
}

pub(crate) struct LogisticBounds<'a> {
  pub(crate) capacity: &'a [f64],
  pub(crate) floor: Option<&'a [f64]>,
}

/// Why a model could not be fitted or used.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
  /// A column does not have one value per timestamp.
  LengthMismatch {
    name: String,
    expected: usize,
    actual: usize,
  },
  /// The model uses a regressor the rows do not provide.
  MissingRegressor(String),
  /// The model uses a seasonality condition the rows do not provide.
  MissingCondition(String),
  /// A regressor has values that are not finite, or too extreme to standardize.
  InvalidRegressor(String),
  MissingCapacity,
  MissingFloor,
  UnexpectedFloor,
  /// A logistic bounds column contains a nonfinite value.
  InvalidLogisticColumn(&'static str),
  CapacityNotAboveFloor,
  InvalidTrendHalfLife,
  SamplingWithTrendHalfLife,
  Sampling(McmcError),
  /// A holiday's window is inverted, or its days overflow.
  InvalidHoliday(String),
  /// Entries of a holiday use different prior scales.
  InconsistentHolidayPrior(String),
  /// Two components share a name.
  DuplicateName(String),
  /// A component or condition name is reserved or contains `_delim_`.
  InvalidName(String),
  Fit(PiecewiseMapError),
  Predict(PiecewiseMapPredictionError),
  Intervals(SimulationError),
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::LengthMismatch {
        name,
        expected,
        actual,
      } => write!(f, "`{name}` has {actual} values for {expected} timestamps"),
      Self::MissingRegressor(name) => write!(f, "rows do not include the regressor `{name}`"),
      Self::MissingCondition(name) => write!(f, "rows do not include the condition `{name}`"),
      Self::InvalidRegressor(name) => write!(f, "regressor `{name}` has unusable values"),
      Self::MissingCapacity => write!(f, "logistic growth requires a capacity column"),
      Self::MissingFloor => write!(f, "this logistic model requires a floor column"),
      Self::UnexpectedFloor => write!(f, "this logistic model was fitted without a floor column"),
      Self::InvalidLogisticColumn(name) => write!(f, "logistic `{name}` values must be finite"),
      Self::CapacityNotAboveFloor => write!(f, "logistic capacity must be greater than floor"),
      Self::InvalidTrendHalfLife => {
        write!(f, "trend half-life must be finite and greater than zero")
      }
      Self::SamplingWithTrendHalfLife => {
        write!(f, "posterior sampling does not support a trend half-life")
      }
      Self::Sampling(error) => f.write_str(posterior::error_message(*error)),
      Self::InvalidHoliday(name) => write!(f, "holiday `{name}` has an invalid date or window"),
      Self::InconsistentHolidayPrior(name) => {
        write!(
          f,
          "holiday `{name}` must use the same prior scale in every entry"
        )
      }
      Self::DuplicateName(name) => write!(f, "more than one component is named `{name}`"),
      Self::InvalidName(name) if name.contains(FEATURE_DELIMITER) => {
        write!(f, "name `{name}` cannot contain `{FEATURE_DELIMITER}`")
      }
      Self::InvalidName(name) => write!(f, "name `{name}` is reserved"),
      Self::Fit(error) => write!(
        f,
        "the model could not be fitted: {}",
        match error {
          PiecewiseMapError::InsufficientObservations => {
            "supply at least two observations with values"
          }
          PiecewiseMapError::LengthMismatch => {
            "supply one value per timestamp in each training column"
          }
          PiecewiseMapError::InvalidObservation => {
            "check that the training values and timestamps are valid"
          }
          PiecewiseMapError::InvalidConfiguration => {
            "check the growth, changepoints, seasonalities, and prior scales"
          }
          PiecewiseMapError::ZeroTimeRange => {
            "supply training timestamps that span a positive time range"
          }
          PiecewiseMapError::SizeOverflow => {
            "use fewer training rows, smaller holiday windows, or fewer features"
          }
          PiecewiseMapError::NonRepresentableScaling => {
            "rescale the training values to a smaller numeric range"
          }
          PiecewiseMapError::NonFiniteResult => {
            "rescale extreme training values or regressors before fitting"
          }
          PiecewiseMapError::NonConvergence => {
            "the optimizer did not converge; simplify the model"
          }
          PiecewiseMapError::Optimizer(_) => "the optimizer failed; simplify the model",
        }
      ),
      Self::Predict(error) => match error {
        PiecewiseMapPredictionError::InvalidModel => {
          f.write_str("fit a valid model before forecasting")
        }
        PiecewiseMapPredictionError::InvalidConfiguration => {
          f.write_str("correct the seasonal settings before forecasting")
        }
        PiecewiseMapPredictionError::InvalidTimestamp { row } => {
          write!(f, "correct the forecast timestamp at row {row}")
        }
        PiecewiseMapPredictionError::SizeOverflow => {
          f.write_str("use fewer forecast rows or fewer features")
        }
        PiecewiseMapPredictionError::NonFiniteResult { row } => write!(
          f,
          "check the forecast inputs at row {row} for extreme values"
        ),
      },
      Self::Intervals(error) => match error {
        SimulationError::InvalidShape => {
          f.write_str("supply one valid value per timestamp in each forecast column")
        }
        SimulationError::InvalidOptions => {
          f.write_str("choose an interval width between zero and one and a positive sample count")
        }
        SimulationError::InvalidModel => {
          f.write_str("fit a valid model before estimating uncertainty intervals")
        }
        SimulationError::ResourceLimit => {
          f.write_str("the intervals need too much work; reduce the horizon, rows, or samples")
        }
        SimulationError::NonFiniteResult { row, sample } => write!(
          f,
          "check the forecast inputs at row {row} for extreme values (sample {sample})"
        ),
      },
    }
  }
}

impl std::error::Error for Error {}

/// Full Bayesian fitting settings, like Python Prophet's `mcmc_samples`.
///
/// A seed reproduces draws on the same target. Native and wasm32 can differ in the last bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Sampling {
  /// At least two. Each chain keeps `samples / 2` draws, rounded down.
  pub samples: usize,
  /// Number of chains. [`Sampling::new`] uses four.
  pub chains: usize,
  /// Warmup iterations per chain. `None` uses `samples / 2`.
  pub warmup: Option<usize>,
  pub seed: u32,
}

impl Sampling {
  /// Use four chains and the same number of warmup iterations as kept draws.
  #[must_use]
  pub fn new(samples: usize, seed: u32) -> Self {
    Self {
      samples,
      chains: 4,
      warmup: None,
      seed,
    }
  }
}

/// Model configuration, starting from Python Prophet's defaults.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Prophet {
  pub growth: Growth,
  /// Optional days for the future trend's distance from its last fitted value to halve.
  /// This is an extension to Prophet, disabled by default. The logistic trend moves toward
  /// the last fitted trend clamped to each prediction row's floor and capacity.
  pub trend_half_life_days: Option<f64>,
  /// Sample the posterior. `None` uses a MAP fit.
  pub sampling: Option<Sampling>,
  pub changepoints: Changepoints,
  pub changepoint_prior_scale: f64,
  pub yearly: BuiltIn,
  pub weekly: BuiltIn,
  pub daily: BuiltIn,
  /// For a custom seasonality with a built-in name, `On` and `Order` replace it, while `Auto` keeps it.
  pub seasonalities: Vec<Seasonality>,
  pub seasonality_mode: ComponentMode,
  pub seasonality_prior_scale: f64,
  pub holidays: Vec<Holiday>,
  /// `None` takes the model's `seasonality_mode`.
  pub holidays_mode: Option<ComponentMode>,
  pub holidays_prior_scale: f64,
  pub regressors: Vec<Regressor>,
  pub scaling: ScalingMode,
}

impl Default for Prophet {
  fn default() -> Self {
    Self {
      growth: Growth::Linear,
      trend_half_life_days: None,
      sampling: None,
      changepoints: Changepoints::Automatic {
        count: DEFAULT_CHANGEPOINT_COUNT,
        range: DEFAULT_CHANGEPOINT_RANGE,
      },
      changepoint_prior_scale: 0.05,
      yearly: BuiltIn::Auto,
      weekly: BuiltIn::Auto,
      daily: BuiltIn::Auto,
      seasonalities: vec![],
      seasonality_mode: ComponentMode::Additive,
      seasonality_prior_scale: 10.0,
      holidays: vec![],
      holidays_mode: None,
      holidays_prior_scale: 10.0,
      regressors: vec![],
      scaling: ScalingMode::AbsMax,
    }
  }
}

impl Prophet {
  /// Fit the model to one value per row. Rows may be in any order.
  /// A NaN target marks a missing value and excludes its row from fitting.
  pub fn fit(&self, rows: &Rows<'_>, values: &[f64]) -> Result<FittedProphet, Error> {
    self.fit_selected(rows, values, None)
  }

  pub(crate) fn fit_selected(
    &self,
    rows: &Rows<'_>,
    values: &[f64],
    order: Option<&[usize]>,
  ) -> Result<FittedProphet, Error> {
    if self.sampling.is_some() && self.trend_half_life_days.is_some() {
      return Err(Error::SamplingWithTrendHalfLife);
    }

    if self
      .trend_half_life_days
      .is_some_and(|days| !days.is_finite() || days <= 0.0)
    {
      return Err(Error::InvalidTrendHalfLife);
    }

    let training_order;
    let order = if let Some(order) = order {
      order
    } else {
      training_order = rows.training_order(values)?;
      &training_order
    };

    let sorted: Vec<i64> = order.iter().map(|&row| rows.timestamps[row]).collect();
    let seasonalities = self.resolve_seasonalities(&sorted);
    self.validate_names(&seasonalities)?;

    let values: Vec<f64> = order.iter().map(|&row| values[row]).collect();
    let timestamps = as_numbers(&sorted);
    let changepoints = match &self.changepoints {
      Changepoints::Automatic { count, range } => {
        resolve_automatic_changepoints(&timestamps, *count, *range).map_err(Error::Fit)?
      }
      Changepoints::At(points) => {
        let mut points = points.clone();
        points.sort_unstable();
        as_numbers(&points)
      }
    };
    let holidays = self.resolve_holidays(sorted.len(), |columns| {
      self.check_fit_size(&seasonalities, &changepoints, &values, columns)
    })?;
    let columns = self
      .regressors
      .iter()
      .map(|regressor| {
        let column = rows.column(&regressor.name, Some(order))?;

        Ok(order.iter().map(|&row| column[row]).collect())
      })
      .collect::<Result<Vec<Vec<f64>>, Error>>()?;

    let features = self.resolve_features(holidays, &columns)?;
    let layout = Layout::new(&seasonalities, &features)?;
    let overflow = Error::Fit(PiecewiseMapError::SizeOverflow);
    let matrix = features.matrix(&sorted, &columns, overflow.clone())?;
    let masks = layout.masks(rows, Some(order), overflow)?;
    let sampling = self.sampling.map(|settings| posterior::Fit {
      settings,
      timestamps: &timestamps,
      values: &values,
      layout: &layout,
      masks: masks.view(),
      matrix: matrix.view(),
      changepoint_prior_scale: self.changepoint_prior_scale,
      scaling: self.scaling,
    });

    let (model, posterior) = match self.growth {
      Growth::Logistic => {
        let bounds = rows.logistic_bounds(Some(order))?;
        let sort_column = |column: &[f64]| order.iter().map(|&row| column[row]).collect::<Vec<_>>();
        let capacity = sort_column(bounds.capacity);
        let floor = bounds.floor.map(sort_column);

        let result = if let Some(sampling) = sampling {
          sampling.logistic(&capacity, floor.as_deref(), &changepoints)
        } else {
          fit_logistic_map(
            &timestamps,
            &values,
            &capacity,
            floor.as_deref(),
            &changepoints,
            &layout.seasonalities,
            masks.view(),
            matrix.view(),
            layout.view(),
            &layout.modes,
            self.changepoint_prior_scale,
            LinearOptimizerOptions::default(),
            self.scaling,
          )
          .map(|model| (model.into(), None))
          .map_err(Error::Fit)
        };

        result.map_err(|error| {
          // The kernel also uses InvalidConfiguration for unrelated fit settings.
          if error == Error::Fit(PiecewiseMapError::InvalidConfiguration)
            && resolve_logistic_scaling(&values, &capacity, floor.as_deref(), self.scaling)
              == Err(TargetScalingError::InvalidScaling)
          {
            Error::CapacityNotAboveFloor
          } else {
            error
          }
        })?
      }
      Growth::Linear | Growth::Flat => {
        let trend = if self.growth == Growth::Linear {
          MixedTrendInput::Linear {
            changepoints: &changepoints,
          }
        } else {
          MixedTrendInput::Flat {
            changepoints: &changepoints,
          }
        };

        if let Some(sampling) = sampling {
          sampling.mixed(trend)?
        } else {
          let model = fit_mixed_map(
            &timestamps,
            &values,
            trend,
            &layout.seasonalities,
            masks.view(),
            matrix.view(),
            layout.view(),
            &layout.modes,
            self.changepoint_prior_scale,
            LinearOptimizerOptions::default(),
            self.scaling,
          )
          .map_err(Error::Fit)?;

          (model.into(), None)
        }
      }
    };

    let mut fitted = FittedProphet {
      model,
      posterior,
      features,
      layout,
      damping: None,
    };

    if let (Some(half_life_days), Some(&last)) = (self.trend_half_life_days, order.last()) {
      let last_row = Rows {
        timestamps: &rows.timestamps[last..=last],
        regressors: rows
          .regressors
          .iter()
          .filter_map(|(&name, &values)| Some((name, values.get(last..=last)?)))
          .collect(),
        conditions: rows
          .conditions
          .iter()
          .filter_map(|(&name, &values)| Some((name, values.get(last..=last)?)))
          .collect(),
        capacity: rows.capacity.and_then(|values| values.get(last..=last)),
        floor: rows.floor.and_then(|values| values.get(last..=last)),
      };
      let level = fitted.predict(&last_row)?.trend[0];

      fitted.damping = Some(Damping {
        end: rows.timestamps[last],
        half_life_days,
        level,
      });
    }

    Ok(fitted)
  }

  /// Custom seasonalities in order, with enabled built-ins replacing or following them.
  fn resolve_seasonalities(&self, sorted: &[i64]) -> Vec<ResolvedSeasonality> {
    let span = match sorted {
      [first, .., last] => last.abs_diff(*first),
      _ => 0,
    };
    let gap = sorted
      .windows(2)
      .map(|pair| pair[1].abs_diff(pair[0]))
      .filter(|gap| *gap > 0)
      .min();

    let mut seasonalities = self.seasonalities.clone();

    for (name, setting, period_days, default_order, minimum_days, maximum_gap_days) in [
      ("yearly", self.yearly, 365.25, 10, 730, None),
      ("weekly", self.weekly, 7.0, 3, 14, Some(7)),
      ("daily", self.daily, 1.0, 4, 2, Some(1)),
    ] {
      let custom = seasonalities.iter().position(|entry| entry.name == name);
      let frequent =
        maximum_gap_days.is_none_or(|maximum| gap.is_some_and(|gap| gap < maximum * DAY_MS as u64));
      let fourier_order = match setting {
        BuiltIn::Off => continue,
        BuiltIn::Auto if custom.is_some() || span < minimum_days * DAY_MS as u64 || !frequent => {
          continue;
        }
        BuiltIn::Auto | BuiltIn::On => default_order,
        BuiltIn::Order(0) => continue,
        BuiltIn::Order(order) => order,
      };

      let built_in = Seasonality {
        name: name.to_owned(),
        period_days,
        fourier_order,
        prior_scale: None,
        mode: None,
        condition: None,
      };

      if let Some(index) = custom {
        seasonalities[index] = built_in;
      } else {
        seasonalities.push(built_in);
      }
    }

    seasonalities
      .into_iter()
      .map(|seasonality| ResolvedSeasonality {
        name: seasonality.name,
        condition: seasonality.condition,
        spec: SeasonalitySpec {
          period_days: seasonality.period_days,
          fourier_order: seasonality.fourier_order,
          prior_scale: seasonality
            .prior_scale
            .unwrap_or(self.seasonality_prior_scale),
        },
        mode: seasonality.mode.unwrap_or(self.seasonality_mode),
      })
      .collect()
  }

  pub(crate) fn with_resolved_seasonalities(&self, sorted: &[i64]) -> Self {
    Self {
      yearly: BuiltIn::Off,
      weekly: BuiltIn::Off,
      daily: BuiltIn::Off,
      seasonalities: self
        .resolve_seasonalities(sorted)
        .into_iter()
        .map(|seasonality| Seasonality {
          name: seasonality.name,
          period_days: seasonality.spec.period_days,
          fourier_order: seasonality.spec.fourier_order,
          prior_scale: Some(seasonality.spec.prior_scale),
          mode: Some(seasonality.mode),
          condition: seasonality.condition,
        })
        .collect(),
      ..self.clone()
    }
  }

  fn check_fit_size(
    &self,
    seasonalities: &[ResolvedSeasonality],
    changepoints: &[f64],
    values: &[f64],
    additional_columns: usize,
  ) -> Result<(), Error> {
    let too_large = || Error::Fit(PiecewiseMapError::SizeOverflow);
    let specs: Vec<_> = seasonalities
      .iter()
      .map(|seasonality| seasonality.spec)
      .collect();
    let fourier = parse_seasonalities(&specs).map_err(Error::Fit)?;
    let columns = coefficient_count(&fourier)
      .ok()
      .and_then(|count| count.checked_add(additional_columns))
      .ok_or_else(too_large)?;
    let shortcut = self.growth != Growth::Logistic && is_constant_target(values);
    let design_columns = if self.growth == Growth::Logistic {
      columns
    } else {
      let points = if shortcut && self.growth == Growth::Flat {
        0
      } else {
        changepoints.len()
      };
      // The constant shortcut keeps the trend and feature matrices separate.
      let features = if shortcut { 0 } else { columns };
      linear_design_columns(points, features)
        .ok_or_else(too_large)?
        .max(columns)
    };
    checked_element_count(values.len(), design_columns).map_err(|_| too_large())?;

    if shortcut {
      return self.sampling.map_or(Ok(()), Sampling::check_settings);
    }

    if let Some(sampling) = self.sampling {
      return sampling.check_fit_size(self.growth, changepoints, columns);
    }

    let parameters = stan_parameter_count(changepoints.len(), columns).ok_or_else(too_large)?;
    LinearOptimizerOptions::default()
      .check_workspace_size(values.len(), parameters)
      .map_err(|_| too_large())
  }

  /// Holiday columns in Python's order, after checking the full fitting design.
  fn resolve_holidays(
    &self,
    row_count: usize,
    check_fit_size: impl FnOnce(usize) -> Result<(), Error>,
  ) -> Result<Vec<HolidayColumn>, Error> {
    // Python sorts holiday columns by their `name_delim_+offset` strings.
    let mut holidays = BTreeMap::new();
    let mut holiday_windows: BTreeMap<&str, (f64, u64, u64)> = BTreeMap::new();
    let mut offset_dates = 0_usize;
    let too_large = || Error::Fit(PiecewiseMapError::SizeOverflow);
    let holiday_mode = self.holidays_mode.unwrap_or(self.seasonality_mode);

    for holiday in &self.holidays {
      let invalid = || Error::InvalidHoliday(holiday.name.clone());

      if holiday.lower_window > 0 || holiday.upper_window < 0 {
        return Err(invalid());
      }

      let prior_scale = holiday.prior_scale.unwrap_or(self.holidays_prior_scale);
      let lower = holiday.lower_window.unsigned_abs();
      let upper = holiday.upper_window.unsigned_abs();
      let width = lower
        .checked_add(upper)
        .and_then(|span| span.checked_add(1))
        .and_then(|span| usize::try_from(span).ok())
        .ok_or_else(too_large)?;
      let entries =
        checked_element_count(width, holiday.dates.len().max(1)).map_err(|_| too_large())?;

      offset_dates = offset_dates.checked_add(entries).ok_or_else(too_large)?;
      match holiday_windows.entry(holiday.name.as_str()) {
        std::collections::btree_map::Entry::Occupied(mut entry) => {
          let (prior, before, after) = entry.get_mut();
          if *prior != prior_scale {
            return Err(Error::InconsistentHolidayPrior(holiday.name.clone()));
          }

          *before = (*before).max(lower);
          *after = (*after).max(upper);
        }
        std::collections::btree_map::Entry::Vacant(entry) => {
          entry.insert((prior_scale, lower, upper));
        }
      }
    }

    // Every same-name window includes day zero, so their union is one span.
    let holiday_columns = holiday_windows
      .values()
      .try_fold(0_usize, |total, &(_, before, after)| {
        total.checked_add(usize::try_from(before + after + 1).ok()?)
      })
      .ok_or_else(too_large)?;
    let feature_columns = holiday_columns
      .checked_add(self.regressors.len())
      .ok_or_else(too_large)?;
    checked_element_count(row_count, feature_columns).map_err(|_| too_large())?;
    checked_element_count(offset_dates, 1).map_err(|_| too_large())?;
    check_fit_size(feature_columns)?;

    for holiday in &self.holidays {
      let invalid = || Error::InvalidHoliday(holiday.name.clone());
      let prior_scale = holiday.prior_scale.unwrap_or(self.holidays_prior_scale);

      for offset in holiday.lower_window..=holiday.upper_window {
        let sign = if offset < 0 { '-' } else { '+' };
        let key = format!(
          "{}{FEATURE_DELIMITER}{sign}{}",
          holiday.name,
          offset.unsigned_abs()
        );
        let column = holidays.entry(key).or_insert_with(|| HolidayColumn {
          name: holiday.name.clone(),
          days: BTreeSet::new(),
          prior_scale,
          mode: holiday_mode,
        });

        for date in &holiday.dates {
          let day = date
            .div_euclid(DAY_MS)
            .checked_add(offset)
            .ok_or_else(invalid)?;
          column.days.insert(day);
        }
      }
    }

    Ok(holidays.into_values().collect())
  }

  fn resolve_features(
    &self,
    holidays: Vec<HolidayColumn>,
    columns: &[Vec<f64>],
  ) -> Result<Features, Error> {
    let regressors = self
      .regressors
      .iter()
      .zip(columns)
      .map(|(regressor, values)| {
        let (mean, deviation) = standardization(regressor, values)?;

        Ok(FittedRegressor {
          name: regressor.name.clone(),
          prior_scale: regressor.prior_scale.unwrap_or(self.holidays_prior_scale),
          mode: regressor.mode.unwrap_or(self.seasonality_mode),
          mean,
          deviation,
        })
      })
      .collect::<Result<_, Error>>()?;

    Ok(Features {
      holidays,
      regressors,
    })
  }

  fn validate_names(&self, seasonalities: &[ResolvedSeasonality]) -> Result<(), Error> {
    let holidays: BTreeSet<_> = self
      .holidays
      .iter()
      .map(|holiday| holiday.name.as_str())
      .collect();
    let mut names: Vec<_> = seasonalities
      .iter()
      .map(|seasonality| seasonality.name.as_str())
      .chain(holidays.iter().copied())
      .chain(
        self
          .regressors
          .iter()
          .map(|regressor| regressor.name.as_str()),
      )
      .collect();
    names.sort_unstable();

    if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
      return Err(Error::DuplicateName(pair[0].to_owned()));
    }

    for seasonality in &self.seasonalities {
      if !matches!(seasonality.name.as_str(), "yearly" | "weekly" | "daily") {
        validate_name(&seasonality.name)?;
      }

      if let Some(condition) = &seasonality.condition {
        validate_name(condition)?;
      }
    }

    for name in holidays.into_iter().chain(
      self
        .regressors
        .iter()
        .map(|regressor| regressor.name.as_str()),
    ) {
      validate_name(name)?;
    }

    Ok(())
  }
}

/// Names reserved by Python Prophet for inputs and forecast columns.
fn validate_name(name: &str) -> Result<(), Error> {
  let base = name
    .strip_suffix("_lower")
    .or_else(|| name.strip_suffix("_upper"))
    .unwrap_or(name);

  if name.contains(FEATURE_DELIMITER)
    || matches!(
      name,
      "ds" | "y" | "cap" | "floor" | "y_scaled" | "cap_scaled"
    )
    || matches!(
      base,
      "trend"
        | "additive_terms"
        | "daily"
        | "weekly"
        | "yearly"
        | "holidays"
        | "zeros"
        | "extra_regressors_additive"
        | "yhat"
        | "extra_regressors_multiplicative"
        | "multiplicative_terms"
    )
  {
    return Err(Error::InvalidName(name.to_owned()));
  }

  Ok(())
}

/// A regressor's training mean and sample standard deviation, or `(0, 1)` to leave it alone.
fn standardization(regressor: &Regressor, values: &[f64]) -> Result<(f64, f64), Error> {
  const UNCHANGED: (f64, f64) = (0.0, 1.0);

  let constant = values.windows(2).all(|pair| pair[0] == pair[1]);
  let binary = values.iter().all(|value| *value == 0.0 || *value == 1.0);

  match regressor.standardize {
    Standardize::Never => return Ok(UNCHANGED),
    Standardize::Auto if binary => return Ok(UNCHANGED),
    _ if constant => return Ok(UNCHANGED),
    _ => {}
  }

  let count = values.len() as f64;
  let mean = pairwise_sum(values) / count;
  let squares: Vec<f64> = values.iter().map(|value| (mean - value).powi(2)).collect();
  let deviation = (pairwise_sum(&squares) / (count - 1.0)).sqrt();

  if !mean.is_finite() || !deviation.is_finite() || deviation <= 0.0 {
    return Err(Error::InvalidRegressor(regressor.name.clone()));
  }

  Ok((mean, deviation))
}

/// A seasonality with every default filled in.
struct ResolvedSeasonality {
  name: String,
  condition: Option<String>,
  spec: SeasonalitySpec,
  mode: ComponentMode,
}

/// One holiday's indicator column for one window offset.
#[derive(Clone, Debug, PartialEq)]
struct HolidayColumn {
  name: String,
  /// Days since the epoch on which the column is one.
  days: BTreeSet<i64>,
  prior_scale: f64,
  mode: ComponentMode,
}

#[derive(Clone, Debug, PartialEq)]
struct FittedRegressor {
  name: String,
  prior_scale: f64,
  mode: ComponentMode,
  mean: f64,
  deviation: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct Features {
  holidays: Vec<HolidayColumn>,
  regressors: Vec<FittedRegressor>,
}

impl Features {
  /// Row-major holiday indicators followed by standardized regressors.
  fn matrix<Column: AsRef<[f64]>>(
    &self,
    timestamps: &[i64],
    columns: &[Column],
    size_error: Error,
  ) -> Result<Matrix, Error> {
    let column_count = self.holidays.len() + self.regressors.len();
    let element_count =
      checked_element_count(timestamps.len(), column_count).map_err(|_| size_error)?;
    let mut values = vec![0.0; element_count];

    for (index, holiday) in self.holidays.iter().enumerate() {
      for (row, timestamp) in timestamps.iter().enumerate() {
        if holiday.days.contains(&timestamp.div_euclid(DAY_MS)) {
          values[row * column_count + index] = 1.0;
        }
      }
    }

    for (index, (regressor, column)) in self.regressors.iter().zip(columns).enumerate() {
      for (row, value) in column.as_ref().iter().enumerate() {
        let standardized = (value - regressor.mean) / regressor.deviation;
        if !standardized.is_finite() {
          return Err(Error::InvalidRegressor(regressor.name.clone()));
        }

        values[row * column_count + self.holidays.len() + index] = standardized;
      }
    }

    Ok(Matrix {
      row_count: timestamps.len(),
      column_count,
      values,
    })
  }
}

#[derive(Clone, Debug)]
struct Matrix {
  row_count: usize,
  column_count: usize,
  values: Vec<f64>,
}

impl Matrix {
  fn view(&self) -> FeatureMatrixView<'_> {
    FeatureMatrixView {
      row_count: self.row_count,
      column_count: self.column_count,
      values: &self.values,
    }
  }
}

struct Masks {
  row_count: usize,
  component_count: usize,
  values: Vec<u8>,
}

impl Masks {
  fn view(&self) -> SeasonalityMaskView<'_> {
    SeasonalityMaskView {
      row_count: self.row_count,
      component_count: self.component_count,
      values: &self.values,
    }
  }
}

/// Column order shared by fitting and prediction.
#[derive(Clone, Debug, PartialEq)]
struct Layout {
  /// Component names: seasonalities, holidays, then regressors.
  names: Vec<String>,
  seasonalities: Vec<SeasonalitySpec>,
  conditions: Vec<Option<String>>,
  /// One mode per Fourier, holiday and regressor column.
  modes: Vec<ComponentMode>,
  prior_scales: Vec<f64>,
  /// Offsets relative to the first additional column.
  offsets: Vec<usize>,
  /// Column counts for all named components, including seasonalities.
  counts: Vec<usize>,
}

impl Layout {
  fn new(seasonalities: &[ResolvedSeasonality], features: &Features) -> Result<Self, Error> {
    let mut layout = Self {
      names: vec![],
      seasonalities: vec![],
      conditions: vec![],
      modes: vec![],
      prior_scales: vec![],
      offsets: vec![],
      counts: vec![],
    };

    let too_large = |_| Error::Fit(PiecewiseMapError::SizeOverflow);

    for seasonality in seasonalities {
      let column_count =
        checked_element_count(seasonality.spec.fourier_order, 2).map_err(too_large)?;
      let total = checked_element_count(layout.modes.len() + column_count, 1).map_err(too_large)?;

      layout.names.push(seasonality.name.clone());
      layout.seasonalities.push(seasonality.spec);
      layout.conditions.push(seasonality.condition.clone());
      layout.counts.push(column_count);
      layout.modes.resize(total, seasonality.mode);
    }

    let mut previous = None;

    for column in &features.holidays {
      if previous == Some(&column.name) {
        *layout.counts.last_mut().expect("a holiday was pushed") += 1;
        layout.prior_scales.push(column.prior_scale);
        layout.modes.push(column.mode);
      } else {
        layout.push(&column.name, column.prior_scale, column.mode);
      }

      previous = Some(&column.name);
    }

    for regressor in &features.regressors {
      layout.push(&regressor.name, regressor.prior_scale, regressor.mode);
    }

    Ok(layout)
  }

  fn push(&mut self, name: &str, prior_scale: f64, mode: ComponentMode) {
    self.names.push(name.to_owned());
    self.offsets.push(self.prior_scales.len());
    self.counts.push(1);
    self.prior_scales.push(prior_scale);
    self.modes.push(mode);
  }

  fn view(&self) -> AdditionalFeatureLayoutView<'_> {
    AdditionalFeatureLayoutView {
      prior_scales: &self.prior_scales,
      component_offsets: &self.offsets,
      component_counts: &self.counts[self.seasonalities.len()..],
    }
  }

  /// Build a binary column for each seasonality in fit or prediction order.
  fn masks(
    &self,
    rows: &Rows<'_>,
    order: Option<&[usize]>,
    overflow: Error,
  ) -> Result<Masks, Error> {
    let row_count = order.map_or(rows.timestamps.len(), <[usize]>::len);
    let component_count = self.seasonalities.len();
    let mut values = unconditional_masks(row_count, component_count).map_err(|_| overflow)?;

    for (component, name) in self.conditions.iter().enumerate() {
      let Some(name) = name else {
        continue;
      };
      let column = rows.condition_column(name)?;
      let mask = values.iter_mut().skip(component).step_by(component_count);

      if let Some(order) = order {
        for (cell, &row) in mask.zip(order) {
          *cell = u8::from(column[row]);
        }
      } else {
        for (cell, &active) in mask.zip(column) {
          *cell = u8::from(active);
        }
      }
    }

    Ok(Masks {
      row_count,
      component_count,
      values,
    })
  }
}

fn as_numbers(timestamps: &[i64]) -> Vec<f64> {
  timestamps
    .iter()
    .map(|&timestamp| timestamp as f64)
    .collect()
}

/// A fitted model, ready to forecast.
///
/// With the `serde` feature, save and load this model using Serde. The versioned
/// snapshot keeps prediction state and sampler diagnostics. Optimizer summaries and
/// training rows are omitted. [`Self::diagnostics`] returns the original sampler
/// diagnostics, or `None` if no sampler ran.
///
/// Save as JSON, with serde_json's `float_roundtrip` feature for exact predictions.
/// Formats that store fields by position, such as bincode, may misread a model saved
/// by another version of this crate.
#[cfg_attr(
  feature = "serde",
  doc = r#"

```
use prophet_core::prophet::{FittedProphet, Prophet, Rows};

let model = Prophet::default().fit(&Rows::new(&[0, 86_400_000]), &[4.0, 4.0])?;
let json = serde_json::to_string(&model)?;
let loaded: FittedProphet = serde_json::from_str(&json)?;
let future = Rows::new(&[172_800_000]);
assert_eq!(loaded.predict(&future)?, model.predict(&future)?);
# Ok::<(), Box<dyn std::error::Error>>(())
```
"#
)]
#[derive(Clone, Debug, PartialEq)]
pub struct FittedProphet {
  model: Model,
  posterior: Option<Posterior>,
  features: Features,
  layout: Layout,
  damping: Option<Damping>,
}

#[derive(Clone, Debug, PartialEq)]
struct Model {
  trend: Trend,
  coefficients: Vec<f64>,
  additional_coefficients: Vec<f64>,
  noise_scale: f64,
}

#[derive(Clone, Debug, PartialEq)]
enum Trend {
  Mixed {
    trend: MixedTrendModel,
    scaling: TargetScaling,
  },
  Logistic {
    scaling: LogisticScaling,
    parameters: LogisticParameters,
    time_origin: f64,
    time_scale: f64,
    changepoints: Vec<f64>,
  },
}

impl From<MixedMapModel> for Model {
  fn from(model: MixedMapModel) -> Self {
    Self {
      trend: Trend::Mixed {
        trend: model.trend,
        scaling: model.target_scaling,
      },
      coefficients: model.coefficients,
      additional_coefficients: model.additional_coefficients,
      noise_scale: model.noise_scale,
    }
  }
}

impl From<LogisticMapModel> for Model {
  fn from(model: LogisticMapModel) -> Self {
    Self {
      trend: Trend::Logistic {
        scaling: model.scaling,
        parameters: model.parameters,
        time_origin: model.time_origin,
        time_scale: model.time_scale,
        changepoints: model.changepoint_timestamps,
      },
      coefficients: model.coefficients,
      additional_coefficients: model.additional_coefficients,
      noise_scale: model.noise_scale,
    }
  }
}

impl Trend {
  fn simulation<'a>(
    &'a self,
    capacities: &'a [f64],
    floors: Option<&'a [f64]>,
  ) -> SimulationTrend<'a> {
    match self {
      Self::Mixed { trend, scaling } => match trend {
        MixedTrendModel::Linear(trend) => SimulationTrend::Linear {
          trend,
          scaling: *scaling,
        },
        MixedTrendModel::Flat { level } => SimulationTrend::Flat {
          level: *level,
          scaling: *scaling,
        },
      },
      Self::Logistic {
        scaling,
        parameters,
        time_origin,
        time_scale,
        changepoints,
      } => SimulationTrend::Logistic {
        scaling: *scaling,
        parameters,
        time_origin: *time_origin,
        time_scale: *time_scale,
        changepoints,
        capacities,
        floors,
      },
    }
  }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Damping {
  end: i64,
  half_life_days: f64,
  level: f64,
}

impl Damping {
  fn decay(self, timestamp: i64) -> f64 {
    if timestamp <= self.end {
      return 1.0;
    }

    let elapsed_ms = i128::from(timestamp) - i128::from(self.end);
    let elapsed_days = elapsed_ms as f64 / DAY_MS as f64;
    (-std::f64::consts::LN_2 * (elapsed_days / self.half_life_days)).exp()
  }
}

struct Prediction<'a> {
  forecast: Forecast,
  trend: SimulationTrend<'a>,
  noise_scale: f64,
  decay: Option<Vec<f64>>,
}

/// One forecast value per row, in row order.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Forecast {
  /// The forecast.
  pub yhat: Vec<f64>,
  pub trend: Vec<f64>,
  /// Sum of the additive components, in the units of the fitted values.
  pub additive: Vec<f64>,
  /// Sum of the multiplicative components, as a fraction of the trend.
  pub multiplicative: Vec<f64>,
  /// Each seasonality, holiday and regressor on its own.
  pub components: Vec<Component>,
}

/// One named part of a forecast, additive or multiplicative as configured.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Component {
  pub name: String,
  pub values: Vec<f64>,
}

/// How uncertainty is simulated.
///
/// A seed reproduces draws on the same target. Native and wasm32 can differ in the last bits.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct IntervalOptions {
  /// Monte Carlo paths to request. The limit also depends on the row count and horizon.
  pub samples: usize,
  /// Share of simulated outcomes the interval covers, between zero and one.
  pub width: f64,
  pub seed: u32,
}

impl IntervalOptions {
  /// Set the simulated path count, interval width and seed.
  #[must_use]
  pub const fn new(samples: usize, width: f64, seed: u32) -> Self {
    Self {
      samples,
      width,
      seed,
    }
  }
}

impl Default for IntervalOptions {
  fn default() -> Self {
    Self::new(1000, 0.8, 0)
  }
}

/// Lower and upper bounds per row, in row order.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Intervals {
  pub yhat_lower: Vec<f64>,
  pub yhat_upper: Vec<f64>,
  pub trend_lower: Vec<f64>,
  pub trend_upper: Vec<f64>,
  /// Posterior bounds for the additive total. Absent for a MAP fit.
  pub additive: Option<ComponentInterval>,
  /// Posterior bounds for the multiplicative total. Absent for a MAP fit.
  pub multiplicative: Option<ComponentInterval>,
  /// Posterior bounds for each seasonality, holiday and regressor. Empty for a MAP fit.
  pub components: Vec<ComponentInterval>,
}

/// Lower and upper bounds for a named component, in row order.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ComponentInterval {
  pub name: String,
  pub lower: Vec<f64>,
  pub upper: Vec<f64>,
}

impl Intervals {
  fn from_simulated(simulated: PredictiveIntervals, components: Vec<ComponentInterval>) -> Self {
    let bound = |index: usize| -> Vec<f64> {
      simulated
        .values
        .iter()
        .skip(index)
        .step_by(4)
        .copied()
        .collect()
    };

    Self {
      trend_lower: bound(0),
      trend_upper: bound(1),
      yhat_lower: bound(2),
      yhat_upper: bound(3),
      additive: None,
      multiplicative: None,
      components,
    }
  }
}

impl FittedProphet {
  /// Sampler health, when the fit ran the sampler.
  #[must_use]
  pub fn diagnostics(&self) -> Option<&McmcDiagnostics> {
    self.posterior.as_ref()?.diagnostics.as_ref()
  }

  /// Forecast each row in the supplied order.
  pub fn predict(&self, rows: &Rows<'_>) -> Result<Forecast, Error> {
    let (matrix, masks) = self.prediction_features(rows)?;

    Ok(
      self
        .predict_rows(
          rows,
          &as_numbers(rows.timestamps),
          matrix.view(),
          masks.view(),
        )?
        .forecast,
    )
  }

  pub(crate) fn check_prediction_size(&self, rows: usize) -> Result<(), Error> {
    let columns = self
      .layout
      .modes
      .len()
      .max(FIXED_COLUMNS + self.layout.names.len());
    checked_element_count(rows, columns)
      .map(|_| ())
      .map_err(|_| Error::Predict(PiecewiseMapPredictionError::SizeOverflow))
  }

  fn prediction_features(&self, rows: &Rows<'_>) -> Result<(Matrix, Masks), Error> {
    let columns = self
      .features
      .regressors
      .iter()
      .map(|regressor| rows.column(&regressor.name, None))
      .collect::<Result<Vec<_>, _>>()?;
    let overflow = Error::Predict(PiecewiseMapPredictionError::SizeOverflow);
    let matrix = self
      .features
      .matrix(rows.timestamps, &columns, overflow.clone())?;
    let masks = self.layout.masks(rows, None, overflow)?;

    Ok((matrix, masks))
  }

  fn predict_rows<'a>(
    &'a self,
    rows: &Rows<'a>,
    timestamps: &[f64],
    matrix: FeatureMatrixView<'_>,
    masks: SeasonalityMaskView<'_>,
  ) -> Result<Prediction<'a>, Error> {
    let model = &self.model;
    let (mut forecast, trend) = match &model.trend {
      Trend::Mixed { trend, scaling } => {
        let batch = predict_mixed_map(
          timestamps,
          *scaling,
          trend,
          model.noise_scale,
          &self.layout.seasonalities,
          &model.coefficients,
          masks,
          matrix,
          self.layout.view(),
          &model.additional_coefficients,
          &self.layout.modes,
        )
        .map_err(Error::Predict)?;
        (
          self.unpack_forecast(batch.values()),
          model.trend.simulation(&[], None),
        )
      }
      Trend::Logistic {
        scaling,
        parameters,
        time_origin,
        time_scale,
        changepoints,
      } => {
        let bounds = rows.logistic_bounds(None)?;
        let compatible = match (scaling.floor_policy, bounds.floor) {
          (LogisticFloorPolicy::Implicit(floor), None) => {
            bounds.capacity.iter().all(|&capacity| capacity > floor)
          }
          (LogisticFloorPolicy::Explicit, Some(floors)) => bounds
            .capacity
            .iter()
            .zip(floors)
            .all(|(capacity, floor)| capacity > floor),
          (LogisticFloorPolicy::Implicit(_), Some(_)) => return Err(Error::UnexpectedFloor),
          (LogisticFloorPolicy::Explicit, None) => return Err(Error::MissingFloor),
        };

        if !compatible {
          return Err(Error::CapacityNotAboveFloor);
        }

        let batch = predict_logistic_map(
          timestamps,
          bounds.capacity,
          bounds.floor,
          *scaling,
          parameters,
          *time_origin,
          *time_scale,
          changepoints,
          model.noise_scale,
          &self.layout.seasonalities,
          &model.coefficients,
          masks,
          matrix,
          self.layout.view(),
          &model.additional_coefficients,
          &self.layout.modes,
        )
        .map_err(Error::Predict)?;
        (
          self.unpack_forecast(batch.values()),
          model.trend.simulation(bounds.capacity, bounds.floor),
        )
      }
    };

    let decay = if let Some(damping) = self.damping {
      let decay: Vec<f64> = rows
        .timestamps
        .iter()
        .map(|&time| damping.decay(time))
        .collect();
      let adjustment = TrendDamping {
        level: damping.level,
        decay: &decay,
      };

      for (row, &factor) in decay.iter().enumerate() {
        if factor == 1.0 {
          continue;
        }

        let bounds = match trend {
          SimulationTrend::Logistic {
            scaling,
            floors,
            capacities,
            ..
          } => {
            let floor = scaling
              .row_floor(floors, row)
              .map_err(|_| Error::Predict(PiecewiseMapPredictionError::InvalidConfiguration))?;

            Some((floor, capacities[row]))
          }
          _ => None,
        };
        let trend = adjustment.apply(row, forecast.trend[row], bounds);
        let value = trend * (1.0 + forecast.multiplicative[row]) + forecast.additive[row];

        if !trend.is_finite() || !value.is_finite() {
          return Err(Error::Predict(
            PiecewiseMapPredictionError::NonFiniteResult { row },
          ));
        }

        forecast.trend[row] = trend;
        forecast.yhat[row] = value;
      }

      Some(decay)
    } else {
      None
    };

    Ok(Prediction {
      forecast,
      trend,
      noise_scale: model.noise_scale,
      decay,
    })
  }

  fn unpack_forecast(&self, values: &[f64]) -> Forecast {
    let width = FIXED_COLUMNS + self.layout.names.len();
    let column =
      |index: usize| -> Vec<f64> { values.iter().skip(index).step_by(width).copied().collect() };

    Forecast {
      trend: column(0),
      additive: column(1),
      multiplicative: column(2),
      yhat: column(3),
      components: self
        .layout
        .names
        .iter()
        .enumerate()
        .map(|(index, name)| Component {
          name: name.clone(),
          values: column(FIXED_COLUMNS + index),
        })
        .collect(),
    }
  }

  /// Forecast each row with simulated uncertainty.
  ///
  /// Compare intervals with Python Prophet's `predict(vectorized=False)`. Both simulate
  /// future Poisson changepoints in continuous time. Python's default vectorized method
  /// simulates changes on the forecast grid and can give narrower intervals on sparse grids.
  pub fn predict_with_intervals(
    &self,
    rows: &Rows<'_>,
    options: IntervalOptions,
  ) -> Result<(Forecast, Intervals), Error> {
    checked_interval_budget(rows.timestamps.len(), options.samples).map_err(Error::Intervals)?;

    let timestamps = as_numbers(rows.timestamps);
    let options = SimulationOptions {
      seed: options.seed,
      samples: options.samples,
      interval_width: options.width,
    };

    let Prediction {
      forecast,
      trend,
      noise_scale,
      decay,
    } = {
      let (matrix, masks) = self.prediction_features(rows)?;
      let prediction = self.predict_rows(rows, &timestamps, matrix.view(), masks.view())?;

      if let Some(posterior) = &self.posterior {
        let intervals = posterior.intervals(
          &timestamps,
          prediction.trend,
          &self.layout,
          matrix.view(),
          masks.view(),
          options,
        )?;

        return Ok((prediction.forecast, intervals));
      }

      prediction
    };
    let damping = match (self.damping, decay.as_deref()) {
      (Some(damping), Some(decay)) => Some(TrendDamping {
        level: damping.level,
        decay,
      }),
      _ => None,
    };

    let simulated = simulate_intervals(
      trend,
      noise_scale,
      SimulationRows {
        timestamps: &timestamps,
        additive: &forecast.additive,
        multiplicative: &forecast.multiplicative,
        offsets: None,
        damping,
      },
      options,
    )
    .map_err(Error::Intervals)?;

    Ok((forecast, Intervals::from_simulated(simulated, vec![])))
  }
}
