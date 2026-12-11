//! Prophet's forecasting procedure: model configuration, fitting and prediction.
//!
//! Timestamps are epoch milliseconds read as naive (timezone-free) times, as Python Prophet
//! reads `ds`. Shift local times yourself before passing them in.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::additional_features::{
  AdditionalFeatureLayoutView, FeatureMatrixView, SeasonalityMaskView, unconditional_masks,
};
use crate::map_uncertainty::{
  SimulationError, SimulationOptions, SimulationRows, SimulationTrend, simulate_intervals,
};
pub use crate::mixed_map::ComponentMode;
use crate::mixed_map::{
  MixedMapModel, MixedTrendInput, MixedTrendModel, fit_mixed_map, predict_mixed_map,
};
use crate::pairwise_sum::pairwise_sum;
use crate::piecewise_map::{
  DEFAULT_CHANGEPOINT_COUNT, DEFAULT_CHANGEPOINT_RANGE, PiecewiseMapError,
  PiecewiseMapPredictionError, resolve_automatic_changepoints,
};
use crate::seasonality::SeasonalitySpec;
use crate::stan::linear_optimizer::LinearOptimizerOptions;
pub use crate::target_scaling::ScalingMode;

#[cfg(test)]
mod tests;

const DAY_MS: i64 = 86_400_000;

/// Prophet's fixed output columns before the named components.
const FIXED_COLUMNS: usize = 4;

/// Trend shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Growth {
  Linear,
  Flat,
}

/// How a built-in seasonality is chosen.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
pub struct Seasonality {
  pub name: String,
  pub period_days: f64,
  pub fourier_order: usize,
  pub prior_scale: Option<f64>,
  pub mode: Option<ComponentMode>,
}

/// A holiday or event, with any time on each of its days.
#[derive(Clone, Debug, PartialEq)]
pub struct Holiday {
  pub name: String,
  pub dates: Vec<i64>,
  /// Days before each date to include, zero or negative.
  pub lower_window: i64,
  /// Days after each date to include, zero or positive.
  pub upper_window: i64,
  /// `None` takes the model's `holidays_prior_scale`.
  pub prior_scale: Option<f64>,
}

impl Holiday {
  pub fn new(name: impl Into<String>, dates: impl Into<Vec<i64>>) -> Self {
    Self {
      name: name.into(),
      dates: dates.into(),
      lower_window: 0,
      upper_window: 0,
      prior_scale: None,
    }
  }
}

/// Whether a regressor is centered and scaled before fitting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Standardize {
  /// Standardize unless the values are constant or only zeros and ones.
  Auto,
  /// Standardize unless the values are constant.
  Always,
  Never,
}

/// An extra numeric input. `None` takes the model's default.
#[derive(Clone, Debug, PartialEq)]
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
pub enum Changepoints {
  /// Up to `count` points spread over the first `range` of the history.
  Automatic { count: usize, range: f64 },
  /// Exactly these timestamps.
  At(Vec<i64>),
}

/// Rows to fit or predict: timestamps, and a value per row for each regressor.
#[derive(Clone, Debug, Default)]
pub struct Rows<'a> {
  timestamps: &'a [i64],
  regressors: Vec<(&'a str, &'a [f64])>,
}

impl<'a> Rows<'a> {
  #[must_use]
  pub fn new(timestamps: &'a [i64]) -> Self {
    Self {
      timestamps,
      regressors: vec![],
    }
  }

  #[must_use]
  pub fn regressor(mut self, name: &'a str, values: &'a [f64]) -> Self {
    self.regressors.push((name, values));
    self
  }

  /// One regressor's values, checked against the row count.
  fn column(&self, name: &str) -> Result<&'a [f64], Error> {
    let values = self
      .regressors
      .iter()
      .find(|(candidate, _)| *candidate == name)
      .map(|(_, values)| *values)
      .ok_or_else(|| Error::MissingRegressor(name.to_owned()))?;

    if values.len() != self.timestamps.len() {
      return Err(Error::LengthMismatch {
        name: name.to_owned(),
        expected: self.timestamps.len(),
        actual: values.len(),
      });
    }

    if values.iter().any(|value| !value.is_finite()) {
      return Err(Error::InvalidRegressor(name.to_owned()));
    }

    Ok(values)
  }
}

/// Why a model could not be fitted or used.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
  /// A column does not have one value per timestamp.
  LengthMismatch {
    name: String,
    expected: usize,
    actual: usize,
  },
  /// The model uses a regressor the rows do not provide.
  MissingRegressor(String),
  /// A regressor has values that are not finite, or too extreme to standardize.
  InvalidRegressor(String),
  /// A holiday's window is inverted, or its days overflow.
  InvalidHoliday(String),
  /// Two components share a name.
  DuplicateName(String),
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
      Self::InvalidRegressor(name) => write!(f, "regressor `{name}` has unusable values"),
      Self::InvalidHoliday(name) => write!(f, "holiday `{name}` has an invalid date or window"),
      Self::DuplicateName(name) => write!(f, "more than one component is named `{name}`"),
      Self::Fit(error) => write!(f, "the model could not be fitted: {error:?}"),
      Self::Predict(error) => write!(f, "the forecast failed: {error:?}"),
      Self::Intervals(error) => write!(f, "the uncertainty intervals failed: {error:?}"),
    }
  }
}

impl std::error::Error for Error {}

/// Model configuration, starting from Python Prophet's defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct Prophet {
  pub growth: Growth,
  pub changepoints: Changepoints,
  pub changepoint_prior_scale: f64,
  pub yearly: BuiltIn,
  pub weekly: BuiltIn,
  pub daily: BuiltIn,
  pub seasonalities: Vec<Seasonality>,
  pub seasonality_mode: ComponentMode,
  pub seasonality_prior_scale: f64,
  pub holidays: Vec<Holiday>,
  pub holidays_prior_scale: f64,
  pub regressors: Vec<Regressor>,
  pub scaling: ScalingMode,
}

impl Default for Prophet {
  fn default() -> Self {
    Self {
      growth: Growth::Linear,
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
      holidays_prior_scale: 10.0,
      regressors: vec![],
      scaling: ScalingMode::AbsMax,
    }
  }
}

impl Prophet {
  /// Fit the model to one value per row. Rows may be in any order.
  pub fn fit(&self, rows: &Rows<'_>, values: &[f64]) -> Result<FittedProphet, Error> {
    if values.len() != rows.timestamps.len() {
      return Err(Error::LengthMismatch {
        name: "values".to_owned(),
        expected: rows.timestamps.len(),
        actual: values.len(),
      });
    }

    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by_key(|&row| rows.timestamps[row]);

    let sorted: Vec<i64> = order.iter().map(|&row| rows.timestamps[row]).collect();
    let values: Vec<f64> = order.iter().map(|&row| values[row]).collect();
    let columns = self
      .regressors
      .iter()
      .map(|regressor| {
        let column = rows.column(&regressor.name)?;

        Ok(order.iter().map(|&row| column[row]).collect())
      })
      .collect::<Result<Vec<Vec<f64>>, Error>>()?;

    let seasonalities = self.resolve_seasonalities(&sorted);
    let features = self.resolve_features(&columns)?;
    let layout = Layout::new(&seasonalities, &features);

    let mut names: Vec<&str> = layout.names.iter().map(String::as_str).collect();
    names.sort_unstable();

    if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
      return Err(Error::DuplicateName(pair[0].to_owned()));
    }

    let timestamps = as_numbers(&sorted);
    let changepoints = match &self.changepoints {
      Changepoints::Automatic { count: 0, .. } => vec![],
      Changepoints::Automatic { count, range } => {
        resolve_automatic_changepoints(&timestamps, *count, *range).map_err(Error::Fit)?
      }
      Changepoints::At(points) => {
        let mut points = points.clone();
        points.sort_unstable();
        as_numbers(&points)
      }
    };
    let trend = match self.growth {
      Growth::Linear => MixedTrendInput::Linear {
        changepoints: &changepoints,
      },
      Growth::Flat => MixedTrendInput::Flat {
        changepoints: &changepoints,
      },
    };
    let matrix = features.matrix(&sorted, &columns);
    let masks = all_rows(sorted.len(), layout.seasonalities.len())?;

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

    Ok(FittedProphet {
      model,
      features,
      layout,
    })
  }

  /// Custom seasonalities in order, then the enabled yearly, weekly and daily ones.
  fn resolve_seasonalities(&self, sorted: &[i64]) -> Vec<ResolvedSeasonality> {
    let span = match sorted {
      [first, .., last] => last - first,
      _ => 0,
    };
    let gap = sorted
      .windows(2)
      .map(|pair| pair[1] - pair[0])
      .filter(|gap| *gap > 0)
      .min();

    let mut seasonalities = self.seasonalities.clone();

    for (name, setting, period_days, default_order, minimum_days, maximum_gap_days) in [
      ("yearly", self.yearly, 365.25, 10, 730, None),
      ("weekly", self.weekly, 7.0, 3, 14, Some(7)),
      ("daily", self.daily, 1.0, 4, 2, Some(1)),
    ] {
      let custom = self.seasonalities.iter().any(|entry| entry.name == name);
      let frequent =
        maximum_gap_days.is_none_or(|maximum: i64| gap.is_some_and(|gap| gap < maximum * DAY_MS));
      let fourier_order = match setting {
        BuiltIn::Off => continue,
        BuiltIn::Auto if custom || span < minimum_days * DAY_MS || !frequent => continue,
        BuiltIn::Auto | BuiltIn::On => default_order,
        BuiltIn::Order(0) => continue,
        BuiltIn::Order(order) => order,
      };

      seasonalities.push(Seasonality {
        name: name.to_owned(),
        period_days,
        fourier_order,
        prior_scale: None,
        mode: None,
      });
    }

    seasonalities
      .into_iter()
      .map(|seasonality| ResolvedSeasonality {
        name: seasonality.name,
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

  /// Holiday columns in Python's order, then regressors with their training statistics.
  fn resolve_features(&self, columns: &[Vec<f64>]) -> Result<Features, Error> {
    // Python sorts holiday columns by their `name_delim_+offset` strings.
    let mut holidays = BTreeMap::new();

    for holiday in &self.holidays {
      let invalid = || Error::InvalidHoliday(holiday.name.clone());

      if holiday.lower_window > 0 || holiday.upper_window < 0 {
        return Err(invalid());
      }

      for offset in holiday.lower_window..=holiday.upper_window {
        let sign = if offset < 0 { '-' } else { '+' };
        let key = format!("{}_delim_{sign}{}", holiday.name, offset.abs());
        let days = holiday
          .dates
          .iter()
          .map(|date| date.div_euclid(DAY_MS).checked_add(offset))
          .collect::<Option<BTreeSet<_>>>()
          .ok_or_else(invalid)?;
        let column = HolidayColumn {
          name: holiday.name.clone(),
          days,
          prior_scale: holiday.prior_scale.unwrap_or(self.holidays_prior_scale),
          mode: self.seasonality_mode,
        };

        if holidays.insert(key, column).is_some() {
          return Err(Error::DuplicateName(holiday.name.clone()));
        }
      }
    }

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
      holidays: holidays.into_values().collect(),
      regressors,
    })
  }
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
  fn matrix<Column: AsRef<[f64]>>(&self, timestamps: &[i64], columns: &[Column]) -> Matrix {
    let column_count = self.holidays.len() + self.regressors.len();
    let mut values = vec![0.0; timestamps.len() * column_count];

    for (index, holiday) in self.holidays.iter().enumerate() {
      for (row, timestamp) in timestamps.iter().enumerate() {
        if holiday.days.contains(&timestamp.div_euclid(DAY_MS)) {
          values[row * column_count + index] = 1.0;
        }
      }
    }

    for (index, (regressor, column)) in self.regressors.iter().zip(columns).enumerate() {
      for (row, value) in column.as_ref().iter().enumerate() {
        values[row * column_count + self.holidays.len() + index] =
          (value - regressor.mean) / regressor.deviation;
      }
    }

    Matrix {
      row_count: timestamps.len(),
      column_count,
      values,
    }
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

/// Masks that apply every seasonality to every row.
fn all_rows(row_count: usize, component_count: usize) -> Result<Masks, Error> {
  let values = unconditional_masks(row_count, component_count)
    .map_err(|_| Error::Fit(PiecewiseMapError::SizeOverflow))?;

  Ok(Masks {
    row_count,
    component_count,
    values,
  })
}

/// Column order shared by fitting and prediction.
#[derive(Clone, Debug, PartialEq)]
struct Layout {
  /// Component names: seasonalities, holidays, then regressors.
  names: Vec<String>,
  seasonalities: Vec<SeasonalitySpec>,
  /// One mode per Fourier, holiday and regressor column.
  modes: Vec<ComponentMode>,
  prior_scales: Vec<f64>,
  offsets: Vec<usize>,
  counts: Vec<usize>,
}

impl Layout {
  fn new(seasonalities: &[ResolvedSeasonality], features: &Features) -> Self {
    let mut layout = Self {
      names: vec![],
      seasonalities: vec![],
      modes: vec![],
      prior_scales: vec![],
      offsets: vec![],
      counts: vec![],
    };

    for seasonality in seasonalities {
      let column_count = seasonality.spec.fourier_order * 2;

      layout.names.push(seasonality.name.clone());
      layout.seasonalities.push(seasonality.spec);
      layout.modes.extend(vec![seasonality.mode; column_count]);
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

    layout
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
      component_counts: &self.counts,
    }
  }
}

fn as_numbers(timestamps: &[i64]) -> Vec<f64> {
  timestamps
    .iter()
    .map(|&timestamp| timestamp as f64)
    .collect()
}

/// A fitted model, ready to forecast.
#[derive(Clone, Debug, PartialEq)]
pub struct FittedProphet {
  model: MixedMapModel,
  features: Features,
  layout: Layout,
}

/// One forecast value per row, in row order.
#[derive(Clone, Debug, PartialEq)]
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
pub struct Component {
  pub name: String,
  pub values: Vec<f64>,
}

/// How uncertainty is simulated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalOptions {
  pub samples: usize,
  /// Share of simulated outcomes the interval covers, between zero and one.
  pub width: f64,
  pub seed: u32,
}

impl Default for IntervalOptions {
  fn default() -> Self {
    Self {
      samples: 1000,
      width: 0.8,
      seed: 0,
    }
  }
}

/// Lower and upper bounds per row, in row order.
#[derive(Clone, Debug, PartialEq)]
pub struct Intervals {
  pub yhat_lower: Vec<f64>,
  pub yhat_upper: Vec<f64>,
  pub trend_lower: Vec<f64>,
  pub trend_upper: Vec<f64>,
}

impl FittedProphet {
  /// The fitted kernel state.
  #[must_use]
  pub fn model(&self) -> &MixedMapModel {
    &self.model
  }

  /// Forecast each row.
  pub fn predict(&self, rows: &Rows<'_>) -> Result<Forecast, Error> {
    let row_count = rows.timestamps.len();
    let columns = self
      .features
      .regressors
      .iter()
      .map(|regressor| rows.column(&regressor.name))
      .collect::<Result<Vec<_>, _>>()?;
    let matrix = self.features.matrix(rows.timestamps, &columns);
    let masks = all_rows(row_count, self.layout.seasonalities.len())?;

    let batch = predict_mixed_map(
      &as_numbers(rows.timestamps),
      self.model.target_scaling,
      &self.model.trend,
      self.model.noise_scale,
      &self.layout.seasonalities,
      &self.model.coefficients,
      masks.view(),
      matrix.view(),
      self.layout.view(),
      &self.model.additional_coefficients,
      &self.layout.modes,
    )
    .map_err(Error::Predict)?;

    let width = FIXED_COLUMNS + self.layout.names.len();
    let column = |index: usize| -> Vec<f64> {
      batch
        .values()
        .iter()
        .skip(index)
        .step_by(width)
        .copied()
        .collect()
    };

    Ok(Forecast {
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
    })
  }

  /// Forecast each row with simulated uncertainty. Memory grows with the rows, not the samples.
  pub fn predict_with_intervals(
    &self,
    rows: &Rows<'_>,
    options: IntervalOptions,
  ) -> Result<(Forecast, Intervals), Error> {
    let forecast = self.predict(rows)?;
    let scaling = self.model.target_scaling;
    let trend = match &self.model.trend {
      MixedTrendModel::Linear(trend) => SimulationTrend::Linear { trend, scaling },
      MixedTrendModel::Flat { level } => SimulationTrend::Flat {
        level: *level,
        scaling,
      },
    };

    let simulated = simulate_intervals(
      trend,
      self.model.noise_scale,
      SimulationRows {
        timestamps: &as_numbers(rows.timestamps),
        additive: &forecast.additive,
        multiplicative: &forecast.multiplicative,
        offsets: None,
      },
      SimulationOptions {
        seed: options.seed,
        samples: options.samples,
        interval_width: options.width,
      },
    )
    .map_err(Error::Intervals)?;

    let bound = |index: usize| -> Vec<f64> {
      simulated
        .values
        .iter()
        .skip(index)
        .step_by(4)
        .copied()
        .collect()
    };
    let intervals = Intervals {
      trend_lower: bound(0),
      trend_upper: bound(1),
      yhat_lower: bound(2),
      yhat_upper: bound(3),
    };

    Ok((forecast, intervals))
  }
}
