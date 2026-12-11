use std::collections::BTreeMap;
use std::fs;
use std::io::BufReader;
use std::path::Path;

use chrono::{DateTime, NaiveDate};
use prophet_core::diagnostics::CrossValidation;
use prophet_core::prophet::{
  BuiltIn, Changepoints, ComponentMode, FittedProphet, Growth, Holiday, IntervalOptions, Prophet,
  Regressor, Rows, Sampling, ScalingMode, Seasonality, Standardize,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{Result, ensure, env_path};

pub const DAY_MS: i64 = 86_400_000;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Case {
  pub id: String,
  pub dataset: Option<String>,
  pub workload: Workload,
  #[serde(default)]
  pub phases: Vec<String>,
  #[serde(default)]
  pub independent_runs: usize,
  #[serde(default)]
  pub measured_iterations: usize,
  #[serde(default)]
  pub warmup_iterations: usize,
  #[serde(default)]
  pub timeout_seconds: u64,
  pub correctness_tolerances: Option<Tolerances>,
  row_selection: Option<RowSelection>,
  dataset_identity: Option<DatasetIdentity>,
  pub calendar_snapshot: Option<CalendarSnapshot>,
}

#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
  Map,
  LinearMap,
  Evaluation,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Workload {
  pub kind: Kind,
  pub comparison: Comparison,
  pub configuration: Configuration,
  pub fit_request: Option<String>,
  pub uncertainty: Option<Uncertainty>,
  pub anomalies: Option<serde_json::Value>,
  pub mcmc: Option<Mcmc>,
  pub plan: Option<Plan>,
  pub metric_aggregation: Option<String>,
  pub interval: Option<Uncertainty>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Comparison {
  pub kind: String,
  pub evidence_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Configuration {
  pub growth: Option<GrowthSetting>,
  pub scaling: Option<Scaling>,
  seasonality_mode: Option<Mode>,
  holidays_mode: Option<Mode>,
  seasonality_prior_scale: Option<f64>,
  holidays_prior_scale: Option<f64>,
  changepoints: Points,
  changepoint_prior_scale: f64,
  pub seasonalities: Vec<SeasonalitySetting>,
  pub events: Vec<Event>,
  pub regressors: Vec<RegressorSetting>,
  pub country_holidays: Option<Country>,
}

#[derive(Deserialize, Clone, Copy, Default)]
#[serde(rename_all = "lowercase")]
pub enum GrowthSetting {
  #[default]
  Linear,
  Flat,
  Logistic,
}

impl From<GrowthSetting> for Growth {
  fn from(value: GrowthSetting) -> Self {
    match value {
      GrowthSetting::Linear => Self::Linear,
      GrowthSetting::Flat => Self::Flat,
      GrowthSetting::Logistic => Self::Logistic,
    }
  }
}

impl GrowthSetting {
  pub fn name(self) -> &'static str {
    match self {
      Self::Linear => "linear",
      Self::Flat => "flat",
      Self::Logistic => "logistic",
    }
  }
}

#[derive(Deserialize, Clone, Copy, Default)]
#[serde(rename_all = "lowercase")]
pub enum Scaling {
  #[default]
  Absmax,
  Minmax,
}

impl Scaling {
  pub fn name(self) -> &'static str {
    match self {
      Self::Absmax => "absmax",
      Self::Minmax => "minmax",
    }
  }
}

#[derive(Deserialize, Clone, Copy)]
#[serde(remote = "ComponentMode", rename_all = "lowercase")]
enum ModeEncoding {
  Additive,
  Multiplicative,
}

#[derive(Deserialize, Clone, Copy)]
struct Mode(#[serde(with = "ModeEncoding")] ComponentMode);

#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
enum Points {
  Auto { count: usize, range: f64 },
  Explicit { timestamps: Vec<String> },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeasonalitySetting {
  name: String,
  period_days: f64,
  fourier_order: usize,
  prior_scale: Option<f64>,
  mode: Option<Mode>,
  condition_name: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Event {
  pub name: String,
  pub date: String,
  pub lower_window_days: i64,
  pub upper_window_days: i64,
  pub prior_scale: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegressorSetting {
  pub name: String,
  pub prior_scale: Option<f64>,
  #[serde(with = "Standardization")]
  pub standardization: Standardize,
  mode: Option<Mode>,
}

#[derive(Deserialize)]
#[serde(remote = "Standardize", rename_all = "lowercase")]
enum Standardization {
  Auto,
  Always,
  Never,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Country {
  pub country: String,
  pub coverage: String,
  pub prior_scale: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CalendarSnapshot {
  pub snapshot_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Uncertainty {
  pub samples: usize,
  pub seed: u32,
  pub interval_width: f64,
  pub output: Option<String>,
}

impl From<&Uncertainty> for IntervalOptions {
  fn from(controls: &Uncertainty) -> Self {
    Self {
      samples: controls.samples,
      width: controls.interval_width,
      seed: controls.seed,
    }
  }
}

#[derive(Deserialize)]
pub struct Mcmc {
  pub samples: usize,
  pub seed: u32,
  pub chains: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
  pub horizon_ms: i64,
  pub cutoffs: Vec<String>,
}

#[derive(Deserialize)]
pub struct Tolerances {
  pub persistence: Tolerance,
}

#[derive(Deserialize)]
pub struct Tolerance {
  pub absolute: f64,
}

#[derive(Deserialize)]
struct RowSelection {
  historical: usize,
  future: usize,
  stride: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DatasetIdentity {
  sha256: String,
  recipe: String,
  training_rows: usize,
  prediction_rows: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Dataset {
  recipe: String,
  pub observations: Vec<Observation>,
  pub prediction_rows: Vec<Row>,
}

#[derive(Deserialize)]
pub struct Observation {
  pub value: f64,
  #[serde(flatten)]
  pub row: Row,
}

#[derive(Deserialize, Clone)]
pub struct Row {
  timestamp: String,
  capacity: Option<f64>,
  floor: Option<f64>,
  #[serde(default)]
  regressors: BTreeMap<String, f64>,
  #[serde(default)]
  pub conditions: BTreeMap<String, bool>,
}

pub struct Columns {
  pub timestamps: Vec<i64>,
  capacity: Option<Vec<f64>>,
  floor: Option<Vec<f64>>,
  regressors: BTreeMap<String, Vec<f64>>,
  conditions: BTreeMap<String, Vec<bool>>,
}

impl Columns {
  fn new(rows: &[&Row]) -> Result<Self> {
    let timestamps = rows
      .iter()
      .map(|row| timestamp(&row.timestamp))
      .collect::<Result<_>>()?;
    let capacity = rows.iter().map(|row| row.capacity).collect();
    let floor = rows.iter().map(|row| row.floor).collect();

    // All generated inputs supply the same named columns on every row.
    let mut regressors = BTreeMap::new();
    let mut conditions = BTreeMap::new();
    if let Some(first) = rows.first() {
      for name in first.regressors.keys() {
        let column: Option<Vec<_>> = rows
          .iter()
          .map(|row| row.regressors.get(name).copied())
          .collect();
        ensure(column.is_some(), "regressor missing from a row")?;
        regressors.insert(name.clone(), column.unwrap_or_default());
      }
      for name in first.conditions.keys() {
        let column: Option<Vec<_>> = rows
          .iter()
          .map(|row| row.conditions.get(name).copied())
          .collect();
        ensure(column.is_some(), "condition missing from a row")?;
        conditions.insert(name.clone(), column.unwrap_or_default());
      }
    }
    Ok(Self {
      timestamps,
      capacity,
      floor,
      regressors,
      conditions,
    })
  }

  pub fn rows(&self) -> Rows<'_> {
    let mut rows = Rows::new(&self.timestamps);
    for (name, values) in &self.regressors {
      rows = rows.regressor(name, values);
    }
    for (name, values) in &self.conditions {
      rows = rows.condition(name, values);
    }
    if let Some(capacity) = &self.capacity {
      rows = rows.capacity(capacity);
    }
    if let Some(floor) = &self.floor {
      rows = rows.floor(floor);
    }
    rows
  }
}

pub struct History {
  pub columns: Columns,
  pub values: Vec<f64>,
}

impl Dataset {
  pub fn history(&self) -> Result<History> {
    let rows: Vec<_> = self.observations.iter().map(|row| &row.row).collect();
    let columns = Columns::new(&rows)?;
    let values = self.observations.iter().map(|row| row.value).collect();

    Ok(History { columns, values })
  }
}

pub struct Input {
  pub history: Columns,
  pub future: Columns,
  pub values: Vec<f64>,
}

impl Input {
  pub fn new(dataset: &Dataset) -> Result<Self> {
    let History { columns, values } = dataset.history()?;
    let future = Columns::new(&dataset.prediction_rows.iter().collect::<Vec<_>>())?;

    Ok(Self {
      history: columns,
      future,
      values,
    })
  }

  pub fn history_regressor(&self, name: &str) -> Result<&[f64]> {
    self
      .history
      .regressors
      .get(name)
      .map(Vec::as_slice)
      .ok_or_else(|| format!("missing regressor {name}").into())
  }

  pub fn fit(&self, workload: &Workload) -> Result<FittedProphet> {
    let options = workload.options(&self.history.timestamps)?;
    Ok(options.fit(&self.history.rows(), &self.values)?)
  }
}

impl Configuration {
  pub fn holidays_prior(&self) -> f64 {
    self
      .country_holidays
      .as_ref()
      .and_then(|country| country.prior_scale)
      .or(self.holidays_prior_scale)
      .unwrap_or(10.0)
  }
}

impl Workload {
  pub fn options(&self, history: &[i64]) -> Result<Prophet> {
    let config = &self.configuration;
    let growth = config.growth.unwrap_or_default().into();
    if self.fit_request.as_deref() == Some("growth-only") {
      return Ok(Prophet {
        growth,
        ..Prophet::default()
      });
    }

    let changepoints = match &config.changepoints {
      Points::Auto { count, range } => Changepoints::Automatic {
        count: *count,
        range: *range,
      },
      Points::Explicit { timestamps } => Changepoints::At(
        timestamps
          .iter()
          .map(|value| timestamp(value))
          .collect::<Result<_>>()?,
      ),
    };
    let seasonalities = config
      .seasonalities
      .iter()
      .map(|setting| Seasonality {
        name: setting.name.clone(),
        period_days: setting.period_days,
        fourier_order: setting.fourier_order,
        prior_scale: setting.prior_scale,
        mode: setting.mode.map(|mode| mode.0),
        condition: setting.condition_name.clone(),
      })
      .collect();
    let mut holidays = config
      .events
      .iter()
      .map(|event| {
        let date = NaiveDate::parse_from_str(&event.date, "%Y-%m-%d")?;
        let timestamp = date
          .and_hms_opt(0, 0, 0)
          .ok_or("invalid date")?
          .and_utc()
          .timestamp_millis();
        Ok(Holiday {
          name: event.name.clone(),
          dates: vec![timestamp],
          lower_window: event.lower_window_days,
          upper_window: event.upper_window_days,
          prior_scale: event.prior_scale,
        })
      })
      .collect::<Result<Vec<_>>>()?;
    if let Some(country) = &config.country_holidays {
      holidays.extend(prophet_holidays::country_holidays(
        &country.country,
        history,
      )?);
    }
    let regressors = config
      .regressors
      .iter()
      .map(|setting| Regressor {
        name: setting.name.clone(),
        prior_scale: setting.prior_scale,
        mode: setting.mode.map(|mode| mode.0),
        standardize: setting.standardization,
      })
      .collect();

    Ok(Prophet {
      growth,
      changepoints,
      changepoint_prior_scale: config.changepoint_prior_scale,
      yearly: BuiltIn::Off,
      weekly: BuiltIn::Off,
      daily: BuiltIn::Off,
      seasonalities,
      seasonality_mode: config
        .seasonality_mode
        .map_or(ComponentMode::Additive, |mode| mode.0),
      seasonality_prior_scale: config.seasonality_prior_scale.unwrap_or(10.0),
      holidays,
      holidays_mode: Some(
        config
          .holidays_mode
          .map_or(ComponentMode::Additive, |mode| mode.0),
      ),
      holidays_prior_scale: config.holidays_prior(),
      regressors,
      scaling: match config.scaling.unwrap_or_default() {
        Scaling::Absmax => ScalingMode::AbsMax,
        Scaling::Minmax => ScalingMode::MinMax,
      },
      sampling: self.mcmc.as_ref().map(|controls| Sampling {
        chains: controls.chains.unwrap_or(4),
        ..Sampling::new(controls.samples, controls.seed)
      }),
      ..Prophet::default()
    })
  }

  pub fn evaluation(&self, intervals: bool) -> Result<CrossValidation> {
    let plan = self.plan.as_ref().ok_or("missing evaluation plan")?;
    let cutoffs = plan
      .cutoffs
      .iter()
      .map(|value| timestamp(value))
      .collect::<Result<_>>()?;
    Ok(CrossValidation {
      cutoffs: Some(cutoffs),
      intervals: if intervals {
        self.interval.as_ref().map(IntervalOptions::from)
      } else {
        None
      },
      ..CrossValidation::new(plan.horizon_ms)
    })
  }
}

pub fn timestamp(value: &str) -> Result<i64> {
  Ok(DateTime::parse_from_rfc3339(value)?.timestamp_millis())
}

pub fn sha256(bytes: &[u8]) -> String {
  format!("{:x}", Sha256::digest(bytes))
}

pub fn cases() -> Result<Vec<Box<serde_json::value::RawValue>>> {
  let path = env_path(
    "BENCHMARK_CASES_PATH",
    "benchmark/cases/growth/linear/public-api.json",
  );
  Ok(serde_json::from_reader(BufReader::new(fs::File::open(
    path,
  )?))?)
}

pub fn dataset(case: &Case) -> Result<Dataset> {
  let root = env_path("BENCHMARK_DATA_ROOT", "benchmark/inputs").canonicalize()?;
  let path = root
    .join(Path::new(
      case.dataset.as_ref().ok_or("missing dataset path")?,
    ))
    .canonicalize()?;
  ensure(
    path.starts_with(&root),
    "benchmark dataset escapes the data root",
  )?;
  let bytes = fs::read(path)?;
  let mut dataset: Dataset = serde_json::from_slice(&bytes)?;

  if let Some(identity) = &case.dataset_identity {
    ensure(
      identity.sha256 == sha256(&bytes)
        && identity.recipe == dataset.recipe
        && identity.training_rows == dataset.observations.len(),
      "benchmark dataset recipe, dimensions or checksum changed",
    )?;
  }

  if let Some(selection) = &case.row_selection {
    ensure(
      selection.historical <= dataset.observations.len() && selection.stride > 0,
      "invalid uncertainty row selection",
    )?;
    let historical = &dataset.observations[dataset.observations.len() - selection.historical..];
    let future = dataset
      .prediction_rows
      .into_iter()
      .step_by(selection.stride)
      .take(selection.future);
    dataset.prediction_rows = historical
      .iter()
      .map(|row| row.row.clone())
      .chain(future)
      .collect();
    ensure(
      dataset.prediction_rows.len() == selection.historical + selection.future,
      "invalid uncertainty prediction dimensions",
    )?;
  }

  if let Some(identity) = &case.dataset_identity {
    ensure(
      identity.prediction_rows == dataset.prediction_rows.len(),
      "selected prediction dimensions changed",
    )?;
  }
  Ok(dataset)
}
