use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, Datelike, Utc};
use prophet_core::prophet::{
  ComponentMode, FittedProphet, Forecast, Holiday, Intervals, Standardize,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::input::{Case, Configuration, DAY_MS, Dataset, Input};
use crate::{Result, ensure, fresh};

const CALENDAR_MANIFEST: &str =
  include_str!("../../../../../crates/prophet-holidays/calendars/manifest.json");

#[derive(Deserialize)]
pub struct SavedModel {
  pub noise_scale: f64,
  trend: Trend,
  seasonalities: Vec<Seasonality>,
  holidays: Vec<HolidayColumn>,
  regressors: Vec<Regressor>,
  additional_coefficients: Vec<f64>,
  posterior: Option<Posterior>,
}

#[derive(Deserialize)]
enum Trend {
  Linear {
    target_offset: f64,
    target_scale: f64,
    segments: Segments,
  },
  Flat {
    target_offset: f64,
    target_scale: f64,
  },
  Logistic {
    implicit_floor: Option<f64>,
    target_scale: f64,
    segments: Segments,
  },
}

#[derive(Deserialize)]
struct Segments {
  changepoints: Vec<f64>,
}

#[derive(Deserialize)]
struct Seasonality {
  name: String,
  mode: ComponentMode,
  condition: Option<String>,
}

#[derive(Deserialize)]
struct HolidayColumn {
  name: String,
  mode: ComponentMode,
  days: BTreeSet<i64>,
}

#[derive(Deserialize)]
struct Regressor {
  name: String,
  mode: ComponentMode,
  mean: f64,
  deviation: f64,
}

#[derive(Deserialize)]
pub struct Posterior {
  pub count: usize,
}

fn mode_name(mode: ComponentMode) -> &'static str {
  match mode {
    ComponentMode::Additive => "additive",
    ComponentMode::Multiplicative => "multiplicative",
  }
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(tag = "mode", rename_all = "lowercase")]
enum Component {
  Additive {
    name: String,
    value: f64,
  },
  Multiplicative {
    name: String,
    factor: f64,
    contribution: f64,
  },
}

impl Component {
  fn new(name: &str, value: f64, mode: ComponentMode, trend: f64) -> Self {
    match mode {
      ComponentMode::Additive => Self::Additive {
        name: name.into(),
        value,
      },
      ComponentMode::Multiplicative => Self::Multiplicative {
        name: name.into(),
        factor: value,
        contribution: value * trend,
      },
    }
  }

  fn value(&self) -> f64 {
    match self {
      Self::Additive { value, .. } => *value,
      Self::Multiplicative { factor, .. } => *factor,
    }
  }
}

#[derive(Deserialize, Serialize, PartialEq)]
pub struct Point {
  timestamp: i64,
  value: f64,
  trend: f64,
  additive: f64,
  multiplicative: f64,
  seasonalities: Vec<Component>,
  events: Vec<Component>,
  regressors: Vec<Component>,
}

impl Point {
  fn numbers(&self) -> impl Iterator<Item = f64> + '_ {
    [self.value, self.trend, self.additive, self.multiplicative]
      .into_iter()
      .chain(
        self
          .seasonalities
          .iter()
          .chain(&self.events)
          .chain(&self.regressors)
          .flat_map(|item| {
            match item {
              Component::Additive { value, .. } => [Some(*value), None],
              Component::Multiplicative {
                factor,
                contribution,
                ..
              } => [Some(*factor), Some(*contribution)],
            }
            .into_iter()
            .flatten()
          }),
      )
  }
}

impl SavedModel {
  pub fn new(model: &FittedProphet) -> Result<Self> {
    Ok(serde_json::from_value(serde_json::to_value(model)?)?)
  }

  fn scale(&self) -> f64 {
    match self.trend {
      Trend::Linear { target_scale, .. }
      | Trend::Flat { target_scale, .. }
      | Trend::Logistic { target_scale, .. } => target_scale,
    }
  }

  fn event_modes(&self) -> Vec<(&str, ComponentMode)> {
    let mut names = BTreeSet::new();

    self
      .holidays
      .iter()
      .filter_map(|column| {
        names
          .insert(&column.name)
          .then_some((column.name.as_str(), column.mode))
      })
      .collect()
  }

  pub fn forecasts(&self, forecast: &Forecast, timestamps: &[i64]) -> Result<Vec<Point>> {
    let length = timestamps.len();
    ensure(
      [
        forecast.yhat.len(),
        forecast.trend.len(),
        forecast.additive.len(),
        forecast.multiplicative.len(),
      ]
      .into_iter()
      .all(|count| count == length)
        && forecast
          .components
          .iter()
          .all(|component| component.values.len() == length),
      "forecast omitted requested rows",
    )?;

    let by_name: BTreeMap<_, _> = forecast
      .components
      .iter()
      .map(|component| (component.name.as_str(), &component.values))
      .collect();
    let event_modes = self.event_modes();
    (0..length)
      .map(|row| {
        let trend = forecast.trend[row];
        let component = |name: &str, mode| -> Result<_> {
          let values = by_name
            .get(name)
            .ok_or_else(|| format!("missing forecast component {name}"))?;
          Ok(Component::new(name, values[row], mode, trend))
        };

        let point = Point {
          timestamp: timestamps[row],
          value: forecast.yhat[row],
          trend,
          additive: forecast.additive[row],
          multiplicative: forecast.multiplicative[row],
          seasonalities: self
            .seasonalities
            .iter()
            .map(|s| component(&s.name, s.mode))
            .collect::<Result<_>>()?,
          events: event_modes
            .iter()
            .map(|&(name, mode)| component(name, mode))
            .collect::<Result<_>>()?,
          regressors: self
            .regressors
            .iter()
            .map(|r| component(&r.name, r.mode))
            .collect::<Result<_>>()?,
        };
        ensure(point.numbers().all(f64::is_finite), "non-finite forecast")?;
        Ok(point)
      })
      .collect()
  }

  fn assert_forecasts(&self, forecasts: &[Point], dataset: &Dataset) -> Result<()> {
    for (forecast, input) in forecasts.iter().zip(&dataset.prediction_rows) {
      ensure(
        (forecast.value - forecast.trend * (1.0 + forecast.multiplicative) - forecast.additive)
          .abs()
          <= 1e-8,
        "failed total forecast reconstruction",
      )?;

      let mut additive = 0.0;
      let mut multiplicative = 0.0;
      for component in forecast
        .seasonalities
        .iter()
        .chain(&forecast.events)
        .chain(&forecast.regressors)
      {
        match component {
          Component::Additive { value, .. } => additive += value,
          Component::Multiplicative { factor, .. } => multiplicative += factor,
        }
      }
      ensure(
        (forecast.additive - additive).abs() <= 1e-8
          && (forecast.multiplicative - multiplicative).abs() <= 1e-8,
        "failed component reconstruction",
      )?;

      for (component, state) in forecast.seasonalities.iter().zip(&self.seasonalities) {
        if let Some(condition) = &state.condition {
          ensure(
            input.conditions.get(condition) != Some(&false) || component.value() == 0.0,
            "condition-false component was not zero",
          )?;
        }
      }
    }
    Ok(())
  }

  fn metadata(
    &self,
    configured: &Configuration,
    options: &prophet_core::prophet::Prophet,
    input: &Input,
    forecasts: &[Point],
  ) -> Result<Value> {
    let (trend, offset, floor, changepoints): (_, _, _, &[f64]) = match &self.trend {
      Trend::Linear {
        target_offset,
        segments,
        ..
      } => (
        "linear-piecewise",
        *target_offset,
        None,
        &segments.changepoints,
      ),
      Trend::Flat { target_offset, .. } => ("flat", *target_offset, None, &[]),
      Trend::Logistic {
        implicit_floor,
        segments,
        ..
      } => (
        "logistic-piecewise",
        implicit_floor.unwrap_or(0.0),
        Some(if implicit_floor.is_some() {
          "implicit"
        } else {
          "explicit"
        }),
        &segments.changepoints,
      ),
    };
    let method = if options.sampling.is_some() {
      "mcmc"
    } else {
      "map"
    };
    let mut scaling = json!({ "mode": configured.scaling.unwrap_or_default().name(),
      "scale": self.scale(), "offset": offset });
    if let Some(floor_policy) = floor {
      scaling["floorPolicy"] = json!(floor_policy);
    }
    let seasonalities: Vec<_> = self
      .seasonalities
      .iter()
      .map(|entry| {
        let mut result = json!({ "name": entry.name, "mode": mode_name(entry.mode) });
        if let Some(condition) = &entry.condition {
          result["conditionName"] = json!(condition);
        }
        result
      })
      .collect();

    let years = years(&input.history.timestamps)?;
    let events = self
      .event_modes()
      .into_iter()
      .map(|(name, mode)| {
        let mut declarations = options
          .holidays
          .iter()
          .enumerate()
          .filter(|(_, entry)| entry.name == name);
        let first = declarations.next().ok_or("missing holiday metadata")?;
        let mut dates = Vec::new();
        for (index, entry) in std::iter::once(first).chain(declarations) {
          for &timestamp in &entry.dates {
            let date = datetime(timestamp)?;
            let bundled = index >= configured.events.len();
            if !bundled || years.contains(&date.year()) {
              dates.push(date.format("%Y-%m-%d").to_string());
            }
          }
        }
        if configured.country_holidays.is_some() {
          dates.sort_unstable();
          dates.dedup();
        }
        let (_, first) = first;

        Ok(
          json!({ "name": name, "mode": mode_name(mode), "dates": dates,
        "lowerWindowDays": first.lower_window, "upperWindowDays": first.upper_window,
        "priorScale": first.prior_scale.unwrap_or(options.holidays_prior_scale) }),
        )
      })
      .collect::<Result<Vec<_>>>()?;

    let regressors = self.regressors.iter().enumerate().map(|(index, entry)| {
      let setting = configured.regressors.get(index).filter(|setting| setting.name == entry.name)
        .ok_or("regressors were renamed or reordered")?;
      let used: BTreeSet<_> = input.history_regressor(&setting.name)?.iter().map(|value| value.to_bits()).collect();
      let (standardization, identity) = match setting.standardization {
        Standardize::Never => ("never", Some("disabled")),
        Standardize::Auto if used.len() == 1 => ("auto", Some("constant")),
        Standardize::Auto if used.iter().all(|bits| matches!(f64::from_bits(*bits), 0.0 | 1.0)) => ("auto", Some("binary")),
        Standardize::Auto => ("auto", None),
        Standardize::Always if used.len() == 1 => ("always", Some("constant")),
        Standardize::Always => ("always", None),
      };
      let transform = if let Some(reason) = identity {
        ensure(entry.mean == 0.0 && entry.deviation == 1.0, "identity regressor was standardized")?;
        json!({ "mode": "identity", "reason": reason })
      } else {
        json!({ "mode": "standardized", "mean": entry.mean, "sampleStandardDeviation": entry.deviation })
      };
      let beta = *self.additional_coefficients.get(self.holidays.len() + index).ok_or("missing regressor coefficient")?;
      // The saved additive coefficient is already in original target units.
      let coefficient = beta / entry.deviation;
      Ok(json!({ "name": entry.name, "priorScale": setting.prior_scale.unwrap_or(options.holidays_prior_scale),
        "standardization": standardization, "mode": mode_name(entry.mode), "transform": transform,
        "coefficient": coefficient, "center": entry.mean }))
    }).collect::<Result<Vec<_>>>()?;

    let mut metadata = json!({
      "modelKind": format!("{trend}-{method}"), "targetScaling": scaling,
      "changepointTimestamps": changepoints.iter().map(|value| *value as i64).collect::<Vec<_>>(),
      "seasonalities": seasonalities, "events": events, "eventColumnCount": self.holidays.len(),
      "regressors": regressors,
    });
    if let Some(country) = &configured.country_holidays {
      let columns = calendar_columns(&options.holidays, options.holidays_prior_scale);
      ensure(
        columns.len() == self.holidays.len()
          && columns
            .iter()
            .zip(&self.holidays)
            .all(|(entry, saved)| entry.name == saved.name),
        "country calendar metadata does not match the fitted holiday columns",
      )?;
      let names = self.event_modes();
      for (row, forecast) in forecasts.iter().enumerate() {
        let day = input.future.timestamps[row].div_euclid(DAY_MS);
        for ((name, _), event) in names.iter().zip(&forecast.events) {
          let expected: f64 = self
            .holidays
            .iter()
            .zip(&self.additional_coefficients)
            .filter(|(column, _)| column.name == *name && column.days.contains(&day))
            .map(|(_, beta)| beta)
            .sum();
          ensure(
            (expected - event.value()).abs() <= 1e-8,
            "country grouped effects do not match fitted holiday activations",
          )?;
        }
      }
      let future_names: BTreeSet<_> =
        prophet_holidays::country_holidays(&country.country, &input.future.timestamps)?
          .into_iter()
          .map(|holiday| holiday.name)
          .collect();
      let ignored: Vec<_> = future_names
        .into_iter()
        .filter(|name| !names.iter().any(|(fitted, _)| *fitted == name))
        .collect();
      #[derive(Deserialize)]
      #[serde(rename_all = "camelCase")]
      struct CalendarManifest {
        snapshot_id: String,
      }

      let manifest: CalendarManifest = serde_json::from_str(CALENDAR_MANIFEST)?;
      metadata["calendarSnapshotId"] = json!(manifest.snapshot_id);
      metadata["countryHolidays"] = json!({
        "country": country.country, "coverage": country.coverage,
        "priorScale": options.holidays_prior_scale,
        "provider": { "prophet": "1.4.0", "holidays": "0.104" },
        "trainingYears": years, "columns": columns,
        "trainingActivations": self.activations(&input.history.timestamps),
        "predictionActivations": self.activations(&input.future.timestamps),
        "ignoredPredictionNames": ignored,
      });
    }
    Ok(metadata)
  }

  fn activations(&self, timestamps: &[i64]) -> Vec<u8> {
    timestamps
      .iter()
      .flat_map(|time| {
        let day = time.div_euclid(DAY_MS);
        self
          .holidays
          .iter()
          .map(move |column| u8::from(column.days.contains(&day)))
      })
      .collect()
  }

  fn fit_quality(&self, model: &FittedProphet) -> Result<Vec<Value>> {
    let mut quality =
      vec![json!({ "name": "normalized-noise", "value": self.noise_scale / self.scale() })];
    if let Some(posterior) = &self.posterior {
      quality.push(json!({ "name": "posterior-draws", "value": posterior.count }));
      if let Some(diagnostics) = model.diagnostics() {
        ensure(
          diagnostics.max_rhat.is_finite(),
          "sampler supplied a non-finite R-hat",
        )?;
        quality.push(json!({ "name": "divergences", "value": diagnostics.divergences }));
        quality.push(json!({ "name": "max-rhat", "value": diagnostics.max_rhat }));
      }
    }
    Ok(quality)
  }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CalendarColumn<'a> {
  name: &'a str,
  offset_days: i64,
  prior_scale: f64,
}

fn calendar_columns(holidays: &[Holiday], prior_scale: f64) -> Vec<CalendarColumn<'_>> {
  let mut columns = BTreeMap::new();
  for holiday in holidays {
    for offset_days in holiday.lower_window..=holiday.upper_window {
      columns.insert(
        format!("{}_delim_{offset_days:+}", holiday.name),
        CalendarColumn {
          name: &holiday.name,
          offset_days,
          prior_scale: holiday.prior_scale.unwrap_or(prior_scale),
        },
      );
    }
  }
  columns.into_values().collect()
}

fn datetime(timestamp: i64) -> Result<DateTime<Utc>> {
  DateTime::from_timestamp_millis(timestamp)
    .ok_or_else(|| "timestamp outside UTC calendar range".into())
}

fn years(timestamps: &[i64]) -> Result<BTreeSet<i32>> {
  timestamps
    .iter()
    .map(|&date| Ok(datetime(date)?.year()))
    .collect()
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Bounds {
  trend_lower: f64,
  trend_upper: f64,
  value_lower: f64,
  value_upper: f64,
}

pub fn interval_projection(intervals: &Intervals, length: usize) -> Result<Vec<Bounds>> {
  ensure(
    [
      &intervals.trend_lower,
      &intervals.trend_upper,
      &intervals.yhat_lower,
      &intervals.yhat_upper,
    ]
    .into_iter()
    .all(|column| column.len() == length && column.iter().all(|value| value.is_finite())),
    "invalid interval dimensions or non-finite bounds",
  )?;
  (0..length)
    .map(|row| {
      let bounds = Bounds {
        trend_lower: intervals.trend_lower[row],
        trend_upper: intervals.trend_upper[row],
        value_lower: intervals.yhat_lower[row],
        value_upper: intervals.yhat_upper[row],
      };
      ensure(
        bounds.trend_lower <= bounds.trend_upper && bounds.value_lower <= bounds.value_upper,
        "inverted interval bounds",
      )?;
      Ok(bounds)
    })
    .collect()
}

pub fn anomalies(model: &FittedProphet, case: &Case, input: &Input) -> Result<Vec<Value>> {
  let controls = case
    .workload
    .uncertainty
    .as_ref()
    .ok_or("missing anomaly controls")?;
  ensure(
    input.future.timestamps == input.history.timestamps
      && input
        .history
        .timestamps
        .windows(2)
        .all(|rows| rows[0] < rows[1]),
    "anomaly cases require uniquely timestamped history rows in order",
  )?;
  let (_, intervals) = model.predict_with_intervals(&input.future.rows(), controls.into())?;
  let bounds = interval_projection(&intervals, input.values.len())?;
  Ok(flagged(&bounds, input))
}

fn flagged(bounds: &[Bounds], input: &Input) -> Vec<Value> {
  bounds.iter().zip(&input.values).enumerate()
    .filter(|&(_, (row, &actual))| actual < row.value_lower || actual > row.value_upper)
    .map(|(index, (_, &actual))| json!({ "index": index, "timestamp": input.history.timestamps[index], "actual": actual }))
    .collect()
}

fn restoration_difference(expected: &[Point], actual: &[Point]) -> Result<f64> {
  ensure(
    actual.len() == expected.len(),
    "restored forecasts omitted rows",
  )?;
  Ok(
    expected
      .iter()
      .zip(actual)
      .flat_map(|(left, right)| {
        left
          .numbers()
          .zip(right.numbers())
          .map(|(a, b)| (a - b).abs())
      })
      .fold(0.0, f64::max),
  )
}

pub fn correctness(case: &Case, case_json: &str, dataset: &Dataset, run: usize) -> Result<Value> {
  let input = Input::new(dataset)?;
  let options = case.workload.options(&input.history.timestamps)?;
  let model = options.fit(&input.history.rows(), &input.values)?;
  let serialized = serde_json::to_vec(&model)?;
  let saved: SavedModel = serde_json::from_slice(&serialized)?;
  let points = saved.forecasts(
    &model.predict(&input.future.rows())?,
    &input.future.timestamps,
  )?;
  saved.assert_forecasts(&points, dataset)?;
  let mut evidence = saved.metadata(&case.workload.configuration, &options, &input, &points)?;
  if case.workload.configuration.country_holidays.is_some() {
    let expected = case
      .calendar_snapshot
      .as_ref()
      .ok_or("missing calendar snapshot identity")?;
    ensure(
      evidence["calendarSnapshotId"] == expected.snapshot_id,
      "bundled calendar snapshot does not match the declared identity",
    )?;
  }

  let restored: FittedProphet = serde_json::from_slice(&serialized)?;
  let restored_points = saved.forecasts(
    &restored.predict(&input.future.rows())?,
    &input.future.timestamps,
  )?;
  let error = restoration_difference(&points, &restored_points)?;
  let tolerance = case
    .correctness_tolerances
    .as_ref()
    .ok_or("missing persistence tolerance")?
    .persistence
    .absolute;
  let fresh_points: Vec<Point> = serde_json::from_value(fresh(
    case,
    case_json,
    "--verify-restored",
    Some(&serialized),
  )?)?;
  let fresh_error = restoration_difference(&points, &fresh_points)?;
  ensure(
    fresh_error <= tolerance,
    "fresh-process restored forecasts exceed the persistence tolerance",
  )?;

  evidence["caseId"] = json!(case.id);
  evidence["run"] = json!(run);
  evidence["status"] = json!("locally-passed");
  evidence["forecasts"] = json!(points);
  evidence["noiseScale"] = json!(saved.noise_scale);
  evidence["fitQuality"] = json!(saved.fit_quality(&model)?);
  evidence["serializedModelBytes"] = json!(serialized.len());
  evidence["persistenceMaximumAbsoluteError"] = json!(error.max(fresh_error));

  if let Some(controls) = &case.workload.uncertainty {
    ensure(
      controls.output.as_deref() == Some("intervals"),
      "raw sample output is unavailable",
    )?;
    let sample = |model: &FittedProphet| -> Result<Vec<Bounds>> {
      let (_, intervals) = model.predict_with_intervals(&input.future.rows(), controls.into())?;
      interval_projection(&intervals, input.future.timestamps.len())
    };
    let bounds = sample(&model)?;
    let fresh_bounds: Vec<Bounds> = serde_json::from_value(fresh(
      case,
      case_json,
      "--verify-restored-uncertainty",
      Some(&serialized),
    )?)?;
    ensure(
      bounds == sample(&model)? && bounds == sample(&restored)? && bounds == fresh_bounds,
      "uncertainty replay differs from the fitted model",
    )?;
    if case.workload.anomalies.is_some() {
      let actual = anomalies(&input.fit(&case.workload)?, case, &input)?;
      let mut flags = actual.iter().peekable();
      for (index, (&observed, bounds)) in input.values.iter().zip(&bounds).enumerate() {
        let expected = json!({
          "index": index, "timestamp": input.history.timestamps[index], "actual": observed,
        });
        let flagged = flags.next_if(|flag| **flag == expected).is_some();
        ensure(
          flagged == !(bounds.value_lower..=bounds.value_upper).contains(&observed),
          "anomaly flags differ from strict exceedance of value intervals",
        )?;
      }
      ensure(flags.next().is_none(), "unexpected anomaly flags")?;
      evidence["anomalies"] =
        json!({ "rows": input.values.len(), "ownIntervals": "passed", "flagged": actual });
    }
    evidence["uncertainty"] = json!({
      "algorithm": "scalar-continuous-time", "output": "intervals", "rows": bounds.len(),
      "replay": "passed", "finite": "passed",
      "intervals": bounds,
    });
  }
  Ok(evidence)
}
