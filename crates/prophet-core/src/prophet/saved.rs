use std::borrow::Cow;
use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use super::{
  ComponentMode, Damping, Features, FittedProphet, FittedRegressor, HolidayColumn, Layout,
  LogisticFloorPolicy, LogisticParameters, LogisticScaling, MixedTrendModel, Model, Posterior,
  ResolvedSeasonality, ScalingMode, SeasonalitySpec, TargetScaling, Trend, posterior,
  validate_name,
};
use crate::fourier::{checked_element_count, coefficient_count};
use crate::mixed_map::{parse_seasonalities, validate_component_modes};
use crate::mixed_mcmc::{MAX_CHAINS, MAX_POSTERIOR_CELLS, MAX_WARMUP, McmcDiagnostics};
use crate::piecewise_linear::PiecewiseTrend;
use crate::posterior_uncertainty::PosteriorDraws;

const VERSION: u32 = 1;
// Prediction kernels validate the priors but only use them during fitting.
const UNUSED_PRIOR_SCALE: f64 = 1.0;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot<'a> {
  #[serde(deserialize_with = "read_version")]
  version: u32,
  trend: SavedTrend<'a>,
  noise_scale: f64,
  seasonal_coefficients: Cow<'a, [f64]>,
  additional_coefficients: Cow<'a, [f64]>,
  seasonalities: Vec<SavedSeasonality<'a>>,
  holidays: Vec<SavedHoliday<'a>>,
  regressors: Vec<SavedRegressor<'a>>,
  #[serde(deserialize_with = "Deserialize::deserialize")]
  damping: Option<SavedDamping>,
  #[serde(deserialize_with = "Deserialize::deserialize")]
  posterior: Option<SavedPosterior<'a>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum SavedTrend<'a> {
  Linear {
    intercept: f64,
    slope: f64,
    target_offset: f64,
    target_scale: f64,
    segments: Segments<'a>,
  },
  Flat {
    level: f64,
    target_offset: f64,
    target_scale: f64,
  },
  Logistic {
    rate: f64,
    offset: f64,
    target_scale: f64,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    implicit_floor: Option<f64>,
    segments: Segments<'a>,
  },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Segments<'a> {
  origin: f64,
  scale: f64,
  changepoints: Cow<'a, [f64]>,
  deltas: Cow<'a, [f64]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedSeasonality<'a> {
  name: Cow<'a, str>,
  period_days: f64,
  fourier_order: usize,
  mode: ComponentMode,
  #[serde(deserialize_with = "Deserialize::deserialize")]
  condition: Option<Cow<'a, str>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedHoliday<'a> {
  name: Cow<'a, str>,
  days: Cow<'a, BTreeSet<i64>>,
  mode: ComponentMode,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedRegressor<'a> {
  name: Cow<'a, str>,
  mode: ComponentMode,
  mean: f64,
  deviation: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedDamping {
  end: i64,
  half_life_days: f64,
  level: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedPosterior<'a> {
  count: usize,
  draws: Cow<'a, [f64]>,
  #[serde(deserialize_with = "Deserialize::deserialize")]
  diagnostics: Option<Cow<'a, McmcDiagnostics>>,
}

fn read_version<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
  let version = u32::deserialize(deserializer)?;

  if version != VERSION {
    return Err(de::Error::custom(format!(
      "unsupported fitted Prophet format version {version} (expected {VERSION})"
    )));
  }

  Ok(version)
}

impl Serialize for FittedProphet {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    let layout = &self.layout;
    let mut start = 0;
    let seasonalities = layout
      .seasonalities
      .iter()
      .zip(&layout.names)
      .zip(&layout.conditions)
      .map(|((spec, name), condition)| {
        let mode = layout.modes[start];
        start += 2 * spec.fourier_order;

        SavedSeasonality {
          name: name.as_str().into(),
          period_days: spec.period_days,
          fourier_order: spec.fourier_order,
          mode,
          condition: condition.as_deref().map(Cow::Borrowed),
        }
      })
      .collect();

    Snapshot {
      version: VERSION,
      trend: SavedTrend::from(&self.model.trend),
      noise_scale: self.model.noise_scale,
      seasonal_coefficients: self.model.coefficients.as_slice().into(),
      additional_coefficients: self.model.additional_coefficients.as_slice().into(),
      seasonalities,
      holidays: self
        .features
        .holidays
        .iter()
        .map(|column| SavedHoliday {
          name: column.name.as_str().into(),
          days: Cow::Borrowed(&column.days),
          mode: column.mode,
        })
        .collect(),
      regressors: self
        .features
        .regressors
        .iter()
        .map(|column| SavedRegressor {
          name: column.name.as_str().into(),
          mode: column.mode,
          mean: column.mean,
          deviation: column.deviation,
        })
        .collect(),
      damping: self.damping.map(|damping| SavedDamping {
        end: damping.end,
        half_life_days: damping.half_life_days,
        level: damping.level,
      }),
      posterior: self.posterior.as_ref().map(|posterior| SavedPosterior {
        count: posterior.count,
        draws: posterior.draws.as_slice().into(),
        diagnostics: posterior.diagnostics.as_ref().map(Cow::Borrowed),
      }),
    }
    .serialize(serializer)
  }
}

impl<'de> Deserialize<'de> for FittedProphet {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    Snapshot::deserialize(deserializer)?
      .restore()
      .map_err(de::Error::custom)
  }
}

impl Snapshot<'_> {
  fn restore(self) -> Result<FittedProphet, &'static str> {
    let model = Model {
      trend: self.trend.restore()?,
      coefficients: self.seasonal_coefficients.into_owned(),
      additional_coefficients: self.additional_coefficients.into_owned(),
      noise_scale: self.noise_scale,
    };

    if !positive(model.noise_scale)
      || model
        .coefficients
        .iter()
        .chain(&model.additional_coefficients)
        .any(|value| !value.is_finite())
    {
      return Err("invalid noise scale or coefficients");
    }

    let features = Features {
      holidays: self
        .holidays
        .into_iter()
        .map(|column| HolidayColumn {
          name: column.name.into_owned(),
          days: column.days.into_owned(),
          mode: column.mode,
          prior_scale: UNUSED_PRIOR_SCALE,
        })
        .collect(),
      regressors: self
        .regressors
        .into_iter()
        .map(|column| FittedRegressor {
          name: column.name.into_owned(),
          mean: column.mean,
          deviation: column.deviation,
          mode: column.mode,
          prior_scale: UNUSED_PRIOR_SCALE,
        })
        .collect(),
    };
    if features
      .holidays
      .iter()
      .any(|column| validate_name(&column.name).is_err())
      || features.regressors.iter().any(|column| {
        validate_name(&column.name).is_err()
          || !column.mean.is_finite()
          || !positive(column.deviation)
      })
    {
      return Err("invalid holiday or regressor");
    }

    let specs: Vec<_> = self
      .seasonalities
      .iter()
      .map(|seasonality| SeasonalitySpec {
        period_days: seasonality.period_days,
        fourier_order: seasonality.fourier_order,
        prior_scale: UNUSED_PRIOR_SCALE,
      })
      .collect();
    let fourier = parse_seasonalities(&specs).map_err(|_| "invalid seasonality")?;
    let seasonal_count =
      coefficient_count(&fourier).map_err(|_| "invalid seasonal column count")?;
    let additional_count = features.holidays.len() + features.regressors.len();

    if seasonal_count != model.coefficients.len()
      || additional_count != model.additional_coefficients.len()
    {
      return Err("coefficient counts do not match the feature columns");
    }

    // Check counts against actual data before Layout::new expands modes from Fourier orders.
    checked_element_count(seasonal_count + additional_count, 1)
      .map_err(|_| "too many feature columns")?;
    let seasonalities: Vec<_> = self
      .seasonalities
      .into_iter()
      .zip(specs)
      .map(|(seasonality, spec)| ResolvedSeasonality {
        name: seasonality.name.into_owned(),
        condition: seasonality.condition.map(Cow::into_owned),
        mode: seasonality.mode,
        spec,
      })
      .collect();
    if seasonalities.iter().any(|seasonality| {
      (!matches!(seasonality.name.as_str(), "daily" | "weekly" | "yearly")
        && validate_name(&seasonality.name).is_err())
        || seasonality
          .condition
          .as_deref()
          .is_some_and(|name| validate_name(name).is_err())
    }) {
      return Err("invalid seasonality or condition name");
    }

    let layout = Layout::new(&seasonalities, &features).map_err(|_| "invalid feature layout")?;
    if layout.names.iter().collect::<BTreeSet<_>>().len() != layout.names.len() {
      return Err("duplicate component name or noncontiguous holiday columns");
    }

    let additional = layout.view();
    additional
      .validate(additional_count)
      .map_err(|_| "invalid additional feature layout")?;
    validate_component_modes(
      &layout.seasonalities,
      additional,
      &layout.modes,
      seasonal_count,
    )
    .map_err(|_| "inconsistent component modes")?;

    let posterior = self
      .posterior
      .map(|saved| saved.restore(&model.trend, &layout))
      .transpose()?;
    let damping = self
      .damping
      .map(|damping| damping.restore(&model.trend))
      .transpose()?;
    if posterior.is_some() && damping.is_some() {
      return Err("posterior sampling does not support trend damping");
    }

    Ok(FittedProphet {
      model,
      posterior,
      features,
      layout,
      damping,
    })
  }
}

impl<'a> From<&'a Trend> for SavedTrend<'a> {
  fn from(trend: &'a Trend) -> Self {
    match trend {
      Trend::Mixed { trend, scaling } => match trend {
        MixedTrendModel::Linear(trend) => Self::Linear {
          intercept: trend.intercept,
          slope: trend.slope,
          target_offset: scaling.offset,
          target_scale: scaling.scale,
          segments: Segments {
            origin: trend.time_origin,
            scale: trend.time_scale,
            changepoints: trend.changepoint_timestamps.as_slice().into(),
            deltas: trend.deltas.as_slice().into(),
          },
        },
        MixedTrendModel::Flat { level } => Self::Flat {
          level: *level,
          target_offset: scaling.offset,
          target_scale: scaling.scale,
        },
      },
      Trend::Logistic {
        scaling,
        parameters,
        time_origin,
        time_scale,
        changepoints,
      } => Self::Logistic {
        rate: parameters.rate,
        offset: parameters.offset,
        target_scale: scaling.scale,
        implicit_floor: match scaling.floor_policy {
          LogisticFloorPolicy::Implicit(floor) => Some(floor),
          LogisticFloorPolicy::Explicit => None,
        },
        segments: Segments {
          origin: *time_origin,
          scale: *time_scale,
          changepoints: changepoints.as_slice().into(),
          deltas: parameters.deltas.as_slice().into(),
        },
      },
    }
  }
}

impl SavedTrend<'_> {
  fn restore(self) -> Result<Trend, &'static str> {
    let target_scaling = |offset, scale| {
      TargetScaling::parse(ScalingMode::AbsMax.code(), offset, scale)
        .map_err(|_| "invalid target scaling")
    };

    Ok(match self {
      Self::Linear {
        intercept,
        slope,
        target_offset,
        target_scale,
        segments,
      } => {
        let scaling = target_scaling(target_offset, target_scale)?;
        let trend = PiecewiseTrend {
          intercept,
          slope,
          time_origin: segments.origin,
          time_scale: segments.scale,
          changepoint_timestamps: segments.changepoints.into_owned(),
          deltas: segments.deltas.into_owned(),
        };

        trend
          .validate()
          .map_err(|_| "invalid linear trend or changepoints")?;
        scaling
          .restore_trend(intercept)
          .map_err(|_| "invalid linear intercept")?;
        Trend::Mixed {
          trend: MixedTrendModel::Linear(trend),
          scaling,
        }
      }
      Self::Flat {
        level,
        target_offset,
        target_scale,
      } => {
        let scaling = target_scaling(target_offset, target_scale)?;

        scaling
          .restore_trend(level)
          .map_err(|_| "invalid flat level")?;
        Trend::Mixed {
          trend: MixedTrendModel::Flat { level },
          scaling,
        }
      }
      Self::Logistic {
        rate,
        offset,
        target_scale,
        implicit_floor,
        segments,
      } => {
        let scaling = LogisticScaling::parse(
          ScalingMode::AbsMax.code(),
          target_scale,
          f64::from(implicit_floor.is_none()),
          implicit_floor.unwrap_or(0.0),
        )
        .map_err(|_| "invalid logistic scaling or floor")?;
        let parameters = LogisticParameters {
          rate,
          offset,
          deltas: segments.deltas.into_owned(),
        };

        if !parameters.is_valid_for(segments.origin, segments.scale, &segments.changepoints) {
          return Err("invalid logistic trend or changepoints");
        }

        Trend::Logistic {
          scaling,
          parameters,
          time_origin: segments.origin,
          time_scale: segments.scale,
          changepoints: segments.changepoints.into_owned(),
        }
      }
    })
  }
}

impl SavedDamping {
  fn restore(self, trend: &Trend) -> Result<Damping, &'static str> {
    let time_span = match trend {
      Trend::Mixed {
        trend: MixedTrendModel::Linear(linear),
        ..
      } => Some((linear.time_origin, linear.time_scale)),
      Trend::Mixed { .. } => None,
      Trend::Logistic {
        time_origin,
        time_scale,
        ..
      } => Some((*time_origin, *time_scale)),
    };

    if !positive(self.half_life_days)
      || !self.level.is_finite()
      || time_span.is_some_and(|(origin, scale)| self.end as f64 - origin != scale)
    {
      return Err("invalid trend damping");
    }

    Ok(Damping {
      end: self.end,
      half_life_days: self.half_life_days,
      level: self.level,
    })
  }
}

impl SavedPosterior<'_> {
  fn restore(self, trend: &Trend, layout: &Layout) -> Result<Posterior, &'static str> {
    let (posterior, _) = posterior::posterior_trend(trend.simulation(&[], None));
    // The fit applies this limit only when it runs the sampler.
    if self.diagnostics.is_some() && self.draws.len() > MAX_POSTERIOR_CELLS {
      return Err("too many posterior cells");
    }

    PosteriorDraws {
      trend: posterior,
      count: self.count,
      values: &self.draws,
      modes: &layout.modes,
    }
    .validate()
    .map_err(|_| "invalid posterior draw count, shape or values")?;

    if let Some(diagnostics) = &self.diagnostics {
      let chains = diagnostics.step_sizes.len();

      if !(1..=MAX_CHAINS).contains(&chains)
        || !self.count.is_multiple_of(chains)
        || diagnostics.step_sizes.iter().any(|&scale| !positive(scale))
        || !(0.0..=1.0).contains(&diagnostics.mean_accept_stat)
        || diagnostics.divergences > self.count
        || diagnostics.max_depth_hits > self.count
        || diagnostics.warmup_divergences > chains * MAX_WARMUP
      {
        return Err("invalid sampler diagnostics");
      }
    } else if self.count != 1 || matches!(trend, Trend::Logistic { .. }) {
      return Err("missing sampler diagnostics");
    }

    Ok(Posterior {
      count: self.count,
      draws: self.draws.into_owned(),
      diagnostics: self.diagnostics.map(Cow::into_owned),
    })
  }
}

fn positive(value: f64) -> bool {
  value.is_finite() && value > 0.0
}
