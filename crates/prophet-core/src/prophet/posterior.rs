use super::{ComponentInterval, Error, Growth, Intervals, Layout, Model, Sampling};
use crate::additional_features::{FeatureMatrixView, SeasonalityMaskView};
use crate::logistic_mcmc::fit_logistic_mcmc;
use crate::map_uncertainty::{SimulationError, SimulationOptions, SimulationTrend};
use crate::mixed_map::{MixedTrendInput, make_combined_features, parse_seasonalities};
use crate::mixed_mcmc::{
  McmcDiagnostics, McmcError, McmcSettings, changing_trend_draw_width, check_posterior_size,
  draw_width, fit_mixed_mcmc,
};
use crate::piecewise_map::PiecewiseMapError;
use crate::posterior_uncertainty::{
  ComponentColumns, DrawCoefficients, PosteriorDraws, PosteriorRows, PosteriorSimulation,
  PosteriorTrend, checked_component_budget, posterior_component_intervals, simulate_posterior,
};
use crate::stan::nuts::NutsError;
use crate::target_scaling::ScalingMode;

pub(super) struct Fit<'a> {
  pub settings: Sampling,
  pub timestamps: &'a [f64],
  pub values: &'a [f64],
  pub layout: &'a Layout,
  pub masks: SeasonalityMaskView<'a>,
  pub matrix: FeatureMatrixView<'a>,
  pub changepoint_prior_scale: f64,
  pub scaling: ScalingMode,
}

impl Sampling {
  fn sampler_settings(self) -> McmcSettings {
    let draws = self.samples / 2;

    McmcSettings {
      chains: self.chains,
      warmup: self.warmup.unwrap_or(draws),
      draws,
      seed: self.seed,
    }
  }

  pub(super) fn check_settings(self) -> Result<(), Error> {
    self
      .sampler_settings()
      .is_valid()
      .then_some(())
      .ok_or_else(|| McmcError::SamplingLimit.into())
  }

  pub(super) fn check_fit_size(
    self,
    growth: Growth,
    changepoints: &[f64],
    columns: usize,
  ) -> Result<(), Error> {
    let width = match growth {
      Growth::Flat => draw_width(MixedTrendInput::Flat { changepoints }, columns),
      Growth::Linear | Growth::Logistic => changing_trend_draw_width(changepoints.len(), columns),
    }
    .ok_or(McmcError::SamplingLimit)?;

    check_posterior_size(self.sampler_settings(), width).map_err(Error::from)
  }
}

impl Fit<'_> {
  pub(super) fn mixed(
    self,
    trend: MixedTrendInput<'_>,
  ) -> Result<(Model, Option<Posterior>), Error> {
    let sampled = fit_mixed_mcmc(
      self.timestamps,
      self.values,
      trend,
      &self.layout.seasonalities,
      self.masks,
      self.matrix,
      self.layout.view(),
      &self.layout.modes,
      self.changepoint_prior_scale,
      self.scaling,
      self.settings.sampler_settings(),
      None,
    )
    .map_err(Error::from)?;
    let posterior = Posterior {
      count: sampled.draw_count,
      draws: sampled.draws,
      diagnostics: sampled.diagnostics,
    };

    Ok((sampled.mean.into(), Some(posterior)))
  }

  pub(super) fn logistic(
    self,
    capacity: &[f64],
    floor: Option<&[f64]>,
    changepoints: &[f64],
  ) -> Result<(Model, Option<Posterior>), Error> {
    let sampled = fit_logistic_mcmc(
      self.timestamps,
      self.values,
      capacity,
      floor,
      changepoints,
      &self.layout.seasonalities,
      self.masks,
      self.matrix,
      self.layout.view(),
      &self.layout.modes,
      self.changepoint_prior_scale,
      self.scaling,
      self.settings.sampler_settings(),
      None,
    )
    .map_err(Error::from)?;
    let posterior = Posterior {
      count: sampled.draw_count,
      draws: sampled.draws,
      diagnostics: Some(sampled.diagnostics),
    };

    Ok((sampled.mean.into(), Some(posterior)))
  }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Posterior {
  pub(super) count: usize,
  pub(super) draws: Vec<f64>,
  pub(super) diagnostics: Option<McmcDiagnostics>,
}

impl Posterior {
  pub(super) fn intervals(
    &self,
    timestamps: &[f64],
    trend: SimulationTrend<'_>,
    layout: &Layout,
    matrix: FeatureMatrixView<'_>,
    masks: SeasonalityMaskView<'_>,
    options: SimulationOptions,
  ) -> Result<Intervals, Error> {
    checked_component_budget(timestamps.len(), self.count, layout.counts.len())
      .map_err(Error::Intervals)?;

    let (trend, trend_width) = posterior_trend(trend);
    let fourier = parse_seasonalities(&layout.seasonalities).map_err(feature_error)?;
    let features =
      make_combined_features(timestamps, &fourier, masks, matrix).map_err(feature_error)?;
    let simulated = simulate_posterior(
      PosteriorDraws {
        trend,
        count: self.count,
        values: &self.draws,
        modes: &layout.modes,
      },
      PosteriorRows {
        timestamps,
        features: &features,
        offsets: None,
      },
      options,
      false,
    )
    .map_err(Error::Intervals)?;
    let PosteriorSimulation::Intervals(simulated) = simulated else {
      unreachable!("simulation was requested in interval mode");
    };

    let starts: Vec<usize> = layout
      .counts
      .iter()
      .scan(0, |start, count| {
        let offset = *start;
        *start += count;

        Some(offset)
      })
      .collect();
    let ranges = posterior_component_intervals(
      DrawCoefficients {
        count: self.count,
        values: &self.draws,
        trend_width,
        modes: &layout.modes,
      },
      timestamps,
      &features,
      ComponentColumns {
        starts: &starts,
        counts: &layout.counts,
      },
      options.interval_width,
    )
    .map_err(Error::Intervals)?;
    // The kernel starts each row with the additive and multiplicative totals.
    let row_width = (layout.names.len() + 2) * 2;
    let component = |name: &str, index| {
      let bound = |offset| {
        ranges
          .iter()
          .skip(index * 2 + offset)
          .step_by(row_width)
          .copied()
          .collect()
      };

      ComponentInterval {
        name: name.to_owned(),
        lower: bound(0),
        upper: bound(1),
      }
    };
    let components = layout
      .names
      .iter()
      .enumerate()
      .map(|(index, name)| component(name, index + 2))
      .collect();
    let mut intervals = Intervals::from_simulated(simulated, components);
    intervals.additive = Some(component("additive_terms", 0));
    intervals.multiplicative = Some(component("multiplicative_terms", 1));

    Ok(intervals)
  }
}

pub(super) fn posterior_trend(trend: SimulationTrend<'_>) -> (PosteriorTrend<'_>, usize) {
  match trend {
    SimulationTrend::Linear { trend, scaling } => (
      PosteriorTrend::Linear {
        time_origin: trend.time_origin,
        time_scale: trend.time_scale,
        changepoints: &trend.changepoint_timestamps,
        scaling,
      },
      2 + trend.changepoint_timestamps.len(),
    ),
    SimulationTrend::Flat { scaling, .. } => (PosteriorTrend::Flat { scaling }, 1),
    SimulationTrend::Logistic {
      time_origin,
      time_scale,
      changepoints,
      scaling,
      capacities,
      floors,
      ..
    } => (
      PosteriorTrend::Logistic {
        time_origin,
        time_scale,
        changepoints,
        scaling,
        capacities,
        floors,
      },
      2 + changepoints.len(),
    ),
  }
}

fn feature_error(error: PiecewiseMapError) -> Error {
  Error::Intervals(match error {
    PiecewiseMapError::SizeOverflow => SimulationError::ResourceLimit,
    _ => SimulationError::InvalidShape,
  })
}

impl From<McmcError> for Error {
  fn from(error: McmcError) -> Self {
    match error {
      McmcError::Fit(error) => Self::Fit(error),
      _ => Self::Sampling(error),
    }
  }
}

pub(super) fn error_message(error: McmcError) -> &'static str {
  match error {
    McmcError::Fit(_) => "the posterior fit rejected the training data or configuration",
    McmcError::SamplingLimit => {
      "invalid posterior sampling settings or the draw limit was exceeded"
    }
    McmcError::NonFiniteDraw => "a posterior draw could not be restored to observation units",
    McmcError::Sampler(error) => match error {
      NutsError::InvalidConfiguration => "the sampler rejected its configuration",
      NutsError::Objective(_) => "the sampler could not evaluate the posterior density",
      NutsError::InitialDensity => {
        "the posterior density or gradient is not finite at initialization"
      }
      NutsError::ImproperPosterior => "the sampler's step size grew too large",
      NutsError::StepSizeCollapse => "the sampler could not find a small enough step size",
      NutsError::MetricOverflow => "the sampler's metric overflowed during warmup",
    },
  }
}
