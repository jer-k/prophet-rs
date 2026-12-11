//! Seeded scalar-path MAP predictive simulation. No Effect, WASM or global RNG state.

use crate::logistic_map::{LogisticParameters, LogisticPredictionTrend, stable_sigmoid};
use crate::piecewise_linear::PiecewiseTrend;
use crate::quantile::select_quantile;
use crate::simulation_rng::{SamplerError, SimulationRng};
use crate::target_scaling::{LogisticScaling, TargetScaling};

pub(crate) const MAX_ROWS: usize = 250_000;
pub(crate) const MAX_SAMPLES: usize = 50_000;
pub(crate) const MAX_CELLS: usize = 32_000_000;
const MAX_INTERVAL_CELLS: usize = 500_000_000;
const MAX_NEW_EVENTS: usize = 24_000_000;
const MAX_POISSON_STEPS: usize = 2 * MAX_NEW_EVENTS;

#[cfg(test)]
thread_local! {
  pub(crate) static PEAK_EVENT_CAPACITY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Checked linear/flat MAP trend state borrowed for one simulation request.
#[derive(Clone, Copy)]
pub enum SimulationTrend<'a> {
  /// Fitted output-unit linear trend, resolved candidates and train-derived scale.
  Linear {
    trend: &'a PiecewiseTrend,
    scaling: TargetScaling,
  },
  /// Constant output-unit level relative to the target offset.
  Flat { level: f64, scaling: TargetScaling },
  /// Method-specific public trend with explicit row capacities and floor policy.
  Logistic {
    parameters: &'a LogisticParameters,
    scaling: LogisticScaling,
    capacities: &'a [f64],
    floors: Option<&'a [f64]>,
    time_origin: f64,
    time_scale: f64,
    changepoints: &'a [f64],
  },
}

/// Complete fixed inputs for one batch; each slice has the same row count.
#[derive(Clone, Copy)]
pub struct SimulationRows<'a> {
  pub timestamps: &'a [f64],
  pub additive: &'a [f64],
  pub multiplicative: &'a [f64],
  /// Changes to some rows' additive and multiplicative terms that differ per sample.
  pub offsets: Option<SampleOffsets<'a>>,
  /// Optional decay of trend draws toward a fixed level before adding observation noise.
  pub damping: Option<TrendDamping<'a>>,
}

#[derive(Clone, Copy)]
pub struct TrendDamping<'a> {
  /// The trend in output units at the end of training.
  pub level: f64,
  /// One factor in [0, 1] per row. A factor of one preserves the original trend.
  pub decay: &'a [f64],
}

impl TrendDamping<'_> {
  pub(crate) fn apply(self, row: usize, trend: f64, bounds: Option<(f64, f64)>) -> f64 {
    let factor = self.decay[row];

    if factor == 1.0 {
      return trend;
    }

    let level = bounds.map_or(self.level, |bounds| within(self.level, bounds));
    let trend = (trend - level) * factor + level;

    bounds.map_or(trend, |bounds| within(trend, bounds))
  }
}

/// Clamps `value` to `[floor, capacity]` like `f64::clamp`, keeping NaN, without its panic.
///
/// Callers validate the bounds already. Avoiding `f64::clamp`'s assertion keeps float
/// formatting out of WebAssembly builds, about 11 kB gzipped.
fn within(value: f64, (floor, capacity): (f64, f64)) -> f64 {
  if value < floor {
    floor
  } else if value > capacity {
    capacity
  } else {
    value
  }
}

/// Per-sample changes to the fixed terms of some rows, such as a forecast regressor's draws.
///
/// `rows` holds strictly increasing row indexes. `additive` and `multiplicative` hold one value
/// per listed row and sample, row-major. They draw nothing, so the same seed gives the same
/// trend paths and observation errors with or without them.
#[derive(Clone, Copy)]
pub struct SampleOffsets<'a> {
  pub rows: &'a [usize],
  pub additive: &'a [f64],
  pub multiplicative: &'a [f64],
}

impl<'a> SampleOffsets<'a> {
  pub(crate) fn for_row(self, row: usize, samples: usize) -> Option<(&'a [f64], &'a [f64])> {
    let start = self.rows.binary_search(&row).ok()? * samples;

    Some((
      &self.additive[start..start + samples],
      &self.multiplicative[start..start + samples],
    ))
  }
}

/// Explicit local simulation options; `seed` zero and `samples` one are valid.
#[derive(Clone, Copy)]
pub struct SimulationOptions {
  pub seed: u32,
  pub samples: usize,
  pub interval_width: f64,
}

/// Newly owned row-major predictive trend and observation draws.
pub struct PredictiveSamples {
  pub rows: usize,
  pub samples: usize,
  pub trend: Vec<f64>,
  pub value: Vec<f64>,
}

/// Newly owned row-major interval values `[trend_low, trend_high, value_low, value_high]`.
pub struct PredictiveIntervals {
  pub rows: usize,
  pub values: Vec<f64>,
}

/// Expected invalid input, bounded resource or numerical failure; never partial success.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SimulationError {
  InvalidShape,
  InvalidOptions,
  InvalidModel,
  ResourceLimit,
  NonFiniteResult { row: usize, sample: usize },
}

pub fn checked_cells(rows: usize, samples: usize) -> Result<usize, SimulationError> {
  checked_interval_budget(rows, samples)?;
  checked_sample_cells(rows, samples)
}

pub(crate) fn checked_sample_cells(rows: usize, samples: usize) -> Result<usize, SimulationError> {
  rows
    .checked_mul(samples)
    .filter(|&cells| cells <= MAX_CELLS)
    .ok_or(SimulationError::ResourceLimit)
}

pub fn checked_interval_budget(rows: usize, samples: usize) -> Result<(), SimulationError> {
  if samples > MAX_SAMPLES {
    return Err(SimulationError::ResourceLimit);
  }

  checked_interval_work(rows, samples)
}

/// Bound the total simulation work.
pub(crate) fn checked_interval_work(rows: usize, samples: usize) -> Result<(), SimulationError> {
  if samples == 0 {
    return Err(SimulationError::InvalidOptions);
  }

  if rows > MAX_ROWS
    || rows
      .checked_mul(samples)
      .is_none_or(|cells| cells > MAX_INTERVAL_CELLS)
  {
    return Err(SimulationError::ResourceLimit);
  }

  Ok(())
}

fn finite_scaling(scaling: TargetScaling) -> bool {
  scaling.offset.is_finite() && scaling.scale.is_finite() && scaling.scale > 0.0
}

#[derive(Clone, Copy)]
struct PathEvent {
  time: f64,
  slope: f64,
  shift: f64,
}

fn future_shift(time: f64, events: &[PathEvent]) -> f64 {
  events
    .iter()
    .take_while(|event| time > event.time)
    .map(|event| event.slope * (time - event.time))
    .sum()
}

pub(crate) fn sampler_failure(error: SamplerError, sample: usize) -> SimulationError {
  match error {
    SamplerError::Exhausted => SimulationError::ResourceLimit,
    SamplerError::NonFinite => SimulationError::NonFiniteResult { row: 0, sample },
  }
}

pub(crate) fn zeroed(length: usize) -> Result<Vec<f64>, SimulationError> {
  let mut values = Vec::new();
  values
    .try_reserve_exact(length)
    .map_err(|_| SimulationError::ResourceLimit)?;
  values.resize(length, 0.0);

  Ok(values)
}

/// Validated rows, fixed per-row trends and the future changepoint process of one request.
struct PreparedSimulation<'a> {
  model: SimulationTrend<'a>,
  noise_scale: f64,
  rows: SimulationRows<'a>,
  baseline: Vec<f64>,
  horizon: f64,
  rate: f64,
  delta_scale: f64,
}

/// Validate model, dimensions and deterministic row values before any RNG or allocation.
fn prepare<'a>(
  model: SimulationTrend<'a>,
  noise_scale: f64,
  rows: SimulationRows<'a>,
  options: SimulationOptions,
  budget: fn(usize, usize) -> Result<(), SimulationError>,
) -> Result<PreparedSimulation<'a>, SimulationError> {
  let count = rows.timestamps.len();

  if rows.additive.len() != count || rows.multiplicative.len() != count {
    return Err(SimulationError::InvalidShape);
  }

  if rows.damping.is_some_and(|damping| {
    !damping.level.is_finite()
      || damping.decay.len() != count
      || damping
        .decay
        .iter()
        .any(|factor| !(0.0..=1.0).contains(factor))
  }) {
    return Err(SimulationError::InvalidShape);
  }

  if !options.interval_width.is_finite()
    || options.interval_width <= 0.0
    || options.interval_width >= 1.0
  {
    return Err(SimulationError::InvalidOptions);
  }

  budget(count, options.samples)?;

  if let Some(offsets) = rows.offsets {
    // Offsets are held in full, so they are bounded like sample output.
    let cells = checked_cells(offsets.rows.len(), options.samples)?;

    if offsets.additive.len() != cells
      || offsets.multiplicative.len() != cells
      || offsets
        .rows
        .iter()
        .enumerate()
        .any(|(index, &row)| row >= count || (index > 0 && row <= offsets.rows[index - 1]))
      || offsets
        .additive
        .iter()
        .chain(offsets.multiplicative)
        .any(|value| !value.is_finite())
    {
      return Err(SimulationError::InvalidShape);
    }
  }

  if !noise_scale.is_finite() || noise_scale <= 0.0 {
    return Err(SimulationError::InvalidModel);
  }

  match model {
    SimulationTrend::Linear { trend, scaling } => {
      trend
        .validate()
        .map_err(|_| SimulationError::InvalidModel)?;
      if !finite_scaling(scaling) {
        return Err(SimulationError::InvalidModel);
      }
    }
    SimulationTrend::Flat { level, scaling } => {
      if !level.is_finite() || !finite_scaling(scaling) {
        return Err(SimulationError::InvalidModel);
      }
    }
    SimulationTrend::Logistic {
      parameters,
      scaling,
      capacities,
      floors,
      time_origin,
      time_scale,
      changepoints,
      ..
    } => {
      if !scaling.scale.is_finite()
        || scaling.scale <= 0.0
        || !parameters.is_valid_for(time_origin, time_scale, changepoints)
        || capacities.len() != count
        || floors.is_some_and(|values| values.len() != count)
      {
        return Err(SimulationError::InvalidModel);
      }
    }
  }

  let logistic_trend = match model {
    SimulationTrend::Logistic {
      parameters,
      time_origin,
      time_scale,
      changepoints,
      ..
    } => Some(LogisticPredictionTrend::new(
      parameters,
      time_origin,
      time_scale,
      changepoints,
    )),
    _ => None,
  };

  let mut baseline = Vec::new();
  baseline
    .try_reserve_exact(count)
    .map_err(|_| SimulationError::ResourceLimit)?;
  let mut horizon: f64 = 0.0;

  for (row, &timestamp) in rows.timestamps.iter().enumerate() {
    if !timestamp.is_finite()
      || !rows.additive[row].is_finite()
      || !rows.multiplicative[row].is_finite()
    {
      return Err(SimulationError::InvalidShape);
    }

    let relative = match model {
      SimulationTrend::Linear { trend, .. } => {
        let t = (timestamp - trend.time_origin) / trend.time_scale;
        horizon = horizon.max(t - 1.0);
        trend
          .evaluate(timestamp, row)
          .map_err(|_| SimulationError::NonFiniteResult { row, sample: 0 })?
      }
      SimulationTrend::Flat { level, .. } => level,
      SimulationTrend::Logistic {
        scaling,
        capacities,
        floors,
        time_origin,
        time_scale,
        ..
      } => {
        let floor = scaling
          .row_floor(floors, row)
          .map_err(|_| SimulationError::InvalidModel)?;
        if !capacities[row].is_finite() || capacities[row] <= floor {
          return Err(SimulationError::InvalidShape);
        }
        let t = (timestamp - time_origin) / time_scale;
        horizon = horizon.max(t - 1.0);
        logistic_trend
          .as_ref()
          .ok_or(SimulationError::InvalidModel)?
          .eta(t)
          .map_err(|_| SimulationError::NonFiniteResult { row, sample: 0 })?
      }
    };
    let fixed = match model {
      SimulationTrend::Linear { scaling, .. } | SimulationTrend::Flat { scaling, .. } => scaling
        .restore_trend(relative)
        .map_err(|_| SimulationError::NonFiniteResult { row, sample: 0 })?,
      SimulationTrend::Logistic { .. } => relative,
    };
    baseline.push(fixed);
  }

  let (rate, delta_scale) = match model {
    SimulationTrend::Linear { trend, scaling } if horizon > 0.0 => {
      let sum: f64 = trend
        .deltas
        .iter()
        .map(|delta| (delta / scaling.scale).abs())
        .sum();
      let mean = if trend.deltas.is_empty() {
        0.0
      } else {
        sum / trend.deltas.len() as f64
      };
      let scale = mean + 1e-8;

      if !scale.is_finite() || scale <= 0.0 {
        return Err(SimulationError::InvalidModel);
      }

      (trend.deltas.len() as f64, scale)
    }
    SimulationTrend::Logistic { parameters, .. } if horizon > 0.0 => {
      let mean = if parameters.deltas.is_empty() {
        0.0
      } else {
        parameters
          .deltas
          .iter()
          .map(|delta| delta.abs())
          .sum::<f64>()
          / parameters.deltas.len() as f64
      };
      let scale = mean + 1e-8;
      if !scale.is_finite() || scale <= 0.0 {
        return Err(SimulationError::InvalidModel);
      }
      (parameters.deltas.len() as f64, scale)
    }
    _ => (0.0, 0.0),
  };

  Ok(PreparedSimulation {
    model,
    noise_scale,
    rows,
    baseline,
    horizon,
    rate,
    delta_scale,
  })
}

/// Each sample's sorted future slope changes and the RNG state that starts its row noise.
pub(crate) struct SamplePaths {
  events: Vec<PathEvent>,
  offsets: Vec<usize>,
  noise: Vec<SimulationRng>,
  cumulative: bool,
}

/// Every sample's future changes, borrowed apart from the noise streams.
#[derive(Clone, Copy)]
pub(crate) struct SampleEvents<'a> {
  events: &'a [PathEvent],
  offsets: &'a [usize],
  cumulative: bool,
}

impl SampleEvents<'_> {
  pub(crate) fn shift(self, sample: usize, time: f64) -> f64 {
    let events = &self.events[self.offsets[sample]..self.offsets[sample + 1]];

    path_shift(time, events, self.cumulative)
  }
}

fn path_shift(time: f64, events: &[PathEvent], cumulative: bool) -> f64 {
  if time <= 1.0 {
    return 0.0;
  }

  if cumulative {
    let active = events.partition_point(|event| time > event.time);

    events[..active]
      .last()
      .map_or(0.0, |event| event.shift + event.slope * (time - event.time))
  } else {
    future_shift(time, events)
  }
}

#[derive(Clone, Copy)]
pub(crate) struct SamplePath<'a> {
  events: &'a [PathEvent],
  cumulative: bool,
}

impl SamplePath<'_> {
  pub(crate) fn shift(self, time: f64) -> f64 {
    path_shift(time, self.events, self.cumulative)
  }
}

impl SamplePaths {
  /// Each sample's future changes beside its mutable noise stream.
  pub(crate) fn split(&mut self) -> (SampleEvents<'_>, &mut [SimulationRng]) {
    (
      SampleEvents {
        events: &self.events,
        offsets: &self.offsets,
        cumulative: self.cumulative,
      },
      self.noise.as_mut_slice(),
    )
  }
}

/// The future changepoint process every sample draws from.
#[derive(Clone, Copy)]
pub(crate) struct PathProcess {
  pub(crate) rows: usize,
  pub(crate) horizon: f64,
  /// Expected changes per unit of time; zero draws none.
  pub(crate) rate: f64,
}

/// The RNG and common work limits for a request, independent of how paths are stored.
pub(crate) struct PathSampler {
  process: PathProcess,
  rng: SimulationRng,
  expected: f64,
  cumulative: bool,
  remaining_events: usize,
  remaining_steps: usize,
}

pub(crate) struct IntervalStorage {
  pub(crate) all_paths: usize,
  pub(crate) one_path: Option<usize>,
}

impl IntervalStorage {
  pub(crate) fn prefer_one_path(&self) -> bool {
    self.one_path.is_some_and(|bytes| bytes < self.all_paths)
  }
}

impl PathSampler {
  pub(crate) fn new(
    process: PathProcess,
    options: SimulationOptions,
    samples: usize,
  ) -> Result<Self, SimulationError> {
    let expected = if process.rate > 0.0 {
      process.rate * process.horizon
    } else {
      0.0
    };

    if !expected.is_finite() || expected * samples as f64 > MAX_NEW_EVENTS as f64 {
      return Err(SimulationError::ResourceLimit);
    }

    // Preserve the original addition order within the old interval limits.
    let cumulative = process.rows > 10_000
      || options.samples > 2_048
      || process.horizon > 20.0
      || expected > 256.0;

    Ok(Self {
      process,
      rng: SimulationRng::new(options.seed),
      expected,
      cumulative,
      remaining_events: MAX_NEW_EVENTS,
      remaining_steps: MAX_POISSON_STEPS,
    })
  }

  fn event_capacity(&self, samples: usize) -> usize {
    let mean = self.expected * samples as f64;

    // Leave room for variation in the sum of the Poisson counts.
    ((mean + 6.0 * mean.sqrt()).ceil() as usize).min(MAX_NEW_EVENTS)
  }

  pub(crate) fn interval_storage(
    &self,
    samples: usize,
    one_path_row_bytes: usize,
    all_paths_terms_bytes: usize,
  ) -> IntervalStorage {
    let rows = self.process.rows;
    let draw_bytes = 2 * size_of::<f64>();
    let event_bytes = size_of::<PathEvent>();

    // Both routes own the same output and share model preparation.
    let all_paths = self.event_capacity(samples) * event_bytes
      + samples * (size_of::<SimulationRng>() + draw_bytes)
      + (samples + 1) * size_of::<usize>()
      + all_paths_terms_bytes;
    let one_path = checked_sample_cells(rows, samples).ok().map(|cells| {
      self.event_capacity(1) * event_bytes + rows * one_path_row_bytes + cells * draw_bytes
    });

    IntervalStorage {
      all_paths,
      one_path,
    }
  }

  fn draw(
    &mut self,
    events: &mut Vec<PathEvent>,
    sample: usize,
    delta_scale: impl FnOnce() -> f64,
  ) -> Result<(), SimulationError> {
    if self.process.rate <= 0.0 {
      return Ok(());
    }

    let changes = self
      .rng
      .poisson(self.expected, &mut self.remaining_steps)
      .map_err(|error| sampler_failure(error, sample))?;
    self.remaining_events = self
      .remaining_events
      .checked_sub(changes)
      .ok_or(SimulationError::ResourceLimit)?;
    let start = events.len();

    let required = start + changes;
    if required > events.capacity() {
      // A small amount of slack avoids repeated copies after an unusually large draw.
      let capacity = (events.capacity() + events.capacity().div_ceil(64))
        .max(required)
        .min(MAX_NEW_EVENTS);
      events
        .try_reserve_exact(capacity - start)
        .map_err(|_| SimulationError::ResourceLimit)?;
    }

    #[cfg(test)]
    PEAK_EVENT_CAPACITY.with(|peak| peak.set(peak.get().max(events.capacity())));

    for _ in 0..changes {
      events.push(PathEvent {
        time: 1.0 + self.process.horizon * self.rng.uniform(),
        slope: 0.0,
        shift: 0.0,
      });
    }
    events[start..].sort_unstable_by(|left, right| left.time.total_cmp(&right.time));

    let scale = delta_scale();
    let mut prev = PathEvent {
      time: 1.0,
      slope: 0.0,
      shift: 0.0,
    };

    for event in &mut events[start..] {
      event.slope = self.rng.laplace(scale);

      if self.cumulative {
        event.shift = prev.shift + prev.slope * (event.time - prev.time);
        event.slope += prev.slope;
        prev = *event;
      }
    }

    Ok(())
  }
}

/// Draw each sample's changes, then save its RNG state before skipping its row noise.
/// This lets both MAP and posterior simulations emit rows in order.
pub(crate) fn draw_sample_paths(
  mut sampler: PathSampler,
  samples: usize,
  delta_scale: impl Fn(usize) -> f64,
) -> Result<SamplePaths, SimulationError> {
  let mut events = Vec::new();
  let mut offsets = Vec::new();
  let mut noise = Vec::new();

  events
    .try_reserve_exact(sampler.event_capacity(samples))
    .map_err(|_| SimulationError::ResourceLimit)?;
  offsets
    .try_reserve_exact(samples + 1)
    .map_err(|_| SimulationError::ResourceLimit)?;
  noise
    .try_reserve_exact(samples)
    .map_err(|_| SimulationError::ResourceLimit)?;
  offsets.push(0);

  for sample in 0..samples {
    sampler.draw(&mut events, sample, || delta_scale(sample))?;

    offsets.push(events.len());
    noise.push(sampler.rng.clone());
    sampler.rng.discard(2 * sampler.process.rows);
  }

  Ok(SamplePaths {
    events,
    offsets,
    noise,
    cumulative: sampler.cumulative,
  })
}

impl PreparedSimulation<'_> {
  fn sampler(&self, options: SimulationOptions) -> Result<PathSampler, SimulationError> {
    PathSampler::new(
      PathProcess {
        rows: self.rows.timestamps.len(),
        horizon: self.horizon,
        rate: self.rate,
      },
      options,
      options.samples,
    )
  }
}

struct PreparedRow<'a> {
  time: f64,
  floor: f64,
  offsets: Option<(&'a [f64], &'a [f64])>,
}

impl<'a> PreparedRow<'a> {
  fn new(
    prepared: &PreparedSimulation<'a>,
    row: usize,
    samples: usize,
  ) -> Result<Self, SimulationError> {
    let rows = prepared.rows;
    let timestamp = rows.timestamps[row];
    let time = match prepared.model {
      SimulationTrend::Linear { trend, .. } => (timestamp - trend.time_origin) / trend.time_scale,
      SimulationTrend::Flat { .. } => 0.0,
      SimulationTrend::Logistic {
        time_origin,
        time_scale,
        ..
      } => (timestamp - time_origin) / time_scale,
    };
    let floor = match prepared.model {
      SimulationTrend::Logistic {
        scaling, floors, ..
      } => scaling
        .row_floor(floors, row)
        .map_err(|_| SimulationError::InvalidModel)?,
      _ => 0.0,
    };
    let offsets = rows
      .offsets
      .and_then(|offsets| offsets.for_row(row, samples));

    Ok(Self {
      time,
      floor,
      offsets,
    })
  }

  #[inline(always)]
  fn draw(
    &self,
    prepared: &PreparedSimulation<'a>,
    row: usize,
    sample: usize,
    shift: f64,
    noise: f64,
  ) -> Result<(f64, f64), SimulationError> {
    let rows = prepared.rows;
    let fixed = prepared.baseline[row];
    let (trend, bounds) = match prepared.model {
      SimulationTrend::Linear { scaling, .. } => (fixed + scaling.scale * shift, None),
      SimulationTrend::Flat { .. } => (fixed, None),
      SimulationTrend::Logistic { capacities, .. } => {
        let capacity = capacities[row];
        let trend = self.floor + (capacity - self.floor) * stable_sigmoid(fixed + shift);

        (trend, Some((self.floor, capacity)))
      }
    };
    let trend = rows
      .damping
      .map_or(trend, |damping| damping.apply(row, trend, bounds));
    let (additive, multiplicative) = match self.offsets {
      Some((additive, multiplicative)) => (
        rows.additive[row] + additive[sample],
        rows.multiplicative[row] + multiplicative[sample],
      ),
      None => (rows.additive[row], rows.multiplicative[row]),
    };
    let value = trend * (1.0 + multiplicative) + additive + prepared.noise_scale * noise;

    if !trend.is_finite() || !value.is_finite() {
      return Err(SimulationError::NonFiniteResult { row, sample });
    }

    Ok((trend, value))
  }
}

/// Fill one row's trend and observation draws for every sample, advancing each noise stream.
fn draw_row(
  prepared: &PreparedSimulation<'_>,
  paths: &mut SamplePaths,
  row: usize,
  trend_draws: &mut [f64],
  value_draws: &mut [f64],
) -> Result<(), SimulationError> {
  let row_input = PreparedRow::new(prepared, row, paths.noise.len())?;
  let (events, noise) = paths.split();

  for (sample, noise) in noise.iter_mut().enumerate() {
    let shift = events.shift(sample, row_input.time);
    let (trend, value) = row_input.draw(prepared, row, sample, shift, noise.normal())?;

    trend_draws[sample] = trend;
    value_draws[sample] = value;
  }

  Ok(())
}

/// Draw one shared future trend path per sample and independent row observation errors.
pub fn simulate_map(
  model: SimulationTrend<'_>,
  noise_scale: f64,
  rows: SimulationRows<'_>,
  options: SimulationOptions,
) -> Result<PredictiveSamples, SimulationError> {
  let prepared = prepare(model, noise_scale, rows, options, |rows, samples| {
    checked_cells(rows, samples).map(|_| ())
  })?;
  let count = rows.timestamps.len();
  let cells = count * options.samples;
  let mut paths = draw_sample_paths(prepared.sampler(options)?, options.samples, |_| {
    prepared.delta_scale
  })?;
  let mut trend_draws = zeroed(cells)?;
  let mut value_draws = zeroed(cells)?;

  for row in 0..count {
    let draws = row * options.samples..(row + 1) * options.samples;
    draw_row(
      &prepared,
      &mut paths,
      row,
      &mut trend_draws[draws.clone()],
      &mut value_draws[draws],
    )?;
  }

  Ok(PredictiveSamples {
    rows: count,
    samples: options.samples,
    trend: trend_draws,
    value: value_draws,
  })
}

pub use simulate_map as simulate_linear_flat;

/// Keep only the current path and store every row draw for reduction.
pub(crate) fn draw_one_path_at_a_time(
  mut sampler: PathSampler,
  samples: usize,
  width: f64,
  delta_scale: impl Fn(usize) -> f64,
  mut draw: impl FnMut(usize, usize, SamplePath<'_>, f64) -> Result<(f64, f64), SimulationError>,
) -> Result<PredictiveIntervals, SimulationError> {
  let count = sampler.process.rows;
  let cells = checked_sample_cells(count, samples)?;
  let mut trend_draws = zeroed(cells)?;
  let mut value_draws = zeroed(cells)?;
  let mut events = Vec::new();
  let mut first_failure = None;

  events
    .try_reserve_exact(sampler.event_capacity(1))
    .map_err(|_| SimulationError::ResourceLimit)?;

  for sample in 0..samples {
    events.clear();
    sampler.draw(&mut events, sample, || delta_scale(sample))?;
    let path = SamplePath {
      events: &events,
      cumulative: sampler.cumulative,
    };

    for row in 0..count {
      match draw(row, sample, path, sampler.rng.normal()) {
        Ok((trend, value)) => {
          let index = row * samples + sample;
          trend_draws[index] = trend;
          value_draws[index] = value;
        }
        Err(error) => {
          // Row preparation can fail at a later draw but precedes sampling that row.
          let failed_sample = match error {
            SimulationError::NonFiniteResult { sample, .. } => sample,
            _ => 0,
          };
          if first_failure.is_none_or(|(first, _)| (row, failed_sample) < first) {
            first_failure = Some(((row, failed_sample), error));
          }
        }
      }
    }
  }

  let mut values = Vec::new();
  values
    .try_reserve_exact(count * 4)
    .map_err(|_| SimulationError::ResourceLimit)?;

  for row in 0..count {
    if let Some(((failed_row, _), error)) = first_failure
      && row == failed_row
    {
      return Err(error);
    }

    let cells = row * samples..(row + 1) * samples;
    append_row_intervals(
      &mut values,
      &mut trend_draws[cells.clone()],
      &mut value_draws[cells],
      width,
      row,
    )?;
  }

  Ok(PredictiveIntervals {
    rows: count,
    values,
  })
}

/// Reduce the same draws as `simulate_map` to intervals.
/// Store draws one row or one path at a time according to the estimated memory cost.
pub fn simulate_intervals(
  model: SimulationTrend<'_>,
  noise_scale: f64,
  rows: SimulationRows<'_>,
  options: SimulationOptions,
) -> Result<PredictiveIntervals, SimulationError> {
  let prepared = prepare(model, noise_scale, rows, options, checked_interval_budget)?;
  let count = rows.timestamps.len();
  let sampler = prepared.sampler(options)?;
  let storage = sampler.interval_storage(options.samples, size_of::<PreparedRow<'_>>(), 0);

  if storage.prefer_one_path() {
    let mut inputs = Vec::new();
    inputs
      .try_reserve_exact(count)
      .map_err(|_| SimulationError::ResourceLimit)?;

    for row in 0..count {
      inputs.push(PreparedRow::new(&prepared, row, options.samples)?);
    }

    return draw_one_path_at_a_time(
      sampler,
      options.samples,
      options.interval_width,
      |_| prepared.delta_scale,
      |row, sample, path, noise| {
        let input = &inputs[row];
        input.draw(&prepared, row, sample, path.shift(input.time), noise)
      },
    );
  }

  let mut paths = draw_sample_paths(sampler, options.samples, |_| prepared.delta_scale)?;
  let mut trend_draws = zeroed(options.samples)?;
  let mut value_draws = zeroed(options.samples)?;
  let mut values = Vec::new();

  values
    .try_reserve_exact(count * 4)
    .map_err(|_| SimulationError::ResourceLimit)?;

  for row in 0..count {
    draw_row(
      &prepared,
      &mut paths,
      row,
      &mut trend_draws,
      &mut value_draws,
    )?;

    append_row_intervals(
      &mut values,
      &mut trend_draws,
      &mut value_draws,
      options.interval_width,
      row,
    )?;
  }

  Ok(PredictiveIntervals {
    rows: count,
    values,
  })
}

pub(crate) fn append_row_intervals(
  values: &mut Vec<f64>,
  trend: &mut [f64],
  observations: &mut [f64],
  width: f64,
  row: usize,
) -> Result<(), SimulationError> {
  for draws in [trend, observations] {
    let (lower, upper) = row_interval(draws, width, row)?;
    values.extend([lower, upper]);
  }

  Ok(())
}

/// Return equal-tailed bounds, using the row as scratch space.
pub(crate) fn row_interval(
  draws: &mut [f64],
  width: f64,
  row: usize,
) -> Result<(f64, f64), SimulationError> {
  if draws.iter().any(|value| !value.is_finite()) {
    return Err(SimulationError::NonFiniteResult { row, sample: 0 });
  }

  let lower = select_quantile(draws, (1.0 - width) / 2.0);
  let upper = select_quantile(draws, (1.0 + width) / 2.0);

  if !lower.is_finite() || !upper.is_finite() || lower > upper {
    return Err(SimulationError::NonFiniteResult { row, sample: 0 });
  }

  Ok((lower, upper))
}

/// Reduce already-generated samples without mutating their column identity.
pub fn reduce_intervals(
  samples: &PredictiveSamples,
  width: f64,
) -> Result<PredictiveIntervals, SimulationError> {
  if !width.is_finite() || width <= 0.0 || width >= 1.0 {
    return Err(SimulationError::InvalidOptions);
  }

  let cells = checked_cells(samples.rows, samples.samples)?;
  if samples.trend.len() != cells || samples.value.len() != cells {
    return Err(SimulationError::InvalidShape);
  }

  let length = samples
    .rows
    .checked_mul(4)
    .ok_or(SimulationError::ResourceLimit)?;
  let mut values = Vec::new();
  let mut sorted = Vec::new();
  values
    .try_reserve_exact(length)
    .map_err(|_| SimulationError::ResourceLimit)?;
  sorted
    .try_reserve_exact(samples.samples)
    .map_err(|_| SimulationError::ResourceLimit)?;

  for row in 0..samples.rows {
    for source in [&samples.trend, &samples.value] {
      let start = row * samples.samples;
      sorted.clear();
      sorted.extend_from_slice(&source[start..start + samples.samples]);

      let (lower, upper) = row_interval(&mut sorted, width, row)?;
      values.push(lower);
      values.push(upper);
    }
  }

  Ok(PredictiveIntervals {
    rows: samples.rows,
    values,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::target_scaling::ScalingMode;

  const SCALING: TargetScaling = TargetScaling {
    mode: ScalingMode::AbsMax,
    offset: 10.0,
    scale: 2.0,
  };
  const OPTIONS: SimulationOptions = SimulationOptions {
    seed: 42,
    samples: 128,
    interval_width: 0.8,
  };

  fn rows<'a>(
    timestamps: &'a [f64],
    additive: &'a [f64],
    multiplicative: &'a [f64],
  ) -> SimulationRows<'a> {
    SimulationRows {
      timestamps,
      additive,
      multiplicative,
      offsets: None,
      damping: None,
    }
  }

  fn linear(deltas: Vec<f64>) -> PiecewiseTrend {
    PiecewiseTrend {
      intercept: 2.0,
      slope: 4.0,
      time_origin: 0.0,
      time_scale: 10.0,
      changepoint_timestamps: if deltas.is_empty() { vec![] } else { vec![5.0] },
      deltas,
    }
  }

  #[test]
  fn flat_and_empty_point_paths_are_fixed_but_observation_errors_differ() {
    let input = rows(&[10.0, 20.0, 20.0, 5.0], &[1.0; 4], &[0.0; 4]);
    let flat = simulate_linear_flat(
      SimulationTrend::Flat {
        level: 3.0,
        scaling: SCALING,
      },
      0.2,
      input,
      OPTIONS,
    )
    .unwrap();
    assert!(flat.trend.iter().all(|value| *value == 13.0));
    assert_ne!(flat.value[0], flat.value[OPTIONS.samples]);

    let empty = linear(vec![]);
    let draws = simulate_linear_flat(
      SimulationTrend::Linear {
        trend: &empty,
        scaling: SCALING,
      },
      0.2,
      rows(&[20.0, 20.0], &[0.0; 2], &[-1.0; 2]),
      OPTIONS,
    )
    .unwrap();
    assert_eq!(draws.trend[0], draws.trend[OPTIONS.samples]);
    assert_ne!(draws.value[0], draws.value[OPTIONS.samples]);
  }

  #[test]
  fn historical_only_and_zero_delta_candidates_preserve_distinct_event_policies() {
    let historical = linear(vec![0.5]);
    let history = simulate_map(
      SimulationTrend::Linear {
        trend: &historical,
        scaling: SCALING,
      },
      0.2,
      rows(&[5.0, 10.0, 5.0], &[0.0; 3], &[0.0; 3]),
      OPTIONS,
    )
    .unwrap();

    for row in 0..3 {
      let draws = &history.trend[row * OPTIONS.samples..(row + 1) * OPTIONS.samples];
      assert!(draws.iter().all(|value| *value == draws[0]));
    }
    assert_eq!(history.trend[0], history.trend[2 * OPTIONS.samples]);
    assert_ne!(history.value[0], history.value[2 * OPTIONS.samples]);

    let no_candidates = linear(vec![]);
    let resolved_zero = linear(vec![0.0]);
    let historical_value = SCALING.offset + resolved_zero.evaluate(20.0, 0).unwrap();
    let fixed = simulate_map(
      SimulationTrend::Linear {
        trend: &no_candidates,
        scaling: SCALING,
      },
      0.2,
      rows(&[20.0], &[0.0], &[0.0]),
      OPTIONS,
    )
    .unwrap();
    let tiny_changes = simulate_map(
      SimulationTrend::Linear {
        trend: &resolved_zero,
        scaling: SCALING,
      },
      0.2,
      rows(&[20.0], &[0.0], &[0.0]),
      OPTIONS,
    )
    .unwrap();

    assert!(fixed.trend.iter().all(|value| *value == historical_value));
    assert!(
      tiny_changes
        .trend
        .iter()
        .any(|value| *value != historical_value)
    );
    assert!(
      tiny_changes
        .trend
        .iter()
        .all(|value| (*value - historical_value).abs() < 1e-6)
    );
  }

  #[test]
  fn logistic_draws_share_a_continuous_logit_path_across_different_row_bounds() {
    let parameters = LogisticParameters {
      rate: 1.0,
      offset: 0.5,
      deltas: vec![0.2],
    };
    let scaling = LogisticScaling::parse(0.0, 10.0, 1.0, 0.0).unwrap();
    let capacities = [10.0, 20.0, 10.0];
    let floors = [0.0, 2.0, 0.0];
    let model = SimulationTrend::Logistic {
      parameters: &parameters,
      scaling,
      capacities: &capacities,
      floors: Some(&floors),
      time_origin: 0.0,
      time_scale: 10.0,
      changepoints: &[5.0],
    };
    let draws = simulate_map(
      model,
      0.2,
      rows(&[20.0, 20.0, 5.0], &[0.0; 3], &[0.0; 3]),
      OPTIONS,
    )
    .unwrap();

    for sample in 0..OPTIONS.samples {
      let first = draws.trend[sample] / 10.0;
      let second = (draws.trend[OPTIONS.samples + sample] - 2.0) / 18.0;
      assert!((first - second).abs() < 1e-14);
      assert!(first > 0.0 && first < 1.0);
      assert_eq!(draws.trend[2 * OPTIONS.samples + sample], 5.0);
    }
    assert_ne!(draws.value[0], draws.value[OPTIONS.samples]);
  }

  #[test]
  fn logistic_rate_crossings_stay_bounded_and_zero_post_change_rates_fail() {
    let capacities = [10.0, 12.0];
    let scaling = LogisticScaling::parse(0.0, 10.0, 0.0, 0.0).unwrap();
    let simulate = |parameters: &LogisticParameters| {
      simulate_map(
        SimulationTrend::Logistic {
          parameters,
          scaling,
          capacities: &capacities,
          floors: None,
          time_origin: 0.0,
          time_scale: 10.0,
          changepoints: &[5.0],
        },
        0.2,
        rows(&[20.0, 30.0], &[0.0; 2], &[0.0; 2]),
        OPTIONS,
      )
    };

    let crossing = LogisticParameters {
      rate: 0.25,
      offset: 0.4,
      deltas: vec![-0.5],
    };
    let draws = simulate(&crossing).unwrap();

    for (row, &capacity) in capacities.iter().enumerate() {
      assert!(
        draws.trend[row * OPTIONS.samples..(row + 1) * OPTIONS.samples]
          .iter()
          .all(|value| value.is_finite() && *value > 0.0 && *value < capacity)
      );
    }
    assert!(draws.value.iter().all(|value| value.is_finite()));

    // Prophet's gamma recurrence divides by each post-change rate.
    let zero = LogisticParameters {
      rate: 0.0,
      offset: 0.4,
      deltas: vec![0.0],
    };
    assert!(matches!(
      simulate(&zero),
      Err(SimulationError::NonFiniteResult { row: 0, sample: 0 })
    ));
  }

  #[test]
  fn replays_interleaved_calls_and_preserves_owned_row_major_buffers() {
    let trend = linear(vec![0.5]);
    let input = || rows(&[20.0, 5.0, 20.0], &[1.0; 3], &[-1.5; 3]);
    let first = simulate_linear_flat(
      SimulationTrend::Linear {
        trend: &trend,
        scaling: SCALING,
      },
      0.2,
      input(),
      OPTIONS,
    )
    .unwrap();
    let _other = simulate_linear_flat(
      SimulationTrend::Flat {
        level: 3.0,
        scaling: SCALING,
      },
      0.2,
      input(),
      OPTIONS,
    )
    .unwrap();
    let replay = simulate_linear_flat(
      SimulationTrend::Linear {
        trend: &trend,
        scaling: SCALING,
      },
      0.2,
      input(),
      OPTIONS,
    )
    .unwrap();
    assert_eq!(first.trend, replay.trend);
    assert_eq!(first.value, replay.value);
    assert_eq!(first.trend[0], first.trend[OPTIONS.samples * 2]);
    assert_ne!(first.value[0], first.value[OPTIONS.samples * 2]);
    assert!(
      first.trend[OPTIONS.samples..OPTIONS.samples * 2]
        .iter()
        .all(|value| *value == 14.0)
    );
  }

  /// The pre-streaming loop: each sample draws its changes, then every row's noise.
  fn sample_major(
    model: SimulationTrend<'_>,
    input: SimulationRows<'_>,
    options: SimulationOptions,
    cumulative: bool,
  ) -> (Vec<f64>, Vec<f64>) {
    let SimulationTrend::Linear { trend, scaling } = model else {
      unreachable!("reference covers linear trends")
    };
    let prepared = prepare(model, 0.2, input, options, |_, _| Ok(())).unwrap();
    let count = input.timestamps.len();
    let mut rng = SimulationRng::new(options.seed);
    let mut steps = MAX_POISSON_STEPS;
    let mut trend_draws = vec![0.0; count * options.samples];
    let mut value_draws = vec![0.0; count * options.samples];

    for sample in 0..options.samples {
      let changes = rng
        .poisson(prepared.rate * prepared.horizon, &mut steps)
        .unwrap();
      let mut events: Vec<PathEvent> = (0..changes)
        .map(|_| PathEvent {
          time: 1.0 + prepared.horizon * rng.uniform(),
          slope: 0.0,
          shift: 0.0,
        })
        .collect();
      events.sort_unstable_by(|left, right| left.time.total_cmp(&right.time));
      for event in &mut events {
        event.slope = rng.laplace(prepared.delta_scale);
      }

      for row in 0..count {
        let time = (input.timestamps[row] - trend.time_origin) / trend.time_scale;
        let shift = if cumulative {
          let (mut previous, mut slope, mut shift) = (1.0, 0.0, 0.0);
          let mut active = events
            .iter()
            .take_while(|event| event.time < time)
            .peekable();
          let empty = active.peek().is_none();

          for event in active {
            shift += slope * (event.time - previous);
            slope += event.slope;
            previous = event.time;
          }

          if empty {
            0.0
          } else {
            shift + slope * (time - previous)
          }
        } else {
          future_shift(time, &events)
        };
        let draw = prepared.baseline[row] + scaling.scale * shift;
        let index = row * options.samples + sample;
        trend_draws[index] = draw;
        value_draws[index] =
          draw * (1.0 + input.multiplicative[row]) + input.additive[row] + 0.2 * rng.normal();
      }
    }

    (trend_draws, value_draws)
  }

  #[test]
  fn row_streaming_replays_the_sample_major_draw_stream() {
    let trend = linear(vec![0.5]);
    let model = SimulationTrend::Linear {
      trend: &trend,
      scaling: SCALING,
    };
    let input = rows(
      &[5.0, 12.0, 20.0, 31.0, 15.0],
      &[1.0, 0.0, -2.0, 0.5, 0.0],
      &[0.0, 0.25, -0.5, 0.0, 1.0],
    );

    for seed in [0, 42, u32::MAX] {
      let options = SimulationOptions { seed, ..OPTIONS };
      let streamed = simulate_map(model, 0.2, input, options).unwrap();
      let (trend_draws, value_draws) = sample_major(model, input, options, false);

      assert_eq!(streamed.trend, trend_draws, "seed {seed}");
      assert_eq!(streamed.value, value_draws, "seed {seed}");
      let future = &streamed.trend[3 * OPTIONS.samples..4 * OPTIONS.samples];
      assert!(future.iter().any(|draw| *draw != future[0]));
    }
  }

  fn assert_same_bits(actual: &[f64], expected: &[f64]) {
    assert!(
      actual
        .iter()
        .map(|value| value.to_bits())
        .eq(expected.iter().map(|value| value.to_bits()))
    );
  }

  #[test]
  fn interval_storage_accounts_for_poisson_variation() {
    let mut trend = linear(vec![0.5; 25]);
    trend.time_scale = 38.0;
    trend.changepoint_timestamps = (1..=25).map(f64::from).collect();
    let model = SimulationTrend::Linear {
      trend: &trend,
      scaling: SCALING,
    };
    let dates: Vec<_> = (39..=418).map(f64::from).collect();
    let input = rows(&dates, &[0.0; 380], &[0.0; 380]);
    let options = SimulationOptions {
      samples: 10_000,
      seed: 0,
      ..OPTIONS
    };
    let prepared = prepare(model, 0.2, input, options, checked_interval_budget).unwrap();
    let storage = prepared.sampler(options).unwrap().interval_storage(
      options.samples,
      size_of::<PreparedRow<'_>>(),
      0,
    );

    PEAK_EVENT_CAPACITY.set(0);
    let intervals = simulate_intervals(model, 0.2, input, options).unwrap();
    assert_eq!(intervals.rows, dates.len());
    assert!(!storage.prefer_one_path());
    assert_eq!(PEAK_EVENT_CAPACITY.get(), 2_509_487);

    let shorter = rows(&dates[2..], &[0.0; 378], &[0.0; 378]);
    let prepared = prepare(model, 0.2, shorter, options, checked_interval_budget).unwrap();
    let storage = prepared.sampler(options).unwrap().interval_storage(
      options.samples,
      size_of::<PreparedRow<'_>>(),
      0,
    );

    assert!(storage.prefer_one_path());
  }

  #[test]
  fn large_event_draw_does_not_double_the_buffer() {
    let mut sampler = PathSampler::new(
      PathProcess {
        rows: 1,
        horizon: 10.0,
        rate: 25.0,
      },
      OPTIONS,
      1,
    )
    .unwrap();
    let mut events = Vec::with_capacity(1_000);
    events.resize(
      990,
      PathEvent {
        time: 1.0,
        slope: 0.0,
        shift: 0.0,
      },
    );

    sampler.draw(&mut events, 0, || 0.5).unwrap();

    assert!(events.len() > 1_016);
    assert_eq!(events.capacity(), events.len());
  }

  #[test]
  fn one_path_intervals_preserve_draw_bits_across_the_storage_switch() {
    let trend = linear(vec![0.5]);
    let model = SimulationTrend::Linear {
      trend: &trend,
      scaling: SCALING,
    };

    let mut exercised = [false; 2];

    for (horizon, samples) in [(0.0, 11), (4.125, 11), (4.125, 1), (4.125, 2), (270.0, 11)] {
      let dates = [
        0.0,
        8.0,
        (horizon + 1.0) * 10.0,
        (horizon * 0.8 + 1.0) * 10.0,
      ];
      let input = rows(&dates, &[0.1, 0.2, 0.3, 0.4], &[0.0, 0.5, -0.5, 0.0]);
      let options = SimulationOptions { samples, ..OPTIONS };
      let prepared = prepare(model, 0.2, input, options, checked_interval_budget).unwrap();

      let storage = prepared.sampler(options).unwrap().interval_storage(
        samples,
        size_of::<PreparedRow<'_>>(),
        0,
      );
      let one_path = storage.prefer_one_path();
      exercised[usize::from(one_path)] = true;

      PEAK_EVENT_CAPACITY.set(0);
      let draws = simulate_map(model, 0.2, input, options).unwrap();
      let all_paths = PEAK_EVENT_CAPACITY.replace(0);
      let intervals = simulate_intervals(model, 0.2, input, options).unwrap();
      let interval_paths = PEAK_EVENT_CAPACITY.get();

      if one_path {
        assert!(interval_paths < all_paths);
      } else {
        assert_eq!(interval_paths, all_paths);
      }

      let expected = reduce_intervals(&draws, options.interval_width).unwrap();
      assert_same_bits(&intervals.values, &expected.values);
    }

    assert_eq!(exercised, [true; 2]);
  }

  #[test]
  fn path_arithmetic_changes_only_outside_legacy_interval_dimensions() {
    for (count, samples, points, horizon, cumulative) in [
      (10_000, 4, 1, 4.0, false),
      (10_001, 4, 1, 4.0, true),
      (4, 2_048, 1, 4.0, false),
      (4, 2_049, 1, 4.0, true),
      (4, 11, 1, 20.0, false),
      (4, 11, 1, 20.125, true),
      (4, 11, 16, 15.9375, false),
      (4, 11, 16, 16.0, false),
      (4, 11, 16, 16.0625, true),
    ] {
      let mut trend = linear(vec![0.5; points]);
      trend.changepoint_timestamps = vec![0.5; points];
      trend.time_scale = 1.0;
      let model = SimulationTrend::Linear {
        trend: &trend,
        scaling: SCALING,
      };
      let mut dates = vec![1.0 + 0.8 * horizon; count];
      dates[0] = 0.0;
      dates[1] = 1.0 + horizon;
      let zeros = vec![0.0; count];
      let input = rows(&dates, &zeros, &zeros);
      let options = SimulationOptions { samples, ..OPTIONS };
      let prepared = prepare(model, 0.2, input, options, checked_interval_budget).unwrap();

      assert_eq!(prepared.sampler(options).unwrap().cumulative, cumulative);

      let actual = simulate_map(model, 0.2, input, options).unwrap();
      let (trend, value) = sample_major(model, input, options, cumulative);
      assert_same_bits(&actual.trend, &trend);
      assert_same_bits(&actual.value, &value);
    }
  }

  #[test]
  fn streamed_intervals_reduce_the_same_draws_beyond_the_sample_budget() {
    let trend = linear(vec![0.5]);
    let model = SimulationTrend::Linear {
      trend: &trend,
      scaling: SCALING,
    };
    let input = rows(&[5.0, 12.0, 20.0, 31.0], &[1.0; 4], &[0.0, 0.25, -0.5, 0.0]);
    let streamed = simulate_intervals(model, 0.2, input, OPTIONS).unwrap();
    let draws = simulate_map(model, 0.2, input, OPTIONS).unwrap();

    assert_eq!(
      streamed.values,
      reduce_intervals(&draws, OPTIONS.interval_width)
        .unwrap()
        .values
    );

    let timestamps = [5.0; 1_000];
    let zeros = [0.0; 1_000];
    let large = rows(&timestamps, &zeros, &zeros);
    let options = SimulationOptions {
      samples: MAX_CELLS / timestamps.len() + 1,
      ..OPTIONS
    };

    assert!(matches!(
      simulate_map(model, 0.2, large, options),
      Err(SimulationError::ResourceLimit)
    ));
    assert!(checked_interval_budget(large.timestamps.len(), options.samples).is_ok());
  }

  #[test]
  fn intervals_reduce_the_same_samples_without_mutating_them() {
    let samples = PredictiveSamples {
      rows: 2,
      samples: 4,
      trend: vec![4.0, 1.0, 2.0, 3.0, 9.0, 9.0, 9.0, 9.0],
      value: vec![10.0, 20.0, 30.0, 40.0, -2.0, -2.0, 2.0, 2.0],
    };
    let intervals = reduce_intervals(&samples, 0.5).unwrap();
    assert_eq!(
      intervals.values,
      [1.75, 3.25, 17.5, 32.5, 9.0, 9.0, -2.0, 2.0]
    );
    assert_eq!(samples.trend[0..4], [4.0, 1.0, 2.0, 3.0]);
  }

  #[test]
  fn forced_future_changes_are_continuous_at_the_training_end_and_event() {
    let events = [(1.25, -0.5), (1.75, 0.25)].map(|(time, slope)| PathEvent {
      time,
      slope,
      shift: 0.0,
    });

    assert_eq!(future_shift(1.0, &events), 0.0);
    assert_eq!(future_shift(1.25, &events), 0.0);
    assert_eq!(future_shift(1.5, &events), -0.125);
    assert_eq!(future_shift(2.0, &events), -0.3125);
    assert_eq!(SCALING.scale * future_shift(2.0, &events), -0.625);
  }

  #[test]
  fn seeded_future_moments_match_independent_compound_poisson_variance() {
    let model = linear(vec![0.5]);
    // Compound Poisson of Laplace slopes integrated over one normalized future span:
    // Var(G) = scale² * 2 * r * b² * h³ / 3. Fixed M multiplies only trend variance.
    let expected_trend = SCALING.offset + model.evaluate(20.0, 0).unwrap();
    let b = 0.5 / SCALING.scale + 1e-8;
    let theoretical =
      1.5_f64.powi(2) * SCALING.scale.powi(2) * 2.0 * b.powi(2) / 3.0 + 0.2_f64.powi(2);

    for seed in [42, 99] {
      let options = SimulationOptions {
        seed,
        samples: 2_048,
        ..OPTIONS
      };
      let draws = simulate_linear_flat(
        SimulationTrend::Linear {
          trend: &model,
          scaling: SCALING,
        },
        0.2,
        rows(&[20.0], &[1.0], &[0.5]),
        options,
      )
      .unwrap();
      let trend_mean = draws.trend.iter().sum::<f64>() / options.samples as f64;
      let value_mean = draws.value.iter().sum::<f64>() / options.samples as f64;
      let variance = draws
        .value
        .iter()
        .map(|value| (value - value_mean).powi(2))
        .sum::<f64>()
        / options.samples as f64;

      assert!((trend_mean - expected_trend).abs() < 0.08, "seed {seed}");
      assert!((variance - theoretical).abs() < 0.12, "seed {seed}");
    }
  }

  #[test]
  fn long_horizon_width_matches_the_compound_poisson_normal_limit() {
    let trend = linear(vec![0.5]);
    let horizon = 350.0;
    let intervals = simulate_intervals(
      SimulationTrend::Linear {
        trend: &trend,
        scaling: SCALING,
      },
      0.2,
      rows(&[(horizon + 1.0) * trend.time_scale], &[0.0], &[0.0]),
      SimulationOptions {
        seed: 42,
        samples: 10_000,
        interval_width: 0.8,
      },
    )
    .unwrap();

    // With 350 expected changes, the central interval is close to normal.
    let b = 0.5 / SCALING.scale + 1e-8;
    let variance = SCALING.scale.powi(2) * 2.0 * b.powi(2) * horizon.powi(3) / 3.0;
    let expected_width = 2.0 * 1.281_551_566 * variance.sqrt();
    let width = intervals.values[1] - intervals.values[0];
    println!(
      "long-horizon trend interval width {width:.2}, normal approximation {expected_width:.2}"
    );

    assert!((width / expected_width - 1.0).abs() < 0.03);
  }

  #[test]
  fn one_sample_ties_extreme_widths_and_bad_quantile_buffers_are_checked() {
    let single = PredictiveSamples {
      rows: 1,
      samples: 1,
      trend: vec![4.0],
      value: vec![-2.0],
    };
    assert_eq!(
      reduce_intervals(&single, 0.8).unwrap().values,
      [4.0, 4.0, -2.0, -2.0]
    );

    let tied = PredictiveSamples {
      rows: 1,
      samples: 5,
      trend: vec![1.0, 1.0, 2.0, 4.0, 4.0],
      value: vec![-2.0, -2.0, -2.0, 3.0, 3.0],
    };
    assert_eq!(
      reduce_intervals(&tied, 0.5).unwrap().values,
      [1.0, 4.0, -2.0, 3.0]
    );
    let narrow = reduce_intervals(&tied, f64::MIN_POSITIVE).unwrap();
    let wide = reduce_intervals(&tied, 1.0 - f64::EPSILON).unwrap();
    assert!(wide.values[0] <= narrow.values[0] && narrow.values[1] <= wide.values[1]);
    assert_eq!(tied.trend, [1.0, 1.0, 2.0, 4.0, 4.0]);

    assert_eq!(
      reduce_intervals(&tied, 0.0).err(),
      Some(SimulationError::InvalidOptions)
    );
    assert_eq!(
      reduce_intervals(&tied, f64::NAN).err(),
      Some(SimulationError::InvalidOptions)
    );
    assert_eq!(
      reduce_intervals(
        &PredictiveSamples {
          value: vec![],
          ..single
        },
        0.8
      )
      .err(),
      Some(SimulationError::InvalidShape)
    );
    assert_eq!(
      reduce_intervals(
        &PredictiveSamples {
          trend: vec![f64::NAN],
          value: vec![0.0],
          rows: 1,
          samples: 1
        },
        0.8
      )
      .err(),
      Some(SimulationError::NonFiniteResult { row: 0, sample: 0 })
    );
  }

  #[test]
  fn quantiles_preserve_saturated_plateaus_and_ordered_finite_extremes() {
    let plateau = 91.4363479694379;
    let constant = PredictiveSamples {
      rows: 1,
      samples: 128,
      trend: vec![plateau; 128],
      value: vec![-plateau; 128],
    };

    for width in [f64::MIN_POSITIVE, 0.8, 1.0 - f64::EPSILON] {
      assert_eq!(
        reduce_intervals(&constant, width).unwrap().values,
        [plateau, plateau, -plateau, -plateau]
      );
    }

    let next = f64::from_bits(plateau.to_bits() + 1);
    let close = PredictiveSamples {
      trend: (0..128)
        .map(|index| if index < 64 { plateau } else { next })
        .collect(),
      value: vec![-f64::MAX, f64::MAX]
        .into_iter()
        .cycle()
        .take(128)
        .collect(),
      ..constant
    };

    let intervals = reduce_intervals(&close, 0.8).unwrap();
    assert_eq!(intervals.values[0], plateau);
    assert_eq!(intervals.values[1], next);
    assert!(intervals.values[2].is_finite() && intervals.values[2] <= intervals.values[3]);
  }

  #[test]
  fn mixed_factors_cancel_or_reverse_trend_without_scaling_observation_noise() {
    let model = linear(vec![0.5]);
    let simulate = |factor| {
      simulate_map(
        SimulationTrend::Linear {
          trend: &model,
          scaling: SCALING,
        },
        0.2,
        rows(&[20.0], &[3.0], &[factor]),
        SimulationOptions {
          samples: 1,
          ..OPTIONS
        },
      )
      .unwrap()
    };
    let normal = simulate(0.0);
    let cancelled = simulate(-1.0);
    let reversed = simulate(-1.5);

    assert_eq!(normal.trend, cancelled.trend);
    assert_eq!(normal.trend, reversed.trend);
    assert!((normal.value[0] - cancelled.value[0] - normal.trend[0]).abs() < 1e-12);
    assert!((reversed.value[0] - cancelled.value[0] + 0.5 * normal.trend[0]).abs() < 1e-12);
  }

  #[test]
  fn invalid_shapes_and_budgets_fail_before_sampling() {
    assert_eq!(
      checked_cells(MAX_ROWS + 1, 1),
      Err(SimulationError::ResourceLimit)
    );
    assert_eq!(
      checked_cells(MAX_CELLS / 10_000 + 1, 10_000),
      Err(SimulationError::ResourceLimit)
    );
    assert_eq!(
      checked_interval_budget(MAX_ROWS + 1, 0),
      Err(SimulationError::InvalidOptions)
    );
    assert_eq!(checked_interval_budget(500, 10_000), Ok(()));
    assert_eq!(checked_interval_budget(50_000, 10_000), Ok(()));
    assert_eq!(
      checked_interval_budget(MAX_ROWS + 1, 1),
      Err(SimulationError::ResourceLimit)
    );
    assert_eq!(
      checked_interval_budget(1, MAX_SAMPLES + 1),
      Err(SimulationError::ResourceLimit)
    );

    assert!(matches!(
      simulate_linear_flat(
        SimulationTrend::Flat {
          level: 3.0,
          scaling: SCALING
        },
        0.2,
        rows(&[1.0], &[], &[0.0]),
        OPTIONS
      ),
      Err(SimulationError::InvalidShape)
    ));
    assert!(matches!(
      simulate_linear_flat(
        SimulationTrend::Flat {
          level: 3.0,
          scaling: SCALING
        },
        0.2,
        rows(&[1.0], &[0.0], &[0.0]),
        SimulationOptions {
          samples: 0,
          ..OPTIONS
        }
      ),
      Err(SimulationError::InvalidOptions)
    ));
    assert!(matches!(
      simulate_linear_flat(
        SimulationTrend::Flat {
          level: 3.0,
          scaling: SCALING
        },
        f64::NAN,
        rows(&[1.0], &[0.0], &[0.0]),
        OPTIONS
      ),
      Err(SimulationError::InvalidModel)
    ));
    assert!(matches!(
      simulate_linear_flat(
        SimulationTrend::Flat {
          level: 3.0,
          scaling: SCALING
        },
        0.2,
        rows(&[1.0], &[0.0], &[0.0]),
        SimulationOptions {
          interval_width: 1.0,
          ..OPTIONS
        }
      ),
      Err(SimulationError::InvalidOptions)
    ));
  }

  #[test]
  fn sample_offsets_move_values_without_changing_the_draw_stream() {
    let trend = linear(vec![0.5]);
    let model = SimulationTrend::Linear {
      trend: &trend,
      scaling: SCALING,
    };
    let timestamps = [5.0, 12.0, 20.0, 31.0];
    let additive = [1.0; 4];
    let multiplicative = [0.0, 0.25, -0.5, 0.0];
    let plain = simulate_map(
      model,
      0.2,
      rows(&timestamps, &additive, &multiplicative),
      OPTIONS,
    )
    .unwrap();

    // Rows 1 and 3 change per sample; rows 0 and 2 keep their fixed terms.
    let offset_rows = [1, 3];
    let shifts: Vec<f64> = (0..2 * OPTIONS.samples)
      .map(|cell| (cell % 7) as f64 * 0.5 - 1.0)
      .collect();
    let factors: Vec<f64> = (0..2 * OPTIONS.samples)
      .map(|cell| (cell % 5) as f64 * 0.01)
      .collect();
    let offset = SimulationRows {
      offsets: Some(SampleOffsets {
        rows: &offset_rows,
        additive: &shifts,
        multiplicative: &factors,
      }),
      ..rows(&timestamps, &additive, &multiplicative)
    };
    let shifted = simulate_map(model, 0.2, offset, OPTIONS).unwrap();

    assert_eq!(shifted.trend, plain.trend);

    for row in 0..timestamps.len() {
      for sample in 0..OPTIONS.samples {
        let cell = row * OPTIONS.samples + sample;
        let expected = match offset_rows.binary_search(&row) {
          Ok(index) => {
            let at = index * OPTIONS.samples + sample;
            plain.value[cell] + shifts[at] + plain.trend[cell] * factors[at]
          }
          Err(_) => plain.value[cell],
        };

        assert!((shifted.value[cell] - expected).abs() < 1e-12);
      }
    }

    let streamed = simulate_intervals(model, 0.2, offset, OPTIONS).unwrap();

    assert_eq!(
      streamed.values,
      reduce_intervals(&shifted, OPTIONS.interval_width)
        .unwrap()
        .values
    );
  }

  #[test]
  fn malformed_or_oversized_sample_offsets_fail_before_drawing() {
    let model = SimulationTrend::Flat {
      level: 3.0,
      scaling: SCALING,
    };
    let timestamps = [1.0, 2.0, 3.0];
    let zeros = [0.0; 3];
    let cells = vec![0.0; 2 * OPTIONS.samples];
    let short = vec![0.0; OPTIONS.samples];
    let mut infinite = cells.clone();
    infinite[3] = f64::INFINITY;

    for (offset_rows, additive, multiplicative) in [
      (&[2, 1][..], &cells, &cells),
      (&[1, 1][..], &cells, &cells),
      (&[1, 3][..], &cells, &cells),
      (&[0, 1][..], &short, &cells),
      (&[0, 1][..], &cells, &infinite),
    ] {
      let input = SimulationRows {
        offsets: Some(SampleOffsets {
          rows: offset_rows,
          additive,
          multiplicative,
        }),
        ..rows(&timestamps, &zeros, &zeros)
      };

      assert!(matches!(
        simulate_intervals(model, 0.2, input, OPTIONS),
        Err(SimulationError::InvalidShape)
      ));
    }

    // Reject oversize offsets before examining their data.
    let timestamps = [5.0; 1_000];
    let zeros = [0.0; 1_000];
    let offset_rows: Vec<usize> = (0..timestamps.len()).collect();
    let options = SimulationOptions {
      samples: MAX_CELLS / timestamps.len() + 1,
      ..OPTIONS
    };
    let input = SimulationRows {
      offsets: Some(SampleOffsets {
        rows: &offset_rows,
        additive: &[],
        multiplicative: &[],
      }),
      ..rows(&timestamps, &zeros, &zeros)
    };

    assert!(matches!(
      simulate_intervals(model, 0.2, input, options),
      Err(SimulationError::ResourceLimit)
    ));
  }
}
