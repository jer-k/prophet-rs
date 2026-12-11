use std::borrow::Cow;

use crate::compensated_sum::CompensatedSum;
use crate::fourier::checked_element_count;
use crate::mixed_map::ComponentMode;
use crate::stan::linear_optimizer::StanMapObjective;
use crate::stan::optimizer::{LogDensityEvaluation, NewtonError, NewtonResult};

const TREND_PRIOR_VARIANCE: f64 = 25.0;
const NOISE_PRIOR_VARIANCE: f64 = 0.25;

/// Checked evaluation of the linear piecewise MAP objective.
#[derive(Clone, Debug, PartialEq)]
pub struct MapObjectiveEvaluation {
  /// Summed negative log posterior up to parameter-independent constants.
  pub objective: f64,

  /// Sum of squared residuals in scaled target coordinates.
  pub residual_sum_squares: f64,

  /// Smooth coefficient derivatives in `[m,k,delta...,beta...]` order.
  pub smooth_gradient: Vec<f64>,

  /// Derivative with respect to positive `sigma`.
  pub noise_derivative: f64,

  /// Maximum complete KKT residual including Laplace subgradients.
  pub stationarity_residual: f64,
}

/// Expected failures from objective evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MapObjectiveError {
  /// Matrix, coefficient, or prior dimensions do not align.
  InvalidDimensions,

  /// A scale or finite numerical input is invalid.
  InvalidInput,

  /// Finite inputs produced an unrepresentable result.
  NonFiniteResult,

  /// Dense dimensions overflow or exceed the shared memory policy.
  SizeOverflow,
}

pub(crate) fn linear_design_columns(changepoints: usize, features: usize) -> Option<usize> {
  2_usize.checked_add(changepoints)?.checked_add(features)
}

pub(crate) fn stan_sigma_index(changepoints: usize) -> Option<usize> {
  2_usize.checked_add(changepoints.max(1))
}

pub(crate) fn stan_parameter_count(changepoints: usize, features: usize) -> Option<usize> {
  stan_sigma_index(changepoints)?
    .checked_add(1)?
    .checked_add(features.max(1))
}

/// Parameter-independent terms shared by parsed linear and logistic Stan states.
pub(crate) fn stan_log_density_constant(
  observation_count: usize,
  changepoint_count: usize,
  feature_priors: &[f64],
  changepoint_prior: f64,
) -> f64 {
  let normal_count = observation_count + 3 + feature_priors.len().max(1);
  -(normal_count as f64) * 0.5 * std::f64::consts::TAU.ln()
    - TREND_PRIOR_VARIANCE.ln()
    - 0.5 * NOISE_PRIOR_VARIANCE.ln()
    - feature_priors.iter().map(|prior| prior.ln()).sum::<f64>()
    - changepoint_count.max(1) as f64 * (2.0 * changepoint_prior).ln()
}

/// Normalized deltas at most this far from zero are at the Laplace kink.
///
/// Stan's Newton and L-BFGS do not soft-threshold, so they stop near zero rather than
/// exactly on it. Testing exact zero made the residual jump by `2 / prior` with the sign
/// of a round-off-sized delta. Moving such a delta to zero changes the objective by at
/// most `tolerance * (|derivative| + 1 / prior)`, far below the fitted-objective gates.
/// `tools/prophet/linear_optimizer_evidence.py` mirrors this value for oracle evidence.
pub(crate) const LAPLACE_KINK_TOLERANCE: f64 = 1e-6;

/// Derivative of the minimized Laplace term `|delta| / prior`, using zero at the kink.
pub(crate) fn laplace_derivative(delta: f64, prior_scale: f64) -> f64 {
  if delta == 0.0 {
    0.0
  } else {
    delta.signum() / prior_scale
  }
}

/// KKT residual for one Laplace-prior coordinate of a minimized objective.
///
/// `complete_derivative` includes the Laplace term `sign(delta) / prior`, which is zero
/// at an exact zero. Near the kink, that term is removed and the smooth derivative is
/// compared with the subgradient interval `[-1 / prior, 1 / prior]`.
pub(crate) fn laplace_stationarity_residual(
  delta: f64,
  complete_derivative: f64,
  prior_scale: f64,
) -> f64 {
  if delta.abs() > LAPLACE_KINK_TOLERANCE {
    return complete_derivative.abs();
  }

  let smooth = complete_derivative - laplace_derivative(delta, prior_scale);

  (smooth.abs() - 1.0 / prior_scale).max(0.0)
}

/// Constrained normalized KKT evidence for an already evaluated complete state.
pub(crate) fn constrained_stationarity_residual(
  parameters: &[f64],
  gradient: &[f64],
  sigma_index: usize,
  noise_scale: f64,
  changepoint_prior: f64,
) -> Result<f64, MapObjectiveError> {
  if parameters.len() != gradient.len() || sigma_index >= parameters.len() {
    return Err(MapObjectiveError::InvalidDimensions);
  }
  let mut stationarity = 0.0_f64;
  for (column, gradient) in gradient.iter().enumerate() {
    let residual = if column == sigma_index {
      gradient.abs() / noise_scale
    } else if column >= 2 && column < sigma_index {
      // Stan reports log-density gradients; the minimized derivative is their negation.
      laplace_stationarity_residual(parameters[column], -gradient, changepoint_prior)
    } else {
      gradient.abs()
    };
    if !residual.is_finite() {
      return Err(MapObjectiveError::NonFiniteResult);
    }
    stationarity = stationarity.max(residual);
  }
  Ok(stationarity)
}

/// Evaluate the approved summed MAP objective and complete stationarity certificate.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_map_objective(
  row_count: usize,
  column_count: usize,
  changepoint_count: usize,
  design: &[f64],
  target: &[f64],
  coefficients: &[f64],
  seasonal_prior_scales: &[f64],
  changepoint_prior_scale: f64,
  noise_scale: f64,
) -> Result<MapObjectiveEvaluation, MapObjectiveError> {
  let seasonal_count = column_count
    .checked_sub(2 + changepoint_count)
    .ok_or(MapObjectiveError::InvalidDimensions)?;

  if row_count < 2
    || target.len() != row_count
    || design.len()
      != row_count
        .checked_mul(column_count)
        .ok_or(MapObjectiveError::InvalidDimensions)?
    || coefficients.len() != column_count
    || seasonal_prior_scales.len() != seasonal_count
    || !changepoint_prior_scale.is_finite()
    || changepoint_prior_scale <= 0.0
    || !noise_scale.is_finite()
    || noise_scale <= 0.0
    || design
      .iter()
      .chain(target)
      .chain(coefficients)
      .any(|value| !value.is_finite())
    || seasonal_prior_scales
      .iter()
      .any(|scale| !scale.is_finite() || *scale <= 0.0)
  {
    return Err(MapObjectiveError::InvalidInput);
  }

  let mut gradient = vec![0.0; column_count];
  let mut residual_sum_squares = 0.0;

  for (row, &target_value) in target.iter().enumerate() {
    let offset = row * column_count;
    let fitted = coefficients
      .iter()
      .enumerate()
      .map(|(column, coefficient)| design[offset + column] * coefficient)
      .sum::<f64>();
    let residual = fitted - target_value;

    residual_sum_squares += residual * residual;

    for column in 0..column_count {
      gradient[column] += design[offset + column] * residual;
    }
  }

  let noise_variance = noise_scale * noise_scale;
  let mut objective = row_count as f64 * noise_scale.ln()
    + residual_sum_squares / (2.0 * noise_variance)
    + noise_variance / (2.0 * NOISE_PRIOR_VARIANCE);

  for value in gradient.iter_mut() {
    *value /= noise_variance;
  }

  for column in 0..2 {
    objective += coefficients[column] * coefficients[column] / (2.0 * TREND_PRIOR_VARIANCE);
    gradient[column] += coefficients[column] / TREND_PRIOR_VARIANCE;
  }

  for delta in coefficients.iter().skip(2).take(changepoint_count) {
    objective += delta.abs() / changepoint_prior_scale;
  }

  for (seasonal, &prior_scale) in seasonal_prior_scales.iter().enumerate() {
    let column = 2 + changepoint_count + seasonal;
    let prior_variance = prior_scale * prior_scale;

    objective += coefficients[column] * coefficients[column] / (2.0 * prior_variance);
    gradient[column] += coefficients[column] / prior_variance;
  }

  let noise_derivative = row_count as f64 / noise_scale
    - residual_sum_squares / (noise_scale * noise_variance)
    + noise_scale / NOISE_PRIOR_VARIANCE;
  let mut stationarity_residual = noise_derivative.abs();

  for (column, &derivative) in gradient.iter().enumerate() {
    let residual = if column >= 2 && column < 2 + changepoint_count {
      let delta = coefficients[column];
      let complete = derivative + laplace_derivative(delta, changepoint_prior_scale);

      laplace_stationarity_residual(delta, complete, changepoint_prior_scale)
    } else {
      derivative.abs()
    };

    stationarity_residual = stationarity_residual.max(residual);
  }

  if !objective.is_finite()
    || !residual_sum_squares.is_finite()
    || gradient.iter().any(|value| !value.is_finite())
    || !noise_derivative.is_finite()
    || !stationarity_residual.is_finite()
  {
    return Err(MapObjectiveError::NonFiniteResult);
  }

  Ok(MapObjectiveEvaluation {
    objective,
    residual_sum_squares,
    smooth_gradient: gradient,
    noise_derivative,
    stationarity_residual,
  })
}

/// Shared additive/mixed linear density in Stan's unconstrained parameter order.
///
/// Design columns are `[m,k,delta...,beta...]`; optimizer coordinates are
/// `[k,m,delta...,log(sigma),beta...]`. A zero requested changepoint count uses
/// Prophet's internal zero-time delta. An absent feature block uses its private
/// zero-valued beta with prior scale one. Neither is exposed as a public feature.
pub struct StanLinearObjective<'a> {
  design: Cow<'a, [f64]>,
  target: &'a [f64],
  changepoint_count: usize,
  /// Effective changepoint locations, including the private zero-time dummy.
  changepoint_points: Vec<f64>,
  /// Per row, the length of the active prefix of `changepoint_points`.
  active_changepoints: Vec<usize>,
  feature_priors: &'a [f64],
  modes: &'a [ComponentMode],
  /// Per feature column, whether its adjoint scales with the trend.
  multiplicative_columns: Vec<bool>,
  changepoint_prior: f64,
  column_count: usize,
  flat_trend: bool,
}

impl<'a> StanLinearObjective<'a> {
  /// Parse complete, aligned normalized rows and resolved numerical features.
  pub fn new(
    design: &'a [f64],
    target: &'a [f64],
    changepoint_times: &[f64],
    feature_priors: &'a [f64],
    modes: &'a [ComponentMode],
    changepoint_prior: f64,
  ) -> Result<Self, MapObjectiveError> {
    Self::with_design(
      Cow::Borrowed(design),
      target,
      changepoint_times,
      feature_priors,
      modes,
      changepoint_prior,
    )
  }

  fn with_design(
    design: Cow<'a, [f64]>,
    target: &'a [f64],
    changepoint_times: &[f64],
    feature_priors: &'a [f64],
    modes: &'a [ComponentMode],
    changepoint_prior: f64,
  ) -> Result<Self, MapObjectiveError> {
    let changepoint_count = changepoint_times.len();
    let column_count = linear_design_columns(changepoint_count, feature_priors.len())
      .ok_or(MapObjectiveError::SizeOverflow)?;
    let count = checked_element_count(target.len(), column_count)
      .map_err(|_| MapObjectiveError::SizeOverflow)?;

    if target.len() < 2 || design.len() != count || modes.len() != feature_priors.len() {
      return Err(MapObjectiveError::InvalidDimensions);
    }

    if design.iter().chain(target).any(|value| !value.is_finite())
      || design.chunks_exact(column_count).any(|row| row[0] != 1.0)
      || feature_priors
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
      || changepoint_times
        .iter()
        .any(|time| !time.is_finite() || *time < 0.0 || *time > 1.0)
      || changepoint_times.windows(2).any(|pair| pair[1] < pair[0])
      || !changepoint_prior.is_finite()
      || changepoint_prior <= 0.0
    {
      return Err(MapObjectiveError::InvalidInput);
    }

    // Sorted locations make each row's active changepoints a prefix: once a
    // row precedes one location it precedes every later location as well.
    let changepoint_points = if changepoint_times.is_empty() {
      vec![0.0]
    } else {
      changepoint_times.to_vec()
    };
    let active_changepoints = design
      .chunks_exact(column_count)
      .map(|row| {
        changepoint_points
          .iter()
          .take_while(|&&point| row[1] >= point)
          .count()
      })
      .collect();

    Ok(Self {
      design,
      target,
      changepoint_count,
      changepoint_points,
      active_changepoints,
      feature_priors,
      modes,
      multiplicative_columns: modes
        .iter()
        .map(|mode| *mode == ComponentMode::Multiplicative)
        .collect(),
      changepoint_prior,
      column_count,
      flat_trend: false,
    })
  }

  fn effective_changepoint_count(&self) -> usize {
    self.changepoint_count.max(1)
  }

  fn sigma_index(&self) -> usize {
    stan_sigma_index(self.changepoint_count).expect("validated changepoint count")
  }

  /// Number of unconstrained coordinates, including private dummy parameters.
  pub fn parameter_count(&self) -> usize {
    stan_parameter_count(self.changepoint_count, self.feature_priors.len())
      .expect("validated feature count")
  }

  /// Every retained observation contributes to selection, including tied dates.
  pub fn observation_count(&self) -> usize {
    self.target.len()
  }

  /// Fit with Prophet's parsed selection/override/fallback policy.
  pub fn fit_stan(
    &self,
    options: crate::stan::linear_optimizer::LinearOptimizerOptions,
  ) -> Result<
    crate::stan::linear_optimizer::LinearOptimizationResult,
    crate::stan::linear_optimizer::LinearOptimizationError,
  > {
    crate::stan::linear_optimizer::optimize_linear(self, options)
  }

  /// Prophet's endpoint initialization with normalized sigma equal to one.
  pub fn initial_parameters(&self) -> Vec<f64> {
    let mut parameters = vec![0.0; self.parameter_count()];
    // Python's argmin/argmax retain the first tied endpoint, not stable-last.
    let mut earliest = 0;
    let mut latest = 0;
    for row in 1..self.target.len() {
      let time = self.design[row * self.column_count + 1];
      if time < self.design[earliest * self.column_count + 1] {
        earliest = row;
      }
      if time > self.design[latest * self.column_count + 1] {
        latest = row;
      }
    }
    let start = self.design[earliest * self.column_count + 1];
    let end = self.design[latest * self.column_count + 1];
    parameters[0] = (self.target[latest] - self.target[earliest]) / (end - start);
    parameters[1] = self.target[earliest] - parameters[0] * start;
    parameters
  }

  /// Parameter-independent constants included in Stan's initial service density.
  pub fn log_density_constant(&self) -> f64 {
    stan_log_density_constant(
      self.target.len(),
      self.changepoint_count,
      self.feature_priors,
      self.changepoint_prior,
    )
  }

  /// Evaluate the exact density and Stan's zero-at-the-kink Laplace derivative.
  /// The sigma transform changes coordinates but does not add a Jacobian term.
  pub fn evaluate(&self, parameters: &[f64]) -> Result<LogDensityEvaluation, MapObjectiveError> {
    if parameters.len() != self.parameter_count() {
      return Err(MapObjectiveError::InvalidDimensions);
    }

    if parameters.iter().any(|value| !value.is_finite()) {
      return Err(MapObjectiveError::NonFiniteResult);
    }

    let sigma_index = self.sigma_index();
    let beta_start = sigma_index + 1;
    let sigma = crate::stan::math::exp(parameters[sigma_index]);
    let variance = sigma * sigma;

    if !variance.is_finite() || variance <= 0.0 {
      return Err(MapObjectiveError::NonFiniteResult);
    }

    let mut gradient = vec![0.0; parameters.len()];
    let inv_sigma = 1.0 / sigma;
    let mut squared_residuals = vec![0.0; self.target.len()];
    let mut scores = vec![0.0; self.target.len()];
    let mut trend_scores = vec![0.0; self.target.len()];
    let mut trends = vec![0.0; self.target.len()];

    // Each row sums its active changepoint prefix sequentially from zero, so
    // every row with the same prefix length produces the same rounded value.
    // Accumulate each prefix once, in the same order, instead of per row.
    let mut rate_adjustments = Vec::with_capacity(self.changepoint_points.len() + 1);
    let mut offset_adjustments = Vec::with_capacity(self.changepoint_points.len() + 1);
    let mut rate_adjustment = 0.0;
    let mut offset_adjustment = 0.0;
    rate_adjustments.push(rate_adjustment);
    offset_adjustments.push(offset_adjustment);
    for (delta, point) in self.changepoint_points.iter().enumerate() {
      rate_adjustment += parameters[2 + delta];
      offset_adjustment += -point * parameters[2 + delta];
      rate_adjustments.push(rate_adjustment);
      offset_adjustments.push(offset_adjustment);
    }

    let feature_start = 2 + self.changepoint_count;
    // Stan adds one after the multiplicative matrix product.
    let effects = crate::stan::reductions::row_split_sums(
      self.target.len(),
      &self.multiplicative_columns,
      &parameters[beta_start..beta_start + self.modes.len()],
      [0.0, 0.0],
      |row| &self.design[row * self.column_count + feature_start..(row + 1) * self.column_count],
    );

    for (row, &target) in self.target.iter().enumerate() {
      let offset = row * self.column_count;
      let time = self.design[offset + 1];
      let active = self.active_changepoints[row];
      let trend = (parameters[0] + rate_adjustments[active]) * time
        + (parameters[1] + offset_adjustments[active]);
      let [additive, multiplicative] = effects[row];
      let factor = 1.0 + multiplicative;

      // Match normal_id_glm's evaluation order, not an algebraically equivalent
      // direct RSS/variance expression: scale residual first, then scale its
      // derivative. Small rounding changes matter along nonsmooth L-BFGS paths.
      let scaled_residual = (target - additive - trend * factor) * inv_sigma;
      squared_residuals[row] = scaled_residual * scaled_residual;
      let score = inv_sigma * scaled_residual;
      scores[row] = score;
      trend_scores[row] = score * factor;
      trends[row] = trend;
    }

    // Reverse-mode matrix products aggregate each adjoint before multiplying by
    // its changepoint or feature value. Do not distribute the offset product
    // into per-observation hinge derivatives: that changes floating arithmetic.
    let count = self.target.len();
    let scaled_sum_squares = crate::stan::reductions::sum(count, |row| squared_residuals[row]);
    // Transformed parameters are constructed before the priors. On the reverse
    // tape the prior adjoints reach k/m before the trend's scalar broadcasts.
    gradient[0] = -(parameters[0] * 0.2) * 0.2;
    gradient[1] = -(parameters[1] * 0.2) * 0.2;
    if self.flat_trend {
      // flat_trend's matrix-of-var adjoints have no packet access. Accumulate
      // its scalar broadcast in row order before adding the prior adjoint.
      // A double-packet reduction changes near-cancelling gradients and can
      // turn tens of Newton steps into thousands on minmax histories.
      let mut adjoint = 0.0;
      for &score in &trend_scores {
        adjoint += score;
      }
      gradient[1] += adjoint;
    } else {
      for (row, score) in trend_scores.iter().enumerate() {
        gradient[0] += self.design[row * self.column_count + 1] * score;
        gradient[1] += score;
      }
    }
    let adjoints = self.changepoint_adjoints(&trend_scores);
    for (delta, point) in self.changepoint_points.iter().copied().enumerate() {
      let [rate_adjoint, offset_adjoint] = adjoints[delta];
      let coefficient = parameters[2 + delta];
      let sign = if coefficient > 0.0 {
        1.0
      } else if coefficient < 0.0 {
        -1.0
      } else {
        0.0
      };
      gradient[2 + delta] = -sign / self.changepoint_prior;
      gradient[2 + delta] += rate_adjoint;
      gradient[2 + delta] += -point * offset_adjoint;
    }
    let feature_adjoints = self.feature_adjoints(&scores, &trends);
    gradient[beta_start..beta_start + self.modes.len()].copy_from_slice(&feature_adjoints);

    let mut value = 0.0;

    for parameter in parameters.iter().take(2) {
      let standardized = parameter * 0.2;
      value -= 0.5 * standardized * standardized;
    }

    let inverse_delta_prior = 1.0 / self.changepoint_prior;
    value -= crate::stan::reductions::sum(self.effective_changepoint_count(), |index| {
      parameters[2 + index].abs() * inverse_delta_prior
    });
    value -= 0.5 * (sigma * 2.0) * (sigma * 2.0);

    for column in 0..self.feature_priors.len().max(1) {
      let index = beta_start + column;
      let prior = self.feature_priors.get(column).copied().unwrap_or(1.0);
      let inverse = 1.0 / prior;
      let standardized = parameters[index] * inverse;
      gradient[index] -= standardized * inverse;
    }
    value -= 0.5
      * crate::stan::reductions::sum(self.feature_priors.len().max(1), |column| {
        let prior = self.feature_priors.get(column).copied().unwrap_or(1.0);
        let standardized = parameters[beta_start + column] * (1.0 / prior);
        standardized * standardized
      });

    value += -(self.target.len() as f64) * sigma.ln() - 0.5 * scaled_sum_squares;
    gradient[sigma_index] = ((scaled_sum_squares - self.target.len() as f64) * inv_sigma
      - sigma / NOISE_PRIOR_VARIANCE)
      * sigma;

    if !value.is_finite() || gradient.iter().any(|value| !value.is_finite()) {
      return Err(MapObjectiveError::NonFiniteResult);
    }

    Ok(LogDensityEvaluation { value, gradient })
  }

  /// Per-changepoint `(rate, offset)` adjoints. Only a row's active prefix of
  /// changepoints receives its contribution; see `matrix_row_prefix_sums`.
  fn changepoint_adjoints(&self, trend_scores: &[f64]) -> Vec<[f64; 2]> {
    crate::stan::reductions::matrix_row_prefix_sums(
      trend_scores.len(),
      self.changepoint_points.len(),
      |row| self.active_changepoints[row],
      |row| {
        let score = trend_scores[row];
        [self.design[row * self.column_count + 1] * score, score]
      },
    )
  }

  /// Feature adjoints, gathered in one row-major pass.
  fn feature_adjoints(&self, scores: &[f64], trends: &[f64]) -> Vec<f64> {
    let feature_start = 2 + self.changepoint_count;

    crate::stan::reductions::scaled_matrix_row_sums(
      scores.len(),
      &self.multiplicative_columns,
      |row| &self.design[row * self.column_count + feature_start..(row + 1) * self.column_count],
      |row| [scores[row], trends[row] * scores[row]],
    )
  }

  /// Optimize from the original Prophet initialization using the pinned Newton path.
  pub fn fit_newton(&self, max_iterations: usize) -> Result<NewtonResult, NewtonError> {
    StanMapObjective::fit_newton(self, max_iterations)
  }

  /// Fit and diagnose the internal state before folding any private parameters.
  pub fn fit_model(
    &self,
    options: crate::stan::linear_optimizer::LinearOptimizerOptions,
  ) -> Result<NormalizedLinearMapFit, crate::stan::linear_optimizer::LinearOptimizationError> {
    let fit = self.fit_stan(options)?;

    self.normalized_fit(
      &fit.parameters,
      &fit.evaluation.gradient,
      fit.evaluation.value,
      fit.summary(),
    )
  }

  /// Restore coefficients and constrained diagnostics from a complete optimizer state.
  fn normalized_fit(
    &self,
    parameters: &[f64],
    gradient: &[f64],
    log_density: f64,
    optimization: crate::stan::linear_optimizer::LinearOptimizationSummary,
  ) -> Result<NormalizedLinearMapFit, crate::stan::linear_optimizer::LinearOptimizationError> {
    use crate::stan::linear_optimizer::LinearOptimizationError;
    use crate::stan::optimizer::StanOptimizerError;

    let objective_error =
      |error| LinearOptimizationError::Optimizer(StanOptimizerError::Objective(error));
    let (coefficients, noise_scale) = self.coefficients(parameters).map_err(objective_error)?;
    let stationarity_residual = constrained_stationarity_residual(
      parameters,
      gradient,
      self.sigma_index(),
      noise_scale,
      self.changepoint_prior,
    )
    .map_err(objective_error)?;

    Ok(NormalizedLinearMapFit {
      coefficients,
      noise_scale,
      objective: -log_density,
      stationarity_residual,
      optimization,
    })
  }

  /// Restore `[m,k,delta...,beta...]` coefficients and positive normalized noise.
  /// Fold the private zero-time adjustment into slope for a no-candidate model.
  pub fn coefficients(&self, parameters: &[f64]) -> Result<(Vec<f64>, f64), MapObjectiveError> {
    self.evaluate(parameters)?;
    let mut coefficients = vec![0.0; self.column_count];
    coefficients[0] = parameters[1];
    coefficients[1] = parameters[0];

    if self.changepoint_count == 0 {
      coefficients[1] += parameters[2];
    } else {
      coefficients[2..2 + self.changepoint_count]
        .copy_from_slice(&parameters[2..self.sigma_index()]);
    }

    let beta_start = self.sigma_index() + 1;
    coefficients[2 + self.changepoint_count..]
      .copy_from_slice(&parameters[beta_start..beta_start + self.feature_priors.len()]);
    Ok((
      coefficients,
      crate::stan::math::exp(parameters[self.sigma_index()]),
    ))
  }
}

impl StanMapObjective for StanLinearObjective<'_> {
  fn observation_count(&self) -> usize {
    self.observation_count()
  }
  fn parameter_count(&self) -> usize {
    self.parameter_count()
  }
  fn initial_parameters(&self) -> Vec<f64> {
    self.initial_parameters()
  }
  fn sigma_index(&self) -> usize {
    self.sigma_index()
  }
  fn log_density_constant(&self) -> f64 {
    self.log_density_constant()
  }
  fn evaluate(&self, parameters: &[f64]) -> Result<LogDensityEvaluation, MapObjectiveError> {
    self.evaluate(parameters)
  }
}

/// Prophet's complete flat-growth Stan state, including prior-only coordinates.
///
/// The likelihood ignores `k` and `delta`, but the finite-difference Hessian
/// and spectral action still include them. Removing those coordinates changes
/// numerical trajectories on nearly interpolating models. They are retained
/// through optimization and omitted only from the public flat trend.
pub struct StanFlatObjective<'a> {
  linear: StanLinearObjective<'a>,
  initial_level: f64,
}

impl<'a> StanFlatObjective<'a> {
  /// Parse flat rows while retaining Stan's prior-only rate and deltas.
  /// Dropping those coordinates changes the finite-difference spectral action,
  /// even though their exact likelihood derivatives are zero.
  pub fn new(
    design: &'a [f64],
    target: &'a [f64],
    changepoint_count: usize,
    feature_priors: &'a [f64],
    modes: &'a [ComponentMode],
    changepoint_prior: f64,
  ) -> Result<Self, MapObjectiveError> {
    let columns =
      linear_design_columns(0, feature_priors.len()).ok_or(MapObjectiveError::SizeOverflow)?;
    let count =
      checked_element_count(target.len(), columns).map_err(|_| MapObjectiveError::SizeOverflow)?;

    if design.len() != count {
      return Err(MapObjectiveError::InvalidDimensions);
    }
    if design.chunks_exact(columns).any(|row| row[1] != 0.0) {
      return Err(MapObjectiveError::InvalidInput);
    }

    let expanded_columns = linear_design_columns(changepoint_count, feature_priors.len())
      .ok_or(MapObjectiveError::SizeOverflow)?;
    let count = checked_element_count(target.len(), expanded_columns)
      .map_err(|_| MapObjectiveError::SizeOverflow)?;
    let mut expanded = vec![0.0; count];

    for (source, row) in design
      .chunks_exact(columns)
      .zip(expanded.chunks_exact_mut(expanded_columns))
    {
      row[..2].copy_from_slice(&source[..2]);
      row[2 + changepoint_count..].copy_from_slice(&source[2..]);
    }

    // The locations never enter a flat likelihood. Positive placeholders keep
    // every zero-time row outside the active prefix, as Stan's flat branch does.
    let points = vec![1.0; changepoint_count];
    let mut linear = StanLinearObjective::with_design(
      Cow::Owned(expanded),
      target,
      &points,
      feature_priors,
      modes,
      changepoint_prior,
    )?;
    linear.flat_trend = true;

    let mut sum = CompensatedSum::default();

    for value in target {
      sum.add(*value);
    }

    let initial_level = sum.total() / target.len() as f64;

    if !initial_level.is_finite() {
      return Err(MapObjectiveError::NonFiniteResult);
    }

    Ok(Self {
      linear,
      initial_level,
    })
  }

  /// Fit with Prophet's selection policy and restore `[m, k = 0, beta...]` coefficients.
  pub fn fit_model(
    &self,
    options: crate::stan::linear_optimizer::LinearOptimizerOptions,
  ) -> Result<NormalizedLinearMapFit, crate::stan::linear_optimizer::LinearOptimizationError> {
    let fit = crate::stan::linear_optimizer::optimize_map(self, options)?;

    let mut normalized = self.linear.normalized_fit(
      &fit.parameters,
      &fit.evaluation.gradient,
      fit.evaluation.value,
      fit.summary(),
    )?;
    normalized
      .coefficients
      .drain(2..2 + self.linear.changepoint_count);
    normalized.coefficients[1] = 0.0;
    Ok(normalized)
  }
}

impl StanMapObjective for StanFlatObjective<'_> {
  fn newton_hessian(
    &self,
    parameters: &[f64],
    current: &LogDensityEvaluation,
  ) -> Result<Vec<f64>, NewtonError> {
    use crate::stan::optimizer::{
      checked_evaluation, finite_difference_hessian, finite_difference_hessian_from_gradients,
    };

    if self
      .linear
      .active_changepoints
      .iter()
      .any(|&active| active != 0)
    {
      return finite_difference_hessian(parameters, &|state| self.evaluate(state));
    }

    // Flat likelihoods ignore k/delta. Reuse the current likelihood gradient
    // for their perturbations, changing only the original prior arithmetic.
    // Keep the FULL stencil and eigensystem: analytically zeroing these blocks
    // would discard rounded cross entries and change the fitted trajectory.
    let sigma_index = self.linear.sigma_index();
    finite_difference_hessian_from_gradients(parameters, |state, column| {
      if column != 0 && !(2..sigma_index).contains(&column) {
        return checked_evaluation(state, &|state| self.evaluate(state))
          .map(|evaluation| evaluation.gradient);
      }

      let mut gradient = current.gradient.clone();
      gradient[column] = if column == 0 {
        -(state[0] * 0.2) * 0.2
      } else {
        let mut prior = -laplace_derivative(state[column], self.linear.changepoint_prior);
        prior += 0.0;
        prior += -self.linear.changepoint_points[column - 2] * 0.0;
        prior
      };
      Ok(gradient)
    })
  }

  fn observation_count(&self) -> usize {
    self.linear.observation_count()
  }
  fn parameter_count(&self) -> usize {
    self.linear.parameter_count()
  }
  fn initial_parameters(&self) -> Vec<f64> {
    let mut parameters = vec![0.0; self.parameter_count()];
    parameters[1] = self.initial_level;
    parameters
  }
  fn sigma_index(&self) -> usize {
    self.linear.sigma_index()
  }
  fn log_density_constant(&self) -> f64 {
    self.linear.log_density_constant()
  }
  fn evaluate(&self, parameters: &[f64]) -> Result<LogDensityEvaluation, MapObjectiveError> {
    self.linear.evaluate(parameters)
  }
}

/// Accepted normalized linear state with pre-fold constrained diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizedLinearMapFit {
  pub coefficients: Vec<f64>,
  pub noise_scale: f64,
  pub objective: f64,
  pub stationarity_residual: f64,
  pub optimization: crate::stan::linear_optimizer::LinearOptimizationSummary,
}

#[cfg(test)]
mod tests {
  use super::{
    LAPLACE_KINK_TOLERANCE, StanLinearObjective, constrained_stationarity_residual,
    evaluate_map_objective, laplace_stationarity_residual,
  };
  use crate::mixed_map::ComponentMode;
  use crate::reference_fixtures::{modes, numbers};
  use crate::stan::optimizer::{NewtonTermination, finite_difference_hessian};

  fn termination_name(
    attempts: &crate::stan::linear_optimizer::LinearOptimizationAttempts,
  ) -> &'static str {
    use crate::stan::lbfgs::LbfgsTermination as L;
    use crate::stan::linear_optimizer::LinearOptimizationAttempts as A;
    match attempts {
      A::Newton { termination, .. } | A::NewtonFallback { termination, .. } => match termination {
        NewtonTermination::ObjectiveChange => "objective-change",
        NewtonTermination::IterationLimit => "iteration-limit",
        NewtonTermination::NoProgress => "no-progress",
      },
      A::Lbfgs { termination, .. } => match termination {
        L::AbsoluteObjective => "absolute-objective",
        L::RelativeObjective => "relative-objective",
        L::AbsoluteGradient => "absolute-gradient",
        L::RelativeGradient => "relative-gradient",
        L::ParameterChange => "parameter-change",
        L::IterationLimit => "iteration-limit",
      },
    }
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn linear_policy_and_lbfgs_match_the_frozen_executable() {
    use crate::stan::lbfgs::{LbfgsControls, LbfgsSettings};
    use crate::stan::linear_optimizer::NewtonFallback;
    use crate::stan::linear_optimizer::{
      LinearOptimizationAttempts as A, LinearOptimizationError, LinearOptimizerChoice as C,
      LinearOptimizerOptions,
    };
    use crate::stan::optimizer::StanOptimizerError;
    let fixture = reference();
    let tolerances = &fixture["tolerances"];
    let mut termination_mismatches = Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
      let design = numbers(&case["design"]);
      let target = numbers(&case["target"]);
      let priors = numbers(&case["featurePriors"]);
      let modes = modes(&case["featureModes"]);
      let points = case["changepointCount"].as_u64().unwrap() as usize;
      let objective = StanLinearObjective::new(
        &design,
        &target,
        &numbers(&case["changepointTimes"]),
        &priors,
        &modes,
        case["changepointPrior"].as_f64().unwrap(),
      )
      .unwrap();
      let raw = &case["lbfgsControls"];
      let defaults = LbfgsSettings::default();
      let settings = LbfgsSettings {
        history_size: raw["history_size"]
          .as_u64()
          .map(|n| n as usize)
          .unwrap_or(defaults.history_size),
        init_alpha: raw["init_alpha"].as_f64().unwrap_or(defaults.init_alpha),
        tol_obj: raw["tol_obj"].as_f64().unwrap_or(defaults.tol_obj),
        tol_rel_obj: raw["tol_rel_obj"].as_f64().unwrap_or(defaults.tol_rel_obj),
        tol_grad: raw["tol_grad"].as_f64().unwrap_or(defaults.tol_grad),
        tol_rel_grad: raw["tol_rel_grad"]
          .as_f64()
          .unwrap_or(defaults.tol_rel_grad),
        tol_param: raw["tol_param"].as_f64().unwrap_or(defaults.tol_param),
      };
      let controls = LbfgsControls::parse(settings).unwrap();
      let fallback = if case["newtonFallback"].as_bool().unwrap() {
        NewtonFallback::Enabled
      } else {
        NewtonFallback::Disabled
      };
      let choice = match case["requestedAlgorithm"].as_str().unwrap() {
        "auto" => C::Automatic { controls, fallback },
        "Newton" => C::Newton,
        "LBFGS" => C::Lbfgs { controls, fallback },
        _ => panic!("known fixture algorithm"),
      };
      let budget = case["maxIterations"].as_u64().unwrap() as usize;
      if case["expected"]["parameters"].is_array() {
        let reference_value = objective
          .evaluate(&numbers(&case["expected"]["parameters"]))
          .unwrap()
          .value;
        assert!(
          (reference_value - case["expected"]["logDensity"].as_f64().unwrap()).abs() <= 1e-4,
          "{} reference-state density {reference_value} vs {}",
          case["id"],
          case["expected"]["logDensity"]
        );
      }
      let options = LinearOptimizerOptions::parse(budget, choice).unwrap();
      let model_fit = objective.fit_model(options.clone());
      let fit = objective.fit_stan(options);
      if case["expected"]["failure"].is_string() {
        assert_eq!(
          model_fit.as_ref().err(),
          fit.as_ref().err(),
          "{}",
          case["id"]
        );
        assert_eq!(
          fit,
          Err(LinearOptimizationError::Optimizer(
            StanOptimizerError::LineSearchFailure { iterations: 1 }
          )),
          "{}",
          case["id"]
        );
        continue;
      }
      let fit = fit.unwrap_or_else(|error| panic!("{}: {error:?}", case["id"]));
      let method = match fit.attempts {
        A::Lbfgs { .. } => "LBFGS",
        _ => "Newton",
      };
      assert_eq!(
        method,
        case["returnedAlgorithm"].as_str().unwrap(),
        "{}",
        case["id"]
      );
      assert_eq!(
        matches!(fit.attempts, A::NewtonFallback { .. }),
        case["attempts"].as_array().unwrap().len() == 2,
        "{}",
        case["id"]
      );
      let model_fit = model_fit.unwrap();
      assert_eq!(model_fit.optimization, fit.summary(), "{}", case["id"]);
      assert_eq!(
        model_fit.optimization.attempt_count,
        case["attempts"].as_array().unwrap().len()
      );
      assert_eq!(model_fit.objective, -fit.evaluation.value);
      assert!(model_fit.stationarity_residual.is_finite());
      assert!(model_fit.stationarity_residual >= 0.0);
      let (coefficients, noise) = objective.coefficients(&fit.parameters).unwrap();
      assert_eq!(model_fit.coefficients, coefficients);
      assert_eq!(model_fit.noise_scale, noise);
      eprintln!("{} {:?}", case["id"], fit.attempts);
      if termination_name(&fit.attempts) != case["expected"]["termination"].as_str().unwrap() {
        termination_mismatches.push(format!(
          "{}: {} vs {}",
          case["id"],
          termination_name(&fit.attempts),
          case["expected"]["termination"]
        ));
      }
      assert!(
        (fit.evaluation.value - case["expected"]["logDensity"].as_f64().unwrap()).abs()
          <= tolerances["fitLogDensityAbsolute"].as_f64().unwrap(),
        "{} density {} vs {}",
        case["id"],
        fit.evaluation.value,
        case["expected"]["logDensity"]
      );
      let (coefficients, noise) = objective.coefficients(&fit.parameters).unwrap();
      assert!(
        (noise - case["expected"]["noise"].as_f64().unwrap()).abs()
          <= tolerances["noiseAbsolute"].as_f64().unwrap(),
        "{} noise",
        case["id"]
      );
      if budget == 1 {
        for (actual, expected) in fit
          .parameters
          .iter()
          .zip(numbers(&case["expected"]["parameters"]))
        {
          assert!(
            (actual - expected).abs() <= tolerances["oneStepParameterAbsolute"].as_f64().unwrap(),
            "{} one-step {actual} vs {expected}",
            case["id"]
          );
        }
      }
      let width = 2 + points + priors.len();
      for (row, expected) in design
        .chunks_exact(width)
        .zip(numbers(&case["expected"]["predictions"]))
      {
        let trend = row[..2 + points]
          .iter()
          .zip(&coefficients)
          .map(|(a, b)| a * b)
          .sum::<f64>();
        let mut additive = 0.0;
        let mut factor = 1.0;
        for (column, mode) in modes.iter().enumerate() {
          let index = 2 + points + column;
          match mode {
            ComponentMode::Additive => additive += row[index] * coefficients[index],
            ComponentMode::Multiplicative => factor += row[index] * coefficients[index],
          }
        }
        assert!(
          (trend * factor + additive - expected).abs()
            <= tolerances["predictionAbsolute"].as_f64().unwrap(),
          "{} prediction",
          case["id"]
        );
      }
    }
    assert!(
      termination_mismatches.is_empty(),
      "{termination_mismatches:?}"
    );
  }

  fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!(
      "../../../integration/fixtures/prophet-1.4.0/stan-linear-optimizer.json"
    ))
    .unwrap()
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn stan_adds_one_after_the_multiplicative_product() {
    let design = [1.0, 0.0, -1e16, 1e16, 1.0, 1.0, -1e16, 1e16];
    let objective = StanLinearObjective::new(
      &design,
      &[2.0, 2.0],
      &[],
      &[1.0, 1.0],
      &[ComponentMode::Multiplicative; 2],
      0.05,
    )
    .unwrap();

    // The two columns cancel. Adding one beforehand would lose it to rounding.
    let state = [0.0, 2.0, 0.0, 0.0, 1.0, 1.0];
    let evaluation = objective.evaluate(&state).unwrap();
    assert_eq!(evaluation.gradient[1], -(2.0 * 0.2) * 0.2);
    assert_eq!(&evaluation.gradient[4..], &[-1.0, -1.0]);
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn stan_density_gradient_and_curvature_match_the_frozen_executable() {
    let fixture = reference();
    let tolerances = &fixture["tolerances"];

    for case in fixture["cases"].as_array().unwrap() {
      let design = numbers(&case["design"]);
      let target = numbers(&case["target"]);
      let priors = numbers(&case["featurePriors"]);
      let modes = modes(&case["featureModes"]);
      let objective = StanLinearObjective::new(
        &design,
        &target,
        &numbers(&case["changepointTimes"]),
        &priors,
        &modes,
        case["changepointPrior"].as_f64().unwrap(),
      )
      .unwrap();

      for (actual, expected) in objective
        .initial_parameters()
        .iter()
        .zip(numbers(&case["initialParameters"]))
      {
        assert!(
          (actual - expected).abs() < 1e-10,
          "{} initialization",
          case["id"]
        );
      }

      for probe in case["probes"].as_array().unwrap() {
        let parameters = numbers(&probe["parameters"]);
        let evaluation = objective.evaluate(&parameters).unwrap();
        assert!(
          (evaluation.value - probe["logDensity"].as_f64().unwrap()).abs()
            <= tolerances["valueAbsolute"].as_f64().unwrap(),
          "{} density",
          case["id"]
        );

        for (actual, expected) in evaluation.gradient.iter().zip(numbers(&probe["gradient"])) {
          assert!(
            (actual - expected).abs() <= tolerances["gradientAbsolute"].as_f64().unwrap(),
            "{} gradient: {actual} versus {expected}",
            case["id"]
          );
        }

        let hessian =
          finite_difference_hessian(&parameters, &|point| objective.evaluate(point)).unwrap();

        for (actual, expected) in hessian.iter().zip(numbers(&probe["curvature"])) {
          assert!(
            (actual - expected).abs() <= tolerances["curvatureAbsolute"].as_f64().unwrap(),
            "{} curvature: {actual} versus {expected}",
            case["id"]
          );
        }
      }
    }
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn newton_fits_match_the_frozen_executable_including_mixed_and_dummy_parameters() {
    let fixture = reference();
    let tolerances = &fixture["tolerances"];

    for case in fixture["cases"].as_array().unwrap() {
      if !case["id"].as_str().unwrap().starts_with("newton-") {
        continue;
      }
      let design = numbers(&case["design"]);
      let target = numbers(&case["target"]);
      let priors = numbers(&case["featurePriors"]);
      let modes = modes(&case["featureModes"]);
      let changepoints = case["changepointCount"].as_u64().unwrap() as usize;
      let objective = StanLinearObjective::new(
        &design,
        &target,
        &numbers(&case["changepointTimes"]),
        &priors,
        &modes,
        case["changepointPrior"].as_f64().unwrap(),
      )
      .unwrap();
      let budget = case["maxIterations"].as_u64().unwrap() as usize;
      let fitted = objective.fit_newton(budget).unwrap();
      let expected = &case["expected"];
      assert!(fitted.iterations <= budget);
      assert!(
        (fitted.evaluation.value - expected["logDensity"].as_f64().unwrap()).abs()
          <= tolerances["fitLogDensityAbsolute"].as_f64().unwrap(),
        "{} density: {} versus {}",
        case["id"],
        fitted.evaluation.value,
        expected["logDensity"]
      );

      if budget == 1 {
        assert_eq!(fitted.termination, NewtonTermination::IterationLimit);
        for (actual, expected) in fitted
          .parameters
          .iter()
          .zip(numbers(&expected["parameters"]))
        {
          assert!(
            (actual - expected).abs() <= tolerances["oneStepParameterAbsolute"].as_f64().unwrap(),
            "{} one-step: {actual} versus {expected}",
            case["id"]
          );
        }
      } else {
        assert_eq!(fitted.termination, NewtonTermination::ObjectiveChange);
      }

      let (coefficients, noise) = objective.coefficients(&fitted.parameters).unwrap();
      assert!(
        (noise - expected["noise"].as_f64().unwrap()).abs()
          <= tolerances["noiseAbsolute"].as_f64().unwrap(),
        "{} noise",
        case["id"]
      );

      // Independently project returned public coefficients, including folded
      // slope in no-candidate models, rather than reuse the optimizer evaluator.
      let width = 2 + changepoints + priors.len();

      for (row, expected) in design
        .chunks_exact(width)
        .zip(numbers(&expected["predictions"]))
      {
        let trend = row[..2 + changepoints]
          .iter()
          .zip(&coefficients)
          .map(|(x, theta)| x * theta)
          .sum::<f64>();
        let mut additive = 0.0;
        let mut factor = 1.0;

        for (column, mode) in modes.iter().enumerate() {
          let index = 2 + changepoints + column;
          let contribution = row[index] * coefficients[index];

          match mode {
            ComponentMode::Additive => additive += contribution,
            ComponentMode::Multiplicative => factor += contribution,
          }
        }

        assert!(
          (trend * factor + additive - expected).abs()
            <= tolerances["predictionAbsolute"].as_f64().unwrap(),
          "{} prediction",
          case["id"]
        );
      }
    }
  }

  #[test]
  fn isolates_likelihood_priors_and_laplace_stationarity() {
    let evaluation = evaluate_map_objective(
      2,
      4,
      1,
      &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, -1.0],
      &[1.0, 2.0],
      &[0.5, 0.25, 0.0, 0.1],
      &[2.0],
      0.05,
      0.5,
    )
    .expect("the hand-authored objective is finite");

    assert!(evaluation.objective.is_finite());
    assert!(evaluation.residual_sum_squares > 0.0);
    assert_eq!(evaluation.smooth_gradient.len(), 4);
    assert!(evaluation.stationarity_residual >= 0.0);
  }

  #[test]
  fn smooth_derivatives_match_central_finite_differences() {
    let design = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, -1.0];
    let target = [1.0, 2.0];
    let coefficients = [0.5, 0.25, 0.2, 0.1];
    let evaluate = |point: &[f64], sigma: f64| {
      evaluate_map_objective(2, 4, 1, &design, &target, point, &[2.0], 0.05, sigma).unwrap()
    };
    let evaluation = evaluate(&coefficients, 0.5);
    let step = 1e-6;

    for column in [0, 1, 3] {
      let mut lower = coefficients;
      let mut upper = coefficients;
      lower[column] -= step;
      upper[column] += step;
      let finite_difference =
        (evaluate(&upper, 0.5).objective - evaluate(&lower, 0.5).objective) / (2.0 * step);

      assert!((finite_difference - evaluation.smooth_gradient[column]).abs() < 1e-5);
    }

    let noise_difference = (evaluate(&coefficients, 0.5 + step).objective
      - evaluate(&coefficients, 0.5 - step).objective)
      / (2.0 * step);

    assert!((noise_difference - evaluation.noise_derivative).abs() < 1e-5);
  }

  #[test]
  fn accepts_a_zero_delta_inside_its_subgradient_interval() {
    let evaluation = evaluate_map_objective(
      2,
      3,
      1,
      &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
      &[0.0, 0.0],
      &[0.0, 0.0, 0.0],
      &[],
      0.05,
      0.5,
    )
    .unwrap();

    assert_eq!(evaluation.smooth_gradient[2], 0.0);
  }

  #[test]
  fn near_zero_deltas_use_the_laplace_subgradient_regardless_of_sign() {
    // basic-96-auto-minmax endpoints: Python stops at +4.337e-11 and Effect at
    // -1.856e-9 with the same smooth derivative. Neither violates KKT.
    let smooth = 11.39111;
    let prior = 0.05;
    let positive = laplace_stationarity_residual(4.337e-11, smooth + 1.0 / prior, prior);
    let negative = laplace_stationarity_residual(-1.856e-9, smooth - 1.0 / prior, prior);

    assert_eq!(positive, 0.0);
    assert_eq!(negative, 0.0);
    assert_eq!(laplace_stationarity_residual(0.0, smooth, prior), 0.0);
    assert!((laplace_stationarity_residual(0.0, 25.0, prior) - 5.0).abs() < 1e-12);
    assert!((laplace_stationarity_residual(1e-9, 25.0 + 1.0 / prior, prior) - 5.0).abs() < 1e-12);
  }

  #[test]
  fn deltas_beyond_the_kink_tolerance_keep_their_complete_derivative() {
    let prior = 0.05;
    let delta = 2.0 * LAPLACE_KINK_TOLERANCE;
    let complete = 11.39111 + 1.0 / prior;

    assert_eq!(
      laplace_stationarity_residual(delta, complete, prior),
      complete
    );
    assert_eq!(laplace_stationarity_residual(-delta, -3.5, prior), 3.5);
  }

  #[test]
  fn constrained_residual_does_not_depend_on_near_zero_delta_sign() {
    // Log-density gradients from Stan: the Laplace term is -sign(delta)/prior.
    let prior = 0.05;
    let smooth_log_density = -11.39111;
    let residual = |delta: f64| {
      let laplace = if delta == 0.0 {
        0.0
      } else {
        -delta.signum() / prior
      };
      constrained_stationarity_residual(
        &[0.0, 0.0, delta, 0.0],
        &[0.25, -0.5, smooth_log_density + laplace, 0.0],
        3,
        1.0,
        prior,
      )
      .unwrap()
    };

    assert_eq!(residual(4.337e-11), 0.5);
    assert_eq!(residual(-1.856e-9), 0.5);
    assert_eq!(residual(0.0), 0.5);
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn flat_density_retains_prophet_private_coordinates() {
    use crate::stan::linear_optimizer::StanMapObjective;

    let target = [0.5, 0.75, 0.25, 1.0];
    let design = [1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.5, 1.0, 0.0, 0.0];
    let modes = [ComponentMode::Additive];
    let flat = super::StanFlatObjective::new(&design, &target, 0, &[10.0], &modes, 0.05).unwrap();
    let linear = StanLinearObjective::new(&design, &target, &[], &[10.0], &modes, 0.05).unwrap();

    assert_eq!(flat.parameter_count(), 5);
    assert_eq!(flat.initial_parameters(), vec![0.0, 0.625, 0.0, 0.0, 0.0]);
    assert_eq!(flat.log_density_constant(), linear.log_density_constant());

    let point = [0.0, 0.6, 0.0, -1.2, 0.3];
    let reduced = flat.evaluate(&point).unwrap();
    let complete = linear.evaluate(&[0.0, 0.6, 0.0, -1.2, 0.3]).unwrap();

    assert_eq!(reduced.value, complete.value);
    for (actual, expected) in reduced.gradient.iter().zip(&complete.gradient) {
      assert!((actual - expected).abs() <= 1e-12);
    }
    assert_eq!((complete.gradient[0], complete.gradient[2]), (0.0, 0.0));

    let fit = flat
      .fit_model(crate::stan::linear_optimizer::LinearOptimizerOptions::default())
      .unwrap();

    assert_eq!(fit.coefficients[1], 0.0);
    assert!(fit.coefficients[0].is_finite() && fit.coefficients[2].is_finite());

    let sloped = [1.0, 0.0, 1.0, 1.0, 0.5, -1.0, 1.0, 0.0, 0.5, 1.0, 0.0, 0.0];

    assert!(super::StanFlatObjective::new(&sloped, &target, 0, &[10.0], &modes, 0.05).is_err());
  }

  /// One frozen differential input and the objective Effect builds for its growth.
  struct SameStateCase {
    value: serde_json::Value,
    design: Vec<f64>,
    target: Vec<f64>,
    changepoints: Vec<f64>,
    priors: Vec<f64>,
    modes: Vec<ComponentMode>,
  }

  impl SameStateCase {
    fn load() -> Vec<Self> {
      let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../integration/fixtures/prophet-1.4.0/stan-differential-same-state.json"
      ))
      .unwrap();

      fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| {
          let times = numbers(&value["times"]);
          let changepoints = numbers(&value["changepointTimes"]);
          let features = numbers(&value["features"]);
          let priors = numbers(&value["featurePriors"]);
          let flat = value["growth"] == "flat";
          let mut design = Vec::new();

          // Flat rows are `[1, 0, features...]`; the objective adds its own delta columns.
          for (row, time) in times.iter().enumerate() {
            design.push(1.0);
            design.push(if flat { 0.0 } else { *time });

            if !flat {
              design.extend(changepoints.iter().map(|point| (time - point).max(0.0)));
            }

            design.extend_from_slice(&features[row * priors.len()..(row + 1) * priors.len()]);
          }

          Self {
            design,
            target: numbers(&value["target"]),
            changepoints,
            modes: modes(&value["featureModes"]),
            priors,
            value: value.clone(),
          }
        })
        .collect()
    }

    fn flat(&self) -> Option<super::StanFlatObjective<'_>> {
      (self.value["growth"] == "flat").then(|| {
        super::StanFlatObjective::new(
          &self.design,
          &self.target,
          self.changepoints.len(),
          &self.priors,
          &self.modes,
          self.value["changepointPrior"].as_f64().unwrap(),
        )
        .unwrap()
      })
    }

    fn objective(&self) -> Box<dyn crate::stan::linear_optimizer::StanMapObjective + '_> {
      match self.flat() {
        Some(flat) => Box::new(flat),
        None => Box::new(
          StanLinearObjective::new(
            &self.design,
            &self.target,
            &self.changepoints,
            &self.priors,
            &self.modes,
            self.value["changepointPrior"].as_f64().unwrap(),
          )
          .unwrap(),
        ),
      }
    }
  }

  #[test]
  fn differential_inputs_match_pinned_stan_density_and_every_gradient_component() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
      "../../../integration/fixtures/prophet-1.4.0/stan-differential-same-state.json"
    ))
    .unwrap();
    let tolerance = fixture["tolerances"]["relative"].as_f64().unwrap();
    let close =
      |actual: f64, expected: f64| (actual - expected).abs() <= tolerance * expected.abs();

    for case in SameStateCase::load() {
      let objective = case.objective();
      let seed = &case.value["seed"];
      let changepoints = case.value["internalChangepointCount"].as_u64().unwrap() as usize;

      assert_eq!(
        objective.parameter_count(),
        3 + changepoints + case.priors.len(),
        "{seed}: Effect must optimize Stan's complete parameter vector"
      );

      for (actual, expected) in objective
        .initial_parameters()
        .into_iter()
        .zip(numbers(&case.value["initialParameters"]))
      {
        assert!(
          close(actual, expected),
          "{seed}: initial {actual} vs {expected}"
        );
      }

      for probe in case.value["probes"].as_array().unwrap() {
        let evaluation = objective.evaluate(&numbers(&probe["parameters"])).unwrap();
        let expected = probe["logDensity"].as_f64().unwrap();

        assert!(
          close(evaluation.value, expected),
          "{seed}: density {} vs {expected}",
          evaluation.value
        );

        for (index, (actual, expected)) in evaluation
          .gradient
          .iter()
          .zip(numbers(&probe["gradient"]))
          .enumerate()
        {
          assert!(
            close(*actual, expected),
            "{seed}: gradient {index} {actual} vs {expected}"
          );
        }
      }
    }
  }

  #[test]
  fn flat_newton_moves_prior_only_coordinates_through_its_numerical_hessian() {
    use crate::stan::linear_optimizer::StanMapObjective;

    let mut checked = 0;

    for case in SameStateCase::load() {
      let Some(flat) = case.flat() else { continue };
      let seed = &case.value["seed"];
      let sigma_index = 2 + case.value["internalChangepointCount"].as_u64().unwrap() as usize;
      let initial = flat.initial_parameters();
      let dimension = initial.len();
      let hessian = finite_difference_hessian(&initial, &|point| flat.evaluate(point)).unwrap();

      // In exact arithmetic k and delta decouple; Stan's stencil leaves rounding cross terms.
      for row in (0..sigma_index).filter(|row| *row != 1) {
        assert!(
          (0..dimension).any(|column| column != row && hessian[row * dimension + column] != 0.0),
          "{seed}: prior-only coordinate {row} should couple through the stencil"
        );
      }

      let fit = flat.fit_newton(10_000).unwrap();

      assert_eq!(fit.parameters.len(), dimension);
      assert!(
        fit.parameters[..sigma_index]
          .iter()
          .enumerate()
          .any(|(index, value)| index != 1 && *value != 0.0),
        "{seed}: Newton should be free to move k or delta off zero"
      );
      checked += 1;
    }

    assert_eq!(checked, 2);
  }
}

#[cfg(test)]
mod newton_parity;
