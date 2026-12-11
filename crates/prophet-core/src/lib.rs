//! Prophet time-series forecasting in pure Rust, without Stan.
//!
//! ```
//! use prophet_core::prophet::{IntervalOptions, Prophet, Rows};
//!
//! const DAY: i64 = 86_400_000;
//! let history: Vec<i64> = (0..120).map(|day| day * DAY).collect();
//! let sales: Vec<f64> = (0..120).map(|day| f64::from(100 + day + day % 7 * 5)).collect();
//!
//! let model = Prophet::default().fit(&Rows::new(&history), &sales)?;
//!
//! let next_week: Vec<i64> = (120..127).map(|day| day * DAY).collect();
//! let (forecast, intervals) =
//!   model.predict_with_intervals(&Rows::new(&next_week), IntervalOptions::default())?;
//!
//! assert_eq!(forecast.yhat.len(), 7);
//! assert!(intervals.yhat_lower[0] < forecast.yhat[0]);
//! # Ok::<(), prophet_core::prophet::Error>(())
//! ```
//!
//! Use [`prophet`] for fitting and prediction, [`diagnostics`] for evaluation, and
//! [`future`] for forecast timestamps.

pub mod additional_features;
mod calendar;
mod compensated_sum;
pub mod diagnostics;
pub mod flat_map;
pub mod fourier;
pub mod future;
pub mod logistic_map;
pub mod logistic_mcmc;
pub mod map_objective;
pub mod map_uncertainty;
pub mod mixed_map;
pub mod mixed_mcmc;
mod pairwise_sum;
pub mod piecewise_linear;
pub mod piecewise_map;
pub mod posterior_uncertainty;
pub mod prophet;
mod quantile;
pub mod seasonality;
#[cfg(feature = "serde")]
mod serde_float;
mod simulation_rng;
pub mod stan;
mod symmetric_eigen;
pub mod target_scaling;

#[cfg(test)]
mod reference_fixtures;

// Preserve the original public Rust module paths.
pub use stan::{
  lbfgs as stan_lbfgs, linear_optimizer as stan_linear_optimizer, optimizer as stan_optimizer,
};
