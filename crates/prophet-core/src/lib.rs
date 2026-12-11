#![doc = include_str!("../README.md")]
//!
//! ## API
//!
//! Use [`prophet`] for fitting and prediction, [`diagnostics`] for evaluation, and
//! [`future`] for forecast timestamps.

pub mod diagnostics;
pub mod future;
pub mod prophet;

// These low-level modules and aliases are internal and may change in any release.
#[doc(hidden)]
pub mod additional_features;
#[doc(hidden)]
pub mod flat_map;
#[doc(hidden)]
pub mod fourier;
#[doc(hidden)]
pub mod logistic_map;
#[doc(hidden)]
pub mod logistic_mcmc;
#[doc(hidden)]
pub mod map_objective;
#[doc(hidden)]
pub mod map_uncertainty;
#[doc(hidden)]
pub mod mixed_map;
#[doc(hidden)]
pub mod mixed_mcmc;
#[doc(hidden)]
pub mod piecewise_linear;
#[doc(hidden)]
pub mod piecewise_map;
#[doc(hidden)]
pub mod posterior_uncertainty;
#[doc(hidden)]
pub mod seasonality;
#[doc(hidden)]
pub mod stan;
#[doc(hidden)]
pub mod target_scaling;
#[doc(hidden)]
pub use stan::{
  lbfgs as stan_lbfgs, linear_optimizer as stan_linear_optimizer, optimizer as stan_optimizer,
};

mod calendar;
mod compensated_sum;
mod pairwise_sum;
mod quantile;
#[cfg(feature = "serde")]
mod serde_float;
mod simulation_rng;
mod symmetric_eigen;

#[cfg(test)]
mod reference_fixtures;

#[cfg(test)]
mod warm_start_fixtures;
