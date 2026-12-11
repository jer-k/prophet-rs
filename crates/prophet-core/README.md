# prophet-core

Prophet time-series forecasting in pure Rust, without Stan.

## Quick start

Fit daily observations and forecast the next week. Timestamps are epoch milliseconds.

```rust
use prophet_core::prophet::{Error, IntervalOptions, Prophet, Rows};

fn main() -> Result<(), Error> {
  const DAY: i64 = 86_400_000;
  let history: Vec<i64> = (0..120).map(|day| day * DAY).collect();
  let sales: Vec<f64> = (0..120).map(|day| f64::from(100 + day + day % 7 * 5)).collect();
  let model = Prophet::default().fit(&Rows::new(&history), &sales)?;

  let next_week: Vec<i64> = (120..127).map(|day| day * DAY).collect();
  let (forecast, intervals) =
    model.predict_with_intervals(&Rows::new(&next_week), IntervalOptions::default())?;

  assert_eq!(forecast.yhat.len(), 7);
  assert!(intervals.yhat_lower[0] < forecast.yhat[0]);
  Ok(())
}
```

## Model options

Start with the default configuration and set the public fields you need.

```rust
use prophet_core::prophet::{BuiltIn, Prophet};

let mut config = Prophet::default();
config.weekly = BuiltIn::Off;
```

## Comparing with Python Prophet

Compare simulated intervals with Python Prophet's `predict(vectorized=False)`. Both
simulate future Poisson changepoints in continuous time. Python's default vectorized
simulation places changes on the forecast grid and can give much narrower intervals
when forecast dates are sparse.

Cross-validation standardizes regressors using each fold's training rows. Python
Prophet can retain the full model's statistics when a regressor is constant within a
fold.

Country holiday names are selected again from each fold's training years. Custom
holidays remain available in every fold, including dates after the cutoff.

Rolling metrics preserve input order among forecasts with equal horizons. Python
Prophet uses an unstable sort, so MDAPE can differ when a window splits a tied group.

With the same seed, posterior and interval draws are reproducible on the same target.
Native and wasm32 draws can differ in the last bits.

## Saving fitted models

Enable the optional `serde` feature to save and load a fitted model. With
`serde_json`, enable its `float_roundtrip` feature to read fitted floats exactly.
The versioned format is specific to this crate.
