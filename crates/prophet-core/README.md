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

## Saving fitted models

Enable the optional `serde` feature to save and load a fitted model. With
`serde_json`, enable its `float_roundtrip` feature to read fitted floats exactly.
The versioned format is specific to this crate.
