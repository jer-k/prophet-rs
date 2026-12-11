# prophet-rs

[Prophet](https://facebook.github.io/prophet/) time-series forecasting in pure Rust, without Stan.

The forecasting code was extracted from
[effect-prophet](https://github.com/jer-k/effect-prophet).

- [prophet-core](crates/prophet-core/README.md) fits, forecasts, and evaluates models.
- [prophet-holidays](crates/prophet-holidays/README.md) adds offline country calendars.

```sh
cargo test --workspace --all-features
```

Tests check results against Python Prophet 1.4.0 using the reference data in
`crates/prophet-core/tests/fixtures/prophet-1.4.0`.

Compare forecast intervals with Python Prophet's `predict(vectorized=False)`,
which also simulates future changepoints in continuous time. The default Python
simulation uses the forecast grid and can give narrower intervals on sparse dates.

Cross-validation standardizes regressors within each fold. Python Prophet can
reuse full-model statistics for regressors that are constant within a fold.
Rust keeps input order for tied horizons, which can affect rolling MDAPE when a
window splits a tied group. A seed reproduces draws on the same target, with
possible last-bit differences between native and wasm32.

## Benchmarks

The [benchmark guide](benchmark/README.md) covers the Docker comparison with Python Prophet 1.4.0
and the seed-based differential runner. Node is used for these development tools.
