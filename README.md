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
`integration/fixtures/prophet-1.4.0`.

## Benchmarks

The [benchmark guide](benchmark/README.md) covers the Docker comparison with Python Prophet 1.4.0
and the seed-based differential runner. Node is used for these development tools.
