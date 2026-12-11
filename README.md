# prophet-rs

[Prophet](https://facebook.github.io/prophet/) time-series forecasting in pure Rust, without Stan.

The forecasting crate is `crates/prophet-core`, extracted from
[effect-prophet](https://github.com/jer-k/effect-prophet). It isn't published yet.

```sh
cargo test
```

Tests check results against Python Prophet 1.4.0 using the reference data in
`integration/fixtures/prophet-1.4.0`.

## Saving fitted models

Enable the optional `serde` feature to save and load a fitted model. With
`serde_json`, enable its `float_roundtrip` feature to read fitted floats exactly.
The versioned format is specific to this crate.

## Country holidays

Use `prophet_holidays::country_holidays("US", &history)` to populate
`Prophet::holidays` from training timestamps in epoch milliseconds.
`prophet_holidays::supported_country_codes()` lists the codes and aliases.
The separate `crates/prophet-holidays` crate embeds an offline snapshot for
1995–2060, with known coverage gaps.
