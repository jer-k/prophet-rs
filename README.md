# prophet-rs

[Prophet](https://facebook.github.io/prophet/) time-series forecasting in pure Rust, without Stan.

The crate is `crates/prophet-core`, extracted from
[effect-prophet](https://github.com/jer-k/effect-prophet). It isn't published yet.

```sh
cargo test
```

Tests check results against Python Prophet 1.4.0 using the reference data in
`integration/fixtures/prophet-1.4.0`.
