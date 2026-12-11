# Benchmark measurement contracts

Declarations and tolerances live in [the case catalog](../CASES.md); observed outcomes live in
[retained results](../results/RESULTS.md). This document defines measurement interpretation,
not another source of case declarations or current pass counts.

## Correctness before timing

Shared deterministic rows include every regressor, condition, bound and future timestamp.
Configured-feature adapters disable built-in seasonalities and use the declared priors, scaling,
and changepoints. Both adapters use the default optimizer policy. Logistic growth-only probes instead leave actual fitting and
built-in seasonality defaults untouched; their resolved metadata is checked against Python.
See the [logistic reconciliation inventory](../cases/growth/logistic/README.md). Python numeric target/capacity/floor/regressor columns are
explicit float64, matching Rust f64 values without changing source values; masks stay boolean.
Events map to Prophet holiday DataFrames, regressor standardization maps to False/auto/True,
and conditional seasonalities retain their names, modes and masks.

Local checks cover component reconstruction `value = trend * (1 + multiplicative) + additive`,
conditional zeros, event activations, regressor transforms/coefficients, model kind, changepoints
and scaling. Before comparing any original or restored forecast, the TypeScript report validates
its requested row count and order, named components and modes, noise evidence where applicable,
and finite values. The report then compares public JSON round trips and fresh-process restoration
with the original forecast and applies the declared cross-language tolerances before admitting
samples.

Python treats CmdStan signals and missing or malformed optimizer CSVs as worker failures. A
signal aborts the fit before Prophet's Newton fallback. Every warm fit warmup and sample checks
the optimizer output against the fitted design's indexed beta and delta dimensions and
requires finite parameters and positive `sigma_obs`. The harness runs these checks after the
warm-operation timer ends.

Linear and logistic cases gate fitted outputs. Normalized noise differences remain subject to
the declared investigation threshold. The documented Rust API does not expose MAP
objective or stationarity evidence, so those two comparisons are omitted.

## Direct fitting and lifecycle boundaries

| Phase                              | Included                                                                    | Excluded               |
| ---------------------------------- | --------------------------------------------------------------------------- | ---------------------- |
| `adapter-input-conversion`         | Shared JSON rows to public objects/DataFrames                               | Reads and JSON parsing |
| `warm-fit`                         | Fresh configuration, parsing, preprocessing and complete public fit         | Adapter conversion     |
| `warm-predict`                     | Public row alignment, features, numerical prediction and returned output    | Fit and conversion     |
| `warm-fit-predict`                 | Complete fit then prediction                                                | Adapter conversion     |
| `warm-fit-predict-with-conversion` | Conversion, fit and prediction                                              | Reads and JSON parsing |
| `cold-first-forecast`              | Fresh process/imports, conversion, fit, prediction and protocol output      | Docker startup/build   |
| `model-json-encode`                | Public model encode/stringify                                               | Report serialization   |
| `model-json-decode`                | Parse/public model decode                                                   | File reads             |
| `fresh-process-restored-predict`   | Fresh imports, model decode, row conversion, prediction and protocol output | Fit/Docker startup     |

## Country calendars

Country declarations are owned by [the holiday suite](../cases/holidays/README.md). Python calls
real `add_country_holidays` with the declared prior/mode and pinned provider. Country correctness
also compares canonical selection/provider metadata, represented training years, ordered frozen
columns and binary training/future activations. Exact observed/estimated suffixes and ignored
future-only names are retained. Grouped effects and fresh-process persistence gate timing.
Country fit phases include `prophet_holidays::country_holidays`, which selects the names seen
in training years and supplies their dates from the bundled snapshot. Warm and restored
prediction use the fitted dates. The report verifies the bundled manifest's declared snapshot ID.
Explicit controls use independently generated dates from the
same provider for the represented years. Model sizes count bytes of public JSON.

## Uncertainty

Uncertainty phases use the same workers, eligibility gate and reports. Warm public calls exclude
fit, file reads, JSON parsing and adapter conversion. Cold calls include fresh imports, conversion,
fit and first uncertainty call; restored calls include imports, decoding and uncertainty but not
fit. Input conversion and model persistence have their own phases.

Python measures scalar `predict(vectorized=False)`. Rust measures `predict_with_intervals`.
Each uses its own seeded draws. The Rust API returns bounds and so omits the same-draw quantile
reconstruction check. Python resets NumPy's seed for each call and retains its reduction check.
Both sides check finite ordered bounds, dimensions, public-model replay and interval agreement
within the original allowance.

## Full Bayesian fitting

Sampled cases fit with Rust's `Sampling` configuration and Python's `Prophet(mcmc_samples=...)` with
`fit(seed=..., chains=...)`. Both run Stan's adaptive NUTS with CmdStan's default settings and
Python's split of `samples // 2` warmup and kept iterations per chain, so the work is the same, but
their chains can't match draw for draw: the comparison is `equivalent-posterior`. `warm-fit` times
the whole sampler run; Python's progress bars are turned off. Python's `predict` on a posterior also
computes every component's range over the draws, which Rust's `predict` leaves to
`predict_with_intervals`, so `warm-predict` does more work in Python.

Each case also simulates 80% intervals, which both libraries derive from `ceil(samples / draws)`
futures for every draw, with Python's `vectorized=False` path. The report gates:

- **Draws.** The gate checks that both libraries keep `chains × (samples // 2)` draws.
  It checks the path count on Python's sample output. The Rust interval API returns bounds
  without exposing the number of paths used.
- **Posterior means.** Forecasts, trends, components and regressor coefficients are posterior
  means, whose Monte Carlo error shrinks with the posterior's spread. Each may differ by the case's
  `pointWidthFraction` (0.15) of the narrowest value interval either library reports in any run.
  Noise scale keeps its declared 5% relative tolerance.
- **Interval bounds.** The established bound gate, with the Monte Carlo allowance for the
  posterior's draw count rather than its futures: futures from one draw share its parameters.
- **Diagnostics.** Divergences and the largest R-hat over the sampled parameters (CmdStan's
  `summary()` without `lp__` and Prophet's saved trend) are reported. Short chains leave R-hat
  well above 1 in both libraries (about 1.2 to 1.4 with 25 changepoints at `mcmc_samples=300`),
  so the report flags, without failing, only prophet-rs's excess over Python: any extra divergences,
  or an R-hat more than 0.15 higher.

## Anomalies

Anomaly cases are in-sample: the prediction rows are exactly the history, and the uncertainty
controls ask for 99% value intervals from 1,000 scalar paths. Both timers include a fresh public fit, in-sample
interval prediction and the strict `y < yhat_lower | y > yhat_upper` comparison.
`warm-fit` and `warm-uncertainty` time the two portions on their own.

The uncertainty gates apply unchanged. Each adapter also checks that its flags are exactly the
history rows strictly outside the value intervals it projected for the same model, rows and seed,
so the public operation and the projected intervals cannot drift apart. The report then requires
every declared injected outlier to be flagged by both libraries in every run. A row flagged by
only one library is counted, not failed: by the previous check its value lies between the two
libraries' bounds, and the interval gate has already held those bounds to their Monte Carlo
allowance. At 99% that allowance is about 4.5 standard errors of the difference between two
1,000-path estimates of a Gaussian noise quantile. Trend intervals have zero width in-sample,
because simulated trend changes start after the history.

## Diagnostics

The evaluation plan, point and interval timings include adapter input conversion. The
input conversion phase converts the development history once. Python builds a holdout frame
when the holdout operation needs it. Each point or interval CV call converts history and
builds the cutoff plan once, including cold evaluation. Both cross-validation APIs fit each
training prefix using its own target scale. Python's timing also includes the full-history fit
required by its public API. Python uses vectorized
intervals and Rust uses scalar intervals. The gate checks fold, row and actual identities,
point agreement, and finite, ordered interval bounds. Each implementation's projection must
contain the full declared number of assessment rows.

`evaluation-metrics` and `evaluation-metrics-monthly` time built-in metrics on precomputed CV
rows. Python requests MAE, RMSE, SMAPE and MAPE. Rust's public metric operation also calculates
MSE and MDAPE. Every metric-timing case must supply metric parity evidence in each
independent correctness run, with at least one scored point in each horizon unit. The report
sends Python's rows to Rust in the order Python's
horizon sort produced and compares MAE, RMSE, SMAPE, MDAPE and MAPE exactly for both elapsed
and calendar-month horizons. Both libraries omit MAPE if any absolute actual is below `1e-8`.
The verifier compares non-finite scores by their explicit JSON string values `"NaN"`,
`"Infinity"`, and `"-Infinity"`. Missing or mismatched evidence makes the case ineligible for timing.

## Timing, memory and provenance

The Rust adapter measures the documented public API from a locked release build.
Rust uses `std::time::Instant` and Python uses `perf_counter_ns`. Fresh-process timings include
process startup, reading and parsing the case and dataset files, and protocol output. Each
independent run has its own process. Both adapters read the same single-case declaration file,
which the harness writes before starting the workers. Fresh timing requires a complete success
acknowledgement. Fresh restoration and uncertainty replay require valid protocol evidence.
Both coordinators check the absolute deadline before accepting a result and terminate and reap
the case process group on worker exit or timeout. Cold and restoration subprocesses stay in that
group.

Final reporting and retention require one valid measurement with the declared number of samples
for each passing implementation, case, independent run and phase. A retained pass also requires
one valid projection per implementation and independent run, zero raw worker failures for the
case, and timing counts, medians, p90, extrema and peak RSS consistent with the raw samples.
Retention preserves the recorded correctness decision. Small samples provide limited evidence
about tail latency. Absolute timings are descriptive, with no
cross-language rankings or thresholds.

Worker RSS is OS high-water accounting: imports, previous operations and fit/setup contribute.
Country lifecycle/control phases record the same high-water accounting as uncertainty/evaluation.
Python CmdStan child processes are excluded. It measures worker high-water memory across the process lifetime. Cold, heap and process-tree
peaks are unavailable. Source,
lockfile, image, environment and dataset identities are retained so scope limitations remain
visible when comparing runs.
