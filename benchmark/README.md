# Prophet benchmarks

Correctness-gated public API benchmarks for prophet-rs and pinned Python Prophet 1.4.0.
Passing evidence is bounded by each case's contract—not universal compatibility, optimizer
optimality, interval calibration, a speed ranking or a RAM comparison.

## Where things live

| Folder / file                            | Responsibility                                                                    |
| ---------------------------------------- | --------------------------------------------------------------------------------- |
| `tools/`                                 | Runner, adapters, schemas, reports, comparison and retention tools                |
| `tools/runtime/`                         | Compose, pinned Docker builds, Python lockfile and isolated builder configuration |
| `cases/`                                 | Maintained declarations grouped by primary Prophet functionality                  |
| [CASES.md](CASES.md)                     | Generated list of runnable coverage; declarations are not passing evidence        |
| [inputs/](inputs/README.md)              | Committed versioned datasets, complete future covariates and checksum manifests   |
| `results/runs/`                          | Gitignored developer runs, including failures and partial attempts                |
| `results/comparisons/`                   | Gitignored developer comparison reports                                           |
| `results/differential/`                  | Gitignored [differential comparison](#differential-comparison) runs               |
| `results/retained/<scope>/<run-id>/`     | Explicitly reviewed, checked-in evidence                                          |
| `results/baselines.json`                 | Named pointers to retained evidence, never duplicate snapshots                    |
| [results/RESULTS.md](results/RESULTS.md) | Generated human-readable retained outcomes and report links                       |

Scope names describe what was tested. Architecture, emulation, processor, git revision and
build identities belong in manifests/reports, not descriptive directory names. Each retained
scope can contain multiple immutable run IDs.

## Run

Requires Docker with Compose and the Node version in [.tool-versions](../.tool-versions).
Run `npm ci` once to install the development tooling. The private Node package runs the harness
and renders reports. Rust applications and the published crates have no Node dependency.
The two images build the native Rust adapter with `cargo build --release --locked`
and install the pinned Python oracle. Local Python and Rust installations are optional. Committed inputs are used directly:
**running benchmarks never regenerates datasets**. Input bytes are checked before Docker runs,
and adapters verify their recorded identities again before measuring.

```sh
npm run benchmark
npm run benchmark -- --case flat-level-minmax --case evaluation-linear-point
npm run benchmark -- --suite flat
npm run benchmark -- --no-build --case map-events-small
```

Rebuild after source or adapter changes. With `--no-build`, the images for both stages must
already exist. The untimed correctness stage uses `linux/amd64` by default. Timing uses the host
architecture, `linux/arm64` on Apple Silicon and `linux/amd64` on x64. The run manifest and report
record the platform and emulation status for each stage. See [Oracle platform](#oracle-platform)
for the override.

Each run freezes **only selected cases**, including configuration, gates, input hashes and
requested forecast timestamps in order.
Before starting workers, the harness writes a temporary JSON file for each case. Both adapters
read the same file for each fresh process, including cold and restored measurements.
The report checks each worker's original, in-process restored and fresh-process restored
forecast against the case request before comparing values. This requires the complete row
sequence, explicitly configured components in their requested modes, finite values and the
required fitted noise scale. Cases pass the adapter checks and the cross-language eligibility
gate before timing. The final report requires one valid measurement per implementation, case, independent
run and declared phase, with the declared sample count. Missing, duplicate or invalid timing
evidence or a timing worker failure suppresses all timings for the case. The final report keeps
the oracle verdict and lists timing failures separately. Timing failures make the benchmark
command exit with a failure status. Incomplete infrastructure attempts stay local and cannot be
retained as complete evidence.

```text
results/runs/<run-id>/
  manifest.json
  cases.json
  prophet-rs.json
  python-prophet.json
  eligible-cases.json
  report.json
  report.md
```

The two compact adapter JSON files contain raw samples and correctness projections. `report.json` and
`report.md` are derived summaries; no additional `records.jsonl` export or per-run dataset copy
is written. Retained snapshots preserve the original raw adapter records and recorded hashes.

## Replay and compare

Replay freezes the recorded selection/options but runs the **current code/images**, not an
old executable. It verifies exact shared input bytes; it does not regenerate missing inputs.
You can further restrict the recorded selection with `--case`.

```sh
npm run benchmark -- --replay flat-growth
npm run benchmark -- --replay runs/<run-id> --case flat-constant-minmax
npm run benchmark:compare -- flat-growth runs/<new-run-id>
npm run benchmark:compare -- runs/<before-id> runs/<after-id>
```

References are baseline names or `runs/...` / `retained/...` paths relative to `results/`.
Each comparison opens with a **What changed** summary: added and removed cases, outcome and
contract changes, and investigation flags that appeared, cleared or changed value.

Timings are compared for every case that passed in both runs with an unchanged contract and
input, on matching timing platforms, hardware and runtime metadata, using medians recomputed
from all raw samples. Older runs used one platform for both stages. Their recorded platform is
used for timing comparisons.
The header names changed **correctness gates** (`case.ts`, `report.ts`, `report-cli.ts`,
`comparisons.json`, `result.ts`) and a changed **timing harness** (the
Rust and Python adapters). Changed gates alter how outcomes are judged, not
how long work takes, so they never hide timings. A changed harness can shift timings by itself,
so read flagged phases with it in mind.

**Possible regressions** lists phases where every new sample is slower than every old sample and
the median is at least 5% slower; **Possible improvements** is the mirror image. With six samples
per side, an unchanged phase lands in either list by chance about 0.2% of the time. Python Prophet
is pinned, so flagged Python rows point to machine noise rather than a code change.
No cross-language speed ratios are calculated. Dirty-tree comparisons are diagnostic evidence.
Legacy snapshots without frozen cases cannot be replayed or compared with this tool. Historical
`generated/` references map to shared `v1/` inputs only when recorded bytes match; otherwise
restore those inputs under a new immutable version before creating a new declaration.

## Retain reviewed evidence

```sh
npm run benchmark:retain -- <run-id> flat-growth
# Explicitly update that scope's named baseline as well:
npm run benchmark:retain -- <another-run-id> flat-growth --baseline
npm run benchmark:results
```

Review correctness, failures, input/configuration identities, environment, git state and raw
samples before retention. Every recorded pass requires exactly one valid projection from each
implementation and independent run, zero raw worker failures for the case, and a timing summary
that agrees with the full raw sample matrix. Retention checks this evidence and the exact shared
input bytes committed in HEAD. It preserves the original gate decision and refuses existing
destinations. Cases rejected by the correctness gate may still be retained with their failure evidence.
Emulated or dirty snapshots carry that provenance when named as baselines.
`benchmark:baseline` is an alias for the retention command; baseline pointers change only with
`--baseline`. Local comparisons are never included in the checked-in results overview.

## Refresh release baselines

The planned baseline names are `linear-growth`, `flat-growth`, and `logistic-growth`.
The overview starts empty until the first reviewed runs are retained. Refresh all three together from a clean commit whenever fitting,
prediction, uncertainty or a gate changes, and before each release. Baselines from a dirty tree
are diagnostic only and must not replace these.

1. **Commit everything first.** Code, adapters, case declarations and any new inputs must be in
   `HEAD`; `git status` must print nothing. Retention also requires the shared inputs to be
   committed. Do not edit files while a run is in progress.
2. **Run the trends one at a time.** `--suite` selects every declared case of a trend, so a case
   added since the last refresh is included without listing it. A case belongs to the suite of
   the growth type it exercises; uncertainty and evaluation cases follow their source case.
   Overlapping runs compete for CPU and distort timings. Allow time for the first build of the
   Rust and Python images for each architecture:

   ```sh
   npm run benchmark -- --suite linear
   npm run benchmark -- --suite flat
   npm run benchmark -- --suite logistic
   ```

   (`--replay <baseline>` instead reruns exactly what a baseline recorded. It cannot add cases,
   and it cannot be combined with `--suite`.)

3. **Review each run** in `results/runs/<run-id>/`. The manifest must say `"gitDirty": false`
   at the intended commit. Review each gate outcome, including the two zero-span linear cases and any cases flagged
   "investigate internal fit differences", before retaining. If a gate or declaration needs to
   change, fix it, commit and start over: do not retain a run made on an older commit.
4. **Report what changed.** Before repointing anything, compare each run with the baseline it
   replaces. For the first retained run in each suite, there is no earlier baseline to compare.

   ```sh
   npm run benchmark:compare -- linear-growth runs/<linear-run-id>
   npm run benchmark:compare -- flat-growth runs/<flat-run-id>
   npm run benchmark:compare -- logistic-growth runs/<logistic-run-id>
   ```

   Each comparison starts with **What changed**: cases added and removed, changed outcomes, cases
   whose contract or input changed, and investigation flags that appeared, cleared or changed
   value. Then come **Possible regressions** and **Possible improvements**, every case, and all
   compared medians. Put the three **What changed** summaries and any possible regressions in the
   pull request description. Explain every outcome change, flag change and prophet-rs regression
   there before retaining; fix a regression the change caused, then commit and start over.

5. **Retain and repoint.** `--baseline` moves the named pointer. It refuses a run that covers
   only part of a suite it contains, or contains cases the catalog does not declare, and names the
   missing cases; fix that by rerunning with `--suite` rather than by overriding the check:

   ```sh
   npm run benchmark:retain -- <linear-run-id> linear-growth --baseline
   npm run benchmark:retain -- <flat-run-id> flat-growth --baseline
   npm run benchmark:retain -- <logistic-run-id> logistic-growth --baseline
   npm run benchmark:results
   ```

6. **Delete the superseded retained folders.** Keep only the directories `baselines.json` points
   to, then run `npm run benchmark:results` again so `RESULTS.md` lists only what remains. Git
   history keeps the old evidence.
7. **Check the tools.**

   ```sh
   npm run benchmark:typecheck
   npm run benchmark:test
   ```

8. **Commit the retained folders, `baselines.json`, `RESULTS.md` and any test changes**
   together, in a commit after the one the runs were made on. The manifests record the code
   commit that was measured.

New cases follow the same path: declare them under `cases/`, commit, and
the next `--suite` run picks them up. Timings come from one machine; compare them only
with runs from the same hardware.

## Maintain inputs and coverage

```sh
npm run benchmark:catalog
npm run benchmark:setup -- v2
```

Generation is explicit maintenance. Existing version bytes cannot be overwritten; recipe changes
require a new version and updated case references. Commit inputs before retaining dependent
runs. Cases have one primary capability owner; mixed-feature cases reuse declarations and
lifecycle serialization phases instead of being copied into every feature folder.

Country calendars add pinned-provider parity, future-year activations, explicit-event
controls and model byte/RSS reporting through this same harness. See the
[country benchmark contract](cases/holidays/README.md); Each fit includes the bundled-calendar selection. Explicit-event controls use the same dates
within the training and forecast years.

See the [Python-default logistic reconciliation](cases/growth/logistic/README.md),
[flat coverage gaps](cases/growth/flat/README.md),
[linear input-policy cases](cases/growth/linear/README.md),
and [measurement contracts](tools/MEASUREMENTS.md).

## Not covered

- Warm starts, regressor predictor models, authored fixed-linear predictions, and flat MAP
  workloads pinned to L-BFGS without fallback, including their prefix, CV and uncertainty variants.
- Parameter search, selection and holdout reports, parallel evaluation, naive baselines, and
  custom and scaled-error metric phases. Every case that times built-in metrics must pass exact
  shared-metric parity on Python's cross-validation rows for elapsed and calendar-month horizons.
- Calendar coverage-policy rejections, the calendar-overhead command, traced fits and
  WebAssembly-specific measurements. Country lifecycle timing and activation gates are covered.
- Raw uncertainty sample output and same-draw quantile reconstruction on the Rust side. Bounds,
  replay, finite dimensions and Monte Carlo allowances still apply.
- MAP optimizer objective and stationarity evidence. The documented Rust API exposes fitted
  state and noise, but lacks those diagnostics. Normalized noise and MCMC sampler evidence
  remain in the report.

## Differential comparison

The benchmarks compare fixed, reviewed cases. The differential comparison generates new inputs
on every run instead, to find parity gaps those cases miss. It uses the same two Docker images as the benchmarks.

```sh
npm run differential                       # 200 cases from a fresh root seed
npm run differential -- --seed 60 --cases 500
npm run differential -- --case-seed 123456 --case-seed 789  # replay individual cases
npm run differential -- --no-build --seed 60
```

`tools/differential-generate.ts` turns each case seed into a `map` workload and dataset with
`fast-check`, so a seed always regenerates the same case. Cases vary growth, cadence (hourly,
daily, weekly), length (2 to 800 rows), gaps, duplicate and unsorted timestamps, outliers,
noiseless targets, target magnitudes, scaling, component modes, custom and conditional
seasonalities, events, regressors, logistic capacities and floors, and explicit or automatic
changepoints. About one case in six uses only library defaults. Both libraries run through the
benchmark images: prophet-rs via the Rust adapter and Python via the benchmark adapter's
`configure_model`, `fit_model` and `forecast_projection`, so a case means the same thing here as
in a benchmark. Both adapters isolate each case in a worker process group and terminate and reap
the group on timeout and after each worker exit. They apply the absolute deadline specified by
`DIFFERENTIAL_CASE_TIMEOUT_SECONDS` (300 seconds by default) before accepting an outcome.
The same forecast validation covers the original fits and each perturbed oracle fit.
Allocation failures, fitted outcomes that cannot be encoded, and unusable optimizer CSVs are
worker failures. A CmdStan signal is also a worker failure and stops Prophet's Newton retry.

The judge requires exactly one outcome per requested case from each implementation. A fitted
outcome must include the requested forecast rows and timestamps in order. Incomplete fits are
worker failures. Forecast, trend, additive and component
differences are divided by the training target's span, because generated targets range from
0.01 to 10⁶ and offsets far from zero would hide real differences under a value-relative
tolerance. When forecasts differ by more than 10⁻³ of the span, the fitted noise scales decide.
Both are MAP estimates of the residual scale in target units, so equal noise means both
libraries explain the training data equally well and differ only where the data does not
determine the model: extrapolation from an ill-conditioned design, or how a fit splits into
trend and components.

| Verdict            | Meaning                                                                  | Parity failure |
| ------------------ | ------------------------------------------------------------------------ | -------------- |
| `match`            | Forecasts and components agree within tolerance                          | no             |
| `equivalent-fit`   | They differ, but both noise scales agree within 10⁻³ of the span         | no             |
| `python-worse-fit` | They differ, and Python's noise scale is larger                          | no             |
| `neither-fits`     | Both noise scales exceed the span, so neither fit resolves the data      | no             |
| `mismatch`         | They differ, and prophet-rs's noise scale is larger: prophet-rs fits worse       | yes            |
| `oracle-sensitive` | They differ, but the perturbed CmdStan oracle spreads over prophet-rs's fit  | no, listed     |
| `incomparable`     | Both fitted, but their component names or modes differ                   | yes            |
| `prophet-rs-failed`    | Python fitted; prophet-rs failed with a fitting/prediction error or a defect | yes            |
| `prophet-rs-rejected`  | Python fitted; prophet-rs rejected the input as invalid                      | no, listed     |
| `python-failed`    | prophet-rs fitted; Python failed                                             | no, listed     |
| `worker-failed`    | A worker crashed, exceeded its deadline or returned invalid evidence     | yes            |
| `both-failed`      | Neither fitted                                                           | no             |

If a worker exits without identifying the model stage, the report records its stage as
`unknown`. Worker failures and deadlines take precedence over model failures. A signal that
terminates CmdStan during fitting is recorded at the fit stage.

Fit objectives are not compared. On near-noiseless data they are dominated by `log σ` and move by
hundreds while forecasts agree to 10⁻¹², and the two libraries' objective constants differ for
some configurations. One case in five is deliberately ill-posed (`ill-posed` trait): it keeps
seasonalities longer than the history and Fourier orders close to the row count, which exercises
the triage. The rest keep only seasonalities with two full periods of history, as Prophet's
automatic seasonalities do. With `minmax` scaling and multiplicative components, Prophet's
prediction applies multiplicative terms in data units rather than the scaled units it fitted in,
so in-sample predictions can differ from the fit on both sides; prophet-rs reproduces this.

### Oracle platform

Both adapters run on Linux with Debian bookworm glibc. Benchmark correctness and the
differential default to `linux/amd64`, with emulation on Apple Silicon. That pairs the Rust
adapter's native sine and cosine with the Python environment's and keeps the CmdStan oracle on its
unfused x86-64 likelihood arithmetic. Its arm64 build uses fused multiply-add. A last-bit
difference can change the optimizer path on an ill-conditioned input.

Setting `BENCHMARK_CONTAINER_PLATFORM` explicitly selects the platform for both benchmark stages
and for the differential. An accuracy run on a platform other than `linux/amd64` prints a warning.
The reports record the chosen platform and whether it was emulated. Benchmark samples come from
the timing stage, which runs natively unless explicitly overridden.

The default logistic case `logistic-reconcile-defaults-rate-changes` shows why the accuracy gate
pins the oracle architecture. With 365 daily observations, weekly seasonality, and changing
capacity, Python 1.4.0 on Linux amd64 and arm64 differed by up to 0.04061 across all 455
prediction rows (0.01694 over the 90 future rows), above the case's approximately 0.02947
all-row forecast tolerance.

Seven entries in the training Fourier matrix differed by one ULP between native macOS arm64
Rust and Python Linux amd64. Supplying Rust's Fourier values to Python reproduced the native
Rust forecasts within 1.6e-10 and increased CmdStan's fitted log density from 1687.74 to
1690.87. In a separate Python Linux amd64 run, increasing only the last scaled target by one
ULP moved the forecasts by up to 0.27850 (0.06280 over the future rows). This case can fail a
forecast comparison when small numerical differences change the L-BFGS optimization path.

### Oracle sensitivity

Some inputs make CmdStan itself unstable: changing one scaled target by one ulp can double its
fitted noise scale (#107). Every `mismatch` or `python-worse-fit` case therefore reruns the
unchanged Python oracle eight times, once per one-ulp change to Prophet's initial offset `m`, the
first, last or every scaled target, each down and up. Prophet's backend receives only that change;
every model setting, initialization and optimizer control stays as Prophet chose it.

A case becomes `oracle-sensitive` only when prophet-rs's noise scale and every compared forecast
quantity, row by row, lie within the range of Python's original and perturbed fits, widened by
the strict tolerances. It is counted separately, keeps its original verdict and the full evidence
in `report.json`, and is written to `oracle-sensitive/`. A case outside the spread keeps its
verdict, with the same evidence attached. A timeout or worker failure in any perturbation yields
`worker-failed` and retains the failed perturbation in the report. The original verdict requests the
check. The report also records the relative target span and span in ulps. At most 25
cases are checked per run, costing up to 200 extra Python fits; later candidates keep their
verdicts and are counted as unchecked.

Runs are written to the gitignored `results/differential/<run-id>/`: `cases.json`,
`manifest.json` (root seed and every case seed), both implementations' JSON-lines outcomes, any
perturbed Python outcomes, `report.json`, `report.md`, and one file per parity failure under
`mismatches/` and per oracle-sensitive case under `oracle-sensitive/`, each with the complete input,
both outcomes and the perturbed oracle outcomes. The weekly
[Differential workflow](../.github/workflows/differential.yml) runs 200 cases on a new root seed,
writes `report.md` to the job summary and uploads the run directory. Any `worker-failed` verdict
makes the command exit non-zero after writing the evidence. Numerical parity disagreements are
reported with a successful exit when infrastructure checks pass. The report records each case seed
for direct replay.

## Tests

```sh
npm run benchmark:typecheck
npm run benchmark:test
```

These tests require no Docker or Python. Normal package tests remain Python-free.

### Python input-adapter regressions

After building the pinned Python image, run its pandas/Prophet conversion, model lifecycle and
worker failure regressions:

```sh
docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$PWD/benchmark/tools/adapters:/workspace/benchmark/tools/adapters:ro" \
  -v "$PWD/benchmark/tools/test/adapters:/workspace/benchmark/tools/test/adapters:ro" \
  -v "$PWD/benchmark/inputs:/workspace/benchmark/inputs:ro" \
  -v "$PWD/benchmark/cases:/workspace/benchmark/cases:ro" \
  prophet-rs/benchmark-python:1.4.0-amd64 \
  /opt/prophet-rs-benchmark/bin/python \
  /workspace/benchmark/tools/test/adapters/python-prophet.test.py
```

## Docker storage

The runner builds an adapter image and a Python image for each platform used by the run.
Each tag ends in `-amd64` or `-arm64`, so both versions can coexist locally. The differential
reuses the same tags. Cleanup prunes superseded untagged images and keeps the current images
for both platforms.

`run --rm` removes containers, not images or BuildKit cache. Results are host mounts; no persistent
runtime volumes are created. `npm run benchmark` builds on the isolated `prophet-rs-benchmark`
builder (created on first use from the checked-in GC budget, or the builder named by `BUILDX_BUILDER`).
When it finishes, pass or fail, it trims the named benchmark builder's cache to 8 GB and removes superseded benchmark
images (`benchmark/tools/docker-cleanup.ts`). Cleanup is best-effort and never fails the run. To
create the builder or inspect it by hand:

```sh
npm run benchmark:builder
npm run benchmark -- --case flat-level-minmax
docker buildx du --builder prophet-rs-benchmark
docker buildx prune --builder prophet-rs-benchmark --max-used-space 8GB
docker image prune --filter label=org.prophet-rs.benchmark=true
```

GC targets 8 GB of cache, with a 2 GB floor and 10 GB free-space target; this is not a filesystem
quota. Loaded images are separate. These cleanup commands prompt for confirmation. Avoid blanket
volume pruning: it can delete unrelated application data. Other/default builders are unaffected.
