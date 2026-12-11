# Logistic growth reconciliation

## Target

Unmodified Python Prophet **1.4.0**, source `abf69a215604afcaa7ecb4359f592d13bf6dea9f`, is the default-behavior target. Old documented differences are investigation targets, not permanent exclusions. A better edge-case behavior may eventually be an explicit opt-in; it must not silently replace Python defaults.

`public-api.ts` declares the correctness-first cases. The six older `logistic-*-floor-*` cases in `../mixed-map.ts`, and the uncertainty and evaluation cases built from them, use the same defaults and output-first policy (shared in `../../prophet-defaults.ts`).

## First runnable selection

| Cases (`logistic-reconcile-` prefix)                                               | User intent / expectation                                                                                                                                                                                                       |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `defaults-96`, `defaults-256`                                                      | Ask only for logistic growth. Python decides built-in seasonalities, automatic changepoints, scaling and optimizer. The Rust adapter changes only `Prophet::growth` from its defaults.          |
| `basic-96-{empty,explicit,auto}-{absmax,minmax}`                                   | Basic curve, both scaling choices, with no changes in rate, one requested change date, or three automatic candidates. Empty-point behavior is tested against Python's actual private dummy/folding lifecycle, not excluded.     |
| `empty-loose-prior-{absmax,minmax}`                                                | Keep no changepoints but permit larger learned rate changes (`changepointPriorScale: 10`). This probes whether Python's private dummy/folding behavior becomes visible in public forecasts; do not classify it as an exclusion. |
| `basic-99`, `basic-100`, `basic-256`                                               | Exercise Python's default Newton/L-BFGS selection either side of 100 retained rows and on a larger history.                                                                                                                     |
| `weekly`, `conditional`, `event`, `regressor-additive`, `regressor-multiplicative` | Isolate each supported effect before attributing a combined-feature mismatch to the solver.                                                                                                                                     |
| `explicit-floor-{absmax,minmax}`                                                   | Supply changing lower and upper bounds; preserve Python's floor-aware scaling.                                                                                                                                                  |
| `mixed-{absmax,minmax}`                                                            | Combine conditional seasonality, event windows and a multiplicative regressor with explicit floors.                                                                                                                             |
| `unsorted`, `duplicates`                                                           | Preserve independent rows and use Python's stable ordering, including repeated final dates.                                                                                                                                     |
| `declining`, `saturated`, `constant`, `out-of-bounds`                              | Decreasing baseline, strong saturation, exact constant observations and noisy targets outside the supplied bounds. A Python success versus a Rust fitting failure remains a mismatch.                                        |

All datasets contain historical prediction rows plus 24 future rows, including complete covariates. Every case exercises fit, predict, public JSON encode/decode and fresh-process restored prediction. Python is allowed to select Newton below 100 retained rows, L-BFGS otherwise, and its normal Newton fallback. Configured cases exercise both libraries’ public optimizer policies.

The two growth-only Python requests disable uncertainty output solely to measure point prediction; fitting and built-in seasonality defaults remain untouched. `sig_figs=12` changes executable output precision, not stopping criteria. The configured declarations explicitly turn built-ins off to isolate individual features; they are not evidence that the libraries' default requests agree.

## Frozen investigation gates

These gates are declared before running the existing implementation. They are investigation expectations, not a new general statistical acceptance policy:

- Trend and final forecast: absolute `0.01` plus relative `0.0001` (around hundredths of an output unit on these roughly 100-unit curves).
- Named components and additive totals: absolute `0.002` plus relative `0.0001`.
- Output noise: absolute `0.02`.
- Independently fitted normalized noise is flagged beyond an absolute difference of `0.0002`.
  MAP objective and stationarity evidence is unavailable through the documented Rust API.
- Public persistence: absolute `1e-8`.
- Metadata, component identities, row alignment, scaling and floor policy must agree under the existing report contract.

The Python adapter retains the pinned executable's objective and stationarity records for
investigation. For logistic fits it evaluates the pre-fold state, including the dummy delta
used with empty logical changepoints. Forecasts use Python's public prediction state.

## Reproduce

Generate v2 only when maintaining inputs; normal runs consume committed bytes without regeneration:

```sh
npm run benchmark:setup -- v2
npm run benchmark:typecheck
npm run benchmark:test
npm run benchmark -- $(node --input-type=module -e 'import { logisticReconciliationCases } from "./benchmark/cases/growth/logistic/public-api.ts"; process.stdout.write(logisticReconciliationCases.map(c => `--case ${c.id}`).join(" "));')
```

`v1` remains byte-for-byte unchanged. v2 contains only the new logistic datasets, using the existing shared deterministic noise and 12-significant-digit input canonicalizer. Regenerating an existing version with different bytes fails.

Use the existing Docker runner, raw artifacts and eligibility report. Failed targets admit no timing. Local dirty-tree runs are investigation evidence, not retained clean-release baselines. The retention tool requires shared inputs committed in HEAD before promoting a run; do not bypass it.
