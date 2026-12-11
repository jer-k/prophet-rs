# Flat growth cases

Flat growth means a constant **trend**, not a constant forecast: seasonalities, events and
regressors still move the forecast. Both libraries receive each case's changepoint settings,
which size and scale the prior-only coordinates in Prophet's flat Stan state. Flat cases declare
Prophet's default grid (25 automatic changepoints over 80% of the history, prior scale 0.05), the
state `Prophet(growth="flat")` fits. Included cases use each library’s public default optimizer
policy.

| File                                     | Cases                                                                                                              |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `../defaults.ts`                         | `fit(history, { growth: "flat" })` against `Prophet(growth="flat").fit(df)`, nothing else set                      |
| `public-api.ts`                          | Noisy, constant and negative levels, plus weekly patterns |
| `../mixed-map.ts`                        | Default-optimizer additive and mixed-component models                                                                           |
| `../linear/edge-cases.ts`                | Zero-span probes: every row on one timestamp                                                                       |
| `../../uncertainty`, `../../diagnostics` | Predictive intervals built from default flat fits                                                 |

Flat benchmark coverage includes both purely additive and mixed-mode fits. Upstream cases that
force L-BFGS without a Newton fallback are excluded along with their prefix and CV variants.
