import { Effect, Schema, SchemaGetter } from "effect";
import {
  maximumMcmcChains,
  maximumMcmcDraws,
  maximumSampleCells,
  maximumSimulationRows,
  parseCountryHolidays,
} from "effect-prophet";

const NonEmptyString = Schema.String.check(Schema.isMinLength(1));

const PositiveInteger = Schema.Int.check(Schema.isGreaterThan(0));

const NonNegativeInteger = Schema.Int.check(Schema.isGreaterThanOrEqualTo(0));

const PositiveFinite = Schema.Finite.check(Schema.isGreaterThan(0));

const NonNegativeFinite = Schema.Finite.check(Schema.isGreaterThanOrEqualTo(0));

const CanonicalTimestamp = Schema.String.check(
  Schema.makeFilter((value) => {
    const parsed = Date.parse(value);

    if (!Number.isFinite(parsed) || new Date(parsed).toISOString() !== value) {
      return "Expected a canonical UTC timestamp";
    }
  }),
);

/** A phase measured by the public benchmark adapters. */
export const BenchmarkPhaseSchema = Schema.Literals([
  "adapter-input-conversion",
  "warm-fit",
  "warm-predict",
  "warm-fit-predict",
  "warm-fit-predict-with-conversion",
  "cold-first-forecast",
  "model-json-encode",
  "model-json-decode",
  "fresh-process-restored-predict",
  "uncertainty-input-conversion",
  "warm-uncertainty",
  "cold-first-uncertainty",
  "fresh-process-restored-uncertainty",
  "warm-anomalies",
  "warm-start-fit",
  "evaluation-input-conversion",
  "evaluation-plan",
  "evaluation-point",
  "evaluation-point-threads",
  "evaluation-point-processes",
  "evaluation-intervals",
  "evaluation-intervals-threads",
  "evaluation-intervals-processes",
  "evaluation-metrics",
  "evaluation-metrics-monthly",
  "evaluation-metrics-custom",
  "evaluation-metrics-scaled",
  "evaluation-baseline",
  "evaluation-search",
  "evaluation-search-threads",
  "evaluation-search-processes",
  "evaluation-search-custom",
  "evaluation-holdout",
  "evaluation-report-encode",
  "evaluation-report-decode",
  "cold-first-evaluation",
]);

/** A phase measured by the public benchmark adapters. */
export type BenchmarkPhase = typeof BenchmarkPhaseSchema.Type;

/**
 * Prophet's `cross_validation(parallel="threads" | "processes")`, which only Python measures. Each
 * names the sequential phase whose work it parallelizes.
 */
export const pythonParallelPhases: ReadonlyMap<BenchmarkPhase, BenchmarkPhase> = new Map([
  ["evaluation-point-threads", "evaluation-point"],
  ["evaluation-point-processes", "evaluation-point"],
  ["evaluation-intervals-threads", "evaluation-intervals"],
  ["evaluation-intervals-processes", "evaluation-intervals"],
  ["evaluation-search-threads", "evaluation-search"],
  ["evaluation-search-processes", "evaluation-search"],
]);

/** Development-era evidence IDs recorded by retained runs, and the names that replaced them. */
const retiredEvidenceIds: ReadonlyMap<string, string> = new Map([
  ["stage-f-scaling-v1", "linear-map-target-scaling-v1"],
  ["stage-f-flat-mixed-v1", "flat-map-mixed-v1"],
  ["stage-f-flat-additive-v1", "flat-map-additive-v1"],
  ["stage-f-linear-mixed-v1", "linear-map-mixed-v1"],
  ["stage-f-logistic-v1", "logistic-map-v1"],
  ["stage-h-evaluation-v1", "rolling-origin-evaluation-v1"],
]);

/** A comparison evidence ID; retired IDs in retained runs decode to their current names. */
export const EvidenceIdSchema = NonEmptyString.pipe(
  Schema.decodeTo(NonEmptyString, {
    decode: SchemaGetter.transform((id) => retiredEvidenceIds.get(id) ?? id),
    encode: SchemaGetter.transform((id) => id),
  }),
);

const EquivalentEquationComparisonSchema = Schema.Struct({
  kind: Schema.Literal("equivalent-equation"),
  evidenceId: EvidenceIdSchema,
});

const EquivalentObjectiveComparisonSchema = Schema.Struct({
  kind: Schema.Literal("equivalent-objective"),
  evidenceId: EvidenceIdSchema,
});

/**
 * Both libraries sample the same posterior with Stan's NUTS and the same settings. Their chains
 * differ, so outputs agree within Monte Carlo allowances rather than to an optimizer's precision.
 */
const EquivalentPosteriorComparisonSchema = Schema.Struct({
  kind: Schema.Literal("equivalent-posterior"),
  evidenceId: EvidenceIdSchema,
});

/** Why two measurements may be viewed together and which correctness evidence is required. */
export const BenchmarkComparisonSchema = Schema.Union([
  EquivalentEquationComparisonSchema,
  EquivalentObjectiveComparisonSchema,
  EquivalentPosteriorComparisonSchema,
]);

/** Why two measurements may be viewed together and which correctness evidence is required. */
export type BenchmarkComparison = typeof BenchmarkComparisonSchema.Type;

const FixedLinearPredictionWorkloadSchema = Schema.Struct({
  kind: Schema.Literal("fixed-linear-prediction"),
  comparison: EquivalentEquationComparisonSchema,
  parameters: Schema.Struct({
    intercept: Schema.Finite,
    slope: Schema.Finite,
    timeOrigin: Schema.Int,
    timeScale: PositiveFinite,
  }),
});

const BenchmarkSeasonalitySchema = Schema.Struct({
  name: NonEmptyString,
  periodDays: PositiveFinite,
  fourierOrder: PositiveInteger,
  // Omitted priors take the configuration's global prior scale on both sides.
  priorScale: Schema.optionalKey(PositiveFinite),
  conditionName: Schema.optionalKey(NonEmptyString),
  mode: Schema.optionalKey(Schema.Literals(["additive", "multiplicative"])),
});

const BenchmarkEventSchema = Schema.Struct({
  name: NonEmptyString,
  date: Schema.String.check(
    Schema.makeFilter((value) => /^\d{4}-\d{2}-\d{2}$/.test(value), {
      message: "Expected a UTC calendar date",
    }),
  ),
  lowerWindowDays: Schema.Int,
  upperWindowDays: Schema.Int,
  priorScale: Schema.optionalKey(PositiveFinite),
});

const BenchmarkRegressorSchema = Schema.Struct({
  name: NonEmptyString,
  priorScale: Schema.optionalKey(PositiveFinite),
  standardization: Schema.Literals(["auto", "always", "never"]),
  mode: Schema.optionalKey(Schema.Literals(["additive", "multiplicative"])),
  // Forecast with its own default model: Effect's `predictor: true`, Python's
  // `regressor_predictor=True`. `mcmcSamples` samples that model instead, like Python's
  // `regressor_predictor={"mcmc_samples": ...}`, with the case's seed and chains, which Python
  // passes on from `fit`.
  predictor: Schema.optionalKey(
    Schema.Union([
      Schema.Literal(true),
      Schema.Struct({
        mcmcSamples: Schema.Int.check(
          Schema.isGreaterThanOrEqualTo(2),
          Schema.isLessThanOrEqualTo(2 * maximumMcmcDraws + 1),
        ),
      }),
    ]),
  ),
});

const BenchmarkChangepointsSchema = Schema.Union([
  Schema.Struct({
    mode: Schema.Literal("explicit"),
    timestamps: Schema.Array(CanonicalTimestamp),
  }),
  Schema.Struct({
    mode: Schema.Literal("auto"),
    count: NonNegativeInteger,
    range: Schema.Finite.check(Schema.isGreaterThan(0), Schema.isLessThanOrEqualTo(1)),
  }),
]);

const CountryHolidaysSchema = Schema.Struct({
  country: NonEmptyString,
  coverage: Schema.Literals(["reject-known-gaps", "allow-known-gaps"]),
  // Parsing fills an omitted prior from the configuration's `holidaysPriorScale`.
  priorScale: Schema.optionalKey(PositiveFinite),
});

const LinearMapWorkloadSchema = Schema.Struct({
  kind: Schema.Literal("linear-map"),
  comparison: EquivalentObjectiveComparisonSchema,
  configuration: Schema.Struct({
    countryHolidays: Schema.optionalKey(CountryHolidaysSchema),
    changepoints: BenchmarkChangepointsSchema,
    changepointPriorScale: PositiveFinite,
    seasonalities: Schema.Array(BenchmarkSeasonalitySchema),
    events: Schema.Array(BenchmarkEventSchema),
    regressors: Schema.Array(BenchmarkRegressorSchema),
  }),
  pythonOptimizer: Schema.Struct({
    algorithm: Schema.Literals(["Newton", "LBFGS", "Auto"]),
    maxIterations: PositiveInteger,
    newtonFallback: Schema.Boolean,
    sigFigs: Schema.optionalKey(PositiveInteger.check(Schema.isLessThanOrEqualTo(12))),
  }),
});

/** Retained runs recorded before the rename spell this kind `stage-f-map`; both decode as `map`. */
const MapWorkloadKind = Schema.Literals(["map", "stage-f-map"]).pipe(
  Schema.decodeTo(Schema.Literal("map"), {
    decode: SchemaGetter.transform(() => "map" as const),
    encode: SchemaGetter.transform((kind) => kind),
  }),
);

/** A public MAP fit and prediction with any growth, scaling, modes and features. */
export const MapWorkloadSchema = Schema.Struct({
  kind: MapWorkloadKind,
  comparison: Schema.Union([
    EquivalentObjectiveComparisonSchema,
    EquivalentPosteriorComparisonSchema,
  ]),
  fitRequest: Schema.optionalKey(Schema.Literal("growth-only")),
  configuration: Schema.Struct({
    growth: Schema.Literals(["linear", "flat", "logistic"]),
    countryHolidays: Schema.optionalKey(CountryHolidaysSchema),
    scaling: Schema.Literals(["absmax", "minmax"]),
    seasonalityMode: Schema.Literals(["additive", "multiplicative"]),
    holidaysMode: Schema.Literals(["additive", "multiplicative"]),
    // Prophet's `seasonality_prior_scale` and `holidays_prior_scale`; both default to 10.
    seasonalityPriorScale: Schema.optionalKey(PositiveFinite),
    holidaysPriorScale: Schema.optionalKey(PositiveFinite),
    changepoints: BenchmarkChangepointsSchema,
    changepointPriorScale: PositiveFinite,
    seasonalities: Schema.Array(BenchmarkSeasonalitySchema),
    events: Schema.Array(BenchmarkEventSchema),
    regressors: Schema.Array(BenchmarkRegressorSchema),
  }),
  pythonOptimizer: LinearMapWorkloadSchema.fields.pythonOptimizer,
  uncertainty: Schema.optionalKey(
    Schema.Struct({
      seed: NonNegativeInteger.check(Schema.isLessThanOrEqualTo(4_294_967_295)),
      samples: PositiveInteger.check(Schema.isLessThanOrEqualTo(2_048)),
      intervalWidth: Schema.Finite.check(Schema.isGreaterThan(0), Schema.isLessThan(1)),
      output: Schema.Literals(["intervals", "samples"]),
      algorithm: Schema.Literal("scalar-continuous-time"),
      evidence: NonEmptyString,
    }),
  ),
  // In-sample anomaly detection over the whole history, judged by the uncertainty controls.
  anomalies: Schema.optionalKey(
    Schema.Struct({
      // The injected outliers, which both libraries must flag.
      expected: Schema.Array(CanonicalTimestamp).check(Schema.isMinLength(1)),
    }),
  ),
  // Full Bayesian fitting via Rust Sampling and Python's `mcmc_samples` with `fit(seed=...)`.
  mcmc: Schema.optionalKey(
    Schema.Struct({
      samples: PositiveInteger.check(
        Schema.isGreaterThanOrEqualTo(2),
        Schema.isLessThanOrEqualTo(2 * maximumMcmcDraws + 1),
      ),
      seed: NonNegativeInteger.check(Schema.isLessThanOrEqualTo(4_294_967_295)),
      chains: Schema.optionalKey(
        PositiveInteger.check(Schema.isLessThanOrEqualTo(maximumMcmcChains)),
      ),
      // Point forecasts are posterior means. Each forecast quantity may differ by this fraction of
      // the narrowest value interval either library reports, on top of the declared tolerances.
      pointWidthFraction: Schema.Finite.check(
        Schema.isGreaterThan(0),
        Schema.isLessThanOrEqualTo(1),
      ),
    }),
  ),
  // Refit the whole history from the parameters of a fit of its first `baseRows` rows.
  warmStart: Schema.optionalKey(
    Schema.Struct({
      baseRows: PositiveInteger.check(Schema.isGreaterThanOrEqualTo(2)),
      // Larger differences between the two libraries' warm-start parameters are flagged.
      investigateParameterAbsolute: NonNegativeFinite,
    }),
  ),
});

const evaluationWorkloadFields = {
  kind: Schema.Literal("evaluation"),
  comparison: Schema.Struct({
    kind: Schema.Literal("different-public-work"),
    evidenceId: EvidenceIdSchema,
  }),
  configuration: MapWorkloadSchema.fields.configuration,
  pythonOptimizer: LinearMapWorkloadSchema.fields.pythonOptimizer,
  plan: Schema.Struct({
    horizonMs: PositiveInteger,
    cutoffs: Schema.Array(CanonicalTimestamp).check(Schema.isMinLength(1)),
  }),
  metricAggregation: Schema.Literals(["horizons", "rolling", "overall"]),
  interval: Schema.optionalKey(
    Schema.Struct({
      seed: NonNegativeInteger.check(Schema.isLessThanOrEqualTo(4_294_967_295)),
      samples: PositiveInteger.check(Schema.isLessThanOrEqualTo(2_048)),
      intervalWidth: Schema.Finite.check(Schema.isGreaterThan(0), Schema.isLessThan(1)),
    }),
  ),
  candidates: Schema.optionalKey(
    Schema.Array(
      Schema.Struct({
        id: NonEmptyString,
        changepointPriorScale: PositiveFinite,
        growth: Schema.optionalKey(Schema.Literal("logistic")),
      }),
    ).check(Schema.isMinLength(1)),
  ),
  expectedFailures: Schema.optionalKey(NonNegativeInteger),
  holdoutRows: Schema.optionalKey(PositiveInteger),
};

// Retained runs before #119 recorded a zero-actual policy, which performanceMetrics no longer has.
const EvaluationWorkloadSchema = Schema.Struct({
  ...evaluationWorkloadFields,
  mapeZeroActual: Schema.optionalKey(Schema.Literals(["error", "exclude"])),
}).pipe(
  Schema.decodeTo(Schema.toType(Schema.Struct(evaluationWorkloadFields)), {
    decode: SchemaGetter.transform(({ mapeZeroActual: _retired, ...workload }) => workload),
    encode: SchemaGetter.transform((workload) => workload),
  }),
);

/** A public forecasting workload understood by both language adapters. */
export const BenchmarkWorkloadSchema = Schema.Union([
  EvaluationWorkloadSchema,
  FixedLinearPredictionWorkloadSchema,
  LinearMapWorkloadSchema,
  MapWorkloadSchema,
]);

/** A public forecasting workload understood by both language adapters. */
export type BenchmarkWorkload = typeof BenchmarkWorkloadSchema.Type;

/** Runtime schema for one absolute-plus-relative numerical tolerance. */
export const CorrectnessToleranceSchema = Schema.Struct({
  absolute: NonNegativeFinite,
  relative: NonNegativeFinite,
});

/** Quantity-specific cross-language correctness tolerances. */
export const CorrectnessTolerancesSchema = Schema.Struct({
  trend: CorrectnessToleranceSchema,
  component: CorrectnessToleranceSchema,
  additive: CorrectnessToleranceSchema,
  forecast: CorrectnessToleranceSchema,
  noiseScale: CorrectnessToleranceSchema,
  persistence: CorrectnessToleranceSchema,
});

/** Runtime schema for one benchmark case declaration. */
export const BenchmarkCaseSchema = Schema.Struct({
  id: NonEmptyString,
  dataset: NonEmptyString,
  calendarSnapshot: Schema.optionalKey(
    Schema.Struct({
      snapshotId: Schema.String.check(Schema.isPattern(/^sha256:[a-f0-9]{64}$/u)),
      prophet: Schema.Literal("1.4.0"),
      holidays: Schema.Literal("0.104"),
    }),
  ),
  workload: BenchmarkWorkloadSchema,
  phases: Schema.Array(BenchmarkPhaseSchema),
  warmupIterations: NonNegativeInteger,
  measuredIterations: PositiveInteger,
  independentRuns: PositiveInteger,
  timeoutSeconds: PositiveInteger,
  correctnessTolerances: CorrectnessTolerancesSchema,
  optimizerQuality: Schema.optionalKey(
    Schema.Union([
      // Retained diagnostic snapshots keep their original equality gate.
      Schema.Struct({
        objectiveAbsolute: NonNegativeFinite,
        stationarityAbsolute: NonNegativeFinite,
        normalizedNoiseAbsolute: NonNegativeFinite,
      }),
      Schema.Struct({
        objectiveAbsolute: NonNegativeFinite,
        normalizedNoiseAbsolute: NonNegativeFinite,
        stationarity: Schema.Struct({
          kind: Schema.Literal("diagnostic-only"),
          followUp: Schema.Literal("EP-097"),
        }),
      }),
      // Fitted outputs gate eligibility. Internal fit evidence must still be reported; differences
      // beyond the normalized-noise threshold are flagged for investigation.
      Schema.Struct({
        kind: Schema.Literal("output-first"),
        investigate: Schema.Struct({
          objectiveAbsolute: NonNegativeFinite,
          normalizedNoiseAbsolute: NonNegativeFinite,
          stationarityExcess: NonNegativeFinite,
        }),
      }),
    ]),
  ),
  rowSelection: Schema.optionalKey(
    Schema.Struct({
      historical: NonNegativeInteger,
      future: NonNegativeInteger,
      stride: PositiveInteger,
    }),
  ),
  datasetIdentity: Schema.optionalKey(
    Schema.Struct({
      recipe: NonEmptyString,
      sha256: NonEmptyString,
      trainingRows: PositiveInteger,
      predictionRows: PositiveInteger,
      predictionTimestamps: Schema.optionalKey(Schema.Array(Schema.Int)),
      futureRows: NonNegativeInteger,
      horizonDays: NonNegativeFinite,
    }),
  ),
});

/** One parsed benchmark case declaration. */
export type BenchmarkCase = typeof BenchmarkCaseSchema.Type;

/** Runtime schema for one shared benchmark observation. */
export const BenchmarkObservationSchema = Schema.Struct({
  timestamp: CanonicalTimestamp,
  value: Schema.Finite,
  capacity: Schema.optionalKey(Schema.Finite),
  floor: Schema.optionalKey(Schema.Finite),
  regressors: Schema.optionalKey(Schema.Record(Schema.String, Schema.Finite)),
  conditions: Schema.optionalKey(Schema.Record(Schema.String, Schema.Boolean)),
});

/** Runtime schema for one complete shared prediction row. */
export const BenchmarkPredictionRowSchema = Schema.Struct({
  timestamp: CanonicalTimestamp,
  capacity: Schema.optionalKey(Schema.Finite),
  floor: Schema.optionalKey(Schema.Finite),
  regressors: Schema.optionalKey(Schema.Record(Schema.String, Schema.Finite)),
  conditions: Schema.optionalKey(Schema.Record(Schema.String, Schema.Boolean)),
});

/** Runtime schema for a shared dataset consumed by both language adapters. */
export const BenchmarkDatasetSchema = Schema.Struct({
  id: NonEmptyString,
  recipe: NonEmptyString,
  observations: Schema.Array(BenchmarkObservationSchema),
  predictionRows: Schema.Array(BenchmarkPredictionRowSchema),
});

/** A parsed shared dataset consumed by both language adapters. */
export type BenchmarkDataset = typeof BenchmarkDatasetSchema.Type;

/** Expected failure while parsing a benchmark case or dataset boundary. */
export class BenchmarkInputError extends Schema.TaggedError<BenchmarkInputError>()(
  "BenchmarkInputError",
  {
    input: Schema.Literals(["cases", "dataset"]),
    message: Schema.String,
  },
) {}

const decodeCases = Schema.decodeUnknownEffect(Schema.Array(BenchmarkCaseSchema), {
  errors: "all",
  onExcessProperty: "error",
});

const decodeDataset = Schema.decodeUnknownEffect(BenchmarkDatasetSchema, {
  errors: "all",
  onExcessProperty: "error",
});

const hasSafeDatasetPath = (value: string): boolean => {
  if (value.startsWith("/") || value.includes("\\")) {
    return false;
  }

  const segments = value.split("/");

  return segments.every((segment) => segment !== "" && segment !== "." && segment !== "..");
};

const validateCaseRelationships = (
  cases: ReadonlyArray<BenchmarkCase>,
): Effect.Effect<ReadonlyArray<BenchmarkCase>, BenchmarkInputError> => {
  const ids = new Set<string>();

  for (const benchmarkCase of cases) {
    if (ids.has(benchmarkCase.id)) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Duplicate benchmark case id: ${benchmarkCase.id}`,
        }),
      );
    }

    ids.add(benchmarkCase.id);

    if (!hasSafeDatasetPath(benchmarkCase.dataset)) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Benchmark case ${benchmarkCase.id} has an unsafe dataset path`,
        }),
      );
    }

    if (new Set(benchmarkCase.phases).size !== benchmarkCase.phases.length) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Benchmark case ${benchmarkCase.id} contains duplicate phases`,
        }),
      );
    }

    if (
      benchmarkCase.workload.kind === "fixed-linear-prediction" &&
      benchmarkCase.phases.some(
        (phase) => phase !== "adapter-input-conversion" && phase !== "warm-predict",
      )
    ) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Fixed prediction case ${benchmarkCase.id} may only convert input or predict`,
        }),
      );
    }

    const uncertainty =
      benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.uncertainty : undefined;

    const uncertaintyPhases = benchmarkCase.phases.filter(
      (phase) => phase.endsWith("uncertainty") || phase === "uncertainty-input-conversion",
    );

    if (
      (uncertainty === undefined &&
        (uncertaintyPhases.length > 0 || benchmarkCase.rowSelection !== undefined)) ||
      (uncertainty !== undefined && !benchmarkCase.phases.includes("warm-uncertainty"))
    ) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Case ${benchmarkCase.id} has mismatched uncertainty workload and phases`,
        }),
      );
    }

    const anomalies =
      benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.anomalies : undefined;

    const anomalyPhase = benchmarkCase.phases.includes("warm-anomalies");

    // Anomaly detection checks every history row against its own interval, so the prediction rows
    // must be exactly the history.
    if (
      (anomalies !== undefined) !== anomalyPhase ||
      (anomalies !== undefined &&
        (uncertainty?.output !== "intervals" ||
          benchmarkCase.rowSelection === undefined ||
          benchmarkCase.rowSelection.future !== 0 ||
          benchmarkCase.rowSelection.stride !== 1 ||
          (benchmarkCase.datasetIdentity !== undefined &&
            benchmarkCase.rowSelection.historical !== benchmarkCase.datasetIdentity.trainingRows)))
    ) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Case ${benchmarkCase.id} must check its whole history with interval-only anomalies`,
        }),
      );
    }

    const mcmc = benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.mcmc : undefined;

    // A sampled regressor model takes the case's seed, which Python passes on from `fit`; without
    // one, Python would draw a random seed.
    if (
      mcmc === undefined &&
      benchmarkCase.workload.kind !== "fixed-linear-prediction" &&
      benchmarkCase.workload.configuration.regressors.some(
        ({ predictor }) => predictor !== undefined && predictor !== true,
      )
    ) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Case ${benchmarkCase.id} must sample to give its regressor model a seed`,
        }),
      );
    }

    // Posteriors are judged through their intervals, so a sampled case always simulates them.
    // Python's `predict` fails on a posterior without seasonalities, events or regressors.
    if (
      benchmarkCase.workload.kind === "map" &&
      ((mcmc !== undefined) !==
        (benchmarkCase.workload.comparison.kind === "equivalent-posterior") ||
        (mcmc !== undefined &&
          (uncertainty?.output !== "intervals" ||
            benchmarkCase.workload.fitRequest !== undefined ||
            benchmarkCase.workload.anomalies !== undefined ||
            benchmarkCase.workload.warmStart !== undefined ||
            benchmarkCase.optimizerQuality !== undefined ||
            (mcmc.chains ?? 4) * Math.floor(mcmc.samples / 2) > maximumMcmcDraws ||
            // Python passes `fit(chains=...)` on to regressor models' optimizer, which rejects it.
            (mcmc.chains !== undefined &&
              benchmarkCase.workload.configuration.regressors.some(
                (regressor) => regressor.predictor === true,
              )) ||
            benchmarkCase.workload.configuration.regressors.some(
              ({ predictor }) =>
                predictor !== undefined &&
                predictor !== true &&
                (mcmc.chains ?? 4) * Math.floor(predictor.mcmcSamples / 2) > maximumMcmcDraws,
            ) ||
            benchmarkCase.workload.configuration.seasonalities.length +
              benchmarkCase.workload.configuration.events.length +
              benchmarkCase.workload.configuration.regressors.length ===
              0)))
    ) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Case ${benchmarkCase.id} must pair sampling with posterior intervals and features`,
        }),
      );
    }

    const warmStart =
      benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.warmStart : undefined;

    // The base fit uses a prefix of the history, so the history must be longer than it.
    if (
      (warmStart !== undefined) !== benchmarkCase.phases.includes("warm-start-fit") ||
      (warmStart !== undefined &&
        (uncertainty !== undefined ||
          (benchmarkCase.workload.kind === "map" &&
            benchmarkCase.workload.configuration.countryHolidays !== undefined) ||
          (benchmarkCase.datasetIdentity !== undefined &&
            warmStart.baseRows >= benchmarkCase.datasetIdentity.trainingRows)))
    ) {
      return Effect.fail(
        new BenchmarkInputError({
          input: "cases",
          message: `Case ${benchmarkCase.id} must refit a longer history from a calendar-free warm start`,
        }),
      );
    }

    if (uncertainty !== undefined) {
      const selection = benchmarkCase.rowSelection;

      const rows =
        selection === undefined
          ? benchmarkCase.datasetIdentity?.predictionRows
          : selection.historical + selection.future;

      if (
        (selection !== undefined && rows === 0) ||
        (rows !== undefined &&
          (rows > maximumSimulationRows ||
            (uncertainty.output === "samples" && rows * uncertainty.samples > maximumSampleCells)))
      ) {
        return Effect.fail(
          new BenchmarkInputError({
            input: "cases",
            message: `Case ${benchmarkCase.id} exceeds MAP uncertainty row/sample limits`,
          }),
        );
      }
    }

    if (benchmarkCase.workload.kind === "evaluation") {
      const workload = benchmarkCase.workload;
      const phases = benchmarkCase.phases;

      const needsIntervals = phases.some(
        (phase) => (pythonParallelPhases.get(phase) ?? phase) === "evaluation-intervals",
      );

      // Python times its parallel modes next to the sequential work they parallelize, through
      // `cross_validation`, which regressor-model cases replace with a fit at each cutoff.
      const unpairedParallel = phases.some((phase) => {
        const sequential = pythonParallelPhases.get(phase);

        return (
          sequential !== undefined &&
          (!phases.includes(sequential) ||
            workload.configuration.regressors.some(
              (regressor) => regressor.predictor !== undefined,
            ))
        );
      });

      const needsSearch =
        phases.some(
          (phase) => (pythonParallelPhases.get(phase) ?? phase) === "evaluation-search",
        ) ||
        phases.includes("evaluation-search-custom") ||
        phases.includes("evaluation-holdout") ||
        phases.includes("evaluation-report-encode") ||
        phases.includes("evaluation-report-decode");

      if (
        phases.some(
          (phase) => !phase.startsWith("evaluation-") && phase !== "cold-first-evaluation",
        ) ||
        (needsIntervals && workload.interval === undefined) ||
        unpairedParallel ||
        workload.plan.cutoffs.length > 128 ||
        workload.plan.horizonMs > 315_360_000_000 ||
        (benchmarkCase.datasetIdentity !== undefined &&
          (benchmarkCase.datasetIdentity.trainingRows > 10_000 ||
            (workload.interval !== undefined &&
              workload.plan.cutoffs.length *
                benchmarkCase.datasetIdentity.trainingRows *
                workload.interval.samples >
                8_000_000) ||
            (workload.candidates !== undefined &&
              workload.candidates.length *
                workload.plan.cutoffs.length *
                benchmarkCase.datasetIdentity.trainingRows >
                2_000_000))) ||
        (needsSearch && workload.candidates === undefined) ||
        ((phases.includes("evaluation-holdout") ||
          phases.includes("evaluation-report-encode") ||
          phases.includes("evaluation-report-decode")) &&
          workload.holdoutRows === undefined) ||
        workload.plan.cutoffs.some(
          (cutoff, index) => index > 0 && cutoff <= (workload.plan.cutoffs[index - 1] ?? ""),
        ) ||
        (workload.candidates !== undefined &&
          (workload.candidates.length > 32 ||
            new Set(workload.candidates.map((candidate) => candidate.id)).size !==
              workload.candidates.length ||
            (workload.expectedFailures ?? 0) >= workload.candidates.length))
      ) {
        return Effect.fail(
          new BenchmarkInputError({
            input: "cases",
            message: `Case ${benchmarkCase.id} has inconsistent evaluation configuration`,
          }),
        );
      }
    }

    if (benchmarkCase.workload.kind === "map" || benchmarkCase.workload.kind === "evaluation") {
      const configuration = benchmarkCase.workload.configuration;
      const points = configuration.changepoints;

      const emptyPoints =
        points.mode === "explicit" ? points.timestamps.length === 0 : points.count === 0;

      const growthOnly =
        benchmarkCase.workload.kind === "map" &&
        benchmarkCase.workload.fitRequest === "growth-only";

      const sampled =
        benchmarkCase.workload.kind === "map" && benchmarkCase.workload.mcmc !== undefined;

      // Flat cases may declare any changepoint settings: both libraries size and scale
      // Prophet's prior-only flat coordinates from them. Sampled cases have no optimizer.
      if (
        configuration.growth === "linear" &&
        !growthOnly &&
        !sampled &&
        emptyPoints
      ) {
        return Effect.fail(
          new BenchmarkInputError({
            input: "cases",
            message: `MAP case ${benchmarkCase.id} must use supported growth-specific controls`,
          }),
        );
      }
    }

    if (
      benchmarkCase.workload.kind === "map" &&
      benchmarkCase.workload.fitRequest === "growth-only"
    ) {
      const { configuration, pythonOptimizer } = benchmarkCase.workload;

      const points = configuration.changepoints;

      if (
        configuration.scaling !== "absmax" ||
        configuration.seasonalityMode !== "additive" ||
        configuration.holidaysMode !== "additive" ||
        configuration.seasonalityPriorScale !== undefined ||
        configuration.holidaysPriorScale !== undefined ||
        configuration.changepointPriorScale !== 0.05 ||
        // Prophet resolves the same default grid for every growth. Retained flat evidence
        // recorded it as explicit `[]` before flat growth accepted changepoint settings.
        !(
          (points.mode === "auto" && points.count === 25 && points.range === 0.8) ||
          (configuration.growth === "flat" &&
            points.mode === "explicit" &&
            points.timestamps.length === 0)
        ) ||
        configuration.events.length !== 0 ||
        configuration.countryHolidays !== undefined ||
        configuration.regressors.length !== 0 ||
        pythonOptimizer.algorithm !== "Auto" ||
        pythonOptimizer.maxIterations !== 10_000 ||
        !pythonOptimizer.newtonFallback
      ) {
        return Effect.fail(
          new BenchmarkInputError({
            input: "cases",
            message: `Growth-only case ${benchmarkCase.id} must declare Python's ${configuration.growth} defaults without overrides`,
          }),
        );
      }
    }


  }

  return Effect.succeed(cases);
};

/** Parse untrusted benchmark case declarations and enforce cross-field invariants. */
export const parseBenchmarkCases = (
  input: Parameters<typeof decodeCases>[0],
): Effect.Effect<ReadonlyArray<BenchmarkCase>, BenchmarkInputError> =>
  decodeCases(input).pipe(
    Effect.mapError((error) => new BenchmarkInputError({ input: "cases", message: String(error) })),
    Effect.flatMap(validateCaseRelationships),
    Effect.flatMap((cases) =>
      Effect.forEach(cases, (item) => {
        if (item.workload.kind === "fixed-linear-prediction") return Effect.succeed(item);

        const workload = item.workload;
        const selection = workload.configuration.countryHolidays;

        if (selection === undefined) return Effect.succeed(item);

        if (item.calendarSnapshot === undefined) {
          return Effect.fail(
            new BenchmarkInputError({
              input: "cases",
              message: `Country case ${item.id} must pin snapshot/provider identity`,
            }),
          );
        }

        const holidaysPriorScale =
          workload.kind === "linear-map" ? undefined : workload.configuration.holidaysPriorScale;

        return parseCountryHolidays(selection, holidaysPriorScale).pipe(
          Effect.mapError(
            (error) => new BenchmarkInputError({ input: "cases", message: error.message }),
          ),
          Effect.map((countryHolidays): BenchmarkCase => ({
            ...item,
            workload: Object.assign({}, workload, {
              configuration: Object.assign({}, workload.configuration, { countryHolidays }),
            }),
          })),
        );
      }),
    ),
  );

const validateDatasetRelationships = (
  dataset: BenchmarkDataset,
): Effect.Effect<BenchmarkDataset, BenchmarkInputError> => {
  if (dataset.observations.length < 2) {
    return Effect.fail(
      new BenchmarkInputError({
        input: "dataset",
        message: `Dataset ${dataset.id} must contain at least two observations`,
      }),
    );
  }

  // Preserve shared source order and duplicate rows so the public fit boundaries,
  // not the benchmark parser, exercise Prophet-compatible history preparation.

  return Effect.succeed(dataset);
};

/** Parse an untrusted shared benchmark dataset. */
export const parseBenchmarkDataset = (
  input: Parameters<typeof decodeDataset>[0],
): Effect.Effect<BenchmarkDataset, BenchmarkInputError> =>
  decodeDataset(input).pipe(
    Effect.mapError(
      (error) => new BenchmarkInputError({ input: "dataset", message: String(error) }),
    ),
    Effect.flatMap(validateDatasetRelationships),
  );
