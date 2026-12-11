import { Effect, Schema } from "effect";

import { BenchmarkPhaseSchema, EvidenceIdSchema, type BenchmarkCase } from "./case.ts";

/** Bounded subprocess protocol capacity; name-rich correctness records can exceed Node's 1 MiB default. */
export const maximumWorkerProtocolBytes = 64 * 1_048_576;

const NonEmptyString = Schema.String.check(Schema.isMinLength(1));

const NonNegativeInteger = Schema.Int.check(Schema.isGreaterThanOrEqualTo(0));

const PositiveInteger = Schema.Int.check(Schema.isGreaterThan(0));

const NonNegativeFinite = Schema.Finite.check(Schema.isGreaterThanOrEqualTo(0));

/** Runtime schema for the implementation names used by the benchmark protocol. */
export const BenchmarkImplementationSchema = Schema.Literals(["prophet-rs", "python-prophet"]);

/** One benchmarked public implementation. */
export type BenchmarkImplementation = typeof BenchmarkImplementationSchema.Type;

/** Runtime schema for one named environment or tool version. */
export const EnvironmentValueSchema = Schema.Struct({
  name: NonEmptyString,
  value: NonEmptyString,
});

/** Runtime schema for implementation-specific execution provenance. */
export const BenchmarkEnvironmentSchema = Schema.Struct({
  runtime: NonEmptyString,
  runtimeVersion: NonEmptyString,
  operatingSystem: NonEmptyString,
  architecture: NonEmptyString,
  processor: NonEmptyString,
  containerPlatform: NonEmptyString,
  versions: Schema.Array(EnvironmentValueSchema),
  artifactHashes: Schema.Array(EnvironmentValueSchema),
  numericalThreads: Schema.Array(EnvironmentValueSchema),
  resources: Schema.Array(EnvironmentValueSchema),
  memoryMeasurement: NonEmptyString,
});

/** Implementation-specific execution provenance. */
export type BenchmarkEnvironment = typeof BenchmarkEnvironmentSchema.Type;

const NamedComponentSchema = Schema.Union([
  Schema.Struct({ name: NonEmptyString, mode: Schema.Literal("additive"), value: Schema.Finite }),
  Schema.Struct({
    name: NonEmptyString,
    mode: Schema.Literal("multiplicative"),
    factor: Schema.Finite,
    contribution: Schema.Finite,
  }),
]);

/** Runtime schema for one public forecast projected into the shared correctness surface. */
export const ForecastProjectionSchema = Schema.Struct({
  timestamp: Schema.Int,
  value: Schema.Finite,
  trend: Schema.Finite,
  additive: Schema.Finite,
  multiplicative: Schema.optionalKey(Schema.Finite),
  seasonalities: Schema.Array(NamedComponentSchema),
  events: Schema.Array(NamedComponentSchema),
  regressors: Schema.Array(NamedComponentSchema),
});

/** One public forecast projected into the shared correctness surface. */
export type ForecastProjection = typeof ForecastProjectionSchema.Type;

/** Shared wire format for fitted forecasts and untimed restoration replays. */
export const ForecastEvidenceSchema = Schema.Struct({
  forecasts: Schema.Array(ForecastProjectionSchema),
  noiseScale: Schema.optionalKey(Schema.Finite),
});

type ForecastEvidence = typeof ForecastEvidenceSchema.Type;
type ForecastWorkload = Exclude<BenchmarkCase["workload"], { kind: "evaluation" }>;
type ForecastRequest = {
  readonly workload: ForecastWorkload;
  readonly rows: number;
  readonly timestamps: ReadonlyArray<number> | undefined;
};

const decodeForecastEvidence = Schema.decodeUnknownResult(ForecastEvidenceSchema);

/** Parse forecast evidence against the input request before comparing any quantities. */
export const parseRequestedForecast = (
  request: ForecastRequest,
  input: unknown,
): { readonly projection: ForecastEvidence } | { readonly error: string } => {
  const decoded = decodeForecastEvidence(input);
  if (decoded._tag === "Failure") {
    return { error: "Forecast evidence contains missing, malformed or non-finite values." };
  }

  const { forecasts, noiseScale } = decoded.success;
  const { workload, rows, timestamps } = request;

  if (
    rows === 0 ||
    forecasts.length !== rows ||
    timestamps?.length !== rows ||
    forecasts.some((forecast, index) => forecast.timestamp !== timestamps[index])
  ) {
    return { error: "Forecast evidence does not contain the requested rows and timestamps in order." };
  }

  if (workload.kind !== "fixed-linear-prediction") {
    if (noiseScale === undefined) return { error: "Forecast evidence is missing its noise scale." };

    const configuration = workload.configuration;
    const seasonalityMode = ("seasonalityMode" in configuration && configuration.seasonalityMode) || "additive";
    const holidaysMode = ("holidaysMode" in configuration && configuration.holidaysMode) || "additive";
    const expected = {
      seasonalities: configuration.seasonalities.map((component) => ({
        name: component.name,
        mode: component.mode ?? seasonalityMode,
      })),
      events: configuration.events.map((component) => ({ name: component.name, mode: holidaysMode })),
      regressors: configuration.regressors.map((component) => ({
        name: component.name,
        mode: component.mode ?? seasonalityMode,
      })),
    };

    for (const forecast of forecasts) {
      for (const group of ["seasonalities", "events", "regressors"] as const) {
        const modes = new Map(forecast[group].map((component) => [component.name, component.mode]));
        if (
          modes.size !== forecast[group].length ||
          expected[group].some((component) => modes.get(component.name) !== component.mode)
        ) {
          return { error: `Forecast evidence has missing, duplicated or incorrectly configured ${group}.` };
        }
      }
    }
  }

  return { projection: decoded.success };
};

const SeasonalityMetadataSchema = Schema.Struct({
  name: NonEmptyString,
  mode: Schema.optionalKey(Schema.Literals(["additive", "multiplicative"])),
  conditionName: Schema.optionalKey(NonEmptyString),
});

const EventMetadataSchema = Schema.Struct({
  name: NonEmptyString,
  mode: Schema.optionalKey(Schema.Literals(["additive", "multiplicative"])),
  dates: Schema.Array(NonEmptyString),
  lowerWindowDays: Schema.Int,
  upperWindowDays: Schema.Int,
  priorScale: Schema.Finite.check(Schema.isGreaterThan(0)),
});

const RegressorTransformSchema = Schema.Union([
  Schema.Struct({
    mode: Schema.Literal("identity"),
    reason: Schema.Literals(["disabled", "binary", "constant"]),
  }),
  Schema.Struct({
    mode: Schema.Literal("standardized"),
    mean: Schema.Finite,
    sampleStandardDeviation: Schema.Finite.check(Schema.isGreaterThan(0)),
  }),
]);

const RegressorMetadataSchema = Schema.Struct({
  name: NonEmptyString,
  priorScale: Schema.Finite.check(Schema.isGreaterThan(0)),
  standardization: Schema.Literals(["auto", "always", "never"]),
  mode: Schema.optionalKey(Schema.Literals(["additive", "multiplicative"])),
  transform: RegressorTransformSchema,
  coefficient: Schema.Finite,
  center: Schema.Finite,
});

/** Runtime schema for untimed correctness evidence emitted by one independent run. */
export const CorrectnessProjectionSchema = Schema.Struct({
  caseId: NonEmptyString,
  run: NonNegativeInteger,
  status: Schema.Literal("locally-passed"),
  modelKind: NonEmptyString,
  targetScaling: Schema.optionalKey(
    Schema.Struct({
      mode: Schema.Literals(["absmax", "minmax"]),
      scale: Schema.Finite,
      offset: Schema.Finite,
      floorPolicy: Schema.optionalKey(Schema.Literals(["implicit", "explicit"])),
    }),
  ),
  changepointTimestamps: Schema.Array(Schema.Int),
  seasonalities: Schema.Array(SeasonalityMetadataSchema),
  events: Schema.Array(EventMetadataSchema),
  eventColumnCount: Schema.optionalKey(NonNegativeInteger),
  calendarSnapshotId: Schema.optionalKey(NonEmptyString),
  serializedModelBytes: Schema.optionalKey(NonNegativeInteger),
  countryHolidays: Schema.optionalKey(
    Schema.Struct({
      country: NonEmptyString,
      coverage: Schema.Literals(["reject-known-gaps", "allow-known-gaps"]),
      priorScale: Schema.Finite.check(Schema.isGreaterThan(0)),
      provider: Schema.Struct({
        prophet: Schema.Literal("1.4.0"),
        holidays: Schema.Literal("0.104"),
      }),
      trainingYears: Schema.Array(Schema.Int),
      columns: Schema.Array(
        Schema.Struct({ name: NonEmptyString, offsetDays: Schema.Int, priorScale: Schema.Finite }),
      ),
      trainingActivations: Schema.Array(Schema.Literals([0, 1])),
      predictionActivations: Schema.Array(Schema.Literals([0, 1])),
      ignoredPredictionNames: Schema.Array(NonEmptyString),
    }),
  ),
  regressors: Schema.Array(RegressorMetadataSchema),
  ...ForecastEvidenceSchema.fields,
  fitQuality: Schema.optionalKey(
    Schema.Array(Schema.Struct({ name: NonEmptyString, value: Schema.Finite })),
  ),
  restoration: Schema.optionalKey(
    Schema.Struct({ inProcess: ForecastEvidenceSchema, freshProcess: ForecastEvidenceSchema }),
  ),
  evaluation: Schema.optionalKey(
    Schema.Struct({
      cutoffs: Schema.Array(Schema.Int),
      trainingRows: NonNegativeInteger,
      assessmentRows: NonNegativeInteger,
      rows: Schema.Array(
        Schema.Struct({
          cutoff: Schema.Int,
          timestamp: Schema.Int,
          actual: Schema.Finite,
          predicted: Schema.Finite,
        }),
      ),
      mae: NonNegativeFinite,
      // Python's performance_metrics on its own rows, which the report scores again with prophet-rs.
      metricParity: Schema.optionalKey(
        Schema.Array(
          Schema.Struct({
            horizon: Schema.Literals(["duration", "calendar-month"]),
            metrics: Schema.Array(NonEmptyString).check(Schema.isMinLength(1)),
            // Row indexes in the order Python's unstable horizon sort left them.
            order: Schema.Array(NonNegativeInteger),
            points: Schema.Array(
              Schema.Struct({
                horizon: Schema.Int,
                scores: Schema.Array(
                  Schema.Union([Schema.Finite, Schema.Literals(["NaN", "Infinity", "-Infinity"])]),
                ),
              }),
            ),
          }),
        ),
      ),
      // Each MASE metric's fold scales, in cutoff order, and its overall score on these rows.
      scaledErrors: Schema.optionalKey(
        Schema.Array(
          Schema.Struct({
            metric: NonEmptyString,
            scales: Schema.Array(Schema.Finite.check(Schema.isGreaterThan(0))),
            overall: NonNegativeFinite,
          }),
        ),
      ),
    }),
  ),
  uncertainty: Schema.optionalKey(
    Schema.Struct({
      algorithm: NonEmptyString,
      output: Schema.Literals(["intervals", "samples"]),
      rows: NonNegativeInteger,
      samples: Schema.optionalKey(PositiveInteger),
      replay: Schema.Literal("passed"),
      // `streamed`: intervals past the sample-output budget, which has no draws to reduce.
      reduction: Schema.optionalKey(Schema.Literals(["passed", "streamed"])),
      finite: Schema.Literal("passed"),
      intervals: Schema.optionalKey(
        Schema.Array(
          Schema.Struct({
            trendLower: Schema.Finite,
            trendUpper: Schema.Finite,
            valueLower: Schema.Finite,
            valueUpper: Schema.Finite,
          }),
        ),
      ),
    }),
  ),
  // Rows the public anomaly operation flagged, as indexes into the uncertainty rows. `passed`
  // records that they are exactly the rows strictly outside that run's own value intervals.
  anomalies: Schema.optionalKey(
    Schema.Struct({
      rows: NonNegativeInteger,
      ownIntervals: Schema.Literal("passed"),
      flagged: Schema.Array(
        Schema.Struct({ index: NonNegativeInteger, timestamp: Schema.Int, actual: Schema.Finite }),
      ),
    }),
  ),
  // The Stan parameters the refit started from, read from a fit of the first `baseRows` rows
  // in scaled units.
  warmStart: Schema.optionalKey(
    Schema.Struct({
      baseRows: PositiveInteger,
      parameters: Schema.Struct({
        k: Schema.Finite,
        m: Schema.Finite,
        sigmaObs: Schema.Finite.check(Schema.isGreaterThan(0)),
        delta: Schema.Array(Schema.Finite),
        beta: Schema.Array(Schema.Finite),
      }),
    }),
  ),
});

/** Untimed correctness evidence emitted by one independent run. */
export type CorrectnessProjection = typeof CorrectnessProjectionSchema.Type;

/** Runtime schema for one independently collected timing sample set. */
export const BenchmarkMeasurementSchema = Schema.Struct({
  caseId: NonEmptyString,
  implementation: BenchmarkImplementationSchema,
  phase: BenchmarkPhaseSchema,
  comparison: Schema.Literals([
    "equivalent-equation",
    "equivalent-objective",
    "equivalent-posterior",
    "scalar-process-different-public-work",
    "different-public-work",
  ]),
  evidenceId: EvidenceIdSchema,
  run: NonNegativeInteger,
  samplesNanoseconds: Schema.Array(PositiveInteger).check(Schema.isMinLength(1)),
  correctness: Schema.Literal("locally-passed"),
  peakRssBytes: Schema.optionalKey(NonNegativeInteger),
});

/** One independently collected timing sample set. */
export type BenchmarkMeasurement = typeof BenchmarkMeasurementSchema.Type;

/** Runtime schema for an expected setup, correctness, timeout, or runtime failure. */
export const BenchmarkFailureSchema = Schema.Struct({
  caseId: NonEmptyString,
  implementation: BenchmarkImplementationSchema,
  run: NonNegativeInteger,
  stage: Schema.Literals(["setup", "correctness", "timeout", "runtime"]),
  benchmarkStage: Schema.optionalKey(Schema.Literals(["all", "correctness", "timing"])),
  message: NonEmptyString,
});

/** An expected setup, correctness, timeout, or runtime failure. */
export type BenchmarkFailure = typeof BenchmarkFailureSchema.Type;

/** Runtime schema for one implementation's complete raw benchmark output. */
export const ImplementationResultSchema = Schema.Struct({
  schemaVersion: Schema.Literal(1),
  implementation: BenchmarkImplementationSchema,
  generatedAt: NonEmptyString,
  environment: BenchmarkEnvironmentSchema,
  measurements: Schema.Array(BenchmarkMeasurementSchema),
  failures: Schema.Array(BenchmarkFailureSchema),
  correctness: Schema.Array(CorrectnessProjectionSchema),
});

/** One implementation's complete raw benchmark output. */
export type ImplementationResult = typeof ImplementationResultSchema.Type;

/** Collect one validated correctness projection per independent run for an implementation. */
export const caseProjectionEvidence = (
  benchmarkCase: BenchmarkCase,
  result: ImplementationResult,
): { readonly projections: ReadonlyArray<CorrectnessProjection> } | { readonly error: string } => {
  const projections = result.correctness
    .filter((entry) => entry.caseId === benchmarkCase.id)
    .sort((left, right) => left.run - right.run);
  const { workload, datasetIdentity } = benchmarkCase;
  const protocolError = (message: string) => ({
    error: `Worker protocol failure for ${benchmarkCase.id}: ${result.implementation}. ${message}`,
  });

  if (
    projections.length !== benchmarkCase.independentRuns ||
    projections.some((entry, run) => entry.run !== run)
  ) {
    return protocolError("Local correctness evidence is missing or duplicated for one or more independent runs.");
  }

  for (const entry of projections) {
    if (workload.kind === "evaluation") {
      if (
        entry.evaluation === undefined ||
        entry.evaluation.rows.length === 0 ||
        entry.evaluation.rows.length !== entry.evaluation.assessmentRows
      ) {
        return protocolError("Evaluation forecast evidence is missing or incomplete.");
      }
      continue;
    }

    const request = {
      workload,
      rows: datasetIdentity?.predictionRows ?? 0,
      timestamps: datasetIdentity?.predictionTimestamps,
    };
    const persists =
      result.implementation === "prophet-rs" ||
      workload.kind === "fixed-linear-prediction" ||
      !workload.configuration.regressors.some((regressor) => regressor.predictor !== undefined);

    if (entry.restoration === undefined && persists) {
      return protocolError("Restoration forecast evidence is missing.");
    }

    const evidence: ReadonlyArray<ForecastEvidence> = entry.restoration === undefined
      ? [entry]
      : [entry, entry.restoration.inProcess, entry.restoration.freshProcess];

    for (const projection of evidence) {
      const parsed = parseRequestedForecast(request, projection);
      if ("error" in parsed) return protocolError(parsed.error);
    }
  }

  return { projections };
};

/** The measurement contract shared by final reports and retained evidence. */
export const timingComparison = (benchmarkCase: BenchmarkCase): BenchmarkMeasurement["comparison"] => {
  const { workload } = benchmarkCase;
  return workload.kind === "map" && workload.mcmc === undefined && workload.uncertainty !== undefined
    ? "scalar-process-different-public-work"
    : workload.comparison.kind;
};

/** Collect the exact timing matrix for one case, or describe the first invalid slot. */
export const caseTimingEvidence = (
  benchmarkCase: BenchmarkCase,
  rust: ImplementationResult,
  python: ImplementationResult,
): { readonly measurements: ReadonlyArray<BenchmarkMeasurement> } | { readonly error: string } => {
  const { id, phases, independentRuns, measuredIterations, workload } = benchmarkCase;
  const comparison = timingComparison(benchmarkCase);
  const measurements: Array<BenchmarkMeasurement> = [];
  const failure = [...rust.failures, ...python.failures].find(
    (item) => item.caseId === id && item.benchmarkStage === "timing",
  );

  if (failure !== undefined) {
    return {
      error: `${failure.implementation} timing worker failed on run ${failure.run} (${failure.stage}): ${failure.message}`,
    };
  }

  for (const [implementation, result] of [["prophet-rs", rust], ["python-prophet", python]] as const) {
    if (result.implementation !== implementation) {
      return { error: `Incorrect implementation in ${implementation} timing evidence for ${id}.` };
    }

    const slots = new Set<string>();

    for (const measurement of result.measurements) {
      if (measurement.caseId !== id) continue;
      const { phase, run } = measurement;
      const slot = `${phase}/${run}`;

      if (
        measurement.implementation !== result.implementation ||
        measurement.comparison !== comparison ||
        measurement.evidenceId !== workload.comparison.evidenceId ||
        !phases.includes(phase) ||
        run >= independentRuns ||
        measurement.samplesNanoseconds.length !== measuredIterations ||
        slots.has(slot)
      ) {
        return { error: `Invalid or duplicate timing evidence for ${id}: ${result.implementation} ${slot}.` };
      }

      slots.add(slot);
      measurements.push(measurement);
    }

    if (slots.size !== phases.length * independentRuns) {
      return { error: `Missing timing evidence for ${id}: ${result.implementation}.` };
    }
  }

  return { measurements };
};

/** Decode the case IDs admitted to the timing stage by the correctness report. */
export const parseTimingEligibility = Schema.decodeUnknownEffect(Schema.Struct({
  schemaVersion: Schema.Literal(1),
  caseIds: Schema.Array(NonEmptyString),
}));

/** Runtime schema for host and source provenance captured before Compose execution. */
export const RunManifestSchema = Schema.Struct({
  schemaVersion: Schema.Literal(1),
  runId: NonEmptyString,
  createdAt: NonEmptyString,
  gitRevision: NonEmptyString,
  gitDirty: Schema.Boolean,
  hostPlatform: NonEmptyString,
  hostRelease: NonEmptyString,
  hostArchitecture: NonEmptyString,
  hostProcessor: NonEmptyString,
  // These fields describe the timing environment, or both stages for single-platform runs.
  containerPlatform: NonEmptyString,
  emulated: Schema.Boolean,
  correctnessPlatform: Schema.optionalKey(
    Schema.Struct({ platform: NonEmptyString, emulated: Schema.Boolean }),
  ),
  selectedCases: Schema.Array(NonEmptyString),
  commands: Schema.Array(NonEmptyString),
  inputHashes: Schema.Array(EnvironmentValueSchema),
  containerImages: Schema.Array(EnvironmentValueSchema),
});

/** Host and source provenance captured before Compose execution. */
export type RunManifest = typeof RunManifestSchema.Type;

/** Expected failure while parsing a benchmark result artifact. */
export class BenchmarkResultError extends Schema.TaggedError<BenchmarkResultError>()(
  "BenchmarkResultError",
  { message: Schema.String },
) {}

const decodeImplementationResult = Schema.decodeUnknownEffect(ImplementationResultSchema, {
  errors: "all",
  onExcessProperty: "error",
});

const decodeRunManifest = Schema.decodeUnknownEffect(RunManifestSchema, {
  errors: "all",
  onExcessProperty: "error",
});

/** Parse an untrusted implementation result artifact. */
export const parseImplementationResult = (
  input: Parameters<typeof decodeImplementationResult>[0],
): Effect.Effect<ImplementationResult, BenchmarkResultError> =>
  decodeImplementationResult(input).pipe(
    Effect.mapError(
      (error) =>
        new BenchmarkResultError({ message: `Invalid benchmark result: ${String(error)}` }),
    ),
  );

/** Parse an untrusted run manifest. */
export const parseRunManifest = (
  input: Parameters<typeof decodeRunManifest>[0],
): Effect.Effect<RunManifest, BenchmarkResultError> =>
  decodeRunManifest(input).pipe(
    Effect.mapError(
      (error) => new BenchmarkResultError({ message: `Invalid run manifest: ${String(error)}` }),
    ),
  );
