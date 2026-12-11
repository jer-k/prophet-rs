import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";

import { maximumSampleCells } from "effect-prophet";

import type { BenchmarkCase, BenchmarkPhase } from "./case.ts";
import { caseProjectionEvidence, caseTimingEvidence, timingComparison } from "./result.ts";
import { oraclePlatformWarning } from "./container-platform.ts";
import type {
  BenchmarkImplementation,
  BenchmarkMeasurement,
  CorrectnessProjection,
  ForecastProjection,
  ImplementationResult,
  RunManifest,
} from "./result.ts";
import {
  anomalyAgreement,
  intervalBoundRatio,
  narrowestValueWidth,
  posteriorDrawCount,
  posteriorPathCount,
} from "./uncertainty.ts";

// Evaluation phases whose cases gate prophet-rs's metrics on Python's own CV rows.
const metricParityPhases: ReadonlySet<BenchmarkPhase> = new Set([
  "evaluation-metrics",
  "evaluation-metrics-monthly",
  "evaluation-metrics-custom",
  "evaluation-metrics-scaled",
]);

const metricParityFailure = (
  aggregation: string,
  evaluation: NonNullable<CorrectnessProjection["evaluation"]>,
): string | undefined => {
  const adapter = process.env.BENCHMARK_RUST_ADAPTER ?? "prophet-rs-benchmark";
  const result = spawnSync(adapter, ["--metric-parity"], {
    input: JSON.stringify({ aggregation, evaluation }),
    encoding: "utf8",
    timeout: 30_000,
    killSignal: "SIGKILL",
  });

  if (result.error !== undefined || result.status !== 0) {
    const detail =
      result.error?.message ??
      (result.stderr.trim() || result.signal || `exit status ${result.status}`);

    throw new Error(`prophet-rs metric verifier failed (${detail})`, { cause: result.error });
  }

  const reply: unknown = JSON.parse(result.stdout);
  if (reply === null) return undefined;
  if (typeof reply === "string" && reply.length > 0) return reply;

  throw new Error("prophet-rs metric verifier returned an invalid reply");
};

/** Distribution summary derived from retained raw timing samples. */
export interface TimingSummary {
  readonly caseId: string;
  readonly phase: BenchmarkPhase;
  readonly implementation: BenchmarkImplementation;
  readonly sampleCount: number;
  readonly medianNanoseconds: number;
  readonly p90Nanoseconds: number;
  readonly minimumNanoseconds: number;
  readonly maximumNanoseconds: number;
  readonly peakRssBytes?: number;
}

/** Maximum cross-language differences by correctness quantity. */
export interface QuantityDifferences {
  readonly trend: number;
  readonly component: number;
  readonly additive: number;
  readonly forecast: number;
  readonly noiseScale: number;
}

/** Correctness eligibility for one cross-language benchmark case. */
export interface CaseCorrectnessSummary {
  readonly caseId: string;
  readonly status: "passed" | "failed";
  readonly comparison:
    | "equivalent-equation"
    | "equivalent-objective"
    | "equivalent-posterior"
    | "scalar-process-different-public-work"
    | "different-public-work";
  readonly maximumDifferences?: QuantityDifferences;
  /** Largest interval-bound difference as a fraction of its allowance; at most 1 passes. */
  readonly intervalBoundRatio?: number;
  /** In-sample anomaly flags, the most of each count across independent runs. */
  readonly anomalies?: AnomalyComparison;
  /** How far apart the two libraries' warm-start parameters were, across independent runs. */
  readonly warmStart?: WarmStartComparison;
  readonly investigations?: ReadonlyArray<FitInvestigation>;
  readonly note: string;
}

/** How the two libraries' in-sample anomaly flags compared. */
export interface AnomalyComparison {
  readonly expected: number;
  readonly rustFlagged: number;
  readonly pythonFlagged: number;
  /** Rows only one library flagged, each between the two libraries' bounds. */
  readonly oneSided: number;
  /** Declared outliers that at least one library missed in at least one run. */
  readonly missedExpected: number;
}

/** The parameters each library's refit started from, read from its own base fit. */
export interface WarmStartComparison {
  readonly baseRows: number;
  /** Largest absolute difference in any compared Stan parameter, in scaled units. */
  readonly maximumParameterDifference: number;
}

/** Internal fit evidence beyond an output-first investigation threshold; never a failure. */
export interface FitInvestigation {
  readonly name: string;
  readonly run: number;
  readonly rustValue: number;
  readonly pythonValue: number;
  readonly difference: number;
  readonly threshold: number;
}

type FitQualityPolicy = "equality-gate" | "diagnostic-only" | "output-first";

const fitQualityPolicy = (
  quality: NonNullable<BenchmarkCase["optimizerQuality"]>,
): FitQualityPolicy => {
  if ("kind" in quality) return "output-first";

  return "stationarity" in quality ? "diagnostic-only" : "equality-gate";
};

/** Complete machine-readable report generated from raw implementation records. */
export interface BenchmarkReport {
  readonly schemaVersion: 1;
  readonly run: RunManifest;
  readonly generatedAt: string;
  readonly purpose: string;
  readonly correctness: ReadonlyArray<CaseCorrectnessSummary>;
  readonly timings: ReadonlyArray<TimingSummary>;
  /** Cases with accepted correctness evidence whose timing stage failed validation or execution. */
  readonly timingFailures: ReadonlyArray<{ readonly caseId: string; readonly message: string }>;
  readonly stationarity: ReadonlyArray<{
    readonly caseId: string;
    readonly run: number;
    readonly rustResidual: number;
    readonly pythonResidual: number;
    readonly absoluteDifference: number;
    readonly policy: FitQualityPolicy;
    readonly followUp: "EP-097" | undefined;
  }>;
  readonly calendars: ReadonlyArray<{
    readonly caseId: string;
    readonly run: number;
    readonly country: string | undefined;
    readonly coverage: string | undefined;
    readonly snapshot: BenchmarkCase["calendarSnapshot"];
    readonly bundledSnapshotVerified: boolean;
    readonly trainingYears: ReadonlyArray<number>;
    readonly eventColumns: number | undefined;
    readonly rustModelBytes: number | undefined;
    readonly pythonModelBytes: number | undefined;
  }>;
  readonly workloads: ReadonlyArray<{
    readonly id: string;
    readonly dataset: string;
    readonly identity: BenchmarkCase["datasetIdentity"];
    readonly samples: number;
    readonly output: "intervals" | "samples";
    readonly evidence: string;
    readonly featureColumns: number;
    readonly changepoints: number;
  }>;
  readonly evaluations: ReadonlyArray<{
    readonly id: string;
    readonly dataset: string;
    readonly identity: BenchmarkCase["datasetIdentity"];
    readonly growth: string;
    readonly foldCount: number;
    readonly trainingRows: number;
    readonly assessmentRows: number;
    readonly candidates: number;
    readonly samples: number;
    readonly seed: number | undefined;
    readonly intervalWidth: number | undefined;
    readonly metricAggregation: string;
    readonly candidateOptionsHashes: ReadonlyArray<string>;
    readonly featureColumns: number;
    readonly changepoints: number;
  }>;
  readonly failures: ReadonlyArray<ImplementationResult["failures"][number]>;
  readonly environments: ReadonlyArray<{
    readonly implementation: BenchmarkImplementation;
    readonly environment: ImplementationResult["environment"];
  }>;
}

const quantile = (sorted: ReadonlyArray<number>, probability: number): number => {
  if (sorted.length === 0) {
    return 0;
  }

  const index = Math.max(0, Math.ceil(probability * sorted.length) - 1);

  return sorted[index] ?? sorted.at(-1) ?? 0;
};

/** Summarize the accepted raw samples for each implementation and phase. */
export const summarizeMeasurements = (
  measurements: ReadonlyArray<BenchmarkMeasurement>,
): ReadonlyArray<TimingSummary> => {
  const grouped = new Map<string, Array<number>>();

  const metadata = new Map<
    string,
    Pick<TimingSummary, "caseId" | "phase" | "implementation" | "peakRssBytes">
  >();

  for (const measurement of measurements) {
    const key = `${measurement.caseId}\u0000${measurement.phase}\u0000${measurement.implementation}`;
    const samples = grouped.get(key);

    if (samples === undefined) {
      grouped.set(key, Array.from(measurement.samplesNanoseconds));

      const fields = {
        caseId: measurement.caseId,
        phase: measurement.phase,
        implementation: measurement.implementation,
      };

      metadata.set(
        key,
        measurement.peakRssBytes === undefined
          ? fields
          : { ...fields, peakRssBytes: measurement.peakRssBytes },
      );
    } else {
      samples.push(...measurement.samplesNanoseconds);
      const previous = metadata.get(key);

      if (previous !== undefined && measurement.peakRssBytes !== undefined) {
        metadata.set(key, {
          ...previous,
          peakRssBytes: Math.max(previous.peakRssBytes ?? 0, measurement.peakRssBytes),
        });
      }
    }
  }

  const summaries: Array<TimingSummary> = [];

  for (const [key, samples] of grouped) {
    const fields = metadata.get(key);

    if (fields === undefined || samples.length === 0) {
      continue;
    }

    const sorted = Array.from(samples).sort((left, right) => left - right);

    summaries.push({
      ...fields,
      sampleCount: sorted.length,
      medianNanoseconds: quantile(sorted, 0.5),
      p90Nanoseconds: quantile(sorted, 0.9),
      minimumNanoseconds: sorted[0] ?? 0,
      maximumNanoseconds: sorted.at(-1) ?? 0,
    });
  }

  return summaries.sort((left, right) =>
    `${left.caseId}:${left.phase}:${left.implementation}`.localeCompare(
      `${right.caseId}:${right.phase}:${right.implementation}`,
    ),
  );
};

/** Zero maximum differences, raised in place by `compareForecast`. */
export const emptyDifferences = () => ({
  trend: 0,
  component: 0,
  additive: 0,
  forecast: 0,
  noiseScale: 0,
});

const includeDifference = (
  differences: ReturnType<typeof emptyDifferences>,
  quantity: keyof QuantityDifferences,
  left: number,
  right: number,
): void => {
  const difference = Math.abs(left - right);

  differences[quantity] = Math.max(differences[quantity], difference);
};

const sameNames = (
  left: ReadonlyArray<{ readonly name: string }>,
  right: ReadonlyArray<{ readonly name: string }>,
): boolean =>
  left.length === right.length && left.every((value, index) => value.name === right[index]?.name);

/** One compared forecast quantity, in the order `compareForecast` visits them. */
export interface ForecastQuantityValue {
  readonly quantity: Exclude<keyof QuantityDifferences, "noiseScale">;
  readonly value: number;
}

/** Every compared quantity of one forecast row: totals, then each component's values. */
export const forecastQuantityValues = (
  forecast: ForecastProjection,
): ReadonlyArray<ForecastQuantityValue> => {
  const values: Array<ForecastQuantityValue> = [
    { quantity: "forecast", value: forecast.value },
    { quantity: "trend", value: forecast.trend },
    { quantity: "additive", value: forecast.additive },
    { quantity: "component", value: forecast.multiplicative ?? 0 },
  ];

  for (const component of [...forecast.seasonalities, ...forecast.events, ...forecast.regressors]) {
    if (component.mode === "additive") {
      values.push({ quantity: "component", value: component.value });
    } else {
      values.push(
        { quantity: "component", value: component.factor },
        { quantity: "component", value: component.contribution },
      );
    }
  }

  return values;
};

const componentLayout = (forecast: ForecastProjection) =>
  [...forecast.seasonalities, ...forecast.events, ...forecast.regressors].map(
    (component) => component.mode,
  );

/** Whether two rows share a timestamp and the same named components in the same modes. */
export const sameForecastLayout = (
  left: ForecastProjection,
  right: ForecastProjection,
): boolean => {
  const leftModes = componentLayout(left);
  const rightModes = componentLayout(right);

  return (
    left.timestamp === right.timestamp &&
    sameNames(left.seasonalities, right.seasonalities) &&
    sameNames(left.events, right.events) &&
    sameNames(left.regressors, right.regressors) &&
    leftModes.length === rightModes.length &&
    leftModes.every((mode, index) => mode === rightModes[index])
  );
};

/**
 * Raise each quantity's maximum difference for one aligned forecast pair. Returns false when the
 * rows are not comparable: different timestamps, component names or component modes.
 */
export const compareForecast = (
  rustForecast: ForecastProjection,
  pythonForecast: ForecastProjection,
  differences: ReturnType<typeof emptyDifferences>,
): boolean => {
  if (!sameForecastLayout(rustForecast, pythonForecast)) {
    return false;
  }

  const pythonValues = forecastQuantityValues(pythonForecast);

  for (const [index, { quantity, value }] of forecastQuantityValues(rustForecast).entries()) {
    includeDifference(differences, quantity, value, pythonValues[index]?.value ?? Number.NaN);
  }

  return true;
};

const stableMetadata = (projection: CorrectnessProjection) => ({
  modelKind: projection.modelKind,
  scalingMode: projection.targetScaling?.mode,
  floorPolicy: projection.targetScaling?.floorPolicy,
  // A flat trend never uses changepoints, though Python Prophet still computes its defaults.
  changepointTimestamps:
    projection.modelKind === "flat-map" || projection.modelKind === "flat-mcmc"
      ? []
      : projection.changepointTimestamps,
  seasonalities: projection.seasonalities,
  events: projection.events,
  eventColumnCount: projection.eventColumnCount,
  countryHolidays: projection.countryHolidays,
  regressors: projection.regressors.map((regressor) => ({
    name: regressor.name,
    priorScale: regressor.priorScale,
    standardization: regressor.standardization,
    mode: regressor.mode,
    transform:
      regressor.transform.mode === "identity"
        ? { mode: regressor.transform.mode, reason: regressor.transform.reason }
        : { mode: regressor.transform.mode },
  })),
});

const compareProjection = (
  rustProjection: CorrectnessProjection,
  pythonProjection: CorrectnessProjection,
  benchmarkCase: BenchmarkCase,
): QuantityDifferences | undefined => {
  const country =
    benchmarkCase.workload.kind === "fixed-linear-prediction"
      ? undefined
      : benchmarkCase.workload.configuration.countryHolidays;

  if (
    country !== undefined &&
    (rustProjection.countryHolidays === undefined ||
      pythonProjection.countryHolidays === undefined ||
      rustProjection.calendarSnapshotId !== benchmarkCase.calendarSnapshot?.snapshotId ||
      rustProjection.countryHolidays.country !== country.country ||
      rustProjection.countryHolidays.coverage !== country.coverage ||
      rustProjection.countryHolidays.priorScale !== country.priorScale ||
      rustProjection.eventColumnCount !== rustProjection.countryHolidays.columns.length ||
      pythonProjection.eventColumnCount !== pythonProjection.countryHolidays.columns.length ||
      rustProjection.countryHolidays.predictionActivations.length !==
        rustProjection.forecasts.length * rustProjection.countryHolidays.columns.length ||
      (benchmarkCase.datasetIdentity !== undefined &&
        rustProjection.countryHolidays.trainingActivations.length !==
          benchmarkCase.datasetIdentity.trainingRows *
            rustProjection.countryHolidays.columns.length))
  )
    return undefined;

  if (
    JSON.stringify(stableMetadata(rustProjection)) !==
      JSON.stringify(stableMetadata(pythonProjection))
  ) {
    return undefined;
  }

  const differences = emptyDifferences();

  if (
    rustProjection.targetScaling !== undefined ||
    pythonProjection.targetScaling !== undefined
  ) {
    if (
      rustProjection.targetScaling === undefined ||
      pythonProjection.targetScaling === undefined
    ) {
      return undefined;
    }

    includeDifference(
      differences,
      "trend",
      rustProjection.targetScaling.scale,
      pythonProjection.targetScaling.scale,
    );
    includeDifference(
      differences,
      "trend",
      rustProjection.targetScaling.offset,
      pythonProjection.targetScaling.offset,
    );
  }

  for (const [index, rustRegressor] of rustProjection.regressors.entries()) {
    const pythonRegressor = pythonProjection.regressors[index];

    if (pythonRegressor === undefined) {
      return undefined;
    }

    includeDifference(
      differences,
      "component",
      rustRegressor.coefficient,
      pythonRegressor.coefficient,
    );
    includeDifference(differences, "component", rustRegressor.center, pythonRegressor.center);

    if (
      rustRegressor.transform.mode === "standardized" &&
      pythonRegressor.transform.mode === "standardized"
    ) {
      includeDifference(
        differences,
        "component",
        rustRegressor.transform.mean,
        pythonRegressor.transform.mean,
      );
      includeDifference(
        differences,
        "component",
        rustRegressor.transform.sampleStandardDeviation,
        pythonRegressor.transform.sampleStandardDeviation,
      );
    }
  }

  for (const [index, rustForecast] of rustProjection.forecasts.entries()) {
    const pythonForecast = pythonProjection.forecasts[index];

    if (
      pythonForecast === undefined ||
      !compareForecast(rustForecast, pythonForecast, differences)
    ) {
      return undefined;
    }
  }

  if (rustProjection.noiseScale !== undefined || pythonProjection.noiseScale !== undefined) {
    if (rustProjection.noiseScale === undefined || pythonProjection.noiseScale === undefined) {
      return undefined;
    }

    includeDifference(
      differences,
      "noiseScale",
      rustProjection.noiseScale,
      pythonProjection.noiseScale,
    );
  }

  return differences;
};

const projectionsForCase = (
  projections: ReadonlyArray<CorrectnessProjection>,
  caseId: string,
): ReadonlyArray<CorrectnessProjection> =>
  projections
    .filter((projection) => projection.caseId === caseId)
    .sort((left, right) => left.run - right.run);

/** Largest magnitude of one forecast quantity, which scales its relative tolerance. */
export const forecastQuantityScale = (
  quantity: Exclude<keyof QuantityDifferences, "noiseScale">,
  forecasts: ReadonlyArray<ForecastProjection>,
): number => {
  let scale = 0;

  for (const forecast of forecasts) {
    if (quantity === "forecast") {
      scale = Math.max(scale, Math.abs(forecast.value));
    } else if (quantity === "trend") {
      scale = Math.max(scale, Math.abs(forecast.trend));
    } else if (quantity === "additive") {
      scale = Math.max(scale, Math.abs(forecast.additive));
    } else {
      for (const component of [
        ...forecast.seasonalities,
        ...forecast.events,
        ...forecast.regressors,
      ]) {
        scale = Math.max(
          scale,
          Math.abs(component.mode === "additive" ? component.value : component.contribution),
          Math.abs(component.mode === "multiplicative" ? component.factor : 0),
        );
      }
    }
  }

  return scale;
};

const quantityAllowance = (
  quantity: keyof QuantityDifferences,
  benchmarkCase: BenchmarkCase,
  rustProjections: ReadonlyArray<CorrectnessProjection>,
  pythonProjections: ReadonlyArray<CorrectnessProjection>,
): number => {
  const tolerance = benchmarkCase.correctnessTolerances[quantity];
  let scale = 0;

  for (const projection of [...rustProjections, ...pythonProjections]) {
    scale = Math.max(
      scale,
      quantity === "noiseScale"
        ? Math.abs(projection.noiseScale ?? 0)
        : forecastQuantityScale(quantity, projection.forecasts),
    );
  }

  return tolerance.absolute + tolerance.relative * scale;
};

/** A sampled case's sampling controls, which turn on the posterior gates. */
const mcmcControls = (benchmarkCase: BenchmarkCase) =>
  benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.mcmc : undefined;

/**
 * Extra point allowance for posterior means, whose Monte Carlo error shrinks with the posterior's
 * spread: a declared fraction of the narrowest value interval in any run of either library. Noise
 * scale keeps its declared tolerance.
 */
const posteriorPointAllowance = (
  quantity: keyof QuantityDifferences,
  benchmarkCase: BenchmarkCase,
  rustProjections: ReadonlyArray<CorrectnessProjection>,
  pythonProjections: ReadonlyArray<CorrectnessProjection>,
): number => {
  const mcmc = mcmcControls(benchmarkCase);

  if (mcmc === undefined || quantity === "noiseScale") {
    return 0;
  }

  const width = Math.min(
    ...[...rustProjections, ...pythonProjections].map((projection) =>
      narrowestValueWidth(projection.uncertainty?.intervals ?? []),
    ),
  );

  return Number.isFinite(width) && width > 0 ? mcmc.pointWidthFraction * width : 0;
};

const quantityPasses = (
  difference: number,
  quantity: keyof QuantityDifferences,
  benchmarkCase: BenchmarkCase,
  rustProjections: ReadonlyArray<CorrectnessProjection>,
  pythonProjections: ReadonlyArray<CorrectnessProjection>,
): boolean =>
  difference <=
  quantityAllowance(quantity, benchmarkCase, rustProjections, pythonProjections) +
    posteriorPointAllowance(quantity, benchmarkCase, rustProjections, pythonProjections);

/**
 * Sampler diagnostics flagged for investigation when prophet-rs's exceed Python's by more than these.
 * Short chains leave R-hat well above 1 in both libraries, so only a gap between them points at
 * the sampler.
 */
const samplerInvestigations = [
  { name: "divergences", threshold: 0 },
  { name: "max-rhat", threshold: 0.15 },
] as const;

const fitQualityValue = (projection: CorrectnessProjection | undefined, name: string) => {
  const entries = projection?.fitQuality?.filter((entry) => entry.name === name) ?? [];

  return entries.length === 1 ? entries[0]?.value : undefined;
};

/**
 * Check both libraries kept the declared number of draws and reported sampler diagnostics. Returns
 * the diagnostics past their thresholds, or undefined when evidence is missing or the draws differ.
 */
const comparePosteriors = (
  draws: number,
  rustProjections: ReadonlyArray<CorrectnessProjection>,
  pythonProjections: ReadonlyArray<CorrectnessProjection>,
): ReadonlyArray<FitInvestigation> | undefined => {
  const investigations: Array<FitInvestigation> = [];

  for (const [index, rustProjection] of rustProjections.entries()) {
    const pythonProjection = pythonProjections[index];

    if (
      fitQualityValue(rustProjection, "posterior-draws") !== draws ||
      fitQualityValue(pythonProjection, "posterior-draws") !== draws
    ) {
      return undefined;
    }

    for (const { name, threshold } of samplerInvestigations) {
      const rustValue = fitQualityValue(rustProjection, name);
      const pythonValue = fitQualityValue(pythonProjection, name);

      if (rustValue === undefined || pythonValue === undefined) {
        return undefined;
      }

      if (rustValue - pythonValue > threshold) {
        investigations.push({
          name,
          run: rustProjection.run,
          rustValue,
          pythonValue,
          difference: rustValue - pythonValue,
          threshold,
        });
      }
    }
  }

  return investigations;
};

/** Largest seeded interval-bound difference across aligned runs, or undefined when missing. */
const maximumIntervalBoundRatio = (
  benchmarkCase: BenchmarkCase,
  samples: number,
  rustProjections: ReadonlyArray<CorrectnessProjection>,
  pythonProjections: ReadonlyArray<CorrectnessProjection>,
): number | undefined => {
  const point = {
    trend: quantityAllowance("trend", benchmarkCase, rustProjections, pythonProjections),
    value: quantityAllowance("forecast", benchmarkCase, rustProjections, pythonProjections),
  };

  let maximum = 0;

  for (const [index, rustProjection] of rustProjections.entries()) {
    const rust = rustProjection.uncertainty?.intervals;
    const python = pythonProjections[index]?.uncertainty?.intervals;

    const ratio =
      rust === undefined || python === undefined
        ? undefined
        : intervalBoundRatio(rust, python, samples, point);

    if (ratio === undefined) {
      return undefined;
    }

    maximum = Math.max(maximum, ratio);
  }

  return maximum;
};

/** Compare anomaly flags across aligned runs, or undefined when evidence is missing or inconsistent. */
const compareAnomalies = (
  expectedTimestamps: ReadonlyArray<string>,
  rustProjections: ReadonlyArray<CorrectnessProjection>,
  pythonProjections: ReadonlyArray<CorrectnessProjection>,
): AnomalyComparison | undefined => {
  const expected = expectedTimestamps.map((timestamp) => Date.parse(timestamp));
  const missed = new Set<number>();
  let rustFlagged = 0;
  let pythonFlagged = 0;
  let oneSided = 0;

  for (const [index, rustProjection] of rustProjections.entries()) {
    const pythonProjection = pythonProjections[index];
    const rust = rustProjection.anomalies;
    const python = pythonProjection?.anomalies;
    const rustIntervals = rustProjection.uncertainty?.intervals;
    const pythonIntervals = pythonProjection?.uncertainty?.intervals;

    if (
      rust === undefined ||
      python === undefined ||
      rustIntervals === undefined ||
      pythonIntervals === undefined
    ) {
      return undefined;
    }

    const agreement = anomalyAgreement(rust, python, rustIntervals, pythonIntervals, expected);

    if (agreement.kind === "inconsistent") {
      return undefined;
    }

    rustFlagged = Math.max(rustFlagged, agreement.rustFlagged);
    pythonFlagged = Math.max(pythonFlagged, agreement.pythonFlagged);
    oneSided = Math.max(oneSided, agreement.oneSided);

    for (const timestamp of agreement.missedExpected) {
      missed.add(timestamp);
    }
  }

  return {
    expected: expected.length,
    rustFlagged,
    pythonFlagged,
    oneSided,
    missedExpected: missed.size,
  };
};

/**
 * Compare the warm-start parameters of aligned runs, or undefined when evidence is missing or the
 * shapes differ. Flat models keep neither Stan's prior-only rate nor its deltas, so for flat growth
 * only `m`, `sigmaObs` and `beta` are compared.
 */
const compareWarmStarts = (
  baseRows: number,
  growth: "linear" | "flat" | "logistic",
  rustProjections: ReadonlyArray<CorrectnessProjection>,
  pythonProjections: ReadonlyArray<CorrectnessProjection>,
):
  | { readonly comparison: WarmStartComparison; readonly largest: FitInvestigation | undefined }
  | undefined => {
  let largest: FitInvestigation | undefined;

  for (const [index, rustProjection] of rustProjections.entries()) {
    const rust = rustProjection.warmStart;
    const python = pythonProjections[index]?.warmStart;

    if (
      rust === undefined ||
      python === undefined ||
      rust.baseRows !== baseRows ||
      python.baseRows !== baseRows ||
      rust.parameters.beta.length !== python.parameters.beta.length ||
      (growth !== "flat" && rust.parameters.delta.length !== python.parameters.delta.length)
    ) {
      return undefined;
    }

    const left = rust.parameters;
    const right = python.parameters;

    const pairs: ReadonlyArray<readonly [number, number]> = [
      [left.m, right.m],
      [left.sigmaObs, right.sigmaObs],
      ...left.beta.map((value, position) => [value, right.beta[position] ?? NaN] as const),
      ...(growth === "flat"
        ? []
        : [
            [left.k, right.k] as const,
            ...left.delta.map((value, position) => [value, right.delta[position] ?? NaN] as const),
          ]),
    ];

    for (const [rustValue, pythonValue] of pairs) {
      const difference = rustValue - pythonValue;

      if (!Number.isFinite(difference)) {
        return undefined;
      }

      if (largest === undefined || Math.abs(difference) > Math.abs(largest.difference)) {
        largest = {
          name: "warm-start-parameters",
          run: rustProjection.run,
          rustValue,
          pythonValue,
          difference,
          threshold: 0,
        };
      }
    }
  }

  return {
    comparison: { baseRows, maximumParameterDifference: Math.abs(largest?.difference ?? 0) },
    largest,
  };
};

const correctnessForCase = (
  benchmarkCase: BenchmarkCase,
  rustResult: ImplementationResult,
  pythonResult: ImplementationResult,
  rustEvidence: ReturnType<typeof caseProjectionEvidence>,
  pythonEvidence: ReturnType<typeof caseProjectionEvidence>,
  evidenceIds: ReadonlySet<string>,
): CaseCorrectnessSummary => {
  const failures = [...rustResult.failures, ...pythonResult.failures].filter(
    (failure) => failure.caseId === benchmarkCase.id && failure.benchmarkStage !== "timing",
  );

  const mcmc = mcmcControls(benchmarkCase);

  const comparison = timingComparison(benchmarkCase);

  if (failures.length > 0) {
    return {
      caseId: benchmarkCase.id,
      status: "failed",
      comparison,
      note: "At least one implementation run failed before correctness eligibility was established.",
    };
  }

  const protocolFailure = (note: string): CaseCorrectnessSummary => ({
    caseId: benchmarkCase.id,
    status: "failed",
    comparison,
    note,
  });

  if ("error" in rustEvidence) return protocolFailure(rustEvidence.error);
  if ("error" in pythonEvidence) return protocolFailure(pythonEvidence.error);

  const rustProjections = rustEvidence.projections;
  const pythonProjections = pythonEvidence.projections;

  if (benchmarkCase.workload.kind === "evaluation") {
    if (!evidenceIds.has(benchmarkCase.workload.comparison.evidenceId)) {
      return {
        caseId: benchmarkCase.id,
        status: "failed",
        comparison,
        note: "Evaluation mapping evidence is missing.",
      };
    }

    let maximum = 0;

    for (const [index, left] of rustProjections.entries()) {
      const right = pythonProjections[index];
      const rust = left.evaluation;
      const python = right?.evaluation;

      if (
        right?.run !== left.run ||
        rust === undefined ||
        python === undefined ||
        JSON.stringify(rust.cutoffs) !== JSON.stringify(python.cutoffs) ||
        rust.trainingRows !== python.trainingRows ||
        rust.assessmentRows !== python.assessmentRows
      ) {
        return {
          caseId: benchmarkCase.id,
          status: "failed",
          comparison,
          note: "Evaluation cutoff, fold or row dimensions differ.",
        };
      }

      const tolerance = benchmarkCase.correctnessTolerances.forecast;

      for (const [rowIndex, row] of rust.rows.entries()) {
        const other = python.rows[rowIndex];

        if (
          other === undefined ||
          row.cutoff !== other.cutoff ||
          row.timestamp !== other.timestamp ||
          row.actual !== other.actual
        ) {
          return {
            caseId: benchmarkCase.id,
            status: "failed",
            comparison,
            note: "Evaluation forecast identity or actual targets differ.",
          };
        }

        const difference = Math.abs(row.predicted - other.predicted);
        maximum = Math.max(maximum, difference);

        if (
          difference >
          tolerance.absolute +
            tolerance.relative * Math.max(Math.abs(row.predicted), Math.abs(other.predicted))
        ) {
          return {
            caseId: benchmarkCase.id,
            status: "failed",
            comparison,
            note: "Cross-language evaluation point forecasts exceed the declared tolerance.",
          };
        }
      }

      if (
        Math.abs(rust.mae - python.mae) >
        tolerance.absolute + tolerance.relative * Math.max(rust.mae, python.mae)
      ) {
        return {
          caseId: benchmarkCase.id,
          status: "failed",
          comparison,
          note: "Cross-language overall MAE exceeds the declared tolerance.",
        };
      }

    }

    const parity = benchmarkCase.phases.some((phase) => metricParityPhases.has(phase));

    if (parity) {
      for (const projection of pythonProjections) {
        const evaluation = projection.evaluation;

        const failure =
          evaluation?.metricParity === undefined
            ? "Python metric parity evidence is missing."
            : metricParityFailure(benchmarkCase.workload.metricAggregation, evaluation);

        if (failure !== undefined) {
          return { caseId: benchmarkCase.id, status: "failed", comparison, note: failure };
        }
      }
    }

    return {
      caseId: benchmarkCase.id,
      status: "passed",
      comparison,
      maximumDifferences: { ...emptyDifferences(), forecast: maximum },
      note: [
        parity
          ? "Aligned folds, rows, targets and point forecasts passed, and prophet-rs's built-in metrics on Python's own CV rows equal performance_metrics exactly in both horizon units; public evaluation/metric work differs."
          : "Aligned folds, rows, targets and point forecasts passed; public evaluation/uncertainty/metric/report work differs.",
        benchmarkCase.phases.some(
          (phase) => phase === "evaluation-metrics" || phase === "evaluation-metrics-monthly",
        )
          ? "Metric timings use precomputed CV rows. Rust also calculates MSE and MDAPE."
          : "",
        "Absolute times only.",
      ]
        .filter((line) => line.length > 0)
        .join(" "),
    };
  }

  for (const projection of [...rustProjections, ...pythonProjections]) {
    if (projection.restoration === undefined) continue;

    const tolerance = benchmarkCase.correctnessTolerances.persistence.absolute;
    for (const replay of [projection.restoration.inProcess, projection.restoration.freshProcess]) {
      const differences = emptyDifferences();
      const aligned = projection.forecasts.every((forecast, index) => {
        const restored = replay.forecasts[index];
        return restored !== undefined && compareForecast(forecast, restored, differences);
      });

      if (!aligned || Object.values(differences).some((difference) => difference > tolerance)) {
        return {
          caseId: benchmarkCase.id,
          status: "failed",
          comparison,
          note: "At least one public persistence round trip changed the forecast layout or exceeded its tolerance.",
        };
      }
    }
  }

  if (
    benchmarkCase.workload.comparison.kind === "equivalent-objective" &&
    [...rustProjections, ...pythonProjections].some(
      (projection) => projection.fitQuality === undefined || projection.fitQuality.length === 0,
    )
  ) {
    return {
      caseId: benchmarkCase.id,
      status: "failed",
      comparison,
      note: "Equivalent-objective timing requires finite fit evidence (optimizer or verified constant-target shortcut).",
    };
  }

  const optimizerQuality = benchmarkCase.optimizerQuality;
  const outputFirst = optimizerQuality !== undefined && "kind" in optimizerQuality;
  const investigations: Array<FitInvestigation> = [];
  const draws = mcmc === undefined ? undefined : posteriorDrawCount(mcmc);

  if (draws !== undefined) {
    const sampler = comparePosteriors(draws, rustProjections, pythonProjections);

    if (sampler === undefined) {
      return {
        caseId: benchmarkCase.id,
        status: "failed",
        comparison,
        note: `Both libraries must keep ${draws} posterior draws and report sampler diagnostics.`,
      };
    }

    investigations.push(...sampler);
  }

  if (optimizerQuality !== undefined) {
    const gates =
      "kind" in optimizerQuality
        ? [
            {
              name: "objective",
              tolerance: optimizerQuality.investigate.objectiveAbsolute,
              oneSided: false,
            },
            {
              name: "stationarity-residual",
              tolerance: optimizerQuality.investigate.stationarityExcess,
              oneSided: true,
            },
            {
              name: "normalized-noise",
              tolerance: optimizerQuality.investigate.normalizedNoiseAbsolute,
              oneSided: false,
            },
          ]
        : [
            { name: "objective", tolerance: optimizerQuality.objectiveAbsolute, oneSided: false },
            {
              name: "stationarity-residual",
              tolerance:
                "stationarityAbsolute" in optimizerQuality
                  ? optimizerQuality.stationarityAbsolute
                  : undefined,
              oneSided: false,
            },
            {
              name: "normalized-noise",
              tolerance: optimizerQuality.normalizedNoiseAbsolute,
              oneSided: false,
            },
          ];

    for (const [index, rustProjection] of rustProjections.entries()) {
      const pythonProjection = pythonProjections[index];

      for (const gate of gates.filter((entry) => entry.name === "normalized-noise")) {
        const rustEntries = rustProjection.fitQuality?.filter(
          (entry) => entry.name === gate.name,
        );

        const pythonEntries = pythonProjection?.fitQuality?.filter(
          (entry) => entry.name === gate.name,
        );

        const rustValue = rustEntries?.[0]?.value;
        const pythonValue = pythonEntries?.[0]?.value;

        if (
          rustEntries?.length !== 1 ||
          pythonEntries?.length !== 1 ||
          rustValue === undefined ||
          pythonValue === undefined ||
          !Number.isFinite(rustValue) ||
          !Number.isFinite(pythonValue) ||
          (gate.name === "stationarity-residual" && (rustValue < 0 || pythonValue < 0)) ||
          (gate.name === "normalized-noise" && (rustValue <= 0 || pythonValue <= 0))
        ) {
          return {
            caseId: benchmarkCase.id,
            status: "failed",
            comparison,
            note: `Independent optimizer ${gate.name} evidence is missing or exceeds its declared tolerance.`,
          };
        }

        const difference = rustValue - pythonValue;

        if (
          gate.tolerance === undefined ||
          (gate.oneSided ? difference : Math.abs(difference)) <= gate.tolerance
        ) {
          continue;
        }

        if (!outputFirst) {
          return {
            caseId: benchmarkCase.id,
            status: "failed",
            comparison,
            note: `Independent optimizer ${gate.name} evidence is missing or exceeds its declared tolerance.`,
          };
        }

        investigations.push({
          name: gate.name,
          run: rustProjection.run,
          rustValue,
          pythonValue,
          difference,
          threshold: gate.tolerance,
        });
      }
    }
  }

  const evidenceId = benchmarkCase.workload.comparison.evidenceId;

  if (!evidenceIds.has(evidenceId)) {
    return {
      caseId: benchmarkCase.id,
      status: "failed",
      comparison,
      note: `Comparison evidence ${evidenceId} is missing.`,
    };
  }

  const controls =
    benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.uncertainty : undefined;

  if (
    controls !== undefined &&
    [...rustProjections, ...pythonProjections].some(
      (projection) =>
        projection.uncertainty === undefined ||
        projection.uncertainty.output !== controls.output ||
        (pythonProjections.includes(projection) &&
          projection.uncertainty.samples !==
            (draws === undefined ? controls.samples : posteriorPathCount(controls.samples, draws))) ||
        projection.uncertainty.rows === 0 ||
        (benchmarkCase.datasetIdentity !== undefined &&
          projection.uncertainty.rows !== benchmarkCase.datasetIdentity.predictionRows) ||
        projection.uncertainty.replay !== "passed" ||
        (!(rustProjections.includes(projection) && projection.uncertainty.reduction === undefined) &&
        !(
          projection.uncertainty.reduction === "passed" ||
          (projection.uncertainty.reduction === "streamed" &&
            controls.output === "intervals" &&
            projection.uncertainty.rows * controls.samples > maximumSampleCells)
        )) ||
        projection.uncertainty.finite !== "passed",
    )
  ) {
    return {
      caseId: benchmarkCase.id,
      status: "failed",
      comparison,
      note: "Uncertainty dimensions, sample reduction, or replay evidence is missing or failed.",
    };
  }

  const maximum = emptyDifferences();

  for (const [index, rustProjection] of rustProjections.entries()) {
    const pythonProjection = pythonProjections[index];

    if (pythonProjection === undefined || rustProjection.run !== pythonProjection.run) {
      return {
        caseId: benchmarkCase.id,
        status: "failed",
        comparison,
        note: "Independent correctness runs are not aligned.",
      };
    }

    const differences = compareProjection(rustProjection, pythonProjection, benchmarkCase);

    if (differences === undefined) {
      return {
        caseId: benchmarkCase.id,
        status: "failed",
        comparison,
        note: "Fitted metadata, forecast rows, or named component layouts differ.",
      };
    }

    for (const quantity of Object.keys(maximum)) {
      const key: keyof QuantityDifferences =
        quantity === "trend" ||
        quantity === "component" ||
        quantity === "additive" ||
        quantity === "forecast"
          ? quantity
          : "noiseScale";

      maximum[key] = Math.max(maximum[key], differences[key]);
    }
  }

  const quantities: ReadonlyArray<keyof QuantityDifferences> = [
    "trend",
    "component",
    "additive",
    "forecast",
    "noiseScale",
  ];

  const failedQuantities = quantities.filter(
    (quantity) =>
      !quantityPasses(
        maximum[quantity],
        quantity,
        benchmarkCase,
        rustProjections,
        pythonProjections,
      ),
  );

  const intervalRatio =
    controls === undefined
      ? undefined
      : maximumIntervalBoundRatio(
          benchmarkCase,
          // Futures from one draw share its parameters, so the draws bound the Monte Carlo error.
          draws ?? controls.samples,
          rustProjections,
          pythonProjections,
        );

  if (controls !== undefined && intervalRatio === undefined) {
    return {
      caseId: benchmarkCase.id,
      status: "failed",
      comparison,
      maximumDifferences: maximum,
      note: "Uncertainty interval bounds are missing or misaligned.",
    };
  }

  const anomalyDeclaration =
    benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.anomalies : undefined;

  const anomalies =
    anomalyDeclaration === undefined
      ? undefined
      : compareAnomalies(anomalyDeclaration.expected, rustProjections, pythonProjections);

  if (anomalyDeclaration !== undefined && anomalies === undefined) {
    return {
      caseId: benchmarkCase.id,
      status: "failed",
      comparison,
      maximumDifferences: maximum,
      note: "Anomaly flags are missing, misaligned, or not outside their own intervals.",
    };
  }

  const warmStartDeclaration =
    benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.warmStart : undefined;

  const warmStarts =
    warmStartDeclaration === undefined || benchmarkCase.workload.kind !== "map"
      ? undefined
      : compareWarmStarts(
          warmStartDeclaration.baseRows,
          benchmarkCase.workload.configuration.growth,
          rustProjections,
          pythonProjections,
        );

  if (warmStartDeclaration !== undefined && warmStarts === undefined) {
    return {
      caseId: benchmarkCase.id,
      status: "failed",
      comparison,
      maximumDifferences: maximum,
      note: "Warm-start parameters are missing, misaligned, or shaped differently.",
    };
  }

  // Each refit starts from its own library's base fit; a wide gap there is flagged, not failed,
  // because the refit's outputs are gated on their own.
  if (
    warmStartDeclaration !== undefined &&
    warmStarts?.largest !== undefined &&
    Math.abs(warmStarts.largest.difference) > warmStartDeclaration.investigateParameterAbsolute
  ) {
    investigations.push({
      ...warmStarts.largest,
      threshold: warmStartDeclaration.investigateParameterAbsolute,
    });
  }

  const failedChecks = [
    ...failedQuantities,
    ...(intervalRatio !== undefined && intervalRatio > 1 ? ["interval bounds"] : []),
    ...(anomalies !== undefined && anomalies.missedExpected > 0 ? ["injected anomalies"] : []),
  ];

  const passed = failedChecks.length === 0;

  const stationarityNotice =
    optimizerQuality !== undefined && "stationarity" in optimizerQuality
      ? ` Stationarity is diagnostic-only; near-stationarity acceptance is deferred to ${optimizerQuality.stationarity.followUp}.`
      : "";

  const investigated = [...new Set(investigations.map((item) => item.name))].join(", ");

  const investigationNotice =
    investigations.length > 0
      ? draws === undefined
        ? ` ${outputFirst ? "Output-first: investigate" : "Investigate"} internal fit differences in ${investigated}.`
        : ` Investigate sampler diagnostics: ${investigated}.`
      : outputFirst
        ? " Output-first: normalized noise is reported. The Rust public API omits objective and stationarity evidence."
        : "";

  const summary: CaseCorrectnessSummary = {
    caseId: benchmarkCase.id,
    status: passed ? "passed" : "failed",
    comparison,
    maximumDifferences: maximum,
    note: passed
      ? `${
          draws !== undefined
            ? `Verified ${draws}-draw posterior agreement under ${evidenceId}; posterior means and every interval bound matched Python's within their Monte Carlo allowances.`
            : controls === undefined
              ? `Verified equivalent behavior for this configuration under evidence ${evidenceId}.`
              : `Verified fitted point behavior under ${evidenceId}; every interval bound matched Python's scalar simulation within its Monte Carlo allowance. Public output work differs.`
        }${anomalyNotice(anomalies)}${warmStartNotice(warmStarts?.comparison)}${stationarityNotice}${investigationNotice}`
      : `Cross-language quantities exceeded tolerance: ${failedChecks.join(", ")}.${investigationNotice}`,
  };

  const withIntervals: CaseCorrectnessSummary =
    intervalRatio === undefined ? summary : { ...summary, intervalBoundRatio: intervalRatio };

  if (anomalies !== undefined) {
    Object.assign(withIntervals, { anomalies });
  }

  if (warmStarts !== undefined) {
    Object.assign(withIntervals, { warmStart: warmStarts.comparison });
  }

  return outputFirst || draws !== undefined || investigations.length > 0
    ? { ...withIntervals, investigations }
    : withIntervals;
};

const warmStartNotice = (warmStart: WarmStartComparison | undefined): string =>
  warmStart === undefined
    ? ""
    : ` Each library refit from its own fit of the first ${warmStart.baseRows} rows; their starting parameters differed by at most ${warmStart.maximumParameterDifference.toPrecision(3)} in scaled units.`;

const anomalyNotice = (anomalies: AnomalyComparison | undefined): string =>
  anomalies === undefined
    ? ""
    : ` Both libraries flagged all ${anomalies.expected} injected outliers. prophet-rs flagged at most ${anomalies.rustFlagged} rows and Python ${anomalies.pythonFlagged}; ${anomalies.oneSided} were flagged by only one library, each between the two libraries' bounds.`;

/** Build a neutral correctness and absolute-timing report from raw artifacts. */
export const buildBenchmarkReport = (
  manifest: RunManifest,
  cases: ReadonlyArray<BenchmarkCase>,
  rustResult: ImplementationResult,
  pythonResult: ImplementationResult,
  evidenceIds: ReadonlySet<string>,
  mode: "eligibility" | "final" = "final",
): BenchmarkReport => {
  const acceptedMeasurements: Array<BenchmarkMeasurement> = [];
  const timingFailures: Array<BenchmarkReport["timingFailures"][number]> = [];
  const validated = cases.map((benchmarkCase) => ({
    benchmarkCase,
    rust: caseProjectionEvidence(benchmarkCase, rustResult),
    python: caseProjectionEvidence(benchmarkCase, pythonResult),
  }));
  const correctness = validated.map(({ benchmarkCase, rust, python }): CaseCorrectnessSummary => {
    const summary = correctnessForCase(benchmarkCase, rustResult, pythonResult, rust, python, evidenceIds);

    if (mode === "eligibility" || summary.status === "failed") return summary;

    const timing = caseTimingEvidence(benchmarkCase, rustResult, pythonResult);
    if ("error" in timing) {
      timingFailures.push({ caseId: benchmarkCase.id, message: timing.error });
    } else {
      acceptedMeasurements.push(...timing.measurements);
    }

    return summary;
  });

  return {
    schemaVersion: 1,
    run: manifest,
    generatedAt: new Date().toISOString(),
    purpose:
      "Descriptive public API timing and correctness evidence; this report presents absolute measurements without ranking implementations.",
    correctness,
    timings: summarizeMeasurements(acceptedMeasurements),
    timingFailures,
    stationarity: validated.flatMap(({ benchmarkCase, rust: left, python: right }) => {
      const quality = benchmarkCase.optimizerQuality;
      if (quality === undefined || "error" in left || "error" in right) return [];

      return left.projections.flatMap((rust) => {
        const python = right.projections[rust.run];

        const rustResidual = rust.fitQuality?.find(
          (entry) => entry.name === "stationarity-residual",
        )?.value;

        const pythonResidual = python?.fitQuality?.find(
          (entry) => entry.name === "stationarity-residual",
        )?.value;

        if (rustResidual === undefined || pythonResidual === undefined) return [];

        return [
          {
            caseId: benchmarkCase.id,
            run: rust.run,
            rustResidual,
            pythonResidual,
            absoluteDifference: Math.abs(rustResidual - pythonResidual),
            policy: fitQualityPolicy(quality),
            followUp: "stationarity" in quality ? quality.stationarity.followUp : undefined,
          },
        ];
      });
    }),
    calendars: cases.flatMap((benchmarkCase) => {
      if (benchmarkCase.calendarSnapshot === undefined) return [];

      return Array.from({ length: benchmarkCase.independentRuns }, (_, run) => {
        const rust = rustResult.correctness.find(
          (entry) => entry.caseId === benchmarkCase.id && entry.run === run,
        );

        const python = pythonResult.correctness.find(
          (entry) => entry.caseId === benchmarkCase.id && entry.run === run,
        );

        const selection =
          benchmarkCase.workload.kind === "fixed-linear-prediction"
            ? undefined
            : benchmarkCase.workload.configuration.countryHolidays;

        return {
          caseId: benchmarkCase.id,
          run,
          country: selection?.country,
          coverage: selection?.coverage,
          snapshot: benchmarkCase.calendarSnapshot,
          bundledSnapshotVerified:
            rust?.calendarSnapshotId !== undefined &&
            rust.calendarSnapshotId === benchmarkCase.calendarSnapshot?.snapshotId,
          trainingYears: rust?.countryHolidays?.trainingYears ?? [],
          eventColumns: rust?.eventColumnCount,
          rustModelBytes: rust?.serializedModelBytes,
          pythonModelBytes: python?.serializedModelBytes,
        };
      });
    }),
    workloads: cases.flatMap((benchmarkCase) => {
      const uncertainty =
        benchmarkCase.workload.kind === "map" ? benchmarkCase.workload.uncertainty : undefined;

      return uncertainty === undefined
        ? []
        : [
            {
              id: benchmarkCase.id,
              dataset: benchmarkCase.dataset,
              identity: benchmarkCase.datasetIdentity,
              samples: uncertainty.samples,
              output: uncertainty.output,
              evidence: uncertainty.evidence,
              featureColumns:
                benchmarkCase.workload.kind === "map"
                  ? benchmarkCase.workload.configuration.seasonalities.reduce(
                      (count, item) => count + 2 * item.fourierOrder,
                      0,
                    ) +
                    (rustResult.correctness.find((entry) => entry.caseId === benchmarkCase.id)
                      ?.eventColumnCount ??
                      new Set(benchmarkCase.workload.configuration.events.map((item) => item.name))
                        .size) +
                    benchmarkCase.workload.configuration.regressors.length
                  : 0,
              changepoints:
                benchmarkCase.workload.kind === "map"
                  ? benchmarkCase.workload.configuration.changepoints.mode === "explicit"
                    ? benchmarkCase.workload.configuration.changepoints.timestamps.length
                    : benchmarkCase.workload.configuration.changepoints.count
                  : 0,
            },
          ];
    }),
    evaluations: cases.flatMap((benchmarkCase) => {
      if (benchmarkCase.workload.kind !== "evaluation") return [];

      const workload = benchmarkCase.workload;

      const projection = rustResult.correctness.find(
        (item) => item.caseId === benchmarkCase.id,
      )?.evaluation;

      return [
        {
          id: benchmarkCase.id,
          dataset: benchmarkCase.dataset,
          identity: benchmarkCase.datasetIdentity,
          growth: workload.configuration.growth,
          foldCount: workload.plan.cutoffs.length,
          trainingRows: projection?.trainingRows ?? 0,
          assessmentRows: projection?.assessmentRows ?? 0,
          candidates: workload.candidates?.length ?? 0,
          samples: workload.interval?.samples ?? 0,
          seed: workload.interval?.seed,
          intervalWidth: workload.interval?.intervalWidth,
          metricAggregation: workload.metricAggregation,
          candidateOptionsHashes: (workload.candidates ?? []).map((candidate) =>
            createHash("sha256")
              .update(
                JSON.stringify({
                  configuration: workload.configuration,
                  optimizer: workload.pythonOptimizer,
                  candidate,
                }),
              )
              .digest("hex"),
          ),
          featureColumns:
            workload.configuration.seasonalities.reduce(
              (sum, entry) => sum + entry.fourierOrder * 2,
              0,
            ) +
            workload.configuration.regressors.length +
            new Set(workload.configuration.events.map((entry) => entry.name)).size,
          changepoints:
            workload.configuration.changepoints.mode === "explicit"
              ? workload.configuration.changepoints.timestamps.length
              : workload.configuration.changepoints.count,
        },
      ];
    }),
    failures: [...rustResult.failures, ...pythonResult.failures],
    environments: [
      { implementation: rustResult.implementation, environment: rustResult.environment },
      { implementation: pythonResult.implementation, environment: pythonResult.environment },
    ],
  };
};

const milliseconds = (nanoseconds: number): string => (nanoseconds / 1_000_000).toFixed(3);

const reportWorkloadRows = (report: BenchmarkReport): ReadonlyArray<string> =>
  report.workloads.map(
    (workload) =>
      `| ${workload.id} | ${workload.identity?.trainingRows ?? "n/a"} | ${workload.featureColumns} | ${workload.changepoints} | ${workload.identity?.predictionRows ?? "n/a"} | ${workload.identity?.futureRows ?? "n/a"} | ${workload.identity?.horizonDays ?? "n/a"} | ${workload.samples} | ${workload.output} | ${workload.identity?.recipe ?? "n/a"} / ${workload.identity?.sha256 ?? "n/a"} | ${workload.evidence} |`,
  );

const escapeTableCell = (value: string): string =>
  value.replaceAll("|", "\\|").replaceAll("\r\n", "<br>").replaceAll("\n", "<br>");

/** Render a machine-readable benchmark report as reviewable Markdown. */
export const renderBenchmarkMarkdown = (report: BenchmarkReport): string => {
  const lines: Array<string> = [
    `# prophet-rs benchmark — ${report.run.runId}`,
    "",
    report.purpose,
    "",
    "## Correctness",
    "",
    "| Case | Classification | Status | Trend | Component | Additive | Forecast | Noise scale | Interval bounds | Note |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
  ];

  for (const summary of report.correctness) {
    const differences = summary.maximumDifferences;

    lines.push(
      `| ${escapeTableCell(summary.caseId)} | ${summary.comparison} | ${summary.status} | ${differences?.trend.toExponential(3) ?? "n/a"} | ${differences?.component.toExponential(3) ?? "n/a"} | ${differences?.additive.toExponential(3) ?? "n/a"} | ${differences?.forecast.toExponential(3) ?? "n/a"} | ${differences?.noiseScale.toExponential(3) ?? "n/a"} | ${summary.intervalBoundRatio?.toFixed(3) ?? "n/a"} | ${escapeTableCell(summary.note)} |`,
    );
  }

  if (report.calendars.length > 0) {
    lines.push(
      "",
      "## Country calendars and serialized models",
      "",
      "Country fits include bundled lookup and decoding. Prediction and restoration use the holiday columns saved in the model. Snapshot verification compares the ID declared by the bundled manifest with the case declaration. Explicit controls use identical fitted names, occurrences, priors and modes. Model sizes count UTF-8 JSON bytes.",
      "",
      "| Case | Run | Country / coverage | Provider | Snapshot | Bundled snapshot verified | Represented training years | Event columns | prophet-rs model bytes | Python model bytes |",
      "| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
      ...report.calendars.map(
        (item) =>
          `| ${item.caseId} | ${item.run} | ${item.country ?? "explicit"} / ${item.coverage ?? "n/a"} | ${item.snapshot?.prophet ?? "n/a"} / ${item.snapshot?.holidays ?? "n/a"} | ${item.snapshot?.snapshotId ?? "n/a"} | ${item.bundledSnapshotVerified} | ${item.trainingYears.join(", ") || "n/a"} | ${item.eventColumns ?? "n/a"} | ${item.rustModelBytes ?? "n/a"} | ${item.pythonModelBytes ?? "n/a"} |`,
      ),
    );
  }

  if (report.stationarity.length > 0) {
    lines.push(
      "",
      "## Stationarity diagnostics",
      "",
      "Constrained normalized infinity-norm residuals at independently fitted endpoints, not a same-point gradient comparison. Deltas within the Laplace kink tolerance use the subgradient interval on both sides. Equality-gate rows bound the absolute difference. Output-first rows never gate eligibility; they are flagged for investigation when prophet-rs's residual exceeds Python's by more than the declared threshold. Diagnostic-only rows do not certify near-stationarity; EP-097 owns that deferred requirement. Forecast, component, metadata, persistence and applicable uncertainty gates always apply; density and normalized noise also gate except under output-first.",
      "",
      "| Case | Run | prophet-rs residual | Python residual | Absolute difference | Policy | Follow-up |",
      "| --- | ---: | ---: | ---: | ---: | --- | --- |",
      ...report.stationarity.map(
        (row) =>
          `| ${escapeTableCell(row.caseId)} | ${row.run} | ${row.rustResidual.toExponential(6)} | ${row.pythonResidual.toExponential(6)} | ${row.absoluteDifference.toExponential(6)} | ${row.policy} | ${row.followUp ?? "n/a"} |`,
      ),
    );
  }

  const investigations = report.correctness.flatMap((summary) =>
    (summary.investigations ?? []).map((item) => ({ caseId: summary.caseId, ...item })),
  );

  if (investigations.length > 0) {
    lines.push(
      "",
      "## Output-first investigation flags",
      "",
      "Internal fit evidence that differs from Python beyond its declared investigation threshold. These rows do not fail the case: fitted outputs gate eligibility. Each flag should be explained in validation notes. The report uses each case's declared normalized-noise threshold or MCMC diagnostic allowances.",
      "",
      "| Case | Run | Quantity | prophet-rs | Python | prophet-rs - Python | Threshold |",
      "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
      ...investigations.map(
        (row) =>
          `| ${escapeTableCell(row.caseId)} | ${row.run} | ${row.name} | ${row.rustValue.toExponential(6)} | ${row.pythonValue.toExponential(6)} | ${row.difference.toExponential(6)} | ${row.threshold.toExponential(3)} |`,
      ),
    );
  }

  lines.push(
    "",
    "## Checks outside the public API",
    "",
    "The Rust API exposes fitted noise and posterior sampler diagnostics. MAP optimizer objective and stationarity checks are omitted. The Rust interval API exposes bounds. The report omits Rust path counts and raw-draw quantile reconstruction. Evaluation checks the built-in metrics exposed by both libraries.",
    "",
    "## Uncertainty workloads",
    "",
    "prophet-rs measures predict_with_intervals and Python measures scalar predict. The run gates replay, finite dimensions, fitted points and bounds. The algorithms use independent draws.",
    "",
    "Both anomaly phases include a fresh fit, in-sample intervals and strict exceedance. Both libraries must flag every declared outlier.",
    "",
    "| Case | N | Features | Changepoints | Rows | Future | Horizon (days) | Requested samples | Output | Dataset recipe / SHA-256 | Evidence |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ...reportWorkloadRows(report),
    "",
    "## Evaluation workloads",
    "",
    "Point alignment is gated before timing. Point and interval timings include adapter input conversion and sequential cross-validation. Python also times the full-history fit required by its API and uses vectorized intervals. The measurements describe absolute times for each public API.",
    "",
    "| Case | Recipe / SHA-256 | Model | C | F | Training visits | Assessment rows | Features | Points | S | Seed / width | Metric aggregation | Candidate option hashes (input order) |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ...report.evaluations.map(
      (item) =>
        `| ${item.id} | ${item.identity?.recipe ?? "n/a"} / ${item.identity?.sha256 ?? "n/a"} | ${item.growth} | ${item.candidates} | ${item.foldCount} | ${item.trainingRows} | ${item.assessmentRows} | ${item.featureColumns} | ${item.changepoints} | ${item.samples} | ${item.seed ?? "n/a"} / ${item.intervalWidth ?? "n/a"} | ${item.metricAggregation} | ${item.candidateOptionsHashes.join(", ") || "n/a"} |`,
    ),
    "",
    "## Absolute timings",
    "",
    "Only cases with accepted correctness evidence appear below. Values combine retained samples from all independent runs. Percentiles are descriptive; small sample counts do not establish stable tail behavior.",
    "",
    "| Case | Phase | Implementation | Samples | Median (ms) | p90 (ms) | Min (ms) | Max (ms) | Worker peak RSS (MiB) |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
  );

  for (const timing of report.timings) {
    lines.push(
      `| ${escapeTableCell(timing.caseId)} | ${timing.phase} | ${timing.implementation} | ${timing.sampleCount} | ${milliseconds(timing.medianNanoseconds)} | ${milliseconds(timing.p90Nanoseconds)} | ${milliseconds(timing.minimumNanoseconds)} | ${milliseconds(timing.maximumNanoseconds)} | ${timing.peakRssBytes === undefined ? "n/a" : (timing.peakRssBytes / 1_048_576).toFixed(1)} |`,
    );
  }

  if (report.timingFailures.length > 0) {
    lines.push(
      "",
      "## Timing failures",
      "",
      "| Case | Message |",
      "| --- | --- |",
      ...report.timingFailures.map(
        ({ caseId, message }) => `| ${escapeTableCell(caseId)} | ${escapeTableCell(message)} |`,
      ),
    );
  }

  lines.push("", "## Failures", "");

  if (report.failures.length === 0) {
    lines.push("No structured failures were recorded.");
  } else {
    lines.push(
      "| Case | Implementation | Run | Stage | Message |",
      "| --- | --- | ---: | --- | --- |",
    );

    for (const failure of report.failures) {
      lines.push(
        `| ${escapeTableCell(failure.caseId)} | ${failure.implementation} | ${failure.run} | ${failure.stage} | ${escapeTableCell(failure.message)} |`,
      );
    }
  }

  const { containerPlatform, emulated } = report.run;
  const accuracy = report.run.correctnessPlatform ?? { platform: containerPlatform, emulated };
  const warning = oraclePlatformWarning(accuracy.platform);

  lines.push(
    "",
    "## Provenance",
    "",
    `- Git revision: \`${report.run.gitRevision}\`${report.run.gitDirty ? " (dirty)" : ""}`,
    `- Host: \`${report.run.hostPlatform} ${report.run.hostRelease}/${report.run.hostArchitecture}\` (\`${report.run.hostProcessor}\`)`,
    `- Correctness platform: \`${accuracy.platform}\` (${accuracy.emulated ? "emulated" : "native"})`,
    `- Timing platform: \`${containerPlatform}\` (${emulated ? "emulated" : "native"})`,
    ...(warning === undefined ? [] : [`- **Warning:** ${warning}`]),
    `- Selected cases: ${report.run.selectedCases.map((value) => `\`${value}\``).join(", ")}`,
    "- Commands:",
    ...report.run.commands.map((command) => `  - \`${command}\``),
    "- Container images:",
    ...report.run.containerImages.map((image) => `  - \`${image.name}\`: \`${image.value}\``),
    "",
  );

  for (const entry of report.environments) {
    lines.push(
      `### ${entry.implementation} timing environment`,
      "",
      `- Runtime: \`${entry.environment.runtime} ${entry.environment.runtimeVersion}\``,
      `- Container: \`${entry.environment.operatingSystem}/${entry.environment.architecture}\``,
      `- Processor: \`${entry.environment.processor}\``,
      `- Versions: ${entry.environment.versions.map((version) => `\`${version.name}=${version.value}\``).join(", ")}`,
      `- Numerical threads: ${entry.environment.numericalThreads.map((control) => `\`${control.name}=${control.value}\``).join(", ")}`,
      `- Resources: ${entry.environment.resources.map((resource) => `\`${resource.name}=${resource.value}\``).join(", ")}`,
      `- Memory: ${entry.environment.memoryMeasurement}`,
      "",
    );
  }

  return `${lines.join("\n")}\n`;
};
