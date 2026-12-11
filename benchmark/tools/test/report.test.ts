import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { Effect } from "effect";
import { describe, expect, it } from "vitest";

import { parseBenchmarkCases, type BenchmarkCase } from "../case.ts";
import { evaluationCases } from "../../cases/diagnostics/evaluation.ts";
import { mcmcCases } from "../../cases/bayesian/mcmc.ts";
import { linearGrowthEdgeCases } from "../../cases/growth/linear/edge-cases.ts";
import { anomalyCases } from "../../cases/uncertainty/anomalies.ts";
import { uncertaintyCases } from "../../cases/uncertainty/public-api.ts";
import { buildBenchmarkReport, renderBenchmarkMarkdown } from "../report.ts";
import {
  parseImplementationResult,
  parseRunManifest,
  type CorrectnessProjection,
  type ForecastProjection,
} from "../result.ts";

const environment = {
  runtime: "test",
  runtimeVersion: "1",
  operatingSystem: "linux",
  architecture: "arm64",
  processor: "test-cpu",
  containerPlatform: "linux/arm64",
  versions: [],
  artifactHashes: [],
  numericalThreads: [],
  resources: [],
  memoryMeasurement: "unsupported",
};

const tolerances = {
  trend: { absolute: 1e-9, relative: 1e-9 },
  component: { absolute: 1e-9, relative: 1e-9 },
  additive: { absolute: 1e-9, relative: 1e-9 },
  forecast: { absolute: 1e-9, relative: 1e-9 },
  noiseScale: { absolute: 1e-9, relative: 1e-9 },
  persistence: { absolute: 1e-12, relative: 0 },
};

const forecast = {
  timestamp: 1_704_067_200_000,
  value: 3,
  trend: 3,
  additive: 0,
  multiplicative: 0,
  seasonalities: [],
  events: [],
  regressors: [],
};

const forecastEvidence = (forecasts: ReadonlyArray<ForecastProjection>, noiseScale?: number) => {
  const evidence = noiseScale === undefined ? { forecasts } : { forecasts, noiseScale };
  return { ...evidence, forecasts: [...forecasts], restoration: { inProcess: evidence, freshProcess: evidence } };
};

const identityFor = (timestamps: ReadonlyArray<number>) => ({
  recipe: "test",
  sha256: "test-sha256",
  trainingRows: 20,
  predictionRows: timestamps.length,
  predictionTimestamps: timestamps,
  futureRows: timestamps.length,
  horizonDays: 1,
});

const parseReportCases = (input: unknown) => parseBenchmarkCases(input).pipe(
  Effect.map((cases) => cases.map((item) => ({
    ...item,
    datasetIdentity: item.datasetIdentity ?? identityFor([forecast.timestamp]),
  }))),
);

const correctness = {
  caseId: "fixed",
  run: 0,
  status: "locally-passed",
  modelKind: "linear-trend",
  changepointTimestamps: [],
  seasonalities: [],
  events: [],
  regressors: [],
  ...forecastEvidence([forecast]),
};

const makeResultInput = (implementation: "prophet-rs" | "python-prophet", value: number) => ({
  schemaVersion: 1,
  implementation,
  generatedAt: "2024-01-01T00:00:00.000Z",
  environment,
  measurements: [
    {
      caseId: "fixed",
      implementation,
      phase: "warm-predict",
      comparison: "equivalent-equation",
      evidenceId: "fixed-v1",
      run: 0,
      samplesNanoseconds: [value, value * 2, value * 3],
      correctness: "locally-passed",
    },
  ],
  failures: [],
  correctness: [structuredClone(correctness)],
});

const caseInput = {
  id: "fixed",
  dataset: "generated/fixed.json",
  workload: {
    kind: "fixed-linear-prediction",
    comparison: { kind: "equivalent-equation", evidenceId: "fixed-v1" },
    parameters: { intercept: 1, slope: 2, timeOrigin: 1, timeScale: 1 },
  },
  phases: ["warm-predict"],
  warmupIterations: 1,
  measuredIterations: 3,
  independentRuns: 1,
  timeoutSeconds: 60,
  correctnessTolerances: tolerances,
};

const manifestInput = {
  schemaVersion: 1,
  runId: "test-run",
  createdAt: "2024-01-01T00:00:00.000Z",
  gitRevision: "abc123",
  gitDirty: false,
  hostPlatform: "darwin",
  hostRelease: "25.0.0",
  hostArchitecture: "arm64",
  hostProcessor: "Apple M4 Pro",
  containerPlatform: "linux/arm64",
  emulated: false,
  selectedCases: ["fixed"],
  commands: ["BENCHMARK_CONTAINER_PLATFORM=linux/arm64 docker compose run"],
  inputHashes: [],
  containerImages: [],
};

const optimizerCase = linearGrowthEdgeCases.find(
  (benchmarkCase) => benchmarkCase.id === "map-training-ordered-auto",
);

const optimizerEvidence = optimizerCase?.workload.comparison.evidenceId ?? "";

/** The retired linear policy: objective and noise gate, stationarity reported only. */
const deferredStationarity = {
  objectiveAbsolute: 0.01,
  normalizedNoiseAbsolute: 0.0002,
  stationarity: { kind: "diagnostic-only", followUp: "EP-097" },
} as const;

const optimizerQualityEntries = [
  { name: "objective", value: -550.96916 },
  { name: "stationarity-residual", value: 161.287 },
  { name: "normalized-noise", value: 0.00182925 },
];

const optimizerResultInput = (
  implementation: "prophet-rs" | "python-prophet",
  fitQuality: ReadonlyArray<{ readonly name: string; readonly value: number }>,
) => ({
  ...makeResultInput(implementation, 100),
  correctness: [{ ...correctness, modelKind: "linear-piecewise-map", ...forecastEvidence([forecast], 0.2), fitQuality }],
  measurements: [
    {
      ...makeResultInput(implementation, 100).measurements[0],
      comparison: "equivalent-objective",
      evidenceId: optimizerEvidence,
    },
  ],
});

const optimizerReport = async (
  left: ReadonlyArray<{ readonly name: string; readonly value: number }>,
  right: ReadonlyArray<{ readonly name: string; readonly value: number }>,
  quality?: BenchmarkCase["optimizerQuality"],
) => {
  if (optimizerCase === undefined) throw new Error("Expected frozen automatic linear case");

  const [cases, manifest, rustResult, pythonResult] = await Promise.all([
    Effect.runPromise(
      parseReportCases([
        {
          ...optimizerCase,
          id: "fixed",
          independentRuns: 1,
          measuredIterations: 3,
          phases: ["warm-predict"],
          optimizerQuality: quality ?? optimizerCase.optimizerQuality,
        },
      ]),
    ),
    Effect.runPromise(parseRunManifest(manifestInput)),
    Effect.runPromise(parseImplementationResult(optimizerResultInput("prophet-rs", left))),
    Effect.runPromise(parseImplementationResult(optimizerResultInput("python-prophet", right))),
  ]);

  return buildBenchmarkReport(
    manifest,
    cases,
    rustResult,
    pythonResult,
    new Set([optimizerEvidence]),
  );
};

describe("forecast worker protocol", () => {
  it("requires every requested row, component and noise scale on both sides and in replay", async () => {
    if (optimizerCase === undefined || optimizerCase.workload.kind !== "map") {
      throw new Error("Expected frozen MAP case");
    }
    const workload = optimizerCase.workload;
    const cases = await Effect.runPromise(parseReportCases([{
      ...optimizerCase,
      id: "fixed",
      independentRuns: 1,
      measuredIterations: 3,
      phases: ["warm-predict"],
      workload: {
        ...workload,
        configuration: {
          ...workload.configuration,
          seasonalities: [{ name: "weekly-custom", periodDays: 7, fourierOrder: 2 }],
        },
      },
    }]));
    const manifest = await Effect.runPromise(parseRunManifest(manifestInput));
    const row: ForecastProjection = {
      ...forecast,
      seasonalities: [{ name: "weekly-custom", mode: "additive", value: 0 }],
    };
    const valid = { ...optimizerResultInput("prophet-rs", optimizerQualityEntries).correctness[0],
      ...forecastEvidence([row], 0.2) };
    const input = async (name: "prophet-rs" | "python-prophet") =>
      Effect.runPromise(parseImplementationResult({
        ...optimizerResultInput(name, optimizerQualityEntries),
        correctness: [valid],
      }));
    const [rust, python] = await Promise.all([input("prophet-rs"), input("python-prophet")]);
    const projection = rust.correctness[0];
    const replay = projection?.restoration;
    if (projection === undefined || replay === undefined) throw new Error("Missing fixture");

    const build = (left: CorrectnessProjection, right: CorrectnessProjection) => buildBenchmarkReport(
      manifest, cases, { ...rust, correctness: [left] }, { ...python, correctness: [right] },
      new Set([optimizerEvidence]),
    );
    expect(build(projection, projection).correctness[0]?.status).toBe("passed");

    const { noiseScale: _omitted, ...withoutNoise } = projection;
    const withoutComponent = { ...row, seasonalities: [] };
    for (const corrupted of [
      { ...projection, forecasts: [] },
      withoutNoise,
      { ...projection, forecasts: [withoutComponent] },
      { ...projection, forecasts: [{ ...row, seasonalities: [
        { name: "weekly-custom", mode: "multiplicative" as const, factor: 0, contribution: 0 },
      ] }] },
    ]) {
      const recorded = build(corrupted, corrupted);
      expect(recorded.correctness[0]?.note).toContain("Worker protocol failure");
      expect(recorded.timings).toEqual([]);
    }

    for (const corrupted of [
      { ...withoutComponent, timestamp: row.timestamp + 1 },
      withoutComponent,
      { ...row, value: Number.NaN },
    ]) {
      const invalidReplay = { ...projection, restoration: {
        ...replay,
        freshProcess: { ...replay.freshProcess, forecasts: [corrupted] },
      } };
      expect(build(invalidReplay, projection).correctness[0]?.note).toContain("Worker protocol failure");
      expect(build(projection, invalidReplay).correctness[0]?.note).toContain("Worker protocol failure");
    }
  });
});

describe("linear fit-quality acceptance with deferred stationarity", () => {
  const outputFirst = {
    kind: "output-first",
    investigate: {
      objectiveAbsolute: 0.01,
      normalizedNoiseAbsolute: 0.0002,
      stationarityExcess: 0.01,
    },
  } as const;

  const withValues = (values: Readonly<Record<string, number>>) =>
    optimizerQualityEntries.map((entry) => ({
      ...entry,
      value: values[entry.name] ?? entry.value,
    }));

  it("passes output-first cases with matching outputs and reports internal differences", async () => {
    const report = await optimizerReport(
      withValues({
        objective: -550.94,
        "stationarity-residual": 161.4,
        "normalized-noise": 0.0021,
      }),
      optimizerQualityEntries,
      outputFirst,
    );

    expect(report.correctness[0]?.status).toBe("passed");
    expect(report.timings).toHaveLength(2);
    expect(report.correctness[0]?.investigations?.map((item) => item.name)).toEqual([
      "normalized-noise",
    ]);
    expect(report.correctness[0]?.investigations?.[0]).toMatchObject({
      run: 0,
      rustValue: 0.0021,
      pythonValue: optimizerQualityEntries.find((entry) => entry.name === "normalized-noise")?.value,
      threshold: 0.0002,
    });
    expect(report.correctness[0]?.note).toContain("investigate");
    expect(report.stationarity[0]?.policy).toBe("output-first");
    expect(renderBenchmarkMarkdown(report)).toContain("## Output-first investigation flags");
  });

  it.each([
    { name: "normalized-noise", value: 0.0021 },
    { name: "normalized-noise", value: 0 },
  ])("withholds timing for invalid or out-of-bound $name=$value", async ({ name, value }) => {
    const report = await optimizerReport(
      optimizerQualityEntries,
      optimizerQualityEntries.map((entry) => (entry.name === name ? { ...entry, value } : entry)),
      deferredStationarity,
    );

    expect(report.correctness[0]?.status).toBe("failed");
    expect(report.timings).toEqual([]);
  });

  it.each(["normalized-noise"])(
    "requires exactly one %s diagnostic from each implementation",
    async (name) => {
      const missing = optimizerQualityEntries.filter((entry) => entry.name !== name);
      const entry = optimizerQualityEntries.find((item) => item.name === name);

      if (entry === undefined) throw new Error("Expected named diagnostic");

      for (const malformed of [missing, [...optimizerQualityEntries, entry]]) {
        for (const [left, right] of [
          [malformed, optimizerQualityEntries],
          [optimizerQualityEntries, malformed],
        ]) {
          const report = await optimizerReport(left ?? [], right ?? []);

          expect(report.correctness[0]?.status).toBe("failed");
          expect(report.timings).toEqual([]);
        }
      }
    },
  );

  it("rejects nonfinite diagnostic payloads at the result boundary", async () => {
    for (const value of [Number.NaN, Number.POSITIVE_INFINITY]) {
      const failure = await Effect.runPromise(
        Effect.flip(
          parseImplementationResult(
            optimizerResultInput(
              "prophet-rs",
              optimizerQualityEntries.map((entry) =>
                entry.name === "stationarity-residual" ? { ...entry, value } : entry,
              ),
            ),
          ),
        ),
      );

      expect(failure._tag).toBe("BenchmarkResultError");
    }
  });

  it.each([
    { policy: "deferred stationarity", quality: deferredStationarity },
    { policy: "output-first", quality: outputFirst },
  ])("does not bypass forecasts, metadata or persistence under $policy", async ({ quality }) => {
    if (optimizerCase === undefined) throw new Error("Expected frozen automatic linear case");

    const cases = await Effect.runPromise(
      parseReportCases([
        {
          ...optimizerCase,
          id: "fixed",
          independentRuns: 1,
          measuredIterations: 3,
          phases: ["warm-predict"],
          optimizerQuality: quality ?? optimizerCase.optimizerQuality,
        },
      ]),
    );

    const manifest = await Effect.runPromise(parseRunManifest(manifestInput));

    const rustResult = await Effect.runPromise(
      parseImplementationResult(optimizerResultInput("prophet-rs", optimizerQualityEntries)),
    );

    for (const mismatch of [
      { forecasts: [{ ...forecast, value: 20, trend: 20 }] },
      { modelKind: "unexpected" },
      {
        restoration: {
          inProcess: { forecasts: [forecast], noiseScale: 0.2 },
          freshProcess: { forecasts: [{ ...forecast, value: 4 }], noiseScale: 0.2 },
        },
      },
      { run: 1 },
    ]) {
      const input = optimizerResultInput("python-prophet", optimizerQualityEntries);

      const pythonResult = await Effect.runPromise(
        parseImplementationResult({
          ...input,
          correctness: [{ ...input.correctness[0], ...mismatch }],
        }),
      );

      const report = buildBenchmarkReport(
        manifest,
        cases,
        rustResult,
        pythonResult,
        new Set([optimizerEvidence]),
      );

      expect(report.correctness[0]?.status).toBe("failed");
      expect(report.timings).toEqual([]);
    }
  });
});

describe("benchmark reporting", () => {
  it("reports correctness emulation separately from native timings", async () => {
    const [manifest, cases, adapter, python] = await Promise.all([
      Effect.runPromise(
        parseRunManifest({
          ...manifestInput,
          correctnessPlatform: { platform: "linux/amd64", emulated: true },
        }),
      ),
      Effect.runPromise(parseReportCases([caseInput])),
      Effect.runPromise(parseImplementationResult(makeResultInput("prophet-rs", 100))),
      Effect.runPromise(parseImplementationResult(makeResultInput("python-prophet", 200))),
    ]);

    const report = buildBenchmarkReport(manifest, cases, adapter, python, new Set(["fixed-v1"]));
    const markdown = renderBenchmarkMarkdown(report);

    expect(report.correctness[0]?.status).toBe("passed");
    expect(report.timings).toHaveLength(2);
    expect(markdown).toContain("Correctness platform: `linux/amd64` (emulated)");
    expect(markdown).toContain("Timing platform: `linux/arm64` (native)");
    expect(markdown).not.toContain("**Warning:**");

    const overridden = renderBenchmarkMarkdown({
      ...report,
      run: { ...manifest, correctnessPlatform: { platform: "linux/arm64", emulated: false } },
    });

    expect(overridden).toContain("**Warning:** The Python oracle uses `linux/arm64`");
  });

  it("requires country proof and pinned identity even when both adapters omit it", async () => {
    const snapshot = {
      snapshotId: `sha256:${"a".repeat(64)}`,
      prophet: "1.4.0",
      holidays: "0.104",
    };

    const proof: NonNullable<CorrectnessProjection["countryHolidays"]> = {
      country: "BV",
      coverage: "reject-known-gaps",
      priorScale: 10,
      provider: { prophet: "1.4.0", holidays: "0.104" },
      trainingYears: [2024],
      columns: [],
      trainingActivations: [],
      predictionActivations: [],
      ignoredPredictionNames: [],
    };

    const declarations = await Effect.runPromise(
      parseReportCases([
        {
          ...caseInput,
          calendarSnapshot: snapshot,
          workload: {
            kind: "map",
            comparison: { kind: "equivalent-objective", evidenceId: "country-calendar-public-v1" },
            configuration: {
              growth: "flat",
              scaling: "absmax",
              seasonalityMode: "additive",
              holidaysMode: "additive",
              changepoints: { mode: "explicit", timestamps: [] },
              changepointPriorScale: 0.05,
              seasonalities: [],
              events: [],
              regressors: [],
              countryHolidays: { country: "BV", coverage: "reject-known-gaps", priorScale: 10 },
            },
            pythonOptimizer: { algorithm: "Auto", maxIterations: 10000, newtonFallback: true },
          },
        },
      ]),
    );

    const manifest = await Effect.runPromise(parseRunManifest(manifestInput));
    const evidence = new Set(["country-calendar-public-v1"]);

    const result = async (
      implementation: "prophet-rs" | "python-prophet",
      metadata: Pick<
        CorrectnessProjection,
        "countryHolidays" | "calendarSnapshotId" | "eventColumnCount"
      >,
    ) => {
      const input = makeResultInput(implementation, 100);

      return Effect.runPromise(
        parseImplementationResult({
          ...input,
          measurements: input.measurements.map((entry) => ({
            ...entry,
            comparison: "equivalent-objective",
            evidenceId: "country-calendar-public-v1",
          })),
          correctness: [
            {
              ...correctness,
              modelKind: "flat-map",
              ...forecastEvidence([forecast], 0.2),
              fitQuality: [{ name: "objective", value: 1 }],
              eventColumnCount: 0,
              serializedModelBytes: implementation === "prophet-rs" ? 2000 : 1000,
              ...metadata,
            },
          ],
        }),
      );
    };

    const python = await result("python-prophet", { countryHolidays: proof });

    const rust = await result("prophet-rs", {
      countryHolidays: proof,
      calendarSnapshotId: snapshot.snapshotId,
    });

    const passing = buildBenchmarkReport(manifest, declarations, rust, python, evidence);

    expect(passing.correctness[0], JSON.stringify(passing.correctness[0])).toMatchObject({
      status: "passed",
    });
    expect(passing.calendars[0]).toMatchObject({
      country: "BV",
      bundledSnapshotVerified: true,
      eventColumns: 0,
      rustModelBytes: 2000,
      pythonModelBytes: 1000,
    });
    expect(renderBenchmarkMarkdown(passing)).toContain("prophet-rs model bytes");

    const omitted = buildBenchmarkReport(
      manifest,
      declarations,
      await result("prophet-rs", {}),
      await result("python-prophet", {}),
      evidence,
    );

    expect(omitted.correctness[0]?.status).toBe("failed");
    expect(omitted.timings).toEqual([]);

    for (const metadata of [
      { countryHolidays: proof, calendarSnapshotId: `sha256:${"b".repeat(64)}` },
      { countryHolidays: proof, calendarSnapshotId: snapshot.snapshotId, eventColumnCount: 1 },
      { countryHolidays: { ...proof, country: "US" }, calendarSnapshotId: snapshot.snapshotId },
      {
        countryHolidays: { ...proof, predictionActivations: [1] as const },
        calendarSnapshotId: snapshot.snapshotId,
      },
    ]) {
      const failed = buildBenchmarkReport(
        manifest,
        declarations,
        await result("prophet-rs", metadata),
        python,
        evidence,
      );

      expect(failed.correctness[0]?.status).toBe("failed");
      expect(failed.timings).toEqual([]);
    }
  });

  it.each([
    "evaluation-linear-point",
    "evaluation-logistic-point",
    "evaluation-logistic-large-point",
    "evaluation-logistic-large-months-metrics",
  ])("withholds metric timings for %s when parity evidence is missing", async (caseId) => {
    const evaluationCase = evaluationCases.find((item) => item.id === caseId);
    if (evaluationCase === undefined) throw new Error(`Unknown evaluation case ${caseId}`);

    const resultInput = (implementation: "prophet-rs" | "python-prophet") => {
      const input = makeResultInput(implementation, 10);
      return {
        ...input,
        correctness: [
          {
            ...correctness,
            caseId,
            evaluation: {
              cutoffs: [0],
              trainingRows: 20,
              assessmentRows: 1,
              mae: 0,
              rows: [{ cutoff: 0, timestamp: 86_400_000, actual: 2, predicted: 2 }],
            },
          },
        ],
        measurements: [
          {
            ...input.measurements[0],
            caseId,
            phase: "evaluation-metrics",
            comparison: "different-public-work",
            evidenceId: evaluationCase.workload.comparison.evidenceId,
          },
        ],
      };
    };

    const [cases, manifest, rust, python] = await Promise.all([
      Effect.runPromise(parseReportCases([{ ...evaluationCase, independentRuns: 1 }])),
      Effect.runPromise(parseRunManifest({ ...manifestInput, selectedCases: [caseId] })),
      Effect.runPromise(parseImplementationResult(resultInput("prophet-rs"))),
      Effect.runPromise(parseImplementationResult(resultInput("python-prophet"))),
    ]);
    const report = buildBenchmarkReport(
      manifest,
      cases,
      rust,
      python,
      new Set([evaluationCase.workload.comparison.evidenceId]),
    );

    expect(report.correctness[0]).toMatchObject({
      caseId,
      status: "failed",
      note: "Python metric parity evidence is missing.",
    });
    expect(report.timings).toHaveLength(0);
  });

  it("parses explicitly encoded non-finite metric scores", async () => {
    const scores = ["Infinity", "-Infinity", "NaN", 1.5];
    const projection = {
      ...correctness,
      evaluation: {
        cutoffs: [0],
        trainingRows: 20,
        assessmentRows: 1,
        rows: [{ cutoff: 0, timestamp: 86_400_000, actual: 0, predicted: 2 }],
        mae: 2,
        metricParity: [
          {
            horizon: "duration",
            metrics: ["mae", "rmse", "smape", "mdape"],
            order: [0],
            points: [{ horizon: 86_400_000, scores }],
          },
        ],
      },
    };
    const raw = { ...makeResultInput("python-prophet", 10), correctness: [projection] };
    const decoded = await Effect.runPromise(parseImplementationResult(raw));

    expect(decoded.correctness[0]?.evaluation?.metricParity?.[0]?.points[0]?.scores).toEqual(scores);
  });

  it.each(["missing", "duplicate", "wrong sample count", "wrong implementation"])(
    "rejects %s final timing evidence and suppresses both implementations' timings",
    async (variant) => {
      const [cases, manifest, rust, python] = await Promise.all([
        Effect.runPromise(parseReportCases([caseInput])),
        Effect.runPromise(parseRunManifest(manifestInput)),
        Effect.runPromise(parseImplementationResult(makeResultInput("prophet-rs", 10))),
        Effect.runPromise(parseImplementationResult(makeResultInput("python-prophet", 100))),
      ]);
      const [measurement] = python.measurements;
      if (measurement === undefined) throw new Error("Missing test measurement");
      const measurements = {
        missing: [],
        duplicate: [measurement, measurement],
        "wrong sample count": [{ ...measurement, samplesNanoseconds: [100] }],
        "wrong implementation": [{ ...measurement, implementation: rust.implementation }],
      }[variant] ?? [];
      const report = buildBenchmarkReport(
        manifest,
        cases,
        rust,
        { ...python, measurements },
        new Set(["fixed-v1"]),
      );

      expect(report.correctness[0]?.status).toBe("passed");
      expect(report.timingFailures).toEqual([
        { caseId: "fixed", message: expect.stringContaining("timing") },
      ]);
      expect(report.timings).toEqual([]);
    },
  );

  it("writes a passing oracle verdict and exits nonzero when a native timing worker fails", async () => {
    const directory = await mkdtemp(resolve(tmpdir(), "prophet-report-"));
    const manifest = {
      ...manifestInput,
      correctnessPlatform: { platform: "linux/amd64", emulated: true },
    };
    const failedTiming = {
      caseId: "fixed",
      implementation: "python-prophet",
      run: 0,
      stage: "runtime",
      benchmarkStage: "timing",
      message: "Worker exited with status 1",
    };
    const python = {
      ...makeResultInput("python-prophet", 100),
      measurements: [],
      failures: [failedTiming],
    };
    const casesPath = resolve(directory, "cases.json");
    const evidencePath = resolve(directory, "evidence.json");

    try {
      await Promise.all([
        writeFile(resolve(directory, "manifest.json"), JSON.stringify(manifest)),
        writeFile(
          resolve(directory, "prophet-rs.json"),
          JSON.stringify(makeResultInput("prophet-rs", 10)),
        ),
        writeFile(resolve(directory, "python-prophet.json"), JSON.stringify(python)),
        writeFile(
          casesPath,
          JSON.stringify([{ ...caseInput, datasetIdentity: identityFor([forecast.timestamp]) }]),
        ),
        writeFile(
          evidencePath,
          JSON.stringify({
            schemaVersion: 1,
            evidence: [
              { id: "fixed-v1", classification: "equivalent-equation", statement: "Test", checks: [] },
            ],
          }),
        ),
      ]);
      const cli = spawnSync(
        process.execPath,
        [fileURLToPath(new URL("../report-cli.ts", import.meta.url))],
        {
          encoding: "utf8",
          env: {
            ...process.env,
            BENCHMARK_RUN_DIRECTORY: directory,
            BENCHMARK_CASES_PATH: casesPath,
            BENCHMARK_EVIDENCE_PATH: evidencePath,
            BENCHMARK_REPORT_MODE: "final",
          },
        },
      );

      expect(cli.status, cli.stderr).toBe(1);
      expect(cli.stderr).toContain("Benchmark failures recorded");
      const report: unknown = JSON.parse(await readFile(resolve(directory, "report.json"), "utf8"));
      expect(report).toMatchObject({
        correctness: [
          {
            caseId: "fixed",
            status: "passed",
            note: expect.stringContaining("Verified equivalent behavior"),
          },
        ],
        timings: [],
        timingFailures: [
          { caseId: "fixed", message: expect.stringContaining("timing worker failed") },
        ],
        failures: [failedTiming],
      });
      const markdown = await readFile(resolve(directory, "report.md"), "utf8");
      expect(markdown).toContain("## Timing failures");
      expect(markdown).toContain(failedTiming.message);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("rejects evaluation row counts that disagree with the claimed assessment rows", async () => {
    const evaluationCase = evaluationCases.find((item) => item.id === "evaluation-linear-point");
    if (evaluationCase === undefined) throw new Error("Missing evaluation case");
    const { id: caseId } = evaluationCase;
    const evaluation = { cutoffs: [0], trainingRows: 20, assessmentRows: 14, rows: [], mae: 0 };
    const input = (implementation: "prophet-rs" | "python-prophet") => ({
      ...makeResultInput(implementation, 10),
      correctness: [{ ...correctness, caseId, evaluation }],
    });
    const [cases, manifest, rust, python] = await Promise.all([
      Effect.runPromise(parseReportCases([{ ...evaluationCase, independentRuns: 1 }])),
      Effect.runPromise(parseRunManifest({ ...manifestInput, selectedCases: [caseId] })),
      Effect.runPromise(parseImplementationResult(input("prophet-rs"))),
      Effect.runPromise(parseImplementationResult(input("python-prophet"))),
    ]);
    const report = buildBenchmarkReport(
      manifest, cases, rust, python, new Set([evaluationCase.workload.comparison.evidenceId]),
    );

    expect(report.correctness[0]).toMatchObject({
      caseId, status: "failed", note: expect.stringContaining("Evaluation forecast evidence is missing or incomplete"),
    });
  });

  it("reports accepted absolute timings and native provenance without rankings", async () => {
    const [cases, manifest, rustResult, pythonResult] = await Promise.all([
      Effect.runPromise(parseReportCases([caseInput])),
      Effect.runPromise(parseRunManifest(manifestInput)),
      Effect.runPromise(parseImplementationResult(makeResultInput("prophet-rs", 10))),
      Effect.runPromise(parseImplementationResult(makeResultInput("python-prophet", 100))),
    ]);

    const report = buildBenchmarkReport(
      manifest,
      cases,
      rustResult,
      pythonResult,
      new Set(["fixed-v1"]),
    );

    const markdown = renderBenchmarkMarkdown(report);

    expect(report.correctness[0]?.status).toBe("passed");
    expect(report.correctness[0]?.note).toContain(
      "Verified equivalent behavior for this configuration",
    );
    expect(report.timings).toHaveLength(2);
    expect(markdown).toContain("Absolute timings");
    expect(markdown).toContain("Correctness platform: `linux/arm64` (native)");
    expect(markdown).toContain("Timing platform: `linux/arm64` (native)");
    expect(markdown).toContain("Apple M4 Pro");
    expect(markdown.toLowerCase()).not.toContain("speedup");
    expect(markdown.toLowerCase()).not.toContain("winner");
  });

  it.each([
    { modelKind: "flat-map", status: "passed" },
    { modelKind: "linear-piecewise-map", status: "failed" },
  ])(
    "compares changepoints only when the trend uses them ($modelKind)",
    async ({ modelKind, status }) => {
      const withChangepoints = (
        implementation: "prophet-rs" | "python-prophet",
        changepointTimestamps: ReadonlyArray<number>,
      ) => {
        const input = makeResultInput(implementation, 10);

        return {
          ...input,
          correctness: input.correctness.map((entry) => ({
            ...entry,
            modelKind,
            changepointTimestamps,
          })),
        };
      };

      const [cases, manifest, rustResult, pythonResult] = await Promise.all([
        Effect.runPromise(parseReportCases([caseInput])),
        Effect.runPromise(parseRunManifest(manifestInput)),
        Effect.runPromise(parseImplementationResult(withChangepoints("prophet-rs", []))),
        Effect.runPromise(
          parseImplementationResult(withChangepoints("python-prophet", [1_704_067_200_000])),
        ),
      ]);

      const report = buildBenchmarkReport(
        manifest,
        cases,
        rustResult,
        pythonResult,
        new Set(["fixed-v1"]),
      );

      expect(report.correctness[0]?.status).toBe(status);
    },
  );

  it("suppresses all timings when a cross-language quantity fails", async () => {
    const [cases, manifest, rustResult] = await Promise.all([
      Effect.runPromise(parseReportCases([caseInput])),
      Effect.runPromise(parseRunManifest(manifestInput)),
      Effect.runPromise(parseImplementationResult(makeResultInput("prophet-rs", 10))),
    ]);

    const mismatched = makeResultInput("python-prophet", 100);
    const firstCorrectness = mismatched.correctness[0];

    if (firstCorrectness === undefined) {
      throw new Error("Expected correctness fixture");
    }

    firstCorrectness.forecasts[0] = { ...forecast, value: 4, trend: 4 };
    const pythonResult = await Effect.runPromise(parseImplementationResult(mismatched));

    const report = buildBenchmarkReport(
      manifest,
      cases,
      rustResult,
      pythonResult,
      new Set(["fixed-v1"]),
    );

    expect(report.correctness[0]?.status).toBe("failed");
    expect(report.timings).toEqual([]);
  });

  it("rejects mismatched multiplicative forecasts before accepting timings", async () => {
    const [cases, manifest, rustResult] = await Promise.all([
      Effect.runPromise(parseReportCases([caseInput])),
      Effect.runPromise(parseRunManifest(manifestInput)),
      Effect.runPromise(parseImplementationResult(makeResultInput("prophet-rs", 10))),
    ]);

    const mismatched = makeResultInput("python-prophet", 100);
    const projection = mismatched.correctness[0];

    if (projection === undefined) {
      throw new Error("Expected correctness fixture");
    }

    projection.forecasts[0] = { ...forecast, multiplicative: 0.1 };

    const pythonResult = await Effect.runPromise(parseImplementationResult(mismatched));

    const report = buildBenchmarkReport(
      manifest,
      cases,
      rustResult,
      pythonResult,
      new Set(["fixed-v1"]),
    );

    expect(report.correctness[0]?.status).toBe("failed");
    expect(report.timings).toEqual([]);
  });

  it("keeps uncertainty timings ineligible without matching reduction and replay evidence", async () => {
    const selected = uncertaintyCases[0];

    if (
      selected === undefined ||
      selected.workload.kind !== "map" ||
      selected.workload.uncertainty === undefined
    ) {
      throw new Error("Missing declared uncertainty case");
    }

    const forecasts = Array.from({ length: 8 }, (_, index): ForecastProjection => ({
      ...forecast,
      timestamp: forecast.timestamp + index * 86_400_000,
      seasonalities: ["yearly", "weekly"].map((name) => ({ name, mode: "additive", value: 0 })),
    }));

    const [cases, manifest] = await Promise.all([
      Effect.runPromise(
        parseReportCases([{
          ...selected,
          phases: ["warm-uncertainty"],
          independentRuns: 1,
          measuredIterations: 3,
          datasetIdentity: identityFor(forecasts.map((row) => row.timestamp)),
        }]),
      ),
      Effect.runPromise(parseRunManifest(manifestInput)),
    ]);

    const inputFor = (implementation: "prophet-rs" | "python-prophet") => ({
      ...makeResultInput(implementation, 100),
      correctness: [
        {
          ...correctness,
          caseId: selected.id,
          modelKind: "linear-piecewise-map",
          ...forecastEvidence(forecasts, 0.2),
          fitQuality: optimizerQualityEntries,
        },
      ],
      measurements: [
        {
          ...makeResultInput(implementation, 100).measurements[0],
          caseId: selected.id,
          phase: "warm-uncertainty",
          comparison: "scalar-process-different-public-work",
          evidenceId: selected.workload.comparison.evidenceId,
          peakRssBytes: 100_000,
        },
      ],
    });

    const rustInput = inputFor("prophet-rs");
    const pythonInput = inputFor("python-prophet");
    const evidence = new Set([selected.workload.comparison.evidenceId]);

    const missing = buildBenchmarkReport(
      manifest,
      cases,
      await Effect.runPromise(parseImplementationResult(rustInput)),
      await Effect.runPromise(parseImplementationResult(pythonInput)),
      evidence,
    );

    expect(missing.correctness[0]?.status).toBe("failed");
    expect(missing.timings).toEqual([]);

    const intervals = Array.from({ length: 8 }, () => ({
      trendLower: 1,
      trendUpper: 1,
      valueLower: 0.5,
      valueUpper: 1.5,
    }));

    const checks = {
      algorithm: "scalar",
      output: selected.workload.uncertainty.output,
      rows: 8,
      samples: selected.workload.uncertainty.samples,
      replay: "passed",
      reduction: "passed",
      finite: "passed",
      intervals,
    };

    type Checks = Omit<typeof checks, "intervals"> & { readonly intervals?: typeof intervals };

    const reportWith = async (rustChecks: Checks, pythonChecks: Checks = checks) =>
      buildBenchmarkReport(
        manifest,
        cases,
        await Effect.runPromise(
          parseImplementationResult({
            ...rustInput,
            correctness: [{ ...rustInput.correctness[0], uncertainty: rustChecks }],
          }),
        ),
        await Effect.runPromise(
          parseImplementationResult({
            ...pythonInput,
            correctness: [{ ...pythonInput.correctness[0], uncertainty: pythonChecks }],
          }),
        ),
        evidence,
      );

    const accepted = await reportWith(checks);

    expect(accepted.correctness[0]?.status).toBe("passed");
    expect(accepted.correctness[0]?.comparison).toBe("scalar-process-different-public-work");
    expect(accepted.correctness[0]?.intervalBoundRatio).toBe(0);
    expect(accepted.timings).toHaveLength(2);
    expect(accepted.timings[0]?.peakRssBytes).toBe(100_000);

    const shifted = await reportWith({
      ...checks,
      intervals: intervals.map((row) => ({ ...row, valueUpper: 100 })),
    });

    expect(shifted.correctness[0]).toMatchObject({
      status: "failed",
      note: expect.stringContaining("interval bounds"),
    });
    expect(shifted.timings).toEqual([]);

    const { intervals: _omitted, ...withoutIntervals } = checks;
    const missingIntervals = await reportWith(withoutIntervals);

    expect(missingIntervals.correctness[0]?.note).toBe(
      "Uncertainty interval bounds are missing or misaligned.",
    );

    // Eight rows fit the sample budget, so they must be checked against reduced draws.
    const streamedSmall = await reportWith({ ...checks, reduction: "streamed" });

    expect(streamedSmall.correctness[0]?.status).toBe("failed");
  });

  it("gates sampled cases on draw counts, width-scaled posterior means and draw-scaled bounds", async () => {
    const selected = mcmcCases[0];

    if (selected === undefined || selected.workload.kind !== "map") {
      throw new Error("Missing declared posterior case");
    }

    const [cases, manifest] = await Promise.all([
      Effect.runPromise(parseReportCases([{
          ...selected, phases: ["warm-fit", "warm-uncertainty"], independentRuns: 1, measuredIterations: 3,
        }])),
      Effect.runPromise(parseRunManifest(manifestInput)),
    ]);

    const evidence = new Set([selected.workload.comparison.evidenceId]);

    // 4 chains of 150 kept draws; 1,000 requested futures run 2 per draw.
    const quality = [
      { name: "posterior-draws", value: 600 },
      { name: "divergences", value: 0 },
      { name: "normalized-noise", value: 0.1 },
      { name: "max-rhat", value: 1.01 },
    ];

    const intervals = [{ trendLower: 2.5, trendUpper: 3.5, valueLower: 2.5, valueUpper: 3.5 }];

    const checks = {
      algorithm: "posterior",
      output: "intervals",
      rows: 1,
      samples: 1_200,
      replay: "passed",
      reduction: "passed",
      finite: "passed",
      intervals,
    };

    const inputFor = (
      implementation: "prophet-rs" | "python-prophet",
      overrides: { value?: number; fitQuality?: typeof quality; checks?: typeof checks } = {},
    ) => ({
      ...makeResultInput(implementation, 100),
      correctness: [
        {
          ...correctness,
          caseId: selected.id,
          modelKind: "linear-piecewise-mcmc",
          ...forecastEvidence([{
            ...forecast,
            value: overrides.value ?? 3,
            trend: overrides.value ?? 3,
            seasonalities: [{ name: "weekly-custom", mode: "multiplicative", factor: 0, contribution: 0 }],
            events: [{ name: "campaign", mode: "additive", value: 0 }],
            regressors: [{ name: "promotion", mode: "multiplicative", factor: 0, contribution: 0 }],
          }], 0.2),
          fitQuality: overrides.fitQuality ?? quality,
          uncertainty: overrides.checks ?? checks,
        },
      ],
      measurements: ["warm-fit", "warm-uncertainty"].map((phase) => ({
          ...makeResultInput(implementation, 100).measurements[0],
          caseId: selected.id,
          phase,
          comparison: "equivalent-posterior",
          evidenceId: selected.workload.comparison.evidenceId,
      })),
    });

    const reportWith = async (python: Parameters<typeof inputFor>[1]) =>
      buildBenchmarkReport(
        manifest,
        cases,
        await Effect.runPromise(parseImplementationResult(inputFor("prophet-rs"))),
        await Effect.runPromise(parseImplementationResult(inputFor("python-prophet", python))),
        evidence,
      );

    // Posterior means 0.1 apart, inside 0.15 of the unit-wide value interval.
    const accepted = await reportWith({ value: 3.1 });

    expect(accepted.correctness[0]).toMatchObject({
      status: "passed",
      comparison: "equivalent-posterior",
      investigations: [],
    });
    expect(accepted.correctness[0]?.note).toContain("600-draw posterior agreement");
    expect(accepted.timings).toHaveLength(4);

    const apart = await reportWith({ value: 3.2 });

    expect(apart.correctness[0]?.note).toContain("forecast");
    expect(apart.timings).toEqual([]);

    // 0.2 widths is inside 6/√600 widths for 600 draws, though not 6/√1200 for the 1,200 futures.
    const shifted = (by: number) => ({
      ...checks,
      intervals: [{ ...intervals[0]!, valueUpper: 3.5 + by }],
    });

    expect((await reportWith({ checks: shifted(0.2) })).correctness[0]?.status).toBe("passed");
    expect((await reportWith({ checks: shifted(0.3) })).correctness[0]?.note).toContain(
      "interval bounds",
    );

    const fewerDraws = await reportWith({
      fitQuality: quality.map((entry) =>
        entry.name === "posterior-draws" ? { ...entry, value: 300 } : entry,
      ),
    });

    expect(fewerDraws.correctness[0]?.note).toBe(
      "Both libraries must keep 600 posterior draws and report sampler diagnostics.",
    );

    // The requested count, rather than the futures a posterior actually runs.
    const requested = await reportWith({ checks: { ...checks, samples: 1_000 } });

    expect(requested.correctness[0]?.status).toBe("failed");

    const unconverged = await reportWith({
      fitQuality: quality.map((entry) =>
        entry.name === "max-rhat" ? { ...entry, value: 1.2 } : entry,
      ),
    });

    // Only prophet-rs mixing worse than Python is flagged.
    expect(unconverged.correctness[0]?.investigations).toEqual([]);

    const pythonBetter = await reportWith({
      fitQuality: quality.map((entry) =>
        entry.name === "max-rhat" ? { ...entry, value: 0.8 } : entry,
      ),
    });

    expect(pythonBetter.correctness[0]).toMatchObject({
      status: "passed",
      investigations: [{ name: "max-rhat", rustValue: 1.01, pythonValue: 0.8, threshold: 0.15 }],
    });
    expect(pythonBetter.correctness[0]?.note).toContain(
      "Investigate sampler diagnostics: max-rhat.",
    );
  });

  it("passes anomaly cases only when both libraries flag the injected outliers consistently", async () => {
    const selected = anomalyCases[0];

    if (
      selected === undefined ||
      selected.workload.kind !== "map" ||
      selected.workload.uncertainty === undefined
    ) {
      throw new Error("Missing declared anomaly case");
    }

    const forecasts = Array.from({ length: 4 }, (_, index): ForecastProjection => ({
      ...forecast,
      timestamp: Date.UTC(2020, 0, 1 + index),
      seasonalities: [{ name: "weekly", mode: "additive", value: 0 }],
    }));
    const outlier = Date.UTC(2020, 0, 2);

    const [cases, manifest] = await Promise.all([
      Effect.runPromise(
        parseReportCases([
          {
            ...selected,
            datasetIdentity: { ...identityFor(forecasts.map((row) => row.timestamp)),
              trainingRows: selected.rowSelection?.historical ?? 4 },
            workload: {
              ...selected.workload,
              anomalies: { expected: [new Date(outlier).toISOString()] },
            },
            phases: ["warm-anomalies", "warm-uncertainty"],
            independentRuns: 1,
            measuredIterations: 3,
          },
        ]),
      ),
      Effect.runPromise(parseRunManifest(manifestInput)),
    ]);

    const controls = selected.workload.uncertainty;

    const intervals = Array.from({ length: 4 }, () => ({
      trendLower: 1,
      trendUpper: 1,
      valueLower: 0.5,
      valueUpper: 1.5,
    }));

    const uncertainty = {
      algorithm: "scalar",
      output: controls.output,
      rows: 4,
      samples: controls.samples,
      replay: "passed",
      reduction: "passed",
      finite: "passed",
      intervals,
    };

    const row = (index: number, actual: number) => ({
      index,
      timestamp: Date.UTC(2020, 0, 1 + index),
      actual,
    });

    type Flags = {
      readonly rows: number;
      readonly ownIntervals: string;
      readonly flagged: ReadonlyArray<ReturnType<typeof row>>;
    };

    const flaggedOutlier: Flags = { rows: 4, ownIntervals: "passed", flagged: [row(1, 3)] };

    const inputFor = (
      implementation: "prophet-rs" | "python-prophet",
      anomalies: Flags | undefined,
      ownIntervals = intervals,
    ) => {
      const projection = {
        ...correctness,
        caseId: selected.id,
        modelKind: "linear-piecewise-map",
        ...forecastEvidence(forecasts, 0.2),
        fitQuality: optimizerQualityEntries,
        uncertainty: { ...uncertainty, intervals: ownIntervals },
      };

      return {
        ...makeResultInput(implementation, 100),
        correctness: [anomalies === undefined ? projection : { ...projection, anomalies }],
        measurements: ["warm-anomalies", "warm-uncertainty"].map((phase) => ({
          ...makeResultInput(implementation, 100).measurements[0],
          caseId: selected.id,
          phase,
          comparison: "scalar-process-different-public-work",
          evidenceId: selected.workload.comparison.evidenceId,
        })),
      };
    };

    const reportWith = async (
      rust: ReturnType<typeof inputFor>,
      python: ReturnType<typeof inputFor>,
    ) =>
      buildBenchmarkReport(
        manifest,
        cases,
        await Effect.runPromise(parseImplementationResult(rust)),
        await Effect.runPromise(parseImplementationResult(python)),
        new Set([selected.workload.comparison.evidenceId]),
      );

    const accepted = await reportWith(
      inputFor("prophet-rs", flaggedOutlier),
      inputFor("python-prophet", flaggedOutlier),
    );

    expect(accepted.correctness[0]).toMatchObject({
      status: "passed",
      anomalies: {
        expected: 1,
        rustFlagged: 1,
        pythonFlagged: 1,
        oneSided: 0,
        missedExpected: 0,
      },
      note: expect.stringContaining("flagged all 1 injected outliers"),
    });
    expect(accepted.timings.map((timing) => timing.phase)).toEqual([
      "warm-anomalies",
      "warm-anomalies",
      "warm-uncertainty",
      "warm-uncertainty",
    ]);

    // Row 2 sits between the two libraries' upper bounds, so only prophet-rs flags it.
    const pythonIntervals = intervals.map((bounds, index) =>
      index === 2 ? { ...bounds, valueUpper: 1.55 } : bounds,
    );

    const oneSided = await reportWith(
      inputFor("prophet-rs", { ...flaggedOutlier, flagged: [row(1, 3), row(2, 1.52)] }),
      inputFor("python-prophet", flaggedOutlier, pythonIntervals),
    );

    expect(oneSided.correctness[0]).toMatchObject({
      status: "passed",
      anomalies: { rustFlagged: 2, pythonFlagged: 1, oneSided: 1 },
    });

    const missed = await reportWith(
      inputFor("prophet-rs", flaggedOutlier),
      inputFor("python-prophet", { ...flaggedOutlier, flagged: [] }),
    );

    expect(missed.correctness[0]).toMatchObject({
      status: "failed",
      note: expect.stringContaining("injected anomalies"),
    });
    expect(missed.timings).toEqual([]);

    // A flag inside its own interval contradicts strict exceedance.
    for (const [rust, python] of [
      [{ ...flaggedOutlier, flagged: [row(1, 3), row(3, 1)] }, flaggedOutlier],
      [flaggedOutlier, undefined],
    ]) {
      const rejected = await reportWith(
        inputFor("prophet-rs", rust),
        inputFor("python-prophet", python),
      );

      expect(rejected.correctness[0]).toMatchObject({
        status: "failed",
        note: "Anomaly flags are missing, misaligned, or not outside their own intervals.",
      });
    }
  });

  it("rejects metadata disagreement before accepting timing rows", async () => {
    const [cases, manifest, rustResult] = await Promise.all([
      Effect.runPromise(parseReportCases([caseInput])),
      Effect.runPromise(parseRunManifest(manifestInput)),
      Effect.runPromise(parseImplementationResult(makeResultInput("prophet-rs", 10))),
    ]);

    const mismatched = makeResultInput("python-prophet", 100);
    const firstCorrectness = mismatched.correctness[0];

    if (firstCorrectness === undefined) {
      throw new Error("Expected correctness fixture");
    }

    firstCorrectness.modelKind = "unexpected";
    const pythonResult = await Effect.runPromise(parseImplementationResult(mismatched));

    const report = buildBenchmarkReport(
      manifest,
      cases,
      rustResult,
      pythonResult,
      new Set(["fixed-v1"]),
    );

    expect(report.correctness[0]?.status).toBe("failed");
    expect(report.correctness[0]?.note).toContain("metadata");
    expect(report.timings).toEqual([]);
  });
});
