import { Effect } from "effect";
import { describe, expect, it } from "vitest";

import { mcmcCases } from "../../cases/bayesian/mcmc.ts";
import { loadCaseCatalog, loadCoreCases } from "../catalog.ts";

import { parseBenchmarkCases, parseBenchmarkDataset } from "../case.ts";

const tolerances = {
  trend: { absolute: 0.001, relative: 0.001 },
  component: { absolute: 0.001, relative: 0.001 },
  additive: { absolute: 0.001, relative: 0.001 },
  forecast: { absolute: 0.001, relative: 0.001 },
  noiseScale: { absolute: 0.001, relative: 0.001 },
  persistence: { absolute: 1e-10, relative: 0 },
};

const validCase = {
  id: "fixed",
  dataset: "generated/linear-medium.json",
  workload: {
    kind: "fixed-linear-prediction",
    comparison: { kind: "equivalent-equation", evidenceId: "fixed-v1" },
    parameters: { intercept: 1, slope: 2, timeOrigin: 1, timeScale: 1 },
  },
  phases: ["warm-predict"],
  warmupIterations: 1,
  measuredIterations: 2,
  independentRuns: 1,
  timeoutSeconds: 60,
  correctnessTolerances: tolerances,
};

const omittedMapCase = {
  ...validCase,
  id: "automatic",
  workload: {
    kind: "linear-map",
    comparison: { kind: "equivalent-objective", evidenceId: "automatic-v1" },
    configuration: {
      changepoints: { mode: "auto", count: 25, range: 0.8 },
      changepointPriorScale: 0.05,
      seasonalities: [
        {
          name: "weekly-on",
          periodDays: 7,
          fourierOrder: 3,
          priorScale: 10,
          conditionName: "active",
        },
      ],
      events: [],
      regressors: [],
    },
    pythonOptimizer: {
      algorithm: "LBFGS",
      maxIterations: 10_000,
      newtonFallback: false,
    },
  },
  phases: ["warm-fit", "fresh-process-restored-predict"],
};

describe("benchmark case parsing", () => {
  it("parses equivalent cases and the omitted-map automatic defaults", async () => {
    const cases = await Effect.runPromise(parseBenchmarkCases([validCase, omittedMapCase]));

    expect(cases.map((benchmarkCase) => benchmarkCase.id)).toEqual(["fixed", "automatic"]);
  });

  it("requires an explicit fit-quality policy: EP-097 deferral, output-first or historical equality", async () => {
    const base = { objectiveAbsolute: 0.01, normalizedNoiseAbsolute: 0.0002 };

    for (const optimizerQuality of [
      { ...base, stationarityAbsolute: 0.01 },
      { ...base, stationarity: { kind: "diagnostic-only", followUp: "EP-097" } },
      {
        kind: "output-first",
        investigate: {
          objectiveAbsolute: 0.01,
          normalizedNoiseAbsolute: 0.0002,
          stationarityExcess: 0.01,
        },
      },
    ]) {
      const cases = await Effect.runPromise(
        parseBenchmarkCases([{ ...omittedMapCase, optimizerQuality }]),
      );

      expect(cases[0]?.optimizerQuality).toEqual(optimizerQuality);
    }

    for (const optimizerQuality of [
      base,
      { ...base, stationarity: { kind: "diagnostic-only" } },
      { ...base, stationarity: { kind: "diagnostic-only", followUp: "unknown" } },
      { ...base, stationarity: { kind: "ignore", followUp: "EP-097" } },
      { kind: "output-first" },
      {
        kind: "output-first",
        investigate: { objectiveAbsolute: 0.01, normalizedNoiseAbsolute: 0.0002 },
      },
      {
        kind: "output-first",
        investigate: {
          objectiveAbsolute: -0.01,
          normalizedNoiseAbsolute: 0.0002,
          stationarityExcess: 0.01,
        },
      },
      { ...base, kind: "output-first" },
      {
        ...base,
        stationarityAbsolute: 0.01,
        stationarity: { kind: "diagnostic-only", followUp: "EP-097" },
      },
    ]) {
      const failure = await Effect.runPromise(
        Effect.flip(parseBenchmarkCases([{ ...omittedMapCase, optimizerQuality }])),
      );

      expect(failure._tag).toBe("BenchmarkInputError");
    }
  });

  it("rejects duplicate ids and dataset traversal", async () => {
    const duplicate = await Effect.runPromiseExit(parseBenchmarkCases([validCase, validCase]));

    const traversal = await Effect.runPromiseExit(
      parseBenchmarkCases([{ ...validCase, id: "traversal", dataset: "../secret.json" }]),
    );

    expect(duplicate._tag).toBe("Failure");
    expect(traversal._tag).toBe("Failure");
  });

  it("pairs sampling with the posterior comparison, interval output and features", async () => {
    const [declared] = mcmcCases;

    if (declared === undefined || declared.workload.kind !== "map") {
      throw new Error("Expected a declared posterior case");
    }

    const { mcmc: _mcmc, ...unsampled } = declared.workload;
    const { uncertainty: _uncertainty, ...withoutIntervals } = declared.workload;
    const configuration = declared.workload.configuration;

    expect(await Effect.runPromise(parseBenchmarkCases([declared]))).toHaveLength(1);

    for (const workload of [
      unsampled,
      { ...declared.workload, comparison: { kind: "equivalent-objective", evidenceId: "x" } },
      withoutIntervals,
      {
        ...declared.workload,
        uncertainty: { ...declared.workload.uncertainty, output: "samples" },
      },
      // Python's `predict` fails on a posterior with no seasonalities, events or regressors.
      {
        ...declared.workload,
        configuration: { ...configuration, seasonalities: [], events: [], regressors: [] },
      },
      // Python passes `chains` on to a regressor model's optimizer, which rejects it.
      {
        ...declared.workload,
        configuration: {
          ...configuration,
          regressors: configuration.regressors.map((regressor) => ({
            ...regressor,
            predictor: true as const,
          })),
        },
        mcmc: { ...declared.workload.mcmc, chains: 2 },
      },
      // 16 chains of 1,251 draws is past the 20,000-draw limit.
      { ...declared.workload, mcmc: { ...declared.workload.mcmc, samples: 2_502, chains: 16 } },
    ]) {
      const failure = await Effect.runPromise(
        Effect.flip(
          parseBenchmarkCases([
            { ...declared, phases: ["warm-fit", "warm-uncertainty"], workload },
          ]),
        ),
      );

      expect(failure.message).toMatch(/posterior intervals and features|uncertainty workload/u);
    }
  });

  it("contains every feature workload and no different-objective branch", async () => {
    const cases = await Effect.runPromise(loadCoreCases());
    const ids = new Set(cases.map((benchmarkCase) => benchmarkCase.id));

    for (const id of [
      "map-events-small",
      "map-regressors-medium",
      "map-conditional-seasonalities-medium",
      "map-mixed-features-explicit-small",
      "map-mixed-features-automatic-large",
    ]) {
      expect(ids.has(id)).toBe(true);
    }

    expect(JSON.stringify(cases)).not.toContain("different-objective");
  });

  it("decodes the kind and evidence IDs that retained runs recorded before their renames", async () => {
    const catalog = await Effect.runPromise(loadCaseCatalog());

    const current = catalog.find(
      (benchmarkCase) =>
        benchmarkCase.workload.kind === "map" &&
        benchmarkCase.workload.comparison.evidenceId === "flat-map-mixed-v1",
    );

    if (current === undefined || current.workload.kind !== "map") {
      throw new Error("Expected a flat mixed map case in the catalog");
    }

    const legacy = {
      ...current,
      workload: {
        ...current.workload,
        kind: "stage-f-map" as const,
        comparison: { kind: "equivalent-objective" as const, evidenceId: "stage-f-flat-mixed-v1" },
      },
    };

    const decoded = await Effect.runPromise(parseBenchmarkCases([legacy]));

    expect(decoded).toEqual([current]);
    expect(JSON.stringify(decoded)).not.toContain("stage-f");
  });
});

describe("benchmark dataset parsing", () => {
  it("preserves unsorted source observations for public-boundary correctness cases", async () => {
    const result = await Effect.runPromiseExit(
      parseBenchmarkDataset({
        id: "unordered",
        recipe: "test-v1",
        observations: [
          { timestamp: "2024-01-02T00:00:00.000Z", value: 2 },
          { timestamp: "2024-01-01T00:00:00.000Z", value: 1 },
        ],
        predictionRows: [],
      }),
    );

    expect(result._tag).toBe("Success");
  });

  it("parses complete future regressor and condition rows", async () => {
    const dataset = await Effect.runPromise(
      parseBenchmarkDataset({
        id: "complete",
        recipe: "test-v1",
        observations: [
          {
            timestamp: "2024-01-01T00:00:00.000Z",
            value: 1,
            regressors: { promotion: 0 },
            conditions: { active: false },
          },
          {
            timestamp: "2024-01-02T00:00:00.000Z",
            value: 2,
            regressors: { promotion: 1 },
            conditions: { active: true },
          },
        ],
        predictionRows: [
          {
            timestamp: "2024-01-03T00:00:00.000Z",
            regressors: { promotion: 1 },
            conditions: { active: true },
          },
        ],
      }),
    );

    expect(dataset.predictionRows[0]?.regressors?.promotion).toBe(1);
    expect(dataset.predictionRows[0]?.conditions?.active).toBe(true);
  });
});
