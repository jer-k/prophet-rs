import type { BenchmarkCase } from "../../tools/case.ts";
import { defaultCaseTolerances } from "../growth/defaults.ts";
import { linearOptimizers } from "../growth/linear/controls.ts";
import { growthScalingAndMixedMapCases } from "../growth/mixed-map.ts";
import { prophetDefaultChangepoints } from "../prophet-defaults.ts";

const dayMs = 86_400_000;

type EvaluationWorkload = Extract<BenchmarkCase["workload"], { kind: "evaluation" }>;

const base = (id: string): BenchmarkCase => {
  const found = growthScalingAndMixedMapCases.find((item) => item.id === id);

  if (found === undefined || found.workload.kind !== "map") {
    throw new Error(`Missing benchmark source case: ${id}`);
  }

  return found;
};

/** A source MAP case's dataset, gates and fit options, declared as evaluation work. */
const evaluationSource = (source: string) => {
  const original = base(source);
  const workload = original.workload;

  if (workload.kind !== "map") {
    throw new Error("Evaluation source must be a MAP case");
  }

  // Evaluation compares cross-validation rows, not one fit's optimizer endpoint.
  const { optimizerQuality: _optimizerQuality, ...declared } = original;

  const shared = {
    ...declared,
    warmupIterations: 1,
    measuredIterations: 2,
    independentRuns: 2,
    timeoutSeconds: 900,
  };

  const declare = (
    plan: EvaluationWorkload["plan"],
    metricAggregation: EvaluationWorkload["metricAggregation"],
  ): EvaluationWorkload => {
    const configuration = {
      kind: "evaluation" as const,
      comparison: {
        kind: "different-public-work" as const,
        evidenceId: "rolling-origin-evaluation-v1",
      },
      configuration: workload.configuration,
      pythonOptimizer: workload.pythonOptimizer,
      metricAggregation,
      plan,
    };

    return configuration;
  };

  return { shared, declare };
};

/** Deterministic evaluation work on already-versioned, complete-row MAP datasets. */
const rollingOriginCases: ReadonlyArray<BenchmarkCase> = [
  { id: "linear", source: "linear-offset-scaling-absmax" },
  { id: "flat-mixed", source: "flat-mixed-components" },
  { id: "logistic", source: "logistic-implicit-floor-absmax" },
  { id: "flat-large", source: "flat-mixed-components-large" },
  { id: "logistic-large", source: "logistic-implicit-floor-large" },
].flatMap(({ id, source }) => {
  const { shared, declare } = evaluationSource(source);

  const declaration = declare(
    {
      horizonMs: 7 * dayMs,
      cutoffs: id.endsWith("large")
        ? ["2020-08-12T00:00:00.000Z", "2020-08-19T00:00:00.000Z"]
        : id === "logistic"
          ? ["2020-03-17T00:00:00.000Z"]
          : id === "flat-mixed"
            ? ["2020-03-03T00:00:00.000Z", "2020-03-10T00:00:00.000Z", "2020-03-17T00:00:00.000Z"]
            : ["2020-03-10T00:00:00.000Z", "2020-03-17T00:00:00.000Z"],
    },
    id.endsWith("large") ? "rolling" : id === "linear" ? "overall" : "horizons",
  );

  return [
  {
    ...shared,
    id: `evaluation-${id}-point`,
    workload: declaration,
    phases: [
      "evaluation-input-conversion",
      "evaluation-plan",
      "evaluation-point",
      "evaluation-metrics",
      "cold-first-evaluation",
    ] as const,
  },
  {
    ...shared,
    id: `evaluation-${id}-intervals`,
    workload: {
      ...declaration,
      interval: {
        seed: 19,
        samples: id.includes("logistic") ? 256 : id.includes("flat") ? 128 : 64,
        intervalWidth: 0.8,
      },
    },
    phases: ["evaluation-intervals"] as const,
  },
  ];
});

/**
 * Calendar-month, custom and scaled metrics on long horizons: three cutoffs four weeks apart, each
 * forecasting 91 days, so forecasts land zero to three months after their cutoff's month.
 */
const monthsPlan = {
  horizonMs: 91 * dayMs,
  cutoffs: ["2020-05-01T00:00:00.000Z", "2020-05-29T00:00:00.000Z", "2020-06-12T00:00:00.000Z"],
};

const metricCases: ReadonlyArray<BenchmarkCase> = [
  { id: "flat-large", source: "flat-mixed-components-large", aggregation: "rolling" as const },
  {
    id: "logistic-large",
    source: "logistic-implicit-floor-large",
    aggregation: "horizons" as const,
  },
].map(({ id, source, aggregation }) => {
  const { shared, declare } = evaluationSource(source);

  return {
    ...shared,
    id: `evaluation-${id}-months-metrics`,
    workload: declare(monthsPlan, aggregation),
    phases: [
      "evaluation-metrics",
      "evaluation-metrics-monthly",
    ] as const,
  };
});

/** Sequential evaluation with native built-in metrics. */
export const evaluationCases: ReadonlyArray<BenchmarkCase> = [
  ...rollingOriginCases,
  ...metricCases,
];
