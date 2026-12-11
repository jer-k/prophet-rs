import type { BenchmarkCase } from "../../tools/case.ts";
import {
  outputFirstQuality,
  prophetDefaultChangepoints,
  pythonDefaultOptimizer,
} from "../prophet-defaults.ts";
import { linearComparison, linearOptimizerQuality, linearOptimizers } from "./linear/controls.ts";

const phases = [
  "adapter-input-conversion",
  "warm-fit",
  "warm-predict",
  "warm-fit-predict",
  "warm-fit-predict-with-conversion",
  "cold-first-forecast",
  "model-json-encode",
  "model-json-decode",
  "fresh-process-restored-predict",
] as const;

const tolerances = {
  trend: { absolute: 0.25, relative: 0.02 },
  component: { absolute: 0.15, relative: 0.04 },
  additive: { absolute: 0.15, relative: 0.04 },
  forecast: { absolute: 0.3, relative: 0.02 },
  noiseScale: { absolute: 0.1, relative: 0.2 },
  persistence: { absolute: 1e-8, relative: 0 },
};

/** Upstream flat workloads that forced L-BFGS without a fallback. The native catalog excludes them. */
const pinnedLbfgs = {
  pythonOptimizer: { algorithm: "LBFGS", maxIterations: 10000, newtonFallback: false },
} as const;

const onePoint = { mode: "explicit", timestamps: ["2020-02-10T00:00:00.000Z"] } as const;

const weekly = { name: "weekly-custom", periodDays: 7, fourierOrder: 2, priorScale: 10 };

const promotion = { name: "promotion", priorScale: 10, standardization: "never" } as const;

const campaign = {
  name: "campaign",
  date: "2020-01-22",
  lowerWindowDays: 0,
  upperWindowDays: 0,
  priorScale: 10,
};

/** Flat growth where both libraries choose Prophet's default optimizer. */
const flatDefaultsCase = (
  id: string,
  dataset: string,
  evidenceId: "flat-map-additive-v1" | "flat-map-mixed-v1",
  configuration: Pick<
    Extract<BenchmarkCase["workload"], { kind: "map" }>["configuration"],
    "scaling" | "seasonalities" | "events" | "regressors"
  >,
): BenchmarkCase => ({
  id,
  dataset,
  workload: {
    kind: "map",
    comparison: { kind: "equivalent-objective", evidenceId },
    configuration: {
      growth: "flat",
      seasonalityMode: "additive",
      holidaysMode: "additive",
      changepoints: prophetDefaultChangepoints,
      changepointPriorScale: 0.05,
      ...configuration,
    },
    pythonOptimizer: pythonDefaultOptimizer,
  },
  phases,
  warmupIterations: 1,
  measuredIterations: 2,
  independentRuns: 2,
  timeoutSeconds: 600,
  correctnessTolerances: tolerances,
});

const additiveFlatComponents = {
  scaling: "minmax",
  seasonalities: [{ ...weekly, conditionName: "active" }],
  events: [campaign],
  regressors: [promotion],
} as const;

/** Deterministic growth, scaling, and mixed-component MAP workloads for both adapters. */
export const growthScalingAndMixedMapCases: ReadonlyArray<BenchmarkCase> = [
  ...(["absmax", "minmax"] as const).map((scaling) => ({
    id: `linear-offset-scaling-${scaling}`,
    dataset: "v1/linear-offset-scaling.json",
    workload: {
      kind: "map" as const,
      comparison: linearComparison,
      configuration: {
        growth: "linear" as const,
        scaling,
        seasonalityMode: "additive" as const,
        holidaysMode: "additive" as const,
        changepoints: onePoint,
        changepointPriorScale: 0.2,
        seasonalities: [weekly],
        events: [],
        regressors: [],
      },
      ...linearOptimizers,
    },
    optimizerQuality: linearOptimizerQuality,
    phases,
    warmupIterations: 1,
    measuredIterations: 2,
    independentRuns: 2,
    timeoutSeconds: 600,
    correctnessTolerances: tolerances,
  })),
  {
    id: "flat-mixed-components",
    dataset: "v1/flat-mixed-components.json",
    workload: {
      kind: "map",
      comparison: { kind: "equivalent-objective", evidenceId: "flat-map-mixed-v1" },
      configuration: {
        growth: "flat",
        scaling: "minmax",
        seasonalityMode: "additive",
        holidaysMode: "additive",
        changepoints: prophetDefaultChangepoints,
        changepointPriorScale: 0.05,
        seasonalities: [{ ...weekly, conditionName: "active", mode: "multiplicative" }],
        events: [campaign],
        regressors: [promotion],
      },
      ...pinnedLbfgs,
    },
    phases,
    warmupIterations: 1,
    measuredIterations: 2,
    independentRuns: 2,
    timeoutSeconds: 600,
    correctnessTolerances: tolerances,
  },
  {
    id: "linear-mixed-components",
    dataset: "v1/linear-mixed-components.json",
    workload: {
      kind: "map",
      comparison: linearComparison,
      configuration: {
        growth: "linear",
        scaling: "absmax",
        seasonalityMode: "multiplicative",
        holidaysMode: "additive",
        changepoints: onePoint,
        changepointPriorScale: 0.2,
        seasonalities: [{ ...weekly, conditionName: "active" }],
        events: [campaign],
        regressors: [promotion],
      },
      ...linearOptimizers,
    },
    optimizerQuality: linearOptimizerQuality,
    phases,
    warmupIterations: 1,
    measuredIterations: 2,
    independentRuns: 2,
    timeoutSeconds: 600,
    correctnessTolerances: tolerances,
  },
  {
    id: "flat-mixed-components-large",
    dataset: "v1/flat-mixed-components-large.json",
    workload: {
      kind: "map",
      comparison: { kind: "equivalent-objective", evidenceId: "flat-map-mixed-v1" },
      configuration: {
        growth: "flat",
        scaling: "minmax",
        seasonalityMode: "additive",
        holidaysMode: "additive",
        changepoints: prophetDefaultChangepoints,
        changepointPriorScale: 0.05,
        seasonalities: [{ ...weekly, conditionName: "active", mode: "multiplicative" }],
        events: [campaign],
        regressors: [promotion],
      },
      ...pinnedLbfgs,
    },
    phases,
    warmupIterations: 1,
    measuredIterations: 2,
    independentRuns: 2,
    timeoutSeconds: 600,
    correctnessTolerances: tolerances,
  },
  ...(["implicit", "explicit"] as const).flatMap((floorPolicy) =>
    (["absmax", "minmax"] as const).map((scaling) => ({
      id: `logistic-${floorPolicy}-floor-${scaling}`,
      dataset: `v1/logistic-${floorPolicy}-floor.json`,
      workload: {
        kind: "map" as const,
        comparison: { kind: "equivalent-objective" as const, evidenceId: "logistic-map-v1" },
        configuration: {
          growth: "logistic" as const,
          scaling,
          seasonalityMode: "additive" as const,
          holidaysMode: "additive" as const,
          changepoints: onePoint,
          changepointPriorScale: 0.2,
          seasonalities: [weekly],
          events: [],
          regressors:
            floorPolicy === "explicit" ? [{ ...promotion, mode: "multiplicative" as const }] : [],
        },
        pythonOptimizer: pythonDefaultOptimizer,
      },
      optimizerQuality: outputFirstQuality,
      phases,
      warmupIterations: 1,
      measuredIterations: 2,
      independentRuns: 2,
      timeoutSeconds: 600,
      correctnessTolerances: tolerances,
    })),
  ),
  {
    id: "logistic-implicit-floor-auto-changepoints",
    dataset: "v1/logistic-implicit-floor.json",
    workload: {
      kind: "map",
      comparison: { kind: "equivalent-objective", evidenceId: "logistic-map-v1" },
      configuration: {
        growth: "logistic",
        scaling: "minmax",
        seasonalityMode: "additive",
        holidaysMode: "additive",
        changepoints: { mode: "auto", count: 2, range: 0.8 },
        changepointPriorScale: 0.2,
        seasonalities: [weekly],
        events: [],
        regressors: [],
      },
      pythonOptimizer: pythonDefaultOptimizer,
    },
    optimizerQuality: outputFirstQuality,
    phases,
    warmupIterations: 1,
    measuredIterations: 2,
    independentRuns: 2,
    timeoutSeconds: 600,
    correctnessTolerances: tolerances,
  },
  {
    id: "logistic-implicit-floor-large",
    dataset: "v1/logistic-implicit-floor-large.json",
    workload: {
      kind: "map",
      comparison: { kind: "equivalent-objective", evidenceId: "logistic-map-v1" },
      configuration: {
        growth: "logistic",
        scaling: "minmax",
        seasonalityMode: "additive",
        holidaysMode: "additive",
        changepoints: onePoint,
        changepointPriorScale: 0.2,
        seasonalities: [weekly],
        events: [],
        regressors: [],
      },
      pythonOptimizer: pythonDefaultOptimizer,
    },
    optimizerQuality: outputFirstQuality,
    phases,
    warmupIterations: 1,
    measuredIterations: 2,
    independentRuns: 2,
    timeoutSeconds: 600,
    correctnessTolerances: tolerances,
  },
];

/**
 * Flat Stan workloads on Prophet's default optimizer, kept apart from the pinned mixed
 * flat cases whose prefix and scaling variants `flatGrowthCases` derives.
 */
export const flatDefaultOptimizerCases: ReadonlyArray<BenchmarkCase> = [
  flatDefaultsCase(
    "flat-additive-components",
    "v1/flat-mixed-components.json",
    "flat-map-additive-v1",
    additiveFlatComponents,
  ),
  flatDefaultsCase(
    "flat-additive-components-large",
    "v1/flat-mixed-components-large.json",
    "flat-map-additive-v1",
    additiveFlatComponents,
  ),
  flatDefaultsCase(
    "flat-mixed-components-absmax-defaults",
    "v1/flat-mixed-components.json",
    "flat-map-mixed-v1",
    {
      scaling: "absmax",
      seasonalities: [{ ...weekly, conditionName: "active", mode: "multiplicative" }],
      events: [campaign],
      regressors: [promotion],
    },
  ),
  flatDefaultsCase(
    "flat-correlated-regressors",
    "v4/flat-correlated-regressors.json",
    "flat-map-additive-v1",
    {
      scaling: "absmax",
      seasonalities: [
        { name: "yearly-custom", periodDays: 365.25, fourierOrder: 10, priorScale: 10 },
        weekly,
      ],
      events: [],
      regressors: [
        { name: "temperature", priorScale: 10, standardization: "auto" },
        { name: "baseline", priorScale: 10, standardization: "never" },
      ],
    },
  ),
];
