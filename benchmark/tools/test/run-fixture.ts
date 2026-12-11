import { execFileSync } from "node:child_process";
import { cp, mkdir, mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { Effect } from "effect";

import type { BenchmarkCase } from "../case.ts";
import { buildBenchmarkReport, renderBenchmarkMarkdown } from "../report.ts";
import { loadCaseCatalog } from "../catalog.ts";
import { loadInputDataset } from "../inputs.ts";
import type { ImplementationResult, RunManifest } from "../result.ts";

/** Write synthetic records for one declared case into a real filesystem and Git fixture. */
export const makeRunFixture = async () => {
  const catalog = await Effect.runPromise(loadCaseCatalog());
  const selected = catalog.find((candidate) => candidate.id === "flat-level-minmax");
  if (selected === undefined) throw new Error("Missing flat-level-minmax declaration");

  const inputRoot = fileURLToPath(new URL("../../inputs/", import.meta.url));
  const { dataset, sha256 } = await Effect.runPromise(loadInputDataset(inputRoot, selected));
  const benchmarkCase: BenchmarkCase = {
    ...selected,
    independentRuns: 1,
    datasetIdentity: {
      sha256,
      recipe: dataset.recipe,
      trainingRows: dataset.observations.length,
      predictionRows: dataset.predictionRows.length,
      predictionTimestamps: dataset.predictionRows.map((row) => Date.parse(row.timestamp)),
      futureRows: dataset.predictionRows.length,
      horizonDays: 1,
    },
  };

  const root = await mkdtemp(resolve(tmpdir(), "prophet-benchmark-layout-"));
  const benchmarkRoot = resolve(root, "benchmark");

  await mkdir(resolve(benchmarkRoot, "inputs/v1"), { recursive: true });
  await cp(
    resolve(inputRoot, benchmarkCase.dataset),
    resolve(benchmarkRoot, "inputs", benchmarkCase.dataset),
  );
  execFileSync("git", ["init", "--quiet"], { cwd: root });
  execFileSync("git", ["add", "benchmark/inputs"], { cwd: root });
  execFileSync(
    "git",
    [
      "-c",
      "user.name=Benchmark Test",
      "-c",
      "user.email=benchmark@example.invalid",
      "-c",
      "commit.gpgsign=false",
      "-c",
      "core.hooksPath=/dev/null",
      "commit",
      "--quiet",
      "-m",
      "Test input",
    ],
    { cwd: root },
  );

  const baseManifest: RunManifest = {
    schemaVersion: 1, runId: "fixture", createdAt: "2026-01-01", gitRevision: "fixture",
    gitDirty: false, hostPlatform: "linux", hostRelease: "fixture", hostArchitecture: "x64",
    hostProcessor: "fixture-cpu", containerPlatform: "linux/amd64", emulated: false,
    selectedCases: [benchmarkCase.id], commands: [], inputHashes: [], containerImages: [],
  };

  const writeRun = async (
    runId: string,
    options: {
      readonly failed?: boolean;
      readonly case?: BenchmarkCase;
      readonly processor?: string;
      readonly platforms?: Pick<RunManifest, "containerPlatform" | "emulated" | "correctnessPlatform">;
      readonly gateHash?: string;
      readonly calendarGateHash?: string;
      readonly harnessHash?: string;
      readonly rustSampleScale?: number;
    } = {},
  ) => {
    const selectedCase = options.case ?? benchmarkCase;
    const directory = resolve(benchmarkRoot, "results/runs", runId);

    const manifest = {
      ...baseManifest,
      ...options.platforms,
      runId,
      selectedCases: [selectedCase.id],
      hostProcessor: options.processor ?? baseManifest.hostProcessor,
      inputHashes: [
        ...(options.gateHash === undefined
          ? baseManifest.inputHashes.filter(
              (entry) =>
                options.harnessHash === undefined ||
                entry.name.replace(/^\//u, "") !== "benchmark/tools/adapters/prophet-rs/src/main.rs",
            )
          : [
              "benchmark/tools/case.ts",
              "benchmark/tools/report.ts",
              "benchmark/tools/report-cli.ts",
              "benchmark/evidence/comparisons.json",
            ].map((name) => ({ name, value: options.gateHash ?? "" }))),
        ...(options.calendarGateHash === undefined
          ? []
          : ["benchmark/tools/result.ts"].map((name) => ({
              name,
              value: options.calendarGateHash ?? "",
            }))),
        ...(options.harnessHash === undefined
          ? []
          : ["benchmark/tools/adapters/prophet-rs/src/main.rs"].map((name) => ({
              name,
              value: options.harnessHash ?? "",
            }))),
      ],
    };

    const implementation = (
      name: ImplementationResult["implementation"],
      difference: number,
      sampleScale: number,
    ): ImplementationResult => {
      const forecastEvidence = {
        forecasts: dataset.predictionRows.map((row) => ({
          timestamp: Date.parse(row.timestamp),
          value: 3 + difference, trend: 3, additive: 0, seasonalities: [], events: [], regressors: [],
        })),
        noiseScale: 0.2,
      };

      return {
        schemaVersion: 1,
        implementation: name,
        generatedAt: "2026-01-01",
        environment: {
          runtime: name, runtimeVersion: "fixture", operatingSystem: "Linux", architecture: "x64",
          processor: "fixture-cpu", containerPlatform: "linux/amd64", versions: [],
          artifactHashes: [], numericalThreads: [], resources: [], memoryMeasurement: "fixture",
        },
        failures: [],
        correctness: [{
          caseId: selectedCase.id, run: 0, status: "locally-passed", modelKind: "flat-map",
          targetScaling: { mode: "minmax", offset: 0, scale: 1 },
          changepointTimestamps: [], seasonalities: [], events: [], eventColumnCount: 0, regressors: [],
          ...forecastEvidence,
          fitQuality: [{ name: "normalized-noise", value: 0.2 }],
          restoration: { inProcess: forecastEvidence, freshProcess: forecastEvidence },
        }],
        measurements: selectedCase.phases.map((phase) => ({
          caseId: selectedCase.id, implementation: name, phase,
          comparison: "equivalent-objective", evidenceId: selectedCase.workload.comparison.evidenceId,
          run: 0, samplesNanoseconds: Array.from({ length: selectedCase.measuredIterations }, () => Math.round(1000 * sampleScale)),
          correctness: "locally-passed",
        })),
      };
    };

    const rust = implementation("prophet-rs", 0, options.rustSampleScale ?? 1);
    const python = implementation("python-prophet", options.failed ? 100 : 0, 1);

    const report = buildBenchmarkReport(
      manifest,
      [selectedCase],
      rust,
      python,
      new Set([selectedCase.workload.comparison.evidenceId]),
    );

    const files = {
      "manifest.json": manifest,
      "cases.json": [selectedCase],
      "prophet-rs.json": rust,
      "python-prophet.json": python,
      "report.json": report,
      "eligible-cases.json": {
        schemaVersion: 1,
        caseIds: report.correctness
          .filter((entry) => entry.status === "passed")
          .map((entry) => entry.caseId),
      },
    };

    await mkdir(directory, { recursive: true });
    await Promise.all(
      Object.entries(files).map(([name, value]) =>
        writeFile(resolve(directory, name), `${JSON.stringify(value, null, 2)}\n`),
      ),
    );
    await writeFile(resolve(directory, "report.md"), renderBenchmarkMarkdown(report));

    return directory;
  };

  return { root, benchmarkRoot, benchmarkCase, writeRun };
};
