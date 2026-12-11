import { readdir } from "node:fs/promises";
import { resolve } from "node:path";

import { Effect, Schema } from "effect";

import { BenchmarkArtifactError, readJson } from "./artifacts.ts";
import { BenchmarkPhaseSchema, parseBenchmarkCases } from "./case.ts";
import { summarizeMeasurements } from "./report.ts";
import {
  BenchmarkImplementationSchema,
  caseProjectionEvidence,
  caseTimingEvidence,
  type BenchmarkMeasurement,
  parseImplementationResult,
  parseRunManifest,
  parseTimingEligibility,
} from "./result.ts";

const StoredReportSchema = Schema.Struct({
  schemaVersion: Schema.Literal(1),
  run: Schema.Struct({ runId: Schema.String }),
  correctness: Schema.Array(
    Schema.Struct({
      caseId: Schema.String,
      status: Schema.Literals(["passed", "failed"]),
      comparison: Schema.String,
      note: Schema.String,
      investigations: Schema.optionalKey(
        Schema.Array(
          Schema.Struct({
            name: Schema.String,
            run: Schema.Int,
            rustValue: Schema.Finite,
            pythonValue: Schema.Finite,
            difference: Schema.Finite,
            threshold: Schema.Finite,
          }),
        ),
      ),
    }),
  ),
  timings: Schema.Array(
    Schema.Struct({
      caseId: Schema.String,
      phase: BenchmarkPhaseSchema,
      implementation: BenchmarkImplementationSchema,
      sampleCount: Schema.Int,
      medianNanoseconds: Schema.Finite,
      p90Nanoseconds: Schema.Finite,
      minimumNanoseconds: Schema.Finite,
      maximumNanoseconds: Schema.Finite,
      peakRssBytes: Schema.optionalKey(Schema.Int),
    }),
  ),
});

/** Read recorded outcomes without requalifying historical gates against current code. */
export const loadStoredReport = Effect.fn("benchmark.results.load")(function* (directory: string) {
  const manifest = yield* readJson(resolve(directory, "manifest.json"), parseRunManifest);

  const report = yield* readJson(
    resolve(directory, "report.json"),
    Schema.decodeUnknownEffect(StoredReportSchema),
  ).pipe(
    Effect.mapError(
      (cause) =>
        new BenchmarkArtifactError({ message: `Invalid recorded report: ${String(cause)}` }),
    ),
  );

  if (manifest.runId !== report.run.runId) {
    return yield* new BenchmarkArtifactError({ message: "Report and manifest run IDs differ" });
  }

  return { manifest, report };
});

/** Load the complete raw evidence needed for retention and comparison. */
export const loadRunEvidence = Effect.fn("benchmark.results.evidence")(function* (
  directory: string,
) {
  const recorded = yield* loadStoredReport(directory);
  const cases = yield* readJson(resolve(directory, "cases.json"), parseBenchmarkCases);

  const rust = yield* readJson(
    resolve(directory, "prophet-rs.json"),
    parseImplementationResult,
  );

  const python = yield* readJson(
    resolve(directory, "python-prophet.json"),
    parseImplementationResult,
  );

  const selected = cases.filter((item) => recorded.manifest.selectedCases.includes(item.id));
  const ids = recorded.manifest.selectedCases;

  if (
    rust.implementation !== "prophet-rs" ||
    python.implementation !== "python-prophet" ||
    new Set(ids).size !== ids.length ||
    selected.length !== ids.length ||
    recorded.report.correctness.length !== ids.length ||
    ids.some((id) => !recorded.report.correctness.some((entry) => entry.caseId === id))
  ) {
    return yield* new BenchmarkArtifactError({
      message: "Incomplete or inconsistent selected case evidence",
    });
  }

  const { caseIds } = yield* readJson(resolve(directory, "eligible-cases.json"), parseTimingEligibility);
  const eligible = new Set(caseIds);

  if (eligible.size !== caseIds.length || caseIds.some((id) => !ids.includes(id))) {
    return yield* new BenchmarkArtifactError({ message: "Invalid timing eligibility evidence" });
  }

  const passed = new Set(
    recorded.report.correctness
      .filter((entry) => entry.status === "passed")
      .map((entry) => entry.caseId),
  );
  const measurements: Array<BenchmarkMeasurement> = [];

  for (const item of selected) {
    const timing = eligible.has(item.id) ? caseTimingEvidence(item, rust, python) : undefined;
    if (timing !== undefined && "error" in timing) {
      return yield* new BenchmarkArtifactError({ message: timing.error });
    }

    if (passed.has(item.id)) {
      if (timing === undefined) {
        return yield* new BenchmarkArtifactError({ message: `Missing timing eligibility for ${item.id}` });
      }

      for (const implementation of [rust, python]) {
        if (implementation.failures.some((entry) => entry.caseId === item.id)) {
          return yield* new BenchmarkArtifactError({
            message: `Recorded pass has a raw worker failure for ${item.id}: ${implementation.implementation}`,
          });
        }
        const evidence = caseProjectionEvidence(item, implementation);
        if ("error" in evidence) {
          return yield* new BenchmarkArtifactError({ message: evidence.error });
        }
      }

      measurements.push(...timing.measurements);
      continue;
    }

    for (const implementation of [rust, python]) {
      for (let run = 0; run < item.independentRuns; run += 1) {
        const projections = implementation.correctness.filter(
          (entry) => entry.caseId === item.id && entry.run === run,
        );

        const failures = implementation.failures.filter(
          (entry) => entry.caseId === item.id && entry.run === run,
        );

        if (projections.length > 1 || (projections.length === 0 && failures.length === 0)) {
          return yield* new BenchmarkArtifactError({
            message: `Missing or duplicate independent correctness evidence for ${item.id}`,
          });
        }
      }
    }
  }

  const expected = summarizeMeasurements(measurements);
  const actual = recorded.report.timings;
  const timingKey = (row: (typeof expected)[number]) =>
    JSON.stringify([row.caseId, row.phase, row.implementation]);
  const timings = new Map(actual.map((row) => [timingKey(row), row]));

  if (
    timings.size !== actual.length ||
    timings.size !== expected.length ||
    expected.some((row) => {
      const entry = timings.get(timingKey(row));
      return entry === undefined ||
        entry.sampleCount !== row.sampleCount ||
        entry.medianNanoseconds !== row.medianNanoseconds ||
        entry.p90Nanoseconds !== row.p90Nanoseconds ||
        entry.minimumNanoseconds !== row.minimumNanoseconds ||
        entry.maximumNanoseconds !== row.maximumNanoseconds ||
        entry.peakRssBytes !== row.peakRssBytes;
    })
  ) {
    return yield* new BenchmarkArtifactError({
      message: "Recorded timing summary differs from the accepted raw samples",
    });
  }

  return { ...recorded, cases: selected, rust, python };
});

/** Enumerate retained scope/run directories, excluding temporary retention staging directories. */
export const listRetainedRuns = Effect.fn("benchmark.results.list")(function* (root: string) {
  return yield* Effect.tryPromise({
    try: async () => {
      const scopes = await readdir(root, { withFileTypes: true });
      const paths: Array<string> = [];

      for (const scope of scopes.filter(
        (entry) => entry.isDirectory() && !entry.name.startsWith("."),
      )) {
        const runs = await readdir(resolve(root, scope.name), { withFileTypes: true });
        paths.push(
          ...runs
            .filter((entry) => entry.isDirectory() && !entry.name.startsWith("."))
            .map((entry) => `${scope.name}/${entry.name}`),
        );
      }

      return paths.sort();
    },
    catch: (cause) =>
      new BenchmarkArtifactError({ message: `Cannot list retained runs: ${String(cause)}` }),
  });
});

/** Generate an overview of retained evidence, including failed cases, without selecting a winner. */
export const renderResultsOverview = (
  entries: ReadonlyArray<{
    readonly path: string;
    readonly evidence: Effect.Success<ReturnType<typeof loadStoredReport>>;
  }>,
): string => {
  const lines = [
    "# Retained benchmark results",
    "",
    "Generated by `npm run benchmark:results`. Local runs and local comparisons are gitignored.",
    "Retention means reviewed evidence, not passing correctness or a performance ranking.",
    "Recorded historical outcomes are not recomputed using current gates. Architecture and dirty-tree provenance remain in manifests and reports.",
    "",
    "| Scope | Run | Passed | Failed | Provenance | Report |",
    "| --- | --- | ---: | ---: | --- | --- |",
  ];

  for (const {
    path,
    evidence: { manifest, report },
  } of entries) {
    const passed = report.correctness.filter((item) => item.status === "passed").length;
    const failed = report.correctness.length - passed;
    lines.push(
      `| ${path.split("/")[0]} | \`${manifest.runId}\` | ${passed} | ${failed} | ${manifest.gitDirty ? "dirty tree" : "clean tree"}${manifest.emulated ? ", emulated" : ""} | [results](retained/${path}/report.md) |`,
    );
  }

  lines.push(
    "",
    "## Case outcomes",
    "",
    "Only passed gates admit timing. Diagnostic invalid-domain cases remain failed; they are not relabeled as successful fits.",
    "",
  );

  for (const { path, evidence } of entries) {
    lines.push(`### ${path}`, "", "| Case | Outcome | Contract |", "| --- | --- | --- |");

    for (const item of evidence.report.correctness) {
      lines.push(`| \`${item.caseId}\` | ${item.status} | ${item.comparison} |`);
    }

    lines.push("");
  }

  return lines.join("\n");
};
