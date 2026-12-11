import { Effect } from "effect";
import { describe, expect, it } from "vitest";

import {
  assertCompleteSuites,
  benchmarkSuiteIds,
  capabilityForCase,
  casesInSuites,
  loadCaseCatalog,
  loadCoreCases,
  renderCaseCatalog,
  selectCases,
  suiteForCase,
} from "../catalog.ts";
describe("capability catalog", () => {
  it("preserves original settings/gates while selecting only requested cases", async () => {
    const catalog = await Effect.runPromise(loadCaseCatalog());

    expect(new Set(catalog.map((item) => item.id)).size).toBe(catalog.length);
    expect(catalog.every((item) => item.workload.kind !== "fixed-linear-prediction")).toBe(true);

    const selected = await Effect.runPromise(
      selectCases(catalog, ["flat-constant-minmax", "flat-constant-minmax"]),
    );

    expect(selected.map((item) => item.id)).toEqual(["flat-constant-minmax"]);
    expect((await Effect.runPromiseExit(selectCases(catalog, ["missing"])))._tag).toBe("Failure");
  });

  it("owns focused features once and generates a deterministic coverage inventory", async () => {
    const cases = await Effect.runPromise(loadCoreCases());
    expect(cases).toHaveLength(7);
    expect(cases.find((item) => capabilityForCase(item) === "holidays")?.id).toBe(
      "map-events-small",
    );
    expect(cases.find((item) => capabilityForCase(item) === "regressors")?.id).toBe(
      "map-regressors-medium",
    );
    const rendered = renderCaseCatalog(cases);
    expect(rendered).toBe(renderCaseCatalog(cases));
    expect(rendered).toContain("not passing evidence");
    expect(rendered).toContain("inputs/v1/map-events-small.json");
  });
});

describe("trend suites", () => {
  it("selects whole suites and rejects unknown ones", async () => {
    const catalog = await Effect.runPromise(loadCaseCatalog());
    const selected = await Effect.runPromise(casesInSuites(catalog, ["flat", "logistic"]));

    expect(selected.length).toBeGreaterThan(0);
    expect(selected.every((item) => ["flat", "logistic"].includes(suiteForCase(item)))).toBe(true);
    expect(selected).toHaveLength(catalog.filter((item) => suiteForCase(item) !== "linear").length);
    expect(await Effect.runPromise(casesInSuites(catalog, []))).toEqual([]);
    expect((await Effect.runPromiseExit(casesInSuites(catalog, ["cubic"])))._tag).toBe("Failure");
  });

  it("only points a baseline at runs that cover every declared case of their suites", async () => {
    const catalog = await Effect.runPromise(loadCaseCatalog());
    const flat = catalog.filter((item) => suiteForCase(item) === "flat").map((item) => item.id);
    const linear = catalog.filter((item) => suiteForCase(item) === "linear").map((item) => item.id);

    expect(await Effect.runPromise(assertCompleteSuites(catalog, flat))).toEqual(["flat"]);
    expect(await Effect.runPromise(assertCompleteSuites(catalog, [...flat, ...linear]))).toEqual([
      "linear",
      "flat",
    ]);

    const failure = async (ids: ReadonlyArray<string>) =>
      (await Effect.runPromise(assertCompleteSuites(catalog, ids).pipe(Effect.flip))).message;

    expect(await failure(flat.slice(1))).toContain(`declared but not run: ${flat[0]}`);
    expect(await failure([...flat, "invented-case"])).toContain(
      "not in the catalog: invented-case",
    );
    expect(await failure([])).toContain("no catalog cases");
  });
});
