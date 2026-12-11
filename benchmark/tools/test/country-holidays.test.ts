import { Effect } from "effect";
import { describe, expect, it } from "vitest";

import { loadCaseCatalog } from "../catalog.ts";
import { countryHolidayDatasets } from "../generate-data.ts";

describe("country benchmark contract", () => {
  it("pins identities, keeps all trends/modes, and uses exactly equivalent explicit controls", async () => {
    const catalog = await Effect.runPromise(loadCaseCatalog());
    const countries = catalog.filter((item) => item.id.startsWith("country-"));

    expect(countries).toHaveLength(35);

    for (const growth of ["linear", "flat", "logistic"]) {
      for (const mode of ["additive", "multiplicative"]) {
        const country = countries.find((item) => item.id === `country-us-${growth}-${mode}`);

        const explicit = countries.find(
          (item) => item.id === `country-explicit-us-${growth}-${mode}`,
        );

        if (country?.workload.kind !== "map" || explicit?.workload.kind !== "map")
          throw new Error("Missing authored paired case");

        expect(explicit.correctnessTolerances).toEqual(country.correctnessTolerances);
        expect(explicit.dataset).toBe(country.dataset);
        expect(explicit.workload.configuration.holidaysMode).toBe(mode);
        expect(explicit.workload.configuration.countryHolidays).toBeUndefined();
        expect(country.calendarSnapshot).toMatchObject({ prophet: "1.4.0", holidays: "0.104" });
        expect(country.workload.configuration.countryHolidays).toEqual({
          country: "US",
          coverage: "allow-known-gaps",
          priorScale: 10,
        });
      }
    }

    for (const id of ["country-global-priors-linear", "country-global-priors-overrides-linear"]) {
      const declared = countries.find((item) => item.id === id);

      if (declared?.workload.kind !== "map") throw new Error(`Missing ${id}`);

      const options = declared.workload.configuration;

      expect(options).toMatchObject({ seasonalityPriorScale: 0.1, holidaysPriorScale: 0.05 });

      // Parsing fills the country prior from holidaysPriorScale, as Python's constructor does.
      expect(options?.countryHolidays?.priorScale).toBe(0.05);

      const explicit = id.includes("overrides") ? 10 : undefined;

      expect(options?.seasonalities?.map((seasonality) => seasonality.priorScale)).toEqual([
        explicit,
      ]);
      expect(options?.regressors?.map((regressor) => regressor.priorScale)).toEqual([explicit]);
      expect(new Set(options?.events?.map((event) => event.priorScale))).toEqual(
        new Set([explicit]),
      );
    }

    for (const [country, suffix] of [
      ["se", "730"],
      ["cn", "730"],
      ["se", "2190"],
      ["cn", "2190"],
      ["se", "2190-batch-32"],
    ] as const) {
      const scaled = countries.find((item) => item.id === `country-${country}-flat-${suffix}`);
      const none = countries.find((item) => item.id === `country-none-flat-${suffix}`);

      const explicit = countries.find(
        (item) => item.id === `country-explicit-${country}-flat-${suffix}`,
      );

      if (
        scaled?.workload.kind !== "map" ||
        none?.workload.kind !== "map" ||
        explicit?.workload.kind !== "map"
      )
        throw new Error("Missing scaling control case");

      for (const control of [none, explicit]) {
        expect(control.dataset).toBe(scaled.dataset);
        expect(control.phases).toEqual(scaled.phases);
      }

      expect(none.workload.configuration.countryHolidays).toBeUndefined();
      expect(none.workload.configuration.events).toEqual([]);
      expect(explicit.workload.configuration.countryHolidays).toBeUndefined();
      expect(explicit.workload.configuration.events.length).toBeGreaterThan(0);
    }

    const boundary = countries.find((item) => item.id === "country-boundary-flat");
    expect(boundary?.dataset).toBe("v5/country-boundary-96.json");
    expect(
      countryHolidayDatasets
        .find((item) => item.id === "country-boundary-96")
        ?.predictionRows.at(-1)?.timestamp,
    ).toBe("2060-01-01T00:00:00.000Z");
  });

});
