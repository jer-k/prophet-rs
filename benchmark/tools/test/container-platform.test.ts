import { describe, expect, it } from "vitest";

import {
  composePlatformEnvironment,
  oraclePlatformWarning,
  resolveBenchmarkPlatforms,
  resolveContainerPlatform,
} from "../container-platform.ts";

describe("benchmark container platform", () => {
  it("maps Apple Silicon to native Linux ARM", () => {
    expect(resolveContainerPlatform("arm64")).toEqual({
      platform: "linux/arm64",
      nativePlatform: "linux/arm64",
      emulated: false,
    });
  });

  it("maps x64 to native Linux AMD64", () => {
    expect(resolveContainerPlatform("x64")).toEqual({
      platform: "linux/amd64",
      nativePlatform: "linux/amd64",
      emulated: false,
    });
  });

  it("records an explicit cross-architecture override as emulated", () => {
    expect(resolveContainerPlatform("arm64", "linux/amd64").emulated).toBe(true);
  });

  it("uses a preferred platform unless the caller overrides it", () => {
    expect(resolveContainerPlatform("arm64", undefined, "linux/amd64")).toEqual({
      platform: "linux/amd64",
      nativePlatform: "linux/arm64",
      emulated: true,
    });

    expect(resolveContainerPlatform("x64", undefined, "linux/amd64").emulated).toBe(false);
    expect(resolveContainerPlatform("arm64", "linux/arm64", "linux/amd64").emulated).toBe(false);
  });

  it.each([
    ["arm64", undefined, "linux/amd64", true, "linux/arm64", false],
    ["x64", undefined, "linux/amd64", false, "linux/amd64", false],
    ["arm64", "linux/amd64", "linux/amd64", true, "linux/amd64", true],
    ["arm64", "linux/arm64", "linux/arm64", false, "linux/arm64", false],
  ] as const)(
    "resolves correctness and timing for host %s with override %s",
    (host, override, correctnessPlatform, correctnessEmulated, timingPlatform, timingEmulated) => {
      const { correctness, timing } = resolveBenchmarkPlatforms(host, override);

      expect(correctness).toMatchObject({
        platform: correctnessPlatform,
        emulated: correctnessEmulated,
      });
      expect(timing).toMatchObject({ platform: timingPlatform, emulated: timingEmulated });

      const warning = oraclePlatformWarning(correctness.platform);

      if (correctnessPlatform === "linux/amd64") {
        expect(warning).toBeUndefined();
      } else {
        expect(warning).toContain("The Python oracle uses `linux/arm64`");
      }
    },
  );

  it("selects different image tags when correctness and timing architectures differ", () => {
    const { correctness, timing } = resolveBenchmarkPlatforms("arm64");

    expect(composePlatformEnvironment(correctness.platform)).toEqual({
      BENCHMARK_CONTAINER_PLATFORM: "linux/amd64",
      BENCHMARK_IMAGE_ARCH: "amd64",
    });
    expect(composePlatformEnvironment(timing.platform)).toEqual({
      BENCHMARK_CONTAINER_PLATFORM: "linux/arm64",
      BENCHMARK_IMAGE_ARCH: "arm64",
    });
  });

  it("rejects unsupported host and container architectures", () => {
    expect(() => resolveContainerPlatform("riscv64")).toThrow("Unsupported host architecture");
    expect(() => resolveContainerPlatform("arm64", "linux/riscv64")).toThrow(
      "Unsupported container platform",
    );
  });
});
