/** Docker platforms supported by the pinned benchmark images and dependencies. */
export type BenchmarkContainerPlatform = "linux/arm64" | "linux/amd64";

const nativePlatform = (hostArchitecture: string): BenchmarkContainerPlatform => {
  switch (hostArchitecture) {
    case "arm64":
      return "linux/arm64";
    case "x64":
      return "linux/amd64";
    default:
      throw new Error(
        `Unsupported host architecture ${hostArchitecture}; set BENCHMARK_CONTAINER_PLATFORM explicitly`,
      );
  }
};

/** A resolved benchmark container platform relative to its host. */
export interface ContainerPlatformResolution {
  readonly platform: BenchmarkContainerPlatform;
  readonly nativePlatform: BenchmarkContainerPlatform;
  readonly emulated: boolean;
}

/**
 * Resolve the requested container platform and whether it differs from the host architecture.
 * Without an override, `preferred` is used when given, and the host's own platform otherwise.
 */
export const resolveContainerPlatform = (
  hostArchitecture: string,
  override?: string,
  preferred?: BenchmarkContainerPlatform,
): ContainerPlatformResolution => {
  const hostPlatform = nativePlatform(hostArchitecture);
  const selected = override ?? preferred ?? hostPlatform;

  if (selected !== "linux/arm64" && selected !== "linux/amd64") {
    throw new Error(`Unsupported container platform ${selected}`);
  }

  return {
    platform: selected,
    nativePlatform: hostPlatform,
    emulated: selected !== hostPlatform,
  };
};

/**
 * The CmdStan oracle platform that the fixtures and CI judge against. On arm64, Eigen fuses the
 * GLM matrix-vector products with FMA. The unfused amd64 products can take a different optimizer path.
 */
export const referenceOraclePlatform: BenchmarkContainerPlatform = "linux/amd64";

/** Why a run's verdicts may differ from CI and the fixtures, or `undefined` on the reference oracle. */
export const oraclePlatformWarning = (platform: string): string | undefined =>
  platform === referenceOraclePlatform
    ? undefined
    : `The Python oracle uses \`${platform}\`, not \`${referenceOraclePlatform}\` as in CI and the fixtures. CmdStan's arithmetic differs between the two, so verdicts on chaotic cases may differ from theirs.`;

/** Resolve the untimed accuracy reference and the timed execution platform. */
export const resolveBenchmarkPlatforms = (hostArchitecture: string, override?: string) => ({
  correctness: resolveContainerPlatform(hostArchitecture, override, referenceOraclePlatform),
  timing: resolveContainerPlatform(hostArchitecture, override),
});

/** Select both the Compose platform and the matching architecture-specific image tags. */
export const composePlatformEnvironment = (platform: BenchmarkContainerPlatform) => ({
  BENCHMARK_CONTAINER_PLATFORM: platform,
  BENCHMARK_IMAGE_ARCH: platform === "linux/amd64" ? "amd64" : "arm64",
});
