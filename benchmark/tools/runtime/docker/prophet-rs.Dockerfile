# syntax=docker/dockerfile:1.12

FROM rust:1.98.1-bookworm@sha256:9a73a5088750b4c95158ab26629c854c3d6fc4b173cb7bc8079ad252d8ed7bfa AS build

ARG TARGETARCH

WORKDIR /workspace

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY .cargo ./.cargo
COPY crates ./crates
COPY benchmark/tools/adapters/prophet-rs ./benchmark/tools/adapters/prophet-rs

# The target cache may come from another checkout with newer source mtimes.
RUN --mount=type=cache,id=benchmark-cargo-target-${TARGETARCH},target=/workspace/target,sharing=locked \
    --mount=type=cache,id=benchmark-cargo-registry-${TARGETARCH},target=/usr/local/cargo/registry,sharing=locked \
    find crates benchmark/tools/adapters/prophet-rs -type f -exec touch {} + \
    && BENCHMARK_RUSTC_VERSION="$(rustc --version)" cargo build --release --locked -p prophet-rs-benchmark \
    && cp target/release/prophet-rs-benchmark /usr/local/bin/

FROM node:26.7.0-bookworm-slim@sha256:4db36457f406501e6f608802e5da617e5fbd0e80b75901b6a09de1ae5a667d32 AS report-dependencies

WORKDIR /workspace

COPY package.json package-lock.json ./
RUN npm install --global npm@11.12.1 && npm ci && npm cache clean --force

FROM node:26.7.0-bookworm-slim@sha256:4db36457f406501e6f608802e5da617e5fbd0e80b75901b6a09de1ae5a667d32 AS runtime

LABEL org.prophet-rs.benchmark=true

WORKDIR /workspace

COPY --from=build /usr/local/bin/prophet-rs-benchmark /usr/local/bin/
COPY --from=report-dependencies /workspace/node_modules/effect ./node_modules/effect
COPY --from=report-dependencies /workspace/node_modules/effect-prophet ./node_modules/effect-prophet
COPY package.json ./
COPY benchmark/tools/artifacts.ts benchmark/tools/case.ts benchmark/tools/container-platform.ts benchmark/tools/result.ts benchmark/tools/report.ts benchmark/tools/report-cli.ts benchmark/tools/uncertainty.ts ./benchmark/tools/

CMD ["prophet-rs-benchmark"]
