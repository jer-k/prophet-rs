#!/usr/bin/env python3
"""Public Prophet 1.4.0 benchmark adapter and isolated worker protocol."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import prophet
from cmdstanpy.model import CmdStanModel
from cmdstanpy.stanfit import CmdStanMLE
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json
from prophet.utilities import regressor_coefficients, warm_start_params

import evaluation as evaluation_work

PROTOCOL_PREFIX = "EFFECT_PROPHET_BENCHMARK_RESULT="
ADAPTER_PATH = Path(__file__).resolve()
BENCHMARK_ROOT = ADAPTER_PATH.parent.parent.parent
sys.path.insert(0, str(BENCHMARK_ROOT.parent / "tools" / "prophet"))
from linear_optimizer_evidence import linear_optimizer_evidence, map_optimizer_evidence

DEFAULT_CASES_PATH = BENCHMARK_ROOT / "cases" / "growth" / "linear" / "public-api.json"
DEFAULT_DATA_ROOT = BENCHMARK_ROOT / "inputs"
DEFAULT_OUTPUT_PATH = BENCHMARK_ROOT / "results" / "runs" / "python-prophet.json"
MEASUREMENT_SINK: Any = None


class WorkerFailure(Exception):
    """A worker or its optimizer failed at the process or output boundary."""


def guard_cmdstan() -> None:
    """Keep process and CSV failures out of Prophet's model-error and fallback paths."""

    run = CmdStanModel._run_cmdstan
    read_mle = CmdStanMLE.__init__

    def run_cmdstan(self: CmdStanModel, runset: Any, idx: int, *args: Any, **kwargs: Any) -> None:
        try:
            run(self, runset, idx, *args, **kwargs)
        except Exception as error:
            raise WorkerFailure("Could not run CmdStan") from error
        returncode = runset._retcode(idx)
        if returncode < 0:
            # Prophet retries RuntimeError from L-BFGS with Newton.
            raise WorkerFailure(f"CmdStan terminated by signal {-returncode}")

    def read_optimizer_output(self: CmdStanMLE, runset: Any) -> None:
        try:
            read_mle(self, runset)
            parameters = {column.split("[", 1)[0] for column in self.column_names}
            required = {"lp__", "k", "m", "delta", "beta", "sigma_obs"}
            values = self.optimized_params_np
            if (not required <= parameters or values.shape != (len(self.column_names),)
                    or not np.isfinite(values).all()):
                raise ValueError("Missing or invalid optimizer parameters")
        except (OSError, ValueError, IndexError) as error:
            raise WorkerFailure("CmdStan returned missing or malformed optimizer CSV") from error

    CmdStanModel._run_cmdstan = run_cmdstan
    CmdStanMLE.__init__ = read_optimizer_output


# Prophet also constructs its own models for CV folds and regressor prediction.
guard_cmdstan()


def adopt_orphans() -> None:
    """Let the Linux coordinator reap descendants abandoned by a case worker."""

    pr_set_child_subreaper = 36
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(pr_set_child_subreaper, 1, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def kill_case_group(group: int) -> None:
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        pass


def reap_case_group(group: int) -> None:
    # Once the worker has been reaped, its remaining descendants belong to this coordinator.
    while True:
        try:
            os.waitpid(-group, 0)
        except ChildProcessError:
            return


def read_json(path: Path) -> Any:
    """Read one JSON boundary value."""

    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_cases() -> list[dict[str, Any]]:
    """Load case declarations already checked by the TypeScript contract tests."""

    path = Path(os.environ.get("BENCHMARK_CASES_PATH", DEFAULT_CASES_PATH))
    value = read_json(path)
    if not isinstance(value, list):
        raise ValueError("Benchmark case file must contain an array")
    return value


def load_dataset(benchmark_case: dict[str, Any]) -> dict[str, Any]:
    """Load a shared dataset without permitting traversal outside its mounted root."""

    root = Path(os.environ.get("BENCHMARK_DATA_ROOT", DEFAULT_DATA_ROOT)).resolve()
    relative = Path(str(benchmark_case["dataset"]))
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("Benchmark dataset path escapes the shared data root")
    contents = path.read_bytes()
    value = json.loads(contents)
    if not isinstance(value, dict):
        raise ValueError("Benchmark dataset must be an object")
    identity = benchmark_case.get("datasetIdentity")
    if identity is not None and (identity["sha256"] != hashlib.sha256(contents).hexdigest() or
                                 identity["recipe"] != value["recipe"] or
                                 identity["trainingRows"] != len(value["observations"])):
        raise ValueError("Benchmark dataset recipe or checksum changed")
    selection = benchmark_case.get("rowSelection")
    if selection is not None:
        historical = [
            {key: item for key, item in row.items() if key != "value"}
            for row in value["observations"][-selection["historical"]:]
        ] if selection["historical"] else []
        future = value["predictionRows"][::selection["stride"]][:selection["future"]]
        if (len(historical) != selection["historical"] or
                len(future) != selection["future"] or not historical + future):
            raise ValueError("Invalid uncertainty prediction-row selection")
        value["predictionRows"] = historical + future
    if identity is not None and identity["predictionRows"] != len(value["predictionRows"]):
        raise ValueError("Benchmark selected prediction dimensions changed")
    return value


def select_cases(cases: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """Select cases by ID while keeping each case's catalog position."""

    selection = os.environ.get("BENCHMARK_CASE_IDS", "").strip()
    selected = {value.strip() for value in selection.split(",")}
    return [(index, case) for index, case in enumerate(cases)
            if not selection or case.get("id") in selected]


def records_frame(rows: list[dict[str, Any]], include_value: bool) -> pd.DataFrame:
    """Map shared numeric cells to float64, UTC dates to naive dates, and masks to bool."""

    data: dict[str, Any] = {
        "ds": pd.to_datetime(
            [row["timestamp"] for row in rows], utc=True
        ).tz_localize(None),
    }
    if include_value:
        # JavaScript numbers are float64, even when JSON spells a target as an integer.
        # Choose that input representation before fit; do not repair fitted/serialized state.
        data["y"] = np.asarray([row["value"] for row in rows], dtype=np.float64)
    if rows and "capacity" in rows[0]:
        data["cap"] = np.asarray([row["capacity"] for row in rows], dtype=np.float64)
    if rows and "floor" in rows[0]:
        data["floor"] = np.asarray([row["floor"] for row in rows], dtype=np.float64)
    regressor_names = list(rows[0].get("regressors", {}).keys()) if rows else []
    condition_names = list(rows[0].get("conditions", {}).keys()) if rows else []
    for name in regressor_names:
        data[name] = np.asarray([row.get("regressors", {}).get(name) for row in rows], dtype=np.float64)
    for name in condition_names:
        data[name] = [row.get("conditions", {}).get(name) for row in rows]
    return pd.DataFrame(data)


def prepare_input(dataset: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert shared JSON records into Prophet's public DataFrame inputs."""

    return (
        records_frame(dataset["observations"], include_value=True),
        records_frame(dataset["predictionRows"], include_value=False),
    )


def holidays_frame(events: list[dict[str, Any]]) -> pd.DataFrame | None:
    """Translate UTC event occurrences into Prophet's holidays protocol."""

    if not events:
        return None
    ordered = sorted(events, key=lambda event: (event["name"], event["date"]))
    return pd.DataFrame(
        {
            "holiday": [event["name"] for event in ordered],
            "ds": pd.to_datetime([event["date"] for event in ordered]),
            "lower_window": [event["lowerWindowDays"] for event in ordered],
            "upper_window": [event["upperWindowDays"] for event in ordered],
            # Prophet fills a NaN prior from holidays_prior_scale, as Effect fills an omitted one.
            "prior_scale": [event.get("priorScale", np.nan) for event in ordered],
        }
    )


def holidays_prior_scale(benchmark_case: dict[str, Any]) -> float:
    """Python has no per-country prior, so a country prior must be holidays_prior_scale itself."""

    configuration = benchmark_case["workload"]["configuration"]
    country = configuration.get("countryHolidays") or {}
    country_prior = country.get("priorScale")
    configured = configuration.get("holidaysPriorScale")
    if country_prior is None or country_prior == configured:
        return configured if configured is not None else 10.0
    # Events and regressors without a prior take holidays_prior_scale in both libraries.
    defaulted = any("priorScale" not in item for item in configuration["events"] + configuration["regressors"])
    if configured is not None or (defaulted and country_prior != 10.0):
        raise ValueError(f"Case {benchmark_case['id']}: Python gives country holidays holidays_prior_scale")
    return country_prior


def configure_model(benchmark_case: dict[str, Any]) -> Prophet:
    """Construct a fresh public Prophet model with the shared configuration."""

    workload = benchmark_case["workload"]
    if workload["kind"] not in ("linear-map", "map", "evaluation"):
        raise ValueError(f"Case {benchmark_case['id']} is not a fitting workload")
    if workload.get("fitRequest") == "growth-only":
        # Leave every fitting/seasonality default with Prophet; uncertainty is set per call.
        return Prophet(growth=workload["configuration"]["growth"], uncertainty_samples=0)

    configuration = workload["configuration"]
    changepoints = configuration["changepoints"]
    configurable_growth = workload["kind"] in ("map", "evaluation")
    growth = configuration["growth"] if configurable_growth else "linear"
    common: dict[str, Any] = {
        "growth": growth,
        "yearly_seasonality": False,
        "weekly_seasonality": False,
        "daily_seasonality": False,
        "uncertainty_samples": 0,
        "holidays": holidays_frame(configuration["events"]),
        "seasonality_mode": configuration.get("seasonalityMode", "additive"),
        "holidays_mode": configuration.get("holidaysMode", "additive"),
        "scaling": configuration.get("scaling", "absmax"),
    }
    # Flat growth takes changepoints and their prior too: its trend ignores them, but they
    # size and scale the prior-only coordinates in Prophet's flat Stan state, as in Effect.
    common["changepoint_prior_scale"] = configuration["changepointPriorScale"]
    common["seasonality_prior_scale"] = configuration.get("seasonalityPriorScale", 10.0)
    common["holidays_prior_scale"] = holidays_prior_scale(benchmark_case)
    if workload.get("mcmc") is not None:
        common["mcmc_samples"] = workload["mcmc"]["samples"]

    if changepoints["mode"] == "explicit":
        common["changepoints"] = [
            pd.to_datetime(value, utc=True).tz_localize(None)
            for value in changepoints["timestamps"]
        ]
    else:
        common["n_changepoints"] = changepoints["count"]
        common["changepoint_range"] = changepoints["range"]
    country = configuration.get("countryHolidays")
    if country is not None:
        if importlib.metadata.version("holidays") != "0.104":
            raise ValueError("Country benchmarks require holidays 0.104")
    model = Prophet(**common)
    if country is not None:
        model.add_country_holidays(country_name=country["country"])
    for seasonality in configuration["seasonalities"]:
        model.add_seasonality(
            name=seasonality["name"],
            period=seasonality["periodDays"],
            fourier_order=seasonality["fourierOrder"],
            prior_scale=seasonality.get("priorScale"),
            mode=seasonality.get("mode", configuration.get("seasonalityMode", "additive")),
            condition_name=seasonality.get("conditionName"),
        )
    standardization = {"never": False, "auto": "auto", "always": True}
    for regressor in configuration["regressors"]:
        model.add_regressor(
            name=regressor["name"],
            prior_scale=regressor.get("priorScale"),
            standardize=standardization[regressor["standardization"]],
            mode=regressor.get("mode", configuration.get("seasonalityMode", "additive")),
            regressor_predictor=regressor_predictor(regressor.get("predictor")),
        )
    model.stan_backend.set_options(
        newton_fallback=workload["pythonOptimizer"]["newtonFallback"]
    )
    return model


def regressor_predictor(predictor: Any) -> bool | dict[str, Any] | None:
    """``regressor_predictor`` for a declared predictor: the defaults, or a sampled model."""

    if predictor is None:
        return None
    if predictor is True:
        return True
    return {"mcmc_samples": predictor["mcmcSamples"]}


def fit_model(training: pd.DataFrame, benchmark_case: dict[str, Any],
              init: dict[str, Any] | None = None) -> Prophet:
    """Construct and fit a fresh model through Prophet's public fit operation."""

    workload = benchmark_case["workload"]
    model = configure_model(benchmark_case)
    optimizer = workload["pythonOptimizer"]
    warm_start = {} if init is None else {"init": init}
    if workload.get("fitRequest") == "growth-only":
        # Output precision is not a solver tolerance; no algorithm/budget override.
        return model.fit(training, sig_figs=12, **warm_start)
    mcmc = workload.get("mcmc")
    if mcmc is not None:
        # CmdStan's sampler: `mcmc_samples // 2` warmup and kept iterations on each chain. Prophet
        # passes these arguments on to each regressor model's fit too. A sampling regressor model
        # takes them all, but an optimizing one accepts only the seed, so cases with one declare
        # no chains and keep progress bars.
        sampling: dict[str, Any] = {"seed": mcmc["seed"]}
        if "chains" in mcmc:
            sampling["chains"] = mcmc["chains"]
        if not any(
            regressor.get("predictor") is True
            for regressor in workload["configuration"]["regressors"]
        ):
            sampling["show_progress"] = False
        return model.fit(training, **sampling, **warm_start)
    return model.fit(
        training,
        **({} if optimizer["algorithm"] == "Auto" else {"algorithm": optimizer["algorithm"]}),
        iter=optimizer["maxIterations"],
        **({"sig_figs": optimizer["sigFigs"]} if "sigFigs" in optimizer else {}),
        **warm_start,
    )


def base_warm_start(training: pd.DataFrame, benchmark_case: dict[str, Any]) -> dict[str, Any] | None:
    """Untimed: read ``warm_start_params`` from a fit of the history's first ``baseRows`` rows."""

    controls = benchmark_case["workload"].get("warmStart")
    if controls is None:
        return None
    if controls["baseRows"] >= len(training):
        raise ValueError("Warm-start cases need a longer history than their base")
    base = fit_model(training.iloc[:controls["baseRows"]].reset_index(drop=True), benchmark_case)
    return warm_start_params(base)


def warm_start_evidence(benchmark_case: dict[str, Any], init: dict[str, Any]) -> dict[str, Any]:
    """Project the parameters a refit started from into the shared result shape."""

    def values(name: str) -> list[float]:
        return [float(value) for value in np.asarray(init[name], dtype=np.float64).reshape(-1)]

    return {"baseRows": benchmark_case["workload"]["warmStart"]["baseRows"],
            "parameters": {"k": float(init["k"]), "m": float(init["m"]), "sigmaObs": float(init["sigma_obs"]),
                           "delta": values("delta"), "beta": values("beta")}}


def fixed_prediction_model(
    training: pd.DataFrame, benchmark_case: dict[str, Any]
) -> Prophet:
    """Prepare and publicly restore a model with the authored fixed equation."""

    workload = benchmark_case["workload"]
    if workload["kind"] != "fixed-linear-prediction":
        raise ValueError("Expected a fixed-linear-prediction workload")
    model = Prophet(
        growth="linear",
        changepoints=[],
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        uncertainty_samples=0,
    ).fit(training, algorithm="Newton", iter=10_000)
    parameters = workload["parameters"]
    if model.start is None or model.t_scale is None or model.y_scale is None:
        raise ValueError("Prophet did not retain fixed-model scaling state")
    actual_origin = int(model.start.value // 1_000_000)
    actual_scale = int(model.t_scale.total_seconds() * 1_000)
    if actual_origin != parameters["timeOrigin"] or actual_scale != parameters["timeScale"]:
        raise ValueError("Fixed prediction parameters do not match Prophet training scales")
    model.params["m"] = np.array([[parameters["intercept"] / model.y_scale]])
    model.params["k"] = np.array([[parameters["slope"] / model.y_scale]])
    model.params["delta"] = np.zeros_like(model.params["delta"])
    model.params["beta"] = np.zeros_like(model.params["beta"])
    return model_from_json(model_to_json(model))


def setup_model(training: pd.DataFrame, benchmark_case: dict[str, Any],
                init: dict[str, Any] | None = None) -> Prophet:
    """Prepare an untimed fitted model for prediction and persistence phases.

    Warm-start cases pass the base fit's parameters, so the model is the refit from them.
    """

    if benchmark_case["workload"]["kind"] == "fixed-linear-prediction":
        return fixed_prediction_model(training, benchmark_case)
    return fit_model(training, benchmark_case, init)


def event_names(model: Prophet) -> list[str]:
    """Return fitted grouped event names in Prophet feature order."""

    names = model.train_holiday_names
    result = [] if names is None else [str(value) for value in names.tolist()]
    # Prophet sorts holiday feature columns, while train_holiday_names keeps insertion order. Every
    # window includes offset zero, so each name's first column is its `_delim_+0` column.
    return sorted(result, key=lambda name: f"{name}_delim_+0")


def forecast_projection(
    model: Prophet, prediction_frame: pd.DataFrame
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run public prediction and project all named additive components."""

    predicted = model.predict(prediction_frame)
    seasonality_names = list(model.seasonalities.keys())
    grouped_events = event_names(model)
    regressors = list(model.extra_regressors.keys())
    projected: list[dict[str, Any]] = []
    def component(name: str, mode: str, row: pd.Series) -> dict[str, Any]:
        value = float(row[name])
        if mode == "multiplicative":
            return {"name": name, "mode": mode, "factor": value, "contribution": value * float(row["trend"])}
        return {"name": name, "mode": mode, "value": value}

    for _, row in predicted.iterrows():
        projected.append(
            {
                "timestamp": int(pd.Timestamp(row["ds"]).value // 1_000_000),
                "value": float(row["yhat"]),
                "trend": float(row["trend"]),
                "additive": float(row.get("additive_terms", 0.0)),
                "multiplicative": float(row.get("multiplicative_terms", 0.0)),
                "seasonalities": [
                    component(name, model.seasonalities[name]["mode"], row)
                    for name in seasonality_names
                ],
                "events": [
                    component(name, model.holidays_mode, row)
                    for name in grouped_events
                ],
                "regressors": [
                    component(name, model.extra_regressors[name]["mode"], row)
                    for name in regressors
                ],
            }
        )
    return predicted, projected


def component_sum(forecast: dict[str, Any], mode: str) -> float:
    """Sum every projected named component of a selected mode."""

    groups = (
        forecast["seasonalities"],
        forecast["events"],
        forecast["regressors"],
    )
    return sum(
        component["value" if mode == "additive" else "factor"]
        for group in groups for component in group if component["mode"] == mode
    )


def constructed_holiday_frame(model: Prophet, dates: pd.Series) -> pd.DataFrame:
    """Normalize optional holiday fields after real Prophet year-partition construction."""

    return model.construct_holiday_dataframe(dates).reindex(
        columns=["ds", "holiday", "lower_window", "upper_window", "prior_scale"]
    ).fillna({"lower_window": 0, "upper_window": 0, "prior_scale": model.holidays_prior_scale})


def assert_forecasts(
    benchmark_case: dict[str, Any],
    dataset: dict[str, Any],
    projections: list[dict[str, Any]],
    model: Prophet | None = None,
) -> None:
    """Check row identity, decomposition, masks, and dynamic event activation."""

    rows = dataset["predictionRows"]
    if len(projections) != len(rows):
        raise ValueError("Prophet prediction omitted requested rows")
    workload = benchmark_case["workload"]
    configuration = workload.get("configuration", {})
    seasonalities = {
        item["name"]: item for item in configuration.get("seasonalities", [])
    }
    events = configuration.get("events", [])
    if configuration.get("countryHolidays") is not None:
        if model is None:
            raise ValueError("Country activation checks require the fitted model")
        dates = pd.Series(pd.to_datetime([row["timestamp"] for row in rows], utc=True).tz_localize(None))
        frame = constructed_holiday_frame(model, dates)
        events = [{"name": row.holiday, "date": row.ds, "lowerWindowDays": row.lower_window, "upperWindowDays": row.upper_window}
                  for row in frame.itertuples() if pd.notna(row.ds)]
    for index, forecast in enumerate(projections):
        row = rows[index]
        expected_timestamp = int(pd.Timestamp(row["timestamp"]).value // 1_000_000)
        if forecast["timestamp"] != expected_timestamp:
            raise ValueError("Prophet prediction changed row order")
        values = (forecast["value"], forecast["trend"], forecast["additive"], forecast["multiplicative"])
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Prophet prediction returned a non-finite value")
        if abs(forecast["value"] - forecast["trend"] * (1 + forecast["multiplicative"]) - forecast["additive"]) > 1e-8:
            raise ValueError("Prophet prediction failed total reconstruction")
        if (abs(forecast["additive"] - component_sum(forecast, "additive")) > 1e-8 or
            abs(forecast["multiplicative"] - component_sum(forecast, "multiplicative")) > 1e-8):
            raise ValueError("Prophet prediction failed named component reconstruction")
        for component in forecast["seasonalities"]:
            definition = seasonalities.get(component["name"], {})
            condition_name = definition.get("conditionName")
            if condition_name and row.get("conditions", {}).get(condition_name) is False:
                if component.get("value", component.get("factor")) != 0:
                    raise ValueError("Prophet did not zero a condition-false component")
        day = pd.to_datetime(row["timestamp"], utc=True).tz_localize(None).normalize()
        for component in forecast["events"]:
            occurrences = [event for event in events if event["name"] == component["name"]]
            active = any(
                pd.Timestamp(event["date"]) + pd.Timedelta(days=event["lowerWindowDays"])
                <= day
                <= pd.Timestamp(event["date"]) + pd.Timedelta(days=event["upperWindowDays"])
                for event in occurrences
            )
            if not active and component.get("value", component.get("factor")) != 0:
                raise ValueError("Prophet activated an event outside its window")


def assert_fixed_equation(
    benchmark_case: dict[str, Any], projections: list[dict[str, Any]]
) -> None:
    """Check the authored fixed control equation."""

    workload = benchmark_case["workload"]
    if workload["kind"] != "fixed-linear-prediction":
        return
    parameters = workload["parameters"]
    tolerance = benchmark_case["correctnessTolerances"]["forecast"]
    for forecast in projections:
        expected = parameters["intercept"] + parameters["slope"] * (
            (forecast["timestamp"] - parameters["timeOrigin"])
            / parameters["timeScale"]
        )
        allowed = tolerance["absolute"] + tolerance["relative"] * abs(expected)
        if abs(forecast["value"] - expected) > allowed:
            raise ValueError("Prophet prediction failed the fixed linear equation")


def event_metadata(model: Prophet) -> list[dict[str, Any]]:
    """Project persisted holidays metadata in grouped feature order."""

    frame = model.holidays
    if model.country_holidays is not None:
        frame = constructed_holiday_frame(model, model.history["ds"])
    if frame is None or frame.empty:
        return []
    result: list[dict[str, Any]] = []
    for name in event_names(model):
        rows = frame[frame["holiday"] == name]
        first = rows.iloc[0]
        result.append(
            {
                "name": name,
                "mode": model.holidays_mode,
                "dates": (sorted({pd.Timestamp(value).strftime("%Y-%m-%d") for value in rows["ds"]})
                          if model.country_holidays is not None else
                          [pd.Timestamp(value).strftime("%Y-%m-%d") for value in rows["ds"]]),
                "lowerWindowDays": int(first["lower_window"]),
                "upperWindowDays": int(first["upper_window"]),
                "priorScale": float(first["prior_scale"]),
            }
        )
    return result


def regressor_metadata(
    model: Prophet, benchmark_case: dict[str, Any]
) -> list[dict[str, Any]]:
    """Project fitted transforms and public original-unit coefficient metadata."""

    configuration = benchmark_case["workload"].get("configuration", {})
    configured = {
        item["name"]: item for item in configuration.get("regressors", [])
    }
    if not model.extra_regressors:
        return []
    coefficients = regressor_coefficients(model)
    by_name = {row["regressor"]: row for _, row in coefficients.iterrows()}
    result: list[dict[str, Any]] = []
    for name, state in model.extra_regressors.items():
        declaration = configured[name]
        coefficient = by_name[name]
        standardized = declaration["standardization"] == "always" or (
            declaration["standardization"] == "auto"
            and (float(state["mu"]) != 0.0 or float(state["std"]) != 1.0)
        )
        transform: dict[str, Any]
        if standardized:
            transform = {
                "mode": "standardized",
                "mean": float(state["mu"]),
                "sampleStandardDeviation": float(state["std"]),
            }
        else:
            reason = (
                "disabled"
                if declaration["standardization"] == "never"
                else "binary"
            )
            transform = {"mode": "identity", "reason": reason}
        result.append(
            {
                "name": name,
                "priorScale": float(state["prior_scale"]),
                "standardization": declaration["standardization"],
                "mode": state["mode"],
                "transform": transform,
                "coefficient": float(coefficient["coef"]),
                "center": float(coefficient["center"]),
            }
        )
    return result


def country_projection(model: Prophet, prediction: pd.DataFrame, benchmark_case: dict[str, Any], forecasts: list[dict[str, Any]]) -> dict[str, Any]:
    """Independent real-Prophet frozen holiday features and grouped-effect checks, untimed."""

    from prophet.make_holidays import get_country_holidays_class, make_holidays_df

    training_holidays = constructed_holiday_frame(model, model.history["ds"])
    future_holidays = constructed_holiday_frame(model, prediction["ds"])
    training, priors, _ = model.make_holiday_features(model.history["ds"], training_holidays)
    future, _, _ = model.make_holiday_features(prediction["ds"], future_holidays)
    if training.columns.tolist() != future.columns.tolist():
        raise ValueError("Country prediction changed its frozen holiday columns")
    columns = []
    for column, prior in zip(training.columns, priors, strict=True):
        name, offset = column.rsplit("_delim_", 1)
        columns.append({"name": name, "offsetDays": int(offset), "priorScale": float(prior)})
    full_training, _, _, _ = model.make_all_seasonality_features(model.history)
    beta = np.asarray(model.params["beta"][0], dtype=float)
    for row, forecast in enumerate(forecasts):
        if [item["name"] for item in forecast["events"]] != event_names(model):
            raise ValueError("Country forecast changed grouped event identity")
        for component in forecast["events"]:
            expected = sum(float(future.iloc[row][column]) * float(beta[full_training.columns.get_loc(column)])
                           for column, metadata in zip(training.columns, columns, strict=True)
                           if metadata["name"] == component["name"])
            if model.holidays_mode == "additive":
                expected *= model.y_scale
            if abs(expected - component.get("value", component.get("factor"))) > 1e-8:
                raise ValueError("Country grouped effects do not match actual Prophet holiday features")
    names = set(event_names(model))
    requested_years = sorted(set(prediction["ds"].dt.year))
    future_names = set(make_holidays_df(year_list=requested_years, country=model.country_holidays)["holiday"])
    selection = benchmark_case["workload"]["configuration"]["countryHolidays"]
    return {
        "country": get_country_holidays_class(model.country_holidays).country,
        "coverage": selection["coverage"], "priorScale": model.holidays_prior_scale,
        "provider": {"prophet": importlib.metadata.version("prophet"), "holidays": importlib.metadata.version("holidays")},
        "trainingYears": sorted(set(model.history["ds"].dt.year)),
        "columns": columns,
        "trainingActivations": training.to_numpy(dtype=int).ravel().tolist(),
        "predictionActivations": future.to_numpy(dtype=int).ravel().tolist(),
        "ignoredPredictionNames": sorted(future_names - names),
    }


def model_kind(growth: str, sampled: bool) -> str:
    """The Effect model kind for a growth, fitted by optimizing or by sampling."""

    kind = {"linear": "linear-piecewise", "flat": "flat", "logistic": "logistic-piecewise"}[growth]
    return f"{kind}-{'mcmc' if sampled else 'map'}"


def metadata_projection(model: Prophet, benchmark_case: dict[str, Any]) -> dict[str, Any]:
    """Project fitted configuration and resolved state."""

    if benchmark_case["workload"]["kind"] == "fixed-linear-prediction":
        return {
            "modelKind": "linear-piecewise-map",
            "targetScaling": {"mode": "absmax", "offset": 0.0, "scale": 1.0},
            "changepointTimestamps": [],
            "seasonalities": [],
            "events": [],
            "eventColumnCount": 0,
            "regressors": [],
        }
    seasonalities = []
    for name, state in model.seasonalities.items():
        item = {"name": name, "mode": state["mode"]}
        if state.get("condition_name") is not None:
            item["conditionName"] = state["condition_name"]
        seasonalities.append(item)
    growth = benchmark_case["workload"]["configuration"].get("growth", "linear")
    scaling = {"mode": model.scaling, "scale": float(model.y_scale)}
    if growth == "logistic":
        scaling["floorPolicy"] = "explicit" if model.logistic_floor else "implicit"
        scaling["offset"] = 0.0 if model.logistic_floor else float(model.y_min)
    else:
        scaling["offset"] = float(model.y_min)
    return {
        "modelKind": model_kind(model.growth, model.mcmc_samples > 0),
        "targetScaling": scaling,
        "changepointTimestamps": [
            int(pd.Timestamp(value).value // 1_000_000) for value in model.changepoints
        ],
        "seasonalities": seasonalities,
        "events": event_metadata(model),
        "eventColumnCount": int(model.train_component_cols["holidays"].sum()) if "holidays" in model.train_component_cols else 0,
        "regressors": regressor_metadata(model, benchmark_case),
    }


def expected_automatic_count(count: int, changepoint_range: float, training_rows: int) -> int:
    """Mirror Prophet's set_changepoints reduction for histories too short for the count."""

    history_size = int(np.floor(training_rows * changepoint_range))
    return max(0, history_size - 1 if count + 1 > history_size else count)


def assert_metadata(
    benchmark_case: dict[str, Any], metadata: dict[str, Any], training_rows: int
) -> None:
    """Verify public Prophet retained the declared benchmark configuration."""

    workload = benchmark_case["workload"]
    if workload["kind"] not in ("linear-map", "map"):
        return
    configuration = workload["configuration"]
    expected_seasonalities = [
        {
            "name": item["name"],
            "mode": item.get("mode", configuration.get("seasonalityMode", "additive")),
            **(
                {"conditionName": item["conditionName"]}
                if "conditionName" in item
                else {}
            ),
        }
        for item in configuration["seasonalities"]
    ]
    growth = configuration.get("growth", "linear")
    if metadata["modelKind"] != model_kind(growth, workload.get("mcmc") is not None):
        raise ValueError("Prophet did not fit the expected model kind")
    if metadata["seasonalities"] != expected_seasonalities:
        raise ValueError("Prophet changed seasonality metadata")
    expected_regressors = [item["name"] for item in configuration["regressors"]]
    if [item["name"] for item in metadata["regressors"]] != expected_regressors:
        raise ValueError("Prophet changed regressor order")
    for regressor in metadata["regressors"]:
        if not math.isfinite(regressor["coefficient"]):
            raise ValueError("Prophet returned a non-finite regressor coefficient")
        expected_mode = (
            "identity"
            if regressor["standardization"] == "never"
            or regressor["name"] == "binary-auto"
            else "standardized"
        )
        if regressor["transform"]["mode"] != expected_mode:
            raise ValueError("Prophet resolved an unexpected regressor transform")
    if growth == "flat":
        return
    changepoints = configuration["changepoints"]
    if changepoints["mode"] == "explicit":
        expected = [int(pd.Timestamp(value).value // 1_000_000) for value in changepoints["timestamps"]]
        if metadata["changepointTimestamps"] != expected:
            raise ValueError("Prophet changed explicit changepoints")
    elif len(metadata["changepointTimestamps"]) != expected_automatic_count(
        changepoints["count"], changepoints["range"], training_rows
    ):
        raise ValueError("Prophet resolved the wrong automatic changepoint count")


def maximum_projection_difference(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> float:
    """Return the largest prediction difference across totals and all components."""

    if len(left) != len(right):
        raise ValueError("Persistence round trip omitted forecasts")
    maximum = 0.0
    for left_forecast, right_forecast in zip(left, right, strict=True):
        if left_forecast["timestamp"] != right_forecast["timestamp"]:
            raise ValueError("Persistence round trip changed forecast rows")
        left_values = [
            left_forecast["value"],
            left_forecast["trend"],
            left_forecast["additive"],
            left_forecast["multiplicative"],
            *[value for item in (*left_forecast["seasonalities"], *left_forecast["events"], *left_forecast["regressors"]) for value in ([item["value"]] if item["mode"] == "additive" else [item["factor"], item["contribution"]])],
        ]
        right_values = [
            right_forecast["value"],
            right_forecast["trend"],
            right_forecast["additive"],
            right_forecast["multiplicative"],
            *[value for item in (*right_forecast["seasonalities"], *right_forecast["events"], *right_forecast["regressors"]) for value in ([item["value"]] if item["mode"] == "additive" else [item["factor"], item["contribution"]])],
        ]
        if len(left_values) != len(right_values):
            raise ValueError("Persistence round trip changed component layout")
        maximum = max(
            maximum,
            *(abs(a - b) for a, b in zip(left_values, right_values, strict=True)),
        )
    return maximum


def persists_model(benchmark_case: dict[str, Any]) -> bool:
    """Whether Prophet's JSON round trip keeps the model, which it can't with regressor models.

    model_to_json drops each regressor model, so a restored model asks for the regressor's future
    values instead of forecasting them. Effect still checks its own round trip for these cases.
    """

    regressors = benchmark_case["workload"].get("configuration", {}).get("regressors", [])
    return not any(regressor.get("predictor") for regressor in regressors)


def persistence_maximum_error(
    model: Prophet,
    prediction_frame: pd.DataFrame,
    original: list[dict[str, Any]],
) -> float:
    """Check public JSON persistence over the complete prediction projection."""

    restored = model_from_json(model_to_json(model))
    _, restored_projection = forecast_projection(restored, prediction_frame)
    return maximum_projection_difference(original, restored_projection)


def run_uncertainty(model: Prophet, frame: pd.DataFrame, benchmark_case: dict[str, Any], output: str | None = None) -> Any:
    """Call a public scalar-path operation with an explicit per-call RNG reset."""

    controls = benchmark_case["workload"]["uncertainty"]
    model.uncertainty_samples = controls["samples"]
    model.interval_width = controls["intervalWidth"]
    np.random.seed(controls["seed"])
    if (output or controls["output"]) == "samples":
        return model.predictive_samples(frame, vectorized=False)
    return model.predict(frame, vectorized=False)


def uncertainty_digest(result: Any) -> str:
    """Fingerprint the exact public output for a same-machine fresh-process replay."""

    digest = hashlib.sha256()
    if isinstance(result, pd.DataFrame):
        digest.update(b"intervals")
        arrays = (result[name].to_numpy(dtype=np.float64) for name in
                  ("trend_lower", "trend_upper", "yhat_lower", "yhat_upper"))
    else:
        digest.update(b"samples")
        arrays = (result[name] for name in ("trend", "yhat"))
    for array in arrays:
        digest.update(str(array.shape).encode("ascii"))
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def assert_uncertainty(model: Prophet, frame: pd.DataFrame, benchmark_case: dict[str, Any],
                       case_path: Path) -> dict[str, Any]:
    """Check finite dimensions, exact same-draw quantiles, and persisted public replay."""

    controls = benchmark_case["workload"]["uncertainty"]
    count = controls["samples"]
    if model.mcmc_samples > 0:
        # sample_posterior_predictive simulates ceil(samples / draws) futures for each draw.
        draws = len(model.params["k"])
        count = max(1, math.ceil(count / draws)) * draws
    length = len(frame)
    draws = run_uncertainty(model, frame, benchmark_case, "samples")
    intervals = run_uncertainty(model, frame, benchmark_case, "intervals")
    original = run_uncertainty(model, frame, benchmark_case)
    replay = run_uncertainty(model, frame, benchmark_case)
    reloaded = (run_uncertainty(model_from_json(model_to_json(model)), frame, benchmark_case)
                if persists_model(benchmark_case) else replay)
    if any(draws[key].shape != (length, count) or not np.isfinite(draws[key]).all()
           for key in ("trend", "yhat")) or len(intervals) != length:
        raise ValueError("Uncertainty returned incorrect or non-finite dimensions")
    lower = (1 - controls["intervalWidth"]) * 50
    upper = (1 + controls["intervalWidth"]) * 50
    for key in ("trend", "yhat"):
        for probability, column in ((lower, key + "_lower"), (upper, key + "_upper")):
            expected = np.percentile(draws[key], probability, axis=1)
            actual = intervals[column].to_numpy()
            if (not np.isfinite(actual).all() or
                    not np.allclose(actual, expected, rtol=0, atol=1e-8)):
                raise ValueError("Public interval quantiles differ from matching scalar draws")
        if (intervals[key + "_lower"] > intervals[key + "_upper"]).any():
            raise ValueError("Uncertainty interval bounds are reversed")
    if controls["output"] == "samples":
        if any(not np.array_equal(original[key], other[key]) for other in (replay, reloaded)
               for key in ("trend", "yhat")):
            raise ValueError("Seeded sample replay changed after model reload")
    else:
        for other in (replay, reloaded):
            if not original.equals(other):
                raise ValueError("Seeded interval replay changed after model reload")
    if persists_model(benchmark_case):
        verified = subprocess.run(
            [sys.executable, str(ADAPTER_PATH), "--verify-uncertainty", str(case_path)],
            input=json.dumps({"model": model_to_json(model), "expected": uncertainty_digest(original)}),
            text=True, capture_output=True, timeout=benchmark_case["timeoutSeconds"], check=False,
        )
        require_worker_acknowledgement(verified, "Fresh-process uncertainty replay")

    bounds = intervals[["trend_lower", "trend_upper", "yhat_lower", "yhat_upper"]].to_numpy(dtype=np.float64)
    return {"algorithm": "prophet-1.4.0-scalar-continuous-time", "output": controls["output"],
            "rows": length, "samples": count, "replay": "passed", "reduction": "passed", "finite": "passed",
            "intervals": [{"trendLower": float(row[0]), "trendUpper": float(row[1]),
                           "valueLower": float(row[2]), "valueUpper": float(row[3])} for row in bounds]}


def run_anomalies(training: pd.DataFrame, benchmark_case: dict[str, Any]) -> pd.Series:
    """Fit the history, predict it, and return the dates strictly outside their value interval.

    This is prophet-ruby's ``Prophet.anomalies`` written against Python's public API: Prophet has
    no anomaly method of its own, so the comparison is the application code a Python user writes.
    """

    controls = benchmark_case["workload"]["uncertainty"]
    model = fit_model(training, benchmark_case)
    model.uncertainty_samples = controls["samples"]
    model.interval_width = controls["intervalWidth"]
    np.random.seed(controls["seed"])
    forecast = model.predict(training, vectorized=False)
    actual = training["y"].to_numpy()
    outside = (actual < forecast["yhat_lower"].to_numpy()) | (actual > forecast["yhat_upper"].to_numpy())
    return forecast["ds"][outside]


def assert_anomalies(training: pd.DataFrame, frame: pd.DataFrame, benchmark_case: dict[str, Any],
                     intervals: list[dict[str, float]]) -> dict[str, Any]:
    """Check the flagged dates are exactly the rows outside this run's own value intervals."""

    dates = training["ds"]
    if (len(intervals) != len(training) or not dates.reset_index(drop=True).equals(frame["ds"].reset_index(drop=True))
            or not dates.is_monotonic_increasing or not dates.is_unique):
        raise ValueError("Anomaly cases require uniquely timestamped history rows in order")
    actual = training["y"].to_numpy(dtype=np.float64)
    expected = [index for index, bounds in enumerate(intervals)
                if actual[index] < bounds["valueLower"] or actual[index] > bounds["valueUpper"]]
    positions = {date: index for index, date in enumerate(dates)}
    flagged = [positions.get(date) for date in run_anomalies(training, benchmark_case)]
    if flagged != expected:
        raise ValueError("Anomaly flags differ from strict exceedance of the run's own value intervals")
    return {"rows": len(training), "ownIntervals": "passed",
            "flagged": [{"index": index, "timestamp": int(pd.Timestamp(dates.iloc[index]).value // 1_000_000),
                         "actual": float(actual[index])} for index in expected]}


def correctness_projection(
    benchmark_case: dict[str, Any], case_path: Path, dataset: dict[str, Any], run: int
) -> dict[str, Any]:
    """Produce untimed public correctness evidence for one independent run."""

    training, prediction_frame = prepare_input(dataset)
    init = base_warm_start(training, benchmark_case)
    model = setup_model(training, benchmark_case, init)
    _, projections = forecast_projection(model, prediction_frame)
    metadata = metadata_projection(model, benchmark_case)
    assert_forecasts(benchmark_case, dataset, projections, model)
    assert_fixed_equation(benchmark_case, projections)
    assert_metadata(benchmark_case, metadata, len(training))
    if persists_model(benchmark_case):
        verified = subprocess.run(
            [sys.executable, str(ADAPTER_PATH), "--verify-restored", str(case_path)],
            input=json.dumps({
                "model": model_to_json(model),
                "forecasts": projections,
                "tolerance": benchmark_case["correctnessTolerances"]["persistence"]["absolute"],
            }),
            text=True,
            capture_output=True,
            timeout=benchmark_case["timeoutSeconds"],
            check=False,
        )
        require_worker_acknowledgement(verified, "Fresh-process restoration")

    uncertainty = benchmark_case["workload"].get("uncertainty")
    uncertainty_evidence = (assert_uncertainty(model, prediction_frame, benchmark_case, case_path)
                            if uncertainty is not None else None)
    anomaly_evidence = (assert_anomalies(training, prediction_frame, benchmark_case,
                                         uncertainty_evidence["intervals"])
                        if uncertainty_evidence is not None
                        and benchmark_case["workload"].get("anomalies") is not None else None)
    result: dict[str, Any] = {
        "caseId": benchmark_case["id"],
        "run": run,
        "status": "locally-passed",
        **metadata,
        "forecasts": projections,
        "serializedModelBytes": len(model_to_json(model).encode("utf-8")),
        **({"countryHolidays": country_projection(model, prediction_frame, benchmark_case, projections)}
           if model.country_holidays is not None else {}),
        **({"persistenceMaximumAbsoluteError": persistence_maximum_error(
            model, prediction_frame, projections
        )} if persists_model(benchmark_case) else {}),
        **({"uncertainty": uncertainty_evidence} if uncertainty_evidence is not None else {}),
        **({"anomalies": anomaly_evidence} if anomaly_evidence is not None else {}),
        **({"warmStart": warm_start_evidence(benchmark_case, init)} if init is not None else {}),
    }
    sigma = model.params.get("sigma_obs")
    if benchmark_case["workload"].get("mcmc") is not None:
        result.update(posterior_evidence(model))
    elif benchmark_case["workload"]["kind"] in ("linear-map", "map"):
        if sigma is None or model.y_scale is None:
            raise ValueError("Prophet MAP fit omitted its noise scale")
        result["noiseScale"] = float(np.asarray(sigma).reshape(-1)[0] * model.y_scale)
        stan_fit = model.stan_fit
        optimized = None if stan_fit is None else stan_fit.optimized_params_dict
        objective = None if optimized is None else optimized.get("lp__")
        if objective is None:
            # Prophet's exact-constant shortcut intentionally never invokes CmdStan.
            # Record verified shortcut noise, not a fabricated optimizer objective.
            shortcut = (model.growth in ("linear", "flat")
                        and model.history["y"].min() == model.history["y"].max()
                        and all(np.isfinite(value).all() for value in model.params.values()))
            normalized_noise = float(np.asarray(sigma).reshape(-1)[0])
            if not shortcut or normalized_noise != 1e-9:
                raise ValueError("Prophet MAP fit omitted optimizer or constant-shortcut evidence")
            result["fitQuality"] = [{"name": "constant-target-shortcut-noise", "value": normalized_noise}]
        else:
            if not math.isfinite(float(objective)):
                raise ValueError("Prophet MAP fit did not retain a finite optimizer objective")
            result["fitQuality"] = [{"name": "cmdstan-lp", "value": float(objective)}]
            if model.growth in ("linear", "logistic") and benchmark_case.get("optimizerQuality") is not None:
                evidence = (linear_optimizer_evidence(model) if model.growth == "linear"
                            else map_optimizer_evidence(model))
                result["fitQuality"].extend([
                    {"name": "objective", "value": evidence["objective"]},
                    {"name": "stationarity-residual", "value": evidence["stationarityResidual"]},
                    {"name": "normalized-noise", "value": float(np.asarray(sigma).reshape(-1)[0])},
                ])
    return result


def posterior_evidence(model: Prophet) -> dict[str, Any]:
    """Posterior-mean noise scale, draw count and CmdStan's sampler diagnostics."""

    fit = model.stan_fit
    if fit is None or model.y_scale is None:
        raise ValueError("Prophet MCMC fit omitted its sampler output")
    sigma = np.asarray(model.params["sigma_obs"], dtype=np.float64).reshape(-1)
    # R-hat over the sampled parameters; Prophet's model also saves its trend and lp__.
    summary = fit.summary()
    sampled = [name for name in summary.index if name != "lp__" and not name.startswith("trend[")]
    max_rhat = float(summary.loc[sampled, "R_hat"].max())
    if not math.isfinite(max_rhat):
        raise ValueError("CmdStan reported an undefined R-hat")
    return {
        "noiseScale": float(sigma.mean() * model.y_scale),
        "fitQuality": [
            {"name": "posterior-draws", "value": len(sigma)},
            {"name": "divergences", "value": int(np.sum(fit.divergences))},
            {"name": "normalized-noise", "value": float(sigma.mean())},
            {"name": "max-rhat", "value": max_rhat},
        ],
    }


def measure(
    benchmark_case: dict[str, Any], operation: Callable[[], Any]
) -> list[int]:
    """Warm and measure one operation with a monotonic nanosecond clock."""

    global MEASUREMENT_SINK
    for _ in range(benchmark_case["warmupIterations"]):
        MEASUREMENT_SINK = operation()
    samples: list[int] = []
    for _ in range(benchmark_case["measuredIterations"]):
        started = time.perf_counter_ns()
        value = operation()
        ended = time.perf_counter_ns()
        MEASUREMENT_SINK = value
        samples.append(ended - started)
    return samples


def process_samples(
    benchmark_case: dict[str, Any], case_path: Path, mode: str, serialized_model: str | None = None
) -> list[int]:
    """Measure fresh Python startup through cold or restored prediction output."""

    samples: list[int] = []
    for _ in range(benchmark_case["measuredIterations"]):
        started = time.perf_counter_ns()
        child = subprocess.run(
            [sys.executable, str(ADAPTER_PATH), mode, str(case_path)],
            input=serialized_model,
            capture_output=True,
            text=True,
            timeout=benchmark_case["timeoutSeconds"],
            check=False,
            env=os.environ,
        )
        ended = time.perf_counter_ns()
        require_worker_acknowledgement(child, f"Prophet {mode} worker")
        samples.append(ended - started)
    return samples


def measurement_for_phase(
    benchmark_case: dict[str, Any],
    case_path: Path,
    dataset: dict[str, Any],
    run: int,
    phase: str,
) -> dict[str, Any]:
    """Collect one phase's raw samples after untimed correctness."""

    if benchmark_case["workload"]["kind"] == "evaluation":
        if phase == "cold-first-evaluation":
            samples = process_samples(benchmark_case, case_path, "--cold-evaluation")
        else:
            operation = evaluation_work.prepare_operation(
                benchmark_case, dataset, phase, configure_model, fit_model, records_frame)
            samples = measure(benchmark_case, operation)
        comparison = benchmark_case["workload"]["comparison"]
        return {
            "caseId": benchmark_case["id"], "implementation": "python-prophet",
            "phase": phase, "comparison": comparison["kind"], "evidenceId": comparison["evidenceId"],
            "run": run, "samplesNanoseconds": samples, "correctness": "locally-passed",
            "peakRssBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }

    training, prediction_frame = prepare_input(dataset)
    init = base_warm_start(training, benchmark_case)
    model = setup_model(training, benchmark_case, init)
    serialized = model_to_json(model)
    if phase == "adapter-input-conversion":
        samples = measure(benchmark_case, lambda: prepare_input(dataset))
    elif phase == "warm-fit":
        samples = measure(benchmark_case, lambda: fit_model(training, benchmark_case))
    elif phase == "warm-predict":
        samples = measure(benchmark_case, lambda: model.predict(prediction_frame))
    elif phase == "warm-fit-predict":
        def fit_predict() -> pd.DataFrame:
            fitted = fit_model(training, benchmark_case)
            return fitted.predict(prediction_frame)
        samples = measure(benchmark_case, fit_predict)
    elif phase == "warm-fit-predict-with-conversion":
        def convert_fit_predict() -> pd.DataFrame:
            converted_training, converted_prediction = prepare_input(dataset)
            fitted = fit_model(converted_training, benchmark_case)
            return fitted.predict(converted_prediction)
        samples = measure(benchmark_case, convert_fit_predict)
    elif phase == "cold-first-forecast":
        samples = process_samples(benchmark_case, case_path, "--cold")
    elif phase == "model-json-encode":
        samples = measure(benchmark_case, lambda: model_to_json(model))
    elif phase == "model-json-decode":
        samples = measure(benchmark_case, lambda: model_from_json(serialized))
    elif phase == "fresh-process-restored-predict":
        samples = process_samples(benchmark_case, case_path, "--restored", serialized)
    elif phase == "uncertainty-input-conversion":
        samples = measure(benchmark_case, lambda: prepare_input(dataset))
    elif phase == "warm-uncertainty":
        samples = measure(benchmark_case, lambda: run_uncertainty(model, prediction_frame, benchmark_case))
    elif phase == "cold-first-uncertainty":
        samples = process_samples(benchmark_case, case_path, "--cold-uncertainty")
    elif phase == "fresh-process-restored-uncertainty":
        samples = process_samples(benchmark_case, case_path, "--restored-uncertainty", serialized)
    elif phase == "warm-anomalies":
        samples = measure(benchmark_case, lambda: run_anomalies(training, benchmark_case))
    elif phase == "warm-start-fit":
        if init is None:
            raise ValueError(f"Case {benchmark_case['id']} declares no warm start")
        samples = measure(benchmark_case, lambda: fit_model(training, benchmark_case, init))
    else:
        raise ValueError(f"Unsupported benchmark phase: {phase}")
    comparison = benchmark_case["workload"]["comparison"]
    return {
        "caseId": benchmark_case["id"],
        "implementation": "python-prophet",
        "phase": phase,
        **({"peakRssBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
           if phase == "warm-uncertainty" or benchmark_case.get("calendarSnapshot") is not None else {}),
        "comparison": ("scalar-process-different-public-work"
                       if benchmark_case["workload"].get("uncertainty") is not None
                       and benchmark_case["workload"].get("mcmc") is None
                       else comparison["kind"]),
        "evidenceId": comparison["evidenceId"],
        "run": run,
        "samplesNanoseconds": samples,
        "correctness": "locally-passed",
    }


def run_worker(case_path: Path, run: int, stage: str = "all") -> dict[str, Any]:
    """Run correctness, timing, or both in one independent process."""

    benchmark_case = read_json(case_path)
    dataset = load_dataset(benchmark_case)
    result: dict[str, Any] = {"measurements": []}
    if stage != "timing":
        result["correctness"] = (evaluation_work.correctness(benchmark_case, dataset, configure_model, fit_model, records_frame, run)
                                 if benchmark_case["workload"]["kind"] == "evaluation"
                                 else correctness_projection(benchmark_case, case_path, dataset, run))
    if stage != "correctness":
        result["measurements"] = [
            measurement_for_phase(benchmark_case, case_path, dataset, run, phase)
            for phase in benchmark_case["phases"]
        ]
    return result


def run_cold_worker(case_path: Path, uncertainty: bool = False) -> None:
    """Execute cold conversion, fit, prediction, and protocol output."""

    benchmark_case = read_json(case_path)
    dataset = load_dataset(benchmark_case)
    training, prediction_frame = prepare_input(dataset)
    model = fit_model(training, benchmark_case)
    if uncertainty:
        result = run_uncertainty(model, prediction_frame, benchmark_case)
        length = len(result) if isinstance(result, pd.DataFrame) else result["trend"].shape[0]
    else:
        length = len(model.predict(prediction_frame))
    if length != len(prediction_frame):
        raise ValueError("Cold Prophet output omitted rows")
    print(f'{PROTOCOL_PREFIX}{{"status":"passed"}}')


def run_restored_worker(case_path: Path, verify: bool = False, uncertainty: bool = False, verify_uncertainty: bool = False) -> None:
    """Decode a persisted model and predict in a fresh process without fitting."""

    benchmark_case = read_json(case_path)
    dataset = load_dataset(benchmark_case)
    serialized = sys.stdin.read()
    verification = json.loads(serialized) if (verify or verify_uncertainty) else None
    model = model_from_json(verification["model"] if verification is not None else serialized)
    _, prediction_frame = prepare_input(dataset)
    if verify:
        _, projections = forecast_projection(model, prediction_frame)
        if len(projections) != len(prediction_frame):
            raise ValueError("Restored Prophet forecast omitted rows")
        if maximum_projection_difference(verification["forecasts"], projections) > verification["tolerance"]:
            raise ValueError("Fresh-process restored forecasts differ from the fitted model")
    else:
        result = (run_uncertainty(model, prediction_frame, benchmark_case) if uncertainty
                  else model.predict(prediction_frame))
        length = len(result) if isinstance(result, pd.DataFrame) else result["trend"].shape[0]
        if length != len(prediction_frame):
            raise ValueError("Restored Prophet output omitted rows")
        if verify_uncertainty and uncertainty_digest(result) != verification["expected"]:
            raise ValueError("Fresh-process uncertainty replay differs from the fitted model")
    print(f'{PROTOCOL_PREFIX}{{"status":"passed"}}')


def sha256_file(path: Path) -> str:
    """Hash one provenance artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_resource(path: Path) -> str:
    """Read one container resource value when available."""

    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return "unavailable"


def collect_environment() -> dict[str, Any]:
    """Collect Python, Prophet, backend, container, and lock provenance."""

    model_binary = Path(prophet.__file__).resolve().parent / "stan_model" / "prophet_model.bin"
    lock_path = BENCHMARK_ROOT / "tools" / "runtime" / "python" / "uv.lock"
    versions = [
        {"name": name, "value": importlib.metadata.version(name)}
        for name in ("cmdstanpy", "holidays", "numpy", "pandas", "prophet")
    ]
    return {
        "runtime": "python",
        "runtimeVersion": platform.python_version(),
        "operatingSystem": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "processor": platform.processor() or "unavailable",
        "containerPlatform": os.environ.get("BENCHMARK_CONTAINER_PLATFORM", "unavailable"),
        "versions": versions,
        "artifactHashes": [
            {"name": "benchmark/tools/runtime/python/uv.lock", "value": sha256_file(lock_path)},
            {"name": "prophet/stan_model/prophet_model.bin", "value": sha256_file(model_binary)},
        ],
        "numericalThreads": [
            {"name": name, "value": os.environ.get(name, "unset")}
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        ],
        "resources": [
            {"name": "input-numeric-dtype", "value": "float64"},
            {"name": "logical-cpu-count", "value": str(os.cpu_count() or "unavailable")},
            # The default pool sizes cross_validation's parallel modes get: Prophet constructs both
            # executors without max_workers.
            {"name": "cross-validation-thread-workers", "value": str(min(32, (os.cpu_count() or 1) + 4))},
            {"name": "cross-validation-process-workers", "value": str(os.cpu_count() or 1)},
            {
                "name": "runtime-total-memory-bytes",
                "value": str(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")),
            },
            {"name": "cgroup-memory-max", "value": read_resource(Path("/sys/fs/cgroup/memory.max"))},
            {"name": "collection-method", "value": "python-os and cgroup-v2"},
        ],
        "memoryMeasurement": (
            "warm-uncertainty/evaluation/country lifecycle: worker high-water RSS via resource.RUSAGE_SELF.ru_maxrss "
            "(Linux KiB); includes imports and previous operations; excludes CmdStan fit child "
            "and cold subprocesses; heap-only peaks unavailable"
        ),
    }


def parse_worker_output(stdout: str) -> dict[str, Any]:
    """Parse the worker's single prefixed protocol line."""

    lines = [line for line in stdout.splitlines() if line.startswith(PROTOCOL_PREFIX)]
    if len(lines) != 1:
        raise ValueError("Prophet worker must emit exactly one result protocol line")
    value = json.loads(lines[0][len(PROTOCOL_PREFIX):])
    if not isinstance(value, dict):
        raise ValueError("Prophet worker protocol must be an object")
    return value


def require_worker_acknowledgement(worker: subprocess.CompletedProcess[str], operation: str) -> None:
    if worker.returncode != 0:
        raise WorkerFailure(f"{operation} failed: {(worker.stderr or worker.stdout).strip()[:4000]}")
    try:
        if parse_worker_output(worker.stdout) == {"status": "passed"}:
            return
    except ValueError as error:
        raise WorkerFailure(f"{operation} returned an invalid acknowledgement") from error
    raise WorkerFailure(f"{operation} did not acknowledge success")


def run_case_process(case_path: Path, run: int, stage: str, timeout: int) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(ADAPTER_PATH), "--worker", str(case_path), str(run), stage]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True) as worker:
        try:
            stdout, stderr = worker.communicate(timeout=timeout)
            return subprocess.CompletedProcess(command, worker.returncode, stdout, stderr)
        finally:
            kill_case_group(worker.pid)
            worker.wait()
            reap_case_group(worker.pid)


def run_coordinator() -> None:
    """Run the selected correctness or timing stage and save raw output."""

    adopt_orphans()
    stage = os.environ.get("BENCHMARK_STAGE", "all")
    if stage not in ("all", "correctness", "timing"):
        raise ValueError(f"Unsupported benchmark stage: {stage}")
    output_path = Path(os.environ.get("BENCHMARK_OUTPUT_PATH", DEFAULT_OUTPUT_PATH))
    previous: dict[str, Any] | None = None
    eligible_ids: set[str] | None = None
    if stage == "timing":
        previous = read_json(output_path)
        eligibility_path = os.environ.get("BENCHMARK_ELIGIBILITY_PATH")
        if eligibility_path is None:
            raise ValueError("BENCHMARK_ELIGIBILITY_PATH is required for timing")
        eligibility = read_json(Path(eligibility_path))
        eligible_ids = set(eligibility["caseIds"])
    selected = select_cases(load_cases())
    cases = (
        selected
        if eligible_ids is None
        else [(index, case) for index, case in selected if case["id"] in eligible_ids]
    )
    measurements: list[dict[str, Any]] = []
    correctness: list[dict[str, Any]] = (
        [] if previous is None else list(previous["correctness"])
    )
    failures: list[dict[str, Any]] = (
        [] if previous is None else list(previous["failures"])
    )
    case_directory = Path(os.environ.get("BENCHMARK_CASE_DIRECTORY", "/results/case-inputs"))
    for index, benchmark_case in cases:
        case_path = case_directory / f"{index}.json"
        for run in range(benchmark_case["independentRuns"]):
            try:
                worker = run_case_process(case_path, run, stage, benchmark_case["timeoutSeconds"])
            except subprocess.TimeoutExpired:
                failures.append(
                    {
                        "caseId": benchmark_case["id"],
                        "implementation": "python-prophet",
                        "run": run,
                        "stage": "timeout",
                        "message": f"Worker exceeded {benchmark_case['timeoutSeconds']} seconds",
                    }
                )
                continue
            if worker.returncode != 0:
                failures.append(
                    {
                        "caseId": benchmark_case["id"],
                        "implementation": "python-prophet",
                        "run": run,
                        "stage": "correctness" if stage == "correctness" else "runtime",
                        "message": (worker.stderr or worker.stdout or "Worker failed").strip()[:4000],
                    }
                )
                continue
            try:
                output = parse_worker_output(worker.stdout)
                samples = output["measurements"]
                projection = None if stage == "timing" else output["correctness"]
                if not isinstance(samples, list) or (stage != "timing" and not isinstance(projection, dict)):
                    raise ValueError("Malformed case worker result")
                measurements.extend(samples)
                if projection is not None:
                    correctness.append(projection)
            except (KeyError, TypeError, ValueError) as error:
                failures.append(
                    {
                        "caseId": benchmark_case["id"],
                        "implementation": "python-prophet",
                        "run": run,
                        "stage": "runtime",
                        "message": str(error),
                    }
                )
    result = {
        "schemaVersion": 1,
        "implementation": "python-prophet",
        "generatedAt": pd.Timestamp.now(tz="UTC").isoformat().replace("+00:00", "Z"),
        "environment": collect_environment(),
        "measurements": measurements,
        "failures": failures,
        "correctness": correctness,
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Dispatch coordinator and worker modes."""

    mode = sys.argv[1] if len(sys.argv) > 1 else "--coordinator"
    if mode == "--worker":
        if len(sys.argv) not in (4, 5):
            raise ValueError("Worker requires case path, run index, and optional stage")
        stage = sys.argv[4] if len(sys.argv) == 5 else "all"
        if stage not in ("all", "correctness", "timing"):
            raise ValueError(f"Unsupported benchmark stage: {stage}")
        print(
            f"{PROTOCOL_PREFIX}"
            f"{json.dumps(run_worker(Path(sys.argv[2]), int(sys.argv[3]), stage), allow_nan=False)}"
        )
    elif mode == "--cold-evaluation":
        benchmark_case = read_json(Path(sys.argv[2]))
        dataset = load_dataset(benchmark_case)
        evaluation_work.operation(benchmark_case, dataset, "evaluation-point", configure_model, fit_model, records_frame)
        print(f'{PROTOCOL_PREFIX}{{"status":"passed"}}')
    elif mode in ("--cold", "--cold-uncertainty"):
        if len(sys.argv) != 3:
            raise ValueError("Cold worker requires case path")
        run_cold_worker(Path(sys.argv[2]), uncertainty=mode == "--cold-uncertainty")
    elif mode in ("--restored", "--verify-restored", "--restored-uncertainty", "--verify-uncertainty"):
        if len(sys.argv) != 3:
            raise ValueError("Restored worker requires case path")
        run_restored_worker(Path(sys.argv[2]), verify=mode == "--verify-restored",
                            uncertainty=mode in ("--restored-uncertainty", "--verify-uncertainty"),
                            verify_uncertainty=mode == "--verify-uncertainty")
    else:
        run_coordinator()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - CLI boundary renders expected worker failures.
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise
