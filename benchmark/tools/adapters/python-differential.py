#!/usr/bin/env python3
"""Fit and predict generated differential cases with pinned Python Prophet 1.4.0."""

from __future__ import annotations

import ctypes
import json
import logging
import math
import multiprocessing
import os
import runpy
import signal
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, TextIO

import numpy as np
from cmdstanpy.model import CmdStanModel
import prophet.models

ADAPTERS = Path(__file__).resolve().parent
sys.path.insert(0, str(ADAPTERS))
# Reuse the benchmark adapter's configuration, fitting and projection without running its main.
adapter = runpy.run_path(str(ADAPTERS / "python-prophet.py"))

RUN_DIRECTORY = Path(os.environ.get("DIFFERENTIAL_RUN_DIRECTORY", "/results"))
OUTPUT_PATH = RUN_DIRECTORY / "python-prophet.jsonl"
PERTURBATION_REQUESTS_PATH = RUN_DIRECTORY / "perturbation-requests.json"
PERTURBATIONS_OUTPUT_PATH = RUN_DIRECTORY / "python-perturbations.jsonl"
CASE_TIMEOUT_SECONDS = int(os.environ.get("DIFFERENTIAL_CASE_TIMEOUT_SECONDS", "300"))
MAXIMUM_MESSAGE_LENGTH = 500


class CaseTimeout(Exception):
    """Raised when one case exceeds its wall-clock budget."""


class WorkerFailure(Exception):
    """A case worker or its optimizer did not exit normally."""


def adopt_orphans() -> None:
    """Let the Linux parent reap CmdStan if its case worker is killed."""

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
    # After the worker is reaped, any remaining children in its group belong to this parent.
    while True:
        try:
            os.waitpid(-group, 0)
        except ChildProcessError:
            return


def failure(stage: str, error: BaseException) -> dict[str, Any]:
    """Record the exception type and a bounded message."""

    return {
        "status": "failed",
        "stage": stage,
        "error": type(error).__name__,
        "message": str(error)[:MAXIMUM_MESSAGE_LENGTH],
    }


def run_case(differential_case: dict[str, Any]) -> dict[str, Any]:
    """Fit and predict one case through Prophet's public API."""

    dataset = differential_case["dataset"]
    try:
        training = adapter["records_frame"](dataset["observations"], include_value=True)
        future = adapter["records_frame"](dataset["predictionRows"], include_value=False)
        model = adapter["fit_model"](training, differential_case)
    except Exception as error:  # noqa: BLE001 - every failure is a recorded outcome
        return failure("fit", error)
    try:
        _, forecasts = adapter["forecast_projection"](model, future)
    except Exception as error:  # noqa: BLE001
        return failure("predict", error)

    sigma = float(np.asarray(model.params["sigma_obs"]).reshape(-1)[0])
    return {"status": "fitted", "forecasts": forecasts, "noiseScale": sigma * float(model.y_scale)}


def one_ulp(value: float, direction: str) -> float:
    """The adjacent float64 above or below `value`."""

    return float(np.nextafter(value, math.inf if direction == "up" else -math.inf))


def perturb(perturbation: str, stan_init: dict[str, Any],
            stan_data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Move Prophet's initial `m` or its scaled targets by one ulp; copy everything else."""

    target, direction = perturbation.rsplit("-", 1)
    if direction not in ("up", "down"):
        raise ValueError(f"Unknown perturbation {perturbation}")
    initial = dict(stan_init)
    data = dict(stan_data)
    if target == "m":
        initial["m"] = one_ulp(initial["m"], direction)
        return initial, data
    y = np.asarray(data["y"], dtype=np.float64).copy()
    rows = {"first-y": [0], "last-y": [len(y) - 1], "all-y": range(len(y))}[target]
    for row in rows:
        y[row] = one_ulp(y[row], direction)
    data["y"] = y
    return initial, data


@contextmanager
def perturbed_oracle(perturbation: str) -> Iterator[None]:
    """Perturb what Prophet hands its unchanged CmdStan backend, keeping every control."""

    backend = prophet.models.CmdStanPyBackend
    original = backend.fit

    def fit(self: Any, stan_init: dict[str, Any], stan_data: dict[str, Any], **kwargs: Any) -> Any:
        return original(self, *perturb(perturbation, stan_init, stan_data), **kwargs)

    backend.fit = fit
    try:
        yield
    finally:
        backend.fit = original


def case_worker(differential_case: dict[str, Any], output: TextIO) -> None:
    """Fit in a separate process group and emit one complete outcome."""

    os.setpgid(0, 0)

    # CmdStanPy's optimize() flattens all nonzero exit codes into RuntimeError,
    # which would also let Prophet retry a signaled L-BFGS run with Newton.
    original = CmdStanModel._run_cmdstan

    def run_cmdstan(self: CmdStanModel, runset: Any, idx: int, *args: Any, **kwargs: Any) -> None:
        original(self, runset, idx, *args, **kwargs)
        returncode = runset._retcode(idx)
        if returncode < 0:
            raise WorkerFailure(f"CmdStan terminated by signal {-returncode}")

    CmdStanModel._run_cmdstan = run_cmdstan

    outcome = run_case(differential_case)
    try:
        encoded = json.dumps(outcome, allow_nan=False)
    except ValueError:
        encoded = json.dumps(failure("predict", ValueError("Prophet returned a non-finite forecast")))
    output.write(encoded)
    output.flush()


def timed_line(differential_case: dict[str, Any], fields: dict[str, Any]) -> tuple[str, str]:
    """Enforce a wall-clock deadline from outside the fitting process."""

    started = time.perf_counter()
    with TemporaryFile(mode="w+", encoding="utf-8") as output:
        worker = multiprocessing.get_context("fork").Process(
            target=case_worker, args=(differential_case, output))
        worker.start()
        group = worker.pid
        completed = False
        try:
            # Set the group from both sides so it exists even if the deadline expires
            # before the child reaches its first instruction.
            os.setpgid(group, group)
            remaining = max(0, CASE_TIMEOUT_SECONDS - (time.perf_counter() - started))
            completed = bool(wait([worker.sentinel], timeout=remaining))
            if not completed:
                outcome = failure("unknown", CaseTimeout(f"Case exceeded {CASE_TIMEOUT_SECONDS} seconds"))
            else:
                worker.join()
                if worker.exitcode != 0:
                    outcome = failure("unknown", WorkerFailure(f"Case worker exited with code {worker.exitcode}"))
                else:
                    output.seek(0)
                    try:
                        outcome = json.load(output)
                    except ValueError:
                        outcome = failure("unknown", WorkerFailure("Case worker returned no valid outcome"))
        finally:
            if not completed or worker.exitcode != 0:
                kill_case_group(group)
                worker.join()
                reap_case_group(group)
            worker.close()

    seconds = time.perf_counter() - started
    line = json.dumps({"caseId": differential_case["id"], **fields, **outcome,
                       "seconds": seconds}, allow_nan=False)
    return line, f"{outcome['status']} {seconds:.2f}s"


def main() -> None:
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    if CASE_TIMEOUT_SECONDS <= 0:
        raise ValueError("Differential case timeout must be positive")
    adopt_orphans()

    with (RUN_DIRECTORY / "cases.json").open(encoding="utf-8") as handle:
        cases = json.load(handle)

    if sys.argv[1:] == ["--perturbations"]:
        with PERTURBATION_REQUESTS_PATH.open(encoding="utf-8") as handle:
            requests = json.load(handle)
        requested = [case for case in cases if case["id"] in set(requests["caseIds"])]
        output_path = PERTURBATIONS_OUTPUT_PATH
        runs = [(case, perturbation) for case in requested
                for perturbation in requests["perturbations"]]
    else:
        output_path = OUTPUT_PATH
        runs = [(case, None) for case in cases]

    # One JSON line per run, appended as it finishes, so a crash keeps every completed outcome.
    with output_path.open("w", encoding="utf-8") as output:
        for index, (differential_case, perturbation) in enumerate(runs):
            if perturbation is None:
                line, status = timed_line(differential_case, {})
            else:
                with perturbed_oracle(perturbation):
                    line, status = timed_line(differential_case, {"perturbation": perturbation})
            output.write(line + "\n")
            output.flush()
            label = differential_case["id"] if perturbation is None else \
                f"{differential_case['id']} {perturbation}"
            print(f"python {index + 1}/{len(runs)} {label} {status}", flush=True)


if __name__ == "__main__":
    main()
