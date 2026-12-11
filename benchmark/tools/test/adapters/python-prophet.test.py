"""Real pinned-Python tests for the benchmark's numeric input mapping."""

import copy
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from prophet.diagnostics import performance_metrics

BENCHMARK_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BENCHMARK_ROOT / "tools" / "adapters"))
adapter = runpy.run_path(str(BENCHMARK_ROOT / "tools" / "adapters" / "python-prophet.py"))


class PythonProphetInputTest(unittest.TestCase):
    def test_numeric_columns_are_float64_without_changing_values_masks_or_order(self):
        rows = [
            {"timestamp": timestamp, "value": value, "capacity": 60, "floor": -5,
             "regressors": {"promotion": promotion}, "conditions": {"active": active}}
            for timestamp, value, promotion, active in [
                ("2024-01-02T00:00:00.000Z", 35, 0, False),
                ("2024-01-01T00:00:00.000Z", 36.25, 1, True),
                ("2024-01-01T00:00:00.000Z", 35, 0, False),
            ]
        ]
        original = copy.deepcopy(rows)
        frame = adapter["records_frame"](rows, include_value=True)

        for column, values in {
            "y": [35, 36.25, 35], "cap": [60, 60, 60],
            "floor": [-5, -5, -5], "promotion": [0, 1, 0],
        }.items():
            self.assertEqual(frame[column].dtype, np.dtype("float64"))
            self.assertEqual(frame[column].tolist(), values)

        self.assertEqual(frame["active"].dtype, np.dtype("bool"))
        self.assertEqual(frame["active"].tolist(), [False, True, False])
        self.assertEqual(frame["ds"].dt.strftime("%Y-%m-%d").tolist(),
                         ["2024-01-02", "2024-01-01", "2024-01-01"])
        self.assertIsNone(frame["ds"].dt.tz)
        self.assertEqual(rows, original)

        prediction = adapter["records_frame"](rows, include_value=False)
        self.assertNotIn("y", prediction.columns)
        self.assertEqual(prediction["floor"].dtype, np.dtype("float64"))
        self.assertEqual(prediction["active"].dtype, np.dtype("bool"))

    def test_empty_frames_keep_float_targets_only_when_requested(self):
        training = adapter["records_frame"]([], include_value=True)
        prediction = adapter["records_frame"]([], include_value=False)

        self.assertTrue(training.empty)
        self.assertEqual(training["y"].dtype, np.dtype("float64"))
        self.assertTrue(prediction.empty)
        self.assertNotIn("y", prediction.columns)

    def test_integer_constant_fits_predicts_and_roundtrips_in_both_scaling_modes(self):
        path = BENCHMARK_ROOT / "inputs" / "v1" / "flat-constant.json"
        contents = path.read_bytes()
        dataset = json.loads(contents)
        original = copy.deepcopy(dataset)
        self.assertTrue(all(type(row["value"]) is int for row in dataset["observations"]))

        training, future = adapter["prepare_input"](dataset)

        for scaling in ("absmax", "minmax"):
            with self.subTest(scaling=scaling):
                case = {
                    "id": f"flat-constant-{scaling}",
                    "workload": {
                        "kind": "map",
                        "configuration": {
                            "growth": "flat", "scaling": scaling,
                            "changepoints": {"mode": "explicit", "timestamps": []},
                            "changepointPriorScale": 0.05,
                            "seasonalities": [], "events": [], "regressors": [],
                        },
                        "pythonOptimizer": {
                            "algorithm": "LBFGS", "maxIterations": 10_000,
                            "newtonFallback": False,
                        },
                    },
                }
                model = adapter["fit_model"](training, case)
                encoded = adapter["model_to_json"](model)
                restored = adapter["model_from_json"](encoded)

                self.assertEqual(model.scaling, scaling)
                self.assertEqual(restored.scaling, scaling)
                self.assertEqual(model.y_min, 35.0 if scaling == "minmax" else 0.0)
                self.assertEqual(model.y_scale, 1.0 if scaling == "minmax" else 35.0)
                np.testing.assert_array_equal(model.predict(future)["yhat"], 35.0)
                np.testing.assert_array_equal(restored.predict(future)["yhat"], 35.0)
                self.assertEqual(adapter["model_to_json"](model), encoded)

        self.assertEqual(dataset, original)
        self.assertEqual(path.read_bytes(), contents)

    def flat_case(self, changepoints, prior_scale):
        return {
            "id": "flat-changepoints",
            "workload": {
                "kind": "map",
                "configuration": {
                    "growth": "flat", "scaling": "minmax",
                    "changepoints": changepoints,
                    "changepointPriorScale": prior_scale,
                    "seasonalities": [], "events": [], "regressors": [],
                },
                "pythonOptimizer": {
                    "algorithm": "Auto", "maxIterations": 10_000,
                    "newtonFallback": True, "sigFigs": 12,
                },
            },
        }

    def test_flat_default_grid_matches_prophet_defaults_and_automatic_newton(self):
        path = BENCHMARK_ROOT / "inputs" / "v1" / "flat-level.json"
        training, _ = adapter["prepare_input"](json.loads(path.read_bytes()))
        default_grid = {"mode": "auto", "count": 25, "range": 0.8}
        model = adapter["fit_model"](training, self.flat_case(default_grid, 0.05))
        direct = adapter["Prophet"](growth="flat")

        for field in ("n_changepoints", "changepoint_range", "changepoint_prior_scale"):
            self.assertEqual(getattr(model, field), getattr(direct, field))
        self.assertEqual(len(model.changepoints), 25)
        self.assertEqual(np.asarray(model.params["delta"]).shape, (1, 25))
        self.assertIn("algorithm=newton", model.stan_fit.runset.cmd(0))

    def test_flat_passes_explicit_changepoints_and_prior_to_prophet(self):
        path = BENCHMARK_ROOT / "inputs" / "v1" / "flat-level.json"
        training, _ = adapter["prepare_input"](json.loads(path.read_bytes()))
        empty = {"mode": "explicit", "timestamps": []}
        model = adapter["fit_model"](training, self.flat_case(empty, 0.5))

        # Prophet keeps one zero-time dummy delta when no changepoints are requested.
        self.assertEqual(model.changepoint_prior_scale, 0.5)
        self.assertEqual(np.asarray(model.params["delta"]).shape, (1, 1))


class PythonLogisticReferenceTest(unittest.TestCase):
    def case(self, count=96, empty=False, defaults=False, prior_scale=0.05):
        return {
            "id": "logistic-reference-test",
            "workload": {
                "kind": "map",
                **({"fitRequest": "growth-only"} if defaults else {}),
                "configuration": {
                    "growth": "logistic", "scaling": "absmax",
                    "changepoints": {"mode": "explicit", "timestamps": [] if empty
                                     else ["2020-02-08T00:00:00.000Z"]},
                    "changepointPriorScale": prior_scale,
                    "seasonalities": [], "events": [], "regressors": [],
                },
                "pythonOptimizer": {
                    "algorithm": "Auto", "maxIterations": 10_000,
                    "newtonFallback": True, "sigFigs": 12,
                },
            },
        }

    def dataset(self, count):
        path = BENCHMARK_ROOT / "inputs" / "v2" / f"logistic-basic-{count}.json"
        return adapter["prepare_input"](json.loads(path.read_bytes()))

    def test_growth_only_does_not_disable_builtin_seasonalities(self):
        model = adapter["configure_model"](self.case(defaults=True))
        direct = adapter["Prophet"](growth="logistic", uncertainty_samples=0)
        for field in ("scaling", "n_changepoints", "changepoint_range",
                      "changepoint_prior_scale", "weekly_seasonality",
                      "daily_seasonality", "yearly_seasonality"):
            self.assertEqual(getattr(model, field), getattr(direct, field))
        self.assertEqual(model.weekly_seasonality, "auto")

    def test_auto_fitting_uses_python_newton_below_100_and_lbfgs_at_100(self):
        for count, algorithm in ((99, "newton"), (100, "lbfgs")):
            with self.subTest(count=count):
                training, _ = self.dataset(count)
                model = adapter["fit_model"](training, self.case(count=count))
                self.assertIn(f"algorithm={algorithm}", model.stan_fit.runset.cmd(0))
                evidence = adapter["map_optimizer_evidence"](model)
                self.assertAlmostEqual(evidence["objective"],
                                       -model.stan_fit.optimized_params_dict["lp__"], places=6)
                self.assertTrue(np.isfinite(evidence["stationarityResidual"]))

    def test_empty_point_evidence_uses_private_prefold_executable_state(self):
        training, _ = self.dataset(96)
        for prior_scale in (0.05, 10):
            with self.subTest(prior_scale=prior_scale):
                model = adapter["fit_model"](training, self.case(empty=True, prior_scale=prior_scale))
                self.assertEqual(len(model.changepoints), 0)
                self.assertEqual(model.changepoints_t.tolist(), [0])
                # Public delta is zero after Prophet folds it into k; the executable retains it.
                self.assertEqual(model.params["delta"].tolist(), [[0]])
                if prior_scale == 10:
                    self.assertGreater(abs(model.stan_fit.optimized_params_dict["delta[1]"]), 0.1)
                evidence = adapter["map_optimizer_evidence"](model)
                self.assertAlmostEqual(evidence["objective"],
                                       -model.stan_fit.optimized_params_dict["lp__"], places=6)


class LaplaceStationarityTest(unittest.TestCase):
    def test_near_zero_deltas_use_the_subgradient_regardless_of_sign(self):
        from linear_optimizer_evidence import (
            LAPLACE_KINK_TOLERANCE, laplace_stationarity_residual)

        # basic-96-auto-minmax endpoints share smooth log-density derivative -11.39111.
        tau = 0.05
        smooth = -11.39111
        self.assertEqual(laplace_stationarity_residual(4.337e-11, smooth - 1 / tau, tau), 0)
        self.assertEqual(laplace_stationarity_residual(-1.856e-9, smooth + 1 / tau, tau), 0)
        self.assertEqual(laplace_stationarity_residual(0.0, smooth, tau), 0)
        self.assertAlmostEqual(laplace_stationarity_residual(0.0, -25.0, tau), 5.0)
        self.assertEqual(LAPLACE_KINK_TOLERANCE, 1e-6)

        delta = 2 * LAPLACE_KINK_TOLERANCE
        self.assertEqual(laplace_stationarity_residual(delta, smooth - 1 / tau, tau),
                         abs(smooth - 1 / tau))


class PythonCountryReferenceTest(unittest.TestCase):
    def case(self, country="US", growth="flat", mode="additive", coverage="reject-known-gaps"):
        case = copy.deepcopy(json.loads((BENCHMARK_ROOT / "cases" / "holidays" / "public-api.json").read_text())[0])
        case["id"] = "country-reference-test"
        case.pop("optimizerQuality", None)
        case["workload"]["kind"] = "map"
        case["workload"]["configuration"].update({
            "growth": growth, "scaling": "absmax", "holidaysMode": mode,
            "changepoints": {"mode": "explicit", "timestamps": []} if growth == "flat" else {"mode": "auto", "count": 2, "range": 0.8},
            "seasonalities": [], "events": [], "regressors": [],
            "countryHolidays": {"country": country, "coverage": coverage, "priorScale": 4},
        })
        return case

    def test_real_add_country_holidays_preserves_all_growths_modes_priors_and_restoration(self):
        for growth in ("linear", "flat", "logistic"):
            data = "country-logistic-96" if growth == "logistic" else "country-basic-96"
            dataset = json.loads((BENCHMARK_ROOT / "inputs" / "v5" / f"{data}.json").read_text())
            training, future = adapter["prepare_input"](dataset)
            for mode in ("additive", "multiplicative"):
                with self.subTest(growth=growth, mode=mode):
                    case = self.case("USA", growth, mode)
                    model = adapter["fit_model"](training, case)
                    self.assertEqual(model.country_holidays, "USA")
                    self.assertEqual(model.holidays_prior_scale, 4)
                    self.assertEqual(model.holidays_mode, mode)
                    before = adapter["model_to_json"](model)
                    _, forecasts = adapter["forecast_projection"](model, future)
                    adapter["assert_forecasts"](case, dataset, forecasts, model)
                    projection = adapter["country_projection"](model, future, case, forecasts)
                    self.assertEqual(projection["country"], "US")
                    self.assertEqual(projection["trainingYears"], [2024])
                    self.assertEqual(projection["provider"], {"prophet": "1.4.0", "holidays": "0.104"})
                    self.assertTrue(all(column["priorScale"] == 4 for column in projection["columns"]))
                    self.assertEqual(adapter["model_to_json"](model), before)
                    restored = adapter["model_from_json"](before)
                    np.testing.assert_array_equal(restored.predict(future)["yhat"], model.predict(future)["yhat"])

    def test_global_priors_reach_python_defaults_and_country_priors_stay_consistent(self):
        case = self.case(growth="linear")
        configuration = case["workload"]["configuration"]
        configuration.update({
            "seasonalityPriorScale": 0.5, "holidaysPriorScale": 0.25,
            "countryHolidays": {"country": "US", "coverage": "reject-known-gaps"},
            "seasonalities": [{"name": "weekly-custom", "periodDays": 7, "fourierOrder": 1}],
            "events": [{"name": "launch", "date": "2024-01-05", "lowerWindowDays": 0, "upperWindowDays": 0}],
            "regressors": [{"name": "promotion", "standardization": "never"}],
        })
        model = adapter["configure_model"](case)
        self.assertEqual(model.seasonality_prior_scale, 0.5)
        self.assertEqual(model.holidays_prior_scale, 0.25)
        self.assertEqual(model.seasonalities["weekly-custom"]["prior_scale"], 0.5)
        self.assertTrue(np.isnan(model.holidays["prior_scale"]).all())
        self.assertEqual(model.extra_regressors["promotion"]["prior_scale"], 0.25)

        # A country prior Python can express only as holidays_prior_scale.
        configuration["countryHolidays"]["priorScale"] = 0.25
        self.assertEqual(adapter["configure_model"](case).holidays_prior_scale, 0.25)
        configuration["countryHolidays"]["priorScale"] = 4
        with self.assertRaisesRegex(ValueError, "holidays_prior_scale"):
            adapter["configure_model"](case)
        del configuration["holidaysPriorScale"]
        with self.assertRaisesRegex(ValueError, "holidays_prior_scale"):
            adapter["configure_model"](case)
        configuration["events"][0]["priorScale"] = 10
        configuration["regressors"][0]["priorScale"] = 10
        self.assertEqual(adapter["configure_model"](case).holidays_prior_scale, 4)

    def test_actual_future_features_include_observed_spillovers_but_ignore_unseen_names(self):
        dataset = json.loads((BENCHMARK_ROOT / "inputs" / "v5" / "country-boundary-96.json").read_text())
        training, future = adapter["prepare_input"](dataset)
        case = self.case()
        model = adapter["fit_model"](training, case)
        _, forecasts = adapter["forecast_projection"](model, future)
        adapter["assert_forecasts"](case, dataset, forecasts, model)
        projection = adapter["country_projection"](model, future, case, forecasts)
        self.assertEqual(projection["trainingYears"], [2010])
        self.assertIn("Juneteenth National Independence Day", projection["ignoredPredictionNames"])
        observed = next(index for index, column in enumerate(projection["columns"])
                        if column["name"] == "New Year's Day (observed)")
        self.assertEqual(projection["predictionActivations"][2 * len(projection["columns"]) + observed], 1)

    def test_estimated_names_and_deliberately_empty_provider_results_are_not_normalized(self):
        for country, data in (("SG", "country-estimated-96"), ("BV", "country-basic-96")):
            with self.subTest(country=country):
                dataset = json.loads((BENCHMARK_ROOT / "inputs" / "v5" / f"{data}.json").read_text())
                training, future = adapter["prepare_input"](dataset)
                case = self.case(country)
                model = adapter["fit_model"](training, case)
                _, forecasts = adapter["forecast_projection"](model, future)
                adapter["assert_forecasts"](case, dataset, forecasts, model)
                projection = adapter["country_projection"](model, future, case, forecasts)
                if country == "SG":
                    self.assertIn("Chinese New Year (estimated)", projection["ignoredPredictionNames"])
                else:
                    self.assertEqual(projection["columns"], [])
                    self.assertEqual(projection["trainingActivations"], [])
                    self.assertEqual(projection["predictionActivations"], [])

    def test_explicit_event_names_follow_prophet_feature_column_order(self):
        dataset = json.loads((BENCHMARK_ROOT / "inputs" / "v5" / "country-basic-96.json").read_text())
        training, _ = adapter["prepare_input"](dataset)
        case = self.case()
        configuration = case["workload"]["configuration"]
        configuration.pop("countryHolidays")
        # A space sorts before Prophet's `_delim_` separator, so the longer name's column comes first.
        configuration["events"] = [
            {"name": name, "date": date, "lowerWindowDays": 0, "upperWindowDays": 0, "priorScale": 10}
            for name, date in (("Festival", "2024-01-10"), ("Festival (observed)", "2024-01-11"))
        ]
        model = adapter["fit_model"](training, case)
        features, _, _ = model.make_holiday_features(
            model.history["ds"], model.construct_holiday_dataframe(model.history["ds"])
        )
        expected = list(dict.fromkeys(column.rsplit("_delim_", 1)[0] for column in features.columns))
        self.assertEqual(expected, ["Festival (observed)", "Festival"])
        self.assertEqual(adapter["event_names"](model), expected)

    def test_anomalies_flag_exactly_the_rows_outside_their_own_value_intervals(self):
        dataset = json.loads((BENCHMARK_ROOT / "inputs" / "v7" / "flat-anomalies.json").read_bytes())
        training, _ = adapter["prepare_input"](dataset)
        frame = training.drop(columns="y")
        case = {
            "id": "anomalies-flat-test",
            "workload": {
                "kind": "map", "fitRequest": "growth-only",
                "configuration": {"growth": "flat"},
                "pythonOptimizer": {"algorithm": "Auto", "maxIterations": 10_000, "newtonFallback": True},
                "uncertainty": {"seed": 19, "samples": 200, "intervalWidth": 0.99, "output": "intervals"},
                "anomalies": {"expected": []},
            },
        }

        flagged = adapter["run_anomalies"](training, case)
        self.assertEqual(flagged.dt.strftime("%Y-%m-%d").tolist(), ["2020-01-31", "2020-04-05", "2020-05-30"])

        model = adapter["fit_model"](training, case)
        forecast = adapter["run_uncertainty"](model, frame, case)
        intervals = [{"valueLower": float(lower), "valueUpper": float(upper)}
                     for lower, upper in zip(forecast["yhat_lower"], forecast["yhat_upper"])]
        evidence = adapter["assert_anomalies"](training, frame, case, intervals)

        self.assertEqual([row["index"] for row in evidence["flagged"]], [30, 95, 150])
        self.assertEqual(evidence["flagged"][0]["timestamp"], 1_580_428_800_000)

        widened = [{"valueLower": -1e9, "valueUpper": 1e9} for _ in intervals]
        with self.assertRaisesRegex(ValueError, "strict exceedance"):
            adapter["assert_anomalies"](training, frame, case, widened)

    def test_warm_start_refits_from_warm_start_params_of_the_base_rows(self):
        dataset = json.loads((BENCHMARK_ROOT / "inputs" / "v1" / "flat-seasonal.json").read_bytes())
        training, _ = adapter["prepare_input"](dataset)
        case = {
            "id": "warm-start-flat-test",
            "workload": {
                "kind": "map", "fitRequest": "growth-only",
                "configuration": {"growth": "flat"},
                "pythonOptimizer": {"algorithm": "Auto", "maxIterations": 10_000, "newtonFallback": True},
                "warmStart": {"baseRows": 89, "investigateParameterAbsolute": 0.01},
            },
        }

        init = adapter["base_warm_start"](training, case)
        base = adapter["fit_model"](training.iloc[:89], case)
        self.assertEqual(float(init["m"]), float(base.params["m"].reshape(-1)[0]))

        evidence = adapter["warm_start_evidence"](case, init)
        self.assertEqual(evidence["baseRows"], 89)
        self.assertEqual(evidence["parameters"]["sigmaObs"], float(init["sigma_obs"]))
        self.assertEqual(len(evidence["parameters"]["beta"]), base.params["beta"].shape[1])
        json.dumps(evidence, allow_nan=False)

        warm = adapter["setup_model"](training, case, init)
        self.assertEqual(len(warm.history), len(training))

        no_warm_start = {**case, "workload": {key: value for key, value in case["workload"].items()
                                              if key != "warmStart"}}
        self.assertIsNone(adapter["base_warm_start"](training, no_warm_start))
        with self.assertRaisesRegex(ValueError, "longer history"):
            adapter["base_warm_start"](training.iloc[:89], case)


    def test_metric_parity_records_performance_metrics_with_its_horizon_sort_order(self):
        evaluation = adapter["evaluation_work"]
        cutoffs = [pd.Timestamp("2020-01-27"), pd.Timestamp("2020-02-24")]
        rows = [(cutoff, cutoff + pd.Timedelta(days=day)) for cutoff in cutoffs for day in range(1, 41)]
        result = pd.DataFrame({
            "ds": [ds for _, ds in rows],
            "cutoff": [cutoff for cutoff, _ in rows],
            "y": [10.0 + (index * 7) % 13 for index in range(len(rows))],
            "yhat": [9.5 + (index * 5) % 11 for index in range(len(rows))],
        })
        case = {"workload": {"metricAggregation": "rolling"}}

        evidence = evaluation.metric_parity(result, case)

        self.assertEqual([entry["horizon"] for entry in evidence], ["duration", "calendar-month"])
        self.assertTrue(all("mape" in entry["metrics"] for entry in evidence))

        for entry in evidence:
            monthly = entry["horizon"] == "calendar-month"
            order = entry["order"]
            self.assertEqual(sorted(order), list(range(len(result))))
            months = (result["ds"].dt.to_period("M").astype(int) - result["cutoff"].dt.to_period("M").astype(int)).tolist()
            horizons = months if monthly else (result["ds"] - result["cutoff"]).tolist()
            self.assertEqual([horizons[index] for index in order], sorted(horizons))

            expected = performance_metrics(result, metrics=list(evaluation.PARITY_METRICS),
                                           rolling_window=0.5, monthly=monthly)
            self.assertEqual(entry["metrics"], list(evaluation.PARITY_METRICS))
            self.assertEqual([point["scores"] for point in entry["points"]],
                             [[float(value) for value in row[1:]] for row in expected.itertuples(index=False)])

        with self.assertRaisesRegex(ValueError, "indexed by position"):
            evaluation.metric_parity(result.iloc[::-1], case)

        result.loc[0, "y"] = -1e-9
        self.assertTrue(all("mape" not in entry["metrics"] for entry in evaluation.metric_parity(result, case)))

    def test_evaluation_correctness_emits_metric_evidence_for_elapsed_metrics(self):
        source = next(case for case in adapter["load_cases"]() if case["id"] == "map-explicit-break-small")
        dataset = adapter["load_dataset"](source)
        case = {**source, "phases": ["evaluation-metrics"], "workload": {
            **source["workload"], "metricAggregation": "rolling",
            "configuration": {**source["workload"]["configuration"], "growth": "linear"},
            "plan": {"cutoffs": [dataset["observations"][10]["timestamp"]], "horizonMs": 3 * 86_400_000},
        }}
        result = adapter["evaluation_work"].correctness(
            case, dataset, adapter["configure_model"], adapter["fit_model"], adapter["records_frame"], 0)
        self.assertEqual([item["horizon"] for item in result["evaluation"]["metricParity"]],
                         ["duration", "calendar-month"])

    def test_metric_parity_serializes_zero_actuals_with_shared_metrics_only(self):
        result = pd.DataFrame({
            "ds": pd.date_range("2020-01-28", periods=3),
            "cutoff": pd.Timestamp("2020-01-27"),
            "y": [0.0, 1.0, 2.0],
            "yhat": [1.0, 1.0, 2.0],
        })
        case = {"workload": {"metricAggregation": "overall"}}
        evidence = adapter["evaluation_work"].metric_parity(result, case)
        self.assertEqual(json.loads(json.dumps(evidence, allow_nan=False)), evidence)
        self.assertEqual([item["metrics"] for item in evidence], [["mae", "rmse", "smape", "mdape"]] * 2)

    def test_metric_parity_encodes_nonfinite_shared_scores(self):
        result = pd.DataFrame({
            "ds": pd.date_range("2020-01-28", periods=2),
            "cutoff": pd.Timestamp("2020-01-27"),
            "y": [0.0, 0.0],
            "yhat": [1.0, 0.0],
        })
        case = {"workload": {"metricAggregation": "horizons"}}
        evidence = adapter["evaluation_work"].metric_parity(result, case)
        self.assertEqual(json.loads(json.dumps(evidence, allow_nan=False)), evidence)
        self.assertEqual([point["scores"][-1] for point in evidence[0]["points"]], ["Infinity", "NaN"])

    def test_evaluation_converts_history_and_plan_once(self):
        evaluation = adapter["evaluation_work"]
        source = next(case for case in adapter["load_cases"]() if case["id"] == "map-explicit-break-small")
        dataset = adapter["load_dataset"](source)
        cutoff = dataset["observations"][10]["timestamp"]

        for phase in ("evaluation-input-conversion", "evaluation-point", "evaluation-intervals",
                      "cold-first-evaluation"):
            with self.subTest(phase=phase):
                converted = []
                plans = []

                class Workload(dict):
                    def __getitem__(self, name):
                        if name == "plan":
                            plans.append(name)
                        return super().__getitem__(name)

                def records_frame(rows, include_value):
                    converted.append(len(rows))
                    return adapter["records_frame"](rows, include_value)

                case = {**source, "workload": Workload(
                    source["workload"], plan={"cutoffs": [cutoff], "horizonMs": 3 * 86_400_000},
                    interval={"samples": 4, "intervalWidth": 0.8, "seed": 17},
                )}
                result = evaluation.operation(case, dataset, phase, adapter["configure_model"],
                                              adapter["fit_model"], records_frame)

                self.assertGreater(len(result), 0)
                self.assertEqual(converted, [len(dataset["observations"])])
                self.assertEqual(plans, [] if phase == "evaluation-input-conversion" else ["plan"])

    def test_cold_worker_reads_the_supplied_case_without_a_catalog(self):
        source = next(case for case in adapter["load_cases"]() if case["id"] == "map-explicit-break-small")
        with TemporaryDirectory() as directory:
            case_path = Path(directory) / "case.json"
            case_path.write_text(json.dumps(source), encoding="utf-8")
            child = subprocess.run(
                [sys.executable, str(adapter["ADAPTER_PATH"]), "--cold", str(case_path)],
                env={**os.environ, "BENCHMARK_CASES_PATH": str(Path(directory) / "missing.json")},
                text=True, capture_output=True, timeout=30, check=False,
            )

        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertIn(adapter["PROTOCOL_PREFIX"], child.stdout)


class PythonBenchmarkWorkerTest(unittest.TestCase):
    def test_signal_in_timing_and_cold_fit_cannot_fall_back_to_newton(self):
        case = next(case for case in adapter["load_cases"]()
                    if case["id"] == "map-seasonal-breaks-irregular-medium")
        setup = """
from cmdstanpy.model import RunSet
original = RunSet.cmd
def cmd(self, idx):
    arguments = original(self, idx)
    if 'algorithm=lbfgs' in arguments:
        return ['/bin/sh', '-c', 'kill -KILL $$']
    return arguments
RunSet.cmd = cmd
"""
        with TemporaryDirectory() as directory:
            case_path = Path(directory) / "case.json"
            case_path.write_text(json.dumps({**case, "phases": ["warm-fit"],
                                             "warmupIterations": 0, "measuredIterations": 1}))
            for arguments in (["--worker", str(case_path), "0", "timing"], ["--cold", str(case_path)]):
                with self.subTest(mode=arguments[0]):
                    child = subprocess.run(
                        [sys.executable, "-c", setup + "\nimport runpy; runpy.run_path("
                         + repr(str(adapter["ADAPTER_PATH"])) + ", run_name='__main__')", *arguments],
                        env={**os.environ, "PYTHONPATH": str(adapter["ADAPTER_PATH"].parent)},
                        text=True, capture_output=True, timeout=20, check=False,
                    )
                    self.assertNotEqual(child.returncode, 0, child.stdout)
                    self.assertIn("CmdStan terminated by signal", child.stderr)
                    self.assertNotIn(adapter["PROTOCOL_PREFIX"], child.stdout)

    def test_warm_fit_validates_every_optimizer_result_outside_the_timer(self):
        case = next(case for case in adapter["load_cases"]() if case["id"] == "map-explicit-break-small")
        dataset = adapter["load_dataset"](case)
        training, _ = adapter["prepare_input"](dataset)
        measurement = adapter["measure"].__globals__
        original_clock = measurement["time"].perf_counter_ns
        original_validate = measurement["validate_optimizer_output"]
        events = []
        now = 0

        def clock():
            events.append("clock")
            return now

        def validate(*output):
            nonlocal now
            events.append("validate")
            now += 100
            original_validate(*output)

        def fit():
            nonlocal now
            events.append("fit")
            model = adapter["fit_model"](training, case)
            now += 5
            return model

        measurement["time"].perf_counter_ns = clock
        measurement["validate_optimizer_output"] = validate
        try:
            samples = adapter["measure"]({**case, "warmupIterations": 1, "measuredIterations": 2}, fit)
        finally:
            measurement["time"].perf_counter_ns = original_clock
            measurement["validate_optimizer_output"] = original_validate
        self.assertEqual(samples, [5, 5])
        self.assertEqual(events, ["clock", "fit", "clock", "validate"] * 3)

    def test_cold_timing_and_restoration_reject_incomplete_acknowledgement(self):
        case = next(case for case in adapter["load_cases"]() if case["id"] == "map-explicit-break-small")
        case = {**case, "measuredIterations": 1}
        dataset = adapter["load_dataset"](case)
        worker = adapter["process_samples"].__globals__
        with TemporaryDirectory() as directory:
            path = Path(directory) / "worker.py"
            original = worker["ADAPTER_PATH"]
            worker["ADAPTER_PATH"] = path
            try:
                for payload in ('{', '{}', '{"status":"failed"}'):
                    path.write_text(f"print({(adapter['PROTOCOL_PREFIX'] + payload)!r})\n")
                    with self.subTest(payload=payload):
                        with self.assertRaises(adapter["WorkerFailure"]):
                            adapter["process_samples"](case, path, "--cold")
                        with self.assertRaises(adapter["WorkerFailure"]):
                            adapter["correctness_projection"](case, path, dataset, 0)

                training, future = adapter["prepare_input"](dataset)
                model = adapter["fit_model"](training, case)
                uncertainty_case = {**case, "workload": {**case["workload"], "uncertainty": {
                    "samples": 4, "seed": 17, "intervalWidth": 0.8, "output": "intervals",
                }}}
                path.write_text(f"print({(adapter['PROTOCOL_PREFIX'] + '{')!r})\n")
                with self.assertRaisesRegex(adapter["WorkerFailure"], "uncertainty replay"):
                    adapter["assert_uncertainty"](model, future, uncertainty_case, path)
            finally:
                worker["ADAPTER_PATH"] = original

    def test_fresh_restoration_emits_replay_rows_and_refuses_nonfinite_values(self):
        case = next(case for case in adapter["load_cases"]() if case["id"] == "map-seasonal-breaks-irregular-medium")
        dataset = adapter["load_dataset"](case)
        training, future = adapter["prepare_input"](dataset)
        model = adapter["fit_model"](training, case)
        _, forecasts = adapter["forecast_projection"](model, future)
        serialized = adapter["model_to_json"](model)
        script = str(adapter["ADAPTER_PATH"])

        with TemporaryDirectory() as directory:
            case_path = Path(directory) / "case.json"
            case_path.write_text(json.dumps(case))
            command = [sys.executable, script, "--verify-restored", str(case_path)]
            matching = subprocess.run(command, input=serialized, text=True, capture_output=True, timeout=15)
            replay = adapter["read_worker_result"](matching, "Fresh-process restoration")
            self.assertEqual(replay, adapter["forecast_evidence"](model, forecasts))

            injection = f"""
import runpy
import sys
from prophet import Prophet
original = Prophet.predict
def predict(self, *args, **kwargs):
    frame = original(self, *args, **kwargs)
    frame['yhat'] = float('nan')
    return frame
Prophet.predict = predict
sys.path.insert(0, {str(Path(script).parent)!r})
sys.argv = {command[1:]!r}
runpy.run_path({script!r}, run_name='__main__')
"""
            malformed = subprocess.run([sys.executable, "-c", injection], input=serialized,
                                       text=True, capture_output=True, timeout=15)
            with self.assertRaisesRegex(adapter["WorkerFailure"], "Out of range float"):
                adapter["read_worker_result"](malformed, "Fresh-process restoration")

    def test_coordinator_timeout_reaps_worker_descendants(self):
        runner = adapter["run_coordinator"]
        worker = runner.__globals__
        with TemporaryDirectory() as directory:
            path = Path(directory)
            pid_file = path / "descendant.pid"
            script = path / "worker.py"
            script.write_text(
                "import subprocess, time\n"
                "from pathlib import Path\n"
                "child = subprocess.Popen(['sleep', '60'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                f"Path({str(pid_file)!r}).write_text(str(child.pid))\n"
                "time.sleep(60)\n")
            cases = path / "cases.json"
            cases.write_text(json.dumps([{"id": "timeout", "independentRuns": 1, "timeoutSeconds": 1}]))
            output = path / "result.json"
            original = worker["ADAPTER_PATH"]
            worker["ADAPTER_PATH"] = script
            try:
                from unittest.mock import patch
                with patch.dict(os.environ, {"BENCHMARK_CASE_IDS": "", "BENCHMARK_STAGE": "all",
                                             "BENCHMARK_CASES_PATH": str(cases), "BENCHMARK_OUTPUT_PATH": str(output)}):
                    runner()
                self.assertEqual(json.loads(output.read_text())["failures"][0]["stage"], "timeout")
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pid_file.read_text()), 0)
            finally:
                worker["ADAPTER_PATH"] = original
                if pid_file.exists():
                    try:
                        os.kill(int(pid_file.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass


class PythonDifferentialWorkerTest(unittest.TestCase):
    def run_differential(self, directory, setup, timeout, case_id="map-explicit-break-small"):
        source = next(case for case in adapter["load_cases"]() if case["id"] == case_id)
        case = {**source, "dataset": adapter["load_dataset"](source)}
        (directory / "cases.json").write_text(json.dumps([case]), encoding="utf-8")
        script = BENCHMARK_ROOT / "tools" / "adapters" / "python-differential.py"
        child = subprocess.run(
            [sys.executable, "-c", setup + "\nimport runpy; runpy.run_path(" + repr(str(script))
             + ", run_name='__main__')"],
            env={**os.environ, "DIFFERENTIAL_RUN_DIRECTORY": str(directory),
                 "DIFFERENTIAL_CASE_TIMEOUT_SECONDS": str(timeout)},
            text=True, capture_output=True, timeout=30, check=False,
        )
        self.assertEqual(child.returncode, 0, child.stderr)
        return json.loads((directory / "python-prophet.jsonl").read_text(encoding="utf-8"))

    def test_deadline_cannot_be_swallowed_by_prophet_backend_selection(self):
        setup = """
import time
from prophet.models import CmdStanPyBackend
CmdStanPyBackend.load_model = lambda self: time.sleep(20)
"""
        with TemporaryDirectory() as directory:
            outcome = self.run_differential(Path(directory), setup, timeout=2)
        self.assertEqual(outcome["error"], "CaseTimeout")

    def run_with_optimizer(self, directory, command, timeout):
        optimizer = directory / "optimizer"
        optimizer.write_text(command + "\n", encoding="utf-8")
        setup = f"""
from cmdstanpy.model import RunSet
RunSet.cmd = lambda self, idx: ["/bin/sh", {str(optimizer)!r}]
"""
        return self.run_differential(directory, setup, timeout)

    def test_deadline_reaps_cmdstan_and_its_child(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            pid_file = directory / "optimizer.pid"
            try:
                outcome = self.run_with_optimizer(
                    directory, f"sleep 60 & echo $$ $! > '{pid_file}'; wait", timeout=3)
                pids = [int(pid) for pid in pid_file.read_text(encoding="utf-8").split()]
                self.assertEqual(len(pids), 2)
                for pid in pids:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
                self.assertEqual(outcome["error"], "CaseTimeout")
            finally:
                if pid_file.exists():
                    for pid in pid_file.read_text(encoding="utf-8").split():
                        try:
                            os.kill(int(pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_signal_to_case_worker_is_a_worker_failure(self):
        setup = """
import os
import signal
from prophet.models import CmdStanPyBackend
CmdStanPyBackend.load_model = lambda self: os.kill(os.getpid(), signal.SIGKILL)
"""
        with TemporaryDirectory() as directory:
            outcome = self.run_differential(Path(directory), setup, timeout=10)
        self.assertEqual(outcome["error"], "WorkerFailure")
        self.assertEqual(outcome["stage"], "unknown")

    def test_optimizer_with_unusable_csv_is_a_worker_failure(self):
        for output in ("", "invalid", "lp__,k,m,sigma_obs", "lp__,k,m,sigma_obs\n1,2,3,4"):
            with self.subTest(output=output), TemporaryDirectory() as directory:
                path = Path(directory)
                optimizer = path / "optimizer"
                optimizer.write_text(f"cat > \"$1\" <<'CSV'\n{output}\nCSV\n" if output else "exit 0\n")
                setup = f"""
from cmdstanpy.model import RunSet
original = RunSet.cmd
def cmd(self, idx):
    csv = next(arg[5:] for arg in original(self, idx) if arg.startswith('file=') and arg.endswith('.csv'))
    return ["/bin/sh", {str(optimizer)!r}, csv]
RunSet.cmd = cmd
"""
                outcome = self.run_differential(path, setup, timeout=10)
                self.assertEqual(outcome["error"], "WorkerFailure")
                self.assertEqual(outcome["stage"], "fit")

    def test_prediction_allocation_and_output_failures_are_worker_failures(self):
        for source in (
            "raise MemoryError('allocation failed')",
            "prediction = original(self, *args, **kwargs); prediction['yhat'] = float('nan'); return prediction",
        ):
            setup = f"""
from prophet import Prophet
original = Prophet.predict
def predict(self, *args, **kwargs):
    {source}
Prophet.predict = predict
"""
            with self.subTest(source=source), TemporaryDirectory() as directory:
                outcome = self.run_differential(Path(directory), setup, timeout=10)
                self.assertEqual(outcome["error"], "WorkerFailure")
                self.assertEqual(outcome["stage"], "predict")

    def test_optimizer_validates_beta_delta_dimensions_and_positive_noise(self):
        for parameter, expected in (
            ("beta", "incorrect beta dimensions"),
            ("delta", "incorrect delta dimensions"),
            ("sigma_obs", "invalid optimizer parameters"),
        ):
            with self.subTest(parameter=parameter), TemporaryDirectory() as directory:
                path = Path(directory)
                script = path / "rewrite_optimizer.py"
                script.write_text(r"""
import subprocess
import sys
from pathlib import Path

parameter, *command = sys.argv[1:]
subprocess.run(command, check=True)
csv = Path(next(arg[5:] for arg in command if arg.startswith('file=') and arg.endswith('.csv')))
lines = csv.read_text().splitlines()
data = [i for i, line in enumerate(lines) if line and not line.startswith('#')]
header = lines[data[0]].split(',')
column = next(i for i, name in enumerate(header) if name.split('.')[0] == parameter)
for index in data:
    values = lines[index].split(',')
    if parameter != 'sigma_obs':
        del values[column]
    elif index != data[0]:
        values[column] = '-0.01'
    lines[index] = ','.join(values)
csv.write_text('\n'.join(lines) + '\n')
""", encoding="utf-8")
                setup = f"""
import sys
from cmdstanpy.model import RunSet
original = RunSet.cmd
RunSet.cmd = lambda self, idx: [sys.executable, {str(script)!r}, {parameter!r}, *original(self, idx)]
"""
                outcome = self.run_differential(
                    path, setup, timeout=15, case_id="map-seasonal-breaks-irregular-medium",
                )
                self.assertEqual(outcome["error"], "WorkerFailure")
                self.assertEqual(outcome["stage"], "fit")
                self.assertIn(expected, outcome["message"])

    def test_ready_after_absolute_deadline_is_a_timeout(self):
        setup = """
import multiprocessing.connection
import time
wait = multiprocessing.connection.wait
clock = time.perf_counter
def late_wait(*args, **kwargs):
    ready = wait(*args, **kwargs)
    time.perf_counter = lambda: clock() + 20
    return ready
multiprocessing.connection.wait = late_wait
"""
        with TemporaryDirectory() as directory:
            outcome = self.run_differential(Path(directory), setup, timeout=10)
        self.assertEqual(outcome.get("error"), "CaseTimeout")

    def test_reaps_descendant_when_signaled_optimizer_worker_exits_normally(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            pid_file = directory / "descendant.pid"
            try:
                outcome = self.run_with_optimizer(
                    directory, f"sleep 60 >/dev/null 2>&1 & echo $! > '{pid_file}'; kill -KILL $$", timeout=10)
                self.assertEqual(outcome["error"], "WorkerFailure")
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pid_file.read_text()), 0)
            finally:
                if pid_file.exists():
                    try:
                        os.kill(int(pid_file.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_sigkill_from_cmdstan_is_a_worker_failure(self):
        with TemporaryDirectory() as directory:
            outcome = self.run_with_optimizer(Path(directory), "kill -KILL $$", timeout=10)
        self.assertEqual(outcome["error"], "WorkerFailure")
        self.assertEqual(outcome["stage"], "fit")


if __name__ == "__main__":
    unittest.main()
