import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from inference_baselines.common import digest


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Kraken extra is required")
class KrakenPipelineTest(unittest.TestCase):
    def setUp(self):
        from datetime import UTC, datetime

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.t0 = int(datetime(2026, 1, 8, tzinfo=UTC).timestamp()) * 10**9
        self.hour = 3600 * 10**9
        self.ledger = self.root / "downloads.jsonl"
        self.plan = {
            "ledgers": [str(self.ledger)],
            "max_gap_ns": 10**9,
            "train": {"warmup": "2026-01-08T00:59:59Z", "start": "2026-01-08T00:59:59Z",
                      "end": "2026-01-08T01:00:02Z"},
            "validation": {"warmup": "2026-01-08T02:00:00Z", "start": "2026-01-08T02:00:00Z",
                           "end": "2026-01-08T02:00:02Z"},
        }

    @staticmethod
    def snapshot(at, base):
        return [(at, "BTC/USD", "snapshot", side, str(base + sign * i), "1")
                for side, sign in (("bid", -1), ("ask", 1)) for i in range(1, 1001)]

    @staticmethod
    def update(at, price, qty, side="bid"):
        return (at, "BTC/USD", "update", side, str(price), str(qty))

    def put(self, hour, rows, wrapped=False):
        from compression import zstd
        import pyarrow as pa
        import pyarrow.parquet as pq

        name = f"kraken_spot/2026-01-08/{hour:02}/BTC_USD_orderbook.parquet"
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = ["received_time", "symbol", "event_type", "side", "price", "quantity"]
        pq.write_table(pa.table(dict(zip(columns, zip(*rows), strict=True))), path, row_group_size=317)
        if wrapped:
            path.write_bytes(zstd.compress(path.read_bytes()))
        with self.ledger.open("a") as out:
            out.write(json.dumps(dict(file=name, date="2026-01-08", hour=hour,
                                      symbol="BTC_USD", data_type="orderbook",
                                      status="ok", sha256=digest(path))) + "\n")

    def fixture(self, validation_base=20000):
        edge = self.t0 + self.hour
        self.put(0, self.snapshot(edge - 200_000_000, 10000) + [
            self.update(edge - 150_000_000, 9999, 2),
            self.update(edge - 100_000_000, 9990, 3),
            self.update(edge - 50_000_000, 9970, 2),
            self.update(edge, 9999, 7),
            self.update(edge, 9999, 4),
        ])
        self.put(1, [
            self.update(edge, 10001, 2, "ask"),
            self.update(edge + 100_000_000, 10000, 2),
            self.update(edge + 200_000_000, 10000, 0),
            self.update(edge + 1_300_000_000, 9999, 9),
            *self.snapshot(edge + 1_400_000_000, 10000),
            self.update(edge + 1_500_000_000, 9999, 2),
            self.update(edge + 1_600_000_000, 10000, 1),
            self.update(edge + 1_700_000_000, 10000, 0),
            self.update(edge + 2_000_000_000, 9999, 4),
        ], wrapped=True)
        v = edge + self.hour + 5_000_000
        self.put(2, self.snapshot(v + 1, validation_base) + [
            self.update(v + 10, validation_base - 1, 200),
            self.update(v + 20, validation_base, 2),
            self.update(v + 30, validation_base, 0),
            self.update(v + 40, validation_base - 1, 320),
        ])

    def invoke(self, *args, ok=True):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        result = subprocess.run([sys.executable, "-m", "inference_baselines.kraken",
                                 *map(str, args)], capture_output=True, text=True, env=env)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def prepare(self, name):
        config = self.root / "source.json"
        config.write_text(json.dumps(self.plan))
        output = self.root / name
        self.invoke("prepare", "--source", config, "--output", output)
        return output

    def train(self, data, name):
        output = self.root / name
        common = dict(epochs=2, seed=42, device="cpu", batch_size=4, seconds=10)
        config = self.root / "recipes.json"
        config.write_text(json.dumps({"horizon": 1, "train_cap": 3, "recipes": [
            dict(common, name="mlp", family="mlp", history=2, parameters={"width": 4, "learning_rate": 0.001}),
            dict(common, name="ridge", family="ridge", history=1, parameters={"alpha": 1}),
        ]}))
        self.invoke("train", "--data", data, "--output", output, "--config", config)
        return output

    def test_pipeline_coalesces_filters_and_shares_causal_targets(self):
        self.fixture()
        data = self.prepare("data")
        run = self.train(data, "run")
        edge = self.t0 + self.hour
        train = np.load(run / "train-targets.npy")
        np.testing.assert_array_equal(train["id"], [edge - 100_000_000, edge,
                                                   edge + 1_600_000_000])
        np.testing.assert_array_equal(train["endpoint"], [edge, edge + 100_000_000,
                                                         edge + 1_700_000_000])
        v = edge + self.hour + 5_000_000
        validation = np.load(run / "validation-targets.npy")
        np.testing.assert_array_equal(validation["id"], [v + 20, v + 30])
        self.assertAlmostEqual(validation["target_bps"][0], 10_000 * np.log(20000 / 20000.5))
        for family in ("zero", "ridge", "mlp"):
            values = np.load(run / family / "predictions.npy")
            np.testing.assert_array_equal(values["id"], validation["id"])
            np.testing.assert_array_equal(values["target_bps"], validation["target_bps"])
        # Before the first update the quantity is 1. The tied group must keep
        # its last same-object value (4) and contribute only one training row.
        normalizer = json.loads((run / "normalizer.json").read_text())
        self.assertAlmostEqual(normalizer["mean"][1], np.mean(np.log1p([2, 2, 4, 2, 1])), places=6)
        self.invoke("verify", "--run", run)

    def test_disjoint_source_slices_never_share_history_or_targets(self):
        self.fixture()
        edge = self.t0 + self.hour
        self.plan["train"] = [
            {"warmup": "2026-01-08T00:59:59Z", "start": "2026-01-08T00:59:59Z",
             "end": "2026-01-08T01:00:00.15Z"},
            {"warmup": "2026-01-08T01:00:01.3Z", "start": "2026-01-08T01:00:01.5Z",
             "end": "2026-01-08T01:00:02Z"},
        ]
        data = self.prepare("sliced")
        manifest = json.loads((data / "dataset.json").read_text())
        self.assertEqual([x["triggers"] for x in manifest["audit"]["train"]], [4, 3])
        run = self.train(data, "run")
        train = np.load(run / "train-targets.npy")
        self.assertFalse(any((train["id"] < edge + 150_000_000)
                             & (train["endpoint"] >= edge + 1_500_000_000)))
        report = json.loads((run / "run.json").read_text())
        self.assertEqual(report["coverage"]["train"]["eligible"], 3)
        fit = report["models"]["mlp"]["fit"]
        self.assertEqual(len(fit["epochs"]), 2)
        for epoch in fit["epochs"]:
            self.assertTrue(np.isfinite(epoch["training_mse"]))
            self.assertTrue(np.isfinite(epoch["validation_mse"]))

    def test_source_slice_overlap_and_holdout_are_rejected(self):
        from inference_baselines.kraken.data import intervals_from

        self.plan["train"] = [self.plan["train"]] * 2
        with self.assertRaisesRegex(ValueError, "overlap"):
            intervals_from(self.plan)
        self.plan["train"] = self.plan["train"][:1]
        self.plan["scope"] = "development"
        self.plan["validation"] = [
            {"warmup": "2026-04-17T00:00:00Z", "start": "2026-04-17T00:00:01Z",
             "end": "2026-04-17T00:00:02Z"},
            {"warmup": "2026-05-21T00:00:00Z", "start": "2026-05-21T00:00:01Z",
             "end": "2026-05-21T00:00:02Z"},
        ]
        with self.assertRaisesRegex(ValueError, "outside benchmark validation dates"):
            intervals_from(self.plan)

    def test_validation_changes_do_not_change_train_index_or_normalizer(self):
        self.fixture()
        first = self.train(self.prepare("first"), "run-one")
        self.ledger.unlink()
        self.fixture(validation_base=30000)
        second = self.train(self.prepare("second"), "run-two")
        for file in ("train-targets.npy", "normalizer.json"):
            self.assertEqual((first / file).read_bytes(), (second / file).read_bytes())

    def test_conflicting_hourly_values_require_a_new_snapshot(self):
        edge = self.t0 + self.hour
        self.put(0, self.snapshot(edge - 200_000_000, 10000) + [
            self.update(edge - 150_000_000, 9999, 2),
            self.update(edge, 9999, 3),
        ])
        self.put(1, [
            self.update(edge, 9999, 3),
            self.update(edge, 9999, 4),
            self.update(edge + 100_000_000, 10000, 2),
            *self.snapshot(edge + 200_000_000, 10000),
            self.update(edge + 300_000_000, 9999, 2),
        ])
        v = edge + self.hour + 5_000_000
        self.put(2, self.snapshot(v + 1, 20000) + [self.update(v + 10, 19999, 2)])
        manifest = json.loads((self.prepare("data") / "dataset.json").read_text())
        audit = manifest["audit"]["train"]
        self.assertEqual(audit["breaks"], [{"reason": "ambiguous_group", "at_ns": edge}])
        self.assertEqual(audit["counts"]["groups_waiting_for_snapshot"], 1)
        self.assertEqual(manifest["shards"]["train"]["count"], 2)

    def test_hourly_provenance_preserves_waiver_and_exact_interval_bound(self):
        self.fixture()
        self.plan["validation"]["start"] = "2026-01-08T02:00:00.005000025Z"
        waiver = {"scope": "test week", "reason": "ETH timestamp overlap",
                  "files": ["kraken_spot/2026-01-08/00/ETH_USD_orderbook.parquet"]}
        (self.root / "manifest.json").write_text(json.dumps({"validation_exception": waiver}))
        data = self.prepare("data")
        manifest = json.loads((data / "dataset.json").read_text())
        self.assertEqual(manifest["ledgers"][0]["validation_exception"], waiver)
        self.assertEqual(manifest["intervals_ns"]["validation"][1], self.t0 + 2 * self.hour + 5_000_025)
        self.assertEqual(manifest["shards"]["validation"]["count"], 2)

    def test_oversized_mlp_is_rejected_before_loading_data(self):
        config = self.root / "recipes.json"
        config.write_text(json.dumps({"horizon": 1, "recipes": [{
            "name": "mlp", "family": "mlp", "history": 10000, "device": "cpu",
            "seed": 42, "batch_size": 1, "epochs": 1, "seconds": 1,
            "parameters": {"width": 4096, "learning_rate": 0.001},
        }]}))
        result = self.invoke("train", "--data", self.root / "absent-data", "--config", config,
                             "--output", self.root / "run", ok=False)
        self.assertIn("parameters", result.stderr)

    def test_verify_requires_a_checkpoint_for_each_recipe(self):
        self.fixture()
        data = self.prepare("data")
        config = self.root / "recipes.json"
        common = dict(epochs=1, seed=42, device="cpu", batch_size=4)
        config.write_text(json.dumps({"horizon": 1, "recipes": [
            dict(common, name="mlp", family="mlp", history=2, seconds=1e-12,
                 parameters={"width": 4, "learning_rate": 0.001}),
            dict(common, name="ridge", family="ridge", history=1, seconds=10, parameters={"alpha": 1}),
        ]}))
        run = self.root / "run"
        train_args = ("train", "--data", data, "--config", config, "--output", run)
        self.invoke(*train_args, ok=False)
        report = json.loads((run / "run.json").read_text())
        self.assertEqual(report["models"]["mlp"]["status"], "budget-stopped")
        self.assertEqual(report["models"]["ridge"]["status"], "completed")
        verify = self.invoke("verify", "--run", run, ok=False)
        self.assertIn("Missing fitted checkpoint: mlp", verify.stderr)
        retry = self.invoke(*train_args, ok=False)
        self.assertIn("Use a new output directory to retry", retry.stderr)

    def test_march_acquisition_requires_original_waiver_metadata(self):
        ledger = {"file": "kraken_spot/2026-03-05/00/BTC_USD_orderbook.parquet",
                  "date": "2026-03-05", "hour": 0, "data_type": "orderbook",
                  "symbol": "BTC_USD", "status": "ok"}
        self.ledger.write_text(json.dumps(ledger) + "\n")
        self.plan["train"] = {"warmup": "2026-03-05T00:00:00Z", "start": "2026-03-05T00:00:01Z",
                              "end": "2026-03-05T00:00:02Z"}
        self.plan["validation"] = {"warmup": "2026-03-05T01:00:00Z", "start": "2026-03-05T01:00:01Z",
                                   "end": "2026-03-05T01:00:02Z"}
        config = self.root / "source.json"
        config.write_text(json.dumps(self.plan))
        result = self.invoke("prepare", "--source", config, "--output", self.root / "data", ok=False)
        self.assertIn("requires its acquisition waiver", result.stderr)

    def test_expired_ridge_fit_skips_dense_solve(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from inference_baselines.kraken.models import Ridge

        sample = np.zeros((1, 1, 40), dtype=np.float32)
        train = SimpleNamespace(history=1, targets=[0], batch=lambda _: (sample, np.zeros(1)))
        ridge = Ridge({"batch_size": 1, "parameters": {"alpha": 1}})
        with patch("inference_baselines.kraken.models.monotonic", side_effect=[0, 0, 2]), \
                patch("numpy.linalg.solve", side_effect=AssertionError("solve after fit deadline")):
            result = ridge.fit(train, None, None, deadline=1)
        self.assertEqual(result.status, "budget-stopped")
        self.assertIsNone(result.state)

    def test_mlp_keeps_previous_checkpoint_when_copy_expires_fit(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from inference_baselines.kraken.models import MLP

        recipe = {"history": 1, "seed": 42, "device": "cpu", "batch_size": 1, "epochs": 2,
                  "parameters": {"width": 4, "learning_rate": 0.001}}
        model = MLP(recipe)
        sample = np.zeros((1, 1, 40), dtype=np.float32)
        train = SimpleNamespace(targets=[0], batch=lambda _: (sample, np.zeros(1)))
        clock = [0]
        saved = []
        original = model.model.state_dict

        def checkpoint_state():
            state = original()
            saved.append({key: value.detach().numpy().copy() for key, value in state.items()})
            if len(saved) == 2:
                clock[0] = 2
            return state

        losses = iter([2.0, 1.0])
        with patch("inference_baselines.kraken.models.monotonic", side_effect=lambda: clock[0]), \
                patch.object(model.model, "state_dict", side_effect=checkpoint_state):
            result = model.fit(train, None, lambda *_: next(losses), deadline=1)
        self.assertEqual(result.status, "budget-stopped")
        self.assertEqual(result.details["selected_epoch"], 1)
        self.assertEqual([row["validation_mse"] for row in result.details["epochs"]], [2.0, 1.0])
        for key, values in result.state.items():
            np.testing.assert_array_equal(values, saved[0][key])

    def test_neural_curve_keeps_last_validation_batch_that_expires_fit(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from inference_baselines.kraken.models import MLP
        from inference_baselines.kraken.training import score

        recipe = {"history": 1, "seed": 42, "device": "cpu", "batch_size": 1, "epochs": 1,
                  "parameters": {"width": 4, "learning_rate": 0.001}}
        model = MLP(recipe)
        sample = np.zeros((1, 1, 40), dtype=np.float32)
        windows = SimpleNamespace(targets=[0], batch=lambda _: (sample, np.zeros(1)))
        clock = [0]

        def validation(predict, deadline):
            def final_batch(x):
                forecast = predict(x)
                clock[0] = 2
                return forecast

            return score(final_batch, windows, 1, deadline=deadline)[0]

        with patch("inference_baselines.kraken.models.monotonic", side_effect=lambda: clock[0]), \
                patch("inference_baselines.kraken.training.monotonic", side_effect=lambda: clock[0]), \
                patch.object(model.model, "state_dict", side_effect=AssertionError("checkpoint after deadline")):
            fit = model.fit(windows, windows, validation, deadline=1)
        self.assertEqual(fit.status, "budget-stopped")
        self.assertIsNone(fit.state)
        self.assertEqual([row["epoch"] for row in fit.details["epochs"]], [1])

    def test_training_shuffle_covers_all_ids_with_bounded_allocations(self):
        from inference_baselines.kraken.models import shuffled_batches

        class BoundedRNG:
            def __init__(self):
                self.rng = np.random.default_rng(42)

            def integers(self, high):
                return self.rng.integers(high)

            def permutation(self, size):
                if size > 65536:
                    raise AssertionError("Training permutation exceeds the block size")
                return self.rng.permutation(size)

        order = np.concatenate(list(shuffled_batches(151234, 512, BoundedRNG(), deadline=float("inf"))))
        np.testing.assert_array_equal(np.sort(order), np.arange(151234))

    def test_book_mixers_predict_finite_returns_from_constant_windows(self):
        from inference_baselines.kraken.models import MODELS

        window = np.zeros((2, 16, 40), dtype=np.float32)
        for family in ("mlplob", "tlob"):
            with self.subTest(family=family):
                recipe = {"history": 16, "batch_size": 2, "seed": 42, "device": "cpu",
                          "parameters": {"width": 16, "layers": 1, "heads": 2, "learning_rate": 0.001}}
                prediction = MODELS[family](recipe).predict(window)
                self.assertEqual(prediction.shape, (2,))
                self.assertTrue(np.isfinite(prediction).all())

    def family_fixture(self, families, selection_cap=None):
        for hour, base in ((0, 10000), (2, 20000)):
            start = self.t0 + hour * self.hour
            if hour == 0:
                start += self.hour - 900_000_000
            else:
                start += 10_000_000
            rows = self.snapshot(start, base)
            for i in range(1, 49):
                stamp = start + i * 10_000_000
                rows.extend([self.update(stamp, base, i % 2), self.update(stamp, base - 1, i + 1)])
            self.put(hour, rows)
        # Second train hour is declared missing. Both complete histories and
        # their endpoints lie in the first hour.
        data = self.prepare("data")
        preset = Path(__file__).resolve().parents[1] / "src/inference_baselines/configs/kraken-family-pilot.json"
        config = json.loads(preset.read_text())
        config["recipes"] = [recipe for recipe in config["recipes"] if recipe["family"] in families]
        if selection_cap is not None:
            config["selection_cap"] = selection_cap
        config_path = self.root / "recipes.json"
        config_path.write_text(json.dumps(config))
        run = self.root / "family-run"
        self.invoke("train", "--data", data, "--config", config_path, "--output", run)
        report = json.loads((run / "run.json").read_text())
        verified = json.loads(self.invoke("verify", "--run", run).stdout)
        self.assertEqual(set(verified), families)
        expected = np.load(run / "validation-targets.npy")
        self.assertGreater(len(expected), 0)
        for family in families | {"zero"}:
            with self.subTest(family=family):
                self.assertEqual(report["models"][family]["status"], "completed")
                predictions = np.load(run / family / "predictions.npy")
                for field in ("id", "endpoint", "target_bps"):
                    np.testing.assert_array_equal(predictions[field], expected[field])
                self.assertTrue(np.isfinite(predictions["prediction_bps"]).all())
        return run, report

    def test_native_replay_pairs_one_kraken_checkpoint_across_runtimes(self):
        headers = Path(os.environ.get("ORT_INCLUDE_DIR", "/nonexistent"))
        if not (headers / "onnxruntime_cxx_api.h").is_file():
            self.skipTest("Native replay requires ORT_INCLUDE_DIR")
        from inference_baselines.replay.trace import UINT64

        run, _ = self.family_fixture({"mlp"})
        trace = self.root / "trace"
        trace.mkdir()
        schedule = trace / "arrivals.bin"
        arrivals = [995000000, 1000000000, 1000000000, 1000000001, 2000000010]
        schedule.write_bytes(b"".join(UINT64.pack(t) for t in arrivals))
        (trace / "trace.json").write_text(json.dumps({
            "version": 1, "trigger_count": len(arrivals), "schedule_sha256": digest(schedule),
        }))
        output = self.root / "timing"
        result = subprocess.run([sys.executable, "-m", "inference_baselines.replay", "run-kraken",
                                 "--trace", str(trace), "--data", str(self.root / "data"),
                                 "--model-run", str(run), "--recipe", "mlp", "--cpu",
                                 str(min(os.sched_getaffinity(0))), "--warmup", "2",
                                 "--output", str(output)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((output / "run.json").read_text())
        self.assertEqual(report["scored_distinct"], 3)
        self.assertEqual(len(report["captures"]), 12)
        self.assertEqual(len(report["paired_forecasts"]), 6)
        self.assertEqual({job["backend"] for job in report["captures"]}, {"native-mlp", "onnxruntime"})
        reference = np.load(output / "reference.npy")
        tolerance = report["workload"]["forecast_tolerance"]
        for job in report["captures"]:
            records = np.fromfile(output / job["file"], dtype="<u8").reshape(-1, 6)
            np.testing.assert_array_equal(records[:, 0], arrivals[:4])
            np.testing.assert_allclose(records[:, -1].astype("<u4").view("<f4"), reference, **tolerance)
            self.assertEqual(job["completed"], 4)
        ids = np.load(output / "mapping.npy")
        np.testing.assert_array_equal(ids["trace_id"], [0, 1, 2, 3])
        self.assertTrue(np.all(np.diff(ids["kraken_id"]) > 0))

    def test_native_replay_runs_neural_families_with_matched_inputs(self):
        headers = Path(os.environ.get("ORT_INCLUDE_DIR", "/nonexistent"))
        if not (headers / "onnxruntime_cxx_api.h").is_file():
            self.skipTest("Native replay requires ORT_INCLUDE_DIR")
        from inference_baselines.replay.trace import UINT64

        families = ("mlp", "mlplob", "tcn", "gru", "tlob")
        run, _ = self.family_fixture(set(families))
        trace = self.root / "trace"
        trace.mkdir()
        schedule = trace / "arrivals.bin"
        arrivals = [995000000, 1000000000, 1000000000, 1000000001, 2000000010]
        schedule.write_bytes(b"".join(UINT64.pack(t) for t in arrivals))
        (trace / "trace.json").write_text(json.dumps({
            "version": 1, "trigger_count": len(arrivals), "schedule_sha256": digest(schedule),
        }))
        cpu = str(min(os.sched_getaffinity(0)))
        common = [sys.executable, "-m", "inference_baselines.replay", "run-kraken",
                  "--trace", str(trace), "--data", str(self.root / "data"),
                  "--model-run", str(run), "--cpu", cpu, "--warmup", "2"]

        rejected = subprocess.run([*common, "--recipe", "mlplob", "--backend", "native-mlp",
                                   "--output", str(self.root / "bad-backend")],
                                  capture_output=True, text=True, timeout=60)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("does not support family mlplob", rejected.stderr)
        self.assertFalse((self.root / "bad-backend").exists())

        outputs = {}
        for recipe in families:
            extra = ["--backend", "onnxruntime"] if recipe == "mlp" else []
            out = self.root / f"timing-{recipe}"
            result = subprocess.run([*common, "--recipe", recipe, *extra, "--output", str(out)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((out / "run.json").read_text())
            self.assertEqual(report["scored_distinct"], 3)
            self.assertEqual(len(report["captures"]), 6)
            self.assertEqual(report["paired_forecasts"], [])
            self.assertEqual({job["backend"] for job in report["captures"]}, {"onnxruntime"})
            self.assertEqual(report["workload"]["backends"], ["onnxruntime"])
            self.assertFalse((out / "weights.bin").exists())
            reference = np.load(out / "reference.npy")
            tolerance = report["workload"]["forecast_tolerance"]
            for job in report["captures"]:
                records = np.fromfile(out / job["file"], dtype="<u8").reshape(-1, 6)
                np.testing.assert_array_equal(records[:, 0], arrivals[:4])
                np.testing.assert_allclose(records[:, -1].astype("<u4").view("<f4"), reference, **tolerance)
                self.assertEqual(job["completed"], 4)
            outputs[recipe] = out

        for recipe in families[1:]:
            for shared in ("inputs.bin", "schedule.bin", "mapping.npy"):
                self.assertEqual(digest(outputs["mlp"] / shared), digest(outputs[recipe] / shared))

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "Trees extra is required")
    def test_native_replay_pairs_tabular_anchors_across_runtimes(self):
        headers = Path(os.environ.get("ORT_INCLUDE_DIR", "/nonexistent"))
        if not (headers / "onnxruntime_cxx_api.h").is_file():
            self.skipTest("Native replay requires ORT_INCLUDE_DIR")
        from inference_baselines.replay.trace import UINT64

        run, _ = self.family_fixture({"ridge", "catboost"})
        trace = self.root / "trace"
        trace.mkdir()
        schedule = trace / "arrivals.bin"
        arrivals = [995000000, 1000000000, 1000000000, 1000000001, 2000000010]
        schedule.write_bytes(b"".join(UINT64.pack(t) for t in arrivals))
        (trace / "trace.json").write_text(json.dumps({
            "version": 1, "trigger_count": len(arrivals), "schedule_sha256": digest(schedule),
        }))
        cpu = str(min(os.sched_getaffinity(0)))
        common = [sys.executable, "-m", "inference_baselines.replay", "run-kraken",
                  "--trace", str(trace), "--data", str(self.root / "data"),
                  "--model-run", str(run), "--cpu", cpu, "--warmup", "2"]
        outputs = {}
        for recipe, expected_backends in (("ridge", {"native-ridge", "onnxruntime"}),
                                          ("catboost", {"native-catboost", "onnxruntime"})):
            out = self.root / f"timing-{recipe}"
            result = subprocess.run([*common, "--recipe", recipe, "--output", str(out)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((out / "run.json").read_text())
            self.assertEqual(report["scored_distinct"], 3)
            self.assertEqual(len(report["captures"]), 12)
            self.assertEqual(len(report["paired_forecasts"]), 6)
            self.assertEqual({job["backend"] for job in report["captures"]}, expected_backends)
            reference = np.load(out / "reference.npy")
            tolerance = report["workload"]["forecast_tolerance"]
            for job in report["captures"]:
                records = np.fromfile(out / job["file"], dtype="<u8").reshape(-1, 6)
                np.testing.assert_array_equal(records[:, 0], arrivals[:4])
                np.testing.assert_allclose(records[:, -1].astype("<u4").view("<f4"), reference, **tolerance)
                self.assertEqual(job["completed"], 4)
            outputs[recipe] = out
        for shared in ("inputs.bin", "schedule.bin", "mapping.npy"):
            self.assertEqual(digest(outputs["ridge"] / shared), digest(outputs["catboost"] / shared))

    def test_preset_neural_recipes_train_and_reload_with_matched_targets(self):
        self.family_fixture({"ridge", "mlp", "mlplob", "tcn", "gru", "tlob"})

    def test_checkpoint_selection_subset_preserves_full_validation_forecasts(self):
        families = {"mlp"}
        if importlib.util.find_spec("catboost"):
            families.add("catboost")
        run, report = self.family_fixture(families, selection_cap=5)
        full = np.load(run / "validation-targets.npy")
        selected = np.load(run / "selection-targets.npy")
        expected = full[np.linspace(0, len(full) - 1, 5, dtype=np.int64)]
        np.testing.assert_array_equal(selected, expected)
        self.assertEqual(report["checkpoint_selection"]["count"], len(selected))
        for family in families:
            forecast = np.load(run / family / "predictions.npy")
            choose = np.searchsorted(full["id"], selected["id"])
            mse = float(np.mean((forecast["prediction_bps"][choose] - selected["target_bps"])**2))
            fit = report["models"][family]["fit"]
            curve = fit["epochs"] if family == "mlp" else fit["curve"]
            self.assertAlmostEqual(mse, min(row["validation_mse"] for row in curve), places=5)
            self.assertEqual(len(forecast), len(full))

    def test_neural_patience_keeps_best_epoch_through_plateau(self):
        from types import SimpleNamespace
        from inference_baselines.kraken.models import MLP

        recipe = {"history": 1, "seed": 42, "device": "cpu", "batch_size": 1,
                  "epochs": 10, "patience": 2,
                  "parameters": {"width": 4, "learning_rate": 0.001}}
        sample = np.zeros((1, 1, 40), dtype=np.float32)
        train = SimpleNamespace(targets=[0], batch=lambda _: (sample, np.zeros(1)))
        losses = iter([2.0, 1.0, 1.0, 1.01])
        fit = MLP(recipe).fit(train, None, lambda *_: next(losses), deadline=float("inf"))
        self.assertEqual(fit.status, "completed")
        self.assertEqual(fit.details["selected_epoch"], 2)
        self.assertEqual(len(fit.details["epochs"]), 4)

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "Trees extra is required")
    def test_catboost_native_checkpoint_reloads_with_matched_targets(self):
        run, report = self.family_fixture({"catboost"})
        self.assertIn("catboost", report["bindings"]["software"]["dependency_versions"])
        fit = report["models"]["catboost"]["fit"]
        self.assertEqual(len(fit["curve"]), fit["iterations"])
        selected = min(fit["curve"], key=lambda row: row["validation_mse"])
        self.assertEqual(selected["iteration"], fit["selected_iteration"])
        self.assertTrue(all(np.isfinite(row["training_mse"]) for row in fit["curve"]))
        with np.load(run / "catboost/model.npz", allow_pickle=False) as checkpoint:
            self.assertEqual(checkpoint["cbm"].dtype, np.dtype("uint8"))

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "Trees extra is required")
    def test_catboost_patience_retains_the_best_tree_count(self):
        from types import SimpleNamespace
        from inference_baselines.kraken.models import CatBoost

        feature = np.linspace(-1, 1, 128, dtype=np.float32)
        x = np.broadcast_to(feature[:, None, None], (len(feature), 1, 40)).copy()
        train = SimpleNamespace(history=1, targets={"target_bps": feature},
                                batch=lambda sl: (x[sl], feature[sl]))
        validation = SimpleNamespace(history=1, targets={"target_bps": -feature},
                                     batch=lambda sl: (x[sl], -feature[sl]))
        recipe = {"epochs": 20, "patience": 3, "seed": 42, "batch_size": 32,
                  "parameters": {"depth": 2, "learning_rate": 0.1}}
        # Matrix loading uses target count, positional feature batches, and
        # named labels, just as the real disk-backed window interface does.
        for windows in (train, validation):
            targets = np.empty(len(feature), dtype=[("target_bps", "f8")])
            targets["target_bps"] = windows.targets["target_bps"]
            windows.targets = targets
        fit = CatBoost(recipe).fit(train, validation, None, deadline=float("inf"))
        self.assertEqual(fit.status, "completed")
        self.assertEqual(fit.details["stop_reason"], "patience")
        self.assertEqual(fit.details["tree_count"], 1)
        self.assertEqual(fit.details["iterations"], 4)

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "Trees extra is required")
    def test_catboost_retains_curve_when_round_expires_fit(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from inference_baselines.kraken.models import CatBoost, CatBoostDeadline

        recipe = {"epochs": 3, "seed": 42, "batch_size": 4,
                  "parameters": {"depth": 2, "learning_rate": 0.1}}
        x = np.arange(160, dtype=np.float32).reshape(4, 1, 40)
        targets = np.zeros(4, dtype=[("target_bps", "f8")])
        targets["target_bps"] = np.arange(4)
        windows = SimpleNamespace(history=1, targets=targets,
                                  batch=lambda sl: (x[sl], targets["target_bps"][sl]))
        clock = [0]
        after_iteration = CatBoostDeadline.after_iteration

        def expire(callback, info):
            clock[0] = 2
            return after_iteration(callback, info)

        with patch("inference_baselines.kraken.models.monotonic", side_effect=lambda: clock[0]), \
                patch.object(CatBoostDeadline, "after_iteration", expire):
            fit = CatBoost(recipe).fit(windows, windows, None, deadline=1)
        self.assertEqual(fit.status, "budget-stopped")
        self.assertIsNone(fit.state)
        self.assertEqual(fit.details["iterations"], 1)
        self.assertEqual([point["iteration"] for point in fit.details["curve"]], [1])
        self.assertTrue(np.isfinite(fit.details["curve"][0]["validation_mse"]))

    def test_sequence_recipes_reject_collapsed_mixers_and_oversized_tcn(self):
        from inference_baselines.kraken.models import MODELS

        for family in ("mlplob", "tlob"):
            recipe = {"history": 4, "batch_size": 2, "family": family,
                      "parameters": {"width": 16, "layers": 1, "heads": 2, "learning_rate": 0.001}}
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "history"):
                MODELS[family].validate(recipe)
            recipe["history"] = 16
            recipe["parameters"]["width"] = 4
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "width"):
                MODELS[family].validate(recipe)
        tcn = {"history": 64, "batch_size": 40, "family": "tcn",
               "parameters": {"width": 128, "layers": 6, "kernel_size": 7, "learning_rate": 0.001}}
        with self.assertRaisesRegex(ValueError, "padded activation budget"):
            MODELS["tcn"].validate(tcn)

    def test_weight_decay_validation_and_adamw_training(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch

        from inference_baselines.kraken.models import MLP, MODELS

        for bad in (-0.01, float("nan"), float("inf")):
            for family in ("mlp", "gru"):
                recipe = {"history": 16, "batch_size": 4, "family": family,
                          "parameters": {"width": 8, "layers": 1, "learning_rate": 0.001, "weight_decay": bad}}
                with self.subTest(family=family, bad=bad), self.assertRaisesRegex(ValueError, "Weight decay"):
                    MODELS[family].validate(recipe)

        sample = np.ones((4, 1, 40), dtype=np.float32)
        target = np.ones(4, dtype=np.float64)
        train = SimpleNamespace(targets=target, batch=lambda sl: (sample[sl], target[sl]))
        base_recipe = {"history": 1, "seed": 42, "device": "cpu", "batch_size": 4, "epochs": 2,
                       "parameters": {"width": 4, "learning_rate": 0.01}}

        with patch("torch.optim.Adam", wraps=torch.optim.Adam) as adam_spy, \
                patch("torch.optim.AdamW", wraps=torch.optim.AdamW) as adamw_spy:
            fit_default = MLP(base_recipe).fit(train, None, lambda *_: 1.0, deadline=float("inf"))
            self.assertEqual(adam_spy.call_count, 1)
            self.assertEqual(adamw_spy.call_count, 0)

            zero_recipe = {**base_recipe, "parameters": {**base_recipe["parameters"], "weight_decay": 0.0}}
            fit_zero = MLP(zero_recipe).fit(train, None, lambda *_: 1.0, deadline=float("inf"))
            self.assertEqual(adam_spy.call_count, 2)
            self.assertEqual(adamw_spy.call_count, 0)

            decay_recipe = {**base_recipe, "parameters": {**base_recipe["parameters"], "weight_decay": 0.1}}
            fit_decay = MLP(decay_recipe).fit(train, None, lambda *_: 1.0, deadline=float("inf"))
            self.assertEqual(adam_spy.call_count, 2)
            self.assertEqual(adamw_spy.call_count, 1)

        self.assertEqual(fit_default.status, "completed")
        self.assertEqual(fit_decay.status, "completed")
        for key in fit_default.state:
            np.testing.assert_array_equal(fit_default.state[key], fit_zero.state[key])
        self.assertTrue(any(not np.array_equal(fit_default.state[k], fit_decay.state[k]) for k in fit_default.state))

    def test_temporal_features_are_causal_normalized_and_reloaded(self):
        from inference_baselines.kraken.data import Dataset, Windows

        for hour, base in ((0, 10000), (2, 20000)):
            start = self.t0 + hour * self.hour + (self.hour - 900_000_000 if hour == 0 else 10_000_000)
            rows = self.snapshot(start, base)
            for i in range(1, 35):
                stamp = start + i * 10_000_000
                rows.extend([self.update(stamp, base, i % 2),
                             self.update(stamp, base - 1, i + 1)])
            self.put(hour, rows)
        data = self.prepare("data")
        preset = Path(__file__).resolve().parents[1] / "src/inference_baselines/configs/kraken-family-pilot.json"
        config = json.loads(preset.read_text())
        families = {"ridge", "mlp", "mlplob", "tcn", "gru", "tlob"}
        if importlib.util.find_spec("catboost"):
            families.add("catboost")
        config["temporal_features"] = True
        config["recipes"] = [r for r in config["recipes"] if r["family"] in families]
        config_path = self.root / "recipes-temporal.json"
        config_path.write_text(json.dumps(config))
        run = self.root / "temporal-run"
        self.invoke("train", "--data", data, "--config", config_path, "--output", run)
        report = json.loads((run / "run.json").read_text())
        normalizer = json.loads((run / "normalizer.json").read_text())
        self.assertEqual(len(normalizer["features"]), 42)
        self.assertEqual(normalizer["features"][-2:], ["delta_mid_bps", "log1p_dt_ms"])
        self.assertEqual(len(normalizer["mean"]), 42)
        self.assertEqual(len(normalizer["scale"]), 42)
        for family in families:
            self.assertEqual(report["models"][family]["status"], "completed")
            self.assertEqual(report["models"][family]["input_shape"][1], 42)
        corpus = Dataset(data)
        val_targets = np.load(run / "validation-targets.npy")
        win = Windows(corpus.shards["validation"], val_targets, normalizer, 16, temporal_features=True)
        raw = win.raw(slice(0, 2))
        self.assertEqual(raw.shape, (2, 16, 42))
        np.testing.assert_array_equal(raw[:, 0, 40:], 0.0)
        rows = val_targets["row"][0] + np.arange(-15, 1)
        expected_dmid = (10000.0 * np.log(corpus.shards["validation"]["mid"][rows[1:]]
                                          / corpus.shards["validation"]["mid"][rows[:-1]])).astype(np.float32)
        expected_dt = np.log1p((corpus.shards["validation"]["time"][rows[1:]]
                                - corpus.shards["validation"]["time"][rows[:-1]]) / 1e6).astype(np.float32)
        np.testing.assert_allclose(raw[0, 1:, 40], expected_dmid, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(raw[0, 1:, 41], expected_dt, rtol=1e-6, atol=1e-6)
        verified = json.loads(self.invoke("verify", "--run", run).stdout)
        self.assertEqual(set(verified), families)

    def test_neural_training_options_validation_and_fit(self):
        from types import SimpleNamespace

        from inference_baselines.kraken.models import MODELS

        base = {"history": 16, "batch_size": 4, "seed": 42, "device": "cpu", "epochs": 3,
                "parameters": {"width": 8, "layers": 1, "kernel_size": 3, "heads": 2, "learning_rate": 0.001}}
        for bad_key, bad_val in (("lr_schedule", "linear"), ("grad_clip", 0.0), ("loss", "l1"),
                                 ("huber_delta", -1.0), ("dropout", 0.95)):
            recipe = {**base, "family": "gru", "parameters": {**base["parameters"], bad_key: bad_val}}
            with self.subTest(bad_key=bad_key), self.assertRaises(ValueError):
                MODELS["gru"].validate(recipe)

        sample = np.ones((4, 16, 42), dtype=np.float32)
        target = np.array([0.0, 0.5, -0.5, 2.0], dtype=np.float64)
        train = SimpleNamespace(targets=target, batch=lambda sl: (sample[sl], target[sl]))
        opts = {"weight_decay": 1e-3, "lr_schedule": "cosine", "grad_clip": 1.0,
                "loss": "huber", "huber_delta": 0.5, "dropout": 0.1}
        for family in ("mlp", "gru", "tcn", "mlplob", "tlob"):
            with self.subTest(family=family):
                recipe = {**base, "family": family, "parameters": {**base["parameters"], **opts}}
                MODELS[family].validate(recipe, n_features=42)
                model = MODELS[family](recipe, n_features=42)
                fit = model.fit(train, None, lambda *_: 0.1, deadline=float("inf"))
                self.assertEqual(fit.status, "completed")
                reloaded = MODELS[family](recipe, fit.state, n_features=42)
                pred = reloaded.predict(sample)
                self.assertEqual(pred.shape, (4,))
                self.assertTrue(np.isfinite(pred).all())

    def test_bad_source_hash_does_not_publish_dataset(self):
        self.fixture()
        with (self.root / "kraken_spot/2026-01-08/00/BTC_USD_orderbook.parquet").open("ab") as out:
            out.write(b"corruption")
        config = self.root / "source.json"
        config.write_text(json.dumps(self.plan))
        output = self.root / "data"
        result = self.invoke("prepare", "--source", config, "--output", output, ok=False)
        self.assertIn("SHA256", result.stderr)
        self.assertFalse(output.exists())
