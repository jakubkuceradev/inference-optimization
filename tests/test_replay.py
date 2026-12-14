import csv
import gzip
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from inference_baselines.common import digest
from inference_baselines.locking import activity, lock
from inference_baselines.replay.report import Observation, fifo, paced_requests, summary


class ReplayTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, *args, succeeds=True):
        result = subprocess.run(
            [sys.executable, "-m", "inference_baselines.replay", *map(str, args)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode == 0, succeeds, result.stderr)
        return result

    def source(self, timestamps, prices):
        messages = self.root / "sample_message_10.csv"
        book = self.root / "sample_orderbook_10.csv"
        messages.write_text("".join(f"{time},1,1,1,100,1\n" for time in timestamps))
        book.write_text("".join(",".join(map(str, [price, 1, 90, 1] * 10)) + "\n" for price in prices))
        return "--messages", messages, "--book", book

    def test_busy_only_selection_accepts_one_nonempty_window(self):
        from inference_baselines.replay.trace import select_segments

        arrivals = [1000, 1000, 1050]
        window = select_segments(arrivals, 100, 0, busy_only=True)["busy"]
        self.assertEqual((window["first"], window["scored"], window["stop"]), (0, 0, 3))
        with self.assertRaisesRegex(ValueError, "at least two"):
            select_segments(arrivals, 100, 0)

    def test_cli_bulk_work_respects_an_active_measurement_lock(self):
        source = self.source(["34200", "34201"], [100, 101])
        with activity(measurement=True):
            for args in (("prepare", *source), ("report", "--run", self.root / "missing"),
                         ("run", "--trace", self.root / "missing",
                          "--cpu", min(os.sched_getaffinity(0)))):
                with self.subTest(command=args[0]):
                    output = self.root / f"{args[0]}-blocked"
                    result = self.cli(*args, "--output", output, succeeds=False)
                    self.assertIn("activity is locked", result.stderr)
                    self.assertFalse(output.exists())
            for worker_args in ([], ["--worker"]):
                with self.subTest(study_worker=bool(worker_args)):
                    result = subprocess.run(
                        [sys.executable, "-m", "inference_baselines.study.cli", "benchmark",
                         "--study", str(self.root / "missing"), "--device", "cpu",
                         "--cpu", str(min(os.sched_getaffinity(0))), *worker_args],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("activity is locked", result.stderr)

    def test_inherited_activity_lock_outlives_the_coordinator(self):
        coordinator = """
import subprocess
import sys
from inference_baselines.locking import lock

with lock(sys.argv[1]) as lease:
    subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                     stdin=int(sys.argv[2]), stdout=subprocess.DEVNULL,
                     pass_fds=(lease,))
    print("ready", flush=True)
    sys.stdin.readline()
"""
        for killed in (False, True):
            with self.subTest(killed=killed):
                path = self.root / f"lease-{killed}.lock"
                reader, writer = os.pipe()
                process = None
                try:
                    process = subprocess.Popen(
                        [sys.executable, "-c", coordinator, str(path), str(reader)],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                        pass_fds=(reader,),
                    )
                    readable, _, _ = select.select([process.stdout], [], [], 5)
                    self.assertTrue(readable, "coordinator did not start its worker")
                    self.assertEqual(process.stdout.readline().strip(), "ready")
                    if killed:
                        process.kill()
                    else:
                        process.stdin.close()
                    expected = -signal.SIGKILL if killed else 0
                    self.assertEqual(process.wait(timeout=5), expected)
                    with self.assertRaisesRegex(RuntimeError, "activity is locked"):
                        with lock(path):
                            pass
                finally:
                    os.close(reader)
                    os.close(writer)
                    if process is not None:
                        try:
                            if process.poll() is None:
                                process.kill()
                                process.wait(timeout=5)
                        finally:
                            process.stdin.close()
                            process.stdout.close()
                    deadline = time.monotonic() + 5
                    while True:
                        try:
                            with lock(path):
                                break
                        except RuntimeError:
                            if time.monotonic() >= deadline:
                                self.fail("worker did not release its inherited lock")
                            time.sleep(0.05)

    def test_prepare_rejects_output_inside_another_checkout(self):
        checkout = self.root / "other-checkout"
        subprocess.run(["git", "init", "--quiet", str(checkout)], check=True,
                       capture_output=True, timeout=10)
        output = checkout / "trace"
        source = self.source(["34200", "34201"], [100, 101])
        result = self.cli("prepare", *source, "--output", output, succeeds=False)
        self.assertIn("outside every checkout", result.stderr)
        self.assertFalse(output.exists())

    def test_prepare_preserves_ns_and_coalesces_final_state(self):
        source = self.source(["34200.0", "34200.000000001", "34200.000000001",
                              "34200.000000003004", "34200.000000005", "57600.000000001"],
                             [100, 101, 100, 102, 103, 104])
        path = self.root / "trace"
        self.cli("prepare", *source, "--output", path)
        manifest = json.loads((path / "trace.json").read_text())
        self.assertEqual(manifest["initial_book"][0], 100)
        self.assertEqual(manifest["trigger_count"], 2)
        self.assertEqual(manifest["source_rows"], 6)
        self.assertEqual(manifest["max_timestamp_rounding_ps"], 4)
        self.assertEqual((path / "arrivals.bin").read_bytes(), bytes.fromhex(
            "0300000000000000 0500000000000000"))

    def test_prepare_rejects_misaligned_rows_and_nonmonotone_clocks(self):
        for index, (timestamps, prices, error) in enumerate((
            (["34200", "34201"], [100], "row count"),
            (["34201", "34200"], [100, 101], "nonmonotone"),
        )):
            with self.subTest(error=error):
                task = self.cli("prepare", *self.source(timestamps, prices),
                                "--output", self.root / f"bad-{index}", succeeds=False)
                self.assertIn(error, task.stderr)

    def test_distinct_source_batches_keep_trigger_order_when_offsets_round_equal(self):
        path = self.root / "trace"
        source = self.source(["34200", "34200.000000001", "34200.000000001004",
                              "34200.0011"], [100, 101, 102, 103])
        self.cli("prepare", *source, "--output", path)
        manifest = json.loads((path / "trace.json").read_text())
        self.assertEqual(manifest["rounded_trigger_ties"], 1)
        self.assertEqual((path / "arrivals.bin").read_bytes()[:16], bytes.fromhex(
            "0100000000000000 0100000000000000"))
        self.cli("run", "--trace", path, "--output", self.root / "tied-run",
                 "--cpu", min(os.sched_getaffinity(0)), "--window-ms", 1, "--lead-in-ms", 0)

    def test_fifo_distinguishes_decision_completion_and_worker_release(self):
        observations = [Observation(0, 0, 6, 8, 0), Observation(8, 8, 10, 11, 0),
                        Observation(11, 11, 14, 14, 0)]
        result = fifo([0, 4, 20], observations)
        self.assertEqual([(r.queue_ns, r.latency_ns) for r in result], [(0, 6), (2, 4), (0, 3)])
        occupied = fifo([0, 4, 20], observations, include_bookkeeping=True)
        self.assertEqual([(r.queue_ns, r.latency_ns) for r in occupied], [(0, 6), (4, 6), (0, 3)])

    def test_paced_dispatch_delay_is_distinct_from_waiting_for_prior_work(self):
        observations = [Observation(3, 3, 6, 8, 0), Observation(8, 8, 9, 10, 0),
                        Observation(23, 23, 25, 27, 0)]
        result = summary(paced_requests([0, 4, 20], observations))
        self.assertEqual(result["delayed_dispatch_count"], 3)
        self.assertEqual(result["blocked_by_prior_work_count"], 1)
        self.assertEqual(result["prior_work_wait_ns"]["p99"], 4)
        self.assertEqual(result["dispatch_delay_ns"]["p99"], 3)

    def test_cli_runs_native_modes_and_regenerates_report(self):
        trace, run, report = (self.root / item for item in ("trace", "run", "report"))
        source = self.source(["34200.0001", "34200.0002", "34200.000200001",
                              "34200.0021", "34200.0022", "34200.0041"],
                             [100, 101, 102, 103, 104, 105])
        checkout = self.root / "input-checkout"
        subprocess.run(["git", "init", "--quiet", str(checkout)], check=True,
                       capture_output=True, timeout=10)
        self.cli("prepare", *source, "--output", trace)
        trace = trace.rename(checkout / trace.name)
        self.cli("run", "--trace", trace, "--output", run, "--cpu", min(os.sched_getaffinity(0)),
                 "--window-ms", 1, "--lead-in-ms", 1)
        run = run.rename(checkout / run.name)
        self.cli("report", "--run", run, "--output", report)
        summary = json.loads((report / "summary.json").read_text())
        self.assertEqual(summary["full_session_offline"][0]["count"], 5)
        self.assertEqual(summary["validation"]["p999"]["status"], "under-sampled")
        self.assertEqual(len(summary["segments"]), 9)
        self.assertEqual({row["regime"] for row in summary["segments"]}, {"busy", "quiet"})
        with gzip.open(report / "requests.csv.gz", "rt") as file:
            records = list(csv.DictReader(file))
        observed = [r for r in records if r["mode"] == "paced"]
        self.assertTrue(observed)
        self.assertTrue(any(row["paced_mlp_detail"]["peak_pending_at_arrival"] > 0
                            for row in summary["segments"] if row["segment"] == "busy"))
        for row in observed:
            self.assertGreaterEqual(int(row["queue_ns"]), 0)
            self.assertEqual(int(row["queue_ns"]),
                             int(row["prior_work_wait_ns"]) + int(row["dispatch_delay_ns"]))
            self.assertEqual(int(row["completion_ns"]) - int(row["arrival_ns"]),
                             int(row["latency_ns"]))
        self.assertTrue(any(r["backend"] == "empty" for r in records))
        self.assertTrue(any(r["stamps"] == "reduced" for r in records))
        again = self.root / "regenerated"
        self.cli("report", "--run", run, "--output", again)
        self.assertEqual(digest(report / "requests.csv.gz"), digest(again / "requests.csv.gz"))
        self.assertEqual(digest(report / "summary.json"), digest(again / "summary.json"))

        manifest = json.loads((run / "run.json").read_text())
        self.assertIn("r0-busy-back-to-back-mlp-detail.bin",
                      {job["file"] for job in manifest["jobs"]})
        raw = run / "r0-busy-paced-mlp-detail.bin"
        data = raw.read_bytes()
        raw.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        error = self.cli("report", "--run", run, "--output", self.root / "tampered", succeeds=False)
        self.assertIn("hash mismatch", error.stderr)

        status = run / "status.json"
        status_data = json.loads(status.read_text())
        status_data["record_sha256"][raw.name] = digest(raw)
        status.write_text(json.dumps(status_data))
        error = self.cli("report", "--run", run, "--output", self.root / "offset", succeeds=False)
        self.assertIn("arrival offset differs", error.stderr)

        manifest = run / "run.json"
        manifest_data = json.loads(manifest.read_text())
        manifest_data["jobs"] = manifest_data["jobs"][:-1]
        manifest.write_text(json.dumps(manifest_data))
        status_data["run_sha256"] = digest(manifest)
        status.write_text(json.dumps(status_data))
        error = self.cli("report", "--run", run, "--output", self.root / "incomplete", succeeds=False)
        self.assertIn("inconsistent paired job matrix", error.stderr)
