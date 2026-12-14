"""Reconstruct FIFO and summarize immutable captures."""

import csv
from dataclasses import dataclass
import gzip
import io
from statistics import median

from ..common import digest, read_json, write_json
from .run import RECORD, planned_jobs
from .trace import UINT64, quantiles


@dataclass(frozen=True, slots=True)
class Observation:
    start: int
    model_start: int
    decision_ns: int
    occupied_until: int
    decision: int


@dataclass(frozen=True, slots=True)
class Request:
    arrival: int
    start: int
    model_start: int
    completion: int
    worker_release: int
    decision: int

    @property
    def queue_ns(self):
        return self.start - self.arrival

    @property
    def latency_ns(self):
        return self.completion - self.arrival

    @property
    def service_ns(self):
        return self.completion - self.start


def fifo(arrivals, observations, *, include_bookkeeping=False):
    release = 0
    result = []
    for arrival, measured in zip(arrivals, observations, strict=True):
        start = max(arrival, release)
        completion = start + measured.decision_ns - measured.start
        release = completion
        if include_bookkeeping:
            release += measured.occupied_until - measured.decision_ns
        result.append(Request(arrival, start, start + measured.model_start - measured.start,
                              completion, release, measured.decision))
    return result


def read_records(root, job, hashes, arrivals):
    raw = root / job["file"]
    if digest(raw) != hashes[job["file"]]:
        raise ValueError(f"record hash mismatch: {raw.name}")
    observations = []
    previous_release = 0
    for arrival, row in zip(arrivals, RECORD.iter_unpack(raw.read_bytes()), strict=True):
        if row[0] != arrival:
            raise ValueError(f"captured arrival offset differs from the schedule in {raw.name}")
        info = Observation(*row[1:])
        if not (previous_release <= info.start <= info.model_start <= info.decision_ns <= info.occupied_until):
            raise ValueError(f"inconsistent stage clocks in {raw.name}")
        observations.append(info)
        previous_release = info.occupied_until
    if len(observations) != job["scheduled"]:
        raise ValueError(f"request count mismatch in {raw.name}")
    return observations


def paced_requests(arrivals, observations):
    origin = arrivals[0]
    requests = []
    for arrival, measured in zip(arrivals, observations, strict=True):
        if measured.start + origin < arrival:
            raise ValueError("paced worker started a request before its scheduled arrival")
        requests.append(Request(arrival, measured.start + origin, measured.model_start + origin,
                                measured.decision_ns + origin, measured.occupied_until + origin,
                                measured.decision))
    return requests


def prior_worker_waits(requests):
    """Time before the preceding FIFO request released the worker."""
    previous_release = 0
    for request in requests:
        yield max(0, previous_release - request.arrival)
        previous_release = request.worker_release


def peak_backlog(requests):
    """Count pending requests at each arrival, excluding one already in service."""
    next_started = peak = 0
    for arrived, request in enumerate(requests, 1):
        while next_started < arrived and requests[next_started].start <= request.arrival:
            next_started += 1
        peak = max(peak, arrived - next_started)
    return peak


def summary(requests, lead_count=0):
    scored = requests[lead_count:]
    prior_wait = list(prior_worker_waits(requests))[lead_count:]
    return {
        "count": len(scored), "scheduled": len(requests), "started": len(requests),
        "completed": len(requests), "lead_in_count": lead_count,
        "delayed_dispatch_count": sum(row.queue_ns > 0 for row in scored),
        "blocked_by_prior_work_count": sum(wait > 0 for wait in prior_wait),
        "peak_pending_at_arrival": peak_backlog(requests),
        "drain_ns": requests[-1].completion - requests[-1].arrival,
        "queue_ns": quantiles(row.queue_ns for row in scored),
        "prior_work_wait_ns": quantiles(prior_wait),
        "dispatch_delay_ns": quantiles(row.queue_ns - wait for row, wait in
                                       zip(scored, prior_wait, strict=True)),
        "service_ns": quantiles(row.service_ns for row in scored),
        "worker_occupancy_ns": quantiles(row.worker_release - row.start for row in scored),
        "latency_ns": quantiles(row.latency_ns for row in scored),
    }


def write_requests(writer, requests, repeat, name, mode, backend, stamps, window):
    for index, (row, prior_wait) in enumerate(
        zip(requests, prior_worker_waits(requests), strict=True), window["first"]
    ):
        writer.writerow((repeat, name, mode, backend, stamps, index, int(index >= window["scored"]),
                         row.arrival, row.start, row.model_start, row.completion, row.worker_release,
                         row.queue_ns, prior_wait, row.queue_ns - prior_wait,
                         row.service_ns, row.latency_ns, row.decision))


def validation(pooled, tolerance, distinct):
    results = {}
    for key in ("p50", "p99", "p999"):
        actual = [pair["paced_latency_ns"][key] for pair in pooled]
        predicted = [pair["offline_latency_ns"][key] for pair in pooled]
        difference = median(abs(a - b) for a, b in zip(actual, predicted, strict=True))
        threshold = max(tolerance["absolute_ns"], median(actual) * tolerance["relative_percent"] / 100)
        status = "within-tolerance" if difference <= threshold else "outside-tolerance"
        if key == "p999" and distinct < tolerance["p999_distinct_minimum"]:
            status = "under-sampled"
        results[key] = {"status": status, "median_paired_absolute_difference_ns": difference,
                        "tolerance_ns": threshold, "median_paced_ns": median(actual),
                        "median_offline_ns": median(predicted)}
    return results


def report(root, output):
    status = read_json(root / "status.json")
    if status["status"] != "completed":
        raise ValueError(f"run is incomplete: {status}")
    run_file = root / "run.json"
    if digest(run_file) != status["run_sha256"]:
        raise ValueError("run manifest hash mismatch")
    manifest = read_json(run_file)
    schedule = root / "schedule.bin"
    if digest(schedule) != manifest["trace"]["schedule_sha256"]:
        raise ValueError("retained schedule hash mismatch")
    arrivals = [row[0] for row in UINT64.iter_unpack(schedule.read_bytes())]
    if manifest["version"] != 1 or len(arrivals) != manifest["trace"]["trigger_count"]:
        raise ValueError("invalid run version or retained schedule count")
    segments = manifest["segments"]
    scored_ids = set()
    for window in segments.values():
        first, scored, stop = window["first"], window["scored"], window["stop"]
        if not 0 <= first <= scored < stop <= len(arrivals):
            raise ValueError("invalid validation segment bounds")
        scored_ids.update(range(scored, stop))
    if not segments or len(scored_ids) != sum(w["stop"] - w["scored"] for w in segments.values()):
        raise ValueError("scored segment windows must be present and disjoint")
    distinct = len(scored_ids)
    expected = list(planned_jobs(segments, len(arrivals), manifest["repeats"]))
    if (manifest["repeats"] < 3 or expected != manifest["jobs"]
        or status["completed_jobs"] != len(expected)
        or set(status["record_sha256"]) != {job["file"] for job in expected}):
        raise ValueError("incomplete or inconsistent paired job matrix")
    by_repeat = {repeat: [] for repeat in range(manifest["repeats"])}
    for job in expected:
        by_repeat[job["repeat"]].append(job)

    output.mkdir()
    progress = output / "status.json"
    write_json(progress, {"status": "running"})
    full, segment_summaries, pooled = [], [], []
    try:
        with (
            (output / "requests.csv.gz").open("wb") as target,
            gzip.GzipFile(filename="", fileobj=target, mode="wb", compresslevel=1, mtime=0) as compressed,
            io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
        ):
            writer = csv.writer(stream)
            writer.writerow(("repeat", "segment", "mode", "backend", "stamps", "id", "scored",
                             "arrival_ns", "start_ns", "model_start_ns", "completion_ns",
                             "worker_release_ns", "queue_ns", "prior_work_wait_ns", "dispatch_delay_ns",
                             "service_ns", "latency_ns", "decision"))
            for repeat, jobs in sorted(by_repeat.items()):
                whole = next(job for job in jobs if job["segment"] == "full")
                service = read_records(root, whole, status["record_sha256"], arrivals)
                requests = fifo(arrivals, service)
                full.append({"repeat": repeat, **summary(requests)})
                write_requests(writer, requests, repeat, "full", "offline", "mlp", "detail",
                               {"first": 0, "scored": 0})
                del requests
                full[-1]["with_worker_bookkeeping"] = summary(
                    fifo(arrivals, service, include_bookkeeping=True)
                )

                offline_tails, paced_tails = [], []
                for name, window in segments.items():
                    first, stop = window["first"], window["stop"]
                    lead_count = window["scored"] - first
                    segment_arrivals = arrivals[first:stop]
                    matched = next(job for job in jobs if job["segment"] == name
                                   and job["mode"] == "back-to-back")
                    segment_service = read_records(root, matched, status["record_sha256"], segment_arrivals)
                    offline = fifo(segment_arrivals, segment_service)
                    with_bookkeeping = fifo(segment_arrivals, segment_service, include_bookkeeping=True)
                    offline_tails.extend(row.latency_ns for row in offline[lead_count:])
                    write_requests(writer, offline, repeat, name, "offline", "mlp", "detail", window)
                    write_requests(writer, with_bookkeeping, repeat, name, "offline-with-bookkeeping",
                                   "mlp", "detail", window)
                    comparisons = {
                        "repeat": repeat, "segment": name, "regime": window["regime"],
                        "scored_count": stop - window["scored"],
                        "offline_with_worker_bookkeeping": summary(with_bookkeeping, lead_count),
                        "sample_adequacy": {
                            "p99_upper_one_percent_observations": (stop - window["scored"]) // 100,
                            "p999_meets_pilot_minimum": stop - window["scored"]
                            >= manifest["tolerance"]["p999_distinct_minimum"],
                        },
                    }
                    for job in jobs:
                        if job["segment"] != name or job["mode"] != "paced":
                            continue
                        captured = read_records(root, job, status["record_sha256"], segment_arrivals)
                        requests = paced_requests(segment_arrivals, captured)
                        if job["backend"] == "mlp":
                            if any(a.decision != b.decision for a, b in zip(requests, offline, strict=True)):
                                raise ValueError(f"paired model decisions differ in {job['file']}")
                            if job["stamps"] == "detail":
                                paced_tails.extend(row.latency_ns for row in requests[lead_count:])
                        write_requests(writer, requests, repeat, name, "paced", job["backend"],
                                       job["stamps"], window)
                        comparisons[f"paced_{job['backend']}_{job['stamps']}"] = summary(requests, lead_count)
                    comparisons["offline"] = summary(offline, lead_count)
                    segment_summaries.append(comparisons)
                pooled.append({"repeat": repeat, "scored_count": len(paced_tails),
                               "offline_latency_ns": quantiles(offline_tails),
                               "paced_latency_ns": quantiles(paced_tails)})
        write_json(output / "summary.json", {
            "version": 1, "run_sha256": status["run_sha256"], "trace": manifest["trace"],
            "full_session_offline": full, "segments": segment_summaries,
            "pooled_segment_repeats": pooled, "scored_distinct": distinct,
            "validation": validation(pooled, manifest["tolerance"], distinct),
            "requests_sha256": digest(output / "requests.csv.gz"),
            "method": {
                "quantile": "nearest rank; compare median absolute difference within paired repeats",
                "scope": "validation applies to the selected segments on this host",
                "offline": "prior decision completion advances the primary FIFO",
                "pairing": "paced and back-to-back jobs share the same segment inputs and warm-up",
                "offline_with_worker_bookkeeping": "sensitivity variant advances FIFO at recorded worker release",
                "reduced_stamps": "start and completion only; model start and occupancy are proxies",
                "queue_ns": "total arrival-to-start delay; prior work and residual dispatch delay are recorded separately",
                "peak_pending": "sampled at arrivals, includes ready requests awaiting dispatch but excludes in-service work",
            },
        })
        write_json(progress, {"status": "completed"})
    except (Exception, KeyboardInterrupt) as error:
        write_json(progress, {"status": "failed", "reason": str(error)})
        raise
