"""Disk-backed reconstruction and causal comparison inputs."""

from contextlib import contextmanager
from importlib.metadata import version
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..common import digest, external, read_json, write_json
from ..locking import activity, lock
from ..study.store import provenance
from .archive import MARKET, TOLERANCE, ledger_objects, ns, snapshots

ROLES = ("train", "validation")
FEATURES = tuple(f"{side}_{rank}_{field}" for side in ("bid", "ask") for rank in range(1, 11)
                 for field in ("price_offset_bps", "log1p_quantity_btc"))
TEMPORAL_FEATURES = ("delta_mid_bps", "log1p_dt_ms")


def feature_names(temporal_features=False):
    return FEATURES + TEMPORAL_FEATURES if temporal_features else FEATURES
SNAPSHOT = np.dtype([("time", "<i8"), ("segment", "<i8"), ("mid", "<f8"),
                     ("x", "<f4", (len(FEATURES),))])
TARGET = np.dtype([("row", "<i8"), ("id", "<i8"), ("endpoint", "<i8"), ("target_bps", "<f8")])
CHUNK = 65536
# April 15 and May 20 are the one-day purges before the next role.
DEVELOPMENT = {
    "train": (ns("2026-01-01T00:00:00Z"), ns("2026-04-15T00:00:00Z")),
    "validation": (ns("2026-04-16T00:00:00Z"), ns("2026-05-20T00:00:00Z")),
}


@contextmanager
def publish(output):
    output = external(output)
    with lock(output.with_name(output.name + ".lock")):
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
            stage = Path(temp) / "publish"
            stage.mkdir()
            yield stage
            stage.rename(output)


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def intervals_from(plan):
    scope = plan.get("scope", "pilot")
    if scope not in ("pilot", "development"):
        raise ValueError(f"Unrecognized data scope: {scope}")
    intervals = {}
    for role in ROLES:
        specs = plan[role] if isinstance(plan[role], list) else [plan[role]]
        if not specs:
            raise ValueError(f"At least one {role} source slice is required")
        first, last = DEVELOPMENT["train" if scope == "pilot" else role]
        previous_end = first
        intervals[role] = []
        for spec in specs:
            warmup, start, end = (ns(spec[key]) for key in ("warmup", "start", "end"))
            if not first <= warmup <= start < end <= last:
                raise ValueError(f"Source interval outside benchmark {'train' if scope == 'pilot' else role} dates")
            if warmup < previous_end:
                raise ValueError(f"{role} source slices overlap or are out of order")
            intervals[role].append((warmup, start, end))
            previous_end = end
    if intervals["train"][-1][2] > intervals["validation"][0][0]:
        raise ValueError("Training must finish before validation reconstruction begins")
    return intervals


def role_snapshots(catalog, intervals, max_gap, audit):
    offset = 0
    for interval, slice_audit in zip(intervals, audit, strict=True):
        count = 0
        for timestamp, segment, top in snapshots(catalog, interval, max_gap, slice_audit):
            count += 1
            yield timestamp, offset + segment, top
        for segment in slice_audit["segments"]:
            segment["id"] += offset
        offset += len(slice_audit["segments"])
        slice_audit["triggers"] = count


def coordinates(top):
    mid = float((top[0][0][0] + top[1][0][0]) / 2)
    features = [(float(price) / mid - 1) * 10000 if field == 0 else math.log1p(float(size))
                for side in top for price, size in side for field in (0, 1)]
    if not all(map(math.isfinite, features)) or not math.isfinite(mid) or mid <= 0:
        raise ValueError("Nonfinite Book10 coordinates")
    return mid, features


def write_snapshots(path, records, audit):
    buffer = np.empty(CHUNK, SNAPSHOT)
    count = 0
    with path.open("wb") as stream:
        for timestamp, segment, top in records:
            mid, features = coordinates(top)
            buffer[count % CHUNK] = timestamp, segment, mid, features
            count += 1
            if count % CHUNK == 0:
                buffer.tofile(stream)
        buffer[:count % CHUNK].tofile(stream)
    if not count:
        raise ValueError(f"No valid Book10 triggers for {path.stem}. Reconstruction audit: {audit}")
    return {"count": count, "sha256": digest(path)}


def prepare(source, output):
    source = Path(source).resolve()
    plan = read_json(source)
    intervals = intervals_from(plan)
    max_gap = positive_int(plan["max_gap_ns"], "max_gap_ns")
    ledgers = [source.parent / path for path in plan["ledgers"]]
    if not ledgers:
        raise ValueError("At least one acquisition ledger is required")
    catalog, evidence = ledger_objects(ledgers, (interval for role in ROLES for interval in intervals[role]))
    with activity(), publish(output) as stage:
        audit = {}
        manifest_intervals = {}
        shards = {}
        for role in ROLES:
            slice_audits = [{} for _ in intervals[role]]
            multiple = isinstance(plan[role], list)
            audit[role] = slice_audits if multiple else slice_audits[0]
            manifest_intervals[role] = intervals[role] if multiple else intervals[role][0]
            records = role_snapshots(catalog, intervals[role], max_gap, slice_audits)
            shards[role] = write_snapshots(stage / f"{role}.bin", records, audit[role])
        write_json(stage / "dataset.json", {
            "version": 1, "market": MARKET, "source_plan": plan, "intervals_ns": manifest_intervals,
            "ledgers": evidence, "audit": audit, "shards": shards, "features": FEATURES,
            "scope": plan.get("scope", "pilot"), "software": provenance(),
            "parquet_reader_version": version("pyarrow"),
            "tie_order": "stored row order within each object; conflicting levels across objects break continuity",
            "clock": "Parquet received_time; equal ns rows are coalesced",
            "hour_overlap_ns": TOLERANCE,
        })


class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = read_json(self.path / "dataset.json")
        if (self.manifest.get("version") != 1 or self.manifest.get("market") != MARKET
                or tuple(self.manifest.get("features", ())) != FEATURES):
            raise ValueError("Unknown Kraken dataset format")
        self.shards = {}
        for role in ROLES:
            path = self.path / f"{role}.bin"
            metadata = self.manifest["shards"][role]
            count = positive_int(metadata["count"], "snapshot count")
            if path.stat().st_size != count * SNAPSHOT.itemsize or digest(path) != metadata["sha256"]:
                raise ValueError(f"Snapshot shard size or SHA256 mismatch: {path}")
            self.shards[role] = np.memmap(path, dtype=SNAPSHOT, mode="r", shape=(count,))


def eligible(shard, history, horizon):
    """Yield indices where both history and future lie inside one continuous segment."""
    for start in range(history - 1, len(shard) - horizon, CHUNK):
        index = np.arange(start, min(start + CHUNK, len(shard) - horizon))
        same = shard["segment"][index - history + 1] == shard["segment"][index + horizon]
        yield index[same]


def targets(shard, history, horizon, path, cap=None):
    total = sum(len(rows) for rows in eligible(shard, history, horizon))
    if not total:
        raise ValueError(f"No eligible windows for {path.stem}")
    count = min(total, cap) if cap is not None else total
    selected = np.linspace(0, total - 1, count, dtype=np.int64) if count < total else None
    result = np.lib.format.open_memmap(path, mode="w+", dtype=TARGET, shape=(count,))
    seen = written = 0
    for indices in eligible(shard, history, horizon):
        if selected is not None:
            left, right = selected.searchsorted([seen, seen + len(indices)])
            retained = indices[selected[left:right] - seen]
        else:
            retained = indices
        seen += len(indices)
        portion = result[written:written + len(retained)]
        portion["row"] = retained
        portion["id"] = shard["time"][retained]
        portion["endpoint"] = shard["time"][retained + horizon]
        portion["target_bps"] = 10000 * np.log(shard["mid"][retained + horizon] / shard["mid"][retained])
        written += len(retained)
    result.flush()
    return result, {"eligible": total, "retained": count, "ineligible": len(shard) - total}


def normalization(shard, index, history, temporal_features=False):
    count = 0
    mean = moment = np.zeros(len(FEATURES))
    t_count = 0
    t_mean = t_moment = np.zeros(len(TEMPORAL_FEATURES))
    previous_end = 0
    for start in range(0, len(index), CHUNK):
        rows = index["row"][start:start + CHUNK]
        # Form a union of window intervals, then read each covered snapshot once.
        ends = rows + 1
        starts = np.maximum(rows - history + 1, previous_end)
        starts = np.maximum(starts, np.r_[previous_end, ends[:-1]])
        previous_end = int(ends[-1])
        for low, high in zip(starts[np.r_[True, starts[1:] > ends[:-1]]],
                             ends[np.r_[starts[1:] > ends[:-1], True]], strict=True):
            for begin in range(int(low), int(high), CHUNK):
                stop = min(begin + CHUNK, int(high))
                values = shard["x"][begin:stop].astype(np.float64)
                size = len(values)
                sample_mean = values.mean(axis=0)
                delta = sample_mean - mean
                moment = moment + ((values - sample_mean) ** 2).sum(axis=0) + delta**2 * count * size / (count + size)
                mean = mean + delta * size / (count + size)
                count += size
                if temporal_features and stop - begin > 1:
                    same = shard["segment"][begin + 1:stop] == shard["segment"][begin:stop - 1]
                    if same.any():
                        mids = shard["mid"][begin:stop]
                        times = shard["time"][begin:stop]
                        d_mid = (10000.0 * np.log(mids[1:] / mids[:-1]))[same]
                        dt_ms = np.log1p(np.maximum(0.0, (times[1:] - times[:-1]) / 1e6))[same]
                        t_vals = np.column_stack((d_mid, dt_ms))
                        t_size = len(t_vals)
                        t_sample_mean = t_vals.mean(axis=0)
                        t_delta = t_sample_mean - t_mean
                        t_moment = (t_moment + ((t_vals - t_sample_mean) ** 2).sum(axis=0)
                                    + t_delta**2 * t_count * t_size / (t_count + t_size))
                        t_mean = t_mean + t_delta * t_size / (t_count + t_size)
                        t_count += t_size
    scale = np.sqrt(moment / count)
    if temporal_features:
        t_scale = np.sqrt(np.maximum(0.0, t_moment) / t_count) if t_count > 0 else np.ones(len(TEMPORAL_FEATURES))
        t_scale = np.where(t_scale < 1e-12, 1.0, t_scale)
        mean = np.concatenate((mean, t_mean))
        scale = np.concatenate((scale, t_scale))
    return {"features": feature_names(temporal_features), "mean": mean.tolist(),
            "scale": np.where(scale == 0, 1, scale).tolist(), "snapshot_count": count}


class Windows:
    def __init__(self, shard, targets, normalizer, history, temporal_features=False):
        self.shard = shard
        self.targets = targets
        self.history = history
        self.temporal_features = temporal_features
        self.offset = np.arange(1 - history, 1)
        self.mean = np.asarray(normalizer["mean"])
        self.scale = np.asarray(normalizer["scale"])

    def raw(self, selection):
        rows = self.targets["row"][selection, None] + self.offset
        base = self.shard["x"][rows]
        if not self.temporal_features:
            return base
        extra = np.zeros((len(rows), self.history, len(TEMPORAL_FEATURES)), dtype=np.float32)
        if self.history > 1:
            mids = self.shard["mid"][rows]
            times = self.shard["time"][rows]
            extra[:, 1:, 0] = (10000.0 * np.log(mids[:, 1:] / mids[:, :-1])).astype(np.float32)
            extra[:, 1:, 1] = np.log1p(np.maximum(0.0, (times[:, 1:] - times[:, :-1]) / 1e6)).astype(np.float32)
        return np.concatenate((base, extra), axis=2)

    def batch(self, selection):
        return standardize(self.raw(selection), self.mean, self.scale), self.targets["target_bps"][selection]


def standardize(raw, mean, scale):
    return ((raw - mean) / scale).astype(np.float32)
