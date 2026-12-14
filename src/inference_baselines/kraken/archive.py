"""Verified CryptoHFTData objects and coalesced Book10 triggers."""

from bisect import bisect_left
from collections import Counter
from compression import zstd
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from heapq import heappop, heappush
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import groupby, takewhile
import json
from pathlib import Path
import re

SECOND = 10**9
HOUR = 3600 * SECOND
TOLERANCE = 5_000_000
DEPTH = 1000
MARKET = "BTC/USD"
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
COLUMNS = ["received_time", "symbol", "event_type", "side", "price", "quantity"]


def ns(value):
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(?:Z|\+00:00)", value)
    if not match:
        raise ValueError(f"Expected UTC timestamp with up to nine fractional digits: {value}")
    second, fraction = match.groups()
    elapsed = datetime.fromisoformat(second + "+00:00") - EPOCH
    return (elapsed.days * 86400 + elapsed.seconds) * SECOND + int((fraction or "").ljust(9, "0"))


# This historical acquisition week has an exception for an ETH object. Its
# original validation record is needed even when selecting only BTC objects.
WAIVER_START = ns("2026-03-05T00:00:00Z")
WAIVER_END = ns("2026-03-12T00:00:00Z")
WAIVED_OBJECT = "kraken_spot/2026-03-08/14/ETH_USD_orderbook.parquet"


def utc_hour(timestamp):
    return EPOCH + timedelta(seconds=timestamp // SECOND // 3600 * 3600)


def ledger_objects(ledgers, intervals):
    """Select declared hourly objects using only the archive's acquisition ledgers."""
    wanted = {hour for warmup, _, end in intervals.values()
              for hour in range(warmup // HOUR * HOUR, end, HOUR)}
    catalog = {}
    evidence = []
    for ledger in ledgers:
        ledger = Path(ledger).resolve(strict=True)
        contents = ledger.read_bytes()
        metadata = {"ledger": str(ledger), "sha256": sha256(contents).hexdigest()}
        manifest = ledger.with_name("manifest.json")
        if manifest.is_file():
            weekly_bytes = manifest.read_bytes()
            metadata["weekly_manifest_sha256"] = sha256(weekly_bytes).hexdigest()
            validation = json.loads(weekly_bytes)
            if "validation_exception" in validation:
                metadata["validation_exception"] = validation["validation_exception"]
        evidence.append(metadata)
        latest = {}
        for line in contents.splitlines():
            record = json.loads(line)
            if record["symbol"] == "BTC_USD" and record["data_type"] == "orderbook":
                timestamp = ns(f'{record["date"]}T{record["hour"]:02d}:00:00Z')
                if timestamp in wanted:
                    latest[timestamp] = record
        for timestamp, record in latest.items():
            date = utc_hour(timestamp)
            expected = f"kraken_spot/{date:%Y-%m-%d/%H}/BTC_USD_orderbook.parquet"
            if record["file"] != expected:
                raise ValueError(f"Unexpected book path in {ledger}: {record['file']}")
            candidate = {**record, "path": str(ledger.parent / expected)}
            prior = catalog.get(timestamp)
            if prior and prior["status"] == candidate["status"] == "ok":
                if prior["sha256"] != candidate["sha256"]:
                    raise ValueError(f"Conflicting source objects for {date.isoformat()}")
                continue
            if prior is None or candidate["status"] == "ok":
                catalog[timestamp] = candidate
    uses_waiver_week = any(WAIVER_START <= hour < WAIVER_END and record["status"] == "ok"
                           for hour, record in catalog.items())
    has_waiver = any(WAIVED_OBJECT in (entry.get("validation_exception") or {}).get("files", [])
                     for entry in evidence)
    if uses_waiver_week and not has_waiver:
        raise ValueError("March 5–11 source requires its acquisition waiver. Include that week's ledger and manifest.json.")
    return catalog, evidence


def parquet_rows(path, expected_hash, hour):
    import pyarrow.parquet as pq

    with Path(path).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Source SHA256 mismatch: {path}")
        stream.seek(0)
        magic = stream.read(4)
        stream.seek(0)
        if magic == b"PAR1":
            source = stream
        elif magic == b"\x28\xb5\x2f\xfd":
            with zstd.ZstdFile(stream) as compressed:
                contents = compressed.read(512_000_001)
            if len(contents) > 512_000_000 or contents[:4] != b"PAR1" or contents[-4:] != b"PAR1":
                raise ValueError(f"Invalid or oversized Zstandard Parquet: {path}")
            source = BytesIO(contents)
        else:
            raise ValueError(f"Unknown Parquet container: {path}")
        previous = hour - TOLERANCE
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16384, columns=COLUMNS, use_threads=False):
            for row in zip(*(batch[name].to_pylist() for name in COLUMNS), strict=True):
                timestamp = row[0]
                if (type(timestamp) is not int or not previous <= timestamp < hour + HOUR + TOLERANCE
                        or row[1] != MARKET):
                    raise ValueError(f"Unexpected receipt time, order or market in {path}")
                previous = timestamp
                yield row


def merged_rows(hours):
    """Open the next object once its allowed overlap can interleave with the heap."""
    sources = iter(hours)
    upcoming = next(sources, None)
    heap = []
    active = None
    try:
        while upcoming or heap:
            if upcoming and (not heap or upcoming[0] - TOLERANCE <= heap[0][0]):
                hour, record = upcoming
                active = parquet_rows(record["path"], record["sha256"], hour)
                row = next(active, None)
                upcoming = next(sources, None)
            else:
                _, hour, row, active = heappop(heap)
                yield (*row, hour)
                row = next(active, None)
            if row is not None:
                heappush(heap, (row[0], hour, row, active))
            active = None
    finally:
        if active is not None:
            active.close()
        for _, _, _, rows in heap:
            rows.close()


class Side:
    def __init__(self, sign):
        self.sign = sign
        self.prices = []
        self.levels = {}

    def set(self, price, quantity):
        key = self.sign * price
        if quantity:
            if key not in self.levels:
                self.prices.insert(bisect_left(self.prices, key), key)
            self.levels[key] = quantity
        elif key in self.levels:
            del self.levels[key]
            self.prices.pop(bisect_left(self.prices, key))

    def trim(self):
        for key in self.prices[DEPTH:]:
            del self.levels[key]
        del self.prices[DEPTH:]

    def best(self):
        return tuple((self.sign * key, self.levels[key]) for key in self.prices[:10])


def book10(rows, max_gap_ns, audit):
    """Initialize only from complete snapshots and break continuity on invalid groups."""
    counts = audit["counts"]
    segments = audit["segments"]
    book = None
    prior_top = None
    previous = None
    for timestamp, grouped in groupby(rows, key=lambda row: row[0]):
        if previous is not None and timestamp - previous > max_gap_ns:
            counts["stale_gaps"] += 1
            audit["breaks"].append({"reason": "stale_gap", "after_ns": previous, "at_ns": timestamp})
            book = None
        previous = timestamp
        updates = {}
        kinds = set()
        conflict = False
        for _, _, kind, side, price, size, source_hour in grouped:
            price, size = Decimal(price), Decimal(size)
            if (kind not in ("snapshot", "update") or side not in ("bid", "ask")
                    or not price.is_finite() or not size.is_finite() or price <= 0 or size < 0):
                raise ValueError(f"Invalid source book row at {timestamp}")
            key = side, price
            by_source = updates.setdefault(key, {})
            if source_hour in by_source:
                if kind == "snapshot" and by_source[source_hour] != size:
                    conflict = True
                if kind == "update":
                    counts["ordered_same_price_updates"] += 1
            by_source[source_hour] = size
            kinds.add(kind)
        across_files = any(len(set(values.values())) > 1 for values in updates.values() if len(values) > 1)
        if conflict or across_files or len(kinds) != 1:
            counts["ambiguous_groups"] += 1
            audit["breaks"].append({"reason": "ambiguous_group", "at_ns": timestamp})
            book = None
            continue
        initialize = kinds == {"snapshot"}
        if initialize:
            counts["snapshot_groups"] += 1
            book = {"bid": Side(-1), "ask": Side(1)}
        if book is None:
            counts["groups_waiting_for_snapshot"] += 1
            continue
        for (side, price), values in updates.items():
            book[side].set(price, next(iter(values.values())))
        bid, ask = book["bid"], book["ask"]
        if initialize and (len(bid.prices) != DEPTH or len(ask.prices) != DEPTH):
            counts["incomplete_snapshots"] += 1
            audit["breaks"].append({"reason": "incomplete_snapshot", "at_ns": timestamp})
            book = None
            continue
        bid.trim()
        ask.trim()
        top = bid.best(), ask.best()
        if len(top[0]) < 10 or len(top[1]) < 10 or top[0][0][0] >= top[1][0][0]:
            counts["invalid_books"] += 1
            audit["breaks"].append({"reason": "invalid_book", "at_ns": timestamp})
            book = None
        elif initialize:
            counts["initializations"] += 1
            segments.append({"id": len(segments) + 1, "snapshot_ns": timestamp})
            prior_top = top
        elif top == prior_top:
            counts["unchanged_book10"] += 1
        else:
            prior_top = top
            yield timestamp, len(segments), top


def snapshots(catalog, interval, max_gap_ns, audit):
    warmup, start, end = interval
    first = warmup // HOUR * HOUR
    hours = [(hour, catalog.get(hour)) for hour in range(first, end, HOUR)]
    counts = Counter()
    audit["segments"] = []
    audit["breaks"] = []
    audit["counts"] = counts
    audit["objects"] = []
    audit["missing_hours"] = []
    audit["source_intervals_ns"] = []
    for present, block in groupby(hours, key=lambda item: bool(item[1] and item[1]["status"] == "ok")):
        block = list(block)
        if not present:
            audit["missing_hours"].extend(utc_hour(hour).isoformat() for hour, _ in block)
            continue
        low = max(warmup, block[0][0] + TOLERANCE)
        high = min(end, block[-1][0] + HOUR - TOLERANCE)
        if high > low:
            audit["source_intervals_ns"].append([low, high])
        audit["objects"].extend(record for _, record in block)
        rows = merged_rows(block)
        try:
            scoped = (row for row in takewhile(lambda row: row[0] < high, rows) if row[0] >= low)
            for timestamp, segment, top in book10(scoped, max_gap_ns, audit):
                if timestamp < start:
                    counts["warmup_triggers"] += 1
                else:
                    yield timestamp, segment, top
        finally:
            rows.close()
