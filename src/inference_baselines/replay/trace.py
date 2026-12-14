"""LOBSTER import and deterministic validation-segment selection."""

from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
import re
import struct
from zipfile import ZipFile

from ..common import digest, read_json, write_json

NS = 1_000_000_000
OPEN_NS = 34_200 * NS
CLOSE_NS = 57_600 * NS
SESSION_NS = CLOSE_NS - OPEN_NS
UINT64 = struct.Struct("<Q")
PS_PER_NS = 1000
TIMESTAMP = re.compile(rb"([0-9]{1,5})(?:\.([0-9]{1,12}))?")
INTEGER = re.compile(rb"-?[0-9]+")


def timestamp_ps(value):
    match = TIMESTAMP.fullmatch(value)
    if not match:
        raise ValueError(f"invalid LOBSTER timestamp {value!r}")
    seconds, fraction = match.groups()
    return int(seconds) * NS * PS_PER_NS + int((fraction or b"").ljust(12, b"0"))


def round_ns(value_ps):
    nanos, remainder = divmod(value_ps, PS_PER_NS)
    return nanos + int(remainder > 500 or (remainder == 500 and nanos % 2 == 1))


def source_files(stack, archive, messages, book):
    if archive:
        archive = Path(archive).resolve()
        source = stack.enter_context(ZipFile(archive))
        names = [
            [name for name in source.namelist() if Path(name).name.endswith(suffix)]
            for suffix in ("_message_10.csv", "_orderbook_10.csv")
        ]
        if any(len(group) != 1 for group in names):
            raise ValueError("archive must contain one Book10 message/order-book pair")
        message_name, book_name = (group[0] for group in names)
        message = stack.enter_context(source.open(message_name))
        orderbook = stack.enter_context(source.open(book_name))
        metadata = {"archive": archive.name, "archive_sha256": digest(archive),
                    "message_member": message_name, "book_member": book_name}
        return message, orderbook, metadata
    message, orderbook = (Path(path).resolve() for path in (messages, book))
    return (stack.enter_context(message.open("rb")), stack.enter_context(orderbook.open("rb")),
            {"messages": message.name, "messages_sha256": digest(message),
             "book": orderbook.name, "book_sha256": digest(orderbook)})


def quantiles(values):
    """Nearest-rank quantiles using exact integer ranks."""
    ordered = sorted(values)
    size = len(ordered)
    return {
        label: ordered[(size * rank + 999) // 1000 - 1] if size else None
        for label, rank in (("p50", 500), ("p99", 990), ("p999", 999))
    }


def peak_count(arrivals, width):
    """Peak in a rolling half-open window of the given width."""
    left = peak = 0
    for right, arrival in enumerate(arrivals):
        while arrival - arrivals[left] >= width:
            left += 1
        peak = max(peak, right - left + 1)
    return peak


def prepare(output, archive=None, messages=None, book=None):
    if bool(archive) == bool(messages or book) or (not archive and not (messages and book)):
        raise ValueError("supply --archive or both --messages and --book")
    with ExitStack() as stack:
        message, orderbook, sources = source_files(stack, archive, messages, book)
        # Standard LOBSTER names encode the underlying instrument/date/session.
        message_name = Path(sources.get("message_member", sources.get("messages"))).name
        book_name = Path(sources.get("book_member", sources.get("book"))).name
        if message_name.endswith("_message_10.csv") and book_name.endswith("_orderbook_10.csv"):
            if message_name.removesuffix("_message_10.csv") != book_name.removesuffix("_orderbook_10.csv"):
                raise ValueError("LOBSTER message and order-book source identifiers differ")

        arrivals = []
        previous_time = None
        previous_exact_time = None
        previous_top = None
        current_top = None
        initial_book = None
        initial_time = None
        source_rows = batches = 0
        precision_digits = max_rounding_ps = 0

        def finish_batch(exact_time, time, top):
            nonlocal previous_top, initial_book, initial_time, batches
            if exact_time < OPEN_NS * PS_PER_NS:
                previous_top = top
                initial_book = top
                initial_time = time
            elif exact_time <= CLOSE_NS * PS_PER_NS:
                batches += 1
                if previous_top is None:
                    initial_book, initial_time = top, time
                elif previous_top != top:
                    arrivals.append(time - OPEN_NS)
                previous_top = top

        for source_rows, (msg, row) in enumerate(zip_longest(message, orderbook), 1):
            if msg is None or row is None:
                raise ValueError(f"message/order-book row count differs at row {source_rows}")
            fields = msg.rstrip(b"\r\n").split(b",")
            if len(fields) != 6 or not all(INTEGER.fullmatch(value) for value in fields[1:]):
                raise ValueError(f"invalid message row {source_rows}")
            exact_time = timestamp_ps(fields[0])
            clock = round_ns(exact_time)
            if previous_exact_time is not None and exact_time < previous_exact_time:
                raise ValueError(f"nonmonotone message clock at row {source_rows}")
            values = row.rstrip(b"\r\n").split(b",")
            if len(values) != 40:
                raise ValueError(f"expected 40 Book10 columns at row {source_rows}")
            try:
                top = tuple(map(int, values))
            except ValueError as error:
                raise ValueError(f"invalid Book10 value at row {source_rows}") from error
            if previous_exact_time is not None and exact_time != previous_exact_time:
                finish_batch(previous_exact_time, previous_time, current_top)
            previous_time, previous_exact_time, current_top = clock, exact_time, top
            if OPEN_NS * PS_PER_NS <= exact_time <= CLOSE_NS * PS_PER_NS:
                precision_digits = max(precision_digits, len(fields[0].partition(b".")[2]))
                max_rounding_ps = max(max_rounding_ps, abs(clock * PS_PER_NS - exact_time))
        if previous_time is not None:
            finish_batch(previous_exact_time, previous_time, current_top)

    if not batches:
        raise ValueError("no Book10 batches in the configured session")
    output.mkdir()
    schedule = output / "arrivals.bin"
    with schedule.open("wb") as stream:
        stream.writelines(map(UINT64.pack, arrivals))
    write_json(output / "trace.json", {
        "version": 1, "source": "LOBSTER Book10 exchange event time",
        "sources": sources, "source_rows": source_rows, "session_batches": batches,
        "session_open_ns": OPEN_NS, "session_close_ns": CLOSE_NS, "close_inclusive": True,
        "source_max_fractional_digits": precision_digits,
        "schedule_resolution_ns": 1, "timestamp_rounding": "nearest nanosecond, ties to even",
        "max_timestamp_rounding_ps": max_rounding_ps,
        "trigger": "final top-10 prices or quantities changed after an equal-timestamp batch",
        "initial_book": initial_book, "initial_book_time_ns": initial_time,
        "trigger_count": len(arrivals), "trigger_id": "zero-based schedule row",
        "rounded_trigger_ties": sum(a == b for a, b in zip(arrivals, arrivals[1:])),
        "schedule_sha256": digest(schedule), "schedule_format": "little-endian uint64 offsets in ns",
        "gap_quantiles_ns": quantiles(b - a for a, b in zip(arrivals, arrivals[1:])),
        "rolling_peak_counts": {str(width): peak_count(arrivals, width)
                                for width in (NS // 1000, NS // 10, NS)},
    })


def load_trace(root):
    metadata = read_json(root / "trace.json")
    path = root / "arrivals.bin"
    if metadata["version"] != 1 or digest(path) != metadata["schedule_sha256"]:
        raise ValueError(f"trace version or hash mismatch at {root}")
    arrivals = [row[0] for row in UINT64.iter_unpack(path.read_bytes())]
    if (len(arrivals) != metadata["trigger_count"]
        or any(b < a for a, b in zip(arrivals, arrivals[1:]))
        or (arrivals and arrivals[-1] > SESSION_NS)):
        raise ValueError("invalid prepared arrival schedule")
    return metadata, arrivals


def select_segments(arrivals, window_ns, lead_ns, *, busy_only=False):
    """Choose the densest window and, by default, up to three quiet windows."""
    windows = {}
    for arrival in arrivals:
        bucket = min(arrival, SESSION_NS - 1) // window_ns
        windows[bucket] = windows.get(bucket, 0) + 1
    if not windows:
        raise ValueError("need a nonempty replay window")
    if len(windows) < 2 and not busy_only:
        raise ValueError("need at least two nonempty validation windows; reduce --window-ms")
    busy = min(windows, key=lambda bucket: (-windows[bucket], bucket))
    selected = [("busy", busy)]
    if not busy_only:
        quiet_candidates = sorted((bucket for bucket in windows if bucket != busy),
                                  key=lambda bucket: (windows[bucket], bucket))
        quartile = (len(quiet_candidates) - 1) // 4
        quiet_count = windows[quiet_candidates[quartile]]
        nearby = sorted(quiet_candidates, key=lambda bucket: (abs(windows[bucket] - quiet_count), bucket))
        selected.extend((f"quiet-{index}", bucket) for index, bucket in enumerate(nearby[:3], 1))
    segments = {}
    for name, bucket in selected:
        start = bucket * window_ns
        scored = bisect_left(arrivals, start)
        first = bisect_left(arrivals, max(0, start - lead_ns))
        end = min(start + window_ns, SESSION_NS)
        stop = bisect_right(arrivals, end) if end == SESSION_NS else bisect_left(arrivals, end)
        segments[name] = {
            "first": first, "scored": scored, "stop": stop,
            "regime": "busy" if name == "busy" else "quiet",
            "score_window_ns": [start, end],
            "score_end_inclusive": end == SESSION_NS,
            "lead_in_ns": lead_ns,
        }
    return segments
