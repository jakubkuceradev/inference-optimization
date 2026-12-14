"""Freeze an experiment, launch native jobs and record their provenance."""

from pathlib import Path
import os
import shlex
import shutil
import struct
import subprocess

from ..common import digest, hardware_identity, write_json
from ..locking import activity
from .trace import load_trace, select_segments

RECORD = struct.Struct("<6Q")
TOLERANCE = {"absolute_ns": 1000, "relative_percent": 10, "p999_distinct_minimum": 100_000}


def read_setting(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def environment(cpu):
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    return {
        "hardware": hardware_identity(),
        "allowed_cpus": sorted(os.sched_getaffinity(0)),
        "worker_cpu": cpu,
        "worker_threads": 1,
        "clock": "C++ steady_clock (Linux monotonic), nanoseconds from native run origin",
        "governor": read_setting(base / "cpufreq/scaling_governor"),
        "frequency_driver": read_setting(base / "cpufreq/scaling_driver"),
        "scaling_min_khz": read_setting(base / "cpufreq/scaling_min_freq"),
        "scaling_max_khz": read_setting(base / "cpufreq/scaling_max_freq"),
        "boost": read_setting("/sys/devices/system/cpu/cpufreq/boost"),
        "intel_pstate_no_turbo": read_setting("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        "smt_siblings": read_setting(base / "topology/thread_siblings_list"),
        "isolated_cpus": read_setting("/sys/devices/system/cpu/isolated"),
        "nohz_full": read_setting("/sys/devices/system/cpu/nohz_full"),
        "qualification": "exploratory CPU pilot; host contention and frequency may vary",
    }


def build_worker(output):
    source = Path(__file__).resolve().parents[1] / "native/replay_worker.cpp"
    binary = output / "replay-worker"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    command = [*compiler, "-std=c++20", "-O3", "-Wall", "-Wextra", "-pedantic",
               str(source), "-o", str(binary)]
    subprocess.run(command, check=True)
    return {
        "source_sha256": digest(source), "loop_sha256": digest(source.with_name("replay_loop.h")),
        "binary_sha256": digest(binary),
        "compiler": subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0],
        "command": command,
    }


def planned_jobs(segments, count, repeats):
    sizes = {"full": count, **{name: window["stop"] - window["first"]
                                for name, window in segments.items()}}
    for repeat in range(repeats):
        configurations = [("full", "back-to-back", "mlp", "detail")]
        for name in segments:
            configurations.append((name, "back-to-back", "mlp", "detail"))
            configurations.extend((name, "paced", backend, stamps)
                                  for backend, stamps in (("mlp", "detail"), ("mlp", "reduced"),
                                                          ("empty", "detail")))
        # Rotate job order so calibration paths are not always run last.
        shift = repeat % len(configurations)
        for name, mode, backend, stamps in configurations[shift:] + configurations[:shift]:
            yield {
                "repeat": repeat, "segment": name, "mode": mode, "backend": backend,
                "stamps": stamps, "file": f"r{repeat}-{name}-{mode}-{backend}-{stamps}.bin",
                "scheduled": sizes[name],
            }


def run(trace, output, cpu, repeats, warmup, window_ms, lead_in_ms):
    with activity(measurement=True) as lease:
        capture(trace, output, cpu, repeats, warmup, window_ms, lead_in_ms, lease)


def capture(trace, output, cpu, repeats, warmup, window_ms, lead_in_ms, lease):
    if cpu not in os.sched_getaffinity(0):
        raise ValueError(f"CPU {cpu} is outside the process affinity set")
    if repeats < 3 or warmup < 1 or window_ms < 1 or lead_in_ms < 0:
        raise ValueError("use at least three repeats, positive warm-up/window, and nonnegative lead-in")
    metadata, arrivals = load_trace(trace)
    segments = select_segments(arrivals, window_ms * 1_000_000, lead_in_ms * 1_000_000)
    output.mkdir()
    status = output / "status.json"
    write_json(status, {"status": "running"})
    completed = 0
    try:
        # Keep a verified copy so reporting is independent of the original path.
        shutil.copyfile(trace / "arrivals.bin", output / "schedule.bin")
        if digest(output / "schedule.bin") != metadata["schedule_sha256"]:
            raise ValueError("trace changed while copying")
        revision = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            text=True, capture_output=True,
        )
        manifest = {
            "version": 1, "trace": metadata, "segments": segments, "warmup": warmup,
            "repeats": repeats, "tolerance": TOLERANCE, "environment": environment(cpu),
            "source_revision": revision.stdout.strip() if revision.returncode == 0 else None,
            "python_source_sha256": {file.name: digest(file)
                                     for file in sorted(Path(__file__).parent.glob("*.py"))},
            "input": {"id": "trace trigger ID", "recipe": "fixed SplitMix64 transform of ID and coordinate",
                      "key": "0x1ce01", "width": 32, "dtype": "FP32"},
            "model": {"kind": "fixed dense ReLU MLP", "shape": [32, 64, 3],
                      "weight_keys": ["0x5ca1e", "0x60303"], "output": "argmax"},
            "record_format": ["arrival_ns", "start_ns", "model_start_ns", "decision_ns", "occupied_until_ns",
                              "decision"],
        }
        windows = {"full": {"first": 0, "stop": len(arrivals)}, **segments}
        jobs = list(planned_jobs(segments, len(arrivals), repeats))
        manifest["jobs"] = jobs
        manifest["worker"] = build_worker(output)
        write_json(output / "run.json", manifest)
        records = {}
        for job in jobs:
            name, filename = job["segment"], job["file"]
            raw = output / filename
            temporary = raw.with_suffix(".partial")
            window = windows[name]
            # Keep the host lock held if the coordinator is killed during replay.
            subprocess.run([
                str(output / "replay-worker"), str(output / "schedule.bin"), str(temporary),
                job["mode"], job["backend"], job["stamps"], str(cpu), str(warmup),
                str(window["first"]), str(window["stop"]),
            ], check=True, pass_fds=(lease,))
            if temporary.stat().st_size != RECORD.size * job["scheduled"]:
                raise ValueError(f"worker returned an incomplete capture for {filename}")
            temporary.rename(raw)
            records[filename] = digest(raw)
            completed += 1
        write_json(status, {"status": "completed", "completed_jobs": completed,
                            "record_sha256": records, "run_sha256": digest(output / "run.json")})
    except (Exception, KeyboardInterrupt) as error:
        write_json(status, {"status": "failed", "completed_jobs": completed, "reason": str(error)})
        raise
