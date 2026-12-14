"""Match a trained Kraken checkpoint across native CPU runtimes on one paced segment."""

import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
from tempfile import TemporaryDirectory

from ..common import configure, digest, read_json, write_json
from ..locking import activity
from .report import fifo, paced_requests, read_records, summary
from .run import TOLERANCE, environment
from .trace import load_trace, select_segments

BACKENDS = ("native-mlp", "native-ridge", "native-catboost", "onnxruntime")
FAMILY_BACKENDS = {
    "ridge": ("native-ridge", "onnxruntime"),
    "catboost": ("native-catboost", "onnxruntime"),
    "mlp": ("native-mlp", "onnxruntime"),
    "mlplob": ("onnxruntime",),
    "tcn": ("onnxruntime",),
    "gru": ("onnxruntime",),
    "tlob": ("onnxruntime",),
}
MAX_INPUT_VALUES = 16_000_000


def select_backends(family, requested=None):
    supported = FAMILY_BACKENDS.get(family)
    if supported is None:
        raise ValueError("select a fitted Kraken recipe (ridge, catboost, mlp, mlplob, tcn, gru, or tlob)")
    if requested is None:
        return supported
    if requested not in supported:
        raise ValueError(f"backend {requested} does not support family {family}")
    return (requested,)


def export_catboost_binary(cb_model, destination):
    with TemporaryDirectory() as temp:
        json_path = Path(temp) / "model.json"
        cb_model.save_model(str(json_path), format="json")
        payload = json.loads(json_path.read_text())
    scale_and_bias = payload.get("scale_and_bias", [1.0, [0.0]])
    scale = float(scale_and_bias[0])
    biases = scale_and_bias[1]
    if len(biases) != 1:
        raise ValueError("native CatBoost replay supports scalar regression only")
    bias = float(biases[0])
    trees = payload["oblivious_trees"]
    parameter_count = 0
    with destination.open("wb") as stream:
        stream.write(struct.pack("<Idd", len(trees), scale, bias))
        for tree in trees:
            splits = tree["splits"]
            leaves = tree["leaf_values"]
            depth = len(splits)
            if len(leaves) != (1 << depth):
                raise ValueError("CatBoost oblivious tree leaf count does not match depth")
            stream.write(struct.pack("<I", depth))
            for split in splits:
                if split.get("split_type") != "FloatFeature":
                    raise ValueError("native CatBoost replay supports float splits only")
                stream.write(struct.pack("<If", int(split["float_feature_index"]), float(split["border"])))
            for leaf in leaves:
                stream.write(struct.pack("<d", float(leaf)))
            parameter_count += len(leaves) + depth
    return parameter_count


def export_workload(root, dataset_path, model_run, name, first, stop, backend=None, forecast_atol=None):
    import numpy as np

    from ..kraken.data import Dataset, TARGET, Windows, feature_names
    from ..kraken.models import MODELS, batches
    from ..kraken.training import read_run, temporal_features_flag
    from ..study.runtime import export

    corpus = Dataset(dataset_path)
    run = read_run(model_run)
    dataset_hash = digest(corpus.path / "dataset.json")
    if run["bindings"]["dataset_sha256"] != dataset_hash or run["scope"] != corpus.manifest["scope"]:
        raise ValueError("the training run does not bind this Kraken dataset")
    if run["scope"] not in ("pilot", "development"):
        raise ValueError("the timing pilot requires a development dataset")
    recipe = next((r for r in run["bindings"]["config"]["recipes"] if r["name"] == name), None)
    if recipe is None or recipe["family"] not in FAMILY_BACKENDS or "validation" not in run["models"][name]:
        raise ValueError("select a fitted Kraken recipe (ridge, catboost, mlp, mlplob, tcn, gru, or tlob)")
    backends = select_backends(recipe["family"], backend)
    temporal_features = temporal_features_flag(run["bindings"]["config"])
    n_features = len(feature_names(temporal_features))
    count, history = stop - first, recipe["history"]
    if count * history * n_features > MAX_INPUT_VALUES:
        raise ValueError("Kraken input buffer is too large; shorten the timing window or lead-in")

    records = np.load(model_run / "validation-targets.npy", mmap_mode="r", allow_pickle=False)
    shard = corpus.shards["validation"]
    if records.ndim != 1 or records.dtype != TARGET:
        raise ValueError("invalid Kraken validation target format")
    # Keep one uninterrupted chronological range of eligible input endpoints.
    splits = np.r_[0, np.flatnonzero(np.diff(records["row"]) != 1) + 1, len(records)]
    usable = np.flatnonzero(np.diff(splits) >= count)
    if not len(usable):
        raise ValueError(f"no contiguous Kraken validation segment has {count} eligible windows")
    start = int(splits[usable[0]])
    targets = records[start:start + count]
    begin, end = int(targets["row"][0]), int(targets["row"][-1])
    if (begin < history - 1 or end >= len(shard)
            or shard["segment"][begin - history + 1] != shard["segment"][end]
            or not np.array_equal(shard["time"][begin:end + 1], targets["id"])):
        raise ValueError("Kraken input windows cross a segment or disagree with the source IDs")

    normalizer_path = model_run / "normalizer.json"
    windows = Windows(shard, targets, read_json(normalizer_path), history, temporal_features=temporal_features)
    inputs, _ = windows.batch(slice(None))
    if not np.isfinite(inputs).all():
        raise ValueError("nonfinite normalized Kraken inputs")

    checkpoint = model_run / name / "model.npz"
    family = recipe["family"]
    with np.load(checkpoint, allow_pickle=False) as state:
        model = MODELS[family]({**recipe, "device": "cpu"}, dict(state), n_features=n_features)
        if "native-mlp" in backends:
            weights = ("1.weight", "1.bias", "3.weight", "3.bias")
            with (root / "weights.bin").open("wb") as stream:
                for key in weights:
                    np.asarray(state[key], dtype="<f4").tofile(stream)
        elif "native-ridge" in backends:
            np.asarray(state["coefficients"], dtype="<f8").tofile(root / "weights.bin")

    expected = np.concatenate([model.predict(inputs[sl]) for sl in batches(count, recipe["batch_size"])]).astype(np.float32)
    if not np.isfinite(expected).all():
        raise ValueError("nonfinite checkpoint forecasts")
    if family == "catboost":
        if "native-catboost" in backends:
            parameter_count = export_catboost_binary(model.model, root / "catboost.bin")
        else:
            parameter_count = int(model.model.tree_count_)
        if "onnxruntime" in backends:
            import onnx

            onnx_path = root / "model.onnx"
            model.model.save_model(str(onnx_path), format="onnx")
            graph = onnx.load(str(onnx_path))
            in_dims = graph.graph.input[0].type.tensor_type.shape.dim
            in_dims[0].dim_value = 1
            out_shape = graph.graph.output[0].type.tensor_type.shape
            del out_shape.dim[:]
            out_shape.dim.add().dim_value = 1
            out_shape.dim.add().dim_value = 1
            onnx.save(graph, str(onnx_path))
    elif family == "ridge":
        parameter_count = int(len(model.state["coefficients"]))
        if "onnxruntime" in backends:
            import torch

            linear = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(history * n_features, 1))
            with torch.no_grad():
                linear[1].weight.copy_(torch.as_tensor(model.state["coefficients"][:-1], dtype=torch.float32).unsqueeze(0))
                linear[1].bias.copy_(torch.as_tensor([model.state["coefficients"][-1]], dtype=torch.float32))
            export(linear.eval(), (1, history, n_features), root, output_name="forecast")
    else:
        parameter_count = int(sum(p.numel() for p in model.model.parameters()))
        if "onnxruntime" in backends:
            export(model.model.eval(), (1, history, n_features), root, output_name="forecast")
    inputs.astype("<f4", copy=False).tofile(root / "inputs.bin")
    np.save(root / "reference.npy", expected)
    mapping = np.empty(count, dtype=[("trace_id", "<u8"), ("kraken_id", "<i8")])
    mapping["trace_id"], mapping["kraken_id"] = np.arange(first, stop), targets["id"]
    np.save(root / "mapping.npy", mapping)
    tolerance = dict(run["models"][name]["tolerance"])
    if forecast_atol is not None:
        if not np.isfinite(forecast_atol) or forecast_atol <= 0:
            raise ValueError("forecast-atol must be positive and finite")
        tolerance["atol"] = float(forecast_atol)
    return {
        "dataset_sha256": dataset_hash, "source_run_sha256": digest(model_run / "run.json"),
        "checkpoint_sha256": digest(checkpoint), "normalizer_sha256": digest(normalizer_path),
        "recipe": recipe, "backends": list(backends),
        "parameter_count": parameter_count,
        "role": "validation", "source_scope": corpus.manifest["scope"],
        "segment_id": int(shard["segment"][begin]), "kraken_ids_ns": [int(targets["id"][0]), int(targets["id"][-1])],
        "input_shape": [1, history, n_features], "input_dtype": "little-endian float32",
        "forecast_units": "bps", "forecast_tolerance": tolerance,
    }


def build_worker(root, include):
    import onnxruntime as ort

    from ..study.runtime import ort_paths

    include, lib = ort_paths(include)
    source = Path(__file__).resolve().parents[1] / "native/kraken_replay_worker.cpp"
    binary = root / "kraken-replay-worker"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    command = [*compiler, "-std=c++20", "-O3", "-Wall", "-Wextra", "-pedantic", "-isystem",
               str(include), str(source), "-ldl", "-o", str(binary)]
    subprocess.run(command, check=True)
    return {
        "compiler": subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0],
        "command": command, "source_sha256": digest(source),
        "loop_sha256": digest(source.with_name("replay_loop.h")),
        "library": str(lib), "library_sha256": digest(lib), "version": ort.__version__,
        "headers": {path.name: digest(path) for path in sorted(include.glob("onnxruntime*.h"))},
    }


def capture_summary(observations, arrivals, mode, lead, expected, tolerance):
    import numpy as np

    payloads = [o.decision for o in observations]
    if any(value > 0xFFFFFFFF for value in payloads):
        raise ValueError("invalid FP32 forecast payload in native recording")
    actual = np.asarray(payloads, dtype="<u4").view("<f4")
    if not np.isfinite(actual).all() or not np.allclose(actual, expected, **tolerance):
        raise ValueError("native replay forecasts differ from the trained checkpoint")
    requests = (paced_requests(arrivals, observations) if mode == "paced" else fifo(arrivals, observations))
    stats = summary(requests, lead)
    if mode == "back-to-back":
        stats["offline_with_worker_bookkeeping"] = summary(
            fifo(arrivals, observations, include_bookkeeping=True), lead,
        )
    stats["max_absolute_error_bps"] = float(np.max(np.abs(actual - expected)))
    return stats, actual


def run_kraken(args, output):
    import numpy as np

    from ..kraken.data import publish
    from ..study.store import provenance

    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError(f"CPU {args.cpu} is outside the process affinity set")
    if args.repeats < 3 or args.warmup < 1 or args.window_ms < 1 or args.lead_in_ms < 0:
        raise ValueError("use at least three repeats, positive warm-up/window, and nonnegative lead-in")
    if args.window_ms + args.lead_in_ms > 10_000:
        raise ValueError("the Kraken timing pilot allows at most 10 seconds per paced capture")
    with activity(measurement=True) as lease, publish(output) as root:
        configure()
        trace, schedule = load_trace(args.trace.expanduser().resolve())
        window = select_segments(schedule, args.window_ms * 1_000_000, args.lead_in_ms * 1_000_000,
                                 busy_only=True)["busy"]
        first, stop = window["first"], window["stop"]
        arrivals = schedule[first:stop]
        lead = window["scored"] - first
        workload = export_workload(root, args.data.expanduser().resolve(), args.model_run.expanduser().resolve(),
                                   args.recipe, first, stop, backend=getattr(args, "backend", None),
                                   forecast_atol=getattr(args, "forecast_atol", None))
        backends = tuple(workload["backends"])
        np.asarray(arrivals, dtype="<u8").tofile(root / "schedule.bin")
        worker = build_worker(root, args.ort_include)
        expected = np.load(root / "reference.npy", allow_pickle=False)
        history = workload["recipe"]["history"]
        configurations = [(backend, mode) for backend in backends for mode in ("paced", "back-to-back")]
        captures, paired = [], []
        for repeat in range(args.repeats):
            forecasts = {}
            # Rotate job order so no runtime or mode always runs first.
            shift = repeat % len(configurations)
            for backend, mode in configurations[shift:] + configurations[:shift]:
                raw_name = f"r{repeat}-{backend}-{mode}.bin"
                if backend in ("native-mlp", "native-ridge"):
                    model_file = "weights.bin"
                elif backend == "native-catboost":
                    model_file = "catboost.bin"
                else:
                    model_file = "model.onnx"
                width = workload["recipe"]["parameters"]["width"] if backend == "native-mlp" else 0
                subprocess.run([
                    str(root / "kraken-replay-worker"), str(root / "schedule.bin"), str(root / "inputs.bin"),
                    str(root / model_file), str(root / raw_name), backend, mode, str(args.cpu),
                    str(args.warmup), str(history), str(width), worker["library"], worker["version"],
                ], check=True, pass_fds=(lease,))
                job = {"file": raw_name, "scheduled": len(arrivals)}
                hashes = {raw_name: digest(root / raw_name)}
                observations = read_records(root, job, hashes, arrivals)
                stats, forecasts[backend, mode] = capture_summary(
                    observations, arrivals, mode, lead, expected, workload["forecast_tolerance"],
                )
                captures.append({"repeat": repeat, "backend": backend, "mode": mode, **job, **stats})
            if len(backends) == 2:
                for mode in ("paced", "back-to-back"):
                    native, ort = (forecasts[backend, mode] for backend in backends)
                    difference = np.abs(native.astype(np.float64) - ort)
                    limits = workload["forecast_tolerance"]
                    if np.any(difference > limits["atol"] + limits["rtol"] * np.minimum(np.abs(native), np.abs(ort))):
                        raise ValueError(f"paired backend forecasts disagree on repeat {repeat}, {mode}")
                    paired.append({"repeat": repeat, "mode": mode,
                                   "max_absolute_difference_bps": float(difference.max())})
        artifacts = {file.name: digest(file) for file in sorted(root.iterdir())}
        write_json(root / "run.json", {
            "version": 1, "trace": trace, "window": window, "scored_distinct": stop - window["scored"],
            "p999_meets_pilot_minimum": stop - window["scored"] >= TOLERANCE["p999_distinct_minimum"],
            "workload": workload, "worker": worker, "software": provenance(), "environment": environment(args.cpu),
            "repeats": args.repeats, "warmup": args.warmup, "captures": captures,
            "paired_forecasts": paired, "artifacts": artifacts,
            "record_format": ["arrival_ns", "start_ns", "model_start_ns", "decision_ns", "occupied_until_ns",
                              "FP32 forecast bits zero-extended to uint64"],
            "latency_definition": {
                "paced": "observed arrival-to-completion", "back-to-back": "simulated FIFO using decision completion",
                "offline_with_worker_bookkeeping": "simulated FIFO using worker release",
                "service": "observed input copy, synchronous forward pass and scalar return read",
            },
        })
