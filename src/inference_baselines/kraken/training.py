"""Matched validation, fit budgets and reloadable forecast artifacts."""

from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path
import re
from time import monotonic

import numpy as np

from ..common import configure, digest, external, read_json, write_json
from ..locking import activity, lock
from ..study.store import provenance
from .data import (Dataset, FEATURES, ROLES, Windows, feature_names, normalization, positive_int,
                   publish, standardize, targets)
from .models import MODELS, batches

PREDICTION = np.dtype([("id", "<i8"), ("endpoint", "<i8"), ("target_bps", "<f8"),
                       ("prediction_bps", "<f8")])
TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}


def temporal_features_flag(config):
    flag = config.get("temporal_features", False)
    if type(flag) is not bool:
        raise ValueError("temporal_features must be a boolean")
    return flag


def recipes_from(config):
    recipes = config["recipes"]
    n_features = len(feature_names(temporal_features_flag(config)))
    names = set()
    for recipe in recipes:
        name = recipe["name"]
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", name) or name == "zero" or name in names:
            raise ValueError(f"Invalid or duplicate recipe name: {name}")
        names.add(name)
        if recipe["family"] not in MODELS or recipe["device"] not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported family or device for {name}")
        if type(recipe["seed"]) is not int or not 0 <= recipe["seed"] < 2**32:
            raise ValueError(f"Invalid random seed for {name}")
        for key in ("history", "epochs", "batch_size"):
            positive_int(recipe[key], key)
        if recipe["history"] * recipe["batch_size"] * n_features > 16_000_000:
            raise ValueError(f"Feature batch is too large for {name}")
        if "patience" in recipe:
            positive_int(recipe["patience"], "patience")
            if recipe["family"] == "ridge":
                raise ValueError(f"Patience requires an iterative fit for {name}")
        seconds = recipe["seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid fit budget for {name}")
        MODELS[recipe["family"]].validate(recipe, n_features=n_features)
    if not recipes:
        raise ValueError("At least one model recipe is required")
    return recipes


def score(predict, windows, batch_size, path=None, deadline=None):
    n = len(windows.targets)
    predictions = None
    if path is not None:
        predictions = np.lib.format.open_memmap(path, mode="w+", dtype=PREDICTION, shape=(n,))
    sse = sae = 0.0
    for sl in batches(n, batch_size):
        if deadline is not None and monotonic() >= deadline:
            return None, None
        if predict is None:
            y = windows.targets["target_bps"][sl]
            forecast = np.zeros_like(y)
        else:
            x, y = windows.batch(sl)
            forecast = np.asarray(predict(x), dtype=np.float64)
        if forecast.shape != y.shape or not np.isfinite(forecast).all():
            raise ValueError("Model produced invalid return forecasts")
        error = forecast - y
        sse += float(error @ error)
        sae += float(np.abs(error).sum())
        if predictions is not None:
            predictions["id"][sl] = windows.targets["id"][sl]
            predictions["endpoint"][sl] = windows.targets["endpoint"][sl]
            predictions["target_bps"][sl] = y
            predictions["prediction_bps"][sl] = forecast
    if predictions is not None:
        predictions.flush()
    return sse / n, sae / n


def metrics(mse, mae, zero):
    return {"mse": mse, "rmse_bps": math.sqrt(mse), "mae_bps": mae,
            "mse_skill_vs_zero": 1 - mse / zero if zero > 0 else None}


def evaluation_windows(corpus, role, records, normalizer, history, temporal_features=False):
    return Windows(corpus.shards[role], records[role], normalizer, history, temporal_features=temporal_features)


def model_run(root, recipe, corpus, records, selection, normalizer, zero, temporal_features=False):
    path = root / recipe["name"]
    path.mkdir()
    started = monotonic()
    deadline = started + recipe["seconds"]
    if monotonic() >= deadline:
        return {"status": "budget-stopped", "fit_seconds": monotonic() - started}
    family = MODELS[recipe["family"]]
    n_features = len(feature_names(temporal_features))
    report = {}
    try:
        model = family(recipe, n_features=n_features)
        train_windows = evaluation_windows(corpus, "train", records, normalizer, recipe["history"], temporal_features)
        selected = Windows(corpus.shards["validation"], selection, normalizer, recipe["history"],
                           temporal_features=temporal_features)

        def validation_mse(predict, deadline):
            return score(predict, selected, recipe["batch_size"], deadline=deadline)[0]

        result = model.fit(train_windows, selected, validation_mse, deadline)
        report.update(status=result.status, fit=result.details, fit_seconds=monotonic() - started)
        if result.state is not None:
            validation = evaluation_windows(corpus, "validation", records, normalizer, recipe["history"],
                                            temporal_features)
            clean = family(recipe, result.state, n_features=n_features)
            mse, mae = score(clean.predict, validation, recipe["batch_size"], path / "predictions.npy")
            np.savez(path / "model.npz", **result.state)
            batch = validation.raw(slice(0, min(8, len(validation.targets))))
            x = standardize(batch, validation.mean, validation.scale)
            np.savez(path / "fixture.npz", inputs=batch, outputs=clean.predict(x))
            report.update(validation=metrics(mse, mae, zero), input_shape=[recipe["history"], n_features],
                          input_dtype="float32", output_units="bps", tolerance=TOLERANCE)
    except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
        for file in path.iterdir():
            file.unlink()
        report = {"status": "failed", "error": str(error), "fit_seconds": monotonic() - started}
    return report


def horizon_summary(records):
    # A sampled diagnostic keeps memory bounded on larger development slices.
    step = max(1, (len(records) + 99999) // 100000)
    selected = records[::step]
    elapsed = selected["endpoint"] - selected["id"]
    result = np.quantile(elapsed, [0, 0.5, 0.99, 1]).tolist()
    return dict(zip(("min_sample_ns", "p50_sample_ns", "p99_sample_ns", "max_sample_ns"), result),
                n_sample=len(selected), sample_stride=step)


def artifact_hashes(root):
    return {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob("*"))
            if path.is_file() and path != root / "run.json"}


def read_run(path):
    report = read_json(path / "run.json")
    if report["version"] != 1 or report["artifacts"] != artifact_hashes(path):
        raise ValueError("Run artifacts missing, changed, or unrecognized")
    return report


def has_checkpoints(report):
    return all("validation" in model for model in report["models"].values())


def train(data, config, output):
    recipes = recipes_from(config)
    horizon = positive_int(config["horizon"], "horizon")
    cap = config.get("train_cap")
    if cap is not None:
        positive_int(cap, "train_cap")
    selection_cap = config.get("selection_cap")
    if selection_cap is not None:
        positive_int(selection_cap, "selection_cap")
    history = max(recipe["history"] for recipe in recipes)
    output = external(output)
    corpus = Dataset(data)
    software = provenance()
    if any(recipe["family"] == "catboost" for recipe in recipes):
        try:
            software["dependency_versions"]["catboost"] = version("catboost")
        except PackageNotFoundError:
            software["dependency_versions"]["catboost"] = None
    bindings = {"dataset_sha256": digest(corpus.path / "dataset.json"),
                "config": config, "software": software,
                "blas_thread_env": {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}}
    if output.exists():
        with lock(output.with_name(output.name + ".lock"), exclusive=False):
            report = read_run(output)
            if report["bindings"] != bindings:
                raise ValueError("Existing run has different dataset, recipe or software bindings")
            if not has_checkpoints(report):
                raise ValueError("Existing run is missing fitted checkpoints. Use a new output directory to retry.")
            return report
    with activity(), publish(output) as stage:
        configure()
        records = {}
        coverage = {}
        for role in ROLES:
            records[role], coverage[role] = targets(
                corpus.shards[role], history, horizon, stage / f"{role}-targets.npy",
                cap if role == "train" else None,
            )
            coverage[role]["elapsed_horizon"] = horizon_summary(records[role])
        selection = records["validation"]
        selection_path = "validation-targets.npy"
        if selection_cap is not None and selection_cap < len(selection):
            ordinals = np.linspace(0, len(selection) - 1, selection_cap, dtype=np.int64)
            selection = selection[ordinals]
            selection_path = "selection-targets.npy"
            np.save(stage / selection_path, selection)
        temporal_features = temporal_features_flag(config)
        normalizer = normalization(corpus.shards["train"], records["train"], history,
                                   temporal_features=temporal_features)
        write_json(stage / "normalizer.json", normalizer)
        zero_path = stage / "zero"
        zero_path.mkdir()
        validation = evaluation_windows(corpus, "validation", records, normalizer, 1, temporal_features)
        zero_mse, zero_mae = score(None, validation, 512, zero_path / "predictions.npy")
        models = {"zero": {"status": "completed", "validation": metrics(zero_mse, zero_mae, zero_mse)}}
        for recipe in recipes:
            models[recipe["name"]] = model_run(stage, recipe, corpus, records, selection, normalizer, zero_mse,
                                               temporal_features=temporal_features)
        report = {"version": 1, "bindings": bindings, "scope": corpus.manifest["scope"],
                  "target": "future mid-price log return in basis points", "selection": "minimum validation MSE",
                  "checkpoint_selection": {
                      "count": len(selection), "targets": selection_path,
                      "sampling": "evenly spaced chronological ordinals" if selection is not records["validation"] else "all",
                  },
                  "comparison_history": history, "horizon_triggers": horizon, "coverage": coverage,
                  "train_sampling": "evenly spaced chronological ordinals before fitting", "models": models,
                  "artifacts": artifact_hashes(stage)}
        write_json(stage / "run.json", report)
    return report


def verify(run):
    path = Path(run)
    report = read_run(path)
    recipes = recipes_from(report["bindings"]["config"])
    for recipe in recipes:
        name = recipe["name"]
        if not (path / name / "model.npz").is_file():
            raise ValueError(f"Missing fitted checkpoint: {name} ({report['models'][name]['status']})")
    configure()
    normalizer = read_json(path / "normalizer.json")
    n_features = len(feature_names(temporal_features_flag(report["bindings"]["config"])))
    results = {}
    for recipe in recipes:
        name = recipe["name"]
        model_path = path / name / "model.npz"
        fixture_path = path / name / "fixture.npz"
        with np.load(model_path, allow_pickle=False) as checkpoint, np.load(fixture_path, allow_pickle=False) as fixture:
            model = MODELS[recipe["family"]]({**recipe, "device": "cpu"}, dict(checkpoint), n_features=n_features)
            x = standardize(fixture["inputs"], np.asarray(normalizer["mean"]), np.asarray(normalizer["scale"]))
            actual = model.predict(x)
            expected = fixture["outputs"]
            if actual.shape != expected.shape or not np.allclose(actual, expected, **report["models"][name]["tolerance"]):
                raise ValueError(f"Reloaded predictions differ for {name}")
            results[name] = {"samples": len(x), "max_absolute_error_bps": float(np.max(np.abs(actual - expected)))}
    return results
