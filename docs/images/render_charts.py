"""Render the README charts.

Values are copied from the retained experiment reports; the size-screen chart
reads the study report CSV. Usage:

    python render_charts.py OUTPUT_DIR STUDY_REPORT_CSV
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1])
SWEEP_CSV = Path(sys.argv[2])

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# FI-2010 caveated protocol, identical 138,408 test windows, seed 42.
# Latency: batch-one p50 (µs), completed call including local input preparation.
mlplob = [
    ("CPU eager", 12418.0, 0.8147),
    ("CPU ONNX Runtime", 11624.0, 0.8147),
    ("CUDA eager", 2436.6, 0.8147),
    ("CUDA Graph", 533.2, 0.8147),
    ("CUDA Graph +\nGPU-resident history", 497.4, 0.8147),
]
trees = [  # native C++ streaming boundary
    ("CatBoost 1440f", 3.206, 0.4938),
    ("CatBoost 720f", 2.225, 0.4982),
    ("CatBoost 288f", 2.064, 0.5370),
    ("CatBoost 144f", 2.013, 0.4582),
    ("LightGBM 288f", 22.497, 0.5271),
    ("XGBoost 288f", 42.300, 0.5550),
    ("XGBoost 288f, 64 rounds", 17.012, 0.5818),
]
ridge = [
    ("Ridge 144f", 0.131, 0.3991),
    ("Ridge 288f", 0.391, 0.5230),
    ("Ridge 720f", 0.581, 0.5757),
    ("Ridge 1440f", 1.572, 0.5814),
]

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=160)
for name, pts, color, marker in (
    ("MLPLOB, 6.3M parameters, 384-row history", mlplob, BLUE, "o"),
    ("Gradient-boosted trees, native C++", trees, ORANGE, "s"),
    ("Ridge classifier, native C++", ridge, AQUA, "D"),
):
    ax.scatter(
        [p[1] for p in pts],
        [p[2] for p in pts],
        s=64,
        color=color,
        marker=marker,
        edgecolor="white",
        linewidth=2,
        label=name,
        zorder=3,
    )

labels = {
    "CPU eager": (0, 10, "center"),
    "CUDA eager": (0, 10, "center"),
    "CUDA Graph": (6, -26, "left"),
    "CatBoost 288f": (8, -4, "left"),
    "XGBoost 288f, 64 rounds": (0, 10, "center"),
    "LightGBM 288f": (8, -14, "left"),
    "Ridge 1440f": (8, -4, "left"),
    "Ridge 144f": (8, -4, "left"),
}
for pts in (mlplob, trees, ridge):
    for name, x, y in pts:
        if name in labels:
            dx, dy, ha = labels[name]
            ax.annotate(
                name,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=9,
                color=TEXT,
            )

ax.set_xscale("log")
ax.set_xlim(0.08, 30000)
ax.set_ylim(0.3, 0.88)
ax.set_xlabel("Batch-one p50 latency, µs (log scale)")
ax.set_ylabel("Test macro-F1")
ax.set_title(
    "FI-2010: prediction quality vs. single-prediction latency",
    loc="left",
    color=TEXT,
    fontsize=13,
    pad=12,
)
ax.legend(loc="lower right", frameon=False, fontsize=9.5)
fig.text(
    0.01,
    0.01,
    "Seed 42, same 138,408 test windows. One pinned Ryzen 7 7735HS core; RTX 4060 Laptop GPU. "
    "Medians of three repeats × 10,000 calls.",
    fontsize=8,
    color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "fi2010-quality-latency.png")
plt.close(fig)

# MLPLOB size screen: CPU native ONNX Runtime vs CUDA Graph latency by size.
rows = [r for r in csv.DictReader(SWEEP_CSV.open()) if r["boundary"] == "primary"]
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
for runtime, label, color, marker in (
    ("native-ort", "CPU, native ONNX Runtime (1 core)", BLUE, "o"),
    ("cuda-graph", "GPU, CUDA Graph replay", ORANGE, "s"),
):
    sel = [r for r in rows if r["runtime"] == runtime]
    ax.scatter(
        [int(r["unique_parameters"]) for r in sel],
        [float(r["median_repeat_p50_us"]) for r in sel],
        s=48,
        color=color,
        marker=marker,
        edgecolor="white",
        linewidth=1.5,
        label=label,
        zorder=3,
    )
ax.set_xscale("log")
ax.set_xlabel("Unique model parameters (log scale)")
ax.set_ylabel("Batch-one p50 latency, µs")
ax.set_ylim(0, None)
ax.set_title(
    "MLPLOB size screen: 44 models, CPU vs. GPU single-prediction latency",
    loc="left",
    color=TEXT,
    fontsize=13,
    pad=12,
)
ax.legend(loc="upper left", frameon=False, fontsize=9.5)
fig.text(
    0.01,
    0.01,
    "Seed 42, development data only (validation days 6–7). Timer covers input copy, "
    "full model and CPU-visible argmax. Medians of three repeats × 10,000 calls.",
    fontsize=8,
    color=MUTED,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "mlplob-size-latency.png")
plt.close(fig)
