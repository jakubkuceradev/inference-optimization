# Low-latency inference for limit-order-book models

An experimental study of how fast a deep limit-order-book (LOB) forecaster can
answer one prediction, and what that speed costs in accuracy. The project
trains [MLPLOB](https://github.com/LeonardoBerti00/TLOB) on the public FI-2010
dataset, then serves the same weights through several CPU and GPU runtimes.
Gradient-boosted trees and linear models serve as lighter comparators. Every
latency is a measured, warmed, batch-one call on a laptop: one pinned Ryzen 7
7735HS core and an RTX 4060 Laptop GPU.

This is systems research in progress for a master's thesis. It is not a trading
strategy.

![Test macro-F1 against batch-one latency for MLPLOB runtimes, tree ensembles and ridge classifiers](docs/images/fi2010-quality-latency.png)

## Results

### CUDA Graph replay cuts MLPLOB GPU latency 4.6×

The reference MLPLOB has 6.3M parameters and reads a 384-row history. On the
138,408 FI-2010 test windows it reaches 88.86% accuracy and 0.815 macro-F1,
against 70.97% and 0.277 for always predicting the majority class. All runtimes
below load the same checkpoint and predict the same class for every window.

| Runtime | p50 | p99 |
|---|---:|---:|
| CPU, PyTorch eager, 1 core | 12,418 µs | 14,339 µs |
| CPU, ONNX Runtime, 1 core | 11,624 µs | 12,877 µs |
| GPU, PyTorch eager | 2,437 µs | 4,133 µs |
| GPU, CUDA Graph replay | 533 µs | 590 µs |
| GPU, CUDA Graph with GPU-resident history | 497 µs | 528 µs |

Each timed call starts from a CPU-side input and ends after the CPU has read the
predicted class. GPU calls therefore include host-to-device and device-to-host
copies. Keeping the 384-row history on the GPU means each call uploads one
576-byte feature row instead of a 221 KB window.

CUDA Graph replay brings p99 under a millisecond in every repeat. Eager CUDA
spends most of its time launching kernels, and replaying one captured graph
removes that overhead without changing a single output bit.

### A 4,860-parameter MLPLOB answers in 36 µs on one CPU core

The size screen trains 44 smaller MLPLOB variants. History ranges from 16 to
128 rows, width from 32 to 64, depth from 1 to 4, with 40 or 144 input features.
Validation macro-F1 stays between 0.793 and 0.810 across a 60× range of
parameter counts, so the smallest models give up little quality.

![Batch-one latency against parameter count for 44 MLPLOB variants on CPU and GPU](docs/images/mlplob-size-latency.png)

- Below 58k parameters, native ONNX Runtime on one CPU core beats the GPU for
  every model. The smallest model takes 36 µs on CPU and 95 µs on the GPU.
- Above 80k parameters, CUDA Graph replay wins for every model. GPU latency
  stays between 145 and 220 µs while CPU latency grows to 527 µs.
- GPU latency never drops below 95 µs, even for the smallest model. A separate
  diagnostic pushed a tiny linear model through the same GPU path in 38 µs,
  against 7 µs on CPU.

The screen uses only development data: FI-2010 days 1 to 5 train and days 6
and 7 validate. Its F1 scores are not comparable with the test scores above.

### Native C++ AVX2/FMA prototype cuts an 8,396-parameter MLPLOB to 5.6 µs

An exploratory native C++ FP32 prototype (not yet integrated into the packaged
runners in `src/`) targets a small development-selected MLPLOB (history 16,
width 32, depth 1, 144 features; 8,396 parameters; 0.8096 validation macro-F1).
Replacing the ONNX Runtime graph with fused AVX2/FMA linear, GELU, LayerNorm
and BiN prefix kernels on one pinned CPU core cuts warm batch-one latency from
28.4 µs median / 48.5 µs p99 to 5.64 µs median / 7.58 µs p99 (5.47 / 7.42 µs
with refined reciprocal normalization), while passing full-validation numerical
gates with unchanged predictions across all 72,568 validation windows.

### Native tree inference takes 0.1 to 42 µs, at a large accuracy cost

The comparators run inside a C++ loop through each library's native API, with
no Python in the timed path. The streaming timer includes updating the rolling
feature state.

| Model | Features | Test macro-F1 | p50 | p99 |
|---|---:|---:|---:|---:|
| Ridge classifier | 144 | 0.399 | 0.13 µs | 0.32 µs |
| Ridge classifier | 1,440 | 0.581 | 1.57 µs | 2.60 µs |
| CatBoost, 256 trees | 288 | 0.537 | 2.06 µs | 2.50 µs |
| LightGBM, 768 trees | 288 | 0.527 | 22.5 µs | 36.3 µs |
| XGBoost, 768 trees | 288 | 0.555 | 42.3 µs | 60.3 µs |

Temporal features matter more than the choice of library. For XGBoost at depth 4
and 64 rounds, adding a five-snapshot mean to the current 144 features raises
test macro-F1 from 0.449 to 0.582. No shallow model approaches MLPLOB's 0.815,
which sees 384 rows of history.

### Numerical checks are strict, and failures are reported

Every runtime is checked against PyTorch eager CPU output with a tolerance
fixed before any test data is read:
`abs(error) <= 3e-5 + 3e-4 * abs(reference)`. Failures are reported rather than
loosened.

- Compiled PyTorch and ONNX Runtime pass the check on 96% and 99% of test
  windows. Their largest logit errors are 0.043 and 0.0088, and neither changes
  a predicted class.
- In the size screen, 91% of CPU outputs and 97% of GPU outputs pass the check.
  Across 3.2 million outputs per device, 30 CPU and 21 GPU predictions change
  class. One model passes on every CPU output and none on every GPU output, so
  the size chart shows measured speed, not verified equivalence.
- All 2,076,120 native tree predictions are bitwise identical to their Python
  predictions.

## What the timings include

- **Timed:** copying the input into the runtime, the complete model, any
  host-to-device and device-to-host copies, and reading the predicted class.
- **Not timed:** generating features from a raw market feed, network, queueing,
  disk, model loading and compilation.
- **Repeats:** each runtime runs three repeats of 10,000 calls after a warm-up.
  The tables report the median across repeats of each repeat's quantile. Every
  observation is kept, including outliers.
- **Hardware:** laptop clock speed, temperature and background load were not
  controlled.

All results come from one training seed, so they carry no confidence intervals.
FI-2010 covers ten trading days from five Nordic stocks in 2010. Its
normalization and session boundaries are only partly documented. The results
do not establish profitability, generalization to other markets, or a
production latency guarantee.

## What is in the repository

- `src/inference_baselines/`: data auditing and preparation, MLPLOB training
  with resumable checkpoints, the runtime adapters (PyTorch eager,
  `torch.compile`, ONNX Runtime, CUDA Graph) and the timing harness.
- `src/inference_baselines/native/`: C++ runners for ONNX Runtime, the tree
  libraries, and the streaming feature state.
- `src/inference_baselines/study/`: the size study. It freezes a plan, trains
  each model in a fresh process, resumes after interruption, and binds every
  result to the data, source and dependency hashes.
- `src/inference_baselines/configs/`: the fixed training recipes, model
  manifests and feature definitions.
- `tests/`: unit and integration tests.

`inference-baselines` runs the FI-2010 baselines, `inference-study` runs the
size study, and `inference-replay` runs the [CPU FIFO replay pilot](docs/event-driven-replay.md).
Datasets, checkpoints and raw measurements live outside the checkout.

## Run the tests

You need Python 3.14 and [uv](https://docs.astral.sh/uv/). The lockfile pins
every dependency, and the `cpu` extra installs the CPU build of PyTorch.

```sh
uv sync --locked --extra cpu
uv run --extra cpu python -m unittest discover -s tests
```

For the BTC/USD development pipeline, see [Kraken training](docs/kraken-training.md).

The suite runs 41 tests in about 20 seconds. Four tests skip unless the pinned
upstream model source, ONNX Runtime headers or a CUDA device are present.

## Further reading

- [FI-2010 baselines](docs/baselines.md): the data protocol, training recipe,
  and commands to reproduce each experiment.
- [MLPLOB size study](docs/mlplob-study.md): how a campaign is planned,
  frozen, trained, resumed, evaluated and reported.
- `docs/images/render_charts.py` redraws the two charts from the result
  records.

## Attribution

FI-2010 is by Ntakaris et al., published by BigDataFinance under CC BY 4.0. The
MLPLOB model code is adapted from
[TLOB](https://github.com/LeonardoBerti00/TLOB) under the MIT licence; see
[LICENSE-TLOB](LICENSE-TLOB).
