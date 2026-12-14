# CPU FIFO replay pilot

`inference-replay` measures how bursty LOBSTER Book10 arrivals affect a
single-core inference worker. Run the workflow once for INTC and once for GOOG.
Use a Linux CPU from the process affinity mask and a C++20 compiler
(`CXX` defaults to `c++`). Install the repository package or replace
`inference-replay` with `PYTHONPATH=src python -m inference_baselines.replay`
from the checkout. The pilot itself runs without PyTorch or ONNX Runtime.

```sh
cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
inference-replay prepare --archive /data/lobster_INTC_2012-06-21_10.zip --output /runs/intc-trace
inference-replay run --trace /runs/intc-trace --cpu "$cpu" --output /runs/intc-run
inference-replay report --run /runs/intc-run --output /runs/intc-report
```

All output directories must be new and outside the checkout. The importer
also accepts `--messages` and `--book` for extracted CSV files. Use both files
from the same LOBSTER archive and preserve their original row order. Book rows
have no event IDs, so a reordered file with the same row count can pass format
checks and produce incorrect triggers. The importer consumes paired rows in
order and emits a trigger when the final top 10 changes across
an equal-timestamp batch. If the file supplies no state before the session,
the first session batch establishes the initial book. The manifest records
the source decimal precision, nanosecond rounding and the initial state.
Distinct source timestamps that round to the same offset keep separate trigger
IDs and their source order. LOBSTER timestamps are exchange event times.

`run` selects the densest nonempty window and up to three near the lower
quartile of the remaining windows by trigger count. Ties go to the earliest
windows. Set `--window-ms` and `--lead-in-ms` to change the default 1 s scored window and
1 s lead-in. Each paced capture starts with an empty worker at the first
retained arrival. A finite lead-in approximates pre-window backlog. Increase
it if the carry-in could materially affect the scored window. Each paired back-to-back capture uses that same input slice and warm-up.
Three paired repeats and 200 warm-up calls are the defaults. The CLI shares
the study activity lock so its preparation and reporting cannot overlap
controlled measurements.

The C++ worker runs a fixed synthetic 32→64→3 FP32 MLP with a synchronous
argmax, alongside an empty calibration adapter. Inputs are preloaded and
generated from trigger IDs, so the two timing modes use identical requests.
The detailed capture timestamps model entry after the input copy. The pilot
measures from scheduled arrival to decision completion, including worker wait. Its separate service measurement starts at dispatch and includes
input access, inference and consumption of the result. Feature generation,
book application and network are outside the measured workload. Laptop results
are exploratory and can reflect host contention and frequency variation.

The report includes full-session offline FIFO estimates for each repeat,
paired estimates and observed latencies on scored windows, and empty-adapter
and reduced-stamp diagnostics. `requests.csv.gz` carries IDs, stage timestamps,
decisions and derived per-request durations. Captures drain the FIFO and
retain late requests. The report splits arrival-to-start delay into time
occupied by prior FIFO work and the remaining dispatch delay. The primary
offline FIFO advances at decision completion. A sensitivity variant advances
at worker release, including per-event bookkeeping up to the occupancy stamp.
Request latency ends at decision completion in both cases. The small remainder
of the loop after the occupancy stamp is observable as inter-service time in the raw
back-to-back capture.

`summary.json` reports nearest-rank p50, p99 and p99.9. The equivalence test
uses the median absolute paired difference and a tolerance of 1 µs or 10% of
the median paced quantile, whichever is larger. A p99.9 claim requires 100,000
distinct scored requests per trace. Repeats contribute to variability
measurement. A short pilot will typically report p99.9 as under-sampled.
The paired results describe the selected windows and host; full-session
offline estimates retain that qualification. The output also preserves
calibration and individual repeat results when agreement fails.

## Trained Kraken checkpoints on native CPU runtimes

Use a prepared LOBSTER trace and a Kraken `prepare` and `train` pair from
[Kraken training](kraken-training.md). Select a fitted neural recipe (`mlp`,
`mlplob`, `tcn`, `gru`, or `tlob`) and pass the matching ONNX Runtime headers
through `--ort-include` or `ORT_INCLUDE_DIR`. Plain MLP defaults to both the
plain C++ reference and ONNX Runtime CPU; the other neural families run through
the same native ONNX Runtime CPU worker. Pass `--backend onnxruntime` to run
only ONNX Runtime for a matched cross-family capture.

```sh
inference-replay run-kraken --trace /runs/intc-trace \
  --data /runs/kraken-data --model-run /runs/kraken-pilot --recipe mlp \
  --cpu "$cpu" --window-ms 5000 --lead-in-ms 1000 --output /runs/kraken-timing
```

This pilot uses the densest nonempty LOBSTER window, with a lead-in, and maps
each arrival to the next eligible Kraken validation trigger in one continuous
segment. The trace and Kraken IDs are retained in `mapping.npy`. Each selected
backend runs uncompressed pacing and a matched back-to-back capture on one
pinned CPU. The timed service includes copying the input to a reused buffer,
synchronous inference, and reading one FP32 forecast. Feature construction,
normalization, model export, compilation, warm-up, and capture-file writes are
outside service. The plain C++ MLP is a reference implementation for plain MLP
recipes only. The ONNX Runtime CPU session uses a single thread and prebound
FP32 input and output buffers.
[ONNX Runtime I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)

The command checks every captured forecast, including lead-in, against the saved
checkpoint evaluated in PyTorch. It atomically publishes the arrivals, input
mapping, model artifacts, raw captures and `run.json`. The latter contains
per-repeat summaries for observed pacing and offline FIFO simulated from
back-to-back decision completion, plus a worker-occupancy sensitivity check.
The report gives distinct request counts, artifact hashes and, when both plain
MLP backends run, direct paired forecast differences between them.
The final field of each raw record contains FP32 forecast bits stored in a
64-bit field. Keep these Kraken-derived artifacts in the local experiment
store. The maximum combined paced window and lead-in is 10 seconds per
capture. Treat tail figures with the same sample qualifications as the
synthetic pilot.
