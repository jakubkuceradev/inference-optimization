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
