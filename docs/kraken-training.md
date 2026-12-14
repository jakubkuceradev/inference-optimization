# Kraken development training

The Kraken pipeline reconstructs BTC/USD Book10 from the local CryptoHFTData
archive, trains on causal windows, and matches all validation predictions by
UTC receipt timestamp. The full pilot preset covers ridge, MLP, MLPLOB, TCN,
GRU, TLOB, and CatBoost, alongside the zero-return benchmark.
To add a family, register an adapter in `inference_baselines.kraken.models`
and declare it in a run recipe. The adapter validates the recipe before
allocating model state. It fits on chronological normalized
`[batch, history, 40]` windows and predicts one return in basis points per row.
The fit can use the provided validation MSE callback to select weights. Its
result supplies a status and numeric checkpoint arrays. The shared pipeline
owns source provenance, targets, normalization and scoring.

Install with `uv sync --extra cpu --extra kraken --extra trees` for the
full preset. The trees extra supplies CatBoost. The commands below assume
the installed environment is active. Keep data and run directories outside
checkouts. Set CPU BLAS thread environment variables before launching if
changing the default of one.

## Prepare bounded development slices

Use a source JSON file with the archive's acquisition ledger and UTC interval
bounds. Ledger paths may be relative to the source JSON file. The example uses
the January 8–14 weekly ledger and the slices verified in the pilot.

```json
{
  "scope": "pilot",
  "ledgers": ["/data/kraken/2026-01-08-week/downloads.jsonl"],
  "max_gap_ns": 5000000000,
  "train": {
    "warmup": "2026-01-08T00:36:00Z",
    "start": "2026-01-08T00:36:30Z",
    "end": "2026-01-08T00:37:05Z"
  },
  "validation": {
    "warmup": "2026-01-08T02:02:50Z",
    "start": "2026-01-08T02:03:00Z",
    "end": "2026-01-08T02:03:40Z"
  }
}
```

```sh
inference-kraken prepare --source /runs/kraken-source.json --output /runs/kraken-data
```

Each role also accepts an ordered list of slice objects with the same keys.
Warm-up through end must be nonoverlapping across slices. Reconstruction
restarts at every slice, and no feature history or target crosses slices.
For a list, the manifest reports the UTC bounds and audit for each slice in
order, including any slices that emitted zero triggers. Each role must
produce data. UTC bounds support nanosecond precision.
The warm-up interval builds the book
before the first eligible trigger. It supplies no eligible feature history.
The reader hashes each used object, checks hourly bounds with the acquisition's
5 ms tolerance, and coalesces equal receipts across contiguous hours. It
reserves 5 ms at each unpaired file edge to avoid consuming a partial group.
The reader uses stored row order for repeated prices within a single object.
Conflicting final values across objects and mixed snapshot/update groups break
continuity. A reset requires a complete 1,000-level snapshot per side. After
each group the book is maintained at subscribed depth. Five seconds without a
book group is the example's configurable reset threshold. Source objects and
coverage, missing hours, continuity breaks, snapshot timestamps, and hashes
are recorded in `dataset.json`. For March 5–11, keep the acquisition
`manifest.json` alongside the ledger so the dataset records the original ETH
timestamp waiver. [CryptoHFTData Kraken format](https://www.cryptohftdata.com/docs/wire-format-kraken-spot)
[Kraken Book API](https://docs-legacy.kraken.com/api/docs/websocket-v2/book/)

The reset rules detect only observable discontinuities. The Parquet archive
lacks the native checksum and sequence information needed to certify event
continuity. Keep archive objects, snapshots, fixed book-input fixtures, and
per-trigger records in the local experiment store under the provider's
personal/internal-use terms. [CryptoHFTData terms](https://www.cryptohftdata.com/terms)

Pilot roles both lie within the benchmark training dates. An explicit
`development` scope uses January 1–April 14 and April 16–May 19 for the two
roles, including the agreed split and proposed one-day purges. Date boundaries
are UTC. The final hold-out starts May 21 and is outside this CLI.

## Full family preset

Run the checked-in CPU recipes against any prepared pilot dataset. They use
seed 42, a 16-trigger input, a 10-trigger target, and a 4,096-window training
cap. All eligible validation windows are scored. With the full 4,096 training
windows, limit the slice to 45,904 eligible validation windows for CatBoost.

```sh
inference-kraken train --data /runs/kraken-data --config src/inference_baselines/configs/kraken-family-pilot.json --output /runs/kraken-families
inference-kraken verify --run /runs/kraken-families
```

| Family | Pilot implementation |
|---|---|
| Ridge and MLP | Flattened normalized windows |
| MLPLOB | Existing mixer blocks and BiN with a scalar output |
| TCN | Residual, causal convolutions with doubling dilation and final-position readout |
| GRU | Window-local recurrent state and final-state readout |
| TLOB | Compact dual-axis model with BiN, learned positions, standard multi-head attention across time and features, and a scalar head |
| CatBoost | CPU regression over flattened windows with validation-selected tree count |

The TLOB recipe preserves the two attention axes and final compression. It uses
standard attention projections and omits the original classification head.
Both MLPLOB and TLOB require at least eight history steps and eight hidden
features so the final compression retains at least two values along each axis.
[Reference TLOB implementation](https://github.com/LeonardoBerti00/TLOB/blob/f1c0af4d81067978914361766db0457a7d8b6a46/models/tlob.py)

CatBoost interprets `epochs` as boosting rounds. It selects a tree count by
validation RMSE on the same IDs used by the shared evaluator, and stores its
native CBM bytes inside `model.npz`. The CPU fit checks its time budget between
boosting rounds. Its two in-memory feature matrices have a combined 32-million
value limit. Keep the training cap and checkpoint selection within that limit.
[CatBoost fit documentation](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit)

## Fit and verify

For a smaller MLP/ridge run, save a configuration with an explicit horizon and
per-recipe budgets.

```json
{
  "horizon": 10,
  "train_cap": 4096,
  "recipes": [
    {
      "name": "ridge", "family": "ridge", "history": 16, "device": "cpu",
      "seed": 42, "batch_size": 256, "epochs": 1, "seconds": 20,
      "parameters": {"alpha": 1}
    },
    {
      "name": "mlp", "family": "mlp", "history": 16, "device": "cpu",
      "seed": 42, "batch_size": 128, "epochs": 4, "seconds": 20,
      "parameters": {"width": 16, "learning_rate": 0.001}
    }
  ]
}
```

```sh
inference-kraken train --data /runs/kraken-data --config /runs/kraken-recipes.json --output /runs/kraken-pilot
inference-kraken verify --run /runs/kraken-pilot
```

Each split uses the longest declared history to choose common target IDs. A
shorter-history recipe uses the suffix of each corresponding window. The
optional cap selects evenly spaced eligible training IDs, after labels are
formed. MLP training shuffles within bounded blocks and rotates the starting
block each epoch for larger runs. Normalization uses the union of snapshots in the retained training
windows. Set optional `selection_cap` on a run to use evenly spaced
chronological validation IDs for checkpoint selection in all iterative
recipes. The run saves those targets when it takes a subset. Its selected
checkpoints and the zero-return baseline always score every eligible
validation ID. This keeps CatBoost's in-memory evaluation matrix bounded
independently of post-fit scoring. Use optional per-recipe `patience` to stop
after consecutive epochs or CatBoost rounds without a new validation best.
The epoch cap and fit deadline still apply. Fixed input batches and
reference outputs are stored with numerical weights and checked in a fresh
CPU process. Verification requires a fitted checkpoint for each recipe.

Neural fits record optimization-batch training MSE and full matched validation
MSE for each completed epoch. CatBoost records training and validation MSE
per boosting round. The training figures describe different points in each
optimizer's fit and are intended for learning curves within a family.

The fit checks its time budget between batches and at fit completion.
Preparation, artifact publication, and scoring the selected model are
separate. A budget-stopped neural fit can retain its best fully scored epoch. Ridge
needs the full fit to publish a checkpoint. The pilot MLP accepts up to four
million parameters and 16 million hidden activations per batch. Changing a
recipe or data requires a new output directory. Matching runs with a
checkpoint for every model are reused after artifact hash checks. A run with
missing checkpoints reports a failure exit status and retains its audit.
Use a new output directory to retry it.
