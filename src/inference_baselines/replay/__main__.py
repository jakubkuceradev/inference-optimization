import argparse
from pathlib import Path
import subprocess

from ..common import external
from ..locking import activity
from .report import report
from .run import run
from .trace import prepare


def main():
    parser = argparse.ArgumentParser(prog="inference-replay")
    commands = parser.add_subparsers(dest="command", required=True)

    importer = commands.add_parser("prepare", help="prepare a LOBSTER Book10 trigger trace")
    importer.add_argument("--archive", type=Path)
    importer.add_argument("--messages", type=Path)
    importer.add_argument("--book", type=Path)
    importer.add_argument("--output", required=True)

    benchmark = commands.add_parser("run", help="measure one CPU FIFO replay experiment")
    benchmark.add_argument("--trace", required=True, type=Path)
    benchmark.add_argument("--output", required=True)
    benchmark.add_argument("--cpu", required=True, type=int)
    benchmark.add_argument("--repeats", type=int, default=3)
    benchmark.add_argument("--warmup", type=int, default=200)
    benchmark.add_argument("--window-ms", type=int, default=1000)
    benchmark.add_argument("--lead-in-ms", type=int, default=1000)

    kraken = commands.add_parser("run-kraken", help="time one trained Kraken checkpoint on native CPU backends")
    kraken.add_argument("--trace", required=True, type=Path)
    kraken.add_argument("--data", required=True, type=Path)
    kraken.add_argument("--model-run", required=True, type=Path)
    kraken.add_argument("--recipe", required=True)
    kraken.add_argument("--backend", choices=("native-mlp", "native-ridge", "native-catboost", "onnxruntime"))
    kraken.add_argument("--output", required=True)
    kraken.add_argument("--cpu", required=True, type=int)
    kraken.add_argument("--repeats", type=int, default=3)
    kraken.add_argument("--warmup", type=int, default=200)
    kraken.add_argument("--window-ms", type=int, default=1000)
    kraken.add_argument("--lead-in-ms", type=int, default=1000)
    kraken.add_argument("--ort-include", type=Path)
    kraken.add_argument("--forecast-atol", type=float)

    reporter = commands.add_parser("report", help="regenerate results from saved captures")
    reporter.add_argument("--run", required=True, type=Path)
    reporter.add_argument("--output", required=True)

    args = parser.parse_args()
    try:
        output = external(args.output)
        if args.command == "prepare":
            with activity():
                prepare(output, args.archive, args.messages, args.book)
        elif args.command == "run":
            run(args.trace.expanduser().resolve(), output, args.cpu, args.repeats, args.warmup,
                args.window_ms, args.lead_in_ms)
        elif args.command == "run-kraken":
            from .kraken import run_kraken

            run_kraken(args, output)
        else:
            with activity():
                report(args.run.expanduser().resolve(), output)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"inference-replay: {error}\n")


if __name__ == "__main__":
    main()
