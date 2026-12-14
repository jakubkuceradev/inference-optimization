"""Prepare, fit and verify bounded Kraken development runs."""

import argparse
from decimal import InvalidOperation
import json
import os
import sys

from ..common import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="reconstruct declared BTC/USD development slices")
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--output", required=True)
    fit = sub.add_parser("train", help="fit explicit model recipes and score shared validation targets")
    fit.add_argument("--data", required=True)
    fit.add_argument("--config", required=True)
    fit.add_argument("--output", required=True)
    verify = sub.add_parser("verify", help="reload saved models and check fixed input/output fixtures")
    verify.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    try:
        if args.command == "prepare":
            from .data import prepare
            prepare(args.source, args.output)
        elif args.command == "train":
            from .training import has_checkpoints, train
            report = train(args.data, read_json(args.config), args.output)
            print(json.dumps(report["models"], indent=2))
            return int(not has_checkpoints(report))
        else:
            from .training import verify
            print(json.dumps(verify(args.run), indent=2))
    except ModuleNotFoundError as error:
        if error.name != "pyarrow":
            raise
        print("Kraken preparation requires the kraken extra (PyArrow).", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, InvalidOperation) as error:
        print(str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
