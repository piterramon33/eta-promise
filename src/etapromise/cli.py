"""Command line.

  etapromise demo                 one simulated world: promises for a few orders, and how often each method is on time
  etapromise evaluate             every method over many seeds (slow), written to reports/
  etapromise shift                rainy and courier-shortage test weeks (slow), written to reports/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import evaluate, methods, samples


def cmd_demo(args) -> int:
    train, cal, test = samples.split(args.seed)
    models = methods.Models(train)
    promises, _ = methods.promises(models, cal, test)
    zones = samples.ZONES
    print("Five test orders (minutes):")
    print(f"{'zone':<10} {'km':>5} {'rain':>5} {'peak':>5} | {'buffer+10':>9} {'cqr':>6} {'cqr_seg':>8} | {'actual':>6}")
    rng = np.random.default_rng(args.seed)
    for i in rng.choice(len(test), size=5, replace=False):
        x = test.X[i]
        print(f"{zones[int(x[samples.COL['zone']])]:<10} {x[samples.COL['distance_km']]:>5.1f} "
              f"{'yes' if x[samples.COL['rain']] else 'no':>5} {'yes' if x[samples.COL['peak']] else 'no':>5} | "
              f"{promises['buffer_10min'][i]:>9.0f} {promises['cqr'][i]:>6.0f} {promises['cqr_segment'][i]:>8.0f} | "
              f"{test.minutes[i]:>6.0f}")
    print()
    print(f"{'method':<22} {'on time':>8} {'mean promise':>13}")
    for name in evaluate.MAIN_METHODS:
        s = evaluate.score(test.minutes, promises[name])
        print(f"{name:<22} {100 * s['coverage']:>7.1f}% {s['promise_min']:>10.1f} min")
    return 0


def cmd_evaluate(args) -> int:
    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    results = evaluate.run(out / "runs.jsonl", list(range(args.seeds)))
    text = evaluate.summarize(results)
    (out / "results.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_shift(args) -> int:
    from . import shift

    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    results = shift.run(out / "shift_runs.jsonl", list(range(args.seeds)))
    text = shift.summarize(results)
    (out / "shift.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="etapromise", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="one simulated world")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_demo)
    p = sub.add_parser("evaluate", help="every method over many seeds")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--reports", default="reports")
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("shift", help="rainy and courier-shortage test weeks")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--reports", default="reports")
    p.set_defaults(func=cmd_shift)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
