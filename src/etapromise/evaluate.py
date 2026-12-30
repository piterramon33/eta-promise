"""Score every method on the test weeks, over many independent worlds (seeds).

Each seed draws ten new weeks of orders, refits the models and recomputes every
promise. Results are appended to a JSON-lines file as each seed finishes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import methods, samples

MAIN_METHODS = ["buffer_10min", "buffer_25pct", "split_conformal", "quantile_raw", "cqr", "cqr_segment",
                "aci_cqr", "in_sample_residuals"]


def score(minutes: np.ndarray, promise: np.ndarray, alpha: float = methods.ALPHA) -> dict:
    late = minutes > promise
    diff = minutes - promise
    q = 1 - alpha
    return {
        "coverage": float(1 - late.mean()),
        "promise_min": float(promise.mean()),
        "pinball": float(np.mean(np.maximum(q * diff, (q - 1) * diff))),
        "late_by_min": float(diff[late].mean()) if late.any() else 0.0,
    }


def daily_coverage(test: samples.Orders, promise: np.ndarray) -> list[float]:
    return [float(np.mean(test.minutes[test.day == d] <= promise[test.day == d])) for d in np.unique(test.day)]


def one_seed(seed: int) -> dict:
    train, cal, test = samples.split(seed)
    models = methods.Models(train)
    promises, facts = methods.promises(models, cal, test)
    out = {"seed": seed, "n_train": len(train), "n_cal": len(cal), "n_test": len(test), "facts": facts,
           "methods": {}}
    for name in MAIN_METHODS:
        p = promises[name]
        row = score(test.minutes, p)
        row["segments"] = {seg: float(np.mean(test.minutes[m] <= p[m])) if m.any() else float("nan")
                           for seg, m in test.segments.items()}
        row["segment_share"] = {seg: float(m.mean()) for seg, m in test.segments.items()}
        daily = daily_coverage(test, p)
        row["worst_day"] = min(daily)
        row["best_day"] = max(daily)
        out["methods"][name] = row
    out["finite_sample"] = finite_sample_check(models, cal, test, seed)
    return out


def finite_sample_check(models: methods.Models, cal: samples.Orders, test: samples.Orders, seed: int,
                        sizes=(9, 19, 49, 199), draws: int = 2000) -> dict:
    """Calibrate split conformal on tiny random subsets of the calibration weeks.

    With the ceil((n+1)(1-alpha)) rule, average coverage must stay at or above 90%
    even at n = 9. The plain quantile, without the correction, should fall below.
    """
    rng = np.random.default_rng(seed)
    cal_scores = cal.minutes - models.mean.predict(cal.X)
    test_scores = np.sort(test.minutes - models.mean.predict(test.X))
    out = {}
    for n in sizes:
        corrected, plain = [], []
        for _ in range(draws):
            sub = rng.choice(cal_scores, size=n, replace=False)
            corrected.append(np.searchsorted(test_scores, methods.conformal_quantile(sub), side="right"))
            plain.append(np.searchsorted(test_scores, methods.plain_quantile(sub), side="right"))
        out[str(n)] = {"corrected": float(np.mean(corrected) / len(test_scores)),
                       "plain": float(np.mean(plain) / len(test_scores))}
    return out


def run(path: str | Path, seeds: list[int]) -> list[dict]:
    path = Path(path)
    results = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {r["seed"] for r in results}
    for seed in seeds:
        if seed in done:
            continue
        r = one_seed(seed)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(r) + "\n")
        results.append(r)
        print(f"seed {seed} done", flush=True)
    return results


# ---------------------------------------------------------------- summary

def _ms(values) -> str:
    a = np.array(values, dtype=float)
    return f"{a.mean():.1f} ± {1.96 * a.std(ddof=1) / math.sqrt(len(a)):.1f}" if len(a) > 1 else f"{a.mean():.1f}"


def summarize(results: list[dict]) -> str:
    n = len(results)
    lines = [f"{n} seeds. Each: 6 weeks train, 2 weeks calibration "
             f"(~{np.mean([r['n_cal'] for r in results]):,.0f} orders), 2 weeks test "
             f"(~{np.mean([r['n_test'] for r in results]):,.0f} orders). ± is the 95% margin over seeds.", "",
             "### Overall (target: 90% on time)", "",
             "| method | on time | mean promise (min) | pinball loss | late orders are late by (min) | worst day |",
             "|---|---|---|---|---|---|"]
    for name in MAIN_METHODS:
        rows = [r["methods"][name] for r in results]
        lines.append(f"| {name} | {_ms([100 * x['coverage'] for x in rows])}% | {_ms([x['promise_min'] for x in rows])} | "
                     f"{_ms([x['pinball'] for x in rows])} | {_ms([x['late_by_min'] for x in rows])} | "
                     f"{_ms([100 * x['worst_day'] for x in rows])}% |")

    segs = list(results[0]["methods"]["cqr"]["segments"])
    shown = ["buffer_10min", "split_conformal", "quantile_raw", "cqr", "cqr_segment", "aci_cqr"]
    lines += ["", "### On time by segment", "",
              "| segment | share of orders | " + " | ".join(shown) + " |", "|---|---|" + "---|" * len(shown)]
    for seg in segs:
        share = np.mean([r["methods"]["cqr"]["segment_share"][seg] for r in results])
        # a seed whose test weeks hold no order of this segment has no coverage for it: skip that seed
        cells = [f"{np.nanmean([100 * r['methods'][m]['segments'][seg] for r in results]):.1f}%" for m in shown]
        present = sum(r["methods"]["cqr"]["segment_share"][seg] > 0 for r in results)
        note = "" if present == len(results) else f" (in {present} of {len(results)} seeds)"
        lines.append(f"| {seg}{note} | {100 * share:.1f}% | " + " | ".join(cells) + " |")

    cov = np.array([r["methods"]["split_conformal"]["coverage"] for r in results])
    n_cal, n_test = np.mean([r["n_cal"] for r in results]), np.mean([r["n_test"] for r in results])
    a = methods.ALPHA
    theory = math.sqrt(a * (1 - a) / n_cal + a * (1 - a) / n_test)
    fallback = np.mean([r["facts"]["test_orders_on_fallback"] for r in results])
    smallest = int(np.min([r["facts"]["smallest_segment_in_calibration"] for r in results]))
    lines += ["", "### Checks", "",
              f"- Spread of split-conformal coverage across seeds: sd {100 * cov.std(ddof=1):.2f} points; "
              f"if orders were independent it would be about {100 * theory:.2f}.",
              f"- cqr_segment fell back to the global constant for {100 * fallback:.2f}% of test orders "
              f"(smallest calibration segment seen: {smallest} orders; minimum used: {methods.SEGMENT_MIN}).", ""]
    fs = [r["finite_sample"] for r in results]
    lines += ["| calibration orders | coverage with the (n+1) correction | without it (plain quantile) |",
              "|---|---|---|"]
    for size in fs[0]:
        lines.append(f"| {size} | {_ms([100 * f[size]['corrected'] for f in fs])}% | {_ms([100 * f[size]['plain'] for f in fs])}% |")
    return "\n".join(lines)
