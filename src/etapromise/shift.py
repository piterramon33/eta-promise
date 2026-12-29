"""Two shifted test fortnights, written after the methods were frozen.

The models and calibration come from normal weeks. Then the test weeks change:
- `rainy`: three rainy days out of five instead of one. The features see rain,
  so a model that learned what rain does should keep its promises.
- `courier_shortage`: 40% fewer couriers every day. No feature shows it.

Only the methods in `methods.SHIFT_METHODS`, fixed before any result, are compared.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import evaluate, methods, samples

SCENARIOS = {
    "normal": samples.World(),
    "rainy": samples.World(rainy_day_share=0.6),
    "courier_shortage": samples.World(supply_level=0.6),
}


def one_seed(seed: int) -> dict:
    out = {"seed": seed}
    for name, world in SCENARIOS.items():
        rng = np.random.default_rng(seed)
        prep = samples.restaurants(rng)
        train = samples.orders(range(0, 42), rng, prep)
        cal = samples.orders(range(42, 56), rng, prep)
        test = samples.orders(range(56, 70), rng, prep, world)
        promises, _ = methods.promises(methods.Models(train), cal, test)
        rows = {}
        for m in methods.SHIFT_METHODS:
            p = promises[m]
            row = evaluate.score(test.minutes, p)
            daily = evaluate.daily_coverage(test, p)
            row["daily"] = daily
            row["first_3_days"] = float(np.mean(daily[:3]))
            row["last_7_days"] = float(np.mean(daily[-7:]))
            row["worst_day"] = min(daily)
            rows[m] = row
        out[name] = rows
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
        print(f"shift seed {seed} done", flush=True)
    return results


def summarize(results: list[dict]) -> str:
    ms = evaluate._ms
    lines = [f"{len(results)} seeds. Models and calibration from normal weeks; the two test weeks change. "
             "± is the 95% margin over seeds.", ""]
    for name in SCENARIOS:
        lines += [f"### {name}", "",
                  "| method | on time | mean promise (min) | first 3 days | last 7 days | worst day |",
                  "|---|---|---|---|---|---|"]
        for m in methods.SHIFT_METHODS:
            rows = [r[name][m] for r in results]
            lines.append(f"| {m} | {ms([100 * x['coverage'] for x in rows])}% | {ms([x['promise_min'] for x in rows])} | "
                         f"{ms([100 * x['first_3_days'] for x in rows])}% | {ms([100 * x['last_7_days'] for x in rows])}% | "
                         f"{ms([100 * x['worst_day'] for x in rows])}% |")
        lines.append("")
    return "\n".join(lines)
