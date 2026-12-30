"""Post-freeze diagnostic: how long did a 90% promise *have* to be?

For each city and test fortnight, the smallest constant c such that the quantile
model plus c is on time for 90% of the test orders, chosen knowing those orders
(hindsight). No real method can do this. It is the floor that adaptive
conformal's mean promise is compared with.

Reproduces the exact orders of `etapromise.shift` for the same seeds.
Run: python scripts/hindsight.py [seeds]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from etapromise import methods, samples, shift


def one(seed: int, scenario: str) -> dict:
    rng = np.random.default_rng(seed)
    prep = samples.restaurants(rng)
    train = samples.orders(range(0, 42), rng, prep)
    cal = samples.orders(range(42, 56), rng, prep)
    test = samples.orders(range(56, 70), rng, prep, shift.SCENARIOS[scenario])
    models = methods.Models(train)
    q_cal, q_test = models.q90.predict(cal.X), models.q90.predict(test.X)
    aci = methods.adaptive(q_test, cal.minutes - q_cal, test)
    c = float(np.quantile(test.minutes - q_test, 1 - methods.ALPHA))
    return {"seed": seed, "scenario": scenario,
            "aci_promise": float(aci.mean()), "aci_on_time": float(np.mean(test.minutes <= aci)),
            "hindsight_promise": float(q_test.mean() + c),
            "hindsight_on_time": float(np.mean(test.minutes <= q_test + c))}


def main() -> None:
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    out = Path("reports/hindsight.jsonl")
    done = set()
    if out.exists():
        done = {(r["seed"], r["scenario"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    for seed in seeds:
        for scenario in ("normal", "courier_shortage"):
            if (seed, scenario) in done:
                continue
            with open(out, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(one(seed, scenario)) + "\n")
            print(f"seed {seed} {scenario} done", flush=True)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    lines = ["Post-freeze diagnostic. Hindsight = the quantile model plus the one constant that is on time "
             "for exactly 90% of that fortnight's orders, chosen after seeing them. ± is the 95% margin over seeds.",
             "", "| test weeks | ACI on time | ACI mean promise | hindsight mean promise | ACI paid extra |",
             "|---|---|---|---|---|"]
    for scenario in ("normal", "courier_shortage"):
        r = [x for x in rows if x["scenario"] == scenario]
        extra = np.array([x["aci_promise"] - x["hindsight_promise"] for x in r])

        def ms(v):
            v = np.asarray(v)
            return f"{v.mean():.1f} ± {1.96 * v.std(ddof=1) / np.sqrt(len(v)):.1f}"

        lines.append(f"| {scenario} ({len(r)} seeds) | {100 * np.mean([x['aci_on_time'] for x in r]):.1f}% | "
                     f"{ms([x['aci_promise'] for x in r])} | {ms([x['hindsight_promise'] for x in r])} | {ms(extra)} min |")
    text = "\n".join(lines) + "\n"
    Path("reports/hindsight.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
