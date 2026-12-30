# eta-promise

A delivery app shows "arrives in 35 min". If the promise is too short, orders
arrive late. If it is too long, people don't order. This project compares ways
to set a promise that is kept **90% of the time**, and checks three things the
average hides: which orders get the broken promises, how long the promises are,
and what happens in a week unlike the ones the model learned from.

Everything runs on simulated food delivery orders. Delivery times are skewed,
and their spread grows with rain, peak hours and distance. One cause of delay
is hidden from every method: how many couriers are working that day.

## Results

20 simulated cities. Each one has 6 weeks of training orders, 2 weeks to
calibrate on (~8,400 orders) and 2 weeks to test on, in time order.

| how the promise is set | on time (target 90%) | mean promise | rain | over 8 km | short-staffed days (hidden) | worst day |
|---|---|---|---|---|---|---|
| point estimate + 10 min (hand-picked buffer) | 87.0% | 51.2 min | 82.6% | 78.6% | 82.0% | 79.1% |
| point estimate + a constant from calibration (split conformal) | 89.8% | 53.7 min | 85.5% | 82.4% | 85.7% | 83.1% |
| quantile model + a constant from calibration (CQR) | 89.8% | 53.8 min | 87.7% | 87.1% | 85.7% | 83.3% |
| CQR with one constant per segment (rain × zone × peak) | 89.8% | 54.0 min | 89.5% | 87.6% | 85.8% | 83.7% |
| CQR that adapts online to the lateness it sees (ACI) | 90.0% | 54.5 min | 88.8% | 87.4% | 88.5% | 87.1% |

Margins over the 20 cities are about ±0.5 points for the share on time and
±0.4 minutes for the promise. "Worst day" is the worst single day in each
city's test fortnight, averaged over cities. The quantile model on its own,
with no calibration, lands at 89.2%, a little short.

What this shows:

1. **A hand-picked buffer misses the target, and it fails unevenly.** Ten
   minutes is too little for long trips in the rain and too much for a short
   off-peak order.
2. **Split conformal hits 90% on average by over-promising easy orders.** It
   adds the same constant to every order: off-peak orders are on time 94.3%
   of the time, orders over 8 km only 82.4%.
3. **CQR keeps the same mean promise and moves the margin to where it is
   needed.** At the same share on time and almost the same mean promise (53.8
   against 53.7 minutes), rainy orders go from 85.5% to 87.7% and long trips
   from 82.4% to 87.1%. The gain is in *who* gets the broken promises, not in
   how long the promises are.
4. **Per-segment calibration only fixes the segments it calibrates on.** Rain,
   zones and peak hours reach 89-90%. Orders over 8 km and slow restaurants,
   which are not calibration segments, stay below.
5. **No method sees the short-staffed days, and all the fixed ones lose about
   4 points on them.** Adaptive conformal loses less, and has the best worst
   day (87% against 83%), because it raises the promise after a run of late
   orders.

### A week unlike the training weeks

The models and calibration come from normal weeks. Then the two test weeks
change (10 cities):

| method | normal weeks | 3 rainy days in 5 | 40% fewer couriers (hidden) | mean promise with fewer couriers |
|---|---|---|---|---|
| hand-picked buffer (+10 min) | 87.3% | 86.2% | **79.2%** | 51.1 min |
| split conformal | 90.3% | 89.2% | **83.2%** | 53.6 min |
| CQR | 90.2% | 89.8% | **82.9%** | 53.7 min |
| CQR per segment | 90.3% | 90.3% | **83.0%** | 53.9 min |
| adaptive conformal (ACI) | 90.0% | 90.0% | **89.8%** | 66.8 min |

The share on time is within about ±1 point over the 10 cities. The mean
promise for ACI varies more (±3.8 minutes).

- **More rain is not a problem for the models.** Rain is a feature, so the
  models already know what it does. Per-segment CQR holds 90.3%; the buffer
  drops a little further.
- **A courier shortage breaks every fixed method.** Nothing in the features
  shows it, so the promise stays the same while deliveries get slower, and
  on-time drops to about 83%, with worst days near 74%. More calibration data
  would not help, because the calibration weeks had normal staffing.
- **Adaptive conformal stays at 90%, but it overpays.** It sees the late
  orders as they are delivered and raises the promise by about 13 minutes. It
  is already at 89% over the first three days. With fewer couriers a 90%
  promise does have to be longer, so a system that keeps the old promise is
  quietly breaking it. But not 13 minutes longer: the quantile model plus the
  one constant that would have been on time for exactly 90% of the shortage
  orders, chosen after seeing them, averages 59.7 minutes. About half of the
  extra is the real price of the shortage; the other half (7.1 ± 2.9 minutes)
  is promise the adaptive method adds beyond it. In normal weeks it pays only
  0.4 minutes more than that floor. This comparison was computed after the
  freeze ([scripts/hindsight.py](scripts/hindsight.py),
  [reports/hindsight.md](reports/hindsight.md)), and the floor uses knowledge
  no real method has.

### Checks that the evaluation can fail

- **The finite-sample correction matters.** Calibrating on only 9 orders and
  taking the plain 90th percentile gives 83.6% on time. The
  `ceil((n+1)(1 − α))` rule gives 90.0%, as the theory says. At 199 orders
  the two are within half a point.
- **The guarantee holds on average, not every fortnight.** Split-conformal
  coverage varies across cities with a standard deviation of 1.3 points,
  about three times the 0.46 that independent orders would predict.
  The reason is that orders on the same day share the rain and the staffing.
  The real sample is closer to 14 days than to 8,400 orders, so a single
  fortnight can be off by several points.
- **One planned check did not fail, and it is reported anyway.** A buffer
  measured on the training data (`in_sample_residuals`) was meant to
  under-cover clearly. It lands at 89.3%, only half a point below split
  conformal, because the gradient boosting model, with at least 40 orders per
  leaf, barely overfits. On a more flexible model this mistake would cost more.
- **The rare segments really use the fallback.** In 12 of the 20 cities at
  least one of the twelve rain × zone × peak cells has fewer than 50
  calibration orders (between 1 and 6 cells; the smallest had 8 orders). Those
  orders, 2.1% of all test orders, get the global constant instead.

## How it was done

- **One-sided promises.** Each method calibrates an upper bound. The
  conformal threshold is the `ceil((n+1)(1 − α))`-th smallest calibration score
  (`methods.conformal_quantile`), tested on a hand example.
- **Two shared models**, fit once on the training weeks: a mean model and a
  90th-percentile quantile model (`HistGradientBoostingRegressor`,
  `loss="quantile"`, fixed settings).
- **Adaptive conformal uses only delivered orders.** When a promise is made,
  only orders already delivered by then update the level (step γ = 0.005, fixed
  before any run). Orders still on the road count later.
- **Everything is reported in pairs**: share on time and the promise length it
  costs, overall and by segment, including segments no method calibrates on.
- **Frozen first.** The methods, α, segments, model settings and the list of
  methods compared in the shifted weeks were committed (`cbeb2df`) before any
  coverage on the test weeks was measured. The shifted weeks were written
  after that commit. The only later change to `evaluate.py` is in the report:
  segments missing from a city's test weeks are skipped instead of printed as
  `nan`.

## Limits

- The data is simulated. Real delivery times have more causes (restaurant
  load, traffic, bad addresses), and the hidden staffing effect is a stand-in
  for all of them.
- Only the share of late orders is controlled, not by how much they are late.
  Late orders run about 9-11 minutes past the promise in every method.
- Adaptive conformal guarantees the long-run average, not each day, and it
  depends on γ. A larger γ reacts faster and makes the promise jumpier.

## Run it

```
pip install -e ".[dev]"
etapromise demo                 # one city: a few promises and each method's share on time
etapromise evaluate --seeds 20  # full comparison, written to reports/ (slow)
etapromise shift --seeds 10     # rainy and courier-shortage weeks (slow)
pytest
```

Full tables: [reports/results.md](reports/results.md) and
[reports/shift.md](reports/shift.md).

MIT license.
