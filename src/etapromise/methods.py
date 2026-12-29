"""Ways to turn a model into a delivery promise ("arrives within N minutes").

The target is that 90% of orders arrive within the promise (ALPHA = 0.10 late).

Two models are fit once on the training weeks and shared by every method:
- `mean`: the usual point estimate of delivery time;
- `q90`: a quantile model of the 90th percentile.

The methods differ only in how they turn those into a promise:
- buffer_10min, buffer_25pct: point estimate plus a hand-picked margin;
- split_conformal: point estimate plus a constant chosen on the calibration
  weeks, the same shape as a buffer, with the constant picked from data;
- quantile_raw: the quantile model as it comes;
- cqr: conformalized quantile regression, the quantile model plus a constant
  from calibration;
- cqr_segment: cqr with a separate constant per segment (rain x zone x peak),
  falling back to the global one when a segment has too few calibration orders;
- aci_cqr: cqr whose level moves online with the lateness it observes
  (adaptive conformal inference, Gibbs & Candès 2021), using only orders
  already delivered when each promise is made;
- in_sample_residuals: a deliberate mistake, a buffer measured on the training
  data. It is kept to show that the evaluation can fail a method.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .samples import Orders, calibration_segment

ALPHA = 0.10
SEGMENT_MIN = 50  # fewer calibration orders than this in a segment: use the global constant
ACI_GAMMA = 0.005  # step size of the online update, fixed before any run

_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, random_state=0)


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score: the split-conformal threshold.

    With n calibration scores this guarantees coverage of at least 1 - alpha on a new
    exchangeable order. If n is too small for that level, the answer is +inf.
    """
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.partition(np.asarray(scores, dtype=float), k - 1)[k - 1])


def plain_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """The textbook quantile without the finite-sample correction (for the mutation check)."""
    return float(np.quantile(scores, 1 - alpha))


class Models:
    """The two models every method shares."""

    def __init__(self, train: Orders):
        self.mean = HistGradientBoostingRegressor(**_PARAMS).fit(train.X, train.minutes)
        self.q90 = HistGradientBoostingRegressor(loss="quantile", quantile=1 - ALPHA, **_PARAMS).fit(
            train.X, train.minutes)
        self.train_residual = train.minutes - self.mean.predict(train.X)


def promises(models: Models, cal: Orders, test: Orders) -> tuple[dict[str, np.ndarray], dict]:
    """Every method's promise for every test order, plus facts about how they were made."""
    mean_cal, mean_test = models.mean.predict(cal.X), models.mean.predict(test.X)
    q_cal, q_test = models.q90.predict(cal.X), models.q90.predict(test.X)
    cqr_scores = cal.minutes - q_cal

    out = {
        "buffer_10min": mean_test + 10.0,
        "buffer_25pct": mean_test * 1.25,
        "split_conformal": mean_test + conformal_quantile(cal.minutes - mean_cal),
        "quantile_raw": q_test,
        "cqr": q_test + conformal_quantile(cqr_scores),
        "in_sample_residuals": mean_test + plain_quantile(models.train_residual),
    }

    seg_cal, seg_test = calibration_segment(cal.X), calibration_segment(test.X)
    global_correction = conformal_quantile(cqr_scores)
    correction = np.full(len(test), global_correction)
    fallback_segments = []
    for s in np.unique(seg_test):
        scores = cqr_scores[seg_cal == s]
        if len(scores) >= SEGMENT_MIN:
            correction[seg_test == s] = conformal_quantile(scores)
        else:
            fallback_segments.append(int(s))
    out["cqr_segment"] = q_test + correction
    out["aci_cqr"] = adaptive(q_test, cqr_scores, test)

    facts = {
        "cqr_global_correction_min": global_correction,
        "segments_on_fallback": fallback_segments,
        "test_orders_on_fallback": float(np.isin(seg_test, fallback_segments).mean()),
        "smallest_segment_in_calibration": int(min(np.sum(seg_cal == s) for s in np.unique(seg_test))),
    }
    return out, facts


def adaptive(q_test: np.ndarray, scores: np.ndarray, test: Orders,
             gamma: float = ACI_GAMMA, alpha: float = ALPHA) -> np.ndarray:
    """Adaptive conformal on top of the quantile model, with delayed feedback.

    Orders are taken in the order they were placed. When an order is placed, every
    earlier order already delivered by then updates the level once:
    alpha_t <- alpha_t + gamma * (alpha - late). Orders still on the road count later.
    """
    sorted_scores = np.sort(scores)
    n = len(sorted_scores)
    level = alpha
    pending: list[tuple[float, bool]] = []  # (delivered_at, late)
    out = np.empty(len(test))
    for i in np.argsort(test.placed_at, kind="stable"):
        now = test.placed_at[i]
        while pending and pending[0][0] <= now:
            _, late = heapq.heappop(pending)
            level += gamma * (alpha - late)
        if level <= 0:
            correction = sorted_scores[-1]
        elif level >= 1:
            correction = sorted_scores[0]
        else:
            k = min(n, max(1, math.ceil((n + 1) * (1 - level))))
            correction = sorted_scores[k - 1]
        out[i] = q_test[i] + correction
        heapq.heappush(pending, (now + test.minutes[i], bool(test.minutes[i] > out[i])))
    return out


# Methods compared in the shifted weeks. Fixed here, before any coverage was measured,
# so the list cannot be chosen by its results.
SHIFT_METHODS = ["buffer_10min", "split_conformal", "cqr", "cqr_segment", "aci_cqr"]
