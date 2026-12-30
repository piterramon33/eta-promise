import math

import numpy as np
import pytest

from etapromise import evaluate, methods, samples


def test_conformal_quantile_hand_example():
    scores = np.arange(1, 10, dtype=float)  # 1..9
    # n = 9, alpha = 0.1: k = ceil(10 * 0.9) = 9, the largest score
    assert methods.conformal_quantile(scores, 0.1) == 9.0
    # n = 19: k = ceil(20 * 0.9) = 18
    assert methods.conformal_quantile(np.arange(1, 20, dtype=float), 0.1) == 18.0
    # too few scores for the level: no finite promise can be guaranteed
    assert methods.conformal_quantile(np.arange(1, 5, dtype=float), 0.1) == math.inf


def test_plain_quantile_is_lower_than_the_corrected_one():
    scores = np.random.default_rng(0).normal(size=19)
    assert methods.plain_quantile(scores) < methods.conformal_quantile(scores)


@pytest.fixture(scope="module")
def small_world():
    rng = np.random.default_rng(3)
    prep = samples.restaurants(rng)
    world = samples.World(orders_per_day=150)
    train = samples.orders(range(0, 21), rng, prep, world)
    cal = samples.orders(range(21, 35), rng, prep, world)
    test = samples.orders(range(35, 49), rng, prep, world)
    return train, cal, test


def test_orders_are_in_time_order_and_skewed(small_world):
    train, _, _ = small_world
    assert np.all(np.diff(train.placed_at) >= 0)
    assert np.mean(train.minutes) > np.median(train.minutes)  # right-skewed
    assert train.X.shape[1] == len(samples.FEATURES)


def test_hidden_supply_is_not_a_feature(small_world):
    train, _, _ = small_world
    hidden = train.segments["short_supply_day (hidden)"].astype(float)
    for column in train.X.T:
        assert not np.allclose(column, hidden)


def test_conformal_methods_reach_the_target_on_average(small_world):
    train, cal, test = small_world
    promises, facts = methods.promises(methods.Models(train), cal, test)
    for name in ("split_conformal", "cqr"):
        assert evaluate.score(test.minutes, promises[name])["coverage"] > 0.85, name
    assert evaluate.score(test.minutes, promises["in_sample_residuals"])["coverage"] < \
        evaluate.score(test.minutes, promises["split_conformal"])["coverage"] + 0.01
    assert 0 <= facts["test_orders_on_fallback"] <= 1


def test_adaptive_uses_only_delivered_orders():
    # two orders placed at the same moment: the second cannot learn from the first
    test = samples.Orders(X=np.zeros((2, len(samples.FEATURES))), minutes=np.array([100.0, 100.0]),
                          placed_at=np.array([0.0, 0.0]), day=np.zeros(2))
    scores = np.linspace(-5, 5, 99)
    out = methods.adaptive(np.zeros(2), scores, test, gamma=0.5)
    assert out[0] == out[1]


def test_adaptive_raises_the_promise_after_late_deliveries():
    n = 400
    test = samples.Orders(X=np.zeros((n, len(samples.FEATURES))), minutes=np.full(n, 50.0),
                          placed_at=np.arange(n) * 100.0, day=np.zeros(n))
    scores = np.linspace(-5, 5, 99)
    out = methods.adaptive(np.zeros(n), scores, test, gamma=0.05)
    assert out[-1] > out[0]


def test_shift_method_list_is_fixed():
    assert methods.SHIFT_METHODS == ["buffer_10min", "split_conformal", "cqr", "cqr_segment", "aci_cqr"]


def test_shift_scenarios_change_only_what_they_claim():
    from etapromise import shift

    normal, rainy, short = shift.SCENARIOS["normal"], shift.SCENARIOS["rainy"], shift.SCENARIOS["courier_shortage"]
    assert rainy.rainy_day_share > normal.rainy_day_share and rainy.supply_level == normal.supply_level
    assert short.supply_level < normal.supply_level and short.rainy_day_share == normal.rainy_day_share
