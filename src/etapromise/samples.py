"""Synthetic food delivery orders, timestamped, with skewed and uneven delivery times.

Delivery time = kitchen prep + wait for a courier + travel + handoff, plus rare
incidents. The noise grows with rain, peak hours and distance, so a single
buffer is too big for some orders and too small for others.

One cause of delay is hidden: how many couriers are working that day. It moves
the wait for a courier, and no feature shows it. Every method's coverage drops
on short-staffed days for a reason none of them can see.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURES = ["distance_km", "zone", "hour", "weekday", "rain", "items", "restaurant_prep_avg", "peak"]
COL = {name: i for i, name in enumerate(FEATURES)}
ZONES = ["center", "suburb", "outskirts"]
PEAK_HOURS = {12, 13, 20, 21, 22}
N_RESTAURANTS = 60


@dataclass(frozen=True)
class World:
    """How orders are drawn. Defaults are the normal weeks the methods learn from."""

    orders_per_day: int = 600
    rainy_day_share: float = 0.2
    supply_sd: float = 0.25  # day-to-day spread of courier supply (log scale)
    supply_level: float = 1.0  # multiplies courier supply; below 1 is a shortage


@dataclass
class Orders:
    X: np.ndarray
    minutes: np.ndarray  # delivery time, the thing being promised
    placed_at: np.ndarray  # minutes since day 0 at 00:00
    day: np.ndarray
    # columns used only to report coverage; `short_supply` is hidden from every method
    segments: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.minutes)

    def take(self, mask: np.ndarray) -> "Orders":
        return Orders(self.X[mask], self.minutes[mask], self.placed_at[mask], self.day[mask],
                      {k: v[mask] for k, v in self.segments.items()})


def restaurants(rng: np.random.Generator) -> np.ndarray:
    """Mean prep time of each restaurant, in minutes."""
    return rng.uniform(8, 22, size=N_RESTAURANTS)


def orders(days: range, rng: np.random.Generator, prep_means: np.ndarray, world: World = World()) -> Orders:
    """All orders placed on the given days."""
    parts = []
    for d in days:
        n = rng.poisson(world.orders_per_day)
        rainy_day = rng.random() < world.rainy_day_share
        rain_by_hour = rainy_day & (rng.random(24) < 0.6)
        supply = world.supply_level * float(np.exp(rng.normal(0, world.supply_sd)))

        kind = rng.choice(3, size=n, p=[0.35, 0.40, 0.25])
        hour_float = np.where(kind == 0, rng.normal(13, 1.0, n),
                              np.where(kind == 1, rng.normal(21, 1.2, n), rng.uniform(10, 24, n)))
        hour_float = np.clip(hour_float, 10, 23.99)
        hour = hour_float.astype(int)
        zone = rng.choice(3, size=n, p=[0.5, 0.35, 0.15])
        distance = rng.gamma(2.0, 1.2, size=n) * np.array([1.0, 1.7, 2.9])[zone]
        rain = rain_by_hour[hour].astype(float)
        peak = np.isin(hour, list(PEAK_HOURS)).astype(float)
        items = 1 + rng.poisson(1.5, size=n)
        rest = rng.integers(0, N_RESTAURANTS, size=n)

        prep = prep_means[rest] * np.exp(rng.normal(0, 0.25, n)) * (1 + 0.05 * (items - 1))
        wait = rng.exponential(1.5 + (5.0 * peak + 1.5) / supply)
        speed = 18.0 * np.where(rain == 1, 0.75, 1.0) * np.where(peak == 1, 0.85, 1.0)
        travel_sd = 0.15 + 0.15 * rain + 0.10 * (zone == 2)
        travel = distance / speed * 60 * np.exp(rng.normal(0, travel_sd))
        incident = rng.random(n) < 0.02 + 0.03 * rain
        minutes = prep + wait + travel + 3.0 + incident * rng.uniform(10, 40, n)

        observed_prep = prep_means[rest] + rng.normal(0, 1.0, size=N_RESTAURANTS)[rest]  # history, a bit noisy
        X = np.column_stack([distance, zone, hour, np.full(n, d % 7), rain, items, observed_prep, peak])
        parts.append(dict(X=X, minutes=minutes, placed_at=d * 1440 + hour_float * 60, day=np.full(n, d),
                          slow_restaurant=prep_means[rest] > 18, short_supply=np.full(n, supply < 0.8)))

    X = np.vstack([p["X"] for p in parts])
    out = Orders(X, np.concatenate([p["minutes"] for p in parts]), np.concatenate([p["placed_at"] for p in parts]),
                 np.concatenate([p["day"] for p in parts]))
    order = np.argsort(out.placed_at, kind="stable")
    out = Orders(out.X[order], out.minutes[order], out.placed_at[order], out.day[order])
    slow = np.concatenate([p["slow_restaurant"] for p in parts])[order]
    short = np.concatenate([p["short_supply"] for p in parts])[order]
    dist = out.X[:, COL["distance_km"]]
    out.segments = {
        "rain": out.X[:, COL["rain"]] == 1,
        "dry": out.X[:, COL["rain"]] == 0,
        "peak": out.X[:, COL["peak"]] == 1,
        "off_peak": out.X[:, COL["peak"]] == 0,
        "center": out.X[:, COL["zone"]] == 0,
        "suburb": out.X[:, COL["zone"]] == 1,
        "outskirts": out.X[:, COL["zone"]] == 2,
        "distance_over_8km": dist > 8,
        "slow_restaurant": slow,
        "short_supply_day (hidden)": short,
    }
    return out


def calibration_segment(X: np.ndarray) -> np.ndarray:
    """The segment a per-segment method calibrates on: rain x zone x peak (12 cells)."""
    return (X[:, COL["rain"]].astype(int) * 6 + X[:, COL["zone"]].astype(int) * 2
            + X[:, COL["peak"]].astype(int))


def split(seed: int, world: World = World()) -> tuple[Orders, Orders, Orders]:
    """Ten weeks in time order: six to train on, two to calibrate on, two to test on."""
    rng = np.random.default_rng(seed)
    prep_means = restaurants(rng)
    return (orders(range(0, 42), rng, prep_means, world),
            orders(range(42, 56), rng, prep_means, world),
            orders(range(56, 70), rng, prep_means, world))
