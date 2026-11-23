"""Cost-aware, long-only integer inventory for a single cross-hedging instrument."""

from functools import lru_cache
import math

import numpy as np


def tail_mean(values):
    """Finite-sample upper 5% integral including fractional mass at the cutoff."""
    mass = len(values) / 20
    count = math.ceil(mass)
    top = np.partition(values, len(values) - count)[-count:]
    return (top.sum() - (count - mass) * top.min()) / mass


def choose_inventory(
    residual,
    fund_move,
    held,
    lower,
    upper,
    *,
    minimum,
    per_lot,
    linear,
    impact,
    carry,
    risk_weight=0.25,
):
    """Choose the globally minimizing feasible integer number of fund lots."""
    residual = np.asarray(residual, dtype=float)
    fund_move = np.asarray(fund_move, dtype=float)
    if residual.ndim != 1 or not residual.size or fund_move.shape != residual.shape:
        raise ValueError("paired, nonempty one-dimensional scenarios required")
    if not np.isfinite(residual).all() or not np.isfinite(fund_move).all():
        raise ValueError("scenario moves must be finite")
    costs = np.array([minimum, per_lot, linear, impact, carry, risk_weight])
    if not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("nonnegative finite costs and risk weight required")
    if (
        any(int(x) != x for x in (lower, upper, held))
        or lower < 0
        or upper < lower
        or held < 0
    ):
        raise ValueError(
            "nonnegative integral inventory and ordered feasible bounds required"
        )
    lower, upper, held = map(int, (lower, upper, held))

    def cost(order):
        size = abs(order)
        return (
            max(minimum, per_lot * size) + (linear + impact * math.sqrt(size)) * size
            if size
            else 0.0
        )

    @lru_cache(maxsize=None)
    def score(u):
        # Omit constant -C(held). Include exact tie-breaking in discrete descent.
        value = (
            risk_weight * tail_mean(np.abs(residual - u * fund_move))
            + cost(u - held)
            + cost(u)
            + u * carry
        )
        return value, abs(u - held), u

    candidates = {lower, upper}
    if lower <= held <= upper:
        candidates.add(held)
    # Ticket charges jump at u=0 and u=held; each remaining interval is convex.
    for a, b in (
        (max(1, lower), min(held - 1, upper)),
        (max(1, lower, held + 1), upper),
    ):
        if a > b:
            continue
        while a < b:
            mid = (a + b) // 2
            if score(mid) <= score(mid + 1):
                b = mid
            else:
                a = mid + 1
        candidates.add(a)
    return min(candidates, key=score)
