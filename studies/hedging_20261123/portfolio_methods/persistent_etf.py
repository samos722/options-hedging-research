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

    def nonlinear_cost(order):
        size = abs(order)
        return max(0.0, minimum - per_lot * size) + impact * size**1.5 if size else 0.0

    @lru_cache(maxsize=None)
    def score(u):
        # |u-held|+u = held + 2 max(u-held,0). Drop inventory-independent
        # constants so a flat sell interval does not wobble from pairwise rounding.
        value = (
            risk_weight * tail_mean(np.abs(residual - u * fund_move))
            + nonlinear_cost(u - held)
            + nonlinear_cost(u)
            + 2 * (linear + per_lot) * max(u - held, 0)
            + u * carry
        )
        return value

    def preferred(u, v):
        left, right = score(u), score(v)
        if math.isclose(left, right, rel_tol=2e-14, abs_tol=2e-13):
            return (abs(u - held), u) <= (abs(v - held), v)
        return left < right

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
            if preferred(mid, mid + 1):
                b = mid
            else:
                a = mid + 1
        candidates.add(a)
    best = lower
    for candidate in sorted(candidates):
        if preferred(candidate, best):
            best = candidate
    return best
