"""Stationary costs and squared share gaps with a single daily trading opportunity."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

GRID = np.array(
    [0, 0.06, 0.12, 0.20, 0.30, 0.45, 0.65, 0.90, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0]
)


def density(x):
    return np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


@dataclass
class State:
    a: float
    x: np.ndarray
    pi: np.ndarray
    trade: float
    quantity: float
    impact: float
    risk: float

    def commission(self, floor, unit):
        # floor is the minimum USD ticket, unit is USD per sigma of target shares.
        k = np.divide(floor, unit, out=np.zeros_like(unit), where=unit > 0)
        t = np.maximum(self.a, k)[:, None]
        plus, minus = self.x - t, -self.x - t
        upper, lower = ndtr(plus), ndtr(minus)
        over = (
            (self.x - k[:, None]) * upper
            + (-self.x - k[:, None]) * lower
            + density(plus)
            + density(minus)
        )
        return floor * self.trade + unit * np.maximum(0.0, over @ self.pi)


@lru_cache(maxsize=128)
def state(a, nodes=40):
    if a == 0:
        x = np.zeros(1)
        pi = np.ones(1)
    else:
        xx, ww = leggauss(nodes)
        x = np.r_[0.0, a * xx]
        weight = ww * a
        reset = ndtr(-a - x) + ndtr(x - a)
        trans = np.column_stack((reset, density(x[1:][None, :] - x[:, None]) * weight))
        np.testing.assert_allclose(trans.sum(axis=1), 1.0, atol=1e-11, rtol=0)
        matrix = trans.T - np.eye(len(x))
        matrix[-1] = 1.0
        rhs = np.zeros(len(x))
        rhs[-1] = 1.0
        pi = np.linalg.solve(matrix, rhs)
        assert pi.min() > -1e-12
    pr = ndtr(x - a) + ndtr(-a - x)
    trade = float(pi @ pr)
    np.testing.assert_allclose(pi[0], trade, atol=1e-11, rtol=0)
    vol = float(
        pi @ (density(a - x) + density(a + x) + x * (ndtr(x - a) - ndtr(-a - x)))
    )
    impact = quad(
        lambda u: u**1.5 * float(pi @ (density(u - x) + density(u + x))),
        a,
        np.inf,
        epsabs=1e-11,
    )[0]
    return State(a, x, pi, trade, vol, impact, float(pi @ (x * x)))


def widths(q, gamma, spot, sigma, floor, per_share, linear, impact, valid, multiples):
    """For each positive risk multiple, minimize USD/day over the registered action grid."""
    n = len(q)
    out = np.full((len(multiples), n), np.nan)
    choice = np.full((len(multiples), n), -1)
    valid = valid & np.isfinite([q, gamma, spot, sigma, linear, impact]).all(axis=0)
    valid &= (
        (q > 0) & (gamma > 0) & (spot > 0) & (sigma > 0) & (linear >= 0) & (impact >= 0)
    )
    if not valid.any():
        return out, choice, np.nan, 0
    q, gamma, spot, sigma, linear, impact = (
        v[valid] for v in (q, gamma, spot, sigma, linear, impact)
    )
    b = q * gamma * spot * sigma
    v = (spot * sigma * b) ** 2
    states = [state(a) for a in GRID]
    h = GRID * b[:, None] / q[:, None]
    costs = np.column_stack(
        [
            s.commission(floor, per_share * b)
            + linear * b * s.quantity
            + impact * b**1.5 * s.impact
            for s in states
        ]
    )
    risk = np.array([s.risk for s in states])
    if np.any(np.diff(risk) <= 0):
        raise ArithmeticError("stationary risk must increase on the grid")
    difference = risk[:, None] - risk
    # For a wide action to beat every narrow one, all pairwise risk-price upper bounds must hold.
    narrow = h < 0.02
    relevant = ~narrow[:, :, None] & narrow[:, None, :]
    crossings = np.divide(
        costs[:, None, :] - costs[:, :, None],
        difference,
        out=np.full(relevant.shape, np.inf),
        where=relevant,
    )
    pair_min = np.where(~narrow, crossings.min(axis=2), -np.inf)
    threshold = pair_min.max(axis=1) / v
    usable = np.isfinite(threshold) & (threshold > 0)
    if not usable.any():
        return out, choice, np.nan, 0
    anchor = float(np.median(threshold[usable]))
    for i, multiple in enumerate(multiples):
        total = costs + anchor * multiple * v[:, None] * risk
        ix = np.argmin(total, axis=1)
        choice[i, valid] = ix
        out[i, valid] = h[np.arange(len(ix)), ix]
    return out, choice, anchor, int(usable.sum())
