"""Joint, finite-state support of the two stock ledgers. One price choice per issuer and date."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import ndtr

from china_band import outside
from china_market_data.china_early_band_bounds import cash_after_fill
from china_reentry import CAPITAL
from size_execution import call_price, BP

# Coordinates are daily wealth lo/hi, band wealth lo/hi, paired gain lo/hi.
LABELS = ("daily_min", "daily_max", "band_min", "band_max", "gain_min", "gain_max")


@dataclass
class Edge:
    marks: np.ndarray
    target: np.ndarray
    capacity: np.ndarray
    before: np.ndarray
    after: np.ndarray
    hmin: int
    after_min: int
    after_max: int
    min_half_distance: float
    min_band_distance: float


def support(mark, lo, hi, live):
    if not live:
        return np.array([np.nan])
    if np.isfinite(mark):
        return np.array([mark])
    cents = np.rint(np.array([lo, hi]) * 100).astype(int)
    np.testing.assert_allclose(cents / 100, [lo, hi], atol=1e-8, rtol=0)
    assert 0 < cents[0] <= cents[1]
    return np.r_[np.arange(cents[0], cents[1] + 1) / 100, np.nan]


def edge(path, j, k, marks, hd, hb, unit):
    n = len(path.members)
    hmin = min(hd.min(), hb.min())
    hmax = max(hd.max(), hb.max())
    h = np.arange(hmin, hmax + 1)[:, None]
    spot = np.where(np.isfinite(marks), marks / path.raw_prices[0, j], 1.0)
    vol = path.sigma[j] * np.sqrt(path.expiry_days - (k - 30 / 240))
    target = ndtr(np.log(spot) / vol + 0.5 * vol) / n
    cap = np.where(
        np.isfinite(marks), 0.01 * path.adv[k - 1, j] / (CAPITAL * spot), 0.0
    )
    held = h * unit
    want = target - held
    want[np.abs(want) < 1e-14] = 0.0
    q = np.clip(want, -cap, cap)
    capacity_lots = np.floor(cap / unit)
    q = np.clip(
        np.sign(q) * np.floor(np.abs(q) / unit + 0.5),
        -np.minimum(capacity_lots, h),
        capacity_lots,
    )
    if not path.buy[k, j]:
        q = np.minimum(q, 0)
    if not path.sell[k, j]:
        q = np.maximum(q, 0)
    q = q.astype(np.int32)
    b = (
        q
        if k == len(path.dates) - 1
        else np.where(outside(target, held, 1 / n, 0.02), q, 0)
    )
    # The original engine accumulates binary stock units. Bound the distance of the
    # exact lot representation to every half-lot/band switching surface at real ticks.
    t = target[np.isfinite(marks)] / unit
    half = float(np.min(abs(t - np.floor(t) - 0.5), initial=np.inf))
    width = 0.02 / (n * unit)
    ends = np.r_[t + width, t - width]
    band = float(np.min(abs(ends - np.rint(ends)), initial=np.inf))
    assert min(half, band) > 1e-8
    post = hd[:, None] + q[hd - hmin]
    return Edge(marks, target, cap, q, b, hmin, post.min(), post.max(), half, band)


@njit
def transit(
    hd,
    hb,
    cash,
    qd,
    qb,
    hmin,
    dmin,
    dmax,
    gaplimit,
    cash_flow_for_q,
    qmin,
    carry,
    dividend,
    wd,
    wb,
):
    # Use a temporary rectangular index to merge transitions into reachable pairs.
    span = 2 * gaplimit + 1
    index = np.full((dmax - dmin + 1) * span, -1, np.int32)
    size = index.size
    nd = np.empty(size, np.int32)
    nb = np.empty(size, np.int32)
    values = np.empty((size, 6))
    parents = np.empty((size, 6), np.int32)
    choices = np.empty((size, 6), np.int32)
    count = 0
    for i in range(len(hd)):
        for m in range(qd.shape[1]):
            od = qd[hd[i] - hmin, m]
            ob = qb[hb[i] - hmin, m]
            d = hd[i] + od
            b = hb[i] + ob
            gap = b - d
            if abs(gap) > gaplimit:
                raise AssertionError("paired inventory enclosure")
            key = (d - dmin) * span + gap + gaplimit
            dest = index[key]
            new = dest < 0
            if new:
                dest = count
                index[key] = count
                count += 1
                nd[dest] = d
                nb[dest] = b
            cd = cash_flow_for_q[od - qmin] + dividend * hd[i]
            cb = cash_flow_for_q[ob - qmin] + dividend * hb[i]
            for c in range(6):
                flow = cd if c < 2 else (cb if c < 4 else wd * cd + wb * cb)
                value = cash[i, c] * carry + flow
                if new or (
                    value < values[dest, c] if c % 2 == 0 else value > values[dest, c]
                ):
                    values[dest, c] = value
                    parents[dest, c] = i
                    choices[dest, c] = m
    return (
        nd[:count].copy(),
        nb[:count].copy(),
        values[:count].copy(),
        parents[:count].copy(),
        choices[:count].copy(),
    )


def instrument(path, j, menus, fee, weights=(-1.0, 1.0)):
    wd, wb = weights
    initial = path.raw_prices[0, j]
    n = len(path.members)
    unit = 100 * initial / CAPITAL
    premium = CAPITAL / n * call_price(1.0, path.sigma[j], path.expiry_days, 1.0)
    initial_delta = ndtr(0.5 * path.sigma[j] * np.sqrt(path.expiry_days)) / n
    h0 = int(np.floor(initial_delta / unit + 0.5))
    hd = np.array([h0], np.int32)
    hb = hd.copy()
    cash0 = premium - h0 * 100 * initial
    cash = np.array(
        [[cash0, cash0, cash0, cash0, (wd + wb) * cash0, (wd + wb) * cash0]]
    )
    max_cash = [[cash0, cash0]]
    trace = []
    max_states = max_gap = 0
    min_half = min_band = np.inf
    # The proved invariant is <= floor(width+0.5), with any exact boundary
    # rounded outward for binary representation. The larger allocation is checked below.
    bound = 0.02 / (n * unit) + 0.5
    gaplimit = int(np.ceil(bound + 1e-10))
    for k, marks in enumerate(menus, 1):
        e = edge(path, j, k, marks, hd, hb, unit)
        qmin = min(e.before.min(), e.after.min())
        qmax = max(e.before.max(), e.after.max())
        cash_flow = cash_after_fill(
            np.arange(qmin, qmax + 1),
            path.raw_prices[k, j],
            path.adv[k - 1, j],
            path.sigma[j],
            fee / 10000,
        )
        carry = 1 + 0.03 * path.calendar_days[k - 1] / 365
        dividend = 100 * path.cash_dividends[k, j] * initial
        hd, hb, cash, back, choice = transit(
            hd,
            hb,
            cash,
            e.before,
            e.after,
            e.hmin,
            e.after_min,
            e.after_max,
            gaplimit,
            cash_flow,
            qmin,
            carry,
            dividend,
            wd,
            wb,
        )
        gap = np.abs(hd - hb).max()
        assert gap <= bound + 1e-9
        max_gap = max(max_gap, gap)
        max_states = max(max_states, len(hd))
        min_half = min(min_half, e.min_half_distance)
        min_band = min(min_band, e.min_band_distance)
        trace.append((back, choice))
        max_cash.append(cash[:, [1, 3]].max(axis=0))
    liability = (
        CAPITAL
        / n
        * call_price(
            path.prices[len(menus), j],
            path.sigma[j],
            path.expiry_days - len(menus),
            1.0,
        )
    )
    last = 100 * path.raw_prices[len(menus), j]
    cash[:, :2] += (hd * last - liability)[:, None]
    cash[:, 2:4] += (hb * last - liability)[:, None]
    cash[:, 4:] += (wd * (hd * last - liability) + wb * (hb * last - liability))[
        :, None
    ]
    chosen = np.array(
        [cash[:, c].argmin() if c % 2 == 0 else cash[:, c].argmax() for c in range(6)]
    )
    extrema = cash[chosen, np.arange(6)]
    witness = np.empty((len(menus), 6))
    for k in range(len(menus) - 1, -1, -1):
        back, choice = trace[k]
        witness[k] = menus[k][choice[chosen, np.arange(6)]]
        chosen = back[chosen, np.arange(6)]
    assert not chosen.any()
    return (
        extrema,
        witness,
        np.asarray(max_cash),
        dict(
            max_states=max_states,
            max_gap_lots=max_gap,
            theoretical_gap=bound,
            min_half_distance=min_half,
            min_band_distance=min_band,
        ),
    )


def solve(path, signal, low, high, live, fee):
    n = len(path.members)
    t = len(path.dates)
    panels = np.full((t, n, 6), np.nan)
    extreme = np.zeros(6)
    cash = np.zeros((t, 2))
    diagnostics = []
    for j in range(n):
        menus = [
            support(signal[k, j], low[k, j], high[k, j], live[k, j])
            for k in range(1, t)
        ]
        vals, witness, upper, diag = instrument(path, j, menus, fee)
        extreme += vals
        cash += upper
        panels[1:, j] = witness
        diagnostics.append(diag | {"extrema": vals * BP / CAPITAL})
    assert cash[:-1].max() < 0
    return extreme * BP / CAPITAL, panels, cash[:-1].max() / CAPITAL * 100, diagnostics
