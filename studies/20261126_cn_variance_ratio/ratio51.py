# Variance ratios of the ten stock pools and the first-order prediction of what hedging every k quote days earns against daily.

import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_reversal_split"))
import split43  # noqa: E402,F401  sets the corrected panel
from split43 import GROUPS, MONTHS, ROOT, load, prepare, roster_market  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
K = 30
# Per contract and interval k. The first three are sums of squared interval log returns (stock, market, stock minus market).
# daily2 and block2 are the squared daily and interval price moves, both weighted by the Gamma at the start of the interval.
# path is the frictionless stock P&L of holding the interval's starting Delta minus holding each day's Delta; fee the linear fee
# of the Delta changes. These seven are averaged over the k starting points; the *_own ones use the contract's own stagger phase.
SERIES = ["total", "market", "specific", "daily2", "block2", "path", "fee", "daily2_own", "block2_own", "path_own", "fee_own"]


@njit(cache=True)
def squares(level, k, offset, n):
    total = 0.0
    start = 0
    for j in range(1, n + 1):
        if j % k == offset or j == n:
            total += (level[j] - level[start]) ** 2
            start = j
    return total


@njit(cache=True)
def hedge(price, delta, gamma, k, offset, n):
    """Gamma-weighted daily and interval squared moves, frictionless P&L against the daily hedge, and linear fees, for one starting point."""
    daily2 = block2 = path = fee = inside = 0.0
    start = 0
    for j in range(1, n + 1):
        move = price[j] - price[j - 1]
        inside += move * move
        path += (delta[start] - delta[j - 1]) * move
        if j % k == offset or j == n:
            whole = price[j] - price[start]
            daily2 += gamma[start] * inside
            block2 += gamma[start] * whole * whole
            order = (0.0 if j == n else delta[j]) - delta[start]
            fee += abs(order) * price[j] * (0.0002 if order > 0 else 0.0007)
            start = j
            inside = 0.0
    return daily2, block2, path, fee


@njit(cache=True)
def hedge_limits(price, delta, gamma, stuck, k, offset, n):
    """The same four sums when neither hedge can trade on a limit close: the daily hedge keeps its last position, a due rebalance waits."""
    daily2 = block2 = path = fee_rule = fee_daily = inside = step = 0.0
    start = held = 0
    due = False
    for j in range(1, n + 1):
        move = price[j] - price[j - 1]
        step += move
        path += (delta[start] - delta[held]) * move
        if j % k == offset:
            due = True
        free = not stuck[j] or j == n
        if free:
            inside += step * step
            order = (0.0 if j == n else delta[j]) - delta[held]
            fee_daily += abs(order) * price[j] * (0.0002 if order > 0 else 0.0007)
            held = j
            step = 0.0
            if due or j == n:
                whole = price[j] - price[start]
                daily2 += gamma[start] * inside
                block2 += gamma[start] * whole * whole
                order = (0.0 if j == n else delta[j]) - delta[start]
                fee_rule += abs(order) * price[j] * (0.0002 if order > 0 else 0.0007)
                start = j
                inside = 0.0
                due = False
    return daily2, block2, path, fee_daily - fee_rule


@njit(cache=True, parallel=True)
def tradable(close, delta, gamma, market, limit, fix, phase):
    """Added after the registered results: the same table when limit-close days cannot be traded.

    Squared returns use the days that are not limit closes as the time unit. The hedge sums keep the stock's quote-day count for the
    schedule, as the engine does, and report the fee saved against the equally constrained daily hedge instead of the fee itself.
    """
    n, T = close.shape
    out = np.zeros((n, 11, K))
    for i in prange(n):
        price, hold, curve, log, common = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
        stuck = np.zeros(T, np.bool_)
        count = free = -1
        carried = 0.0
        for t in range(fix[i] + 1):
            if t > 0:
                carried += np.log1p(market[t])
            if close[i, t] != close[i, t] or (gamma[i, t] != gamma[i, t] and t < fix[i]):
                continue
            count += 1
            price[count] = close[i, t]
            stuck[count] = limit[i, t] != 0 and 0 < t < fix[i]
            if t < fix[i]:
                hold[count], curve[count] = delta[i, t], gamma[i, t]
            if not stuck[count]:
                free += 1
                log[free], common[free] = np.log(close[i, t]), carried
        rest = log - common
        for k in range(1, K + 1):
            for offset in range(k):
                out[i, 0, k - 1] += squares(log, k, offset, free) / k
                out[i, 1, k - 1] += squares(common, k, offset, free) / k
                out[i, 2, k - 1] += squares(rest, k, offset, free) / k
                a, b, c, d = hedge_limits(price, hold, curve, stuck, k, offset, count)
                out[i, 3, k - 1] += a / k
                out[i, 4, k - 1] += b / k
                out[i, 5, k - 1] += c / k
                out[i, 6, k - 1] += d / k
            out[i, 7, k - 1], out[i, 8, k - 1], out[i, 9, k - 1], out[i, 10, k - 1] = hedge_limits(price, hold, curve, stuck, k, (-phase[i]) % k, count)
    return out


@njit(cache=True, parallel=True)
def contracts(close, delta, gamma, market, fix, phase):
    """(stocks, series, K) for every contract from issuance to its fixing, counted in the stock's own quote days."""
    n, T = close.shape
    out = np.zeros((n, 11, K))
    for i in prange(n):
        price, log, common, hold, curve = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
        count = -1
        carried = 0.0
        for t in range(fix[i] + 1):
            if t > 0:
                carried += np.log1p(market[t])
            # a day with a close but no 14:30 quote has no Delta: neither hedge trades, so its move joins the next quote day
            if close[i, t] != close[i, t] or (gamma[i, t] != gamma[i, t] and t < fix[i]):
                continue
            count += 1
            price[count], log[count], common[count] = close[i, t], np.log(close[i, t]), carried
            if t < fix[i]:
                hold[count], curve[count] = delta[i, t], gamma[i, t]
        rest = log - common
        for k in range(1, K + 1):
            for offset in range(k):
                out[i, 0, k - 1] += squares(log, k, offset, count) / k
                out[i, 1, k - 1] += squares(common, k, offset, count) / k
                out[i, 2, k - 1] += squares(rest, k, offset, count) / k
                a, b, c, d = hedge(price, hold, curve, k, offset, count)
                out[i, 3, k - 1] += a / k
                out[i, 4, k - 1] += b / k
                out[i, 5, k - 1] += c / k
                out[i, 6, k - 1] += d / k
            out[i, 7, k - 1], out[i, 8, k - 1], out[i, 9, k - 1], out[i, 10, k - 1] = hedge(price, hold, curve, k, (-phase[i]) % k, count)
    return out


def month(p, market, m):
    """Two dicts, group -> (series, K) averaged over the stock slots of the month's 500 books: as registered, and with limit closes untradable."""
    z = prepare(p, m)
    args = np.ascontiguousarray(z.close), np.ascontiguousarray(z.delta), np.ascontiguousarray(z.gamma), np.ascontiguousarray(market[z.ii])
    out = []
    for raw in (contracts(*args, z.fix, z.phase), tradable(*args, np.ascontiguousarray(z.tape("limit")), z.fix, z.phase)):
        assert np.isfinite(raw).all()
        out.append({g: np.einsum("i,isk->sk", np.bincount(z.books[g].ravel(), minlength=len(z.valid)) / z.books[g].size, raw) for g in GROUPS})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load()
    market = roster_market(p)
    rows = [{g: [] for g in GROUPS} for _ in range(2)]
    for m in MONTHS:
        for store, out in zip(rows, month(p, market, m)):
            for g in GROUPS:
                store[g].append(out[g])
        print(m, flush=True)
    for name, store in zip(("sums", "sums_tradable"), rows):
        np.savez(OUT / f"{name}.npz", **{g: np.stack(v) for g, v in store.items()})


if __name__ == "__main__":
    main()
