# Whole-book replay of the study-44 picks and their beta-limit twins, with the factor attribution of study 45 accumulated per book.

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_reversal_factor"))
import factor45  # noqa: E402  sets the corrected panel
from factor45 import GROUPS, MONTHS, NAMES, ROOT, arrays, factors, load, prepare, roster_market  # noqa: E402,F401
from replay32 import MENU, N, book_beta, one  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
INDEX = ROOT / "data" / "prices" / "sh000300.csv"
# group -> (pick, twin differing only in the net beta limit). Labels follow study 44.
PICKS = {"r50": ("15RW-10", "15RW-11"), "r100": ("15RD-10", "15RD-11"), "large": ("5SD-1M", "5SD-10"), "small": ("15RW-10", "15RW-11"), "highvol": ("20RW-10", "20RW-11"),
         "lowvol": ("5SD-11", "5SD-10"), "C03": ("20SF-01", "20SF-00"), "C08": ("5RW-10", "5RW-11"), "C04": ("10RW-10", "10RW-11")}
VARIANTS = ("registered", "no_limit")
FIELDS = (["linear", "impact", "funding", "stock", "gap", "market"] + [f"{v}_{k}" for v in VARIANTS for k in NAMES] + ["limit"] + ["x_" + k for k in NAMES] + ["open"])


def parse(label):
    """period, staggered, action (0 Delta, 1 fixed 0.05, 2 WW), weekend, beta (0 off, 1 book basket, 2 CSI 300)."""
    body, tail = label.split("-")
    return int(body[:-2]), body[-2] == "R", "DFW".index(body[-1]), tail[0] == "1", {"0": 0, "1": 1, "M": 2}[tail[1]]


@njit(cache=True)
def edge(held, goal, band, shares):
    diff = min(max(held, goal - band), goal + band) - held
    lots = math.floor(abs(diff) * shares / 100.0 + 0.5)
    if diff < 0:
        return -100.0 * min(lots, math.floor(held * shares / 100.0 + 1e-9)) / shares
    return 100.0 * lots / shares


@njit(cache=True, parallel=True)
def holds(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, r):
    out = np.zeros(close.shape)
    for i in prange(close.shape[0]):
        one(close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, r, out[i])
    return out


@njit(cache=True, parallel=True)
def replay(ids, period, stagger, action, weekend_on, beta_on, beta, close, target, width, shares, sd, adv, lim, mid, fix, last, phase, weekend, window, week_of,
           cov, daily, market, fac, hit, signal4):
    """One row per book: cost parts, the gap P&L against the daily path and its market, factor and limit-close parts, summed exposures."""
    B, n = ids.shape
    T = close.shape[1]
    V = fac.shape[2]
    out = np.zeros((B, 6 + 4 * V + 1 + 4 + 1))
    for b in prange(B):
        h, lastq, lastg, prevp, prevh = np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, np.nan), np.zeros(n)
        q, goal, x, dx, proj, probe, gap = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        tick, prevt = np.full(n, -1), np.full(n, -1)
        opened, retry, sig, turn, final = np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_)
        row = np.zeros(out.shape[1])
        for t in range(T):
            week = weekend[t] and t < window
            for j in range(n):
                i = ids[b, j]
                price = close[i, t]
                alive = price == price and t <= last[i]
                final[j] = alive and t >= fix[i]
                g = 0.0 if final[j] else target[i, t]
                sig[j] = alive and (g == g)
                if mid[i, t] == mid[i, t] and g == g:
                    lastq[j], lastg[j] = mid[i, t], g
                turn[j] = False
                q[j] = probe[j] = 0.0
                goal[j] = g
                if not alive:
                    continue
                tick[j] += 1
                if prevt[j] >= 0:
                    row[3] += prevh[j] * (price - prevp[j])
                    row[2] += prevh[j] * prevp[j] * 0.02 / 252.0
                    d = prevh[j] - daily[i, prevt[j]]
                    if d != 0.0:
                        value = d * prevp[j]
                        move = price / prevp[j] - 1.0
                        total = 0.0
                        for s in range(prevt[j] + 1, t + 1):
                            total += market[s]
                        row[4] += value * move
                        row[5] += value * total
                        if prevt[j] == t - 1:
                            for v in range(V):
                                for k in range(4):
                                    row[6 + 4 * v + k] += value * fac[i, t, v, k]
                            for k in range(4):
                                row[7 + 4 * V + k] += value * signal4[i, t, k]
                            if hit[i, t]:
                                row[6 + 4 * V] += value * (move - market[t])
                if not sig[j]:
                    continue
                band = 0.0 if action == 0 else (0.05 if action == 1 else width[i, t])
                if final[j]:
                    q[j] = -h[j]
                elif not opened[j]:
                    q[j] = edge(h[j], g, 0.0, shares[i, t])
                else:
                    turn[j] = (tick[j] + (phase[i] % period if stagger else 0)) % period == 0 or retry[j]
                    if turn[j]:
                        q[j] = edge(h[j], g, band, shares[i, t])
                    elif week and weekend_on:
                        probe[j] = edge(h[j], g, band, shares[i, t])
            if week and weekend_on:
                w = week_of[t]
                for j in range(n):
                    x[j] = (h[j] + q[j] - lastg[j]) * lastq[j]
                    dx[j] = probe[j] * lastq[j]
                for j in range(n):
                    total = 0.0
                    for k in range(n):
                        total += cov[w, ids[b, j], ids[b, k]] * x[k]
                    proj[j] = total
                for _ in range(n // 2):
                    best, win = 0.0, -1
                    for j in range(n):
                        if dx[j] != 0.0:
                            score = -dx[j] * (2.0 * proj[j] + dx[j] * cov[w, ids[b, j], ids[b, j]])
                            if score > best:
                                best, win = score, j
                    if win < 0:
                        break
                    q[win] = probe[win]
                    for j in range(n):
                        proj[j] += cov[w, ids[b, j], ids[b, win]] * dx[win]
                    dx[win] = 0.0
            if beta_on and t < window:
                net = up = down = 0.0
                for j in range(n):
                    gap[j] = (goal[j] - h[j] - q[j]) * mid[ids[b, j], t] * beta[b, j] if sig[j] and not final[j] else 0.0
                    net += gap[j]
                    up += max(gap[j], 0.0)
                    down += max(-gap[j], 0.0)
                if abs(net) > 0.015 * n:
                    share = (abs(net) - 0.0075 * n) / (up if net > 0 else down)
                    for j in range(n):
                        if gap[j] * net > 0:
                            i = ids[b, j]
                            q[j] = edge(h[j], h[j] + q[j] + share * (goal[j] - h[j] - q[j]), 0.0, shares[i, t])
            for j in range(n):
                i = ids[b, j]
                if close[i, t] != close[i, t] or t > last[i]:
                    continue
                stopped = q[j] * lim[i, t] > 0
                if sig[j]:
                    retry[j] = turn[j] and stopped
                if q[j] != 0.0 and not stopped:
                    value = abs(q[j]) * close[i, t]
                    part = math.sqrt(value * 3_000_000.0 / adv[i, t] + 1e-10)
                    row[0] += value * (0.0002 if q[j] > 0 else 0.0007)
                    row[1] += value * 0.2 * sd[i, t] * part * min(1.0, part / math.sqrt(0.001))
                    h[j] += q[j]
                    opened[j] = True
                prevp[j], prevh[j], prevt[j] = close[i, t], h[j], t
        row[-1] = np.abs(h).max()
        out[b] = row
    return out * N


def index_loadings(z, price):
    """Each stock's slope on the CSI 300 over the 60 trading days before issuance, clipped to [0.25, 2]; 1 when degenerate."""
    dates = z.p.ret_dates[z.rid - 61 : z.rid]
    window = price.reindex(dates).to_numpy()
    assert np.isfinite(window).all()
    factor = window[1:] / window[:-1] - 1.0
    factor = factor - factor.mean()
    den = factor @ factor
    good = (den > 1e-15) & (np.abs(z.hist).sum(axis=1) > 0)
    return np.clip(np.divide(z.hist @ factor, den, out=np.ones(len(z.hist)), where=good), 0.25, 2.0)


def month(p, market, models, price, m):
    """group -> (500, 2 rules, fields) in CNY with open set to the largest leftover position, group_daily -> (500, 5), group_premium -> (500,)."""
    z = prepare(p, m)
    a = arrays(z)
    close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend = a
    mid = np.ascontiguousarray(z.mid)
    window = int(z.dt - z.start)
    base = holds(*a, np.array(MENU["daily"], dtype=float))
    days = np.flatnonzero(weekend[:window])
    week_of = np.full(len(weekend), -1)
    week_of[days] = np.arange(len(days))
    end = z.p.ret_dates.get_indexer(z.p.dates[z.ii[days]])
    assert (end >= 60).all()
    hist = z.p.ret[(end[:, None] + np.arange(-60, 0))[:, :, None], z.valid].transpose(0, 2, 1)
    hist = hist - hist.mean(axis=2, keepdims=True)
    cov = np.ascontiguousarray(hist @ hist.transpose(0, 2, 1))
    assert np.isfinite(cov).all()
    mk = np.ascontiguousarray(market[z.ii])
    fac = np.ascontiguousarray(np.stack([(zz * lam[:, None, :])[z.ii][:, z.valid] for zz, lam, _ in models], axis=2).transpose(1, 0, 2, 3))
    hit = np.ascontiguousarray(models[1][2][z.ii][:, z.valid].T)
    signal4 = np.ascontiguousarray(models[1][0][z.ii][:, z.valid].transpose(1, 0, 2))
    loads = index_loadings(z, price)
    out = {}
    for g, labels in PICKS.items():
        ids = z.books[g]
        rows = []
        for label in labels:
            period, stagger, action, weekend_on, beta = parse(label)
            weights = book_beta(z.hist, ids) if beta == 1 else (loads[ids] if beta == 2 else np.zeros(ids.shape))
            rows.append(replay(ids, period, stagger, action, weekend_on, beta > 0, np.ascontiguousarray(weights), close, target, width, shares, sd, adv, lim, mid, fix, last,
                               phase, weekend, window, week_of, cov, base, mk, fac, hit, signal4))
        out[g] = np.stack(rows, axis=1)
        out[g + "_premium"] = premium[ids].sum(axis=1) * N
    # the daily benchmark through the same whole-book code: a one-day period with a Delta action never leaves a gap
    for g in PICKS:
        ids = z.books[g]
        out[g + "_daily"] = replay(ids, 1, False, 0, False, False, np.zeros(ids.shape), close, target, width, shares, sd, adv, lim, mid, fix, last, phase, weekend, window,
                                   week_of, cov, base, mk, fac, hit, signal4)[:, :4]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load()
    market = roster_market(p)
    models = [factors(p, **factor45.VARIANTS[v]) for v in VARIANTS]
    for name, (z, lam, hit) in zip(VARIANTS, models):
        saved = pd.read_csv(HERE.parent / "20261125_cn_reversal_factor" / f"factor_returns_{name}.csv", index_col=0)[NAMES].to_numpy()
        assert np.abs(saved - lam).max() < 1e-7
    price = pd.read_csv(INDEX, usecols=["date", "close"], parse_dates=["date"]).set_index("date").sort_index().close
    for m in MONTHS:
        np.savez(OUT / f"{m}.npz", **month(p, market, models, price, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
