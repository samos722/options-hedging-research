# Independent replay with a split cash ledger. Inputs and sampling come from study 20; the corrected panel from study 25.

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
FIXED = ROOT / "outputs" / "20261125_cn_factor_fix"
sys.path.insert(0, str(HERE.parent / "20261124_cn_963_intraday"))
import market_sources  # noqa: E402

OLDCACHE = market_sources.CACHE
market_sources.CACHE = FIXED / OLDCACHE.name
sys.path.insert(0, str(HERE.parent / "20261125_cn_library_audit"))
import replay24  # noqa: E402
from replay24 import CAL, CLIP, END, EVERY, GROUPS, N, RATE, STAGGER, STAGGER_CLIP, WED, board, charge, greeks, load, prepare, rule  # noqa: E402,F401

STAGGER_CAL = 4
# Per-stock settings. Index 0 must be the daily benchmark.
MENU = {
    "daily": rule(CAL, EVERY),
    "week05": rule(CAL, END, 0.05),
    "wedfri05": rule(CAL, WED | END, 0.05),
    "buy03sell08": rule(CAL, END, 0.03, 0.08),
    "period5_week0.05": rule(STAGGER_CAL, END, 0.05, period=5),
    "period10_week0.05": rule(STAGGER_CAL, END, 0.05, period=10),
    "A15W": rule(STAGGER_CLIP, END, period=15),
}
INDEX = {k: j for j, k in enumerate(MENU)}
# group -> (study-26 setting, coverage). "mixed" assigns every stock of a book to one of two per-stock settings.
PICKS = {
    "r50": ("R20-496", "full"), "r100": ("R22-045", "stock leg"), "large": ("R20-500", "full"), "small": ("R22-045", "stock leg"),
    "highvol": ("R20-500", "full"), "C08": ("R20-454", "full"), "C02": ("R20-464", "full"), "C04": ("R20-445", "full"),
}
EDGES = (0.02, 0.05, 0.09)
PARTS = ["net", "linear", "impact", "funding", "stock"] + [f"{s}_{b}" for s in ("over", "under") for b in range(4)]
MONTHS = [100 * y + k for y in range(2013, 2026) for k in range(1, 12 if y == 2025 else 13) if 100 * y + k != 201601]


@njit(cache=True)
def one(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, r, hold):
    kind, days, period = int(r[0]), int(r[1]), int(r[4])
    buy, sell, mult = r[2], r[3], r[5]
    held = linear = impact = funding = stock = 0.0
    before = math.nan
    count = -1
    started = retry = False
    hold[:] = 0.0
    for t in range(last + 1):
        px = close[t]
        if px != px:
            continue
        if count >= 0:
            stock += held * (px - before)
            funding += held * before * RATE / 252.0
        count += 1
        before = px
        final = t >= fix
        if not final and target[t] != target[t]:
            hold[t] = held
            continue
        goal = 0.0 if final else target[t]
        want = goal
        turn = False
        if started and not final:
            gap = goal - held
            want = held
            check = (days & EVERY) != 0 or ((days & END) != 0 and weekend[t]) or ((days >> dow[t]) & 1) != 0
            if kind == CAL:
                if check and ((gap >= 0 and gap > buy) or (gap < 0 and -gap > sell)):
                    want = goal
            elif kind == STAGGER_CAL:
                turn = (count + phase) % period == 0 or retry
                if turn or (check and abs(gap) > buy):
                    want = goal
            elif kind == STAGGER or kind == STAGGER_CLIP:
                turn = (count + phase) % period == 0 or retry
                if turn:
                    want = goal
                elif kind == STAGGER_CLIP and check and abs(gap) > mult * width[t]:
                    want = min(max(held, goal - mult * width[t]), goal + mult * width[t])
            elif kind == CLIP:
                if check and abs(gap) > mult * width[t]:
                    want = min(max(held, goal - mult * width[t]), goal + mult * width[t])
        x = board(want - held, held, final, shares[t])
        stopped = (x > 0 and lim[t] > 0) or (x < 0 and lim[t] < 0)
        retry = turn and stopped
        if x != 0.0 and not stopped:
            flat = abs(x) * px * (0.0002 if x > 0 else 0.0007)
            linear += flat
            impact += charge(x, px, sd[t], adv[t]) - flat
            held += x
            started = True
        hold[t] = held
        if final and abs(held) < 1e-11:
            break
    return premium + stock - funding - linear - impact, linear, impact, funding, stock, held


@njit(cache=True, parallel=True)
def parts(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, rules):
    n, T = close.shape
    out = np.zeros((n, len(rules), 13))
    for i in prange(n):
        base, mine = np.zeros(T), np.zeros(T)
        for j in range(len(rules)):
            hold = base if j == 0 else mine
            cash, linear, impact, funding, stock, held = one(
                close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, rules[j], hold)
            out[i, j, 0] = cash * N if abs(held) < 1e-9 else np.nan
            out[i, j, 1], out[i, j, 2], out[i, j, 3], out[i, j, 4] = linear * N, impact * N, funding * N, stock * N
            if j == 0:
                continue
            prev = -1
            for t in range(last[i] + 1):
                if close[i, t] != close[i, t]:
                    continue
                if prev >= 0:
                    d = mine[prev] - base[prev]
                    if d != 0.0:
                        move = close[i, t] - close[i, prev]
                        a = abs(move / close[i, prev])
                        b = 0 if a < 0.02 else (1 if a < 0.05 else (2 if a < 0.09 else 3))
                        out[i, j, (5 if d > 0 else 9) + b] += d * move * N
                prev = t
    return out


def arrays(z, close=None, mid=None, lim=None, shares=None):
    close = z.close if close is None else close
    mid = z.mid if mid is None else mid
    lim = z.tape("limit") if lim is None else lim
    shares = z.units if shares is None else shares
    target, width = greeks(mid, z.sd, z.tau)
    premium = z.premium - np.maximum(close[np.arange(len(z.valid)), z.fix] - 1.0, 0.0)
    p = z.p
    return (np.ascontiguousarray(close), target, width, np.ascontiguousarray(shares), z.sd, z.adv, np.ascontiguousarray(lim), z.fix, z.last,
            premium, z.phase, p.dates[z.ii].dayofweek.to_numpy().astype(np.int64), np.ascontiguousarray(p.week[z.ii]))


def run(z, **paths):
    return parts(*arrays(z, **paths), np.array(list(MENU.values()), dtype=float))


def choice(g, ids):
    """Per-stock setting of every book: (500, n) indices into MENU."""
    n = ids.shape[1]
    rank = np.argsort(np.argsort(ids, axis=1), axis=1)

    def spread(share):
        k = n * share // 100
        return (rank + 1) * k // n > rank * k // n

    if g == "r50":
        return np.where(spread(50), INDEX["wedfri05"], INDEX["week05"])
    if g == "C02":
        return np.where(spread(25), INDEX["buy03sell08"], INDEX["wedfri05"])
    name = {"large": "wedfri05", "highvol": "wedfri05", "C08": "period5_week0.05", "C04": "period10_week0.05", "r100": "A15W", "small": "A15W"}[g]
    return np.full(ids.shape, INDEX[name])


def books(z, cash):
    """group -> (500, 2, 13): daily and the pick, summed over the stocks of each book."""
    out = {}
    for g in PICKS:
        ids = z.books[g]
        out[g] = np.stack([cash[ids, 0].sum(axis=1), cash[ids, choice(g, ids)].sum(axis=1)], axis=1)
    return out


def main(seeds=3):
    from tests24 import shuffled

    p = load()
    for sub in ["real"] + [f"shuffle{s}" for s in range(seeds)]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for m in MONTHS:
        z = prepare(p, m)
        np.savez(OUT / "real" / f"{m}.npz", **books(z, run(z)))
        for s in range(seeds):
            close, mid, lim, shares = shuffled(z, np.random.default_rng([2461, s, m]))
            np.savez(OUT / f"shuffle{s}" / f"{m}.npz", **books(z, run(z, close=close, mid=mid, lim=lim, shares=shares)))
        print(m, flush=True)


if __name__ == "__main__":
    main()
