"""Independent per-stock replay for study 24.

Only the market panel, the monthly samples and the stagger phases come from study 20. Greeks, schedules,
lot rounding, limits, costs, financing and the cash ledger are written again here from the rule descriptions.
"""

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
sys.path.insert(0, str(HERE.parent / "20261124_cn_963_intraday"))
from cohorts import GROUPS, N, load, prepare  # noqa: E402  inputs and sampling only

CAL, STAGGER, CLIP, STAGGER_CLIP = range(4)
MON, TUE, WED, THU, FRI, END, EVERY = (1 << k for k in range(7))
RATE = 0.02


def rule(kind, days=0, buy=0.0, sell=None, period=0, mult=1.0):
    return (kind, days, buy, buy if sell is None else sell, period, mult)


# Label -> setting. The first eleven names are the study-20 labels of the same rules.
LIBRARY = {
    "daily": rule(CAL, EVERY),
    "week05": rule(CAL, END, 0.05),
    "week00": rule(CAL, END, 0.0),
    "wedfri05": rule(CAL, WED | END, 0.05),
    "C2t": rule(CAL, TUE | END, 0.05),
    "C2h": rule(CAL, THU | END, 0.05),
    "buy02sell06": rule(CAL, END, 0.02, 0.06),
    "buy03sell08": rule(CAL, END, 0.03, 0.08),
    "every15": rule(STAGGER, period=15),
    "ww300": rule(CLIP, END),
    "band03_slow_sells": rule(CAL, EVERY, 0.0, 0.03),
    "A15W": rule(STAGGER_CLIP, END, period=15),
}
CANDIDATES = ["daily", "week05", "wedfri05", "buy02sell06", "buy03sell08", "A15W", "band03_slow_sells"]
NEIGHBOURS = {"daily": rule(CAL, EVERY)}
for _h in (0.03, 0.05, 0.075):
    NEIGHBOURS[f"end_{_h:g}"] = rule(CAL, END, _h)
    for _tag, _d in (("mon", MON), ("tue", TUE), ("wed", WED), ("thu", THU)):
        NEIGHBOURS[f"{_tag}_end_{_h:g}"] = rule(CAL, _d | END, _h)


def greeks(mid, sd, tau):
    """Delta and Whalley-Wilmott half-width of a call struck at 1, from the 14:30 price."""
    vol = np.maximum(sd * np.sqrt(252.0 * np.maximum(tau, 1e-12)), 1e-12)
    d1 = (np.log(mid) + (RATE + 126.0 * sd * sd) * np.maximum(tau, 0.0)) / vol
    gamma = np.exp(-0.5 * d1 * d1) / (math.sqrt(2.0 * math.pi) * mid * vol)
    return ndtr(d1), np.cbrt(1.5 * 0.00045 * mid * gamma * gamma / 300.0)


@njit(cache=True)
def charge(x, px, sd, adv):
    value = abs(x) * px
    part = math.sqrt(value * 3_000_000.0 / adv + 1e-10)
    return value * ((0.0002 if x > 0 else 0.0007) + 0.2 * sd * part * min(1.0, part / math.sqrt(0.001)))


@njit(cache=True)
def board(x, held, final, shares):
    if final or x == 0.0:
        return x
    lots = math.floor(abs(x) * shares / 100.0 + 0.5)
    if x < 0:
        lots = min(lots, math.floor(held * shares / 100.0 + 1e-9))
        return -100.0 * lots / shares
    return 100.0 * lots / shares


@njit(cache=True, parallel=True)
def ledger(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, rules):
    n = close.shape[0]
    out = np.zeros((n, len(rules), 2))
    for i in prange(n):
        for j in range(len(rules)):
            kind = int(rules[j, 0])
            days = int(rules[j, 1])
            buy, sell = rules[j, 2], rules[j, 3]
            period = int(rules[j, 4])
            mult = rules[j, 5]
            held = paid = 0.0
            cash = premium[i]
            before = math.nan
            count = -1
            started = retry = False
            for t in range(last[i] + 1):
                px = close[i, t]
                if px != px:
                    continue
                if count >= 0:
                    cash += held * (px - before) - held * before * RATE / 252.0
                count += 1
                before = px
                final = t >= fix[i]
                if not final and target[i, t] != target[i, t]:
                    continue
                goal = 0.0 if final else target[i, t]
                want = goal
                turn = False
                if started and not final:
                    gap = goal - held
                    want = held
                    check = (days & EVERY) != 0 or ((days & END) != 0 and weekend[t]) or ((days >> dow[t]) & 1) != 0
                    if kind == CAL:
                        if check and ((gap >= 0 and gap > buy) or (gap < 0 and -gap > sell)):
                            want = goal
                    elif kind == STAGGER or kind == STAGGER_CLIP:
                        turn = (count + phase[i]) % period == 0 or retry
                        if turn:
                            want = goal
                        elif kind == STAGGER_CLIP and check and abs(gap) > mult * width[i, t]:
                            want = min(max(held, goal - mult * width[i, t]), goal + mult * width[i, t])
                    elif kind == CLIP:
                        if check and abs(gap) > mult * width[i, t]:
                            want = min(max(held, goal - mult * width[i, t]), goal + mult * width[i, t])
                x = board(want - held, held, final, shares[i, t])
                stopped = (x > 0 and lim[i, t] > 0) or (x < 0 and lim[i, t] < 0)
                retry = turn and stopped
                if x != 0.0 and not stopped:
                    c = charge(x, px, sd[i, t], adv[i, t])
                    cash -= c
                    paid += c
                    held += x
                    started = True
                if final and abs(held) < 1e-11:
                    break
            out[i, j, 0] = cash * 3_000_000.0 if abs(held) < 1e-9 else np.nan
            out[i, j, 1] = paid * 3_000_000.0
    return out


def run(z, rules, close=None, mid=None, lim=None, shares=None):
    """Replay settings on a prepared cohort; optional arrays replace the price path (used by the shuffle test)."""
    close = z.close if close is None else close
    mid = z.mid if mid is None else mid
    lim = z.tape("limit") if lim is None else lim
    shares = z.units if shares is None else shares
    target, width = greeks(mid, z.sd, z.tau)
    p = z.p
    premium = z.premium - np.maximum(close[np.arange(len(z.valid)), z.fix] - 1.0, 0.0)
    return ledger(
        np.ascontiguousarray(close), target, width, shares, z.sd, z.adv, np.ascontiguousarray(lim), z.fix, z.last,
        premium, z.phase, p.dates[z.ii].dayofweek.to_numpy().astype(np.int64), np.ascontiguousarray(p.week[z.ii]),
        np.array(list(rules.values()), dtype=float),
    )


def books(z, cash):
    """Sum per-stock cash into the sampled books: group -> (500, rules, 2)."""
    out = {}
    for g in GROUPS:
        out[g] = cash[z.books[g]].sum(axis=1)
    return out


def annual(store, labels):
    """store: {(group, year): [arrays (books, rules, 2)]}; first rule must be daily."""
    import pandas as pd

    rows = []
    for (g, y), parts in store.items():
        a = np.concatenate(parts)
        net = a[:, :, 0]
        k = len(net) // 20
        tail = np.sort(net, axis=0)[:k].mean(axis=0)
        unit = GROUPS[g] * N / 1e4
        for j, name in enumerate(labels):
            rows.append(dict(group=g, year=y, rule=name, books=len(net), gain_bp=(net[:, j] - net[:, 0]).mean() / unit,
                             tail_gain_bp=(tail[j] - tail[0]) / unit, saved_bp=(a[:, 0, 1] - a[:, j, 1]).mean() / unit))
    f = pd.DataFrame(rows)
    f["ok"] = (f.gain_bp >= 0) & (f.tail_gain_bp > 0)
    return f


def summary(f):
    import pandas as pd

    rows = []
    for name, v in f.groupby("rule", sort=False):
        per = v.groupby("group").ok.sum()
        rows.append(dict(rule=name, group_years=len(v), passed=int(v.ok.sum()), mean_ok=int((v.gain_bp >= 0).sum()),
                         min_years=int(per.min()), gain_bp=np.average(v.gain_bp, weights=v.books),
                         saved_bp=np.average(v.saved_bp, weights=v.books), worst_tail_bp=v.tail_gain_bp.min(),
                         fails=" ".join(f"{y}:{c}" for y, c in v[~v.ok].groupby("year").size().items())))
    return pd.DataFrame(rows)
