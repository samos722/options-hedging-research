"""Replay the registered stock schedules and the self-financing ETF leg."""

from pathlib import Path
from itertools import product
import sys
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "20261124_cn_963_intraday"
sys.path.insert(0, str(PREV))
from cohorts import CACHE, GROUPS, N, load, prepare
from rules import fee, linear_fee, lot_order, legacy
from etf_replay import fund

OUT = HERE.parents[1] / "outputs" / HERE.name
GROUP = ("r100", "C03")
CODES = ("159915", "510300")
STOCKS = list(product(("A", "B"), (3, 5, 10, 15), ("F", "U", "W")))
SETTINGS = list(product(range(len(STOCKS)), (100, 50)))
OVERLAYS = [("none", 0, "none"), *product(CODES, (50, 100), ("day", "weekend", "hold"))]
CONTROL = [(2, 1, 0), (3, 15, 0), (4, 1, 1)]
SPECS = CONTROL + [("AB".index(k), n, "FUW".index(h)) for k, n, h in STOCKS]


def key(s, share, code, frac, clock):
    mode, n, h = STOCKS[s]
    return f"{mode}{n}{h}_{share}_{code}_{frac}_{clock}"


def catalog():
    return [key(s, share, *ov) for s, share in SETTINGS for ov in OVERLAYS]


@njit(cache=True, parallel=True)
def stocks(close, mid, delta, width, units, sd, adv, lim, last, fix, option, phase, week, spec, details, trend=None):
    n, T = close.shape
    K = len(spec)
    cash = np.empty((n, K, 3))
    plan = np.zeros((n, K, T))
    # Individual closing holdings and cumulative cost for the two old failure diagnostics.
    trail = np.zeros((n, K, T if details else 0, 2))
    for i in prange(n):
        for j in range(K):
            mode, period, band = spec[j]
            q = mark = cost = linear = 0.0
            net = option[i] * N
            prev = 0.0
            quotes = -1
            opened = pending = False
            for t in range(last[i] + 1):
                px = close[i, t]
                if not np.isfinite(px):
                    plan[i, j, t] = mark
                    if details:
                        trail[i, j, t, 0] = q
                    continue
                if prev:
                    net += q * (px - prev - 0.02 / 252 * prev) * N
                quotes += 1
                prev = px
                expiry = t >= fix[i]
                if not expiry and not np.isfinite(delta[i, t]):
                    plan[i, j, t] = mark
                    mark = q * px
                    if details:
                        trail[i, j, t, 0] = q
                    continue
                goal = 0.0 if expiry else delta[i, t]
                gap = goal - q
                h = width[i, t] if band >= 2 else (0.05 if band == 0 else (0.04 if gap >= 0 else 0.10))
                due = False
                dest = q
                if expiry or not opened or mode == 2:
                    dest = goal
                else:
                    due = (quotes + phase[i]) % period == 0 or pending
                    if mode == 3:
                        if due:
                            dest = goal
                    elif mode == 4:
                        due = False
                        if week[t] and abs(gap) > h:
                            dest = goal
                    elif mode == 0 and due:
                        dest = goal
                    else:
                        early = False
                        if trend is not None and band >= 3:
                            direction = trend[i, t]
                            early = (direction < 0 and gap < 0) or (band == 4 and direction > 0 and gap > 0)
                        if ((mode == 0 and (week[t] or early)) or (mode == 1 and due)) and abs(gap) > h:
                            dest = min(max(q, goal - h), goal + h) if band >= 2 else goal
                order = lot_order(dest - q, q, expiry, units[i, t], units[i, t])
                plan[i, j, t] = (q + order) * (0.0 if expiry else mid[i, t])
                blocked = lim[i, t] * order > 0
                pending = due and blocked
                if order and not blocked:
                    paid = fee(order, px, sd[i, t], adv[i, t]) * N
                    linear += linear_fee(order, px) * N
                    cost += paid
                    net -= paid
                    q += order
                    opened = True
                    if details:
                        trail[i, j, t, 1] = paid
                mark = q * px
                if details:
                    trail[i, j, t, 0] = q
                if expiry and abs(q) < 1e-11:
                    break
            cash[i, j] = np.array((net if abs(q) < 1e-9 else np.nan, cost, linear))
    return cash, plan, trail


def stock_run(z, spec, details=False, trend=None):
    return stocks(
        z.close,
        z.mid,
        z.delta,
        z.width,
        z.units,
        z.sd,
        z.adv,
        z.tape("limit"),
        z.last,
        z.fix,
        z.option,
        z.phase,
        z.p.week[z.ii],
        np.asarray(spec, dtype=np.int64),
        details,
        trend,
    )


def book_weights(z, half=False, portfolios=GROUP):
    groups = []
    for g in portfolios:
        ids = z.books[g]
        if half:
            ids = np.sort(ids, axis=1)[:, 1::2]
        groups.append(
            csr_matrix(
                (np.ones(ids.size), (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.ravel())),
                shape=(len(ids), len(z.valid)),
            )
        )
    from scipy.sparse import vstack

    return vstack(groups).tocsr()


def fund_inputs(z, df):
    p = z.p
    T = z.dt - z.start + 1
    d = df.reindex(p.dates[z.ii[:T]])
    pre = df.r.reindex(p.ret_dates[z.rid - 60 : z.rid]).to_numpy()
    beta = legacy.obj.shared.betas(z.hist, pre)
    tape = np.column_stack(
        [
            d.r,
            d.raw,
            d.mid,
            d.prev,
            d.vol,
            d.adv,
            d.volume,
            p.week[z.ii[:T]],
            np.isfinite(p.mid[z.ii[:T]]).any(axis=1),
        ]
    )
    assert np.isfinite(tape[:, [0, 1, 3, 4, 5, 6]]).all() and np.isfinite(pre).all() and tape[-1, 6] > 0
    return beta, tape


@njit(cache=True)
def fund_path(target, tape, frac, clock, detail):
    val = cost = lin = net = 0.0
    end = len(tape) - 1
    for t in range(end + 1):
        ret, px, ref, prev, sd, adv, vol, week, can = tape[t]
        move = val * ret if t else 0.0
        funding = -abs(val) * (0.02 if val >= 0 else 0.08) / 252 if t else 0.0
        before = val / prev * ref
        val += move
        net += move + funding
        if len(detail):
            detail[t, 0] = move
            detail[t, 1] = funding
        if vol <= 0 or (t < end and (not can or not np.isfinite(ref))):
            continue
        if clock == 2 and not week and t < end:
            continue
        goal = 0.0 if t == end or (clock == 1 and not week) else target[t] * frac
        if t < end and goal == before:
            continue
        order = (
            -val
            if goal == 0
            else np.sign(goal - before) * np.floor(abs(goal - before) / (ref * 100) + 0.5) * 100 * px
        )
        if order:
            root = np.sqrt(abs(order) / adv + 1e-10)
            fixed = abs(order) * (0.0002 if order > 0 else 0.0007)
            paid = fixed + abs(order) * 0.2 * sd * root * min(1.0, root / np.sqrt(0.001))
            net -= paid
            cost += paid
            lin += fixed
            val += order
            if len(detail):
                detail[t, 2] = paid
    return net if abs(val) < 1e-6 else np.nan, cost, lin


@njit(cache=True, parallel=True)
def etf_batch(target, tape):
    B, K, T = target.shape
    out = np.zeros((B, K, 6, 3))
    for b in prange(B):
        for j in range(K):
            for f in range(2):
                for clock in range(3):
                    out[b, j, f * 3 + clock] = fund_path(
                        target[b, j], tape, 0.5 + f * 0.5, clock, np.empty((0, 3))
                    )
    return out


def cached(z, folder, g, key):
    with np.load(CACHE / folder / f"{z.m}.npz") as b:
        return b[g][:, b["names"].tolist().index(key)]
