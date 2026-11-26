# Split-ledger replay of the stock-only picks. Rule logic is written again here; panel, sampling and stagger phases come from study 20.

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_book_cases_check"))
import replay30  # noqa: E402  sets the corrected panel
from replay30 import CAL, END, EVERY, N, RATE, STAGGER_CLIP, WED, arrays, board, charge, load, prepare, rule  # noqa: E402,F401

OUT = replay30.ROOT / "outputs" / HERE.name
SPLIT, FRIDAY_EDGE = 5, 6
DOUBLE = 2 * (0.0007 * 300 / (0.00045 * 1000)) ** (1 / 3)
MENU = {
    "daily": rule(CAL, EVERY),
    "week05": rule(CAL, END, 0.05),
    "wedfri05": rule(CAL, WED | END, 0.05),
    "buy03sell08": rule(CAL, END, 0.03, 0.08),
    "A15W": rule(STAGGER_CLIP, END, period=15),
    "split50": rule(SPLIT, EVERY, 0.5, 0.025),
    "friday_retry_edge": rule(FRIDAY_EDGE, END, mult=DOUBLE),
}
INDEX = {k: j for j, k in enumerate(MENU)}
RULES = np.array(list(MENU.values()), dtype=float)
# group -> library setting chosen by select32 (C03 has no qualifying setting and stays on daily)
PICKS = {"r50": "R20-496", "r100": "R21-287", "large": "R20-495", "small": "R21-287", "highvol": "R20-496", "lowvol": "R20-440", "C08": "R20-468", "C02": "R20-462", "C04": "R20-347"}
MONTHS = replay30.MONTHS


@njit(cache=True)
def sleeve(position, weight, target, band, opened, final, shares):
    if final:
        return -position
    diff = weight * target - position
    if opened and abs(diff) <= weight * band:
        return 0.0
    lots = math.floor(abs(diff) * shares / 100.0 + 0.5)
    if diff < 0:
        return -100.0 * min(lots, math.floor(position * shares / 100.0 + 1e-9)) / shares
    return 100.0 * lots / shares


@njit(cache=True)
def one(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, r, hold):
    kind, days, period = int(r[0]), int(r[1]), int(r[4])
    buy, sell, mult = r[2], r[3], r[5]
    held = linear = impact = funding = stock = part_a = part_b = 0.0
    before = math.nan
    count = -1
    started = retry = waiting = open_a = open_b = False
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
        a = b = 0.0
        if kind == SPLIT:
            a = sleeve(part_a, buy, goal, 0.02, open_a, final, shares[t])
            b = sleeve(part_b, 1.0 - buy, goal, sell, open_b, final, shares[t])
            x = a + b
        else:
            if started and not final:
                gap = goal - held
                want = held
                check = (days & EVERY) != 0 or ((days & END) != 0 and weekend[t]) or ((days >> dow[t]) & 1) != 0
                if kind == CAL:
                    if check and ((gap >= 0 and gap > buy) or (gap < 0 and -gap > sell)):
                        want = goal
                elif kind == STAGGER_CLIP:
                    turn = (count + phase) % period == 0 or retry
                    if turn:
                        want = goal
                    elif check and abs(gap) > width[t]:
                        want = min(max(held, goal - width[t]), goal + width[t])
                elif kind == FRIDAY_EDGE:
                    band = mult * width[t]
                    if check:
                        want = min(max(held, goal - band), goal + band)
            if kind == FRIDAY_EDGE and waiting and not final:  # also while the opening buy is still blocked
                if goal - mult * width[t] > held:
                    want = goal - mult * width[t]
                elif want > held:
                    want = held
            x = board(want - held, held, final, shares[t])
            if kind == FRIDAY_EDGE:
                if waiting:
                    if final or lim[t] <= 0:
                        waiting = False
                elif not final and dow[t] == 4 and x > 0 and lim[t] > 0:
                    waiting = True
        stopped = (x > 0 and lim[t] > 0) or (x < 0 and lim[t] < 0)
        retry = turn and stopped
        if not stopped and kind == SPLIT:
            part_a += a
            part_b += b
            open_a = open_a or a != 0.0
            open_b = open_b or b != 0.0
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


@njit(cache=True)
def bucket(move, level):
    a = abs(move / level)
    return 0 if a < 0.02 else (1 if a < 0.05 else (2 if a < 0.09 else 3))


@njit(cache=True, parallel=True)
def parts(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, rules):
    """(stocks, rules, 13) cash parts and (stocks, T) positions of the daily hedge."""
    n, T = close.shape
    out = np.zeros((n, len(rules), 13))
    daily = np.zeros((n, T))
    for i in prange(n):
        mine = np.zeros(T)
        for j in range(len(rules)):
            hold = daily[i] if j == 0 else mine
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
                    d = mine[prev] - daily[i, prev]
                    if d != 0.0:
                        move = close[i, t] - close[i, prev]
                        out[i, j, (5 if d > 0 else 9) + bucket(move, close[i, prev])] += d * move * N
                prev = t
    return out, daily


@njit(cache=True, parallel=True)
def net_edge(ids, beta, mid, daily, paths, close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend):
    """R20-440 on whole books: weekend WW edge, then a daily top-up when the beta-weighted net gap exceeds 1.5% of book notional."""
    B, n = ids.shape
    T = close.shape[1]
    out = np.zeros((B, 13))
    for b in prange(B):
        held, before, goal, dest, x = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        prev = np.full(n, -1)
        started, over, signal = np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_)
        cash = np.zeros(13)
        for t in range(T):
            net = up = down = 0.0
            for j in range(n):
                i = ids[b, j]
                signal[j] = False
                px = close[i, t]
                if over[j] or t > last[i] or px != px:
                    continue
                if prev[j] >= 0:
                    move = px - before[j]
                    cash[4] += held[j] * move
                    cash[3] += held[j] * before[j] * RATE / 252.0
                    d = held[j] - daily[i, prev[j]]
                    if d != 0.0:
                        cash[(5 if d > 0 else 9) + bucket(move, before[j])] += d * move
                before[j], prev[j] = px, t
                final = t >= fix[i]
                if not final and target[i, t] != target[i, t]:
                    continue
                signal[j] = True
                goal[j] = 0.0 if final else target[i, t]
                dest[j] = held[j]
                if final or not started[j]:
                    dest[j] = goal[j]
                elif weekend[t]:
                    dest[j] = min(max(held[j], goal[j] - width[i, t]), goal[j] + width[i, t])
                x[j] = (goal[j] - dest[j]) * mid[i, t] * beta[b, j] if dest[j] != goal[j] else 0.0
                net += x[j]
                up += max(0.0, x[j])
                down -= min(0.0, x[j])
            if abs(net) > 0.015 * n:
                need = min(1.0, (abs(net) - 0.0075 * n) / (up if net > 0 else down))
                for j in range(n):
                    if signal[j] and x[j] * net > 0:
                        dest[j] += need * (goal[j] - dest[j])
            for j in range(n):
                if not signal[j]:
                    continue
                i = ids[b, j]
                final = t >= fix[i]
                order = board(dest[j] - held[j], held[j], final, shares[i, t])
                if order != 0.0 and not ((order > 0 and lim[i, t] > 0) or (order < 0 and lim[i, t] < 0)):
                    flat = abs(order) * close[i, t] * (0.0002 if order > 0 else 0.0007)
                    cash[1] += flat
                    cash[2] += charge(order, close[i, t], sd[i, t], adv[i, t]) - flat
                    held[j] += order
                    started[j] = True
                if final and abs(held[j]) < 1e-11:
                    over[j] = True
                if B == 1:
                    paths[j, t] = held[j]
        total = 0.0
        for j in range(n):
            total += premium[ids[b, j]]
        cash[0] = total + cash[4] - cash[3] - cash[1] - cash[2] if over.all() else np.nan
        out[b] = cash * N
    return out


def ranks(values):
    return np.argsort(np.argsort(values, axis=1, kind="stable"), axis=1)


def correlation(history, ids):
    """Rank of each stock by |correlation| with the sum of the other stocks of its book over the 60 days before issuance; 0 is the highest."""
    r = history[ids]
    rest = r.sum(axis=1, keepdims=True) - r
    num = np.abs(np.einsum("bnt,bnt->bn", r, rest))
    den = np.sqrt(np.einsum("bnt,bnt->bn", r, r) * np.einsum("bnt,bnt->bn", rest, rest))
    score = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return ranks(-score), ranks(score)


def book_beta(history, ids):
    h = history[ids]
    factor = h.mean(axis=1)
    den = np.einsum("bt,bt->b", factor, factor)[:, None]
    num = np.einsum("bnt,bt->bn", h, factor)
    good = (den > 1e-15) & (np.abs(h).sum(axis=2) > 0)
    return np.clip(np.divide(num, den, out=np.ones_like(num), where=good), 0.25, 2.0)


def choice(g, z, ids):
    """(books, n) indices into MENU for the per-stock picks."""
    n = ids.shape[1]
    if g in ("r50", "highvol"):
        rank = ranks(ids)
        return np.where((rank + 1) * (n // 2) // n > rank * (n // 2) // n, INDEX["wedfri05"], INDEX["week05"])
    if g in ("r100", "small"):
        return np.full(ids.shape, INDEX["A15W"])
    if g == "C04":
        return np.full(ids.shape, INDEX["friday_retry_edge"])
    high, low = correlation(z.hist, ids)
    if g == "large":
        return np.where(low < n * 50 // 100, INDEX["wedfri05"], INDEX["week05"])
    if g == "C08":
        return np.where(high < n * 75 // 100, INDEX["buy03sell08"], INDEX["split50"])
    if g == "C02":
        return np.where(high < n * 25 // 100, INDEX["buy03sell08"], INDEX["wedfri05"])
    raise KeyError(g)


def books(z, paths=None):
    """group -> (500, 2, 13): daily and the pick."""
    a = arrays(z, **(paths or {}))
    cash, daily = parts(*a, RULES)
    mid = z.mid if paths is None else paths["mid"]
    out = {}
    for g in PICKS:
        ids = z.books[g]
        base = cash[ids, 0].sum(axis=1)
        if g == "lowvol":
            mine = net_edge(ids, book_beta(z.hist, ids), np.ascontiguousarray(mid), daily, np.zeros((1, 1)), *a)
        else:
            mine = cash[ids, choice(g, z, ids)].sum(axis=1)
        out[g] = np.stack([base, mine], axis=1)
    return out


def main(seeds=3):
    from tests24 import shuffled

    p = load()
    for sub in ["real"] + [f"shuffle{s}" for s in range(seeds)]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for m in MONTHS:
        z = prepare(p, m)
        np.savez(OUT / "real" / f"{m}.npz", **books(z))
        for s in range(seeds):
            close, mid, lim, shares = shuffled(z, np.random.default_rng([2461, s, m]))
            np.savez(OUT / f"shuffle{s}" / f"{m}.npz", **books(z, dict(close=close, mid=mid, lim=lim, shares=shares)))
        print(m, flush=True)


if __name__ == "__main__":
    main()
