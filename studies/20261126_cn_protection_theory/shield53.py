# Whole-book replay of the weekend-checked interval rule with one further protection added: market tracking, expiry ramp, same-day jumps,
# one-sided daily checks, or a different check day.

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
import guard52  # noqa: E402  sets the corrected panel
from guard52 import FIELDS, GROUPS, MONTHS, PERIOD, ROOT, N, arrays, edge, factor45, factors, holds, load, prepare, roster_market  # noqa: E402,F401
from replay32 import MENU  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
# setting -> check days (0 week end, 1 Wednesday and week end, 2 Wednesday only), market tracking (0 off, 1 roster, 2 book basket),
# trading days before the anniversary with daily hedging, same-day jump threshold, one-sided daily check (0 off, 1 under-held, 2 over-held)
SETTINGS = {"W": (0, 0, 0, 0.0, 0), "SM": (0, 1, 0, 0.0, 0), "SB": (0, 2, 0, 0.0, 0), "E": (0, 0, 20, 0.0, 0), "J": (0, 0, 0, 0.05, 0), "U": (0, 0, 0, 0.0, 1),
            "D": (0, 0, 0, 0.0, 2), "W2": (1, 0, 0, 0.0, 0), "WED": (2, 0, 0, 0.0, 0)}


@njit(cache=True)
def call_delta(x, sd, tau):
    vol = max(sd * math.sqrt(252.0 * max(tau, 1e-12)), 1e-12)
    return 0.5 * (1.0 + math.erf((math.log(x) + (0.02 + 126.0 * sd * sd) * max(tau, 0.0)) / vol / math.sqrt(2.0)))


@njit(cache=True, parallel=True)
def replay(ids, period, check, track, ramp, jump, side, close, target, width, shares, sd, adv, lim, mid, tau, fix, last, phase, window, drift, daily, market, fac, hit):
    """One row per book, laid out as guard52.FIELDS."""
    B, n = ids.shape
    T = close.shape[1]
    V = fac.shape[2]
    out = np.zeros((B, 6 + 4 * V + 3))
    for b in prange(B):
        h, prevp, prevh, q, anchor, part, carry = np.zeros(n), np.full(n, np.nan), np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n)
        tick, prevt = np.full(n, -1), np.full(n, -1)
        opened, retry, sig, turn, full, step = (np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_),
                                                np.zeros(n, np.bool_))
        row = np.zeros(out.shape[1])
        for t in range(T):
            move = drift[t]
            if track == 2 and t > 0:
                total, count = 0.0, 0
                for j in range(n):
                    i = ids[b, j]
                    if mid[i, t] == mid[i, t] and mid[i, t - 1] == mid[i, t - 1]:
                        total += mid[i, t] / mid[i, t - 1] - 1.0
                        count += 1
                move = total / count if count > 0 else 0.0
            for j in range(n):
                i = ids[b, j]
                price = close[i, t]
                alive = price == price and t <= last[i]
                final = alive and t >= fix[i]
                g = 0.0 if final else target[i, t]
                sig[j] = alive and (g == g)
                turn[j] = full[j] = step[j] = False
                q[j] = 0.0
                if opened[j]:
                    anchor[j] *= 1.0 + move
                if not alive:
                    continue
                tick[j] += 1
                before = prevp[j]
                if prevt[j] >= 0:
                    row[3] += prevh[j] * (price - before)
                    row[2] += prevh[j] * before * 0.02 / 252.0
                    d = prevh[j] - daily[i, prevt[j]]
                    if d != 0.0:
                        value = d * before
                        change = price / before - 1.0
                        total = 0.0
                        for s in range(prevt[j] + 1, t + 1):
                            total += market[s]
                        row[4] += value * change
                        row[5] += value * total
                        if prevt[j] == t - 1:
                            for v in range(V):
                                for k in range(4):
                                    row[6 + 4 * v + k] += value * fac[i, t, v, k]
                            if hit[i, t]:
                                row[6 + 4 * V] += value * (change - market[t])
                if not sig[j]:
                    continue
                w = width[i, t]
                if final:
                    q[j] = -h[j]
                elif not opened[j]:
                    q[j] = edge(h[j], g, 0.0, shares[i, t])
                    full[j] = True
                else:
                    turn[j] = (tick[j] + phase[i] % period) % period == 0 or retry[j]
                    if turn[j] or (ramp > 0 and t >= window - ramp) or (jump > 0.0 and abs(mid[i, t] / before - 1.0) >= jump):
                        q[j] = edge(h[j], g, 0.0, shares[i, t])
                        full[j] = True
                    elif check[t] and t < window and abs(g - h[j]) > w:
                        q[j] = edge(h[j], g, w, shares[i, t])
                    elif (side == 1 and g - h[j] > w) or (side == 2 and h[j] - g > w):
                        q[j] = edge(h[j], g, w, shares[i, t])
                    elif track > 0:
                        fresh = call_delta(anchor[j], sd[i, t], tau[t])
                        carry[j] += fresh - part[j]
                        part[j] = fresh
                        q[j] = edge(h[j], h[j] + carry[j], 0.0, shares[i, t])
                        step[j] = True
                    if track > 0 and not step[j] and not full[j]:
                        part[j] = call_delta(anchor[j], sd[i, t], tau[t])
            for j in range(n):
                i = ids[b, j]
                if close[i, t] != close[i, t] or t > last[i]:
                    continue
                stopped = q[j] * lim[i, t] > 0
                if sig[j]:
                    retry[j] = turn[j] and stopped
                if q[j] != 0.0 and not stopped:
                    value = abs(q[j]) * close[i, t]
                    size = math.sqrt(value * 3_000_000.0 / adv[i, t] + 1e-10)
                    row[0] += value * (0.0002 if q[j] > 0 else 0.0007)
                    row[1] += value * 0.2 * sd[i, t] * size * min(1.0, size / math.sqrt(0.001))
                    h[j] += q[j]
                    opened[j] = True
                    row[7 + 4 * V] += 1.0 / N
                    if step[j]:
                        carry[j] -= q[j]
                if full[j] and not stopped:
                    anchor[j], carry[j], part[j] = mid[i, t], 0.0, target[i, t]
                prevp[j], prevh[j], prevt[j] = close[i, t], h[j], t
        row[8 + 4 * V] = np.abs(h).max()
        out[b] = row
    return out * N


def half_past_two(p):
    """Equal-weight roster move from the previous day's 14:30 price to today's, aligned with p.dates."""
    with np.errstate(invalid="ignore"):
        r = p.mid[1:] / p.mid[:-1] - 1.0
    ok = np.isfinite(r)
    return np.r_[0.0, np.where(ok, r, 0.0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)]


def inputs(p, market, models, drift, m):
    z = prepare(p, m)
    a = arrays(z)
    close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend = a
    window = int(z.dt - z.start)
    fac = np.ascontiguousarray(np.stack([(zz * lam[:, None, :])[z.ii][:, z.valid] for zz, lam, _ in models], axis=2).transpose(1, 0, 2, 3))
    checks = [weekend.astype(np.bool_), weekend.astype(np.bool_) | (dow == 2), dow == 2]
    common = (close, target, width, shares, sd, adv, lim, np.ascontiguousarray(z.mid), np.ascontiguousarray(z.tau[0]), fix, last, phase, window, np.ascontiguousarray(drift[z.ii]),
              holds(*a, np.array(MENU["daily"], dtype=float)), np.ascontiguousarray(market[z.ii]), fac, np.ascontiguousarray(models[1][2][z.ii][:, z.valid].T))
    return z, premium, checks, common


def run(ids, period, setting, checks, common):
    mode, track, ramp, jump, side = setting
    return replay(ids, period, checks[mode], track, ramp, jump, side, *common)


def month(p, market, models, drift, m):
    """group -> (500, settings, fields) in CNY."""
    z, premium, checks, common = inputs(p, market, models, drift, m)
    return {g: np.stack([run(z.books[g], PERIOD[g], s, checks, common) for s in SETTINGS.values()], axis=1) for g in GROUPS}


def setup():
    p = load()
    market = roster_market(p)
    models = [factors(p, **factor45.VARIANTS[v]) for v in ("registered", "no_limit")]
    return p, market, models, half_past_two(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, drift = setup()
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, drift, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
