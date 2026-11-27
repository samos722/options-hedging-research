# The calendar check at nine strengths: one, two or three check days a week and a band of half, one or two WW widths.

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_protection_theory"))
import shield53  # noqa: E402  sets the corrected panel
from shield53 import FIELDS, GROUPS, MONTHS, PERIOD, ROOT, N, edge, setup  # noqa: E402,F401

OUT = ROOT / "outputs" / HERE.name
# label -> (check days a week, band as a multiple of the WW width)
SETTINGS = {f"{days}x{band:g}": (days, band) for days in (1, 2, 3) for band in (0.5, 1.0, 2.0)}


@njit(cache=True, parallel=True)
def replay(ids, period, check, mult, close, target, width, shares, sd, adv, lim, fix, last, phase, window, daily, market, fac, hit):
    """One row per book, laid out as guard52.FIELDS."""
    B, n = ids.shape
    T = close.shape[1]
    V = fac.shape[2]
    out = np.zeros((B, 6 + 4 * V + 3))
    for b in prange(B):
        h, prevp, prevh, q = np.zeros(n), np.full(n, np.nan), np.zeros(n), np.zeros(n)
        tick, prevt = np.full(n, -1), np.full(n, -1)
        opened, retry, sig, turn = np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_)
        row = np.zeros(out.shape[1])
        for t in range(T):
            for j in range(n):
                i = ids[b, j]
                price = close[i, t]
                alive = price == price and t <= last[i]
                final = alive and t >= fix[i]
                g = 0.0 if final else target[i, t]
                sig[j] = alive and (g == g)
                turn[j] = False
                q[j] = 0.0
                if not alive:
                    continue
                tick[j] += 1
                if prevt[j] >= 0:
                    row[3] += prevh[j] * (price - prevp[j])
                    row[2] += prevh[j] * prevp[j] * 0.02 / 252.0
                    d = prevh[j] - daily[i, prevt[j]]
                    if d != 0.0:
                        value = d * prevp[j]
                        change = price / prevp[j] - 1.0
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
                band = mult * width[i, t]
                if final:
                    q[j] = -h[j]
                elif not opened[j]:
                    q[j] = edge(h[j], g, 0.0, shares[i, t])
                else:
                    turn[j] = (tick[j] + phase[i] % period) % period == 0 or retry[j]
                    if turn[j]:
                        q[j] = edge(h[j], g, 0.0, shares[i, t])
                    elif check[t] and t < window and abs(g - h[j]) > band:
                        q[j] = edge(h[j], g, band, shares[i, t])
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
                prevp[j], prevh[j], prevt[j] = close[i, t], h[j], t
        row[8 + 4 * V] = np.abs(h).max()
        out[b] = row
    return out * N


def inputs(p, market, models, drift, m):
    """The cohort, the three check calendars and the arrays the replay takes after the band multiple."""
    z, premium, checks, c = shield53.inputs(p, market, models, drift, m)
    dow = z.p.dates[z.ii].dayofweek.to_numpy()
    calendars = {1: checks[0], 2: checks[1], 3: checks[0] | (dow == 1) | (dow == 3)}
    return z, calendars, (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[9], c[10], c[11], c[12], c[14], c[15], c[16], c[17])


def month(p, market, models, drift, m):
    """group -> (500, settings, fields) in CNY."""
    z, calendars, common = inputs(p, market, models, drift, m)
    return {g: np.stack([replay(z.books[g], PERIOD[g], calendars[days], band, *common) for days, band in SETTINGS.values()], axis=1) for g in GROUPS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, drift = setup()
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, drift, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
