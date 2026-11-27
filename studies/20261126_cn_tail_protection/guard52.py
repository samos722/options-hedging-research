# Whole-book replay of each portfolio's own staggered Delta interval with eight tail-protection settings.

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_picks_factor"))
import books47  # noqa: E402  sets the corrected panel
from books47 import GROUPS, MONTHS, NAMES, ROOT, arrays, book_beta, edge, factor45, factors, holds, load, prepare, roster_market  # noqa: E402,F401
from replay32 import MENU, N  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
# quote days between scheduled rebalances, from study 51
PERIOD = dict(r50=9, r100=9, large=8, small=10, highvol=9, lowvol=11, C03=9, C08=7, C02=11, C04=11)
# setting -> weekend (0 none, 1 WW edge for every unscheduled stock, 2 variance-ranked Delta orders for up to half the book),
# net beta limit, limit-close rule, large-gap multiple of the WW width, market-state rule
SETTINGS = {"N": (0, False, False, 0.0, False), "W": (1, False, False, 0.0, False), "R": (2, False, False, 0.0, False), "B": (0, True, False, 0.0, False),
            "L": (0, False, True, 0.0, False), "G": (0, False, False, 2.0, False), "M": (0, False, False, 0.0, True), "WL": (1, False, True, 0.0, False)}
FIELDS = ["linear", "impact", "funding", "stock", "gap", "market"] + [f"registered_{k}" for k in NAMES] + [f"no_limit_{k}" for k in NAMES] + ["limit", "orders", "open"]


def market_state(market):
    """Per panel day: the 5-day roster return up to the previous close exceeds twice the 60-day daily volatility scaled to five days."""
    out = np.zeros(len(market), dtype=np.bool_)
    for d in range(60, len(market)):
        out[d] = abs(market[d - 5 : d].sum()) > 2.0 * market[d - 60 : d].std() * math.sqrt(5.0)
    return out


@njit(cache=True, parallel=True)
def replay(ids, period, stagger, action, weekend_mode, beta_on, beta, limit_rule, big, trend, close, target, width, shares, sd, adv, lim, mid, fix, last, phase, weekend,
           window, week_of, cov, daily, market, fac, hit):
    """One row per book: cost parts, the gap P&L against the daily path with its market, factor and limit-close parts, and the number of orders."""
    B, n = ids.shape
    T = close.shape[1]
    V = fac.shape[2]
    out = np.zeros((B, 6 + 4 * V + 3))
    for b in prange(B):
        h, lastq, lastg, prevp, prevh = np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, np.nan), np.zeros(n)
        q, goal, x, dx, proj, probe, gap = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        tick, prevt = np.full(n, -1), np.full(n, -1)
        opened, retry, sig, turn, final, stuck = (np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_),
                                                  np.zeros(n, np.bool_))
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
                            if hit[i, t]:
                                row[6 + 4 * V] += value * (move - market[t])
                if not sig[j]:
                    continue
                w = width[i, t]
                band = 0.0 if action == 0 else (0.05 if action == 1 else w)
                if final[j]:
                    q[j] = -h[j]
                elif not opened[j]:
                    q[j] = edge(h[j], g, 0.0, shares[i, t])
                else:
                    turn[j] = (tick[j] + (phase[i] % period if stagger else 0)) % period == 0 or retry[j]
                    if turn[j]:
                        q[j] = edge(h[j], g, band, shares[i, t])
                    elif limit_rule and stuck[j]:
                        q[j] = edge(h[j], g, 0.0, shares[i, t])
                    elif trend[t]:
                        q[j] = edge(h[j], g, 0.0, shares[i, t])
                    elif big > 0.0 and abs(g - h[j]) > big * w:
                        q[j] = edge(h[j], g, big * w, shares[i, t])
                    elif week and weekend_mode == 1:
                        q[j] = edge(h[j], g, w, shares[i, t])
                    elif week and weekend_mode == 2:
                        probe[j] = edge(h[j], g, band, shares[i, t])
            if week and weekend_mode == 2:
                wk = week_of[t]
                for j in range(n):
                    x[j] = (h[j] + q[j] - lastg[j]) * lastq[j]
                    dx[j] = probe[j] * lastq[j]
                for j in range(n):
                    total = 0.0
                    for k in range(n):
                        total += cov[wk, ids[b, j], ids[b, k]] * x[k]
                    proj[j] = total
                for _ in range(n // 2):
                    best, win = 0.0, -1
                    for j in range(n):
                        if dx[j] != 0.0:
                            score = -dx[j] * (2.0 * proj[j] + dx[j] * cov[wk, ids[b, j], ids[b, j]])
                            if score > best:
                                best, win = score, j
                    if win < 0:
                        break
                    q[win] = probe[win]
                    for j in range(n):
                        proj[j] += cov[wk, ids[b, j], ids[b, win]] * dx[win]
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
                    row[7 + 4 * V] += 1.0 / N
                prevp[j], prevh[j], prevt[j] = close[i, t], h[j], t
                stuck[j] = lim[i, t] != 0
        row[8 + 4 * V] = np.abs(h).max()
        out[b] = row
    return out * N


def inputs(p, market, models, state, m):
    """Everything the replay needs for one issue month."""
    z = prepare(p, m)
    a = arrays(z)
    close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend = a
    window = int(z.dt - z.start)
    days = np.flatnonzero(weekend[:window])
    week_of = np.full(len(weekend), -1)
    week_of[days] = np.arange(len(days))
    end = z.p.ret_dates.get_indexer(z.p.dates[z.ii[days]])
    hist = z.p.ret[(end[:, None] + np.arange(-60, 0))[:, :, None], z.valid].transpose(0, 2, 1)
    hist = hist - hist.mean(axis=2, keepdims=True)
    fac = np.ascontiguousarray(np.stack([(zz * lam[:, None, :])[z.ii][:, z.valid] for zz, lam, _ in models], axis=2).transpose(1, 0, 2, 3))
    common = (close, target, width, shares, sd, adv, lim, np.ascontiguousarray(z.mid), fix, last, phase, weekend, window, week_of, np.ascontiguousarray(hist @ hist.transpose(0, 2, 1)),
              holds(*a, np.array(MENU["daily"], dtype=float)), np.ascontiguousarray(market[z.ii]), fac, np.ascontiguousarray(models[1][2][z.ii][:, z.valid].T))
    return z, premium, np.ascontiguousarray(state[z.ii]), common


def run(z, ids, period, setting, state, common, stagger=True):
    weekend_mode, beta_on, limit_rule, big, use_state = setting
    weights = np.ascontiguousarray(book_beta(z.hist, ids)) if beta_on else np.zeros(ids.shape)
    return replay(ids, period, stagger, 0, weekend_mode, beta_on, weights, limit_rule, big, state if use_state else np.zeros_like(state), *common)


def month(p, market, models, state, m):
    """group -> (500, settings, fields) in CNY, group_daily -> (500, 4), group_premium -> (500,)."""
    z, premium, flags, common = inputs(p, market, models, state, m)
    out = {}
    for g in GROUPS:
        ids = z.books[g]
        out[g] = np.stack([run(z, ids, PERIOD[g], s, flags, common) for s in SETTINGS.values()], axis=1)
        out[g + "_daily"] = run(z, ids, 1, SETTINGS["N"], flags, common, stagger=False)[:, :4]
        out[g + "_premium"] = premium[ids].sum(axis=1) * N
    return out


def setup():
    p = load()
    market = roster_market(p)
    models = [factors(p, **factor45.VARIANTS[v]) for v in ("registered", "no_limit")]
    return p, market, models, market_state(market)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, state = setup()
    np.save(OUT / "market_state.npy", state)
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, state, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
