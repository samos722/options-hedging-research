# Stock gap P&L of two fixed per-stock rules against daily, split into market, book-common and stock-specific parts.

import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_stock_only_picks"))
import replay32  # noqa: E402  sets the corrected panel
from replay32 import MENU, MONTHS, N, arrays, load, one, prepare  # noqa: E402,F401
from replay30 import GROUPS, ROOT  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
SIDS = {"R20-500": "wedfri05", "R21-287": "A15W"}
RULES = np.array([MENU["daily"]] + [MENU[k] for k in SIDS.values()], dtype=float)
MARKET_EDGES = (0.01, 0.02, 0.04)
EXCESS_EDGES = (0.02, 0.05, 0.09)
# per book and rule, CNY; fin is the contribution of the financing difference to net
FIELDS = (["net", "cost", "fin", "stock", "market", "common", "specific"] + [f"market_{k}" for k in range(4)] + [f"excess_{k}" for k in range(4)]
          + ["mean_gap", "drift"])


def roster_market(p):
    """Equal-weight close-to-close return of every roster stock quoted on both days, aligned with p.dates."""
    c = p.close
    ok = np.isfinite(c[1:]) & np.isfinite(c[:-1])
    with np.errstate(invalid="ignore"):
        r = np.where(ok, c[1:] / c[:-1] - 1.0, 0.0)
    return np.r_[0.0, r.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)]


@njit(cache=True)
def level(x, a, b, c):
    x = abs(x)
    return 0 if x < a else (1 if x < b else (2 if x < c else 3))


@njit(cache=True, parallel=True)
def trace(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, rules, market):
    """Per stock: cash parts of every rule, the gap value carried into each day, the grid return, and the per-contract splits.

    split[..., 0] is the sum of gap x return; 1-4 the market part by |market return|; 5-8 the excess over the market by |excess|.
    """
    n, T = close.shape
    R = len(rules)
    cash = np.zeros((n, R, 5))
    gap = np.zeros((n, R - 1, T))
    ret = np.zeros((n, T))
    live = np.zeros((n, T))
    split = np.zeros((n, R - 1, 9))
    for i in prange(n):
        hold = np.zeros((R, T))
        for j in range(R):
            c, linear, impact, funding, stock, held = one(
                close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, rules[j], hold[j])
            cash[i, j, 0] = c * N if abs(held) < 1e-9 else np.nan
            cash[i, j, 1], cash[i, j, 2], cash[i, j, 3], cash[i, j, 4] = linear * N, impact * N, funding * N, stock * N
        prev = -1
        for t in range(last[i] + 1):
            px = close[i, t]
            if px != px:
                continue
            if prev >= 0:
                r = px / close[i, prev] - 1.0
                ret[i, t] = r
                if prev == t - 1:
                    live[i, t] = 1.0
                for j in range(1, R):
                    d = hold[j, prev] - hold[0, prev]
                    if d != 0.0:
                        g = d * close[i, prev] * N
                        total = 0.0
                        for s in range(prev + 1, t + 1):
                            gap[i, j - 1, s] = g
                            total += market[s]
                            split[i, j - 1, 1 + level(market[s], 0.01, 0.02, 0.04)] += g * market[s]
                        split[i, j - 1, 5 + level(r - total, 0.02, 0.05, 0.09)] += g * (r - total)
                        split[i, j - 1, 0] += g * r
            prev = t
    return cash, gap, ret, live, split


@njit(cache=True, parallel=True)
def fold(ids, gap, ret, live, market, window):
    """Per book: market part, basket part, mean net gap over the first `window` days and that mean times the market return over them."""
    B, n = ids.shape
    T = len(market)
    out = np.zeros((B, 4))
    for b in prange(B):
        net, total, count = np.zeros(T), np.zeros(T), np.zeros(T)
        for k in range(n):
            i = ids[b, k]
            for t in range(T):
                net[t] += gap[i, t]
                if live[i, t] > 0:
                    total[t] += ret[i, t]
                    count[t] += 1.0
        m = s = mean = drift = 0.0
        for t in range(1, T):
            basket = total[t] / count[t] if count[t] > 0 else market[t]
            m += net[t] * market[t]
            s += net[t] * basket
            if t <= window:
                mean += net[t]
                drift += market[t]
        out[b, 0], out[b, 1], out[b, 2], out[b, 3] = m, s, mean / window, mean / window * drift
    return out


def month(p, market, m):
    """group -> (500, rules, fields) and group_daily -> (500, 2) net and cost; also the largest per-contract identity gap."""
    z = prepare(p, m)
    mk = np.ascontiguousarray(market[z.ii])
    cash, gap, ret, live, split = trace(*arrays(z), RULES, mk)
    identity = np.abs(split[:, :, 0] - (cash[:, 1:, 4] - cash[:, :1, 4])).max()
    out = {}
    for g in GROUPS:
        ids = z.books[g]
        base = cash[ids, 0].sum(axis=1)
        rows = np.zeros((len(ids), len(RULES) - 1, len(FIELDS)))
        for j in range(1, len(RULES)):
            c = cash[ids, j].sum(axis=1)
            s = split[ids, j - 1].sum(axis=1)
            f = fold(ids, np.ascontiguousarray(gap[:, j - 1]), ret, live, mk, int(z.dt - z.start))
            rows[:, j - 1, 0] = c[:, 0]
            rows[:, j - 1, 1] = c[:, 1] + c[:, 2]
            rows[:, j - 1, 2] = base[:, 3] - c[:, 3]
            rows[:, j - 1, 3] = c[:, 4] - base[:, 4]
            rows[:, j - 1, 4] = f[:, 0]
            rows[:, j - 1, 5] = f[:, 1] - f[:, 0]
            rows[:, j - 1, 6] = s[:, 0] - f[:, 1]
            rows[:, j - 1, 7:15] = s[:, 1:9]
            rows[:, j - 1, 15:17] = f[:, 2:4]
        assert np.isfinite(rows).all() and np.isfinite(base).all()
        out[g] = rows
        out[g + "_daily"] = np.stack([base[:, 0], base[:, 1] + base[:, 2]], axis=1)
    return out, identity


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load()
    market = roster_market(p)
    worst = 0.0
    for m in MONTHS:
        out, identity = month(p, market, m)
        worst = max(worst, identity)
        np.savez(OUT / f"{m}.npz", **out)
        print(m, f"{identity:.2e}", flush=True)
    (HERE / "identity.txt").write_text(f"{worst:.3e}\n")


if __name__ == "__main__":
    main()
