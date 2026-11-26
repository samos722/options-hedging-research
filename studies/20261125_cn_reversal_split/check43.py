# Reconcile the split with the corrected caches and recompute the book-common and stock-specific parts with a direct loop.

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import split43  # noqa: E402
from split43 import FIELDS, GROUPS, MONTHS, N, OUT, RULES, SIDS, arrays, load, one, prepare, roster_market  # noqa: E402
from ledgers32 import ledger  # noqa: E402

SAMPLE = [201303, 201406, 201509, 201612, 201702, 201805, 201908, 202011, 202101, 202204, 202307, 202410, 202503]


def caches():
    """Largest gap in CNY between the saved per-book net and cost and the corrected caches."""
    rows = []
    for g in GROUPS:
        theirs = ledger(g, list(SIDS))
        mine = np.empty_like(theirs)
        for k, m in enumerate(MONTHS):
            with np.load(OUT / f"{m}.npz") as f:
                mine[k, :, 0] = f[g + "_daily"]
                mine[k, :, 1:] = f[g][:, :, :2]
        gap = np.abs(mine - theirs)
        rows.append(dict(group=g, books=gap.shape[0] * gap.shape[1], net_gap_cny=gap[..., 0].max(), cost_gap_cny=gap[..., 1].max()))
    return pd.DataFrame(rows)


def direct(a, market, ids):
    """(rules, 4): stock gap P&L, market, book-common and stock-specific parts of one book, looping over its stocks and days."""
    close, last = a[0], a[8]
    T = close.shape[1]
    basket = np.array(market, dtype=float)
    for t in range(1, T):
        moves = [close[i, t] / close[i, t - 1] - 1.0 for i in ids if t <= last[i] and math.isfinite(close[i, t]) and math.isfinite(close[i, t - 1])]
        if moves:
            basket[t] = sum(moves) / len(moves)
    out = np.zeros((len(RULES) - 1, 3))
    for i in ids:
        hold = np.zeros((len(RULES), T))
        for k, r in enumerate(RULES):
            one(close[i], a[1][i], a[2][i], a[3][i], a[4][i], a[5][i], a[6][i], a[7][i], a[8][i], a[9][i], a[10][i], a[11], a[12], r, hold[k])
        days = [t for t in range(last[i] + 1) if math.isfinite(close[i, t])]
        for u, t in zip(days[:-1], days[1:]):
            g = (hold[1:, u] - hold[0, u]) * close[i, u] * N
            out[:, 0] += g * (close[i, t] / close[i, u] - 1.0)
            out[:, 1] += g * market[u + 1 : t + 1].sum()
            out[:, 2] += g * basket[u + 1 : t + 1].sum()
    return np.stack([out[:, 0], out[:, 1], out[:, 2] - out[:, 1], out[:, 0] - out[:, 2]], axis=1)


def loops(books=20):
    p = load()
    market = roster_market(p)
    rows = []
    for m in SAMPLE:
        z = prepare(p, m)
        a, mk = arrays(z), market[z.ii]
        with np.load(OUT / f"{m}.npz") as f:
            saved = {g: f[g] for g in GROUPS}
        for g in GROUPS:
            worst = max(np.abs(direct(a, mk, z.books[g][b]) - saved[g][b, :, 3:7]).max() for b in range(books))
            rows.append(dict(month=m, group=g, books=books, gap_cny=worst))
        print(m, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    assert FIELDS[3:7] == ["stock", "market", "common", "specific"]
    c = caches()
    c.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print(c.to_string())
    d = loops()
    d.to_csv(HERE / "direct_check.csv", index=False, float_format="%.3e")
    print(d.groupby("group").gap_cny.max().to_string())
