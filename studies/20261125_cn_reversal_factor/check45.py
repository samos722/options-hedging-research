# Reconcile with study 43, rebuild the factors with a second implementation, and recompute sample books with a direct loop.

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from factor45 import FIELDS, GROUPS, MONTHS, NAMES, OUT, ROOT, RULES, VARIANTS, arrays, factors, load, prepare, roster_market  # noqa: E402
from split43 import N, one  # noqa: E402

SPLIT = ROOT / "outputs" / "20261125_cn_reversal_split"
SAMPLE = [201303, 201406, 201509, 201612, 201702, 201805, 201908, 202011, 202101, 202204, 202307, 202410, 202503]
LAGS = {"lag1": (0, 1), "lag2_5": (1, 5), "lag6_10": (5, 10), "lag11_20": (10, 20)}


def earlier():
    """Largest gap in CNY between this study's stock gap P&L and market part and the ones saved by study 43."""
    rows = []
    for g in GROUPS:
        worst = np.zeros(2)
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as f, np.load(SPLIT / f"{m}.npz") as h:
                for k in range(len(VARIANTS)):
                    worst = np.maximum(worst, np.abs(f[g][:, :, k, :2] - h[g][:, :, 3:5]).max(axis=(0, 1)))
        rows.append(dict(group=g, books=500 * len(MONTHS), stock_gap_cny=worst[0], market_gap_cny=worst[1]))
    return pd.DataFrame(rows)


def second(p, source, skip_limit):
    """The same factors written with pandas frames and normal equations, one signal table at a time."""
    close = pd.DataFrame(p.close, index=p.dates)
    if source == "close":
        back = pd.DataFrame(p.ret, index=p.ret_dates).loc[: p.dates[0]].iloc[-26:]
        level = [close.iloc[0]]
        for d in back.index[:0:-1]:
            level.append(level[-1] / (1.0 + back.loc[d]))
        early = pd.DataFrame(level[:0:-1], index=back.index[:-1])
        price = pd.concat([early, close]).ffill()
    else:
        price = pd.DataFrame(p.mid, index=p.dates).ffill()
    known = price.shift(1)
    signal = {k: (known.shift(a) / known.shift(b) - 1.0).reindex(p.dates) for k, (a, b) in LAGS.items()}
    move = close / close.shift(1) - 1.0
    ok = move.notna() & np.logical_and.reduce([signal[k].notna() for k in LAGS])
    at_limit = pd.DataFrame(p.limit, index=p.dates).shift(1) != 0
    hit = ok & at_limit if skip_limit else ok & False
    ok &= ~hit
    z, lam = np.zeros((len(p.dates), close.shape[1], len(LAGS))), np.zeros((len(p.dates), len(LAGS)))
    for s in range(1, len(p.dates)):
        cols = np.flatnonzero(ok.iloc[s].to_numpy())
        if len(cols) < 50:
            continue
        table = pd.DataFrame({k: signal[k].iloc[s, cols] for k in LAGS})
        spread = table.std(ddof=0)
        scored = -((table - table.mean()) / spread.where(spread > 0, 1.0)).clip(-3.0, 3.0) * (spread > 0)
        y = move.iloc[s, cols]
        x = scored.to_numpy()
        lam[s] = np.linalg.pinv(x.T @ x) @ x.T @ (y - y.mean()).to_numpy()
        z[s, cols] = x
    return z, lam, hit.to_numpy()


def direct(c, a, market, model, ids):
    """(rules, 5): the four factor parts and the limit-close part of one book, looping over its stocks and days."""
    z, lam, hit = model
    close, last = a[0], a[8]
    out = np.zeros((len(RULES) - 1, len(NAMES) + 1))
    for i in ids:
        col = c.valid[i]
        hold = np.zeros((len(RULES), close.shape[1]))
        for k, r in enumerate(RULES):
            one(close[i], a[1][i], a[2][i], a[3][i], a[4][i], a[5][i], a[6][i], a[7][i], a[8][i], a[9][i], a[10][i], a[11], a[12], r, hold[k])
        days = [t for t in range(last[i] + 1) if math.isfinite(close[i, t])]
        for u, t in zip(days[:-1], days[1:]):
            if t != u + 1:
                continue
            s = c.ii[t]
            g = (hold[1:, u] - hold[0, u]) * close[i, u] * N
            out[:, :4] += g[:, None] * (z[s, col] * lam[s])[None, :]
            if hit[s, col]:
                out[:, 4] += g * (close[i, t] / close[i, u] - 1.0 - market[s])
    return out


def main():
    assert FIELDS[2:6] == NAMES and FIELDS[10] == "limit"
    e = earlier()
    e.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print(e.to_string())
    p = load()
    market = roster_market(p)
    models, rows = [], []
    for name, v in VARIANTS.items():
        mine, other = factors(p, **v), second(p, **v)
        rows.append(dict(variant=name, signal_gap=np.abs(mine[0] - other[0]).max(), return_gap=np.abs(mine[1] - other[1]).max(), left_out_differs=int((mine[2] != other[2]).sum())))
        models.append(other)
    pd.DataFrame(rows).to_csv(HERE / "factor_check.csv", index=False, float_format="%.3e")
    print(pd.DataFrame(rows).to_string())
    rows = []
    for m in SAMPLE:
        c = prepare(p, m)
        a = arrays(c)
        with np.load(OUT / f"{m}.npz") as f:
            saved = {g: f[g] for g in GROUPS}
        for g in GROUPS:
            worst = 0.0
            for b in range(5):
                for k, model in enumerate(models):
                    mine = direct(c, a, market, model, c.books[g][b])
                    worst = max(worst, np.abs(mine[:, :4] - saved[g][b, :, k, 2:6]).max(), np.abs(mine[:, 4] - saved[g][b, :, k, 10]).max())
            rows.append(dict(month=m, group=g, books=5, gap_cny=worst))
        print(m, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "direct_check.csv", index=False, float_format="%.3e")
    print(d.groupby("group").gap_cny.max().to_string())


if __name__ == "__main__":
    main()
