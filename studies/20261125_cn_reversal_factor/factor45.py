# Reversal factors built on the roster, and the holdings-based attribution of the stock gap P&L of study 43 to them.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_reversal_split"))
import split43  # noqa: E402,F401  sets the corrected panel
from split43 import GROUPS, MONTHS, ROOT, RULES, SIDS, arrays, load, prepare, roster_market, trace  # noqa: E402,F401

OUT = ROOT / "outputs" / HERE.name
# signal k for the return of day s: price[s - 1 - a] / price[s - 1 - b] - 1
WINDOWS = ((0, 1), (1, 5), (5, 10), (10, 20))
NAMES = ["lag1", "lag2_5", "lag6_10", "lag11_20"]
BACK = 25
# "registered" is the protocol. The other two were added after its results were seen and are reported as such.
VARIANTS = {"registered": dict(source="close", skip_limit=False), "no_limit": dict(source="close", skip_limit=True), "half_past_two": dict(source="mid", skip_limit=False)}
FIELDS = ["stock", "market"] + NAMES + ["x_" + k for k in NAMES] + ["limit"]


def prices(p, source):
    """Prices forward-filled through suspensions, with BACK earlier rows; closes rebuild those rows from the return history."""
    ext = np.full((BACK + len(p.dates), p.close.shape[1]), np.nan)
    ext[BACK:] = getattr(p, source)
    if source == "close":
        first = p.ret_dates.get_loc(p.dates[0])
        for q in range(BACK - 1, -1, -1):
            ext[q] = ext[q + 1] / (1.0 + p.ret[first - BACK + q + 1])
    return pd.DataFrame(ext).ffill().to_numpy()


def factors(p, source="close", skip_limit=False):
    """z (days, stocks, 4): signals for each day's return, zero outside the cross-section; lam (days, 4): factor returns; hit: left out for a limit close."""
    c = p.close
    filled = prices(p, source)
    days, n = c.shape
    z, lam, hit = np.zeros((days, n, len(WINDOWS))), np.zeros((days, len(WINDOWS))), np.zeros((days, n), dtype=bool)
    with np.errstate(invalid="ignore"):
        for s in range(1, days):
            e = BACK + s
            sig = np.stack([filled[e - 1 - a] / filled[e - 1 - b] - 1.0 for a, b in WINDOWS], axis=1)
            ok = np.isfinite(c[s]) & np.isfinite(c[s - 1]) & np.isfinite(sig).all(axis=1)
            if skip_limit:
                hit[s] = ok & (p.limit[s - 1] != 0)
                ok &= ~hit[s]
            if ok.sum() < 50:
                continue
            x = sig[ok]
            sd = x.std(axis=0)
            # a signal with no dispersion (no 14:30 quote on the two circuit-breaker days of 2016) is dropped for that day
            x = -np.clip((x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0), -3.0, 3.0) * (sd > 0)
            r = c[s, ok] / c[s - 1, ok] - 1.0
            lam[s] = np.linalg.lstsq(x, r - r.mean(), rcond=None)[0]
            z[s, ok] = x
    assert np.isfinite(z).all() and np.isfinite(lam).all()
    return z, lam, hit


def month(p, market, models, m):
    """group -> (500, rules, variants, fields) in CNY: stock gap P&L, market part, factor parts, exposures summed over days, limit-close part."""
    c = prepare(p, m)
    mk = np.ascontiguousarray(market[c.ii])
    cash, gap, ret, live, split = trace(*arrays(c), RULES, mk)
    rows = []
    for z, lam, hit in models:
        signal = np.ascontiguousarray(z[c.ii][:, c.valid].transpose(1, 0, 2))
        out = hit[c.ii][:, c.valid].T * (ret - mk[None, :])
        rows.append(np.concatenate([split[:, :, :1], split[:, :, 1:5].sum(axis=2, keepdims=True), np.einsum("ijs,isk,sk->ijk", gap, signal, lam[c.ii]),
                                    np.einsum("ijs,isk->ijk", gap, signal), np.einsum("ijs,is->ij", gap, out)[:, :, None]], axis=2))
    rows = np.stack(rows, axis=2)
    return {g: rows[c.books[g]].sum(axis=1) for g in GROUPS}, int(c.dt - c.start)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load()
    market = roster_market(p)
    models = [factors(p, **v) for v in VARIANTS.values()]
    for name, (z, lam, hit) in zip(VARIANTS, models):
        t = pd.DataFrame(lam, index=p.dates, columns=NAMES).rename_axis("date")
        t["stocks"] = (z != 0).any(axis=2).sum(axis=1)
        t["left_out"] = hit.sum(axis=1)
        t.to_csv(HERE / f"factor_returns_{name}.csv", float_format="%.8f")
    windows = {}
    for m in MONTHS:
        out, windows[m] = month(p, market, models, m)
        np.savez(OUT / f"{m}.npz", **out)
        print(m, flush=True)
    pd.Series(windows).rename_axis("month").rename("days").to_csv(HERE / "windows.csv")


if __name__ == "__main__":
    main()
