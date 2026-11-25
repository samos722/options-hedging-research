"""Registered tests T1 (weekday and width neighbours), T2 (mid-month issuance), T3 (shuffled day order)."""

import sys

import numpy as np
import pandas as pd

from replay24 import CANDIDATES, GROUPS, HERE, LIBRARY, NEIGHBOURS, annual, books, load, prepare, run, summary

MENU = {k: LIBRARY[k] for k in CANDIDATES}


def collect(store, z, cash, m):
    for g, a in books(z, cash).items():
        assert np.isfinite(a).all(), (m, g)
        store.setdefault((g, m // 100), []).append(a)


def finish(store, labels, name):
    f = annual(store, labels)
    f.to_csv(HERE / f"{name}_annual.csv", index=False, float_format="%.5f")
    s = summary(f)
    s.to_csv(HERE / f"{name}_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(name, "\n", s.round(1).to_string(index=False), flush=True)


def neighbours(p):
    store = {}
    for m in p.starts:
        if m != 201601:
            z = prepare(p, m)
            collect(store, z, run(z, NEIGHBOURS), m)
    finish(store, list(NEIGHBOURS), "t1")


def midmonth(p):
    first = dict(p.starts)
    skipped, store, moved = [], {}, {}
    months = p.dates.year * 100 + p.dates.month
    for m, i in first.items():
        if i + 10 < len(p.dates) and months[i + 10] == m:
            moved[m] = i + 10
        else:
            skipped.append((m, "fewer than 11 sessions"))
    p.starts = moved
    for m in moved:
        try:
            z = prepare(p, m)
        except (ValueError, KeyError) as e:
            skipped.append((m, str(e)[:80]))
            continue
        if not np.isfinite(z.delta[:, 0]).all():
            skipped.append((m, "no 14:30 price"))
            continue
        collect(store, z, run(z, MENU), m)
    p.starts = first
    pd.DataFrame(skipped, columns=["month", "reason"]).to_csv(HERE / "t2_skipped.csv", index=False)
    print("T2 months", len(moved) - len([s for s in skipped if s[0] in moved]), "skipped", skipped, flush=True)
    finish(store, list(MENU), "t2")


def shuffled(z, rng):
    close, mid, lim = z.close, z.mid, z.tape("limit")
    n, T = close.shape
    D = z.dt - z.start
    quoted = np.isfinite(close)
    filled = pd.DataFrame(close).T.ffill().T.to_numpy()
    before = np.column_stack([np.full(n, np.nan), filled[:, :-1]])
    ratio = np.where(quoted, close / before, 1.0)
    inside = mid / before
    order = np.arange(T)
    order[1:D] = 1 + rng.permutation(D - 1)
    ratio, inside, quoted2, lim2 = ratio[:, order], inside[:, order], quoted[:, order], lim[:, order]
    ratio[:, 0] = 1.0
    level = close[:, :1] * np.cumprod(ratio, axis=1)
    prior = np.column_stack([np.full(n, np.nan), level[:, :-1]])
    close2 = np.where(quoted2, level, np.nan)
    mid2 = inside * prior
    close2[:, 0], mid2[:, 0] = close[:, 0], mid[:, 0]
    tail = np.isfinite(close[:, D:])
    assert np.allclose(close2[:, D:][tail], close[:, D:][tail], rtol=1e-9), "terminal prices changed"
    # Share conversion stays in its calendar position; fill the days on which the stock had no quote.
    shares = pd.DataFrame(z.units).T.ffill().bfill().T.to_numpy()
    return np.ascontiguousarray(close2), np.ascontiguousarray(mid2), np.ascontiguousarray(lim2), np.ascontiguousarray(shares)


def shuffle(p, seeds=3):
    stores = [dict() for _ in range(seeds)]
    for m in p.starts:
        if m == 201601:
            continue
        z = prepare(p, m)
        for s in range(seeds):
            collect(stores[s], z, run(z, MENU, *shuffled(z, np.random.default_rng([2461, s, m]))), m)
    frames = []
    for s, store in enumerate(stores):
        frames.append(annual(store, list(MENU)).assign(seed=s))
    f = pd.concat(frames)
    f.to_csv(HERE / "t3_annual.csv", index=False, float_format="%.5f")
    out = pd.concat([summary(v).assign(seed=s) for s, v in f.groupby("seed")])
    out.to_csv(HERE / "t3_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print("t3\n", out.round(1).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = load()
    for name in sys.argv[1:] or ["t1", "t2", "t3"]:
        dict(t1=neighbours, t2=midmonth, t3=shuffle)[name](p)
