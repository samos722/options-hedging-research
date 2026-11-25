# Measured effect of the 000998 adjustment-factor toggles: replay 2017-2023 cohorts with and without them.

import copy

import numpy as np
import pandas as pd

from replay24 import CANDIDATES, GROUPS, HERE, LIBRARY, annual, books, load, prepare, run

CODE = "000998"
TOGGLES = ["2018-08-23", "2018-08-28", "2020-01-02", "2021-01-07", "2023-06-01"]
MENU = {k: LIBRARY[k] for k in CANDIDATES}


def corrected(p):
    q = copy.copy(p)
    j = list(p.codes).index(CODE)
    factor = pd.Series(p.factor[:, j], index=p.dates).dropna()
    step = factor / factor.shift() - 1
    assert all(0.02 < abs(step[d]) < 0.03 for d in TOGGLES)
    adj = pd.Series(1.0, index=p.dates)
    for d in TOGGLES:
        adj[adj.index < d] *= 1 + step[d]
    a = adj.to_numpy()
    for name in ("close", "mid", "factor", "sd", "ret"):
        setattr(q, name, getattr(p, name).copy())
    q.close[:, j] *= a
    q.mid[:, j] *= a
    q.factor[:, j] *= a
    for d in TOGGLES:
        k = p.ret_dates.get_loc(pd.Timestamp(d))
        q.ret[k, j] = (1 + p.ret[k, j]) / (1 + step[d]) - 1
    px = pd.Series(q.close[:, j], index=p.dates).dropna()
    rr = np.log(px).diff()
    mixed = sum(w * rr.rolling(k).std() for k, w in ((20, 0.15), (60, 0.25), (120, 0.30), (250, 0.30)))
    sd = mixed.reindex(p.dates).ffill().shift().to_numpy()
    late = p.dates >= "2017-01-01"
    q.sd[late, j] = sd[late]
    left = pd.Series(q.factor[:, j], index=p.dates).dropna()
    assert (left / left.shift() - 1).min() > -1e-3
    return q, j


def main():
    p = load()
    q, j = corrected(p)
    stores = ({}, {})
    used = 0
    for m in p.starts:
        if not 201701 <= m <= 202312:
            continue
        for panel, store in zip((p, q), stores):
            z = prepare(panel, m)
            used += int(panel is p and j in z.valid)
            for g, a in books(z, run(z, MENU)).items():
                store.setdefault((g, m // 100), []).append(a)
    labels = list(MENU)
    a, b = annual(stores[0], labels), annual(stores[1], labels)
    f = a.merge(b, on=["group", "year", "rule"], suffixes=("", "_fixed"))
    f["gain_shift"] = f.gain_bp_fixed - f.gain_bp
    f["tail_shift"] = f.tail_gain_bp_fixed - f.tail_gain_bp
    f = f[f.rule != "daily"]
    f.to_csv(HERE / "impact_000998.csv", index=False, float_format="%.5f")
    print("cohort months that include the stock:", used)
    print("largest shift in gain vs daily, bp:", f.gain_shift.abs().max().round(4), "| in tail margin, bp:", f.tail_shift.abs().max().round(4))
    print("pass flags changed:", int((f.ok != f.ok_fixed).sum()), "of", len(f))
    print(f.reindex(f.tail_shift.abs().sort_values(ascending=False).index)[["group", "year", "rule", "tail_gain_bp", "tail_gain_bp_fixed", "gain_shift", "tail_shift"]].head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
