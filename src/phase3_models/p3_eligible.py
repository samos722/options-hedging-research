"""第三阶段稳健性：只看"起息时是两融标的、不是 ST"的合约（个股场外期权的监管要求，中证协 104 号文第 17、18 条）。
不重跑，读 p3 的逐份合约结果，按同一套"比现任好"的标准评价（主口径）。

python -m src.p3_eligible <标签...>
"""
import glob
import sys

import numpy as np
import pandas as pd
from scipy import stats

from .config import DATA_DIR
from .p3 import OUTD, INCUMBENT, cvar
from . import limits


def eligible_table():
    lists = {}
    for f in sorted(glob.glob(str(DATA_DIR / "margin_underlying_sz" / "*.csv"))):
        d = pd.read_csv(f, dtype={"证券代码": str})
        lists[pd.Timestamp(f[-12:-4])] = set(d.loc[d["融资标的"] == "Y", "证券代码"])
    return lists


def start_of(w, kind):
    if w == "last1y":
        return pd.Timestamp("2025-10-30")
    y = int(w[:4])
    return pd.Timestamp(f"{y}-07-01") if kind == "7 月起息" or w.endswith("-07") else pd.Timestamp(f"{y}-01-01")


def main(tags):
    lists = eligible_table()
    keys = sorted(lists)
    st = limits.st_periods()
    d = pd.concat([pd.read_parquet(OUTD / f"{t}_contracts.parquet") for t in tags])
    d = d[d.scenario == "主口径"].drop_duplicates(["sample", "kind", "code", "window", "structure", "rule"])
    d = d[~((d["sample"] == "711") & (d.kind == "1 月起息") & d.window.isin(["2016", "2017"]))]
    key = d[["code", "window", "kind"]].drop_duplicates()
    def elig(c, w, k):
        t = start_of(w, k)
        kk = [x for x in keys if x >= t]
        in_list = c in lists[kk[0]] if kk else False
        p = st[st.code == c]
        is_st = bool(((p.start <= t) & (p.end > t)).any())
        return in_list and not is_st
    key["ok"] = [elig(c, w, k) for c, w, k in zip(key.code, key.window, key.kind)]
    d = d.merge(key, on=["code", "window", "kind"])
    d = d[d.ok]
    inc = pd.concat([d[(d.structure == s) & (d.rule == n)][["sample", "kind", "code", "window", "structure", "pnl", "err"]] for s, n in INCUMBENT.items()])
    d = d.merge(inc.rename(columns={"pnl": "pnl_inc", "err": "err_inc"}), on=["sample", "kind", "code", "window", "structure"])
    rows = []
    for (s, r, smp, kd), h in d.groupby(["structure", "rule", "sample", "kind"]):
        w = h.groupby("window").apply(lambda z: pd.Series(dict(vs=(z.pnl - z.pnl_inc).mean(), dp=z.dpnl.mean(), c5=cvar(z.pnl) - cvar(z.pnl_inc))))
        n = len(w)
        q = stats.t.ppf(0.975, n - 1)
        rows.append(dict(structure=s, rule=r, sample=smp, kind=kd, n_contracts=len(h), dpnl=w.dp.mean(), vs_inc=w.vs.mean(),
                         vs_lo=w.vs.mean() - q * w.vs.std(ddof=1) / np.sqrt(n), vs_pos=f"{int((w.vs > 1e-9).sum())}/{n}", d_cvar5_inc=w.c5.mean()))
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / f"eligible_{'_'.join(tags)}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
