# -*- coding: utf-8 -*-
"""第 352 步（研究日志"第 352 步登记"；简化版 PDF 那个会话）：单一行业 50 只的每 3 天 + 末日 0.05，四段，6 组错开日子 + 按起息月重抽（同第 324 步判定）。
模拟用 final_book322.run（N = 3，H = 0.05，k = 0～5），结果在 p3/final_book322/{part}_{di}_N3_H0.05[_k{k}].npz。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book352 tasks / summary
"""
import sys

import numpy as np
import pandas as pd

from . import final_book320 as F320
from . import final_book322 as F322
from . import final_book324 as F324

OUT = F320.OUTD / "final_book352"
DIS = (1, 2, 3, 4, 5)                      # 其他、材料化工、电子信息、装备制造、消费
KS = (0, 1, 2, 3, 4, 5)


def tasks():
    for k in KS:
        for di in DIS:
            for part in ("late", "h1315", "early", "h1617"):
                print("run", part, di, 3, 0.05, k)


def summary():
    rows = []
    for di in DIS:
        for k in KS:
            for part in F320.PARTS:
                f = F324._f322(part, di, 3, 0.05, k)
                if f.exists():
                    rows.append(dict(design=F320.DESIGNS[di], k=k, part=part, **F320._stats(np.load(f), part)))
    S = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "phases352.csv", index=False, encoding="utf-8-sig")
    out = []
    for des, g in S.groupby("design", sort=False):
        di = F320.DESIGNS.index(des)
        kk = g.groupby("k").agg(okx=("okx", "all"), n=("okx", "size"))
        r = dict(design=des, n_runs=len(g), n_okx6=int((kk.okx & (kk.n == 4)).sum()), all_okx=bool(g.okx.all()) and len(g) == 24)
        for part in F320.PARTS:
            gp, g0 = g[g.part == part], g[(g.part == part) & (g.k == 0)]
            for c in ("mean", "cvar05", "cvar05_x", "tr"):
                r[f"{c}_{part}"] = float(g0[c].iloc[0]) if len(g0) else np.nan
            r[f"cvar_min_{part}"] = gp.cvar05.min()
            r[f"cvarx_min_{part}"] = gp.cvar05_x.min()
            r[f"okx_k_{part}"] = int(gp.okx.sum())
        for part in ("late", "h1315"):
            f = F324._f322(part, di, 3, 0.05, 0)
            r[f"p_batch_{part}"], r[f"p_batch_both_{part}"] = F324._boot(np.load(f), part) if f.exists() else (np.nan, np.nan)
        r["done"] = bool(len(g) == 24)
        bf = (r["p_batch_late"] < 0.9) or (r["p_batch_h1315"] < 0.9)
        r["stable"] = bool(r["all_okx"] and not bf) if r["done"] else (False if bf else None)
        out.append(r)
    R = pd.DataFrame(out)
    R.to_csv(OUT / "summary352.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 80)
    print(R.round(2).T.to_string())


if __name__ == "__main__":
    {"tasks": tasks, "summary": summary}[sys.argv[1]]()
