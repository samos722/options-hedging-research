# -*- coding: utf-8 -*-
"""第 347 步（描述）：滚动账——连续 12 个起息月、每月取同序号的一本账，项目 d = 12 本账 d 的平均；每段逐月滑动起点。按新判定（尾部平均 + 每段额度）看项目的尾部。
只读已存的账（每个起息月前 200 本）。→ outputs/report_etf236/rolling347.csv
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/rolling347.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import final_book311 as F311
from src import final_book315 as F315
from src import final_book317 as F317
from src.p3 import OUTD

PARTS = ("h1617", "early", "late", "h1315")
L = 12


def rules(part):
    bk, _ = F311._books(part, 100)
    z = np.load(F317.OUT / f"book_{part}_100_b0.npz")
    out = {("100", "最后的规则"): (z["V"], z["Vx"]), ("100", "G h0×0.5 + 每 20 天 + 0.075"): bk["G×0.5 + E20 + 0.075"][1:3],
           ("100", "单独的 G h0×0.25"): bk["G×0.25（对照）"][1:3], ("100", "0.05 带"): bk["最后交易日 0.05 带（对照）"][1:3]}
    for lab, f in (("A 每 7 天 + 0.05", OUTD / "final_book328" / f"{part}_50_N7_H0.05_k0.npz"), ("B G h0×0.25 + 每 7 天", OUTD / "final_book318" / f"book_{part}_u7_m0.25.npz"),
                   ("C 每 5 天 + 0.05", OUTD / "final_book328" / f"{part}_50_N5_H0.05_k0.npz"), ("D 每 5 天清零分 2 天", OUTD / "final_book330" / f"book_{part}_50_u5_k2.npz")):
        if not f.exists() and lab.startswith("D"):
            f = OUTD / "final_book330" / f"book_{part}_50_u5_k2.npz"
        z = np.load(f)
        out[("50", lab)] = (z["V"][:, :200], z["Vx"][:, :200])
    return out


def programs(V):
    nb = V.shape[0]
    if nb < L:
        return np.zeros((0,))
    return np.concatenate([V[s:s + L].mean(0) for s in range(nb - L + 1)])


def main():
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for part in PARTS:
        for (nb, lab), (V, Vx) in rules(part).items():
            pv, pvx = programs(V), programs(Vx)
            rows.append(dict(part=part, nb=nb, rule=lab, budget=B[part], n_starts=V.shape[0] - L + 1,
                             book_mean=V.mean(), book_cv=cv(V.ravel()), book_cvx=cv(Vx.ravel()),
                             prog_mean=pv.mean(), prog_cv=cv(pv), prog_cvx=cv(pvx), prog_min=pv.min(),
                             prog_ok=(pv.mean() >= 0) and (cv(pv) >= -B[part]) and (part == "h1617" or cv(pvx) >= -B[part]),
                             book_ok=(V.mean() >= 0) and (cv(V.ravel()) >= -B[part]) and (part == "h1617" or cv(Vx.ravel()) >= -B[part])))
    S = pd.DataFrame(rows)
    S.to_csv(ROOT / "outputs" / "report_etf236" / "rolling347.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(S.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
