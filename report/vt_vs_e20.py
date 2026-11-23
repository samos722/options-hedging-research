# -*- coding: utf-8 -*-
"""第 343 步（描述）：按波动三档清零（最后的规则）vs 统一每 20 天（G h₀×0.5 + 每 20 天 + 0.075），所有已有的账配对比；差 = 波动三档 − 每 20 天。
按起息月重抽 2000 次算平均差、尾部平均差、去掉大行情的尾部平均差的 90% 区间。→ outputs/report_etf236/vt_vs_e20.csv
    S289_DATA_DIR=/Users/yrx/GitHub/my_repo/cms/data_ext S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/vt_vs_e20.py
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

cv = F315._cvar
P3 = OUTD
NAMES = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后", "h1315": "2013–2015"}


def pairs():
    out = []
    for part in ("h1617", "early", "late", "h1315"):
        bk, _ = F311._books(part, 100)
        a = np.load(F317.OUT / f"book_{part}_100_b0.npz")
        out.append((f"711 只前 200 本 · {NAMES[part]}", (a["V"], a["Vx"], a["Tr"]), bk["G×0.5 + E20 + 0.075"][1:4]))
    for part in ("h1617", "early", "late", "h1315"):
        a = np.load(F317.OUT / f"hold_{part}_100_final_200-500.npz"); b = np.load(F317.OUT / f"hold_{part}_100_E20_200-500.npz")
        out.append((f"711 只第 201～500 本 · {NAMES[part]}", (a["V"], a["Vx"], a["Tr"]), (b["V"], b["Vx"], b["Tr"])))
    for part in ("h1617", "early", "late", "h1315"):
        a = np.load(P3 / "final_book330" / f"pend0_{part}.npz"); b = np.load(P3 / "final_book330" / f"p340_{part}_100_u20_k1_pend1.npz")
        out.append((f"新口径（起息日涨停第二天接着建）· {NAMES[part]}", (a["V"], a["Vx"], a["Tr"]), (b["V"], b["Vx"], b["Tr"])))
    a = np.load(F317.OUT / "hold_h12_100_final_0-200.npz"); b = np.load(F317.OUT / "hold_h12_100_E20_0-200.npz")
    out.append(("2012 年起息（留出）", (a["V"], a["Vx"], a["Tr"]), (b["V"], b["Vx"], b["Tr"])))
    a = np.load(P3 / "final_book336" / "hold_h11_final100.npz"); b = np.load(P3 / "final_book336" / "hold_h11_E20_100.npz")
    out.append(("2011 年起息（留出）", (a["V"], a["Vx"], a["Tr"]), (b["V"], b["Vx"], b["Tr"])))
    for part in ("early", "late"):
        a = np.load(P3 / "final_book341" / f"book_{part}_final100.npz"); b = np.load(P3 / "final_book341" / f"book_{part}_E20_100.npz")
        out.append((f"留出股票 · {NAMES[part]}", (a["V"], a["Vx"], a["Tr"]), (b["V"], b["Vx"], b["Tr"])))
    return out


def main():
    rows = []
    for lab, (Va, Vxa, Tra), (Vb, Vxb, Trb) in pairs():
        assert Va.shape == Vb.shape, lab
        rng = np.random.default_rng(3430)
        nb = Va.shape[0]
        dm, dc, dcx = [], [], []
        for _ in range(2000):
            k = rng.integers(0, nb, size=nb)
            a, b, ax, bx = Va[k].ravel(), Vb[k].ravel(), Vxa[k].ravel(), Vxb[k].ravel()
            dm.append(a.mean() - b.mean()); dc.append(cv(a) - cv(b)); dcx.append(cv(ax) - cv(bx))
        q = lambda x: (np.quantile(x, 0.05), np.quantile(x, 0.95))
        r = dict(证据=lab, 起息月数=nb, 平均差=Va.mean() - Vb.mean(), 平均差_lo=q(dm)[0], 平均差_hi=q(dm)[1],
                 尾部差=cv(Va.ravel()) - cv(Vb.ravel()), 尾部差_lo=q(dc)[0], 尾部差_hi=q(dc)[1],
                 去掉大行情尾部差=cv(Vxa.ravel()) - cv(Vxb.ravel()), 去掉_lo=q(dcx)[0], 去掉_hi=q(dcx)[1],
                 尾部_波动三档=cv(Va.ravel()), 尾部_每20天=cv(Vb.ravel()), 次数差=Tra.mean() - Trb.mean())
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(ROOT / "outputs" / "report_etf236" / "vt_vs_e20.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(S.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
