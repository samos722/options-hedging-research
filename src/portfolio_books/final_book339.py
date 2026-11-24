# -*- coding: utf-8 -*-
"""第 339 步（口径检查，研究日志"第 339 步登记"）：起息日涨停建不了仓时第二天接着建（final_book283d.PEND0 = True），0.05 带和 G h₀×0.25 重算，跟原口径（第 305 / 308 步存的前 200 本）配对比。100 只。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book339 run <part> <band|G0.25>
    同上 -m src.final_book339 summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book311 as F311
from . import final_book315 as F315
from .final_book283 import OUT as O283
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book339"
PARTS = ("h1617", "early", "late", "h1315")


def run(part, rule):
    D283.PEND0 = True
    OUT.mkdir(parents=True, exist_ok=True)
    h0 = json.load(open(O283 / "calib.json"))["100"]
    A, Z, w, wins, perm = B9._inputs(part)
    t0 = time.time()
    N = A["S"].shape[0]
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for wv in wins:
        idx = np.where(w == wv)[0][perm[wv][:, :100]][:F311.NBK]
        P, Px, ntr = D283.simulate_cal(A, Z, idx, "band") if rule == "band" else D283.simulate_cal(A, Z, idx, "G", h0 * 0.25)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    np.savez_compressed(OUT / f"book_{part}_{rule}.npz", V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins))
    print(part, rule, round(float(np.mean(V)), 2), round(time.time() - t0), "s", flush=True)


def summary():
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for part in PARTS:
        bk, _ = F311._books(part, 100)
        for rule, lab in (("band", "最后交易日 0.05 带（对照）"), ("G0.25", "G×0.25（对照）")):
            f = OUT / f"book_{part}_{rule}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            V0, Vx0 = bk[lab][1], bk[lab][2]
            V1, Vx1 = z["V"], z["Vx"]
            r = dict(part=part, rule=rule, budget=B[part], mean0=V0.mean(), mean1=V1.mean(), cv0=cv(V0.ravel()), cv1=cv(V1.ravel()), cvx0=cv(Vx0.ravel()), cvx1=cv(Vx1.ravel()))
            r["ok0"] = (r["mean0"] >= 0) and (r["cv0"] >= -B[part]) and (part == "h1617" or (Vx0.mean() >= 0 and r["cvx0"] >= -B[part]))
            r["ok1"] = (r["mean1"] >= 0) and (r["cv1"] >= -B[part]) and (part == "h1617" or (Vx1.mean() >= 0 and r["cvx1"] >= -B[part]))
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"run": lambda: run(*sys.argv[2:4]), "summary": summary}[cmd]()
