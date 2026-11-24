# -*- coding: utf-8 -*-
"""第 342 步（描述，研究日志"第 342 步登记"）：另一个会话第 328 步的"每 5 / 7 天错开调回 δ + 末日 0.05（不用 G）"放到第 341 步的留出股票上。
同第 328 步：final_book311.simulate，h = None（不跑 G），F311.H = 0.05，错开日子 = 第 311 步那套（种子 [9000, N, 起息月序号]）。50 只（≥ 70 份的起息月）、100 只（≥ 120 份的起息月），每月前 200 本。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book342 run <part> <nb> <N>
    同上 -m src.final_book342 summary
"""
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book311 as F311
from . import final_book315 as F315
from . import final_pre341 as P41
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book342"


def run(part, nb, n):
    nb, n = int(nb), int(n)
    F311.H = 0.05
    OUT.mkdir(parents=True, exist_ok=True)
    A, Z, w, wins, perm = P41.inputs(part, 120 if nb == 100 else 70)
    t0 = time.time()
    N = A["S"].shape[0]
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for j, wv in enumerate(wins):
        full = np.where(w == wv)[0][perm[wv][:, :nb]]
        idx = full[:F311.NBK]
        ph = np.random.default_rng([F311.SEED_PH, n, j]).integers(0, n, size=full.shape)[:F311.NBK]
        P, Px, ntr = F311.simulate(A, Z, idx, n=n, ph=ph, hb=True, h=None)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    np.savez_compressed(OUT / f"book_{part}_{nb}_N{n}.npz", V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins))
    print(part, nb, "N", n, round(float(np.mean(V)), 2), round(float(np.mean(Tr)), 1), round(time.time() - t0), "s", flush=True)


def summary():
    B = pd.read_csv(P41.OUT / "budget.csv").set_index("part").budget.to_dict()
    cv = F315._cvar
    rows = []
    for part in ("early", "late"):
        for nb in (100, 50):
            for n in (5, 7):
                f = OUT / f"book_{part}_{nb}_N{n}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                V, Vx = z["V"], z["Vx"]
                bud = B[part]
                r = dict(part=part, nb=nb, N=n, n_windows=V.shape[0], budget=bud, mean=V.mean(), cvar=cv(V.ravel()), mean_x=Vx.mean(), cvar_x=cv(Vx.ravel()), tr=z["Tr"].mean())
                r["ok"] = (r["mean"] >= 0) and (r["cvar"] >= -bud) and (r["mean_x"] >= 0) and (r["cvar_x"] >= -bud)
                if part == "late":
                    rb = np.random.default_rng(3080)
                    okf = lambda a: (a.mean() >= 0) and (cv(a) >= -bud)
                    r["p_batch"] = np.mean([okf(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel()) for _ in range(1000)])
                rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"run": lambda: run(*sys.argv[2:5]), "summary": summary}[cmd]()
