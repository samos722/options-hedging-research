# -*- coding: utf-8 -*-
"""第 329 步（研究日志"第 329 步登记"；简化版 PDF 那个会话）：随机 50 / 100 只上每 5、7 天 + 末日 0.05，换第 331 步的成本 / 行权价 / 期限情景，只检验。
账、相位同第 328 步（k = 0）；额度用第 331 步存的那个情景、那一段的额度；期限数组用 final_book327._align 重排。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book329 run <kind> <case> <part> <nb> <N>
    S219_CALL_T=<0.25|0.5> 同上（tenor）
    同上 -m src.final_book329 tasks / summary
"""
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import final_core as FC
from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book311 as F311
from . import final_book320 as F320
from . import final_book327 as F327
from . import final_book328 as F328
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book329"


def run(kind, case, part, nb, n):
    nb, n = int(nb), int(n)
    OUT.mkdir(parents=True, exist_ok=True)
    F311.H = 0.05
    if kind == "cost":
        from .final_wk257 import SCEN
        case = {k.replace(" ", ""): k for k in SCEN}.get(case, case)
        kf, ki = SCEN[case]
        FC.FEE_MULT = F327.FEE0 * kf
        C.IMPACT_CAL["eta"] = F327.ETA0 * ki
    A, Z, w, wins, perm = B9._inputs(part)
    if kind in ("strike", "tenor"):
        A, Z = F327._scen_arrays(kind, case, part, A)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for j, wv in enumerate(wins):
        full = np.where(w == wv)[0][perm[wv][:, :nb]]
        idx = full[:F311.NBK]
        P, Px, ntr = F311.simulate(A, Z, idx, n=n, ph=F311._ph(n, j, full.shape), hb=True, h=None)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / np.maximum(days[idx], 1) * 252).mean(1))
    bud = float(np.load(F327.O331 / kind / f"book_{case}_{part}.npz")["budget"]) if kind != "base" else F320.BUDGET[part]
    np.savez_compressed(OUT / f"{kind}_{case.replace(' ', '')}_{part}_{nb}_N{n}.npz", V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins), budget=bud)
    print(kind, case, part, nb, f"N{n}", "额度", round(bud, 2), "平均", round(float(np.mean(V)), 2), round(time.time() - t0), "s", flush=True)
    if kind == "base":
        z = np.load(F328._f(part, nb, n, 0.05, 0))
        print("自查 跟第 328 步逐本最大差（bp）", float(np.abs(np.array(V) - z["V"]).max()), float(np.abs(np.array(Vx) - z["Vx"]).max()), flush=True)


def tasks():
    for nb in (50, 100):
        for n in (5, 7):
            for part in ("late", "h1315", "early", "h1617"):
                for c in F327.SCEN_COST:
                    print("run", "cost", c.replace(" ", ""), part, nb, n)
                for c in ("K90", "K110"):
                    print("run", "strike", c, part, nb, n)
            for part in ("late", "early"):
                for c, t in (("M3", 0.25), ("M6", 0.5)):
                    print("TENOR", t, "run", "tenor", c, part, nb, n)


def summary():
    rows = []
    for f in sorted(OUT.glob("*.npz")):
        kind, case, part, nb, nn = f.stem.split("_")
        z = np.load(f)
        V, Vx, B = z["V"], z["Vx"], float(z["budget"])
        v, vx = V.ravel(), Vx.ravel()
        q, qx = np.quantile(v, 0.05), np.quantile(vx, 0.05)
        r = dict(kind=kind, case=case, part=part, nb=int(nb), rule=f"每 {nn[1:]} 天 + 末日 0.05", budget=B, mean=v.mean(), cvar05=v[v <= q].mean(),
                 mean_x=vx.mean(), cvar05_x=vx[vx <= qx].mean(), sd=v.std(), tr=z["Tr"].mean())
        r["ok"] = bool(r["mean"] >= 0 and r["cvar05"] >= -B)
        r["okx"] = bool(r["ok"] and (part == "h1617" or (r["mean_x"] >= 0 and r["cvar05_x"] >= -B)))
        if part == "late":
            rb = np.random.default_rng(3080)
            r["p_batch"] = float(np.mean([F327._ok(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel(), B) for _ in range(1000)]))
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary329.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"run": lambda: run(*sys.argv[2:7]), "tasks": tasks, "summary": summary}[cmd]()
