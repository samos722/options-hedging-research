# -*- coding: utf-8 -*-
"""第 362 步（研究日志"第 362 步登记"；简化版 PDF 那个会话）：随机 100 每 10 天（原口径）、装备制造每 5 / 7 天和电子信息每 7 天（新口径）换第 331 步的成本 / 行权价 / 期限，只检验。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book362 run <kind> <case> <part> <cell>
    S219_CALL_T=<0.25|0.5> 同上（tenor）；同上 -m src.final_book362 tasks / summary
cell：r100E10（原口径）/ d4E5 / d4E7 / d3E7（新口径）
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
from . import final_book330 as F330
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book362"
CELLS = {"r100E10": ("随机 100", 10, 0), "d4E5": ("只有装备制造 50", 5, 1), "d4E7": ("只有装备制造 50", 7, 1), "d3E7": ("只有电子信息 50", 7, 1)}


def run(kind, case, part, cell):
    book, n, pend = CELLS[cell]
    OUT.mkdir(parents=True, exist_ok=True)
    F311.H = 0.05
    F330.H = 0.05
    F330.PEND0 = bool(pend)
    if kind == "cost":
        from .final_wk257 import SCEN
        case = {k.replace(" ", ""): k for k in SCEN}.get(case, case)
        kf, ki = SCEN[case]
        FC.FEE_MULT = F327.FEE0 * kf
        C.IMPACT_CAL["eta"] = F327.ETA0 * ki
    if book == "随机 100":
        A, Z, w, wins, perm = B9._inputs(part)
        A0 = A
        items = []
        for j, wv in enumerate(wins):
            full = np.where(w == wv)[0][perm[wv][:, :100]]
            items.append((full[:F311.NBK], F311._ph(n, j, full.shape)))
    else:
        A, Z, wins, P = F320.inputs(part)
        di = F320.DESIGNS.index(book)
        items = [(idx, np.random.default_rng([F320.SEED_PH, n, j, di]).integers(0, n, size=idx.shape)) for j, (wv, idx) in enumerate(P[book])]
    if kind in ("strike", "tenor"):
        A, Z = F327._scen_arrays(kind, case, part, A)
    Nn = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(Nn)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for idx, ph in items:
        if pend:
            Pr, Pxr, ntr = F330.simulate(A, Z, idx, np.full(idx.shape, n), ph, 1e9, 1)
        else:
            Pr, Pxr, ntr = F311.simulate(A, Z, idx, n=n, ph=ph, hb=True, h=None)
        V.append(((Pr - Pd[idx]) * 1e4).mean(1)); Vx.append(((Pxr - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / np.maximum(days[idx], 1) * 252).mean(1))
    bud = float(np.load(F327.O331 / kind / f"book_{case}_{part}.npz")["budget"])
    np.savez_compressed(OUT / f"{cell}_{kind}_{case.replace(' ', '')}_{part}.npz", V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins), budget=bud)
    print(cell, kind, case, part, "额度", round(bud, 2), "平均", round(float(np.mean(V)), 2), round(time.time() - t0), "s", flush=True)


def tasks():
    for cell in CELLS:
        for part in ("late", "h1315", "early", "h1617"):
            for c in F327.SCEN_COST:
                print("run", "cost", c.replace(" ", ""), part, cell)
            for c in ("K90", "K110"):
                print("run", "strike", c, part, cell)
        for part in ("late", "early"):
            for c, t in (("M3", 0.25), ("M6", 0.5)):
                print("TENOR", t, "run", "tenor", c, part, cell)


def summary():
    rows = []
    for f in sorted(OUT.glob("*.npz")):
        cell, kind, case, part = f.stem.split("_")
        z = np.load(f)
        V, Vx, B = z["V"], z["Vx"], float(z["budget"])
        v, vx = V.ravel(), Vx.ravel()
        q, qx = np.quantile(v, 0.05), np.quantile(vx, 0.05)
        r = dict(cell=cell, book=CELLS[cell][0], rule=f"每 {CELLS[cell][1]} 天 + 末日 0.05", 口径="新口径" if CELLS[cell][2] else "原口径", kind=kind, case=case, part=part,
                 budget=B, mean=v.mean(), cvar05=v[v <= q].mean(), mean_x=vx.mean(), cvar05_x=vx[vx <= qx].mean(), tr=z["Tr"].mean())
        r["ok"] = bool(r["mean"] >= 0 and r["cvar05"] >= -B)
        r["okx"] = bool(r["ok"] and (part == "h1617" or (r["mean_x"] >= 0 and r["cvar05_x"] >= -B)))
        if part == "late":
            rb = np.random.default_rng(3080)
            r["p_batch"] = float(np.mean([F327._ok(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel(), B) for _ in range(1000)]))
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary362.csv", index=False, encoding="utf-8-sig")
    v = S.groupby(["cell", "case"]).agg(okx_all=("okx", "all"), n=("okx", "size")).reset_index()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(v.pivot(index="case", columns="cell", values="okx_all").to_string())
    print(S[~S.okx][["cell", "case", "part", "budget", "mean", "cvar05", "cvar05_x"]].round(1).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(*sys.argv[2:6]), "tasks": tasks, "summary": summary}[sys.argv[1]]()
