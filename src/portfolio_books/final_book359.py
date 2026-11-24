# -*- coding: utf-8 -*-
"""第 359 步（研究日志"第 359 步登记"；简化版 PDF 那个会话）：单一行业 50 只（电子信息、装备制造）每 5、7 天 + 末日 0.05 按新口径（PEND0）重看"稳不稳"。
引擎同第 354 步（F330，k = 1，H = 0.05，G 阈值 1e9）；账、相位同第 322 / 324 步。两段：k = 0 + 重抽；重抽 ≥ 90% 的再补 k = 1～5。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book359 run <part> <di: 3|4> <N> <k> <pend 0|1>
    同上 -m src.final_book359 tasks1 / tasks2 / summary
"""
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book320 as F320
from . import final_book322 as F322
from . import final_book324 as F324
from . import final_book330 as F330
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book359"
CELLS = ((3, 5), (3, 7), (4, 5), (4, 7))


def _f(part, di, n, k):
    return OUT / f"{part}_{di}_N{n}_k{k}_p1.npz"


def run(part, di, n, k, pend):
    di, n, k, pend = int(di), int(n), int(k), bool(int(pend))
    F330.PEND0 = pend
    F330.H = 0.05
    OUT.mkdir(parents=True, exist_ok=True)
    A, Z, wins, P = F320.inputs(part)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for j, (wv, idx) in enumerate(P[F320.DESIGNS[di]]):
        assert wv == wins[j]
        ph = np.random.default_rng([F320.SEED_PH + k, n, j, di]).integers(0, n, size=idx.shape)
        Pr, Pxr, ntr = F330.simulate(A, Z, idx, np.full(idx.shape, n), ph, 1e9, 1)
        V.append(((Pr - Pd[idx]) * 1e4).mean(1)); Vx.append(((Pxr - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    V, Vx = np.array(V), np.array(Vx)
    np.savez_compressed(OUT / f"{part}_{di}_N{n}_k{k}_p{int(pend)}.npz", V=V, Vx=Vx, Tr=np.array(Tr), wins=np.array(wins))
    print(part, F320.DESIGNS[di], f"N{n}", f"k{k}", f"pend{int(pend)}", round(float(V.mean()), 2), round(time.time() - t0), "s", flush=True)
    if not pend:
        z = np.load(F324._f322(part, di, n, 0.05, k))
        print("自查 跟第 322 / 324 步逐本最大差（bp）", float(np.abs(V - z["V"]).max()), float(np.abs(Vx - z["Vx"]).max()), flush=True)


def tasks1():
    for di, n in CELLS:
        for part in ("h1315", "late", "early", "h1617"):
            print("run", part, di, n, 0, 1)


def _boot(di, n):
    return {part: F324._boot(np.load(_f(part, di, n, 0)), part) for part in ("late", "h1315")}


def tasks2():
    for di, n in CELLS:
        if not all(_f(p, di, n, 0).exists() for p in F320.PARTS):
            continue
        ok0 = all(F320._stats(np.load(_f(p, di, n, 0)), p)["okx"] for p in F320.PARTS)
        b = _boot(di, n)
        if ok0 and b["late"][0] >= 0.9 and b["h1315"][0] >= 0.9:
            for part in ("h1315", "late", "early", "h1617"):
                for k in (1, 2, 3, 4, 5):
                    print("run", part, di, n, k, 1)


def summary():
    rows = []
    for di, n in CELLS:
        g = []
        for k in range(6):
            for part in F320.PARTS:
                f = _f(part, di, n, k)
                if f.exists():
                    g.append(dict(k=k, part=part, **F320._stats(np.load(f), part)))
        if not g:
            continue
        G = pd.DataFrame(g)
        kk = G.groupby("k").agg(okx=("okx", "all"), n=("okx", "size"))
        b = _boot(di, n) if all(_f(p, di, n, 0).exists() for p in ("late", "h1315")) else {"late": (np.nan, np.nan), "h1315": (np.nan, np.nan)}
        r = dict(design=F320.DESIGNS[di], rule=f"每 {n} 天 + 末日 0.05", n_runs=len(G), n_k_done=int((kk.n == 4).sum()), n_okx=int((kk.okx & (kk.n == 4)).sum()),
                 p_batch_late=b["late"][0], p_batch_h1315=b["h1315"][0])
        g0 = G[G.k == 0]
        for part in F320.PARTS:
            t = g0[g0.part == part]
            if len(t):
                r[f"mean_{part}"], r[f"cvar_{part}"], r[f"cvarx_{part}"], r[f"okx_{part}"] = float(t["mean"].iloc[0]), float(t.cvar05.iloc[0]), float(t.cvar05_x.iloc[0]), bool(t.okx.iloc[0])
            gp = G[G.part == part]
            r[f"deep_{part}"] = float(np.minimum(gp.cvar05, gp.cvar05_x if part != "h1617" else gp.cvar05).min())
        bf = r["p_batch_late"] < 0.9 or r["p_batch_h1315"] < 0.9
        r["stable"] = "否" if (bf or r["n_okx"] < r["n_k_done"]) else ("是" if r["n_k_done"] == 6 and r["n_okx"] == 6 else "未完")
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"summary{OUT.name.replace('final_book', '')}.csv", index=False, encoding="utf-8-sig")      # 第 360 步复用时写 summary360.csv
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(R.round(3).T.to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(*sys.argv[2:7]), "tasks1": tasks1, "tasks2": tasks2, "summary": summary}[sys.argv[1]]()
