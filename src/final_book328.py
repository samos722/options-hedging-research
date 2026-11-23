# -*- coding: utf-8 -*-
"""第 328 步（研究日志"第 328 步登记"；简化版 PDF 那个会话）：随机 50 / 100 只（完整报告的账，每个起息月前 200 本）上每 5、7 天 + 末日 0.05，四段，6 组错开日子 + 按起息月重抽。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book328 run <part> <nb> <N> <H> <k>
    同上 -m src.final_book328 check            （N = 10、H = 0.075、k = 0 跟第 308 步的 "E10 + 0.075" 逐本比）
    同上 -m src.final_book328 tasks / summary
"""
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book311 as F311
from . import final_book320 as F320
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book328"
O308 = OUTD / "final_book308"
PARTS = ("h1315", "h1617", "early", "late")
NS = (5, 7)
NBS = (100, 50)
KS = (0, 1, 2, 3, 4, 5)
SEED_BOOT = 3240


def _f(part, nb, n, H, k):
    return OUT / f"{part}_{nb}_N{n}_H{H:g}_k{k}.npz"


def run(part, nb, n, H, k):
    nb, n, H, k = int(nb), int(n), float(H), int(k)
    F311.H = H
    OUT.mkdir(parents=True, exist_ok=True)
    A, Z, w, wins, perm = B9._inputs(part)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for j, wv in enumerate(wins):
        full = np.where(w == wv)[0][perm[wv][:, :nb]]
        idx = full[:F311.NBK]
        ph = F311._ph(n, j, full.shape) if k == 0 else np.random.default_rng([F311.SEED_PH + k, n, j]).integers(0, n, size=full.shape)[:F311.NBK]
        P, Px, ntr = F311.simulate(A, Z, idx, n=n, ph=ph, hb=True, h=None)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    np.savez_compressed(_f(part, nb, n, H, k), V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins))
    print(part, nb, f"每 {n} 天 + 末日 {H:g}", f"k{k}", round(float(np.mean(V)), 2), round(float(np.mean(Tr)), 1), round(time.time() - t0), "s", flush=True)
    return np.array(V), np.array(Vx)


def check():
    for part in ("h1617",):
        for nb in (50,):
            V, Vx = run(part, nb, 10, 0.075, 0)
            z = np.load(O308 / f"book_{part}_{nb}.npz")
            ref, refx = z["V|E10 + 0.075"][:, :F311.NBK], z["Vx|E10 + 0.075"][:, :F311.NBK]
            print("自查", part, nb, "跟第 308 步 E10 + 0.075 逐本最大差（bp）", float(np.abs(V - ref).max()), float(np.abs(Vx - refx).max()), flush=True)


def tasks():
    for nb in NBS[::-1]:                     # 先 50 只（更可能不稳）
        for n in NS:
            for part in ("h1315", "late", "early", "h1617"):
                for k in KS:
                    print("run", part, nb, n, 0.05, k)


def _ok(A, B):
    q = np.quantile(A, 0.05)
    return A.mean() >= 0 and A[A <= q].mean() >= -B


def _boot(z, part):
    per = np.array(z["V"])
    perx = np.array(z["Vx"])
    rb = np.random.default_rng(SEED_BOOT)
    B = F320.BUDGET[part]
    a, b = [], []
    for _ in range(1000):
        ii = rb.integers(0, per.shape[0], size=per.shape[0])
        o = _ok(per[ii].ravel(), B)
        a.append(o)
        b.append(o and _ok(perx[ii].ravel(), B))
    return float(np.mean(a)), float(np.mean(b))


def summary():
    rows = []
    for nb in NBS:
        for n in NS:
            for k in KS:
                for part in PARTS:
                    f = _f(part, nb, n, 0.05, k)
                    if f.exists():
                        rows.append(dict(nb=nb, rule=f"每 {n} 天 + 末日 0.05", k=k, part=part, **F320._stats(np.load(f), part)))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "phases328.csv", index=False, encoding="utf-8-sig")
    out = []
    for (nb, rule), g in S.groupby(["nb", "rule"], sort=False):
        kk = g.groupby("k").agg(okx=("okx", "all"), n=("okx", "size"))
        r = dict(nb=nb, rule=rule, n_runs=len(g), n_okx6=int((kk.okx & (kk.n == 4)).sum()), all_okx=bool(g.okx.all()) and len(g) == 24)
        for part in PARTS:
            gp = g[g.part == part]
            g0 = gp[gp.k == 0]
            for c in ("mean", "cvar05", "cvar05_x", "tr", "sd"):
                r[f"{c}_{part}"] = float(g0[c].iloc[0]) if len(g0) else np.nan
            r[f"cvar_min_{part}"] = gp.cvar05.min()
            r[f"cvarx_min_{part}"] = gp.cvar05_x.min()
            r[f"okx_k_{part}"] = int(gp.okx.sum())
        n_ = int(rule.split()[1])
        for part in ("late", "h1315"):
            f = _f(part, nb, n_, 0.05, 0)
            r[f"p_batch_{part}"], r[f"p_batch_both_{part}"] = _boot(np.load(f), part) if f.exists() else (np.nan, np.nan)
        r["done"] = bool(len(g) == 24)
        bf = (r["p_batch_late"] < 0.9) or (r["p_batch_h1315"] < 0.9)
        r["stable"] = bool(r["all_okx"] and not bf) if r["done"] else (False if bf else None)
        out.append(r)
    R = pd.DataFrame(out)
    R.to_csv(OUT / "summary328.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 80)
    print(R.round(2).T.to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(*sys.argv[2:7]), "check": check, "tasks": tasks, "summary": summary}[sys.argv[1]]()
