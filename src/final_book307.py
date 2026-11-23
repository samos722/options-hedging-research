# -*- coding: utf-8 -*-
"""第 307 步（研究日志"第 307 步登记"）：新备选贪心 G h₀×0.25 重查原来对 ×0.5 做过的检查。只跑 G，0.05 带用原来的结果。
模拟器、输入、抽法同第 294 / 296 / 297 / 298 / 304 步；输出到 p3/final_book307/（不覆盖 ×0.5 的文件）。2013–2015 年换行权价用 final_pre295 自己的 CLI（mult = 0.25）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book307 strike <K90|K110> <part>
    （同上）-m src.final_book307 cost <情景> <part|h1315>
    S219_CALL_T=<0.25|0.5> （同上）-m src.final_book307 tenor <M3|M6> <early|late>
    （同上）-m src.final_book307 pressure <late|h1315>
    （同上）-m src.final_book307 summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import final_book283d as D283
from . import final_core as FC
from .final_book283 import OUT as O283
from .final_wk257 import SCEN
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book307"
NB = 100
MULT = 0.25
FEE0 = FC.FEE_MULT
ETA0 = C.IMPACT_CAL["eta"]


def _sim(A, Z, perm, f, label):
    assert D283.W == 60 and D283.FRAC == 0.1
    h0 = json.load(open(O283 / "calib.json"))[str(NB)]
    w = A["window"].astype(str)
    wins = sorted(set(w))
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for wv in wins:
        idx = np.where(w == wv)[0][perm[wv][:, :NB]]
        P, Px, ntr = D283.simulate_cal(A, Z, idx, "G", h0 * MULT)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins))
    print(label, "G ×", MULT, round(float(np.mean(V)), 2), round(time.time() - t0), "s", flush=True)


def _perm(part, A):
    w = A["window"].astype(str)
    wins = sorted(set(w))
    if part == "h1315":
        from . import final_pre289 as P9
        return P9._perm(w, wins)
    from .final_hol253 import _perm as pm
    return pm(part, w, wins)


def strike(tg, part):
    A = dict(np.load(OUTD / "final_book294" / f"arr_{tg}_{part}.npz", allow_pickle=True))
    Z = dict(np.load(O283 / f"cal_{part}.npz"))
    _sim(A, Z, _perm(part, A), OUT / "strike" / f"book_{tg}_{part}_G.npz", f"strike {tg} {part}")


def cost(scen, part):
    kf, ki = SCEN[scen]
    FC.FEE_MULT = FEE0 * kf
    C.IMPACT_CAL["eta"] = ETA0 * ki
    d = OUTD / "final_book292" if part == "h1315" else O283
    A = dict(np.load(d / f"arr_{part}.npz", allow_pickle=True))
    Z = dict(np.load(d / f"cal_{part}.npz"))
    _sim(A, Z, _perm(part, A), OUT / "cost" / f"book_{scen}_{part}_G.npz", f"cost {scen} {part} fee× {FC.FEE_MULT} eta {C.IMPACT_CAL['eta']}")


def tenor(tag, part):
    from . import final_mat219 as M
    M.setup(tag)
    d = OUTD / "final_book296" / tag
    A = dict(np.load(d / f"arr_{part}.npz", allow_pickle=True))
    Z = dict(np.load(d / f"cal_{part}.npz"))
    _sim(A, Z, _perm(part, A), OUT / "tenor" / tag / f"book_{part}_G.npz", f"tenor {tag} {part}")


def pressure(part):
    from . import final_book304 as F4
    F4.MULT = MULT
    F4.OUT = OUT / "pressure"
    F4.run(part, "G")


def summary():
    okf = lambda a: (np.quantile(a, 0.05) >= -41.5) and (a.mean() >= 0)

    def stats(z, part):
        V, Vx = z["V"], z["Vx"]
        wins = [str(x) for x in z["wins"]]
        r = dict(mean=V.mean(), q05=np.quantile(V, 0.05), q05_x=np.quantile(Vx, 0.05), tr=z["Tr"].mean())
        if part in ("late", "h1315"):
            yr = np.array([2025 if x == "last1y" else int(x[:4]) for x in wins]); uy = np.unique(yr)
            rb = np.random.default_rng(2881 if part == "late" else 2891)
            r["p_batch"] = np.mean([okf(V[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)])
            r["p_year"] = np.mean([okf(V[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)])
            r["p_batch_x"] = np.mean([okf(Vx[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)])
            r["p_year_x"] = np.mean([okf(Vx[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)])
        return r

    rows = []
    for tg in ("K90", "K110"):
        for part in ("h1617", "early", "late"):
            f = OUT / "strike" / f"book_{tg}_{part}_G.npz"
            if f.exists():
                rows.append(dict(check="行权价", case=tg, part=part, **stats(np.load(f), part)))
        f = OUTD / "final_book292" / tg / f"book_100_G_{MULT:g}.npz"
        if f.exists():
            rows.append(dict(check="行权价", case=tg, part="h1315", **stats(np.load(f), "h1315")))
    for scen in SCEN:
        for part in ("h1315", "h1617", "early", "late"):
            f = OUT / "cost" / f"book_{scen}_{part}_G.npz"
            if f.exists():
                rows.append(dict(check="成本", case=scen, part=part, **stats(np.load(f), part)))
    for tag in ("M3", "M6"):
        for part in ("early", "late"):
            f = OUT / "tenor" / tag / f"book_{part}_G.npz"
            if f.exists():
                rows.append(dict(check="期限", case=tag, part=part, **stats(np.load(f), part)))
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(G.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "strike":
        strike(sys.argv[2], sys.argv[3])
    elif cmd == "cost":
        cost(sys.argv[2], sys.argv[3])
    elif cmd == "tenor":
        tenor(sys.argv[2], sys.argv[3])
    elif cmd == "pressure":
        pressure(sys.argv[2])
    else:
        summary()
