# -*- coding: utf-8 -*-
"""第 327 步（研究日志"第 327 步登记"；简化版 PDF 那个会话）：6 类各 10 只上的每 5、7 天 + 末日 0.05，换第 331 步的成本 / 行权价 / 期限情景，只检验。
账、错开日子同第 322 步（k = 0）；额度用第 331 步存的那个情景、那一段的额度。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book327 run cost <情景> <part> <N>
    同上 run strike <K90|K110> <part> <N>
    S219_CALL_T=<0.25|0.5> 同上 run tenor <M3|M6> <early|late> <N>
    同上 run base 主口径 <part> <N>          （自查：跟第 322 步逐本比）
    同上 -m src.final_book327 summary
"""
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import final_core as FC
from . import final_book283d as D283
from . import final_book311 as F311
from . import final_book320 as F320
from . import final_book322 as F322
from .final_book283 import OUT as O283
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book327"
O331 = OUTD / "final_book331"
FEE0 = FC.FEE_MULT
ETA0 = C.IMPACT_CAL["eta"]
DI = 0                                                                     # 6 类各 10
NS = (5, 7)
SCEN_COST = ("手续费 × 0.5", "手续费 × 1.5", "不算冲击", "冲击 × 2", "都 × 0.5")


def _align(A, Z, A0, L=30):
    """把期限数组的合约重排成主口径的顺序：键 =（起息月，前 L 天存活日的股价，保留 6 位小数），要求两边都唯一、一一对应。"""
    def keys(X):
        S = np.where(X["mask"][:, :L] > 0, X["S"][:, :L], np.nan)
        return [(wv,) + tuple(np.round(r, 6)) for wv, r in zip(X["window"].astype(str), np.nan_to_num(S, nan=-1))]
    k0, k1 = keys(A0), keys(A)
    d0 = {k: i for i, k in enumerate(k0)}
    assert len(d0) == len(k0) and len(set(k1)) == len(k1), "键不唯一"
    mp = np.array([d0[k] for k in k1])                                  # 期限第 i 份 → 主口径第 mp[i] 份
    assert len(set(mp.tolist())) == len(mp) == len(k0)
    inv = np.empty_like(mp)
    inv[mp] = np.arange(len(mp))
    N = len(mp)
    A = {k: (v[inv] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == N else v) for k, v in A.items()}
    for k in ("dm", "cidx"):
        Z[k] = Z[k][inv]
    return A, Z


def _scen_arrays(kind, case, part, A0):
    if kind == "strike":
        if part == "h1315":
            d = OUTD / "final_book292" / case
            A = dict(np.load(d / "arr_h1315.npz", allow_pickle=True)); Z = dict(np.load(d / "cal_h1315.npz"))
        else:
            A = dict(np.load(OUTD / "final_book294" / f"arr_{case}_{part}.npz", allow_pickle=True)); Z = dict(np.load(O283 / f"cal_{part}.npz"))
    else:
        d = OUTD / "final_book296" / case
        A = dict(np.load(d / f"arr_{part}.npz", allow_pickle=True)); Z = dict(np.load(d / f"cal_{part}.npz"))
        A, Z = _align(A, Z, A0)                                            # 11-22 09:55 加：期限数组是另一个数据集建的，同一起息月里股票顺序不同，按路径对齐
    assert (A["window"].astype(str) == A0["window"].astype(str)).all()
    m = A["mask"] > 0
    assert m.sum() > 0 and np.allclose(A["S"][m], A0["S"][m]), "合约顺序对不上"
    return A, Z


def run(kind, case, part, n):
    n = int(n)
    OUT.mkdir(parents=True, exist_ok=True)
    F311.H = 0.05
    if kind == "cost":
        from .final_wk257 import SCEN
        case = {k.replace(" ", ""): k for k in SCEN}.get(case, case)           # 命令行里不写空格
        kf, ki = SCEN[case]
        FC.FEE_MULT = FEE0 * kf
        C.IMPACT_CAL["eta"] = ETA0 * ki
    A, Z, wins, P = F320.inputs(part)
    if kind in ("strike", "tenor"):
        A, Z = _scen_arrays(kind, case, part, A)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for j, (wv, idx) in enumerate(P[F320.DESIGNS[DI]]):
        assert wv == wins[j]
        ph = np.random.default_rng([F320.SEED_PH, n, j, DI]).integers(0, n, size=idx.shape)
        Pr, Pxr, ntr = F311.simulate(A, Z, idx, n=n, ph=ph, hb=True, h=None)
        V.append(((Pr - Pd[idx]) * 1e4).mean(1)); Vx.append(((Pxr - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / np.maximum(days[idx], 1) * 252).mean(1))
    bud = float(np.load(O331 / {"cost": "cost", "strike": "strike", "tenor": "tenor"}[kind] / f"book_{case}_{part}.npz")["budget"]) if kind != "base" else F320.BUDGET[part]
    f = OUT / f"{kind}_{case.replace(' ', '')}_{part}_N{n}.npz"
    np.savez_compressed(f, V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins), budget=bud)
    print(kind, case, part, f"N{n}", "额度", round(bud, 2), "平均", round(float(np.mean(V)), 2), "一年", round(float(np.mean(Tr)), 1), round(time.time() - t0), "s", flush=True)
    if kind == "base":
        z = np.load(F322.OUT / f"{part}_{DI}_N{n}_H0.05.npz")
        print("自查 跟第 322 步逐本最大差（bp）", float(np.abs(np.array(V) - z["V"]).max()), float(np.abs(np.array(Vx) - z["Vx"]).max()), flush=True)


def tasks():
    for n in NS:
        for part in ("late", "h1315", "early", "h1617"):
            for c in SCEN_COST:
                print("run", "cost", c.replace(" ", ""), part, n)
            for c in ("K90", "K110"):
                print("run", "strike", c, part, n)
        for part in ("late", "early"):
            for c, t in (("M3", 0.25), ("M6", 0.5)):
                print("TENOR", t, "run", "tenor", c, part, n)


def _ok(v, B):
    q = np.quantile(v, 0.05)
    return v.mean() >= 0 and v[v <= q].mean() >= -B


def summary():
    rows = []
    for f in sorted(OUT.glob("*.npz")):
        kind, case, part, nn = f.stem.split("_")
        z = np.load(f)
        V, Vx, B = z["V"], z["Vx"], float(z["budget"])
        v, vx = V.ravel(), Vx.ravel()
        q, qx = np.quantile(v, 0.05), np.quantile(vx, 0.05)
        r = dict(kind=kind, case=case, part=part, rule=f"每 {nn[1:]} 天 + 末日 0.05", budget=B, mean=v.mean(), cvar05=v[v <= q].mean(), mean_x=vx.mean(), cvar05_x=vx[vx <= qx].mean(), sd=v.std(), tr=z["Tr"].mean())
        r["ok"] = bool(r["mean"] >= 0 and r["cvar05"] >= -B)
        r["okx"] = bool(r["ok"] and (part == "h1617" or (r["mean_x"] >= 0 and r["cvar05_x"] >= -B)))
        if part == "late":
            rb = np.random.default_rng(3080)
            r["p_batch"] = float(np.mean([_ok(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel(), B) for _ in range(1000)]))
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary327.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"run": lambda: run(*sys.argv[2:6]), "tasks": tasks, "summary": summary}[cmd]()
