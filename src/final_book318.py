# -*- coding: utf-8 -*-
"""第 318 步（研究日志"第 318 步登记"）：50 只的账——更勤的清零（按波动三档 5/10/20、7/14/28，统一 5、7 天）× G h₀×0.25 / ×0.5，+ 末日 0.075，b = 0。
模拟器同第 317 步（final_book315.simulate，n = 每份合约自己的 N，s ≡ 1）；切点同第 317 步（final_book316._thresholds）。每个起息月前 200 本。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book318 run <part> <shape> <mult>
    同上 -m src.final_book318 summary
    同上（h12 要加 S289_DATA_DIR）-m src.final_book318 holdout <part> <rule> <lo> <hi>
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
from . import final_book316 as F316
from . import final_book317 as F317
from .final_book283 import OUT as O283
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book318"
PARTS = ("h1315", "h1617", "early", "late")
NB = 50
SHAPES = {"v5": (5, 10, 20), "v7": (7, 14, 28), "u5": (5, 5, 5), "u7": (7, 7, 7)}
MULTS = (0.25, 0.5)
ORDER = ("u5", "v5", "u7", "v7")       # 清零从勤到松（邻居 = 相邻的两个）
FINAL = None                            # 选中以后填 (shape, mult)


def _narr(A, shape):
    th = F316._thresholds()["sd"]
    return np.array(SHAPES[shape])[np.searchsorted(th, A["sd"][:, 0])]


def _books(A, Z, w, wins, perm, shape, mult, lo=0, hi=F311.NBK):
    h0 = json.load(open(O283 / "calib.json"))[str(NB)]
    N = A["S"].shape[0]
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    na = _narr(A, shape)
    sc = np.ones(len(Z["cal"]))
    V, Vx, Tr = [], [], []
    for j, wv in enumerate(wins):
        full = np.where(w == wv)[0][perm[wv][:, :NB]]
        idx = full[lo:hi]
        narr = na[idx]
        ph = np.zeros(idx.shape, np.int64)
        for n in set(SHAPES[shape]):
            m = narr == n
            ph[m] = np.random.default_rng([F311.SEED_PH, n, j]).integers(0, n, size=full.shape)[lo:hi][m]
        P, Px, ntr = F315.simulate(A, Z, idx, narr, ph, 0.0, sc, h0 * mult)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    return np.array(V), np.array(Vx), np.array(Tr)


def run(part, shape, mult):
    mult = float(mult)
    OUT.mkdir(parents=True, exist_ok=True)
    A, Z, w, wins, perm = B9._inputs(part)
    t0 = time.time()
    V, Vx, Tr = _books(A, Z, w, wins, perm, shape, mult)
    np.savez_compressed(OUT / f"book_{part}_{shape}_m{mult:g}.npz", V=V, Vx=Vx, Tr=Tr, wins=np.array(wins))
    print(part, shape, mult, round(float(V.mean()), 2), round(float(Tr.mean()), 1), round(time.time() - t0), "s", flush=True)


def summary():
    B = F315._budgets()
    cv = F315._cvar
    rows, per = [], {}
    for shape in ORDER:
        for mt in MULTS:
            r = dict(shape=shape, mult=mt)
            ok = True
            for part in PARTS:
                f = OUT / f"book_{part}_{shape}_m{mt:g}.npz"
                if not f.exists():
                    ok = False
                    continue
                z = np.load(f)
                V, Vx = z["V"], z["Vx"]
                v, vx = V.ravel(), Vx.ravel()
                r.update({f"{part}_mean": v.mean(), f"{part}_mx": vx.mean(), f"{part}_cv": cv(v), f"{part}_cvx": cv(vx), f"{part}_tr": z["Tr"].mean()})
                if part == "late":
                    rb = np.random.default_rng(3080)
                    okf = lambda a: (a.mean() >= 0) and (cv(a) >= -B["late"])
                    r["p_batch_late"] = np.mean([okf(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel()) for _ in range(1000)])
                if part in ("h1617", "early"):
                    per.setdefault((shape, mt), []).append((V if part == "h1617" else Vx).mean(1))
            if ok:
                r["train_ok"] = all((r[f"{p}_mean"] >= 0) and (r[f"{p}_cv"] >= -B[p]) for p in ("h1617", "early")) and (r["early_mx"] >= 0) and (r["early_cvx"] >= -B["early"])
                r["stress_ok"] = all((r[f"{p}_mean"] >= 0) and (r[f"{p}_mx"] >= 0) and (r[f"{p}_cv"] >= -0.8 * B[p]) and (r[f"{p}_cvx"] >= -0.8 * B[p]) for p in ("late", "h1315")) and r["p_batch_late"] >= 0.9
                r["obj"] = r["h1617_mean"] + r["early_mx"]
                r["tr_train"] = (r["h1617_tr"] + r["early_tr"]) / 2
            rows.append(r)
    S = pd.DataFrame(rows)
    good = {(r.shape, r.mult) for r in S.itertuples() if getattr(r, "train_ok", False) and getattr(r, "stress_ok", False)}

    def nbrs(c):
        i = ORDER.index(c[0])
        out = [(ORDER[k], c[1]) for k in (i - 1, i + 1) if 0 <= k < len(ORDER)]
        out += [(c[0], m) for m in MULTS if m != c[1]]
        return out

    elig = [c for c in good if all(n in good for n in nbrs(c))]
    S["eligible"] = [(r.shape, r.mult) in elig for r in S.itertuples()]
    pick = None
    if elig:
        objd = {(r.shape, r.mult): r.obj for r in S.itertuples()}
        trd = {(r.shape, r.mult): r.tr_train for r in S.itertuples()}
        best = max(elig, key=lambda c: objd[c])
        close = []
        for c in elig:
            se = np.sqrt(sum(np.var(a - b, ddof=1) / len(a) for a, b in zip(per[c], per[best])))
            if objd[c] >= objd[best] - se:
                close.append(c)
        pick = min(close, key=lambda c: trd[c])
    S["picked"] = [(r.shape, r.mult) == pick for r in S.itertuples()]
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(S.round(2).T.to_string())
    print("选中", pick)


def holdout(part, rule, lo, hi):
    """rule：final（FINAL）/ band / G0.25 / E10（G h₀×0.5 + 统一每 10 天 + 0.075）/ daily。h12 用第 313a 步的留出集。"""
    lo, hi = int(lo), int(hi)
    OUT.mkdir(parents=True, exist_ok=True)
    A, Z, w, wins, perm = F317._inputs_h12() if part == "h12" else B9._inputs(part)
    h0 = json.load(open(O283 / "calib.json"))[str(NB)]
    t0 = time.time()
    if rule == "final":
        V, Vx, Tr = _books(A, Z, w, wins, perm, FINAL[0], FINAL[1], lo, hi)
    else:
        N = A["S"].shape[0]
        Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
        Pd, Pdx = Pd[0], Pdx[0]
        days = A["mask"].sum(1)
        V, Vx, Tr = [], [], []
        for j, wv in enumerate(wins):
            full = np.where(w == wv)[0][perm[wv][:, :NB]]
            idx = full[lo:hi]
            if rule == "E10":
                ph = np.random.default_rng([F311.SEED_PH, 10, j]).integers(0, 10, size=full.shape)[lo:hi]
                P, Px, ntr = F311.simulate(A, Z, idx, n=10, ph=ph, hb=True, h=h0 * 0.5)
            else:
                P, Px, ntr = D283.simulate_cal(A, Z, idx, {"band": "band", "G0.25": "G", "daily": "daily"}[rule], h0 * 0.25 if rule == "G0.25" else None)
            V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
            Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
        V, Vx, Tr = np.array(V), np.array(Vx), np.array(Tr)
    np.savez_compressed(OUT / f"hold_{part}_{rule}_{lo}-{hi}.npz", V=V, Vx=Vx, Tr=Tr, wins=np.array(wins))
    print("留出", part, rule, lo, hi, round(float(V.mean()), 2), round(float(Tr.mean()), 1), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"run": lambda: run(*sys.argv[2:5]), "summary": summary, "holdout": lambda: holdout(*sys.argv[2:6])}[cmd]()
