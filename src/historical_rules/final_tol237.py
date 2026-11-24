# -*- coding: utf-8 -*-
"""第 237 步（研究日志"第 237 步登记"）：最多 N 天不调 + delta / 股价偏离超过容忍带就提前调，找临界点。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_tol237 run     # 引擎 → runs_{part}.npz
    同上 book    # 抽账 → curve.csv；选容忍带 → pick.csv
"""
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import final_intraday178 as E
from .p3 import OUTD

OUT = OUTD / "final_tol237"
NCAP = (10, 15, 20, 30, 40, 60, 0)                                  # 0 = 不设上限
FAM = {"delta 容忍带": ("dtol", (0.05, 0.075, 0.10, 0.15, 0.20, 0.30)), "股价容忍带": ("atol", (0.03, 0.05, 0.075, 0.10, 0.15, 0.20))}
PARTS = ("h1617", "early", "late")
DRAWS = 500
BUDGET = 41.5
SEED = {"h1617": 2361, "early": 2362, "late": 2363}                 # 同第 236 步（同样的合约顺序 → 同样的账）


def _name(fam, tol, N):
    return f"{fam} {tol:g}｜最多 {N} 天" if N else f"{fam} {tol:g}｜不设上限"


def run():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        z = {}
        metas = []
        for name in E.SETS["call"][part]:
            t0 = time.time()
            D = E.load("call", name, part)
            keep = (D["meta"]["sample"].astype(str) == "711").values
            metas.append(D["meta"][keep].reset_index(drop=True))
            days = D["B"]["mask"].numpy()[keep].sum(1)
            specs = [("每日对冲", "daily", {}, None)] + [(_name(f, tol, N), kind, dict(h=tol), N) for f, (kind, tols) in FAM.items() for tol in tols for N in NCAP]
            for lab, kind, prm, N in specs:
                with torch.no_grad():
                    o = E.pnl(D, kind, prm, intra=False, **({} if N is None else dict(idle=N)))
                for k, v in (("p", o["p"]), ("c", o["c"]), ("ntr", o["ntr"])):
                    z.setdefault(f"{k}|{lab}", []).append(v.double().numpy()[keep])
            z.setdefault("days", []).append(days)
            print(part, name, len(specs), f"{time.time() - t0:.0f}s", flush=True)
        meta = pd.concat(metas, ignore_index=True)
        np.savez_compressed(OUT / f"runs_{part}.npz", window=meta.window.astype(str).values, **{k: np.concatenate(v) for k, v in z.items()})


def book():
    rows = []
    for part in PARTS:
        z = np.load(OUT / f"runs_{part}.npz", allow_pickle=True)
        w = z["window"]
        wins = sorted(set(w))
        rng = np.random.default_rng(SEED[part])
        perm = {wv: np.argsort(rng.random((DRAWS, (w == wv).sum())), axis=1) for wv in wins}
        p0, c0 = z["p|每日对冲"], z["c|每日对冲"]
        days = z["days"]
        labs = [k[2:] for k in z.files if k.startswith("p|") and k != "p|每日对冲"]
        for lab in labs:
            d = (z[f"p|{lab}"] - p0) * 1e4
            for n in (50, 100):
                V = np.concatenate([d[np.where(w == wv)[0]][perm[wv][:, :n]].mean(1) for wv in wins])
                fam = "delta 容忍带" if lab.startswith("delta") else "股价容忍带"
                rows.append(dict(part=part, rule=lab, family=fam, tol=float(re.search(r"([0-9.]+)｜", lab).group(1)),
                                 N=int(lab.split("最多 ")[1].split(" ")[0]) if "最多" in lab else 0, n=n,
                                 mean=float(V.mean()), q05=float(np.quantile(V, 0.05)), p_even=float((V >= 0).mean()),
                                 cost=float(z[f"c|{lab}"].mean() * 1e4), cost_pct=float(z[f"c|{lab}"].mean() / c0.mean() * 100),
                                 trades=float(((z[f"ntr|{lab}"] - 1).clip(min=0) / days * 252).mean())))
        print(part, "done", flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "curve.csv", index=False, encoding="utf-8-sig")
    pick(G)


def pick(G=None):
    G = pd.read_csv(OUT / "curve.csv") if G is None else G
    rows = []
    for (fam, N, n), g in G.groupby(["family", "N", "n"]):
        e = g[(g.part == "early") & (g["mean"] >= 0) & (g.q05 >= -BUDGET)]
        r = dict(family=fam, N=N, n=n)
        if len(e):
            best = e.loc[e["mean"].idxmax()]
            r["tol"] = best.tol
            for part in PARTS:
                t = g[(g.part == part) & (g.tol == best.tol)].iloc[0]
                r.update({f"mean_{part}": t["mean"], f"q05_{part}": t.q05, f"cost_pct_{part}": t.cost_pct, f"trades_{part}": t.trades})
            r["ok_all"] = all((r[f"mean_{p}"] >= 0) and (r[f"q05_{p}"] >= -BUDGET) for p in PARTS)
        else:
            r["tol"], r["ok_all"] = None, False
        rows.append(r)
    P = pd.DataFrame(rows).sort_values(["family", "n", "N"])
    P.to_csv(OUT / "pick.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(P.round(1).to_string(index=False))


HS_STAG = (0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
NS_STAG = (10, 20, 30, 60)


def run_stag():
    """第 237b 步：delta 容忍带 + 最多 N 天，上限错开——每份合约在 [1, N] 里随机的一天先强制调回 δ（相位同每 N 天的随机相位），之后从最近一次成交开始数。"""
    from .final_tplus201 import _phase
    torch.set_num_threads(4)
    for part in PARTS:
        z = {}
        for name in E.SETS["call"][part]:
            D = E.load("call", name, part)
            B = D["B"]
            keep = (D["meta"]["sample"].astype(str) == "711").values
            N_ = B["S"].shape[0]
            live = B["mask"].numpy() > 0
            for N in NS_STAG:
                ph = _phase(N, name, N_)
                first = (N - ph) % N
                first[first == 0] = N
                fc = np.zeros(live.shape, dtype=bool)
                fc[np.arange(N_), np.minimum(first, live.shape[1] - 1)] = True
                fc &= live
                for tol in HS_STAG:
                    with torch.no_grad():
                        o = E.pnl(D, "dtol", dict(h=tol), intra=False, idle=N, force_close=torch.from_numpy(fc))
                    lab = f"delta 容忍带 {tol:g}｜最多 {N} 天（错开）"
                    for k, v in (("p", o["p"]), ("c", o["c"]), ("ntr", o["ntr"])):
                        z.setdefault(f"{k}|{lab}", []).append(v.double().numpy()[keep])
            print(part, name, flush=True)
        np.savez_compressed(OUT / f"runs_stag_{part}.npz", **{k: np.concatenate(v) for k, v in z.items()})


def book_stag():
    rows = []
    for part in PARTS:
        z0 = np.load(OUT / f"runs_{part}.npz", allow_pickle=True)
        z = np.load(OUT / f"runs_stag_{part}.npz", allow_pickle=True)
        w = z0["window"]
        wins = sorted(set(w))
        rng = np.random.default_rng(SEED[part])
        perm = {wv: np.argsort(rng.random((DRAWS, (w == wv).sum())), axis=1) for wv in wins}
        p0, c0, days = z0["p|每日对冲"], z0["c|每日对冲"], z0["days"]
        for key in z.files:
            if not key.startswith("p|"):
                continue
            lab = key[2:]
            d = (z[key] - p0) * 1e4
            for n in (50, 100):
                V = np.concatenate([d[np.where(w == wv)[0]][perm[wv][:, :n]].mean(1) for wv in wins])
                rows.append(dict(part=part, rule=lab, tol=float(re.search(r"([0-9.]+)｜", lab).group(1)), N=int(re.search(r"最多 (\d+) 天", lab).group(1)), n=n,
                                 mean=float(V.mean()), q05=float(np.quantile(V, 0.05)), cost_pct=float(z[f"c|{lab}"].mean() / c0.mean() * 100),
                                 trades=float(((z[f"ntr|{lab}"] - 1).clip(min=0) / days * 252).mean())))
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "curve_stag.csv", index=False, encoding="utf-8-sig")
    P = []
    for (N, n), g in G.groupby(["N", "n"]):
        e = g[(g.part == "early") & (g["mean"] >= 0) & (g.q05 >= -BUDGET)]
        r = dict(N=N, n=n, tol=None, ok_all=False)
        if len(e):
            tol = float(e.loc[e["mean"].idxmax(), "tol"])
            r["tol"] = tol
            for part in PARTS:
                t = g[(g.part == part) & (g.tol == tol)].iloc[0]
                r.update({f"mean_{part}": t["mean"], f"q05_{part}": t.q05})
            r["ok_all"] = all(r[f"mean_{p}"] >= 0 and r[f"q05_{p}"] >= -BUDGET for p in PARTS)
        P.append(r)
    P = pd.DataFrame(P)
    P.to_csv(OUT / "pick_stag.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(P.round(3).to_string(index=False))
    G["v"] = G["mean"].round(0).astype(int).astype(str) + " / " + G.q05.round(0).astype(int).astype(str)
    print(G[G.n == 100].pivot_table(index=["N", "tol"], columns="part", values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    {"run": run, "book": book, "pick": pick, "run_stag": run_stag, "book_stag": book_stag}[sys.argv[1]]()
