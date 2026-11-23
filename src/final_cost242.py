# -*- coding: utf-8 -*-
"""第 242 步（研究日志"第 242 步登记"）：(a) 成本水平变了临界点怎么动；(b) 按股票分批：均匀错开 vs 随机错开 vs 整本账一起。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_cost242 run    # 引擎 → runs_{part}.npz
    同上 cost / stagger
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import final_etf236 as X
from . import final_intraday178 as E
from .final_tplus201 import _phase
from .p3 import OUTD

OUT = OUTD / "final_cost242"
NS = (5, 7, 10, 15, 20)
NPH = (10, 20)
DRAWS = 500
BUDGET = 41.5
SEED = {"h1617": 2361, "early": 2362, "late": 2363}
SCEN = {"主口径": (1.0, 1.0), "手续费 × 0.5": (0.5, 1.0), "手续费 × 1.5": (1.5, 1.0), "不算冲击": (1.0, 0.0), "冲击 × 2": (1.0, 2.0), "都 × 0.5": (0.5, 0.5)}


def run():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    for part in X.PARTS:
        z = {}
        for name in E.SETS["call"][part]:
            D = E.load("call", name, part)
            keep = (D["meta"]["sample"].astype(str) == "711").values
            N_ = D["B"]["S"].shape[0]
            specs = [("daily", "daily", {})] + [(f"每 {n} 天", "every_r", dict(n=n, phase=_phase(n, name, N_))) for n in NS]
            specs += [(f"每 {n} 天｜相位 {ph}", "every_r", dict(n=n, phase=ph)) for n in NPH for ph in range(n)]
            for lab, kind, prm in specs:
                with torch.no_grad():
                    o = E.pnl(D, kind, prm, intra=False, **({} if kind == "daily" else dict(idle=0)))
                for k in ("p", "c_fee", "c_imp"):
                    z.setdefault(f"{k}|{lab}", []).append(o[k].double().numpy()[keep])
            print(part, name, flush=True)
        np.savez_compressed(OUT / f"runs_{part}.npz", **{k: np.concatenate(v) for k, v in z.items()})


def _books(d, w, wins, perm, n):
    return np.concatenate([d[np.where(w == wv)[0]][perm[wv][:, :n]].mean(1) for wv in wins])


def cost():
    rows = []
    for part in X.PARTS:
        z = np.load(OUT / f"runs_{part}.npz")
        meta, R, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        rng = np.random.default_rng(SEED[part])
        perm = {wv: np.argsort(rng.random((DRAWS, (w == wv).sum())), axis=1) for wv in wins}
        p0, f0, i0 = z["p|daily"], z["c_fee|daily"], z["c_imp|daily"]
        for n_ in NS:
            lab = f"每 {n_} 天"
            d = (z[f"p|{lab}"] - p0) * 1e4
            assert np.abs(d - R[lab]["d"]).max() < 1e-6                       # 跟第 236 步同一组相位
            fs = (f0 - z[f"c_fee|{lab}"]) * 1e4                                 # 省下的手续费
            ims = (i0 - z[f"c_imp|{lab}"]) * 1e4                                # 省下的冲击
            for sc, (kf, ki) in SCEN.items():
                dd = d - (1 - kf) * fs - (1 - ki) * ims
                for n in (50, 100):
                    V = _books(dd, w, wins, perm, n)
                    rows.append(dict(part=part, rule=lab, scen=sc, n=n, mean=float(V.mean()), q05=float(np.quantile(V, 0.05)),
                                     fee_saved=float(fs.mean() * kf), imp_saved=float(ims.mean() * ki)))
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "cost.csv", index=False, encoding="utf-8-sig")
    ok = G.assign(ok=(G["mean"] >= 0) & (G.q05 >= -BUDGET)).groupby(["scen", "n", "rule"]).ok.all().unstack("rule")
    pd.set_option("display.width", 250)
    print(ok.to_string())
    G["v"] = G["mean"].round(0).astype(int).astype(str) + " / " + G.q05.round(0).astype(int).astype(str)
    print(G[(G.n == 100) & G.rule.isin(["每 7 天", "每 10 天", "每 15 天"])].pivot_table(index=["rule", "scen"], columns="part", values="v", aggfunc="first").to_string())


def stagger():
    rows = []
    for part in X.PARTS:
        z = np.load(OUT / f"runs_{part}.npz")
        meta, _, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        rng = np.random.default_rng(SEED[part])
        perm = {wv: np.argsort(rng.random((DRAWS, (w == wv).sum())), axis=1) for wv in wins}
        rph = np.random.default_rng(2420)
        p0 = z["p|daily"]
        for N in NPH:
            Dm = np.stack([(z[f"p|每 {N} 天｜相位 {ph}"] - p0) * 1e4 for ph in range(N)], axis=1)      # 合约 × 相位
            rand_ph = rph.integers(0, N, size=len(p0))
            for n in (50, 100):
                Vr, Vu, Vc = [], [], []
                for wv in wins:
                    ii = np.where(w == wv)[0]
                    pl = ii[perm[wv][:, :n]]                                                   # DRAWS × n
                    Vr.append(Dm[pl, rand_ph[pl]].mean(1))                                     # 随机错开
                    Vu.append(Dm[pl, np.arange(pl.shape[1])[None, :] % N].mean(1))             # 均匀错开：第 j 只用 j mod N
                    Vc.append(np.stack([Dm[pl, ph].mean(1) for ph in range(N)], axis=1))       # 整本账一起（每个相位）
                Vr, Vu, Vc = np.concatenate(Vr), np.concatenate(Vu), np.concatenate(Vc)
                rows.append(dict(part=part, N=N, n=n, way="随机错开", mean=float(Vr.mean()), q05=float(np.quantile(Vr, 0.05)), sd=float(Vr.std())))
                rows.append(dict(part=part, N=N, n=n, way="均匀错开", mean=float(Vu.mean()), q05=float(np.quantile(Vu, 0.05)), sd=float(Vu.std())))
                q = [np.quantile(Vc[:, k], 0.05) for k in range(N)]
                rows.append(dict(part=part, N=N, n=n, way="整本账一起（各相位的中位）", mean=float(Vc.mean()), q05=float(np.median(q)), sd=float(np.median(Vc.std(0)))))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "stagger.csv", index=False, encoding="utf-8-sig")
    S["v"] = S["mean"].round(0).astype(int).astype(str) + " / " + S.q05.round(0).astype(int).astype(str) + "（sd " + S.sd.round(0).astype(int).astype(str) + "）"
    pd.set_option("display.width", 250)
    print(S.pivot_table(index=["N", "n", "way"], columns="part", values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    {"run": run, "cost": cost, "stagger": stagger}[sys.argv[1]]()
