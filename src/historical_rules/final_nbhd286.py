# -*- coding: utf-8 -*-
"""第 286 步（研究日志"第 286 步登记"）：推荐规则阈值的邻域（只在最后交易日检查的带 H；每 N 天 + 最后交易日 H）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_nbhd286 calib            → 每周最后一个交易日 S × σ 的中位数
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_nbhd286 run <part>
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_nbhd286 book
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from . import final_etf236 as X
from . import final_intraday178 as E
from .final_hol253 import date_mat, _perm, BUDGET
from .final_opt255 import EV, M4
from .final_tplus201 import _phase
from .final_wk257 import last_days
from .p3 import OUTD

OUT = OUTD / "final_nbhd286"
H1 = (0.03, 0.04, 0.06, 0.07)
NS2 = (12, 15, 18)
H2 = (0.08, 0.09, 0.11, 0.12)


def run(part):
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    L = last_days()
    z = {}
    for name in E.SETS["call"][part]:
        D = E.load("call", name, part)
        keep = (D["meta"]["sample"].astype(str) == "711").values
        N_ = D["B"]["S"].shape[0]
        live = D["B"]["mask"].numpy() > 0
        dm = date_mat(D, part, keep)
        mk = torch.from_numpy(np.isin(dm, L) & live)
        drop = ((dm >= EV[0]) & (dm <= EV[1])) if part == "late" else (np.isin(dm, M4) if part == "early" else np.zeros(dm.shape, bool))
        with torch.no_grad():
            g0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)["pd"].double().numpy()
            specs = [(f"R1|{h}", None, h) for h in H1] + [(f"R2|{n}|{h}", n, h) for n in NS2 for h in H2]
            for lab, n, h in specs:
                for ph in (range(n) if n else (0,)):
                    prm = dict(n=10 ** 7, phase=0) if n is None else dict(n=n, phase=ph)
                    o = E.pnl(D, "every_r", prm, intra=False, idle=0, ret_daily=True, band_close=(mk, h))
                    dd = (o["pd"].double().numpy() - g0) * 1e4
                    key = f"{lab}|{ph}"
                    z.setdefault(f"d|{key}", []).append(dd.sum(1)[keep])
                    z.setdefault(f"x|{key}", []).append(np.where(drop, 0.0, dd).sum(1)[keep])
                    z.setdefault(f"ntr|{key}", []).append(o["ntr"].double().numpy()[keep])
        z.setdefault("days", []).append(live.sum(1)[keep])
        print(part, name, flush=True)
    np.savez_compressed(OUT / f"runs_{part}.npz", **{k: np.concatenate(v) for k, v in z.items()})


def book():
    rows, bt = [], []
    for part in X.PARTS:
        meta, _, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        perm = _perm(part, w, wins)
        z = dict(np.load(OUT / f"runs_{part}.npz"))
        zg = dict(np.load(OUTD / "final_wk257" / f"runs_g_{part}.npz"))
        days = z["days"]
        cells = {}
        for h in H1:
            cells[f"R1 最后交易日 {h:g} 带"] = [(z[f"d|R1|{h}|0"], z[f"x|R1|{h}|0"], z[f"ntr|R1|{h}|0"])]
        for n in NS2:
            for h in H2:
                cells[f"R2 每 {n} 天 + 最后交易日 {h:g}"] = [(z[f"d|R2|{n}|{h}|{p}"], z[f"x|R2|{n}|{h}|{p}"], z[f"ntr|R2|{n}|{h}|{p}"]) for p in range(n)]
        for lab, key, K in (("第 260 步 R1 最后交易日 0.05 带", "N∞|H0.05", 1), ("第 260 步 R1 最后交易日 0.075 带", "N∞|H0.075", 1), ("第 260 步 R2 每 15 天 + 0.10", "N15|H0.1", 15), ("第 260 步 每 15 天 + 0.075", "N15|H0.075", 15)):
            cells[lab] = [(zg[f"d|{key}|{p}"], zg[f"x|{key}|{p}"], zg[f"ntr|{key}|{p}"]) for p in range(K)]
        for lab, lst in cells.items():
            K = len(lst)
            Dm = np.stack([a[0] for a in lst], 1); Xm = np.stack([a[1] for a in lst], 1); Nm = np.stack([a[2] for a in lst], 1)
            for nb in (50, 100):
                for seed in range(6 if K > 1 else 1):
                    r = np.random.default_rng(9000 + seed)
                    V, Vx, Tr, per = [], [], [], []
                    for wv in wins:
                        pl = np.where(w == wv)[0][perm[wv][:, :nb]]
                        ph = r.integers(0, K, size=pl.shape)
                        v = Dm[pl, ph].mean(1); V.append(v); Vx.append(Xm[pl, ph].mean(1)); per.append(v)
                        Tr.append(((Nm[pl, ph] - 1).clip(min=0) / days[pl] * 252).mean(1))
                    V, Vx = np.concatenate(V), np.concatenate(Vx)
                    rows.append(dict(part=part, rule=lab, n=nb, seed=seed, mean=V.mean(), sd=V.std(), q05=np.quantile(V, 0.05), mean_x=Vx.mean(), q05_x=np.quantile(Vx, 0.05), tr=np.concatenate(Tr).mean()))
                    if part == "late" and seed == 0:
                        per = np.array(per); yr = np.array([2025 if v == "last1y" else int(v[:4]) for v in wins]); uy = np.unique(yr); rb = np.random.default_rng(2860)
                        okf = lambda A: (np.quantile(A, 0.05) >= -BUDGET) and (A.mean() >= 0)
                        bt.append(dict(rule=lab, n=nb, p_batch=np.mean([okf(per[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)]),
                                       p_year=np.mean([okf(per[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)])))
        print(part, flush=True)
    G = pd.DataFrame(rows)
    G["ok"] = (G["mean"] >= 0) & (G.q05 >= -BUDGET)
    G["okx"] = G.ok & ((G.part == "h1617") | ((G.mean_x >= 0) & (G.q05_x >= -BUDGET)))
    P = G.groupby(["rule", "n", "seed"])[["ok", "okx"]].all().groupby(["rule", "n"]).sum()
    S = G.groupby(["rule", "n", "part"])[["mean", "sd", "q05", "q05_x", "tr"]].mean().unstack("part")
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S = S.join(P).join(G.groupby(["rule", "n"]).seed.nunique().rename("n_seed")).reset_index().merge(pd.DataFrame(bt), on=["rule", "n"], how="left")
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320)
    cols = ["rule", "n", "tr_late", "mean_h1617", "mean_early", "mean_late", "q05_h1617", "q05_early", "q05_late", "q05_x_early", "q05_x_late", "sd_late", "okx", "n_seed", "p_batch", "p_year"]
    print(S[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "book": lambda: book()}[sys.argv[1]]()
