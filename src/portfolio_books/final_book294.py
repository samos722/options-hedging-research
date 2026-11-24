# -*- coding: utf-8 -*-
"""第 294 步（研究日志"第 294 步登记"）：100 只的贪心 G h₀×0.5 换行权价（实值 90%、虚值 110%）。
第 283e 步改正后的模拟器（EXCL = True）；输入 = 第 283 步 711 只的 arr / cal，只把 δ（和每日对冲的 p0 / c0）换成第 288 步 callK90_* / callK110_*（按平值行序对齐）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book294 prep <K90|K110> <part>
    （同上）-m src.final_book294 run <K90|K110> <part> <G|band>
    （同上）-m src.final_book294 summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import final_book283d as D283
from . import final_strike288 as S8
from .final_book283 import OUT as O283
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book294"
NB = 100
MULT = 0.5


def prep(tg, part):
    from . import final_intraday178 as E
    OUT.mkdir(parents=True, exist_ok=True)
    A = dict(np.load(O283 / f"arr_{part}.npz", allow_pickle=True))
    dl, p0, c0, win, S = [], [], [], [], []
    for name in S8.names(tg)[part]:
        D = S8.load(name, part)
        keep = (D["meta"]["sample"].astype(str) == "711").values
        dl.append(D["B"]["delta"].numpy()[keep])
        S.append(D["B"]["S"].numpy()[keep])
        win.append(D["meta"].window.astype(str).values[keep])
        with torch.no_grad():
            o0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)
        p0.append(o0["p"].double().numpy()[keep])
        c0.append(o0["c"].double().numpy()[keep])
    dl, S, win = np.concatenate(dl), np.concatenate(S), np.concatenate(win)
    assert (win == A["window"].astype(str)).all()
    live = A["mask"] > 0
    assert np.abs(np.where(live, S - A["S"], 0.0)).max() < 1e-5, "股价对不上"
    A["delta"] = dl.astype(A["delta"].dtype)      # 注意：A 里的 pd0（每日对冲逐日损益）仍是平值的；simulate_cal 不读它（第 294 步核对）
    A["p0"] = np.concatenate(p0)
    A["c0"] = np.concatenate(c0)
    np.savez_compressed(OUT / f"arr_{tg}_{part}.npz", **A)
    print(tg, part, "份数", len(win), "起息 δ 中位数", float(np.median(dl[:, 0])), flush=True)


def run(tg, part, mode):
    from .final_hol253 import _perm
    h0 = json.load(open(O283 / "calib.json"))[str(NB)]
    A = dict(np.load(OUT / f"arr_{tg}_{part}.npz", allow_pickle=True))
    Z = dict(np.load(O283 / f"cal_{part}.npz"))
    w = A["window"].astype(str)
    wins = sorted(set(w))
    perm = _perm(part, w, wins)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for wv in wins:
        idx = np.where(w == wv)[0][perm[wv][:, :NB]]
        P, Px, ntr = D283.simulate_cal(A, Z, idx, mode, None if mode == "band" else h0 * MULT)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
        print(tg, part, mode, wv, round(float(V[-1].mean()), 1), round(time.time() - t0), "s", flush=True)
    np.savez_compressed(OUT / f"book_{tg}_{part}_{mode}.npz", V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins))


def summary():
    rows = []
    for f in sorted(OUT.glob("book_*.npz")):
        tg, part, mode = f.stem.split("_")[1:4]
        z = np.load(f)
        V, Vx, Tr = z["V"], z["Vx"], z["Tr"]
        r = dict(K=tg, part=part, rule=mode, mean=V.mean(), sd=V.std(), q05=np.quantile(V, 0.05), mean_x=Vx.mean(), q05_x=np.quantile(Vx, 0.05), tr=Tr.mean())
        if part == "late":
            wins = [str(x) for x in z["wins"]]
            yr = np.array([2025 if v == "last1y" else int(v[:4]) for v in wins])
            uy = np.unique(yr)
            rb = np.random.default_rng(2881)
            okf = lambda a: (np.quantile(a, 0.05) >= -41.5) and (a.mean() >= 0)
            r["p_batch"] = np.mean([okf(V[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)])
            r["p_year"] = np.mean([okf(V[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)])
        rows.append(r)
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(G.round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], sys.argv[3])
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        summary()
