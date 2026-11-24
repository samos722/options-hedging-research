# -*- coding: utf-8 -*-
"""第 274 步（研究日志"第 274 步登记"）：两层对冲——个股层只管单只偏离大的，ETF 层管整本账剩下的 β 加权偏离。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_twolayer274 [ETF代码] [只用这只 ETF 有数据以后的批：1/0]
      → p3/final_twolayer274/curve[_ETF].csv
个股层：S1 每天检查 0.10 带｜最多 30 天错开；S2 同 0.15；S3 只在最后交易日检查的 0.05 带；S4 每 15 天 + 最后交易日 0.10（第 236 步那组固定相位）。
ETF 层：E0 不加；E1 每天调到目标（final_etf236._overlay）；E2 偏离目标超过 H × n 才调（final_etf236._overlay_band，H = 0.02、0.05）。
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import final_etf236 as X
from . import final_intraday178 as E
from .final_hol253 import date_mat
from .final_tplus201 import _phase
from .final_wk257 import last_days
from .p3 import OUTD

OUT = OUTD / "final_twolayer274"
NBOOK = (50, 100)
LAYERS = ("S1 每天检查 0.10 带", "S2 每天检查 0.15 带", "S3 最后交易日 0.05 带", "S4 每 15 天 + 最后交易日 0.10")


def _stock_layer(part):
    """每份合约：每一种个股层的 d（bp）和 x = (q − q_每日) × S。"""
    torch.set_num_threads(4)
    L = last_days()
    d = {k: [] for k in LAYERS}
    x = {k: [] for k in LAYERS}
    for name in E.SETS["call"][part]:
        D = E.load("call", name, part)
        B = D["B"]
        keep = (D["meta"]["sample"].astype(str) == "711").values
        N_ = B["S"].shape[0]
        S = B["S"].double().numpy()
        live = B["mask"].numpy() > 0
        dm = date_mat(D, part, keep)
        mk = torch.from_numpy(np.isin(dm, L) & live)                               # date_mat 返回全部行（同第 257、272 步）
        ph30 = _phase(30, name, N_)
        first = (30 - ph30) % 30
        first[first == 0] = 30
        fc = np.zeros(live.shape, dtype=bool)
        fc[np.arange(N_), np.minimum(first, live.shape[1] - 1)] = True
        fc &= live
        with torch.no_grad():
            o0 = E.pnl(D, "daily", {}, intra=False, ret_trades=True)
            specs = {LAYERS[0]: ("dtol", dict(h=0.10), dict(idle=30, force_close=torch.from_numpy(fc))),
                     LAYERS[1]: ("dtol", dict(h=0.15), dict(idle=30, force_close=torch.from_numpy(fc))),
                     LAYERS[2]: ("every_r", dict(n=10 ** 7, phase=0), dict(idle=0, band_close=(mk, 0.05))),
                     LAYERS[3]: ("every_r", dict(n=15, phase=_phase(15, name, N_)), dict(idle=0, band_close=(mk, 0.10)))}
            q0 = np.cumsum(o0["tr"].double().numpy(), axis=1)
            p0 = o0["p"].double().numpy()
            for lab, (kind, prm, kw) in specs.items():
                o = E.pnl(D, kind, prm, intra=False, ret_trades=True, **kw)
                q = np.cumsum(o["tr"].double().numpy(), axis=1)
                d[lab].append(((o["p"].double().numpy() - p0) * 1e4)[keep])
                x[lab].append(((q - q0) * S)[keep])
        print(part, name, flush=True)
    return {k: np.concatenate(v) for k, v in d.items()}, {k: np.concatenate(v) for k, v in x.items()}


def run(etf="510500", sub=False):
    OUT.mkdir(parents=True, exist_ok=True)
    ef = X._etf()[etf]
    cal = ef["px"].index[ef["px"].notna()]
    cal_int = cal.strftime("%Y%m%d").astype(int).values
    r_all = ef["r"].reindex(cal).fillna(0.0).values
    adv_all = ef["adv"].reindex(cal).bfill().values
    sd_all = ef["sd"].reindex(cal).bfill().values
    rows = []
    for part in X.PARTS:
        meta, R, base, dates = X.load(part)
        w = meta.window.astype(str).values
        wins = [wv for wv in sorted(set(w)) if (not sub) or dates[w == wv][dates[w == wv] > 0].min() >= cal_int[0]]
        if not wins:
            continue
        codes = meta.code.astype(str).values
        rng = np.random.default_rng({"h1617": 2361, "early": 2362, "late": 2363}[part])
        perm = {wv: np.argsort(rng.random((X.DRAWS, (w == wv).sum())), axis=1) for wv in sorted(set(w))}
        beta = np.nan_to_num(X._beta_mat(codes, dates, ef["px"]), nan=1.0)
        dL, xL = _stock_layer(part)
        chk = float(np.abs(dL[LAYERS[2]] - np.load(OUTD / "final_wk257" / f"runs_g_{part}.npz")["d|N∞|H0.05|0"]).max())
        print(part, "自查：S3 的 d 跟第 260 步 runs_g 的最大差", round(chk, 4), flush=True)
        for lab in LAYERS:
            d, x = dL[lab], xL[lab]
            V = {k: {n: [] for n in NBOOK} for k in ("E0 不加", "E1 每天调", "E2 偏离 > 0.02", "E2 偏离 > 0.05")}
            info = {k: {n: [] for n in NBOOK} for k in ("E1 每天调", "E2 偏离 > 0.02", "E2 偏离 > 0.05")}
            for wv in wins:
                ii = np.where(w == wv)[0]
                dw = dates[ii]
                kk = np.searchsorted(cal_int, dw.clip(min=0))
                lo = int(kk[dw > 0].min())
                hi = min(int(kk[dw > 0].max()) + 2, len(cal_int))
                Eb = np.zeros((len(ii), hi - lo))
                ex = beta[ii] * x[ii]
                for j in range(len(ii)):
                    ok = np.where(dw[j] > 0)[0]
                    if not len(ok):
                        continue
                    kj = kk[j, ok] - lo
                    seg = np.diff(np.append(kj, kj[-1] + 1))
                    Eb[j, kj[0]:kj[-1] + 1] = np.repeat(ex[j, ok], seg)[: hi - lo - kj[0]]
                for n in NBOOK:
                    pl = perm[wv][:, :n]
                    dd = d[ii][pl].mean(1)
                    V["E0 不加"][n].append(dd)
                    o1, i1 = X._overlay(Eb, pl, r_all[lo:hi], sd_all[lo:hi], adv_all[lo:hi])
                    V["E1 每天调"][n].append(dd + o1); info["E1 每天调"][n].append(i1)
                    ob = X._overlay_band(Eb, pl, r_all[lo:hi], sd_all[lo:hi], adv_all[lo:hi], Hs=(0.02, 0.05))
                    for H, key in ((0.02, "E2 偏离 > 0.02"), (0.05, "E2 偏离 > 0.05")):
                        o2, i2 = ob[H]
                        V[key][n].append(dd + o2); info[key][n].append(i2)
            for k, vv in V.items():
                for n in NBOOK:
                    A = np.concatenate(vv[n])
                    row = dict(part=part, layer=lab, etf_layer=k, n=n, mean=float(A.mean()), sd=float(A.std()), q05=float(np.quantile(A, 0.05)), etf=etf, nwin=len(wins))
                    if k in info:
                        row.update({f"etf_{a}": float(b) for a, b in pd.DataFrame(info[k][n]).mean().items()})
                    rows.append(row)
            print(part, lab, flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(OUT / ("curve.csv" if etf == "510500" and not sub else f"curve_{etf}{'_sub' if sub else ''}.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    G["v"] = G["mean"].round(0).astype(int).astype(str) + " / " + G.q05.round(0).astype(int).astype(str)
    print(G.pivot_table(index=["layer", "n", "etf_layer"], columns="part", values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "510500", len(sys.argv) > 2 and sys.argv[2] == "1")
