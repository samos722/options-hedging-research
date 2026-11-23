# -*- coding: utf-8 -*-
"""第 270 步报告的图：每 N 天（只个股）、每 N 天 + 最后交易日宽带 0.10、每 N 天 + 周末前 ETF、保守版（ETF 平均扣掉）的均值–标准差前沿，50、100 只两行 × 三段。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/etfwk270_figs.py → outputs/report_etf236/frontier_etfwk.png、frontier_etfwk.csv
做法同 src/final_etfwk268.run_b（每本账随机定相位，种子 9000 一组；ETF 腿成本用固定相位的每本账成本近似）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import final_etf236 as X
from src import final_intraday178 as E
from src import final_etfwk268 as W
from src.final_wk257 import last_days
from src.p3 import OUTD

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font, PC  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
NS = (10, 15, 20, 30)


def compute():
    ef = X._etf()["510500"]
    cal = ef["px"].index[ef["px"].notna()]
    cal_int = cal.strftime("%Y%m%d").astype(int).values
    r_all = ef["r"].reindex(cal).fillna(0.0).values
    adv_all = ef["adv"].reindex(cal).bfill().values
    sd_all = ef["sd"].reindex(cal).bfill().values
    is_last = np.isin(cal_int, last_days()).astype(float)
    rows = []
    for part in X.PARTS:
        meta, R, base, dates = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        codes = meta.code.astype(str).values
        rng = np.random.default_rng({"h1617": 2361, "early": 2362, "late": 2363}[part])
        perm = {wv: np.argsort(rng.random((X.DRAWS, (w == wv).sum())), axis=1) for wv in wins}
        beta = np.nan_to_num(X._beta_mat(codes, dates, ef["px"]), nan=1.0)
        zg = np.load(OUTD / "final_wk257" / f"runs_g_{part}.npz")
        for n_ in NS:
            C = np.zeros((len(meta), n_))
            off = 0
            for name in E.SETS["call"][part]:
                D = E.load("call", name, part)
                keep = (D["meta"]["sample"].astype(str) == "711").values
                S = D["B"]["S"].double().numpy()[keep]
                q0, _, _ = X._positions(D, "daily", {})
                q0 = q0[keep]
                m = keep.sum()
                dd = dates[off:off + m]
                ok = dd > 0
                k = np.clip(np.searchsorted(cal_int, np.where(ok, dd, cal_int[0])), 0, len(cal_int) - 2)
                hold = ok & (cal_int[k] == dd) & (is_last[k] > 0)
                rr = np.where(hold, r_all[k + 1], 0.0)
                b = beta[off:off + m]
                for ph in range(n_):
                    q, _, _ = X._positions(D, "every_r", dict(n=n_, phase=ph), idle=0)
                    C[off:off + m, ph] = (-b * (q[keep] - q0) * S * rr).sum(1) * 1e4
                off += m
            x_fix = R[f"每 {n_} 天"]["x"]
            Dd = np.stack([zg[f"d|N{n_}|H∞|{ph}"] for ph in range(n_)], 1)
            Db = np.stack([zg[f"d|N{n_}|H0.1|{ph}"] for ph in range(n_)], 1)
            for nb in (50, 100):
                r = np.random.default_rng(9000)
                V = {k: [] for k in ("only", "band", "etf", "cons")}
                for wv in wins:
                    ii = np.where(w == wv)[0]
                    dw = dates[ii]
                    kk = np.searchsorted(cal_int, dw.clip(min=0))
                    lo = int(kk[dw > 0].min()); hi = min(int(kk[dw > 0].max()) + 2, len(cal_int))
                    Eb = np.zeros((len(ii), hi - lo)); ex = beta[ii] * x_fix[ii]
                    for j in range(len(ii)):
                        okj = np.where(dw[j] > 0)[0]
                        if not len(okj):
                            continue
                        kj = kk[j, okj] - lo
                        seg = np.diff(np.append(kj, kj[-1] + 1))
                        Eb[j, kj[0]:kj[-1] + 1] = np.repeat(ex[j, okj], seg)[: hi - lo - kj[0]]
                    cb = W._book_cost(Eb * is_last[lo:hi][None, :], perm[wv][:, :nb], r_all[lo:hi], sd_all[lo:hi], adv_all[lo:hi])
                    pl = ii[perm[wv][:, :nb]]
                    ph = r.integers(0, n_, size=pl.shape)
                    a = Dd[pl, ph].mean(1); c = C[pl, ph].mean(1)
                    V["only"].append(a); V["band"].append(Db[pl, ph].mean(1))
                    V["etf"].append(a + c - cb); V["cons"].append(a + c - C.mean() - cb)
                for k, v in V.items():
                    v = np.concatenate(v)
                    rows.append(dict(part=part, n=nb, N=n_, ver=k, mean=float(v.mean()), sd=float(v.std()), q05=float(np.quantile(v, 0.05))))
            print(part, n_, flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "frontier_etfwk.csv", index=False, encoding="utf-8-sig")
    return F


def fig(F):
    sty = {"only": ("#b3261e", "o", "每 N 天（只个股）"), "band": ("#2a9d8f", "D", "每 N 天 + 最后交易日宽带 0.10"),
           "etf": ("#2f6db5", "s", "每 N 天 + 周末前 ETF"), "cons": ("#8a6d3b", "^", "保守版：ETF 腿平均扣掉")}
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.4))
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early", "late")):
            ax = axs[i, j]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            for k, (col, mk, _) in sty.items():
                g = F[(F.part == part) & (F.n == nb) & (F.ver == k)].sort_values("N")
                ax.plot(g.sd, g["mean"], color=col, lw=0.8, alpha=0.6)
                ax.scatter(g.sd, g["mean"], color=col, marker=mk, s=24, zorder=3)
                for _, r in g.iterrows():
                    ax.annotate(f"{int(r.N)}", (r.sd, r["mean"]), xytext=(3, 2), textcoords="offset points", fontsize=6.2, color="#52514e")
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(left=0)
            ax.set_title(f"{PC[part][0]}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=c, marker=m, ls="", ms=6, label=l) for c, m, l in sty.values()]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("周末前 ETF 的均值–标准差前沿（点旁数字 = 每 N 天；每本账随机定相位一组）", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(OUT / "frontier_etfwk.png", dpi=170)


if __name__ == "__main__":
    _font()
    F = pd.read_csv(OUT / "frontier_etfwk.csv") if (len(sys.argv) > 1 and sys.argv[1] == "fig") else compute()
    fig(F)
    print(F.pivot_table(index=["n", "N", "ver"], columns="part", values=["mean", "sd", "q05"]).round(1).to_string())
