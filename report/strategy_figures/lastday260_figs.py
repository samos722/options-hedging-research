# -*- coding: utf-8 -*-
"""第 260 步报告的图：最终推荐（每周最后一个交易日版本）的均值–标准差前沿，50、100 只两行 × 三段。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.lastday260_figs → outputs/report_etf236/frontier_lastday.png、frontier_lastday.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import final_etf236 as X
from src.final_hol253 import _perm, DRAWS
from src.p3 import OUTD

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font, PC  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
G = OUTD / "final_wk257"
T = OUTD / "final_tol237"
RULES = {"每 10 天": ("every", "N10|H∞", 10), "每 15 天": ("every", "N15|H∞", 15), "每 20 天": ("every", "N20|H∞", 20),
         "每 15 天 + 0.10": ("combo", "N15|H0.1", 15), "每 20 天 + 0.075": ("combo", "N20|H0.075", 20), "每 30 天 + 0.10": ("combo", "N30|H0.1", 30),
         "最后交易日 0.05 带": ("lastband", "N∞|H0.05", 1), "每天检查 0.05 带": ("band", None, 1)}


def compute():
    rows = []
    for part in X.PARTS:
        z = np.load(G / f"runs_g_{part}.npz")
        zs = np.load(T / f"runs_stag_{part}.npz")
        zt = np.load(T / f"runs_{part}.npz", allow_pickle=True)
        meta, _, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        perm = _perm(part, w, wins)
        for lab, (grp, key, K) in RULES.items():
            if key is None:
                Dm = ((zs["p|delta 容忍带 0.05｜最多 30 天（错开）"] - zt["p|每日对冲"]) * 1e4)[:, None]
            else:
                Dm = np.stack([z[f"d|{key}|{ph}"] for ph in range(K)], 1)
            for nb in (50, 100):
                r = np.random.default_rng(9000)
                V = np.concatenate([Dm[np.where(w == wv)[0][perm[wv][:, :nb]], r.integers(0, K, size=(DRAWS, nb))].mean(1) for wv in wins])
                rows.append(dict(part=part, n=nb, rule=lab, grp=grp, mean=float(V.mean()), sd=float(V.std()), q05=float(np.quantile(V, 0.05))))
        print(part, flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "frontier_lastday.csv", index=False, encoding="utf-8-sig")
    return F


def fig(F):
    sty = {"every": ("#b3261e", "o"), "combo": ("#2a9d8f", "D"), "lastband": ("#2f6db5", "s"), "band": ("#8a6d3b", "^")}
    short = {"每 10 天": "10天", "每 15 天": "15天", "每 20 天": "20天", "每 15 天 + 0.10": "15天+0.10", "每 20 天 + 0.075": "20天+0.075",
             "每 30 天 + 0.10": "30天+0.10", "最后交易日 0.05 带": "末日带0.05", "每天检查 0.05 带": "每天带0.05"}
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.4))
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early", "late")):
            ax = axs[i, j]
            g = F[(F.part == part) & (F.n == nb)]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            for _, r in g.iterrows():
                col, mk = sty[r.grp]
                ax.scatter([r.sd], [r["mean"]], color=col, marker=mk, s=26, zorder=3)
                ax.annotate(short[r.rule], (r.sd, r["mean"]), xytext=(4, 2), textcoords="offset points", fontsize=6.2, color="#52514e")
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(left=0)
            ax.set_title(f"{PC[part][0]}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=c, marker=m, ls="", ms=6, label=l) for (c, m), l in
          ((sty["every"], "每 N 天（错开）"), (sty["combo"], "每 N 天 + 最后交易日宽带"), (sty["lastband"], "只在最后交易日检查 0.05 带"), (sty["band"], "每天检查 0.05 带｜最多 30 天"))]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("最终推荐的均值–标准差前沿（每周最后一个交易日版本；跟每日对冲比；每本账随机定相位）", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "frontier_lastday.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    fig(compute())
    print("saved")
