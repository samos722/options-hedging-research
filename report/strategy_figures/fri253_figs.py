# -*- coding: utf-8 -*-
"""第 253 步报告的图：100 只同月账（每本账随机定相位，种子 9000）的均值–标准差前沿——每 N 天、周五这一族、每 N 天 + 周五宽带、每天检查的 0.05 带。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.fri253_figs → outputs/report_etf236/frontier_fri.png、frontier_fri.csv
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
H, W, T = OUTD / "final_hol253", OUTD / "final_wk253c", OUTD / "final_tol237"
NB = 100


def rules(part):
    z0 = np.load(H / f"runs_{part}.npz")
    zb = np.load(H / f"runs_b_{part}.npz")
    ze = np.load(W / f"runs_e_{part}.npz")
    zh = np.load(W / f"runs_h_{part}.npz")
    zs = np.load(T / f"runs_stag_{part}.npz")
    p0 = z0["p|daily"]
    f = lambda zz, keys: np.stack([(zz[f"p|{k}"] - p0) * 1e4 for k in keys], 1)
    R = {f"每 {n} 天": ("every", f(z0, [f"base|{n}|{ph}" for ph in range(n)])) for n in (10, 15, 20)}
    R.update({f"每 {n} 天 + 周五 0.10": ("combo", f(zh, [f"{n}|0.1|{ph}" for ph in range(n)])) for n in (10, 15, 20)})
    R["周五检查 0.05 带"] = ("fri", f(ze, ["周五带 0.05"]))
    R["周五检查 0.075 带"] = ("fri", f(ze, ["周五带 0.075"]))
    R["每周五整本账"] = ("fri", f(zb, ["wk|4"]))
    R["每天检查 0.05 带"] = ("band", f(zs, ["delta 容忍带 0.05｜最多 30 天（错开）"]))
    return R


def compute():
    rows = []
    for part in X.PARTS:
        meta, _, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        perm = _perm(part, w, wins)
        for lab, (grp, Dm) in rules(part).items():
            r = np.random.default_rng(9000)
            K = Dm.shape[1]
            V = np.concatenate([Dm[np.where(w == wv)[0][perm[wv][:, :NB]], r.integers(0, K, size=(DRAWS, NB))].mean(1) for wv in wins])
            rows.append(dict(part=part, rule=lab, grp=grp, mean=float(V.mean()), sd=float(V.std()), q05=float(np.quantile(V, 0.05))))
        print(part, flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "frontier_fri.csv", index=False, encoding="utf-8-sig")
    return F


def fig(F):
    sty = {"every": ("#b3261e", "o"), "combo": ("#2a9d8f", "D"), "fri": ("#2f6db5", "s"), "band": ("#8a6d3b", "^")}
    short = {"每 10 天": "10天", "每 15 天": "15天", "每 20 天": "20天", "每 10 天 + 周五 0.10": "10天+周五", "每 15 天 + 周五 0.10": "15天+周五",
             "每 20 天 + 周五 0.10": "20天+周五", "周五检查 0.05 带": "周五带0.05", "周五检查 0.075 带": "周五带0.075", "每周五整本账": "每周五", "每天检查 0.05 带": "每天带0.05"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, part in zip(axs, ("h1617", "early", "late")):
        g = F[F.part == part]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
        for _, r in g.iterrows():
            col, mk = sty[r.grp]
            ax.scatter([r.sd], [r["mean"]], color=col, marker=mk, s=28, zorder=3)
            ax.annotate(short[r.rule], (r.sd, r["mean"]), xytext=(4, 2), textcoords="offset points", fontsize=6.3, color="#52514e")
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(left=0)
        ax.set_title(PC[part][0], fontsize=9)
        ax.set_xlabel("账与账之间 d 的标准差（bp）")
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=c, marker=m, ls="", ms=6, label=l) for (c, m), l in
          ((sty["every"], "每 N 天（错开）"), (sty["combo"], "每 N 天 + 周五宽带 0.10"), (sty["fri"], "周五这一族（同一天调）"), (sty["band"], "每天检查 0.05 带｜最多 30 天"))]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("100 只同月账的均值–标准差前沿：周五这一族（跟每日对冲比；每本账随机定相位）", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "frontier_fri.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    fig(compute())
    print("saved")
