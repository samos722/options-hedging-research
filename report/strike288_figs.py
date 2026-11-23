# -*- coding: utf-8 -*-
"""第 288、294 步报告的图：推荐规则换行权价（1 年期 call，实值 90% / 平值 / 虚值 110%），各规则相对同一行权价每日对冲的均值–标准差，
50、100 只 × 三段；每条线按 90% → 100% → 110% 连起来。虚线 = 平均 − 1.645 × 标准差 = −41.5（正态近似下的尾部线，线以上大致过）。
    /Users/yrx/opt/anaconda3/bin/python report/strike288_figs.py → outputs/report_etf236/frontier_strike.png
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

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font, PC  # noqa: E402

from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
RULES = (("每 10 天", "#7a8794", "o"), ("每 10 天 + 最后交易日 0.10", "#2a9d8f", "s"),
         ("每 15 天 + 最后交易日 0.10", "#2f6db5", "D"), ("只在最后交易日检查的 0.05 带", "#b3261e", "^"))
KS = ("K90", "K100", "K110")
KL = {"K90": "90%", "K100": "100%", "K110": "110%"}


def main():
    _font()
    G = pd.read_csv(OUTD / "final_strike288" / "summary.csv")
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.2))
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early", "late")):
            ax = axs[i, j]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            xs = []
            for lab, col, mk in RULES:
                g = G[(G.n == nb) & (G.part == part) & (G.rule == lab)].set_index("K").loc[list(KS)]
                ax.plot(g["sd"], g["mean"], color=col, lw=0.9, alpha=0.8)
                ax.scatter(g["sd"], g["mean"], color=col, marker=mk, s=[14, 34, 14], zorder=3)
                xs += list(g["sd"])
                for k in ("K90", "K110"):
                    ax.annotate(KL[k], (g.loc[k, "sd"], g.loc[k, "mean"]), xytext=(3, 2), textcoords="offset points", fontsize=5.8, color=col)
            if nb == 100:
                # 第 307 步起画新备选 G h₀×0.25：平值 = 第 305 步的账，实值 / 虚值 = 第 307 步的账
                pts = {}
                for k in KS:
                    f = OUTD / "final_book305" / f"book_{part}_100_G_0.25.npz" if k == "K100" else OUTD / "final_book307" / "strike" / f"book_{k}_{part}_G.npz"
                    Vg = np.load(f)["V"].ravel()
                    pts[k] = (Vg.std(), Vg.mean())
                xg = [pts[k][0] for k in KS]; yg = [pts[k][1] for k in KS]
                ax.plot(xg, yg, color="#6a4c93", lw=0.9, alpha=0.8)
                ax.scatter(xg, yg, color="#6a4c93", marker="P", s=[14, 34, 14], zorder=3)
                for k in ("K90", "K110"):
                    ax.annotate(KL[k], pts[k], xytext=(3, 2), textcoords="offset points", fontsize=5.8, color="#6a4c93")
                xs += xg
            xm = max(xs) * 1.08
            xx = np.linspace(0, xm, 50)
            ax.plot(xx, -41.5 + 1.645 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(0, xm)
            ax.set_ylim(-5, None)
            ax.set_title(f"{PC[part][0]}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="-", ms=5, label=lab) for lab, col, mk in RULES]
    hs += [plt.Line2D([], [], color="#6a4c93", marker="P", ls="-", ms=5, label="贪心 G h0×0.25（100 只备选，第 307 步）")]
    hs += [plt.Line2D([], [], color="#b3261e", ls="--", label="平均 - 1.645 × 标准差 = -41.5（线以上尾部大致过）")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.2, frameon=False)
    fig.suptitle("换行权价：各规则相对同一行权价每日对冲的均值–标准差（每条线 = 实值 90% → 平值（大点）→ 虚值 110%）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(OUT / "frontier_strike.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
