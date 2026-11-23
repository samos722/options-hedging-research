# -*- coding: utf-8 -*-
"""简化版报告第 309 / 309b 步那一页的图。读 p3/final_book309/summary309.csv。
    /Users/yrx/opt/anaconda3/bin/python report/simple_book_309_figs.py → outputs/report_simple/f309_frontier.png、f309_picks.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf236_figs import _font  # noqa: E402

OUT = ROOT / "outputs" / "report_simple"
S = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book309" / "summary309.csv")
PL = {"h1617": "起息 2016-2017", "early": "起息 2018-2020", "late": "起息 2021 年以后", "h1315": "起息 2013-2015"}
BUD = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}
PICKS = {50: ["因子 k3d h₀×0.25", "论文版 k3d γ3000"], 100: ["因子 k1d h₀×0.25", "论文版 k3d γ3000"]}
REFS = ["原来的 G h₀×0.25", "只在末日查 0.05 带"]


def fam(rule):
    if rule.startswith("因子"):
        return ("贪心 + 因子风险（保留残差）", "#2a9d8f", "D") if "d h" in rule else ("贪心 + 因子风险（残差记 0）", "#e9a03b", "D")
    if rule.startswith("论文版"):
        return ("论文版（保留残差）", "#2f6db5", "o") if "d γ" in rule else ("论文版（残差记 0）", "#9fc3e8", "o")
    if rule.startswith("原来的 G"):
        return ("原来的贪心 G（样本协方差）", "#1b2a3a", "X")
    return ("只在末日查 0.05 带", "#8a6d3b", "^")


def frontier():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6), sharey="col")
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early")):
            ax = axs[i, j]
            g = S[(S.n == nb) & (S.part == part)]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=80, zorder=4)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=6.8)
            for _, r in g.iterrows():
                lab, col, mk = fam(r.rule)
                ax.scatter([r.sd], [r["mean"]], marker=mk, s=34, zorder=3, edgecolor=col, linewidth=1.1,
                           facecolor=col if r.ok else "white")
            for rule in PICKS[nb]:
                r = g[g.rule == rule]
                if len(r):
                    ax.annotate("选中", (float(r.sd.iloc[0]), float(r["mean"].iloc[0])), xytext=(5, 4), textcoords="offset points", fontsize=6.6, color="#b3261e")
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_title(f"{PL[part]}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            ax.set_xlabel("账与账之间 PnL 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均 PnL（比每日对冲多赚，bp / 份）")
    seen, hs = set(), []
    for rule in S.rule.unique():
        lab, col, mk = fam(rule)
        if lab not in seen:
            seen.add(lab)
            hs.append(plt.Line2D([], [], color=col, marker=mk, ls="", ms=7, markerfacecolor=col, label=lab))
    hs.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 这一段没打平"))
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7.2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("第 309 / 309b 步：2016-2020 两段（选格子用）的平均–标准差；随机 50 / 100 只，每月 200 本账", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(OUT / "f309_frontier.png", dpi=170)
    plt.close(fig)


def picks():
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    parts = ["h1617", "early", "late", "h1315"]
    for i, nb in enumerate((50, 100)):
        rules = PICKS[nb] + REFS
        cols = ["#2a9d8f", "#2f6db5", "#1b2a3a", "#8a6d3b"]
        for j, (col, ttl) in enumerate((("mean", "平均 PnL"), ("cvar05", "最差 5% 的账的平均"))):
            ax = axs[i, j]
            x = np.arange(len(parts))
            w = 0.2
            for k, (rule, c) in enumerate(zip(rules, cols)):
                v = [float(S[(S.n == nb) & (S.part == p) & (S.rule == rule)][col].iloc[0]) for p in parts]
                lab = rule.replace("因子 ", "贪心 + 因子 ").replace("h₀", "h0")
                ax.bar(x + (k - 1.5) * w, v, w * 0.92, color=c, label=lab, zorder=3)
                for xx, vv in zip(x + (k - 1.5) * w, v):
                    ax.text(xx, vv + (2 if vv >= 0 else -2), f"{vv:.0f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=5.4, color="#52514e")
            if col == "cvar05":
                for xx, p in zip(x, parts):
                    ax.plot([xx - 0.45, xx + 0.45], [-BUD[p]] * 2, color="#b3261e", lw=1.0, ls="--", zorder=4)
                ax.text(0.01, 0.02, "红线 = 每段的额度", transform=ax.transAxes, color="#b3261e", fontsize=6.5)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels([PL[p].replace("起息 ", "") for p in parts], fontsize=7.2)
            ax.set_title(f"{nb} 只：{ttl}（bp / 份）", fontsize=8.8)
            ax.grid(axis="y", color="#eef0f3", lw=0.6, zorder=0)
        axs[i, 0].legend(loc="upper left", fontsize=6.6)
    fig.suptitle("选中的格子在四段上的结果（2021 年以后、2013-2015 没参与挑选）；都是跟每日对冲比", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "f309_picks.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    frontier()
    picks()
    print("saved")
