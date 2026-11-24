# -*- coding: utf-8 -*-
"""第 312 步的均值–标准差图：100 只的账，每本账相对每日对冲的 d（bp / 份），x = 账与账之间的标准差，y = 平均。
每条线是一种解法在 h₀×0.5、h₀×0.25 上的两个点（贪心 G、近似精确解 G*-只数最少、G*-成本最小）；原点 = 每日对冲。每批 4 本账。
    /Users/yrx/opt/anaconda3/bin/python -m report.book312_figs   → outputs/report_book312/frontier.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book312" / "summary.csv"
OUT = ROOT / "outputs" / "report_book312"
PARTS = [("h1315", "2013–2015 年起息"), ("h1617", "2016–2017 年起息"), ("early", "2018–2020 年起息"), ("late", "2021 年以后起息")]
FAM = [("G", "贪心 G（每轮调 10%）", "#595959"), ("G*-count", "近似精确解：调的只数最少", "#0072B2"), ("G*-cost", "近似精确解：调仓成本最小", "#E69F00")]


def main():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    S = pd.read_csv(SRC)
    S = S[S.n == 100]
    S = S[~((S.rule == "G") & (S.obj == "cost"))]          # G 在两种目标的任务里各算了一次（同一批账、结果一样），只画一次
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7))
    for j, (part, title) in enumerate(PARTS):
        ax = axes[j]
        g = S[S.part == part]
        for key, lab, col in FAM:
            h = g[g.rule == key].sort_values("mult")
            ax.plot(h["sd"], h["mean"], color=col, lw=2, label=lab if j == 0 else None, zorder=2)
            for mk, mu in (("o", 0.5), ("s", 0.25)):            # 圆点 = h0×0.5，方块 = h0×0.25（不在点旁写字，免得三条线的字叠在一起）
                r = h[h.mult == mu]
                ax.plot(r["sd"], r["mean"], marker=mk, ms=6, color=col, mec="white", mew=1.0, ls="none", zorder=3)
        ax.plot([0], [0], marker="x", ms=7, color="#2a2a2a", ls="none", label="每日对冲（原点）" if j == 0 else None)
        if j == 0:
            ax.plot([], [], marker="o", ms=6, color="#2a2a2a", ls="none", label="圆点：阈值 h0×0.5")
            ax.plot([], [], marker="s", ms=6, color="#2a2a2a", ls="none", label="方块：阈值 h0×0.25")
        ax.margins(x=0.12, y=0.12)
        ax.axhline(0, color="#c8c8c8", lw=0.8, zorder=0)
        ax.set_title(f"100 只的账｜{title}", fontsize=9)
        ax.set_xlabel("账与账之间的标准差（bp / 份）")
        if j == 0:
            ax.set_ylabel("平均比每日对冲多赚（bp / 份）")
    fig.legend(loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("第 312 步：贪心 G vs 每个检查日用整数规划（SCIP，1 秒）解调哪几只（同一批账，每批 4 本；×0.5、×0.25 = 阈值 h0 的倍数）", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "frontier.png", dpi=170)
    print(OUT / "frontier.png")


if __name__ == "__main__":
    main()
