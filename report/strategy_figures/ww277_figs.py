# -*- coding: utf-8 -*-
"""第 277、279 步报告的图：只在每周最后一个交易日检查的 WW 带（γ 0.1～10000）和固定 0.05 带的均值–标准差，50、100 只 × 三段。
    /Users/yrx/opt/anaconda3/bin/python -m report.ww277_figs → outputs/report_etf236/frontier_ww.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font, PC  # noqa: E402

from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"


def main():
    _font()
    S = pd.concat([pd.read_csv(OUTD / "final_ww277" / "summary.csv"), pd.read_csv(OUTD / "final_ww277" / "summary_lo.csv")])
    S = S.drop_duplicates(["rule", "n"])
    ww = S[S.rule.str.startswith("WW")].copy()
    ww["g"] = ww.rule.str.replace("WW γ", "").astype(float)
    ww = ww.sort_values("g")
    fx = S[S.rule.str.startswith("固定")]
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.2))
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early", "late")):
            ax = axs[i, j]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            g = ww[ww.n == nb]
            ax.plot(g[f"sd_{part}"], g[f"mean_{part}"], color="#2f6db5", lw=0.8, alpha=0.7)
            ax.scatter(g[f"sd_{part}"], g[f"mean_{part}"], color="#2f6db5", marker="s", s=22, zorder=3)
            for _, r in g.iterrows():
                ax.annotate(f"{r.g:g}", (r[f"sd_{part}"], r[f"mean_{part}"]), xytext=(3, 2), textcoords="offset points", fontsize=6.2, color="#52514e")
            f = fx[fx.n == nb]
            ax.scatter(f[f"sd_{part}"], f[f"mean_{part}"], color="#b3261e", marker="o", s=34, zorder=4)
            ax.annotate("固定 0.05", (f[f"sd_{part}"].iloc[0], f[f"mean_{part}"].iloc[0]), xytext=(4, -9), textcoords="offset points", fontsize=6.5, color="#b3261e")
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(left=0)
            ax.set_title(f"{PC[part][0]}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    fig.suptitle("只在每周最后一个交易日检查：WW 带（蓝，点旁数字 = γ_风险）和固定 0.05 带（红），相对每日对冲", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "frontier_ww.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
