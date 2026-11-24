# -*- coding: utf-8 -*-
"""第 293c、293b 步报告的图：幸存者偏差——同一批次、同一种子抽账，只用 711 只（空心）→ 加上 2019 年以后退市的深市股票（实心），各规则相对每日对冲的均值–标准差。
50、100 只 × 三段；100 只另画贪心 G h₀×0.5（第 293b 步，有就画）。虚线 = 平均 − 1.645 × 标准差 = −41.5。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.delist293_figs → outputs/report_etf236/frontier_delist.png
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

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font, PC  # noqa: E402

from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
RULES = (("每 10 天 + 最后交易日 0.10", "#2a9d8f", "s"), ("每 15 天 + 最后交易日 0.10", "#2f6db5", "D"),
         ("每 20 天 + 最后交易日 0.075", "#e9a03b", "v"), ("每 15 天 + 最后交易日 0.075", "#7a8794", "o"),
         ("只在最后交易日检查的 0.05 带", "#b3261e", "^"))


def main():
    _font()
    G = pd.read_csv(OUTD / "final_delist293" / "c" / "summary.csv")      # 第 293c 步（改正后的数据）
    f2 = OUTD / "final_book293b" / "c" / "summary.csv"
    G2 = pd.read_csv(f2) if f2.exists() else None
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.2))
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early", "late")):
            ax = axs[i, j]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            xs = []
            items = [(lab, col, mk, G[(G.part == part) & (G.rule == lab) & (G.n == nb)].set_index("pool")) for lab, col, mk in RULES]
            if G2 is not None and nb == 100:
                g = G2[(G2.part == part) & (G2.rule == "G")]
                if len(g) == 2:
                    items.append(("贪心 G h0×0.5（第 293b 步）", "#6a4c93", "P", g.assign(pool=g["pool"].map({"711": "711", "all": "711+退市"})).set_index("pool")))
            for lab, col, mk, g in items:
                a, b = g.loc["711"], g.loc["711+退市"]
                ax.scatter(a["sd"], a["mean"], facecolor="white", edgecolor=col, marker=mk, s=36, zorder=4, lw=1.1)
                ax.scatter(b["sd"], b["mean"], color=col, marker=mk, s=36, zorder=5)
                ax.annotate("", xy=(b["sd"], b["mean"]), xytext=(a["sd"], a["mean"]), arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
                xs += [a["sd"], b["sd"]]
            xm = max(xs) * 1.1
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
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="", ms=6, label=lab) for lab, col, mk in RULES]
    if G2 is not None:
        hs.append(plt.Line2D([], [], color="#6a4c93", marker="P", ls="", ms=6, label="贪心 G h0×0.5（100 只，第 293b 步）"))
    hs += [plt.Line2D([], [], color="#555555", marker="o", ls="", ms=6, markerfacecolor="white", label="空心 = 只用 711 只，实心 = 加上退市股"),
           plt.Line2D([], [], color="#b3261e", ls="--", label="平均 - 1.645 × 标准差 = -41.5（线以上尾部大致过）")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.2, frameon=False)
    fig.suptitle("幸存者偏差：加上 2019 年以后退市的深市股票以后，各规则相对每日对冲的均值–标准差怎么动（同一批次、同一种子）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(OUT / "frontier_delist.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
