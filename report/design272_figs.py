# -*- coding: utf-8 -*-
"""第 272 步报告的图：不同抽法的账，均值–标准差（每 10 天 → 每 10 天 + 最后交易日 0.10；最后交易日 0.05 带），三段。
    /Users/yrx/opt/anaconda3/bin/python report/design272_figs.py → outputs/report_etf236/frontier_design.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font, PC  # noqa: E402

from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
DES = {"随机 50": ("#1b2a3a", "随机50"), "随机 100": ("#7a8794", "随机100"), "6 类各 10": ("#2a9d8f", "6类各10"),
       "只有其他 50": ("#e9a03b", "其他"), "只有材料化工 50": ("#8a6d3b", "材料化工"), "只有电子信息 50": ("#b3261e", "电子信息"),
       "只有装备制造 50": ("#2f6db5", "装备制造"), "只有消费 50": ("#9b59b6", "消费")}
RULE = {"每 10 天": "o", "每 10 天 + 0.10": "D", "最后交易日 0.05 带": "s"}


def main():
    _font()
    S = pd.read_csv(OUTD / "final_design272" / "summary.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    for j, part in enumerate(("h1617", "early", "late")):
        ax = axs[j]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
        for des, (c, short) in DES.items():
            g = S[S.design == des].set_index("rule")
            b = g.loc["每 10 天 + 0.10"]
            for rule, mk in RULE.items():
                r = g.loc[rule]
                ax.scatter([r[f"sd_{part}"]], [r[f"mean_{part}"]], color=c, marker=mk, s=26, zorder=3)
            ax.annotate(short, (b[f"sd_{part}"], b[f"mean_{part}"]), xytext=(3, 3), textcoords="offset points", fontsize=6.3, color=c)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(left=0)
        ax.set_title(PC[part][0], fontsize=9)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_xlabel("账与账之间 d 的标准差（bp）")
        if j == 0:
            ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color="#52514e", marker=m, ls="", ms=6, label=l) for l, m in RULE.items()]
    hs += [plt.Line2D([], [], color=c, marker="o", ls="", ms=6, label=s) for c, s in DES.values()]
    fig.legend(handles=hs, loc="lower center", ncol=11, fontsize=7.2, frameon=False)
    fig.suptitle("不同抽法的账，各规则相对每日对冲的均值–标准差（6 组随机相位的平均；0.05 带没有相位）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(OUT / "frontier_design.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
