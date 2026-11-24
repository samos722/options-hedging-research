# -*- coding: utf-8 -*-
"""简化版报告第五节（第 321 步：2013–2015 年起息）的图。读 p3/final_book321/summary321.csv。
    /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_321_figs → outputs/report_simple/f321_frontier.png、f321_bars.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf236_figs import _font  # noqa: E402

OUT = ROOT / "outputs" / "report_simple"
S = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book321" / "summary321.csv")
BUD = 63.3
RULES = ["每天查 0.05 带", "每 10 天", "每 10 天 + 末日 0.10", "每 15 天 + 末日 0.10", "每 20 天 + 末日 0.075", "只在末日查 0.05 带",
         "每 10 天 + 末日 0.05", "每 7 天 + 末日 0.05", "每 5 天 + 末日 0.05"]
STY = {"每天查 0.05 带": ("#8a6d3b", "s"), "只在末日查 0.05 带": ("#c9a66b", "^"), "每 10 天": ("#7a8591", "o"),
       "每 10 天 + 末日 0.10": ("#2f6db5", "D"), "每 15 天 + 末日 0.10": ("#6f9fd8", "d"), "每 20 天 + 末日 0.075": ("#a9c7ec", "v"),
       "每 10 天 + 末日 0.05": ("#1f7a6d", "P"), "每 7 天 + 末日 0.05": ("#2a9d8f", "X"), "每 5 天 + 末日 0.05": ("#7fcdbb", "p")}   # 06:20 改：九条规则各用一种形状
IND = ["只有其他 50", "只有材料化工 50", "只有电子信息 50", "只有装备制造 50", "只有消费 50"]
INDC = {"只有其他 50": "#7a8591", "只有材料化工 50": "#e9a03b", "只有电子信息 50": "#2f6db5", "只有装备制造 50": "#b3261e", "只有消费 50": "#2a9d8f"}


def g(des, rule, col):
    return float(S[(S.design == des) & (S.rule == rule)][col].iloc[0])


def frontier():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.8))
    for ax, des in zip(axs.ravel()[:3], ("6 类各 10", "随机 100", "随机 50")):
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=80, zorder=4)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=6.8)
        for r in RULES:
            c, mk = STY[r]
            ok, okx = bool(S[(S.design == des) & (S.rule == r)].ok.iloc[0]), bool(S[(S.design == des) & (S.rule == r)].okx.iloc[0])
            ax.scatter([g(des, r, "sd")], [g(des, r, "mean")], color=c, marker=mk, s=44, zorder=3, edgecolor=c,
                       facecolor=c if okx else ("white" if not ok else c), linewidth=1.2, alpha=1.0 if (ok or okx) else 0.9)
            if ok and not okx:
                ax.scatter([g(des, r, "sd")], [g(des, r, "mean")], marker="o", s=150, facecolor="none", edgecolor="#b3261e", linewidth=0.8, zorder=2)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_title(f"{des} 只" if not des.startswith("6") else "6 类各 10 只（分散化）", fontsize=9)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_xlabel("账与账之间 PnL 的标准差（bp）")
        ax.set_ylabel("平均 PnL（比每日对冲多赚，bp / 份）")
    ax = axs[1, 1]
    for des in IND:
        for r in RULES:
            c, mk = STY[r]
            ok, okx = bool(S[(S.design == des) & (S.rule == r)].ok.iloc[0]), bool(S[(S.design == des) & (S.rule == r)].okx.iloc[0])
            ax.scatter([g(des, r, "sd")], [g(des, r, "mean")], color=INDC[des], marker=mk, s=30, zorder=3, edgecolor=INDC[des],
                       facecolor=INDC[des] if ok else "white", linewidth=1.0)                  # 06:20 改：同另外三格，实心 = 含股灾过
            if ok and not okx:
                ax.scatter([g(des, r, "sd")], [g(des, r, "mean")], marker="o", s=110, facecolor="none", edgecolor="#b3261e", linewidth=0.8, zorder=2)
    ax.axhline(0, color="#9aa5b1", lw=0.6)
    ax.set_title("单一行业 50 只（颜色 = 行业，形状 = 规则）", fontsize=9)
    ax.grid(color="#eef0f3", lw=0.6)
    ax.set_xlabel("账与账之间 PnL 的标准差（bp）")
    hi = [plt.Line2D([], [], color=INDC[d], marker="o", ls="", ms=6, label=d.replace("只有", "").replace(" 50", "")) for d in IND]
    ax.legend(handles=hi, fontsize=6.6, loc="lower right", title="行业", title_fontsize=6.6)
    hs = [plt.Line2D([], [], color=STY[r][0], marker=STY[r][1], ls="", ms=7, label=r) for r in RULES]
    hs.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 没打平"))
    hs.append(plt.Line2D([], [], color="#b3261e", marker="o", ls="", ms=10, markerfacecolor="none", label="红圈 = 含股灾过、去掉股灾不过"))
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7.0, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("起息 2013-2015（2015 年大涨和股灾，没参与挑选）：平均-标准差；实心 = 含股灾打平，实心且没有红圈 = 稳过（去掉股灾也过）；每月 500 本账", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    fig.savefig(OUT / "f321_frontier.png", dpi=170)
    plt.close(fig)


def bars():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, des in zip(axs, ("6 类各 10", "随机 100")):
        x = np.arange(len(RULES))
        for k, (col, c, lab) in enumerate((("mean", "#2f6db5", "平均 PnL"), ("cvar05", "#b3261e", "最差 5% 的平均"),
                                            ("cvar05_x", "#f1a7a1", "最差 5% 的平均（去掉股灾）"))):
            v = [g(des, r, col) for r in RULES]
            ax.bar(x + (k - 1) * 0.27, v, 0.25, color=c, label=lab, zorder=3)
            for xx, vv in zip(x + (k - 1) * 0.27, v):
                ax.text(xx, vv + (3 if vv >= 0 else -3), f"{vv:.0f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=5.2, color="#52514e")
        ax.axhline(-BUD, color="#b3261e", lw=1.0, ls="--", zorder=4)
        ax.text(len(RULES) - 0.5, -BUD + 4, "额度 -63.3", ha="right", color="#b3261e", fontsize=6.8)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace(" + ", "\n+ ").replace("查 0.05 带", "查\n0.05 带") for r in RULES], fontsize=6.2)
        ax.set_title("6 类各 10 只（分散化）" if des.startswith("6") else "随机 100 只", fontsize=9)
        ax.grid(axis="y", color="#eef0f3", lw=0.6, zorder=0)
    axs[0].set_ylabel("bp / 份（比每日对冲）")
    axs[0].legend(fontsize=6.8, loc="lower left")
    fig.suptitle("起息 2013-2015：各规则的平均和尾部（右边三条的格子来自第 281b 步，第 289b 步看了 2013-2015 年才挑出来，这一段对它们不算样本外）", fontsize=9.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "f321_bars.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    frontier()
    bars()
    print("saved")
