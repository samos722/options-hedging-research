# -*- coding: utf-8 -*-
"""简化版报告第五节里第 323 步的图：2014 年起息的合约，逐月的损益差（累计）和成交之后 5 天的股价。
    /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_323_figs → outputs/report_simple/f323.png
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
D = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book323"
M = pd.read_csv(D / "month323.csv")
T = pd.read_csv(D / "trades323.csv", dtype={"cohort": str})
NM = {"band": ("每天查 0.05 带", "#8a6d3b"), "e10": ("每 10 天", "#7a8591"), "e10h05": ("每 10 天 + 末日 0.05", "#1f7a6d"), "daily": ("每日对冲", "#1b2a3a")}


def main():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    for key in ("band", "e10", "e10h05"):
        g = M[M.rule == key].sort_values("month")
        g = g[g.month <= 201612]
        x = pd.to_datetime(g.month.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)   # 06:20 改：累计值含当月，画在月末
        ax.plot(x, g.dd.cumsum(), color=NM[key][1], lw=1.8, label=NM[key][0])
    ax.axvspan(pd.Timestamp("2015-06-15"), pd.Timestamp("2015-09-30"), color="#f1a7a1", alpha=0.35, lw=0)
    ax.axvspan(pd.Timestamp("2014-11-01"), pd.Timestamp("2015-06-12"), color="#e6eef8", alpha=0.6, lw=0)
    ax.axhline(0, color="#9aa5b1", lw=0.6)
    ax.set_title("2014 年起息的合约：比每日对冲多赚的，按月累计（bp / 份）\n浅蓝 = 2014-11 到 2015-06 的大涨，浅红 = 股灾", fontsize=8.6)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(color="#eef0f3", lw=0.6)
    ax = axs[1]
    g = T[T.cohort == "2014"].set_index("rule")
    keys = ["band", "e10", "e10h05", "daily"]
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [g.loc[k, "f5_sell"] for k in keys], 0.38, color="#b3261e", label="卖出之后 5 天", zorder=3)
    ax.bar(x + 0.2, [g.loc[k, "f5_buy"] for k in keys], 0.38, color="#2f6db5", label="买入之后 5 天", zorder=3)
    for xx, k in zip(x, keys):
        ax.text(xx - 0.2, g.loc[k, "f5_sell"] + 0.05, f"{g.loc[k, 'f5_sell']:.1f}", ha="center", fontsize=6.5)
        ax.text(xx + 0.2, g.loc[k, "f5_buy"] + 0.05, f"{g.loc[k, 'f5_buy']:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([NM[k][0].replace(" + ", "\n+ ").replace("查 0.05", "查\n0.05") for k in keys], fontsize=7)
    ax.set_title(f"2014 年起息：成交之后 5 天股价平均涨跌（%）\n成交那天股价平均涨跌幅：带 {g.loc['band', 'absr0']:.1f}%，每 10 天 {g.loc['e10', 'absr0']:.1f}%", fontsize=8.6)
    ax.legend(fontsize=7)
    ax.grid(axis="y", color="#eef0f3", lw=0.6, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "f323.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    main()
    print("saved")
