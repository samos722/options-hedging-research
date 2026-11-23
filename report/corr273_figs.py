# -*- coding: utf-8 -*-
"""第 273 步报告的图：各合约偏离盈亏的截面平均两两相关，按行情分组（每 10 天 vs 最后交易日 0.05 带，三段）。
    /Users/yrx/opt/anaconda3/bin/python report/corr273_figs.py → outputs/report_etf236/corr_regime.png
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
REG = ["平常", "前 5 天大跌", "前 5 天大涨", "当晚大跌", "当晚大涨"]


def main():
    _font()
    G = pd.concat([pd.read_csv(OUTD / "final_corr273" / f"daily_{p}.csv") for p in ("h1617", "early", "late")])
    g = G[(G.group == "全批") & (G.comp == "全部")]
    A = g.groupby(["rule", "part", "regime"]).agg(rw=("rho_sum", "sum"), w=("w_sum", "sum"))
    A["rho"] = A.rw / A.w
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    col = {"每 10 天": "#b3261e", "最后交易日 0.05 带": "#2f6db5"}
    for j, part in enumerate(("h1617", "early", "late")):
        ax = axs[j]
        x = np.arange(len(REG))
        for i, (rule, c) in enumerate(col.items()):
            v = [A.loc[(rule, part, r), "rho"] for r in REG]
            ax.bar(x + (i - 0.5) * 0.38, v, width=0.36, color=c, label=rule)
            for xx, vv in zip(x + (i - 0.5) * 0.38, v):
                ax.text(xx, vv + 0.005, f"{vv:.2f}", ha="center", fontsize=6.5, color="#52514e")
        ax.set_xticks(x)
        ax.set_xticklabels(REG, fontsize=7.5, rotation=20)
        ax.set_title(PC[part][0], fontsize=9)
        ax.grid(axis="y", color="#eef0f3", lw=0.6)
        if j == 0:
            ax.set_ylabel("各合约偏离盈亏的平均两两相关")
    axs[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("大涨大跌以后，各合约偏离 δ 的盈亏一起动（每批约 540～710 份合约，按偏离平方加权）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "corr_regime.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
