# -*- coding: utf-8 -*-
"""第 304 步（描述）：柜台压力图——100 只的账，每周最后一个交易日规则自己调了多少股票（去掉到期平仓、起息建仓；只算一半以上合约在场的账）。
读 p3/final_book304/days_{late,h1315}_{band,G,daily}.csv → outputs/report_etf236/pressure304.png
    /Users/yrx/opt/anaconda3/bin/python report/pressure304_figs.py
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
from etf236_figs import _font  # noqa: E402

from src.final_wk257 import last_days  # noqa: E402
from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
D = OUTD / "final_book304"
COL = {"band": "#b3261e", "G": "#6a4c93", "daily": "#9aa5b1"}
LAB = {"band": "只在最后交易日检查的 0.05 带", "G": "贪心 G h0×0.25（新备选）", "daily": "每日对冲（每天）"}


def main():
    _font()
    L = set(last_days().tolist())
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    for ax, part, title in ((axs[0], "late", "2021 年以后起息"), (axs[1], "h1315", "2013–2015 年起息")):
        for mode in ("daily", "band", "G"):
            d = pd.read_csv((OUTD / "final_book307" / "pressure" if mode == "G" else D) / f"days_{part}_{mode}.csv")   # 第 307 步起 G 画 ×0.25
            d = d[d.nbooks_h >= 1500]
            if mode != "daily":
                d = d[d.date.isin(L)]
            x = pd.to_datetime(d.date.astype(str))
            y = d.share_h * 100
            if mode == "daily":
                ax.axhline(y.median(), color=COL[mode], lw=1.2, ls="--", label=f"{LAB[mode]}：中位数 {y.median():.0f}%")
            else:
                ax.plot(x, y, color=COL[mode], lw=1.0, alpha=0.85, marker="o", ms=2.2, label=f"{LAB[mode]}：中位数 {y.median():.0f}%，最多 {y.max():.0f}%")
        ax.set_title(title, fontsize=10)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_ylim(0, 102)
        ax.legend(fontsize=7.4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=1)
    axs[0].set_ylabel("当天规则自己调了的股票占账的比例（%）")
    fig.suptitle("柜台压力：100 只的账，每周最后一个交易日要调多少只（去掉到期平仓、起息建仓；当天所有批次里至少一半合约在场的账一起平均）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "pressure304.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
