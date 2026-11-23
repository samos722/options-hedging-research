# -*- coding: utf-8 -*-
"""简化版报告第六节（第 324 步：换 6 组错开日子）的图。读 p3/final_book324/phases324.csv。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/simple_book_324_figs.py → outputs/report_simple/f324.png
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
P = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book324" / "phases324.csv")
PARTS = ["h1617", "early", "late", "h1315"]
PL = {"h1617": "起息 2016-2017", "early": "起息 2018-2020", "late": "起息 2021 年以后", "h1315": "起息 2013-2015"}
BUD = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}


def main():
    keys = list(dict.fromkeys(zip(P.design, P.rule)))
    lab = [f"{d.replace('只有', '').replace(' 50', ' 50 只').replace('6 类各 10', '6 类各 10 只')}：{r.replace('h₀', 'h0')}" for d, r in keys]
    fig, axs = plt.subplots(1, 4, figsize=(11, 0.42 * len(keys) + 2.0), sharey=True)
    y = np.arange(len(keys))[::-1]
    for ax, part in zip(axs, PARTS):
        for yy, (d, r) in zip(y, keys):
            g = P[(P.design == d) & (P.rule == r) & (P.part == part)]
            if not len(g):
                continue
            ax.scatter(g.cvar05, [yy + 0.12] * len(g), s=16, color="#2f6db5", zorder=3, label="含大行情" if yy == y[0] else None)
            if part != "h1617":
                ax.scatter(g.cvar05_x, [yy - 0.12] * len(g), s=16, marker="D", facecolor="white", edgecolor="#e9a03b", zorder=3,
                           label="去掉大行情" if yy == y[0] else None)
            k0 = g[g.k == 0]
            if len(k0):
                ax.scatter(k0.cvar05, [yy + 0.12], s=40, facecolor="none", edgecolor="#1b2a3a", lw=0.8, zorder=4)
        ax.axvline(-BUD[part], color="#b3261e", lw=1.0, ls="--")
        ax.text(-BUD[part], len(keys) - 0.4, f" 额度 -{BUD[part]:.1f}", color="#b3261e", fontsize=6.5, va="bottom")
        ax.set_title(PL[part], fontsize=8.8)
        gp = P[P.part == part]
        lo = min(gp.cvar05.min(), gp.cvar05_x.min() if part != "h1617" else 0, -BUD[part]) - 8
        hi = max(gp.cvar05.max(), gp.cvar05_x.max() if part != "h1617" else -99, 0) + 6
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", color="#eef0f3", lw=0.6)
        ax.set_xlabel("最差 5% 的账的平均（bp / 份）", fontsize=7.5)
        for yy in y:
            ax.axhline(yy, color="#f3f4f6", lw=0.5, zorder=0)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(lab, fontsize=7)
    axs[0].set_ylim(-0.6, len(keys) - 0.1)
    h, l = axs[1].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#1b2a3a", marker="o", ls="", ms=7, markerfacecolor="none", label="黑圈 = 原来那组错开日子"))
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("第 324 步：每条规则换 6 组错开日子，四段尾部；点在红虚线左边就不过", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(OUT / "f324.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    main()
    print("saved")
