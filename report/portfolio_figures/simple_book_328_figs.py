# -*- coding: utf-8 -*-
"""简化版报告第七节（第 328 步：随机 50 / 100 只上每 5、7 天 + 末日 0.05，四段，6 组错开日子）的图。读 p3/final_book328/phases328.csv。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_328_figs → outputs/report_simple/f328.png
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
PARTS = ["h1617", "early", "late", "h1315"]
PL = {"h1617": "起息 2016-2017", "early": "起息 2018-2020", "late": "起息 2021 年以后", "h1315": "起息 2013-2015"}
BUD = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}
STY = {(100, "每 5 天 + 末日 0.05"): ("#1f7a6d", "p"), (100, "每 7 天 + 末日 0.05"): ("#2a9d8f", "X"),
       (50, "每 5 天 + 末日 0.05"): ("#b3261e", "p"), (50, "每 7 天 + 末日 0.05"): ("#e9a03b", "X")}


def main():
    P = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book328" / "phases328.csv")
    keys = [k for k in STY if len(P[(P.nb == k[0]) & (P.rule == k[1])])]
    fig, axs = plt.subplots(2, 4, figsize=(11, 6.6), gridspec_kw=dict(height_ratios=(1, 1.15)))
    y = np.arange(len(keys))[::-1]
    for c, part in enumerate(PARTS):
        ax = axs[0, c]
        for yy, kk in zip(y, keys):
            g = P[(P.nb == kk[0]) & (P.rule == kk[1]) & (P.part == part)]
            if not len(g):
                continue
            ax.scatter(g.cvar05, [yy + 0.12] * len(g), s=16, color="#2f6db5", zorder=3, label="含大行情" if yy == y[0] else None)
            if part != "h1617":
                ax.scatter(g.cvar05_x, [yy - 0.12] * len(g), s=16, marker="D", facecolor="white", edgecolor="#e9a03b", zorder=3, label="去掉大行情" if yy == y[0] else None)
        ax.axvline(-BUD[part], color="#b3261e", lw=1.0, ls="--")
        gp = P[P.part == part]
        lo = min(gp.cvar05.min(), gp.cvar05_x.min() if part != "h1617" else 0, -BUD[part]) - 8
        hi = max(gp.cvar05.max(), gp.cvar05_x.max() if part != "h1617" else -99, 0) + 6
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(f"{PL[part]}（额度 -{BUD[part]:.1f}）", fontsize=8.5)
        ax.grid(axis="x", color="#eef0f3", lw=0.6)
        ax.set_xlabel("最差 5% 的账的平均（bp / 份）", fontsize=7.2)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{k[0]} 只：{k[1].replace(' + 末日 0.05', '')}" for k in keys] if c == 0 else [""] * len(keys), fontsize=7)
        ax.set_ylim(-0.6, len(keys) - 0.4)
        ax = axs[1, c]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=70, zorder=4)
        for kk in keys:
            g = P[(P.nb == kk[0]) & (P.rule == kk[1]) & (P.part == part) & (P.k == 0)]
            if not len(g):
                continue
            col, mk = STY[kk]
            t = g.iloc[0]
            ax.scatter([t.sd], [t["mean"]], marker=mk, s=46, edgecolor=col, facecolor=col if t.okx else "white", linewidth=1.2, zorder=3)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_xlabel("账与账之间 PnL 的标准差（bp）", fontsize=7.2)
        if c == 0:
            ax.set_ylabel("平均 PnL（比每日对冲，bp / 份）", fontsize=7.2)
    h, l = axs[0, 1].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=STY[k][0], marker=STY[k][1], ls="", ms=7, label=f"{k[0]} 只：{k[1]}") for k in keys]
    h.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 这一段不稳过"))
    h.append(plt.Line2D([], [], color="#1b2a3a", marker="*", ls="", ms=8, label="每日对冲（原点）"))
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("第 328 步：随机 50 / 100 只（上：6 组错开日子的尾部，红虚线 = 额度；下：平均-标准差，原来那组错开日子）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(OUT / "f328.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    main()
    print("saved")
