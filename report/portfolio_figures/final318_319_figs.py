# -*- coding: utf-8 -*-
"""第 318、319 步：上排 100 只最后的规则加股价变动触发（m = ∞ / 10% / 15% / 20% / 30%），下排 50 只更勤的清零（8 格），相对每日对冲的均值–标准差，四段（前 200 本）。
读 p3/final_book319/、final_book317/、final_book318/ → outputs/report_etf236/final318_319.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.final318_319_figs
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font  # noqa: E402

from src import final_book315 as F315  # noqa: E402
from src import final_book317 as F317  # noqa: E402
from src import final_book318 as F318  # noqa: E402
from src import final_book319 as F319  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = (("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"), ("h1315", "2013–2015"))
C319 = {None: ("#1b2a3a", "s", 70, "最后的规则（不加触发）"), 0.1: ("#b3261e", "o", 34, "+ 股价变动 10% 触发"), 0.15: ("#e09f3e", "o", 34, "+ 15%"),
        0.2: ("#52a675", "o", 34, "+ 20%"), 0.3: ("#2a6f97", "o", 34, "+ 30%")}
C318 = {("u5", 0.25): ("#b3261e", "o"), ("u5", 0.5): ("#b3261e", "^"), ("u7", 0.25): ("#e09f3e", "o"), ("u7", 0.5): ("#e09f3e", "^"),
        ("v5", 0.25): ("#2a6f97", "o"), ("v5", 0.5): ("#2a6f97", "^"), ("v7", 0.25): ("#6a4c93", "o"), ("v7", 0.5): ("#6a4c93", "^")}
LAB318 = {"u5": "统一每 5 天", "u7": "统一每 7 天", "v5": "按波动 5 / 10 / 20 天", "v7": "按波动 7 / 14 / 28 天"}


def main():
    _font()
    B = F315._budgets()
    fig, axs = plt.subplots(2, 4, figsize=(15, 8.2))
    for col, (part, title) in enumerate(PARTS):
        ax = axs[0, col]
        xs = [0.0]
        ax.scatter([0], [0], color="#9aa5b1", marker="*", s=50, zorder=3)
        for m, (c, mk, s, _) in C319.items():
            v = (np.load(F317.OUT / f"book_{part}_100_b0.npz") if m is None else np.load(F319.OUT / f"book_{part}_vol_m{m:g}.npz"))["V"].ravel()
            ax.scatter(v.std(), v.mean(), color=c, marker=mk, s=s, zorder=5, alpha=0.85, edgecolor="#111111" if m is None else c, lw=0.6)
            xs.append(v.std())
        ax2 = axs[1, col]
        xs2 = [0.0]
        ax2.scatter([0], [0], color="#9aa5b1", marker="*", s=50, zorder=3)
        for (sh, mt), (c, mk) in C318.items():
            v = np.load(F318.OUT / f"book_{part}_{sh}_m{mt:g}.npz")["V"].ravel()
            ax2.scatter(v.std(), v.mean(), color=c, marker=mk, s=40, zorder=5, alpha=0.9)
            xs2.append(v.std())
        ys = [p.get_offsets()[0][1] for p in ax.collections[1:]]
        ax.set_xlim(min(xs[1:]) - 1.5, max(xs[1:]) + 1.5); ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
        ax.set_title(f"100 只 · {title}（放大到这几个点附近）", fontsize=9)
        ax.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8); ax.grid(color="#eef0f3", lw=0.6)
        for a, xx_, nm in ((ax2, xs2, "50 只"),):
            xm = max(xx_) * 1.15
            xx = np.linspace(0, xm, 50)
            a.plot(xx, -B[part] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
            a.axhline(0, color="#9aa5b1", lw=0.6)
            a.set_xlim(0, xm)
            a.set_title(f"{nm} · {title}（额度 {B[part]:.1f}）", fontsize=9)
            a.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8)
            a.grid(color="#eef0f3", lw=0.6)
    axs[0, 0].set_ylabel("平均多赚 d（bp / 份）"); axs[1, 0].set_ylabel("平均多赚 d（bp / 份）")
    h1 = [plt.Line2D([], [], color=c, marker=mk, ls="", ms=7, markeredgecolor="#111111" if m is None else c, label=lab) for m, (c, mk, s, lab) in C319.items()]
    h2 = [plt.Line2D([], [], color=c, marker=mk, ls="", ms=7, label=f"{LAB318[sh]} × G h0×{mt:g}") for (sh, mt), (c, mk) in C318.items()]
    h2.append(plt.Line2D([], [], color="#b3261e", ls="--", label="正态近似下尾部平均 = 负的额度（只作参考）"))
    axs[0, 0].legend(handles=h1, loc="lower left", fontsize=7.2, frameon=True, framealpha=0.9)
    fig.legend(handles=h2, loc="lower center", ncol=5, fontsize=7.4, frameon=False)
    fig.suptitle("第 319 步（上，100 只）：最后的规则加股价变动触发；第 318 步（下，50 只）：更勤的清零。相对每日对冲的均值–标准差（每个起息月前 200 本）", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95), h_pad=2.5, w_pad=2.5)
    fig.savefig(OUT / "final318_319.png", dpi=160)
    print("saved")


if __name__ == "__main__":
    main()
