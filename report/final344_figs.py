# -*- coding: utf-8 -*-
"""第 344 步：最后的规则加整本账跟踪损失止损（累计版 / 回撤版，L = 20 / 30 / 40bp），相对每日对冲的均值–标准差，四段（每个起息月前 200 本）。→ outputs/report_etf236/final344.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/final344_figs.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font  # noqa: E402

from src import final_book315 as F315  # noqa: E402
from src import final_book317 as F317  # noqa: E402
from src import final_book344 as F344  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = (("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"), ("h1315", "2013–2015"))
CELLS = [(None, None, "最后的规则（不止损）", "#1b2a3a", "s")] + [("cum", L, f"累计落后 {L}bp 止损", c, "o") for L, c in ((20, "#f2b880"), (30, "#e09f3e"), (40, "#a86b1a"))] + \
        [("dd", L, f"回撤 {L}bp 止损", c, "^") for L, c in ((20, "#9ecae1"), (30, "#2a6f97"), (40, "#163d5c"))]


def main():
    _font()
    B = F315._budgets()
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.8))
    for ax, (part, title) in zip(axs, PARTS):
        xs = [0.0]
        ax.scatter([0], [0], color="#9aa5b1", marker="*", s=50, zorder=3)
        for md, L, lab, c, mk in CELLS:
            v = (np.load(F317.OUT / f"book_{part}_100_b0.npz") if md is None else np.load(F344.OUT / f"book_{part}_{md}_L{float(L):g}.npz"))["V"].ravel()
            ax.scatter(v.std(), v.mean(), color=c, marker=mk, s=70 if md is None else 45, zorder=5, edgecolor="#111111" if md is None else c, lw=0.8, label=lab)
            xs.append(v.std())
        xm = max(xs) * 1.15
        xx = np.linspace(0, xm, 50)
        ax.plot(xx, -B[part] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(0, xm)
        ax.set_title(f"{title}（额度 {B[part]:.1f}）", fontsize=9.5)
        ax.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8)
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("平均多赚 d（bp / 份）")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle("100 只：最后的规则加整本账跟踪损失止损（比每日对冲落后超过 L 就改成每日对冲），相对每日对冲的均值–标准差", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94), w_pad=2.0)
    fig.savefig(OUT / "final344.png", dpi=160)
    print("saved")


if __name__ == "__main__":
    main()
