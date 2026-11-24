# -*- coding: utf-8 -*-
"""第 305、306 步：贪心 G 族（h₀ × 0.125～2.0）的均值–标准差前沿，50、100 只 × 四段，并画 0.05 带。
账：G = src.final_book305._book（新格子在 p3/final_book305/，×0.5～2.0 在第 283e / 292 步）；0.05 带 = 第 283e / 292 步。→ outputs/report_etf236/gfam305.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.gfam305_figs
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

from src import final_book305 as F5  # noqa: E402
from src.final_book283 import MULTS  # noqa: E402
from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = (("h1315", "2013–2015（样本外）"), ("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"))


def _band(part, nb):
    f = OUTD / "final_book292" / f"book_{nb}_band.npz" if part == "h1315" else OUTD / "final_book283" / "e" / f"book_{part}_{nb}_band.npz"
    return np.load(f)


def main():
    _font()
    mults = sorted(set(F5.NEW) | set(MULTS))
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.4))
    for i, nb in enumerate((50, 100)):
        for j, (part, title) in enumerate(PARTS):
            ax = axs[i, j]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            pts = []
            for mt in mults:
                z = F5._book(part, nb, mt)
                if z is None:
                    continue
                V = z["V"].ravel()
                pts.append((mt, V.std(), V.mean(), z["Tr"].mean()))
            x = [p[1] for p in pts]; y = [p[2] for p in pts]
            ax.plot(x, y, color="#6a4c93", lw=1.1, marker="o", ms=3.5, zorder=4)
            off = {0.125: (-6, -11), 0.25: (-4, 7), 1.0: (5, 2), 2.0: (5, 2)}
            for mt, sx, sy, tr in pts:
                if mt in off:
                    ax.annotate(f"×{mt:g}（{tr:.0f} 次）", (sx, sy), xytext=off[mt], textcoords="offset points", fontsize=6.3, color="#444444",
                                ha="right" if mt in (0.125, 0.25) else "left")
            for mt, sx, sy, _ in pts:
                if mt == 0.25:
                    ax.scatter(sx, sy, color="#6a4c93", marker="*", s=130, zorder=6)
                if mt == 0.5:
                    ax.scatter(sx, sy, facecolor="white", edgecolor="#6a4c93", marker="o", s=46, zorder=6, lw=1.2)
            zb = _band(part, nb)
            Vb = zb["V"].ravel()
            ax.scatter(Vb.std(), Vb.mean(), color="#b3261e", marker="^", s=48, zorder=6)
            xs = x + [Vb.std()]
            xm = max(xs) * 1.12
            xx = np.linspace(0, xm, 50)
            ax.plot(xx, -41.5 + 1.645 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(0, xm)
            ax.set_title(f"{title}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color="#6a4c93", marker="o", ms=4, lw=1.1, label="贪心 G 族：h0 × 0.125 → 2.0（括号 = 一年次数；越往右越松）"),
          plt.Line2D([], [], color="#6a4c93", marker="*", ls="", ms=10, label="G h0×0.25（事先的选法在九格里选中，第 306 步）"),
          plt.Line2D([], [], markerfacecolor="white", markeredgecolor="#6a4c93", marker="o", ls="", ms=6, label="G h0×0.5（原来的备选）"),
          plt.Line2D([], [], color="#b3261e", marker="^", ls="", ms=6, label="只在最后交易日检查的 0.05 带（100 只推荐）"),
          plt.Line2D([], [], color="#b3261e", ls="--", label="平均 - 1.645 × 标准差 = -41.5（线以上尾部大致过）")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.4, frameon=False)
    fig.suptitle("贪心 G 的阈值从松到紧：相对每日对冲的均值–标准差（2013–2015 年 50 只、100 只只跑了 ×0.125～×1.0）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(OUT / "gfam305.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
