# -*- coding: utf-8 -*-
"""第 291 步报告的图：四段（2013–2015、2016–2017、2018–2020、2021 年以后）都过的保守版 vs 推荐规则，各自相对每日对冲的均值–标准差，50、100 只。
2013–2015 年来自第 289、289b 步（final_pre289），2016 年以后来自第 288 步平值（final_strike288，K100）和第 291 步（final_robust291）。虚线 = 平均 − 1.645 × 标准差 = −41.5。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/robust291_figs.py → outputs/report_etf236/frontier_robust.png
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
from etf236_figs import _font  # noqa: E402

from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
SHOW = (("只在最后交易日检查的 0.05 带", "#b3261e", "^", "最后交易日 0.05 带（100 只推荐）"),
        ("每 15 天 + 最后交易日 0.10", "#2f6db5", "D", "每 15 天 + 最后交易日 0.10（50 只推荐）"),
        ("每 10 天 + 最后交易日 0.05", "#6a4c93", "o", "每 10 天 + 最后交易日 0.05（四段稳健版，最省）"),
        ("每 7 天 + 最后交易日 0.05", "#e9a03b", "v", "每 7 天 + 最后交易日 0.05（四段稳健版，留余量）"),
        ("每 5 天 + 最后交易日 0.05", "#7a8794", "P", "每 5 天 + 最后交易日 0.05"))
PARTS = (("h1315", "2013–2015 年起息"), ("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"))


def _table():
    a = pd.concat([pd.read_csv(OUTD / "final_pre289" / "summary.csv"), pd.read_csv(OUTD / "final_pre289" / "summary_b.csv")], ignore_index=True)
    a["part"] = "h1315"
    b = pd.read_csv(OUTD / "final_strike288" / "summary.csv")
    b = b[b.K == "K100"]
    c = pd.read_csv(OUTD / "final_robust291" / "summary.csv")
    return pd.concat([a[["part", "rule", "n", "mean", "sd"]], b[["part", "rule", "n", "mean", "sd"]], c[["part", "rule", "n", "mean", "sd"]]], ignore_index=True)


def main():
    _font()
    T = _table()
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.6))
    for i, nb in enumerate((50, 100)):
        for j, (part, title) in enumerate(PARTS):
            ax = axs[i, j]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            xs = []
            for lab, col, mk, _ in SHOW:
                r = T[(T.part == part) & (T.rule == lab) & (T.n == nb)]
                assert len(r) == 1, (part, lab, nb, len(r))
                r = r.iloc[0]
                ax.scatter(r["sd"], r["mean"], color=col, marker=mk, s=42, zorder=4)
                xs.append(r["sd"])
            if nb == 100:
                from src import final_book305 as F5
                for mt, kw in ((0.25, dict(color="#2a9d8f", marker="*", s=90)), (0.5, dict(facecolor="white", edgecolor="#2a9d8f", marker="o", s=40, lw=1.1))):
                    Vg = F5._book(part, 100, mt)["V"].ravel()
                    ax.scatter(Vg.std(), Vg.mean(), zorder=5, **kw)
                    xs.append(Vg.std())
            xm = max(xs) * 1.12
            xx = np.linspace(0, xm, 50)
            ax.plot(xx, -41.5 + 1.645 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(0, xm)
            ax.set_ylim(-10, None)
            ax.set_title(f"{title}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="", ms=6, label=short) for _, col, mk, short in SHOW]
    hs += [plt.Line2D([], [], color="#2a9d8f", marker="*", ls="", ms=9, label="贪心 G h0×0.25（100 只备选，第 306 步）"),
           plt.Line2D([], [], markerfacecolor="white", markeredgecolor="#2a9d8f", marker="o", ls="", ms=6, label="贪心 G h0×0.5（原来的备选）")]
    hs += [plt.Line2D([], [], color="#b3261e", ls="--", label="平均 - 1.645 × 标准差 = -41.5（线以上尾部大致过）")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.4, frameon=False)
    fig.suptitle("四段都过的稳健版 vs 推荐规则：相对每日对冲的均值–标准差（2013–2015 年是真正的样本外，稳健版是看了它以后才挑的）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(OUT / "frontier_robust.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
