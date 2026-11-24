# -*- coding: utf-8 -*-
"""第 311 步：贪心 G + 定期清零的均值–标准差前沿（50、100 只 × 四段），对照 G h₀×0.25、E(N) + 0.075、0.05 带（都只各自跟每日对冲比；同样前 200 本）。
读 p3/final_book311/ 和第 305、308 步的账 → outputs/report_etf236/ge311.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.ge311_figs
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font  # noqa: E402

from src import final_book311 as F  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = (("h1315", "2013–2015"), ("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"))
NCOL = {10: "#2a6f97", 15: "#52a675", 20: "#e09f3e"}
MK = {0.25: "o", 0.5: "s"}


def main():
    _font()
    B = pd.read_csv(F.BUD_FILE).set_index("part").budget.to_dict()
    S8 = pd.read_csv(F.O308 / "summary.csv")
    B["h1315"] = float(S8[S8.part == "h1315"].budget.iloc[0])
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.6))
    for i, nb in enumerate((50, 100)):
        for j, (part, title) in enumerate(PARTS):
            ax = axs[i, j]
            bk, _ = F._books(part, nb)
            xs = [0.0]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            for n, mt, hb in F.cells():
                k = F.lab(n, mt, hb)
                if k not in bk:
                    continue
                v = bk[k][1].ravel()
                xs.append(v.std())
                big = (n, mt, hb) == (20, 0.5, True)
                ax.scatter(v.std(), v.mean(), marker=MK[mt], s=70 if big else 34, zorder=6 if big else 5, lw=1.6 if big else 1.0,
                           facecolor=NCOL[n] if hb else "white", edgecolor="#111111" if big else NCOL[n])
            for k, col, mk_, sz in (("G×0.25（对照）", "#6a4c93", "*", 120), ("最后交易日 0.05 带（对照）", "#b3261e", "^", 50)):
                v = bk[k][1].ravel(); xs.append(v.std())
                ax.scatter(v.std(), v.mean(), color=col, marker=mk_, s=sz, zorder=6)
            for n in F.NS:
                v = bk[f"E{n} + 0.075（对照）"][1].ravel(); xs.append(v.std())
                ax.scatter(v.std(), v.mean(), color="#9aa5b1", marker="D", s=26, zorder=4)
            xm = max(xs) * 1.15
            xx = np.linspace(0, xm, 50)
            ax.plot(xx, -B[part] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(0, xm)
            ax.set_title(f"{title}，{nb} 只（额度 {B[part]:.1f}）", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=NCOL[n], marker="o", ls="", ms=6, label=f"G + 每 {n} 天错开清零") for n in F.NS]
    hs += [plt.Line2D([], [], color="#555555", marker="o", ls="", ms=6, markerfacecolor="white", label="圆 = G h0×0.25，方 = h0×0.5；空心 = 不加末日带，实心 = 加末日 0.075"),
           plt.Line2D([], [], color="#e09f3e", marker="s", ls="", ms=8, markeredgecolor="#111111", label="选中：G h0×0.5 + 每 20 天 + 末日 0.075（只用 2016–2020 选）"),
           plt.Line2D([], [], color="#6a4c93", marker="*", ls="", ms=10, label="单独的 G h0×0.25"),
           plt.Line2D([], [], color="#9aa5b1", marker="D", ls="", ms=5, label="单独的每 N 天 + 末日 0.075（N = 10 / 15 / 20，一般 N 越大越靠右上）"),
           plt.Line2D([], [], color="#b3261e", marker="^", ls="", ms=6, label="只在最后交易日查的 0.05 带"),
           plt.Line2D([], [], color="#b3261e", ls="--", label="正态近似下尾部平均 = 负的额度（平均 - 2.06 × 标准差；线以上大致过，只作参考）")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.2, frameon=False)
    fig.suptitle("贪心 G + 定期清零（第 311 步）：相对每日对冲的均值–标准差（每个起息月前 200 本账）", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(OUT / "ge311.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
