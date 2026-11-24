# -*- coding: utf-8 -*-
"""第 341 步：股票横截面留出集（249 只从没用过的留出股票）上，最后的规则和对照相对每日对冲的均值–标准差。左 2021 年以后 100 只、中 2021 年以后 50 只、右 2018–2020 年 100 只（10 个起息月）。
读 p3/final_book341/ → outputs/report_etf236/final341.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.final341_figs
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

from src import final_book341 as F341  # noqa: E402
from src import final_pre341 as P41  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
STY = {"final100": ("#e09f3e", "s", 90, "最后的规则"), "E20_100": ("#2a6f97", "o", 40, "G h0×0.5 + 每 20 天 + 0.075"), "G025_100": ("#6a4c93", "*", 110, "单独的 G h0×0.25"),
       "band100": ("#b3261e", "^", 50, "0.05 带"), "cand50": ("#e09f3e", "s", 90, "50 只候选（每 5 天清零分 2 天）"), "u5k1_50": ("#52a675", "o", 40, "50 只每 5 天不拆"), "band50": ("#b3261e", "^", 50, "0.05 带"),
       "N5": ("#9aa5b1", "v", 50, "每 5 天 + 末日 0.05（不用 G）"), "N7": ("#555555", "v", 50, "每 7 天 + 末日 0.05（不用 G）")}
PANELS = (("late", ("final100", "E20_100", "G025_100", "band100", "N5", "N7"), "2021 年以后 · 100 只"), ("late", ("cand50", "u5k1_50", "band50", "N5", "N7"), "2021 年以后 · 50 只"),
          ("early", ("final100", "E20_100", "G025_100", "band100", "N5", "N7"), "2018–2020 · 100 只（2020 年的 10 个起息月）"))


def main():
    _font()
    B = pd.read_csv(P41.OUT / "budget.csv").set_index("part").budget.to_dict()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.9))
    for ax, (part, rules, title) in zip(axs, PANELS):
        xs = [0.0]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=50, zorder=3)
        for r in rules:
            nb = 50 if "50" in title else 100
            v = (np.load(F341.OUT.parent / "final_book342" / f"book_{part}_{nb}_{r}.npz") if r in ("N5", "N7") else np.load(F341.OUT / f"book_{part}_{r}.npz"))["V"].ravel()
            c, mk, s, lab = STY[r]
            ax.scatter(v.std(), v.mean(), color=c, marker=mk, s=s, zorder=5, edgecolor="#111111" if r in ("final100", "cand50") else c, lw=1.2, label=lab)
            xs.append(v.std())
        xm = max(xs) * 1.15
        xx = np.linspace(0, xm, 50)
        ax.plot(xx, -B[part] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6, label="正态近似下尾部平均 = 负的额度（参考）")
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(0, xm)
        ax.set_title(f"{title}（额度 {B[part]:.1f}）", fontsize=9.5)
        ax.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("平均多赚 d（bp / 份）")
    fig.suptitle("股票横截面留出集：249 只没进过第 271 步以后任何一本账的股票（同一段行情），相对每日对冲的均值–标准差（每个起息月前 200 本）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.5)
    fig.savefig(OUT / "final341.png", dpi=160)
    print("saved")


if __name__ == "__main__":
    main()
