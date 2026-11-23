# -*- coding: utf-8 -*-
"""第 282～286 步、第 283e 步报告的图：把规则做细（按风险定带、整本账风险 G / A、γ 大的每天查、按股票的带 H 0.03～0.075），
各自相对每日对冲的均值–标准差，50、100 只 × 三段；虚线 = 平均 − 1.645 × 标准差 = −41.5（正态近似下的尾部线，线以上大致过）。
    /Users/yrx/opt/anaconda3/bin/python report/refine282_figs.py → outputs/report_etf236/frontier_refine.png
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


def _lines():
    r = pd.read_csv(OUTD / "final_risk282" / "summary.csv")
    g = pd.read_csv(OUTD / "final_gamma284" / "summary.csv")
    b = pd.read_csv(OUTD / "final_nbhd286" / "summary.csv")
    c = pd.read_csv(OUTD / "final_book283" / "e" / "summary.csv")      # 第 283e 步（第二十一轮核对第 1 条改正后）
    L = []
    band = b[b.rule.str.contains("R1 最后交易日") & b.rule.str.contains("带")].copy()
    band["x"] = band.rule.str.extract(r"(0\.\d+) 带")[0].astype(float)
    L.append(("按股票的带 H（0.03～0.075）", "#7a8794", "o", band.sort_values("x"), "x", "{:g}"))
    rr = r[r.rule.str.startswith("R1 风险带")].copy()
    rr["x"] = rr.rule.str.extract(r"×([\d.]+)")[0].astype(float)
    L.append(("按风险定带 h0 ×（第 282 步）", "#e9a03b", "^", rr.sort_values("x"), "x", "×{:g}"))
    gg = g[g.rule.str.startswith("R1 最后交易日 + γ")].copy()
    gg["x"] = gg.rule.str.extract(r"前 (\d+)%")[0].astype(float)
    L.append(("0.05 带 + γ 前 x% 每天查（第 284 步）", "#9b59b6", "v", gg.sort_values("x"), "x", "{:g}%"))
    for md, col, lab in (("G", "#2a9d8f", "整本账风险：贪心 G h0 ×（第 283e 步）"), ("A", "#2f6db5", "整本账风险：全调 A h0 ×（第 283e 步）")):
        cc = c[c.rule.str.startswith(md + " ")].copy()
        cc["x"] = cc.rule.str.extract(r"×([\d.]+)")[0].astype(float)
        L.append((lab, col, "s" if md == "G" else "D", cc.sort_values("x"), "x", "×{:g}"))
    ref = c[c.rule == "按股票 0.05 带"]
    return L, ref


def main():
    _font()
    L, ref = _lines()
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.2))
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early", "late")):
            ax = axs[i, j]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
            xs = []
            for lab, col, mk, df, xc, fmt in L:
                g = df[df.n == nb]
                ax.plot(g[f"sd_{part}"], g[f"mean_{part}"], color=col, lw=0.9, alpha=0.75)
                ax.scatter(g[f"sd_{part}"], g[f"mean_{part}"], color=col, marker=mk, s=20, zorder=3)
                xs += list(g[f"sd_{part}"])
                for k, (_, r) in enumerate(g.iterrows()):
                    if k in (0, len(g) - 1):
                        ax.annotate(fmt.format(r[xc]), (r[f"sd_{part}"], r[f"mean_{part}"]), xytext=(3, 2), textcoords="offset points", fontsize=5.8, color=col)
            f = ref[ref.n == nb]
            ax.scatter(f[f"sd_{part}"], f[f"mean_{part}"], color="#b3261e", marker="o", s=44, zorder=5, edgecolor="white", lw=0.8)
            ax.annotate("推荐 0.05 带", (f[f"sd_{part}"].iloc[0], f[f"mean_{part}"].iloc[0]), xytext=(4, -10), textcoords="offset points", fontsize=6.5, color="#b3261e")
            xm = max(xs) * 1.08
            xx = np.linspace(0, xm, 50)
            ax.plot(xx, -41.5 + 1.645 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xlim(0, xm)
            ax.set_ylim(-5, None)
            ax.set_title(f"{PC[part][0]}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            if i == 1:
                ax.set_xlabel("账与账之间 d 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="-", ms=5, label=lab) for lab, col, mk, *_ in L]
    hs += [plt.Line2D([], [], color="#b3261e", marker="o", ls="", ms=6, label="推荐：只在最后交易日检查的 0.05 带"),
           plt.Line2D([], [], color="#b3261e", ls="--", label="平均 - 1.645 × 标准差 = -41.5（线以上尾部大致过）")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.2, frameon=False)
    fig.suptitle("把规则做细：各规则相对每日对冲的均值–标准差（除 γ 前 x% 每天查以外都只在每周最后一个交易日检查；点旁数字 = 参数两端；期权保护见表）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(OUT / "frontier_refine.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
