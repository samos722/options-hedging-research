# -*- coding: utf-8 -*-
"""第 289、289b 步报告的图：2013–2015 年起息的合约（2016 年以前，真正的样本外）。
左、中：各规则相对每日对冲的均值–标准差（50、100 只，36 批合起来，含大行情）；虚线 = 平均 − 1.645 × 标准差 = −41.5。
右：每个起息月那一批的平均 d（100 只），看钱和尾部落在哪几批。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/pre289_figs.py → outputs/report_etf236/frontier_pre.png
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
        ("每 10 天 + 最后交易日 0.10", "#2a9d8f", "s", "每 10 天 + 最后交易日 0.10"),
        ("每 10 天 + 最后交易日 0.05", "#6a4c93", "o", "每 10 天 + 最后交易日 0.05"),
        ("每 7 天 + 最后交易日 0.05", "#e9a03b", "v", "每 7 天 + 最后交易日 0.05"),
        ("每 5 天 + 最后交易日 0.05", "#7a8794", "P", "每 5 天 + 最后交易日 0.05"),
        ("每天检查的 0.05 带（30 天上限）", "#1b2a3a", "X", "每天检查的 0.05 带（30 天上限）"),
        ("G_0.25", "#2a9d8f", "*", "贪心 G h0×0.25（新备选，第 305、306 步）"),
        ("G_0.5", "#2a9d8f", "o", "贪心 G h0×0.5（原来的备选，第 292 步）"),
        ("A_sel", "#9b59b6", "p", "全调 A（事先选中，第 292 步）"),
        ("风险带 h₀×0.8", "#c77d3a", "h", "风险带 h0×0.8（第 292b 步）"))


def main():
    _font()
    G = pd.concat([pd.read_csv(OUTD / "final_pre289" / "summary.csv"), pd.read_csv(OUTD / "final_pre289" / "summary_b.csv"),
                   pd.read_csv(OUTD / "final_pre289" / "summary_risk.csv")], ignore_index=True)
    g2 = pd.read_csv(OUTD / "final_book292" / "summary.csv")
    g2.loc[((g2.n == 100) & (g2.rule == "A_2")) | ((g2.n == 50) & (g2.rule == "A_1.5")), "rule"] = "A_sel"
    G = pd.concat([G, g2[["rule", "n", "mean", "sd"]]], ignore_index=True)
    for nb in (50, 100):
        Vg = np.load(OUTD / "final_book305" / f"book_h1315_{nb}_G_0.25.npz")["V"].ravel()
        G = pd.concat([G, pd.DataFrame([dict(rule="G_0.25", n=nb, mean=Vg.mean(), sd=Vg.std())])], ignore_index=True)
    z = dict(np.load(OUTD / "final_pre289" / "runs_h1315.npz", allow_pickle=True))
    zb = dict(np.load(OUTD / "final_pre289" / "runs_h1315_b.npz", allow_pickle=True))
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.9), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    for j, nb in enumerate((50, 100)):
        ax = axs[j]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
        xs = []
        for lab, col, mk, _ in SHOW:
            r = G[(G.rule == lab) & (G.n == nb)].iloc[0]
            if lab == "G_0.5":                                                       # 原来的备选画空心，免得跟同色的规则看混
                ax.scatter(r["sd"], r["mean"], facecolor="white", edgecolor=col, marker=mk, s=40, lw=1.2, zorder=4)
            else:
                ax.scatter(r["sd"], r["mean"], color=col, marker=mk, s=70 if mk == "*" else 40, zorder=4)
            xs.append(r["sd"])
        xm = max(xs) * 1.1
        xx = np.linspace(0, xm, 50)
        ax.plot(xx, -41.5 + 1.645 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(0, xm)
        ax.set_title(f"2013–2015 年起息，{nb} 只（36 批）", fontsize=9)
        ax.set_xlabel("账与账之间 d 的标准差（bp）")
        if j == 0:
            ax.set_ylabel("平均多赚 d（bp / 份）")
        ax.grid(color="#eef0f3", lw=0.6)
    ax = axs[2]
    w = z["window"].astype(str)
    wins = sorted(set(w))
    xt = np.arange(len(wins))
    for lab, col, mk, short in SHOW:
        src = z if f"d|{lab}" in z else zb
        if lab == "G_0.5":
            continue
        if lab == "G_0.25":
            zg = np.load(OUTD / "final_book305" / "book_h1315_100_G_0.25.npz")
            assert [str(x) for x in zg["wins"]] == wins
            ax.plot(xt, zg["V"].mean(1), color=col, marker="o", ms=3.0, lw=1.0, label=short + "（100 只账的平均）")
            continue
        if lab not in (SHOW[0][0], SHOW[1][0], SHOW[3][0], SHOW[6][0]):
            continue
        d = src[f"d|{lab}"]
        ax.plot(xt, [d[w == v].mean() for v in wins], color=col, marker=mk, ms=3.5, lw=1.0, label=short)
    ax.axhline(0, color="#9aa5b1", lw=0.6)
    ax.axhline(-41.5, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
    ax.set_xticks(xt[::3])
    ax.set_xticklabels([v for v in wins][::3], rotation=60, fontsize=7)
    ax.set_title("每个起息月那批的平均 d（全部合约；虚线 = -41.5）", fontsize=9)
    ax.set_ylabel("bp / 份")
    ax.grid(color="#eef0f3", lw=0.6)
    ax.legend(fontsize=6.6, frameon=False, loc="upper left")
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="", ms=6, label=short) if lab != "G_0.5" else
          plt.Line2D([], [], markerfacecolor="white", markeredgecolor=col, marker=mk, ls="", ms=6, label=short) for lab, col, mk, short in SHOW]
    hs += [plt.Line2D([], [], color="#b3261e", ls="--", label="平均 - 1.645 × 标准差 = -41.5（线以上尾部大致过）")]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7.0, frameon=False)
    fig.suptitle("2016 年以前的样本外（2013–2015 年起息）：各规则相对每日对冲的均值–标准差，和每批的平均", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.15, 1, 0.94))
    fig.savefig(OUT / "frontier_pre.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
