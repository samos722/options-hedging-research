# -*- coding: utf-8 -*-
"""第 312h 步的图：2021 年以后，每条候选的"离额度多少 bp"（尾部平均 + 额度；> 0 = 过），点 = 原样本，横线 = 平稳自助法（块长 12 个月）的 5%～95%；
蓝 = 含大行情，橙 = 去掉大行情；右边写平稳自助法下两样都过的比例。
    /Users/yrx/opt/anaconda3/bin/python report/book312h_figs.py   → outputs/report_book312/margin312h.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book312h" / "summary.csv"
OUT = ROOT / "outputs" / "report_book312"
SHORT = {"第 317 步最后的规则": "第 317 步最后的规则", "G h₀×0.5 + 每 20 天清零 + 0.075": "G h0×0.5 + 每 20 天 + 0.075（第 311 步）",
         "G h₀×0.25": "单独的 G h0×0.25", "最后交易日 0.05 带": "末日 0.05 带",
         "两条搭配：G×0.25 + 第 317 步规则（第 312d 步）": "两条搭配（第 312d 步）", "4 条搭配（第 312b 步）": "4 条搭配（第 312b 步）",
         "第 334 步候选：G h₀×0.25 + 每 5 天清零分 2 天 + 0.075": "第 334 步候选（每 5 天分 2 天）",
         "G h₀×0.25 + 统一每 7 天清零 + 0.075（第 318 步）": "G h0×0.25 + 统一每 7 天（第 318 步）",
         "每 5 天 + 末日 0.05（第 328 步）": "每 5 天 + 末日 0.05（第 328 步）", "每 7 天 + 末日 0.05（第 328 步）": "每 7 天 + 末日 0.05（第 328 步）",
         "两条搭配：每 10 天 + G×0.5 统一每 7 天（第 312d 步）": "两条搭配（第 312d 步）", "5 条搭配（第 312b 步）": "5 条搭配（第 312b 步）"}
C_IN, C_X = "#0072B2", "#E69F00"


def main():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    S = pd.read_csv(SRC)
    S = S[S.part == "late"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, nb in zip(axes, (100, 50)):
        g = S[S.n == nb].sort_values("p_ok|平稳自助法 块长 12").reset_index(drop=True)
        for i, r in g.iterrows():
            for dy, col, m, lo, hi in ((0.13, C_IN, "margin", "margin_q05", "margin_q95"), (-0.13, C_X, "margin_x", "margin_x_q05", "margin_x_q95")):
                ax.plot([r[lo], r[hi]], [i + dy, i + dy], color=col, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(r[m], i + dy, marker="o", ms=6, color=col, mec="white", mew=1.0, ls="none", zorder=3)
        ax.axvline(0, color="#595959", lw=1, ls="--", zorder=1)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels([SHORT.get(x, x) for x in g.rule], fontsize=7.5)
        ax.set_xlabel("离额度多少 bp（尾部平均 + 额度 41.5；> 0 = 过）")
        ax.margins(x=0.08, y=0.08)
        x1 = ax.get_xlim()[1]
        ax.set_xlim(ax.get_xlim()[0], x1 + (x1 - ax.get_xlim()[0]) * 0.18)
        xt = ax.get_xlim()[1]
        for i, r in g.iterrows():
            ax.text(xt, i, f"{r['p_ok|平稳自助法 块长 12'] * 100:.0f}%", ha="right", va="center", fontsize=7.5, color="#2a2a2a")
        ax.set_title(f"{nb} 只的账｜2021 年以后起息", fontsize=9)
    axes[0].plot([], [], color=C_IN, lw=2, marker="o", label="含大行情")
    axes[0].plot([], [], color=C_X, lw=2, marker="o", label="去掉大行情")
    fig.legend(loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("第 312h 步：过线有多大把握（点 = 原样本，横线 = 平稳自助法块长 12 个月的 5%～95%；右边数字 = 含、去掉大行情都过的比例；前 200 本账）", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "margin312h.png", dpi=170)
    print(OUT / "margin312h.png")


if __name__ == "__main__":
    main()
