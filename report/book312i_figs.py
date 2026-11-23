# -*- coding: utf-8 -*-
"""第 312i / 312k 步的均值–标准差图（上 50 只、下 100 只）：第 341 步的 249 只留出股票、50 只的账（每个起息月前 200 本），每本账相对每日对冲的 d（bp / 份）；
x = 账与账之间的标准差，y = 平均。菱形 = 50 只两条搭配（真实模拟），空心圆 = 它的两个成分单独跑，三角 / 方块 / 叉 = 第 341 步同一批账上的规则，原点 = 每日对冲。
    /Users/yrx/opt/anaconda3/bin/python report/book312i_figs.py   → outputs/report_book312/hold312i.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "stocks" / "grid711" / "p3"
OUT = ROOT / "outputs" / "report_book312"
PARTS = [("early", "2018–2020 年起息（28 个起息月）"), ("late", "2021 年以后起息（58 个起息月）")]


def main():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    SETS = {50: (("每 10 天错开 + 末日 0.075", "o", "成分：每 10 天 + 0.075（单独）"), ("G h₀×0.5 + 统一每 7 天清零", "s", "成分：G h0×0.5 + 统一每 7 天（单独）")),
            100: (("G h₀×0.25", "o", "成分：G h0×0.25（单独）"), ("第 317 步最后的规则", "s", "成分：第 317 步最后的规则（单独）"))}
    OTH = {50: (("cand50", "^", "第 334 步候选（每 5 天清零分 2 天）"), ("u5k1_50", "v", "每 5 天不拆"), ("band50", "X", "末日 0.05 带")),
           100: (("band100", "X", "末日 0.05 带"),)}
    for i, nb in enumerate((50, 100)):
        for j, (part, title) in enumerate(PARTS):
            ax = axes[i, j]
            z = np.load(P / "final_book312c" / f"pair_H341_{part}_{nb}_w000.npz")
            v = z["V"].ravel()
            ax.plot(v.std(), v.mean(), marker="D", ms=7, color="#E69F00", ls="none", label="两条搭配（真实模拟）" if (i, j) == (0, 0) else None, zorder=4)
            for nm, mk, lab in SETS[nb]:
                c = z["V|" + nm].ravel()
                ax.plot(c.std(), c.mean(), marker=mk, ms=6, mfc="none", mec="#E69F00" if nb == 50 else "#0072B2", mew=1.2, ls="none", label=lab if j == 0 else None, zorder=3)
            for rule, mk, lab in OTH[nb]:
                q = np.load(P / "final_book341" / f"book_{part}_{rule}.npz")["V"].ravel()
                ax.plot(q.std(), q.mean(), marker=mk, ms=7, color="#595959", ls="none", label=(lab if (nb == 50 or j == 0) and not (nb == 100 and rule == "band100") else None) if j == 0 else None, zorder=3)
            ax.plot([0], [0], marker="x", ms=7, color="#2a2a2a", ls="none", label="每日对冲（原点）" if (i, j) == (0, 0) else None)
            ax.axhline(0, color="#c8c8c8", lw=0.8, zorder=0)
            ax.margins(x=0.12, y=0.12)
            ax.set_title(f"留出股票、{nb} 只的账｜{title if nb == 50 or part == 'late' else '2018–2020 年起息（10 个起息月）'}", fontsize=9)
            if i == 1:
                ax.set_xlabel("账与账之间的标准差（bp / 份）")
            if j == 0:
                ax.set_ylabel("平均比每日对冲多赚（bp / 份）")
    fig.legend(loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("第 312i / 312k 步：两条搭配在第 341 步的 249 只留出股票上（同一段行情；前 200 本账；橙 = 50 只的成分，蓝 = 100 只的成分）", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "hold312i.png", dpi=170)
    print(OUT / "hold312i.png")


if __name__ == "__main__":
    main()
