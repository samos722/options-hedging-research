# -*- coding: utf-8 -*-
"""第 308 步的均值–标准差图：每本账相对每日对冲的 d（bp / 份），x = 账与账之间的标准差，y = 平均。
每条线是一族规则在 N = 10、15、20 上的三个点（实线 = 不加、虚线 = 加最后交易日 0.075）；星 = 只在最后交易日查的 0.05 带；原点 = 每日对冲。
    /Users/yrx/opt/anaconda3/bin/python report/book308_figs.py   → outputs/report_book308/frontier.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book308" / "summary.csv"
OUT = ROOT / "outputs" / "report_book308"
PARTS = [("h1315", "2013–2015 年起息"), ("h1617", "2016–2017 年起息"), ("early", "2018–2020 年起息"), ("late", "2021 年以后起息")]
FAM = [("E", "每 N 天错开调", "#595959"), ("T按金额", "每天调偏离最大的（按金额）", "#0072B2"), ("T按δ", "每天调偏离最大的（按 δ）", "#E69F00")]


def fam_of(rule):
    if rule.startswith("E"):
        return "E"
    if rule.startswith("T"):
        return "T按金额" if "按金额" in rule else "T按δ"
    return None


def main():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    S = pd.read_csv(SRC)
    S["fam2"] = S.rule.map(fam_of)
    S["withH"] = S.rule.str.contains("0.075")
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for i, nb in enumerate((50, 100)):
        for j, (part, title) in enumerate(PARTS):
            ax = axes[i, j]
            g = S[(S.n == nb) & (S.part == part)]
            for key, lab, col in FAM:
                for hb, ls in ((False, "-"), (True, "--")):
                    h = g[(g.fam2 == key) & (g.withH == hb)].sort_values("N")
                    ax.plot(h["sd"], h["mean"], ls=ls, color=col, lw=2, marker="o", ms=4, label=f"{lab}{' + 末日 0.075' if hb else ''}" if (i, j) == (0, 0) else None)
                    if key == "E" and not hb:
                        for _, r in h.iterrows():
                            ax.annotate(f"N={int(r.N)}", (r["sd"], r["mean"]), textcoords="offset points", xytext=(4, -9), fontsize=6.5, color="#595959")
            b = g[g.rule == "最后交易日 0.05 带"]
            ax.plot(b["sd"], b["mean"], marker="*", ms=11, color="#2a2a2a", ls="none", label="只在最后交易日查的 0.05 带" if (i, j) == (0, 0) else None)
            ax.plot([0], [0], marker="x", ms=7, color="#2a2a2a", ls="none", label="每日对冲（原点）" if (i, j) == (0, 0) else None)
            ax.axhline(0, color="#c8c8c8", lw=0.8, zorder=0)
            ax.set_title(f"{nb} 只的账｜{title}", fontsize=9)
            if i == 1:
                ax.set_xlabel("账与账之间的标准差（bp / 份）")
            if j == 0:
                ax.set_ylabel("平均比每日对冲多赚（bp / 份）")
    fig.legend(loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("第 308 步：每天调偏离最大的几只 vs 每 N 天错开调（同样次数；线上三个点是 N = 10、15、20）", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "frontier.png", dpi=170)
    print(OUT / "frontier.png")


if __name__ == "__main__":
    main()
