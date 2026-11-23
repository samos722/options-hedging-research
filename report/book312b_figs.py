# -*- coding: utf-8 -*-
"""第 312b / 312c 步的均值–标准差图：每本账相对每日对冲的 d（bp / 份），x = 账与账之间的标准差，y = 平均；前 200 本账。
灰点 = 其余单一规则（第 312b 步的清单，只标 0.05 带）；方块 = 第 317 步最后的规则；空心星 = 多条搭配（线性规划，按比例相加）；实心星 = 多条搭配的真实模拟；菱形 = 两条搭配的真实模拟（第 312c / 312d 步）；50 只另画两条单一规则对照（上三角 = 第 318 步 G×0.25 + 统一每 7 天，下三角 = 第 334 步候选）；原点 = 每日对冲。
    /Users/yrx/opt/anaconda3/bin/python report/book312b_figs.py   → outputs/report_book312/mix.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "stocks" / "grid711" / "p3"
OUT = ROOT / "outputs" / "report_book312"
PARTS = [("h1315", "2013–2015 年起息"), ("h1617", "2016–2017 年起息"), ("early", "2018–2020 年起息"), ("late", "2021 年以后起息")]
SHORT = {"最后交易日 0.05 带": "0.05 带", "每 10 天错开 + 末日 0.075": "E10", "每 15 天错开 + 末日 0.075": "E15", "每 20 天错开 + 末日 0.075": "E20",
         "G h₀×0.25": "G×0.25", "G h₀×0.5": "G×0.5", "G h₀×0.5 + 每 15 天清零 + 0.075": "G+E15", "G h₀×0.5 + 每 20 天清零 + 0.075": "G+E20",
         "G h₀×0.5 + 统一每 5 天清零": "G+每5天", "G h₀×0.5 + 统一每 7 天清零": "G+每7天"}


def main():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    R = pd.read_csv(P / "final_book312b" / "rules.csv")
    L = pd.read_csv(P / "final_book312b" / "lp.csv")
    Cf, Pf = P / "final_book312c" / "summary.csv", P / "final_book312c" / "summary_pair.csv"
    Cr = pd.read_csv(Cf) if Cf.exists() else None
    Pr = pd.read_csv(Pf) if Pf.exists() else None
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for i, nb in enumerate((100, 50)):
        for j, (part, title) in enumerate(PARTS):
            ax = axes[i, j]
            first = (i, j) == (0, 0)
            g = R[(R.n == nb) & (R.rule != "每日对冲")]
            for _, r in g.iterrows():
                fin, band = r.rule == "第 317 步最后的规则", r.rule == "最后交易日 0.05 带"
                ax.plot(r[f"{part}_sd"], r[f"{part}_mean"], marker="s" if fin else "o", ms=6 if fin else 4, color="#2a2a2a" if fin else "#a8a8a8", ls="none",
                        label=("第 317 步最后的规则" if fin else ("其余单一规则" if band else None)) if first else None, zorder=2)
                if fin or band:
                    ax.annotate("317" if fin else "0.05 带", (r[f"{part}_sd"], r[f"{part}_mean"]), textcoords="offset points", xytext=(-6, -12) if fin else (-6, 5),
                                ha="right", fontsize=6.5, color="#595959")
            m = L[(L.n == nb) & (L.margin == 0.2)].iloc[0]
            ax.plot(m[f"{part}_sd"], m[f"{part}_mean"], marker="*", ms=12, mfc="none", mec="#0072B2", mew=1.3, ls="none",
                    label="多条搭配（线性规划，按比例相加）" if first else None, zorder=3)
            if Cr is not None:
                c = Cr[(Cr.n == nb) & (Cr.part == part)]
                if len(c):
                    ax.plot(c.real_sd.iloc[0], c.real_mean.iloc[0], marker="*", ms=12, color="#0072B2", ls="none", label="多条搭配（真实模拟）" if first else None, zorder=4)
            if Pr is not None:
                c = Pr[(Pr.n == nb) & (Pr.part == part)]
                if len(c):
                    ax.plot(c.real_sd.iloc[0], c.real_mean.iloc[0], marker="D", ms=6, color="#E69F00", ls="none", label="两条搭配（真实模拟）" if first else None, zorder=4)
            if nb == 50:                                          # 50 只的两条单一规则对照（不在第 312b 步的清单里）：第 318 步 G×0.25 + 统一每 7 天 + 0.075、第 334 步候选
                for fn, mk, lab in ((P / "final_book318" / f"book_{part}_u7_m0.25.npz", "^", "第 318 步 G×0.25 + 统一每 7 天（50 只）"),
                                    (P / "final_book330" / f"book_{part}_50_u5_k2.npz", "v", "第 334 步候选（50 只）")):
                    v = np.load(fn)["V"][:, :200].ravel()
                    ax.plot(v.std(), v.mean(), marker=mk, ms=6, mfc="none", mec="#2a2a2a", mew=1.2, ls="none", label=lab if j == 0 else None, zorder=3)
            ax.plot([0], [0], marker="x", ms=7, color="#2a2a2a", ls="none", label="每日对冲（原点）" if first else None)
            ax.axhline(0, color="#c8c8c8", lw=0.8, zorder=0)
            ax.margins(x=0.12, y=0.12)
            ax.set_title(f"{nb} 只的账｜{title}", fontsize=9)
            if i == 1:
                ax.set_xlabel("账与账之间的标准差（bp / 份）")
            if j == 0:
                ax.set_ylabel("平均比每日对冲多赚（bp / 份）")
    fig.legend(loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("第 312b / 312c 步：已有规则按比例搭配（权重由 CVaR 线性规划定，余量 20%）vs 单一规则（前 200 本账）", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "mix.png", dpi=170)
    print(OUT / "mix.png")


if __name__ == "__main__":
    main()
