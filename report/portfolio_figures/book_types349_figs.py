# -*- coding: utf-8 -*-
"""第 349 步的图：每类账一张，上排 = 四段的均值–标准差（六条候选规则，相对每日对冲，每日对冲在原点），下排 = 推荐规则（或最接近的一条）按起息年份的平均和尾部平均。
读 report/book_types349.py 的 load / types349_picks.csv → outputs/report_etf236/types349_<类型>.png；另出一张各类推荐规则尾部对比 types349_tails.png。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.book_types349_figs
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf236_figs import _font  # noqa: E402
import book_types349 as T349  # noqa: E402
from src import final_book315 as F315  # noqa: E402

OUT = T349.OUT
PN = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后", "h1315": "2013–2015"}
COL = {"final": "#1b2a3a", "E20": "#2a6f97", "G025": "#52a675", "band": "#9aa5b1", "N5": "#b3261e", "N7": "#e09f3e"}
LAB = {"final": "最后的规则", "E20": "G h0×0.5 + 每 20 天 + 末日 0.075", "G025": "单独的 G h0×0.25", "band": "只在末日查 0.05 带",
       "N5": "每 5 天 + 末日 0.05", "N7": "每 7 天 + 末日 0.05"}


def one(typ, pick, closest, B):
    rule = pick if pick != "daily" else closest
    fig = plt.figure(figsize=(13, 6.0))
    gs = fig.add_gridspec(2, 4, height_ratios=(1, 1.05), hspace=0.42, wspace=0.28)
    for c, part in enumerate(("h1617", "early", "late", "h1315")):
        ax = fig.add_subplot(gs[0, c])
        ax.scatter([0], [0], marker="*", s=70, color="#555555", zorder=4)
        xs = [0.0]
        for r in T349.RULES:
            d = T349.load(typ, r, part)
            if d is None:
                continue
            v = d[0].ravel()
            ax.scatter(v.std(), v.mean(), s=36, color=COL[r], zorder=5, edgecolor="white", lw=0.4)
            if r == rule:
                ax.scatter(v.std(), v.mean(), s=150, marker="s", facecolor="none", edgecolor="#111111", lw=1.4, zorder=6)
            xs.append(v.std())
        xm = max(xs) * 1.12
        xx = np.linspace(0, xm, 50)
        ax.plot(xx, -B[part] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(0, xm)
        ax.set_title(f"{PN[part]}（额度 {B[part]:.1f}）", fontsize=9)
        ax.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(color="#eef0f3", lw=0.6)
        if c == 0:
            ax.set_ylabel("平均多赚 d（bp / 份）", fontsize=8.5)
    ax = fig.add_subplot(gs[1, :])
    Y = T349.by_year(typ, rule, B).sort_values("year")
    x = np.arange(len(Y))
    ax.bar(x, Y["mean"], width=0.55, color=COL[rule], alpha=0.35, label="这一年起息的账的平均 d")
    ax.scatter(x, Y["cv"], color=COL[rule], s=40, zorder=5, label="尾部平均（最差 5% 账的平均）")
    ax.scatter(x, Y["cvx"], facecolor="none", edgecolor=COL[rule], s=40, zorder=5, label="尾部平均，去掉大行情")
    for i, b in enumerate(Y["budget"]):
        ax.plot([i - 0.38, i + 0.38], [-b, -b], color="#b3261e", lw=1.2, ls="--", label="-额度（这一年所在那段的）" if i == 0 else None)
    ax.axhline(0, color="#555555", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{y}\n{n} 批" for y, n in zip(Y.year, Y.nbatch)], fontsize=8)
    ax.set_ylabel("bp / 份", fontsize=8.5)
    ax.grid(axis="y", color="#eef0f3", lw=0.6)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.22)
    ax.legend(fontsize=7.6, loc="upper center", ncol=4, frameon=False)
    ax.set_title(f"{LAB[rule]}{'（推荐）' if pick != 'daily' else '（最接近稳过的一条，不推荐）'}：按起息年份拆开（每年的账放在一起算，只描述，判定按整段）", fontsize=9)
    h = [plt.Line2D([], [], marker="o", ls="", color=COL[r], label=LAB[r]) for r in T349.RULES]
    h += [plt.Line2D([], [], marker="*", ls="", color="#555555", ms=9, label="每日对冲（原点）"),
          plt.Line2D([], [], marker="s", ls="", mfc="none", mec="#111111", ms=9, label="方框 = 上面那条"),
          plt.Line2D([], [], color="#b3261e", ls="--", label="正态近似下尾部平均 = -额度（参考）")]
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=7.6, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.06, right=0.99)
    fig.savefig(OUT / f"types349_{typ}.png", dpi=160)
    plt.close(fig)


def tails(PK, B):
    """各类推荐规则（或最接近的）在 2021 年以后、2013–2015 年的尾部平均（含 / 去掉大行情）对额度。"""
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    S = pd.read_csv(OUT / "types349_table.csv")
    labs = []
    for i, r in enumerate(PK.itertuples()):
        rule = r.pick if r.pick != "daily" else r.closest
        row = S[(S.type == r.type) & (S.rule == rule)].iloc[0]
        labs.append(f"{T349.TYPES[r.type]}\n{LAB[rule]}{'' if r.pick != 'daily' else '（不推荐）'}")
        for ax, part in zip(axs, ("late", "h1315")):
            ax.scatter(row[f"{part}_cv"] / B[part], i, color=COL[rule], s=46, zorder=5)
            ax.scatter(row[f"{part}_cvx"] / B[part], i, facecolor="none", edgecolor=COL[rule], s=46, zorder=5)
            ax.plot([row[f"{part}_cv"] / B[part], row[f"{part}_cvx"] / B[part]], [i, i], color=COL[rule], lw=0.8)
    for ax, part in zip(axs, ("late", "h1315")):
        ax.axvline(-1, color="#b3261e", ls="--", lw=1)
        ax.axvline(-0.8, color="#b3261e", ls=":", lw=0.8)
        ax.axvline(0, color="#555555", lw=0.6)
        ax.set_xlabel("尾部平均 ÷ 额度（-1 = 正好用完额度；越靠右越好）", fontsize=8.5)
        ax.set_title(f"{PN[part]}（额度 {B[part]:.1f}；实心 = 含大行情，空心 = 去掉{'股灾' if part == 'h1315' else '大行情'}；虚线 = -额度，点线 = 额度的 80%）", fontsize=8.6)
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_yticks(range(len(labs)))
    axs[0].set_yticklabels(labs, fontsize=7.4)
    axs[0].invert_yaxis()
    fig.suptitle("各类账：推荐规则（不推荐的类标出最接近的一条）在两段压力行情里的尾部平均，跟额度比", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "types349_tails.png", dpi=160)
    plt.close(fig)


def main():
    _font()
    B = F315._budgets()
    PK = pd.read_csv(OUT / "types349_picks.csv")
    only = sys.argv[1:]
    for r in PK.itertuples():
        if only and r.type not in only:
            continue
        one(r.type, r.pick, r.closest if isinstance(r.closest, str) else None, B)
        print("saved", r.type, flush=True)
    if not only:
        tails(PK, B)
        print("saved tails")


if __name__ == "__main__":
    main()
