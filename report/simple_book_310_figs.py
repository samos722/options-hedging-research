# -*- coding: utf-8 -*-
"""简化版报告第 310 / 310b 步那一页的图。读 p3/final_book310/summary310.csv、select310.csv。
    /Users/yrx/opt/anaconda3/bin/python report/simple_book_310_figs.py → outputs/report_simple/f310_frontier.png、f310_kappa.png、f310_picks.png
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf236_figs import _font  # noqa: E402

OUT = ROOT / "outputs" / "report_simple"
D = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book310"
S = pd.read_csv(D / "summary310.csv")
SEL = pd.read_csv(D / "select310.csv")
PL = {"h1617": "起息 2016-2017", "early": "起息 2018-2020", "late": "起息 2021 年以后", "h1315": "起息 2013-2015"}
BUD = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}
REFS = ["原来的 G h₀×0.25", "只在末日查 0.05 带"]


def picks(nb):
    return list(SEL[SEL.n == nb].pick)


def kap(rule):
    m = re.match(r"G–P κ(\d+)", rule)
    return float(m.group(1)) if m else None


def fam(rule):
    if rule.startswith("压力项"):
        return ("贪心 G + 压力项（第 310 步）", "#2a9d8f", "D")
    if rule.startswith("G–P"):
        return ("G–P 部分调仓，带 0.02（第 310b 步）", "#9fc3e8", "o") if "带" in rule else ("G–P 部分调仓（第 310b 步）", "#2f6db5", "o")
    if rule.startswith("原来的 G"):
        return ("原来的贪心 G h0×0.5", "#1b2a3a", "x") if "0.5" in rule else ("原来的贪心 G h0×0.25", "#1b2a3a", "X")   # 06:20 改：两档分开
    return ("只在末日查 0.05 带", "#8a6d3b", "^")


def ascii_(s):
    return s.replace("h₀", "h0").replace("–", "-")


def frontier():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6), sharey="col")
    for i, nb in enumerate((50, 100)):
        for j, part in enumerate(("h1617", "early")):
            ax = axs[i, j]
            g = S[(S.n == nb) & (S.part == part)]
            ax.scatter([0], [0], color="#1b2a3a", marker="*", s=80, zorder=4)
            ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=6.8)
            for _, r in g.iterrows():
                lab, col, mk = fam(r.rule)
                ax.scatter([r.sd], [r["mean"]], marker=mk, s=34, zorder=3, edgecolor=col, linewidth=1.1,
                           facecolor=col if r.ok else "white")
                k = kap(r.rule)
                if k is not None and "带" not in r.rule:                          # κ 10、100、1000 标在左边，免得跟相邻的挤在一起
                    off, ha = {10: ((-4, -3), "right"), 1000: ((-4, -3), "right"), 100: ((0, 5), "center"), 300: ((4, -9), "left")}.get(k, ((4, -3), "left"))
                    ax.annotate(f"κ{k:g}", (r.sd, r["mean"]), xytext=off, textcoords="offset points", fontsize=5.6, color="#2f6db5", ha=ha)
            for rule in picks(nb):                                               # 选中的格子画红圈（原来写"选中"两个字，跟 κ 标签挤在一起）
                r = g[g.rule == rule]
                if len(r):
                    ax.scatter([float(r.sd.iloc[0])], [float(r["mean"].iloc[0])], marker="o", s=150, facecolor="none", edgecolor="#b3261e", linewidth=1.0, zorder=2)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_title(f"{PL[part]}，{nb} 只", fontsize=9)
            ax.grid(color="#eef0f3", lw=0.6)
            ax.set_xlabel("账与账之间 PnL 的标准差（bp）")
            if j == 0:
                ax.set_ylabel("平均 PnL（比每日对冲多赚，bp / 份）")
    seen, hs = set(), []
    for rule in S.rule.unique():
        lab, col, mk = fam(rule)
        if lab not in seen:
            seen.add(lab)
            hs.append(plt.Line2D([], [], color=col, marker=mk, ls="", ms=7, markerfacecolor=col, label=lab))
    hs.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 这一段没打平"))
    hs.append(plt.Line2D([], [], color="#b3261e", marker="o", ls="", ms=10, markerfacecolor="none", label="红圈 = 选中的格子"))
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("第 310 / 310b 步：2016-2020 两段（选格子用）的平均-标准差；随机 50 / 100 只，每月 200 本账", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(OUT / "f310_frontier.png", dpi=170)
    plt.close(fig)


def kappa():
    """G-P：κ 跟平均、尾部平均的关系（不设带），两段 × 两种账；横线 = 原来的 G h0×0.25。"""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    cols = {("h1617", 50): "#e9a03b", ("early", 50): "#2f6db5", ("h1617", 100): "#e9a03b", ("early", 100): "#2f6db5"}
    refs = []
    for ax, (col, ttl) in zip(axs, (("mean", "平均 PnL"), ("cvar05", "最差 5% 的账的平均"))):
        for nb in (50, 100):
            for part in ("h1617", "early"):
                g = S[(S.n == nb) & (S.part == part) & S.rule.str.match(r"^G–P κ\d+$")].copy()
                g["k"] = g.rule.map(kap)
                g = g.sort_values("k")
                c = cols[(part, nb)]
                ax.plot(g.k, g[col], marker="o" if nb == 50 else "s", ms=4.5, lw=1.4, color=c, ls="-" if nb == 50 else "--",
                        label=f"{nb} 只，{PL[part].replace('起息 ', '')}")
                ref = S[(S.n == nb) & (S.part == part) & (S.rule == REFS[0])][col]
                if len(ref):                                                     # 06:20 改：50 只点线、100 只点划线，右端标数
                    ax.axhline(float(ref.iloc[0]), color=c, lw=0.9, ls=":" if nb == 50 else "-.")
                    refs.append((float(ref.iloc[0]), f"G {nb} 只 {float(ref.iloc[0]):.0f}", c))
        lo, hi = ax.get_ylim()
        last = None
        for v, lab, c in sorted(refs):                                           # 数挨得近的往上错开
            dy = 0 if last is None or (v - last[0]) > 0.05 * (hi - lo) else last[1] + 7
            ax.annotate(lab, (1.0, v), xycoords=("axes fraction", "data"), xytext=(2, dy), textcoords="offset points", fontsize=5.6, color=c, va="center")
            last = (v, dy)
        refs.clear()
        if col == "cvar05":
            for part in ("h1617", "early"):
                ax.axhline(-BUD[part], color="#b3261e", lw=0.7, ls="-")
                ax.annotate(f"额度 {PL[part].replace('起息 ', '')} -{BUD[part]:.1f}", (0.01, -BUD[part]), xycoords=("axes fraction", "data"),
                            xytext=(0, 2), textcoords="offset points", fontsize=5.8, color="#b3261e")
        ax.set_xscale("log")
        ax.set_xlabel("κ（风险厌恶 / 成本；越大调得越全）")
        ax.set_title(f"{ttl}（bp / 份）", fontsize=9)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
    axs[0].legend(fontsize=6.8, loc="lower right")
    fig.suptitle("G-P 部分调仓（不设带）：κ 跟结果的关系。颜色 = 段（橙 2016-2017，蓝 2018-2020），实线 50 只、虚线 100 只；\n水平点线 / 点划线 = 同一段原来的贪心 G h0×0.25（50 只 / 100 只，右端标数）；红线 = 额度", fontsize=8.4)
    fig.tight_layout(rect=(0, 0, 0.96, 0.90))
    fig.savefig(OUT / "f310_kappa.png", dpi=170)
    plt.close(fig)


def picks_fig():
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    parts = ["h1617", "early", "late", "h1315"]
    for i, nb in enumerate((50, 100)):
        rules = picks(nb) + REFS
        cols = ["#2a9d8f", "#2f6db5", "#1b2a3a", "#8a6d3b"][: len(rules)]
        w = 0.8 / len(rules)
        for j, (col, ttl) in enumerate((("mean", "平均 PnL"), ("cvar05", "最差 5% 的账的平均"))):
            ax = axs[i, j]
            x = np.arange(len(parts))
            for k, (rule, c) in enumerate(zip(rules, cols)):
                v = []
                for p in parts:
                    r = S[(S.n == nb) & (S.part == p) & (S.rule == rule)][col]
                    v.append(float(r.iloc[0]) if len(r) else np.nan)
                xs = x + (k - (len(rules) - 1) / 2) * w
                ax.bar(xs, v, w * 0.92, color=c, label=ascii_(rule) + ("（选中）" if rule in picks(nb) else ""), zorder=3)
                for xx, vv in zip(xs, v):
                    if np.isfinite(vv):
                        ax.text(xx, vv + (2 if vv >= 0 else -2), f"{vv:.0f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=5.4, color="#52514e")
            if col == "cvar05":
                for xx, p in zip(x, parts):
                    ax.plot([xx - 0.45, xx + 0.45], [-BUD[p]] * 2, color="#b3261e", lw=1.0, ls="--", zorder=4)
                ax.text(0.01, 0.02, "红线 = 每段的额度", transform=ax.transAxes, color="#b3261e", fontsize=6.5)
            ax.axhline(0, color="#9aa5b1", lw=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels([PL[p].replace("起息 ", "") for p in parts], fontsize=7.2)
            ax.set_title(f"{nb} 只：{ttl}（bp / 份）", fontsize=8.8)
            ax.grid(axis="y", color="#eef0f3", lw=0.6, zorder=0)
        axs[i, 0].legend(loc="upper left", fontsize=6.4)
    fig.suptitle("选中的格子在四段上的结果（2021 年以后、2013-2015 没参与挑选）；都是跟每日对冲比", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "f310_picks.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    frontier()
    kappa()
    picks_fig()
    print("saved")
