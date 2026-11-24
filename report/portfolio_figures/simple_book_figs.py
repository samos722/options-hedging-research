# -*- coding: utf-8 -*-
"""简化版报告的图。读 outputs/report_simple/tail.csv（report/simple_book_calc.py）。
    /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_figs → outputs/report_simple/ 下的 cost_div.png、effect_div.png、frontier_div.png、
    effect_ind.png、frontier_ind.png
图里的负号用 ASCII "-"（冬青黑体没有 U+2212）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf236_figs import _font  # noqa: E402

OUT = ROOT / "outputs" / "report_simple"
PARTS = {"h1617": "2016-2017", "early": "2018-2020", "late": "2021 年以后"}
PCOL = {"h1617": "#8fb3d9", "early": "#2f6db5", "late": "#1b2a3a"}
DIV = "6 类各 10"
ORDER = ["每天检查 0.05 带", "每 10 天", "每 15 天", "每 20 天", "每 30 天", "每 60 天", "每 10 天 + 0.10", "每 15 天 + 0.10", "每 20 天 + 0.075",
         "每 30 天 + 0.10", "每 60 天 + 0.10", "最后交易日 0.05 带"]
SHORT = {"每天检查 0.05 带": "每天查 0.05 带", "每 10 天": "每 10 天", "每 15 天": "每 15 天", "每 20 天": "每 20 天", "每 30 天": "每 30 天", "每 60 天": "每 60 天",
         "每 10 天 + 0.10": "每 10 天 + 末日 0.10", "每 15 天 + 0.10": "每 15 天 + 末日 0.10", "每 20 天 + 0.075": "每 20 天 + 末日 0.075",
         "每 30 天 + 0.10": "每 30 天 + 末日 0.10", "每 60 天 + 0.10": "每 60 天 + 末日 0.10", "最后交易日 0.05 带": "只在末日查 0.05 带"}
STY = {"每天检查 0.05 带": ("#8a6d3b", "^"), "每 10 天": ("#7f1d1d", "o"), "每 15 天": ("#b3261e", "o"), "每 20 天": ("#e07a5f", "v"),
       "每 30 天": ("#f2a07b", "<"), "每 60 天": ("#c9a29a", ">"), "每 10 天 + 0.10": ("#0f5c54", "D"), "每 15 天 + 0.10": ("#1f7a70", "P"),
       "每 20 天 + 0.075": ("#2a9d8f", "X"), "每 30 天 + 0.10": ("#5fb8ab", "d"), "每 60 天 + 0.10": ("#9fd6cd", "h"), "最后交易日 0.05 带": ("#2f6db5", "s")}
IND = ["其他", "材料化工", "电子信息", "装备制造", "消费"]
IND_RULES = ["每天检查 0.05 带", "每 10 天", "每 20 天", "每 10 天 + 0.10", "每 15 天 + 0.10", "每 30 天 + 0.10", "最后交易日 0.05 带"]
EVERY_N = [(2, "每 2 天"), (3, "每 3 天"), (5, "每 5 天"), (7, "每 7 天"), (10, "每 10 天"), (15, "每 15 天"), (20, "每 20 天"), (30, "每 30 天"), (60, "每 60 天")]
COMBO_N = [(10, "每 10 天 + 0.10"), (15, "每 15 天 + 0.10"), (30, "每 30 天 + 0.10"), (60, "每 60 天 + 0.10")]
ICOL = {"其他": "#e9a03b", "材料化工": "#8a6d3b", "电子信息": "#b3261e", "装备制造": "#2f6db5", "消费": "#9b59b6"}
YUAN = 300                                                                      # 1bp × 300 万名义本金 = 300 元


def val(T, des, rule, part, col):
    return float(T[(T.design == des) & (T.rule == rule) & (T.part == part)][col].iloc[0])


def cost(T, des, fname):
    fig, axs = plt.subplots(1, 3, figsize=(11, 5.6), sharey=True)
    labs = ["每日对冲（基准）"] + [SHORT[r] for r in ORDER]
    for ax, (part, plab) in zip(axs, PARTS.items()):
        fee = [val(T, des, ORDER[0], part, "fee0")] + [val(T, des, r, part, "fee") for r in ORDER]
        imp = [val(T, des, ORDER[0], part, "imp0")] + [val(T, des, r, part, "imp") for r in ORDER]
        y = np.arange(len(labs))[::-1]
        ax.barh(y, fee, color="#1b2a3a", height=0.62, label="手续费", zorder=3)
        ax.barh(y, imp, left=fee, color="#9aa5b1", height=0.62, label="冲击", zorder=3)
        for yy, a, b in zip(y, fee, imp):
            ax.text(a + b + 0.8, yy, f"{a + b:.0f}bp = {(a + b) * YUAN / 1e4:.2f} 万元", va="center", fontsize=6.6, color="#1b2a3a", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        ax.axvline(fee[0] + imp[0], color="#b3261e", lw=0.8, ls="--", zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels(labs, fontsize=7.2)
        ax.set_xlim(0, (fee[0] + imp[0]) * 1.75)
        ax.set_title(f"起息 {plab}", fontsize=9)
        ax.set_xlabel("每份合约一年的交易成本（bp；1bp = 300 元）")
        ax.grid(axis="x", color="#eef0f3", lw=0.6, zorder=0)
    axs[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("分散化的账（6 个行业各 10 只）：每份合约一年花多少交易成本，每日对冲（红色虚线）和各条规则", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / fname, dpi=170)
    plt.close(fig)


def effect(T, des, rules, ax_row, title_suffix="", budget_text=True):
    """一行三格：省下的交易成本、平均 PnL、最差 5%（横条，三段分颜色）。"""
    y0 = np.arange(len(rules))[::-1]
    h = 0.26
    for j, (col, ttl) in enumerate((("saved", "省下的交易成本"), ("mean", "平均 PnL（比每日对冲多赚）"), ("cvar05", "最差 5% 的账的平均（比每日对冲少赚）"))):
        ax = ax_row[j]
        for k, part in enumerate(PARTS):
            v = [val(T, des, r, part, col) for r in rules]
            ax.barh(y0 + (1 - k) * h, v, h * 0.92, color=PCOL[part], label=PARTS[part], zorder=3)
            for yy, vv in zip(y0 + (1 - k) * h, v):
                ax.text(vv + (1.5 if vv >= 0 else -1.5), yy, f"{vv:.0f}", va="center", ha="left" if vv >= 0 else "right", fontsize=5.6, color="#52514e", zorder=6,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.8) if col == "cvar05" else None)
        ax.axvline(0, color="#9aa5b1", lw=0.6)
        if col == "cvar05":                                                    # 每段自己的额度（用户 11-21：每段各自卡线），颜色同段
            for k, part in enumerate(PARTS):
                b = val(T, des, rules[0], part, "budget")
                ax.axvline(-b, color=PCOL[part], lw=1.0, ls="--", zorder=4)
            bs = " / ".join(f"-{val(T, des, rules[0], p, 'budget'):.0f}" for p in PARTS)
            if budget_text:
                ax.text(0.02, 0.015, f"虚线 = 每段的额度\n{bs}（颜色同段）", transform=ax.transAxes, color="#b3261e", fontsize=6.3, va="bottom", ha="left",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9), zorder=6)
        ax.set_yticks(y0)
        ax.set_yticklabels([SHORT[r] for r in rules] if j == 0 else [], fontsize=7.2)
        ax.set_title(ttl + title_suffix, fontsize=8.6)
        ax.grid(axis="x", color="#eef0f3", lw=0.6, zorder=0)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.08)
    return ax_row


def effect_div(T, des, fname):
    fig, axs = plt.subplots(1, 3, figsize=(11, 6.6))
    effect(T, des, ORDER, axs)
    for ax in axs:
        ax.set_xlabel("bp / 份")
    hs, ls = axs[2].get_legend_handles_labels()
    fig.legend(hs, [f"起息 {l}" for l in ls], loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.962))
    fig.suptitle("分散化的账（6 个行业各 10 只）：省了多少交易成本、平均多赚多少、最差 5% 的账的平均（都是跟每日对冲比）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(OUT / fname, dpi=170)
    plt.close(fig)


def frontier(T, designs, rules, fname, title, color_by="rule"):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, (part, plab) in zip(axs, PARTS.items()):
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=80, zorder=4)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=6.8)
        for des in designs:
            for r in rules:
                c, mk = STY[r]
                if color_by == "industry":
                    c = ICOL[des.replace("只有", "").replace(" 50", "")]
                ax.scatter([val(T, des, r, part, "sd")], [val(T, des, r, part, "mean")], color=c, marker=mk, s=30, zorder=3, edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(-3, ax.get_xlim()[1] * 1.06)
        ax.set_title(f"起息 {plab}", fontsize=9)
        ax.set_xlabel("账与账之间 PnL 的标准差（bp）")
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("平均 PnL（bp / 份）")
    if color_by == "industry":
        hs = [plt.Line2D([], [], color="#52514e", marker=STY[r][1], ls="", ms=6, label=SHORT[r]) for r in rules]
        from matplotlib.patches import Patch
        hs += [plt.Line2D([], [], color=c, lw=5, label=k) for k, c in ICOL.items()]
        ncol = 5
    else:
        hs = [plt.Line2D([], [], color=STY[r][0], marker=STY[r][1], ls="", ms=6, label=SHORT[r]) for r in rules]
        ncol = 4
    fig.legend(handles=hs, loc="lower center", ncol=ncol, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.12 if color_by == "industry" else 0.1, 1, 0.94))
    fig.savefig(OUT / fname, dpi=170)
    plt.close(fig)


def tail_div(T, des, fname):
    """左尾：每本账比每日对冲多赚 / 少赚的累积分布（最下面 20%），三段，额度线 = 每段自己的。"""
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
    for ax, (part, plab) in zip(axs, PARTS.items()):
        z = np.load(OUT / f"dist_{part}.npz")
        for r in ("每天检查 0.05 带", "每 10 天", "每 30 天", "每 15 天 + 0.10", "每 30 天 + 0.10", "最后交易日 0.05 带"):
            v = np.sort(z[f"{r}|{des}"])
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=STY[r][0], lw=1.4, ls="--" if r in ("每 10 天", "每 30 天") else "-", label=SHORT[r])
        b = val(T, des, ORDER[0], part, "budget")
        ax.axvline(-b, color="#b3261e", lw=0.9, ls=":")
        ax.text(-b - 2, 0.19, f"额度 -{b:.0f}", color="#b3261e", fontsize=7, ha="right")
        ax.axhline(0.05, color="#52514e", lw=0.7, ls=":")
        ax.text(-198, 0.052, "5%", color="#52514e", fontsize=7, va="bottom")
        ax.axvline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(-200, 60)
        ax.set_ylim(0, 0.2)
        ax.set_title(f"起息 {plab}", fontsize=9)
        ax.set_xlabel("每本账比每日对冲多赚多少（bp / 份）")
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("不超过横轴的账的比例")
    hs, ls = axs[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("分散化的账（6 个行业各 10 只）：最差的那些账（累积分布最下面 20%）。5% 横线以下那一段越往左拖，最差 5% 的平均越差", fontsize=9.3)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(OUT / fname, dpi=170)
    plt.close(fig)


def interval(T, des, fname):
    """调仓间隔 N（每 N 天）跟平均 PnL、最差 5% 的平均、成本的关系；N = 1 是每日对冲本身。实线 = 只按时间，虚线 = 加末日 0.10。"""
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.0))
    for k, part in enumerate(PARTS):
        for rules, ls, lab in ((EVERY_N, "-", "只按时间"), (COMBO_N, "--", "加末日 0.10")):
            xs = ([1] if ls == "-" else []) + [n for n, _ in rules]
            for ax, col in zip(axs, ("mean", "cvar05", "cost_ratio")):
                ys = ([0.0 if col != "cost_ratio" else 100.0] if ls == "-" else []) + [val(T, des, r, part, col) * (100 if col == "cost_ratio" else 1) for _, r in rules]
                ax.plot(xs, ys, color=PCOL[part], ls=ls, marker="o" if ls == "-" else "D", ms=3.5, lw=1.4,
                        label=f"起息 {PARTS[part]}，{lab}" if ax is axs[0] else None)
        axs[1].axhline(-val(T, des, ORDER[0], part, "budget"), color=PCOL[part], lw=0.8, ls=":")
    for ax, ttl in zip(axs, ("平均 PnL（比每日对冲多赚，bp）", "最差 5% 的账的平均（bp；点线 = 每段的额度）", "交易成本占每日对冲（%）")):
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 7, 10, 15, 20, 30, 60])
        ax.set_xticklabels(["每日", "2", "3", "5", "7", "10", "15", "20", "30", "60"], fontsize=7)
        ax.set_xlabel("每 N 天调一次")
        ax.set_title(ttl, fontsize=8.6)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("分散化的账（6 个行业各 10 只）：调仓间隔越长会怎样（每日对冲 = 最左边那个点）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    fig.savefig(OUT / fname, dpi=170)
    plt.close(fig)


def effect_ind(T, fname):
    fig, axs = plt.subplots(len(IND), 3, figsize=(11, 14.5))
    for i, ind in enumerate(IND):
        effect(T, f"只有{ind} 50", IND_RULES, axs[i], title_suffix=f"：{ind}", budget_text=False)
    for ax in axs[-1]:
        ax.set_xlabel("bp / 份")
    hs, ls = axs[0, 2].get_legend_handles_labels()
    fig.legend(hs, [f"起息 {l}" for l in ls], loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.968))
    bs = " / ".join(f"-{val(T, '6 类各 10', IND_RULES[0], p, 'budget'):.0f}" for p in PARTS)
    fig.suptitle(f"单一行业 50 只：省了多少交易成本、平均多赚多少、最差 5% 的账的平均（都是跟每日对冲比；右列虚线 = 每段的额度 {bs}，颜色同段）", fontsize=9.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / fname, dpi=160)
    plt.close(fig)


def abs_div(T, des, fname):
    """绝对 PnL：每日对冲和各规则，平均、最差 5% 的账（每份合约一年，bp）。"""
    labs = ["每日对冲（基准）"] + [SHORT[r] for r in ORDER]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.8), sharey=True)
    y0 = np.arange(len(labs))[::-1]
    h = 0.26
    for ax, (c0, c1, ttl) in zip(axs, (("abs0_mean", "abs_mean", "平均绝对 PnL"), ("abs0_cvar05", "abs_cvar05", "最差 5% 的账的平均绝对 PnL"))):
        for k, part in enumerate(PARTS):
            v = [val(T, des, ORDER[0], part, c0)] + [val(T, des, r, part, c1) for r in ORDER]
            ax.barh(y0 + (1 - k) * h, v, h * 0.92, color=PCOL[part], label=f"起息 {PARTS[part]}", zorder=3)
            for yy, vv in zip(y0 + (1 - k) * h, v):
                ax.text(vv + (4 if vv >= 0 else -4), yy, f"{vv:.0f}", va="center", ha="left" if vv >= 0 else "right", fontsize=5.6, color="#52514e")
        ax.axvline(0, color="#9aa5b1", lw=0.6)
        ax.set_yticks(y0)
        ax.set_yticklabels(labs, fontsize=7.2)
        ax.set_title(ttl, fontsize=8.8)
        ax.set_xlabel("每份合约一年的绝对 PnL（bp；1bp = 300 元）")
        ax.grid(axis="x", color="#eef0f3", lw=0.6, zorder=0)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.06)
    hs, ls = axs[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("分散化的账（6 个行业各 10 只）：绝对 PnL = 权利金 - 到期赔付 + 股票对冲盈亏 - 交易成本（不是跟每日对冲比，不用来判打平）", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / fname, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    T = pd.read_csv(OUT / "tail.csv")
    cost(T, DIV, "cost_div.png")
    effect_div(T, DIV, "effect_div.png")
    frontier(T, [DIV], ORDER, "frontier_div.png", "分散化的账（6 个行业各 10 只）：各规则的平均 PnL（比每日对冲多赚）和账与账之间的标准差")
    abs_div(T, DIV, "abs_div.png")
    tail_div(T, DIV, "tail_div.png")
    interval(T, DIV, "interval_div.png")
    effect_ind(T, "effect_ind.png")
    frontier(T, [f"只有{i} 50" for i in IND], IND_RULES, "frontier_ind.png", "单一行业 50 只：平均 PnL 和账与账之间的标准差（颜色 = 行业，形状 = 规则）", color_by="industry")
    print("saved")
