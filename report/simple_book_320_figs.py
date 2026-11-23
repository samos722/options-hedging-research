# -*- coding: utf-8 -*-
"""简化版报告第六节（第 320、322 步：分散化、单一行业的账，四段）的图。读 p3/final_book320/summary320.csv、p3/final_book322/summary322.csv。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/simple_book_320_figs.py → outputs/report_simple/f320_div.png、f320_tail.png、f320_ind.png
"""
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
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
S = pd.concat([pd.read_csv(f) for f in (P3 / "final_book320" / "summary320.csv", P3 / "final_book322" / "summary322.csv") if f.exists()], ignore_index=True)
PARTS = ["h1617", "early", "late", "h1315"]
PL = {"h1617": "起息 2016-2017", "early": "起息 2018-2020", "late": "起息 2021 年以后", "h1315": "起息 2013-2015"}
BUD = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}
RULES = ["每 5 天 + 末日 0.05", "每 7 天 + 末日 0.05", "每 10 天 + 末日 0.05", "每 10 天 + 末日 0.075", "只在末日查 0.05 带", "每 20 天 + 末日 0.075",
         "G h₀×0.25", "G h₀×0.5 + 每 20 天 + 末日 0.075", "最后的规则（第 317 步）"]
STY = {"每 5 天 + 末日 0.05": ("#7fcdbb", "p"), "每 7 天 + 末日 0.05": ("#2a9d8f", "X"), "每 10 天 + 末日 0.05": ("#1f7a6d", "P"),
       "每 10 天 + 末日 0.075": ("#2f6db5", "D"), "只在末日查 0.05 带": ("#c9a66b", "^"), "每 20 天 + 末日 0.075": ("#a9c7ec", "v"),
       "G h₀×0.25": ("#1b2a3a", "o"), "G h₀×0.5 + 每 20 天 + 末日 0.075": ("#7a8591", "s"), "最后的规则（第 317 步）": ("#6a3d9a", "h")}
LO = -100
IND = ["只有其他 50", "只有材料化工 50", "只有电子信息 50", "只有装备制造 50", "只有消费 50"]
INDC = {"只有其他 50": "#7a8591", "只有材料化工 50": "#e9a03b", "只有电子信息 50": "#2f6db5", "只有装备制造 50": "#b3261e", "只有消费 50": "#2a9d8f"}


def nm(r):
    return r.replace("h₀", "h0")


def row(des, rule, part):
    t = S[(S.design == des) & (S.rule == rule) & (S.part == part)]
    return t.iloc[0] if len(t) else None


def legend_rules(fig, extra=(), y=0.0, ncol=4):
    hs = [plt.Line2D([], [], color=STY[r][0], marker=STY[r][1], ls="", ms=7, label=nm(r)) for r in RULES]
    hs.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 这一段没打平"))
    hs.append(plt.Line2D([], [], color="#b3261e", marker="o", ls="", ms=10, markerfacecolor="none", label="红圈 = 含大行情过、去掉大行情不过"))
    hs += list(extra)
    fig.legend(handles=hs, loc="lower center", ncol=ncol, fontsize=6.8, bbox_to_anchor=(0.5, y))


def div():
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.0))
    for ax, part in zip(axs.ravel(), PARTS):
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=80, zorder=4)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=6.8)
        for r in RULES:
            t = row("6 类各 10", r, part)
            if t is None:
                continue
            c, mk = STY[r]
            ax.scatter([t.sd], [t["mean"]], marker=mk, s=48, zorder=3, edgecolor=c, facecolor=c if t.ok else "white", linewidth=1.2)
            if t.ok and not t.okx:
                ax.scatter([t.sd], [t["mean"]], marker="o", s=170, facecolor="none", edgecolor="#b3261e", linewidth=0.9, zorder=2)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_title(f"{PL[part]}（额度 -{BUD[part]:.1f}）", fontsize=9)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_xlabel("账与账之间 PnL 的标准差（bp）")
        ax.set_ylabel("平均 PnL（比每日对冲多赚，bp / 份）")
    legend_rules(fig)
    fig.suptitle("6 类各 10 只（分散化）：四段的平均-标准差；实心 = 这一段打平，红圈 = 去掉大行情不过；每月 500 本账", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    fig.savefig(OUT / "f320_div.png", dpi=170)
    plt.close(fig)


def tail():
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
    x = np.arange(len(PARTS))
    w = 0.8 / len(RULES)
    for ax, (col, ttl) in zip(axs, (("cvar05", "最差 5% 的账的平均（含大行情）"), ("cvar05_x", "最差 5% 的账的平均（去掉大行情；2016-2017 没有大行情，同上）"))):
        for k, r in enumerate(RULES):
            v = []
            for p in PARTS:
                t = row("6 类各 10", r, p)
                v.append(float(t[col]) if t is not None else np.nan)
            xs = x + (k - (len(RULES) - 1) / 2) * w
            vc = [max(vv, LO) if np.isfinite(vv) else vv for vv in v]          # 09:02 加：2013–2015 年有 −160、−313 的柱子，截在 LO，数字写在柱子里
            ax.bar(xs, vc, w * 0.9, color=STY[r][0], label=nm(r), zorder=3, edgecolor="white", linewidth=0.3)
            for xx, vv in zip(xs, v):
                if np.isfinite(vv) and vv < LO:
                    ax.text(xx, LO + 2, f"{vv:.0f}↓", ha="center", va="bottom", fontsize=4.8, color="#1b2a3a", rotation=90, zorder=5)
                elif np.isfinite(vv):
                    ax.text(xx, vv - 1.5, f"{vv:.0f}", ha="center", va="top", fontsize=4.8, color="#52514e", rotation=90)
        for xx, p in zip(x, PARTS):
            ax.plot([xx - 0.45, xx + 0.45], [-BUD[p]] * 2, color="#b3261e", lw=1.1, ls="--", zorder=4)
        ax.text(0.005, 0.03, f"红虚线 = 每段的额度（那一段每日对冲一年的交易成本）；低于 {LO} 的柱子截断，数字带 ↓", transform=ax.transAxes, color="#b3261e", fontsize=6.5)
        ax.set_ylim(LO - 12, None)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_title(ttl, fontsize=8.8)
        ax.grid(axis="y", color="#eef0f3", lw=0.6, zorder=0)
        ax.set_ylabel("bp / 份（比每日对冲）")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels([PL[p] for p in PARTS], fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.6, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("6 类各 10 只：各规则四段的尾部；柱子越往下越差，低过红虚线就不过", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT / "f320_tail.png", dpi=170)
    plt.close(fig)


def ind():
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
    for ax, part in zip(axs.ravel(), PARTS):
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=80, zorder=4)
        for des in IND:
            for r in RULES:
                t = row(des, r, part)
                if t is None:
                    continue
                c, mk = INDC[des], STY[r][1]
                ax.scatter([t.sd], [t["mean"]], marker=mk, s=30, zorder=3, edgecolor=c, facecolor=c if t.ok else "white", linewidth=1.0)
                if t.ok and not t.okx:
                    ax.scatter([t.sd], [t["mean"]], marker="o", s=110, facecolor="none", edgecolor="#b3261e", linewidth=0.8, zorder=2)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_title(f"{PL[part]}（额度 -{BUD[part]:.1f}）", fontsize=9)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_xlabel("账与账之间 PnL 的标准差（bp）")
        ax.set_ylabel("平均 PnL（bp / 份）")
    hi = [plt.Line2D([], [], color=INDC[d], marker="o", ls="", ms=6, label="行业：" + d.replace("只有", "").replace(" 50", "")) for d in IND]
    hs = [plt.Line2D([], [], color="#52514e", marker=STY[r][1], ls="", ms=7, label=nm(r)) for r in RULES]
    hs.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 没打平"))
    hs.append(plt.Line2D([], [], color="#b3261e", marker="o", ls="", ms=10, markerfacecolor="none", label="红圈 = 去掉大行情不过"))
    fig.legend(handles=hi + hs, loc="lower center", ncol=4, fontsize=6.6, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("单一行业 50 只：四段的平均-标准差（颜色 = 行业，形状 = 规则）；每月 500 本账", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    fig.savefig(OUT / "f320_ind.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    div()
    tail()
    ind()
    print("saved")
