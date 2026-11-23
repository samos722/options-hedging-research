# -*- coding: utf-8 -*-
"""简化版报告第六节（第 327 步：6 类各 10 只的每 5、7 天 + 末日 0.05 换成本 / 行权价 / 期限）的图。读 p3/final_book327/summary327.csv、p3/final_book322/summary322.csv（主口径）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/simple_book_327_figs.py → outputs/report_simple/f327.png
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
PARTS = ["h1617", "early", "late", "h1315"]
PL = {"h1617": "起息 2016-2017", "early": "起息 2018-2020", "late": "起息 2021 年以后", "h1315": "起息 2013-2015"}
BUD0 = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}
CASES = [("base", "主口径"), ("cost", "手续费×0.5"), ("cost", "手续费×1.5"), ("cost", "不算冲击"), ("cost", "冲击×2"), ("cost", "都×0.5"),
         ("strike", "K90"), ("strike", "K110"), ("tenor", "M6"), ("tenor", "M3")]
LAB = {"主口径": "主口径", "手续费×0.5": "费×0.5", "手续费×1.5": "费×1.5", "不算冲击": "无冲击", "冲击×2": "冲击×2", "都×0.5": "都×0.5",
       "K90": "K 90%", "K110": "K 110%", "M6": "6 个月", "M3": "3 个月"}
RUL = [("每 5 天 + 末日 0.05", "#7fcdbb", "p"), ("每 7 天 + 末日 0.05", "#2a9d8f", "X")]


def load():
    S = pd.read_csv(P3 / "final_book327" / "summary327.csv")
    B = pd.read_csv(P3 / "final_book322" / "summary322.csv")
    B = B[(B.design == "6 类各 10") & B.rule.isin([r for r, _, _ in RUL])].copy()
    B["kind"], B["case"], B["budget"] = "base", "主口径", B.part.map(BUD0)
    S = S[S.kind != "base"]
    return pd.concat([S, B[S.columns.intersection(B.columns)]], ignore_index=True)


def fig():
    S = load()
    fig, axs = plt.subplots(2, 4, figsize=(11, 7.4))
    for c, part in enumerate(PARTS):
        ax = axs[0, c]
        cs = [cc for cc in CASES if len(S[(S.case == cc[1]) & (S.part == part)])]
        x = np.arange(len(cs))
        for k, (r, col, mk) in enumerate(RUL):
            v = []
            for _, cc in cs:
                t = S[(S.case == cc) & (S.part == part) & (S.rule == r)]
                v.append(float(min(t.cvar05.iloc[0], t.cvar05_x.iloc[0] if part != "h1617" else 0)) if len(t) else np.nan)
            ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=r, zorder=3)
        for xx, (_, cc) in zip(x, cs):
            t = S[(S.case == cc) & (S.part == part)]
            ax.plot([xx - 0.42, xx + 0.42], [-float(t.budget.iloc[0])] * 2, color="#b3261e", lw=1.2, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([LAB[cc] for _, cc in cs], rotation=90, fontsize=6.3)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_title(PL[part], fontsize=8.5)
        ax.grid(axis="y", color="#eef0f3", lw=0.6, zorder=0)
        if c == 0:
            ax.set_ylabel("尾部平均（含 / 去掉大行情取深的）\n红线 = 那个情景的额度（取负）", fontsize=7.5)
        ax = axs[1, c]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=70, zorder=4)
        for r, col, mk in RUL:
            t = S[(S.part == part) & (S.rule == r)]
            ok = t.okx.astype(bool).values
            ax.scatter(t.sd, t["mean"], marker=mk, s=36, edgecolor=col, facecolor=np.where(ok, col, "white"), linewidth=1.1, zorder=3)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_xlabel("账与账之间 PnL 的标准差（bp）", fontsize=7.5)
        if c == 0:
            ax.set_ylabel("平均 PnL（比每日对冲，bp / 份）", fontsize=7.5)
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="", ms=7, label=r) for r, col, mk in RUL]
    hs.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 这个情景这一段不稳过"))
    hs.append(plt.Line2D([], [], color="#1b2a3a", marker="*", ls="", ms=8, label="每日对冲（原点）"))
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("第 327 步：6 类各 10 只，换成本 / 行权价 / 期限（上：尾部和额度；下：平均-标准差，每个点一个情景）\n费 = 手续费，无冲击 = 不算冲击，K = 行权价，6 / 3 个月 = 期限", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(OUT / "f327.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    fig()
    print("saved")
