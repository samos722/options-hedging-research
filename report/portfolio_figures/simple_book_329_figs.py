# -*- coding: utf-8 -*-
"""简化版报告第七节（第 329 步：随机 50 / 100 只的每 5、7 天 + 末日 0.05 换成本 / 行权价 / 期限）的图。读 p3/final_book329/summary329.csv、p3/final_book328/phases328.csv（主口径，k = 0）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_329_figs → outputs/report_simple/f329.png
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
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
PARTS = ["h1617", "early", "late", "h1315"]
PL = {"h1617": "起息 2016-2017", "early": "起息 2018-2020", "late": "起息 2021 年以后", "h1315": "起息 2013-2015"}
BUD0 = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}
CASES = ["主口径", "手续费×0.5", "手续费×1.5", "不算冲击", "冲击×2", "都×0.5", "K90", "K110", "M6", "M3"]
LAB = {"主口径": "主口径", "手续费×0.5": "费×0.5", "手续费×1.5": "费×1.5", "不算冲击": "无冲击", "冲击×2": "冲击×2", "都×0.5": "都×0.5",
       "K90": "K 90%", "K110": "K 110%", "M6": "6 个月", "M3": "3 个月"}
STY = {(100, "每 5 天 + 末日 0.05"): ("#1f7a6d", "p"), (100, "每 7 天 + 末日 0.05"): ("#2a9d8f", "X"),
       (50, "每 5 天 + 末日 0.05"): ("#b3261e", "p"), (50, "每 7 天 + 末日 0.05"): ("#e9a03b", "X")}


def load():
    S = pd.read_csv(P3 / "final_book329" / "summary329.csv")
    S = S[S.kind != "base"]
    B = pd.read_csv(P3 / "final_book328" / "phases328.csv")
    B = B[B.k == 0].copy()
    B["case"], B["budget"] = "主口径", B.part.map(BUD0)
    return pd.concat([S, B[["case", "part", "nb", "rule", "budget", "mean", "cvar05", "cvar05_x", "sd", "okx"]]], ignore_index=True)


def fig():
    S = load()
    fig, axs = plt.subplots(2, 4, figsize=(11, 7.2))
    for c, part in enumerate(PARTS):
        ax = axs[0, c]
        cs = [cc for cc in CASES if len(S[(S.case == cc) & (S.part == part)])]
        x = np.arange(len(cs))
        for k, (key, (col, mk)) in enumerate(STY.items()):
            y = []
            for cc in cs:
                t = S[(S.case == cc) & (S.part == part) & (S.nb == key[0]) & (S.rule == key[1])]
                if not len(t):
                    y.append(np.nan); continue
                t = t.iloc[0]
                v = min(t.cvar05, t.cvar05_x) if part != "h1617" else t.cvar05
                y.append(v / t.budget)
            ax.scatter(x + (k - 1.5) * 0.15, y, marker=mk, s=26, color=col, zorder=3)
        ax.axhline(-1, color="#b3261e", lw=1.1, ls="--")
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([LAB[cc] for cc in cs], rotation=90, fontsize=6.3)
        ax.set_title(PL[part], fontsize=8.5)
        ax.grid(axis="y", color="#eef0f3", lw=0.6)
        if c == 0:
            ax.set_ylabel("尾部平均 ÷ 那个情景的额度\n低于红虚线（-1）就不过", fontsize=7.5)
        ax = axs[1, c]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=70, zorder=4)
        for key, (col, mk) in STY.items():
            t = S[(S.part == part) & (S.nb == key[0]) & (S.rule == key[1])]
            ok = t.okx.astype(bool).values
            ax.scatter(t.sd, t["mean"], marker=mk, s=30, edgecolor=col, facecolor=np.where(ok, col, "white"), linewidth=1.0, zorder=3)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.grid(color="#eef0f3", lw=0.6)
        ax.set_xlabel("账与账之间 PnL 的标准差（bp）", fontsize=7.5)
        if c == 0:
            ax.set_ylabel("平均 PnL（比每日对冲，bp / 份）", fontsize=7.5)
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="", ms=7, label=f"{k[0]} 只：{k[1]}") for k, (col, mk) in STY.items()]
    hs.append(plt.Line2D([], [], color="#52514e", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 这个情景这一段不稳过"))
    hs.append(plt.Line2D([], [], color="#1b2a3a", marker="*", ls="", ms=8, label="每日对冲（原点）"))
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("第 329 步：随机 50 / 100 只，换成本 / 行权价 / 期限（上：尾部 ÷ 额度；下：平均-标准差，每个点一个情景）\n费 = 手续费，无冲击 = 不算冲击，K = 行权价，6 / 3 个月 = 期限", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(OUT / "f329.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    fig()
    print("saved")
