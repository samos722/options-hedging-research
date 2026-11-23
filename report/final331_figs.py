# -*- coding: utf-8 -*-
"""第 331 步：最后的规则换成本情景 / 行权价 / 期限，相对每日对冲（同一情景下）的均值–标准差，四段（期限只有 2018–2020、2021 年以后）。
实心 = 那个情景的额度下过（平均 ≥ 0、尾部平均 ≥ −额度，去掉大行情也过），空心 = 不过。读 p3/final_book331/summary.csv（先跑 -m src.final_book331 summary）、第 317 步的主口径。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/final331_figs.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font  # noqa: E402

from src import final_book315 as F315  # noqa: E402
from src import final_book317 as F317  # noqa: E402
from src import final_book331 as F331  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = (("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"), ("h1315", "2013–2015"))
STY = {"主口径": ("#1b2a3a", "s"), "手续费 × 0.5": ("#2a6f97", "o"), "手续费 × 1.5": ("#2a6f97", "^"), "不算冲击": ("#52a675", "o"),
       "冲击 × 2": ("#52a675", "^"), "都 × 0.5": ("#6a4c93", "o"), "K90": ("#e09f3e", "v"), "K110": ("#e09f3e", "^"), "M3": ("#b3261e", "D"), "M6": ("#b3261e", "P")}
LAB = {"K90": "行权价 90%", "K110": "行权价 110%", "M3": "期限 3 个月", "M6": "期限 6 个月"}


def main():
    _font()
    S = pd.read_csv(F331.OUT / "summary.csv")
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for part, _ in PARTS:
        z = np.load(F317.OUT / f"book_{part}_100_b0.npz")
        v, vx = z["V"].ravel(), z["Vx"].ravel()
        rows.append(dict(kind="成本", case="主口径", part=part, rule="final", budget=B[part], mean=v.mean(), cvar=cv(v), mean_x=vx.mean(), cvar_x=cv(vx), sd=v.std()))
    M = pd.DataFrame(rows)
    sd = {}
    for kind, sub in (("cost", "成本"), ("strike", "行权价"), ("tenor", "期限")):
        for f in (F331.OUT / kind).glob("book_*.npz"):
            z = np.load(f)
            case, part = f.stem[5:].rsplit("_", 1)
            sd[(case, part)] = z["V_final"].ravel().std()
    S["sd"] = [sd.get((r.case, r.part), np.nan) for r in S.itertuples()]
    S = pd.concat([M, S[S.rule == "final"]], ignore_index=True)
    S["okall"] = (S["mean"] >= 0) & (S["cvar"] >= -S["budget"]) & ((S.part == "h1617") | ((S["mean_x"] >= 0) & (S["cvar_x"] >= -S["budget"])))
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.8))
    for ax, (part, title) in zip(axs, PARTS):
        T = S[S.part == part]
        for r in T.itertuples():
            c, mk = STY.get(r.case, ("#999999", "o"))
            ax.scatter(r.sd, r.mean, color=c if r.okall else "white", edgecolor=c, marker=mk, s=70 if r.case == "主口径" else 48, lw=1.4, zorder=5)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(0, max(T.sd.max() * 1.15, 1)); ax.set_ylim(min(0, T["mean"].min()) - 5, T["mean"].max() * 1.12)
        ax.set_title(title, fontsize=9.5); ax.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8); ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("平均多赚 d（bp / 份，同一情景下跟每日对冲比）")
    hs = [plt.Line2D([], [], color=c, marker=mk, ls="", ms=7, label=LAB.get(k, k)) for k, (c, mk) in STY.items()]
    hs.append(plt.Line2D([], [], color="#555555", marker="o", ls="", ms=7, markerfacecolor="white", label="空心 = 按那个情景的额度不过"))
    fig.legend(handles=hs, loc="lower center", ncol=6, fontsize=7.6, frameon=False)
    fig.suptitle("100 只：最后的规则换成本 / 行权价 / 期限（每个情景的额度 = 那个情景下 50 只每日对冲的成本；每个起息月前 200 本）", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(OUT / "final331.png", dpi=160)
    S.to_csv(OUT / "final331_table.csv", index=False, encoding="utf-8-sig")
    print("saved")


if __name__ == "__main__":
    main()
