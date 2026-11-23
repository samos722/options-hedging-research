# -*- coding: utf-8 -*-
"""第 301 步（描述；第 307 步起 G 换成新备选 h₀×0.25，账在 p3/final_book305/，表另存 years307.csv）：100 只的 0.05 带和贪心 G 按起息年（2013–2025）。用已有的账：
带的账：2013–2015 = p3/final_book292/book_100_band.npz，2016 年以后 = p3/final_book283/e/book_*_100_band.npz；G ×0.25 = p3/final_book305/book_*_100_G_0.25.npz。表 → p3/final_book299/years307.csv（第 301 步原表 years301.csv 不动），图 → outputs/report_etf236/years_g.png。
    /Users/yrx/opt/anaconda3/bin/python report/years301_figs.py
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

from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
GL = "贪心 G h0×0.25"


def _year(w):
    return 2025 if w == "last1y" else int(w[:4])


def load():
    rows = []
    for lab, tg in (("0.05 带", "band"), (GL, "G_0.25")):
        if tg == "band":
            z = np.load(OUTD / "final_book292" / "book_100_band.npz")
        else:
            z = np.load(OUTD / "final_book305" / "book_h1315_100_G_0.25.npz")
        parts = [("2013–2015", z["V"], [str(w) for w in z["wins"]])]
        for part in ("h1617", "early", "late"):
            y = np.load(OUTD / "final_book283" / "e" / f"book_{part}_100_band.npz") if tg == "band" else np.load(OUTD / "final_book305" / f"book_{part}_100_G_0.25.npz")
            parts.append((part, y["V"], [str(w) for w in y["wins"]]))
        for _, V, wins in parts:
            for i, w in enumerate(wins):
                rows.append(dict(rule=lab, year=_year(w), win=w, bmean=V[i].mean(), books=V[i]))
    return rows


def main():
    _font()
    rows = load()
    T = []
    for lab in ("0.05 带", GL):
        for y in range(2013, 2026):
            rr = [r for r in rows if r["rule"] == lab and r["year"] == y]
            if not rr:
                continue
            allb = np.concatenate([r["books"] for r in rr])
            T.append(dict(rule=lab, year=y, nbatch=len(rr), mean=allb.mean(), worst_batch=min(r["bmean"] for r in rr), best_batch=max(r["bmean"] for r in rr),
                          q05=np.quantile(allb, 0.05), share_neg=float((allb < 0).mean())))
    T = pd.DataFrame(T)
    (OUTD / "final_book299").mkdir(parents=True, exist_ok=True)
    T.to_csv(OUTD / "final_book299" / "years307.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(T.round(1).to_string(index=False))
    fig, ax = plt.subplots(figsize=(11, 4.4))
    cols = {"0.05 带": "#b3261e", GL: "#6a4c93"}
    for k, lab in enumerate(("0.05 带", GL)):
        t = T[T.rule == lab]
        x = t.year.values + (-0.17 if k == 0 else 0.17)
        ax.vlines(x, t.worst_batch, t.best_batch, color=cols[lab], lw=2.2, alpha=0.55)
        ax.scatter(x, t["mean"], color=cols[lab], s=26, zorder=3, label=f"{lab}：当年平均（竖线 = 最差一批到最好一批的批平均）")
        ax.scatter(x, t.q05, color=cols[lab], marker="_", s=120, zorder=3)
    ax.axhline(0, color="#9aa5b1", lw=0.7)
    ax.axhline(-41.5, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
    ax.axvspan(2012.5, 2015.5, color="#eef0f3", zorder=0)
    ax.text(2014, ax.get_ylim()[1] * 0.92, "2013–2015 年起息（样本外）", ha="center", fontsize=8, color="#555555")
    ax.set_xticks(range(2013, 2026))
    ax.set_xlabel("起息年（2025 含最近一年）")
    ax.set_ylabel("相对每日对冲的 d（bp / 份，100 只的账）")
    ax.set_title("100 只的账按起息年：推荐的 0.05 带 vs 备选贪心 G（短横 = 当年账的最差 5%；虚线 = -41.5）", fontsize=9.5)
    ax.grid(color="#eef0f3", lw=0.6)
    ax.legend(fontsize=7.4, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "years_g.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
