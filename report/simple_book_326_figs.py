# -*- coding: utf-8 -*-
"""简化版报告第六节（第 326 步：时点收益按自然年拆，对照个股的方差比）的图。读 p3/final_book326/years326.csv。
    /Users/yrx/opt/anaconda3/bin/python report/simple_book_326_figs.py → outputs/report_simple/f326.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from etf236_figs import _font  # noqa: E402

OUT = ROOT / "outputs" / "report_simple"
W = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book326" / "years326.csv", index_col=0)
RUL = [("band", "每天查 0.05 带", "#7a8591", "o"), ("e10", "每 10 天", "#2f6db5", "D"),
       ("lastband", "只在末日查 0.05 带", "#c9a66b", "^"), ("e10h05", "每 10 天 + 末日 0.05", "#1f7a6d", "P")]


def fig():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=(1.25, 1)))
    yrs = W.index.values
    for k, lab, c, mk in RUL:
        a1.plot(yrs, W[k], color=c, marker=mk, ms=5, lw=1.4, label=lab)
    a1.axhline(0, color="#52514e", lw=0.7)
    a1.set_xticks(yrs)
    a1.set_xticklabels([f"{y}" if y != yrs.max() else f"{y}*" for y in yrs], rotation=45, fontsize=7.5)
    a1.set_ylabel("时点（bp / 份 / 年）")
    a1.set_title("每年的时点收益（* = 到 10 月 29 日）", fontsize=9)
    a1.grid(color="#eef0f3", lw=0.6)
    a1.legend(fontsize=7, loc="upper right")
    for k, lab, c, mk in RUL[2:]:
        a2.scatter(W.vr5, W[k] / (W["var"] * 1e4), color=c, marker=mk, s=40, label=lab, zorder=3)
    for y, r in W.iterrows():
        a2.annotate(str(y)[2:], (r.vr5, r.e10h05 / (r["var"] * 1e4)), xytext=(4, -3), textcoords="offset points", fontsize=6.3, color="#1f7a6d")
    a2.axvline(1, color="#9aa5b1", lw=0.7, ls="--")
    a2.text(0.995, 0.97, "VR < 1：往回走", transform=a2.get_xaxis_transform(), ha="right", va="top", fontsize=7, color="#52514e")
    a2.text(1.005, 0.97, "VR > 1：接着走", transform=a2.get_xaxis_transform(), ha="left", va="top", fontsize=7, color="#52514e")
    a2.set_xlabel("当年个股的方差比 VR(5)（各股平均，Lo & MacKinlay 1988）")
    a2.set_ylabel("时点 ÷ 当年日收益方差（×1e4）")
    a2.set_title("时点 ÷ 方差 对 VR(5)（数字 = 年份，标在每 10 天 + 末日 0.05 上）", fontsize=9)
    a2.grid(color="#eef0f3", lw=0.6)
    a2.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1, 0.9))
    fig.suptitle("第 326 步：时点收益年年为正，但跟个股日收益的方差比只部分对得上；2015 年（VR 最大）时点仍为正", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "f326.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    fig()
    print("saved")
