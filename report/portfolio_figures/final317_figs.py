# -*- coding: utf-8 -*-
"""第 313～317 步：最后的规则（G h₀×0.5 + 按波动三档清零 + 末日 0.075）跟对照的均值–标准差，四段（前 200 本）+ 2012 年留出集。
读 p3/final_book317/（book_*、hold_*）、第 311 步（E20、E15、G×0.25、0.05 带的前 200 本）→ outputs/report_etf236/final317.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.final317_figs
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font  # noqa: E402

from src import final_book311 as F311  # noqa: E402
from src import final_book315 as F315  # noqa: E402
from src import final_book317 as F317  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PANELS = (("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"), ("h1315", "2013–2015"), ("h12", "2012 年起息（留出集）"))
STY = {"final": ("#e09f3e", "s", 90, "最后的规则：G h0×0.5 + 按波动三档清零（10 / 20 / 40 天）+ 末日 0.075"),
       "E20": ("#2a6f97", "o", 28, "G h0×0.5 + 每 20 天 + 末日 0.075（第 311 步）"),
       "E15": ("#52a675", "o", 40, "G h0×0.5 + 每 15 天 + 末日 0.075"),
       "G0.25": ("#6a4c93", "*", 110, "单独的 G h0×0.25"),
       "band": ("#b3261e", "^", 50, "只在最后交易日查的 0.05 带"),
       "ind": ("#9aa5b1", "D", 30, "行业那条（不采用，只当对照）")}


def _pts(part):
    if part == "h12":
        out = {}
        for r in STY:
            f = F317.OUT / f"hold_h12_100_{r}_0-200.npz"
            if f.exists():
                out[r] = np.load(f)["V"].ravel()
        return out
    bk, _ = F311._books(part, 100)
    out = {"final": np.load(F317.OUT / f"book_{part}_100_b0.npz")["V"].ravel(),
           "E20": bk["G×0.5 + E20 + 0.075"][1].ravel(), "E15": bk["G×0.5 + E15 + 0.075"][1].ravel(),
           "G0.25": bk["G×0.25（对照）"][1].ravel(), "band": bk["最后交易日 0.05 带（对照）"][1].ravel()}
    return out


def main():
    _font()
    B = F315._budgets(); B["h12"] = 69.059
    fig, axs = plt.subplots(1, 5, figsize=(17, 4.6))
    for ax, (part, title) in zip(axs, PANELS):
        P = _pts(part)
        xs = [0.0]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=50, zorder=3)
        for r, v in P.items():
            col, mk, sz, _ = STY[r]
            ax.scatter(v.std(), v.mean(), color=col, marker=mk, s=sz, zorder=4 if r == "final" else 6, alpha=0.8 if r == "final" else 1.0,
                       edgecolor="#111111" if r == "final" else col, lw=1.4 if r == "final" else 0.5)
            xs.append(v.std())
        xm = max(xs) * 1.15
        xx = np.linspace(0, xm, 50)
        ax.plot(xx, -B[part] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(0, xm)
        ax.set_title(f"{title}（额度 {B[part]:.1f}）", fontsize=9)
        ax.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8)
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=c, marker=m, ls="", ms=7 if r != "G0.25" else 10, markeredgecolor="#111111" if r == "final" else c, label=lab)
          for r, (c, m, s, lab) in STY.items()]
    hs.append(plt.Line2D([], [], color="#b3261e", ls="--", label="正态近似下尾部平均 = 负的额度（只作参考）"))
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=7.4, frameon=False)
    fig.suptitle("100 只：最后的规则跟对照，相对每日对冲的均值–标准差（四段 = 每个起息月前 200 本；2012 年起息 = 锁到最后才跑的留出集）", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    fig.savefig(OUT / "final317.png", dpi=170)
    print("saved")


if __name__ == "__main__":
    main()
