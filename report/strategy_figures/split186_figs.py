"""第 186 步单独报告（report/build_split186.py）的图：按市值、行业、板块拆开，每个方法比每日对冲（只在收盘）的得分差，和各组的均值–标准差前沿。
只读 outputs/stocks/grid711/p3/final_split186/（python -m src.final_split186 labels / perm / split 12 / tables）。
    /Users/yrx/opt/anaconda3/bin/python -m report.split186_figs   → outputs/report_split186/figs/
图里的负号一律用 ASCII "-"（Hiragino 没有 U+2212）。
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_split186"
FIG = ROOT / "outputs" / "report_split186" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
from src.final_split186 import KEYM, DIMS, BASE  # noqa: E402

for f in ("Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]
        break
INK, MUTED = "#1b2a3a", "#52514e"
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7", gray="#7f7f7f")
GCOL = {"市值": {"小": OI["verm"], "中": OI["orange"], "大": OI["blue"]},
        "行业 6 类": {"电子信息": OI["blue"], "装备制造": OI["sky"], "医药": OI["verm"], "材料化工": OI["green"], "消费": OI["orange"], "其他": OI["gray"]},
        "板块": {"主板": OI["blue"], "创业板": OI["verm"]}}
FAMS = [("每 N 天", r"^每 (\d+) 天$", OI["gray"]), ("delta 容忍带", r"^delta 容忍带 H([\d.]+)$", OI["sky"]), ("固定带宽", r"^固定带宽 H([\d.]+)$", OI["green"]),
        ("股价容忍带", r"^股价容忍带 h([\d.]+)$", OI["purple"]), ("WW 带", r"^WW γ([\d.]+)$", OI["blue"]), ("Zakamouline 带", r"^Zakamouline γ([\d.]+)$", OI["orange"]),
        ("LMKW 带 + 有限速度", r"^LMKW η([\d.]+)$", OI["verm"])]
ISO = {"雪球": (0, 15, 30), "call": (0, 100, 200, 300)}
LIMS = {"雪球": (0.93, 1.13, -0.10, 0.12), "call": (0.72, 1.08, -0.15, 0.30)}     # 横轴 = 基准标准差 × (a, b)；纵轴 = 基准均值 + 基准标准差 × (c, d)
TAG = {"雪球": "sb", "call": "call"}


def short(m):
    return m.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）").replace("每 30 分钟调到 delta（每 30 分钟）", "每 30 分钟都调到 delta")


def fig_dots(prod, dim):
    S = pd.read_csv(D / f"split_{prod}_two_way_b12.csv")
    T = pd.read_csv(D / f"test_perm_{prod}.csv")
    ms = KEYM[prod]
    lv = DIMS[dim]
    K = len(lv)
    fig, ax = plt.subplots(figsize=(8.6, 0.48 * len(ms) + 1.0))
    off = np.linspace(-0.3, 0.3, K) if K > 1 else [0]
    for i, m in enumerate(ms):
        y0 = len(ms) - 1 - i
        for k, g in enumerate(lv):
            r = S[(S.dim == dim) & (S.method == m) & (S.group == g)].iloc[0]
            ax.errorbar(r.d_score, y0 + off[k], xerr=[[r.d_score - r.d_score_lo], [r.d_score_hi - r.d_score]], fmt="o", ms=4.5, color=GCOL[dim][g],
                        elinewidth=0.9, capsize=1.5, label=g if i == 0 else None)
        q = T[(T.dim == dim) & (T.method == m) & (T.stat == "d_score")].q.iloc[0]
        ax.text(1.01, (y0 + 0.5) / len(ms), f"q {q:.3f}" if q >= 0.001 else "q < 0.001", transform=ax.transAxes, fontsize=7, va="center", color=INK if q < 0.05 else MUTED,
                fontweight="bold" if q < 0.05 else "normal")
    ax.axvline(0, color="0.35", lw=0.8)
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels([short(m) for m in ms[::-1]], fontsize=7.5)
    ax.set_xlabel("得分差（均值 - 1.5 × 标准差，比每日对冲，bp / 份）；横线 = 两向自助法的 95% 区间", fontsize=8)
    ax.legend(fontsize=7.5, ncol=K, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.text(1.01, 1.0, "置换检验\n的 q", transform=ax.transAxes, fontsize=7, va="bottom", color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / f"dots_{TAG[prod]}_{dim.replace(' ', '')}.png", dpi=170)
    plt.close(fig)


def _iso(a, b, xlim, ks):
    xs = np.linspace(*xlim, 50)
    yl = a.get_ylim()
    for k in ks:
        a.plot(xs, b + k + 1.5 * xs, color="0.55", lw=0.7, ls="-" if k == 0 else ":", zorder=0)
        xl = min(xlim[1] - 2, (yl[0] + 0.72 * (yl[1] - yl[0]) - (b + k)) / 1.5)     # 标签放在线的中上段，不贴图顶
        if k == 0 and xl > xlim[0] + 5:
            a.text(xl, b + 1.5 * xl, "得分 = 基准", fontsize=6.5, color="0.35", va="bottom", ha="right", clip_on=True)


def fig_frontier(prod, dim):
    F = pd.read_csv(D / f"frontier_{prod}.csv")
    M = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / ("final_report30" if prod == "雪球" else "final_report30c") / "methods.csv")
    lv = DIMS[dim]
    nc = 3
    nr = int(np.ceil(len(lv) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(12.5, 4.3 * nr), squeeze=False)
    for j, g in enumerate(lv):
        a = axes[j // nc][j % nc]
        h = F[(F.dim == dim) & (F.group == g)]
        gr = h[h.src == "178b"].set_index("rule")
        mm = h[h.src == "method"].set_index("rule")
        b = mm.loc[BASE]
        xa, xb, ya, yb = LIMS[prod]                                             # 按各组的基准定范围（基准标准差的倍数）；图外的点在说明里写
        xlo, xhi = xa * b.sd, xb * b.sd
        ylo, yhi = b["mean"] + ya * b.sd, b["mean"] + yb * b.sd
        for fam, pat, col in FAMS:
            for ver, ls, mk in (("收盘", "--", "o"), ("盘中", "-", "s")):
                P = []
                for r in gr.index:
                    base, v = r.split("｜")
                    mt = re.match(pat, base)
                    if mt and v == ver:
                        P.append((float(mt.group(1)), gr.loc[r, "sd"], gr.loc[r, "mean"]))
                if P:
                    P.sort()
                    a.plot([p[1] for p in P], [p[2] for p in P], ls=ls, color=col, lw=1.0, marker=mk, ms=2.6,
                           label=f"{fam}（{'只在收盘' if ver == '收盘' else '每 30 分钟'}）" if j == 0 else None)
        cats = [("回归", OI["green"], "D", M[(M.cat == "回归")]), ("HedgeNet", OI["purple"], "v", M[M.show.str.startswith("HedgeNet")]),
                ("神经网络", OI["blue"], "^", M[(M.cat == "机器学习") & ~M.show.str.startswith("HedgeNet") & ~M.show.str.startswith("DDPG")])]
        for lab, col, mk, sub in cats:
            for ver, fill in (("收盘", "none"), ("每 30 分钟", col)):
                rs = [r for r in sub[sub.ver == ver].mid if r in mm.index]
                if rs:
                    a.plot(mm.loc[rs, "sd"], mm.loc[rs, "mean"], ls="none", marker=mk, ms=5, mfc=fill, mec=col, mew=1.0,
                           label=f"{lab}（{'只在收盘' if ver == '收盘' else '每 30 分钟'}）" if j == 0 else None)
        a.plot(b.sd, b["mean"], marker="*", ms=11, color="black", ls="none", label="基准：每日对冲（只在收盘）" if j == 0 else None, zorder=5)
        d30 = mm.loc["每 30 分钟调到 delta｜每 30 分钟"]
        a.plot(d30.sd, d30["mean"], marker="X", ms=8, color="black", ls="none", label="每 30 分钟都调到 delta" if j == 0 else None, zorder=5)
        a.set_xlim(xlo, xhi)
        a.set_ylim(ylo, yhi)
        _iso(a, b.score, (xlo, xhi), ISO[prod])
        a.set_title(f"{g}（{int(b.n):,} 份；基准均值 {b['mean']:.0f}、标准差 {b.sd:.0f}）".replace("-", "-"), fontsize=9)
        a.set_xlabel("每份合约损益的标准差（bp）", fontsize=8)
        if j % nc == 0:
            a.set_ylabel("每份合约损益的均值（bp）", fontsize=8)
    for j in range(len(lv), nr * nc):
        axes[j // nc][j % nc].axis("off")
    h_, l_ = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.2 if nr == 1 else 0.11, 1, 1))
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIG / f"frontier_{TAG[prod]}_{dim.replace(' ', '')}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for prod in ("雪球", "call"):
        for dim in ("市值", "行业 6 类", "板块"):
            fig_dots(prod, dim)
        for dim in ("市值", "行业 6 类"):
            fig_frontier(prod, dim)
    print("ok", FIG)
