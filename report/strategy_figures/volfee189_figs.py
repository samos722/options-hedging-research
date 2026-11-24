"""第 189 步单独报告（report/build_volfee189.py）的图：波动率和手续费，每 30 分钟口径（雪球 + call）。
只读 outputs/stocks/grid711/p3/final_volfee189/（python -m src.final_volfee189 leland / engine / terciles）。
    /Users/yrx/opt/anaconda3/bin/python -m report.volfee189_figs   → outputs/report_volfee189/figs/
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
D = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_volfee189"
FIG = ROOT / "outputs" / "report_volfee189" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
from src.final_volfee189 import RULES, BASE, D30, TERC  # noqa: E402

for f in ("Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]
        break
INK, MUTED = "#1b2a3a", "#52514e"
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7", gray="#7f7f7f")
TAG = {"雪球": "sb", "call": "call"}
TCOL = {"低": OI["sky"], "中": OI["blue"], "高": OI["verm"]}
FAMS = [("每 N 天", r"^每 (\d+) 天$", OI["gray"]), ("delta 容忍带", r"^delta 容忍带 H([\d.]+)$", OI["sky"]), ("固定带宽", r"^固定带宽 H([\d.]+)$", OI["green"]),
        ("股价容忍带", r"^股价容忍带 h([\d.]+)$", OI["purple"]), ("WW 带", r"^WW γ([\d.]+)$", OI["blue"]), ("Zakamouline 带", r"^Zakamouline γ([\d.]+)$", OI["orange"]),
        ("LMKW 带 + 有限速度", r"^LMKW η([\d.]+)$", OI["verm"])]
LIMS = {"雪球": (0.93, 1.13, -0.10, 0.12), "call": (0.72, 1.08, -0.15, 0.30)}
ISO = {"雪球": (0, 15, 30), "call": (0, 100, 200, 300)}


def short(m):
    return m.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）").replace("每 30 分钟调到 delta（每 30 分钟）", "每 30 分钟都调到 delta")


def fig_leland():
    """逐份合约：实际手续费 vs Leland 公式（对数坐标），两个产品 × 两种频率。"""
    K = pd.read_parquet(D / "contracts_leland.parquet")
    L = pd.read_csv(D / "leland.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.0))
    for r, prod in enumerate(("雪球", "call")):
        P = K[K["prod"] == prod]
        l_ = L[(L["prod"] == prod) & (L.group == "四组合起来")].iloc[0]
        for c, (fa, fp, lab, rat, cor) in enumerate((("fee_c", "pred_c", "只在收盘（每天一步）", l_.ratio_c, l_.corr_log_c),
                                                    ("fee30", "pred30", "每 30 分钟（每天 9 步）", l_.ratio30, l_.corr_log30))):
            a = axes[r][c]
            x, y = P[fp].values, P[fa].values
            ok = (x > 0.05) & (y > 0.05)
            a.hexbin(np.log10(x[ok]), np.log10(y[ok]), gridsize=60, bins="log", cmap="Blues", mincnt=1, linewidths=0)
            lo, hi = np.quantile(np.log10(x[ok]), [0.001, 0.999])
            lo, hi = min(lo, np.quantile(np.log10(y[ok]), 0.001)), max(hi, np.quantile(np.log10(y[ok]), 0.999))
            a.plot([lo, hi], [lo, hi], color="0.3", lw=0.8, ls="--")
            a.set_xlim(lo, hi); a.set_ylim(lo, hi)
            tk = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100, 300) if lo <= np.log10(t) <= hi]
            a.set_xticks(np.log10(tk)); a.set_xticklabels([f"{t:g}" for t in tk]); a.set_yticks(np.log10(tk)); a.set_yticklabels([f"{t:g}" for t in tk])
            a.set_title(f"{prod}：{lab}", fontsize=9)
            a.text(0.03, 0.95, f"对数相关 {cor:.2f}\n实际 ÷ 公式 {rat:.2f}\n{int(ok.sum()):,} 份", transform=a.transAxes, va="top", fontsize=8, color=INK)
            a.set_xlabel("Leland 公式预测的手续费（bp / 份，对数）", fontsize=8)
            if c == 0:
                a.set_ylabel("实际手续费（bp / 份，对数）", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "leland_scatter.png", dpi=160)
    plt.close(fig)


def fig_by_vol():
    """按起息 vol 十档：手续费（实际、公式），两种频率；下排：每 30 分钟 ÷ 只在收盘。"""
    F = pd.read_csv(D / "fee_by_vol.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6), gridspec_kw=dict(height_ratios=[1.5, 1]))
    for c, prod in enumerate(("雪球", "call")):
        f = F[F["prod"] == prod]
        a = axes[0][c]
        x = f.sigma0.values * 100
        a.plot(x, f.fee_c, color=OI["blue"], marker="o", ms=3.5, lw=1.2, label="实际：只在收盘")
        a.plot(x, f.pred_c, color=OI["blue"], ls=":", lw=1.2, label="公式：只在收盘")
        a.plot(x, f.fee30, color=OI["verm"], marker="s", ms=3.5, lw=1.2, label="实际：每 30 分钟")
        a.plot(x, f.pred30, color=OI["verm"], ls=":", lw=1.2, label="公式：每 30 分钟")
        a.set_ylim(0, None)
        a.set_title(f"{prod}：手续费 vs 起息时的 vol（十档，每档约 {int(f.n.median()):,} 份）", fontsize=9)
        a.set_ylabel("手续费（bp / 份）", fontsize=8)
        if c == 0:
            a.legend(fontsize=7.5, loc="lower right")
        b = axes[1][c]
        b.plot(x, f.mult_act, color=INK, marker="o", ms=3.5, lw=1.2, label="实际")
        b.plot(x, f.mult_pred, color=INK, ls=":", lw=1.2, label="公式")
        b.axhline(1, color="0.7", lw=0.6)
        b.set_ylabel("每 30 分钟 ÷ 只在收盘", fontsize=8)
        b.set_xlabel("起息时的定价 vol（%，每档中位数）", fontsize=8)
        b.set_ylim(0, max(3.4, f.mult_pred.max() * 1.1))
        if c == 0:
            b.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fee_by_vol.png", dpi=160)
    plt.close(fig)


def fig_terc(prod):
    """起息 vol 三档：每条规则比每日对冲（只在收盘）的标准差、手续费、冲击、得分之差，横线 = 两向自助法 95% 区间。"""
    T = pd.read_csv(D / "tercile_test.csv")
    T = T[T["prod"] == prod]
    rules = [r for r, _, _ in RULES[prod] if r != BASE]
    panels = [("标准差之差", "得分差", "d_sd"), ("手续费之差", "手续费差", "d_mean"), ("冲击之差", "冲击差", "d_mean"), ("均值之差", "得分差", "d_mean"), ("得分差", "得分差", "d_score")]
    fig, axes = plt.subplots(1, len(panels), figsize=(12.6, 0.62 * len(rules) + 1.6), sharey=True)
    off = {"低": -0.22, "中": 0.0, "高": 0.22}
    for j, (title, what, stat) in enumerate(panels):
        a = axes[j]
        for i, r in enumerate(rules):
            y0 = len(rules) - 1 - i
            row = T[(T.rule == r) & (T.what == what) & (T.stat == stat)].iloc[0]
            for tl, col in (("低", "low"), ("中", "mid"), ("高", "high")):
                v = row[col]
                a.errorbar(v, y0 + off[tl], xerr=[[v - row[f"{tl}_lo"]], [row[f"{tl}_hi"] - v]], fmt="o", ms=4, color=TCOL[tl], elinewidth=0.9, capsize=1.5,
                           label=f"起息 vol {tl}" if (i == 0 and j == 0) else None)
        a.axvline(0, color="0.35", lw=0.7)
        a.set_title(title, fontsize=9)
        a.set_xlabel("bp / 份", fontsize=8)
        a.tick_params(labelsize=7.5)
    axes[0].set_yticks(range(len(rules)))
    axes[0].set_yticklabels([short(r) for r in rules[::-1]], fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / f"terc_{TAG[prod]}.png", dpi=160)
    plt.close(fig)


def _iso(a, b, xlim, ks):
    xs = np.linspace(*xlim, 50)
    yl = a.get_ylim()
    for k in ks:
        a.plot(xs, b + k + 1.5 * xs, color="0.55", lw=0.7, ls="-" if k == 0 else ":", zorder=0)
        xl = min(xlim[1] - 2, (yl[0] + 0.72 * (yl[1] - yl[0]) - (b + k)) / 1.5)
        if k == 0 and xl > xlim[0] + 5:
            a.text(xl, b + 1.5 * xl, "得分 = 基准", fontsize=6.5, color="0.35", va="bottom", ha="right", clip_on=True)


def fig_frontier(prod):
    """起息 vol 三档的均值–标准差前沿：第 178b 步 101 条网格连成线，几条重点规则画点，星 = 每日对冲（只在收盘）。"""
    F = pd.read_csv(D / "frontier.csv")
    F = F[F["prod"] == prod]
    keys = [r for r, _, _ in RULES[prod] if r != BASE]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), squeeze=False)
    for j, tl in enumerate(TERC):
        a = axes[0][j]
        h = F[F.terc == tl]
        gr = h[h.src == "178b"].set_index("rule")
        mm = h[h.src == "method"].set_index("rule")
        b = mm.loc[BASE]
        xa, xb, ya, yb = LIMS[prod]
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
        for r, mk, col in zip(keys, ("X", "D", "P"), (OI["black"], OI["purple"], OI["green"])):
            if r in mm.index:
                a.plot(mm.loc[r, "sd"], mm.loc[r, "mean"], marker=mk, ms=8, color=col, ls="none", label=short(r) if j == 0 else None, zorder=5)
        a.plot(b.sd, b["mean"], marker="*", ms=11, color="black", ls="none", label="基准：每日对冲（只在收盘）" if j == 0 else None, zorder=6)
        a.set_xlim(xlo, xhi)
        a.set_ylim(ylo, yhi)
        _iso(a, b.score, (xlo, xhi), ISO[prod])
        a.set_title(f"起息 vol {tl}（{int(b.n):,} 份；基准均值 {b['mean']:.0f}、标准差 {b.sd:.0f}）", fontsize=9)
        a.set_xlabel("每份合约损益的标准差（bp）", fontsize=8)
        if j == 0:
            a.set_ylabel("每份合约损益的均值（bp）", fontsize=8)
    h_, l_ = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIG / f"frontier_{TAG[prod]}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1:] or ["leland", "terc"]
    if "leland" in what:
        fig_leland()
        fig_by_vol()
    if "terc" in what:
        for prod in ("雪球", "call"):
            fig_terc(prod)
            fig_frontier(prod)
    print("ok", FIG)
