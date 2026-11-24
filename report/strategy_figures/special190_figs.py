"""第 190 步单独报告（report/build_special190.py）的图：按股票特征分组挑规则、只对一部分合约做盘中检查。
只读 outputs/stocks/grid711/p3/final_special190/（python -m src.final_special190 ...）和第 178b 步的逐份损益。
    /Users/yrx/opt/anaconda3/bin/python -m report.special190_figs   → outputs/report_special190/figs/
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
D = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_special190"
FIG = ROOT / "outputs" / "report_special190" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
from src import final_special190 as SP  # noqa: E402

for f in ("Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [f]
        break
INK, MUTED = "#1b2a3a", "#52514e"
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2", verm="#D55E00", purple="#CC79A7", gray="#7f7f7f")
PN = {"sb": "雪球", "call": "call"}
SEGC = {"起息 vol": OI["verm"], "过去涨跌停": OI["orange"], "市值": OI["blue"], "成交额": OI["green"], "vol × 涨跌停": OI["purple"]}
FAMS = [("每 N 天", r"^每 (\d+) 天$", OI["gray"]), ("delta 容忍带", r"^delta 容忍带 H([\d.]+)$", OI["sky"]), ("固定带宽", r"^固定带宽 H([\d.]+)$", OI["green"]),
        ("股价容忍带", r"^股价容忍带 h([\d.]+)$", OI["purple"]), ("WW 带", r"^WW γ([\d.]+)$", OI["blue"]), ("Zakamouline 带", r"^Zakamouline γ([\d.]+)$", OI["orange"]),
        ("LMKW 带 + 有限速度", r"^LMKW η([\d.]+)$", OI["verm"])]


def short(r):
    return r.replace("｜盘中", "（每 30 分钟）").replace("｜收盘", "（只在收盘）")


def fig_configs():
    """样本外（2021 年以后）合起来的得分差 + 两向 95% 区间：全体同一条、5 种一组规则、5 种事后最好。"""
    E = pd.read_csv(D / "eval_main.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for a, prod in zip(axes, ("sb", "call")):
        e = E[E["prod"] == prod].reset_index(drop=True)
        order = ["全体同一条"] + [f"一组规则：{s}" for s in SP.SEGS] + [f"事后最好：{s}" for s in SP.SEGS]
        e = e.set_index("config").loc[order].reset_index()
        y = np.arange(len(e))[::-1]
        for yy, (_, r) in zip(y, e.iterrows()):
            col = OI["black"] if r.config == "全体同一条" else (SEGC[r.config.split("：")[1]] if r.config.startswith("一组") else OI["gray"])
            mk = "D" if r.config == "全体同一条" else ("o" if r.config.startswith("一组") else "s")
            a.errorbar(r.d_score_all, yy, xerr=[[r.d_score_all - r.d_score_lo], [r.d_score_hi - r.d_score_all]], fmt=mk, ms=5, color=col, mfc=col if r.config.startswith("一组") or r.config == "全体同一条" else "none",
                       elinewidth=0.9, capsize=1.5)
        u = e[e.config == "全体同一条"].d_score_all.iloc[0]
        a.axvline(u, color=OI["black"], lw=0.6, ls=":")
        a.axvline(0, color="0.4", lw=0.7)
        a.set_yticks(y)
        a.set_yticklabels([c.replace("一组规则：", "按").replace("事后最好：", "事后最好·") for c in e.config], fontsize=8)
        a.set_title(f"{PN[prod]}：2021 年以后，比每日对冲的得分差（bp / 份）", fontsize=9)
        a.set_xlabel("合起来的得分差；横线 = 两向自助法 95% 区间；点线 = 全体同一条", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "configs.png", dpi=160)
    plt.close(fig)


def fig_partial():
    """只对一部分合约做盘中检查：横轴 = 做盘中的合约占比，纵轴 = 合起来的得分差（2021 年以后）；实线 = 早期挑，虚线 = 2021–2022 挑、2023 以后验。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for a, prod in zip(axes, ("sb", "call")):
        for split, ls, alpha in (("main", "-", 1.0), ("late2", "--", 0.55)):
            R = pd.read_csv(D / f"partial_{split}.csv")
            R = R[R["prod"] == prod]
            for seg in ("起息 vol", "过去涨跌停", "市值", "成交额"):
                r = R[R.seg == seg].sort_values("k")
                a.plot(r.share_intra * 100, r.d_score_all, ls=ls, marker="o", ms=3.5, color=SEGC[seg], alpha=alpha,
                       label=f"按{seg}排序" if split == "main" else None)
                if split == "main":
                    a.fill_between(r.share_intra * 100, r.d_score_lo, r.d_score_hi, color=SEGC[seg], alpha=0.07, lw=0)
        a.axhline(0, color="0.4", lw=0.7)
        a.set_title(f"{PN[prod]}：只对一部分合约做盘中检查", fontsize=9)
        a.set_xlabel("做盘中检查的合约占比（%）；其余只在收盘", fontsize=8)
        a.set_ylabel("比每日对冲的得分差（bp / 份）", fontsize=8)
        a.set_xticks([0, 33, 67, 100])
        if prod == "sb":
            a.legend(fontsize=7.5, loc="upper left")
    fig.text(0.5, -0.01, "实线 = 早期样本挑格子、2021 年以后检验（阴影 = 两向 95% 区间）；虚线 = 2021–2022 年起息挑、2023 年以后检验", ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "partial.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _late_arrays(prod):
    """2021 年以后：101 条网格 + 几种配置的逐份损益。"""
    Le, Pe = SP._lab(prod, "early"), SP.load_pnl(prod, "early")
    Ll, Pl = SP._lab(prod, "late"), SP.load_pnl(prod, "late")
    S = pd.read_csv(D / "select_main.csv")
    S = S[S["prod"] == prod]
    uni = S[S.seg == "全体同一条"].rule.iloc[0]
    cfg = {}
    for seg in SP.SEGS:
        cid = SP._cells(Ll, seg)
        m = S[S.seg == seg].set_index("cid").rule
        x = np.array(Pl[uni])
        for c in sorted(set(cid[cid >= 0])):
            x[cid == c] = Pl[m.get(c, uni)][cid == c]
        cfg[f"按{seg}"] = x
    ui = max([r for r in Pe if r.endswith("｜盘中")], key=lambda r: SP.sc(Pe[r]))
    uc = max([r for r in Pe if r.endswith("｜收盘")], key=lambda r: SP.sc(Pe[r]))
    for seg, lab in (("起息 vol", "只对高 vol 盘中"), ("市值", "只对小盘盘中")):
        ce, cl = SP._cells(Le, seg), SP._cells(Ll, seg)
        adv = {c: SP.sc(Pe[ui][ce == c]) - SP.sc(Pe[uc][ce == c]) for c in sorted(set(ce[ce >= 0]))}
        top = max(adv, key=adv.get)
        cfg[f"只对{SP.cell_name(seg, top)}（{seg}）盘中"] = np.where(cl == top, Pl[ui], Pl[uc])
    return Pl, uni, cfg


def fig_frontier():
    pts = []
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9))
    lims = {"sb": (0.96, 1.04, -0.05, 0.07), "call": (0.72, 1.06, -0.12, 0.38)}
    for a, prod in zip(axes, ("sb", "call")):
        Pl, uni, cfg = _late_arrays(prod)
        b = Pl[SP.BASE]
        bm, bs = b.mean(), b.std()
        for fam, pat, col in FAMS:
            for ver, ls, mk in (("收盘", "--", "o"), ("盘中", "-", "s")):
                P = []
                for r, v in Pl.items():
                    base, vv = r.split("｜")
                    mt = re.match(pat, base)
                    if mt and vv == ver:
                        P.append((float(mt.group(1)), v.std(), v.mean()))
                if P:
                    P.sort()
                    a.plot([p[1] for p in P], [p[2] for p in P], ls=ls, color=col, lw=0.9, marker=mk, ms=2.4, alpha=0.8,
                           label=f"{fam}（{'只在收盘' if ver == '收盘' else '每 30 分钟'}）" if prod == "sb" else None)
        for (nm, x), mk in zip(cfg.items(), ("o", "o", "o", "o", "o", "P", "X")):
            if mk == "o":
                col = SEGC[nm.replace("按", "")]
                a.plot(x.std(), x.mean(), marker=mk, ms=6, mfc="none", mec=col, mew=1.3, ls="none", label=f"一组规则：{nm}" if prod == "sb" else None, zorder=6)
            else:
                col = SEGC["起息 vol"] if "起息 vol" in nm else SEGC["市值"]
                a.plot(x.std(), x.mean(), marker=mk, ms=9, color=col, mec="black", mew=0.6, ls="none", label=f"{PN[prod]}：{nm}", zorder=6)
        a.plot(Pl[uni].std(), Pl[uni].mean(), marker="D", ms=7, color=OI["black"], ls="none", label="全体同一条" if prod == "sb" else None, zorder=7)
        pts += [dict(prod=prod, name="基准", mean=bm, sd=bs), dict(prod=prod, name="全体同一条", mean=Pl[uni].mean(), sd=Pl[uni].std())]
        pts += [dict(prod=prod, name=nm, mean=x.mean(), sd=x.std()) for nm, x in cfg.items()]
        a.plot(bs, bm, marker="*", ms=12, color="black", ls="none", label="基准：每日对冲（只在收盘）" if prod == "sb" else None, zorder=8)
        xa, xb, ya, yb = lims[prod]
        a.set_xlim(xa * bs, xb * bs)
        a.set_ylim(bm + ya * bs, bm + yb * bs)
        xs = np.linspace(xa * bs, xb * bs, 50)
        a.plot(xs, bm - 1.5 * bs + 1.5 * xs, color="0.55", lw=0.7, zorder=0)
        a.set_title(f"{PN[prod]}：2021 年以后的均值–标准差（{len(b):,} 份）", fontsize=9)
        a.set_xlabel("每份合约损益的标准差（bp）", fontsize=8)
        a.set_ylabel("每份合约损益的均值（bp）", fontsize=8)
    h, l = [], []
    for a in axes:
        hh, ll = a.get_legend_handles_labels()
        for x_, y_ in zip(hh, ll):
            if y_ not in l:
                h.append(x_); l.append(y_)
    fig.tight_layout(rect=(0, 0.22, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIG / "frontier.png", dpi=150)
    pd.DataFrame(pts).to_csv(FIG.parent / "frontier_points.csv", index=False, encoding="utf-8-sig")
    plt.close(fig)


def fig_cells():
    """各格里 WW 带（每 30 分钟）比每日对冲的得分差：每种分组一行，颜色深浅 = 大小。"""
    C = pd.read_csv(D / "cells_late_main.csv")
    rule = {"sb": "WW γ100｜盘中", "call": "WW γ1000｜盘中"}
    segs = ["起息 vol", "过去涨跌停", "市值", "成交额"]
    order = {"起息 vol": ["低", "中", "高"], "过去涨跌停": ["0 天", "少", "多"], "市值": ["小", "中", "大"], "成交额": ["少", "中", "多"]}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 2.9))
    for a, prod in zip(axes, ("sb", "call")):
        c = C[(C["prod"] == prod) & (C.rule == rule[prod])].drop_duplicates(["seg", "cell"])
        M = np.array([[c[(c.seg == s) & (c.cell == x)].d_score.iloc[0] for x in order[s]] for s in segs])
        vmax = np.abs(M).max()
        a.imshow(M, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(len(segs)):
            for j in range(3):
                a.text(j, i, f"{order[segs[i]][j]}\n{M[i, j]:+.0f}".replace("−", "-"), ha="center", va="center", fontsize=7.5, color="white" if abs(M[i, j]) > 0.6 * vmax else INK)
        a.set_yticks(range(len(segs)))
        a.set_yticklabels(segs, fontsize=8)
        a.set_xticks([0, 1, 2]); a.set_xticklabels(["第 1 档", "第 2 档", "第 3 档"], fontsize=7.5)
        a.set_title(f"{PN[prod]}：{short(rule[prod])}比每日对冲的得分差（bp / 份）", fontsize=8.5)
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "cells.png", dpi=160)
    plt.close(fig)


def fig_rt():
    """第 191 步：Rosenbaum–Tankov 的状态相关带（出带调回 δ，带宽 ∝ |Γ|^(2/(4−β))）跟 WW 带的线，2021 年以后合起来的均值–标准差。"""
    R = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_rt191" / "rt.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    lims = {"sb": (0.97, 1.055, -0.055, 0.06), "call": (0.72, 1.06, -0.12, 0.38)}
    for a, prod in zip(axes, ("sb", "call")):
        Pl = SP.load_pnl(prod, "late")
        b = Pl[SP.BASE]
        bm, bs = b.mean(), b.std()
        for ver, ls, mk in (("收盘", "--", "o"), ("盘中", "-", "s")):
            P = sorted((float(r.split("｜")[0].split("γ")[1]), v.std(), v.mean()) for r, v in Pl.items() if r.startswith("WW γ") and r.endswith("｜" + ver))
            a.plot([p[1] for p in P], [p[2] for p in P], ls=ls, color=OI["blue"], lw=1.1, marker=mk, ms=3, label=f"WW 带（{'只在收盘' if ver == '收盘' else '每 30 分钟'}）")
        for beta, col in ((1.0, OI["verm"]), (1.5, OI["green"])):
            for ver, ls, mk in (("收盘", "--", "o"), ("每 30 分钟", "-", "s")):
                r = R[(R["prod"] == prod) & (R.beta == beta) & (R.ver == ver)].sort_values("eps")
                a.plot(r.sd, r["mean"], ls=ls, color=col, lw=1.1, marker=mk, ms=3, label=f"R–T 带 β = {beta:g}（{'只在收盘' if ver == '收盘' else '每 30 分钟'}）")
        RKf = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_rt191" / "rt_k.csv"
        if RKf.exists():
            RK = pd.read_csv(RKf)
            for beta, col, lab in ((1.0, OI["purple"], "k = S"), (1.5, OI["orange"], "k = 流动性")):
                r = RK[(RK["prod"] == prod) & (RK.beta == beta) & (RK.ver == "每 30 分钟")].sort_values("mult")
                a.plot(r.sd, r["mean"], ls="-.", color=col, lw=1.2, marker="^", ms=3.5, label=f"加成本系数 β = {beta:g}，{lab}（每 30 分钟）")
        a.plot(bs, bm, marker="*", ms=12, color="black", ls="none", label="基准：每日对冲（只在收盘）", zorder=8)
        xa, xb, ya, yb = lims[prod]
        a.set_xlim(xa * bs, xb * bs)
        a.set_ylim(bm + ya * bs, bm + yb * bs)
        xs = np.linspace(xa * bs, xb * bs, 50)
        a.plot(xs, bm - 1.5 * bs + 1.5 * xs, color="0.55", lw=0.7, zorder=0)
        a.set_title(f"{PN[prod]}：状态相关带和 WW 带，各自比每日对冲（2021 年以后，{len(b):,} 份）", fontsize=9)
        a.set_xlabel("每份合约损益的标准差（bp）", fontsize=8)
        a.set_ylabel("每份合约损益的均值（bp）", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.2, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIG / "rt.png", dpi=150)
    plt.close(fig)


W192 = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_why192"


def fig_why():
    """第 192、193 步：创业板改制前后（call、雪球）的盘中好处；雪球按起息年的盘中好处、开盘跳空回吐。"""
    R = pd.read_csv(W192 / "reform_cells.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.6))
    for a, prod, rule in ((axes[0], "call", "WW γ1000｜盘中"), (axes[1], "sb", "WW γ100｜盘中")):
        for j, (bd, col) in enumerate((("主板", OI["blue"]), ("创业板", OI["verm"]))):
            for i, ph in enumerate(("改制前", "改制后")):
                r = R[(R["prod"] == prod) & (R.cell == f"{bd}｜{ph}")].iloc[0]
                v = r[f"d_score|{rule}"]
                a.bar(i + (j - 0.5) * 0.36, v, width=0.34, color=col, label=bd if i == 0 else None)
                a.text(i + (j - 0.5) * 0.36, v + (6 if prod == "call" else 1.2), f"{v:+.0f}\n碰到 {r.lim_any * 100:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK)
        a.set_xticks([0, 1])
        a.set_xticklabels(["改制前（到期早于 2020-08-24，\n两个板块都是 10%）", "改制后（起息不早于 2020-08-24，\n创业板 20%）"], fontsize=8)
        a.axhline(0, color="0.6", lw=0.7)
        a.set_ylim(min(0, a.get_ylim()[0]), a.get_ylim()[1] * 1.3)
        a.set_ylabel("得分差（bp / 份，比每日对冲）", fontsize=8)
        a.set_title(f"{PN[prod]}：{short(rule)}{'（安慰剂）' if prod == 'sb' else ''}", fontsize=9)
        a.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "why_reform.png", dpi=150)
    plt.close(fig)
    CI = pd.read_csv(W192 / "years_ci.csv")
    G = pd.read_csv(W192 / "years_gap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.4), gridspec_kw=dict(width_ratios=[1.4, 1]))
    a = axes[0]
    for k, (rule, col, mk, fc) in enumerate((("WW γ100｜盘中", OI["blue"], "s", OI["blue"]), ("WW γ100｜收盘", OI["gray"], "o", "white"))):
        c = CI[CI.rule == rule].sort_values("year")
        xs = c.year.values + (k - 0.5) * 0.18
        a.errorbar(xs, c.d_score, yerr=[c.d_score - c.lo, c.hi - c.d_score], fmt=mk, color=col, mfc=fc, ms=5, capsize=3, lw=1, label=short(rule))
    a.axhline(0, color="0.6", lw=0.7)
    a.set_xticks(sorted(CI.year.unique()))
    a.set_xlabel("起息年", fontsize=8)
    a.set_ylabel("得分差（bp / 份，比每日对冲）", fontsize=8)
    a.set_title("雪球：按起息年（95% 区间：起息月 × 股票两向自助法，按年分层）", fontsize=9)
    a.legend(fontsize=8, loc="lower left")
    a = axes[1]
    a.errorbar(G.year, G.slope_mean, yerr=1.96 * G.slope_se, fmt="o", color=OI["verm"], capsize=3, lw=1)
    a.axhline(0, color="0.6", lw=0.7)
    a.set_xticks(G.year)
    a.set_xticklabels([f"{y}" + ("\n(到 8 月)" if y == 2026 else "") for y in G.year], fontsize=8)
    a.set_ylabel("斜率（负 = 跳空在盘中回吐）", fontsize=8)
    a.set_title("开盘跳空回吐：开盘到收盘收益对隔夜跳空的截面斜率", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "why_years.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_configs()
    fig_partial()
    fig_frontier()
    fig_cells()
    if (ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_rt191" / "rt.csv").exists():
        fig_rt()
    if (W192 / "years_ci.csv").exists():
        fig_why()
    print("ok", FIG)
