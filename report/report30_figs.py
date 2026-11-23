"""雪球每 30 分钟版报告（11-05 版式）的图。只读 p3/final_report30/（python -m src.final_report30）。
    /Users/yrx/opt/anaconda3/bin/python report/report30_figs.py   → p3/final_report30/figs/
"""
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
import sys as _sys
PROD = _sys.argv[1] if len(_sys.argv) > 1 else "sb"                      # sb（雪球）/ call
D = P3 / ("final_report30" if PROD == "sb" else "final_report30c")
FIG = D / "figs"
FIG.mkdir(parents=True, exist_ok=True)
LABELS = {"sb": (("不交易带 _v10 集成｜每 30 分钟", (6, -10)), ("不交易带 _v6 集成｜每 30 分钟", (-10, 10)), ("不交易带 _v5 集成｜收盘", (6, 6))),
          "call": (("不交易带 _c2 种子 1｜每 30 分钟", (6, -10)), ("不交易带 _c6 种子 0｜每 30 分钟", (6, 6)), ("Hull-White + WW 带｜每 30 分钟", (6, -12)))}[PROD]
ATTR = {"sb": ["每 30 分钟调到 delta｜每 30 分钟", "WW γ1000｜收盘", "WW γ1000｜每 30 分钟", "LMKW η1000｜收盘", "LMKW η1000｜每 30 分钟", "Zakamouline γ30｜每 30 分钟",
               "Hull-White + WW 带｜每 30 分钟", "不交易带 _v10 集成｜每 30 分钟", "不交易带 _v6 集成｜每 30 分钟", "不交易带 _v5 集成｜收盘"],
        "call": ["每 30 分钟调到 delta｜每 30 分钟", "WW γ1000｜收盘", "WW γ1000｜每 30 分钟", "LMKW η1000｜每 30 分钟", "Zakamouline γ100｜每 30 分钟",
                 "Hull-White｜收盘", "Hull-White + WW 带｜每 30 分钟", "不交易带 _c2 种子 0｜每 30 分钟", "不交易带 _c2 种子 1｜每 30 分钟", "不交易带 _c6 种子 0｜每 30 分钟"]}[PROD]
ISO = {"sb": ((0, "-"), (-15, ":"), (15, ":"), (30, ":")), "call": ((0, "-"), (100, ":"), (200, ":"), (300, ":"))}[PROD]
REGLAB = {"sb": "回归", "call": "回归（第 180 步）"}[PROD]          # 11-14：雪球版去掉步号（call 版不动）
LIMS = {"sb": dict(xlim=(560, 660), ylim=(-50, 50)), "call": dict(xlim=(680, 1000), ylim=(-150, 95))}[PROD]
GC = "711 只三组合起来"
ISO_LABELS = "all"                                                     # "base"：只标"得分 = 基准"那条（线挤在一起时）
PRETTY = lambda r: r                                                   # 11-14：标注里方法名的显示（sb30b_figs 换成去掉 _vN 的名字）；默认原样
DROP_DAILY = False                                                     # 11-14：雪球每 30 分钟版（sb30b_figs.fig_frontier_ms）设成 True，右图不画每期都调到目标、没有不交易带的方法；默认 False，其他报告不变


def daily_rebal(name):
    """每期都调到目标、没有不交易带的方法：前馈、LSTM、DDPG，不加 WW 带的回归和 HedgeNet（11-14 用户：雪球每 30 分钟版里"每天调仓的去掉"）。
    同 report/sb30b_figs.py、report/build_sb30b.py 里的同名函数。"""
    base = str(name).split("｜")[0]
    if base.startswith(("前馈", "LSTM", "DDPG")):
        return True
    return base.startswith(("HedgeNet", "Delta-only", "Delta-Vega", "Hull-White", "Relaxed Hull-White")) and "+ WW 带" not in base


def dropped_net(name):
    """训练时 vol 整条路径固定在起息日的值、不按天更新的网络：_v2（模拟训·收盘）、_v10（模拟训·30 分钟），以及用 _v2 的模拟行情预训练的 _ft（预训练 + 真实微调）。
    11-14 用户："把神经网络里面不是每天更新vol的删掉"。11-15 用户："把期限结构vol和多曲面vol从pdf里去掉"：_v7（期限结构 σ_ts 当 vol 输入和带中心）、_v8r（多种曲面形状，同样用 σ_ts）也不放。
    其余族训练时 vol 每天算：_v11 模拟里按 blended HV，
    _v5、_v6 是真实路径（研究日志"11 月 11 日 00:30 记"、第 173b、174、185 步）。同 report/build_sb30b.py、report/sb30b_figs.py、report/report30_figs.py。"""
    import re as _re
    return _re.search(r"\s_(v2|v10|ft|v7|v8r)(\s|$)", str(name).split("｜")[0]) is not None       # 11-14 用户："也删掉"：_ft（用 _v2 的模拟行情预训练）也不放


INK, MUTED = "#1b2a3a", "#52514e"
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7", gray="#7f7f7f")
FAMS = [("每 N 天", r"^每 (\d+) 天$", OI["gray"]), ("delta 容忍带", r"^delta 容忍带 H([\d.]+)$", OI["sky"]), ("固定带宽", r"^固定带宽 H([\d.]+)$", OI["green"]),
        ("股价容忍带", r"^股价容忍带 h([\d.]+)$", OI["purple"]), ("WW 带", r"^WW γ([\d.]+)$", OI["blue"]), ("Zakamouline 带", r"^Zakamouline γ([\d.]+)$", OI["orange"]),
        ("LMKW 带 + 有限速度", r"^LMKW η([\d.]+)$", OI["verm"])]


def _font():
    for f in ("Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


def _iso(a, b, xlim):
    """过基准的得分等值线：均值 = 基准得分 + 1.5 × 标准差；往上平移 = 得分更高。"""
    xs = np.linspace(*xlim, 50)
    ylim = a.get_ylim()
    for k, ls in ISO:
        a.plot(xs, b["score"] + k + 1.5 * xs, color="0.55", lw=0.7, ls=ls, zorder=0)
        xl = min(xlim[1] - 2, (ylim[1] - 3 - (b["score"] + k)) / 1.5)            # 标签放在线还在图里的最右边
        if xl > xlim[0] + 5 and (ISO_LABELS == "all" or k == 0):
            a.text(xl, b["score"] + k + 1.5 * xl, f"得分{'= 基准' if k == 0 else f' {k:+d}'}", fontsize=6.3, color="0.4", va="bottom", ha="right", clip_on=True)


def fig_frontier(group=GC, fname="frontier.png", xlim=(560, 660), ylim=(-50, 50)):
    F = pd.read_csv(D / "frontier.csv")
    F = F[F.group == group]
    M = pd.read_csv(D / "methods.csv")
    if DROP_DAILY:
        M = M[~M.show.map(daily_rebal) & ~M.show.map(dropped_net)]       # 11-14：雪球版也不画训练时 vol 不按天更新的网络
    g = F[F.src == "178b"].set_index("rule")
    m = F[F.src == "method"].set_index("rule")
    b = m.loc["每日 delta（基准）｜收盘"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.0), sharey=True)
    a = axes[0]
    for fam, pat, col in FAMS:
        for ver, ls, mk in (("收盘", "--", "o"), ("盘中", "-", "s")):
            pts = []
            for r in g.index:
                base, v = r.split("｜")
                mm = re.match(pat, base)
                if mm and v == ver:
                    pts.append((float(mm.group(1)), g.loc[r, "sd"], g.loc[r, "mean"]))
            if not pts:
                continue
            pts.sort()
            xs, ys = [p[1] for p in pts], [p[2] for p in pts]
            a.plot(xs, ys, ls=ls, color=col, lw=1.2, marker=mk, ms=3.2, label=f"{fam}（{'只在收盘' if ver == '收盘' else '每 30 分钟'}）")
    for r, mk, col, lab in (("每日 delta（基准）｜收盘", "*", OI["black"], "基准：每日 delta（只在收盘）"), ("每 30 分钟调到 delta｜每 30 分钟", "X", OI["black"], "每 30 分钟都调到 delta")):
        a.plot(m.loc[r, "sd"], m.loc[r, "mean"], marker=mk, ms=11, color=col, ls="none", label=lab, zorder=5)
    a.set_xlim(*xlim); a.set_ylim(*ylim)
    _iso(a, b, xlim)
    a.set_xlabel("每份合约损益的标准差（bp）")
    a.set_ylabel("每份合约损益的均值（bp）")
    a.set_title("公式带：每族扫一串参数连成线（虚线 = 只在收盘，实线 = 每 30 分钟）", fontsize=9.5)
    a.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    a = axes[1]
    cats = [("回归", REGLAB.replace("回归", "回归 + WW 带") if DROP_DAILY else REGLAB, OI["green"], "D"), ("HedgeNet", "HedgeNet + WW 带" if DROP_DAILY else "HedgeNet", OI["purple"], "v"), ("网络", "神经网络（不交易带）" if DROP_DAILY else ("神经网络（不交易带 / 前馈 / LSTM）" if PROD == "sb" else "神经网络（不交易带 / 前馈）"), OI["blue"], "o")]
    for key, lab, col, mk in cats:
        for ver, fill in (("收盘", "none"), ("每 30 分钟", col)):
            if key == "回归":
                rs = M[(M.cat == "回归") & (M.ver == ver)].mid
            elif key == "HedgeNet":
                rs = M[(M.cat == "机器学习") & M.show.str.startswith("HedgeNet") & (M.ver == ver)].mid
            else:
                rs = M[(M.cat == "机器学习") & ~M.show.str.startswith("HedgeNet") & ~M.show.str.startswith("DDPG") & (M.ver == ver)].mid
            rs = [r for r in rs if r in m.index]
            if not rs:
                continue
            a.plot(m.loc[rs, "sd"], m.loc[rs, "mean"], ls="none", marker=mk, ms=6, mfc=fill, mec=col, mew=1.1, label=f"{lab}（{'只在收盘' if ver == '收盘' else '每 30 分钟'}）")
    for r, off in LABELS:
        if r in m.index:
            a.annotate(PRETTY(r).replace("｜", "，"), (m.loc[r, "sd"], m.loc[r, "mean"]), xytext=off, textcoords="offset points", fontsize=6.5, color=INK,
                       arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
    a.plot(b["sd"], b["mean"], marker="*", ms=11, color=OI["black"], ls="none", label="基准", zorder=5)
    a.set_xlim(*xlim)
    _iso(a, b, xlim)
    a.set_xlabel("每份合约损益的标准差（bp）")
    a.set_title("回归和机器学习：每个方法一个点（空心 = 只在收盘，实心 = 每 30 分钟）", fontsize=9.5)
    a.legend(fontsize=7, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def fig_attrib():
    """归因（711 只三组合起来）：得分差 = 省下的成本 + 不含成本的均值差（敞口）− 1.5 × 标准差差；只画有成本的、主要的方法。"""
    T = pd.read_csv(D / "scores.csv")
    Cc = pd.read_csv(D / "costs.csv")
    T, Cc = T[T.group == GC].set_index("mid"), Cc[Cc.group == GC].set_index("mid")
    b = "每日 delta（基准）｜收盘"
    rules = ATTR
    sav = [Cc.loc[b, "cost"] - Cc.loc[r, "cost"] for r in rules]
    gross = [T.loc[r, "d_mean"] - s for r, s in zip(rules, sav)]
    vol = [-1.5 * T.loc[r, "d_sd"] for r in rules]
    tot = [T.loc[r, "d_score"] for r in rules]
    fig, a = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(rules))[::-1]
    for vals, col, lab in ((sav, OI["sky"], "省下的成本"), (gross, OI["green"], "不含成本的均值差（敞口）"), (vol, OI["purple"], "-1.5 × 标准差差（风险）")):
        pos = np.zeros(len(rules)); neg = np.zeros(len(rules))
    left_p, left_n = np.zeros(len(rules)), np.zeros(len(rules))
    for vals, col, lab in ((sav, OI["sky"], "省下的成本"), (gross, OI["green"], "不含成本的均值差（敞口）"), (vol, OI["purple"], "-1.5 × 标准差差（风险）")):
        v = np.array(vals)
        st = np.where(v >= 0, left_p, left_n)
        a.barh(y, v, left=st, color=col, height=0.6, label=lab)
        left_p, left_n = np.where(v >= 0, left_p + v, left_p), np.where(v < 0, left_n + v, left_n)
    a.plot(tot, y, "D", color=INK, ms=5, label="合计 = 得分差")
    for yi, t in zip(y, tot):
        a.text(max(left_p.max(), 0) + 3, yi, f"{t:+.1f}", va="center", fontsize=7.5, color=INK)
    a.set_yticks(y)
    a.set_yticklabels([r.replace("｜", "，") for r in rules], fontsize=8)
    a.axvline(0, color="0.4", lw=0.8)
    a.set_xlabel("比基准（每日 delta，只在收盘），bp / 份，711 只三组合起来")
    a.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "attrib.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    fig_frontier(**LIMS)
    fig_attrib()
    if PROD == "sb":
        for f in ("grid_abs.png", "grid_rel.png", "example_0.png", "example_1.png", "example_2.png"):
            shutil.copyfile(P3 / "final_four179" / "figs" / f, FIG / f)
    else:
        shutil.copyfile(P3 / "final_callrep" / "figs" / "sens.png", FIG / "sens.png")
    print("ok", FIG)
