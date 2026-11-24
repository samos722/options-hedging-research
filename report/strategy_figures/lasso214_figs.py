"""第 214a 步：Cont–Vuletić 2025 的 LASSO 带，整条 α 线的均值–标准差前沿（711 只 1 月起息，2021 年以后，同两份每 30 分钟主报告的结果页）。
11-19 用户："放进报告"（LASSO 带单独一页）。
数据：p3/final_lasso214/eval/table_{prod}_late.csv（mean、sd，按组）、select_{prod}.csv（早期样本选出的 α）；
基准、推荐 / 重点规则、每 30 分钟调到 δ 读报告自己的表（雪球 outputs/report_sb30/tables，call outputs/report_call30/tables 的 frontier_主口径.csv）。
图存到 outputs/report_sb30/figs/lasso_sb.png、outputs/report_call30c/figs/lasso_call.png（两份报告各自从这两个目录取图）。
    /Users/yrx/opt/anaconda3/bin/python -m report.lasso214_figs
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
L214 = P3 / "final_lasso214"
OUT = {"sb": ROOT / "outputs" / "report_sb30" / "figs" / "lasso_sb.png", "call": ROOT / "outputs" / "report_call30c" / "figs" / "lasso_call.png"}
FRT = {"sb": ROOT / "outputs" / "report_sb30" / "tables" / "frontier_主口径.csv", "call": ROOT / "outputs" / "report_call30" / "tables" / "frontier_主口径.csv"}
REFS = {"sb": (("WW γ100｜每 30 分钟", "盘中推荐"), ("WW γ1000｜收盘", "收盘推荐"), ("每 30 分钟调到 delta｜每 30 分钟", "每 30 分钟调到 δ")),
        "call": (("WW γ1000｜每 30 分钟", "盘中规则"), ("WW γ1000｜收盘", "收盘规则"), ("每 30 分钟调到 delta｜每 30 分钟", "每 30 分钟调到 δ"))}
# 参照点的字放在哪：(面板, 规则) → (x, y, ha)，数据坐标、带箭头；没写的不标字
REFTXT = {"sb": {(1, "WW γ100｜每 30 分钟"): (642, 27, "left"), (1, "WW γ1000｜收盘"): (642, 10, "left"), (1, "每 30 分钟调到 delta｜每 30 分钟"): (604, -27, "left")},
          "call": {(0, "WW γ1000｜每 30 分钟"): (775, 60, "left"), (0, "WW γ1000｜收盘"): (836, 10, "left"), (0, "每 30 分钟调到 delta｜每 30 分钟"): (760, 14, "left"),
                   (1, "WW γ1000｜收盘"): (891, 7.5, "left")}}
# 每张图标哪些 α：(面板, 版本) → {α: (dx, dy, ha)}（偏移按点，11-19 独立核对：原来几处标签压在别的点上）
_R, _B, _A, _L = (4, -9, "left"), (4, 3, "left"), (0, 5, "center"), (-4, -3, "right")
LABS = {"sb": {(0, "盘中"): {0.05: _R, 0.1: _R, 0.2: _R, 0.5: _R, 1.0: _R}, (0, "收盘"): {0.2: _B, 0.5: _B, 1.0: _B},
               (1, "盘中"): {0.001: (5, -4, "left"), 0.002: _L, 0.005: (5, -7, "left"), 0.01: (-5, 3, "right"), 0.02: (5, -8, "left")},
               (1, "收盘"): {0.05: (-5, 2, "right"), 0.1: (5, -9, "left"), 0.2: (5, -9, "left")}},
        "call": {(0, "盘中"): {0.001: _L, 0.002: (-6, 2, "right"), 0.005: (4, 2, "left"), 0.01: _R, 0.02: _R, 0.05: _R, 0.1: _R, 0.2: _R, 0.5: _R, 1.0: _R},
                 (0, "收盘"): {0.2: _B, 0.5: _B, 1.0: _B}, (1, "盘中"): {},
                 (1, "收盘"): {0.005: (3, -10, "left"), 0.01: (-3, 5, "center"), 0.02: _A, 0.05: _A, 0.1: _A, 0.2: (-5, 0, "right")}}}
ZOOM = {"sb": ((588, 668), (-32, 85), "放大：选出的 α 附近"), "call": ((874, 922), (-4, 14), "放大：只在收盘那条线")}
DAILY = "每日 delta（基准）｜收盘"
FAM = "LASSO 带（Cont–Vuletić）"
NAVY, ORANGE, GREY, MUTED, BLUE, RED = "#1b2a3a", "#e07a3f", "#9aa5b1", "#52514e", "#2f6db5", "#b3261e"
VER = (("收盘", "只在收盘", BLUE, False), ("盘中", "每 30 分钟", RED, True))


def _font():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.titlesize": 8, "axes.titleweight": "bold", "legend.frameon": False})


def load(prod):
    t = pd.read_csv(L214 / "eval" / f"table_{prod}_late.csv")
    t = t[(t["sample"].astype(str) == "711") & (t.kind == "1 月起息")]
    base = t[t.rule == "每日 delta｜收盘"].iloc[0]
    t = t[t.rule.str.startswith(FAM)].copy()
    t["alpha"] = t.rule.str.extract(r"α([\d.]+)")[0].astype(float)
    t["v"] = t.rule.str.split("｜").str[1]
    t["d_mean"] = t["mean"] - base["mean"]
    assert len(t) == 20 and set(t.v) == {"收盘", "盘中"}
    F = pd.read_csv(FRT[prod]).set_index("rule")
    assert abs(F.loc[DAILY].err - base.sd) < 0.01, (F.loc[DAILY].err, base.sd)          # 报告的基准 = LASSO 那一步的基准
    sel = pd.read_csv(L214 / f"select_{prod}.csv")
    sel = {r.version: float(r.alpha) for r in sel[sel.selected].itertuples()}
    assert set(sel) == {"收盘", "盘中"}
    return t, base, F, sel


def _lab(a):
    return f"{a:g}"


def fig(prod):
    t, base, F, sel = load(prod)
    e0 = base.sd
    fig_, axes = plt.subplots(1, 2, figsize=(6.8, 3.5), gridspec_kw=dict(width_ratios=[1, 1.05]))
    for k, ax in enumerate(axes):
        for v, vn, col, intra in VER:
            h = t[t.v == v].sort_values("alpha")
            ax.plot(h.sd, h.d_mean, color=col, lw=1.0, zorder=2)
            ax.scatter(h.sd, h.d_mean, s=16, marker="o", facecolor=col if intra else "white", edgecolor=col, lw=0.8, zorder=3)
            s = h[np.isclose(h.alpha, sel[v])].iloc[0]
            ax.scatter([s.sd], [s.d_mean], s=95, facecolor="none", edgecolor="black", lw=0.8, zorder=4)
            for _, r in h.iterrows():
                hit = [o_ for a_, o_ in LABS[prod][(k, v)].items() if np.isclose(r.alpha, a_)]
                if hit:
                    dx, dy, ha = hit[0]
                    ax.annotate(_lab(r.alpha), (r.sd, r.d_mean), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=col, ha=ha)
        zx, zy, ztitle = ZOOM[prod]
        for rr, tx in REFS[prod]:
            x0 = F.loc[rr]
            ax.scatter([x0.err], [x0.gain], marker="D", s=22, color=ORANGE, zorder=5)
            if (k, rr) in REFTXT[prod]:
                tx_, ty_, ha = REFTXT[prod][(k, rr)]
                ax.annotate(tx, (x0.err, x0.gain), xytext=(tx_, ty_), textcoords="data", fontsize=7, color=ORANGE, fontweight="bold", ha=ha,
                            arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6))
        ax.scatter([e0], [0], marker="*", s=120, color=NAVY, zorder=6)
        ax.annotate("每日对冲（基准）", (e0, 0), xytext=(6, -10), textcoords="offset points", fontsize=7, fontweight="bold", color=NAVY)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xlabel("对冲误差（bp / 份，越往左越稳）", fontsize=7.5)
        if k == 0:
            ax.set_ylabel("平均多赚（bp / 份，相对每日对冲）", fontsize=7.5)
            ax.set_title("全部 α（0.001～1）", fontsize=8)
            xl = (min(t.sd.min(), F.loc[[r_[0] for r_ in REFS[prod]]].err.min()) - 20, t.sd.max() + 25)
            yl = (min(t.d_mean.min(), F.loc[[r_[0] for r_ in REFS[prod]]].gain.min(), 0) - 10, t.d_mean.max() + 12)
        else:
            ax.set_title(ztitle, fontsize=8)
            xl, yl = zx, zy
        xs = np.array(xl)
        ax.plot(xs, 1.5 * (xs - e0), color=MUTED, lw=0.9, ls=":", zorder=1)
        ax.set_xlim(xl)
        ax.set_ylim(yl)
    hd = [Line2D([], [], color=BLUE, lw=1.0, marker="o", ms=4, markerfacecolor="white", label="LASSO 带，只在收盘（α 从小到大）"),
          Line2D([], [], color=RED, lw=1.0, marker="o", ms=4, label="LASSO 带，每 30 分钟（α 从小到大）"),
          Line2D([], [], ls="", marker="o", ms=8, markerfacecolor="none", markeredgecolor="black", label="早期样本选出的 α"),
          Line2D([], [], ls="", marker="D", ms=4.5, color=ORANGE, label="参照（各自跟每日对冲比）"),
          Line2D([], [], color=MUTED, lw=0.9, ls=":", label="得分跟每日对冲相等")]
    fig_.legend(handles=hd, fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.0)
    fig_.tight_layout(rect=(0, 0.10, 1, 1))
    fig_.savefig(OUT[prod], dpi=200, bbox_inches="tight")
    plt.close(fig_)
    print("saved", OUT[prod])


if __name__ == "__main__":
    _font()
    for p in ("sb", "call"):
        fig(p)
