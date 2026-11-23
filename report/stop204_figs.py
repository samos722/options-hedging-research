"""第 204 步：雪球上带教的止损线，L 从 0⁺（任何一点偏离亏损就调）扫到 500bp 的均值–标准差前沿（711 只 1 月起息，同雪球主报告结果页）。
数据：p3/final_stop{199,200,204}/table_sb.csv（d_mean = 平均多赚，sd = 对冲误差）；基准、两条推荐读 outputs/report_sb30/tables/frontier_主口径.csv。
图存到 outputs/report_sb30/figs/stopL_sweep.png（报告 report/build_sb30b.py 从这个目录取图）。
    python report/stop204_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
FIG = ROOT / "outputs" / "report_sb30" / "figs"
TAB = ROOT / "outputs" / "report_sb30" / "tables"
G = "711 1 月起息"
LS = ["0⁺", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "50", "100", "200", "500"]
NAVY, ORANGE, TEAL, GREY, RED, MUTED, BLUE = "#1b2a3a", "#e07a3f", "#2a9d8f", "#9aa5b1", "#b3261e", "#52514e", "#2f6db5"
LINES = (("止损线", "收盘", "累计版，只在收盘", BLUE, "o", False), ("止损线", "每 30 分钟", "累计版，每 30 分钟", BLUE, "o", True),
         ("回撤止损", "收盘", "回撤版，只在收盘", RED, "P", False), ("回撤止损", "每 30 分钟", "回撤版，每 30 分钟", RED, "P", True))
SEL = {("止损线", "收盘"): "20", ("止损线", "每 30 分钟"): "10", ("回撤止损", "收盘"): "20", ("回撤止损", "每 30 分钟"): "5"}   # 早期样本选出的（第 204 步核对过）
LAB = {"0⁺", "2", "20", "100", "500"}


def _font():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})


def load():
    t = pd.concat([pd.read_csv(P3 / f"final_stop{s}" / "table_sb.csv") for s in ("199", "200", "204")], ignore_index=True)
    t = t[(t.group == G)].drop_duplicates("rule")
    base = t[t.rule == "每日 delta｜收盘"].iloc[0]
    t = t[t.rule.str.contains("止损")].copy()
    t["fam"] = t.rule.str.split(" ").str[0]
    t["ver"] = t.rule.str.split("｜").str[1]
    t["L"] = t.rule.str.split("｜").str[0].str.split(" ").str[1].str.replace("bp", "", regex=False)
    assert len(t) == 52 and set(t.L) == set(LS), (len(t), sorted(set(t.L)))
    return t, base


def main():
    _font()
    t, base = load()
    F = pd.read_csv(TAB / "frontier_主口径.csv").set_index("rule")
    e0 = float(F.loc["每日 delta（基准）｜收盘", "err"])
    assert abs(e0 - base.sd) < 0.01, (e0, base.sd)                      # 报告的基准 = 第 199 步表里的每日 delta
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for fam, ver, lab, col, mk, intra in LINES:
        d = t[(t.fam == fam) & (t.ver == ver)].set_index("L").loc[LS]
        ax.plot(d.sd, d.d_mean, color=col, lw=1.0, ls="-" if intra else "--", zorder=2)
        ax.scatter(d.sd, d.d_mean, marker=mk, s=30, facecolor=col if intra else "white", edgecolor=col, lw=1.0, zorder=3, label=lab)
        s = d.loc[SEL[(fam, ver)]]
        ax.scatter([s.sd], [s.d_mean], s=120, facecolor="none", edgecolor="black", lw=0.9, zorder=4)
        if (fam, ver) == ("回撤止损", "每 30 分钟"):                       # 右上三条线挤在一起，只给分得开的这一条标 L；其余看报告里的表
            for L in LS:
                if L in LAB or L == SEL[(fam, ver)]:
                    r = d.loc[L]
                    ax.annotate("任何亏损就调" if L == "0⁺" else f"{L}bp", (r.sd, r.d_mean), xytext=(6, -3), textcoords="offset points", fontsize=7, color=col)
    for rr, tx, mk in (("每日 delta（基准）｜收盘", "每日对冲（基准）", "*"), ("WW γ100｜每 30 分钟", "盘中推荐", "o"), ("WW γ1000｜收盘", "收盘推荐", "o")):
        x0 = F.loc[rr]
        ax.scatter([x0.err], [x0.gain], marker=mk, s=110 if mk == "*" else 40, color=NAVY if mk == "*" else ORANGE, zorder=5)
        ax.annotate(tx, (x0.err, x0.gain), xytext=(-6, 8), textcoords="offset points", fontsize=7.5, ha="right", fontweight="bold")
    xl = (min(F.loc[["WW γ100｜每 30 分钟", "WW γ1000｜收盘"]].err.min(), t.sd.min()) - 30, t.sd.max() + 30)
    xs = np.array(xl)
    ax.plot(xs, 1.5 * (xs - e0), color=MUTED, lw=0.9, ls=":", zorder=1, label="得分跟每日对冲相等（线上方得分更高）")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlim(xl)
    ax.set_ylim(min(t.d_mean.min(), 0) - 15, t.d_mean.max() + 20)
    ax.set_xlabel("对冲误差 = 每份合约总盈亏的标准差（bp / 份，越往左越稳）", fontsize=8)
    ax.set_ylabel("平均多赚（bp / 份，相对每日对冲）", fontsize=8)
    ax.set_title("带教的止损线：L 从“任何亏损就调”到 500bp（711 只 1 月起息）")
    ax.legend(fontsize=7, loc="lower right", ncol=1)
    ax.text(0.99, 0.30, "黑圈 = 2016–2020 样本上选出的 L", transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
    fig.savefig(FIG / "stopL_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / "stopL_sweep.png")
    fig_tp(t, F, e0)
    fig_tpsl(F, e0)


US = ["0.5", "1", "2", "5", "10", "20", "50", "100", "200", "500"]
TPL = (("止盈", "收盘", "只止盈，只在收盘", TEAL, "D", False), ("止盈", "每 30 分钟", "只止盈，每 30 分钟", TEAL, "D", True),
       ("两边", "收盘", "止盈 + 止损两边都设，只在收盘", "#7b5ea7", "s", False), ("两边", "每 30 分钟", "止盈 + 止损两边都设，每 30 分钟", "#7b5ea7", "s", True))


def fig_tp(ts, F, e0):
    """第 205 步：止盈线、两边都设的整条 U 线（711 只 1 月起息）；累计版止损线（第 199、204 步）作对照，画成灰色。"""
    t = pd.read_csv(P3 / "final_tp205" / "table_sb.csv")
    t = t[(t.group == G) & t.rule.str.match("止盈|两边")].copy()
    t["fam"] = t.rule.str.split(" ").str[0]
    t["ver"] = t.rule.str.split("｜").str[1]
    t["U"] = t.rule.str.split("｜").str[0].str.split(" ").str[1].str.replace("bp", "", regex=False)
    assert len(t) == 40 and set(t.U) == set(US)
    E_ = pd.read_csv(P3 / "final_tp205" / "early_sb.csv")
    sel = set(E_[E_.selected].rule)
    assert len(sel) == 4
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for ver, intra in (("收盘", False), ("每 30 分钟", True)):
        d = ts[(ts.fam == "止损线") & (ts.ver == ver)].set_index("L").loc[LS]
        ax.plot(d.sd, d.d_mean, color=GREY, lw=0.9, ls="-" if intra else "--", zorder=1,
                label=f"对照：带教的止损线（累计版），{'每 30 分钟' if intra else '只在收盘'}")
    for fam, ver, lab, col, mk, intra in TPL:
        d = t[(t.fam == fam) & (t.ver == ver)].set_index("U").loc[US]
        ax.plot(d.sd, d.d_mean, color=col, lw=1.0, ls="-" if intra else "--", zorder=2)
        ax.scatter(d.sd, d.d_mean, marker=mk, s=26, facecolor=col if intra else "white", edgecolor=col, lw=1.0, zorder=3, label=lab)
        for u in US:
            r = d.loc[u]
            if r.rule in sel:
                ax.scatter([r.sd], [r.d_mean], s=110, facecolor="none", edgecolor="black", lw=0.9, zorder=4)
            if (fam, ver) == ("两边", "每 30 分钟") and u in ("0.5", "2", "10", "50", "500"):
                ax.annotate(f"{u}bp", (r.sd, r.d_mean), xytext=(6, -3), textcoords="offset points", fontsize=7, color=col)
    for rr, tx, mk in (("每日 delta（基准）｜收盘", "每日对冲（基准）", "*"), ("WW γ100｜每 30 分钟", "盘中推荐", "o"), ("WW γ1000｜收盘", "收盘推荐", "o")):
        x0 = F.loc[rr]
        ax.scatter([x0.err], [x0.gain], marker=mk, s=110 if mk == "*" else 40, color=NAVY if mk == "*" else ORANGE, zorder=5)
        ax.annotate(tx, (x0.err, x0.gain), xytext=(-6, 8), textcoords="offset points", fontsize=7.5, ha="right", fontweight="bold")
    allx = pd.concat([t.sd, ts[ts.fam == "止损线"].sd])
    ally = pd.concat([t.d_mean, ts[ts.fam == "止损线"].d_mean])
    xl = (min(F.loc[["WW γ100｜每 30 分钟", "WW γ1000｜收盘"]].err.min(), allx.min()) - 20, allx.max() + 20)
    xs = np.array(xl)
    ax.plot(xs, 1.5 * (xs - e0), color=MUTED, lw=0.9, ls=":", zorder=1, label="得分跟每日对冲相等（线上方得分更高）")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlim(xl)
    ax.set_ylim(min(ally.min(), 0) - 15, ally.max() + 20)
    ax.set_xlabel("对冲误差 = 每份合约总盈亏的标准差（bp / 份，越往左越稳）", fontsize=8)
    ax.set_ylabel("平均多赚（bp / 份，相对每日对冲）", fontsize=8)
    ax.set_title("止盈线：赚到 +U 也调回 δ（711 只 1 月起息）")
    ax.legend(fontsize=6.5, loc="lower right", ncol=1)
    ax.text(0.99, 0.36, "黑圈 = 2016–2020 样本上选出的 U", transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
    fig.savefig(FIG / "tpU_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / "tpU_sweep.png")


def fig_tpsl(F, e0):
    """第 206 步：止盈 U、止损 L 分开设的 48 个组合 × 两个频率（711 只 1 月起息）。颜色按 U 和 L 谁紧分；只设一边的灰色。"""
    path = P3 / "final_tpsl206" / "table_sb.csv"
    if not path.exists():
        print("skip fig_tpsl：没有", path)
        return
    t = pd.read_csv(path)
    t = t[(t.group == G) & t.rule.str.startswith("止盈 ")].copy()
    t["U"] = t.rule.str.split(" ").str[1]
    t["L"] = t.rule.str.split(" ").str[3].str.split("｜").str[0]
    t["ver"] = t.rule.str.split("｜").str[1]
    assert len(t) == 96
    num = lambda x: np.inf if x == "不设" else float(x.replace("bp", ""))
    t["u"], t["l"] = t.U.map(num), t.L.map(num)
    t = t[t.U != "不设"]          # 只设止损的 12 格在第 204 步那页（标准差 800～1200，放进来横轴会被拉得太宽）
    assert len(t) == 84
    t["cls"] = np.where(np.isinf(t.l), "只设止盈", np.where(t.u < t.l, "止盈紧、止损松", np.where(t.u > t.l, "止损紧、止盈松", "两边一样")))
    E_ = pd.read_csv(P3 / "final_tpsl206" / "early_sb.csv")
    sel = set(E_[E_.selected].rule)
    COL = {"止盈紧、止损松": TEAL, "两边一样": "#7b5ea7", "止损紧、止盈松": RED, "只设止盈": GREY}
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(6.6, 4.1))          # 11-18 独立核对：原来 8.6 英寸缩到 330px 后图例看不清，改小画布、放大字
    for c, col in COL.items():
        for ver, intra in (("收盘", False), ("每 30 分钟", True)):
            h = t[(t.cls == c) & (t.ver == ver)]
            ax.scatter(h.sd, h.d_mean, s=22, marker="o", facecolor=col if intra else "white", edgecolor=col, lw=0.9, zorder=3)
    for r in sel:
        x = t[t.rule == r].iloc[0]
        ax.scatter([x.sd], [x.d_mean], s=110, facecolor="none", edgecolor="black", lw=0.9, zorder=4)
        intra = x.ver == "每 30 分钟"     # 字放到没有点的空白处，用箭头指过去
        ax.annotate(f"选出（{'每 30 分钟' if intra else '只在收盘'}）\n止盈 {x.U}、止损 {x.L}", (x.sd, x.d_mean),
                    xytext=(-55, 34) if intra else (-85, 58), textcoords="offset points", fontsize=7.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.6))
    for rr, tx, mk, off, ha in (("每日 delta（基准）｜收盘", "每日对冲（基准）", "*", (8, -11), "left"), ("WW γ100｜每 30 分钟", "盘中推荐", "o", (-6, 5), "right"),
                                ("WW γ1000｜收盘", "收盘推荐", "o", (-6, -10), "right")):
        x0 = F.loc[rr]
        ax.scatter([x0.err], [x0.gain], marker=mk, s=110 if mk == "*" else 40, color=NAVY if mk == "*" else ORANGE, zorder=5)
        ax.annotate(tx, (x0.err, x0.gain), xytext=off, textcoords="offset points", fontsize=7.5, ha=ha, fontweight="bold")
    xl = (min(F.loc[["WW γ100｜每 30 分钟", "WW γ1000｜收盘"]].err.min(), t.sd.min()) - 28, t.sd.max() + 10)
    xs = np.array(xl)
    ax.plot(xs, 1.5 * (xs - e0), color=MUTED, lw=0.9, ls=":", zorder=1)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlim(xl)
    ax.set_ylim(min(t.d_mean.min(), 0) - 15, t.d_mean.max() + 25)
    ax.set_xlabel("对冲误差 = 每份合约总盈亏的标准差（bp / 份，越往左越稳）", fontsize=8)
    ax.set_ylabel("平均多赚（bp / 份，相对每日对冲）", fontsize=8)
    ax.set_title("止盈、止损分开设（711 只 1 月起息；只设止损的不画）", fontsize=9)
    hd = [Line2D([], [], ls="", marker="o", ms=5.5, color=col, label=c) for c, col in COL.items()]
    hd += [Line2D([], [], ls="", marker="o", ms=5.5, markerfacecolor=GREY, markeredgecolor=GREY, label="实心 = 每 30 分钟"),
           Line2D([], [], ls="", marker="o", ms=5.5, markerfacecolor="white", markeredgecolor=GREY, label="空心 = 只在收盘"),
           Line2D([], [], color=MUTED, lw=0.9, ls=":", label="得分跟每日对冲相等")]
    ax.legend(handles=hd, fontsize=7, loc="lower right", ncol=2, handletextpad=0.3, columnspacing=0.8)
    fig.savefig(FIG / "tpsl_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / "tpsl_grid.png")


if __name__ == "__main__":
    main()
