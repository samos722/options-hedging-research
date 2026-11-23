"""第 200 步：带教的止损线改成"从最高点回撤"，雪球和 call 的均值–标准差前沿（711 只三组合起来）。
灰点 = 两份每 30 分钟版报告里的全部方法（p3/final_report30/frontier.csv、p3/final_report30c/frontier.csv）；
线 = 回撤止损 L = 2–500bp（只在收盘 / 每 30 分钟各一条）；细灰线 = 第 199 步的累计版（同样的 L）。
    python report/stop200_figs.py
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
OUT = ROOT / "outputs" / "report_stop200"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GREY = "#1f2328", "#59636e", "#c4c9cf"
COL = {"收盘": "#1f6feb", "每 30 分钟": "#d1242f"}
LS = (2, 5, 10, 20, 50, 100, 200, 500)
G = "711 只三组合起来"
# 11-17 按独立核对第 6 条改：标 2bp、500bp 和选出的 L，都带引线（雪球只在收盘的点来回折，不加引线分不清是哪一个）
OFF = {("sb", "收盘", 2): (-40, 30, "right"), ("sb", "收盘", 20): (0, 36, "center"), ("sb", "收盘", 500): (30, -30, "left"),
       ("sb", "每 30 分钟", 2): (30, -28, "left"), ("sb", "每 30 分钟", 5): (-36, 26, "right"), ("sb", "每 30 分钟", 500): (6, 30, "center"),
       ("call", "收盘", 2): (-24, 30, "right"), ("call", "收盘", 500): (-6, 24, "right"),
       ("call", "每 30 分钟", 2): (14, 22, "left"), ("call", "每 30 分钟", 500): (12, -28, "left")}
# 雪球的每日对冲在上（592, -2）、每 30 分钟调到 δ 在下（579, -33）；call 的每 30 分钟调到 δ 标在右下，不压住纵轴
STAR = {"sb": ((70, 60, "left"), (40, -30, "left")), "call": ((-10, -16, "right"), (4, -52, "left"))}


def _font():
    for f in ("Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


def main():
    _font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(wspace=0.22))
    rows = []
    for ax, prod, rep, title in ((axes[0], "sb", "final_report30", "卖出雪球"), (axes[1], "call", "final_report30c", "卖出 call")):
        F = pd.read_csv(P3 / rep / "frontier.csv")
        F = F[~F.rule.str.startswith("DDPG") & (F.group == G)]
        T = pd.read_csv(P3 / "final_stop200" / f"table_{prod}.csv")
        t = T[T.group == G].set_index("rule")
        J = pd.read_csv(P3 / "final_stop200" / f"judge_{prod}.csv")
        T9 = pd.read_csv(P3 / "final_stop199" / f"table_{prod}.csv")
        t9 = T9[T9.group == G].set_index("rule")
        sel = set(J[J.selected].rule)
        b = F[F.rule == "每日 delta（基准）｜收盘"].iloc[0]
        d = F[F.rule == "每 30 分钟调到 delta｜每 30 分钟"].iloc[0]
        for nm, ln, r0 in (("每日 delta", "每日 delta｜收盘", b), ("每 30 分钟调到 delta", "每 30 分钟调到 delta｜盘中", d)):   # 核对：重算的参照 = 报告里的
            rows.append(dict(prod=prod, rule=nm, d_mean=float(t.loc[ln, "mean"] - r0["mean"]), d_sd=float(t.loc[ln, "sd"] - r0.sd)))
        intra = F.rule.str.contains("每 30 分钟|盘中")
        ax.scatter(F.sd[~intra], F["mean"][~intra], s=16, facecolor="white", edgecolor=GREY, lw=0.8, zorder=2, label="报告里的其余方法（只在收盘）")
        ax.scatter(F.sd[intra], F["mean"][intra], s=16, facecolor=GREY, edgecolor=GREY, lw=0.8, zorder=2, label="报告里的其余方法（每 30 分钟）")
        xs = np.linspace(F.sd.min() - 40, max(F.sd.max(), t.sd.max()) + 40, 50)
        ax.plot(xs, b.score + 1.5 * xs, color=MUTED, lw=0.7, ls="--", zorder=1, label="跟每日对冲得分相同（均值 - 1.5 × 标准差）")
        for ver, c in COL.items():
            r9 = t9.loc[[f"止损线 {L}bp｜{ver}" for L in LS]]
            ax.plot(r9.sd, r9["mean"], color=GREY, lw=0.9, ls="-", marker="o", ms=2.5, zorder=2,
                    label="第 199 步按累计亏损的版本（两条）" if ver == "收盘" else None)
            r = t.loc[[f"回撤止损 {L}bp｜{ver}" for L in LS]]
            ax.plot(r.sd, r["mean"], color=c, lw=1.2, zorder=3)
            ax.scatter(r.sd, r["mean"], s=26, color=c, zorder=4, label=f"回撤止损 2～500bp｜{'只在收盘查' if ver == '收盘' else '每 30 分钟查'}")
            Lsel = [int(h.split("bp")[0].split()[-1]) for h in sel if h.endswith(ver)]
            for L in sorted({2, 500, *Lsel}):
                rr = r.loc[f"回撤止损 {L}bp｜{ver}"]
                dx, dy, ha = OFF[(prod, ver, L)]
                ax.annotate(f"{L}bp" + ("（选出）" if L in Lsel else ""), (rr.sd, rr["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=c, ha=ha,
                            arrowprops=dict(arrowstyle="-", color=c, lw=0.5, shrinkA=0, shrinkB=4))
            for h in sel:
                if h.endswith(ver):
                    rr = t.loc[h]
                    ax.scatter([rr.sd], [rr["mean"]], s=110, facecolor="none", edgecolor=c, lw=1.2, zorder=5)
        for r0, tx, (dx, dy, ha) in zip((b, d), ("每日对冲（基准）", "每 30 分钟调到 δ"), STAR[prod]):
            ax.scatter([r0.sd], [r0["mean"]], s=110, marker="*", color=INK, zorder=6)
            ax.annotate(tx, (r0.sd, r0["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK, ha=ha,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=5))
        ax.set_title(f"{title}（{G}）", fontsize=9)
        ax.set_xlabel("对冲后损益的标准差（bp / 份）", fontsize=8)
        ax.set_ylabel("对冲后损益的均值（bp / 份）", fontsize=8)
        ax.set_xlim(F.sd.min() - 30, max(F.sd.max(), t.sd.max()) + 30)          # 独立核对第 6 条：原来按 98% 分位截，call 有一个灰点出框
    axes[1].legend(fontsize=6.3, frameon=False, loc="lower right")
    fig.text(0.5, -0.05, "空心圈 = 在 2021 年以前起息的早期样本上按得分选出的 L；500bp = 带教举的 5%（按名义本金，这里是从最高点回落 5%）；灰线 = 第 199 步按累计亏损的版本（同样的 L）。\n往左上更好；虚线以上的点得分比每日对冲高。", ha="center", fontsize=7.5, color=MUTED)
    fig.suptitle("带教的止损线，回撤版：没调仓的盈亏从最高点回落 L 才调回 δ，最多 7 天", fontsize=10)
    fig.savefig(OUT / "frontier_stop.png", dpi=200, bbox_inches="tight")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "check_frontier.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
