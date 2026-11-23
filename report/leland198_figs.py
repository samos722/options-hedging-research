"""第 198 步：call 上 Leland 规则的均值–标准差前沿（最终方案第三节：每份报告都要有前沿）。
灰点 = call 每 30 分钟版报告里的全部方法（p3/final_report30c/frontier.csv）；彩色 = 第 198 步的 4 条 Leland 规则（p3/final_leland198/table.csv）。
    python report/leland198_figs.py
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
OUT = ROOT / "outputs" / "report_leland198"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GREY = "#1f2328", "#59636e", "#b8bec6"
COL = {"Leland（手续费）": "#1f6feb", "Leland（冲击折成比例）": "#d1242f"}
BASE_F, D30_F = "每日 delta（基准）｜收盘", "每 30 分钟调到 delta｜每 30 分钟"
BASE_L, D30_L = "每日 delta｜收盘", "每 30 分钟调到 delta｜盘中"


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
    g = "711 只三组合起来"
    F = pd.read_csv(P3 / "final_report30c" / "frontier.csv")
    F = F[~F.rule.str.startswith("DDPG") & (F.group == g)]
    T = pd.read_csv(P3 / "final_leland198" / "table.csv")
    t = T[T.group == g].set_index("rule")
    b, d = F[F.rule == BASE_F].iloc[0], F[F.rule == D30_F].iloc[0]
    rows = [dict(group=g, rule=nm, d_mean=float(t.loc[ln, "mean"] - r0["mean"]), d_sd=float(t.loc[ln, "sd"] - r0.sd))       # 核对：第 198 步重算的参照 = 报告里的
            for nm, ln, r0 in ((BASE_F, BASE_L, b), (D30_F, D30_L, d))]
    intra = F.rule.str.contains("每 30 分钟|盘中")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw=dict(wspace=0.28, width_ratios=[1.25, 1, 1]))
    pts = {f"{fam}｜{ver}": (c, mk) for fam, c in COL.items() for ver, mk in (("收盘", "o"), ("每 30 分钟", "s"))}

    def draw(ax, zoom=None):
        ax.scatter(F.sd[~intra], F["mean"][~intra], s=18, facecolor="white", edgecolor=GREY, lw=0.8, zorder=2, label="其余方法（只在收盘）")
        ax.scatter(F.sd[intra], F["mean"][intra], s=18, facecolor=GREY, edgecolor=GREY, lw=0.8, zorder=2, label="其余方法（每 30 分钟）")
        xs = np.linspace(600, 1100, 200)
        ax.plot(xs, b.score + 1.5 * xs, color=MUTED, lw=0.7, ls="--", zorder=1, label="跟每日对冲得分相同（均值 - 1.5 × 标准差）")
        for r0, tx in ((b, "每日对冲（基准）"), (d, "每 30 分钟调到 δ")):
            ax.scatter([r0.sd], [r0["mean"]], s=90, marker="*", color=INK, zorder=4, label=tx if zoom is None else None)
        for nm, (c, mk) in pts.items():
            r = t.loc[nm]
            ax.scatter([r.sd], [r["mean"]], s=50, marker=mk, facecolor="white" if "收盘" in nm else c, edgecolor=c, lw=1.4, zorder=5,
                       label=nm.replace("｜收盘", "｜只在收盘") if zoom is None else None)
        if zoom is not None:
            (x0, x1), (y0, y1), labs = zoom
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
            for txt, x, y, off in labs:
                ax.annotate(txt, (x, y), xytext=off, textcoords="offset points", fontsize=7, color=INK,
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=4))
        ax.set_xlabel("对冲后损益的标准差（bp / 份）", fontsize=8)
        ax.set_ylabel("对冲后损益的均值（bp / 份）", fontsize=8)

    draw(axes[0])
    axes[0].set_xlim(F.sd.min() - 20, F.sd.max() + 20)
    axes[0].set_title("全部方法", fontsize=9)
    axes[0].legend(fontsize=6.3, frameon=False, loc="lower right")
    lc = lambda nm, r0: f"{nm}\n均值 {t.loc[nm, 'mean'] - b['mean']:+.1f}、标准差 {t.loc[nm, 'sd'] - b.sd:+.1f}"
    fee_c, imp_c = "Leland（手续费）｜收盘", "Leland（冲击折成比例）｜收盘"
    draw(axes[1], ((b.sd - 4, b.sd + 2), (b["mean"] - 2, b["mean"] + 4),
                   [("每日对冲（基准）", b.sd, b["mean"], (8, -14)), (lc(fee_c, b), t.loc[fee_c, "sd"], t.loc[fee_c, "mean"], (-95, -34)),
                    (lc(imp_c, b), t.loc[imp_c, "sd"], t.loc[imp_c, "mean"], (-70, 34))]))
    axes[1].set_title("放大：只在收盘调", fontsize=9)
    fee_i, imp_i = "Leland（手续费）｜每 30 分钟", "Leland（冲击折成比例）｜每 30 分钟"
    draw(axes[2], ((d.sd - 4, d.sd + 3), (d["mean"] - 2, d["mean"] + 7),
                   [(f"每 30 分钟调到 δ\n均值 {d['mean'] - b['mean']:+.1f}、标准差 {d.sd - b.sd:+.1f}", d.sd, d["mean"], (10, -26)),
                    (lc(fee_i, b), t.loc[fee_i, "sd"], t.loc[fee_i, "mean"], (12, -22)), (lc(imp_i, b), t.loc[imp_i, "sd"], t.loc[imp_i, "mean"], (-125, 22))]))
    axes[2].set_title("放大：每 30 分钟调（标注的差都相对每日对冲）", fontsize=9)
    fig.suptitle(f"call 上的 Leland 调整波动率：均值–标准差前沿（{g}，往左上更好）", fontsize=10)
    fig.savefig(OUT / "frontier_leland.png", dpi=200, bbox_inches="tight")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "check_frontier.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
